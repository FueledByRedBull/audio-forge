//! Top-level Auto Voice Setup analysis orchestrator.
//!
//! Coordinates capture validation, offline VAD, conservative room-noise
//! analysis, VAD-masked speech feature extraction, voice spectrum analysis,
//! gate/de-esser/compressor recommendations, Auto-EQ fitting, joint
//! gate/suppressor tuning, compressor threshold calibration, loudness-to-
//! headroom fitting, and full-chain offline validation directly in Rust.
//!
//! Reuses `voice_setup_features`, `voice_setup_verify`, `noise_reference`,
//! `spectrum`, `spectral_ops`, `pipeline`, `headroom`, `compressor_cal`,
//! `joint_tuning`, and `audio::processor::python_api::simulate_auto_eq_chain`.
//! When callers (tests) supply monkeypatched collaborators via `hooks`, only
//! the overridden stages call back into Python; the unmocked production path
//! stays native in Rust.

use pyo3::exceptions::{PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PyFloat, PyInt, PyList, PyMapping, PyTuple};

use super::cancel::CancelToken;
use super::clamp;
use super::compressor_cal::{
    compressor_p95_target_status, py_calibrate_compressor_threshold,
    COMPRESSOR_P95_TARGET_TOLERANCE_DB,
};
use super::deesser_fusion::PersistentShapeEvidence;
use super::headroom::{band_array_eq_inputs, flatten_chain_settings, NATIVE_SAFETY_METRICS};
use super::joint_tuning::py_tune_gate_suppression_dynamics;
use super::noise_reference::{
    analyze_noise_reference, CaptureMetadata, NoiseReferenceAnalysis, SILENT_REFERENCE_REASON,
};
use super::pipeline::auto_eq_analyze;
use super::spectral_ops::{np_clip_nan, np_percentile, snr_reliability_weight_scalar};
use super::spectrum::{
    analyze_voice_spectrum, smooth_spectrum_perceptual, SmoothingStrength, VoiceSpectrumResult,
};
use super::voice_setup_features::{
    active_speech_gain_db, bounded_quality_score, fit_loudness_to_headroom, frame_rms_db,
    gate_range_db_bounds, headroom_safe, input_too_hot, limiter_allowance_db, loudness_floor,
    peak_db, recommend_compressor_settings, recommend_deesser_settings, recommend_gate_settings,
    released_excess_db, rms_db, vad_masked_speech_features, CompressorRecommendationInput,
    DeesserEvidenceInput, GateRecommendationInput, HeadroomMetrics, SpeechFeatures,
    GATE_MODE_LABELS, LIMITER_ALLOWANCE_DB, NOISE_MIN_DURATION_S, SPEECH_MIN_DURATION_S,
};
use crate::audio::processor::simulate_auto_eq_chain;
use crate::catch_panic;
use crate::config_ranges as defaults;
use crate::py_buffer::{
    extract_bool_flat, extract_f32_flat, extract_f64_flat, flattened_f32, flattened_f64,
    to_py_bool_list, to_py_f32_array, to_py_f64_array, to_py_f64_matrix, to_py_i64_array,
};

pub const VOICE_SETUP_SAMPLE_RATE: i64 = 48_000;
const BUILTIN_TARGET_PRESETS: [&str; 5] = ["broadcast", "podcast", "streaming", "warm", "flat"];
const LIMITER_KEYS: [&str; 4] = [
    "enabled",
    "ceiling_db",
    "release_ms",
    "careful_output_enabled",
];
const WARMTH_KEYS: [&str; 4] = ["enabled", "drive_db", "character", "mix"];

/// Return the display label for a numeric gate mode.
pub fn gate_mode_label(gate_mode: i64) -> Option<&'static str> {
    GATE_MODE_LABELS
        .iter()
        .find_map(|&(mode, label)| (mode == gate_mode).then_some(label))
}

/// Pure-Rust evaluation of whether a capture is too weak to auto-apply.
pub fn is_weak_capture(
    voice_reliable: bool,
    noise_status: &str,
    noise_floor_unknown: bool,
    noise_referenced_snr_db: f64,
    capture_confidence: f64,
) -> bool {
    !voice_reliable
        || (noise_status != "usable" && noise_status != "questionable")
        || noise_floor_unknown
        || noise_referenced_snr_db < 8.0
        || capture_confidence < 0.50
}

/// Pure-Rust evaluation of whether the full-chain offline validation passed.
#[allow(clippy::too_many_arguments)]
pub fn is_offline_validation_passed(
    output_true_peak_db: f64,
    ceiling_db: f64,
    compressor_gr_db: f64,
    compressor_p95_db: f64,
    peak_reduction_cap_db: f64,
    target_p95_reduction_db: f64,
    deesser_gr_db: f64,
    full_chain_voice_dropout: bool,
    full_chain_raw_available: bool,
    full_chain_headroom_safe: bool,
) -> bool {
    output_true_peak_db.is_finite()
        && compressor_gr_db.is_finite()
        && deesser_gr_db.is_finite()
        && output_true_peak_db <= ceiling_db + 0.15
        && compressor_gr_db <= peak_reduction_cap_db + 0.25
        && compressor_p95_db <= target_p95_reduction_db + 1.25
        && deesser_gr_db <= 10.0
        && !full_chain_voice_dropout
        && full_chain_raw_available
        && full_chain_headroom_safe
}

/// Pure-Rust check for the final `apply_recommended` decision.
pub fn should_apply_setup(
    weak_capture: bool,
    eq_blocks_apply: bool,
    offline_validation_passed: bool,
    compressor_target_met: bool,
) -> bool {
    !weak_capture && !eq_blocks_apply && offline_validation_passed && compressor_target_met
}

/// Pure-Rust helper that caps and clips the overall setup confidence score.
pub fn finalize_setup_confidence(raw_confidence: f64, weak_capture: bool) -> f64 {
    let capped = if weak_capture {
        raw_confidence.min(0.49)
    } else {
        raw_confidence
    };
    np_clip_nan(capped, 0.0, 1.0)
}

/// Check `raw_capture_is_clipped` directly on `&[f32]` without widening to `Vec<f64>`.
fn raw_capture_is_clipped_f32(audio: &[f32], sample_rate: i64) -> bool {
    super::voice_setup_verify::raw_capture_is_clipped(audio, sample_rate.max(0) as usize)
}

/// Pure-Rust validation for raw and filtered setup capture lengths and finiteness.
pub fn validate_capture_arrays(
    noise: &[f64],
    speech: &[f64],
    raw_noise: Option<&[f32]>,
    raw_speech: Option<&[f32]>,
    sample_rate: i64,
) -> Result<(), &'static str> {
    if sample_rate != VOICE_SETUP_SAMPLE_RATE {
        return Err("Voice setup analysis requires a 48000 Hz sample rate");
    }
    if let (Some(rn), Some(rs)) = (raw_noise, raw_speech) {
        if rn.len() != noise.len() || rs.len() != speech.len() {
            return Err("raw and filtered setup captures must have matching lengths");
        }
        if rn.is_empty() || rs.is_empty() {
            return Err("raw setup captures are empty");
        }
    }
    if let Some(rn) = raw_noise {
        if raw_capture_is_clipped_f32(rn, sample_rate) {
            return Err("raw setup captures are non-finite or clipped");
        }
    }
    if let Some(rs) = raw_speech {
        if raw_capture_is_clipped_f32(rs, sample_rate) {
            return Err("raw setup captures are non-finite or clipped");
        }
    }
    if !noise.iter().all(|v| v.is_finite()) || !speech.iter().all(|v| v.is_finite()) {
        return Err("filtered setup captures are non-finite");
    }
    let min_noise = (sample_rate as f64 * NOISE_MIN_DURATION_S) as usize;
    if noise.len() < min_noise {
        return Err("Room-noise capture was too short for setup.");
    }
    let min_speech = (sample_rate as f64 * SPEECH_MIN_DURATION_S) as usize;
    if speech.len() < min_speech {
        return Err("Voice capture was too short for setup.");
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Python conversion and hook helpers
// ---------------------------------------------------------------------------

fn py_float(value: &Bound<'_, PyAny>) -> PyResult<f64> {
    value
        .py()
        .get_type::<PyFloat>()
        .call1((value,))?
        .extract::<f64>()
}

fn is_real_number_not_bool(value: &Bound<'_, PyAny>) -> PyResult<bool> {
    if value.is_instance_of::<PyBool>() {
        return Ok(false);
    }
    if value.is_instance_of::<PyInt>() || value.is_instance_of::<PyFloat>() {
        return Ok(true);
    }
    let real = value.py().import("numbers")?.getattr("Real")?;
    value.is_instance(&real)
}

fn py_mapping_get<'py>(obj: &Bound<'py, PyAny>, key: &str) -> PyResult<Option<Bound<'py, PyAny>>> {
    let val = obj.call_method1("get", (key,))?;
    if val.is_none() {
        Ok(None)
    } else {
        Ok(Some(val))
    }
}

fn py_copy_dict<'py>(py: Python<'py>, obj: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyDict>> {
    Ok(py
        .get_type::<PyDict>()
        .call1((obj,))?
        .cast_into::<PyDict>()?)
}

fn hook_opt<'py>(
    hooks: Option<&Bound<'py, PyDict>>,
    name: &str,
) -> PyResult<Option<Bound<'py, PyAny>>> {
    let Some(h) = hooks else {
        return Ok(None);
    };
    match h.get_item(name)? {
        Some(v) if !v.is_none() => Ok(Some(v)),
        _ => Ok(None),
    }
}

fn is_analysis_cancelled(py: Python<'_>, err: &PyErr) -> bool {
    let Ok(cls) = py
        .import("mic_eq.analysis.cancellation")
        .and_then(|m| m.getattr("AnalysisCancelled"))
    else {
        return false;
    };
    err.value(py).is_instance(&cls).unwrap_or(false)
}

fn make_cancelled_err(py: Python<'_>) -> PyErr {
    match py
        .import("mic_eq.analysis.cancellation")
        .and_then(|m| m.getattr("AnalysisCancelled"))
        .and_then(|cls| cls.call1(("analysis cancelled",)))
    {
        Ok(exc) => PyErr::from_value(exc),
        Err(_) => PyRuntimeError::new_err("analysis cancelled"),
    }
}

fn check_cancel_py(
    py: Python<'_>,
    cancel_check: Option<&Bound<'_, PyAny>>,
    cancel_token: Option<&CancelToken>,
) -> PyResult<()> {
    if let Some(token) = cancel_token {
        if token.is_cancelled_fast() {
            return Err(make_cancelled_err(py));
        }
    }
    if let Some(cb) = cancel_check.filter(|c| !c.is_none()) {
        if cb.call0()?.is_truthy()? {
            return Err(make_cancelled_err(py));
        }
    }
    Ok(())
}

fn cancel_check_from_token<'py>(
    py: Python<'py>,
    token: &CancelToken,
) -> PyResult<Bound<'py, PyAny>> {
    let handle = token.handle();
    Ok(pyo3::types::PyCFunction::new_closure(
        py,
        None,
        None,
        move |_args: &Bound<'_, PyTuple>, _kwargs: Option<&Bound<'_, PyDict>>| {
            handle.load(std::sync::atomic::Ordering::Acquire)
        },
    )?
    .into_any())
}

fn emit_progress(
    progress_callback: Option<&Bound<'_, PyAny>>,
    label: &str,
    percent: i64,
) -> PyResult<()> {
    if let Some(cb) = progress_callback.filter(|c| !c.is_none()) {
        cb.call1((label, percent))?;
    }
    Ok(())
}

fn py_err_message(py: Python<'_>, err: &PyErr) -> String {
    err.value(py)
        .str()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|_| err.to_string())
}

fn default_limiter_dict<'py>(py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("enabled", defaults::LIMITER_ENABLED_DEFAULT)?;
    d.set_item("ceiling_db", defaults::LIMITER_CEILING_DEFAULT_DB)?;
    d.set_item("release_ms", defaults::LIMITER_RELEASE_DEFAULT_MS)?;
    d.set_item(
        "careful_output_enabled",
        defaults::LIMITER_CAREFUL_OUTPUT_DEFAULT,
    )?;
    Ok(d)
}

fn default_warmth_dict<'py>(py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("enabled", defaults::WARMTH_ENABLED_DEFAULT)?;
    d.set_item("drive_db", defaults::WARMTH_DRIVE_DEFAULT_DB)?;
    d.set_item("character", defaults::WARMTH_CHARACTER_DEFAULT)?;
    d.set_item("mix", defaults::WARMTH_MIX_DEFAULT)?;
    Ok(d)
}

fn default_gate_dict<'py>(py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("enabled", defaults::GATE_ENABLED_DEFAULT)?;
    d.set_item("threshold_db", defaults::GATE_THRESHOLD_DEFAULT_DB)?;
    d.set_item("range_db", defaults::GATE_RANGE_DEFAULT_DB)?;
    d.set_item("attack_ms", defaults::GATE_ATTACK_DEFAULT_MS)?;
    d.set_item("release_ms", defaults::GATE_RELEASE_DEFAULT_MS)?;
    d.set_item("gate_mode", i64::from(defaults::GATE_MODE_DEFAULT))?;
    d.set_item("vad_threshold", defaults::VAD_THRESHOLD_DEFAULT)?;
    d.set_item("vad_hold_time_ms", defaults::VAD_HOLD_DEFAULT_MS)?;
    d.set_item("vad_pre_gain", defaults::VAD_PRE_GAIN_DEFAULT)?;
    d.set_item(
        "auto_threshold_enabled",
        defaults::GATE_AUTO_THRESHOLD_DEFAULT,
    )?;
    d.set_item("gate_margin_db", defaults::GATE_MARGIN_DEFAULT_DB)?;
    Ok(d)
}

fn normalise_settings_dict<'py>(
    py: Python<'py>,
    raw: Option<&Bound<'py, PyAny>>,
    keys: &[&str],
    kind: &str,
    default_fn: fn(Python<'py>) -> PyResult<Bound<'py, PyDict>>,
) -> PyResult<Option<Bound<'py, PyDict>>> {
    let Some(obj) = raw.filter(|v| !v.is_none()) else {
        return Ok(Some(default_fn(py)?));
    };
    if !obj.is_instance_of::<PyMapping>() {
        return Err(PyValueError::new_err(format!(
            "{kind} settings must be a mapping"
        )));
    }
    let mut missing = Vec::new();
    for &key in keys {
        if !obj.contains(key)? {
            missing.push(key);
        }
    }
    if !missing.is_empty() {
        missing.sort_unstable();
        return Err(PyValueError::new_err(format!(
            "{kind} settings are missing: {}",
            missing.join(", ")
        )));
    }
    Ok(Some(py_copy_dict(py, obj)?))
}

fn parse_capture_metadata_py(raw: Option<&Bound<'_, PyAny>>) -> PyResult<CaptureMetadata> {
    let Some(obj) = raw.filter(|v| !v.is_none()) else {
        return Ok(CaptureMetadata::default());
    };
    let clean_text = |val: Option<Bound<'_, PyAny>>| -> PyResult<Option<String>> {
        let Some(v) = val.filter(|x| !x.is_none()) else {
            return Ok(None);
        };
        let s = v.str()?.to_string_lossy().trim().to_string();
        if s.is_empty() {
            Ok(None)
        } else {
            Ok(Some(s))
        }
    };
    let get_field = |name: &str| -> PyResult<Option<Bound<'_, PyAny>>> {
        if obj.is_instance_of::<PyMapping>() {
            py_mapping_get(obj, name)
        } else if obj.hasattr(name)? {
            let v = obj.getattr(name)?;
            if v.is_none() {
                Ok(None)
            } else {
                Ok(Some(v))
            }
        } else {
            Ok(None)
        }
    };
    if !obj.is_instance_of::<PyMapping>() && !obj.hasattr("captured_at_unix_s")? {
        return Err(PyTypeError::new_err(
            "capture metadata must be a mapping or CaptureMetadata",
        ));
    }
    let ts_opt = match get_field("captured_at_unix_s")? {
        Some(v) => {
            let f = py_float(&v)?;
            f.is_finite().then_some(f)
        }
        None => None,
    };
    let sr_opt = match get_field("sample_rate")? {
        Some(v) => Some(v.py().get_type::<PyInt>().call1((v,))?.extract::<i64>()?),
        None => None,
    };
    let ch_opt = match get_field("channel_count")? {
        Some(v) => Some(v.py().get_type::<PyInt>().call1((v,))?.extract::<i64>()?),
        None => None,
    };
    Ok(CaptureMetadata {
        captured_at_unix_s: ts_opt,
        input_device: clean_text(get_field("input_device")?)?,
        sample_rate: sr_opt,
        channel_mode: clean_text(get_field("channel_mode")?)?,
        channel_count: ch_opt,
    })
}

fn noise_ref_diagnostics_dict<'py>(
    py: Python<'py>,
    res: &NoiseReferenceAnalysis,
) -> PyResult<Bound<'py, PyDict>> {
    let metrics = PyDict::new(py);
    metrics.set_item("duration_s", res.metrics.duration_s)?;
    metrics.set_item("finite_fraction", res.metrics.finite_fraction)?;
    metrics.set_item("noise_rms_db", res.metrics.noise_rms_db)?;
    metrics.set_item(
        "conservative_noise_rms_db",
        res.metrics.conservative_noise_rms_db,
    )?;
    metrics.set_item("noise_peak_db", res.metrics.noise_peak_db)?;
    metrics.set_item("crest_factor_db", res.metrics.crest_factor_db)?;
    metrics.set_item("clipped_fraction", res.metrics.clipped_fraction)?;
    metrics.set_item("zero_fraction", res.metrics.zero_fraction)?;
    metrics.set_item("rms_spread_db", res.metrics.rms_spread_db)?;
    metrics.set_item("octave_stability_db", res.metrics.octave_stability_db)?;
    metrics.set_item("spectral_flux_db", res.metrics.spectral_flux_db)?;
    metrics.set_item(
        "vad_contamination_ratio",
        res.metrics.vad_contamination_ratio,
    )?;
    metrics.set_item("vad_contamination_p90", res.metrics.vad_contamination_p90)?;
    metrics.set_item("capture_age_s", res.metrics.capture_age_s)?;
    metrics.set_item(
        "identity_metadata_available",
        res.metrics.identity_metadata_available,
    )?;
    metrics.set_item(
        "in_capture_noise_frame_count",
        res.metrics.in_capture_noise_frame_count,
    )?;
    metrics.set_item(
        "in_capture_level_delta_db",
        res.metrics.in_capture_level_delta_db,
    )?;
    metrics.set_item(
        "spectral_shape_distance_db",
        res.metrics.spectral_shape_distance_db,
    )?;

    let out = PyDict::new(py);
    out.set_item("status", &res.status)?;
    out.set_item("quality_score", res.quality_score)?;
    out.set_item("usable", res.usable)?;
    out.set_item("conservative", res.conservative)?;
    out.set_item("reasons", res.reasons.clone())?;
    out.set_item("guidance", res.guidance.clone())?;
    out.set_item("metrics", metrics)?;
    Ok(out)
}

fn persistent_shape_to_py<'py>(
    py: Python<'py>,
    ev: &PersistentShapeEvidence,
    applied: Option<bool>,
) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    out.set_item("version", ev.version)?;
    out.set_item("supported", ev.supported)?;
    out.set_item("score", ev.score)?;
    out.set_item("reason", ev.reason)?;
    if let Some(flag) = applied {
        out.set_item("applied", flag)?;
    }
    Ok(out)
}

fn speech_features_to_py<'py>(
    py: Python<'py>,
    feats: &SpeechFeatures,
) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    out.set_item("frame_db", to_py_f64_array(py, &feats.frame_db)?)?;
    out.set_item(
        "active_frame_mask",
        to_py_bool_list(py, &feats.active_frame_mask)?,
    )?;
    out.set_item("intra_phrase_gaps_ms", &feats.intra_phrase_gaps_ms)?;
    out.set_item("active_duration_s", feats.active_duration_s)?;
    out.set_item("active_ratio", feats.active_ratio)?;
    out.set_item("vad_probability_used", feats.vad_probability_used)?;
    out.set_item("vad_active_frame_ratio", feats.vad_active_frame_ratio)?;
    out.set_item("short_term_lufs", feats.short_term_lufs)?;
    out.set_item("short_term_window_count", feats.short_term_window_count)?;
    out.set_item("short_term_lufs_source", feats.short_term_lufs_source)?;
    out.set_item("momentary_lufs", feats.momentary_lufs)?;
    out.set_item("active_loudness_spread_db", feats.active_loudness_spread_db)?;
    out.set_item("loudness_range_db", feats.loudness_range_db)?;
    out.set_item("loudness_window_count", feats.loudness_window_count)?;

    let bands = PyDict::new(py);
    bands.set_item("low", feats.band_energy_db.low)?;
    bands.set_item("body", feats.band_energy_db.body)?;
    bands.set_item("presence", feats.band_energy_db.presence)?;
    bands.set_item("sibilance", feats.band_energy_db.sibilance)?;
    out.set_item("band_energy_db", bands)?;
    out.set_item("sibilance_excess_db", feats.sibilance_excess_db)?;

    let ev = &feats.deesser_frame_evidence;
    let ev_dict = PyDict::new(py);
    ev_dict.set_item("available", ev.available)?;
    ev_dict.set_item("confidence", ev.confidence)?;
    ev_dict.set_item(
        "frame_probabilities",
        to_py_f64_array(py, &ev.frame_probabilities)?,
    )?;
    let rows_2d = to_py_f64_matrix(py, ev.frame_feature_rows_count, 6, &ev.frame_feature_rows)?;
    ev_dict.set_item("frame_feature_rows", rows_2d)?;
    let indices_i64: Vec<i64> = ev.frame_indices.iter().map(|&i| i as i64).collect();
    ev_dict.set_item("frame_indices", to_py_i64_array(py, &indices_i64)?)?;
    ev_dict.set_item("excess_p90_db", ev.excess_p90_db)?;
    ev_dict.set_item("temporal_contrast_db", ev.temporal_contrast_db)?;
    ev_dict.set_item("candidate_frame_ratio", ev.candidate_frame_ratio)?;
    ev_dict.set_item("candidate_snr_db", ev.candidate_snr_db)?;
    ev_dict.set_item("peak_hz", ev.peak_hz)?;
    if ev.available {
        if let Some(v) = ev.frame_probability_p90 {
            ev_dict.set_item("frame_probability_p90", v)?;
        }
        if let Some(v) = ev.frame_probability_top_mean {
            ev_dict.set_item("frame_probability_top_mean", v)?;
        }
        if let Some(v) = ev.temporal_score {
            ev_dict.set_item("temporal_score", v)?;
        }
        if let Some(v) = ev.absolute_hf_strength_p90 {
            ev_dict.set_item("absolute_hf_strength_p90", v)?;
        }
        if let Some(v) = ev.noise_reliability_p90 {
            ev_dict.set_item("noise_reliability_p90", v)?;
        }
        if let Some(ref spec) = ev.candidate_spectrum_db {
            ev_dict.set_item("candidate_spectrum_db", to_py_f64_array(py, spec)?)?;
        }
        if let Some(ref cf) = ev.candidate_freqs {
            ev_dict.set_item("candidate_freqs", to_py_f64_array(py, cf)?)?;
        }
    }
    ev_dict.set_item(
        "persistent_shape",
        persistent_shape_to_py(py, &ev.persistent_shape, None)?,
    )?;
    out.set_item("deesser_frame_evidence", ev_dict)?;
    Ok(out)
}

#[cfg(feature = "vad")]
fn run_native_offline_vad(
    py: Python<'_>,
    audio_f32: &[f32],
    sample_rate: i64,
    threshold: f64,
    pre_gain: f64,
) -> (Option<Vec<f64>>, &'static str) {
    let probs = py.detach(|| {
        super::offline_vad_probabilities(
            audio_f32,
            sample_rate,
            pre_gain,
            |_up, _down| Err::<Vec<f64>, ()>(()),
            |prepared, rate| {
                std::panic::catch_unwind(|| {
                    crate::audio::processor::silero_offline_probabilities(
                        prepared,
                        rate,
                        threshold as f32,
                    )
                })
                .map_err(drop)?
                .map_err(drop)
            },
        )
        .ok()
        .flatten()
    });
    match probs {
        Some(p) => (Some(p), "silero"),
        None => (None, "energy_fallback"),
    }
}

#[cfg(not(feature = "vad"))]
fn run_native_offline_vad(
    _py: Python<'_>,
    _audio_f32: &[f32],
    _sample_rate: i64,
    _threshold: f64,
    _pre_gain: f64,
) -> (Option<Vec<f64>>, &'static str) {
    (None, "energy_fallback")
}

fn call_offline_vad(
    py: Python<'_>,
    hook: Option<&Bound<'_, PyAny>>,
    audio_f64: &[f64],
    audio_f32: &[f32],
    sample_rate: i64,
    threshold: Option<f64>,
    pre_gain: Option<f64>,
) -> PyResult<(Option<Vec<f64>>, String)> {
    if let Some(cb) = hook {
        let arr = to_py_f64_array(py, audio_f64)?;
        let res = if let (Some(t), Some(g)) = (threshold, pre_gain) {
            let kwargs = PyDict::new(py);
            kwargs.set_item("threshold", t)?;
            kwargs.set_item("pre_gain", g)?;
            cb.call((arr, sample_rate), Some(&kwargs))?
        } else {
            cb.call1((arr, sample_rate))?
        };
        let tup = res.cast_into::<PyTuple>()?;
        let raw_probs = tup.get_item(0)?;
        let backend = tup.get_item(1)?.str()?.extract::<String>()?;
        let probs = if raw_probs.is_none() {
            None
        } else {
            Some(extract_f64_flat(&raw_probs)?)
        };
        Ok((probs, backend))
    } else {
        let (probs, backend) = run_native_offline_vad(
            py,
            audio_f32,
            sample_rate,
            threshold.unwrap_or(0.48),
            pre_gain.unwrap_or(1.0),
        );
        Ok((probs, backend.to_string()))
    }
}

fn py_native_simulate<'py>(
    py: Python<'py>,
    audio: &[f32],
    sample_rate: i64,
    eq_settings: &Bound<'py, PyDict>,
    chain_settings: &Bound<'py, PyDict>,
) -> PyResult<Bound<'py, PyDict>> {
    let flat = flatten_chain_settings(py, Some(chain_settings.as_any()))?;
    let bands = if eq_settings.contains("bands")? {
        let eq_cls = py.import("mic_eq.config")?.getattr("EQSettings")?;
        let payload = PyDict::new(py);
        for key in ["schema_version", "enabled", "bands", "layers"] {
            if let Some(val) = py_mapping_get(eq_settings.as_any(), key)? {
                payload.set_item(key, val)?;
            }
        }
        let typed = eq_cls.call_method1("from_dict", (payload,))?;
        let enabled: bool = typed.getattr("enabled")?.extract()?;
        let typed_bands = typed.getattr("bands")?;
        let mut band_tuples = Vec::with_capacity(defaults::EQ_NUM_BANDS);
        let native_bands = PyList::empty(py);
        let tone_dyn = PyList::empty(py);
        let mut has_tone_dyn = false;
        for item in typed_bands.try_iter()? {
            let b = item?;
            let freq: f64 = b.getattr("frequency_hz")?.extract()?;
            let gain: f64 = b.getattr("gain_db")?.extract()?;
            let q: f64 = b.getattr("q")?.extract()?;
            band_tuples.push((freq, gain, q));
            native_bands.append(b.call_method0("to_native")?)?;
            if b.getattr("dynamic_enabled")?.is_truthy()? {
                has_tone_dyn = true;
            }
            tone_dyn.append(b.call_method0("dynamic_to_native")?)?;
        }
        flat.set_item("eq_enabled", enabled)?;
        flat.set_item("eq_bands", native_bands)?;
        if has_tone_dyn {
            flat.set_item("eq_tone_dynamic_bands", tone_dyn)?;
        }
        let correction = typed.getattr("correction_bands")?;
        if !correction.is_none() && correction.is_truthy()? {
            let corr_native = PyList::empty(py);
            let corr_dyn = PyList::empty(py);
            let mut has_corr_dyn = false;
            for item in correction.try_iter()? {
                let b = item?;
                corr_native.append(b.call_method0("to_native")?)?;
                if b.getattr("dynamic_enabled")?.is_truthy()? {
                    has_corr_dyn = true;
                }
                corr_dyn.append(b.call_method0("dynamic_to_native")?)?;
            }
            flat.set_item("correction_bands", corr_native)?;
            if has_corr_dyn {
                flat.set_item("eq_correction_dynamic_bands", corr_dyn)?;
            }
        }
        band_tuples
    } else {
        let (b, eq_enabled) = band_array_eq_inputs(eq_settings.as_any())?;
        flat.set_item("eq_enabled", eq_enabled)?;
        b
    };

    let audio_arr = to_py_f32_array(py, audio)?;
    let result_any =
        simulate_auto_eq_chain(py, &audio_arr, sample_rate as f64, bands, Some(&flat))?;
    let dict = result_any.into_bound(py).cast_into::<PyDict>()?;
    dict.set_item("simulation_backend", "rust")?;
    dict.set_item("safety_authority", "authoritative")?;
    Ok(dict)
}

fn call_simulate<'py>(
    py: Python<'py>,
    hook: Option<&Bound<'py, PyAny>>,
    audio: &[f32],
    sample_rate: i64,
    eq_settings: &Bound<'py, PyDict>,
    chain_settings: &Bound<'py, PyDict>,
) -> PyResult<Bound<'py, PyDict>> {
    if let Some(cb) = hook {
        let arr = to_py_f32_array(py, audio)?;
        let res = cb.call1((arr, sample_rate, eq_settings, chain_settings))?;
        py_copy_dict(py, &res)
    } else {
        py_native_simulate(py, audio, sample_rate, eq_settings, chain_settings)
    }
}

fn extract_headroom_metrics_lenient(sim: &Bound<'_, PyDict>) -> PyResult<Option<HeadroomMetrics>> {
    let mut vals = [0.0_f64; 3];
    for (slot, name) in vals.iter_mut().zip(NATIVE_SAFETY_METRICS) {
        let Some(item) = sim.get_item(name)? else {
            return Ok(None);
        };
        match py_float(&item) {
            Ok(v) => *slot = v,
            Err(_) => return Ok(None),
        }
    }
    Ok(Some(HeadroomMetrics {
        pre_limiter_true_peak_headroom_db: vals[0],
        limiter_gain_reduction_db: vals[1],
        true_peak_limiter_gain_reduction_db: vals[2],
    }))
}

fn extract_headroom_metrics_strict(sim: &Bound<'_, PyDict>) -> PyResult<HeadroomMetrics> {
    let mut vals = [0.0_f64; 3];
    for (slot, name) in vals.iter_mut().zip(NATIVE_SAFETY_METRICS) {
        let item = sim
            .get_item(name)?
            .ok_or_else(|| PyValueError::new_err(format!("missing safety metric: {name}")))?;
        *slot = py_float(&item)?;
    }
    Ok(HeadroomMetrics {
        pre_limiter_true_peak_headroom_db: vals[0],
        limiter_gain_reduction_db: vals[1],
        true_peak_limiter_gain_reduction_db: vals[2],
    })
}

fn dict_f64_or(d: &Bound<'_, PyDict>, key: &str, default: f64) -> PyResult<f64> {
    match d.get_item(key)? {
        Some(v) if !v.is_none() => py_float(&v),
        _ => Ok(default),
    }
}

fn dict_bool_or(d: &Bound<'_, PyDict>, key: &str, default: bool) -> PyResult<bool> {
    match d.get_item(key)? {
        Some(v) => v.is_truthy(),
        None => Ok(default),
    }
}

fn py_bounded_score(
    py: Python<'_>,
    hook: Option<&Bound<'_, PyAny>>,
    components: &[(f64, f64)],
) -> PyResult<f64> {
    if let Some(cb) = hook {
        let list = PyList::empty(py);
        for &(val, weight) in components {
            list.append(PyTuple::new(py, [val, weight])?)?;
        }
        py_float(&cb.call1((list,))?)
    } else {
        Ok(bounded_quality_score(components))
    }
}

fn py_rms_db_hooked(
    py: Python<'_>,
    hook: Option<&Bound<'_, PyAny>>,
    audio: &[f64],
) -> PyResult<f64> {
    if let Some(cb) = hook {
        py_float(&cb.call1((to_py_f64_array(py, audio)?,))?)
    } else {
        Ok(rms_db(audio))
    }
}

fn py_peak_db_hooked(
    py: Python<'_>,
    hook: Option<&Bound<'_, PyAny>>,
    audio: &[f64],
) -> PyResult<f64> {
    if let Some(cb) = hook {
        py_float(&cb.call1((to_py_f64_array(py, audio)?,))?)
    } else {
        Ok(peak_db(audio))
    }
}

fn py_clipped_hooked(
    py: Python<'_>,
    hook: Option<&Bound<'_, PyAny>>,
    audio_f32: &[f32],
    sample_rate: i64,
) -> PyResult<bool> {
    if let Some(cb) = hook {
        cb.call1((to_py_f32_array(py, audio_f32)?, sample_rate))?
            .is_truthy()
    } else {
        Ok(raw_capture_is_clipped_f32(audio_f32, sample_rate))
    }
}

fn ensure_f32_array<'py>(py: Python<'py>, obj: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    let vals = extract_f32_flat(obj)?;
    to_py_f32_array(py, &vals)
}

fn build_simulation_eq_default<'py>(py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("band_freqs", defaults::EQ_DEFAULT_FREQUENCIES.to_vec())?;
    d.set_item("band_gains", vec![0.0_f64; defaults::EQ_NUM_BANDS])?;
    d.set_item("band_qs", vec![1.41_f64; defaults::EQ_NUM_BANDS])?;
    Ok(d)
}

#[pyfunction]
#[pyo3(
    name = "voice_setup_analyze",
    signature = (
        noise_audio,
        speech_audio,
        sample_rate,
        target_preset = "broadcast",
        *,
        vad_available = true,
        dynamics_intensity = "balanced",
        custom_target_p95_db = 3.5,
        custom_peak_cap_db = 8.0,
        target_lufs = None,
        limiter_settings = None,
        warmth_settings = None,
        noise_model = None,
        suppressor_strength = None,
        suppressor_enabled = None,
        incumbent_settings = None,
        raw_noise_audio = None,
        raw_speech_audio = None,
        input_cleanup_mode = "off",
        processing_mode = "normal",
        noise_metadata = None,
        speech_metadata = None,
        cancel_check = None,
        cancel_token = None,
        progress_callback = None,
        hooks = None,
        joint_workers = None,
        compressor_workers = None,
    )
)]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub(crate) fn py_voice_setup_analyze<'py>(
    py: Python<'py>,
    noise_audio: &Bound<'py, PyAny>,
    speech_audio: &Bound<'py, PyAny>,
    sample_rate: i64,
    target_preset: &str,
    vad_available: bool,
    dynamics_intensity: &str,
    custom_target_p95_db: f64,
    custom_peak_cap_db: f64,
    target_lufs: Option<f64>,
    limiter_settings: Option<&Bound<'py, PyAny>>,
    warmth_settings: Option<&Bound<'py, PyAny>>,
    noise_model: Option<&str>,
    suppressor_strength: Option<f64>,
    suppressor_enabled: Option<bool>,
    incumbent_settings: Option<&Bound<'py, PyAny>>,
    raw_noise_audio: Option<&Bound<'py, PyAny>>,
    raw_speech_audio: Option<&Bound<'py, PyAny>>,
    input_cleanup_mode: &str,
    processing_mode: &str,
    noise_metadata: Option<&Bound<'py, PyAny>>,
    speech_metadata: Option<&Bound<'py, PyAny>>,
    cancel_check: Option<&Bound<'py, PyAny>>,
    cancel_token: Option<&CancelToken>,
    progress_callback: Option<&Bound<'py, PyAny>>,
    hooks: Option<&Bound<'py, PyDict>>,
    joint_workers: Option<usize>,
    compressor_workers: Option<usize>,
) -> PyResult<Bound<'py, PyDict>> {
    catch_panic(|| {
        let eff_noise_model = noise_model.unwrap_or_else(|| defaults::NOISE_MODEL_DEFAULT.id());
        let eff_suppressor_strength =
            suppressor_strength.unwrap_or(defaults::RNNOISE_STRENGTH_DEFAULT);
        let eff_suppressor_enabled =
            suppressor_enabled.unwrap_or(defaults::RNNOISE_ENABLED_DEFAULT);

        let hk_vad = hook_opt(hooks, "analyze_offline_vad")?;
        let hk_noise_ref = hook_opt(hooks, "analyze_noise_reference")?;
        let hk_features = hook_opt(hooks, "_vad_masked_speech_features")?;
        let hk_spectrum = hook_opt(hooks, "analyze_voice_spectrum")?;
        let hk_smooth = hook_opt(hooks, "smooth_spectrum_perceptual")?;
        let hk_snr_weight = hook_opt(hooks, "snr_reliability_weight")?;
        let hk_score = hook_opt(hooks, "_bounded_quality_score")?;
        let hk_rms = hook_opt(hooks, "_rms_db")?;
        let hk_peak = hook_opt(hooks, "_peak_db")?;
        let hk_frame_rms = hook_opt(hooks, "_frame_rms_db")?;
        let hk_active_gain = hook_opt(hooks, "_active_speech_gain_db")?;
        let hk_clipped = hook_opt(hooks, "raw_capture_is_clipped")?;
        let hk_rec_gate = hook_opt(hooks, "_recommend_gate_settings")?;
        let hk_rec_deesser = hook_opt(hooks, "_recommend_deesser_settings")?;
        let hk_rec_comp = hook_opt(hooks, "_recommend_compressor_settings")?;
        let hk_auto_eq = hook_opt(hooks, "analyze_auto_eq")?;
        let hk_joint = hook_opt(hooks, "tune_gate_suppression_dynamics")?;
        let hk_cal_comp = hook_opt(hooks, "_calibrate_compressor_threshold")?;
        let hk_sim = hook_opt(hooks, "simulate_candidate_chain")?;
        let hk_fit_loudness = hook_opt(hooks, "_fit_loudness_to_headroom")?;
        let hk_comp_status = hook_opt(hooks, "_compressor_p95_target_status")?;
        let hk_norm_lim = hook_opt(hooks, "normalise_limiter_settings")?;
        let hk_norm_warmth = hook_opt(hooks, "normalise_warmth_settings")?;
        let hk_allowance_override = match hook_opt(hooks, "LIMITER_ALLOWANCE_DB")? {
            Some(v) => Some(py_float(&v)?),
            None => None,
        };

        let raw_cancel_check = cancel_check.filter(|c| !c.is_none());
        let token_cancel_cb: Option<Bound<'py, PyAny>> = match (raw_cancel_check, cancel_token) {
            (None, Some(token)) => Some(cancel_check_from_token(py, token)?),
            _ => None,
        };
        let effective_cancel_check = raw_cancel_check.or(token_cancel_cb.as_ref());
        let cancel_check = effective_cancel_check;

        check_cancel_py(py, cancel_check, cancel_token)?;
        emit_progress(progress_callback, "Measuring speech and room noise...", 5)?;

        if sample_rate != VOICE_SETUP_SAMPLE_RATE {
            return Err(PyValueError::new_err(
                "Voice setup analysis requires a 48000 Hz sample rate",
            ));
        }

        let effective_limiter = if let Some(cb) = hk_norm_lim.as_ref() {
            let arg = match limiter_settings {
                Some(v) => v.clone(),
                None => py.None().into_bound(py),
            };
            let res = cb.call1((arg,))?;
            if res.is_none() {
                return Err(PyValueError::new_err("limiter settings are incomplete"));
            }
            py_copy_dict(py, &res)?
        } else {
            normalise_settings_dict(
                py,
                limiter_settings,
                &LIMITER_KEYS,
                "limiter",
                default_limiter_dict,
            )?
            .ok_or_else(|| PyValueError::new_err("limiter settings are incomplete"))?
        };

        let effective_warmth = if let Some(cb) = hk_norm_warmth.as_ref() {
            let arg = match warmth_settings {
                Some(v) => v.clone(),
                None => py.None().into_bound(py),
            };
            let res = cb.call1((arg,))?;
            if res.is_none() {
                return Err(PyValueError::new_err("warmth settings are incomplete"));
            }
            py_copy_dict(py, &res)?
        } else {
            normalise_settings_dict(
                py,
                warmth_settings,
                &WARMTH_KEYS,
                "warmth",
                default_warmth_dict,
            )?
            .ok_or_else(|| PyValueError::new_err("warmth settings are incomplete"))?
        };

        let (ns, noise_arr) = flattened_f64(noise_audio)?;
        let (ss, speech_arr) = flattened_f64(speech_audio)?;
        if ns.len() != 1 || ss.len() != 1 {
            return Err(PyValueError::new_err(
                "setup captures must be mono one-dimensional arrays",
            ));
        }
        let raw_noise_parsed = match raw_noise_audio.filter(|v| !v.is_none()) {
            Some(v) => Some(flattened_f32(v)?),
            None => None,
        };
        let raw_speech_parsed = match raw_speech_audio.filter(|v| !v.is_none()) {
            Some(v) => Some(flattened_f32(v)?),
            None => None,
        };

        if let Some((ref rn_shape, ref rn_vec)) = raw_noise_parsed {
            if rn_shape.len() != 1 {
                return Err(PyValueError::new_err(
                    "raw setup captures must be mono one-dimensional arrays",
                ));
            }
            if rn_vec.len() != noise_arr.len() {
                return Err(PyValueError::new_err(
                    "raw and filtered setup captures must have matching lengths",
                ));
            }
            if rn_vec.is_empty() {
                return Err(PyValueError::new_err("raw setup captures are empty"));
            }
        }
        if let Some((ref rs_shape, ref rs_vec)) = raw_speech_parsed {
            if rs_shape.len() != 1 {
                return Err(PyValueError::new_err(
                    "raw setup captures must be mono one-dimensional arrays",
                ));
            }
            if rs_vec.len() != speech_arr.len() {
                return Err(PyValueError::new_err(
                    "raw and filtered setup captures must have matching lengths",
                ));
            }
            if rs_vec.is_empty() {
                return Err(PyValueError::new_err("raw setup captures are empty"));
            }
        }
        if let Some((_, ref rn_vec)) = raw_noise_parsed {
            if py_clipped_hooked(py, hk_clipped.as_ref(), rn_vec, sample_rate)? {
                return Err(PyValueError::new_err(
                    "raw setup captures are non-finite or clipped",
                ));
            }
        }
        if let Some((_, ref rs_vec)) = raw_speech_parsed {
            if py_clipped_hooked(py, hk_clipped.as_ref(), rs_vec, sample_rate)? {
                return Err(PyValueError::new_err(
                    "raw setup captures are non-finite or clipped",
                ));
            }
        }
        if !noise_arr.iter().all(|v| v.is_finite()) || !speech_arr.iter().all(|v| v.is_finite()) {
            return Err(PyValueError::new_err(
                "filtered setup captures are non-finite",
            ));
        }
        if noise_arr.len() < (sample_rate as f64 * NOISE_MIN_DURATION_S) as usize {
            return Err(PyValueError::new_err(
                "Room-noise capture was too short for setup.",
            ));
        }
        if speech_arr.len() < (sample_rate as f64 * SPEECH_MIN_DURATION_S) as usize {
            return Err(PyValueError::new_err(
                "Voice capture was too short for setup.",
            ));
        }

        let noise_rms_db = py_rms_db_hooked(py, hk_rms.as_ref(), &noise_arr)?;
        let noise_peak_db = py_peak_db_hooked(py, hk_peak.as_ref(), &noise_arr)?;
        let speech_rms_db = py_rms_db_hooked(py, hk_rms.as_ref(), &speech_arr)?;
        let speech_peak_db = py_peak_db_hooked(py, hk_peak.as_ref(), &speech_arr)?;

        let noise_f32: Vec<f32> = noise_arr.iter().map(|&v| v as f32).collect();
        let speech_f32: Vec<f32> = speech_arr.iter().map(|&v| v as f32).collect();

        let (vad_probs, vad_backend) = if vad_available {
            let res = call_offline_vad(
                py,
                hk_vad.as_ref(),
                &speech_arr,
                &speech_f32,
                sample_rate,
                None,
                None,
            )?;
            check_cancel_py(py, cancel_check, cancel_token)?;
            res
        } else {
            (None, "energy_fallback".to_string())
        };

        let (noise_vad_probs, noise_vad_backend) = if vad_available {
            let res = call_offline_vad(
                py,
                hk_vad.as_ref(),
                &noise_arr,
                &noise_f32,
                sample_rate,
                None,
                None,
            )?;
            check_cancel_py(py, cancel_check, cancel_token)?;
            res
        } else {
            (None, "energy_fallback".to_string())
        };

        // Noise reference analysis.
        let (
            nr_status,
            nr_quality_score,
            nr_reasons,
            nr_metrics_spread,
            nr_freqs,
            nr_cons_spec,
            nr_cons_rms_db,
            nr_has_in_capture,
            nr_diagnostics_dict,
        ): (
            String,
            f64,
            Vec<String>,
            Option<f64>,
            Vec<f64>,
            Vec<f64>,
            f64,
            bool,
            Bound<'py, PyDict>,
        ) = if let Some(cb) = hk_noise_ref.as_ref() {
            let kwargs = PyDict::new(py);
            kwargs.set_item(
                "noise_metadata",
                noise_metadata.map_or_else(|| py.None().into_bound(py), Clone::clone),
            )?;
            kwargs.set_item(
                "speech_metadata",
                speech_metadata.map_or_else(|| py.None().into_bound(py), Clone::clone),
            )?;
            kwargs.set_item(
                "noise_vad_probabilities",
                match noise_vad_probs.as_ref() {
                    Some(v) => to_py_f64_array(py, v)?,
                    None => py.None().into_bound(py),
                },
            )?;
            kwargs.set_item(
                "speech_vad_probabilities",
                match vad_probs.as_ref() {
                    Some(v) => to_py_f64_array(py, v)?,
                    None => py.None().into_bound(py),
                },
            )?;
            let obj = cb.call(
                (
                    to_py_f64_array(py, &noise_arr)?,
                    to_py_f64_array(py, &speech_arr)?,
                    sample_rate,
                ),
                Some(&kwargs),
            )?;
            let status: String = obj.getattr("status")?.extract()?;
            let quality_score = py_float(&obj.getattr("quality_score")?)?;
            let reasons: Vec<String> = obj.getattr("reasons")?.extract()?;
            let metrics = obj.getattr("metrics")?;
            let spread = match py_mapping_get(&metrics, "rms_spread_db")? {
                Some(v) if is_real_number_not_bool(&v)? => {
                    let f = py_float(&v)?;
                    f.is_finite().then_some(f)
                }
                _ => None,
            };
            let freqs = extract_f64_flat(&obj.getattr("frequencies")?)?;
            let cons_spec = extract_f64_flat(&obj.getattr("conservative_spectrum_db")?)?;
            let cons_rms = py_float(&obj.getattr("conservative_noise_rms_db")?)?;
            let has_in_cap = !obj.getattr("in_capture_spectrum_db")?.is_none();
            let diag = py_copy_dict(py, &obj.call_method0("diagnostics")?)?;
            (
                status,
                quality_score,
                reasons,
                spread,
                freqs,
                cons_spec,
                cons_rms,
                has_in_cap,
                diag,
            )
        } else {
            let nm = parse_capture_metadata_py(noise_metadata)?;
            let sm = parse_capture_metadata_py(speech_metadata)?;
            let res = py
                .detach(|| {
                    analyze_noise_reference(
                        &noise_arr,
                        Some(&speech_arr),
                        sample_rate,
                        &nm,
                        &sm,
                        noise_vad_probs.as_deref(),
                        vad_probs.as_deref(),
                    )
                })
                .map_err(PyValueError::new_err)?;
            let spread = res
                .metrics
                .rms_spread_db
                .is_finite()
                .then_some(res.metrics.rms_spread_db);
            let diag = noise_ref_diagnostics_dict(py, &res)?;
            (
                res.status,
                res.quality_score,
                res.reasons,
                spread,
                res.frequencies,
                res.conservative_spectrum_db,
                res.conservative_noise_rms_db,
                res.in_capture_spectrum_db.is_some(),
                diag,
            )
        };
        check_cancel_py(py, cancel_check, cancel_token)?;

        // Speech features.
        let (native_features, features_py_opt): (
            Option<SpeechFeatures>,
            Option<Bound<'py, PyDict>>,
        ) = if let Some(cb) = hk_features.as_ref() {
            let kwargs = PyDict::new(py);
            kwargs.set_item(
                "vad_probabilities",
                match vad_probs.as_ref() {
                    Some(v) => to_py_f64_array(py, v)?,
                    None => py.None().into_bound(py),
                },
            )?;
            kwargs.set_item("noise_audio", to_py_f64_array(py, &noise_arr)?)?;
            let obj = cb.call(
                (
                    to_py_f64_array(py, &speech_arr)?,
                    sample_rate,
                    nr_cons_rms_db,
                ),
                Some(&kwargs),
            )?;
            (None, Some(py_copy_dict(py, &obj)?))
        } else {
            let feats = py
                .detach(|| {
                    vad_masked_speech_features(
                        &speech_arr,
                        sample_rate,
                        nr_cons_rms_db,
                        vad_probs.as_deref(),
                        Some(&noise_arr),
                    )
                })
                .map_err(PyValueError::new_err)?;
            (Some(feats), None)
        };
        check_cancel_py(py, cancel_check, cancel_token)?;

        let (
            feat_frame_db,
            feat_active_mask,
            feat_intra_gaps,
            feat_active_duration_s,
            feat_active_ratio,
            feat_vad_prob_used,
            feat_vad_active_ratio,
            feat_short_term_lufs,
            feat_short_term_count,
            feat_short_term_source,
            feat_momentary_lufs,
            feat_spread_db,
            feat_loudness_range_db,
            feat_loudness_count,
            feat_sibilance_excess_db,
            feat_band_energy_dict,
            feat_deesser_ev_py,
        ): (
            Vec<f64>,
            Vec<bool>,
            Vec<f64>,
            f64,
            f64,
            bool,
            f64,
            f64,
            usize,
            String,
            f64,
            f64,
            f64,
            usize,
            f64,
            Bound<'py, PyDict>,
            Option<Bound<'py, PyAny>>,
        ) = if let Some(ref feats) = native_features {
            let bands = PyDict::new(py);
            bands.set_item("low", feats.band_energy_db.low)?;
            bands.set_item("body", feats.band_energy_db.body)?;
            bands.set_item("presence", feats.band_energy_db.presence)?;
            bands.set_item("sibilance", feats.band_energy_db.sibilance)?;
            (
                feats.frame_db.clone(),
                feats.active_frame_mask.clone(),
                feats.intra_phrase_gaps_ms.clone(),
                feats.active_duration_s,
                feats.active_ratio,
                feats.vad_probability_used,
                feats.vad_active_frame_ratio,
                feats.short_term_lufs,
                feats.short_term_window_count,
                feats.short_term_lufs_source.to_string(),
                feats.momentary_lufs,
                feats.active_loudness_spread_db,
                feats.loudness_range_db,
                feats.loudness_window_count,
                feats.sibilance_excess_db,
                bands,
                None,
            )
        } else {
            let fd = features_py_opt.as_ref().expect("features dict present");
            let frame_db = extract_f64_flat(
                &fd.get_item("frame_db")?
                    .ok_or_else(|| PyValueError::new_err("missing frame_db"))?,
            )?;
            let active_mask = extract_bool_flat(
                &fd.get_item("active_frame_mask")?
                    .ok_or_else(|| PyValueError::new_err("missing active_frame_mask"))?,
            )?;
            let intra_gaps: Vec<f64> = match fd.get_item("intra_phrase_gaps_ms")? {
                Some(v) if !v.is_none() => extract_f64_flat(&v)?,
                _ => Vec::new(),
            };
            let active_duration_s = dict_f64_or(fd, "active_duration_s", 0.0)?;
            let active_ratio = dict_f64_or(fd, "active_ratio", 0.0)?;
            let vad_prob_used = dict_bool_or(fd, "vad_probability_used", false)?;
            let vad_active_ratio = dict_f64_or(fd, "vad_active_frame_ratio", 0.0)?;
            let short_term_lufs = dict_f64_or(fd, "short_term_lufs", -120.0)?;
            let short_term_count: usize = fd
                .get_item("short_term_window_count")?
                .map(|v| v.extract())
                .transpose()?
                .unwrap_or(0);
            let short_term_source = fd
                .get_item("short_term_lufs_source")?
                .and_then(|v| v.extract::<String>().ok())
                .unwrap_or_else(|| "momentary_400ms_fallback".to_string());
            let momentary_lufs = dict_f64_or(fd, "momentary_lufs", short_term_lufs)?;
            let spread_db = dict_f64_or(fd, "active_loudness_spread_db", 0.0)?;
            let lra_db = dict_f64_or(fd, "loudness_range_db", spread_db)?;
            let loudness_count: usize = fd
                .get_item("loudness_window_count")?
                .map(|v| v.extract())
                .transpose()?
                .unwrap_or(0);
            let sib_ex = dict_f64_or(fd, "sibilance_excess_db", 0.0)?;
            let bands = match fd.get_item("band_energy_db")? {
                Some(b) => py_copy_dict(py, &b)?,
                None => PyDict::new(py),
            };
            let deesser_ev = fd.get_item("deesser_frame_evidence")?;
            (
                frame_db,
                active_mask,
                intra_gaps,
                active_duration_s,
                active_ratio,
                vad_prob_used,
                vad_active_ratio,
                short_term_lufs,
                short_term_count,
                short_term_source,
                momentary_lufs,
                spread_db,
                lra_db,
                loudness_count,
                sib_ex,
                bands,
                deesser_ev,
            )
        };

        let active_frame_values: Vec<f64> = feat_frame_db
            .iter()
            .zip(&feat_active_mask)
            .filter_map(|(&db, &active)| active.then_some(db))
            .collect();
        let active_slice = if active_frame_values.len() < 6 {
            feat_frame_db.as_slice()
        } else {
            active_frame_values.as_slice()
        };
        let speech_floor_db = np_percentile(active_slice, 20.0);
        let speech_body_db = np_percentile(active_slice, 60.0);
        let speech_frame_peak_db = np_percentile(active_slice, 95.0);
        let frame_dynamic_range_db = (speech_frame_peak_db - speech_floor_db).max(0.0);
        let speech_dynamic_range_db = feat_loudness_range_db;
        let speech_snr_db = speech_body_db - nr_cons_rms_db;

        // Voice spectrum analysis.
        let (
            spec_freqs,
            spec_median_db,
            spectral_confidence,
            noise_referenced_snr_db,
            used_single_spectrum_fallback,
            noise_reference_source,
        ): (Vec<f64>, Vec<f64>, f64, f64, bool, String) = if let Some(cb) = hk_spectrum.as_ref() {
            let kwargs = PyDict::new(py);
            kwargs.set_item(
                "vad_probabilities",
                match vad_probs.as_ref() {
                    Some(v) => to_py_f64_array(py, v)?,
                    None => py.None().into_bound(py),
                },
            )?;
            kwargs.set_item("noise_audio", to_py_f64_array(py, &noise_arr)?)?;
            kwargs.set_item(
                "noise_spectrum_override",
                PyTuple::new(
                    py,
                    [
                        to_py_f64_array(py, &nr_freqs)?,
                        to_py_f64_array(py, &nr_cons_spec)?,
                    ],
                )?,
            )?;
            kwargs.set_item("noise_reference_source_override", "validated_conservative")?;
            let obj = cb.call(
                (to_py_f64_array(py, &speech_arr)?, sample_rate),
                Some(&kwargs),
            )?;
            let freqs = extract_f64_flat(&obj.getattr("freqs")?)?;
            let med = extract_f64_flat(&obj.getattr("median_spectrum_db")?)?;
            let conf = py_float(&obj.getattr("residual_confidence")?)?;
            let snr = py_float(&obj.getattr("snr_db")?)?;
            let fallback = obj.getattr("used_single_spectrum_fallback")?.is_truthy()?;
            let src: String = obj.getattr("noise_reference_source")?.extract()?;
            (freqs, med, conf, snr, fallback, src)
        } else {
            let res: VoiceSpectrumResult = py
                .detach(|| {
                    analyze_voice_spectrum(
                        &speech_arr,
                        sample_rate as f64,
                        None,
                        vad_probs.as_deref(),
                        Some(&noise_arr),
                        Some((nr_freqs.as_slice(), nr_cons_spec.as_slice())),
                        Some("validated_conservative"),
                    )
                })
                .map_err(PyValueError::new_err)?;
            (
                res.freqs,
                res.median_spectrum_db,
                res.residual_confidence,
                res.snr_db,
                res.used_single_spectrum_fallback,
                res.noise_reference_source,
            )
        };
        check_cancel_py(py, cancel_check, cancel_token)?;

        let smoothed_spectrum = if let Some(cb) = hk_smooth.as_ref() {
            let obj = cb.call1((
                to_py_f64_array(py, &spec_freqs)?,
                to_py_f64_array(py, &spec_median_db)?,
            ))?;
            extract_f64_flat(&obj)?
        } else {
            py.detach(|| {
                smooth_spectrum_perceptual(
                    &spec_freqs,
                    &spec_median_db,
                    SmoothingStrength::Balanced,
                )
            })
            .map_err(PyValueError::new_err)?
        };
        check_cancel_py(py, cancel_check, cancel_token)?;

        let snr_confidence = if let Some(cb) = hk_snr_weight.as_ref() {
            py_float(&cb.call1((noise_referenced_snr_db,))?)?
        } else {
            snr_reliability_weight_scalar(noise_referenced_snr_db)
        };
        let active_duration_confidence = clamp(feat_active_duration_s / 3.0, 0.0, 1.0);
        let mut loudness_confidence = clamp(feat_loudness_count as f64 / 8.0, 0.0, 1.0);
        if feat_short_term_count == 0 {
            loudness_confidence *= 0.6;
        }
        let capture_confidence = py_bounded_score(
            py,
            hk_score.as_ref(),
            &[
                (spectral_confidence, 0.30),
                (snr_confidence, 0.22),
                (nr_quality_score, 0.23),
                (active_duration_confidence, 0.17),
                (loudness_confidence, 0.08),
            ],
        )?;
        let voice_reliable = noise_referenced_snr_db >= 6.0
            && feat_active_duration_s >= 2.0
            && !used_single_spectrum_fallback;
        let capture_reliable = voice_reliable && nr_status == "usable";
        let joint_withheld_for: Option<&str> = if nr_status == "questionable" {
            Some("questionable_noise_reference")
        } else {
            None
        };
        let noise_floor_unknown =
            nr_reasons.iter().any(|r| r == SILENT_REFERENCE_REASON) && !nr_has_in_capture;

        let (range_lo, range_hi) = gate_range_db_bounds();
        let mut incumbent_range_db = range_hi;
        if let Some(inc) = incumbent_settings.filter(|v| v.is_instance_of::<PyMapping>()) {
            if let Some(raw_gate) = py_mapping_get(inc, "gate")? {
                if raw_gate.is_instance_of::<PyMapping>() {
                    if let Some(raw_range) = py_mapping_get(&raw_gate, "range_db")? {
                        if is_real_number_not_bool(&raw_range)? {
                            let val = py_float(&raw_range)?;
                            if val.is_finite() {
                                incumbent_range_db = clamp(val, range_lo, range_hi);
                            }
                        }
                    }
                }
            }
        }

        let noise_frame_db = if let Some(cb) = hk_frame_rms.as_ref() {
            let obj = cb.call1((to_py_f64_array(py, &noise_arr)?, sample_rate))?;
            extract_f64_flat(&obj)?
        } else {
            frame_rms_db(&noise_arr, sample_rate)
        };
        let noise_p95_db = if noise_frame_db.is_empty() {
            nr_cons_rms_db
        } else {
            np_percentile(&noise_frame_db, 95.0)
        };

        let mut gate_settings: Bound<'py, PyDict> = if let Some(cb) = hk_rec_gate.as_ref() {
            let kwargs = PyDict::new(py);
            kwargs.set_item("vad_available", vad_available)?;
            kwargs.set_item("noise_rms_db", nr_cons_rms_db)?;
            kwargs.set_item("speech_floor_db", speech_floor_db)?;
            kwargs.set_item("speech_body_db", speech_body_db)?;
            kwargs.set_item("speech_snr_db", speech_snr_db)?;
            kwargs.set_item("speech_dynamic_range_db", speech_dynamic_range_db)?;
            kwargs.set_item("range_db", incumbent_range_db)?;
            kwargs.set_item("noise_p95_db", noise_p95_db)?;
            kwargs.set_item("noise_rms_spread_db", nr_metrics_spread)?;
            kwargs.set_item("intra_phrase_gaps_ms", &feat_intra_gaps)?;
            py_copy_dict(py, &cb.call((), Some(&kwargs))?)?
        } else {
            let rec = recommend_gate_settings(&GateRecommendationInput {
                vad_available,
                noise_rms_db: nr_cons_rms_db,
                speech_floor_db,
                speech_body_db,
                speech_snr_db,
                speech_dynamic_range_db,
                range_db: incumbent_range_db,
                noise_p95_db: Some(noise_p95_db),
                noise_rms_spread_db: nr_metrics_spread,
                intra_phrase_gaps_ms: Some(&feat_intra_gaps),
            });
            let d = PyDict::new(py);
            d.set_item("enabled", rec.enabled)?;
            d.set_item("threshold_db", rec.threshold_db)?;
            d.set_item("attack_ms", rec.attack_ms)?;
            d.set_item("release_ms", rec.release_ms)?;
            d.set_item("range_db", rec.range_db)?;
            d.set_item("gate_mode", rec.gate_mode)?;
            d.set_item("vad_threshold", rec.vad_threshold)?;
            d.set_item("vad_hold_time_ms", rec.vad_hold_time_ms)?;
            d.set_item("vad_pre_gain", rec.vad_pre_gain)?;
            d.set_item("auto_threshold_enabled", rec.auto_threshold_enabled)?;
            d.set_item("gate_margin_db", rec.gate_margin_db)?;
            d
        };

        let gate_vad_threshold = dict_f64_or(&gate_settings, "vad_threshold", 0.48)?;
        let gate_vad_pre_gain = dict_f64_or(&gate_settings, "vad_pre_gain", 1.0)?;

        let mut joint_vad_probs = vad_probs.clone();
        let mut joint_noise_vad_probs = noise_vad_probs.clone();
        let mut joint_vad_backend = vad_backend.clone();
        let mut joint_noise_vad_backend = noise_vad_backend.clone();
        if joint_withheld_for.is_none() && vad_available && gate_vad_pre_gain != 1.0 {
            let (jv, jvb) = call_offline_vad(
                py,
                hk_vad.as_ref(),
                &speech_arr,
                &speech_f32,
                sample_rate,
                Some(gate_vad_threshold),
                Some(gate_vad_pre_gain),
            )?;
            let (jnv, jnvb) = call_offline_vad(
                py,
                hk_vad.as_ref(),
                &noise_arr,
                &noise_f32,
                sample_rate,
                Some(gate_vad_threshold),
                Some(gate_vad_pre_gain),
            )?;
            check_cancel_py(py, cancel_check, cancel_token)?;
            joint_vad_probs = jv;
            joint_vad_backend = jvb;
            joint_noise_vad_probs = jnv;
            joint_noise_vad_backend = jnvb;
        }

        // De-esser recommendation.
        let (deesser_settings, deesser_diag): (Bound<'py, PyDict>, Bound<'py, PyDict>) =
            if let Some(cb) = hk_rec_deesser.as_ref() {
                let kwargs = PyDict::new(py);
                kwargs.set_item("freqs", to_py_f64_array(py, &spec_freqs)?)?;
                kwargs.set_item("spectrum_db", to_py_f64_array(py, &smoothed_spectrum)?)?;
                kwargs.set_item("capture_confidence", capture_confidence)?;
                kwargs.set_item("noise_reference_quality", nr_quality_score)?;
                kwargs.set_item("noise_reference_status", &nr_status)?;
                kwargs.set_item("robust_sibilance_excess_db", feat_sibilance_excess_db)?;
                let ev_obj = if let Some(ref ev) = feat_deesser_ev_py {
                    ev.clone()
                } else if let Some(ref feats) = native_features {
                    speech_features_to_py(py, feats)?
                        .get_item("deesser_frame_evidence")?
                        .unwrap_or_else(|| py.None().into_bound(py))
                } else {
                    py.None().into_bound(py)
                };
                kwargs.set_item("frame_evidence", ev_obj)?;
                let tup = cb.call((), Some(&kwargs))?.cast_into::<PyTuple>()?;
                (
                    py_copy_dict(py, &tup.get_item(0)?)?,
                    py_copy_dict(py, &tup.get_item(1)?)?,
                )
            } else if let Some(ref feats) = native_features {
                let ev_input = DeesserEvidenceInput::from_extracted(&feats.deesser_frame_evidence);
                let (s, d) = recommend_deesser_settings(
                    &spec_freqs,
                    &smoothed_spectrum,
                    capture_confidence,
                    nr_quality_score,
                    &nr_status,
                    Some(feat_sibilance_excess_db),
                    Some(&ev_input),
                    None,
                );
                let sd = PyDict::new(py);
                sd.set_item("enabled", s.enabled)?;
                sd.set_item("auto_enabled", s.auto_enabled)?;
                sd.set_item("auto_amount", s.auto_amount)?;
                sd.set_item("low_cut_hz", s.low_cut_hz)?;
                sd.set_item("high_cut_hz", s.high_cut_hz)?;
                sd.set_item("threshold_db", s.threshold_db)?;
                sd.set_item("ratio", s.ratio)?;
                sd.set_item("attack_ms", s.attack_ms)?;
                sd.set_item("release_ms", s.release_ms)?;
                sd.set_item("max_reduction_db", s.max_reduction_db)?;

                let dd = PyDict::new(py);
                dd.set_item("enabled", d.enabled)?;
                dd.set_item("sibilance_excess_db", d.sibilance_excess_db)?;
                dd.set_item("peak_hz", d.peak_hz)?;
                dd.set_item("frame_evidence_available", d.frame_evidence_available)?;
                dd.set_item("frame_evidence_confidence", d.frame_evidence_confidence)?;
                dd.set_item("detection_probability", d.detection_probability)?;
                dd.set_item(
                    "enable_probability_threshold",
                    d.enable_probability_threshold,
                )?;
                dd.set_item("model_version", d.model_version)?;
                let cf = PyDict::new(py);
                for (name, val) in d.clip_features {
                    cf.set_item(name, val)?;
                }
                dd.set_item("clip_features", cf)?;
                dd.set_item("invalid_evidence", d.invalid_evidence)?;
                dd.set_item(
                    "persistent_shape",
                    persistent_shape_to_py(
                        py,
                        &feats.deesser_frame_evidence.persistent_shape,
                        Some(d.persistent_shape_applied),
                    )?,
                )?;
                dd.set_item("temporal_contrast_db", d.temporal_contrast_db)?;
                dd.set_item("candidate_frame_ratio", d.candidate_frame_ratio)?;
                dd.set_item("candidate_snr_db", d.candidate_snr_db)?;
                (sd, dd)
            } else {
                let ev_obj = feat_deesser_ev_py
                    .as_ref()
                    .map_or_else(|| py.None().into_bound(py), Clone::clone);
                let spec_freqs_py = to_py_f64_array(py, &spec_freqs)?;
                let smoothed_py = to_py_f64_array(py, &smoothed_spectrum)?;
                let tup = super::voice_setup_features::py_voice_setup_recommend_deesser(
                    py,
                    &spec_freqs_py,
                    &smoothed_py,
                    capture_confidence,
                    nr_quality_score,
                    &nr_status,
                    Some(feat_sibilance_excess_db),
                    Some(&ev_obj),
                    None,
                )?;
                (tup.0, tup.1)
            };

        // Compressor recommendation.
        let (mut compressor_settings, compressor_diag): (Bound<'py, PyDict>, Bound<'py, PyDict>) =
            if let Some(cb) = hk_rec_comp.as_ref() {
                let kwargs = PyDict::new(py);
                kwargs.set_item("speech_body_db", speech_body_db)?;
                kwargs.set_item("speech_loudness_lufs", feat_short_term_lufs)?;
                kwargs.set_item("loudness_range_db", speech_dynamic_range_db)?;
                kwargs.set_item("speech_snr_db", speech_snr_db)?;
                kwargs.set_item("capture_confidence", capture_confidence)?;
                kwargs.set_item("dynamics_intensity", dynamics_intensity)?;
                kwargs.set_item("custom_target_p95_db", custom_target_p95_db)?;
                kwargs.set_item("custom_peak_cap_db", custom_peak_cap_db)?;
                kwargs.set_item("target_lufs", target_lufs)?;
                kwargs.set_item("capture_reliable", capture_reliable)?;
                kwargs.set_item("speech_peak_db", speech_peak_db)?;
                let tup = cb.call((), Some(&kwargs))?.cast_into::<PyTuple>()?;
                (
                    py_copy_dict(py, &tup.get_item(0)?)?,
                    py_copy_dict(py, &tup.get_item(1)?)?,
                )
            } else {
                let (s, d) = recommend_compressor_settings(&CompressorRecommendationInput {
                    speech_body_db,
                    speech_loudness_lufs: feat_short_term_lufs,
                    loudness_range_db: speech_dynamic_range_db,
                    speech_snr_db,
                    capture_confidence,
                    dynamics_intensity,
                    custom_target_p95_db,
                    custom_peak_cap_db,
                    target_lufs,
                    capture_reliable,
                    speech_peak_db: Some(speech_peak_db),
                });
                let sd = PyDict::new(py);
                sd.set_item("enabled", s.enabled)?;
                sd.set_item("threshold_db", s.threshold_db)?;
                sd.set_item("ratio", s.ratio)?;
                sd.set_item("attack_ms", s.attack_ms)?;
                sd.set_item("release_ms", s.release_ms)?;
                sd.set_item("makeup_gain_db", s.makeup_gain_db)?;
                sd.set_item("adaptive_release", s.adaptive_release)?;
                sd.set_item("base_release_ms", s.base_release_ms)?;
                sd.set_item("auto_makeup_enabled", s.auto_makeup_enabled)?;
                sd.set_item("target_lufs", s.target_lufs)?;
                sd.set_item("sidechain_highpass_enabled", s.sidechain_highpass_enabled)?;
                sd.set_item("measured_short_term_lufs", s.measured_short_term_lufs)?;
                sd.set_item("measured_loudness_range_db", s.measured_loudness_range_db)?;
                sd.set_item("dynamics_intensity", s.dynamics_intensity)?;
                sd.set_item("target_p95_reduction_db", s.target_p95_reduction_db)?;
                sd.set_item("peak_reduction_cap_db", s.peak_reduction_cap_db)?;

                let dd = PyDict::new(py);
                dd.set_item("auto_makeup_enabled", d.auto_makeup_enabled)?;
                dd.set_item("target_lufs", d.target_lufs)?;
                dd.set_item("dynamics_intensity", d.dynamics_intensity)?;
                dd.set_item("target_p95_reduction_db", d.target_p95_reduction_db)?;
                dd.set_item("target_median_reduction_db", d.target_median_reduction_db)?;
                dd.set_item("peak_reduction_cap_db", d.peak_reduction_cap_db)?;
                (sd, dd)
            };
        compressor_settings.set_item(
            "noise_reference_reliability",
            np_clip_nan(nr_quality_score, 0.0, 1.0),
        )?;

        // Auto-EQ step.
        emit_progress(progress_callback, "Fitting voice EQ...", 20)?;
        let eq_chain_settings = PyDict::new(py);
        eq_chain_settings.set_item("deesser", &deesser_settings)?;
        let eq_comp_off = PyDict::new(py);
        eq_comp_off.set_item("enabled", false)?;
        eq_chain_settings.set_item("compressor", eq_comp_off)?;
        eq_chain_settings.set_item("limiter", effective_limiter.copy()?)?;

        let mut eq_settings: Option<Bound<'py, PyDict>> = None;
        let mut eq_error: Option<String> = None;

        let auto_eq_res: PyResult<Bound<'py, PyDict>> = (|| {
            if let Some(cb) = hk_auto_eq.as_ref() {
                let kwargs = PyDict::new(py);
                kwargs.set_item(
                    "vad_probabilities",
                    match vad_probs.as_ref() {
                        Some(v) => to_py_f64_array(py, v)?,
                        None => py.None().into_bound(py),
                    },
                )?;
                kwargs.set_item("noise_audio", to_py_f64_array(py, &noise_arr)?)?;
                kwargs.set_item(
                    "noise_spectrum_override",
                    PyTuple::new(
                        py,
                        [
                            to_py_f64_array(py, &nr_freqs)?,
                            to_py_f64_array(py, &nr_cons_spec)?,
                        ],
                    )?,
                )?;
                kwargs.set_item("noise_reference_quality", nr_quality_score)?;
                kwargs.set_item("noise_reference_status", &nr_status)?;
                kwargs.set_item("noise_reference_reasons", nr_reasons.clone())?;
                kwargs.set_item("chain_settings", &eq_chain_settings)?;
                kwargs.set_item(
                    "cancel_check",
                    cancel_check.map_or_else(|| py.None().into_bound(py), Clone::clone),
                )?;
                let tup = cb
                    .call(
                        (
                            to_py_f64_array(py, &speech_arr)?,
                            sample_rate,
                            target_preset,
                        ),
                        Some(&kwargs),
                    )?
                    .cast_into::<PyTuple>()?;
                py_copy_dict(py, &tup.get_item(0)?)
            } else {
                let band_targets: Option<Bound<'py, PyAny>> =
                    if BUILTIN_TARGET_PRESETS.contains(&target_preset) {
                        None
                    } else {
                        let curves = py.import("mic_eq.config")?.getattr("TARGET_CURVES")?;
                        if curves.contains(target_preset)? {
                            Some(curves.get_item(target_preset)?.getattr("band_targets")?)
                        } else {
                            None
                        }
                    };
                let headroom_cb = py
                    .import("mic_eq.analysis.auto_eq_parts.headroom")?
                    .getattr("apply_headroom_validation")?;
                let vad_arg = vad_probs
                    .as_ref()
                    .map(|v| to_py_f64_array(py, v))
                    .transpose()?;
                let noise_arg = to_py_f64_array(py, &noise_arr)?;
                let noise_override = PyTuple::new(
                    py,
                    [
                        to_py_f64_array(py, &nr_freqs)?,
                        to_py_f64_array(py, &nr_cons_spec)?,
                    ],
                )?
                .into_any();
                let reasons_py = PyList::new(py, &nr_reasons)?.into_any();
                let rate_obj = sample_rate.into_pyobject(py)?.into_any();
                let speech_py = to_py_f64_array(py, &speech_arr)?;
                let tup = auto_eq_analyze(
                    py,
                    &speech_py,
                    &rate_obj,
                    target_preset,
                    "adaptive",
                    "conservative",
                    band_targets.as_ref(),
                    Some(eq_chain_settings.as_any()),
                    None,
                    None,
                    None,
                    vad_arg.as_ref(),
                    Some(&noise_arg),
                    Some(&noise_override),
                    nr_quality_score,
                    &nr_status,
                    Some(&reasons_py),
                    "voice_safe",
                    raw_cancel_check,
                    cancel_token,
                    Some(&headroom_cb),
                    None,
                    None,
                    None,
                    None,
                )?;
                py_copy_dict(py, &tup.get_item(0)?)
            }
        })();

        match auto_eq_res {
            Ok(d) => eq_settings = Some(d),
            Err(err) => {
                if is_analysis_cancelled(py, &err) {
                    return Err(err);
                }
                eq_error = Some(py_err_message(py, &err));
            }
        }

        let incumbent_payload = match incumbent_settings {
            Some(inc) if inc.is_instance_of::<PyMapping>() => Some(py_copy_dict(py, inc)?),
            _ => None,
        };
        let incumbent_eq = match incumbent_payload.as_ref() {
            Some(p) => p.get_item("eq")?.filter(|v| !v.is_none()),
            None => None,
        };
        let incumbent_gate = match incumbent_payload.as_ref() {
            Some(p) => p
                .get_item("gate")?
                .filter(|v| v.is_truthy().unwrap_or(false)),
            None => None,
        };
        let incumbent_suppressor = match incumbent_payload.as_ref() {
            Some(p) => match p
                .get_item("suppressor")?
                .filter(|v| v.is_truthy().unwrap_or(false))
            {
                Some(s) => Some(s),
                None => p
                    .get_item("rnnoise")?
                    .filter(|v| v.is_truthy().unwrap_or(false)),
            },
            None => None,
        };

        let simulation_eq_settings = match eq_settings.as_ref() {
            Some(eq) => eq.clone(),
            None => build_simulation_eq_default(py)?,
        };

        let target_p95_db = dict_f64_or(&compressor_diag, "target_p95_reduction_db", 3.5)?;
        let target_median_db = dict_f64_or(&compressor_diag, "target_median_reduction_db", 1.4)?;
        let peak_cap_db = dict_f64_or(&compressor_diag, "peak_reduction_cap_db", 8.0)?;

        let mut compressor_calibration = PyDict::new(py);
        compressor_calibration.set_item("backend", "unavailable")?;
        compressor_calibration.set_item("target_gain_reduction_db", target_p95_db)?;
        compressor_calibration.set_item("measured_gain_reduction_db", py.None())?;
        compressor_calibration.set_item("target_p95_gain_reduction_db", target_p95_db)?;
        compressor_calibration.set_item("measured_p95_gain_reduction_db", py.None())?;
        compressor_calibration.set_item(
            "target_p95_tolerance_db",
            COMPRESSOR_P95_TARGET_TOLERANCE_DB,
        )?;
        compressor_calibration.set_item("target_p95_met", false)?;
        compressor_calibration.set_item("iterations", 0)?;

        check_cancel_py(py, cancel_check, cancel_token)?;

        // Joint tuning step.
        if joint_withheld_for.is_none() {
            emit_progress(
                progress_callback,
                "Tuning noise suppression and gate...",
                25,
            )?;
        }
        let default_sup = PyDict::new(py);
        default_sup.set_item("enabled", eff_suppressor_enabled)?;
        default_sup.set_item("strength", eff_suppressor_strength)?;
        default_sup.set_item("model", eff_noise_model)?;

        let joint_incumbent = PyDict::new(py);
        joint_incumbent.set_item(
            "gate",
            incumbent_gate
                .as_ref()
                .map_or_else(|| gate_settings.clone().into_any(), Clone::clone),
        )?;
        joint_incumbent.set_item(
            "suppressor",
            incumbent_suppressor
                .as_ref()
                .map_or_else(|| default_sup.clone().into_any(), Clone::clone),
        )?;

        let joint_tuning: Bound<'py, PyDict> = if let Some(cb) = hk_joint.as_ref() {
            let kwargs = PyDict::new(py);
            kwargs.set_item(
                "vad_probabilities",
                match joint_vad_probs.as_ref() {
                    Some(v) => to_py_f64_array(py, v)?,
                    None => py.None().into_bound(py),
                },
            )?;
            kwargs.set_item(
                "noise_vad_probabilities",
                match joint_noise_vad_probs.as_ref() {
                    Some(v) => to_py_f64_array(py, v)?,
                    None => py.None().into_bound(py),
                },
            )?;
            kwargs.set_item("noise_model", eff_noise_model)?;
            kwargs.set_item("suppressor_strength", eff_suppressor_strength)?;
            kwargs.set_item("suppressor_enabled", eff_suppressor_enabled)?;
            kwargs.set_item("incumbent_settings", &joint_incumbent)?;
            kwargs.set_item("withheld_for", joint_withheld_for)?;
            kwargs.set_item(
                "cancel_check",
                cancel_check.map_or_else(|| py.None().into_bound(py), Clone::clone),
            )?;
            kwargs.set_item(
                "progress_callback",
                progress_callback.map_or_else(|| py.None().into_bound(py), Clone::clone),
            )?;
            let res = cb.call(
                (
                    to_py_f64_array(py, &noise_arr)?,
                    to_py_f64_array(py, &speech_arr)?,
                    sample_rate,
                    &gate_settings,
                    &compressor_settings,
                    &simulation_eq_settings,
                    &deesser_settings,
                    &effective_limiter,
                ),
                Some(&kwargs),
            )?;
            py_copy_dict(py, &res)?
        } else {
            let vad_arg = joint_vad_probs
                .as_ref()
                .map(|v| to_py_f64_array(py, v))
                .transpose()?;
            let noise_vad_arg = joint_noise_vad_probs
                .as_ref()
                .map(|v| to_py_f64_array(py, v))
                .transpose()?;
            let noise_arr_py = to_py_f64_array(py, &noise_arr)?;
            let speech_arr_py = to_py_f64_array(py, &speech_arr)?;
            let res = py_tune_gate_suppression_dynamics(
                py,
                &noise_arr_py,
                &speech_arr_py,
                sample_rate as usize,
                gate_settings.as_any(),
                compressor_settings.as_any(),
                simulation_eq_settings.as_any(),
                deesser_settings.as_any(),
                effective_limiter.as_any(),
                vad_arg.as_ref(),
                noise_vad_arg.as_ref(),
                eff_noise_model,
                eff_suppressor_strength,
                eff_suppressor_enabled,
                Some(joint_incumbent.as_any()),
                None,
                cancel_check,
                super::joint_tuning::DEFAULT_MAX_SUPPRESSOR_LATENCY_MS,
                progress_callback,
                joint_withheld_for,
                None,
                None,
                None,
                None,
                true,
                None,
                None,
                None,
                false,
                joint_workers,
            )?;
            res.into_bound(py)
        };

        let suppressor_settings: Bound<'py, PyDict>;
        if dict_bool_or(&joint_tuning, "apply_recommended", false)? {
            if let Some(gs) = joint_tuning
                .get_item("gate_settings")?
                .filter(|v| v.is_truthy().unwrap_or(false))
            {
                gate_settings = py_copy_dict(py, &gs)?;
            }
            suppressor_settings = match joint_tuning
                .get_item("suppressor_settings")?
                .filter(|v| v.is_truthy().unwrap_or(false))
            {
                Some(ss) => py_copy_dict(py, &ss)?,
                None => default_sup.clone(),
            };
        } else {
            let fallback_gate = if joint_withheld_for.is_some() {
                default_gate_dict(py)?
            } else {
                gate_settings.clone()
            };
            gate_settings = match incumbent_gate.as_ref() {
                Some(ig) => py_copy_dict(py, ig)?,
                None => fallback_gate,
            };
            suppressor_settings = match incumbent_suppressor.as_ref() {
                Some(isup) => py_copy_dict(py, isup)?,
                None => default_sup.clone(),
            };
        }

        // Convert legacy Auto-EQ arrays into typed correction/tone layers when available.
        let mut full_chain_eq_settings: Option<Bound<'py, PyDict>> =
            Some(simulation_eq_settings.clone());
        let mut full_chain_eq_error: Option<String> = None;
        if let Some(ref eq) = eq_settings {
            if !eq.contains("bands")? {
                let build_res: PyResult<Bound<'py, PyDict>> = (|| {
                    let cfg_mod = py.import("mic_eq.config")?;
                    let eq_cls = cfg_mod.getattr("EQSettings")?;
                    let current_eq = match incumbent_eq.as_ref() {
                        Some(ie) => {
                            let payload = PyDict::new(py);
                            for key in ["schema_version", "enabled", "bands", "layers"] {
                                if let Some(val) = py_mapping_get(ie, key)? {
                                    payload.set_item(key, val)?;
                                }
                            }
                            eq_cls.call_method1("from_dict", (payload,))?
                        }
                        None => eq_cls.call0()?,
                    };
                    let builder = cfg_mod.getattr("build_eq_candidate_settings")?;
                    let kwargs = PyDict::new(py);
                    kwargs.set_item("layer", "correction")?;
                    kwargs.set_item("enabled", dict_bool_or(eq, "enabled", true)?)?;
                    kwargs.set_item(
                        "dynamic_mud_proposal",
                        eq.get_item("dynamic_mud_proposal")?
                            .unwrap_or_else(|| py.None().into_bound(py)),
                    )?;
                    let built = builder.call(
                        (
                            current_eq,
                            eq.get_item("band_freqs")?
                                .ok_or_else(|| PyValueError::new_err("missing band_freqs"))?,
                            eq.get_item("band_gains")?
                                .ok_or_else(|| PyValueError::new_err("missing band_gains"))?,
                            eq.get_item("band_qs")?
                                .ok_or_else(|| PyValueError::new_err("missing band_qs"))?,
                        ),
                        Some(&kwargs),
                    )?;
                    py_copy_dict(py, &built.call_method0("to_dict")?)
                })();
                match build_res {
                    Ok(d) => full_chain_eq_settings = Some(d),
                    Err(err) => {
                        let type_name = err
                            .get_type(py)
                            .name()
                            .map(|s| s.to_string_lossy().into_owned())
                            .unwrap_or_else(|_| "Error".to_string());
                        full_chain_eq_settings = None;
                        full_chain_eq_error =
                            Some(format!("{type_name}: {}", py_err_message(py, &err)));
                    }
                }
            }
        }

        let full_chain_raw_available = raw_noise_parsed.is_some() && raw_speech_parsed.is_some();
        let full_chain_speech_f32: Vec<f32> = if let Some((_, ref rs)) = raw_speech_parsed {
            rs.clone()
        } else {
            speech_f32.clone()
        };

        let full_chain_settings = PyDict::new(py);
        full_chain_settings.set_item("gate", gate_settings.copy()?)?;
        full_chain_settings.set_item("rnnoise", suppressor_settings.copy()?)?;
        full_chain_settings.set_item("deesser", deesser_settings.copy()?)?;
        full_chain_settings.set_item("compressor", compressor_settings.copy()?)?;
        full_chain_settings.set_item("warmth", effective_warmth.copy()?)?;
        full_chain_settings.set_item("limiter", effective_limiter.copy()?)?;
        full_chain_settings.set_item("full_chain", true)?;
        full_chain_settings.set_item("input_pre_filtered", !full_chain_raw_available)?;
        full_chain_settings.set_item("input_cleanup_mode", input_cleanup_mode)?;
        full_chain_settings.set_item("processing_mode", processing_mode)?;
        full_chain_settings.set_item("vad_available", vad_available)?;
        full_chain_settings.set_item("return_output_audio", true)?;

        // Compressor calibration on selected frontend render.
        if eq_settings.is_some() {
            if let Some(ref fc_eq) = full_chain_eq_settings {
                check_cancel_py(py, cancel_check, cancel_token)?;
                emit_progress(
                    progress_callback,
                    "Preparing selected input processing for compression...",
                    55,
                )?;
                let frontend_eq = fc_eq.copy()?;
                frontend_eq.set_item("enabled", false)?;
                let frontend_chain = full_chain_settings.copy()?;
                let d_off = PyDict::new(py);
                d_off.set_item("enabled", false)?;
                let c_off = compressor_settings.copy()?;
                c_off.set_item("enabled", false)?;
                let w_off = PyDict::new(py);
                w_off.set_item("enabled", false)?;
                let l_off = PyDict::new(py);
                l_off.set_item("enabled", false)?;
                frontend_chain.set_item("deesser", d_off)?;
                frontend_chain.set_item("compressor", c_off)?;
                frontend_chain.set_item("warmth", w_off)?;
                frontend_chain.set_item("limiter", l_off)?;
                frontend_chain.set_item("return_auto_makeup_activity", true)?;

                let frontend = call_simulate(
                    py,
                    hk_sim.as_ref(),
                    &full_chain_speech_f32,
                    sample_rate,
                    &frontend_eq,
                    &frontend_chain,
                )?;
                let front_audio_obj = frontend.get_item("output_audio")?.ok_or_else(|| {
                    PyValueError::new_err("frontend simulation missing output_audio")
                })?;
                let front_audio_f32 = ensure_f32_array(py, &front_audio_obj)?;
                let front_activity =
                    frontend.get_item("auto_makeup_activity")?.ok_or_else(|| {
                        PyValueError::new_err("frontend simulation missing auto_makeup_activity")
                    })?;

                if let Some(cb) = hk_cal_comp.as_ref() {
                    let kwargs = PyDict::new(py);
                    kwargs.set_item("speech_audio", &front_audio_f32)?;
                    kwargs.set_item("sample_rate", sample_rate)?;
                    kwargs.set_item("eq_settings", fc_eq)?;
                    kwargs.set_item("deesser_settings", &deesser_settings)?;
                    kwargs.set_item("compressor_settings", &compressor_settings)?;
                    kwargs.set_item("target_p95_db", target_p95_db)?;
                    kwargs.set_item("target_median_db", target_median_db)?;
                    kwargs.set_item("peak_cap_db", peak_cap_db)?;
                    kwargs.set_item("limiter_settings", &effective_limiter)?;
                    kwargs.set_item("warmth_settings", &effective_warmth)?;
                    kwargs.set_item("auto_makeup_activity", &front_activity)?;
                    kwargs.set_item(
                        "cancel_check",
                        cancel_check.map_or_else(|| py.None().into_bound(py), Clone::clone),
                    )?;
                    kwargs.set_item(
                        "progress_callback",
                        progress_callback.map_or_else(|| py.None().into_bound(py), Clone::clone),
                    )?;
                    let tup = cb.call((), Some(&kwargs))?.cast_into::<PyTuple>()?;
                    compressor_settings = py_copy_dict(py, &tup.get_item(0)?)?;
                    compressor_calibration = py_copy_dict(py, &tup.get_item(1)?)?;
                } else {
                    let (comp_out, cal_out) = py_calibrate_compressor_threshold(
                        py,
                        &front_audio_f32,
                        sample_rate as usize,
                        fc_eq.as_any(),
                        deesser_settings.as_any(),
                        compressor_settings.as_any(),
                        target_p95_db,
                        target_median_db,
                        peak_cap_db,
                        Some(effective_limiter.as_any()),
                        Some(effective_warmth.as_any()),
                        Some(&front_activity),
                        cancel_check,
                        progress_callback,
                        None,
                        compressor_workers,
                    )?;
                    compressor_settings = comp_out.into_bound(py);
                    compressor_calibration = cal_out.into_bound(py);
                }
                full_chain_settings.set_item("compressor", compressor_settings.copy()?)?;
            }
        }

        let dynamics_confidence = clamp(speech_dynamic_range_db / 8.0, 0.0, 1.0);
        let quiet_room_confidence = clamp((-32.0 - nr_cons_rms_db) / 18.0, 0.0, 1.0);
        let eq_confidence = match eq_settings.as_ref() {
            Some(eq) => dict_f64_or(eq, "analysis_confidence", capture_confidence)?,
            None => capture_confidence,
        };
        let gate_confidence =
            np_clip_nan(0.55 * capture_confidence + 0.45 * snr_confidence, 0.0, 1.0);
        let deesser_frame_conf = dict_f64_or(&deesser_diag, "frame_evidence_confidence", 0.0)?;
        let deesser_confidence = py_bounded_score(
            py,
            hk_score.as_ref(),
            &[(capture_confidence, 0.55), (deesser_frame_conf, 0.45)],
        )?;
        let compressor_confidence = np_clip_nan(
            0.55 * capture_confidence + 0.45 * dynamics_confidence,
            0.0,
            1.0,
        );

        // Final headroom and full-chain validation.
        emit_progress(
            progress_callback,
            "Checking final headroom and dynamics...",
            95,
        )?;
        let mut offline_validation: Option<Bound<'py, PyDict>> = None;
        let mut offline_validation_passed = false;
        let mut requested_loudness_headroom_safe = false;
        let comp_auto_makeup = dict_bool_or(&compressor_settings, "auto_makeup_enabled", false)?;
        let (loudness_key, loudness_floor_val) = loudness_floor(comp_auto_makeup);
        let requested_loudness =
            dict_f64_or(&compressor_settings, loudness_key, loudness_floor_val)?;
        let hot_input = input_too_hot(feat_short_term_lufs, comp_auto_makeup);
        let effective_allowance_const = hk_allowance_override.unwrap_or(LIMITER_ALLOWANCE_DB);
        let lim_enabled = dict_bool_or(&effective_limiter, "enabled", true)?;
        let comp_enabled = dict_bool_or(&compressor_settings, "enabled", true)?;
        let allowance_db = if hk_allowance_override.is_some() {
            if lim_enabled && comp_enabled && comp_auto_makeup && !hot_input {
                effective_allowance_const
            } else {
                0.0
            }
        } else {
            limiter_allowance_db(lim_enabled, comp_enabled, comp_auto_makeup, hot_input)
        };

        let mut input_gain_shortfall_db = 0.0_f64;
        let mut full_chain_active_gain_db = 0.0_f64;
        let mut full_chain_voice_dropout = false;
        let mut full_chain_headroom_safe = false;

        let val_block: PyResult<()> = (|| {
            let fc_eq = match full_chain_eq_settings.as_ref() {
                Some(eq) => eq,
                None => {
                    let msg = match full_chain_eq_error.as_ref() {
                        Some(err) => format!("typed candidate EQ settings are unavailable ({err})"),
                        None => "typed candidate EQ settings are unavailable".to_string(),
                    };
                    return Err(PyValueError::new_err(msg));
                }
            };
            let initial_sim = call_simulate(
                py,
                hk_sim.as_ref(),
                &full_chain_speech_f32,
                sample_rate,
                fc_eq,
                &full_chain_settings,
            )?;
            requested_loudness_headroom_safe = headroom_safe(
                extract_headroom_metrics_lenient(&initial_sim)?,
                allowance_db,
            );

            let render_with = |comp_dict: &Bound<'py, PyDict>| -> PyResult<Bound<'py, PyDict>> {
                check_cancel_py(py, cancel_check, cancel_token)?;
                let chain = full_chain_settings.copy()?;
                chain.set_item("compressor", comp_dict)?;
                call_simulate(
                    py,
                    hk_sim.as_ref(),
                    &full_chain_speech_f32,
                    sample_rate,
                    fc_eq,
                    &chain,
                )
            };

            let (fitted_comp, fitted_sim) = if let Some(cb) = hk_fit_loudness.as_ref() {
                let comp_arg = full_chain_settings
                    .get_item("compressor")?
                    .ok_or_else(|| PyValueError::new_err("missing compressor"))?;
                let speech_owned = full_chain_speech_f32.clone();
                let eq_owned = fc_eq.clone().unbind();
                let chain_owned = full_chain_settings.clone().unbind();
                let cancel_owned = cancel_check.map(|c| c.clone().unbind());
                let sim_owned = hk_sim.as_ref().map(|c| c.clone().unbind());
                let render_py = pyo3::types::PyCFunction::new_closure(
                    py,
                    None,
                    None,
                    move |args: &Bound<'_, PyTuple>,
                          _kwargs: Option<&Bound<'_, PyDict>>|
                          -> PyResult<Py<PyDict>> {
                        let py = args.py();
                        let comp_in = args.get_item(0)?;
                        let comp_d = py_copy_dict(py, &comp_in)?;
                        if let Some(ref c) = cancel_owned {
                            check_cancel_py(py, Some(c.bind(py)), None)?;
                        }
                        let chain = chain_owned.bind(py).copy()?;
                        chain.set_item("compressor", &comp_d)?;
                        call_simulate(
                            py,
                            sim_owned.as_ref().map(|s| s.bind(py)),
                            &speech_owned,
                            sample_rate,
                            eq_owned.bind(py),
                            &chain,
                        )
                        .map(Bound::unbind)
                    },
                )?;
                let tup = cb
                    .call1((comp_arg, &initial_sim, render_py, allowance_db))?
                    .cast_into::<PyTuple>()?;
                (
                    py_copy_dict(py, &tup.get_item(0)?)?,
                    py_copy_dict(py, &tup.get_item(1)?)?,
                )
            } else {
                let base_comp = compressor_settings.copy()?;
                let initial_metrics = extract_headroom_metrics_lenient(&initial_sim)?;
                let fitted = fit_loudness_to_headroom(
                    comp_auto_makeup,
                    requested_loudness,
                    initial_metrics,
                    allowance_db,
                    |key,
                     value|
                     -> PyResult<(
                        Option<HeadroomMetrics>,
                        (Bound<'py, PyDict>, Bound<'py, PyDict>),
                    )> {
                        let quieter = base_comp.copy()?;
                        quieter.set_item(key, value)?;
                        let sim = render_with(&quieter)?;
                        let hm = extract_headroom_metrics_lenient(&sim)?;
                        Ok((hm, (quieter, sim)))
                    },
                )?;
                match fitted {
                    Some((_k, _v, pair)) => pair,
                    None => (base_comp, initial_sim),
                }
            };

            if hot_input
                && !headroom_safe(extract_headroom_metrics_lenient(&fitted_sim)?, allowance_db)
            {
                let floor_comp = fitted_comp.copy()?;
                floor_comp.set_item(loudness_key, loudness_floor_val)?;
                let floor_reading = render_with(&floor_comp)?;
                let strict = extract_headroom_metrics_strict(&floor_reading)?;
                input_gain_shortfall_db = released_excess_db(strict);
            }
            compressor_settings = fitted_comp;
            full_chain_settings.set_item("compressor", compressor_settings.copy()?)?;

            let rendered_obj = fitted_sim.call_method1("pop", ("output_audio",))?;
            let rendered_f32 = extract_f32_flat(&rendered_obj)?;
            let rendered_f64: Vec<f64> = rendered_f32.iter().map(|&v| f64::from(v)).collect();
            let rendered_frame_db = if let Some(cb) = hk_frame_rms.as_ref() {
                let obj = cb.call1((to_py_f64_array(py, &rendered_f64)?, sample_rate))?;
                extract_f64_flat(&obj)?
            } else {
                frame_rms_db(&rendered_f64, sample_rate)
            };
            full_chain_active_gain_db = if let Some(cb) = hk_active_gain.as_ref() {
                let fdict = match features_py_opt.as_ref() {
                    Some(d) => d.clone(),
                    None => speech_features_to_py(
                        py,
                        native_features.as_ref().expect("features present"),
                    )?,
                };
                py_float(&cb.call1((fdict, to_py_f64_array(py, &rendered_frame_db)?))?)?
            } else {
                active_speech_gain_db(&feat_frame_db, &feat_active_mask, &rendered_frame_db)
            };
            full_chain_voice_dropout = full_chain_active_gain_db < -12.0;
            full_chain_headroom_safe =
                headroom_safe(extract_headroom_metrics_lenient(&fitted_sim)?, allowance_db);

            let output_true_peak = dict_f64_or(&fitted_sim, "output_true_peak_db", 120.0)?;
            let ceiling_default = dict_f64_or(
                &effective_limiter,
                "ceiling_db",
                defaults::LIMITER_CEILING_DEFAULT_DB,
            )?;
            let ceiling =
                dict_f64_or(&fitted_sim, "limiter_effective_ceiling_db", ceiling_default)?;
            let compressor_gr = dict_f64_or(&fitted_sim, "compressor_gain_reduction_db", 120.0)?;
            let compressor_p95 = dict_f64_or(
                &fitted_sim,
                "compressor_gain_reduction_p95_db",
                compressor_gr,
            )?;
            let deesser_gr = dict_f64_or(&fitted_sim, "deesser_gain_reduction_db", 120.0)?;
            offline_validation_passed = is_offline_validation_passed(
                output_true_peak,
                ceiling,
                compressor_gr,
                compressor_p95,
                peak_cap_db,
                target_p95_db,
                deesser_gr,
                full_chain_voice_dropout,
                full_chain_raw_available,
                full_chain_headroom_safe,
            );
            offline_validation = Some(fitted_sim);
            Ok(())
        })();

        if let Err(err) = val_block {
            if is_analysis_cancelled(py, &err) {
                return Err(err);
            }
            let err_dict = PyDict::new(py);
            err_dict.set_item("error", py_err_message(py, &err))?;
            err_dict.set_item("simulation_backend", "unavailable")?;
            offline_validation = Some(err_dict);
        }

        let weak_capture = is_weak_capture(
            voice_reliable,
            &nr_status,
            noise_floor_unknown,
            noise_referenced_snr_db,
            capture_confidence,
        );
        let eq_apply_recommended = match eq_settings.as_ref() {
            Some(eq) => dict_bool_or(eq, "apply_recommended", true)?,
            None => false,
        };
        let eq_blocks_apply = !eq_apply_recommended;

        let deesser_enabled_diag = dict_bool_or(&deesser_diag, "enabled", false)?;
        let deesser_score_term = if !deesser_enabled_diag {
            deesser_confidence.max(0.50)
        } else {
            deesser_confidence
        };
        let mut setup_confidence = py_bounded_score(
            py,
            hk_score.as_ref(),
            &[
                (eq_confidence, 0.35),
                (gate_confidence, 0.25),
                (deesser_score_term, 0.15),
                (compressor_confidence, 0.15),
                (quiet_room_confidence, 0.10),
            ],
        )?;

        let mut uncertainty_reasons: Vec<String> = Vec::new();
        uncertainty_reasons.extend(nr_reasons.iter().cloned());

        let (compressor_target_met, compressor_target_reason) =
            if let Some(cb) = hk_comp_status.as_ref() {
                let tup = cb
                    .call1((&compressor_calibration, target_p95_db))?
                    .cast_into::<PyTuple>()?;
                let met = tup.get_item(0)?.is_truthy()?;
                let reason = if tup.get_item(1)?.is_none() {
                    None
                } else {
                    Some(tup.get_item(1)?.str()?.extract::<String>()?)
                };
                (met, reason)
            } else {
                let backend = compressor_calibration
                    .get_item("backend")?
                    .and_then(|v| v.extract::<String>().ok());
                let measured_p95 = compressor_calibration
                    .get_item("measured_p95_gain_reduction_db")?
                    .filter(|v| !v.is_none())
                    .and_then(|v| py_float(&v).ok());
                compressor_p95_target_status(backend.as_deref(), measured_p95, target_p95_db)
            };
        compressor_calibration.set_item("target_p95_met", compressor_target_met)?;
        compressor_calibration.set_item(
            "target_p95_tolerance_db",
            COMPRESSOR_P95_TARGET_TOLERANCE_DB,
        )?;
        if let Some(reason) = compressor_target_reason {
            uncertainty_reasons.push(reason);
        }
        if feat_active_duration_s < 2.0 {
            uncertainty_reasons.push("too little VAD-active speech".to_string());
        }
        if noise_referenced_snr_db < 8.0 {
            uncertainty_reasons.push("speech-to-noise ratio is weak".to_string());
        }
        if used_single_spectrum_fallback {
            uncertainty_reasons.push("too few voiced frames for a stable spectrum".to_string());
        } else if capture_confidence < 0.50 {
            uncertainty_reasons.push("overall capture quality is low".to_string());
        }
        if !offline_validation_passed {
            if let Some(ref ov) = offline_validation {
                if let Some(err_val) = ov.get_item("error")? {
                    let err_str = err_val.str()?.to_string_lossy().into_owned();
                    uncertainty_reasons.push(format!("full-chain validation failed: {err_str}"));
                } else if full_chain_voice_dropout {
                    uncertainty_reasons
                        .push("full-chain gate/suppressor silenced active speech".to_string());
                } else if !full_chain_raw_available {
                    uncertainty_reasons.push(
                        "raw full-chain capture is unavailable for input validation".to_string(),
                    );
                } else if !headroom_safe(extract_headroom_metrics_lenient(ov)?, allowance_db) {
                    if input_gain_shortfall_db.is_finite() && input_gain_shortfall_db > 0.0 {
                        uncertainty_reasons.push(format!(
                            "the microphone level leaves too little headroom; lower the input gain by about {:.0} dB",
                            input_gain_shortfall_db.ceil()
                        ));
                    } else {
                        uncertainty_reasons
                            .push("final full-chain headroom validation did not pass".to_string());
                    }
                } else {
                    uncertainty_reasons.push("offline DSP validation did not pass".to_string());
                }
            } else if full_chain_voice_dropout {
                uncertainty_reasons
                    .push("full-chain gate/suppressor silenced active speech".to_string());
            } else if !full_chain_raw_available {
                uncertainty_reasons
                    .push("raw full-chain capture is unavailable for input validation".to_string());
            } else {
                uncertainty_reasons.push("offline DSP validation did not pass".to_string());
            }
        }
        if let Some(ref ov) = offline_validation {
            let backend = ov
                .get_item("simulation_backend")?
                .and_then(|v| v.extract::<String>().ok());
            if backend.as_deref() != Some("rust") {
                uncertainty_reasons.push(
                    "offline DSP validation could not run, so these settings are advisory"
                        .to_string(),
                );
                setup_confidence *= 0.90;
            }
        }
        if eq_blocks_apply {
            uncertainty_reasons.push("Auto-EQ abstained from this capture".to_string());
        }

        let apply_recommended = should_apply_setup(
            weak_capture,
            eq_blocks_apply,
            offline_validation_passed,
            compressor_target_met,
        );
        setup_confidence = finalize_setup_confidence(setup_confidence, weak_capture);

        let gate_mode_val: i64 = gate_settings
            .get_item("gate_mode")?
            .ok_or_else(|| PyValueError::new_err("missing gate_mode"))?
            .extract()?;
        let gate_mode_text = gate_mode_label(gate_mode_val)
            .ok_or_else(|| PyValueError::new_err(format!("invalid gate_mode: {gate_mode_val}")))?;

        let selected_loudness =
            dict_f64_or(&compressor_settings, loudness_key, loudness_floor_val)?;
        let offline_headroom_safe = match offline_validation.as_ref() {
            Some(ov) => headroom_safe(extract_headroom_metrics_lenient(ov)?, allowance_db),
            None => false,
        };

        let diagnostics = PyDict::new(py);
        diagnostics.set_item("joint_tuning", joint_tuning)?;
        diagnostics.set_item("setup_confidence", setup_confidence)?;
        diagnostics.set_item("recommendation_uncertainty", 1.0 - setup_confidence)?;
        diagnostics.set_item("confidence_semantics", "bounded_quality_score")?;
        diagnostics.set_item("uncertainty_reasons", uncertainty_reasons)?;
        diagnostics.set_item("weak_capture", weak_capture)?;
        diagnostics.set_item("apply_recommended", apply_recommended)?;
        diagnostics.set_item("capture_confidence", capture_confidence)?;
        diagnostics.set_item("eq_confidence", eq_confidence)?;
        diagnostics.set_item("gate_confidence", gate_confidence)?;
        diagnostics.set_item("deesser_confidence", deesser_confidence)?;
        diagnostics.set_item("compressor_confidence", compressor_confidence)?;
        diagnostics.set_item("noise_rms_db", noise_rms_db)?;
        diagnostics.set_item("conservative_noise_rms_db", nr_cons_rms_db)?;
        diagnostics.set_item("noise_reference_quality", nr_diagnostics_dict)?;
        diagnostics.set_item("noise_peak_db", noise_peak_db)?;
        diagnostics.set_item("speech_rms_db", speech_rms_db)?;
        diagnostics.set_item("speech_peak_db", speech_peak_db)?;
        diagnostics.set_item("speech_floor_db", speech_floor_db)?;
        diagnostics.set_item("speech_body_db", speech_body_db)?;
        diagnostics.set_item("speech_dynamic_range_db", speech_dynamic_range_db)?;
        diagnostics.set_item("speech_frame_dynamic_range_db", frame_dynamic_range_db)?;
        diagnostics.set_item("speech_snr_db", speech_snr_db)?;
        diagnostics.set_item("noise_referenced_snr_db", noise_referenced_snr_db)?;
        diagnostics.set_item("noise_reference_source", noise_reference_source)?;
        diagnostics.set_item("vad_active_duration_s", feat_active_duration_s)?;
        diagnostics.set_item("vad_active_ratio", feat_active_ratio)?;
        diagnostics.set_item("short_term_lufs", feat_short_term_lufs)?;
        diagnostics.set_item("short_term_loudness_window_count", feat_short_term_count)?;
        diagnostics.set_item("short_term_lufs_source", feat_short_term_source)?;
        diagnostics.set_item("momentary_lufs", feat_momentary_lufs)?;
        diagnostics.set_item("active_loudness_spread_db", feat_spread_db)?;
        diagnostics.set_item("loudness_range_db", feat_loudness_range_db)?;
        diagnostics.set_item("robust_band_energy_db", feat_band_energy_dict)?;
        diagnostics.set_item("gate_mode_label", gate_mode_text)?;
        diagnostics.set_item(
            "sibilance_excess_db",
            deesser_diag
                .get_item("sibilance_excess_db")?
                .unwrap_or_else(|| py.None().into_bound(py)),
        )?;
        diagnostics.set_item(
            "sibilance_peak_hz",
            deesser_diag
                .get_item("peak_hz")?
                .unwrap_or_else(|| py.None().into_bound(py)),
        )?;
        diagnostics.set_item("deesser_enabled", deesser_enabled_diag)?;
        diagnostics.set_item(
            "deesser_detection_probability",
            deesser_diag
                .get_item("detection_probability")?
                .unwrap_or_else(|| py.None().into_bound(py)),
        )?;
        diagnostics.set_item(
            "deesser_enable_probability_threshold",
            deesser_diag
                .get_item("enable_probability_threshold")?
                .unwrap_or_else(|| py.None().into_bound(py)),
        )?;
        diagnostics.set_item(
            "deesser_model_version",
            deesser_diag
                .get_item("model_version")?
                .unwrap_or_else(|| py.None().into_bound(py)),
        )?;
        diagnostics.set_item(
            "deesser_clip_features",
            deesser_diag
                .get_item("clip_features")?
                .unwrap_or_else(|| py.None().into_bound(py)),
        )?;
        diagnostics.set_item(
            "deesser_persistent_shape",
            deesser_diag
                .get_item("persistent_shape")?
                .unwrap_or_else(|| py.None().into_bound(py)),
        )?;
        diagnostics.set_item("deesser_frame_evidence_confidence", deesser_frame_conf)?;
        diagnostics.set_item(
            "deesser_temporal_contrast_db",
            deesser_diag
                .get_item("temporal_contrast_db")?
                .unwrap_or_else(|| py.None().into_bound(py)),
        )?;
        diagnostics.set_item(
            "deesser_candidate_frame_ratio",
            deesser_diag
                .get_item("candidate_frame_ratio")?
                .unwrap_or_else(|| py.None().into_bound(py)),
        )?;
        diagnostics.set_item(
            "deesser_candidate_snr_db",
            deesser_diag
                .get_item("candidate_snr_db")?
                .unwrap_or_else(|| py.None().into_bound(py)),
        )?;
        diagnostics.set_item(
            "compressor_auto_makeup_enabled",
            compressor_diag
                .get_item("auto_makeup_enabled")?
                .unwrap_or_else(|| py.None().into_bound(py)),
        )?;
        diagnostics.set_item(
            "compressor_target_lufs",
            compressor_diag
                .get_item("target_lufs")?
                .unwrap_or_else(|| py.None().into_bound(py)),
        )?;
        diagnostics.set_item(
            "dynamics_intensity",
            compressor_diag
                .get_item("dynamics_intensity")?
                .unwrap_or_else(|| py.None().into_bound(py)),
        )?;
        diagnostics.set_item("compressor_calibration", compressor_calibration)?;
        diagnostics.set_item(
            "requested_loudness_headroom_safe",
            requested_loudness_headroom_safe,
        )?;
        diagnostics.set_item(
            "loudness_lowered_db",
            requested_loudness - selected_loudness,
        )?;
        diagnostics.set_item("vad_available", vad_available)?;
        diagnostics.set_item("vad_analysis_backend", vad_backend)?;
        diagnostics.set_item("noise_vad_analysis_backend", noise_vad_backend)?;
        diagnostics.set_item("joint_vad_analysis_backend", joint_vad_backend)?;
        diagnostics.set_item("joint_noise_vad_analysis_backend", joint_noise_vad_backend)?;
        diagnostics.set_item(
            "joint_vad_threshold",
            dict_f64_or(&gate_settings, "vad_threshold", gate_vad_threshold)?,
        )?;
        diagnostics.set_item(
            "joint_vad_pre_gain",
            dict_f64_or(&gate_settings, "vad_pre_gain", gate_vad_pre_gain)?,
        )?;
        diagnostics.set_item("vad_probability_used", feat_vad_prob_used)?;
        diagnostics.set_item("vad_active_frame_ratio", feat_vad_active_ratio)?;
        diagnostics.set_item("offline_validation_passed", offline_validation_passed)?;
        diagnostics.set_item("offline_validation_full_chain", true)?;
        diagnostics.set_item("full_chain_raw_capture_used", full_chain_raw_available)?;
        diagnostics.set_item("full_chain_active_gain_db", full_chain_active_gain_db)?;
        diagnostics.set_item("full_chain_voice_dropout", full_chain_voice_dropout)?;
        diagnostics.set_item("limiter_allowance_db", allowance_db)?;
        diagnostics.set_item("offline_headroom_safe", offline_headroom_safe)?;
        diagnostics.set_item(
            "offline_validation",
            offline_validation.map_or_else(|| py.None().into_bound(py), Bound::into_any),
        )?;

        let result = PyDict::new(py);
        result.set_item(
            "eq_settings",
            eq_settings.map_or_else(|| py.None().into_bound(py), Bound::into_any),
        )?;
        result.set_item("eq_error", eq_error)?;
        result.set_item("gate_settings", gate_settings)?;
        result.set_item("suppressor_settings", suppressor_settings)?;
        result.set_item("deesser_settings", deesser_settings)?;
        result.set_item("compressor_settings", compressor_settings)?;
        result.set_item("limiter_settings", effective_limiter)?;
        result.set_item("diagnostics", diagnostics)?;
        Ok(result)
    })
}

/// Register the top-level Voice Setup orchestrator entry point.
pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(py_voice_setup_analyze, m)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gate_mode_labels_match_expected_wire_values() {
        assert_eq!(gate_mode_label(0), Some("Threshold Only"));
        assert_eq!(gate_mode_label(1), Some("VAD Assisted"));
        assert_eq!(gate_mode_label(2), Some("VAD Only"));
        assert_eq!(gate_mode_label(3), None);
    }

    #[test]
    fn weak_capture_and_apply_decision_rules() {
        assert!(!is_weak_capture(true, "usable", false, 12.0, 0.7));
        assert!(!is_weak_capture(true, "questionable", false, 8.0, 0.50));
        assert!(is_weak_capture(false, "usable", false, 12.0, 0.7));
        assert!(is_weak_capture(true, "invalid", false, 12.0, 0.7));
        assert!(is_weak_capture(true, "usable", true, 12.0, 0.7));
        assert!(is_weak_capture(true, "usable", false, 7.9, 0.7));
        assert!(is_weak_capture(true, "usable", false, 12.0, 0.49));

        assert!(should_apply_setup(false, false, true, true));
        assert!(!should_apply_setup(true, false, true, true));
        assert!(!should_apply_setup(false, true, true, true));
        assert!(!should_apply_setup(false, false, false, true));
        assert!(!should_apply_setup(false, false, true, false));

        assert_eq!(finalize_setup_confidence(0.82, false), 0.82);
        assert_eq!(finalize_setup_confidence(0.82, true), 0.49);
        assert_eq!(finalize_setup_confidence(1.5, false), 1.0);
        assert_eq!(finalize_setup_confidence(-0.2, false), 0.0);
    }

    #[test]
    fn validate_capture_arrays_checks_rate_lengths_clipping_and_durations() {
        let noise = vec![0.01_f64; (48_000.0 * NOISE_MIN_DURATION_S) as usize];
        let speech = vec![0.05_f64; (48_000.0 * SPEECH_MIN_DURATION_S) as usize];
        assert!(validate_capture_arrays(&noise, &speech, None, None, 48_000).is_ok());
        assert_eq!(
            validate_capture_arrays(&noise, &speech, None, None, 44_100),
            Err("Voice setup analysis requires a 48000 Hz sample rate")
        );
        assert_eq!(
            validate_capture_arrays(&noise[..100], &speech, None, None, 48_000),
            Err("Room-noise capture was too short for setup.")
        );
        assert_eq!(
            validate_capture_arrays(&noise, &speech[..100], None, None, 48_000),
            Err("Voice capture was too short for setup.")
        );
        let raw_short = vec![0.0_f32; 10];
        let raw_speech = vec![0.0_f32; speech.len()];
        assert_eq!(
            validate_capture_arrays(&noise, &speech, Some(&raw_short), Some(&raw_speech), 48_000),
            Err("raw and filtered setup captures must have matching lengths")
        );
        let mut clipped_noise = vec![0.0_f32; noise.len()];
        clipped_noise[10..16].fill(1.0);
        assert_eq!(
            validate_capture_arrays(
                &noise,
                &speech,
                Some(&clipped_noise),
                Some(&raw_speech),
                48_000
            ),
            Err("raw setup captures are non-finite or clipped")
        );
    }

    #[test]
    fn offline_validation_passed_enforces_all_safety_bounds() {
        assert!(is_offline_validation_passed(
            -1.0, -1.0, 8.0, 4.5, 8.0, 3.5, 10.0, false, true, true
        ));
        assert!(!is_offline_validation_passed(
            -0.8, -1.0, 8.0, 4.5, 8.0, 3.5, 10.0, false, true, true
        ));
        assert!(!is_offline_validation_passed(
            -1.0, -1.0, 8.3, 4.5, 8.0, 3.5, 10.0, false, true, true
        ));
        assert!(!is_offline_validation_passed(
            -1.0, -1.0, 8.0, 4.8, 8.0, 3.5, 10.0, false, true, true
        ));
        assert!(!is_offline_validation_passed(
            -1.0, -1.0, 8.0, 4.5, 8.0, 3.5, 10.1, false, true, true
        ));
        assert!(!is_offline_validation_passed(
            -1.0, -1.0, 8.0, 4.5, 8.0, 3.5, 10.0, true, true, true
        ));
        assert!(!is_offline_validation_passed(
            -1.0, -1.0, 8.0, 4.5, 8.0, 3.5, 10.0, false, false, true
        ));
        assert!(!is_offline_validation_passed(
            -1.0, -1.0, 8.0, 4.5, 8.0, 3.5, 10.0, false, true, false
        ));
        assert!(!is_offline_validation_passed(
            f64::NAN,
            -1.0,
            8.0,
            4.5,
            8.0,
            3.5,
            10.0,
            false,
            true,
            true
        ));
    }
}
