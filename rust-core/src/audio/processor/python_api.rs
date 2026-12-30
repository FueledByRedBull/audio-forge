#[cfg(feature = "vad")]
use super::routing::AdaptiveInputCleanupState;
#[cfg(feature = "vad")]
use super::GATE_ATTACK_MAX_MS;
#[cfg(feature = "vad")]
use super::GATE_ATTACK_MIN_MS;
#[cfg(feature = "vad")]
use super::GATE_RELEASE_MAX_MS;
#[cfg(feature = "vad")]
use super::GATE_RELEASE_MIN_MS;
#[cfg(feature = "vad")]
use super::GATE_THRESHOLD_MAX_DB;
#[cfg(feature = "vad")]
use super::GATE_THRESHOLD_MIN_DB;
use super::{
    block_processor::OfflineDspBlockProcessor,
    control::{
        effective_limiter_ceiling_db, CompressorControlState, DeesserControlState, GateControlState,
    },
    input_spectrum::{input_spectrum_bin_frequencies, INPUT_SPECTRUM_BIN_COUNT},
    routing::{
        apply_input_pre_filter, new_input_pre_filter, static_input_pre_filter_response_db,
        InputCleanupMode, InputPreFilterState,
    },
};
use super::{
    AudioProcessor, COMPRESSOR_ATTACK_MAX_MS, COMPRESSOR_ATTACK_MIN_MS,
    COMPRESSOR_BASE_RELEASE_MAX_MS, COMPRESSOR_BASE_RELEASE_MIN_MS, COMPRESSOR_MAKEUP_MAX_DB,
    COMPRESSOR_MAKEUP_MIN_DB, COMPRESSOR_RATIO_MAX, COMPRESSOR_RATIO_MIN,
    COMPRESSOR_RELEASE_MAX_MS, COMPRESSOR_RELEASE_MIN_MS, COMPRESSOR_TARGET_LUFS_MAX,
    COMPRESSOR_TARGET_LUFS_MIN, COMPRESSOR_THRESHOLD_MAX_DB, COMPRESSOR_THRESHOLD_MIN_DB,
    LIMITER_CEILING_MAX_DB, LIMITER_CEILING_MIN_DB, LIMITER_RELEASE_MAX_MS, LIMITER_RELEASE_MIN_MS,
    RT_PROCESS_BUFFER_CAPACITY,
};
#[cfg(feature = "vad")]
use super::{VAD_PRE_GAIN_MAX, VAD_PRE_GAIN_MIN, VAD_THRESHOLD_MAX, VAD_THRESHOLD_MIN};
use crate::audio::input::InputChannelMode;
use crate::audio::rt::FixedAudioBuffer;
use crate::config_ranges as defaults;
use crate::dsp::eq::{
    validate_eq_frequency_hz, validate_eq_gain_db, validate_eq_q, EqBandConfig, NUM_BANDS,
};
#[cfg(feature = "vad")]
use crate::dsp::noise_suppressor::new_controlled_noise_suppression_engine as new_noise_suppression_engine;
#[cfg(feature = "vad")]
use crate::dsp::noise_suppressor::GateControl;
use crate::dsp::noise_suppressor::NoiseModel;
#[cfg(feature = "vad")]
use crate::dsp::rnnoise::RNNOISE_FRAME_SIZE;
#[cfg(feature = "vad")]
use crate::dsp::vad::{GateMode, SileroVAD, VadAutoGate};
#[cfg(feature = "vad")]
use crate::dsp::NoiseGate;
use crate::dsp::{AutoMakeupActivityInput, Compressor};
use pyo3::prelude::*;
#[cfg(feature = "vad")]
use std::sync::atomic::AtomicU32;
use std::sync::atomic::Ordering;
#[cfg(feature = "vad")]
use std::sync::Arc;
use std::time::Instant;

/// Gate operating modes
#[cfg(feature = "vad")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[pyclass(eq, eq_int)]
pub enum PyGateMode {
    /// Traditional gate using only level threshold
    ThresholdOnly = 0,
    /// Hybrid: gate opens when level exceeded OR speech detected
    VadAssisted = 1,
    /// VAD-only: gate opens solely based on speech probability
    VadOnly = 2,
}

fn py_dict_bool(
    settings: Option<&Bound<'_, pyo3::types::PyDict>>,
    key: &str,
    default: bool,
) -> PyResult<bool> {
    if let Some(settings) = settings {
        if let Some(value) = settings.get_item(key)? {
            return value.extract::<bool>();
        }
    }
    Ok(default)
}

/// A setting that must be present in `settings`.
fn py_required<'py>(
    settings: &Bound<'py, pyo3::types::PyDict>,
    key: &str,
) -> PyResult<Bound<'py, PyAny>> {
    settings.get_item(key)?.ok_or_else(|| {
        PyErr::new::<pyo3::exceptions::PyKeyError, _>(format!("missing setting {key}"))
    })
}

fn py_dict_f64(
    settings: Option<&Bound<'_, pyo3::types::PyDict>>,
    key: &str,
    default: f64,
) -> PyResult<f64> {
    if let Some(settings) = settings {
        if let Some(value) = settings.get_item(key)? {
            let value = value.extract::<f64>()?;
            if !value.is_finite() {
                return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(format!(
                    "setting {key} must be finite"
                )));
            }
            return Ok(value);
        }
    }
    Ok(default)
}

/// `py_dict_f64` clamped to the range the matching live setter enforces, so
/// offline renders cannot run outside the production limits.
fn py_dict_f64_in(
    settings: Option<&Bound<'_, pyo3::types::PyDict>>,
    key: &str,
    default: f64,
    min: f64,
    max: f64,
) -> PyResult<f64> {
    Ok(py_dict_f64(settings, key, default)?.clamp(min, max))
}

/// A gate the offline simulators build from `settings` like the live gate,
/// plus the VAD values they also hand to Silero.
#[cfg(feature = "vad")]
pub(super) struct PyGate {
    gate: NoiseGate,
    #[allow(dead_code)]
    mode: GateMode,
    enabled: bool,
    pub(super) vad_threshold: f32,
    pub(super) vad_pre_gain: f32,
}

#[cfg(feature = "vad")]
pub(super) fn py_gate(
    settings: Option<&Bound<'_, pyo3::types::PyDict>>,
    sample_rate: f64,
    default_mode: u8,
) -> PyResult<PyGate> {
    let mode = py_dict_u8(settings, "gate_mode", default_mode)?;
    let mode = GateMode::from_u8(mode).ok_or_else(|| {
        PyErr::new::<pyo3::exceptions::PyValueError, _>(format!(
            "unknown gate mode {mode}; use 0, 1, or 2"
        ))
    })?;
    let enabled = py_dict_bool(settings, "gate_enabled", defaults::GATE_ENABLED_DEFAULT)?;
    let vad_threshold = py_dict_f64_in(
        settings,
        "gate_vad_threshold",
        defaults::VAD_THRESHOLD_DEFAULT,
        f64::from(VAD_THRESHOLD_MIN),
        f64::from(VAD_THRESHOLD_MAX),
    )? as f32;
    let vad_pre_gain = py_dict_f64_in(
        settings,
        "gate_vad_pre_gain",
        defaults::VAD_PRE_GAIN_DEFAULT,
        f64::from(VAD_PRE_GAIN_MIN),
        f64::from(VAD_PRE_GAIN_MAX),
    )? as f32;
    let mut gate = NoiseGate::new(
        py_dict_f64_in(
            settings,
            "gate_threshold_db",
            defaults::GATE_THRESHOLD_DEFAULT_DB,
            GATE_THRESHOLD_MIN_DB,
            GATE_THRESHOLD_MAX_DB,
        )?,
        py_dict_f64_in(
            settings,
            "gate_attack_ms",
            defaults::GATE_ATTACK_DEFAULT_MS,
            GATE_ATTACK_MIN_MS,
            GATE_ATTACK_MAX_MS,
        )?,
        py_dict_f64_in(
            settings,
            "gate_release_ms",
            defaults::GATE_RELEASE_DEFAULT_MS,
            GATE_RELEASE_MIN_MS,
            GATE_RELEASE_MAX_MS,
        )?,
        sample_rate,
    );
    gate.set_range_db(py_dict_f64_in(
        settings,
        "gate_range_db",
        defaults::GATE_RANGE_DEFAULT_DB,
        crate::config_ranges::GATE_RANGE_MIN_DB,
        crate::config_ranges::GATE_RANGE_MAX_DB,
    )?);
    gate.set_vad_auto_gate(Some(VadAutoGate::without_backend(
        sample_rate as u32,
        vad_threshold,
    )));
    gate.set_gate_mode(mode);
    gate.set_enabled(enabled);
    gate.set_vad_threshold(vad_threshold);
    gate.set_hold_time(py_dict_f64(
        settings,
        "gate_vad_hold_time_ms",
        defaults::VAD_HOLD_DEFAULT_MS,
    )? as f32);
    gate.set_auto_threshold(py_dict_bool(
        settings,
        "gate_auto_threshold_enabled",
        defaults::GATE_AUTO_THRESHOLD_DEFAULT,
    )?);
    gate.set_margin(
        py_dict_f64(settings, "gate_margin_db", defaults::GATE_MARGIN_DEFAULT_DB)? as f32,
    );
    Ok(PyGate {
        gate,
        mode,
        enabled,
        vad_threshold,
        vad_pre_gain,
    })
}

#[cfg(feature = "vad")]
fn py_dict_u8(
    settings: Option<&Bound<'_, pyo3::types::PyDict>>,
    key: &str,
    default: u8,
) -> PyResult<u8> {
    if let Some(settings) = settings {
        if let Some(value) = settings.get_item(key)? {
            return value.extract::<u8>();
        }
    }
    Ok(default)
}

fn py_dict_string(
    settings: Option<&Bound<'_, pyo3::types::PyDict>>,
    key: &str,
    default: &str,
) -> PyResult<String> {
    if let Some(settings) = settings {
        if let Some(value) = settings.get_item(key)? {
            return value.extract::<String>();
        }
    }
    Ok(default.to_string())
}

fn py_dict_eq_bands_v2_key(
    settings: Option<&Bound<'_, pyo3::types::PyDict>>,
    key: &str,
    sample_rate: f64,
) -> PyResult<Option<Vec<EqBandConfig>>> {
    let Some(settings) = settings else {
        return Ok(None);
    };
    let Some(value) = settings.get_item(key)? else {
        return Ok(None);
    };
    let bands = value.extract::<Vec<(String, f64, f64, f64, u8, bool)>>()?;
    crate::parse_eq_v2_bands(&bands, sample_rate).map(Some)
}

fn py_dict_eq_bands_v2(
    settings: Option<&Bound<'_, pyo3::types::PyDict>>,
    sample_rate: f64,
) -> PyResult<Option<Vec<EqBandConfig>>> {
    py_dict_eq_bands_v2_key(settings, "eq_bands_v2", sample_rate)
}

fn py_dict_eq_dynamic_bands_key(
    settings: Option<&Bound<'_, pyo3::types::PyDict>>,
    key: &str,
) -> PyResult<Option<Vec<crate::PyEqBandDynamic>>> {
    let Some(settings) = settings else {
        return Ok(None);
    };
    let Some(value) = settings.get_item(key)? else {
        return Ok(None);
    };
    let bands = value.extract::<Vec<crate::PyEqBandDynamic>>()?;
    Ok(Some(bands))
}

#[cfg_attr(not(all(feature = "vad", feature = "deepfilter")), allow(dead_code))]
fn py_dict_attenuation_limit_db(
    settings: Option<&Bound<'_, pyo3::types::PyDict>>,
) -> PyResult<f32> {
    let min_db = defaults::DEEPFILTER_ATTENUATION_LIMIT_MIN_DB;
    let max_db = defaults::DEEPFILTER_ATTENUATION_LIMIT_MAX_DB;
    let value = py_dict_f64(
        settings,
        "attenuation_limit_db",
        defaults::DEEPFILTER_ATTENUATION_LIMIT_DEFAULT_DB,
    )?;
    if !(min_db..=max_db).contains(&value) {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(format!(
            "attenuation_limit_db must be finite and between {min_db} and {max_db} dB"
        )));
    }
    Ok(value as f32)
}

fn linear_to_db(value: f32) -> f32 {
    20.0 * value.max(1.0e-12).log10()
}

fn percentile_f32(values: &mut [f32], percentile: f32) -> f32 {
    let len = values.len();
    if len == 0 {
        return 0.0;
    }
    let position = (len.saturating_sub(1) as f32) * percentile.clamp(0.0, 1.0);
    let lower = position.floor() as usize;
    let upper = position.ceil() as usize;
    values.select_nth_unstable_by(lower, f32::total_cmp);
    let lower_val = values[lower];
    if lower == upper {
        lower_val
    } else {
        let upper_val = values[lower + 1..]
            .iter()
            .copied()
            .min_by(f32::total_cmp)
            .unwrap_or(lower_val);
        let fraction = position - lower as f32;
        lower_val + fraction * (upper_val - lower_val)
    }
}

fn compressor_pumping_score(gr_trace_db: &[f32], cadence_hz: f32) -> f32 {
    if gr_trace_db.len() < 3 || !cadence_hz.is_finite() || cadence_hz <= 0.0 {
        return 0.0;
    }
    let dt = 1.0 / cadence_hz;
    let highpass_rc = 1.0 / (2.0 * std::f32::consts::PI * 2.0);
    let lowpass_rc = 1.0 / (2.0 * std::f32::consts::PI * 8.0);
    let highpass_alpha = highpass_rc / (highpass_rc + dt);
    let lowpass_alpha = dt / (lowpass_rc + dt);
    let mut previous_input = gr_trace_db[0];
    let mut highpass = 0.0_f32;
    let mut bandpass = 0.0_f32;
    let mut bandpass_abs = Vec::with_capacity(gr_trace_db.len());
    let mut deltas = Vec::with_capacity(gr_trace_db.len().saturating_sub(1));

    for &value in gr_trace_db.iter().skip(1) {
        if !value.is_finite() {
            return f32::INFINITY;
        }
        highpass = highpass_alpha * (highpass + value - previous_input);
        bandpass += lowpass_alpha * (highpass - bandpass);
        bandpass_abs.push(bandpass.abs());
        // Express slew over the same 20 ms interval at either trace cadence.
        deltas.push((value - previous_input).abs() * cadence_hz / 50.0);
        previous_input = value;
    }
    let robust_limit = percentile_f32(&mut bandpass_abs, 0.95);
    let robust_rms = if bandpass_abs.is_empty() {
        0.0
    } else {
        (bandpass_abs
            .iter()
            .map(|value| value.min(robust_limit).powi(2))
            .sum::<f32>()
            / bandpass_abs.len() as f32)
            .sqrt()
    };
    robust_rms + percentile_f32(&mut deltas, 0.95)
}

pub(super) fn ten_ms_control_block_size(sample_rate: f64) -> usize {
    (sample_rate * 0.010).round().max(1.0) as usize
}

fn py_dict_f32_vec(
    settings: Option<&Bound<'_, pyo3::types::PyDict>>,
    key: &str,
) -> PyResult<Option<Vec<f32>>> {
    let Some(settings) = settings else {
        return Ok(None);
    };
    let Some(value) = settings.get_item(key)? else {
        return Ok(None);
    };
    let values = value.extract::<Vec<f32>>()?;
    if values
        .iter()
        .any(|value| !value.is_finite() || !(0.0..=1.0).contains(value))
    {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(format!(
            "{key} must contain finite probabilities between 0 and 1"
        )));
    }
    Ok(Some(values))
}

fn py_dict_auto_makeup_activity(
    settings: Option<&Bound<'_, pyo3::types::PyDict>>,
    key: &str,
    expected_len: usize,
) -> PyResult<Option<Vec<AutoMakeupActivityInput>>> {
    let Some(settings) = settings else {
        return Ok(None);
    };
    let Some(value) = settings.get_item(key)? else {
        return Ok(None);
    };
    let rows = value.extract::<Vec<(f64, f64, f64, f64)>>()?;
    if rows.len() != expected_len {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(format!(
            "expected {expected_len} auto-makeup activity rows at the 10 ms cadence, got {}",
            rows.len()
        )));
    }
    let mut evidence = Vec::with_capacity(rows.len());
    for (index, (vad_probability, vad_reliability, noise_floor_db, live_noise_reliability)) in
        rows.into_iter().enumerate()
    {
        if !vad_probability.is_finite()
            || !(0.0..=1.0).contains(&vad_probability)
            || !vad_reliability.is_finite()
            || !(0.0..=1.0).contains(&vad_reliability)
            || !noise_floor_db.is_finite()
            || !(-120.0..=0.0).contains(&noise_floor_db)
            || !live_noise_reliability.is_finite()
            || !(0.0..=1.0).contains(&live_noise_reliability)
        {
            return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(format!(
                "auto-makeup activity row {index} contains invalid evidence"
            )));
        }
        evidence.push(AutoMakeupActivityInput {
            vad_probability,
            vad_reliability,
            noise_floor_db,
            live_noise_reliability,
        });
    }
    Ok(Some(evidence))
}

fn serialize_auto_makeup_activity(
    evidence: &[AutoMakeupActivityInput],
) -> Vec<(f64, f64, f64, f64)> {
    evidence
        .iter()
        .map(|item| {
            (
                item.vad_probability,
                item.vad_reliability,
                item.noise_floor_db,
                item.live_noise_reliability,
            )
        })
        .collect()
}

#[cfg(feature = "vad")]
fn gate_auto_makeup_activity(
    gate: &NoiseGate,
    vad_probability: f32,
    vad_reliability: f64,
    gate_enabled: bool,
) -> AutoMakeupActivityInput {
    AutoMakeupActivityInput {
        vad_probability: f64::from(vad_probability),
        vad_reliability,
        noise_floor_db: if gate_enabled {
            f64::from(gate.noise_floor())
        } else {
            -60.0
        },
        live_noise_reliability: if gate_enabled {
            f64::from(gate.noise_floor_reliability())
        } else {
            0.0
        },
    }
}

/// Frontend output plus the control evidence observed on its source timeline.
#[cfg(feature = "vad")]
pub(super) struct SimulatedInputFrontend {
    pub(super) rendered: Vec<f32>,
    pub(super) suppressor_latency: usize,
    pub(super) activity_evidence: Vec<AutoMakeupActivityInput>,
}

#[cfg(feature = "vad")]
pub(super) fn simulate_input_frontend_with_activity(
    py: Python<'_>,
    audio: Vec<f32>,
    sample_rate: f64,
    settings: Option<&Bound<'_, pyo3::types::PyDict>>,
) -> PyResult<SimulatedInputFrontend> {
    if (sample_rate - 48_000.0).abs() > f64::EPSILON {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "full_chain suppression simulation requires a 48000 Hz capture",
        ));
    }
    let cleanup_mode_id = py_dict_string(settings, "input_cleanup_mode", "off")?;
    let cleanup_mode = InputCleanupMode::from_id(&cleanup_mode_id).ok_or_else(|| {
        PyErr::new::<pyo3::exceptions::PyValueError, _>(format!(
            "unknown input cleanup mode {cleanup_mode_id:?}"
        ))
    })?;
    let input_pre_filtered = py_dict_bool(settings, "input_pre_filtered", false)?;
    let vad_available = py_dict_bool(settings, "vad_available", true)?;
    let PyGate {
        mut gate,
        enabled: gate_enabled,
        vad_threshold,
        vad_pre_gain,
        ..
    } = py_gate(settings, sample_rate, defaults::GATE_MODE_DEFAULT)?;
    let vad_probabilities = py_dict_f32_vec(settings, "vad_probabilities")?.unwrap_or_default();
    let block_count = audio.len().div_ceil(RNNOISE_FRAME_SIZE);
    if !vad_probabilities.is_empty() && vad_probabilities.len() != block_count {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(format!(
            "expected {block_count} VAD probabilities at the 10 ms cadence, got {}",
            vad_probabilities.len()
        )));
    }

    let suppressor_enabled = py_dict_bool(
        settings,
        "suppressor_enabled",
        defaults::RNNOISE_ENABLED_DEFAULT,
    )?;
    let suppressor_strength = py_dict_f64(
        settings,
        "suppressor_strength",
        defaults::RNNOISE_STRENGTH_DEFAULT,
    )?;
    if !(0.0..=1.0).contains(&suppressor_strength) {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "suppressor_strength must be between 0 and 1",
        ));
    }
    let suppressor_model_id =
        py_dict_string(settings, "noise_model", defaults::NOISE_MODEL_DEFAULT.id())?;
    let suppressor_model = NoiseModel::from_id(&suppressor_model_id).ok_or_else(|| {
        PyErr::new::<pyo3::exceptions::PyValueError, _>(format!(
            "unknown noise model {suppressor_model_id:?}"
        ))
    })?;
    let attenuation_limit_db = py_dict_attenuation_limit_db(settings)?;
    let strength = Arc::new(AtomicU32::new((suppressor_strength as f32).to_bits()));
    let use_native_vad = vad_available && vad_probabilities.is_empty();

    let rendered = py.detach(move || -> Result<SimulatedInputFrontend, String> {
        let (mut suppressor, suppressor_latency) = if suppressor_enabled {
            let engine = new_noise_suppression_engine(suppressor_model, strength);
            engine.set_attenuation_limit_db(attenuation_limit_db);
            if !engine.backend_available() {
                return Err(engine
                    .backend_error()
                    .unwrap_or("noise suppressor backend unavailable")
                    .to_string());
            }
            let latency = engine.latency_samples();
            (Some(engine), latency)
        } else {
            (None, 0)
        };
        let mut native_vad = if use_native_vad {
            let mut vad = SileroVAD::new(sample_rate as u32, vad_threshold)
                .map_err(|error| format!("full_chain VAD initialization failed: {error}"))?;
            vad.set_pre_gain(vad_pre_gain);
            Some(vad)
        } else {
            None
        };
        let mut latest_vad_probability = None;
        let mut pre_filter_state = InputPreFilterState::default();
        let mut pre_filter = new_input_pre_filter(sample_rate);
        let adaptive_cleanup_enabled = cleanup_mode.is_enabled();
        let mut cleanup = AdaptiveInputCleanupState::new(sample_rate as f32);
        cleanup.set_mode(cleanup_mode);
        let mut delayed_output = Vec::with_capacity(audio.len() + suppressor_latency);
        let mut activity_evidence = Vec::with_capacity(block_count);
        for (block_index, chunk) in audio.chunks(RNNOISE_FRAME_SIZE).enumerate() {
            let mut processed = chunk.to_vec();
            let mut gate_controls = [GateControl::BYPASS; RNNOISE_FRAME_SIZE];
            for sample in &mut processed {
                if !sample.is_finite() {
                    *sample = 0.0;
                }
                *sample = sample.clamp(-1.0, 1.0);
            }
            if adaptive_cleanup_enabled {
                cleanup.analyze_input(&processed);
            }
            if !input_pre_filtered {
                apply_input_pre_filter(
                    &mut processed,
                    &mut pre_filter_state,
                    &mut pre_filter,
                    !adaptive_cleanup_enabled,
                );
            }
            if adaptive_cleanup_enabled {
                cleanup.process_block(&mut processed);
            }
            let mut vad_probability = 0.0_f64;
            let mut vad_reliability = 0.0_f64;
            if let Some(probability) = vad_probabilities.get(block_index) {
                vad_probability = f64::from(*probability);
                vad_reliability = if vad_available { 1.0 } else { 0.0 };
            }
            if vad_probabilities.is_empty() {
                // As in the live loop, a block is gated with the newest result
                // finished before it; its own samples reach the model after.
                let control_probability = latest_vad_probability;
                if let Some(vad) = native_vad.as_mut() {
                    if let Some(probability) = vad
                        .process_latest(&processed)
                        .map_err(|error| format!("full_chain VAD inference failed: {error}"))?
                    {
                        latest_vad_probability = Some(probability.clamp(0.0, 1.0));
                    }
                }
                if let Some(probability) = control_probability {
                    vad_probability = f64::from(probability);
                    // Offline inference has no worker scheduling age to
                    // measure; each completed model result is treated as
                    // fresh. A live worker can still lose reliability to
                    // queue delay or a stalled callback.
                    vad_reliability = 1.0;
                } else {
                    vad_reliability = 0.0;
                }
            }
            if gate_enabled {
                if vad_reliability > 0.0 {
                    gate.set_external_vad_probability(vad_probability as f32, true);
                } else {
                    gate.set_external_vad_probability(0.0, false);
                }
                gate.process_block_with_gate_control(
                    &mut processed,
                    &mut gate_controls[..chunk.len()],
                );
            }

            activity_evidence.push(gate_auto_makeup_activity(
                &gate,
                vad_probability as f32,
                vad_reliability,
                gate_enabled,
            ));

            if let Some(engine) = suppressor.as_mut() {
                let mut frame = [0.0_f32; RNNOISE_FRAME_SIZE];
                frame[..processed.len()].copy_from_slice(&processed);
                if gate_enabled && processed.len() < RNNOISE_FRAME_SIZE {
                    gate.process_block_with_gate_control(
                        &mut frame[processed.len()..],
                        &mut gate_controls[processed.len()..],
                    );
                }
                if engine.push_controlled_samples(&frame, &gate_controls) != RNNOISE_FRAME_SIZE {
                    return Err("suppressor rejected a complete input frame".to_string());
                }
                engine.process_frames();
                let available = engine.available_samples();
                if available > 0 {
                    let mut output = vec![0.0_f32; available];
                    let written = engine.pop_samples_into(&mut output);
                    if written != available {
                        return Err("suppressor returned an incomplete output frame".to_string());
                    }
                    delayed_output.extend_from_slice(&output);
                }
            } else {
                delayed_output.extend_from_slice(&processed);
            }
        }

        if let Some(engine) = suppressor.as_mut() {
            let flush_frames = suppressor_latency.div_ceil(RNNOISE_FRAME_SIZE).max(1);
            for _ in 0..flush_frames {
                let mut frame = [0.0_f32; RNNOISE_FRAME_SIZE];
                let mut gate_controls = [GateControl::BYPASS; RNNOISE_FRAME_SIZE];
                gate.process_block_with_gate_control(&mut frame, &mut gate_controls);
                if engine.push_controlled_samples(&frame, &gate_controls) != RNNOISE_FRAME_SIZE {
                    return Err("suppressor rejected a flush frame".to_string());
                }
                engine.process_frames();
                let available = engine.available_samples();
                if available > 0 {
                    let mut output = vec![0.0_f32; available];
                    let written = engine.pop_samples_into(&mut output);
                    if written != available {
                        return Err("suppressor returned an incomplete flush frame".to_string());
                    }
                    delayed_output.extend_from_slice(&output);
                }
            }
        }

        if let Some(engine) = suppressor.as_ref() {
            if engine.backend_failed() {
                return Err(engine
                    .backend_error()
                    .unwrap_or("noise suppressor failed during offline rendering")
                    .to_string());
            }
        }

        let aligned_start = suppressor_latency.min(delayed_output.len());
        let aligned_end = aligned_start
            .saturating_add(audio.len())
            .min(delayed_output.len());
        let mut rendered = delayed_output[aligned_start..aligned_end].to_vec();
        rendered.resize(audio.len(), 0.0);
        Ok(SimulatedInputFrontend {
            rendered,
            suppressor_latency,
            activity_evidence,
        })
    });

    rendered.map_err(PyErr::new::<pyo3::exceptions::PyRuntimeError, _>)
}

/// Stream a capture through the production compressor auto-makeup controller.
///
/// VAD probabilities are supplied at the fixed 10 ms control cadence so the
/// evaluation harness can use the exact shared Silero posterior while keeping
/// model inference outside the compressor implementation.
#[pyfunction]
#[pyo3(signature = (
    audio,
    sample_rate,
    vad_probabilities,
    noise_floor_db,
    noise_reliability,
    settings=None
))]
pub fn simulate_auto_makeup_control(
    py: Python<'_>,
    audio: &Bound<'_, PyAny>,
    sample_rate: f64,
    vad_probabilities: Vec<f64>,
    noise_floor_db: f64,
    noise_reliability: f64,
    settings: Option<&Bound<'_, pyo3::types::PyDict>>,
) -> PyResult<Py<PyAny>> {
    crate::catch_panic(|| {
        crate::validate_sample_rate(sample_rate)?;
        if !noise_floor_db.is_finite()
            || !noise_reliability.is_finite()
            || !(0.0..=1.0).contains(&noise_reliability)
        {
            return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                "noise evidence must be finite and reliability must be between 0 and 1",
            ));
        }
        if vad_probabilities
            .iter()
            .any(|value| !value.is_finite() || !(0.0..=1.0).contains(value))
        {
            return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                "VAD probabilities must be finite and between 0 and 1",
            ));
        }

        let audio = crate::py_buffer::vec_f32_1d(audio, "audio")?;
        if audio.iter().any(|sample| !sample.is_finite()) {
            return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                "audio must contain only finite samples",
            ));
        }
        let control_block_size = ten_ms_control_block_size(sample_rate);
        let block_count = audio.len().div_ceil(control_block_size);
        if !vad_probabilities.is_empty() && vad_probabilities.len() != block_count {
            return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(format!(
                "expected {block_count} VAD probabilities at the 10 ms control cadence, got {}",
                vad_probabilities.len()
            )));
        }

        let threshold_db = py_dict_f64_in(
            settings,
            "threshold_db",
            -24.0,
            COMPRESSOR_THRESHOLD_MIN_DB,
            COMPRESSOR_THRESHOLD_MAX_DB,
        )?;
        let ratio = py_dict_f64_in(
            settings,
            "ratio",
            3.0,
            COMPRESSOR_RATIO_MIN,
            COMPRESSOR_RATIO_MAX,
        )?;
        let attack_ms = py_dict_f64_in(
            settings,
            "attack_ms",
            10.0,
            COMPRESSOR_ATTACK_MIN_MS,
            COMPRESSOR_ATTACK_MAX_MS,
        )?;
        let release_ms = py_dict_f64_in(
            settings,
            "release_ms",
            180.0,
            COMPRESSOR_RELEASE_MIN_MS,
            COMPRESSOR_RELEASE_MAX_MS,
        )?;
        let makeup_gain_db = py_dict_f64_in(
            settings,
            "makeup_gain_db",
            0.0,
            COMPRESSOR_MAKEUP_MIN_DB,
            COMPRESSOR_MAKEUP_MAX_DB,
        )?;
        let target_lufs = py_dict_f64_in(
            settings,
            "target_lufs",
            -18.0,
            COMPRESSOR_TARGET_LUFS_MIN,
            COMPRESSOR_TARGET_LUFS_MAX,
        )?;
        let adaptive_release = py_dict_bool(settings, "adaptive_release", true)?;
        let sidechain_highpass_enabled =
            py_dict_bool(settings, "sidechain_highpass_enabled", true)?;
        let vad_reliability = py_dict_f64(settings, "vad_reliability", 1.0)?;
        if !vad_reliability.is_finite() || !(0.0..=1.0).contains(&vad_reliability) {
            return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                "vad_reliability must be finite and between 0 and 1",
            ));
        }
        let return_output_audio = py_dict_bool(settings, "return_output_audio", false)?;

        let processed_samples = audio.len();
        let (
            output_audio,
            makeup_gain_db,
            activity,
            reliability,
            gain_reduction_db,
            input_rms_db,
            output_rms_db,
            block_runtime_ms,
        ) = py.detach(move || {
            let mut compressor = Compressor::new(
                threshold_db,
                ratio,
                attack_ms,
                release_ms,
                makeup_gain_db,
                6.0,
                sample_rate,
            );
            compressor.set_auto_makeup_enabled(true);
            compressor.set_target_lufs(target_lufs);
            compressor.set_noise_reference_reliability(noise_reliability);
            compressor.set_adaptive_release(adaptive_release);
            compressor.set_sidechain_highpass_enabled(sidechain_highpass_enabled);

            let mut output_audio = if return_output_audio {
                Vec::with_capacity(audio.len())
            } else {
                Vec::new()
            };
            let mut makeup_gain_db = Vec::with_capacity(block_count);
            let mut activity = Vec::with_capacity(block_count);
            let mut reliability = Vec::with_capacity(block_count);
            let mut gain_reduction_db = Vec::with_capacity(block_count);
            let mut input_rms_db = Vec::with_capacity(block_count);
            let mut output_rms_db = Vec::with_capacity(block_count);
            let mut block_runtime_ms = Vec::with_capacity(block_count);

            for (block_index, chunk) in audio.chunks(control_block_size).enumerate() {
                let mut block = chunk.to_vec();
                let input_rms = (block
                    .iter()
                    .map(|sample| (*sample as f64) * (*sample as f64))
                    .sum::<f64>()
                    / block.len().max(1) as f64)
                    .sqrt() as f32;
                let evidence = vad_probabilities
                    .get(block_index)
                    .copied()
                    .map(|vad_probability| AutoMakeupActivityInput {
                        vad_probability,
                        vad_reliability,
                        noise_floor_db,
                        live_noise_reliability: noise_reliability,
                    });
                let started = Instant::now();
                compressor.process_block_inplace_with_activity_control(&mut block, evidence);
                block_runtime_ms.push(started.elapsed().as_secs_f32() * 1000.0);
                let output_rms = (block
                    .iter()
                    .map(|sample| (*sample as f64) * (*sample as f64))
                    .sum::<f64>()
                    / block.len().max(1) as f64)
                    .sqrt() as f32;
                input_rms_db.push(linear_to_db(input_rms));
                output_rms_db.push(linear_to_db(output_rms));
                makeup_gain_db.push(compressor.current_makeup_gain() as f32);
                activity.push(compressor.auto_makeup_activity() as f32);
                reliability.push(compressor.auto_makeup_activity_reliability() as f32);
                gain_reduction_db.push(compressor.block_peak_gain_reduction() as f32);
                if return_output_audio {
                    output_audio.extend_from_slice(&block);
                }
            }

            (
                output_audio,
                makeup_gain_db,
                activity,
                reliability,
                gain_reduction_db,
                input_rms_db,
                output_rms_db,
                block_runtime_ms,
            )
        });

        let diagnostics = pyo3::types::PyDict::new(py);
        diagnostics.set_item("control_block_size", control_block_size)?;
        diagnostics.set_item(
            "control_cadence_hz",
            sample_rate / control_block_size as f64,
        )?;
        diagnostics.set_item("processed_samples", processed_samples)?;
        diagnostics.set_item("makeup_gain_db", makeup_gain_db)?;
        diagnostics.set_item("activity", activity)?;
        diagnostics.set_item("reliability", reliability)?;
        diagnostics.set_item("gain_reduction_db", gain_reduction_db)?;
        diagnostics.set_item("input_rms_db", input_rms_db)?;
        diagnostics.set_item("output_rms_db", output_rms_db)?;
        let mut block_runtime_ms = block_runtime_ms;
        let max_block_runtime_ms = block_runtime_ms
            .iter()
            .copied()
            .max_by(f32::total_cmp)
            .unwrap_or(0.0);
        let p95_block_runtime_ms = percentile_f32(&mut block_runtime_ms, 0.95);
        let p99_block_runtime_ms = percentile_f32(&mut block_runtime_ms, 0.99);
        diagnostics.set_item("p95_block_runtime_ms", p95_block_runtime_ms)?;
        diagnostics.set_item("p99_block_runtime_ms", p99_block_runtime_ms)?;
        diagnostics.set_item("max_block_runtime_ms", max_block_runtime_ms)?;
        if return_output_audio {
            diagnostics.set_item(
                "output_audio",
                crate::py_buffer::to_py_f32_array(py, &output_audio)?,
            )?;
        }
        Ok(diagnostics.into_any().unbind())
    })
}

/// Pure-Rust parameters for [`run_simulate_gate_suppressor_order`].
#[cfg(feature = "vad")]
#[derive(Debug, Clone)]
pub(crate) struct GateSuppressorOrderParams {
    pub(crate) suppressor_before_gate: bool,
    pub(crate) suppressor_strength: f32,
    pub(crate) noise_model: NoiseModel,
    pub(crate) attenuation_limit_db: f32,
    pub(crate) vad_available: bool,
    pub(crate) return_dry_audio: bool,
    pub(crate) return_auto_makeup_activity: bool,
    pub(crate) gate_enabled: bool,
    pub(crate) gate_mode: GateMode,
    pub(crate) gate_threshold_db: f64,
    pub(crate) gate_attack_ms: f64,
    pub(crate) gate_release_ms: f64,
    pub(crate) gate_range_db: f64,
    pub(crate) gate_vad_threshold: f32,
    pub(crate) gate_vad_hold_time_ms: f32,
    #[allow(dead_code)]
    pub(crate) gate_vad_pre_gain: f32,
    pub(crate) gate_auto_threshold_enabled: bool,
    pub(crate) gate_margin_db: f32,
}

/// Pure-Rust outputs from [`run_simulate_gate_suppressor_order`].
#[cfg(feature = "vad")]
#[derive(Debug, Clone)]
pub(crate) struct GateSuppressorOrderMetrics {
    pub(crate) output_audio: Vec<f32>,
    pub(crate) dry_audio: Option<Vec<f32>>,
    pub(crate) gate_gain: Vec<f32>,
    pub(crate) gate_chatter_event_count: u64,
    pub(crate) gate_noise_floor_db: f32,
    pub(crate) gate_noise_floor_reliability: f32,
    pub(crate) noise_model: &'static str,
    pub(crate) gate_mode: u8,
    pub(crate) suppressor_latency_samples: usize,
    pub(crate) runtime_ms: f64,
    pub(crate) auto_makeup_activity: Option<Vec<AutoMakeupActivityInput>>,
}

#[cfg(feature = "vad")]
fn build_offline_gate_from_params(
    params: &GateSuppressorOrderParams,
    sample_rate: f64,
) -> NoiseGate {
    let vad_threshold = params
        .gate_vad_threshold
        .clamp(VAD_THRESHOLD_MIN, VAD_THRESHOLD_MAX);
    let mut gate = NoiseGate::new(
        params
            .gate_threshold_db
            .clamp(GATE_THRESHOLD_MIN_DB, GATE_THRESHOLD_MAX_DB),
        params
            .gate_attack_ms
            .clamp(GATE_ATTACK_MIN_MS, GATE_ATTACK_MAX_MS),
        params
            .gate_release_ms
            .clamp(GATE_RELEASE_MIN_MS, GATE_RELEASE_MAX_MS),
        sample_rate,
    );
    gate.set_range_db(
        params
            .gate_range_db
            .clamp(defaults::GATE_RANGE_MIN_DB, defaults::GATE_RANGE_MAX_DB),
    );
    gate.set_vad_auto_gate(Some(VadAutoGate::without_backend(
        sample_rate as u32,
        vad_threshold,
    )));
    gate.set_gate_mode(params.gate_mode);
    gate.set_enabled(params.gate_enabled);
    gate.set_vad_threshold(vad_threshold);
    gate.set_hold_time(params.gate_vad_hold_time_ms);
    gate.set_auto_threshold(params.gate_auto_threshold_enabled);
    gate.set_margin(params.gate_margin_db);
    gate
}

/// Resolve a DeepFilter `.afdf` path for pooled offline inference when enabled
/// and verified, returning `None` to fall back to `new_noise_suppression_engine`
/// for full diagnostic error reporting.
#[cfg(all(feature = "vad", feature = "deepfilter"))]
fn resolve_offline_deepfilter_path(
    model: crate::dsp::deepfilter_ffi::DeepFilterModel,
) -> Option<std::path::PathBuf> {
    crate::dsp::deepfilter_ffi::DeepFilterProcessor::verified_model_path(model)
}

#[cfg(all(feature = "vad", feature = "deepfilter"))]
fn run_gate_suppressor_order_cached_deepfilter(
    audio: &[f32],
    vad_probabilities: &[f32],
    params: &GateSuppressorOrderParams,
    df_model: crate::dsp::deepfilter_ffi::DeepFilterModel,
    model_path: &std::path::Path,
) -> Result<GateSuppressorOrderMetrics, String> {
    let block_count = audio.len().div_ceil(RNNOISE_FRAME_SIZE);
    let mut gate = build_offline_gate_from_params(params, 48_000.0);
    let latency_samples = df_model.latency_samples();
    let latency_frames = latency_samples.div_ceil(RNNOISE_FRAME_SIZE);
    let compensation_delay = match df_model {
        crate::dsp::deepfilter_ffi::DeepFilterModel::LowLatency => RNNOISE_FRAME_SIZE,
        crate::dsp::deepfilter_ffi::DeepFilterModel::Standard => 0,
    };
    let strength = crate::dsp::util::unit_or(params.suppressor_strength, 1.0);
    let suppressor_before_gate = params.suppressor_before_gate;
    let vad_available = params.vad_available;
    let gate_enabled = params.gate_enabled;
    let started = Instant::now();

    crate::dsp::deepfilter_ort::with_cached_offline_deepfilter(
        model_path,
        params.attenuation_limit_db,
        |df| {
            df.reset();
            df.set_post_filter_beta(0.0);
            let mut gate_compensation =
                crate::dsp::noise_suppressor::GateCompensation::new(compensation_delay);
            let mut dry_delay = [0.0_f32; RNNOISE_FRAME_SIZE * 3];
            let mut dry_delay_index = 0_usize;
            let mut aligned_dry = [0.0_f32; RNNOISE_FRAME_SIZE];
            let mut wet = [0.0_f32; RNNOISE_FRAME_SIZE];
            let mut output = Vec::with_capacity(audio.len() + latency_samples);
            let mut gate_gain = Vec::with_capacity(block_count);
            let mut dry_audio = params
                .return_dry_audio
                .then(|| Vec::with_capacity(audio.len()));
            let mut activity_evidence = Vec::with_capacity(block_count);

            let mut process_df_frame = |input: &[f32; RNNOISE_FRAME_SIZE],
                                        controls: &[GateControl; RNNOISE_FRAME_SIZE],
                                        out: &mut [f32; RNNOISE_FRAME_SIZE]|
             -> Result<(), String> {
                for (&src, dst) in input.iter().zip(aligned_dry.iter_mut()) {
                    *dst = dry_delay[dry_delay_index];
                    dry_delay[dry_delay_index] = src;
                    dry_delay_index += 1;
                    if dry_delay_index == latency_samples {
                        dry_delay_index = 0;
                    }
                }
                df.process_frame(input, &mut wet)
                    .map_err(|e| format!("DeepFilterNet ONNX inference failed: {e}"))?;
                if wet.iter().any(|s| !s.is_finite()) {
                    return Err("DeepFilterNet processing produced non-finite output".to_string());
                }
                for (i, (&w, &d)) in wet.iter().zip(aligned_dry.iter()).enumerate() {
                    let ratio = gate_compensation.next_ratio(controls[i]);
                    let compensated = if ratio != 1.0 { w * ratio } else { w };
                    out[i] = compensated * strength + d * (1.0 - strength);
                }
                Ok(())
            };

            for (block_index, chunk) in audio.chunks(RNNOISE_FRAME_SIZE).enumerate() {
                let mut frame = [0.0_f32; RNNOISE_FRAME_SIZE];
                frame[..chunk.len()].copy_from_slice(chunk);
                let mut processed = [0.0_f32; RNNOISE_FRAME_SIZE];
                if suppressor_before_gate {
                    let controls = [GateControl::BYPASS; RNNOISE_FRAME_SIZE];
                    process_df_frame(&frame, &controls, &mut processed)?;
                    if block_index >= latency_frames {
                        let source_index = block_index - latency_frames;
                        gate.set_external_vad_probability(
                            vad_probabilities[source_index],
                            vad_available,
                        );
                        gate.process_block_inplace(&mut processed);
                        gate_gain.push(gate.current_gain());
                        activity_evidence.push(gate_auto_makeup_activity(
                            &gate,
                            vad_probabilities[source_index],
                            if vad_available { 1.0 } else { 0.0 },
                            gate_enabled,
                        ));
                        output.extend_from_slice(&processed);
                    }
                } else {
                    let mut gate_controls = [GateControl::BYPASS; RNNOISE_FRAME_SIZE];
                    gate.set_external_vad_probability(
                        vad_probabilities[block_index],
                        vad_available,
                    );
                    gate.process_block_with_gate_control(&mut frame, &mut gate_controls);
                    gate_gain.push(gate.current_gain());
                    activity_evidence.push(gate_auto_makeup_activity(
                        &gate,
                        vad_probabilities[block_index],
                        if vad_available { 1.0 } else { 0.0 },
                        gate_enabled,
                    ));
                    if let Some(dry_audio) = dry_audio.as_mut() {
                        dry_audio.extend_from_slice(&frame);
                    }
                    process_df_frame(&frame, &gate_controls, &mut processed)?;
                    if block_index >= latency_frames {
                        output.extend_from_slice(&processed);
                    }
                }
            }

            let gate_diagnostics_before_flush = (
                gate.chatter_event_count(),
                gate.noise_floor(),
                gate.noise_floor_reliability(),
            );
            for flush_index in 0..latency_frames {
                let mut frame = [0.0_f32; RNNOISE_FRAME_SIZE];
                let mut processed = [0.0_f32; RNNOISE_FRAME_SIZE];
                let controls = if suppressor_before_gate {
                    [GateControl::BYPASS; RNNOISE_FRAME_SIZE]
                } else {
                    let mut gate_controls = [GateControl::BYPASS; RNNOISE_FRAME_SIZE];
                    gate.process_block_with_gate_control(&mut frame, &mut gate_controls);
                    gate_controls
                };
                process_df_frame(&frame, &controls, &mut processed)?;
                let output_frame_index = block_count + flush_index;
                if output_frame_index >= latency_frames && block_count > 0 {
                    if suppressor_before_gate {
                        let source_index = output_frame_index - latency_frames;
                        gate.set_external_vad_probability(
                            vad_probabilities[source_index],
                            vad_available,
                        );
                        gate.process_block_inplace(&mut processed);
                        gate_gain.push(gate.current_gain());
                        activity_evidence.push(gate_auto_makeup_activity(
                            &gate,
                            vad_probabilities[source_index],
                            if vad_available { 1.0 } else { 0.0 },
                            gate_enabled,
                        ));
                    }
                    output.extend_from_slice(&processed);
                }
            }

            output.truncate(audio.len());
            if let Some(dry_audio) = dry_audio.as_mut() {
                dry_audio.truncate(audio.len());
            }

            Ok(GateSuppressorOrderMetrics {
                output_audio: output,
                dry_audio,
                gate_gain,
                gate_chatter_event_count: if suppressor_before_gate {
                    gate.chatter_event_count()
                } else {
                    gate_diagnostics_before_flush.0
                },
                gate_noise_floor_db: if suppressor_before_gate {
                    gate.noise_floor()
                } else {
                    gate_diagnostics_before_flush.1
                },
                gate_noise_floor_reliability: if suppressor_before_gate {
                    gate.noise_floor_reliability()
                } else {
                    gate_diagnostics_before_flush.2
                },
                noise_model: params.noise_model.id(),
                gate_mode: params.gate_mode as u8,
                suppressor_latency_samples: latency_samples,
                runtime_ms: started.elapsed().as_secs_f64() * 1000.0,
                auto_makeup_activity: params
                    .return_auto_makeup_activity
                    .then_some(activity_evidence),
            })
        },
    )
}

/// Pure-Rust offline gate/suppressor order simulator (zero Python/GIL interaction).
#[cfg(feature = "vad")]
pub(crate) fn run_simulate_gate_suppressor_order(
    audio: &[f32],
    vad_probabilities: &[f32],
    params: &GateSuppressorOrderParams,
) -> Result<GateSuppressorOrderMetrics, String> {
    if !params.suppressor_strength.is_finite() || !(0.0..=1.0).contains(&params.suppressor_strength)
    {
        return Err("suppressor_strength must be finite and between 0 and 1".to_string());
    }
    if audio.iter().any(|sample| !sample.is_finite()) {
        return Err("audio must contain only finite samples".to_string());
    }
    let block_count = audio.len().div_ceil(RNNOISE_FRAME_SIZE);
    if vad_probabilities.len() != block_count
        || vad_probabilities
            .iter()
            .any(|value| !value.is_finite() || !(0.0..=1.0).contains(value))
    {
        return Err(format!(
            "expected {block_count} finite VAD probabilities at the 10 ms RNNoise cadence"
        ));
    }
    if params.return_dry_audio && params.suppressor_before_gate {
        return Err("return_dry_audio requires suppressor_before_gate=false".to_string());
    }

    #[cfg(feature = "deepfilter")]
    {
        let df_model = match params.noise_model {
            NoiseModel::DeepFilterNet => {
                Some(crate::dsp::deepfilter_ffi::DeepFilterModel::Standard)
            }
            NoiseModel::DeepFilterNetLL => {
                Some(crate::dsp::deepfilter_ffi::DeepFilterModel::LowLatency)
            }
            _ => None,
        };
        if let Some(df_model) = df_model {
            if let Some(model_path) = resolve_offline_deepfilter_path(df_model) {
                return run_gate_suppressor_order_cached_deepfilter(
                    audio,
                    vad_probabilities,
                    params,
                    df_model,
                    &model_path,
                );
            }
        }
    }

    let mut gate = build_offline_gate_from_params(params, 48_000.0);
    let strength = Arc::new(AtomicU32::new(params.suppressor_strength.to_bits()));
    let mut suppressor = new_noise_suppression_engine(params.noise_model, strength);
    suppressor.set_attenuation_limit_db(params.attenuation_limit_db);
    if !suppressor.backend_available() {
        return Err(suppressor
            .backend_error()
            .unwrap_or("noise suppressor backend unavailable")
            .to_string());
    }
    let latency_samples = suppressor.latency_samples();
    let latency_frames = latency_samples.div_ceil(RNNOISE_FRAME_SIZE);
    let started = Instant::now();
    let mut output = Vec::with_capacity(audio.len() + latency_samples);
    let mut gate_gain = Vec::with_capacity(block_count);
    let mut dry_audio = params
        .return_dry_audio
        .then(|| Vec::with_capacity(audio.len()));
    let mut activity_evidence = Vec::with_capacity(block_count);
    let suppressor_before_gate = params.suppressor_before_gate;
    let vad_available = params.vad_available;
    let gate_enabled = params.gate_enabled;

    for (block_index, chunk) in audio.chunks(RNNOISE_FRAME_SIZE).enumerate() {
        let mut frame = [0.0_f32; RNNOISE_FRAME_SIZE];
        frame[..chunk.len()].copy_from_slice(chunk);
        if suppressor_before_gate {
            if suppressor.push_samples(&frame) != RNNOISE_FRAME_SIZE {
                return Err("suppressor rejected a complete input frame".to_string());
            }
            suppressor.process_frames();
            if suppressor.pop_samples_into(&mut frame) != RNNOISE_FRAME_SIZE {
                return Err("suppressor did not produce a complete output frame".to_string());
            }
            if block_index >= latency_frames {
                let source_index = block_index - latency_frames;
                gate.set_external_vad_probability(vad_probabilities[source_index], vad_available);
                gate.process_block_inplace(&mut frame);
                gate_gain.push(gate.current_gain());
                activity_evidence.push(gate_auto_makeup_activity(
                    &gate,
                    vad_probabilities[source_index],
                    if vad_available { 1.0 } else { 0.0 },
                    gate_enabled,
                ));
                output.extend_from_slice(&frame);
            }
        } else {
            let mut gate_controls = [GateControl::BYPASS; RNNOISE_FRAME_SIZE];
            gate.set_external_vad_probability(vad_probabilities[block_index], vad_available);
            gate.process_block_with_gate_control(&mut frame, &mut gate_controls);
            gate_gain.push(gate.current_gain());
            activity_evidence.push(gate_auto_makeup_activity(
                &gate,
                vad_probabilities[block_index],
                if vad_available { 1.0 } else { 0.0 },
                gate_enabled,
            ));
            if let Some(dry_audio) = dry_audio.as_mut() {
                dry_audio.extend_from_slice(&frame);
            }
            if suppressor.push_controlled_samples(&frame, &gate_controls) != RNNOISE_FRAME_SIZE {
                return Err("suppressor rejected a complete input frame".to_string());
            }
            suppressor.process_frames();
            if suppressor.pop_samples_into(&mut frame) != RNNOISE_FRAME_SIZE {
                return Err("suppressor did not produce a complete output frame".to_string());
            }
            if block_index >= latency_frames {
                output.extend_from_slice(&frame);
            }
        }
    }

    let gate_diagnostics_before_flush = (
        gate.chatter_event_count(),
        gate.noise_floor(),
        gate.noise_floor_reliability(),
    );
    for flush_index in 0..latency_frames {
        let mut frame = [0.0_f32; RNNOISE_FRAME_SIZE];
        let accepted = if suppressor_before_gate {
            suppressor.push_samples(&frame)
        } else {
            let mut gate_controls = [GateControl::BYPASS; RNNOISE_FRAME_SIZE];
            gate.process_block_with_gate_control(&mut frame, &mut gate_controls);
            suppressor.push_controlled_samples(&frame, &gate_controls)
        };
        if accepted != RNNOISE_FRAME_SIZE {
            return Err("suppressor rejected the flush frame".to_string());
        }
        suppressor.process_frames();
        if suppressor.pop_samples_into(&mut frame) != RNNOISE_FRAME_SIZE {
            return Err("suppressor did not produce the flush frame".to_string());
        }
        let output_frame_index = block_count + flush_index;
        if output_frame_index >= latency_frames && block_count > 0 {
            if suppressor_before_gate {
                let source_index = output_frame_index - latency_frames;
                gate.set_external_vad_probability(vad_probabilities[source_index], vad_available);
                gate.process_block_inplace(&mut frame);
                gate_gain.push(gate.current_gain());
                activity_evidence.push(gate_auto_makeup_activity(
                    &gate,
                    vad_probabilities[source_index],
                    if vad_available { 1.0 } else { 0.0 },
                    gate_enabled,
                ));
            }
            output.extend_from_slice(&frame);
        }
    }
    if suppressor.backend_failed() {
        return Err(suppressor
            .backend_error()
            .unwrap_or("noise suppressor failed during offline rendering")
            .to_string());
    }
    output.truncate(audio.len());
    if let Some(dry_audio) = dry_audio.as_mut() {
        dry_audio.truncate(audio.len());
    }

    Ok(GateSuppressorOrderMetrics {
        output_audio: output,
        dry_audio,
        gate_gain,
        gate_chatter_event_count: if suppressor_before_gate {
            gate.chatter_event_count()
        } else {
            gate_diagnostics_before_flush.0
        },
        gate_noise_floor_db: if suppressor_before_gate {
            gate.noise_floor()
        } else {
            gate_diagnostics_before_flush.1
        },
        gate_noise_floor_reliability: if suppressor_before_gate {
            gate.noise_floor_reliability()
        } else {
            gate_diagnostics_before_flush.2
        },
        noise_model: params.noise_model.id(),
        gate_mode: params.gate_mode as u8,
        suppressor_latency_samples: latency_samples,
        runtime_ms: started.elapsed().as_secs_f64() * 1000.0,
        auto_makeup_activity: params
            .return_auto_makeup_activity
            .then_some(activity_evidence),
    })
}

/// Evaluate the existing gate/suppressor stages in either application order.
#[cfg(feature = "vad")]
#[pyfunction]
#[pyo3(signature = (
    audio,
    vad_probabilities,
    suppressor_before_gate,
    suppressor_strength=1.0,
    settings=None
))]
pub fn simulate_gate_suppressor_order(
    py: Python<'_>,
    audio: &Bound<'_, PyAny>,
    vad_probabilities: Vec<f32>,
    suppressor_before_gate: bool,
    suppressor_strength: f32,
    settings: Option<&Bound<'_, pyo3::types::PyDict>>,
) -> PyResult<Py<PyAny>> {
    crate::catch_panic(|| {
        if !suppressor_strength.is_finite() || !(0.0..=1.0).contains(&suppressor_strength) {
            return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                "suppressor_strength must be finite and between 0 and 1",
            ));
        }
        let audio = crate::py_buffer::vec_f32_1d(audio, "audio")?;
        if audio.iter().any(|sample| !sample.is_finite()) {
            return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                "audio must contain only finite samples",
            ));
        }
        let block_count = audio.len().div_ceil(RNNOISE_FRAME_SIZE);
        if vad_probabilities.len() != block_count
            || vad_probabilities
                .iter()
                .any(|value| !value.is_finite() || !(0.0..=1.0).contains(value))
        {
            return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(format!(
                "expected {block_count} finite VAD probabilities at the 10 ms RNNoise cadence"
            )));
        }

        let gate_mode_u8 = py_dict_u8(settings, "gate_mode", 1)?;
        let gate_mode = GateMode::from_u8(gate_mode_u8).ok_or_else(|| {
            PyErr::new::<pyo3::exceptions::PyValueError, _>(format!(
                "unknown gate mode {gate_mode_u8}; use 0, 1, or 2"
            ))
        })?;
        let gate_enabled = py_dict_bool(settings, "gate_enabled", defaults::GATE_ENABLED_DEFAULT)?;
        let gate_vad_threshold = py_dict_f64_in(
            settings,
            "gate_vad_threshold",
            defaults::VAD_THRESHOLD_DEFAULT,
            f64::from(VAD_THRESHOLD_MIN),
            f64::from(VAD_THRESHOLD_MAX),
        )? as f32;
        let gate_vad_pre_gain = py_dict_f64_in(
            settings,
            "gate_vad_pre_gain",
            defaults::VAD_PRE_GAIN_DEFAULT,
            f64::from(VAD_PRE_GAIN_MIN),
            f64::from(VAD_PRE_GAIN_MAX),
        )? as f32;
        let gate_threshold_db = py_dict_f64_in(
            settings,
            "gate_threshold_db",
            defaults::GATE_THRESHOLD_DEFAULT_DB,
            GATE_THRESHOLD_MIN_DB,
            GATE_THRESHOLD_MAX_DB,
        )?;
        let gate_attack_ms = py_dict_f64_in(
            settings,
            "gate_attack_ms",
            defaults::GATE_ATTACK_DEFAULT_MS,
            GATE_ATTACK_MIN_MS,
            GATE_ATTACK_MAX_MS,
        )?;
        let gate_release_ms = py_dict_f64_in(
            settings,
            "gate_release_ms",
            defaults::GATE_RELEASE_DEFAULT_MS,
            GATE_RELEASE_MIN_MS,
            GATE_RELEASE_MAX_MS,
        )?;
        let gate_range_db = py_dict_f64_in(
            settings,
            "gate_range_db",
            defaults::GATE_RANGE_DEFAULT_DB,
            defaults::GATE_RANGE_MIN_DB,
            defaults::GATE_RANGE_MAX_DB,
        )?;
        let gate_vad_hold_time_ms = py_dict_f64(
            settings,
            "gate_vad_hold_time_ms",
            defaults::VAD_HOLD_DEFAULT_MS,
        )? as f32;
        let gate_auto_threshold_enabled = py_dict_bool(
            settings,
            "gate_auto_threshold_enabled",
            defaults::GATE_AUTO_THRESHOLD_DEFAULT,
        )?;
        let gate_margin_db =
            py_dict_f64(settings, "gate_margin_db", defaults::GATE_MARGIN_DEFAULT_DB)? as f32;
        let model_id = py_dict_string(settings, "noise_model", defaults::NOISE_MODEL_DEFAULT.id())?;
        let noise_model = NoiseModel::from_id(&model_id).ok_or_else(|| {
            PyErr::new::<pyo3::exceptions::PyValueError, _>(format!(
                "unknown noise model {model_id:?}"
            ))
        })?;
        let attenuation_limit_db = py_dict_attenuation_limit_db(settings)?;
        let vad_available = py_dict_bool(settings, "vad_available", true)?;
        let return_dry_audio = py_dict_bool(settings, "return_dry_audio", false)?;
        let return_auto_makeup_activity =
            py_dict_bool(settings, "return_auto_makeup_activity", false)?;
        if return_dry_audio && suppressor_before_gate {
            return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                "return_dry_audio requires suppressor_before_gate=false",
            ));
        }

        let params = GateSuppressorOrderParams {
            suppressor_before_gate,
            suppressor_strength,
            noise_model,
            attenuation_limit_db,
            vad_available,
            return_dry_audio,
            return_auto_makeup_activity,
            gate_enabled,
            gate_mode,
            gate_threshold_db,
            gate_attack_ms,
            gate_release_ms,
            gate_range_db,
            gate_vad_threshold,
            gate_vad_hold_time_ms,
            gate_vad_pre_gain,
            gate_auto_threshold_enabled,
            gate_margin_db,
        };
        let metrics = py
            .detach(move || run_simulate_gate_suppressor_order(&audio, &vad_probabilities, &params))
            .map_err(pyo3::exceptions::PyRuntimeError::new_err)?;

        let diagnostics = pyo3::types::PyDict::new(py);
        diagnostics.set_item(
            "output_audio",
            crate::py_buffer::to_py_f32_array(py, &metrics.output_audio)?,
        )?;
        diagnostics.set_item("gate_gain", metrics.gate_gain)?;
        diagnostics.set_item("gate_chatter_event_count", metrics.gate_chatter_event_count)?;
        diagnostics.set_item("gate_noise_floor_db", metrics.gate_noise_floor_db)?;
        diagnostics.set_item(
            "gate_noise_floor_reliability",
            metrics.gate_noise_floor_reliability,
        )?;
        diagnostics.set_item("noise_model", metrics.noise_model)?;
        diagnostics.set_item("gate_mode", metrics.gate_mode)?;
        diagnostics.set_item(
            "suppressor_latency_samples",
            metrics.suppressor_latency_samples,
        )?;
        diagnostics.set_item("runtime_ms", metrics.runtime_ms)?;
        if let Some(activity_evidence) = metrics.auto_makeup_activity {
            diagnostics.set_item(
                "auto_makeup_activity",
                serialize_auto_makeup_activity(&activity_evidence),
            )?;
        }
        if let Some(dry_audio) = metrics.dry_audio {
            diagnostics.set_item(
                "dry_audio",
                crate::py_buffer::to_py_f32_array(py, &dry_audio)?,
            )?;
        }
        Ok(diagnostics.into_any().unbind())
    })
}

/// Pure-Rust parameters for [`run_simulate_auto_eq_chain`].
#[derive(Debug, Clone)]
pub(crate) struct OfflineChainParams {
    pub(crate) full_chain: bool,
    pub(crate) processing_mode: String,
    pub(crate) input_pre_filtered: bool,
    pub(crate) frontend_latency_samples: usize,
    pub(crate) frontend_activity_evidence: Option<Vec<AutoMakeupActivityInput>>,
    pub(crate) eq_enabled: bool,
    pub(crate) bands: [(f64, f64, f64); NUM_BANDS],
    pub(crate) correction_bands: Option<[EqBandConfig; NUM_BANDS]>,
    pub(crate) tone_bands: Option<[EqBandConfig; NUM_BANDS]>,
    pub(crate) deesser_enabled: bool,
    pub(crate) deesser_auto_enabled: bool,
    pub(crate) deesser_auto_amount: f64,
    pub(crate) deesser_low_cut_hz: f64,
    pub(crate) deesser_high_cut_hz: f64,
    pub(crate) deesser_threshold_db: f64,
    pub(crate) deesser_ratio: f64,
    pub(crate) deesser_attack_ms: f64,
    pub(crate) deesser_release_ms: f64,
    pub(crate) deesser_max_reduction_db: f64,
    pub(crate) compressor_enabled: bool,
    pub(crate) compressor_threshold_db: f64,
    pub(crate) compressor_ratio: f64,
    pub(crate) compressor_attack_ms: f64,
    pub(crate) compressor_release_ms: f64,
    pub(crate) compressor_makeup_gain_db: f64,
    pub(crate) compressor_adaptive_release: bool,
    pub(crate) compressor_base_release_ms: f64,
    pub(crate) compressor_auto_makeup_enabled: bool,
    pub(crate) compressor_target_lufs: f64,
    pub(crate) compressor_noise_reference_reliability: f64,
    pub(crate) compressor_sidechain_highpass_enabled: bool,
    pub(crate) warmth_enabled: bool,
    pub(crate) warmth_drive_db: f64,
    pub(crate) warmth_character: f64,
    pub(crate) warmth_mix: f64,
    pub(crate) limiter_enabled: bool,
    pub(crate) limiter_lookahead_ms: f64,
    pub(crate) limiter_ceiling_db: f64,
    pub(crate) limiter_release_ms: f64,
    pub(crate) limiter_careful_output_enabled: bool,
    pub(crate) return_output_audio: bool,
    pub(crate) return_auto_makeup_activity: bool,
}

impl Default for OfflineChainParams {
    fn default() -> Self {
        Self {
            full_chain: false,
            processing_mode: "normal".to_string(),
            input_pre_filtered: false,
            frontend_latency_samples: 0,
            frontend_activity_evidence: None,
            eq_enabled: defaults::EQ_ENABLED_DEFAULT,
            bands: std::array::from_fn(|index| {
                let d = EqBandConfig::default_for_index(index);
                (d.frequency_hz, d.gain_db, d.q)
            }),
            correction_bands: None,
            tone_bands: None,
            deesser_enabled: defaults::DEESSER_ENABLED_DEFAULT,
            deesser_auto_enabled: defaults::DEESSER_AUTO_ENABLED_DEFAULT,
            deesser_auto_amount: defaults::DEESSER_AUTO_AMOUNT_DEFAULT,
            deesser_low_cut_hz: defaults::DEESSER_LOW_CUT_DEFAULT_HZ,
            deesser_high_cut_hz: defaults::DEESSER_HIGH_CUT_DEFAULT_HZ,
            deesser_threshold_db: defaults::DEESSER_THRESHOLD_DEFAULT_DB,
            deesser_ratio: defaults::DEESSER_RATIO_DEFAULT,
            deesser_attack_ms: defaults::DEESSER_ATTACK_DEFAULT_MS,
            deesser_release_ms: defaults::DEESSER_RELEASE_DEFAULT_MS,
            deesser_max_reduction_db: defaults::DEESSER_MAX_REDUCTION_DEFAULT_DB,
            compressor_enabled: defaults::COMPRESSOR_ENABLED_DEFAULT,
            compressor_threshold_db: defaults::COMPRESSOR_THRESHOLD_DEFAULT_DB,
            compressor_ratio: defaults::COMPRESSOR_RATIO_DEFAULT,
            compressor_attack_ms: defaults::COMPRESSOR_ATTACK_DEFAULT_MS,
            compressor_release_ms: defaults::COMPRESSOR_RELEASE_DEFAULT_MS,
            compressor_makeup_gain_db: defaults::COMPRESSOR_MAKEUP_DEFAULT_DB,
            compressor_adaptive_release: defaults::COMPRESSOR_ADAPTIVE_RELEASE_DEFAULT,
            compressor_base_release_ms: defaults::COMPRESSOR_BASE_RELEASE_DEFAULT_MS,
            compressor_auto_makeup_enabled: defaults::COMPRESSOR_AUTO_MAKEUP_DEFAULT,
            compressor_target_lufs: defaults::COMPRESSOR_TARGET_LUFS_DEFAULT,
            compressor_noise_reference_reliability:
                defaults::COMPRESSOR_NOISE_REFERENCE_RELIABILITY_DEFAULT,
            compressor_sidechain_highpass_enabled: defaults::COMPRESSOR_SIDECHAIN_HIGHPASS_DEFAULT,
            warmth_enabled: defaults::WARMTH_ENABLED_DEFAULT,
            warmth_drive_db: defaults::WARMTH_DRIVE_DEFAULT_DB,
            warmth_character: defaults::WARMTH_CHARACTER_DEFAULT,
            warmth_mix: defaults::WARMTH_MIX_DEFAULT,
            limiter_enabled: defaults::LIMITER_ENABLED_DEFAULT,
            limiter_lookahead_ms: 0.5,
            limiter_ceiling_db: defaults::LIMITER_CEILING_DEFAULT_DB,
            limiter_release_ms: defaults::LIMITER_RELEASE_DEFAULT_MS,
            limiter_careful_output_enabled: defaults::LIMITER_CAREFUL_OUTPUT_DEFAULT,
            return_output_audio: false,
            return_auto_makeup_activity: false,
        }
    }
}

/// Pure-Rust metrics returned by [`run_simulate_auto_eq_chain`].
#[derive(Debug, Clone)]
pub(crate) struct OfflineChainMetrics {
    pub(crate) input_sample_peak_db: f32,
    pub(crate) input_rms_db: f32,
    pub(crate) output_sample_peak_db: f32,
    pub(crate) pre_limiter_true_peak_db: f32,
    pub(crate) true_peak_limiter_input_db: Option<f32>,
    pub(crate) output_true_peak_db: f32,
    pub(crate) output_rms_db: f32,
    pub(crate) limiter_effective_ceiling_db: f32,
    pub(crate) sample_headroom_db: f32,
    pub(crate) pre_limiter_true_peak_headroom_db: f32,
    pub(crate) true_peak_headroom_db: f32,
    pub(crate) limiter_gain_reduction_db: f32,
    pub(crate) true_peak_limiter_gain_reduction_db: f32,
    pub(crate) true_peak_limited_events: u64,
    pub(crate) compressor_gain_reduction_db: f32,
    pub(crate) deesser_gain_reduction_db: f32,
    pub(crate) compressor_gain_reduction_median_db: f32,
    pub(crate) compressor_gain_reduction_p95_db: f32,
    pub(crate) compressor_gain_reduction_active_ratio: f32,
    pub(crate) active_output_gain_db: f32,
    pub(crate) silence_analysis_block_count: usize,
    pub(crate) silence_level_delta_db: Option<f32>,
    pub(crate) compressor_pumping_score_db: f32,
    pub(crate) non_finite_output: bool,
    pub(crate) candidate_runtime_ms: f64,
    pub(crate) deesser_gain_reduction_median_db: f32,
    pub(crate) deesser_gain_reduction_p95_db: f32,
    pub(crate) analysis_block_ms: f64,
    pub(crate) chain_latency_samples: usize,
    pub(crate) suppressor_latency_samples: usize,
    pub(crate) full_chain: bool,
    pub(crate) processing_mode: String,
    pub(crate) tail_flush_samples: usize,
    pub(crate) active_analysis_threshold_db: f32,
    pub(crate) active_analysis_block_count: usize,
    pub(crate) processed_samples: usize,
    pub(crate) auto_makeup_activity: Option<Vec<AutoMakeupActivityInput>>,
    pub(crate) output_audio: Option<Vec<f32>>,
}

/// Pure-Rust offline downstream DSP chain simulator (zero Python/GIL interaction).
///
/// When `params.full_chain && params.processing_mode == "normal"`, callers must
/// pass frontend-rendered audio along with `frontend_latency_samples` and
/// `frontend_activity_evidence`. When `params.full_chain &&
/// params.processing_mode == "bypass"`, bypass clamping and the optional input
/// pre-filter are applied here.
pub(crate) fn run_simulate_auto_eq_chain(
    audio: &[f32],
    sample_rate: f64,
    params: &OfflineChainParams,
) -> Result<OfflineChainMetrics, String> {
    run_simulate_auto_eq_chain_with_reference_input(audio, sample_rate, params, None, None)
}

/// Pure-Rust offline downstream DSP chain simulator with optional pre-stage
/// reference input RMS/block levels (used when invariant upstream stages were
/// pre-rendered once across a multi-candidate parameter search).
pub(crate) fn run_simulate_auto_eq_chain_with_reference_input(
    audio: &[f32],
    sample_rate: f64,
    params: &OfflineChainParams,
    reference_input_rms_db: Option<f32>,
    reference_input_block_rms_db: Option<&[f32]>,
) -> Result<OfflineChainMetrics, String> {
    let simulation_started = Instant::now();
    if !sample_rate.is_finite() || !(8_000.0..=768_000.0).contains(&sample_rate) {
        return Err("sample_rate must be finite and between 8000 and 768000 Hz".to_string());
    }
    if audio.iter().any(|sample| !sample.is_finite()) {
        return Err("audio must contain only finite samples".to_string());
    }
    if !matches!(params.processing_mode.as_str(), "normal" | "bypass" | "raw") {
        return Err(format!(
            "unknown processing mode {:?}; use normal, bypass, or raw",
            params.processing_mode
        ));
    }
    let has_typed_bands = params.correction_bands.is_some() || params.tone_bands.is_some();
    if !has_typed_bands {
        for (index, (frequency, gain_db, q)) in params.bands.iter().copied().enumerate() {
            validate_eq_frequency_hz(frequency, sample_rate)
                .map_err(|error| format!("Band {index}: {error}"))?;
            validate_eq_gain_db(gain_db).map_err(|error| format!("Band {index}: {error}"))?;
            validate_eq_q(q).map_err(|error| format!("Band {index}: {error}"))?;
        }
    }

    let mut owned_audio;
    let audio_slice: &[f32] = if params.full_chain && params.processing_mode == "bypass" {
        owned_audio = audio.to_vec();
        for sample in &mut owned_audio {
            *sample = sample.clamp(-1.0, 1.0);
        }
        if !params.input_pre_filtered {
            let mut pre_filter_state = InputPreFilterState::default();
            let mut pre_filter = new_input_pre_filter(sample_rate);
            apply_input_pre_filter(
                &mut owned_audio,
                &mut pre_filter_state,
                &mut pre_filter,
                true,
            );
        }
        &owned_audio
    } else {
        audio
    };

    let mut processor = OfflineDspBlockProcessor::new(sample_rate);
    let full_processing = !params.full_chain || params.processing_mode == "normal";
    processor.set_eq_enabled(full_processing && params.eq_enabled);

    if let (Some(correction), Some(tone)) = (params.correction_bands, params.tone_bands) {
        processor.set_eq_layers(&correction, &tone);
    } else if let Some(tone) = params.tone_bands {
        let correction = std::array::from_fn(EqBandConfig::default_for_index);
        processor.set_eq_layers(&correction, &tone);
    } else if let Some(correction) = params.correction_bands {
        let tone = std::array::from_fn(EqBandConfig::default_for_index);
        processor.set_eq_layers(&correction, &tone);
    } else {
        for (index, (frequency, gain_db, q)) in params.bands.iter().copied().enumerate() {
            processor.eq_mut().set_band_frequency(index, frequency);
            processor.eq_mut().set_band_gain(index, gain_db);
            processor.eq_mut().set_band_q(index, q);
        }
    }

    processor.set_deesser_enabled(params.deesser_enabled && full_processing);
    if params.deesser_enabled && full_processing {
        let deesser = processor.deesser_mut();
        deesser.set_auto_enabled(params.deesser_auto_enabled);
        deesser.set_auto_amount(params.deesser_auto_amount);
        deesser.set_low_cut_hz(params.deesser_low_cut_hz);
        deesser.set_high_cut_hz(params.deesser_high_cut_hz);
        deesser.set_threshold_db(params.deesser_threshold_db);
        deesser.set_ratio(params.deesser_ratio);
        deesser.set_attack_ms(params.deesser_attack_ms);
        deesser.set_release_ms(params.deesser_release_ms);
        deesser.set_max_reduction_db(params.deesser_max_reduction_db);
    }

    processor.set_compressor_enabled(params.compressor_enabled && full_processing);
    if params.compressor_enabled && full_processing {
        let threshold_db = params
            .compressor_threshold_db
            .clamp(COMPRESSOR_THRESHOLD_MIN_DB, COMPRESSOR_THRESHOLD_MAX_DB);
        let ratio = params
            .compressor_ratio
            .clamp(COMPRESSOR_RATIO_MIN, COMPRESSOR_RATIO_MAX);
        let attack_ms = params
            .compressor_attack_ms
            .clamp(COMPRESSOR_ATTACK_MIN_MS, COMPRESSOR_ATTACK_MAX_MS);
        let release_ms = params
            .compressor_release_ms
            .clamp(COMPRESSOR_RELEASE_MIN_MS, COMPRESSOR_RELEASE_MAX_MS);
        let makeup_gain_db = params
            .compressor_makeup_gain_db
            .clamp(COMPRESSOR_MAKEUP_MIN_DB, COMPRESSOR_MAKEUP_MAX_DB);
        let compressor = processor.compressor_mut();
        if makeup_gain_db == 0.0 {
            compressor.set_threshold(threshold_db);
            compressor.set_ratio(ratio);
            compressor.set_attack_time(attack_ms);
            compressor.set_release_time(release_ms);
            compressor.set_makeup_gain(0.0);
            compressor.set_enabled(true);
            compressor.finish_enable_transition();
        } else {
            // Render an established configuration, not a live makeup-slider transition.
            // Starting the ramp at zero would understate short-capture headroom use.
            *compressor = Compressor::new(
                threshold_db,
                ratio,
                attack_ms,
                release_ms,
                makeup_gain_db,
                6.0,
                sample_rate,
            );
        }
        compressor.set_adaptive_release(params.compressor_adaptive_release);
        if params.compressor_adaptive_release {
            compressor.set_base_release_time(params.compressor_base_release_ms.clamp(
                COMPRESSOR_BASE_RELEASE_MIN_MS,
                COMPRESSOR_BASE_RELEASE_MAX_MS,
            ));
        }
        compressor.set_auto_makeup_enabled(params.compressor_auto_makeup_enabled);
        compressor.set_noise_reference_reliability(
            params
                .compressor_noise_reference_reliability
                .clamp(0.0, 1.0),
        );
        compressor.set_target_lufs(
            params
                .compressor_target_lufs
                .clamp(COMPRESSOR_TARGET_LUFS_MIN, COMPRESSOR_TARGET_LUFS_MAX),
        );
        compressor.set_sidechain_highpass_enabled(params.compressor_sidechain_highpass_enabled);
    }

    processor.warmth_mut().set_parameters_immediate(
        params.warmth_enabled && full_processing,
        params
            .warmth_drive_db
            .clamp(defaults::WARMTH_DRIVE_MIN_DB, defaults::WARMTH_DRIVE_MAX_DB),
        params.warmth_character.clamp(
            defaults::WARMTH_CHARACTER_MIN,
            defaults::WARMTH_CHARACTER_MAX,
        ),
        params
            .warmth_mix
            .clamp(defaults::WARMTH_MIX_MIN, defaults::WARMTH_MIX_MAX),
    );

    processor.set_limiter_enabled(params.limiter_enabled);
    if params.full_chain && params.processing_mode != "normal" {
        // Live Raw and bypass skip the normal lookahead limiter; output_writer still
        // applies the configured final true-peak safety stage.
        processor.set_normal_limiter_enabled(false);
    }
    let limiter_ceiling_db = params
        .limiter_ceiling_db
        .clamp(LIMITER_CEILING_MIN_DB, LIMITER_CEILING_MAX_DB);
    let effective_ceiling_db = if params.limiter_enabled {
        effective_limiter_ceiling_db(limiter_ceiling_db, params.limiter_careful_output_enabled)
            as f32
    } else {
        0.0
    };
    if params.limiter_enabled {
        processor
            .limiter_mut()
            .set_lookahead_ms(params.limiter_lookahead_ms);
        processor
            .limiter_mut()
            .set_ceiling(effective_ceiling_db as f64);
        let release_ms = params
            .limiter_release_ms
            .clamp(LIMITER_RELEASE_MIN_MS, LIMITER_RELEASE_MAX_MS);
        processor.limiter_mut().set_release_time(release_ms);
        processor
            .true_peak_limiter_mut()
            .set_release_ms(release_ms as f32);
    }

    let frontend_latency_samples = params.frontend_latency_samples;
    let frontend_activity_evidence = params.frontend_activity_evidence.as_deref();
    let processed_samples = audio_slice.len();

    let mut output = FixedAudioBuffer::<f32, RT_PROCESS_BUFFER_CAPACITY>::new();
    let mut input_square_sum = 0.0_f64;
    let mut output_square_sum = 0.0_f64;
    let mut input_samples = 0_usize;
    let mut input_sample_peak = 0.0_f32;
    let mut output_sample_peak = 0.0_f32;
    let mut pre_limiter_true_peak = 0.0_f32;
    let mut true_peak_limiter_input_peak = 0.0_f32;
    let mut output_true_peak = 0.0_f32;
    let mut limiter_peak_gain_reduction_db = 0.0_f32;
    let mut true_peak_limiter_gain_reduction_db = 0.0_f32;
    let mut compressor_gain_reduction_db = 0.0_f32;
    let mut deesser_gain_reduction_db = 0.0_f32;
    let mut true_peak_limited_events = 0_u64;
    let mut non_finite_output = false;
    let downstream_latency_samples = processor.latency_samples();
    let chain_latency_samples = frontend_latency_samples.saturating_add(downstream_latency_samples);
    let tail_flush_samples = (sample_rate * 0.250).round() as usize;
    let flush_samples = chain_latency_samples.saturating_add(tail_flush_samples);

    let analysis_block_samples = (if frontend_activity_evidence.is_some() {
        ten_ms_control_block_size(sample_rate)
    } else {
        (sample_rate * 0.020).round() as usize
    })
    .clamp(1, RT_PROCESS_BUFFER_CAPACITY);
    let mut analysis_rows: Vec<(f32, f32, f32, f32)> =
        Vec::with_capacity(audio_slice.len().div_ceil(analysis_block_samples));
    let mut block_buf = vec![0.0_f32; RT_PROCESS_BUFFER_CAPACITY];
    let mut rendered_audio = if params.return_output_audio {
        Vec::with_capacity(audio_slice.len())
    } else {
        Vec::new()
    };
    let mut stream_skip = downstream_latency_samples;
    let mut stream_written = 0_usize;
    let mut block_out_sq_sum = 0.0_f64;
    let mut block_out_count = 0_usize;
    let mut block_out_row_idx = 0_usize;
    let target_output_len = audio_slice.len();
    let return_output_audio = params.return_output_audio;

    let mut push_output_sample = |sample: f32, rows: &mut [(f32, f32, f32, f32)]| {
        let clean = if sample.is_finite() {
            sample
        } else {
            non_finite_output = true;
            0.0
        };
        if stream_skip > 0 {
            stream_skip -= 1;
        } else if stream_written < target_output_len {
            let sq = (clean as f64) * (clean as f64);
            output_square_sum += sq;
            block_out_sq_sum += sq;
            block_out_count += 1;
            if return_output_audio {
                rendered_audio.push(clean);
            }
            stream_written += 1;
            if block_out_count == analysis_block_samples {
                if let Some(row) = rows.get_mut(block_out_row_idx) {
                    row.1 = linear_to_db((block_out_sq_sum / block_out_count as f64).sqrt() as f32);
                }
                block_out_row_idx += 1;
                block_out_sq_sum = 0.0;
                block_out_count = 0;
            }
        }
    };

    for (block_index, chunk) in audio_slice.chunks(analysis_block_samples).enumerate() {
        let block = &mut block_buf[..chunk.len()];
        block.copy_from_slice(chunk);
        let mut block_input_square_sum = 0.0_f64;
        for sample in block.iter_mut() {
            if !sample.is_finite() {
                *sample = 0.0;
            }
            input_square_sum += (*sample as f64) * (*sample as f64);
            block_input_square_sum += (*sample as f64) * (*sample as f64);
            input_samples += 1;
        }

        let activity =
            frontend_activity_evidence.and_then(|evidence| evidence.get(block_index).copied());
        let stats =
            processor.process_block_with_stats_and_activity_control(block, &mut output, activity);
        let block_input_rms_db = reference_input_block_rms_db
            .and_then(|rows| rows.get(block_index).copied())
            .unwrap_or_else(|| {
                let block_input_rms = if chunk.is_empty() {
                    0.0
                } else {
                    (block_input_square_sum / chunk.len() as f64).sqrt() as f32
                };
                linear_to_db(block_input_rms)
            });
        analysis_rows.push((
            block_input_rms_db,
            linear_to_db(0.0),
            stats.compressor_gain_reduction_db,
            stats.deesser_gain_reduction_db,
        ));
        input_sample_peak = input_sample_peak.max(stats.input_sample_peak);
        output_sample_peak = output_sample_peak.max(stats.output_sample_peak);
        pre_limiter_true_peak = pre_limiter_true_peak.max(stats.pre_limiter_true_peak);
        true_peak_limiter_input_peak =
            true_peak_limiter_input_peak.max(stats.true_peak_limiter_input_peak);
        output_true_peak = output_true_peak.max(stats.output_true_peak);
        limiter_peak_gain_reduction_db =
            limiter_peak_gain_reduction_db.max(stats.limiter_peak_gain_reduction_db);
        true_peak_limiter_gain_reduction_db =
            true_peak_limiter_gain_reduction_db.max(stats.true_peak_limiter_gain_reduction_db);
        compressor_gain_reduction_db =
            compressor_gain_reduction_db.max(stats.compressor_gain_reduction_db);
        deesser_gain_reduction_db = deesser_gain_reduction_db.max(stats.deesser_gain_reduction_db);
        true_peak_limited_events =
            true_peak_limited_events.saturating_add(stats.true_peak_limited_events);

        for &sample in output.as_slice() {
            push_output_sample(sample, &mut analysis_rows);
        }
    }

    for chunk_len in (0..flush_samples)
        .step_by(analysis_block_samples)
        .map(|start| (flush_samples - start).min(analysis_block_samples))
    {
        let block = &mut block_buf[..chunk_len];
        block.fill(0.0);
        let stats = processor.process_block_with_stats(block, &mut output);
        for &sample in output.as_slice() {
            push_output_sample(sample, &mut analysis_rows);
        }
        output_sample_peak = output_sample_peak.max(stats.output_sample_peak);
        pre_limiter_true_peak = pre_limiter_true_peak.max(stats.pre_limiter_true_peak);
        true_peak_limiter_input_peak =
            true_peak_limiter_input_peak.max(stats.true_peak_limiter_input_peak);
        output_true_peak = output_true_peak.max(stats.output_true_peak);
        limiter_peak_gain_reduction_db =
            limiter_peak_gain_reduction_db.max(stats.limiter_peak_gain_reduction_db);
        true_peak_limiter_gain_reduction_db =
            true_peak_limiter_gain_reduction_db.max(stats.true_peak_limiter_gain_reduction_db);
        compressor_gain_reduction_db =
            compressor_gain_reduction_db.max(stats.compressor_gain_reduction_db);
        deesser_gain_reduction_db = deesser_gain_reduction_db.max(stats.deesser_gain_reduction_db);
        true_peak_limited_events =
            true_peak_limited_events.saturating_add(stats.true_peak_limited_events);
    }

    if return_output_audio && rendered_audio.len() < target_output_len {
        rendered_audio.resize(target_output_len, 0.0);
    }
    while block_out_row_idx < analysis_rows.len() {
        let start = block_out_row_idx * analysis_block_samples;
        let end = (start + analysis_block_samples).min(target_output_len);
        let expected_len = end.saturating_sub(start);
        let rms = if expected_len == 0 {
            0.0
        } else {
            (block_out_sq_sum / expected_len as f64).sqrt() as f32
        };
        analysis_rows[block_out_row_idx].1 = linear_to_db(rms);
        block_out_sq_sum = 0.0;
        block_out_row_idx += 1;
    }
    let output_samples = target_output_len;

    let input_rms = if input_samples > 0 {
        (input_square_sum / input_samples as f64).sqrt() as f32
    } else {
        0.0
    };
    let output_rms = if output_samples > 0 {
        (output_square_sum / output_samples as f64).sqrt() as f32
    } else {
        0.0
    };
    let output_sample_peak_db = linear_to_db(output_sample_peak);
    let pre_limiter_true_peak_db = linear_to_db(pre_limiter_true_peak);
    let output_true_peak_db = linear_to_db(output_true_peak);
    let mut input_rms_rows: Vec<f32> = analysis_rows.iter().map(|row| row.0).collect();
    let input_floor_db = percentile_f32(&mut input_rms_rows, 0.20);
    let input_p90_db = percentile_f32(&mut input_rms_rows, 0.90);
    let active_threshold_db = (input_floor_db + 6.0).max(input_p90_db - 24.0).max(-60.0);
    let mut active_compressor_reduction: Vec<f32> = analysis_rows
        .iter()
        .filter(|row| row.0 >= active_threshold_db)
        .map(|row| row.2.max(0.0))
        .collect();
    let mut active_deesser_reduction: Vec<f32> = analysis_rows
        .iter()
        .filter(|row| row.0 >= active_threshold_db)
        .map(|row| row.3.max(0.0))
        .collect();
    if active_compressor_reduction.len() < 3 {
        active_compressor_reduction = analysis_rows.iter().map(|row| row.2.max(0.0)).collect();
        active_deesser_reduction = analysis_rows.iter().map(|row| row.3.max(0.0)).collect();
    }
    let active_block_count = active_compressor_reduction.len();
    let compressor_active_ratio = if active_block_count > 0 {
        active_compressor_reduction
            .iter()
            .filter(|reduction| **reduction >= 0.10)
            .count() as f32
            / active_block_count as f32
    } else {
        0.0
    };
    let compressor_reduction_median_db = percentile_f32(&mut active_compressor_reduction, 0.50);
    let compressor_reduction_p95_db = percentile_f32(&mut active_compressor_reduction, 0.95);
    let deesser_reduction_median_db = percentile_f32(&mut active_deesser_reduction, 0.50);
    let deesser_reduction_p95_db = percentile_f32(&mut active_deesser_reduction, 0.95);
    let mut active_output_gain_db: Vec<f32> = analysis_rows
        .iter()
        .filter(|row| row.0 >= active_threshold_db && row.0 > -100.0)
        .map(|row| row.1 - row.0)
        .collect();
    // Require a distinguishable quiet interval and measurable input energy.
    // With no such evidence, report unavailable rather than zero noise boost.
    let has_quiet_interval = input_p90_db - input_floor_db >= 6.0;
    let mut silence_level_deltas: Vec<f32> = analysis_rows
        .iter()
        .filter(|row| has_quiet_interval && row.0 < active_threshold_db && row.0 > -100.0)
        .map(|row| row.1 - row.0)
        .collect();
    let silence_analysis_block_count = silence_level_deltas.len();
    let silence_level_delta_db =
        (!silence_level_deltas.is_empty()).then(|| percentile_f32(&mut silence_level_deltas, 0.50));
    let active_output_gain_db = percentile_f32(&mut active_output_gain_db, 0.50);
    // A partial final block has a different duration. Exclude it from the
    // uniformly sampled GR trace (it still contributes to audio/level metrics).
    let compressor_gr_trace = analysis_rows
        .iter()
        .take(audio_slice.len() / analysis_block_samples)
        .map(|row| row.2.max(0.0))
        .collect::<Vec<_>>();
    let compressor_pumping_score_db = compressor_pumping_score(
        &compressor_gr_trace,
        (sample_rate / analysis_block_samples as f64) as f32,
    );

    Ok(OfflineChainMetrics {
        input_sample_peak_db: linear_to_db(input_sample_peak),
        input_rms_db: reference_input_rms_db.unwrap_or_else(|| linear_to_db(input_rms)),
        output_sample_peak_db,
        pre_limiter_true_peak_db,
        true_peak_limiter_input_db: params
            .limiter_enabled
            .then(|| linear_to_db(true_peak_limiter_input_peak)),
        output_true_peak_db,
        output_rms_db: linear_to_db(output_rms),
        limiter_effective_ceiling_db: effective_ceiling_db,
        sample_headroom_db: effective_ceiling_db - output_sample_peak_db,
        pre_limiter_true_peak_headroom_db: effective_ceiling_db - pre_limiter_true_peak_db,
        true_peak_headroom_db: effective_ceiling_db - output_true_peak_db,
        limiter_gain_reduction_db: limiter_peak_gain_reduction_db,
        true_peak_limiter_gain_reduction_db,
        true_peak_limited_events,
        compressor_gain_reduction_db,
        deesser_gain_reduction_db,
        compressor_gain_reduction_median_db: compressor_reduction_median_db,
        compressor_gain_reduction_p95_db: compressor_reduction_p95_db,
        compressor_gain_reduction_active_ratio: compressor_active_ratio,
        active_output_gain_db,
        silence_analysis_block_count,
        silence_level_delta_db,
        compressor_pumping_score_db,
        non_finite_output,
        candidate_runtime_ms: simulation_started.elapsed().as_secs_f64() * 1000.0,
        deesser_gain_reduction_median_db: deesser_reduction_median_db,
        deesser_gain_reduction_p95_db: deesser_reduction_p95_db,
        analysis_block_ms: 1000.0 * analysis_block_samples as f64 / sample_rate,
        chain_latency_samples,
        suppressor_latency_samples: frontend_latency_samples,
        full_chain: params.full_chain,
        processing_mode: params.processing_mode.clone(),
        tail_flush_samples,
        active_analysis_threshold_db: active_threshold_db,
        active_analysis_block_count: active_block_count,
        processed_samples,
        auto_makeup_activity: params
            .return_auto_makeup_activity
            .then(|| params.frontend_activity_evidence.clone())
            .flatten(),
        output_audio: params.return_output_audio.then_some(rendered_audio),
    })
}

/// Static part of the input conditioning's magnitude response, in dB.
///
/// Offline and allocating: it never touches the processor or its audio threads.
#[pyfunction]
pub fn input_prefilter_response_db(
    frequencies_hz: Vec<f64>,
    cleanup_mode: &str,
    sample_rate: f64,
) -> PyResult<Vec<f64>> {
    crate::catch_panic(|| {
        if !sample_rate.is_finite() || sample_rate <= 0.0 {
            return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                "sample_rate must be finite and positive",
            ));
        }
        let mode = InputCleanupMode::from_id(cleanup_mode).ok_or_else(|| {
            PyErr::new::<pyo3::exceptions::PyValueError, _>(format!(
                "Invalid input cleanup mode: {cleanup_mode}"
            ))
        })?;
        let nyquist = sample_rate / 2.0;
        if frequencies_hz.iter().any(|frequency_hz| {
            !frequency_hz.is_finite() || *frequency_hz < 0.0 || *frequency_hz > nyquist
        }) {
            return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                "response frequencies must be finite and between 0 Hz and Nyquist",
            ));
        }
        Ok(static_input_pre_filter_response_db(
            &frequencies_hz,
            mode,
            sample_rate,
        ))
    })
}

#[pyfunction]
#[pyo3(signature = (audio, sample_rate, bands, settings=None))]
pub fn simulate_auto_eq_chain(
    py: Python<'_>,
    audio: &Bound<'_, PyAny>,
    sample_rate: f64,
    bands: Vec<(f64, f64, f64)>,
    settings: Option<&Bound<'_, pyo3::types::PyDict>>,
) -> PyResult<Py<PyAny>> {
    crate::catch_panic(|| {
        let simulation_started = Instant::now();
        crate::validate_sample_rate(sample_rate)?;
        if bands.len() != NUM_BANDS {
            return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(format!(
                "expected {NUM_BANDS} EQ bands, got {}",
                bands.len()
            )));
        }
        #[cfg_attr(not(feature = "vad"), allow(unused_mut))]
        let mut audio = crate::py_buffer::vec_f32_1d(audio, "audio")?;
        if audio.iter().any(|sample| !sample.is_finite()) {
            return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                "audio must contain only finite samples",
            ));
        }
        let full_chain = py_dict_bool(settings, "full_chain", false)?;
        let processing_mode = py_dict_string(settings, "processing_mode", "normal")?
            .trim()
            .to_ascii_lowercase();
        if !matches!(processing_mode.as_str(), "normal" | "bypass" | "raw") {
            return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(format!(
                "unknown processing mode {processing_mode:?}; use normal, bypass, or raw"
            )));
        }
        let return_auto_makeup_activity =
            py_dict_bool(settings, "return_auto_makeup_activity", false)?;
        let has_auto_makeup_activity = match settings {
            Some(settings) => settings.get_item("auto_makeup_activity")?.is_some(),
            None => false,
        };
        let has_vad_probabilities = match settings {
            Some(settings) => settings.get_item("vad_probabilities")?.is_some(),
            None => false,
        };
        let configured_vad_probabilities =
            py_dict_f32_vec(settings, "vad_probabilities")?.unwrap_or_default();
        if has_auto_makeup_activity && full_chain {
            return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                "auto_makeup_activity is only valid for downstream simulation (full_chain=false)",
            ));
        }
        if has_auto_makeup_activity && has_vad_probabilities {
            return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                "auto_makeup_activity cannot be combined with vad_probabilities",
            ));
        }
        #[cfg_attr(not(feature = "vad"), allow(unused_mut))]
        let mut frontend_latency_samples = 0_usize;
        let configured_control_block_size = ten_ms_control_block_size(sample_rate);
        let supplied_auto_makeup_activity = py_dict_auto_makeup_activity(
            settings,
            "auto_makeup_activity",
            audio.len().div_ceil(configured_control_block_size),
        )?;
        if (!full_chain || processing_mode == "normal")
            && !configured_vad_probabilities.is_empty()
            && configured_vad_probabilities.len()
                != audio.len().div_ceil(configured_control_block_size)
        {
            return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(format!(
                "expected {} VAD probabilities at the 10 ms cadence, got {}",
                audio.len().div_ceil(configured_control_block_size),
                configured_vad_probabilities.len()
            )));
        }
        #[cfg_attr(not(feature = "vad"), allow(unused_mut))]
        let mut frontend_activity_evidence = if let Some(activity) = supplied_auto_makeup_activity {
            Some(activity)
        } else if !full_chain || processing_mode == "normal" {
            (!configured_vad_probabilities.is_empty()).then(|| {
                configured_vad_probabilities
                    .iter()
                    .map(|probability| AutoMakeupActivityInput {
                        vad_probability: f64::from(*probability),
                        vad_reliability: 1.0,
                        noise_floor_db: -60.0,
                        live_noise_reliability: 0.0,
                    })
                    .collect()
            })
        } else {
            None
        };
        if full_chain && processing_mode == "normal" {
            #[cfg(feature = "vad")]
            {
                let frontend =
                    simulate_input_frontend_with_activity(py, audio, sample_rate, settings)?;
                audio = frontend.rendered;
                frontend_latency_samples = frontend.suppressor_latency;
                frontend_activity_evidence = Some(frontend.activity_evidence);
            }
            #[cfg(not(feature = "vad"))]
            {
                return Err(PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(
                    "full_chain simulation requires the VAD feature",
                ));
            }
        }
        let has_typed_bands = match settings {
            Some(settings) => {
                settings.get_item("eq_bands_v2")?.is_some()
                    || settings.get_item("eq_correction_bands_v2")?.is_some()
                    || settings.get_item("eq_tone_bands_v2")?.is_some()
                    || settings.get_item("correction_bands")?.is_some()
                    || settings.get_item("eq_bands")?.is_some()
            }
            None => false,
        };
        if !has_typed_bands {
            for (index, (frequency, gain_db, q)) in bands.iter().copied().enumerate() {
                validate_eq_frequency_hz(frequency, sample_rate).map_err(|error| {
                    pyo3::exceptions::PyValueError::new_err(format!("Band {index}: {error}"))
                })?;
                validate_eq_gain_db(gain_db).map_err(|error| {
                    pyo3::exceptions::PyValueError::new_err(format!("Band {index}: {error}"))
                })?;
                validate_eq_q(q).map_err(|error| {
                    pyo3::exceptions::PyValueError::new_err(format!("Band {index}: {error}"))
                })?;
            }
        }

        let eq_enabled_default = py_dict_bool(settings, "enabled", defaults::EQ_ENABLED_DEFAULT)?;
        let eq_enabled = py_dict_bool(settings, "eq_enabled", eq_enabled_default)?;
        let correction_configs =
            py_dict_eq_bands_v2_key(settings, "eq_correction_bands_v2", sample_rate)?.or(
                py_dict_eq_bands_v2_key(settings, "correction_bands", sample_rate)?,
            );
        let tone_configs = py_dict_eq_bands_v2_key(settings, "eq_tone_bands_v2", sample_rate)?
            .or(py_dict_eq_bands_v2_key(settings, "eq_bands", sample_rate)?);
        let (correction_bands, tone_bands) = if correction_configs.is_some()
            || tone_configs.is_some()
        {
            let default_bands = || {
                (0..NUM_BANDS)
                    .map(EqBandConfig::default_for_index)
                    .collect::<Vec<_>>()
            };
            let mut correction_configs = correction_configs.unwrap_or_else(default_bands);
            let mut tone_configs = tone_configs.unwrap_or_else(default_bands);
            if let Some(dyn_corr) =
                py_dict_eq_dynamic_bands_key(settings, "eq_correction_dynamic_bands")?
            {
                crate::apply_eq_dynamic_bands(&mut correction_configs, &dyn_corr, sample_rate)?;
            }
            if let Some(dyn_tone) = py_dict_eq_dynamic_bands_key(settings, "eq_tone_dynamic_bands")?
                .or(py_dict_eq_dynamic_bands_key(settings, "eq_dynamic_bands")?)
            {
                crate::apply_eq_dynamic_bands(&mut tone_configs, &dyn_tone, sample_rate)?;
            }
            (
                Some(std::array::from_fn(|index| correction_configs[index])),
                Some(std::array::from_fn(|index| tone_configs[index])),
            )
        } else if let Some(mut configs) = py_dict_eq_bands_v2(settings, sample_rate)? {
            if let Some(dyn_tone) = py_dict_eq_dynamic_bands_key(settings, "eq_tone_dynamic_bands")?
                .or(py_dict_eq_dynamic_bands_key(settings, "eq_dynamic_bands")?)
            {
                crate::apply_eq_dynamic_bands(&mut configs, &dyn_tone, sample_rate)?;
            }
            (
                Some(std::array::from_fn(EqBandConfig::default_for_index)),
                Some(std::array::from_fn(|index| configs[index])),
            )
        } else if let Some(dyn_tone) =
            py_dict_eq_dynamic_bands_key(settings, "eq_tone_dynamic_bands")?
                .or(py_dict_eq_dynamic_bands_key(settings, "eq_dynamic_bands")?)
        {
            let mut tone_configs: Vec<EqBandConfig> = (0..NUM_BANDS)
                .map(EqBandConfig::default_for_index)
                .collect();
            for (index, (frequency, gain_db, q)) in bands.iter().copied().enumerate() {
                tone_configs[index].frequency_hz = frequency;
                tone_configs[index].gain_db = gain_db;
                tone_configs[index].q = q;
            }
            crate::apply_eq_dynamic_bands(&mut tone_configs, &dyn_tone, sample_rate)?;
            (
                Some(std::array::from_fn(EqBandConfig::default_for_index)),
                Some(std::array::from_fn(|index| tone_configs[index])),
            )
        } else {
            (None, None)
        };

        let return_output_audio = py_dict_bool(
            settings,
            "return_output_audio",
            full_chain && processing_mode == "raw",
        )?;
        let bands_arr: [(f64, f64, f64); NUM_BANDS] = std::array::from_fn(|index| bands[index]);
        let params = OfflineChainParams {
            full_chain,
            processing_mode,
            input_pre_filtered: py_dict_bool(settings, "input_pre_filtered", false)?,
            frontend_latency_samples,
            frontend_activity_evidence,
            eq_enabled,
            bands: bands_arr,
            correction_bands,
            tone_bands,
            deesser_enabled: py_dict_bool(
                settings,
                "deesser_enabled",
                defaults::DEESSER_ENABLED_DEFAULT,
            )?,
            deesser_auto_enabled: py_dict_bool(
                settings,
                "deesser_auto_enabled",
                defaults::DEESSER_AUTO_ENABLED_DEFAULT,
            )?,
            deesser_auto_amount: py_dict_f64(
                settings,
                "deesser_auto_amount",
                defaults::DEESSER_AUTO_AMOUNT_DEFAULT,
            )?,
            deesser_low_cut_hz: py_dict_f64(
                settings,
                "deesser_low_cut_hz",
                defaults::DEESSER_LOW_CUT_DEFAULT_HZ,
            )?,
            deesser_high_cut_hz: py_dict_f64(
                settings,
                "deesser_high_cut_hz",
                defaults::DEESSER_HIGH_CUT_DEFAULT_HZ,
            )?,
            deesser_threshold_db: py_dict_f64(
                settings,
                "deesser_threshold_db",
                defaults::DEESSER_THRESHOLD_DEFAULT_DB,
            )?,
            deesser_ratio: py_dict_f64(settings, "deesser_ratio", defaults::DEESSER_RATIO_DEFAULT)?,
            deesser_attack_ms: py_dict_f64(
                settings,
                "deesser_attack_ms",
                defaults::DEESSER_ATTACK_DEFAULT_MS,
            )?,
            deesser_release_ms: py_dict_f64(
                settings,
                "deesser_release_ms",
                defaults::DEESSER_RELEASE_DEFAULT_MS,
            )?,
            deesser_max_reduction_db: py_dict_f64(
                settings,
                "deesser_max_reduction_db",
                defaults::DEESSER_MAX_REDUCTION_DEFAULT_DB,
            )?,
            compressor_enabled: py_dict_bool(
                settings,
                "compressor_enabled",
                defaults::COMPRESSOR_ENABLED_DEFAULT,
            )?,
            compressor_threshold_db: py_dict_f64_in(
                settings,
                "compressor_threshold_db",
                defaults::COMPRESSOR_THRESHOLD_DEFAULT_DB,
                COMPRESSOR_THRESHOLD_MIN_DB,
                COMPRESSOR_THRESHOLD_MAX_DB,
            )?,
            compressor_ratio: py_dict_f64_in(
                settings,
                "compressor_ratio",
                defaults::COMPRESSOR_RATIO_DEFAULT,
                COMPRESSOR_RATIO_MIN,
                COMPRESSOR_RATIO_MAX,
            )?,
            compressor_attack_ms: py_dict_f64_in(
                settings,
                "compressor_attack_ms",
                defaults::COMPRESSOR_ATTACK_DEFAULT_MS,
                COMPRESSOR_ATTACK_MIN_MS,
                COMPRESSOR_ATTACK_MAX_MS,
            )?,
            compressor_release_ms: py_dict_f64_in(
                settings,
                "compressor_release_ms",
                defaults::COMPRESSOR_RELEASE_DEFAULT_MS,
                COMPRESSOR_RELEASE_MIN_MS,
                COMPRESSOR_RELEASE_MAX_MS,
            )?,
            compressor_makeup_gain_db: py_dict_f64_in(
                settings,
                "compressor_makeup_gain_db",
                defaults::COMPRESSOR_MAKEUP_DEFAULT_DB,
                COMPRESSOR_MAKEUP_MIN_DB,
                COMPRESSOR_MAKEUP_MAX_DB,
            )?,
            compressor_adaptive_release: py_dict_bool(
                settings,
                "compressor_adaptive_release",
                defaults::COMPRESSOR_ADAPTIVE_RELEASE_DEFAULT,
            )?,
            compressor_base_release_ms: py_dict_f64_in(
                settings,
                "compressor_base_release_ms",
                defaults::COMPRESSOR_BASE_RELEASE_DEFAULT_MS,
                COMPRESSOR_BASE_RELEASE_MIN_MS,
                COMPRESSOR_BASE_RELEASE_MAX_MS,
            )?,
            compressor_auto_makeup_enabled: py_dict_bool(
                settings,
                "compressor_auto_makeup_enabled",
                defaults::COMPRESSOR_AUTO_MAKEUP_DEFAULT,
            )?,
            compressor_target_lufs: py_dict_f64_in(
                settings,
                "compressor_target_lufs",
                defaults::COMPRESSOR_TARGET_LUFS_DEFAULT,
                COMPRESSOR_TARGET_LUFS_MIN,
                COMPRESSOR_TARGET_LUFS_MAX,
            )?,
            compressor_noise_reference_reliability: py_dict_f64_in(
                settings,
                "compressor_noise_reference_reliability",
                defaults::COMPRESSOR_NOISE_REFERENCE_RELIABILITY_DEFAULT,
                0.0,
                1.0,
            )?,
            compressor_sidechain_highpass_enabled: py_dict_bool(
                settings,
                "compressor_sidechain_highpass_enabled",
                defaults::COMPRESSOR_SIDECHAIN_HIGHPASS_DEFAULT,
            )?,
            warmth_enabled: py_dict_bool(
                settings,
                "warmth_enabled",
                defaults::WARMTH_ENABLED_DEFAULT,
            )?,
            warmth_drive_db: py_dict_f64_in(
                settings,
                "warmth_drive_db",
                defaults::WARMTH_DRIVE_DEFAULT_DB,
                defaults::WARMTH_DRIVE_MIN_DB,
                defaults::WARMTH_DRIVE_MAX_DB,
            )?,
            warmth_character: py_dict_f64_in(
                settings,
                "warmth_character",
                defaults::WARMTH_CHARACTER_DEFAULT,
                defaults::WARMTH_CHARACTER_MIN,
                defaults::WARMTH_CHARACTER_MAX,
            )?,
            warmth_mix: py_dict_f64_in(
                settings,
                "warmth_mix",
                defaults::WARMTH_MIX_DEFAULT,
                defaults::WARMTH_MIX_MIN,
                defaults::WARMTH_MIX_MAX,
            )?,
            limiter_enabled: py_dict_bool(
                settings,
                "limiter_enabled",
                defaults::LIMITER_ENABLED_DEFAULT,
            )?,
            limiter_lookahead_ms: py_dict_f64(settings, "limiter_lookahead_ms", 0.5)?,
            limiter_ceiling_db: py_dict_f64_in(
                settings,
                "limiter_ceiling_db",
                defaults::LIMITER_CEILING_DEFAULT_DB,
                LIMITER_CEILING_MIN_DB,
                LIMITER_CEILING_MAX_DB,
            )?,
            limiter_release_ms: py_dict_f64_in(
                settings,
                "limiter_release_ms",
                defaults::LIMITER_RELEASE_DEFAULT_MS,
                LIMITER_RELEASE_MIN_MS,
                LIMITER_RELEASE_MAX_MS,
            )?,
            limiter_careful_output_enabled: py_dict_bool(
                settings,
                "limiter_careful_output_enabled",
                defaults::LIMITER_CAREFUL_OUTPUT_DEFAULT,
            )?,
            return_output_audio,
            return_auto_makeup_activity,
        };

        let metrics = py
            .detach(move || run_simulate_auto_eq_chain(&audio, sample_rate, &params))
            .map_err(pyo3::exceptions::PyValueError::new_err)?;
        let candidate_runtime_ms = simulation_started.elapsed().as_secs_f64() * 1000.0;

        let diagnostics = pyo3::types::PyDict::new(py);
        diagnostics.set_item("input_sample_peak_db", metrics.input_sample_peak_db)?;
        diagnostics.set_item("input_rms_db", metrics.input_rms_db)?;
        diagnostics.set_item("output_sample_peak_db", metrics.output_sample_peak_db)?;
        diagnostics.set_item("pre_limiter_true_peak_db", metrics.pre_limiter_true_peak_db)?;
        diagnostics.set_item(
            "true_peak_limiter_input_db",
            metrics.true_peak_limiter_input_db,
        )?;
        diagnostics.set_item("output_true_peak_db", metrics.output_true_peak_db)?;
        diagnostics.set_item("output_rms_db", metrics.output_rms_db)?;
        diagnostics.set_item(
            "limiter_effective_ceiling_db",
            metrics.limiter_effective_ceiling_db,
        )?;
        diagnostics.set_item("sample_headroom_db", metrics.sample_headroom_db)?;
        diagnostics.set_item(
            "pre_limiter_true_peak_headroom_db",
            metrics.pre_limiter_true_peak_headroom_db,
        )?;
        diagnostics.set_item("true_peak_headroom_db", metrics.true_peak_headroom_db)?;
        diagnostics.set_item(
            "limiter_gain_reduction_db",
            metrics.limiter_gain_reduction_db,
        )?;
        diagnostics.set_item(
            "true_peak_limiter_gain_reduction_db",
            metrics.true_peak_limiter_gain_reduction_db,
        )?;
        diagnostics.set_item("true_peak_limited_events", metrics.true_peak_limited_events)?;
        diagnostics.set_item(
            "compressor_gain_reduction_db",
            metrics.compressor_gain_reduction_db,
        )?;
        diagnostics.set_item(
            "deesser_gain_reduction_db",
            metrics.deesser_gain_reduction_db,
        )?;
        diagnostics.set_item(
            "compressor_gain_reduction_median_db",
            metrics.compressor_gain_reduction_median_db,
        )?;
        diagnostics.set_item(
            "compressor_gain_reduction_p95_db",
            metrics.compressor_gain_reduction_p95_db,
        )?;
        diagnostics.set_item(
            "compressor_gain_reduction_active_ratio",
            metrics.compressor_gain_reduction_active_ratio,
        )?;
        diagnostics.set_item("active_output_gain_db", metrics.active_output_gain_db)?;
        diagnostics.set_item(
            "silence_analysis_block_count",
            metrics.silence_analysis_block_count,
        )?;
        diagnostics.set_item("silence_level_delta_db", metrics.silence_level_delta_db)?;
        diagnostics.set_item(
            "compressor_pumping_score_db",
            metrics.compressor_pumping_score_db,
        )?;
        diagnostics.set_item("non_finite_output", metrics.non_finite_output)?;
        diagnostics.set_item("candidate_runtime_ms", candidate_runtime_ms)?;
        diagnostics.set_item(
            "deesser_gain_reduction_median_db",
            metrics.deesser_gain_reduction_median_db,
        )?;
        diagnostics.set_item(
            "deesser_gain_reduction_p95_db",
            metrics.deesser_gain_reduction_p95_db,
        )?;
        diagnostics.set_item("analysis_block_ms", metrics.analysis_block_ms)?;
        diagnostics.set_item("chain_latency_samples", metrics.chain_latency_samples)?;
        diagnostics.set_item(
            "suppressor_latency_samples",
            metrics.suppressor_latency_samples,
        )?;
        diagnostics.set_item("full_chain", metrics.full_chain)?;
        diagnostics.set_item("processing_mode", metrics.processing_mode)?;
        diagnostics.set_item("tail_flush_samples", metrics.tail_flush_samples)?;
        diagnostics.set_item(
            "active_analysis_threshold_db",
            metrics.active_analysis_threshold_db,
        )?;
        diagnostics.set_item(
            "active_analysis_block_count",
            metrics.active_analysis_block_count,
        )?;
        diagnostics.set_item("processed_samples", metrics.processed_samples)?;
        if return_auto_makeup_activity {
            match metrics.auto_makeup_activity {
                Some(activity) => diagnostics.set_item(
                    "auto_makeup_activity",
                    serialize_auto_makeup_activity(&activity),
                )?,
                None => diagnostics.set_item("auto_makeup_activity", py.None())?,
            }
        }
        if let Some(output_audio) = metrics.output_audio {
            diagnostics.set_item(
                "output_audio",
                crate::py_buffer::to_py_f32_array(py, &output_audio)?,
            )?;
        }
        Ok(diagnostics.into_any().unbind())
    })
}

/// Analyze an offline capture with the same stateful Silero VAD used by the
/// realtime gate. The returned probabilities are one value per model window;
/// the final partial window is zero-padded so callers can map every sample of
/// a capture to a posterior without inventing a second VAD implementation.
#[cfg(feature = "vad")]
#[pyfunction]
#[pyo3(signature = (audio, sample_rate, threshold=0.48))]
pub fn analyze_vad_probabilities(
    py: Python<'_>,
    audio: &Bound<'_, PyAny>,
    sample_rate: u32,
    threshold: f32,
) -> PyResult<Vec<f32>> {
    crate::catch_panic(|| {
        if sample_rate == 0 {
            return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                "sample_rate must be positive",
            ));
        }
        let samples = crate::py_buffer::vec_f32_1d(audio, "audio")?;

        let probabilities =
            py.detach(move || silero_offline_probabilities(&samples, sample_rate, threshold));

        probabilities.map_err(|error| match error {
            OfflineVadError::Input(message) => {
                PyErr::new::<pyo3::exceptions::PyValueError, _>(message)
            }
            OfflineVadError::Model(error) => PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(
                format!("Silero VAD offline analysis failed: {error}"),
            ),
        })
    })
}

/// Why `silero_offline_probabilities` produced no posteriors.
#[cfg(feature = "vad")]
#[derive(Debug)]
pub(crate) enum OfflineVadError {
    /// The threshold or the audio is unusable; the model never ran.
    Input(&'static str),
    /// The model failed to load or to process a window.
    Model(String),
}

/// One clamped posterior per model window of `samples`, zero-padding the
/// last, for a threshold in `0..=1` and finite samples.
#[cfg(feature = "vad")]
pub(crate) fn silero_offline_probabilities(
    samples: &[f32],
    sample_rate: u32,
    threshold: f32,
) -> Result<Vec<f32>, OfflineVadError> {
    if !threshold.is_finite() || !(0.0..=1.0).contains(&threshold) {
        return Err(OfflineVadError::Input(
            "threshold must be finite and between 0 and 1",
        ));
    }
    if samples.iter().any(|sample| !sample.is_finite()) {
        return Err(OfflineVadError::Input(
            "audio must contain only finite samples",
        ));
    }
    crate::dsp::vad::with_cached_offline_silero_vad(sample_rate, 0.5, |vad| {
        let window_size = vad.window_size().max(1);
        let frame_count = samples.len().div_ceil(window_size);
        let mut frame = vec![0.0_f32; window_size];
        let mut probabilities = Vec::with_capacity(frame_count);

        for chunk in samples.chunks(window_size) {
            frame.fill(0.0);
            frame[..chunk.len()].copy_from_slice(chunk);
            let probability = vad.process(&frame).map_err(|error| error.to_string())?;
            probabilities.push(probability.clamp(0.0, 1.0));
        }

        Ok(probabilities)
    })
    .map_err(OfflineVadError::Model)
}

#[cfg(test)]
mod compressor_metric_tests {
    use super::compressor_pumping_score;

    #[test]
    fn pumping_score_is_zero_for_steady_gain_reduction() {
        let trace = vec![3.0_f32; 250];
        assert_eq!(compressor_pumping_score(&trace, 50.0), 0.0);
    }

    #[test]
    fn pumping_score_focuses_on_fast_gain_modulation() {
        let fast = (0..500)
            .map(|index| 3.0 + (2.0 * std::f32::consts::PI * 4.0 * index as f32 / 50.0).sin())
            .collect::<Vec<_>>();
        let slow = (0..500)
            .map(|index| 3.0 + (2.0 * std::f32::consts::PI * 0.2 * index as f32 / 50.0).sin())
            .collect::<Vec<_>>();

        assert!(
            compressor_pumping_score(&fast, 50.0) > 2.0 * compressor_pumping_score(&slow, 50.0)
        );
    }

    #[test]
    fn pumping_score_uses_trace_cadence_for_known_modulation() {
        for frequency in [0.2, 4.0, 18.0] {
            let score = |cadence: f32| {
                let trace = (0..(10.0 * cadence) as usize)
                    .map(|n| {
                        3.0 + (2.0 * std::f32::consts::PI * frequency * n as f32 / cadence).sin()
                    })
                    .collect::<Vec<_>>();
                compressor_pumping_score(&trace, cadence)
            };
            let fifty = score(50.0);
            let hundred = score(100.0);
            assert!(
                (fifty - hundred).abs() / fifty < 0.25,
                "{frequency} Hz: 20ms={fifty}, 10ms={hundred}"
            );
        }
    }
}

/// Python-exposed audio processor.
///
/// Frozen: every method takes `&self`, so a worker thread can start, stop or
/// recover the streams (without the GIL) while the GUI thread reads meters.
#[pyclass(name = "AudioProcessor", frozen)]
pub struct PyAudioProcessor {
    pub(super) processor: AudioProcessor,
}

#[pymethods]
impl PyAudioProcessor {
    #[new]
    fn new() -> Self {
        Self {
            processor: AudioProcessor::new(),
        }
    }

    /// Start audio processing
    #[pyo3(signature = (
        input_device=None,
        output_device=None,
        input_device_name_ordinal=0,
        output_device_name_ordinal=0,
        input_device_endpoint_id=None,
        output_device_endpoint_id=None,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn start(
        &self,
        py: Python<'_>,
        input_device: Option<&str>,
        output_device: Option<&str>,
        input_device_name_ordinal: u32,
        output_device_name_ordinal: u32,
        input_device_endpoint_id: Option<&str>,
        output_device_endpoint_id: Option<&str>,
    ) -> PyResult<String> {
        // Opening streams can take seconds; keep the GIL free meanwhile.
        py.detach(|| {
            crate::catch_panic(|| {
                self.processor
                    .start_with_device_ordinals_and_ids(
                        input_device,
                        input_device_name_ordinal,
                        input_device_endpoint_id,
                        output_device,
                        output_device_name_ordinal,
                        output_device_endpoint_id,
                    )
                    .map_err(PyErr::new::<pyo3::exceptions::PyRuntimeError, _>)
            })
        })
    }

    /// Stop audio processing
    fn stop(&self, py: Python<'_>) -> PyResult<()> {
        // Joining the DSP thread and closing streams can take a moment.
        py.detach(|| {
            crate::catch_panic(|| {
                self.processor.stop();
                Ok(())
            })
        })
    }

    /// Check if running
    fn is_running(&self) -> bool {
        self.processor.is_running()
    }

    /// Get active input device name for the running stream.
    fn get_active_input_device(&self) -> Option<String> {
        self.processor.active_input_device_name()
    }

    /// Get the stable endpoint ID for the running input stream, when present.
    fn get_active_input_device_endpoint_id(&self) -> Option<String> {
        self.processor.active_input_device_endpoint_id()
    }

    /// Get the selected input friendly-name ordinal for the running stream.
    fn get_active_input_device_name_ordinal(&self) -> Option<u32> {
        self.processor.active_input_device_name_ordinal()
    }

    /// Get active output device name for the running stream.
    fn get_active_output_device(&self) -> Option<String> {
        self.processor.active_output_device_name()
    }

    /// Get the stable endpoint ID for the running output stream, when present.
    fn get_active_output_device_endpoint_id(&self) -> Option<String> {
        self.processor.active_output_device_endpoint_id()
    }

    /// Get the selected output friendly-name ordinal for the running stream.
    fn get_active_output_device_name_ordinal(&self) -> Option<u32> {
        self.processor.active_output_device_name_ordinal()
    }

    /// Get sample rate
    fn sample_rate(&self) -> u32 {
        self.processor.sample_rate()
    }

    /// Set master bypass
    fn set_bypass(&self, bypass: bool) {
        self.processor.set_bypass(bypass);
    }

    /// Get bypass state
    fn is_bypass(&self) -> bool {
        self.processor.is_bypass()
    }

    fn set_raw_monitor_enabled(&self, enabled: bool) {
        self.processor.set_raw_monitor_enabled(enabled);
    }

    fn is_raw_monitor_enabled(&self) -> bool {
        self.processor.is_raw_monitor_enabled()
    }

    fn set_input_channel_mode(&self, mode: &str) -> PyResult<()> {
        let mode = InputChannelMode::from_id(mode).ok_or_else(|| {
            PyErr::new::<pyo3::exceptions::PyValueError, _>(format!(
                "Invalid input channel mode: {mode}"
            ))
        })?;
        self.processor.set_input_channel_mode(mode);
        Ok(())
    }

    fn get_input_channel_mode(&self) -> String {
        self.processor.input_channel_mode().id().to_string()
    }

    fn set_input_cleanup_mode(&self, mode: &str) -> PyResult<()> {
        let mode = InputCleanupMode::from_id(mode).ok_or_else(|| {
            PyErr::new::<pyo3::exceptions::PyValueError, _>(format!(
                "Invalid input cleanup mode: {mode}"
            ))
        })?;
        self.processor.set_input_cleanup_mode(mode);
        Ok(())
    }

    fn get_input_cleanup_mode(&self) -> String {
        self.processor.input_cleanup_mode().id().to_string()
    }

    fn set_input_exclusive_mode(&self, enabled: bool) {
        self.processor.set_input_exclusive_mode(enabled);
    }

    fn is_input_exclusive_mode(&self) -> bool {
        self.processor.is_input_exclusive_mode()
    }

    // === VAD Gate Controls ===

    /// Get VAD speech probability (0.0-1.0)
    #[cfg(feature = "vad")]
    fn get_vad_probability(&self) -> f32 {
        self.processor.get_vad_probability()
    }

    /// Check whether a fresh VAD probability result is available to the realtime gate
    #[cfg(feature = "vad")]
    fn is_vad_available(&self) -> bool {
        self.processor.is_vad_available()
    }

    /// Check whether the VAD backend is loaded and healthy
    #[cfg(feature = "vad")]
    fn is_vad_backend_available(&self) -> bool {
        self.processor.is_vad_backend_available()
    }

    /// Enable/disable auto-threshold mode (automatically adjusts gate threshold based on noise floor)
    #[cfg(feature = "vad")]
    fn set_auto_threshold(&self, enabled: bool) {
        self.processor.set_auto_threshold(enabled);
    }

    /// Get current noise floor estimate (in dB)
    #[cfg(feature = "vad")]
    fn get_noise_floor(&self) -> f32 {
        self.processor.get_noise_floor()
    }

    /// Check if auto-threshold is enabled
    #[cfg(feature = "vad")]
    fn auto_threshold_enabled(&self) -> bool {
        self.processor.auto_threshold_enabled()
    }

    /// Get current VAD pre-gain
    #[cfg(feature = "vad")]
    fn vad_pre_gain(&self) -> f32 {
        self.processor.vad_pre_gain()
    }

    // === RNNoise ===

    fn set_rnnoise_enabled(&self, enabled: bool) {
        self.processor.set_rnnoise_enabled(enabled);
    }

    fn is_rnnoise_enabled(&self) -> bool {
        self.processor.is_rnnoise_enabled()
    }

    /// Set RNNoise wet/dry mix strength (0.0 = fully dry, 1.0 = fully wet)
    fn set_rnnoise_strength(&self, strength: f64) {
        self.processor.set_rnnoise_strength(strength as f32);
    }

    /// Get current RNNoise strength
    fn get_rnnoise_strength(&self) -> f64 {
        self.processor.get_rnnoise_strength() as f64
    }

    /// Set DeepFilter attenuation limit in dB (6.0 to 30.0).
    fn set_noise_suppression_attenuation_limit_db(&self, limit_db: f32) -> PyResult<()> {
        crate::catch_panic(|| {
            self.processor
                .set_noise_suppression_attenuation_limit_db(limit_db)
                .map_err(PyErr::new::<pyo3::exceptions::PyValueError, _>)
        })
    }

    /// Get current DeepFilter attenuation limit in dB.
    fn get_noise_suppression_attenuation_limit_db(&self) -> f32 {
        self.processor.get_noise_suppression_attenuation_limit_db()
    }

    /// Set noise suppression model by name ("rnnoise" or "deepfilter")
    fn set_noise_model(&self, py: Python<'_>, model: &str) -> PyResult<bool> {
        // Building a DeepFilter engine loads a DLL and a model; keep the GIL free.
        py.detach(|| {
            crate::catch_panic(|| {
                Ok(match NoiseModel::from_id(model) {
                    Some(m) => self.processor.set_noise_model(m),
                    None => false,
                })
            })
        })
    }

    /// Get current noise model name
    fn get_noise_model(&self) -> String {
        self.processor.get_noise_model().id().to_string()
    }

    /// List available noise models: [(id, display_name), ...]
    fn list_noise_models(&self, py: Python<'_>) -> PyResult<Vec<(String, String)>> {
        py.detach(|| crate::catch_panic(|| Ok(self.processor.list_noise_models())))
    }

    // === Wave 1 & v1.30 Opt-In DSP Controls ===

    /// Configure acoustic echo cancellation (AEC3) settings.
    #[pyo3(signature = (enabled, suppression_mode = 1, fixed_delay_ms = 0.0, reference_device_name = None))]
    pub fn set_aec_settings(
        &self,
        py: Python<'_>,
        enabled: bool,
        suppression_mode: u8,
        fixed_delay_ms: f32,
        reference_device_name: Option<String>,
    ) -> PyResult<()> {
        py.detach(|| {
            crate::catch_panic(|| {
                if suppression_mode > 2 {
                    return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                        "suppression_mode must be 0, 1, or 2",
                    ));
                }
                if !fixed_delay_ms.is_finite() {
                    return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                        "fixed_delay_ms must be finite",
                    ));
                }
                let prev_enabled = self.processor.shared.aec.enabled.load(Ordering::Acquire);
                let prev_ref = self
                    .processor
                    .shared
                    .aec
                    .reference_device_name
                    .lock()
                    .ok()
                    .and_then(|guard| guard.clone());
                let ref_changed = prev_ref != reference_device_name;
                if let Ok(mut guard) = self.processor.shared.aec.reference_device_name.lock() {
                    *guard = reference_device_name;
                }
                self.processor
                    .shared
                    .aec
                    .enabled
                    .store(enabled, Ordering::Release);
                self.processor
                    .shared
                    .aec
                    .rt_control
                    .publish(super::control::AecControlState {
                        enabled,
                        suppression_mode,
                        fixed_delay_ms: fixed_delay_ms.clamp(0.0, 500.0),
                    });
                self.processor
                    .shared
                    .aec
                    .dirty
                    .store(true, Ordering::Release);
                if self.processor.is_running()
                    && (enabled != prev_enabled || (enabled && ref_changed))
                {
                    self.processor
                        .reconfigure_aec_loopback(enabled)
                        .map_err(PyErr::new::<pyo3::exceptions::PyRuntimeError, _>)?;
                }
                Ok(())
            })
        })
    }

    /// Enable or disable DeepFilter recurrent-state Voice Hold (default false).
    pub fn set_deepfilter_voice_hold_enabled(&self, enabled: bool) -> PyResult<()> {
        crate::catch_panic(|| {
            self.processor
                .shared
                .suppressor
                .df_voice_hold_enabled
                .store(enabled, Ordering::Release);
            self.processor
                .shared
                .suppressor
                .dirty
                .store(true, Ordering::Release);
            Ok(())
        })
    }

    /// Enable or disable DeepFilter worker-side adaptive CPU ladder (default false).
    pub fn set_deepfilter_adaptive_ladder_enabled(&self, enabled: bool) -> PyResult<()> {
        crate::catch_panic(|| {
            self.processor
                .shared
                .suppressor
                .df_adaptive_ladder_enabled
                .store(enabled, Ordering::Release);
            self.processor
                .shared
                .suppressor
                .dirty
                .store(true, Ordering::Release);
            Ok(())
        })
    }

    /// Configure opt-in VoiceGuard click ducking, pop guard, and speech-protection blend.
    #[pyo3(signature = (
        click_ducking_enabled = false,
        pop_guard_enabled = false,
        speech_protection_enabled = false,
        click_max_attenuation_db = 12.0,
        pop_max_hpf_hz = 150.0,
        max_speech_attenuation_db = 15.0,
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn set_voice_guard_settings(
        &self,
        click_ducking_enabled: bool,
        pop_guard_enabled: bool,
        speech_protection_enabled: bool,
        click_max_attenuation_db: f32,
        pop_max_hpf_hz: f32,
        max_speech_attenuation_db: f32,
    ) -> PyResult<()> {
        crate::catch_panic(|| {
            if !click_max_attenuation_db.is_finite()
                || !pop_max_hpf_hz.is_finite()
                || !max_speech_attenuation_db.is_finite()
            {
                return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                    "VoiceGuard numeric parameters must be finite",
                ));
            }
            self.processor.shared.voice_guard.rt_control.publish(
                super::control::VoiceGuardControlState {
                    click_ducking_enabled,
                    pop_guard_enabled,
                    speech_protection_enabled,
                    click_max_attenuation_db,
                    pop_max_hpf_hz,
                    max_speech_attenuation_db,
                },
            );
            self.processor
                .shared
                .voice_guard
                .dirty
                .store(true, Ordering::Release);
            Ok(())
        })
    }

    // === EQ ===

    fn set_eq_enabled(&self, enabled: bool) {
        self.processor.set_eq_enabled(enabled);
    }

    fn is_eq_enabled(&self) -> bool {
        self.processor.is_eq_enabled()
    }

    fn get_eq_band_config(&self, band: usize) -> Option<(String, f64, f64, f64, u8, bool)> {
        self.processor.get_eq_band_config(band).map(|config| {
            (
                config.filter_type.name().to_string(),
                config.frequency_hz,
                config.gain_db,
                config.q,
                config.slope_db_per_octave,
                config.enabled,
            )
        })
    }

    /// Return all 10 tone EQ band configs as dicts including dynamic EQ fields.
    fn get_eq_band_configs(&self, py: Python<'_>) -> PyResult<Vec<Py<pyo3::types::PyDict>>> {
        crate::catch_panic(|| {
            let mut out = Vec::with_capacity(NUM_BANDS);
            for config in self.processor.get_eq_band_configs() {
                let dict = pyo3::types::PyDict::new(py);
                dict.set_item("filter_type", config.filter_type.name())?;
                dict.set_item("frequency_hz", config.frequency_hz)?;
                dict.set_item("gain_db", config.gain_db)?;
                dict.set_item("q", config.q)?;
                dict.set_item("slope_db_per_octave", config.slope_db_per_octave)?;
                dict.set_item("enabled", config.enabled)?;
                dict.set_item("dynamic_enabled", config.dynamic_enabled)?;
                dict.set_item("dynamic_threshold_db", config.dynamic_threshold_db)?;
                dict.set_item("dynamic_range_db", config.dynamic_range_db)?;
                dict.set_item("dynamic_attack_ms", config.dynamic_attack_ms)?;
                dict.set_item("dynamic_release_ms", config.dynamic_release_ms)?;
                out.push(dict.unbind());
            }
            Ok(out)
        })
    }

    /// Configure dynamic EQ parameters for a single tone EQ band.
    fn set_eq_band_dynamic(
        &self,
        band: usize,
        enabled: bool,
        threshold_db: f64,
        range_db: f64,
        attack_ms: f64,
        release_ms: f64,
    ) -> PyResult<()> {
        crate::catch_panic(|| {
            self.processor.set_eq_band_dynamic(
                band,
                enabled,
                threshold_db,
                range_db,
                attack_ms,
                release_ms,
            )
        })
    }

    /// Get dynamic EQ parameters for a single tone EQ band.
    fn get_eq_band_dynamic(&self, band: usize) -> Option<(bool, f64, f64, f64, f64)> {
        self.processor.get_eq_band_dynamic(band)
    }

    /// Get live per-band dynamic EQ gain offsets in dB.
    fn get_eq_dynamic_gains_db(&self) -> Vec<f32> {
        self.processor.get_eq_dynamic_gains_db()
    }

    /// Apply complete typed EQ settings for all 10 bands.
    ///
    /// Each tuple is (filter_type, frequency_hz, gain_db, q,
    /// slope_db_per_octave, enabled). Existing per-band dynamic settings are
    /// preserved.
    fn apply_eq_settings_v2(&self, bands: Vec<(String, f64, f64, f64, u8, bool)>) -> PyResult<()> {
        crate::catch_panic(|| {
            let parsed = crate::parse_eq_v2_bands(&bands, self.processor.sample_rate as f64)?;
            self.processor
                .apply_eq_settings_v2_preserving_dynamic(parsed)
        })
    }

    /// Apply independent microphone correction and user tone EQ stages.
    ///
    /// Each tuple is (filter_type, frequency_hz, gain_db, q,
    /// slope_db_per_octave, enabled). Both lists must contain exactly ten
    /// bands; validation completes before either layer is published. Existing
    /// per-band dynamic settings are preserved.
    fn apply_eq_layers(
        &self,
        correction_bands: Vec<(String, f64, f64, f64, u8, bool)>,
        tone_bands: Vec<(String, f64, f64, f64, u8, bool)>,
    ) -> PyResult<()> {
        crate::catch_panic(|| {
            let sample_rate = self.processor.sample_rate as f64;
            let correction = crate::parse_eq_v2_bands(&correction_bands, sample_rate)?;
            let tone = crate::parse_eq_v2_bands(&tone_bands, sample_rate)?;
            self.processor
                .apply_eq_layers_preserving_dynamic(correction, tone)
        })
    }

    /// Apply a complete de-esser configuration as one atomic update.
    ///
    /// `settings` needs the de-esser state keys: enabled, auto_enabled,
    /// auto_amount, low_cut_hz, high_cut_hz, threshold_db, ratio, attack_ms,
    /// release_ms and max_reduction_db. Values are clamped like the single
    /// setters; the DSP thread never sees a partly applied combination.
    pub(super) fn apply_deesser_settings(
        &self,
        settings: &Bound<'_, pyo3::types::PyDict>,
    ) -> PyResult<()> {
        crate::catch_panic(|| {
            let requested = DeesserControlState {
                enabled: py_required(settings, "enabled")?.extract()?,
                auto_enabled: py_required(settings, "auto_enabled")?.extract()?,
                auto_amount: py_required(settings, "auto_amount")?.extract()?,
                low_cut_hz: py_required(settings, "low_cut_hz")?.extract()?,
                high_cut_hz: py_required(settings, "high_cut_hz")?.extract()?,
                threshold_db: py_required(settings, "threshold_db")?.extract()?,
                ratio: py_required(settings, "ratio")?.extract()?,
                attack_ms: py_required(settings, "attack_ms")?.extract()?,
                release_ms: py_required(settings, "release_ms")?.extract()?,
                max_reduction_db: py_required(settings, "max_reduction_db")?.extract()?,
            };
            self.processor.apply_deesser_settings(&requested);
            Ok(())
        })
    }

    /// Apply a complete compressor configuration as one atomic update.
    ///
    /// `settings` needs the compressor state keys: enabled, threshold_db,
    /// ratio, attack_ms, adaptive_release, base_release_ms, release_ms,
    /// makeup_gain_db, sidechain_highpass_enabled, auto_makeup_enabled,
    /// target_lufs and noise_reference_reliability. `base_release_ms` is used
    /// when adaptive_release is on and `release_ms` otherwise.
    fn apply_compressor_settings(&self, settings: &Bound<'_, pyo3::types::PyDict>) -> PyResult<()> {
        crate::catch_panic(|| {
            let adaptive_release: bool = py_required(settings, "adaptive_release")?.extract()?;
            let release_key = if adaptive_release {
                "base_release_ms"
            } else {
                "release_ms"
            };
            let requested = CompressorControlState {
                enabled: py_required(settings, "enabled")?.extract()?,
                threshold_db: py_required(settings, "threshold_db")?.extract()?,
                ratio: py_required(settings, "ratio")?.extract()?,
                attack_ms: py_required(settings, "attack_ms")?.extract()?,
                base_release_ms: py_required(settings, release_key)?.extract()?,
                makeup_gain_db: py_required(settings, "makeup_gain_db")?.extract()?,
                adaptive_release,
                auto_makeup_enabled: py_required(settings, "auto_makeup_enabled")?.extract()?,
                target_lufs: py_required(settings, "target_lufs")?.extract()?,
                noise_reference_reliability: py_required(settings, "noise_reference_reliability")?
                    .extract()?,
                sidechain_highpass_enabled: py_required(settings, "sidechain_highpass_enabled")?
                    .extract()?,
            };
            self.processor.apply_compressor_settings(&requested);
            Ok(())
        })
    }

    /// Apply a complete gate configuration as one atomic update.
    ///
    /// `settings` needs the gate state keys: enabled, threshold_db, attack_ms,
    /// release_ms and, with VAD, gate_mode, vad_threshold, vad_hold_time_ms,
    /// vad_pre_gain, auto_threshold_enabled and gate_margin_db.
    fn apply_gate_settings(&self, settings: &Bound<'_, pyo3::types::PyDict>) -> PyResult<()> {
        crate::catch_panic(|| {
            #[cfg(feature = "vad")]
            let gate_mode = py_required(settings, "gate_mode")?.extract::<u8>()?;
            #[cfg(feature = "vad")]
            let gate_mode = GateMode::from_u8(gate_mode).ok_or_else(|| {
                PyErr::new::<pyo3::exceptions::PyValueError, _>(format!(
                    "unknown gate mode {gate_mode}; use 0, 1, or 2"
                ))
            })?;
            let range_db = match settings.get_item("range_db")? {
                Some(value) => value.extract()?,
                None => defaults::GATE_RANGE_DEFAULT_DB,
            };
            let requested = GateControlState {
                enabled: py_required(settings, "enabled")?.extract()?,
                threshold_db: py_required(settings, "threshold_db")?.extract()?,
                range_db,
                attack_ms: py_required(settings, "attack_ms")?.extract()?,
                release_ms: py_required(settings, "release_ms")?.extract()?,
                #[cfg(feature = "vad")]
                gate_mode,
                #[cfg(feature = "vad")]
                vad_threshold: py_required(settings, "vad_threshold")?.extract()?,
                #[cfg(feature = "vad")]
                hold_ms: py_required(settings, "vad_hold_time_ms")?.extract()?,
                #[cfg(feature = "vad")]
                pre_gain: py_required(settings, "vad_pre_gain")?.extract()?,
                #[cfg(feature = "vad")]
                auto_threshold: py_required(settings, "auto_threshold_enabled")?.extract()?,
                #[cfg(feature = "vad")]
                margin_db: py_required(settings, "gate_margin_db")?.extract()?,
            };
            self.processor.apply_gate_settings(&requested);
            Ok(())
        })
    }

    // === De-Esser ===

    fn get_deesser_low_cut_hz(&self) -> f64 {
        self.processor.get_deesser_low_cut_hz()
    }

    fn get_deesser_high_cut_hz(&self) -> f64 {
        self.processor.get_deesser_high_cut_hz()
    }

    fn get_deesser_auto_amount(&self) -> f64 {
        self.processor.get_deesser_auto_amount()
    }

    fn get_deesser_gain_reduction_db(&self) -> f32 {
        self.processor.get_deesser_gain_reduction_db()
    }

    // === Compressor ===

    fn is_compressor_enabled(&self) -> bool {
        self.processor.is_compressor_enabled()
    }

    /// Get compressor release time.
    ///
    /// Note: When adaptive release is enabled, this returns the base release time.
    /// Use get_compressor_current_release() for the actual adaptive release time.
    fn get_compressor_release(&self) -> f64 {
        self.processor.get_compressor_release()
    }

    /// Get current compressor release time (adaptive or base, in milliseconds)
    fn get_compressor_current_release(&self) -> f64 {
        let release_raw = self
            .processor
            .shared
            .compressor
            .current_release_ms
            .load(Ordering::Relaxed);
        release_raw as f64 / 10.0 // Convert back from 0.1ms resolution
    }

    // === Auto Makeup Gain ===

    /// Get compressor auto makeup gain mode
    fn get_compressor_auto_makeup_enabled(&self) -> bool {
        self.processor.get_compressor_auto_makeup_enabled()
    }

    /// Get compressor current LUFS
    fn get_compressor_current_lufs(&self) -> f64 {
        self.processor.get_compressor_current_lufs()
    }

    /// Get compressor current makeup gain
    fn get_compressor_current_makeup_gain(&self) -> f64 {
        self.processor.get_compressor_current_makeup_gain()
    }

    // === Warmth ===

    fn set_warmth_enabled(&self, enabled: bool) {
        self.processor.set_warmth_enabled(enabled);
    }

    fn is_warmth_enabled(&self) -> bool {
        self.processor.is_warmth_enabled()
    }

    fn set_warmth_drive_db(&self, drive_db: f64) {
        self.processor.set_warmth_drive_db(drive_db);
    }

    fn get_warmth_drive_db(&self) -> f64 {
        self.processor.get_warmth_drive_db()
    }

    fn set_warmth_character(&self, character: f64) {
        self.processor.set_warmth_character(character);
    }

    fn get_warmth_character(&self) -> f64 {
        self.processor.get_warmth_character()
    }

    fn set_warmth_mix(&self, mix: f64) {
        self.processor.set_warmth_mix(mix);
    }

    fn get_warmth_mix(&self) -> f64 {
        self.processor.get_warmth_mix()
    }

    /// Apply a complete warmth configuration as one atomic update.
    ///
    /// `settings` needs the warmth state keys: enabled, drive_db, character,
    /// and mix. Values are clamped like the single setters; the DSP thread
    /// never sees a partly applied combination.
    fn apply_warmth_settings(&self, settings: &Bound<'_, pyo3::types::PyDict>) -> PyResult<()> {
        crate::catch_panic(|| {
            let enabled: bool = py_required(settings, "enabled")?.extract()?;
            let drive_db: f64 = py_required(settings, "drive_db")?.extract()?;
            let character: f64 = py_required(settings, "character")?.extract()?;
            let mix: f64 = py_required(settings, "mix")?.extract()?;
            self.processor
                .apply_warmth_settings(enabled, drive_db, character, mix);
            Ok(())
        })
    }

    // === Limiter ===

    fn set_limiter_enabled(&self, enabled: bool) {
        self.processor.set_limiter_enabled(enabled);
    }

    fn is_limiter_enabled(&self) -> bool {
        self.processor.is_limiter_enabled()
    }

    fn set_limiter_ceiling(&self, ceiling_db: f64) {
        self.processor.set_limiter_ceiling(ceiling_db);
    }

    fn set_limiter_release(&self, release_ms: f64) {
        self.processor.set_limiter_release(release_ms);
    }

    fn set_limiter_careful_output_enabled(&self, enabled: bool) {
        self.processor.set_limiter_careful_output_enabled(enabled);
    }

    fn get_limiter_effective_ceiling_db(&self) -> f64 {
        self.processor.limiter_effective_ceiling_db()
    }

    // === Metering ===

    fn get_input_peak_db(&self) -> f32 {
        self.processor.get_input_peak_db()
    }

    fn get_input_rms_db(&self) -> f32 {
        self.processor.get_input_rms_db()
    }

    fn get_output_peak_db(&self) -> f32 {
        self.processor.get_output_peak_db()
    }

    fn get_output_rms_db(&self) -> f32 {
        self.processor.get_output_rms_db()
    }

    /// Bands of the input analyser's spectrum.
    #[staticmethod]
    fn input_spectrum_bin_count() -> usize {
        INPUT_SPECTRUM_BIN_COUNT
    }

    /// Fill `out` with the centre frequency of every band, in Hz.
    #[staticmethod]
    fn input_spectrum_bin_frequencies(out: &Bound<'_, PyAny>) -> PyResult<()> {
        crate::catch_panic(|| {
            let buf = writable_band_buffer(out)?;
            buf.copy_from_slice(out.py(), &input_spectrum_bin_frequencies())
                .map_err(|_| pyo3::exceptions::PyValueError::new_err(band_array_error()))
        })
    }

    /// Copy the input analyser's latest spectrum (dBFS per band) into `out`;
    /// returns the frame's sequence number, or 0 when there is no frame.
    fn read_input_spectrum(&self, out: &Bound<'_, PyAny>) -> PyResult<u64> {
        crate::catch_panic(|| {
            let buf = writable_band_buffer(out)?;
            let mut bands = [0.0_f32; INPUT_SPECTRUM_BIN_COUNT];
            let sequence = self.processor.read_input_spectrum(&mut bands);
            buf.copy_from_slice(out.py(), &bands)
                .map_err(|_| pyo3::exceptions::PyValueError::new_err(band_array_error()))?;
            Ok(sequence)
        })
    }

    fn take_input_peak_since_read(&self) -> f32 {
        self.processor.take_input_peak_since_read()
    }

    fn take_output_pre_limiter_peak_since_read(&self) -> f32 {
        self.processor.take_output_pre_limiter_peak_since_read()
    }

    fn take_output_peak_since_read(&self) -> f32 {
        self.processor.take_output_peak_since_read()
    }

    fn get_input_full_scale_count(&self) -> u64 {
        self.processor.get_input_full_scale_count()
    }

    fn get_output_full_scale_count(&self) -> u64 {
        self.processor.get_output_full_scale_count()
    }

    /// Capture all live 60 Hz meter/reduction/VAD/peak/full-scale/dynamic-EQ values in one call.
    ///
    /// When `consume_peaks` is `True`, atomically swaps and clears the three peak-since-read
    /// holds; only the single authorized meter tick should pass `True`.
    #[pyo3(signature = (consume_peaks=false))]
    fn get_live_telemetry(&self, consume_peaks: bool) -> PyResult<super::LiveTelemetrySnapshot> {
        crate::catch_panic(|| Ok(self.processor.get_live_telemetry(consume_peaks)))
    }

    fn get_compressor_gain_reduction_db(&self) -> f32 {
        self.processor.get_compressor_gain_reduction_db()
    }

    fn get_gate_gain_db(&self) -> f32 {
        self.processor.get_gate_gain_db()
    }

    fn get_gate_detector_db(&self) -> f32 {
        self.processor.get_gate_detector_db()
    }

    fn get_gate_effective_threshold_db(&self) -> Option<f32> {
        self.processor.get_gate_effective_threshold_db()
    }

    fn get_latency_ms(&self) -> f32 {
        self.processor.get_latency_ms()
    }

    fn get_input_device_latency_ms(&self) -> f32 {
        self.processor.get_input_device_latency_ms()
    }

    fn get_engine_latency_ms(&self) -> f32 {
        self.processor.get_engine_latency_ms()
    }

    fn set_latency_compensation_ms(&self, compensation_ms: f32) {
        self.processor.set_latency_compensation_ms(compensation_ms);
    }

    // === DSP Performance Metrics ===

    fn get_input_buffer_smoothed_samples(&self) -> u32 {
        self.processor.get_input_buffer_smoothed_samples()
    }

    fn get_output_buffer_samples(&self) -> u32 {
        self.processor.get_output_buffer_samples()
    }

    fn output_sample_rate(&self) -> u32 {
        self.processor.output_sample_rate()
    }

    fn output_fixed_buffer_frames(&self) -> u32 {
        self.processor.output_fixed_buffer_frames()
    }

    fn input_fixed_buffer_frames(&self) -> u32 {
        self.processor.input_fixed_buffer_frames()
    }

    /// Get smoothed DSP processing time in milliseconds
    fn get_dsp_time_smoothed_ms(&self) -> f32 {
        let us = self
            .processor
            .shared
            .dsp
            .time_smoothed_us
            .load(Ordering::Relaxed);
        us as f32 / 1000.0
    }

    /// Get smoothed suppressor buffer fill level in samples
    fn get_buffer_smoothed_samples(&self) -> u32 {
        self.processor
            .shared
            .suppressor
            .smoothed_buffer_len
            .load(Ordering::Relaxed)
    }

    // === Dropped Sample Tracking ===

    fn reset_dropped_samples(&self) {
        self.processor.reset_dropped_samples();
    }

    fn get_input_callback_age_ms(&self) -> u64 {
        self.processor.get_input_callback_age_ms()
    }

    fn get_output_callback_age_ms(&self) -> u64 {
        self.processor.get_output_callback_age_ms()
    }

    fn noise_backend_failed(&self) -> bool {
        self.processor.noise_backend_failed()
    }

    fn noise_backend_error(&self) -> Option<String> {
        self.processor.noise_backend_error()
    }

    fn set_recovery_suppressed(&self, suppressed: bool) {
        self.processor.set_recovery_suppressed(suppressed);
    }

    fn is_recovery_suppressed(&self) -> bool {
        self.processor.is_recovery_suppressed()
    }

    pub(super) fn get_runtime_diagnostics(&self, py: Python) -> PyResult<Py<PyAny>> {
        crate::catch_panic(|| {
            let diagnostics = pyo3::types::PyDict::new(py);
            let noise_model = self.processor.get_noise_model();
            diagnostics.set_item("noise_model", noise_model.id())?;
            #[cfg(feature = "deepfilter")]
            {
                let is_deepfilter = matches!(
                    noise_model,
                    NoiseModel::DeepFilterNetLL | NoiseModel::DeepFilterNet
                );
                let deepfilter_config = is_deepfilter
                    .then(crate::dsp::deepfilter_ffi::DeepFilterRuntimeConfig::default);
                diagnostics.set_item(
                    "noise_attenuation_limit_db",
                    is_deepfilter
                        .then(|| self.processor.get_noise_suppression_attenuation_limit_db()),
                )?;
                diagnostics.set_item(
                    "noise_post_filter_beta",
                    deepfilter_config.map(|config| config.post_filter_beta()),
                )?;
            }
            diagnostics.set_item(
                "noise_backend_available",
                self.processor.is_noise_backend_available(),
            )?;
            diagnostics.set_item(
                "noise_backend_failed",
                self.processor.noise_backend_failed(),
            )?;
            diagnostics.set_item("noise_backend_error", self.processor.noise_backend_error())?;
            diagnostics.set_item(
                "noise_selection_dropped_count",
                self.processor.get_noise_selection_dropped_count(),
            )?;
            diagnostics.set_item(
                "suppressor_latency_samples",
                self.processor
                    .shared
                    .suppressor
                    .latency_samples
                    .load(Ordering::Relaxed),
            )?;
            diagnostics.set_item(
                "suppressor_successful_inference_frames",
                self.processor
                    .shared
                    .suppressor
                    .successful_inference_frames
                    .load(Ordering::Relaxed),
            )?;
            diagnostics.set_item(
                "input_dropped_samples",
                self.processor.get_dropped_samples(),
            )?;
            diagnostics.set_item(
                "input_backlog_recovery_count",
                self.processor
                    .shared
                    .input
                    .backlog_recovery_count
                    .load(Ordering::Relaxed),
            )?;
            diagnostics.set_item(
                "input_backlog_dropped_samples",
                self.processor
                    .shared
                    .input
                    .backlog_dropped_samples
                    .load(Ordering::Relaxed),
            )?;
            diagnostics.set_item(
                "input_spectrum_dropped_blocks",
                self.processor.get_input_spectrum_dropped_blocks(),
            )?;
            diagnostics.set_item(
                "input_spectrum_worker_failed",
                self.processor.get_input_spectrum_worker_failed(),
            )?;
            diagnostics.set_item(
                "lock_contention_count",
                self.processor.get_lock_contention_count(),
            )?;
            diagnostics.set_item(
                "output_underrun_total",
                self.processor.get_output_underrun_total(),
            )?;
            diagnostics.set_item(
                "output_priming_underrun_total",
                self.processor.get_output_priming_underrun_total(),
            )?;
            diagnostics.set_item(
                "output_underrun_streak",
                self.processor.get_output_underrun_streak(),
            )?;
            diagnostics.set_item(
                "jitter_dropped_samples",
                self.processor.get_jitter_dropped_samples(),
            )?;
            diagnostics.set_item(
                "output_retime_adjustment_count",
                self.processor.get_output_retime_adjustment_count(),
            )?;
            diagnostics.set_item(
                "downstream_non_finite_count",
                self.processor.get_downstream_non_finite_count(),
            )?;
            diagnostics.set_item(
                "output_resampler_error_count",
                self.processor.get_output_resampler_error_count(),
            )?;
            diagnostics.set_item(
                "dsp_scheduling_degraded",
                self.processor.is_dsp_scheduling_degraded() || deepfilter_worker_degraded(),
            )?;
            diagnostics.set_item(
                "dsp_timer_period_active",
                self.processor.is_dsp_timer_period_active(),
            )?;
            diagnostics.set_item("auto_makeup_error", self.processor.get_auto_makeup_error())?;
            #[cfg(feature = "vad")]
            diagnostics.set_item("vad_worker_error", self.processor.get_vad_worker_error())?;
            diagnostics.set_item(
                "rejected_control_value_count",
                self.processor.get_rejected_control_value_count(),
            )?;
            diagnostics.set_item(
                "output_recovery_event_count",
                self.processor.get_output_recovery_event_count(),
            )?;
            diagnostics.set_item(
                "output_recovery_count",
                self.processor.get_output_recovery_event_count(),
            )?;
            diagnostics.set_item(
                "dsp_idle_wakeup_count",
                self.processor.get_dsp_idle_wakeup_count(),
            )?;
            diagnostics.set_item("dsp_idle_sleep_us", self.processor.get_dsp_idle_sleep_us())?;
            diagnostics.set_item(
                "output_short_write_dropped_samples",
                self.processor
                    .shared
                    .output
                    .short_write_dropped_samples
                    .load(Ordering::Relaxed),
            )?;
            diagnostics.set_item(
                "input_channel_mode",
                self.processor.input_channel_mode().id(),
            )?;
            diagnostics.set_item(
                "input_cleanup_mode",
                self.processor.input_cleanup_mode().id(),
            )?;
            diagnostics.set_item(
                "input_cleanup_hum_detected",
                self.processor
                    .shared
                    .input
                    .cleanup_hum_detected
                    .load(Ordering::Relaxed),
            )?;
            diagnostics.set_item(
                "input_cleanup_rumble_detected",
                self.processor
                    .shared
                    .input
                    .cleanup_rumble_detected
                    .load(Ordering::Relaxed),
            )?;
            diagnostics.set_item(
                "input_cleanup_high_pass_hz",
                f32::from_bits(
                    self.processor
                        .shared
                        .input
                        .cleanup_high_pass_hz
                        .load(Ordering::Relaxed),
                ),
            )?;
            diagnostics.set_item(
                "input_crest_factor_db",
                self.processor.get_input_crest_factor_db(),
            )?;
            diagnostics.set_item(
                "output_crest_factor_db",
                self.processor.get_output_crest_factor_db(),
            )?;
            diagnostics.set_item(
                "output_short_term_lufs",
                self.processor.get_output_short_term_lufs(),
            )?;
            diagnostics.set_item(
                "input_stereo_correlation",
                self.processor.get_input_stereo_correlation(),
            )?;
            diagnostics.set_item(
                "input_phase_warning_count",
                self.processor.get_input_phase_warning_count(),
            )?;
            let phase_strategy = crate::audio::input::PhaseRescueStrategy::from_u8(
                self.processor
                    .shared
                    .input
                    .phase_rescue_strategy
                    .load(Ordering::Relaxed),
            );
            diagnostics.set_item("input_phase_rescue_strategy", phase_strategy.name())?;
            diagnostics.set_item(
                "input_phase_estimated_delay_samples",
                f32::from_bits(
                    self.processor
                        .shared
                        .input
                        .phase_estimated_delay_samples
                        .load(Ordering::Relaxed),
                ),
            )?;
            diagnostics.set_item(
                "input_phase_polarity_flipped",
                self.processor
                    .shared
                    .input
                    .phase_polarity_flipped
                    .load(Ordering::Relaxed),
            )?;
            diagnostics.set_item(
                "stream_restart_count",
                self.processor.get_stream_restart_count(),
            )?;
            diagnostics.set_item(
                "last_restart_reason",
                self.processor.get_last_restart_reason(),
            )?;
            diagnostics.set_item("last_stream_error", self.processor.get_last_stream_error())?;
            diagnostics.set_item(
                "suppressor_non_finite_count",
                self.processor.get_suppressor_non_finite_count(),
            )?;
            diagnostics.set_item("rt_error_code", self.processor.get_rt_error_code())?;
            diagnostics.set_item("rt_error_name", self.processor.get_rt_error_name())?;
            diagnostics.set_item(
                "input_callback_error_count",
                self.processor.get_input_callback_error_count(),
            )?;
            diagnostics.set_item(
                "output_callback_error_count",
                self.processor.get_output_callback_error_count(),
            )?;
            diagnostics.set_item(
                "monitor_callback_error_count",
                self.processor.get_monitor_callback_error_count(),
            )?;
            diagnostics.set_item(
                "monitor_dropped_samples",
                self.processor.get_monitor_dropped_samples(),
            )?;
            diagnostics.set_item(
                "rt_buffer_overflow_count",
                self.processor.get_rt_buffer_overflow_count(),
            )?;
            diagnostics.set_item(
                "clip_event_count",
                self.processor
                    .shared
                    .input
                    .clip_event_count
                    .load(Ordering::Relaxed),
            )?;
            diagnostics.set_item(
                "clip_peak_db",
                f32::from_bits(
                    self.processor
                        .shared
                        .input
                        .clip_peak_db
                        .load(Ordering::Relaxed),
                ),
            )?;
            diagnostics.set_item(
                "output_clip_event_count",
                self.processor
                    .shared
                    .output
                    .clip_event_count
                    .load(Ordering::Relaxed),
            )?;
            diagnostics.set_item(
                "output_clip_peak_db",
                f32::from_bits(
                    self.processor
                        .shared
                        .output
                        .clip_peak_db
                        .load(Ordering::Relaxed),
                ),
            )?;
            diagnostics.set_item(
                "output_true_peak_event_count",
                self.processor
                    .shared
                    .output
                    .true_peak_event_count
                    .load(Ordering::Relaxed),
            )?;
            diagnostics.set_item(
                "output_true_peak_db",
                f32::from_bits(
                    self.processor
                        .shared
                        .output
                        .true_peak_db
                        .load(Ordering::Relaxed),
                ),
            )?;
            diagnostics.set_item(
                "output_true_peak_input_db",
                f32::from_bits(
                    self.processor
                        .shared
                        .output
                        .true_peak_input_db
                        .load(Ordering::Relaxed),
                ),
            )?;
            diagnostics.set_item(
                "output_true_peak_gain_reduction_db",
                f32::from_bits(
                    self.processor
                        .shared
                        .output
                        .true_peak_gain_reduction_db
                        .load(Ordering::Relaxed),
                ),
            )?;
            diagnostics.set_item(
                "output_true_peak_gain_reduction_history_db",
                f32::from_bits(
                    self.processor
                        .shared
                        .output
                        .true_peak_gain_reduction_history_db
                        .load(Ordering::Relaxed),
                ),
            )?;
            diagnostics.set_item(
                "output_true_peak_headroom_db",
                f32::from_bits(
                    self.processor
                        .shared
                        .output
                        .true_peak_headroom_db
                        .load(Ordering::Relaxed),
                ),
            )?;
            diagnostics.set_item(
                "limiter_gain_reduction_db",
                f32::from_bits(
                    self.processor
                        .shared
                        .limiter
                        .gain_reduction_db
                        .load(Ordering::Relaxed),
                ),
            )?;
            diagnostics.set_item(
                "limiter_peak_gain_reduction_db",
                f32::from_bits(
                    self.processor
                        .shared
                        .limiter
                        .peak_gain_reduction_db
                        .load(Ordering::Relaxed),
                ),
            )?;
            diagnostics.set_item(
                "limiter_gain_reduction_history_db",
                f32::from_bits(
                    self.processor
                        .shared
                        .limiter
                        .gain_reduction_history_db
                        .load(Ordering::Relaxed),
                ),
            )?;
            diagnostics.set_item(
                "limiter_careful_output_enabled",
                self.processor.is_limiter_careful_output_enabled(),
            )?;
            diagnostics.set_item(
                "limiter_effective_ceiling_db",
                self.processor.limiter_effective_ceiling_db(),
            )?;
            diagnostics.set_item(
                "gate_chatter_event_count",
                self.processor.get_gate_chatter_event_count(),
            )?;
            diagnostics.set_item(
                "gate_auto_relax_active",
                self.processor.is_gate_auto_relax_active(),
            )?;
            diagnostics.set_item("gate_gain_db", self.processor.get_gate_gain_db())?;
            diagnostics.set_item("gate_detector_db", self.processor.get_gate_detector_db())?;
            diagnostics.set_item(
                "gate_effective_threshold_db",
                self.processor.get_gate_effective_threshold_db(),
            )?;
            diagnostics.set_item(
                "deesser_detector_confidence",
                self.processor.get_deesser_detector_confidence(),
            )?;
            diagnostics.set_item(
                "input_resampler_active",
                self.processor
                    .shared
                    .input
                    .resampler_active
                    .load(Ordering::Relaxed),
            )?;
            diagnostics.set_item(
                "output_resampler_active",
                self.processor
                    .shared
                    .output
                    .resampler_active
                    .load(Ordering::Relaxed),
            )?;
            diagnostics.set_item(
                "input_sample_rate",
                self.processor.active_input_sample_rate(),
            )?;
            diagnostics.set_item("output_sample_rate", self.processor.output_sample_rate())?;
            diagnostics.set_item(
                "output_fixed_buffer_frames",
                self.processor.output_fixed_buffer_frames(),
            )?;
            diagnostics.set_item(
                "output_low_period_frames",
                self.processor
                    .shared
                    .output
                    .low_period_frames
                    .load(Ordering::Relaxed),
            )?;
            diagnostics.set_item(
                "output_low_period_failure_code",
                self.processor
                    .shared
                    .output
                    .low_period_failure_code
                    .load(Ordering::Relaxed),
            )?;
            diagnostics.set_item(
                "output_raw_mode_status",
                cfg!(windows).then(|| self.processor.shared.output.raw_mode.status().as_str()),
            )?;
            diagnostics.set_item(
                "output_raw_mode_hresult",
                cfg!(windows)
                    .then(|| self.processor.shared.output.raw_mode.hresult())
                    .flatten(),
            )?;
            diagnostics.set_item(
                "output_largest_callback_frames",
                self.processor
                    .shared
                    .output
                    .largest_callback_frames
                    .load(Ordering::Relaxed),
            )?;
            diagnostics.set_item(
                "output_sustained_callback_frames",
                self.processor
                    .shared
                    .output
                    .sustained_callback_frames
                    .load(Ordering::Relaxed),
            )?;
            diagnostics.set_item(
                "input_fixed_buffer_frames",
                self.processor.input_fixed_buffer_frames(),
            )?;
            diagnostics.set_item(
                "input_device_period_frames",
                self.processor
                    .shared
                    .input
                    .device_period_frames
                    .load(Ordering::Relaxed),
            )?;
            diagnostics.set_item(
                "input_device_buffer_frames",
                self.processor
                    .shared
                    .input
                    .device_buffer_frames
                    .load(Ordering::Relaxed),
            )?;
            diagnostics.set_item(
                "input_device_latency_ms",
                self.processor.get_input_device_latency_ms(),
            )?;
            diagnostics.set_item(
                "input_low_period_frames",
                self.processor
                    .shared
                    .input
                    .low_period_frames
                    .load(Ordering::Relaxed),
            )?;
            diagnostics.set_item(
                "input_exclusive_mode_requested",
                self.processor.is_input_exclusive_mode(),
            )?;
            diagnostics.set_item(
                "input_exclusive_mode_active",
                self.processor
                    .shared
                    .input
                    .exclusive_mode_active
                    .load(Ordering::Relaxed),
            )?;
            diagnostics.set_item(
                "input_exclusive_mode_failure_code",
                self.processor
                    .shared
                    .input
                    .exclusive_mode_failure_code
                    .load(Ordering::Relaxed),
            )?;
            diagnostics.set_item(
                "input_raw_mode_status",
                cfg!(windows).then(|| self.processor.shared.input.raw_mode.status().as_str()),
            )?;
            diagnostics.set_item(
                "input_raw_mode_hresult",
                cfg!(windows)
                    .then(|| self.processor.shared.input.raw_mode.hresult())
                    .flatten(),
            )?;
            diagnostics.set_item("engine_latency_ms", self.processor.get_engine_latency_ms())?;
            let device_buffer = self.processor.read_output_device_buffer();
            diagnostics.set_item(
                "total_latency_ms",
                self.processor.latency_ms_with(&device_buffer),
            )?;
            diagnostics.set_item(
                "output_device_latency_ms",
                device_buffer.latency_us() as f32 / 1000.0,
            )?;
            diagnostics.set_item(
                "output_device_stream_latency_ms",
                device_buffer.stream_latency_us as f32 / 1000.0,
            )?;
            diagnostics.set_item("output_device_buffer_frames", device_buffer.frames)?;
            diagnostics.set_item("output_device_period_frames", device_buffer.period_frames)?;
            diagnostics.set_item("output_device_buffer_known", device_buffer.frames != 0)?;
            diagnostics.set_item(
                "output_device_buffer_failure_code",
                device_buffer.failure_code,
            )?;
            diagnostics.set_item(
                "latency_compensation_ms",
                self.processor
                    .shared
                    .dsp
                    .latency_compensation_us
                    .load(Ordering::Relaxed) as f32
                    / 1000.0,
            )?;
            diagnostics.set_item(
                "recovery_suppressed",
                self.processor.is_recovery_suppressed(),
            )?;
            diagnostics.set_item(
                "raw_monitor_enabled",
                self.processor.is_raw_monitor_enabled(),
            )?;
            diagnostics.set_item(
                "output_muted",
                self.processor.shared.output.muted.load(Ordering::Acquire),
            )?;
            #[cfg(feature = "vad")]
            diagnostics.set_item("gate_fused_score", self.processor.get_gate_fused_score())?;
            Ok(diagnostics.into_any().unbind())
        })
    }

    // === Stream Recovery Status ===

    /// Service pending recovery requests (returns None if no attempt).
    fn service_recovery(&self, py: Python<'_>) -> PyResult<Option<bool>> {
        // A restart stops and reopens the streams.
        py.detach(|| crate::catch_panic(|| Ok(self.processor.service_recovery())))
    }

    fn is_recovery_requested(&self) -> bool {
        self.processor.is_recovery_requested()
    }

    fn is_recovering(&self) -> bool {
        self.processor.is_recovering()
    }

    fn get_stream_restart_count(&self) -> u64 {
        self.processor.get_stream_restart_count()
    }

    fn get_last_stream_error(&self) -> Option<String> {
        self.processor.get_last_stream_error()
    }

    fn get_last_restart_reason(&self) -> Option<String> {
        self.processor.get_last_restart_reason()
    }

    // === RAW AUDIO RECORDING (for calibration) ===

    /// Start recording raw audio for calibration (up to `MAX_RECORDING_SECONDS`, 30 s).
    ///
    /// `before_cleanup` is an opt-in audition tap. The default keeps the
    /// historical calibration capture after the fixed pre-filter and pauses
    /// adaptive cleanup while recording.
    #[pyo3(signature = (duration_secs, before_cleanup=false))]
    fn start_raw_recording(&self, duration_secs: f64, before_cleanup: bool) -> PyResult<()> {
        crate::catch_panic(|| {
            self.processor
                .start_raw_recording_with_tap(duration_secs, before_cleanup)
                .map_err(PyErr::new::<pyo3::exceptions::PyRuntimeError, _>)
        })
    }

    /// Stop recording and return audio data as a float32 `array.array('f')`
    fn stop_raw_recording(&self, py: Python) -> PyResult<Py<PyAny>> {
        crate::catch_panic(|| {
            if let Some(audio) = self.processor.stop_raw_recording() {
                Ok(crate::py_buffer::to_py_f32_array(py, &audio)?
                    .into_any()
                    .unbind())
            } else {
                Err(PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(
                    "No recording in progress",
                ))
            }
        })
    }

    /// Check if recording is complete
    fn is_recording_complete(&self) -> bool {
        self.processor.is_recording_complete()
    }

    /// Get recording progress (0.0 to 1.0)
    fn recording_progress(&self) -> f32 {
        self.processor.recording_progress()
    }

    /// Get current recording level as RMS in dB (for level meter visualization)
    fn recording_level_db(&self) -> f32 {
        self.processor.recording_level_db()
    }

    /// Manually set output mute state (useful for calibration workflow)
    fn set_output_mute(&self, muted: bool) {
        self.processor.set_output_mute(muted);
    }

    /// Queue a mono calibration probe on the selected CPAL output route.
    fn queue_output_probe(&self, samples: &Bound<'_, PyAny>) -> PyResult<()> {
        crate::catch_panic(|| {
            let samples = crate::py_buffer::vec_f32_1d(samples, "output probe")?;
            self.processor
                .queue_output_probe(&samples)
                .map_err(PyErr::new::<pyo3::exceptions::PyRuntimeError, _>)
        })
    }

    fn is_output_probe_complete(&self) -> bool {
        self.processor.is_output_probe_complete()
    }

    fn cancel_output_probe(&self) {
        self.processor.cancel_output_probe();
    }

    // === HEADPHONE MONITORING ("Listen to myself") ===

    #[pyo3(signature = (device_name=None, device_name_ordinal=0, device_endpoint_id=None))]
    fn start_monitoring(
        &self,
        py: Python<'_>,
        device_name: Option<String>,
        device_name_ordinal: u32,
        device_endpoint_id: Option<String>,
    ) -> PyResult<String> {
        py.detach(|| {
            crate::catch_panic(|| {
                self.processor
                    .start_monitoring(
                        device_name.as_deref(),
                        device_name_ordinal,
                        device_endpoint_id.as_deref(),
                    )
                    .map_err(PyErr::new::<pyo3::exceptions::PyRuntimeError, _>)
            })
        })
    }

    fn stop_monitoring(&self, py: Python<'_>) -> PyResult<()> {
        py.detach(|| {
            crate::catch_panic(|| {
                self.processor.stop_monitoring();
                Ok(())
            })
        })
    }

    fn is_monitoring(&self) -> bool {
        self.processor.is_monitoring()
    }

    fn set_monitor_gain(&self, gain: f32) {
        self.processor.set_monitor_gain(gain);
    }

    fn get_monitor_gain(&self) -> f32 {
        self.processor.get_monitor_gain()
    }

    fn monitor_error(&self) -> Option<String> {
        self.processor.monitor_error()
    }

    fn get_monitor_callback_error_count(&self) -> u64 {
        self.processor.get_monitor_callback_error_count()
    }

    fn get_monitor_dropped_samples(&self) -> u64 {
        self.processor.get_monitor_dropped_samples()
    }
}

fn band_array_error() -> String {
    format!(
        "out must be a writable, contiguous 1-D numpy float32 array of length \
         {INPUT_SPECTRUM_BIN_COUNT}"
    )
}

/// `out` borrowed for writing via PEP 3118; any other type, dtype or dimension
/// count is a `TypeError`, a read-only, strided or wrong-length buffer a `ValueError`.
fn writable_band_buffer(out: &Bound<'_, PyAny>) -> PyResult<pyo3::buffer::PyBuffer<f32>> {
    use pyo3::buffer::{ElementType, PyUntypedBuffer};
    let untyped = PyUntypedBuffer::get(out)
        .map_err(|_| pyo3::exceptions::PyTypeError::new_err(band_array_error()))?;
    let fmt_bytes = untyped.format().to_bytes();
    let elem_type = ElementType::from_format(untyped.format());
    if !crate::py_buffer::is_native_endian_format(fmt_bytes)
        || elem_type != (ElementType::Float { bytes: 4 })
        || untyped.item_size() != 4
        || untyped.dimensions() != 1
    {
        return Err(pyo3::exceptions::PyTypeError::new_err(band_array_error()));
    }
    if untyped.readonly()
        || !untyped.is_c_contiguous()
        || untyped.item_count() != INPUT_SPECTRUM_BIN_COUNT
    {
        return Err(pyo3::exceptions::PyValueError::new_err(band_array_error()));
    }
    untyped
        .into_typed::<f32>()
        .map_err(|_| pyo3::exceptions::PyValueError::new_err(band_array_error()))
}

/// Whether a DeepFilter worker runs without the realtime priority it asked for.
fn deepfilter_worker_degraded() -> bool {
    #[cfg(feature = "deepfilter")]
    {
        crate::dsp::deepfilter_ffi::worker_scheduling_degraded()
    }
    #[cfg(not(feature = "deepfilter"))]
    {
        false
    }
}
