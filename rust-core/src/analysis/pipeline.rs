//! High-level Auto-EQ analysis pipeline.
//!
//! Orchestrates offline VAD resolution, repeatability-aware spectrum analysis,
//! perceptual smoothing, target curve generation, constrained least-squares EQ
//! optimization, dynamic mud proposal, headroom validation hook, and
//! multi-criteria failure detection directly in Rust.

use std::sync::atomic::Ordering;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyFloat, PyList, PyTuple};

use crate::analysis::cancel::CancelToken;
use crate::analysis::dynamic_bands::SAMPLE_RATE;
use crate::analysis::dynamic_mud::{
    propose_dynamic_mud_band, DynamicMudInputs, DynamicMudProposal,
};
use crate::analysis::failure_detection::{
    py_validate_auto_eq_analysis, validate_analysis, AnalysisValidationInput, HeadroomInput,
    ValidationResult,
};
use crate::analysis::optimizer::{
    calculate_eq_bands_fit, check_py_cancelled_with_token, fit_context_to_pydict,
    optimizer_err_to_py, OptimizerError, OptimizerRequest, OptimizerResult,
};
use crate::analysis::spectrum::{
    analyze_voice_spectrum, smooth_spectrum_perceptual, SmoothingStrength, VoiceSpectrumResult,
};
use crate::analysis::target::{get_target_curve, get_target_curve_from_band_targets};
use crate::catch_panic;
use crate::py_buffer;

/// Error returned by the pure-Rust Auto-EQ pipeline.
#[derive(Clone, Debug, PartialEq)]
pub enum PipelineError {
    /// Invalid sample rate, audio, smoothing strength, or target specification.
    InvalidInput(String),
    /// Multi-criteria validation rejected the analysis (`AnalysisValidationError`).
    ValidationFailed {
        reason: String,
        failures: Vec<String>,
    },
    /// Cooperative cancellation was triggered (`AnalysisCancelled`).
    Cancelled,
}

impl std::fmt::Display for PipelineError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidInput(msg) => f.write_str(msg),
            Self::ValidationFailed { reason, .. } => f.write_str(reason),
            Self::Cancelled => f.write_str("analysis cancelled"),
        }
    }
}

impl std::error::Error for PipelineError {}

impl From<OptimizerError> for PipelineError {
    fn from(err: OptimizerError) -> Self {
        match err {
            OptimizerError::InvalidInput(msg) => Self::InvalidInput(msg),
            OptimizerError::Cancelled => Self::Cancelled,
        }
    }
}

/// Inputs for the pure-Rust [`analyze_auto_eq_core`] pipeline.
#[derive(Clone, Debug)]
pub struct PipelineRequest<'a> {
    pub audio_data: &'a [f64],
    pub sample_rate: f64,
    pub target_preset: &'a str,
    pub target_mode: &'a str,
    pub smoothing_strength: &'a str,
    pub band_targets: Option<&'a [f64]>,
    pub vad_probabilities: Option<&'a [f64]>,
    pub vad_backend: &'a str,
    pub noise_audio: Option<&'a [f64]>,
    pub noise_spectrum_override: Option<(&'a [f64], &'a [f64])>,
    pub noise_reference_quality: f64,
    pub noise_reference_status: &'a str,
    pub noise_reference_reasons: Vec<String>,
    pub tilt_policy: &'a str,
}

/// Outputs produced by [`analyze_auto_eq_core`].
#[derive(Clone, Debug)]
pub struct PipelineOutput {
    pub spectrum: VoiceSpectrumResult,
    pub spectrum_smoothed: Vec<f64>,
    pub target_db: Vec<f64>,
    pub target_mode: String,
    pub vad_backend: String,
    pub eq_settings: OptimizerResult,
    pub dynamic_mud_proposal: Option<DynamicMudProposal>,
    pub validation: ValidationResult,
}

/// Run the pure-Rust Auto-EQ analysis pipeline with pluggable cancellation and
/// headroom validation closures.
///
/// The `headroom_hook` receives the pre-headroom optimizer result, optional
/// dynamic mud proposal, analysis frequencies, smoothed spectrum, and target
/// curve, and returns the [`HeadroomInput`] used by [`validate_analysis`].
pub fn analyze_auto_eq_core<C, H>(
    req: &PipelineRequest<'_>,
    mut check_cancel: C,
    headroom_hook: H,
) -> Result<PipelineOutput, PipelineError>
where
    C: FnMut() -> Result<(), PipelineError>,
    H: FnOnce(
        &mut OptimizerResult,
        &mut Option<DynamicMudProposal>,
        &[f64],
        &[f64],
        &[f64],
    ) -> Result<HeadroomInput, PipelineError>,
{
    check_cancel()?;
    if req.sample_rate != SAMPLE_RATE {
        return Err(PipelineError::InvalidInput(format!(
            "Auto-EQ analysis requires a {} Hz sample rate",
            SAMPLE_RATE as i64
        )));
    }

    let noise_source_override = req
        .noise_spectrum_override
        .map(|_| "validated_conservative");
    let spectrum = analyze_voice_spectrum(
        req.audio_data,
        req.sample_rate,
        None,
        req.vad_probabilities,
        req.noise_audio,
        req.noise_spectrum_override,
        noise_source_override,
    )
    .map_err(PipelineError::InvalidInput)?;
    check_cancel()?;

    let smoothing =
        SmoothingStrength::parse(req.smoothing_strength).map_err(PipelineError::InvalidInput)?;
    let spectrum_smoothed =
        smooth_spectrum_perceptual(&spectrum.freqs, &spectrum.median_spectrum_db, smoothing)
            .map_err(PipelineError::InvalidInput)?;
    check_cancel()?;

    let target_profile = if spectrum.used_single_spectrum_fallback {
        format!("{}:{}:fallback", req.target_preset, req.target_mode)
    } else {
        format!("{}:{}", req.target_preset, req.target_mode)
    };
    let target_db = match req.band_targets {
        Some(bt) => get_target_curve_from_band_targets(
            &spectrum.freqs,
            bt,
            req.target_preset,
            Some(&spectrum_smoothed),
            req.target_mode,
        ),
        None => get_target_curve(
            &spectrum.freqs,
            req.target_preset,
            Some(&spectrum_smoothed),
            req.target_mode,
        ),
    }
    .map_err(PipelineError::InvalidInput)?;
    check_cancel()?;

    let opt_req = OptimizerRequest {
        freqs: &spectrum.freqs,
        measured_db: &spectrum_smoothed,
        target_db: &target_db,
        spectral_repeatability: Some(&spectrum.spectral_repeatability),
        spectral_uncertainty_db: Some(&spectrum.measurement_uncertainty_db),
        phonetic_coverage: Some(spectrum.phonetic_coverage),
        voiced_window_ratio: spectrum.voiced_window_ratio,
        analysis_confidence: Some(spectrum.residual_confidence),
        global_snr_db: Some(spectrum.snr_db),
        spectral_snr_db: spectrum.spectral_snr_db.as_deref(),
        noise_reference_source: &spectrum.noise_reference_source,
        noise_reference_quality: req.noise_reference_quality,
        noise_reference_status: req.noise_reference_status,
        noise_reference_reasons: req.noise_reference_reasons.clone(),
        target_profile: &target_profile,
        used_spectrum_fallback: spectrum.used_single_spectrum_fallback,
        smoothing_strength: req.smoothing_strength,
        tilt_policy: req.tilt_policy,
        sample_rate: req.sample_rate,
    };

    let mut eq_settings = calculate_eq_bands_fit(&opt_req, || match check_cancel() {
        Ok(()) => Ok(()),
        Err(PipelineError::Cancelled) => Err(OptimizerError::Cancelled),
        Err(e) => Err(OptimizerError::InvalidInput(e.to_string())),
    })?;
    check_cancel()?;

    let mud_inputs = DynamicMudInputs {
        apply_recommended: eq_settings.apply_recommended,
        capture_confidence: Some(eq_settings.capture_confidence),
        global_snr_db: if eq_settings.snr_reference_available {
            eq_settings.noise_referenced_snr_db
        } else {
            None
        },
    };
    let mut dynamic_mud_proposal = propose_dynamic_mud_band(
        req.audio_data,
        req.sample_rate,
        &spectrum.freqs,
        &spectrum_smoothed,
        &target_db,
        &mud_inputs,
        req.vad_probabilities,
    );

    let headroom = headroom_hook(
        &mut eq_settings,
        &mut dynamic_mud_proposal,
        &spectrum.freqs,
        &spectrum_smoothed,
        &target_db,
    )?;
    if !eq_settings.apply_recommended {
        dynamic_mud_proposal = None;
    }
    check_cancel()?;

    let val_input = AnalysisValidationInput {
        band_gains: eq_settings.band_gains.clone(),
        band_snr_db: eq_settings.band_snr_db.clone(),
        snr_reference_available: eq_settings.snr_reference_available,
        noise_referenced_snr_db: eq_settings.noise_referenced_snr_db,
        headroom,
    };
    let validation = validate_analysis(&val_input, &spectrum.median_spectrum_db, &spectrum.freqs)
        .map_err(|msg| PipelineError::InvalidInput(msg.to_string()))?;

    let vad_backend = if spectrum.vad_probability_used {
        "silero".to_string()
    } else {
        req.vad_backend.to_string()
    };

    if !validation.passed {
        let reason = validation
            .reason
            .clone()
            .unwrap_or_else(|| "Recording too unclear. Please try again.".to_string());
        let failures = validation.details.failures.clone().unwrap_or_default();
        return Err(PipelineError::ValidationFailed { reason, failures });
    }

    Ok(PipelineOutput {
        spectrum,
        spectrum_smoothed,
        target_db,
        target_mode: req.target_mode.to_string(),
        vad_backend,
        eq_settings,
        dynamic_mud_proposal,
        validation,
    })
}

// ---------------------------------------------------------------------------------------
// PyO3 helpers & entry point.
// ---------------------------------------------------------------------------------------

fn read_1d_f64(value: &Bound<'_, PyAny>, label: &str) -> PyResult<Vec<f64>> {
    let (shape, values) = py_buffer::flattened_f64(value)
        .map_err(|_| PyValueError::new_err(format!("{label} must be a 1-D numeric array")))?;
    if shape.len() != 1 {
        return Err(PyValueError::new_err(format!(
            "{label} must be a 1-D numeric array"
        )));
    }
    Ok(values)
}

fn parse_sample_rate_py(value: &Bound<'_, PyAny>) -> PyResult<f64> {
    let msg = format!(
        "Auto-EQ analysis requires a {} Hz sample rate",
        SAMPLE_RATE as i64
    );
    let parsed = value
        .py()
        .get_type::<PyFloat>()
        .call1((value,))
        .map_err(|_| PyValueError::new_err(msg.clone()))?
        .extract::<f64>()
        .map_err(|_| PyValueError::new_err(msg.clone()))?;
    if parsed != SAMPLE_RATE {
        return Err(PyValueError::new_err(msg));
    }
    Ok(parsed)
}

fn mud_proposal_to_pydict<'py>(
    py: Python<'py>,
    proposal: &DynamicMudProposal,
) -> PyResult<Bound<'py, PyDict>> {
    let dict = PyDict::new(py);
    dict.set_item("enabled", proposal.enabled)?;
    dict.set_item("band_index", proposal.band_index)?;
    dict.set_item("frequency_hz", proposal.frequency_hz)?;
    dict.set_item("q", proposal.q)?;
    dict.set_item("threshold_db", proposal.threshold_db)?;
    dict.set_item("range_db", proposal.range_db)?;
    dict.set_item("attack_ms", proposal.attack_ms)?;
    dict.set_item("release_ms", proposal.release_ms)?;
    dict.set_item("peak_excess_db", proposal.peak_excess_db)?;
    dict.set_item("mud_burst_db", proposal.mud_burst_db)?;
    dict.set_item("reason", proposal.reason)?;
    if let Some(f0) = proposal.estimated_f0_hz {
        dict.set_item("estimated_f0_hz", f0)?;
    }
    Ok(dict)
}

fn validation_error_to_py(py: Python<'_>, reason: &str, failures: &[String]) -> PyErr {
    match py
        .import("mic_eq.analysis.failure_detection")
        .and_then(|m| m.getattr("AnalysisValidationError"))
        .and_then(|cls| cls.call1((reason, failures.to_vec())))
    {
        Ok(exc) => PyErr::from_value(exc),
        Err(err) => err,
    }
}

fn build_eq_dict<'py>(
    py: Python<'py>,
    res: &OptimizerResult,
    raw_reasons: Option<&Bound<'py, PyList>>,
) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    out.set_item("band_gains", res.band_gains.clone())?;
    out.set_item("band_qs", res.band_qs.clone())?;
    out.set_item("band_freqs", res.band_freqs.clone())?;
    out.set_item("band_confidences", res.band_confidences.clone())?;
    out.set_item(
        "pre_abstention_band_gains",
        res.pre_abstention_band_gains.clone(),
    )?;
    let band_snr_py = PyList::empty(py);
    for &val in &res.band_snr_db {
        if val.is_finite() {
            band_snr_py.append(val)?;
        } else {
            band_snr_py.append(py.None())?;
        }
    }
    out.set_item("band_snr_db", band_snr_py)?;
    out.set_item("band_snr_available", res.band_snr_available.clone())?;
    out.set_item("noise_referenced_snr_db", res.noise_referenced_snr_db)?;
    out.set_item("analysis_confidence", res.analysis_confidence)?;
    out.set_item("eq_confidence", res.eq_confidence)?;
    out.set_item("capture_confidence", res.capture_confidence)?;
    out.set_item("validation_confidence", res.validation_confidence)?;
    out.set_item(
        "low_confidence_active_bands",
        res.low_confidence_active_bands,
    )?;
    out.set_item("active_band_count", res.active_band_count)?;
    out.set_item("recommendation_status", &res.recommendation_status)?;
    out.set_item("apply_recommended", res.apply_recommended)?;
    out.set_item("abstention_reasons", res.abstention_reasons.clone())?;
    out.set_item("recommendation_reasons", res.recommendation_reasons.clone())?;
    out.set_item("confidence_semantics", "bounded_quality_score")?;
    out.set_item("snr_reference_available", res.snr_reference_available)?;
    out.set_item("noise_reference_source", &res.noise_reference_source)?;
    out.set_item("noise_reference_quality", res.noise_reference_quality)?;
    out.set_item("noise_reference_status", &res.noise_reference_status)?;
    match raw_reasons {
        Some(reasons) => out.set_item("noise_reference_reasons", reasons)?,
        None => out.set_item(
            "noise_reference_reasons",
            res.noise_reference_reasons.clone(),
        )?,
    }
    out.set_item(
        "noise_reference_boost_cap_db",
        res.noise_reference_boost_cap_db,
    )?;
    out.set_item("q_confidence_binding_location", "joint_solver_bounds")?;
    out.set_item("q_upper_bounds", res.q_upper_bounds.clone())?;
    out.set_item(
        "local_abstained_band_indices",
        res.local_abstained_band_indices.clone(),
    )?;
    out.set_item(
        "spectral_uncertainty_available",
        res.spectral_uncertainty_available,
    )?;
    out.set_item("phonetic_coverage", res.phonetic_coverage)?;
    out.set_item("spectral_tilt_policy", &res.spectral_tilt_policy)?;
    out.set_item(
        "spectral_tilt_slope_db_per_decade",
        res.spectral_tilt_slope_db_per_decade,
    )?;
    out.set_item("spectral_tilt_fit_r2", res.spectral_tilt_fit_r2)?;
    out.set_item("nonlinear_solver_success", res.nonlinear_solver_success)?;
    out.set_item("constraint_solver_success", res.constraint_solver_success)?;
    out.set_item(
        "max_adjacent_gain_difference_db",
        res.max_adjacent_gain_difference_db,
    )?;
    out.set_item(
        "max_adjacent_gain_slope_db_per_octave",
        res.max_adjacent_gain_slope_db_per_octave,
    )?;
    out.set_item("validation_before_error_db", res.validation_before_error_db)?;
    out.set_item("validation_after_error_db", res.validation_after_error_db)?;
    out.set_item("validation_gain_scale", res.validation_gain_scale)?;
    out.set_item("target_profile", &res.target_profile)?;
    out.set_item("smoothing_strength", &res.smoothing_strength)?;
    let reg = PyDict::new(py);
    reg.set_item(
        "smoothing_strength",
        &res.residual_regularization.smoothing_strength,
    )?;
    reg.set_item(
        "max_requested_correction_db",
        res.residual_regularization.max_requested_correction_db,
    )?;
    reg.set_item(
        "max_regularized_correction_db",
        res.residual_regularization.max_regularized_correction_db,
    )?;
    reg.set_item(
        "max_narrow_residual_db",
        res.residual_regularization.max_narrow_residual_db,
    )?;
    out.set_item("residual_regularization", reg)?;
    out.set_item("used_spectrum_fallback", res.used_spectrum_fallback)?;
    out.set_item(
        "eq_quality",
        crate::analysis::optimizer::eq_quality_to_pydict(py, &res.eq_quality)?,
    )?;
    Ok(out)
}

fn attach_measurement_metadata(
    eq_dict: &Bound<'_, PyDict>,
    target_mode: &str,
    spectrum: &VoiceSpectrumResult,
    vad_backend: &str,
    noise_reference_quality: f64,
    noise_reference_status: &str,
) -> PyResult<String> {
    let effective_vad_backend = if spectrum.vad_probability_used {
        "silero".to_string()
    } else {
        vad_backend.to_string()
    };
    eq_dict.set_item("target_mode", target_mode)?;
    eq_dict.set_item("measurement_coverage", spectrum.measurement_coverage)?;
    eq_dict.set_item(
        "measurement_outlier_rejection_ratio",
        spectrum.outlier_rejection_ratio,
    )?;
    eq_dict.set_item("measurement_phonetic_coverage", spectrum.phonetic_coverage)?;
    eq_dict.set_item(
        "measurement_effective_blocks",
        spectrum.effective_measurement_blocks,
    )?;
    eq_dict.set_item("measurement_vad_backend", &effective_vad_backend)?;
    eq_dict.set_item(
        "measurement_vad_active_window_ratio",
        spectrum.vad_active_window_ratio,
    )?;
    eq_dict.set_item(
        "measurement_noise_reference_source",
        &spectrum.noise_reference_source,
    )?;
    eq_dict.set_item(
        "measurement_noise_reference_quality",
        noise_reference_quality,
    )?;
    eq_dict.set_item("measurement_noise_reference_status", noise_reference_status)?;
    Ok(effective_vad_backend)
}

fn merge_validation_details<'py>(
    py: Python<'py>,
    details: &Bound<'py, PyDict>,
    spectrum: &VoiceSpectrumResult,
    eq_dict: &Bound<'py, PyDict>,
) -> PyResult<()> {
    let get_opt = |key: &str| -> PyResult<Py<PyAny>> {
        Ok(match eq_dict.get_item(key)? {
            Some(v) => v.into_any().unbind(),
            None => py.None(),
        })
    };
    details.set_item("voiced_window_ratio", spectrum.voiced_window_ratio)?;
    details.set_item("spectrum_snr_db", spectrum.snr_db)?;
    details.set_item("noise_reference_source", &spectrum.noise_reference_source)?;
    details.set_item(
        "noise_reference_quality",
        get_opt("noise_reference_quality")?,
    )?;
    details.set_item("noise_reference_status", get_opt("noise_reference_status")?)?;
    details.set_item(
        "noise_reference_reasons",
        get_opt("noise_reference_reasons")?,
    )?;
    details.set_item(
        "snr_reference_available",
        spectrum.spectral_snr_db.is_some(),
    )?;
    details.set_item(
        "spectral_tilt_db_per_octave",
        spectrum.spectral_tilt_db_per_octave,
    )?;
    details.set_item(
        "used_single_spectrum_fallback",
        spectrum.used_single_spectrum_fallback,
    )?;
    details.set_item("analysis_confidence", spectrum.residual_confidence)?;
    details.set_item("measurement_coverage", spectrum.measurement_coverage)?;
    details.set_item(
        "measurement_outlier_rejection_ratio",
        spectrum.outlier_rejection_ratio,
    )?;
    details.set_item("measurement_phonetic_coverage", spectrum.phonetic_coverage)?;
    details.set_item(
        "measurement_effective_blocks",
        spectrum.effective_measurement_blocks,
    )?;
    details.set_item(
        "measurement_vad_backend",
        get_opt("measurement_vad_backend")?,
    )?;
    details.set_item(
        "measurement_vad_active_window_ratio",
        spectrum.vad_active_window_ratio,
    )?;
    for key in [
        "capture_confidence",
        "eq_confidence",
        "validation_confidence",
        "validation_before_error_db",
        "validation_after_error_db",
        "validation_gain_scale",
        "target_mode",
        "smoothing_strength",
        "residual_regularization",
        "headroom_validation",
        "headroom_safe",
        "headroom_gain_scale",
        "recommendation_status",
        "apply_recommended",
        "abstention_reasons",
        "spectral_tilt_policy",
        "spectral_tilt_slope_db_per_decade",
        "constraint_solver_success",
    ] {
        details.set_item(key, get_opt(key)?)?;
    }
    Ok(())
}

/// Complete Auto-EQ analysis pipeline exposed to Python.
///
/// Runs spectrum analysis, perceptual smoothing, target curve evaluation,
/// constrained EQ fitting, and dynamic mud proposal in pure Rust. Calls
/// `headroom_callback` (typically `headroom.apply_headroom_validation`) and
/// optional monkeypatch hooks only when supplied.
#[pyfunction]
#[pyo3(signature = (
    audio_data,
    sample_rate,
    target_preset = "broadcast",
    *,
    target_mode = "adaptive",
    smoothing_strength = "conservative",
    band_targets = None,
    chain_settings = None,
    headroom_candidate_base_eq_settings = None,
    headroom_audio_data = None,
    headroom_chain_settings = None,
    vad_probabilities = None,
    noise_audio = None,
    noise_spectrum_override = None,
    noise_reference_quality = 1.0,
    noise_reference_status = "usable",
    noise_reference_reasons = None,
    tilt_policy = "voice_safe",
    cancel_check = None,
    cancel_token = None,
    headroom_callback = None,
    calculate_eq_bands_hook = None,
    analyze_voice_spectrum_hook = None,
    get_target_curve_hook = None,
    validate_analysis_hook = None,
))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn auto_eq_analyze<'py>(
    py: Python<'py>,
    audio_data: &Bound<'py, PyAny>,
    sample_rate: &Bound<'py, PyAny>,
    target_preset: &str,
    target_mode: &str,
    smoothing_strength: &str,
    band_targets: Option<&Bound<'py, PyAny>>,
    chain_settings: Option<&Bound<'py, PyAny>>,
    headroom_candidate_base_eq_settings: Option<&Bound<'py, PyAny>>,
    headroom_audio_data: Option<&Bound<'py, PyAny>>,
    headroom_chain_settings: Option<&Bound<'py, PyAny>>,
    vad_probabilities: Option<&Bound<'py, PyAny>>,
    noise_audio: Option<&Bound<'py, PyAny>>,
    noise_spectrum_override: Option<&Bound<'py, PyAny>>,
    noise_reference_quality: f64,
    noise_reference_status: &str,
    noise_reference_reasons: Option<&Bound<'py, PyAny>>,
    tilt_policy: &str,
    cancel_check: Option<&Bound<'py, PyAny>>,
    cancel_token: Option<&CancelToken>,
    headroom_callback: Option<&Bound<'py, PyAny>>,
    calculate_eq_bands_hook: Option<&Bound<'py, PyAny>>,
    analyze_voice_spectrum_hook: Option<&Bound<'py, PyAny>>,
    get_target_curve_hook: Option<&Bound<'py, PyAny>>,
    validate_analysis_hook: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyTuple>> {
    catch_panic(|| {
        let cancel_handle = cancel_token.map(CancelToken::handle);
        check_py_cancelled_with_token(py, cancel_check, cancel_handle.as_ref())?;
        let requested_rate = parse_sample_rate_py(sample_rate)?;

        // Offline VAD resolution (mirrors pipeline.py).
        let (vad_probs_py, vad_backend): (Option<Bound<'py, PyAny>>, String) =
            match vad_probabilities {
                Some(v) if !v.is_none() => (Some(v.clone()), "provided".to_string()),
                _ => {
                    let vad_mod = py.import("mic_eq.analysis.vad")?;
                    let tup = vad_mod
                        .call_method1("analyze_offline_vad", (audio_data, requested_rate as i64))?
                        .cast_into::<PyTuple>()?;
                    let probs = tup.get_item(0)?;
                    let backend = tup.get_item(1)?.str()?.extract::<String>()?;
                    if probs.is_none() {
                        (None, backend)
                    } else {
                        (Some(probs), backend)
                    }
                }
            };
        check_py_cancelled_with_token(py, cancel_check, cancel_handle.as_ref())?;

        let audio_vec = read_1d_f64(audio_data, "audio_data")?;
        let vad_vec = match &vad_probs_py {
            Some(v) => Some(read_1d_f64(v, "vad_probabilities")?),
            None => None,
        };
        let noise_vec = match noise_audio {
            Some(v) if !v.is_none() => Some(read_1d_f64(v, "noise_audio")?),
            _ => None,
        };
        let noise_override_vec: Option<(Vec<f64>, Vec<f64>)> = match noise_spectrum_override {
            Some(v) if !v.is_none() => {
                let tup = v.cast::<PyTuple>()?;
                if tup.len() != 2 {
                    return Err(PyValueError::new_err(
                        "noise_spectrum_override must be a (freqs, spectrum_db) pair",
                    ));
                }
                let nf = read_1d_f64(&tup.get_item(0)?, "noise_spectrum_override freqs")?;
                let ns = read_1d_f64(&tup.get_item(1)?, "noise_spectrum_override spectrum")?;
                Some((nf, ns))
            }
            _ => None,
        };
        let band_targets_vec = match band_targets {
            Some(v) if !v.is_none() => Some(read_1d_f64(v, "band_targets")?),
            _ => None,
        };

        let raw_reasons_list = match noise_reference_reasons {
            Some(v) if !v.is_none() => {
                let list = PyList::empty(py);
                for item in v.try_iter()? {
                    list.append(item?)?;
                }
                Some(list)
            }
            _ => None,
        };
        let reasons_strings: Vec<String> = match &raw_reasons_list {
            Some(list) => list
                .iter()
                .map(|item| item.str().and_then(|s| s.extract::<String>()))
                .collect::<PyResult<Vec<_>>>()?,
            None => Vec::new(),
        };

        let no_hooks_and_detached = analyze_voice_spectrum_hook.is_none_or(|h| h.is_none())
            && get_target_curve_hook.is_none_or(|h| h.is_none())
            && calculate_eq_bands_hook.is_none_or(|h| h.is_none())
            && cancel_check.is_none_or(|c| c.is_none());

        #[allow(clippy::type_complexity)]
        let (
            spectrum_res,
            spectrum_smoothed,
            target_db,
            fit_context_dict,
            mut eq_dict,
            dynamic_mud_opt,
        ): (
            VoiceSpectrumResult,
            Vec<f64>,
            Vec<f64>,
            Bound<'py, PyDict>,
            Bound<'py, PyDict>,
            Option<DynamicMudProposal>,
        ) = if no_hooks_and_detached {
            // Fully detached pure-Rust fast path: spectrum -> smoothing -> target
            // -> optimizer -> dynamic mud run in one `py.detach` without holding the GIL.
            let handle_ref = cancel_handle.as_ref();
            let check_token = || {
                if handle_ref.is_some_and(|h| h.load(Ordering::Acquire)) {
                    Err(PipelineError::Cancelled)
                } else {
                    Ok(())
                }
            };
            let detached_res = py.detach(|| -> Result<_, PipelineError> {
                check_token()?;
                let noise_override_ref = noise_override_vec
                    .as_ref()
                    .map(|(f, s)| (f.as_slice(), s.as_slice()));
                let noise_source_override = noise_override_ref.map(|_| "validated_conservative");
                let spectrum_res = analyze_voice_spectrum(
                    &audio_vec,
                    requested_rate,
                    None,
                    vad_vec.as_deref(),
                    noise_vec.as_deref(),
                    noise_override_ref,
                    noise_source_override,
                )
                .map_err(PipelineError::InvalidInput)?;
                check_token()?;

                let smoothing = SmoothingStrength::parse(smoothing_strength)
                    .map_err(PipelineError::InvalidInput)?;
                let spectrum_smoothed = smooth_spectrum_perceptual(
                    &spectrum_res.freqs,
                    &spectrum_res.median_spectrum_db,
                    smoothing,
                )
                .map_err(PipelineError::InvalidInput)?;
                check_token()?;

                let target_profile = if spectrum_res.used_single_spectrum_fallback {
                    format!("{target_preset}:{target_mode}:fallback")
                } else {
                    format!("{target_preset}:{target_mode}")
                };
                let target_db = match band_targets_vec.as_deref() {
                    Some(bt) => get_target_curve_from_band_targets(
                        &spectrum_res.freqs,
                        bt,
                        target_preset,
                        Some(&spectrum_smoothed),
                        target_mode,
                    ),
                    None => get_target_curve(
                        &spectrum_res.freqs,
                        target_preset,
                        Some(&spectrum_smoothed),
                        target_mode,
                    ),
                }
                .map_err(PipelineError::InvalidInput)?;
                check_token()?;

                let opt_req = OptimizerRequest {
                    freqs: &spectrum_res.freqs,
                    measured_db: &spectrum_smoothed,
                    target_db: &target_db,
                    spectral_repeatability: Some(&spectrum_res.spectral_repeatability),
                    spectral_uncertainty_db: Some(&spectrum_res.measurement_uncertainty_db),
                    phonetic_coverage: Some(spectrum_res.phonetic_coverage),
                    voiced_window_ratio: spectrum_res.voiced_window_ratio,
                    analysis_confidence: Some(spectrum_res.residual_confidence),
                    global_snr_db: Some(spectrum_res.snr_db),
                    spectral_snr_db: spectrum_res.spectral_snr_db.as_deref(),
                    noise_reference_source: &spectrum_res.noise_reference_source,
                    noise_reference_quality,
                    noise_reference_status,
                    noise_reference_reasons: reasons_strings,
                    target_profile: &target_profile,
                    used_spectrum_fallback: spectrum_res.used_single_spectrum_fallback,
                    smoothing_strength,
                    tilt_policy,
                    sample_rate: requested_rate,
                };
                let eq_res = calculate_eq_bands_fit(&opt_req, || {
                    if handle_ref.is_some_and(|h| h.load(Ordering::Acquire)) {
                        Err(OptimizerError::Cancelled)
                    } else {
                        Ok(())
                    }
                })?;
                check_token()?;

                let mud_inputs = DynamicMudInputs {
                    apply_recommended: eq_res.apply_recommended,
                    capture_confidence: Some(eq_res.capture_confidence),
                    global_snr_db: if eq_res.snr_reference_available {
                        eq_res.noise_referenced_snr_db
                    } else {
                        None
                    },
                };
                let mud_proposal = propose_dynamic_mud_band(
                    &audio_vec,
                    requested_rate,
                    &spectrum_res.freqs,
                    &spectrum_smoothed,
                    &target_db,
                    &mud_inputs,
                    vad_vec.as_deref(),
                );
                Ok((
                    spectrum_res,
                    spectrum_smoothed,
                    target_db,
                    eq_res,
                    mud_proposal,
                ))
            });
            let (spectrum_res, spectrum_smoothed, target_db, eq_res, mud_proposal) =
                match detached_res {
                    Ok(val) => val,
                    Err(PipelineError::Cancelled) => {
                        return Err(optimizer_err_to_py(py, OptimizerError::Cancelled));
                    }
                    Err(PipelineError::InvalidInput(msg)) => {
                        return Err(PyValueError::new_err(msg))
                    }
                    Err(PipelineError::ValidationFailed { reason, failures }) => {
                        return Err(validation_error_to_py(py, &reason, &failures));
                    }
                };
            let fit_context_dict = PyDict::new(py);
            fit_context_dict
                .call_method1("update", (fit_context_to_pydict(py, &eq_res.fit_context)?,))?;
            let eq_dict = build_eq_dict(py, &eq_res, raw_reasons_list.as_ref())?;
            (
                spectrum_res,
                spectrum_smoothed,
                target_db,
                fit_context_dict,
                eq_dict,
                mud_proposal,
            )
        } else {
            // Step 1: Spectrum analysis (pure Rust unless hooked).
            let spectrum_res: VoiceSpectrumResult = if let Some(hook) =
                analyze_voice_spectrum_hook.filter(|h| !h.is_none())
            {
                let kwargs = PyDict::new(py);
                kwargs.set_item(
                    "vad_probabilities",
                    match &vad_probs_py {
                        Some(v) => v.clone().into_any(),
                        None => py.None().into_bound(py),
                    },
                )?;
                kwargs.set_item(
                    "noise_audio",
                    match noise_audio {
                        Some(v) => v.clone().into_any(),
                        None => py.None().into_bound(py),
                    },
                )?;
                kwargs.set_item(
                    "noise_spectrum_override",
                    match noise_spectrum_override {
                        Some(v) => v.clone().into_any(),
                        None => py.None().into_bound(py),
                    },
                )?;
                if noise_override_vec.is_some() {
                    kwargs.set_item("noise_reference_source_override", "validated_conservative")?;
                } else {
                    kwargs.set_item("noise_reference_source_override", py.None())?;
                }
                let sr_obj = hook.call((audio_data, sample_rate), Some(&kwargs))?;
                let freqs = read_1d_f64(&sr_obj.getattr("freqs")?, "spectrum.freqs")?;
                let median_spectrum_db = read_1d_f64(
                    &sr_obj.getattr("median_spectrum_db")?,
                    "spectrum.median_spectrum_db",
                )?;
                let spectral_repeatability = read_1d_f64(
                    &sr_obj.getattr("spectral_repeatability")?,
                    "spectrum.spectral_repeatability",
                )?;
                let unc_attr = sr_obj.getattr("measurement_uncertainty_db")?;
                let measurement_uncertainty_db = if unc_attr.is_none() {
                    vec![f64::INFINITY; freqs.len()]
                } else {
                    read_1d_f64(&unc_attr, "spectrum.measurement_uncertainty_db")?
                };
                let snr_attr = sr_obj.getattr("spectral_snr_db")?;
                let spectral_snr_db = if snr_attr.is_none() {
                    None
                } else {
                    Some(read_1d_f64(&snr_attr, "spectrum.spectral_snr_db")?)
                };
                VoiceSpectrumResult {
                    window_spectra_cols: freqs.len(),
                    window_spectra_rows: 1,
                    window_spectra_db: Vec::new(),
                    freqs,
                    median_spectrum_db,
                    voiced_window_ratio: sr_obj.getattr("voiced_window_ratio")?.extract::<f64>()?,
                    snr_db: sr_obj.getattr("snr_db")?.extract::<f64>()?,
                    spectral_repeatability,
                    spectral_tilt_db_per_octave: sr_obj
                        .getattr("spectral_tilt_db_per_octave")?
                        .extract::<f64>()?,
                    residual_confidence: sr_obj.getattr("residual_confidence")?.extract::<f64>()?,
                    used_single_spectrum_fallback: sr_obj
                        .getattr("used_single_spectrum_fallback")?
                        .is_truthy()?,
                    measurement_coverage: sr_obj
                        .getattr("measurement_coverage")?
                        .extract::<f64>()?,
                    outlier_rejection_ratio: sr_obj
                        .getattr("outlier_rejection_ratio")?
                        .extract::<f64>()?,
                    vad_probability_used: sr_obj.getattr("vad_probability_used")?.is_truthy()?,
                    vad_active_window_ratio: sr_obj
                        .getattr("vad_active_window_ratio")?
                        .extract::<f64>()?,
                    spectral_snr_db,
                    noise_spectrum_db: None,
                    noise_reference_source: sr_obj
                        .getattr("noise_reference_source")?
                        .str()?
                        .extract::<String>()?,
                    measurement_uncertainty_db,
                    phonetic_coverage: sr_obj.getattr("phonetic_coverage")?.extract::<f64>()?,
                    effective_measurement_blocks: sr_obj
                        .getattr("effective_measurement_blocks")?
                        .extract::<f64>()?,
                }
            } else {
                let noise_override_ref = noise_override_vec
                    .as_ref()
                    .map(|(f, s)| (f.as_slice(), s.as_slice()));
                let noise_source_override = noise_override_ref.map(|_| "validated_conservative");
                analyze_voice_spectrum(
                    &audio_vec,
                    requested_rate,
                    None,
                    vad_vec.as_deref(),
                    noise_vec.as_deref(),
                    noise_override_ref,
                    noise_source_override,
                )
                .map_err(PyValueError::new_err)?
            };
            check_py_cancelled_with_token(py, cancel_check, cancel_handle.as_ref())?;

            // Step 2: Perceptual smoothing (pure Rust).
            let smoothing =
                SmoothingStrength::parse(smoothing_strength).map_err(PyValueError::new_err)?;
            let spectrum_smoothed = smooth_spectrum_perceptual(
                &spectrum_res.freqs,
                &spectrum_res.median_spectrum_db,
                smoothing,
            )
            .map_err(PyValueError::new_err)?;
            check_py_cancelled_with_token(py, cancel_check, cancel_handle.as_ref())?;

            let freqs_arr = py_buffer::to_py_f64_array(py, &spectrum_res.freqs)?;
            let smooth_arr = py_buffer::to_py_f64_array(py, &spectrum_smoothed)?;

            // Step 3: Target curve (pure Rust unless hooked).
            let target_profile = if spectrum_res.used_single_spectrum_fallback {
                format!("{target_preset}:{target_mode}:fallback")
            } else {
                format!("{target_preset}:{target_mode}")
            };
            let target_db: Vec<f64> =
                if let Some(hook) = get_target_curve_hook.filter(|h| !h.is_none()) {
                    let kwargs = PyDict::new(py);
                    kwargs.set_item("measured_db", &smooth_arr)?;
                    kwargs.set_item("target_mode", target_mode)?;
                    let res = hook.call((&freqs_arr, target_preset), Some(&kwargs))?;
                    read_1d_f64(&res, "target_db")?
                } else {
                    match band_targets_vec.as_deref() {
                        Some(bt) => get_target_curve_from_band_targets(
                            &spectrum_res.freqs,
                            bt,
                            target_preset,
                            Some(&spectrum_smoothed),
                            target_mode,
                        ),
                        None => get_target_curve(
                            &spectrum_res.freqs,
                            target_preset,
                            Some(&spectrum_smoothed),
                            target_mode,
                        ),
                    }
                    .map_err(PyValueError::new_err)?
                };
            check_py_cancelled_with_token(py, cancel_check, cancel_handle.as_ref())?;
            let target_arr = py_buffer::to_py_f64_array(py, &target_db)?;

            // Step 4: Optimizer (pure Rust unless hooked).
            let fit_context_dict = PyDict::new(py);
            let eq_dict: Bound<'py, PyDict> = if let Some(hook) =
                calculate_eq_bands_hook.filter(|h| !h.is_none())
            {
                let kwargs = PyDict::new(py);
                kwargs.set_item(
                    "spectral_repeatability",
                    py_buffer::to_py_f64_array(py, &spectrum_res.spectral_repeatability)?,
                )?;
                kwargs.set_item(
                    "spectral_uncertainty_db",
                    py_buffer::to_py_f64_array(py, &spectrum_res.measurement_uncertainty_db)?,
                )?;
                kwargs.set_item("phonetic_coverage", spectrum_res.phonetic_coverage)?;
                kwargs.set_item("voiced_window_ratio", spectrum_res.voiced_window_ratio)?;
                kwargs.set_item("analysis_confidence", spectrum_res.residual_confidence)?;
                kwargs.set_item("global_snr_db", spectrum_res.snr_db)?;
                match &spectrum_res.spectral_snr_db {
                    Some(s) => {
                        kwargs.set_item("spectral_snr_db", py_buffer::to_py_f64_array(py, s)?)?
                    }
                    None => kwargs.set_item("spectral_snr_db", py.None())?,
                }
                kwargs.set_item(
                    "noise_reference_source",
                    &spectrum_res.noise_reference_source,
                )?;
                kwargs.set_item("noise_reference_quality", noise_reference_quality)?;
                kwargs.set_item("noise_reference_status", noise_reference_status)?;
                match &raw_reasons_list {
                    Some(r) => kwargs.set_item("noise_reference_reasons", r)?,
                    None => kwargs.set_item("noise_reference_reasons", py.None())?,
                }
                kwargs.set_item("target_profile", &target_profile)?;
                kwargs.set_item(
                    "used_spectrum_fallback",
                    spectrum_res.used_single_spectrum_fallback,
                )?;
                kwargs.set_item("smoothing_strength", smoothing_strength)?;
                kwargs.set_item("tilt_policy", tilt_policy)?;
                kwargs.set_item("fit_context", &fit_context_dict)?;
                kwargs.set_item(
                    "cancel_check",
                    match cancel_check {
                        Some(c) => c.clone().into_any(),
                        None => py.None().into_bound(py),
                    },
                )?;
                kwargs.set_item("sample_rate", requested_rate)?;
                hook.call((&freqs_arr, &smooth_arr, &target_arr), Some(&kwargs))?
                    .cast_into::<PyDict>()?
            } else {
                let opt_req = OptimizerRequest {
                    freqs: &spectrum_res.freqs,
                    measured_db: &spectrum_smoothed,
                    target_db: &target_db,
                    spectral_repeatability: Some(&spectrum_res.spectral_repeatability),
                    spectral_uncertainty_db: Some(&spectrum_res.measurement_uncertainty_db),
                    phonetic_coverage: Some(spectrum_res.phonetic_coverage),
                    voiced_window_ratio: spectrum_res.voiced_window_ratio,
                    analysis_confidence: Some(spectrum_res.residual_confidence),
                    global_snr_db: Some(spectrum_res.snr_db),
                    spectral_snr_db: spectrum_res.spectral_snr_db.as_deref(),
                    noise_reference_source: &spectrum_res.noise_reference_source,
                    noise_reference_quality,
                    noise_reference_status,
                    noise_reference_reasons: reasons_strings,
                    target_profile: &target_profile,
                    used_spectrum_fallback: spectrum_res.used_single_spectrum_fallback,
                    smoothing_strength,
                    tilt_policy,
                    sample_rate: requested_rate,
                };
                let mut cancel_err: Option<PyErr> = None;
                let opt_res = calculate_eq_bands_fit(&opt_req, || {
                    if let Err(e) =
                        check_py_cancelled_with_token(py, cancel_check, cancel_handle.as_ref())
                    {
                        cancel_err = Some(e);
                        return Err(OptimizerError::Cancelled);
                    }
                    Ok(())
                });
                let eq_res = match opt_res {
                    Ok(v) => v,
                    Err(OptimizerError::Cancelled) => {
                        return Err(cancel_err.unwrap_or_else(|| {
                            optimizer_err_to_py(py, OptimizerError::Cancelled)
                        }));
                    }
                    Err(OptimizerError::InvalidInput(msg)) => {
                        return Err(PyValueError::new_err(msg))
                    }
                };
                fit_context_dict
                    .call_method1("update", (fit_context_to_pydict(py, &eq_res.fit_context)?,))?;
                build_eq_dict(py, &eq_res, raw_reasons_list.as_ref())?
            };
            check_py_cancelled_with_token(py, cancel_check, cancel_handle.as_ref())?;

            // Dynamic mud band proposal (pure Rust).
            let apply_recommended = eq_dict
                .call_method1("get", ("apply_recommended", false))?
                .is_truthy()?;
            let capture_confidence = match eq_dict.get_item("capture_confidence")? {
                Some(v) if !v.is_none() => v.extract::<f64>().ok().filter(|f| f.is_finite()),
                _ => None,
            };
            let mut global_snr_for_mud = None;
            for key in [
                "noise_referenced_snr_db",
                "spectrum_snr_db",
                "global_snr_db",
            ] {
                if let Some(v) = eq_dict.get_item(key)? {
                    if !v.is_none() {
                        if let Ok(parsed) = v.extract::<f64>() {
                            if parsed.is_finite() {
                                global_snr_for_mud = Some(parsed);
                                break;
                            }
                        }
                    }
                }
            }
            let mud_inputs = DynamicMudInputs {
                apply_recommended,
                capture_confidence,
                global_snr_db: global_snr_for_mud,
            };
            let mud_proposal = propose_dynamic_mud_band(
                &audio_vec,
                requested_rate,
                &spectrum_res.freqs,
                &spectrum_smoothed,
                &target_db,
                &mud_inputs,
                vad_vec.as_deref(),
            );
            (
                spectrum_res,
                spectrum_smoothed,
                target_db,
                fit_context_dict,
                eq_dict,
                mud_proposal,
            )
        };

        let freqs_arr = py_buffer::to_py_f64_array(py, &spectrum_res.freqs)?;
        let raw_spec_arr = py_buffer::to_py_f64_array(py, &spectrum_res.median_spectrum_db)?;
        let smooth_arr = py_buffer::to_py_f64_array(py, &spectrum_smoothed)?;
        let target_arr = py_buffer::to_py_f64_array(py, &target_db)?;

        attach_measurement_metadata(
            &eq_dict,
            target_mode,
            &spectrum_res,
            &vad_backend,
            noise_reference_quality,
            noise_reference_status,
        )?;

        if let Some(proposal) = dynamic_mud_opt {
            eq_dict.set_item(
                "dynamic_mud_proposal",
                mud_proposal_to_pydict(py, &proposal)?,
            )?;
        }

        // Headroom validation callback (cleanly decoupled from headroom.rs).
        if let Some(hc) = headroom_callback.filter(|h| !h.is_none()) {
            let audio_for_headroom = match headroom_audio_data.filter(|a| !a.is_none()) {
                Some(a) => a,
                None => audio_data,
            };
            let chain_for_headroom = match headroom_candidate_base_eq_settings {
                Some(b) if !b.is_none() => headroom_chain_settings,
                _ => chain_settings,
            };
            let kwargs = PyDict::new(py);
            kwargs.set_item(
                "chain_settings",
                match chain_for_headroom {
                    Some(c) => c.clone().into_any(),
                    None => py.None().into_bound(py),
                },
            )?;
            kwargs.set_item("analysis_freqs", &freqs_arr)?;
            kwargs.set_item("measured_db", &smooth_arr)?;
            kwargs.set_item("target_db", &target_arr)?;
            kwargs.set_item("fit_context", &fit_context_dict)?;
            kwargs.set_item(
                "candidate_base_eq_settings",
                match headroom_candidate_base_eq_settings {
                    Some(b) => b.clone().into_any(),
                    None => py.None().into_bound(py),
                },
            )?;
            kwargs.set_item(
                "cancel_check",
                match cancel_check {
                    Some(c) => c.clone().into_any(),
                    None => py.None().into_bound(py),
                },
            )?;
            if let Some(tok) = cancel_token {
                kwargs.set_item("cancel_token", tok.clone())?;
            }
            eq_dict = hc
                .call((audio_for_headroom, sample_rate, &eq_dict), Some(&kwargs))?
                .cast_into::<PyDict>()?;
        }

        let post_apply = eq_dict
            .call_method1("get", ("apply_recommended", false))?
            .is_truthy()?;
        if !post_apply {
            let _ = eq_dict.del_item("dynamic_mud_proposal");
        }
        check_py_cancelled_with_token(py, cancel_check, cancel_handle.as_ref())?;

        // Step 5: Validation on unsmoothed spectrum_db.
        let val_dict: Bound<'py, PyDict> =
            if let Some(hook) = validate_analysis_hook.filter(|h| !h.is_none()) {
                let vr = hook.call1((&eq_dict, &raw_spec_arr, &freqs_arr))?;
                let out = PyDict::new(py);
                out.set_item("passed", vr.getattr("passed")?.is_truthy()?)?;
                out.set_item("reason", vr.getattr("reason")?)?;
                out.set_item("details", vr.getattr("details")?)?;
                out
            } else {
                py_validate_auto_eq_analysis(
                    py,
                    eq_dict.as_any(),
                    raw_spec_arr.as_any(),
                    freqs_arr.as_any(),
                )?
            };

        let details = val_dict
            .get_item("details")?
            .ok_or_else(|| PyValueError::new_err("validation missing details"))?
            .cast_into::<PyDict>()?;
        merge_validation_details(py, &details, &spectrum_res, &eq_dict)?;

        let passed = val_dict
            .get_item("passed")?
            .ok_or_else(|| PyValueError::new_err("validation missing passed"))?
            .is_truthy()?;
        if !passed {
            let reason = match val_dict.get_item("reason")? {
                Some(r) if !r.is_none() => r.str()?.extract::<String>()?,
                _ => "Recording too unclear. Please try again.".to_string(),
            };
            let failures: Vec<String> = match details.get_item("failures")? {
                Some(f) if !f.is_none() => f
                    .try_iter()?
                    .map(|item| item?.str()?.extract::<String>())
                    .collect::<PyResult<Vec<_>>>()?,
                _ => Vec::new(),
            };
            return Err(validation_error_to_py(py, &reason, &failures));
        }

        PyTuple::new(py, [eq_dict.into_any(), val_dict.into_any()])
    })
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(auto_eq_analyze, m)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::PI;

    fn synthetic_speech(sample_rate: f64, duration_s: f64) -> Vec<f64> {
        let len = (sample_rate * duration_s) as usize;
        (0..len)
            .map(|i| {
                let t = i as f64 / sample_rate;
                let f0 = 135.0 + 14.0 * (2.0 * PI * 0.55 * t).sin();
                let mut voice = 0.0;
                for h in 1..20 {
                    voice += (2.0 * PI * h as f64 * f0 * t).sin() / h as f64;
                }
                let env = 0.55 + 0.30 * (2.0 * PI * 2.1 * t).sin().max(0.0);
                0.045 * voice * env
            })
            .collect()
    }

    #[test]
    fn rejects_non_48khz_sample_rate() {
        let audio = vec![0.0_f64; 4096];
        let req = PipelineRequest {
            audio_data: &audio,
            sample_rate: 44_100.0,
            target_preset: "broadcast",
            target_mode: "adaptive",
            smoothing_strength: "conservative",
            band_targets: None,
            vad_probabilities: None,
            vad_backend: "provided",
            noise_audio: None,
            noise_spectrum_override: None,
            noise_reference_quality: 1.0,
            noise_reference_status: "usable",
            noise_reference_reasons: Vec::new(),
            tilt_policy: "voice_safe",
        };
        let err = analyze_auto_eq_core(
            &req,
            || Ok(()),
            |_, _, _, _, _| Ok(HeadroomInput::default()),
        )
        .unwrap_err();
        assert!(matches!(err, PipelineError::InvalidInput(msg) if msg.contains("48000")));
    }

    #[test]
    fn pipeline_runs_end_to_end_on_synthetic_voice() {
        let audio = synthetic_speech(SAMPLE_RATE, 4.0);
        let req = PipelineRequest {
            audio_data: &audio,
            sample_rate: SAMPLE_RATE,
            target_preset: "broadcast",
            target_mode: "adaptive",
            smoothing_strength: "conservative",
            band_targets: None,
            vad_probabilities: None,
            vad_backend: "energy",
            noise_audio: None,
            noise_spectrum_override: None,
            noise_reference_quality: 1.0,
            noise_reference_status: "usable",
            noise_reference_reasons: Vec::new(),
            tilt_policy: "voice_safe",
        };
        let out = analyze_auto_eq_core(
            &req,
            || Ok(()),
            |_, _, _, _, _| {
                Ok(HeadroomInput {
                    safe: true,
                    status: Some("safe".to_string()),
                    before_excess_db: Some(-1.0),
                    flat_excess_db: None,
                })
            },
        )
        .expect("synthetic voice pipeline succeeds");
        assert!(out.validation.passed);
        assert_eq!(out.target_mode, "adaptive");
        assert_eq!(out.eq_settings.band_gains.len(), 10);
        assert_eq!(out.vad_backend, "energy");
    }

    #[test]
    fn pipeline_propagates_cancellation() {
        let audio = vec![0.0_f64; 4096];
        let req = PipelineRequest {
            audio_data: &audio,
            sample_rate: SAMPLE_RATE,
            target_preset: "flat",
            target_mode: "static",
            smoothing_strength: "off",
            band_targets: None,
            vad_probabilities: None,
            vad_backend: "energy",
            noise_audio: None,
            noise_spectrum_override: None,
            noise_reference_quality: 1.0,
            noise_reference_status: "usable",
            noise_reference_reasons: Vec::new(),
            tilt_policy: "preserve",
        };
        let err = analyze_auto_eq_core(
            &req,
            || Err(PipelineError::Cancelled),
            |_, _, _, _, _| Ok(HeadroomInput::default()),
        )
        .unwrap_err();
        assert_eq!(err, PipelineError::Cancelled);
    }
}
