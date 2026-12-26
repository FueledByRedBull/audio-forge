//! The headroom rule applied to a simulated render, and the chain-settings
//! parsing the simulator's callers share.
//!
//! These replaced Python helpers and read the same Python objects the same
//! way: whatever the helpers accepted, refused or defaulted, these do.

use std::cell::RefCell;
use std::sync::atomic::Ordering;

use pyo3::exceptions::{PyOverflowError, PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PyFloat, PyInt, PyList, PyString, PyTuple};

use crate::analysis::cancel::CancelToken;
use crate::analysis::dynamic_bands::{build_dense_log_grid, voice_weights};
use crate::analysis::eq_quality::{evaluate_eq_quality, weighted_target_error, EqQualityMetrics};
pub use crate::analysis::failure_detection::{headroom_excess_split_db, headroom_shortfall_db};
use crate::analysis::numpy_sum;
use crate::analysis::optimizer::smooth_log_frequency_values;
use crate::analysis::spectral_ops::{np_clip_nan, np_interp};
use crate::audio::processor::python_api::{
    run_simulate_auto_eq_chain, simulate_auto_eq_chain as py_simulate_auto_eq_chain,
    OfflineChainMetrics, OfflineChainParams,
};
use crate::catch_panic;
use crate::config_ranges as defaults;
use crate::dsp::eq::{EqBandConfig, EqFilterType};
use crate::dsp::AutoMakeupActivityInput;
use crate::py_buffer;

pub(crate) const HEADROOM_TARGET_DB: f64 = 1.0;
pub(crate) const LIMITER_GAIN_REDUCTION_WARN_DB: f64 = 1.0;
pub(crate) const TRUE_PEAK_GAIN_REDUCTION_WARN_DB: f64 = 0.5;
pub(crate) const NATIVE_SAFETY_METRICS: [&str; 3] = [
    "pre_limiter_true_peak_headroom_db",
    "limiter_gain_reduction_db",
    "true_peak_limiter_gain_reduction_db",
];
pub const HEADROOM_SCALES: [f64; 7] = [1.0, 0.85, 0.70, 0.55, 0.40, 0.25, 0.0];
pub const REDUCED_RECOMMENDATION_CONFIDENCE_THRESHOLD: f64 = 0.725;
pub const DEFAULT_SAMPLE_RATE: f64 = 48_000.0;
const NUM_EQ_BANDS: usize = 10;
const BISECTION_MAX_ITERS: usize = 5;
const BISECTION_TOLERANCE: f64 = 0.03;
const SEED_PROBE_MIN: f64 = 0.1;
const SEED_PROBE_MAX: f64 = 0.95;
const REDUCED_SCALE_THRESHOLD: f64 = 0.70;
const ACTIVE_BAND_THRESHOLD_DB: f64 = 0.25;
const MAX_REASON_CHARS: usize = 256;

/// A band's frequency, gain and Q.
type Band = (f64, f64, f64);

/// How far a render passes the headroom rule, whichever term fails most; it
/// fits at <= 0. The readings must be finite: the binding returns infinity
/// for any other reading before calling this.
pub(crate) fn headroom_excess_db(
    pre_limiter_true_peak_headroom_db: f64,
    limiter_gain_reduction_db: f64,
    true_peak_limiter_gain_reduction_db: f64,
) -> f64 {
    let mut excess = HEADROOM_TARGET_DB - pre_limiter_true_peak_headroom_db;
    for term in [
        limiter_gain_reduction_db - LIMITER_GAIN_REDUCTION_WARN_DB,
        true_peak_limiter_gain_reduction_db - TRUE_PEAK_GAIN_REDUCTION_WARN_DB,
    ] {
        if term > excess {
            excess = term;
        }
    }
    excess
}

enum Reading {
    NotNumeric,
    Value(f64),
}

fn is_numpy_bool(value: &Bound<'_, PyAny>) -> bool {
    let ty = value.get_type();
    if let Ok(module) = ty.getattr("__module__") {
        if matches!(module.extract::<String>().as_deref(), Ok("numpy")) {
            if let Ok(name) = ty.name() {
                let s = name.to_string();
                return s == "bool_" || s == "bool";
            }
        }
    }
    false
}

/// `isinstance(value, (int, float, np.number))` for anything that is not a bool.
fn is_real_number(value: &Bound<'_, PyAny>) -> PyResult<bool> {
    if value.is_instance_of::<PyBool>() || is_numpy_bool(value) {
        return Ok(false);
    }
    if value.is_instance_of::<PyInt>() || value.is_instance_of::<PyFloat>() {
        return Ok(true);
    }
    let real = value.py().import("numbers")?.getattr("Real")?;
    value.is_instance(&real)
}

/// Python's `float(value)`.
fn python_float(value: &Bound<'_, PyAny>) -> PyResult<f64> {
    value
        .py()
        .get_type::<PyFloat>()
        .call1((value,))?
        .extract::<f64>()
}

fn read_metric(simulation: &Bound<'_, PyAny>, key: &str) -> PyResult<Reading> {
    let value = simulation.call_method1("get", (key,))?;
    if !is_real_number(&value)? {
        return Ok(Reading::NotNumeric);
    }
    Ok(Reading::Value(python_float(&value)?))
}

fn simulation_excess_db(simulation: &Bound<'_, PyAny>) -> PyResult<f64> {
    let mut metrics = [0.0; 3];
    for (slot, key) in metrics.iter_mut().zip(NATIVE_SAFETY_METRICS) {
        match read_metric(simulation, key)? {
            Reading::Value(value) if value.is_finite() => *slot = value,
            _ => return Ok(f64::INFINITY),
        }
    }
    Ok(headroom_excess_db(metrics[0], metrics[1], metrics[2]))
}

/// How far a simulation passes the headroom rule; a reading that is missing
/// or not a finite number makes it infinite.
#[pyfunction(name = "headroom_excess_db")]
pub(crate) fn py_headroom_excess_db(simulation: &Bound<'_, PyAny>) -> PyResult<f64> {
    catch_panic(|| simulation_excess_db(simulation))
}

#[pyfunction]
pub(crate) fn is_headroom_safe(simulation: &Bound<'_, PyAny>) -> PyResult<bool> {
    catch_panic(|| Ok(simulation_excess_db(simulation)? <= 0.0))
}

/// What is wrong with the safety metrics of a simulator result, one message per metric.
#[pyfunction]
pub(crate) fn safety_metric_problems(simulation: &Bound<'_, PyAny>) -> PyResult<Vec<String>> {
    catch_panic(|| {
        let mut problems = Vec::new();
        for key in NATIVE_SAFETY_METRICS {
            match read_metric(simulation, key)? {
                Reading::NotNumeric => problems.push(format!("{key} is missing or non-numeric")),
                Reading::Value(value) if !value.is_finite() => {
                    problems.push(format!("{key} is not finite"));
                }
                Reading::Value(_) => {}
            }
        }
        Ok(problems)
    })
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("HEADROOM_TARGET_DB", HEADROOM_TARGET_DB)?;
    m.add(
        "LIMITER_GAIN_REDUCTION_WARN_DB",
        LIMITER_GAIN_REDUCTION_WARN_DB,
    )?;
    m.add(
        "TRUE_PEAK_GAIN_REDUCTION_WARN_DB",
        TRUE_PEAK_GAIN_REDUCTION_WARN_DB,
    )?;
    m.add(
        "NATIVE_SAFETY_METRICS",
        PyTuple::new(m.py(), NATIVE_SAFETY_METRICS)?,
    )?;
    m.add_function(wrap_pyfunction!(py_headroom_excess_db, m)?)?;
    m.add_function(wrap_pyfunction!(is_headroom_safe, m)?)?;
    m.add_function(wrap_pyfunction!(safety_metric_problems, m)?)?;
    m.add_function(wrap_pyfunction!(flatten_chain_settings, m)?)?;
    m.add_function(wrap_pyfunction!(band_array_eq_inputs, m)?)?;
    m.add_function(wrap_pyfunction!(auto_eq_headroom_shortfall_db, m)?)?;
    m.add_function(wrap_pyfunction!(auto_eq_headroom_excess_split_db, m)?)?;
    m.add_function(wrap_pyfunction!(auto_eq_refresh_scaled_eq_metadata, m)?)?;
    m.add_function(wrap_pyfunction!(auto_eq_apply_headroom_validation, m)?)?;
    Ok(())
}

fn not_a(what: &str, value: &Bound<'_, PyAny>) -> PyResult<PyErr> {
    Ok(PyValueError::new_err(format!(
        "chain setting is not {what}: {}",
        value.repr()?
    )))
}

/// A refusal of `float(value)` or `int(value)` for this value; any other error is real.
fn is_conversion_refusal(error: &PyErr, py: Python<'_>) -> bool {
    error.is_instance_of::<PyTypeError>(py)
        || error.is_instance_of::<PyValueError>(py)
        || error.is_instance_of::<PyOverflowError>(py)
}

fn finite_float(value: &Bound<'_, PyAny>) -> PyResult<f64> {
    if !value.is_instance_of::<PyBool>() {
        match python_float(value) {
            Ok(parsed) if parsed.is_finite() => return Ok(parsed),
            Ok(_) => {}
            Err(error) if is_conversion_refusal(&error, value.py()) => {}
            Err(error) => return Err(error),
        }
    }
    Err(not_a("a finite number", value)?)
}

/// `default` for a setting that is absent; a value that is no finite number is an error.
fn as_float(value: &Bound<'_, PyAny>, default: f64) -> PyResult<f64> {
    if value.is_none() {
        Ok(default)
    } else {
        finite_float(value)
    }
}

fn as_bool(value: &Bound<'_, PyAny>, default: bool) -> PyResult<bool> {
    if value.is_none() {
        return Ok(default);
    }
    if value.is_instance_of::<PyBool>() || is_numpy_bool(value) {
        return value.is_truthy();
    }
    Err(not_a("a boolean", value)?)
}

fn as_int<'py>(value: &Bound<'py, PyAny>, default: i64) -> PyResult<Bound<'py, PyAny>> {
    let py = value.py();
    if value.is_none() {
        return Ok(default.into_pyobject(py)?.into_any());
    }
    if !value.is_instance_of::<PyBool>() {
        match py.get_type::<PyInt>().call1((value,)) {
            Ok(parsed) => return Ok(parsed),
            Err(error) if is_conversion_refusal(&error, py) => {}
            Err(error) => return Err(error),
        }
    }
    Err(not_a("an integer", value)?)
}

fn get<'py>(section: &Bound<'py, PyAny>, key: &str) -> PyResult<Bound<'py, PyAny>> {
    section.call_method1("get", (key,))
}

/// Python's `a.get(k1) or a.get(k2) or ... or {}`.
fn first_truthy<'py>(chain: &Bound<'py, PyAny>, keys: &[&str]) -> PyResult<Bound<'py, PyAny>> {
    for key in keys {
        let section = get(chain, key)?;
        if section.is_truthy()? {
            return Ok(section);
        }
    }
    Ok(PyDict::new(chain.py()).into_any())
}

/// The flat settings the chain simulator takes, from the nested ones the
/// presets and dialogs hold. An absent setting takes its default; one that is
/// no finite number, boolean or integer is an error rather than a default,
/// since the default would be simulated and certified as the candidate's.
/// Settings the simulator already takes flat override what the nested ones gave.
#[pyfunction]
#[pyo3(signature = (chain_settings=None))]
pub(crate) fn flatten_chain_settings<'py>(
    py: Python<'py>,
    chain_settings: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    catch_panic(|| {
        let chain = match chain_settings {
            Some(chain) if chain.is_truthy()? => chain.clone(),
            _ => PyDict::new(py).into_any(),
        };
        let deesser = first_truthy(&chain, &["deesser"])?;
        let compressor = first_truthy(&chain, &["compressor"])?;
        let warmth = first_truthy(&chain, &["warmth"])?;
        let limiter = first_truthy(&chain, &["limiter"])?;
        let gate = first_truthy(&chain, &["gate", "gate_settings"])?;
        let suppressor = first_truthy(
            &chain,
            &[
                "suppressor",
                "suppression",
                "rnnoise",
                "suppressor_settings",
            ],
        )?;

        let flattened = PyDict::new(py);
        flattened.set_item(
            "return_output_audio",
            as_bool(&get(&chain, "return_output_audio")?, false)?,
        )?;
        let section_bool = |section: &Bound<'py, PyAny>, key: &str, default: bool| {
            as_bool(&get(section, key)?, default)
        };
        let section_float = |section: &Bound<'py, PyAny>, key: &str, default: f64| {
            as_float(&get(section, key)?, default)
        };

        flattened.set_item(
            "deesser_enabled",
            section_bool(&deesser, "enabled", defaults::DEESSER_ENABLED_DEFAULT)?,
        )?;
        flattened.set_item(
            "deesser_auto_enabled",
            section_bool(
                &deesser,
                "auto_enabled",
                defaults::DEESSER_AUTO_ENABLED_DEFAULT,
            )?,
        )?;
        for (name, key, default) in [
            (
                "deesser_auto_amount",
                "auto_amount",
                defaults::DEESSER_AUTO_AMOUNT_DEFAULT,
            ),
            (
                "deesser_low_cut_hz",
                "low_cut_hz",
                defaults::DEESSER_LOW_CUT_DEFAULT_HZ,
            ),
            (
                "deesser_high_cut_hz",
                "high_cut_hz",
                defaults::DEESSER_HIGH_CUT_DEFAULT_HZ,
            ),
            (
                "deesser_threshold_db",
                "threshold_db",
                defaults::DEESSER_THRESHOLD_DEFAULT_DB,
            ),
            ("deesser_ratio", "ratio", defaults::DEESSER_RATIO_DEFAULT),
            (
                "deesser_attack_ms",
                "attack_ms",
                defaults::DEESSER_ATTACK_DEFAULT_MS,
            ),
            (
                "deesser_release_ms",
                "release_ms",
                defaults::DEESSER_RELEASE_DEFAULT_MS,
            ),
            (
                "deesser_max_reduction_db",
                "max_reduction_db",
                defaults::DEESSER_MAX_REDUCTION_DEFAULT_DB,
            ),
        ] {
            flattened.set_item(name, section_float(&deesser, key, default)?)?;
        }

        flattened.set_item(
            "compressor_enabled",
            section_bool(&compressor, "enabled", defaults::COMPRESSOR_ENABLED_DEFAULT)?,
        )?;
        for (name, key, default) in [
            (
                "compressor_threshold_db",
                "threshold_db",
                defaults::COMPRESSOR_THRESHOLD_DEFAULT_DB,
            ),
            (
                "compressor_ratio",
                "ratio",
                defaults::COMPRESSOR_RATIO_DEFAULT,
            ),
            (
                "compressor_attack_ms",
                "attack_ms",
                defaults::COMPRESSOR_ATTACK_DEFAULT_MS,
            ),
            (
                "compressor_release_ms",
                "release_ms",
                defaults::COMPRESSOR_RELEASE_DEFAULT_MS,
            ),
            (
                "compressor_makeup_gain_db",
                "makeup_gain_db",
                defaults::COMPRESSOR_MAKEUP_DEFAULT_DB,
            ),
        ] {
            flattened.set_item(name, section_float(&compressor, key, default)?)?;
        }
        flattened.set_item(
            "compressor_adaptive_release",
            section_bool(
                &compressor,
                "adaptive_release",
                defaults::COMPRESSOR_ADAPTIVE_RELEASE_DEFAULT,
            )?,
        )?;
        flattened.set_item(
            "compressor_base_release_ms",
            section_float(
                &compressor,
                "base_release_ms",
                defaults::COMPRESSOR_BASE_RELEASE_DEFAULT_MS,
            )?,
        )?;
        flattened.set_item(
            "compressor_auto_makeup_enabled",
            section_bool(
                &compressor,
                "auto_makeup_enabled",
                defaults::COMPRESSOR_AUTO_MAKEUP_DEFAULT,
            )?,
        )?;
        flattened.set_item(
            "compressor_target_lufs",
            section_float(
                &compressor,
                "target_lufs",
                defaults::COMPRESSOR_TARGET_LUFS_DEFAULT,
            )?,
        )?;
        flattened.set_item(
            "compressor_noise_reference_reliability",
            section_float(
                &compressor,
                "noise_reference_reliability",
                defaults::COMPRESSOR_NOISE_REFERENCE_RELIABILITY_DEFAULT,
            )?,
        )?;
        flattened.set_item(
            "compressor_sidechain_highpass_enabled",
            section_bool(
                &compressor,
                "sidechain_highpass_enabled",
                defaults::COMPRESSOR_SIDECHAIN_HIGHPASS_DEFAULT,
            )?,
        )?;

        flattened.set_item(
            "warmth_enabled",
            section_bool(&warmth, "enabled", defaults::WARMTH_ENABLED_DEFAULT)?,
        )?;
        flattened.set_item(
            "warmth_drive_db",
            section_float(&warmth, "drive_db", defaults::WARMTH_DRIVE_DEFAULT_DB)?,
        )?;
        flattened.set_item(
            "warmth_character",
            section_float(&warmth, "character", defaults::WARMTH_CHARACTER_DEFAULT)?,
        )?;
        flattened.set_item(
            "warmth_mix",
            section_float(&warmth, "mix", defaults::WARMTH_MIX_DEFAULT)?,
        )?;

        flattened.set_item(
            "limiter_enabled",
            section_bool(&limiter, "enabled", defaults::LIMITER_ENABLED_DEFAULT)?,
        )?;
        flattened.set_item(
            "limiter_ceiling_db",
            section_float(&limiter, "ceiling_db", defaults::LIMITER_CEILING_DEFAULT_DB)?,
        )?;
        flattened.set_item(
            "limiter_release_ms",
            section_float(&limiter, "release_ms", defaults::LIMITER_RELEASE_DEFAULT_MS)?,
        )?;
        flattened.set_item(
            "limiter_careful_output_enabled",
            section_bool(
                &limiter,
                "careful_output_enabled",
                defaults::LIMITER_CAREFUL_OUTPUT_DEFAULT,
            )?,
        )?;

        let mapping = py.import("collections.abc")?.getattr("Mapping")?;
        if gate.is_instance(&mapping)? {
            flattened.set_item(
                "gate_enabled",
                section_bool(&gate, "enabled", defaults::GATE_ENABLED_DEFAULT)?,
            )?;
            flattened.set_item(
                "gate_threshold_db",
                section_float(&gate, "threshold_db", defaults::GATE_THRESHOLD_DEFAULT_DB)?,
            )?;
            flattened.set_item(
                "gate_range_db",
                section_float(&gate, "range_db", defaults::GATE_RANGE_DEFAULT_DB)?,
            )?;
            flattened.set_item(
                "gate_attack_ms",
                section_float(&gate, "attack_ms", defaults::GATE_ATTACK_DEFAULT_MS)?,
            )?;
            flattened.set_item(
                "gate_release_ms",
                section_float(&gate, "release_ms", defaults::GATE_RELEASE_DEFAULT_MS)?,
            )?;
            flattened.set_item(
                "gate_mode",
                as_int(
                    &get(&gate, "gate_mode")?,
                    i64::from(defaults::GATE_MODE_DEFAULT),
                )?,
            )?;
            flattened.set_item(
                "gate_vad_threshold",
                section_float(&gate, "vad_threshold", defaults::VAD_THRESHOLD_DEFAULT)?,
            )?;
            flattened.set_item(
                "gate_vad_hold_time_ms",
                section_float(&gate, "vad_hold_time_ms", defaults::VAD_HOLD_DEFAULT_MS)?,
            )?;
            flattened.set_item(
                "gate_vad_pre_gain",
                section_float(&gate, "vad_pre_gain", defaults::VAD_PRE_GAIN_DEFAULT)?,
            )?;
            flattened.set_item(
                "gate_auto_threshold_enabled",
                section_bool(
                    &gate,
                    "auto_threshold_enabled",
                    defaults::GATE_AUTO_THRESHOLD_DEFAULT,
                )?,
            )?;
            flattened.set_item(
                "gate_margin_db",
                section_float(&gate, "gate_margin_db", defaults::GATE_MARGIN_DEFAULT_DB)?,
            )?;
        }
        if suppressor.is_instance(&mapping)? {
            flattened.set_item(
                "suppressor_enabled",
                section_bool(&suppressor, "enabled", defaults::RNNOISE_ENABLED_DEFAULT)?,
            )?;
            flattened.set_item(
                "suppressor_strength",
                section_float(&suppressor, "strength", defaults::RNNOISE_STRENGTH_DEFAULT)?,
            )?;
            flattened.set_item(
                "noise_model",
                suppressor
                    .call_method1("get", ("model", defaults::NOISE_MODEL_DEFAULT.id()))?
                    .str()?,
            )?;
        }

        // Explicit native-boundary values override defaults derived from missing
        // nested settings. Accept only the controls this adapter already knows.
        let deepcopy = py.import("copy")?.getattr("deepcopy")?;
        let known: Vec<Bound<'py, PyAny>> = flattened.keys().iter().collect();
        let passthrough = [
            "full_chain",
            "input_pre_filtered",
            "input_cleanup_mode",
            "processing_mode",
            "vad_probabilities",
            "vad_available",
            "auto_makeup_activity",
            "return_auto_makeup_activity",
        ]
        .map(|key| PyString::new(py, key).into_any());
        for key in known.into_iter().chain(passthrough) {
            if chain.contains(&key)? {
                flattened.set_item(&key, deepcopy.call1((chain.get_item(&key)?,))?)?;
            }
        }
        Ok(flattened)
    })
}

fn band_array_list<'py>(
    eq_settings: &Bound<'py, PyAny>,
    key: &str,
) -> PyResult<Bound<'py, PyList>> {
    let values = get(eq_settings, key)?;
    let values = if values.is_truthy()? {
        values
    } else {
        PyList::empty(eq_settings.py()).into_any()
    };
    Ok(eq_settings
        .py()
        .get_type::<PyList>()
        .call1((values,))?
        .cast_into::<PyList>()?)
}

/// The bands and the enabled flag of an Auto-EQ result that carries the
/// `band_freqs`, `band_gains` and `band_qs` arrays.
#[pyfunction]
pub(crate) fn band_array_eq_inputs(eq_settings: &Bound<'_, PyAny>) -> PyResult<(Vec<Band>, bool)> {
    catch_panic(|| {
        let freqs = band_array_list(eq_settings, "band_freqs")?;
        let gains = band_array_list(eq_settings, "band_gains")?;
        let qs = band_array_list(eq_settings, "band_qs")?;
        if !(freqs.len() == gains.len() && gains.len() == qs.len() && qs.len() == NUM_EQ_BANDS) {
            return Err(PyValueError::new_err(
                "Auto-EQ settings must contain 10 frequencies, gains, and Q values",
            ));
        }
        let mut bands = Vec::with_capacity(NUM_EQ_BANDS);
        for ((freq, gain), q) in freqs.iter().zip(gains.iter()).zip(qs.iter()) {
            bands.push((
                finite_float(&freq)?,
                finite_float(&gain)?,
                finite_float(&q)?,
            ));
        }
        let fallback = get(eq_settings, "eq_enabled")?;
        let enabled = eq_settings.call_method1("get", ("enabled", fallback))?;
        Ok((bands, as_bool(&enabled, defaults::EQ_ENABLED_DEFAULT)?))
    })
}

/// Pure-Rust representation of a single chain simulation result.
#[derive(Debug, Clone)]
pub struct HeadroomSimulationResult {
    pub pre_limiter_true_peak_headroom_db: f64,
    pub limiter_gain_reduction_db: f64,
    pub true_peak_limiter_gain_reduction_db: f64,
    pub output_true_peak_db: Option<f64>,
    pub authoritative: bool,
    pub simulation_backend: Option<String>,
    pub native_simulation_failure: Option<String>,
    pub(crate) metrics: Option<OfflineChainMetrics>,
}

impl HeadroomSimulationResult {
    pub(crate) fn from_metrics(metrics: OfflineChainMetrics) -> Self {
        let output_peak = f64::from(metrics.output_true_peak_db);
        Self {
            pre_limiter_true_peak_headroom_db: f64::from(metrics.pre_limiter_true_peak_headroom_db),
            limiter_gain_reduction_db: f64::from(metrics.limiter_gain_reduction_db),
            true_peak_limiter_gain_reduction_db: f64::from(
                metrics.true_peak_limiter_gain_reduction_db,
            ),
            output_true_peak_db: output_peak.is_finite().then_some(output_peak),
            authoritative: true,
            simulation_backend: Some("rust".to_string()),
            native_simulation_failure: None,
            metrics: Some(metrics),
        }
    }

    pub fn excess_db(&self) -> f64 {
        if self.pre_limiter_true_peak_headroom_db.is_finite()
            && self.limiter_gain_reduction_db.is_finite()
            && self.true_peak_limiter_gain_reduction_db.is_finite()
        {
            headroom_excess_db(
                self.pre_limiter_true_peak_headroom_db,
                self.limiter_gain_reduction_db,
                self.true_peak_limiter_gain_reduction_db,
            )
        } else {
            f64::INFINITY
        }
    }

    pub fn is_safe(&self) -> bool {
        self.excess_db() <= 0.0
    }
}

/// Optional fit context used to rescore scaled EQ gains.
#[derive(Debug, Clone)]
pub struct HeadroomFitContext {
    pub freqs: Vec<f64>,
    pub measured_db: Vec<f64>,
    pub target_db: Vec<f64>,
    pub weights: Option<Vec<f64>>,
}

/// Pure-Rust input metadata for scaled EQ evaluation and headroom validation.
#[derive(Debug, Clone)]
pub struct HeadroomEqInput {
    pub band_freqs: [f64; NUM_EQ_BANDS],
    pub band_gains: [f64; NUM_EQ_BANDS],
    pub band_qs: [f64; NUM_EQ_BANDS],
    pub enabled: bool,
    pub validation_gain_scale: f64,
    pub headroom_gain_scale: f64,
    pub capture_confidence: f64,
    pub analysis_confidence: f64,
    pub validation_confidence: f64,
    pub band_confidences: Option<[f64; NUM_EQ_BANDS]>,
    pub recommendation_status: String,
    pub recommendation_reasons: Vec<String>,
    pub abstention_reasons: Vec<String>,
}

/// Pure-Rust metadata computed by [`refresh_scaled_eq_metadata_native`].
#[derive(Debug, Clone)]
pub struct ScaledEqMetadata {
    pub active_band_count: usize,
    pub eq_quality: EqQualityMetrics,
    pub max_adjacent_gain_difference_db: f64,
    pub max_adjacent_gain_slope_db_per_octave: f64,
    pub validation_before_error_db: Option<f64>,
    pub validation_after_error_db: Option<f64>,
    pub validation_confidence: Option<f64>,
    pub analysis_confidence: Option<f64>,
    pub eq_confidence: Option<f64>,
    pub capture_confidence: Option<f64>,
    pub recommendation_status: String,
    pub apply_recommended: bool,
    pub recommendation_reasons: Vec<String>,
    pub abstention_reasons: Vec<String>,
}

/// Pure-Rust outcome of [`apply_headroom_validation_native`].
#[derive(Debug, Clone)]
pub struct HeadroomValidationOutcome {
    pub band_gains: [f64; NUM_EQ_BANDS],
    pub validation_gain_scale: f64,
    pub headroom_gain_scale: f64,
    pub metadata: ScaledEqMetadata,
    pub safe: bool,
    pub authoritative: bool,
    pub advisory: bool,
    pub meets_advisory_thresholds: bool,
    pub status: &'static str,
    pub before: HeadroomSimulationResult,
    pub after: HeadroomSimulationResult,
    pub before_index: usize,
    pub after_index: usize,
    pub reference_excess_db: Option<f64>,
    pub flat_excess_db: Option<f64>,
    pub over_rule_flat_excess_db: Option<f64>,
    pub incumbent_excess_db: Option<f64>,
    pub incumbent_output_true_peak_db: Option<f64>,
    pub accepted_over_rule: bool,
    pub declined: bool,
    pub native_simulation_failure: Option<String>,
}

/// Error returned by [`apply_headroom_validation_native`].
#[derive(Debug, Clone, PartialEq)]
pub enum HeadroomValidationError {
    Cancelled,
    SimulationFailed { kind: String, message: String },
}

fn truncate_chars(text: &str, max_chars: usize) -> String {
    text.chars().take(max_chars).collect()
}

fn regularize_correction_residual(
    dense_freqs: &[f64],
    residual_db: &[f64],
    smoothing_strength: &str,
) -> Vec<f64> {
    let strength = match smoothing_strength.trim().to_ascii_lowercase().as_str() {
        "off" => "off",
        "balanced" => "balanced",
        "broad" => "broad",
        _ => "conservative",
    };
    if strength == "off" {
        return residual_db.to_vec();
    }
    let medium = smooth_log_frequency_values(dense_freqs, residual_db, 0.16);
    let broad_width = match strength {
        "conservative" => 0.40,
        "broad" => 0.55,
        _ => 0.28,
    };
    let broad = smooth_log_frequency_values(dense_freqs, residual_db, broad_width);
    let max_local_excursion = match strength {
        "conservative" => 3.0,
        "broad" => 2.0,
        _ => 5.0,
    };
    let broad_blend = match strength {
        "conservative" => 0.35,
        "broad" => 0.55,
        _ => 0.18,
    };
    residual_db
        .iter()
        .zip(medium.iter())
        .zip(broad.iter())
        .map(|((&r, &m), &b)| {
            let local = np_clip_nan(r - m, -max_local_excursion, max_local_excursion);
            let clamped = m + local;
            (1.0 - broad_blend) * clamped + broad_blend * b
        })
        .collect()
}

fn log_frequency_mean(freqs: &[f64], values: &[f64], low_hz: f64, high_hz: f64) -> f64 {
    if freqs.is_empty() || values.is_empty() {
        return 0.0;
    }
    let dense_freqs = build_dense_log_grid(freqs);
    let dense_values = np_interp(
        &dense_freqs,
        freqs,
        values,
        values[0],
        values[values.len() - 1],
    );
    let mut voice_vals = Vec::new();
    for (&f, &v) in dense_freqs.iter().zip(dense_values.iter()) {
        if f >= low_hz && f <= high_hz {
            voice_vals.push(v);
        }
    }
    if voice_vals.is_empty() {
        numpy_sum(&dense_values) / dense_values.len() as f64
    } else {
        numpy_sum(&voice_vals) / voice_vals.len() as f64
    }
}

/// Build the normalized dense fit context matching `optimizer._build_fit_context`.
pub fn build_fit_context_native(
    freqs: &[f64],
    measured_db: &[f64],
    target_db: &[f64],
    tilt_policy: &str,
    smoothing_strength: &str,
) -> Result<HeadroomFitContext, String> {
    if freqs.is_empty() || freqs.len() != measured_db.len() || freqs.len() != target_db.len() {
        return Err("freqs, measured_db, and target_db must be non-empty and equal length".into());
    }
    let voice_avg = log_frequency_mean(freqs, measured_db, 100.0, 8000.0);
    let measured_normalized: Vec<f64> = measured_db.iter().map(|&m| m - voice_avg).collect();
    let policy = {
        let trimmed = tilt_policy.trim().to_ascii_lowercase();
        if trimmed.is_empty() {
            "voice_safe".to_string()
        } else {
            trimmed
        }
    };
    if !matches!(policy.as_str(), "preserve" | "voice_safe") {
        return Err(format!("Unknown spectral tilt policy: {policy}"));
    }
    let dense_freqs = build_dense_log_grid(freqs);
    let measured_dense_db = np_interp(
        &dense_freqs,
        freqs,
        &measured_normalized,
        measured_normalized[0],
        measured_normalized[measured_normalized.len() - 1],
    );
    let mut target_dense_db = np_interp(
        &dense_freqs,
        freqs,
        target_db,
        target_db[0],
        target_db[target_db.len() - 1],
    );
    if policy == "voice_safe" {
        for (t, &m) in target_dense_db.iter_mut().zip(measured_dense_db.iter()) {
            *t += m;
        }
    }
    let residual: Vec<f64> = target_dense_db
        .iter()
        .zip(measured_dense_db.iter())
        .map(|(&t, &m)| t - m)
        .collect();
    let regularized = regularize_correction_residual(&dense_freqs, &residual, smoothing_strength);
    let final_target: Vec<f64> = measured_dense_db
        .iter()
        .zip(regularized.iter())
        .map(|(&m, &r)| m + r)
        .collect();
    Ok(HeadroomFitContext {
        freqs: dense_freqs,
        measured_db: measured_dense_db,
        target_db: final_target,
        weights: None,
    })
}

/// Validation confidence matching `optimizer._validation_confidence`.
pub fn validation_confidence(
    before_error: f64,
    after_error: f64,
    validation_gain_scale: f64,
) -> f64 {
    let improvement_score = if before_error <= 1e-9 {
        1.0
    } else {
        let ratio = ((before_error - after_error) / before_error).max(0.0);
        np_clip_nan(ratio / 0.20, 0.0, 1.0)
    };
    np_clip_nan(
        0.35 + 0.35 * improvement_score + 0.30 * validation_gain_scale,
        0.0,
        1.0,
    )
}

/// Overall confidence matching `optimizer._overall_confidence`.
pub fn overall_confidence(
    band_confidences: &[f64; NUM_EQ_BANDS],
    gains: &[f64; NUM_EQ_BANDS],
    capture_confidence: f64,
    val_confidence: f64,
) -> (f64, f64, f64) {
    let mut active_sum = 0.0;
    let mut active_count = 0usize;
    let mut all_sum = 0.0;
    for (&conf, &gain) in band_confidences.iter().zip(gains.iter()) {
        all_sum += conf;
        if gain.abs() >= ACTIVE_BAND_THRESHOLD_DB {
            active_sum += conf;
            active_count += 1;
        }
    }
    let eq_confidence = if active_count > 0 {
        active_sum / active_count as f64
    } else {
        all_sum / NUM_EQ_BANDS as f64
    };
    let overall = np_clip_nan(
        0.55 * eq_confidence + 0.25 * capture_confidence + 0.20 * val_confidence,
        0.0,
        1.0,
    );
    (overall, eq_confidence, capture_confidence)
}

/// Build legacy-role 10-band correction configs for typed EQ simulation.
pub fn build_correction_eq_bands(
    freqs: &[f64; NUM_EQ_BANDS],
    gains: &[f64; NUM_EQ_BANDS],
    qs: &[f64; NUM_EQ_BANDS],
) -> [EqBandConfig; NUM_EQ_BANDS] {
    std::array::from_fn(|index| {
        let mut cfg = EqBandConfig::default_for_index(index);
        cfg.filter_type = match index {
            0 => EqFilterType::LowShelf,
            9 => EqFilterType::HighShelf,
            _ => EqFilterType::Bell,
        };
        cfg.frequency_hz = freqs[index];
        cfg.gain_db = gains[index];
        cfg.q = qs[index];
        cfg.slope_db_per_octave = 12;
        cfg.enabled = true;
        cfg
    })
}

/// Pure-Rust candidate chain simulator calling `run_simulate_auto_eq_chain` directly.
pub(crate) fn simulate_auto_eq_chain_native(
    audio: &[f32],
    sample_rate: f64,
    params: &OfflineChainParams,
) -> Result<HeadroomSimulationResult, String> {
    let metrics = run_simulate_auto_eq_chain(audio, sample_rate, params)?;
    Ok(HeadroomSimulationResult::from_metrics(metrics))
}

/// Pure-Rust port of `headroom._refresh_scaled_eq_metadata`.
pub fn refresh_scaled_eq_metadata_native(
    eq: &HeadroomEqInput,
    fit_context: Option<&HeadroomFitContext>,
    sample_rate: f64,
) -> Result<ScaledEqMetadata, String> {
    let gains = eq.band_gains;
    let centers = eq.band_freqs;
    let qs = eq.band_qs;

    let active_band_count = gains
        .iter()
        .filter(|g| g.abs() >= ACTIVE_BAND_THRESHOLD_DB)
        .count();
    let eq_quality = evaluate_eq_quality(&centers, &gains, &qs, sample_rate, None, None, None)?;

    let mut max_diff = 0.0_f64;
    let mut max_slope = 0.0_f64;
    for i in 0..(NUM_EQ_BANDS - 1) {
        let diff = (gains[i + 1] - gains[i]).abs();
        if diff > max_diff || diff.is_nan() {
            max_diff = diff;
        }
        let octave_gap = (centers[i + 1].max(1e-6).log2() - centers[i].max(1e-6).log2()).max(1e-6);
        let slope = diff / octave_gap;
        if slope > max_slope || slope.is_nan() {
            max_slope = slope;
        }
    }

    let mut validation_before_error_db = None;
    let mut validation_after_error_db = None;
    let mut out_val_conf = None;
    let mut out_analysis_conf = None;
    let mut out_eq_conf = None;
    let mut out_capture_conf = None;

    if let Some(ctx) = fit_context {
        if !ctx.freqs.is_empty()
            && ctx.freqs.len() == ctx.measured_db.len()
            && ctx.freqs.len() == ctx.target_db.len()
        {
            let owned_weights;
            let weights: &[f64] = match ctx.weights.as_deref() {
                Some(w) => w,
                None => {
                    owned_weights = voice_weights(&ctx.freqs);
                    &owned_weights
                }
            };
            let zero_gains = [0.0_f64; NUM_EQ_BANDS];
            let before_error = weighted_target_error(
                &ctx.freqs,
                &ctx.measured_db,
                &ctx.target_db,
                &zero_gains,
                &qs,
                &centers,
                Some(weights),
                sample_rate,
            )?;
            let after_error = weighted_target_error(
                &ctx.freqs,
                &ctx.measured_db,
                &ctx.target_db,
                &gains,
                &qs,
                &centers,
                Some(weights),
                sample_rate,
            )?;
            let val_conf =
                validation_confidence(before_error, after_error, eq.validation_gain_scale);
            validation_before_error_db = Some(before_error);
            validation_after_error_db = Some(after_error);
            out_val_conf = Some(val_conf);
            if let Some(band_confs) = &eq.band_confidences {
                let (overall, eq_conf, cap_conf) =
                    overall_confidence(band_confs, &gains, eq.capture_confidence, val_conf);
                out_analysis_conf = Some(overall);
                out_eq_conf = Some(eq_conf);
                out_capture_conf = Some(cap_conf);
            }
        }
    }

    let mut status = eq.recommendation_status.clone();
    let mut recommendation_reasons = eq.recommendation_reasons.clone();
    let mut abstention_reasons = eq.abstention_reasons.clone();
    let scale = eq.headroom_gain_scale;
    let effective_analysis_conf = out_analysis_conf.unwrap_or(eq.analysis_confidence);
    if scale < 1.0 && active_band_count == 0 {
        status = "abstain".to_string();
        let reason = "headroom validation removed the usable correction".to_string();
        if !abstention_reasons.contains(&reason) {
            abstention_reasons
                .push("headroom validation removed the usable correction".to_string());
        }
    } else if status == "apply"
        && (scale < REDUCED_SCALE_THRESHOLD
            || effective_analysis_conf < REDUCED_RECOMMENDATION_CONFIDENCE_THRESHOLD)
    {
        status = "reduced".to_string();
        let reason = "headroom validation reduced the fitted correction".to_string();
        if !recommendation_reasons.contains(&reason) {
            recommendation_reasons
                .push("headroom validation reduced the fitted correction".to_string());
        }
    }
    let apply_recommended = status != "abstain";

    Ok(ScaledEqMetadata {
        active_band_count,
        eq_quality,
        max_adjacent_gain_difference_db: max_diff,
        max_adjacent_gain_slope_db_per_octave: max_slope,
        validation_before_error_db,
        validation_after_error_db,
        validation_confidence: out_val_conf,
        analysis_confidence: out_analysis_conf,
        eq_confidence: out_eq_conf,
        capture_confidence: out_capture_conf,
        recommendation_status: status,
        apply_recommended,
        recommendation_reasons,
        abstention_reasons,
    })
}

/// Pure-Rust seeded bisection and headroom validation engine.
///
/// Direct Rust callers (`optimizer.rs`, `voice_setup.rs`) can invoke this
/// with zero Python/GIL interaction by providing closures backed by
/// [`simulate_auto_eq_chain_native`].
#[allow(clippy::too_many_arguments)]
pub fn apply_headroom_validation_native<FSim, FInc, FCancel>(
    eq: &HeadroomEqInput,
    fit_context: Option<&HeadroomFitContext>,
    sample_rate: f64,
    has_typed_base_eq: bool,
    mut simulate_scale: FSim,
    mut simulate_incumbent: FInc,
    mut check_cancelled: FCancel,
) -> Result<HeadroomValidationOutcome, HeadroomValidationError>
where
    FSim: FnMut(
        f64,
        &[f64; NUM_EQ_BANDS],
    ) -> Result<HeadroomSimulationResult, HeadroomValidationError>,
    FInc: FnMut() -> Result<HeadroomSimulationResult, HeadroomValidationError>,
    FCancel: FnMut() -> Result<(), HeadroomValidationError>,
{
    let original_gains = eq.band_gains;
    let scale_gains =
        |scale: f64| -> [f64; NUM_EQ_BANDS] { std::array::from_fn(|i| original_gains[i] * scale) };

    check_cancelled()?;
    let before_gains = scale_gains(1.0);
    let before = simulate_scale(1.0, &before_gains)?;
    let mut rendered: Vec<(f64, HeadroomSimulationResult)> = vec![(1.0, before.clone())];
    let mut selected_idx = 0usize;
    let mut selected_scale = 1.0_f64;
    let mut selected_gains = original_gains;
    let mut flat_excess: Option<f64> = None;

    if !before.is_safe() {
        let excess_full = before.excess_db();
        let max_boost = original_gains.iter().copied().fold(1.0_f64, f64::max);
        let seed_probe = np_clip_nan(
            1.0 - excess_full / max_boost,
            SEED_PROBE_MIN,
            SEED_PROBE_MAX,
        );

        check_cancelled()?;
        let seed_gains = scale_gains(seed_probe);
        let seed_sim = simulate_scale(seed_probe, &seed_gains)?;
        let seed_safe = seed_sim.is_safe();
        let seed_idx = rendered.len();
        rendered.push((seed_probe, seed_sim));

        if seed_safe {
            let mut lo_safe = seed_probe;
            let mut hi_unsafe = 1.0;
            selected_idx = seed_idx;
            selected_scale = seed_probe;
            selected_gains = seed_gains;
            let mut probe = 0.5 * (lo_safe + hi_unsafe);
            for _ in 0..BISECTION_MAX_ITERS {
                if hi_unsafe - lo_safe <= BISECTION_TOLERANCE {
                    break;
                }
                check_cancelled()?;
                let probe_gains = scale_gains(probe);
                let sim = simulate_scale(probe, &probe_gains)?;
                let safe = sim.is_safe();
                let idx = rendered.len();
                rendered.push((probe, sim));
                if safe {
                    lo_safe = probe;
                    selected_idx = idx;
                    selected_scale = probe;
                    selected_gains = probe_gains;
                } else {
                    hi_unsafe = probe;
                }
                probe = 0.5 * (lo_safe + hi_unsafe);
            }
        } else {
            check_cancelled()?;
            let zero_gains = scale_gains(0.0);
            let zero_sim = simulate_scale(0.0, &zero_gains)?;
            let zero_excess = zero_sim.excess_db();
            let zero_safe = zero_excess <= 0.0;
            let zero_idx = rendered.len();
            rendered.push((0.0, zero_sim));
            selected_idx = zero_idx;
            selected_scale = 0.0;
            selected_gains = zero_gains;
            flat_excess = Some(zero_excess);
            if zero_safe {
                let mut lo_safe = 0.0;
                let mut hi_unsafe = seed_probe;
                let mut probe = 0.5 * (lo_safe + hi_unsafe);
                for _ in 0..BISECTION_MAX_ITERS {
                    if hi_unsafe - lo_safe <= BISECTION_TOLERANCE {
                        break;
                    }
                    check_cancelled()?;
                    let probe_gains = scale_gains(probe);
                    let sim = simulate_scale(probe, &probe_gains)?;
                    let safe = sim.is_safe();
                    let idx = rendered.len();
                    rendered.push((probe, sim));
                    if safe {
                        lo_safe = probe;
                        selected_idx = idx;
                        selected_scale = probe;
                        selected_gains = probe_gains;
                    } else {
                        hi_unsafe = probe;
                    }
                    probe = 0.5 * (lo_safe + hi_unsafe);
                }
            }
        }
    }

    let mut reference_excess: Option<f64> = None;
    let mut over_rule_flat_excess_db: Option<f64> = None;
    let mut incumbent_excess_db: Option<f64> = None;
    let mut incumbent_output_true_peak_db: Option<f64> = None;
    let mut accepted_over_rule = false;
    let mut declined = false;

    let selected_excess = rendered[selected_idx].1.excess_db();
    if selected_excess > 0.0 && selected_excess.is_finite() {
        reference_excess = Some(selected_excess);
        if has_typed_base_eq && rendered.iter().all(|(_, sim)| sim.authoritative) {
            check_cancelled()?;
            let incumbent = simulate_incumbent()?;
            let incumbent_excess = incumbent.excess_db();
            if incumbent_excess.is_finite() && incumbent.authoritative {
                reference_excess = Some(incumbent_excess);
                declined = true;
                over_rule_flat_excess_db = Some(selected_excess);
                incumbent_excess_db = Some(incumbent_excess);
                incumbent_output_true_peak_db = incumbent
                    .output_true_peak_db
                    .filter(|peak| peak.is_finite());

                let best = rendered
                    .iter()
                    .enumerate()
                    .filter(|(_, (_, sim))| sim.excess_db() <= incumbent_excess)
                    .max_by(|(_, (sa, _)), (_, (sb, _))| sa.total_cmp(sb))
                    .map(|(idx, (scale, _))| (idx, *scale));

                if let Some((best_idx, mut lo_ok)) = best {
                    selected_idx = best_idx;
                    let mut hi_over = rendered
                        .iter()
                        .filter(|(scale, sim)| *scale > lo_ok && sim.excess_db() > incumbent_excess)
                        .map(|(scale, _)| *scale)
                        .fold(None::<f64>, |acc, s| {
                            Some(match acc {
                                Some(cur) => cur.min(s),
                                None => s,
                            })
                        })
                        .unwrap_or(lo_ok);
                    for _ in 0..BISECTION_MAX_ITERS {
                        if hi_over - lo_ok <= BISECTION_TOLERANCE {
                            break;
                        }
                        let mid = 0.5 * (lo_ok + hi_over);
                        check_cancelled()?;
                        let mid_gains = scale_gains(mid);
                        let mid_sim = simulate_scale(mid, &mid_gains)?;
                        let mid_excess = mid_sim.excess_db();
                        let mid_idx = rendered.len();
                        rendered.push((mid, mid_sim));
                        if mid_excess <= incumbent_excess {
                            lo_ok = mid;
                            selected_idx = mid_idx;
                        } else {
                            hi_over = mid;
                        }
                    }
                    selected_scale = lo_ok;
                    selected_gains = scale_gains(lo_ok);
                    accepted_over_rule = true;
                    declined = false;
                }
            }
        }
    }

    if flat_excess.is_none() && selected_scale < REDUCED_SCALE_THRESHOLD {
        check_cancelled()?;
        let zero_gains = scale_gains(0.0);
        match simulate_scale(0.0, &zero_gains) {
            Ok(zero_sim) => flat_excess = Some(zero_sim.excess_db()),
            Err(HeadroomValidationError::Cancelled) => {
                return Err(HeadroomValidationError::Cancelled)
            }
            Err(HeadroomValidationError::SimulationFailed { .. }) => flat_excess = None,
        }
    }

    let updated_validation_scale = eq.validation_gain_scale * selected_scale;
    let mut updated_eq = eq.clone();
    updated_eq.band_gains = selected_gains;
    updated_eq.validation_gain_scale = updated_validation_scale;
    updated_eq.headroom_gain_scale = selected_scale;

    let mut metadata = refresh_scaled_eq_metadata_native(&updated_eq, fit_context, sample_rate)
        .map_err(|msg| HeadroomValidationError::SimulationFailed {
            kind: "runtime_error".to_string(),
            message: msg,
        })?;

    let selected_sim = rendered[selected_idx].1.clone();
    let meets_thresholds = selected_sim.is_safe();
    let authoritative = selected_sim.authoritative;
    let safe = meets_thresholds && authoritative;

    if !safe && !accepted_over_rule {
        let cur_val = metadata
            .validation_confidence
            .unwrap_or(eq.validation_confidence);
        let cur_ana = metadata
            .analysis_confidence
            .unwrap_or(eq.analysis_confidence);
        metadata.validation_confidence = Some(cur_val.min(0.42));
        metadata.analysis_confidence = Some(cur_ana.min(0.58));
    } else if selected_scale < 1.0 {
        let cur_val = metadata
            .validation_confidence
            .unwrap_or(eq.validation_confidence);
        metadata.validation_confidence = Some(cur_val.min(0.72));
    }

    let status = if safe {
        "safe"
    } else if accepted_over_rule {
        "risk_not_worsened"
    } else if declined {
        "risk_worse"
    } else if authoritative {
        "risk"
    } else {
        "advisory"
    };

    let native_simulation_failure = selected_sim.native_simulation_failure.clone();

    Ok(HeadroomValidationOutcome {
        band_gains: selected_gains,
        validation_gain_scale: updated_validation_scale,
        headroom_gain_scale: selected_scale,
        metadata,
        safe,
        authoritative,
        advisory: !authoritative,
        meets_advisory_thresholds: meets_thresholds,
        status,
        before,
        after: selected_sim,
        before_index: 0,
        after_index: selected_idx,
        reference_excess_db: reference_excess,
        flat_excess_db: flat_excess.filter(|v| v.is_finite()),
        over_rule_flat_excess_db,
        incumbent_excess_db,
        incumbent_output_true_peak_db,
        accepted_over_rule,
        declined,
        native_simulation_failure,
    })
}

fn is_mapping(value: &Bound<'_, PyAny>) -> PyResult<bool> {
    let mapping = value.py().import("collections.abc")?.getattr("Mapping")?;
    value.is_instance(&mapping)
}

fn result_float_py(value: &Bound<'_, PyAny>, default: f64) -> PyResult<f64> {
    let py = value.py();
    match python_float(value) {
        Ok(parsed) if parsed.is_finite() => Ok(parsed),
        Ok(_) => Ok(default),
        Err(error) if is_conversion_refusal(&error, py) => Ok(default),
        Err(error) => Err(error),
    }
}

fn read_1d_f64_opt(value: &Bound<'_, PyAny>) -> PyResult<Vec<f64>> {
    let (shape, values) = py_buffer::flattened_f64(value)?;
    if shape.len() != 1 {
        return Ok(Vec::new());
    }
    Ok(values)
}

fn read_1d_f64_array(value: &Bound<'_, PyAny>) -> PyResult<Option<Vec<f64>>> {
    let (shape, values) = py_buffer::flattened_f64(value)?;
    if shape.len() != 1 {
        return Ok(None);
    }
    Ok(Some(values))
}

fn read_1d_f32_array(value: &Bound<'_, PyAny>) -> PyResult<Vec<f32>> {
    py_buffer::extract_audio_f32(value, "audio_data")
}

fn read_string_vec(value: &Bound<'_, PyAny>) -> PyResult<Vec<String>> {
    if !value.is_truthy()? {
        return Ok(Vec::new());
    }
    let items: Vec<Bound<'_, PyAny>> = value.try_iter()?.collect::<PyResult<_>>()?;
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        out.push(item.str()?.extract::<String>()?);
    }
    Ok(out)
}

fn add_abstention(result: &Bound<'_, PyDict>, reason: &str) -> PyResult<()> {
    let key = "abstention_reasons";
    let mut reasons = match result.get_item(key)? {
        Some(existing) => read_string_vec(&existing)?,
        None => Vec::new(),
    };
    if !reasons.iter().any(|existing| existing == reason) {
        reasons.push(reason.to_string());
    }
    result.set_item("abstention_reasons", reasons)?;
    result.set_item("recommendation_status", "abstain")?;
    result.set_item("apply_recommended", false)?;
    Ok(())
}

fn eq_quality_to_py_dict<'py>(
    py: Python<'py>,
    metrics: &EqQualityMetrics,
) -> PyResult<Bound<'py, PyDict>> {
    let warning_list = PyList::empty(py);
    for w in &metrics.warnings {
        let wd = PyDict::new(py);
        wd.set_item("kind", w.kind)?;
        wd.set_item("frequency_hz", w.frequency_hz)?;
        wd.set_item("severity", w.severity)?;
        wd.set_item("message", w.message)?;
        warning_list.append(wd)?;
    }
    let out = PyDict::new(py);
    out.set_item("max_boost_db", metrics.max_boost_db)?;
    out.set_item("max_cut_db", metrics.max_cut_db)?;
    out.set_item("ripple_db", metrics.ripple_db)?;
    out.set_item(
        "overlapping_adjacent_bands",
        metrics.overlapping_adjacent_bands,
    )?;
    out.set_item("shelf_peak_stacking", metrics.shelf_peak_stacking)?;
    out.set_item("narrow_boost_risk", metrics.narrow_boost_risk)?;
    out.set_item("risk_score", metrics.risk_score())?;
    out.set_item("safe_for_auto_eq", metrics.safe_for_auto_eq())?;
    out.set_item("warnings", warning_list)?;
    Ok(out)
}

fn metrics_to_py_dict<'py>(
    py: Python<'py>,
    metrics: &OfflineChainMetrics,
    return_auto_makeup_activity: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("input_sample_peak_db", metrics.input_sample_peak_db)?;
    d.set_item("input_rms_db", metrics.input_rms_db)?;
    d.set_item("output_sample_peak_db", metrics.output_sample_peak_db)?;
    d.set_item("pre_limiter_true_peak_db", metrics.pre_limiter_true_peak_db)?;
    d.set_item(
        "true_peak_limiter_input_db",
        metrics.true_peak_limiter_input_db,
    )?;
    d.set_item("output_true_peak_db", metrics.output_true_peak_db)?;
    d.set_item("output_rms_db", metrics.output_rms_db)?;
    d.set_item(
        "limiter_effective_ceiling_db",
        metrics.limiter_effective_ceiling_db,
    )?;
    d.set_item("sample_headroom_db", metrics.sample_headroom_db)?;
    d.set_item(
        "pre_limiter_true_peak_headroom_db",
        metrics.pre_limiter_true_peak_headroom_db,
    )?;
    d.set_item("true_peak_headroom_db", metrics.true_peak_headroom_db)?;
    d.set_item(
        "limiter_gain_reduction_db",
        metrics.limiter_gain_reduction_db,
    )?;
    d.set_item(
        "true_peak_limiter_gain_reduction_db",
        metrics.true_peak_limiter_gain_reduction_db,
    )?;
    d.set_item("true_peak_limited_events", metrics.true_peak_limited_events)?;
    d.set_item(
        "compressor_gain_reduction_db",
        metrics.compressor_gain_reduction_db,
    )?;
    d.set_item(
        "deesser_gain_reduction_db",
        metrics.deesser_gain_reduction_db,
    )?;
    d.set_item(
        "compressor_gain_reduction_median_db",
        metrics.compressor_gain_reduction_median_db,
    )?;
    d.set_item(
        "compressor_gain_reduction_p95_db",
        metrics.compressor_gain_reduction_p95_db,
    )?;
    d.set_item(
        "compressor_gain_reduction_active_ratio",
        metrics.compressor_gain_reduction_active_ratio,
    )?;
    d.set_item("active_output_gain_db", metrics.active_output_gain_db)?;
    d.set_item(
        "silence_analysis_block_count",
        metrics.silence_analysis_block_count,
    )?;
    d.set_item("silence_level_delta_db", metrics.silence_level_delta_db)?;
    d.set_item(
        "compressor_pumping_score_db",
        metrics.compressor_pumping_score_db,
    )?;
    d.set_item("non_finite_output", metrics.non_finite_output)?;
    d.set_item("candidate_runtime_ms", metrics.candidate_runtime_ms)?;
    d.set_item(
        "deesser_gain_reduction_median_db",
        metrics.deesser_gain_reduction_median_db,
    )?;
    d.set_item(
        "deesser_gain_reduction_p95_db",
        metrics.deesser_gain_reduction_p95_db,
    )?;
    d.set_item("analysis_block_ms", metrics.analysis_block_ms)?;
    d.set_item("chain_latency_samples", metrics.chain_latency_samples)?;
    d.set_item(
        "suppressor_latency_samples",
        metrics.suppressor_latency_samples,
    )?;
    d.set_item("full_chain", metrics.full_chain)?;
    d.set_item("processing_mode", &metrics.processing_mode)?;
    d.set_item("tail_flush_samples", metrics.tail_flush_samples)?;
    d.set_item(
        "active_analysis_threshold_db",
        metrics.active_analysis_threshold_db,
    )?;
    d.set_item(
        "active_analysis_block_count",
        metrics.active_analysis_block_count,
    )?;
    d.set_item("processed_samples", metrics.processed_samples)?;
    if return_auto_makeup_activity {
        match &metrics.auto_makeup_activity {
            Some(activity) => {
                let rows: Vec<(f64, f64, f64, f64)> = activity
                    .iter()
                    .map(|item| {
                        (
                            item.vad_probability,
                            item.vad_reliability,
                            item.noise_floor_db,
                            item.live_noise_reliability,
                        )
                    })
                    .collect();
                d.set_item("auto_makeup_activity", rows)?;
            }
            None => d.set_item("auto_makeup_activity", py.None())?,
        }
    }
    if let Some(output_audio) = &metrics.output_audio {
        d.set_item(
            "output_audio",
            py_buffer::to_py_f32_array(py, output_audio)?,
        )?;
    }
    d.set_item("simulation_backend", "rust")?;
    d.set_item("safety_authority", "authoritative")?;
    Ok(d)
}

fn check_cancelled_py(py: Python<'_>, cancel_check: Option<&Bound<'_, PyAny>>) -> PyResult<()> {
    if let Some(cb) = cancel_check {
        if cb.call0()?.is_truthy()? {
            let cls = py
                .import("mic_eq.analysis.cancellation")?
                .getattr("AnalysisCancelled")?;
            return Err(PyErr::from_value(cls.call1(("analysis cancelled",))?));
        }
    }
    Ok(())
}

fn parse_py_err_label(py: Python<'_>, err: &PyErr) -> String {
    let type_name = err
        .get_type(py)
        .name()
        .map(|s| s.to_string())
        .unwrap_or_else(|_| "Exception".to_string());
    let msg = err
        .value(py)
        .str()
        .map(|s| s.to_string())
        .unwrap_or_default();
    format!("{type_name}: {msg}")
}

fn typed_eq_payload_py<'py>(
    py: Python<'py>,
    eq_settings: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyDict>> {
    let payload = PyDict::new(py);
    for key in ["schema_version", "enabled", "bands", "layers"] {
        if eq_settings.contains(key)? {
            payload.set_item(key, eq_settings.get_item(key)?)?;
        }
    }
    Ok(payload)
}

fn extract_typed_eq_configs(
    eq_obj: &Bound<'_, PyAny>,
    sample_rate: f64,
) -> PyResult<(
    [EqBandConfig; NUM_EQ_BANDS],
    Option<[EqBandConfig; NUM_EQ_BANDS]>,
)> {
    let tone_list = eq_obj.getattr("bands")?;
    let mut native_tone = Vec::with_capacity(NUM_EQ_BANDS);
    let mut any_tone_dyn = false;
    let mut tone_dyn = Vec::with_capacity(NUM_EQ_BANDS);
    for i in 0..NUM_EQ_BANDS {
        let b = tone_list.get_item(i)?;
        native_tone.push(
            b.call_method0("to_native")?
                .extract::<crate::PyEqBandV2>()?,
        );
        if b.getattr("dynamic_enabled")?.extract::<bool>()? {
            any_tone_dyn = true;
        }
        tone_dyn.push(
            b.call_method0("dynamic_to_native")?
                .extract::<crate::PyEqBandDynamic>()?,
        );
    }
    let mut tone_configs = crate::parse_eq_v2_bands(&native_tone, sample_rate)?;
    if any_tone_dyn {
        crate::apply_eq_dynamic_bands(&mut tone_configs, &tone_dyn, sample_rate)?;
    }

    let corr_attr = eq_obj.getattr("correction_bands")?;
    let correction_bands = if corr_attr.is_truthy()? {
        let mut native_corr = Vec::with_capacity(NUM_EQ_BANDS);
        let mut any_corr_dyn = false;
        let mut corr_dyn = Vec::with_capacity(NUM_EQ_BANDS);
        for i in 0..NUM_EQ_BANDS {
            let b = corr_attr.get_item(i)?;
            native_corr.push(
                b.call_method0("to_native")?
                    .extract::<crate::PyEqBandV2>()?,
            );
            if b.getattr("dynamic_enabled")?.extract::<bool>()? {
                any_corr_dyn = true;
            }
            corr_dyn.push(
                b.call_method0("dynamic_to_native")?
                    .extract::<crate::PyEqBandDynamic>()?,
            );
        }
        let mut corr_configs = crate::parse_eq_v2_bands(&native_corr, sample_rate)?;
        if any_corr_dyn {
            crate::apply_eq_dynamic_bands(&mut corr_configs, &corr_dyn, sample_rate)?;
        }
        Some(std::array::from_fn(|i| corr_configs[i]))
    } else {
        None
    };

    Ok((std::array::from_fn(|i| tone_configs[i]), correction_bands))
}

fn flat_dict_bool(d: &Bound<'_, PyDict>, key: &str, default: bool) -> PyResult<bool> {
    match d.get_item(key)? {
        Some(val) => val.extract::<bool>(),
        None => Ok(default),
    }
}

fn flat_dict_f64(d: &Bound<'_, PyDict>, key: &str, default: f64) -> PyResult<f64> {
    match d.get_item(key)? {
        Some(val) => {
            let v = val.extract::<f64>()?;
            if !v.is_finite() {
                return Err(PyValueError::new_err(format!(
                    "setting {key} must be finite"
                )));
            }
            Ok(v)
        }
        None => Ok(default),
    }
}

fn flat_dict_f64_in(
    d: &Bound<'_, PyDict>,
    key: &str,
    default: f64,
    min: f64,
    max: f64,
) -> PyResult<f64> {
    Ok(flat_dict_f64(d, key, default)?.clamp(min, max))
}

fn flat_dict_string(d: &Bound<'_, PyDict>, key: &str, default: &str) -> PyResult<String> {
    match d.get_item(key)? {
        Some(val) => val.extract::<String>(),
        None => Ok(default.to_string()),
    }
}

fn ten_ms_control_block_size(sample_rate: f64) -> usize {
    (sample_rate * 0.010).round().max(1.0) as usize
}

fn parse_flat_settings_to_params(
    flat: &Bound<'_, PyDict>,
    audio_len: usize,
    sample_rate: f64,
) -> PyResult<OfflineChainParams> {
    crate::validate_sample_rate(sample_rate)?;
    let full_chain = flat_dict_bool(flat, "full_chain", false)?;
    let processing_mode = flat_dict_string(flat, "processing_mode", "normal")?
        .trim()
        .to_ascii_lowercase();
    if !matches!(processing_mode.as_str(), "normal" | "bypass" | "raw") {
        return Err(PyValueError::new_err(format!(
            "unknown processing mode {processing_mode:?}; use normal, bypass, or raw"
        )));
    }
    let has_auto_makeup_activity = flat.get_item("auto_makeup_activity")?.is_some();
    let has_vad_probabilities = flat.get_item("vad_probabilities")?.is_some();
    if has_auto_makeup_activity && full_chain {
        return Err(PyValueError::new_err(
            "auto_makeup_activity is only valid for downstream simulation (full_chain=false)",
        ));
    }
    if has_auto_makeup_activity && has_vad_probabilities {
        return Err(PyValueError::new_err(
            "auto_makeup_activity cannot be combined with vad_probabilities",
        ));
    }
    let expected_blocks = audio_len.div_ceil(ten_ms_control_block_size(sample_rate));
    let vad_probs: Vec<f32> = match flat.get_item("vad_probabilities")? {
        Some(val) => {
            let values = val.extract::<Vec<f32>>()?;
            if values
                .iter()
                .any(|v| !v.is_finite() || !(0.0..=1.0).contains(v))
            {
                return Err(PyValueError::new_err(
                    "vad_probabilities must contain finite probabilities between 0 and 1",
                ));
            }
            values
        }
        None => Vec::new(),
    };
    if (!full_chain || processing_mode == "normal")
        && !vad_probs.is_empty()
        && vad_probs.len() != expected_blocks
    {
        return Err(PyValueError::new_err(format!(
            "expected {expected_blocks} VAD probabilities at the 10 ms cadence, got {}",
            vad_probs.len()
        )));
    }
    let supplied_activity: Option<Vec<AutoMakeupActivityInput>> = match flat
        .get_item("auto_makeup_activity")?
    {
        Some(val) => {
            let rows = val.extract::<Vec<(f64, f64, f64, f64)>>()?;
            if rows.len() != expected_blocks {
                return Err(PyValueError::new_err(format!(
                        "expected {expected_blocks} auto-makeup activity rows at the 10 ms cadence, got {}",
                        rows.len()
                    )));
            }
            let mut evidence = Vec::with_capacity(rows.len());
            for (index, (vp, vr, nf, lnr)) in rows.into_iter().enumerate() {
                if !vp.is_finite()
                    || !(0.0..=1.0).contains(&vp)
                    || !vr.is_finite()
                    || !(0.0..=1.0).contains(&vr)
                    || !nf.is_finite()
                    || !(-120.0..=0.0).contains(&nf)
                    || !lnr.is_finite()
                    || !(0.0..=1.0).contains(&lnr)
                {
                    return Err(PyValueError::new_err(format!(
                        "auto-makeup activity row {index} contains invalid evidence"
                    )));
                }
                evidence.push(AutoMakeupActivityInput {
                    vad_probability: vp,
                    vad_reliability: vr,
                    noise_floor_db: nf,
                    live_noise_reliability: lnr,
                });
            }
            Some(evidence)
        }
        None => None,
    };
    let frontend_activity_evidence = if let Some(activity) = supplied_activity {
        Some(activity)
    } else if !full_chain || processing_mode == "normal" {
        (!vad_probs.is_empty()).then(|| {
            vad_probs
                .iter()
                .map(|p| AutoMakeupActivityInput {
                    vad_probability: f64::from(*p),
                    vad_reliability: 1.0,
                    noise_floor_db: -60.0,
                    live_noise_reliability: 0.0,
                })
                .collect()
        })
    } else {
        None
    };

    let return_output_audio = flat_dict_bool(
        flat,
        "return_output_audio",
        full_chain && processing_mode == "raw",
    )?;
    let return_auto_makeup_activity = flat_dict_bool(flat, "return_auto_makeup_activity", false)?;

    Ok(OfflineChainParams {
        full_chain,
        processing_mode,
        input_pre_filtered: flat_dict_bool(flat, "input_pre_filtered", false)?,
        frontend_latency_samples: 0,
        frontend_activity_evidence,
        eq_enabled: defaults::EQ_ENABLED_DEFAULT,
        bands: std::array::from_fn(|index| {
            let d = EqBandConfig::default_for_index(index);
            (d.frequency_hz, d.gain_db, d.q)
        }),
        correction_bands: None,
        tone_bands: None,
        deesser_enabled: flat_dict_bool(
            flat,
            "deesser_enabled",
            defaults::DEESSER_ENABLED_DEFAULT,
        )?,
        deesser_auto_enabled: flat_dict_bool(
            flat,
            "deesser_auto_enabled",
            defaults::DEESSER_AUTO_ENABLED_DEFAULT,
        )?,
        deesser_auto_amount: flat_dict_f64(
            flat,
            "deesser_auto_amount",
            defaults::DEESSER_AUTO_AMOUNT_DEFAULT,
        )?,
        deesser_low_cut_hz: flat_dict_f64(
            flat,
            "deesser_low_cut_hz",
            defaults::DEESSER_LOW_CUT_DEFAULT_HZ,
        )?,
        deesser_high_cut_hz: flat_dict_f64(
            flat,
            "deesser_high_cut_hz",
            defaults::DEESSER_HIGH_CUT_DEFAULT_HZ,
        )?,
        deesser_threshold_db: flat_dict_f64(
            flat,
            "deesser_threshold_db",
            defaults::DEESSER_THRESHOLD_DEFAULT_DB,
        )?,
        deesser_ratio: flat_dict_f64(flat, "deesser_ratio", defaults::DEESSER_RATIO_DEFAULT)?,
        deesser_attack_ms: flat_dict_f64(
            flat,
            "deesser_attack_ms",
            defaults::DEESSER_ATTACK_DEFAULT_MS,
        )?,
        deesser_release_ms: flat_dict_f64(
            flat,
            "deesser_release_ms",
            defaults::DEESSER_RELEASE_DEFAULT_MS,
        )?,
        deesser_max_reduction_db: flat_dict_f64(
            flat,
            "deesser_max_reduction_db",
            defaults::DEESSER_MAX_REDUCTION_DEFAULT_DB,
        )?,
        compressor_enabled: flat_dict_bool(
            flat,
            "compressor_enabled",
            defaults::COMPRESSOR_ENABLED_DEFAULT,
        )?,
        compressor_threshold_db: flat_dict_f64_in(
            flat,
            "compressor_threshold_db",
            defaults::COMPRESSOR_THRESHOLD_DEFAULT_DB,
            defaults::COMPRESSOR_THRESHOLD_MIN_DB,
            defaults::COMPRESSOR_THRESHOLD_MAX_DB,
        )?,
        compressor_ratio: flat_dict_f64_in(
            flat,
            "compressor_ratio",
            defaults::COMPRESSOR_RATIO_DEFAULT,
            defaults::COMPRESSOR_RATIO_MIN,
            defaults::COMPRESSOR_RATIO_MAX,
        )?,
        compressor_attack_ms: flat_dict_f64_in(
            flat,
            "compressor_attack_ms",
            defaults::COMPRESSOR_ATTACK_DEFAULT_MS,
            defaults::COMPRESSOR_ATTACK_MIN_MS,
            defaults::COMPRESSOR_ATTACK_MAX_MS,
        )?,
        compressor_release_ms: flat_dict_f64_in(
            flat,
            "compressor_release_ms",
            defaults::COMPRESSOR_RELEASE_DEFAULT_MS,
            defaults::COMPRESSOR_RELEASE_MIN_MS,
            defaults::COMPRESSOR_RELEASE_MAX_MS,
        )?,
        compressor_makeup_gain_db: flat_dict_f64_in(
            flat,
            "compressor_makeup_gain_db",
            defaults::COMPRESSOR_MAKEUP_DEFAULT_DB,
            defaults::COMPRESSOR_MAKEUP_MIN_DB,
            defaults::COMPRESSOR_MAKEUP_MAX_DB,
        )?,
        compressor_adaptive_release: flat_dict_bool(
            flat,
            "compressor_adaptive_release",
            defaults::COMPRESSOR_ADAPTIVE_RELEASE_DEFAULT,
        )?,
        compressor_base_release_ms: flat_dict_f64_in(
            flat,
            "compressor_base_release_ms",
            defaults::COMPRESSOR_BASE_RELEASE_DEFAULT_MS,
            defaults::COMPRESSOR_BASE_RELEASE_MIN_MS,
            defaults::COMPRESSOR_BASE_RELEASE_MAX_MS,
        )?,
        compressor_auto_makeup_enabled: flat_dict_bool(
            flat,
            "compressor_auto_makeup_enabled",
            defaults::COMPRESSOR_AUTO_MAKEUP_DEFAULT,
        )?,
        compressor_target_lufs: flat_dict_f64_in(
            flat,
            "compressor_target_lufs",
            defaults::COMPRESSOR_TARGET_LUFS_DEFAULT,
            defaults::COMPRESSOR_TARGET_LUFS_MIN,
            defaults::COMPRESSOR_TARGET_LUFS_MAX,
        )?,
        compressor_noise_reference_reliability: flat_dict_f64_in(
            flat,
            "compressor_noise_reference_reliability",
            defaults::COMPRESSOR_NOISE_REFERENCE_RELIABILITY_DEFAULT,
            0.0,
            1.0,
        )?,
        compressor_sidechain_highpass_enabled: flat_dict_bool(
            flat,
            "compressor_sidechain_highpass_enabled",
            defaults::COMPRESSOR_SIDECHAIN_HIGHPASS_DEFAULT,
        )?,
        warmth_enabled: flat_dict_bool(flat, "warmth_enabled", defaults::WARMTH_ENABLED_DEFAULT)?,
        warmth_drive_db: flat_dict_f64_in(
            flat,
            "warmth_drive_db",
            defaults::WARMTH_DRIVE_DEFAULT_DB,
            defaults::WARMTH_DRIVE_MIN_DB,
            defaults::WARMTH_DRIVE_MAX_DB,
        )?,
        warmth_character: flat_dict_f64_in(
            flat,
            "warmth_character",
            defaults::WARMTH_CHARACTER_DEFAULT,
            defaults::WARMTH_CHARACTER_MIN,
            defaults::WARMTH_CHARACTER_MAX,
        )?,
        warmth_mix: flat_dict_f64_in(
            flat,
            "warmth_mix",
            defaults::WARMTH_MIX_DEFAULT,
            defaults::WARMTH_MIX_MIN,
            defaults::WARMTH_MIX_MAX,
        )?,
        limiter_enabled: flat_dict_bool(
            flat,
            "limiter_enabled",
            defaults::LIMITER_ENABLED_DEFAULT,
        )?,
        limiter_lookahead_ms: flat_dict_f64(flat, "limiter_lookahead_ms", 0.5)?,
        limiter_ceiling_db: flat_dict_f64_in(
            flat,
            "limiter_ceiling_db",
            defaults::LIMITER_CEILING_DEFAULT_DB,
            defaults::LIMITER_CEILING_MIN_DB,
            defaults::LIMITER_CEILING_MAX_DB,
        )?,
        limiter_release_ms: flat_dict_f64_in(
            flat,
            "limiter_release_ms",
            defaults::LIMITER_RELEASE_DEFAULT_MS,
            defaults::LIMITER_RELEASE_MIN_MS,
            defaults::LIMITER_RELEASE_MAX_MS,
        )?,
        limiter_careful_output_enabled: flat_dict_bool(
            flat,
            "limiter_careful_output_enabled",
            defaults::LIMITER_CAREFUL_OUTPUT_DEFAULT,
        )?,
        return_output_audio,
        return_auto_makeup_activity,
    })
}

fn run_frontend_once_py(
    py: Python<'_>,
    audio: &[f32],
    sample_rate: f64,
    flat: &Bound<'_, PyDict>,
) -> PyResult<(Vec<f32>, usize, Vec<AutoMakeupActivityInput>)> {
    let frontend_settings = flat.copy()?;
    frontend_settings.set_item("full_chain", true)?;
    frontend_settings.set_item("processing_mode", "normal")?;
    frontend_settings.set_item("eq_enabled", false)?;
    frontend_settings.set_item("deesser_enabled", false)?;
    frontend_settings.set_item("compressor_enabled", false)?;
    frontend_settings.set_item("warmth_enabled", false)?;
    frontend_settings.set_item("limiter_enabled", false)?;
    frontend_settings.set_item("return_output_audio", true)?;
    frontend_settings.set_item("return_auto_makeup_activity", true)?;
    let dummy_bands: Vec<(f64, f64, f64)> = (0..NUM_EQ_BANDS)
        .map(|i| {
            let d = EqBandConfig::default_for_index(i);
            (d.frequency_hz, d.gain_db, d.q)
        })
        .collect();
    let audio_arr = py_buffer::to_py_f32_array(py, audio)?;
    let result_obj = py_simulate_auto_eq_chain(
        py,
        &audio_arr,
        sample_rate,
        dummy_bands,
        Some(&frontend_settings),
    )?;
    let result_dict = result_obj.bind(py).cast::<PyDict>()?;
    let rendered_audio_obj = result_dict
        .get_item("output_audio")?
        .ok_or_else(|| PyRuntimeError::new_err("frontend simulation omitted output_audio"))?;
    let rendered_audio = py_buffer::vec_f32_1d(&rendered_audio_obj, "output_audio")?;
    let suppressor_latency = result_dict
        .get_item("suppressor_latency_samples")?
        .ok_or_else(|| {
            PyRuntimeError::new_err("frontend simulation omitted suppressor_latency_samples")
        })?
        .extract::<usize>()?;
    let rows = result_dict
        .get_item("auto_makeup_activity")?
        .ok_or_else(|| PyRuntimeError::new_err("frontend simulation omitted auto_makeup_activity"))?
        .extract::<Vec<(f64, f64, f64, f64)>>()?;
    let activity = rows
        .into_iter()
        .map(
            |(vad_probability, vad_reliability, noise_floor_db, live_noise_reliability)| {
                AutoMakeupActivityInput {
                    vad_probability,
                    vad_reliability,
                    noise_floor_db,
                    live_noise_reliability,
                }
            },
        )
        .collect();
    Ok((rendered_audio, suppressor_latency, activity))
}

fn read_fit_context_from_py(
    result: &Bound<'_, PyDict>,
    analysis_freqs: Option<&Bound<'_, PyAny>>,
    measured_db: Option<&Bound<'_, PyAny>>,
    target_db: Option<&Bound<'_, PyAny>>,
    fit_context: Option<&Bound<'_, PyAny>>,
) -> PyResult<Option<HeadroomFitContext>> {
    if let Some(ctx_obj) = fit_context.filter(|v| !v.is_none()) {
        let freqs = match get(ctx_obj, "freqs")? {
            v if !v.is_none() => read_1d_f64_array(&v)?.unwrap_or_default(),
            _ => Vec::new(),
        };
        let measured = match get(ctx_obj, "measured_db")? {
            v if !v.is_none() => read_1d_f64_array(&v)?.unwrap_or_default(),
            _ => Vec::new(),
        };
        let target = match get(ctx_obj, "target_db")? {
            v if !v.is_none() => read_1d_f64_array(&v)?.unwrap_or_default(),
            _ => Vec::new(),
        };
        if freqs.is_empty() || freqs.len() != measured.len() || freqs.len() != target.len() {
            return Ok(None);
        }
        let weights = match get(ctx_obj, "weights")? {
            v if !v.is_none() => read_1d_f64_array(&v)?,
            _ => None,
        };
        return Ok(Some(HeadroomFitContext {
            freqs,
            measured_db: measured,
            target_db: target,
            weights,
        }));
    }

    if let (Some(af), Some(md), Some(td)) = (
        analysis_freqs.filter(|v| !v.is_none()),
        measured_db.filter(|v| !v.is_none()),
        target_db.filter(|v| !v.is_none()),
    ) {
        let freqs = read_1d_f64_opt(af)?;
        let measured = read_1d_f64_opt(md)?;
        let target = read_1d_f64_opt(td)?;
        let tilt_policy = match result.get_item("spectral_tilt_policy")? {
            Some(v) => v.str()?.extract::<String>()?,
            None => "voice_safe".to_string(),
        };
        let smoothing_strength = match result.get_item("smoothing_strength")? {
            Some(v) => v.str()?.extract::<String>()?,
            None => "conservative".to_string(),
        };
        let ctx = build_fit_context_native(
            &freqs,
            &measured,
            &target,
            &tilt_policy,
            &smoothing_strength,
        )
        .map_err(PyValueError::new_err)?;
        return Ok(Some(ctx));
    }

    Ok(None)
}

fn read_eq_input_from_py(result: &Bound<'_, PyDict>) -> PyResult<Option<HeadroomEqInput>> {
    let gains_vec = match result.get_item("band_gains")? {
        Some(v) => read_1d_f64_opt(&v)?,
        None => Vec::new(),
    };
    let freqs_vec = match result.get_item("band_freqs")? {
        Some(v) => read_1d_f64_opt(&v)?,
        None => Vec::new(),
    };
    let qs_vec = match result.get_item("band_qs")? {
        Some(v) => read_1d_f64_opt(&v)?,
        None => Vec::new(),
    };
    if gains_vec.len() != NUM_EQ_BANDS
        || freqs_vec.len() != NUM_EQ_BANDS
        || qs_vec.len() != NUM_EQ_BANDS
    {
        return Ok(None);
    }

    let enabled = match result.get_item("enabled")? {
        Some(v) => v.is_truthy()?,
        None => true,
    };
    let validation_gain_scale = match result.get_item("validation_gain_scale")? {
        Some(v) => result_float_py(&v, 1.0)?,
        None => 1.0,
    };
    let headroom_gain_scale = match result.get_item("headroom_gain_scale")? {
        Some(v) => result_float_py(&v, 1.0)?,
        None => 1.0,
    };
    let capture_confidence = match result.get_item("capture_confidence")? {
        Some(v) => result_float_py(&v, 1.0)?,
        None => 1.0,
    };
    let analysis_confidence = match result.get_item("analysis_confidence")? {
        Some(v) => result_float_py(&v, 1.0)?,
        None => 1.0,
    };
    let validation_confidence = match result.get_item("validation_confidence")? {
        Some(v) => result_float_py(&v, 1.0)?,
        None => 1.0,
    };
    let band_confidences = match result.get_item("band_confidences")? {
        Some(v) => {
            let bc = read_1d_f64_opt(&v)?;
            if bc.len() == NUM_EQ_BANDS {
                Some(std::array::from_fn(|i| bc[i]))
            } else {
                None
            }
        }
        None => None,
    };
    let recommendation_status = match result.get_item("recommendation_status")? {
        Some(v) => v.str()?.extract::<String>()?,
        None => "apply".to_string(),
    };
    let recommendation_reasons = match result.get_item("recommendation_reasons")? {
        Some(v) => read_string_vec(&v)?,
        None => Vec::new(),
    };
    let abstention_reasons = match result.get_item("abstention_reasons")? {
        Some(v) => read_string_vec(&v)?,
        None => Vec::new(),
    };

    Ok(Some(HeadroomEqInput {
        band_freqs: std::array::from_fn(|i| freqs_vec[i]),
        band_gains: std::array::from_fn(|i| gains_vec[i]),
        band_qs: std::array::from_fn(|i| qs_vec[i]),
        enabled,
        validation_gain_scale,
        headroom_gain_scale,
        capture_confidence,
        analysis_confidence,
        validation_confidence,
        band_confidences,
        recommendation_status,
        recommendation_reasons,
        abstention_reasons,
    }))
}

fn write_metadata_to_py_dict(
    py: Python<'_>,
    result: &Bound<'_, PyDict>,
    meta: &ScaledEqMetadata,
) -> PyResult<()> {
    result.set_item("active_band_count", meta.active_band_count)?;
    result.set_item("eq_quality", eq_quality_to_py_dict(py, &meta.eq_quality)?)?;
    result.set_item(
        "max_adjacent_gain_difference_db",
        meta.max_adjacent_gain_difference_db,
    )?;
    result.set_item(
        "max_adjacent_gain_slope_db_per_octave",
        meta.max_adjacent_gain_slope_db_per_octave,
    )?;
    if let Some(v) = meta.validation_before_error_db {
        result.set_item("validation_before_error_db", v)?;
    }
    if let Some(v) = meta.validation_after_error_db {
        result.set_item("validation_after_error_db", v)?;
    }
    if let Some(v) = meta.validation_confidence {
        result.set_item("validation_confidence", v)?;
    }
    if let Some(v) = meta.analysis_confidence {
        result.set_item("analysis_confidence", v)?;
    }
    if let Some(v) = meta.eq_confidence {
        result.set_item("eq_confidence", v)?;
    }
    if let Some(v) = meta.capture_confidence {
        result.set_item("capture_confidence", v)?;
    }
    result.set_item("recommendation_status", &meta.recommendation_status)?;
    result.set_item("apply_recommended", meta.apply_recommended)?;
    result.set_item("recommendation_reasons", &meta.recommendation_reasons)?;
    result.set_item("abstention_reasons", &meta.abstention_reasons)?;
    Ok(())
}

fn simulation_result_from_py_dict(sim: &Bound<'_, PyAny>) -> PyResult<HeadroomSimulationResult> {
    let pre_lim = match read_metric(sim, NATIVE_SAFETY_METRICS[0])? {
        Reading::Value(v) => v,
        Reading::NotNumeric => f64::NAN,
    };
    let lim_gr = match read_metric(sim, NATIVE_SAFETY_METRICS[1])? {
        Reading::Value(v) => v,
        Reading::NotNumeric => f64::NAN,
    };
    let tp_gr = match read_metric(sim, NATIVE_SAFETY_METRICS[2])? {
        Reading::Value(v) => v,
        Reading::NotNumeric => f64::NAN,
    };
    let peak_obj = sim.call_method1("get", ("output_true_peak_db",))?;
    let output_true_peak_db = if is_real_number(&peak_obj)? {
        let v = python_float(&peak_obj)?;
        v.is_finite().then_some(v)
    } else {
        None
    };
    let backend_obj = sim.call_method1("get", ("simulation_backend",))?;
    let simulation_backend = if backend_obj.is_none() {
        None
    } else {
        Some(backend_obj.str()?.extract::<String>()?)
    };
    let authoritative = simulation_backend.as_deref() == Some("rust");
    let fail_obj = sim.call_method1("get", ("native_simulation_failure",))?;
    let native_simulation_failure = if fail_obj.is_none() {
        None
    } else {
        Some(fail_obj.str()?.extract::<String>()?)
    };
    Ok(HeadroomSimulationResult {
        pre_limiter_true_peak_headroom_db: pre_lim,
        limiter_gain_reduction_db: lim_gr,
        true_peak_limiter_gain_reduction_db: tp_gr,
        output_true_peak_db,
        authoritative,
        simulation_backend,
        native_simulation_failure,
        metrics: None,
    })
}

/// Whole decibels of level reduction that let the full correction meet the
/// headroom rule, or `None`.
#[pyfunction]
pub(crate) fn auto_eq_headroom_shortfall_db(
    validation: &Bound<'_, PyAny>,
) -> PyResult<Option<i64>> {
    catch_panic(|| {
        let before = validation.call_method1("get", ("before",))?;
        let excess = if is_mapping(&before)? {
            Some(simulation_excess_db(&before)?)
        } else {
            None
        };
        Ok(headroom_shortfall_db(excess))
    })
}

/// Split the full correction's headroom excess into `(recording_part, boost_part)`.
#[pyfunction]
pub(crate) fn auto_eq_headroom_excess_split_db(
    validation: &Bound<'_, PyAny>,
) -> PyResult<Option<(f64, f64)>> {
    catch_panic(|| {
        let before = validation.call_method1("get", ("before",))?;
        let full = if is_mapping(&before)? {
            Some(simulation_excess_db(&before)?)
        } else {
            None
        };
        let flat_obj = validation.call_method1("get", ("flat_excess_db",))?;
        if !is_real_number(&flat_obj)? {
            return Ok(None);
        }
        let flat = python_float(&flat_obj)?;
        Ok(headroom_excess_split_db(full, Some(flat)))
    })
}

/// Refresh scaled EQ metadata in place on an Auto-EQ result dict.
#[pyfunction]
#[pyo3(signature = (
    result,
    analysis_freqs=None,
    measured_db=None,
    target_db=None,
    fit_context=None,
    *,
    sample_rate=DEFAULT_SAMPLE_RATE,
))]
pub(crate) fn auto_eq_refresh_scaled_eq_metadata(
    py: Python<'_>,
    result: &Bound<'_, PyDict>,
    analysis_freqs: Option<&Bound<'_, PyAny>>,
    measured_db: Option<&Bound<'_, PyAny>>,
    target_db: Option<&Bound<'_, PyAny>>,
    fit_context: Option<&Bound<'_, PyAny>>,
    sample_rate: f64,
) -> PyResult<()> {
    catch_panic(|| {
        let Some(eq_input) = read_eq_input_from_py(result)? else {
            return Ok(());
        };
        let ctx =
            read_fit_context_from_py(result, analysis_freqs, measured_db, target_db, fit_context)?;
        let metadata = refresh_scaled_eq_metadata_native(&eq_input, ctx.as_ref(), sample_rate)
            .map_err(PyValueError::new_err)?;
        write_metadata_to_py_dict(py, result, &metadata)?;
        Ok(())
    })
}

/// Full native headroom validation and bisection for an Auto-EQ result dict.
///
/// When `simulate_override` is `None`, runs directly against
/// `run_simulate_auto_eq_chain` with zero Python dict overhead during bisection
/// (and runs the input frontend once for `full_chain && processing_mode == "normal"`).
#[pyfunction]
#[pyo3(signature = (
    audio_data,
    sample_rate,
    eq_settings,
    chain_settings=None,
    *,
    analysis_freqs=None,
    measured_db=None,
    target_db=None,
    fit_context=None,
    candidate_base_eq_settings=None,
    cancel_check=None,
    cancel_token=None,
    simulate_override=None,
))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn auto_eq_apply_headroom_validation<'py>(
    py: Python<'py>,
    audio_data: &Bound<'py, PyAny>,
    sample_rate: f64,
    eq_settings: &Bound<'py, PyDict>,
    chain_settings: Option<&Bound<'py, PyAny>>,
    analysis_freqs: Option<&Bound<'py, PyAny>>,
    measured_db: Option<&Bound<'py, PyAny>>,
    target_db: Option<&Bound<'py, PyAny>>,
    fit_context: Option<&Bound<'py, PyAny>>,
    candidate_base_eq_settings: Option<&Bound<'py, PyAny>>,
    cancel_check: Option<&Bound<'py, PyAny>>,
    cancel_token: Option<&CancelToken>,
    simulate_override: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    catch_panic(|| {
        let cancel_handle = cancel_token.map(CancelToken::handle);
        let check_cancel_with_token =
            |py: Python<'_>, cb: Option<&Bound<'_, PyAny>>| -> PyResult<()> {
                if cancel_handle
                    .as_ref()
                    .is_some_and(|h| h.load(Ordering::Acquire))
                {
                    let cls = py
                        .import("mic_eq.analysis.cancellation")?
                        .getattr("AnalysisCancelled")?;
                    return Err(PyErr::from_value(cls.call1(("analysis cancelled",))?));
                }
                check_cancelled_py(py, cb)
            };
        let deepcopy = py.import("copy")?.getattr("deepcopy")?;
        let result = deepcopy.call1((eq_settings,))?.cast_into::<PyDict>()?;
        let gains_vec = match result.get_item("band_gains")? {
            Some(v) => read_1d_f64_opt(&v)?,
            None => Vec::new(),
        };
        if gains_vec.len() != NUM_EQ_BANDS {
            return Ok(result);
        }
        let Some(eq_input) = read_eq_input_from_py(&result)? else {
            return Ok(result);
        };

        let config_mod = py.import("mic_eq.config")?;
        let eq_cls = config_mod.getattr("EQSettings")?;
        let typed_base_eq: Option<Bound<'py, PyAny>> = match candidate_base_eq_settings {
            Some(base) if !base.is_none() => {
                let payload = typed_eq_payload_py(py, base)?;
                match eq_cls.call_method1("from_dict", (payload,)) {
                    Ok(obj) => Some(obj),
                    Err(exc)
                        if exc.is_instance_of::<PyTypeError>(py)
                            || exc.is_instance_of::<PyValueError>(py) =>
                    {
                        let msg = exc.value(py).str()?.to_string();
                        let reason = truncate_chars(
                            &format!("incumbent EQ settings are invalid: {msg}"),
                            MAX_REASON_CHARS,
                        );
                        result.set_item("validated_candidate_eq", py.None())?;
                        let validation = PyDict::new(py);
                        validation.set_item("safe", false)?;
                        validation.set_item("authoritative", false)?;
                        validation.set_item("advisory", false)?;
                        validation.set_item("status", "unavailable")?;
                        validation.set_item("reason", reason)?;
                        result.set_item("headroom_validation", validation)?;
                        result.set_item("headroom_safe", false)?;
                        result.set_item("headroom_advisory", false)?;
                        add_abstention(
                            &result,
                            "incumbent EQ is unavailable for full-chain validation",
                        )?;
                        return Ok(result);
                    }
                    Err(exc) => return Err(exc),
                }
            }
            _ => None,
        };

        if typed_base_eq.is_some() {
            let valid_chain = match chain_settings {
                Some(cs) if !cs.is_none() => {
                    let full_chain_obj = get(cs, "full_chain")?;
                    let pre_filtered_obj = get(cs, "input_pre_filtered")?;
                    full_chain_obj.is_instance_of::<PyBool>()
                        && full_chain_obj.is_truthy()?
                        && pre_filtered_obj.is_instance_of::<PyBool>()
                }
                _ => false,
            };
            if !valid_chain {
                result.set_item("validated_candidate_eq", py.None())?;
                let validation = PyDict::new(py);
                validation.set_item("safe", false)?;
                validation.set_item("authoritative", false)?;
                validation.set_item("advisory", false)?;
                validation.set_item("status", "unavailable")?;
                validation.set_item("reason", "complete-chain settings are unavailable")?;
                result.set_item("headroom_validation", validation)?;
                result.set_item("headroom_safe", false)?;
                result.set_item("headroom_advisory", false)?;
                add_abstention(&result, "complete-chain settings are unavailable")?;
                return Ok(result);
            }
        }

        let has_typed_base_eq = typed_base_eq.is_some();
        let build_candidate_fn = if has_typed_base_eq {
            Some(config_mod.getattr("build_eq_candidate_settings")?)
        } else {
            None
        };
        let dynamic_mud_proposal = result.get_item("dynamic_mud_proposal")?;
        let candidate_enabled = match result.get_item("enabled")? {
            Some(v) => v.is_truthy()?,
            None => true,
        };
        let band_freqs_list: Vec<f64> = eq_input.band_freqs.to_vec();
        let band_qs_list: Vec<f64> = eq_input.band_qs.to_vec();

        let fit_ctx =
            read_fit_context_from_py(&result, analysis_freqs, measured_db, target_db, fit_context)?;

        let py_cancel_err: std::cell::RefCell<Option<PyErr>> = std::cell::RefCell::new(None);
        let py_sim_err: std::cell::RefCell<Option<PyErr>> = std::cell::RefCell::new(None);
        let override_dicts: std::cell::RefCell<Vec<Bound<'py, PyDict>>> =
            std::cell::RefCell::new(Vec::new());

        let outcome_res = if let Some(override_cb) = simulate_override.filter(|v| !v.is_none()) {
            let call_override = |eq_dict: &Bound<'py, PyDict>| -> Result<
                (HeadroomSimulationResult, Bound<'py, PyDict>),
                PyErr,
            > {
                let raw = override_cb.call1((eq_dict,))?;
                if !is_mapping(&raw)? {
                    return Err(PyRuntimeError::new_err(format!(
                        "This configuration requires native DSP simulation: native simulator returned {}, expected a mapping",
                        raw.get_type().name()?
                    )));
                }
                let normalized = PyDict::new(py);
                for item in raw.call_method0("items")?.try_iter()? {
                    let pair = item?;
                    let key = pair.get_item(0)?.str()?;
                    let val = pair.get_item(1)?;
                    normalized.set_item(key, val)?;
                }
                let sim_res = simulation_result_from_py_dict(&normalized)?;
                Ok((sim_res, normalized))
            };

            apply_headroom_validation_native(
                &eq_input,
                fit_ctx.as_ref(),
                sample_rate,
                has_typed_base_eq,
                |_scale, gains| {
                    let eq_dict_res: PyResult<Bound<'py, PyDict>> = (|| {
                        if let (Some(base_eq), Some(builder)) =
                            (&typed_base_eq, &build_candidate_fn)
                        {
                            let kwargs = PyDict::new(py);
                            kwargs.set_item("layer", "correction")?;
                            kwargs.set_item("enabled", candidate_enabled)?;
                            if let Some(ref proposal) = dynamic_mud_proposal {
                                kwargs.set_item("dynamic_mud_proposal", proposal)?;
                            }
                            let candidate_eq = builder.call(
                                (base_eq, &band_freqs_list, gains.to_vec(), &band_qs_list),
                                Some(&kwargs),
                            )?;
                            Ok(candidate_eq
                                .call_method0("to_dict")?
                                .cast_into::<PyDict>()?)
                        } else {
                            let sim_settings = deepcopy.call1((&result,))?.cast_into::<PyDict>()?;
                            sim_settings.set_item("band_gains", gains.to_vec())?;
                            Ok(sim_settings)
                        }
                    })();
                    let eq_dict = match eq_dict_res {
                        Ok(d) => d,
                        Err(e) => {
                            let label = parse_py_err_label(py, &e);
                            *py_sim_err.borrow_mut() = Some(e);
                            return Err(HeadroomValidationError::SimulationFailed {
                                kind: "runtime_error".to_string(),
                                message: label,
                            });
                        }
                    };
                    match call_override(&eq_dict) {
                        Ok((res, dict)) => {
                            override_dicts.borrow_mut().push(dict);
                            Ok(res)
                        }
                        Err(e) => {
                            let label = parse_py_err_label(py, &e);
                            *py_sim_err.borrow_mut() = Some(e);
                            Err(HeadroomValidationError::SimulationFailed {
                                kind: "runtime_error".to_string(),
                                message: label,
                            })
                        }
                    }
                },
                || {
                    let base_eq = typed_base_eq.as_ref().ok_or_else(|| {
                        HeadroomValidationError::SimulationFailed {
                            kind: "runtime_error".to_string(),
                            message: "incumbent EQ missing".to_string(),
                        }
                    })?;
                    let eq_dict = match base_eq
                        .call_method0("to_dict")
                        .and_then(|d| d.cast_into::<PyDict>().map_err(PyErr::from))
                    {
                        Ok(d) => d,
                        Err(e) => {
                            let label = parse_py_err_label(py, &e);
                            *py_sim_err.borrow_mut() = Some(e);
                            return Err(HeadroomValidationError::SimulationFailed {
                                kind: "runtime_error".to_string(),
                                message: label,
                            });
                        }
                    };
                    match call_override(&eq_dict) {
                        Ok((res, _dict)) => Ok(res),
                        Err(e) => {
                            let label = parse_py_err_label(py, &e);
                            *py_sim_err.borrow_mut() = Some(e);
                            Err(HeadroomValidationError::SimulationFailed {
                                kind: "runtime_error".to_string(),
                                message: label,
                            })
                        }
                    }
                },
                || match check_cancel_with_token(py, cancel_check) {
                    Ok(()) => Ok(()),
                    Err(e) => {
                        *py_cancel_err.borrow_mut() = Some(e);
                        Err(HeadroomValidationError::Cancelled)
                    }
                },
            )
        } else {
            // Pure-Rust production path: flatten chain settings once, run frontend
            // once (if full_chain && processing_mode == "normal"), then run every
            // bisection probe directly against `run_simulate_auto_eq_chain` with
            // zero Python dict overhead and zero `frontend_activity_evidence` clones.
            let audio_vec = read_1d_f32_array(audio_data)?;
            let flat = flatten_chain_settings(py, chain_settings)?;
            let mut base_params =
                parse_flat_settings_to_params(&flat, audio_vec.len(), sample_rate)?;

            let mut incumbent_tone_configs: Option<[EqBandConfig; NUM_EQ_BANDS]> = None;
            let mut incumbent_corr_configs: Option<[EqBandConfig; NUM_EQ_BANDS]> = None;
            let mut merged_tone_configs: Option<[EqBandConfig; NUM_EQ_BANDS]> = None;
            let mut incumbent_bands_arr: Option<[(f64, f64, f64); NUM_EQ_BANDS]> = None;
            let mut incumbent_enabled = candidate_enabled;

            if let (Some(base_eq), Some(builder)) = (&typed_base_eq, &build_candidate_fn) {
                let (inc_tone, inc_corr) = extract_typed_eq_configs(base_eq, sample_rate)?;
                incumbent_enabled = base_eq.getattr("enabled")?.extract::<bool>()?;
                incumbent_bands_arr = Some(std::array::from_fn(|i| {
                    (inc_tone[i].frequency_hz, inc_tone[i].gain_db, inc_tone[i].q)
                }));
                incumbent_tone_configs = Some(inc_tone);
                incumbent_corr_configs = inc_corr;

                let kwargs = PyDict::new(py);
                kwargs.set_item("layer", "correction")?;
                kwargs.set_item("enabled", candidate_enabled)?;
                if let Some(ref proposal) = dynamic_mud_proposal {
                    kwargs.set_item("dynamic_mud_proposal", proposal)?;
                }
                let zero_gains = vec![0.0_f64; NUM_EQ_BANDS];
                let proto_candidate = builder.call(
                    (base_eq, &band_freqs_list, zero_gains, &band_qs_list),
                    Some(&kwargs),
                )?;
                let (m_tone, _) = extract_typed_eq_configs(&proto_candidate, sample_rate)?;
                merged_tone_configs = Some(m_tone);
            }

            // Prepare frontend audio once for full_chain + normal mode.
            let mut sim_audio = audio_vec;
            let mut frontend_err: Option<PyErr> = None;
            if base_params.full_chain && base_params.processing_mode == "normal" {
                check_cancel_with_token(py, cancel_check)?;
                match run_frontend_once_py(py, &sim_audio, sample_rate, &flat) {
                    Ok((rendered, latency, activity)) => {
                        sim_audio = rendered;
                        base_params.frontend_latency_samples = latency;
                        base_params.frontend_activity_evidence = Some(activity);
                    }
                    Err(e) => frontend_err = Some(e),
                }
            }

            if let Some(err) = frontend_err {
                let label = parse_py_err_label(py, &err);
                *py_sim_err.borrow_mut() = Some(err);
                Err(HeadroomValidationError::SimulationFailed {
                    kind: "runtime_error".to_string(),
                    message: label,
                })
            } else if cancel_check.is_none_or(|c| c.is_none()) {
                // Fully detached bisection loop: zero GIL re-acquisitions and
                // zero clones of `frontend_activity_evidence` across probes.
                let audio_slice = sim_audio.as_slice();
                let handle_ref = cancel_handle.as_ref();
                let res = py.detach(|| {
                    let params_cell = RefCell::new(base_params);
                    apply_headroom_validation_native(
                        &eq_input,
                        fit_ctx.as_ref(),
                        sample_rate,
                        has_typed_base_eq,
                        |_scale, gains| {
                            let mut params = params_cell.borrow_mut();
                            params.eq_enabled = if has_typed_base_eq {
                                candidate_enabled
                            } else {
                                eq_input.enabled
                            };
                            if let Some(m_tone) = merged_tone_configs {
                                let corr = build_correction_eq_bands(
                                    &eq_input.band_freqs,
                                    gains,
                                    &eq_input.band_qs,
                                );
                                for (i, cfg) in corr.iter().enumerate() {
                                    if let Err(msg) = cfg.validate(i, sample_rate) {
                                        return Err(HeadroomValidationError::SimulationFailed {
                                            kind: "value_error".to_string(),
                                            message: msg,
                                        });
                                    }
                                }
                                params.bands = std::array::from_fn(|i| {
                                    (m_tone[i].frequency_hz, m_tone[i].gain_db, m_tone[i].q)
                                });
                                params.tone_bands = Some(m_tone);
                                params.correction_bands = Some(corr);
                            } else {
                                params.bands = std::array::from_fn(|i| {
                                    (eq_input.band_freqs[i], gains[i], eq_input.band_qs[i])
                                });
                                params.tone_bands = None;
                                params.correction_bands = None;
                            }
                            simulate_auto_eq_chain_native(audio_slice, sample_rate, &params)
                                .map_err(|msg| HeadroomValidationError::SimulationFailed {
                                    kind: "value_error".to_string(),
                                    message: msg,
                                })
                        },
                        || {
                            let mut params = params_cell.borrow_mut();
                            params.eq_enabled = incumbent_enabled;
                            if let Some(inc_bands) = incumbent_bands_arr {
                                params.bands = inc_bands;
                            }
                            params.tone_bands = incumbent_tone_configs;
                            params.correction_bands = incumbent_corr_configs;
                            simulate_auto_eq_chain_native(audio_slice, sample_rate, &params)
                                .map_err(|msg| HeadroomValidationError::SimulationFailed {
                                    kind: "value_error".to_string(),
                                    message: msg,
                                })
                        },
                        || {
                            if handle_ref.is_some_and(|h| h.load(Ordering::Acquire)) {
                                Err(HeadroomValidationError::Cancelled)
                            } else {
                                Ok(())
                            }
                        },
                    )
                });
                if let Err(HeadroomValidationError::SimulationFailed {
                    ref kind,
                    ref message,
                }) = res
                {
                    if kind == "value_error" {
                        let py_err = PyValueError::new_err(message.clone());
                        let label = parse_py_err_label(py, &py_err);
                        *py_sim_err.borrow_mut() = Some(py_err);
                        Err(HeadroomValidationError::SimulationFailed {
                            kind: "runtime_error".to_string(),
                            message: label,
                        })
                    } else {
                        res
                    }
                } else {
                    res
                }
            } else {
                let params_cell = RefCell::new(base_params);
                apply_headroom_validation_native(
                    &eq_input,
                    fit_ctx.as_ref(),
                    sample_rate,
                    has_typed_base_eq,
                    |_scale, gains| {
                        let mut params = params_cell.borrow_mut();
                        params.eq_enabled = if has_typed_base_eq {
                            candidate_enabled
                        } else {
                            eq_input.enabled
                        };
                        if let Some(m_tone) = merged_tone_configs {
                            let corr = build_correction_eq_bands(
                                &eq_input.band_freqs,
                                gains,
                                &eq_input.band_qs,
                            );
                            for (i, cfg) in corr.iter().enumerate() {
                                if let Err(msg) = cfg.validate(i, sample_rate) {
                                    let py_err = PyValueError::new_err(msg);
                                    let label = parse_py_err_label(py, &py_err);
                                    *py_sim_err.borrow_mut() = Some(py_err);
                                    return Err(HeadroomValidationError::SimulationFailed {
                                        kind: "runtime_error".to_string(),
                                        message: label,
                                    });
                                }
                            }
                            params.bands = std::array::from_fn(|i| {
                                (m_tone[i].frequency_hz, m_tone[i].gain_db, m_tone[i].q)
                            });
                            params.tone_bands = Some(m_tone);
                            params.correction_bands = Some(corr);
                        } else {
                            params.bands = std::array::from_fn(|i| {
                                (eq_input.band_freqs[i], gains[i], eq_input.band_qs[i])
                            });
                            params.tone_bands = None;
                            params.correction_bands = None;
                        }
                        let audio_slice = &sim_audio;
                        let params_ref: &OfflineChainParams = &params;
                        let sim_res = py.detach(|| {
                            simulate_auto_eq_chain_native(audio_slice, sample_rate, params_ref)
                        });
                        match sim_res {
                            Ok(r) => Ok(r),
                            Err(msg) => {
                                let py_err = PyValueError::new_err(msg.clone());
                                let label = parse_py_err_label(py, &py_err);
                                *py_sim_err.borrow_mut() = Some(py_err);
                                Err(HeadroomValidationError::SimulationFailed {
                                    kind: "runtime_error".to_string(),
                                    message: label,
                                })
                            }
                        }
                    },
                    || {
                        let mut params = params_cell.borrow_mut();
                        params.eq_enabled = incumbent_enabled;
                        if let Some(inc_bands) = incumbent_bands_arr {
                            params.bands = inc_bands;
                        }
                        params.tone_bands = incumbent_tone_configs;
                        params.correction_bands = incumbent_corr_configs;
                        let audio_slice = &sim_audio;
                        let params_ref: &OfflineChainParams = &params;
                        let sim_res = py.detach(|| {
                            simulate_auto_eq_chain_native(audio_slice, sample_rate, params_ref)
                        });
                        match sim_res {
                            Ok(r) => Ok(r),
                            Err(msg) => {
                                let py_err = PyValueError::new_err(msg.clone());
                                let label = parse_py_err_label(py, &py_err);
                                *py_sim_err.borrow_mut() = Some(py_err);
                                Err(HeadroomValidationError::SimulationFailed {
                                    kind: "runtime_error".to_string(),
                                    message: label,
                                })
                            }
                        }
                    },
                    || match check_cancel_with_token(py, cancel_check) {
                        Ok(()) => Ok(()),
                        Err(e) => {
                            *py_cancel_err.borrow_mut() = Some(e);
                            Err(HeadroomValidationError::Cancelled)
                        }
                    },
                )
            }
        };

        let outcome = match outcome_res {
            Ok(o) => o,
            Err(HeadroomValidationError::Cancelled) => {
                if let Some(err) = py_cancel_err.into_inner() {
                    return Err(err);
                }
                let cls = py
                    .import("mic_eq.analysis.cancellation")?
                    .getattr("AnalysisCancelled")?;
                return Err(PyErr::from_value(cls.call1(("analysis cancelled",))?));
            }
            Err(HeadroomValidationError::SimulationFailed { message, .. }) => {
                if !has_typed_base_eq {
                    if let Some(err) = py_sim_err.into_inner() {
                        if err.is_instance_of::<PyRuntimeError>(py)
                            && err
                                .value(py)
                                .str()
                                .map(|s| s.to_string().contains("requires native DSP simulation"))
                                .unwrap_or(false)
                        {
                            return Err(err);
                        }
                    }
                    return Err(PyRuntimeError::new_err(format!(
                        "This configuration requires native DSP simulation: native simulator failed: {message}"
                    )));
                }
                let reason = truncate_chars(
                    &format!("native full-chain headroom validation failed: {message}"),
                    MAX_REASON_CHARS,
                );
                result.set_item("validated_candidate_eq", py.None())?;
                let validation = PyDict::new(py);
                validation.set_item("safe", false)?;
                validation.set_item("authoritative", false)?;
                validation.set_item("advisory", false)?;
                validation.set_item("status", "unavailable")?;
                validation.set_item("reason", &reason)?;
                result.set_item("headroom_validation", validation)?;
                result.set_item("headroom_safe", false)?;
                result.set_item("headroom_advisory", false)?;
                add_abstention(&result, &reason)?;
                return Ok(result);
            }
        };

        result.set_item("band_gains", outcome.band_gains.to_vec())?;
        result.set_item("validation_gain_scale", outcome.validation_gain_scale)?;
        result.set_item("headroom_gain_scale", outcome.headroom_gain_scale)?;
        write_metadata_to_py_dict(py, &result, &outcome.metadata)?;

        let saved_override_dicts = override_dicts.into_inner();
        let return_activity = match chain_settings {
            Some(cs) if !cs.is_none() => get(cs, "return_auto_makeup_activity")?.is_truthy()?,
            _ => false,
        };
        let before_dict = if !saved_override_dicts.is_empty() {
            saved_override_dicts[outcome.before_index].clone()
        } else if let Some(ref m) = outcome.before.metrics {
            metrics_to_py_dict(py, m, return_activity)?
        } else {
            PyDict::new(py)
        };
        let after_dict = if !saved_override_dicts.is_empty() {
            saved_override_dicts[outcome.after_index].clone()
        } else if let Some(ref m) = outcome.after.metrics {
            metrics_to_py_dict(py, m, return_activity)?
        } else {
            PyDict::new(py)
        };

        let validation = PyDict::new(py);
        validation.set_item("safe", outcome.safe)?;
        validation.set_item("authoritative", outcome.authoritative)?;
        validation.set_item("advisory", outcome.advisory)?;
        validation.set_item(
            "meets_advisory_thresholds",
            outcome.meets_advisory_thresholds,
        )?;
        validation.set_item("gain_scale", outcome.headroom_gain_scale)?;
        validation.set_item("before", before_dict)?;
        validation.set_item("after", after_dict)?;
        validation.set_item("status", outcome.status)?;

        if let Some(ref_ex) = outcome.reference_excess_db {
            validation.set_item("reference_excess_db", ref_ex)?;
            if let Some(fe) = outcome.over_rule_flat_excess_db {
                validation.set_item("flat_excess_db", fe)?;
            }
            if let Some(ie) = outcome.incumbent_excess_db {
                validation.set_item("incumbent_excess_db", ie)?;
            }
            if let Some(ip) = outcome.incumbent_output_true_peak_db {
                validation.set_item("incumbent_output_true_peak_db", ip)?;
            }
        }
        if let Some(fe) = outcome.flat_excess_db {
            validation.set_item("flat_excess_db", fe)?;
        }
        if let Some(ref failure) = outcome.native_simulation_failure {
            validation.set_item("native_simulation_failure", failure)?;
        }

        result.set_item("headroom_validation", validation)?;
        result.set_item("headroom_safe", outcome.safe)?;
        result.set_item("headroom_advisory", outcome.advisory)?;
        result.set_item("headroom_gain_scale", outcome.headroom_gain_scale)?;

        if let (Some(base_eq), Some(builder)) = (&typed_base_eq, &build_candidate_fn) {
            if outcome.safe || outcome.accepted_over_rule {
                let kwargs = PyDict::new(py);
                kwargs.set_item("layer", "correction")?;
                kwargs.set_item("enabled", candidate_enabled)?;
                if let Some(ref proposal) = dynamic_mud_proposal {
                    kwargs.set_item("dynamic_mud_proposal", proposal)?;
                }
                let candidate_eq = builder.call(
                    (
                        base_eq,
                        &band_freqs_list,
                        outcome.band_gains.to_vec(),
                        &band_qs_list,
                    ),
                    Some(&kwargs),
                )?;
                result.set_item(
                    "validated_candidate_eq",
                    candidate_eq.call_method0("to_dict")?,
                )?;
            } else {
                result.set_item("validated_candidate_eq", py.None())?;
                add_abstention(
                    &result,
                    "no safe candidate remained after full-chain headroom validation",
                )?;
            }
        }

        Ok(result)
    })
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod warmth_tests {
    use super::*;

    #[test]
    fn flatten_chain_settings_defaults_warmth_when_omitted_or_none() {
        Python::initialize();
        Python::attach(|py| {
            let omitted = flatten_chain_settings(py, None).expect("flatten None");
            assert!(!omitted
                .get_item("warmth_enabled")
                .unwrap()
                .unwrap()
                .extract::<bool>()
                .unwrap());
            assert_eq!(
                omitted
                    .get_item("warmth_drive_db")
                    .unwrap()
                    .unwrap()
                    .extract::<f64>()
                    .unwrap(),
                defaults::WARMTH_DRIVE_DEFAULT_DB
            );
            assert_eq!(
                omitted
                    .get_item("warmth_character")
                    .unwrap()
                    .unwrap()
                    .extract::<f64>()
                    .unwrap(),
                defaults::WARMTH_CHARACTER_DEFAULT
            );
            assert_eq!(
                omitted
                    .get_item("warmth_mix")
                    .unwrap()
                    .unwrap()
                    .extract::<f64>()
                    .unwrap(),
                defaults::WARMTH_MIX_DEFAULT
            );

            let with_none = PyDict::new(py);
            with_none.set_item("warmth", py.None()).unwrap();
            let flat_none =
                flatten_chain_settings(py, Some(with_none.as_any())).expect("flatten warmth=None");
            assert!(!flat_none
                .get_item("warmth_enabled")
                .unwrap()
                .unwrap()
                .extract::<bool>()
                .unwrap());
            assert_eq!(
                flat_none
                    .get_item("warmth_drive_db")
                    .unwrap()
                    .unwrap()
                    .extract::<f64>()
                    .unwrap(),
                defaults::WARMTH_DRIVE_DEFAULT_DB
            );
        });
    }

    #[test]
    fn flatten_chain_settings_forwards_warmth_and_rejects_invalid_values() {
        Python::initialize();
        Python::attach(|py| {
            let chain = PyDict::new(py);
            let warmth = PyDict::new(py);
            warmth.set_item("enabled", true).unwrap();
            warmth.set_item("drive_db", 12.0).unwrap();
            warmth.set_item("character", 0.6).unwrap();
            warmth.set_item("mix", 0.85).unwrap();
            chain.set_item("warmth", warmth).unwrap();

            let flat = flatten_chain_settings(py, Some(chain.as_any())).expect("flatten warmth");
            assert!(flat
                .get_item("warmth_enabled")
                .unwrap()
                .unwrap()
                .extract::<bool>()
                .unwrap());
            assert_eq!(
                flat.get_item("warmth_drive_db")
                    .unwrap()
                    .unwrap()
                    .extract::<f64>()
                    .unwrap(),
                12.0
            );
            assert_eq!(
                flat.get_item("warmth_character")
                    .unwrap()
                    .unwrap()
                    .extract::<f64>()
                    .unwrap(),
                0.6
            );
            assert_eq!(
                flat.get_item("warmth_mix")
                    .unwrap()
                    .unwrap()
                    .extract::<f64>()
                    .unwrap(),
                0.85
            );

            // Flat override takes precedence over nested warmth section.
            chain.set_item("warmth_drive_db", 3.5).unwrap();
            let overridden =
                flatten_chain_settings(py, Some(chain.as_any())).expect("flatten override");
            assert_eq!(
                overridden
                    .get_item("warmth_drive_db")
                    .unwrap()
                    .unwrap()
                    .extract::<f64>()
                    .unwrap(),
                3.5
            );

            // Reject non-bool `enabled`.
            let bad_enabled_chain = PyDict::new(py);
            let bad_enabled = PyDict::new(py);
            bad_enabled.set_item("enabled", "yes").unwrap();
            bad_enabled_chain.set_item("warmth", bad_enabled).unwrap();
            assert!(flatten_chain_settings(py, Some(bad_enabled_chain.as_any())).is_err());

            // Reject non-finite / wrong-type numeric fields.
            for (field, value) in [
                ("drive_db", f64::NAN.into_pyobject(py).unwrap().into_any()),
                (
                    "character",
                    f64::INFINITY.into_pyobject(py).unwrap().into_any(),
                ),
                ("mix", true.into_pyobject(py).unwrap().to_owned().into_any()),
                ("drive_db", "hot".into_pyobject(py).unwrap().into_any()),
            ] {
                let bad_chain = PyDict::new(py);
                let bad_section = PyDict::new(py);
                bad_section.set_item(field, value).unwrap();
                bad_chain.set_item("warmth", bad_section).unwrap();
                assert!(
                    flatten_chain_settings(py, Some(bad_chain.as_any())).is_err(),
                    "expected error for invalid warmth.{field}"
                );
            }
        });
    }
}

#[cfg(test)]
mod validation_tests {
    use super::*;

    fn sample_eq(gains: [f64; NUM_EQ_BANDS]) -> HeadroomEqInput {
        HeadroomEqInput {
            band_freqs: [
                80.0, 160.0, 320.0, 640.0, 1280.0, 2500.0, 5000.0, 8000.0, 12000.0, 16000.0,
            ],
            band_gains: gains,
            band_qs: [1.41; NUM_EQ_BANDS],
            enabled: true,
            validation_gain_scale: 0.8,
            headroom_gain_scale: 1.0,
            capture_confidence: 1.0,
            analysis_confidence: 1.0,
            validation_confidence: 1.0,
            band_confidences: None,
            recommendation_status: "apply".to_string(),
            recommendation_reasons: Vec::new(),
            abstention_reasons: Vec::new(),
        }
    }

    fn sim_with_excess(excess_db: f64, output_peak: Option<f64>) -> HeadroomSimulationResult {
        HeadroomSimulationResult {
            pre_limiter_true_peak_headroom_db: HEADROOM_TARGET_DB - excess_db,
            limiter_gain_reduction_db: 0.0,
            true_peak_limiter_gain_reduction_db: 0.0,
            output_true_peak_db: output_peak,
            authoritative: true,
            simulation_backend: Some("rust".to_string()),
            native_simulation_failure: None,
            metrics: None,
        }
    }

    #[test]
    fn shortfall_and_split_match_python_contract() {
        assert_eq!(headroom_shortfall_db(None), None);
        assert_eq!(headroom_shortfall_db(Some(0.0)), None);
        assert_eq!(headroom_shortfall_db(Some(-0.5)), None);
        assert_eq!(headroom_shortfall_db(Some(f64::INFINITY)), None);
        assert_eq!(headroom_shortfall_db(Some(2.1)), Some(3));

        assert_eq!(headroom_excess_split_db(Some(0.0), Some(-3.0)), None);
        assert_eq!(
            headroom_excess_split_db(Some(0.5), Some(-3.0)),
            Some((0.0, 0.5))
        );
        assert_eq!(
            headroom_excess_split_db(Some(3.0), Some(1.0)),
            Some((1.0, 2.0))
        );
        assert_eq!(headroom_excess_split_db(Some(3.0), Some(3.0)), None);
        assert_eq!(headroom_excess_split_db(Some(3.0), Some(f64::NAN)), None);
    }

    #[test]
    fn safe_candidate_leaves_gains_and_scale_untouched() {
        let eq = sample_eq([1.0; NUM_EQ_BANDS]);
        let mut calls = 0usize;
        let outcome = apply_headroom_validation_native(
            &eq,
            None,
            DEFAULT_SAMPLE_RATE,
            true,
            |scale, _gains| {
                calls += 1;
                assert_eq!(scale, 1.0);
                Ok(sim_with_excess(0.0, Some(-1.0)))
            },
            || panic!("incumbent should not run"),
            || Ok(()),
        )
        .expect("safe validation");

        assert_eq!(calls, 1);
        assert!(outcome.safe);
        assert!(outcome.authoritative);
        assert!(!outcome.advisory);
        assert_eq!(outcome.status, "safe");
        assert_eq!(outcome.headroom_gain_scale, 1.0);
        assert!((outcome.validation_gain_scale - 0.8).abs() < 1e-12);
        assert!(outcome.metadata.validation_confidence.is_none());
    }

    #[test]
    fn unsafe_candidate_with_safe_seed_bisects_monotonically() {
        let eq = sample_eq([1.0; NUM_EQ_BANDS]);
        let ceiling = 0.70;
        let mut scales = Vec::new();
        let outcome = apply_headroom_validation_native(
            &eq,
            None,
            DEFAULT_SAMPLE_RATE,
            true,
            |scale, _gains| {
                scales.push(scale);
                let excess = if scale > ceiling {
                    2.0 * (scale - ceiling)
                } else {
                    -0.5 * (ceiling - scale)
                };
                Ok(sim_with_excess(excess, None))
            },
            || panic!("incumbent should not run"),
            || Ok(()),
        )
        .expect("bisection");

        assert!(outcome.safe);
        assert_eq!(outcome.status, "safe");
        assert!(outcome.headroom_gain_scale <= ceiling);
        assert!((outcome.headroom_gain_scale - ceiling).abs() <= 0.03);
        assert!((outcome.validation_gain_scale - 0.8 * outcome.headroom_gain_scale).abs() < 1e-12);
        assert_eq!(outcome.metadata.validation_confidence, Some(0.72));
        assert!(scales.len() <= 7);
    }

    #[test]
    fn unsafe_seed_safe_zero_bisects_from_zero_and_records_flat_excess() {
        let eq = sample_eq([4.0; NUM_EQ_BANDS]);
        let ceiling = 0.30;
        let mut saw_zero = false;
        let outcome = apply_headroom_validation_native(
            &eq,
            None,
            DEFAULT_SAMPLE_RATE,
            false,
            |scale, _gains| {
                if scale == 0.0 {
                    saw_zero = true;
                }
                let excess = if scale > ceiling {
                    2.0 * (scale - ceiling)
                } else {
                    -0.5 * (ceiling - scale)
                };
                Ok(sim_with_excess(excess, None))
            },
            || panic!("incumbent should not run"),
            || Ok(()),
        )
        .expect("bisection from zero");

        assert!(saw_zero);
        assert!(outcome.safe);
        assert!(outcome.headroom_gain_scale <= ceiling);
        assert!((outcome.headroom_gain_scale - ceiling).abs() <= 0.03);
        assert!(outcome.flat_excess_db.is_some());
        assert!(outcome.flat_excess_db.unwrap() <= 0.0);
        assert_eq!(outcome.metadata.recommendation_status, "reduced");
        assert!(outcome
            .metadata
            .recommendation_reasons
            .contains(&"headroom validation reduced the fitted correction".to_string()));
    }

    #[test]
    fn over_rule_incumbent_bisects_upward_when_non_worsening() {
        let eq = sample_eq([4.0; NUM_EQ_BANDS]);
        let outcome = apply_headroom_validation_native(
            &eq,
            None,
            DEFAULT_SAMPLE_RATE,
            true,
            |scale, _gains| {
                let excess = if scale > 0.62 {
                    1.0 + 2.0 * (scale - 0.62)
                } else {
                    0.5
                };
                Ok(sim_with_excess(excess, None))
            },
            || Ok(sim_with_excess(1.0, Some(-0.2))),
            || Ok(()),
        )
        .expect("over-rule non-worsening");

        assert!(!outcome.safe);
        assert!(outcome.accepted_over_rule);
        assert!(!outcome.declined);
        assert_eq!(outcome.status, "risk_not_worsened");
        assert_eq!(outcome.incumbent_excess_db, Some(1.0));
        assert_eq!(outcome.incumbent_output_true_peak_db, Some(-0.2));
        assert!(outcome.headroom_gain_scale <= 0.62);
        assert!((outcome.headroom_gain_scale - 0.62).abs() <= 0.03);
    }

    #[test]
    fn over_rule_incumbent_declines_when_every_scale_is_worse() {
        let eq = sample_eq([1.0; NUM_EQ_BANDS]);
        let outcome = apply_headroom_validation_native(
            &eq,
            None,
            DEFAULT_SAMPLE_RATE,
            true,
            |_scale, _gains| Ok(sim_with_excess(2.0, None)),
            || Ok(sim_with_excess(1.0, Some(f64::NAN))),
            || Ok(()),
        )
        .expect("risk worse");

        assert!(!outcome.safe);
        assert!(!outcome.accepted_over_rule);
        assert!(outcome.declined);
        assert_eq!(outcome.status, "risk_worse");
        assert_eq!(outcome.incumbent_excess_db, Some(1.0));
        assert!(outcome.incumbent_output_true_peak_db.is_none());
        assert_eq!(outcome.metadata.validation_confidence, Some(0.42));
        assert_eq!(outcome.metadata.analysis_confidence, Some(0.58));
    }

    #[test]
    fn failed_flat_advice_render_only_costs_the_split() {
        let eq = sample_eq([4.0; NUM_EQ_BANDS]);
        let outcome = apply_headroom_validation_native(
            &eq,
            None,
            DEFAULT_SAMPLE_RATE,
            true,
            |scale, _gains| {
                if scale == 0.0 {
                    return Err(HeadroomValidationError::SimulationFailed {
                        kind: "runtime_error".to_string(),
                        message: "boom".to_string(),
                    });
                }
                if scale == 1.0 {
                    return Ok(sim_with_excess(2.0, None));
                }
                let excess = if scale > 0.55 {
                    2.0 * (scale - 0.55)
                } else {
                    -0.5 * (0.55 - scale)
                };
                Ok(sim_with_excess(excess, None))
            },
            || panic!("incumbent should not run"),
            || Ok(()),
        )
        .expect("safe despite flat render failure");

        assert!(outcome.safe);
        assert_eq!(outcome.status, "safe");
        assert!(outcome.flat_excess_db.is_none());
        assert!(outcome.headroom_gain_scale <= 0.55);
        assert!((outcome.headroom_gain_scale - 0.55).abs() <= 0.03);
    }

    #[test]
    fn cancellation_propagates_before_simulation() {
        let eq = sample_eq([1.0; NUM_EQ_BANDS]);
        let mut sim_calls = 0usize;
        let err = apply_headroom_validation_native(
            &eq,
            None,
            DEFAULT_SAMPLE_RATE,
            true,
            |_scale, _gains| {
                sim_calls += 1;
                Ok(sim_with_excess(0.0, None))
            },
            || panic!("incumbent should not run"),
            || Err(HeadroomValidationError::Cancelled),
        )
        .expect_err("must cancel");

        assert_eq!(err, HeadroomValidationError::Cancelled);
        assert_eq!(sim_calls, 0);
    }

    #[test]
    fn cancellation_propagates_on_flat_advice_probe() {
        let eq = sample_eq([4.0; NUM_EQ_BANDS]);
        let mut checks = 0usize;
        let err = apply_headroom_validation_native(
            &eq,
            None,
            DEFAULT_SAMPLE_RATE,
            true,
            |scale, _gains| {
                if scale == 1.0 {
                    Ok(sim_with_excess(2.0, None))
                } else {
                    let excess = if scale > 0.55 {
                        2.0 * (scale - 0.55)
                    } else {
                        -0.5 * (0.55 - scale)
                    };
                    Ok(sim_with_excess(excess, None))
                }
            },
            || panic!("incumbent should not run"),
            || {
                checks += 1;
                // Cancel on the final advice split check after bisection completes.
                if checks >= 8 {
                    Err(HeadroomValidationError::Cancelled)
                } else {
                    Ok(())
                }
            },
        )
        .expect_err("must cancel on advice split");

        assert_eq!(err, HeadroomValidationError::Cancelled);
    }

    #[test]
    fn refresh_metadata_abstains_neutral_when_scaled_and_scores_fit_context() {
        let mut neutral = sample_eq([0.1; NUM_EQ_BANDS]);
        neutral.headroom_gain_scale = 0.85;
        let meta = refresh_scaled_eq_metadata_native(&neutral, None, DEFAULT_SAMPLE_RATE)
            .expect("refresh neutral");
        assert_eq!(meta.recommendation_status, "abstain");
        assert!(!meta.apply_recommended);
        assert!(meta
            .abstention_reasons
            .contains(&"headroom validation removed the usable correction".to_string()));

        let mut unscaled = sample_eq([0.1; NUM_EQ_BANDS]);
        unscaled.headroom_gain_scale = 1.0;
        let meta_unscaled = refresh_scaled_eq_metadata_native(&unscaled, None, DEFAULT_SAMPLE_RATE)
            .expect("refresh unscaled");
        assert_eq!(meta_unscaled.recommendation_status, "apply");
        assert!(meta_unscaled.apply_recommended);

        let freqs: Vec<f64> = (0..8)
            .map(|i| 80.0 * (16_000.0_f64 / 80.0).powf(i as f64 / 7.0))
            .collect();
        let ctx = HeadroomFitContext {
            freqs,
            measured_db: vec![-40.0; 8],
            target_db: vec![-30.0; 8],
            weights: None,
        };
        let scored = sample_eq([1.0; NUM_EQ_BANDS]);
        let meta_scored =
            refresh_scaled_eq_metadata_native(&scored, Some(&ctx), DEFAULT_SAMPLE_RATE)
                .expect("refresh scored");
        assert!(
            meta_scored.validation_after_error_db.unwrap()
                < meta_scored.validation_before_error_db.unwrap()
        );
        assert!(meta_scored.validation_confidence.is_some());
    }

    #[test]
    fn build_fit_context_and_correction_bands_work() {
        let freqs: Vec<f64> = (0..16)
            .map(|i| 80.0 * (16_000.0_f64 / 80.0).powf(i as f64 / 15.0))
            .collect();
        let measured = vec![-40.0; 16];
        let target = vec![1.0; 16];
        let ctx =
            build_fit_context_native(&freqs, &measured, &target, "voice_safe", "conservative")
                .expect("build context");
        assert_eq!(ctx.freqs.len(), ctx.measured_db.len());
        assert_eq!(ctx.freqs.len(), ctx.target_db.len());
        assert!(build_fit_context_native(&freqs, &measured, &target, "bad_policy", "off").is_err());

        let bands = build_correction_eq_bands(
            &[
                80.0, 160.0, 320.0, 640.0, 1280.0, 2500.0, 5000.0, 8000.0, 12000.0, 16000.0,
            ],
            &[0.5; NUM_EQ_BANDS],
            &[1.41; NUM_EQ_BANDS],
        );
        assert_eq!(bands[0].filter_type, EqFilterType::LowShelf);
        assert_eq!(bands[1].filter_type, EqFilterType::Bell);
        assert_eq!(bands[9].filter_type, EqFilterType::HighShelf);
    }
}
