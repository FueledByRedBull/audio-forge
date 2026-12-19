//! The headroom rule applied to a simulated render, and the chain-settings
//! parsing the simulator's callers share.
//!
//! These replaced Python helpers and read the same Python objects the same
//! way: whatever the helpers accepted, refused or defaulted, these do.

use pyo3::exceptions::{PyOverflowError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PyFloat, PyInt, PyList, PyString, PyTuple};

use crate::catch_panic;
use crate::config_ranges as defaults;

pub(crate) const HEADROOM_TARGET_DB: f64 = 1.0;
pub(crate) const LIMITER_GAIN_REDUCTION_WARN_DB: f64 = 1.0;
pub(crate) const TRUE_PEAK_GAIN_REDUCTION_WARN_DB: f64 = 0.5;
pub(crate) const NATIVE_SAFETY_METRICS: [&str; 3] = [
    "pre_limiter_true_peak_headroom_db",
    "limiter_gain_reduction_db",
    "true_peak_limiter_gain_reduction_db",
];
const NUM_EQ_BANDS: usize = 10;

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

/// `isinstance(value, (int, float, np.number))` for anything that is not a bool.
fn is_real_number(value: &Bound<'_, PyAny>) -> PyResult<bool> {
    if value.is_instance_of::<PyBool>() {
        return Ok(false);
    }
    if value.is_instance_of::<PyInt>() || value.is_instance_of::<PyFloat>() {
        return Ok(true);
    }
    let number = value.py().import("numpy")?.getattr("number")?;
    value.is_instance(&number)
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
    let numpy_bool = value.py().import("numpy")?.getattr("bool_")?;
    if value.is_instance_of::<PyBool>() || value.is_instance(&numpy_bool)? {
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
