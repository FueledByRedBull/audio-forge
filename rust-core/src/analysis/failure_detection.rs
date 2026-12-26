//! Multi-criteria failure detection for Auto-EQ analysis.
//!
//! Combines peak count, log-frequency weighted dynamic range, matched
//! noise-referenced SNR (or voice-band spectral contrast), spectral flatness,
//! excessive EQ correction checks, and downstream headroom risk into a
//! single validation decision with generic user-facing error messages.
//!
//! Exposes pure-Rust structs and functions for downstream Rust modules
//! (`pipeline`, `voice_setup`) plus PyO3 bindings registered via [`register`].

use std::collections::BTreeSet;

use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyAny, PyBool, PyDict, PyFloat, PyInt, PyList, PyString};

use super::headroom::py_headroom_excess_db;
use super::spectral_ops::{log_freq_quadrature_weights, np_median, weighted_quantile};
use super::spectrum::find_octave_spaced_peaks;
use super::{numpy_mean, numpy_sum};
use crate::catch_panic;
use crate::py_buffer::flattened_f64;

/// Minimum octave-spaced spectral peaks required before soft gating flags a capture.
pub const ANALYSIS_MIN_PEAK_COUNT: usize = 3;
/// Minimum log-frequency weighted voice-band dynamic range (dB).
pub const ANALYSIS_MIN_DYNAMIC_RANGE: f64 = 20.0;
/// Minimum noise-referenced SNR or fallback spectral contrast (dB).
pub const ANALYSIS_MIN_SNR: f64 = 12.0;
/// Maximum spectral flatness allowed before soft gating flags a capture.
pub const ANALYSIS_MAX_SPECTRAL_FLATNESS: f64 = 0.8;

const VOICE_BAND_MIN_HZ: f64 = 80.0;
const VOICE_BAND_MAX_HZ: f64 = 8000.0;
const MID_BAND_MIN_HZ: f64 = 300.0;
const MID_BAND_MAX_HZ: f64 = 3400.0;
const MIN_LINEAR_POWER: f64 = 1e-12;
const CLIPPED_GAIN_THRESHOLD_DB: f64 = 11.5;

/// Downstream headroom validation facts consumed by [`validate_analysis`].
#[derive(Debug, Clone, Default, PartialEq)]
pub struct HeadroomInput {
    pub safe: bool,
    pub status: Option<String>,
    pub before_excess_db: Option<f64>,
    pub flat_excess_db: Option<f64>,
}

/// Typed Auto-EQ analysis settings needed by [`validate_analysis`].
#[derive(Debug, Clone, Default, PartialEq)]
pub struct AnalysisValidationInput {
    pub band_gains: Vec<f64>,
    pub band_snr_db: Vec<f64>,
    pub snr_reference_available: bool,
    pub noise_referenced_snr_db: Option<f64>,
    pub headroom: HeadroomInput,
}

/// Technical diagnostics emitted alongside a [`ValidationResult`].
#[derive(Debug, Clone, PartialEq)]
pub struct ValidationDetails {
    pub peak_count: usize,
    pub dynamic_range_db: f64,
    pub snr_db: Option<f64>,
    pub snr_reference_available: bool,
    pub spectral_contrast_db: f64,
    pub flatness: f64,
    pub clipped_gains: usize,
    pub gain_rms_db: f64,
    pub headroom_safe: bool,
    /// Populated only when `passed` is `false`.
    pub failures: Option<Vec<String>>,
}

/// Result of multi-criteria Auto-EQ analysis validation.
#[derive(Debug, Clone, PartialEq)]
pub struct ValidationResult {
    pub passed: bool,
    pub reason: Option<String>,
    pub details: ValidationDetails,
}

/// Whole decibels of level reduction that let the full correction meet the
/// headroom rule, or `None` when the excess is absent, non-positive, or non-finite.
pub fn headroom_shortfall_db(before_excess_db: Option<f64>) -> Option<i64> {
    let excess = before_excess_db?;
    if excess > 0.0 && excess.is_finite() {
        Some(excess.ceil() as i64)
    } else {
        None
    }
}

/// Split the full correction's headroom excess into `(recording_part, boost_part)`.
///
/// Matches `auto_eq_parts.headroom.headroom_excess_split_db`.
pub fn headroom_excess_split_db(
    before_excess_db: Option<f64>,
    flat_excess_db: Option<f64>,
) -> Option<(f64, f64)> {
    let full = before_excess_db?;
    let flat = flat_excess_db?;
    if !(flat.is_finite() && full > 0.0 && full.is_finite()) || flat >= full {
        return None;
    }
    let recording = flat.max(0.0);
    Some((recording, full - recording))
}

/// Build the user-facing refusal message when downstream headroom fails.
pub fn headroom_refusal(headroom: Option<&HeadroomInput>) -> String {
    let mut shortfall = headroom.and_then(|h| headroom_shortfall_db(h.before_excess_db));
    if let Some((recording, boost)) =
        headroom.and_then(|h| headroom_excess_split_db(h.before_excess_db, h.flat_excess_db))
    {
        if boost > recording && recording > 0.0 {
            shortfall = Some(recording.ceil() as i64);
        }
    }
    // Kept as `user_reasons.push(...)` for `test_setup_messages.py`'s reason-literal scanner.
    let mut user_reasons: Vec<String> = Vec::with_capacity(1);
    if let Some(db) = shortfall {
        user_reasons.push(format!(
            "The microphone level is too high for a safe result. Lower the gain by about {db} dB, then record again."
        ));
    } else {
        user_reasons.push(
            "The microphone level is too high for a safe result. Lower the gain, then record again."
                .to_string(),
        );
    }
    user_reasons.pop().expect("pushed one reason")
}

fn select_band(
    freqs: &[f64],
    spectrum_db: &[f64],
    low_hz: f64,
    high_hz: f64,
) -> (Vec<f64>, Vec<f64>) {
    let mut sub_freqs = Vec::new();
    let mut sub_spec = Vec::new();
    for (&f, &s) in freqs.iter().zip(spectrum_db.iter()) {
        if f >= low_hz && f <= high_hz {
            sub_freqs.push(f);
            sub_spec.push(s);
        }
    }
    if sub_freqs.is_empty() {
        (freqs.to_vec(), spectrum_db.to_vec())
    } else {
        (sub_freqs, sub_spec)
    }
}

/// Calculate spectral flatness (Wiener entropy) from a dB spectrum.
///
/// Returns a value in `[0.0, 1.0]` (`1.0` for flat/white noise or silence,
/// `0.0` for a pure tone). When `freqs` is provided with matching length,
/// uses log-frequency quadrature weighting.
pub fn calculate_spectral_flatness(spectrum_db: &[f64], freqs: Option<&[f64]>) -> f64 {
    let linear: Vec<f64> = spectrum_db
        .iter()
        .map(|&s| {
            let p = 10.0_f64.powf(s / 10.0);
            if p.is_nan() || p > MIN_LINEAR_POWER {
                p
            } else {
                MIN_LINEAR_POWER
            }
        })
        .collect();

    let (geometric_mean, arithmetic_mean) = if let Some(freq_slice) = freqs {
        let weights = log_freq_quadrature_weights(freq_slice);
        if weights.len() == linear.len() {
            let weighted_log: Vec<f64> = weights
                .iter()
                .zip(linear.iter())
                .map(|(&w, &l)| w * l.ln())
                .collect();
            let weighted_lin: Vec<f64> = weights
                .iter()
                .zip(linear.iter())
                .map(|(&w, &l)| w * l)
                .collect();
            (numpy_sum(&weighted_log).exp(), numpy_sum(&weighted_lin))
        } else {
            let logs: Vec<f64> = linear.iter().map(|&l| l.ln()).collect();
            (numpy_mean(&logs).exp(), numpy_mean(&linear))
        }
    } else {
        let logs: Vec<f64> = linear.iter().map(|&l| l.ln()).collect();
        (numpy_mean(&logs).exp(), numpy_mean(&linear))
    };

    if arithmetic_mean < MIN_LINEAR_POWER {
        return 1.0;
    }
    let flatness = geometric_mean / arithmetic_mean;
    // Match Python's `min(flatness, 1.0)` including NaN propagation.
    if 1.0 < flatness {
        1.0
    } else {
        flatness
    }
}

/// Measure robust 80th-to-20th-percentile spectral contrast in the voice band (dB).
///
/// Uses log-frequency quadrature weighting over 80-8000 Hz, with the 80th
/// percentile taken over the 300-3400 Hz intelligibility band when present.
pub fn calculate_spectral_contrast(freqs: &[f64], spectrum_db: &[f64]) -> f64 {
    if freqs.len() != spectrum_db.len() || spectrum_db.is_empty() {
        return 0.0;
    }

    let (f_voice, spec_voice) =
        select_band(freqs, spectrum_db, VOICE_BAND_MIN_HZ, VOICE_BAND_MAX_HZ);
    let voice_weights = log_freq_quadrature_weights(&f_voice);

    let (f_mid, spec_mid) = select_band(&f_voice, &spec_voice, MID_BAND_MIN_HZ, MID_BAND_MAX_HZ);
    let signal_level_db = if f_mid.len() != f_voice.len() {
        let mid_weights = log_freq_quadrature_weights(&f_mid);
        weighted_quantile(&spec_mid, &mid_weights, 0.80).unwrap_or(0.0)
    } else {
        // Check whether any bin actually fell inside 300-3400 Hz; if so,
        // `f_mid == f_voice` and the weights are identical either way.
        weighted_quantile(&spec_voice, &voice_weights, 0.80).unwrap_or(0.0)
    };

    let lower_percentile_db = weighted_quantile(&spec_voice, &voice_weights, 0.20).unwrap_or(0.0);
    signal_level_db - lower_percentile_db
}

/// Calculate log-frequency weighted 95th-to-5th-percentile dynamic range (dB).
///
/// When `freqs` is provided with matching length, restricts to the 80-8000 Hz
/// voice band (falling back to all bins if none fall in range).
pub fn calculate_dynamic_range(spectrum_db: &[f64], freqs: Option<&[f64]>) -> f64 {
    if spectrum_db.is_empty() {
        return 0.0;
    }
    let (spec, weights) = match freqs {
        Some(f) if f.len() == spectrum_db.len() => {
            let (f_voice, spec_voice) =
                select_band(f, spectrum_db, VOICE_BAND_MIN_HZ, VOICE_BAND_MAX_HZ);
            let w = log_freq_quadrature_weights(&f_voice);
            (spec_voice, w)
        }
        _ => (
            spectrum_db.to_vec(),
            vec![1.0 / spectrum_db.len() as f64; spectrum_db.len()],
        ),
    };
    let q95 = weighted_quantile(&spec, &weights, 0.95).unwrap_or(0.0);
    let q05 = weighted_quantile(&spec, &weights, 0.05).unwrap_or(0.0);
    q95 - q05
}

/// Run multi-criteria validation on an Auto-EQ analysis result.
pub fn validate_analysis(
    input: &AnalysisValidationInput,
    spectrum_db: &[f64],
    freqs: &[f64],
) -> Result<ValidationResult, &'static str> {
    // Check 1: Peak count (detect voice presence)
    let (peak_freqs, _peak_values) = find_octave_spaced_peaks(spectrum_db, freqs, 3.0)?;
    let peak_count = peak_freqs.len();

    // Focus metrics on voice band to avoid out-of-band skew.
    let (freqs_voice, spectrum_voice) =
        select_band(freqs, spectrum_db, VOICE_BAND_MIN_HZ, VOICE_BAND_MAX_HZ);

    // Check 2: Dynamic range in voice band (log-frequency weighted percentile spread)
    let voice_weights = log_freq_quadrature_weights(&freqs_voice);
    let dynamic_range = weighted_quantile(&spectrum_voice, &voice_weights, 0.95).unwrap_or(0.0)
        - weighted_quantile(&spectrum_voice, &voice_weights, 0.05).unwrap_or(0.0);

    // Check 3: Matched noise-referenced SNR; spectral contrast tracked separately.
    let spectral_contrast_db = calculate_spectral_contrast(&freqs_voice, &spectrum_voice);
    let finite_snr: Vec<f64> = input
        .band_snr_db
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .collect();
    let snr_reference_available = input.snr_reference_available && !finite_snr.is_empty();
    let snr_db = if snr_reference_available {
        if let Some(global_snr) = input.noise_referenced_snr_db {
            Some(global_snr)
        } else {
            Some(np_median(&finite_snr))
        }
    } else {
        None
    };

    // Check 4: Spectral flatness (structured spectrum vs noise-like spectrum)
    let flatness = calculate_spectral_flatness(&spectrum_voice, Some(&freqs_voice));

    // Check 5: Excessive correction request suggests unreliable capture.
    let non_finite_gains = input.band_gains.iter().any(|g| !g.is_finite());
    let clipped_gains = input
        .band_gains
        .iter()
        .filter(|g| !g.is_finite() || g.abs() >= CLIPPED_GAIN_THRESHOLD_DB)
        .count();
    let gain_rms = if input.band_gains.is_empty() {
        0.0
    } else {
        let squares: Vec<f64> = input.band_gains.iter().map(|&g| g * g).collect();
        numpy_mean(&squares).sqrt()
    };

    let headroom_safe = input.headroom.safe;
    let status = input.headroom.status.as_deref();
    let headroom_unavailable = status == Some("unavailable");
    let headroom_explained = matches!(status, Some("risk_not_worsened" | "risk_worse"));

    // Evaluate all criteria with tiered gating to reduce false rejections.
    let mut hard_fail_reasons: Vec<String> = Vec::new();
    let mut hard_fail_codes: BTreeSet<&'static str> = BTreeSet::new();
    let mut soft_failures: Vec<String> = Vec::new();
    let mut soft_fail_codes: BTreeSet<&'static str> = BTreeSet::new();

    if peak_count < ANALYSIS_MIN_PEAK_COUNT.saturating_sub(1).max(2) {
        hard_fail_reasons.push(format!("peak_count ({peak_count} too low)"));
        hard_fail_codes.insert("peak_count");
    }
    if !dynamic_range.is_finite() {
        hard_fail_reasons.push("dynamic_range (non-finite)".to_string());
        hard_fail_codes.insert("dynamic_range");
    }
    if let Some(snr) = snr_db {
        if !snr.is_finite() {
            hard_fail_reasons.push("snr (non-finite)".to_string());
            hard_fail_codes.insert("snr");
        }
    }
    if !snr_reference_available && !spectral_contrast_db.is_finite() {
        hard_fail_reasons.push("spectral_contrast (non-finite)".to_string());
        hard_fail_codes.insert("spectral_contrast");
    }
    if !flatness.is_finite() || flatness > 0.92_f64.min(ANALYSIS_MAX_SPECTRAL_FLATNESS + 0.10) {
        if !flatness.is_finite() {
            hard_fail_reasons.push("flatness (non-finite)".to_string());
        } else {
            hard_fail_reasons.push(format!("flatness ({flatness:.2} too noise-like)"));
        }
        hard_fail_codes.insert("flatness");
    }
    if non_finite_gains || clipped_gains >= 6 {
        if non_finite_gains {
            hard_fail_reasons.push("clipped_gains (non-finite)".to_string());
        } else {
            hard_fail_reasons.push(format!("clipped_gains ({clipped_gains} >= 6)"));
        }
        hard_fail_codes.insert("clipped_gains");
    }
    if !gain_rms.is_finite() || gain_rms > 10.0 {
        if !gain_rms.is_finite() {
            hard_fail_reasons.push("gain_rms (non-finite)".to_string());
        } else {
            hard_fail_reasons.push(format!("gain_rms ({gain_rms:.1} > 10.0 dB)"));
        }
        hard_fail_codes.insert("gain_rms");
    }
    if !headroom_safe && !headroom_unavailable && !headroom_explained {
        hard_fail_reasons.push("headroom risk after downstream simulation".to_string());
        hard_fail_codes.insert("headroom_risk");
    }

    if peak_count < ANALYSIS_MIN_PEAK_COUNT {
        soft_failures.push(format!(
            "peak_count ({peak_count} < {ANALYSIS_MIN_PEAK_COUNT})"
        ));
        soft_fail_codes.insert("peak_count");
    }
    if !dynamic_range.is_finite() || dynamic_range < ANALYSIS_MIN_DYNAMIC_RANGE {
        soft_failures.push(format!(
            "dynamic_range ({dynamic_range:.1} < {} dB)",
            ANALYSIS_MIN_DYNAMIC_RANGE as i64
        ));
        soft_fail_codes.insert("dynamic_range");
    }
    if let Some(snr) = snr_db {
        if !snr.is_finite() || snr < ANALYSIS_MIN_SNR {
            soft_failures.push(format!("snr ({snr:.1} < {} dB)", ANALYSIS_MIN_SNR as i64));
            soft_fail_codes.insert("snr");
        }
    }
    if !snr_reference_available
        && (!spectral_contrast_db.is_finite() || spectral_contrast_db < ANALYSIS_MIN_SNR)
    {
        soft_failures.push(format!(
            "spectral_contrast ({spectral_contrast_db:.1} < {} dB)",
            ANALYSIS_MIN_SNR as i64
        ));
        soft_fail_codes.insert("spectral_contrast");
    }
    if !flatness.is_finite() || flatness > ANALYSIS_MAX_SPECTRAL_FLATNESS {
        soft_failures.push(format!(
            "flatness ({flatness:.2} > {ANALYSIS_MAX_SPECTRAL_FLATNESS})"
        ));
        soft_fail_codes.insert("flatness");
    }
    if non_finite_gains || clipped_gains >= 4 {
        soft_failures.push(format!("clipped_gains ({clipped_gains} >= 4)"));
        soft_fail_codes.insert("clipped_gains");
    }
    if !gain_rms.is_finite() || gain_rms > 8.0 {
        soft_failures.push(format!("gain_rms ({gain_rms:.1} > 8.0 dB)"));
        soft_fail_codes.insert("gain_rms");
    }

    let (failures, failure_codes) = if !hard_fail_reasons.is_empty() {
        (hard_fail_reasons, hard_fail_codes)
    } else if soft_failures.len() >= 2 {
        (soft_failures, soft_fail_codes)
    } else {
        (Vec::new(), BTreeSet::new())
    };

    if failures.is_empty() {
        return Ok(ValidationResult {
            passed: true,
            reason: None,
            details: ValidationDetails {
                peak_count,
                dynamic_range_db: dynamic_range,
                snr_db,
                snr_reference_available,
                spectral_contrast_db,
                flatness,
                clipped_gains,
                gain_rms_db: gain_rms,
                headroom_safe,
                failures: None,
            },
        });
    }

    let reason = if failure_codes.len() == 1 && failure_codes.contains("headroom_risk") {
        headroom_refusal(Some(&input.headroom))
    } else {
        let mut hints: Vec<String> = Vec::new();
        if failure_codes.contains("snr") || failure_codes.contains("spectral_contrast") {
            hints.push(
                "background noise was too close to your voice \u{2014} move closer to the mic or quiet the room"
                    .to_string(),
            );
        }
        if failure_codes.contains("dynamic_range") {
            hints.push(
                "the recorded voice spectrum looked too flat or muted \u{2014} check mic gain and speak closer"
                    .to_string(),
            );
        }
        if failure_codes.contains("flatness") || failure_codes.contains("peak_count") {
            hints.push(
                "your voice sounded too quiet or noise-like \u{2014} check mic gain and speak closer"
                    .to_string(),
            );
        }
        if failure_codes.contains("clipped_gains") || failure_codes.contains("gain_rms") {
            hints.push(
                "the room or mic frequency balance was too uneven to correct safely".to_string(),
            );
        }
        if failure_codes.contains("headroom_risk") {
            hints.push(
                headroom_refusal(Some(&input.headroom))
                    .trim_end_matches('.')
                    .to_string(),
            );
        }
        // Kept as `user_reasons.push(...)` for `test_setup_messages.py`'s reason-literal scanner.
        let mut user_reasons: Vec<String> = Vec::with_capacity(1);
        if !hints.is_empty() {
            user_reasons.push(format!(
                "Recording too unclear: {}. Please try again.",
                hints.join("; ")
            ));
        } else {
            user_reasons.push("Recording too unclear. Please try again.".to_string());
        }
        user_reasons.pop().expect("pushed one reason")
    };

    Ok(ValidationResult {
        passed: false,
        reason: Some(reason),
        details: ValidationDetails {
            peak_count,
            dynamic_range_db: dynamic_range,
            snr_db,
            snr_reference_available,
            spectral_contrast_db,
            flatness,
            clipped_gains,
            gain_rms_db: gain_rms,
            headroom_safe,
            failures: Some(failures),
        },
    })
}

fn python_float(value: &Bound<'_, PyAny>) -> PyResult<f64> {
    value
        .py()
        .get_type::<PyFloat>()
        .call1((value,))?
        .extract::<f64>()
}

fn extract_headroom_flat_excess(value: &Bound<'_, PyAny>) -> PyResult<Option<f64>> {
    if value.is_instance_of::<PyBool>() {
        return Ok(None);
    }
    if value.is_instance_of::<PyInt>() || value.is_instance_of::<PyFloat>() {
        let parsed = match python_float(value) {
            Ok(v) => v,
            Err(_) => return Ok(None),
        };
        return Ok(parsed.is_finite().then_some(parsed));
    }
    Ok(None)
}

fn parse_validation_input(
    py: Python<'_>,
    eq_settings: &Bound<'_, PyAny>,
) -> PyResult<AnalysisValidationInput> {
    // band_snr_db: skip None items, convert remaining via np.asarray(..., dtype=float)
    let raw_snr = eq_settings.call_method1("get", ("band_snr_db", PyList::empty(py)))?;
    let filtered_snr = PyList::empty(py);
    for item in raw_snr.try_iter()? {
        let item = item?;
        if !item.is_none() {
            filtered_snr.append(item)?;
        }
    }
    let (_, band_snr_db) = flattened_f64(filtered_snr.as_any())?;

    let snr_reference_available = eq_settings
        .call_method1("get", ("snr_reference_available", false))?
        .is_truthy()?;

    let raw_global_snr = eq_settings.call_method1("get", ("noise_referenced_snr_db",))?;
    let noise_referenced_snr_db = if raw_global_snr.is_none() {
        None
    } else {
        Some(python_float(&raw_global_snr)?)
    };

    let raw_gains = eq_settings.call_method1("get", ("band_gains", PyList::empty(py)))?;
    let (_, band_gains) = flattened_f64(&raw_gains)?;

    // Match `headroom = eq_settings.get("headroom_validation") or {}`.
    let raw_headroom = eq_settings.call_method1("get", ("headroom_validation",))?;
    let headroom_obj = if raw_headroom.is_truthy()? {
        raw_headroom
    } else {
        PyDict::new(py).into_any()
    };

    let headroom = if headroom_obj.is_instance_of::<PyDict>() {
        let safe = headroom_obj
            .call_method1("get", ("safe", false))?
            .is_truthy()?;
        let raw_status = headroom_obj.call_method1("get", ("status",))?;
        let status = if raw_status.is_instance_of::<PyString>() {
            Some(raw_status.extract::<String>()?)
        } else {
            None
        };
        let raw_before = headroom_obj.call_method1("get", ("before",))?;
        let mapping = py.import("collections.abc")?.getattr("Mapping")?;
        let before_excess_db = if raw_before.is_instance(&mapping)? {
            let excess = py_headroom_excess_db(&raw_before)?;
            excess.is_finite().then_some(excess)
        } else {
            None
        };
        let raw_flat = headroom_obj.call_method1("get", ("flat_excess_db",))?;
        let flat_excess_db = extract_headroom_flat_excess(&raw_flat)?;
        HeadroomInput {
            safe,
            status,
            before_excess_db,
            flat_excess_db,
        }
    } else {
        // Non-dict truthy `headroom_validation`: Python keeps headroom_safe = True.
        HeadroomInput {
            safe: true,
            status: None,
            before_excess_db: None,
            flat_excess_db: None,
        }
    };

    Ok(AnalysisValidationInput {
        band_gains,
        band_snr_db,
        snr_reference_available,
        noise_referenced_snr_db,
        headroom,
    })
}

#[pyfunction]
#[pyo3(name = "calculate_spectral_flatness", signature = (spectrum_db, freqs = None))]
pub(crate) fn py_calculate_spectral_flatness(
    spectrum_db: &Bound<'_, PyAny>,
    freqs: Option<&Bound<'_, PyAny>>,
) -> PyResult<f64> {
    catch_panic(|| {
        let (_, spec) = flattened_f64(spectrum_db)?;
        let freq_vec = match freqs {
            Some(f) => Some(flattened_f64(f)?.1),
            None => None,
        };
        Ok(calculate_spectral_flatness(&spec, freq_vec.as_deref()))
    })
}

#[pyfunction]
#[pyo3(name = "calculate_spectral_contrast")]
pub(crate) fn py_calculate_spectral_contrast(
    freqs: &Bound<'_, PyAny>,
    spectrum_db: &Bound<'_, PyAny>,
) -> PyResult<f64> {
    catch_panic(|| {
        let (f_shape, f_vals) = flattened_f64(freqs)?;
        let (s_shape, s_vals) = flattened_f64(spectrum_db)?;
        if f_shape != s_shape || s_vals.is_empty() {
            return Ok(0.0);
        }
        Ok(calculate_spectral_contrast(&f_vals, &s_vals))
    })
}

#[pyfunction]
#[pyo3(name = "calculate_dynamic_range", signature = (spectrum_db, freqs = None))]
pub(crate) fn py_calculate_dynamic_range(
    spectrum_db: &Bound<'_, PyAny>,
    freqs: Option<&Bound<'_, PyAny>>,
) -> PyResult<f64> {
    catch_panic(|| {
        let (_, spec) = flattened_f64(spectrum_db)?;
        let freq_vec = match freqs {
            Some(f) => Some(flattened_f64(f)?.1),
            None => None,
        };
        Ok(calculate_dynamic_range(&spec, freq_vec.as_deref()))
    })
}

#[pyfunction]
#[pyo3(name = "validate_auto_eq_analysis")]
pub(crate) fn py_validate_auto_eq_analysis<'py>(
    py: Python<'py>,
    eq_settings: &Bound<'py, PyAny>,
    spectrum_db: &Bound<'py, PyAny>,
    freqs: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyDict>> {
    catch_panic(|| {
        let input = parse_validation_input(py, eq_settings)?;
        let (_, spec) = flattened_f64(spectrum_db)?;
        let (_, freq_vals) = flattened_f64(freqs)?;
        let result = py
            .detach(|| validate_analysis(&input, &spec, &freq_vals))
            .map_err(|msg| {
                if msg.contains("same length") {
                    PyValueError::new_err(msg)
                } else {
                    PyRuntimeError::new_err(msg)
                }
            })?;

        let details = PyDict::new(py);
        details.set_item("peak_count", result.details.peak_count)?;
        details.set_item("dynamic_range_db", result.details.dynamic_range_db)?;
        details.set_item("snr_db", result.details.snr_db)?;
        details.set_item(
            "snr_reference_available",
            result.details.snr_reference_available,
        )?;
        details.set_item("spectral_contrast_db", result.details.spectral_contrast_db)?;
        details.set_item("flatness", result.details.flatness)?;
        details.set_item("clipped_gains", result.details.clipped_gains)?;
        details.set_item("gain_rms_db", result.details.gain_rms_db)?;
        details.set_item("headroom_safe", result.details.headroom_safe)?;
        if let Some(failures) = result.details.failures {
            details.set_item("failures", failures)?;
        }

        let out = PyDict::new(py);
        out.set_item("passed", result.passed)?;
        out.set_item("reason", result.reason)?;
        out.set_item("details", details)?;
        Ok(out)
    })
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("ANALYSIS_MIN_PEAK_COUNT", ANALYSIS_MIN_PEAK_COUNT)?;
    m.add("ANALYSIS_MIN_DYNAMIC_RANGE", ANALYSIS_MIN_DYNAMIC_RANGE)?;
    m.add("ANALYSIS_MIN_SNR", ANALYSIS_MIN_SNR)?;
    m.add(
        "ANALYSIS_MAX_SPECTRAL_FLATNESS",
        ANALYSIS_MAX_SPECTRAL_FLATNESS,
    )?;
    m.add_function(wrap_pyfunction!(py_calculate_spectral_flatness, m)?)?;
    m.add_function(wrap_pyfunction!(py_calculate_spectral_contrast, m)?)?;
    m.add_function(wrap_pyfunction!(py_calculate_dynamic_range, m)?)?;
    m.add_function(wrap_pyfunction!(py_validate_auto_eq_analysis, m)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn log_freqs(n: usize) -> Vec<f64> {
        let start = 80.0_f64.ln();
        let end = 8000.0_f64.ln();
        (0..n)
            .map(|i| (start + (end - start) * i as f64 / (n - 1) as f64).exp())
            .collect()
    }

    #[test]
    fn spectral_flatness_white_tone_silence_and_weighting() {
        let freqs = log_freqs(256);
        let flat = vec![-30.0; freqs.len()];
        assert!((calculate_spectral_flatness(&flat, None) - 1.0).abs() < 1e-12);
        assert!((calculate_spectral_flatness(&flat, Some(&freqs)) - 1.0).abs() < 1e-12);

        // Pure tone: one bin loud, all others quiet.
        let mut tone = vec![-90.0; 256];
        tone[64] = 0.0;
        assert!(calculate_spectral_flatness(&tone, None) < 0.05);
        assert!(calculate_spectral_flatness(&tone, Some(&freqs)) < 0.05);

        // Silence clamps linear power to 1e-12 -> arithmetic mean == 1e-12 -> ~1.0.
        let silent = vec![-200.0; 64];
        assert!((calculate_spectral_flatness(&silent, None) - 1.0).abs() < 1e-12);

        // Mismatched freqs length falls back to unweighted.
        let unweighted = calculate_spectral_flatness(&tone, None);
        let mismatched = calculate_spectral_flatness(&tone, Some(&[100.0, 200.0]));
        assert!((unweighted - mismatched).abs() < 1e-12);
    }

    #[test]
    fn spectral_contrast_and_dynamic_range() {
        let freqs = log_freqs(256);
        let flat = vec![-30.0; freqs.len()];
        assert!(calculate_spectral_contrast(&freqs, &flat).abs() < 1e-12);
        assert!(calculate_dynamic_range(&flat, Some(&freqs)).abs() < 1e-12);

        // Shape mismatch / empty returns 0.0.
        assert_eq!(calculate_spectral_contrast(&[100.0], &[]), 0.0);
        assert_eq!(calculate_spectral_contrast(&[], &[]), 0.0);
        assert_eq!(calculate_dynamic_range(&[], None), 0.0);

        // Structured voice-like spectrum has strong positive contrast and dynamic range.
        let spec: Vec<f64> = freqs
            .iter()
            .map(|&f| {
                if (300.0..=3400.0).contains(&f) {
                    -20.0
                } else {
                    -50.0
                }
            })
            .collect();
        assert!(calculate_spectral_contrast(&freqs, &spec) > 20.0);
        assert!(calculate_dynamic_range(&spec, Some(&freqs)) >= 29.0);
    }

    #[test]
    fn validate_analysis_passes_voice_like_spectrum() {
        let freqs = log_freqs(512);
        // Create 4 strong octave-spaced peaks with large dynamic range.
        let peak_hz = [200.0, 500.0, 1200.0, 3000.0];
        let spec: Vec<f64> = freqs
            .iter()
            .map(|&f| {
                let mut val = -55.0;
                for &p in &peak_hz {
                    let dist = (f / p).log2();
                    val += 30.0 * (-dist * dist / 0.02).exp();
                }
                val
            })
            .collect();
        let input = AnalysisValidationInput {
            band_gains: vec![1.0, -1.0, 0.5, -0.5, 0.0, 1.5, -1.5, 0.0, 0.5, -0.5],
            band_snr_db: vec![20.0; 10],
            snr_reference_available: true,
            noise_referenced_snr_db: Some(20.0),
            headroom: HeadroomInput {
                safe: true,
                status: Some("safe".to_string()),
                before_excess_db: Some(-2.0),
                flat_excess_db: None,
            },
        };
        let res = validate_analysis(&input, &spec, &freqs).unwrap();
        assert!(res.passed, "unexpected failure: {:?}", res.reason);
        assert!(res.reason.is_none());
        assert!(res.details.failures.is_none());
        assert!(res.details.peak_count >= 3);
        assert!(res.details.snr_reference_available);
        assert_eq!(res.details.snr_db, Some(20.0));
    }

    #[test]
    fn validate_analysis_fails_flat_noise_with_headroom_hints() {
        let freqs = log_freqs(256);
        let flat = vec![-50.0; freqs.len()];
        let input = AnalysisValidationInput {
            band_gains: vec![12.0, 12.0, 12.0, 12.0, 12.0, 12.0, 0.0, 0.0, 0.0, 0.0],
            band_snr_db: vec![2.0; 10],
            snr_reference_available: true,
            noise_referenced_snr_db: Some(2.0),
            headroom: HeadroomInput {
                safe: false,
                status: Some("unsafe".to_string()),
                before_excess_db: Some(3.2),
                flat_excess_db: Some(1.1),
            },
        };
        let res = validate_analysis(&input, &flat, &freqs).unwrap();
        assert!(!res.passed);
        let reason = res.reason.unwrap();
        assert!(reason.starts_with("Recording too unclear: "));
        assert!(reason.ends_with(". Please try again."));
        assert!(reason.contains("noise-like"));
        assert!(reason.contains("uneven to correct safely"));
        assert!(reason.contains("Lower the gain by about 2 dB"));
        assert!(res.details.failures.is_some());
    }

    #[test]
    fn validate_analysis_headroom_only_failure_formatting() {
        let freqs = log_freqs(512);
        let peak_hz = [200.0, 500.0, 1200.0, 3000.0];
        let spec: Vec<f64> = freqs
            .iter()
            .map(|&f| {
                let mut val = -55.0;
                for &p in &peak_hz {
                    let dist = (f / p).log2();
                    val += 30.0 * (-dist * dist / 0.02).exp();
                }
                val
            })
            .collect();

        // With split where boost > recording > 0: uses ceil(recording) = 2 dB.
        let mut input = AnalysisValidationInput {
            band_gains: vec![2.0; 10],
            band_snr_db: vec![20.0; 10],
            snr_reference_available: true,
            noise_referenced_snr_db: Some(20.0),
            headroom: HeadroomInput {
                safe: false,
                status: Some("risk".to_string()),
                before_excess_db: Some(5.4),
                flat_excess_db: Some(1.2),
            },
        };
        let res = validate_analysis(&input, &spec, &freqs).unwrap();
        assert!(!res.passed);
        assert_eq!(
            res.reason.as_deref(),
            Some("The microphone level is too high for a safe result. Lower the gain by about 2 dB, then record again.")
        );

        // Without excess reading: omits numeric dB estimate.
        input.headroom.before_excess_db = None;
        input.headroom.flat_excess_db = None;
        let res_no_db = validate_analysis(&input, &spec, &freqs).unwrap();
        assert_eq!(
            res_no_db.reason.as_deref(),
            Some("The microphone level is too high for a safe result. Lower the gain, then record again.")
        );

        // Status "unavailable" or "risk_not_worsened" / "risk_worse" does not trigger headroom_risk.
        for status in ["unavailable", "risk_not_worsened", "risk_worse"] {
            input.headroom.status = Some(status.to_string());
            let res_ok = validate_analysis(&input, &spec, &freqs).unwrap();
            assert!(res_ok.passed, "expected pass for status {status}");
        }
    }

    #[test]
    fn headroom_helpers_match_python_contract() {
        assert_eq!(headroom_shortfall_db(None), None);
        assert_eq!(headroom_shortfall_db(Some(0.0)), None);
        assert_eq!(headroom_shortfall_db(Some(-1.0)), None);
        assert_eq!(headroom_shortfall_db(Some(f64::INFINITY)), None);
        assert_eq!(headroom_shortfall_db(Some(2.1)), Some(3));

        assert_eq!(headroom_excess_split_db(Some(3.0), None), None);
        assert_eq!(headroom_excess_split_db(Some(3.0), Some(3.0)), None);
        assert_eq!(headroom_excess_split_db(Some(3.0), Some(f64::NAN)), None);
        assert_eq!(
            headroom_excess_split_db(Some(3.0), Some(-1.0)),
            Some((0.0, 3.0))
        );
        assert_eq!(
            headroom_excess_split_db(Some(3.0), Some(1.0)),
            Some((1.0, 2.0))
        );
    }

    #[test]
    fn validate_analysis_rejects_nan_metrics() {
        let freqs = log_freqs(512);
        let peak_hz = [200.0, 500.0, 1200.0, 3000.0];
        let spec: Vec<f64> = freqs
            .iter()
            .map(|&f| {
                let mut val = -55.0;
                for &p in &peak_hz {
                    let dist = (f / p).log2();
                    val += 30.0 * (-dist * dist / 0.02).exp();
                }
                val
            })
            .collect();
        let base_input = AnalysisValidationInput {
            band_gains: vec![1.0, -1.0, 0.5, -0.5, 0.0, 1.5, -1.5, 0.0, 0.5, -0.5],
            band_snr_db: vec![20.0; 10],
            snr_reference_available: true,
            noise_referenced_snr_db: Some(20.0),
            headroom: HeadroomInput {
                safe: true,
                status: Some("safe".to_string()),
                before_excess_db: Some(-2.0),
                flat_excess_db: None,
            },
        };

        let mut nan_gains = base_input.clone();
        nan_gains.band_gains[0] = f64::NAN;
        assert!(!validate_analysis(&nan_gains, &spec, &freqs).unwrap().passed);

        let mut nan_snr = base_input.clone();
        nan_snr.noise_referenced_snr_db = Some(f64::NAN);
        assert!(!validate_analysis(&nan_snr, &spec, &freqs).unwrap().passed);

        let mut nan_spec = spec.clone();
        nan_spec[100] = f64::NAN;
        assert!(
            !validate_analysis(&base_input, &nan_spec, &freqs)
                .unwrap()
                .passed
        );
    }
}
