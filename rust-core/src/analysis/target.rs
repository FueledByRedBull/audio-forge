//! Target curve interpolation and reference-free adaptive voice offsets for Auto-EQ.
//!
//! Direct port of `mic_eq.analysis.auto_eq_parts.target`, sharing
//! [`EQ_DEFAULT_FREQUENCIES`] from [`crate::config_ranges`] and quadrature /
//! interpolation primitives from [`crate::analysis::spectral_ops`].

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyList;

use crate::analysis::spectral_ops::{log_freq_quadrature_weights, np_clip_nan, np_interp};
use crate::analysis::{band_mean, numpy_sum};
use crate::catch_panic;
use crate::config_ranges::{EQ_DEFAULT_FREQUENCIES, EQ_NUM_BANDS};
use crate::py_buffer;

/// Documented long-term average speech spectrum (LTASS) reference values from
/// `evaluation/auto-eq-tone-layer-2026-10-report.json` (~-6.0 dB/oct roll-off).
pub const LTASS_BODY_PRESENCE_DB: f64 = 14.5;
pub const LTASS_SIBILANCE_PRESENCE_DB: f64 = -11.3;
pub const LTASS_TILT_DB_PER_OCTAVE: f64 = -6.0;

pub const BROADCAST_BAND_TARGETS: [f64; EQ_NUM_BANDS] =
    [-2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 2.0, 1.0, 0.0, -1.0];
pub const PODCAST_BAND_TARGETS: [f64; EQ_NUM_BANDS] =
    [0.0, 0.0, 1.0, 2.0, 3.0, 4.0, 3.0, 2.0, 1.0, 0.0];
pub const STREAMING_BAND_TARGETS: [f64; EQ_NUM_BANDS] =
    [-1.0, 0.0, 1.0, 2.0, 4.0, 5.0, 4.0, 2.0, 0.0, -2.0];
pub const WARM_BAND_TARGETS: [f64; EQ_NUM_BANDS] =
    [0.0, 2.0, 3.0, 1.0, 0.0, -1.0, -1.0, -1.0, -0.5, 0.0];
pub const FLAT_BAND_TARGETS: [f64; EQ_NUM_BANDS] = [0.0; EQ_NUM_BANDS];

/// Built-in target curve band targets matching `mic_eq.config_parts.catalogs`.
pub fn target_band_targets(target_preset: &str) -> Option<&'static [f64; EQ_NUM_BANDS]> {
    match target_preset {
        "broadcast" => Some(&BROADCAST_BAND_TARGETS),
        "podcast" => Some(&PODCAST_BAND_TARGETS),
        "streaming" => Some(&STREAMING_BAND_TARGETS),
        "warm" => Some(&WARM_BAND_TARGETS),
        "flat" => Some(&FLAT_BAND_TARGETS),
        _ => None,
    }
}

/// Log-frequency quadrature-weighted band mean with safe fallback to [`band_mean`].
pub fn weighted_band_mean(
    freqs: &[f64],
    values: &[f64],
    low_hz: f64,
    high_hz: f64,
) -> Result<f64, String> {
    if freqs.len() != values.len() {
        return Err("freqs and values must have the same length".to_string());
    }
    let mut band_freqs = Vec::new();
    let mut band_values = Vec::new();
    for (&f, &v) in freqs.iter().zip(values.iter()) {
        if f >= low_hz && f <= high_hz && v.is_finite() {
            band_freqs.push(f);
            band_values.push(v);
        }
    }
    if band_freqs.len() < 2 {
        return band_mean(freqs, values, low_hz, high_hz).map_err(str::to_string);
    }
    let weights = log_freq_quadrature_weights(&band_freqs);
    let total = numpy_sum(&weights);
    if weights.len() != band_values.len() || total <= 0.0 || !total.is_finite() {
        return band_mean(freqs, values, low_hz, high_hz).map_err(str::to_string);
    }
    let mut dot_val = 0.0;
    for (&w, &v) in weights.iter().zip(band_values.iter()) {
        dot_val += w * v;
    }
    Ok(dot_val / total)
}

/// Derive bounded identity-preserving target offsets from measured voice balance.
pub fn adaptive_voice_offsets(freqs: &[f64], measured_db: &[f64]) -> Vec<f64> {
    if measured_db.is_empty() || freqs.len() != measured_db.len() {
        return vec![0.0; freqs.len()];
    }

    let body_db = weighted_band_mean(freqs, measured_db, 180.0, 800.0).unwrap_or(f64::NAN);
    let presence_db = weighted_band_mean(freqs, measured_db, 1200.0, 3500.0).unwrap_or(f64::NAN);
    let sibilance_db = weighted_band_mean(freqs, measured_db, 5500.0, 8500.0).unwrap_or(f64::NAN);

    let low_mid_balance = (((body_db - presence_db) - LTASS_BODY_PRESENCE_DB) / 8.0).tanh();
    let sibilance_ratio =
        (((sibilance_db - presence_db) - LTASS_SIBILANCE_PRESENCE_DB) / 7.0).tanh();

    let mut voice_freqs = Vec::new();
    let mut voice_vals = Vec::new();
    for (&f, &v) in freqs.iter().zip(measured_db.iter()) {
        if (100.0..=8000.0).contains(&f) && f.is_finite() && v.is_finite() {
            voice_freqs.push(f);
            voice_vals.push(v);
        }
    }

    let mut tilt_db_per_octave = LTASS_TILT_DB_PER_OCTAVE;
    if voice_freqs.len() >= 2 {
        let xv: Vec<f64> = voice_freqs.iter().map(|&f| f.max(20.0).log2()).collect();
        let wv = log_freq_quadrature_weights(&voice_freqs);
        let w_sum = numpy_sum(&wv);
        if w_sum > 0.0 && w_sum.is_finite() {
            let wn: Vec<f64> = wv.iter().map(|&w| w / w_sum).collect();
            let x_mean: f64 = wn.iter().zip(xv.iter()).map(|(&w, &x)| w * x).sum();
            let y_mean: f64 = wn.iter().zip(voice_vals.iter()).map(|(&w, &y)| w * y).sum();
            let mut denom = 0.0;
            let mut numer = 0.0;
            for ((&w, &x), &y) in wn.iter().zip(xv.iter()).zip(voice_vals.iter()) {
                let xc = x - x_mean;
                let yc = y - y_mean;
                denom += w * xc * xc;
                numer += w * xc * yc;
            }
            if denom > 0.0 {
                tilt_db_per_octave = numer / denom;
            }
        }
    }
    let tilt_norm = ((tilt_db_per_octave - LTASS_TILT_DB_PER_OCTAVE) / 4.0).tanh();

    let warmth_offset = np_clip_nan(-0.9 * low_mid_balance, -1.2, 1.2);
    let presence_offset = np_clip_nan(0.8 * low_mid_balance - 0.5 * tilt_norm, -1.5, 1.5);
    let sibilance_offset = np_clip_nan(-1.2 * sibilance_ratio, -1.8, 1.2);

    let inv_w2 = 1.0 / (2.0 * 0.8 * 0.8);
    let inv_p2 = 1.0 / (2.0 * 0.9 * 0.9);
    let inv_s2 = 1.0 / (2.0 * 0.65 * 0.65);

    freqs
        .iter()
        .map(|&f| {
            let safe_f = if f.is_nan() { f64::NAN } else { f.max(20.0) };
            let dw = (safe_f / 350.0).log2();
            let dp = (safe_f / 2200.0).log2();
            let ds = (safe_f / 7000.0).log2();
            let val = warmth_offset * (-(dw * dw) * inv_w2).exp()
                + presence_offset * (-(dp * dp) * inv_p2).exp()
                + sibilance_offset * (-(ds * ds) * inv_s2).exp();
            np_clip_nan(val, -2.0, 2.0)
        })
        .collect()
}

/// Interpolate a built-in target curve at `freqs`, optionally applying the
/// bounded adaptive voice tone layer.
pub fn get_target_curve(
    freqs: &[f64],
    target_preset: &str,
    measured_db: Option<&[f64]>,
    target_mode: &str,
) -> Result<Vec<f64>, String> {
    let band_targets = target_band_targets(target_preset)
        .ok_or_else(|| format!("Unknown target preset: {target_preset}"))?;
    get_target_curve_from_band_targets(freqs, band_targets, target_preset, measured_db, target_mode)
}

/// Interpolate explicit `band_targets` (on [`EQ_DEFAULT_FREQUENCIES`]) at `freqs`.
pub fn get_target_curve_from_band_targets(
    freqs: &[f64],
    band_targets: &[f64],
    target_preset: &str,
    measured_db: Option<&[f64]>,
    target_mode: &str,
) -> Result<Vec<f64>, String> {
    let mode_norm = target_mode.trim().to_ascii_lowercase();
    let mode = if mode_norm.is_empty() {
        "adaptive"
    } else {
        mode_norm.as_str()
    };
    if mode != "adaptive" && mode != "static" {
        return Err(format!("Unknown target mode: {mode}"));
    }
    if band_targets.len() != EQ_DEFAULT_FREQUENCIES.len() {
        return Err("band_targets length must match EQ_FREQUENCIES".to_string());
    }

    let left = band_targets[0];
    let right = band_targets[band_targets.len() - 1];
    let mut target_db = np_interp(freqs, &EQ_DEFAULT_FREQUENCIES, band_targets, left, right);

    if mode == "adaptive" {
        if let Some(measured) = measured_db {
            for t in &mut target_db {
                *t = np_clip_nan(*t * 0.4, -2.0, 2.0);
            }
            if measured.len() == freqs.len() && target_preset != "flat" && target_preset != "warm" {
                let offsets = adaptive_voice_offsets(freqs, measured);
                for (t, o) in target_db.iter_mut().zip(offsets.iter()) {
                    *t += *o;
                }
            }
            for t in &mut target_db {
                *t = np_clip_nan(*t, -2.0, 2.0);
            }
        }
    }

    Ok(target_db)
}

fn read_f64_array(value: &Bound<'_, PyAny>) -> PyResult<(Vec<usize>, Vec<f64>)> {
    py_buffer::flattened_f64(value)
}

fn to_py_f64_shaped<'py>(
    py: Python<'py>,
    shape: &[usize],
    values: &[f64],
) -> PyResult<Bound<'py, PyAny>> {
    match shape {
        [] => match values.first() {
            Some(&v) => Ok(v.into_pyobject(py)?.to_owned().into_any()),
            None => py_buffer::to_py_f64_array(py, &[]),
        },
        [_] => py_buffer::to_py_f64_array(py, values),
        [rows, cols] => py_buffer::to_py_f64_matrix(py, *rows, *cols, values),
        [outer, rest @ ..] => {
            let chunk_size = if *outer == 0 {
                0
            } else {
                values.len() / *outer
            };
            let list = PyList::empty(py);
            for i in 0..*outer {
                list.append(to_py_f64_shaped(
                    py,
                    rest,
                    &values[i * chunk_size..(i + 1) * chunk_size],
                )?)?;
            }
            Ok(list.into_any())
        }
    }
}

#[pyfunction]
pub(crate) fn auto_eq_weighted_band_mean(
    freqs: &Bound<'_, PyAny>,
    values: &Bound<'_, PyAny>,
    low_hz: f64,
    high_hz: f64,
) -> PyResult<f64> {
    catch_panic(|| {
        let (_fs, f) = read_f64_array(freqs)?;
        let (_vs, v) = read_f64_array(values)?;
        weighted_band_mean(&f, &v, low_hz, high_hz).map_err(PyValueError::new_err)
    })
}

#[pyfunction]
pub(crate) fn auto_eq_adaptive_voice_offsets<'py>(
    py: Python<'py>,
    freqs: &Bound<'py, PyAny>,
    measured_db: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    catch_panic(|| {
        let (f_shape, f) = read_f64_array(freqs)?;
        let (_m_shape, m) = read_f64_array(measured_db)?;
        let offsets = adaptive_voice_offsets(&f, &m);
        to_py_f64_shaped(py, &f_shape, &offsets)
    })
}

#[pyfunction]
#[pyo3(signature = (
    freqs,
    target_preset = "broadcast",
    measured_db = None,
    target_mode = "adaptive",
    band_targets = None,
))]
pub(crate) fn auto_eq_get_target_curve<'py>(
    py: Python<'py>,
    freqs: &Bound<'py, PyAny>,
    target_preset: &str,
    measured_db: Option<&Bound<'py, PyAny>>,
    target_mode: Option<&str>,
    band_targets: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    catch_panic(|| {
        let (f_shape, f) = read_f64_array(freqs)?;
        let measured_opt = match measured_db {
            None => None,
            Some(val) if val.is_none() => None,
            Some(val) => {
                let (m_shape, m_vals) = read_f64_array(val)?;
                if m_shape == f_shape {
                    Some(m_vals)
                } else {
                    // Preserve shape-mismatch branch in Python: still clip * 0.4, skip offsets.
                    Some(Vec::new())
                }
            }
        };
        let mode = target_mode.unwrap_or("adaptive");
        let curve = match band_targets {
            Some(bt) if !bt.is_none() => {
                let (_bt_shape, bt_vals) = read_f64_array(bt)?;
                get_target_curve_from_band_targets(
                    &f,
                    &bt_vals,
                    target_preset,
                    measured_opt.as_deref(),
                    mode,
                )
            }
            _ => get_target_curve(&f, target_preset, measured_opt.as_deref(), mode),
        }
        .map_err(PyValueError::new_err)?;
        to_py_f64_shaped(py, &f_shape, &curve)
    })
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(auto_eq_weighted_band_mean, m)?)?;
    m.add_function(wrap_pyfunction!(auto_eq_adaptive_voice_offsets, m)?)?;
    m.add_function(wrap_pyfunction!(auto_eq_get_target_curve, m)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn static_curves_match_catalog() {
        let freqs = EQ_DEFAULT_FREQUENCIES;
        let warm = get_target_curve(&freqs, "warm", None, "static").unwrap();
        assert_eq!(warm, WARM_BAND_TARGETS);
        let flat = get_target_curve(&freqs, "flat", Some(&[5.0; 10]), "adaptive").unwrap();
        assert!(flat.iter().all(|&v| v == 0.0));
        assert!(get_target_curve(&freqs, "nonexistent", None, "static").is_err());
        assert!(get_target_curve(&freqs, "flat", None, "invalid_mode").is_err());
    }

    #[test]
    fn adaptive_warm_scales_without_voice_offsets() {
        let freqs = EQ_DEFAULT_FREQUENCIES;
        let measured = [4.0; 10];
        let adaptive = get_target_curve(&freqs, "warm", Some(&measured), "adaptive").unwrap();
        for (a, b) in adaptive.iter().zip(WARM_BAND_TARGETS.iter()) {
            assert!((a - 0.4 * b).abs() < 1e-12);
        }
    }

    #[test]
    fn adaptive_voice_offsets_are_bounded() {
        let freqs: Vec<f64> = (0..64)
            .map(|i| 40.0 * (400.0_f64).powf(i as f64 / 63.0))
            .collect();
        let measured: Vec<f64> = (0..64).map(|i| -20.0 + i as f64 * 0.8).collect();
        let offsets = adaptive_voice_offsets(&freqs, &measured);
        assert_eq!(offsets.len(), freqs.len());
        assert!(offsets
            .iter()
            .all(|v| v.is_finite() && (-2.0..=2.0).contains(v)));
    }
}
