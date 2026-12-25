//! Shared EQ response quality metrics and weighted target error.
//!
//! Direct port of `mic_eq.analysis.eq_quality`, calling
//! [`crate::analysis::eq_response::predict_eq_response`] directly without any
//! Python round-trip.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PyInt, PyList};

use crate::analysis::eq_response::{
    default_filter_types, parse_filter_type, predict_eq_response, DEFAULT_SAMPLE_RATE,
};
use crate::analysis::numpy_sum;
use crate::analysis::spectral_ops::np_percentile;
use crate::catch_panic;
use crate::dsp::eq::EqFilterType;
use crate::py_buffer;

pub const MAX_BOOST_WARNING_DB: f64 = 10.5;
pub const MAX_BOOST_WARNING_SPAN_DB: f64 = 6.0;

/// Normalized severity for combined EQ boost above [`MAX_BOOST_WARNING_DB`].
pub fn max_boost_warning_severity(max_boost_db: f64) -> f64 {
    ((max_boost_db - MAX_BOOST_WARNING_DB) / MAX_BOOST_WARNING_SPAN_DB).min(1.0)
}

#[derive(Clone, Debug, PartialEq)]
pub struct EqInteractionWarning {
    pub kind: &'static str,
    pub frequency_hz: f64,
    pub severity: f64,
    pub message: &'static str,
}

#[derive(Clone, Debug, PartialEq)]
pub struct EqQualityMetrics {
    pub max_boost_db: f64,
    pub max_cut_db: f64,
    pub ripple_db: f64,
    pub overlapping_adjacent_bands: usize,
    pub shelf_peak_stacking: usize,
    pub narrow_boost_risk: usize,
    pub warnings: Vec<EqInteractionWarning>,
}

impl EqQualityMetrics {
    pub fn risk_score(&self) -> f64 {
        (self.max_boost_db - 9.0).max(0.0) / 6.0
            + (self.max_cut_db - 12.0).max(0.0) / 6.0
            + (self.ripple_db - 10.0).max(0.0) / 8.0
            + self.overlapping_adjacent_bands as f64 * 0.4
            + self.shelf_peak_stacking as f64 * 0.45
            + self.narrow_boost_risk as f64 * 0.5
    }

    pub fn safe_for_auto_eq(&self) -> bool {
        self.max_boost_db <= 6.0 + 1e-9
            && self.max_cut_db <= 6.0 + 1e-9
            && self.ripple_db <= 8.0 + 1e-9
    }
}

#[inline]
fn is_gain_filter(filter_type: EqFilterType) -> bool {
    matches!(
        filter_type,
        EqFilterType::Bell | EqFilterType::LowShelf | EqFilterType::HighShelf
    )
}

#[inline]
fn py_sign(x: f64) -> f64 {
    if x.is_nan() {
        f64::NAN
    } else if x > 0.0 {
        1.0
    } else if x < 0.0 {
        -1.0
    } else {
        0.0
    }
}

fn logspace(start_exp: f64, stop_exp: f64, count: usize) -> Vec<f64> {
    if count == 0 {
        return Vec::new();
    }
    if count == 1 {
        return vec![10.0_f64.powf(start_exp)];
    }
    let step = (stop_exp - start_exp) / (count - 1) as f64;
    (0..count)
        .map(|i| {
            if i == count - 1 {
                10.0_f64.powf(stop_exp)
            } else {
                10.0_f64.powf(start_exp + i as f64 * step)
            }
        })
        .collect()
}

/// Evaluate legacy or typed EQ interaction risks and response bounds.
#[allow(clippy::too_many_arguments)]
pub fn evaluate_eq_quality(
    freqs: &[f64],
    gains: &[f64],
    qs: &[f64],
    sample_rate: f64,
    filter_types: Option<&[EqFilterType]>,
    enabled: Option<&[bool]>,
    slopes_db_per_octave: Option<&[u8]>,
) -> Result<EqQualityMetrics, String> {
    let size = freqs.len();
    if gains.len() != size || qs.len() != size {
        return Err("frequency, gain, and Q arrays must have the same length".to_string());
    }
    let raw_types: Vec<EqFilterType> = match filter_types {
        None => default_filter_types(size),
        Some(ft) => {
            if ft.len() != size {
                return Err("EQ filter metadata must match the frequency array length".to_string());
            }
            ft.to_vec()
        }
    };
    let raw_enabled: Vec<bool> = match enabled {
        None => vec![true; size],
        Some(en) => {
            if en.len() != size {
                return Err("EQ filter metadata must match the frequency array length".to_string());
            }
            en.to_vec()
        }
    };
    let _raw_slopes: Vec<u8> = match slopes_db_per_octave {
        None => vec![12_u8; size],
        Some(sl) => {
            if sl.len() != size {
                return Err("EQ filter metadata must match the frequency array length".to_string());
            }
            sl.to_vec()
        }
    };

    if size == 0 {
        return Ok(EqQualityMetrics {
            max_boost_db: 0.0,
            max_cut_db: 0.0,
            ripple_db: 0.0,
            overlapping_adjacent_bands: 0,
            shelf_peak_stacking: 0,
            narrow_boost_risk: 0,
            warnings: Vec::new(),
        });
    }

    // Sort by center frequency (stable) for interaction checks, matching np.argsort(..., kind="stable").
    let mut order: Vec<usize> = (0..size).collect();
    order.sort_by(|&a, &b| freqs[a].total_cmp(&freqs[b]));

    let centers: Vec<f64> = order.iter().map(|&i| freqs[i]).collect();
    let gains_db: Vec<f64> = order.iter().map(|&i| gains[i]).collect();
    let q_values: Vec<f64> = order.iter().map(|&i| qs[i]).collect();
    let kinds: Vec<EqFilterType> = order.iter().map(|&i| raw_types[i]).collect();
    let enabled_flags: Vec<bool> = order.iter().map(|&i| raw_enabled[i]).collect();

    let nyquist = sample_rate / 2.0;
    let grid = logspace(
        20.0_f64.log10(),
        20_000.0_f64.min(nyquist - 1.0).log10(),
        256,
    );

    // Full response preserves ORIGINAL band order so legacy shelf roles remain pinned.
    let response = predict_eq_response(
        &grid,
        gains,
        qs,
        freqs,
        filter_types,
        slopes_db_per_octave,
        enabled,
        sample_rate,
    )?;

    let voice_response: Vec<f64> = grid
        .iter()
        .zip(response.iter())
        .filter(|(&g, _)| (80.0..=12_000.0).contains(&g))
        .map(|(_, &r)| r)
        .collect();
    let ripple_src = if voice_response.is_empty() {
        &response
    } else {
        &voice_response
    };

    let mut max_resp = f64::NEG_INFINITY;
    let mut max_resp_idx = 0usize;
    let mut min_resp = f64::INFINITY;
    let mut max_abs_resp = f64::NEG_INFINITY;
    let mut max_abs_idx = 0usize;
    for (idx, &r) in response.iter().enumerate() {
        if r.is_nan() {
            max_resp = f64::NAN;
            min_resp = f64::NAN;
            break;
        }
        if r > max_resp {
            max_resp = r;
            max_resp_idx = idx;
        }
        if r < min_resp {
            min_resp = r;
        }
        let ar = r.abs();
        if ar > max_abs_resp {
            max_abs_resp = ar;
            max_abs_idx = idx;
        }
    }

    let max_boost_db = if max_resp > 0.0 { max_resp } else { 0.0 };
    let max_cut_db = if -min_resp > 0.0 { -min_resp } else { 0.0 };
    let ripple_db = np_percentile(ripple_src, 95.0) - np_percentile(ripple_src, 5.0);

    let mut warnings: Vec<EqInteractionWarning> = Vec::new();
    let mut overlapping = 0usize;
    let mut shelf_stacking = 0usize;
    let mut narrow_boost = 0usize;

    let interaction_bands: Vec<usize> = (0..size)
        .filter(|&i| enabled_flags[i] && is_gain_filter(kinds[i]) && gains_db[i].abs() >= 0.5)
        .collect();
    for pair in interaction_bands.windows(2) {
        let i = pair[0];
        let j = pair[1];
        let octave_gap = (centers[j] / centers[i]).log2().abs();
        let same_sign = py_sign(gains_db[i]) == py_sign(gains_db[j]);
        let high_q_pair = q_values[i].max(q_values[j]) >= 3.0;
        let high_gain_pair = gains_db[i].abs().min(gains_db[j].abs()) >= 3.0;
        if same_sign && octave_gap < 0.42 && (high_q_pair || high_gain_pair) {
            overlapping += 1;
            warnings.push(EqInteractionWarning {
                kind: "overlap",
                frequency_hz: (centers[i] * centers[j]).sqrt(),
                severity: ((0.42 - octave_gap) / 0.42 + 0.25).min(1.0),
                message: "Adjacent bands are stacking",
            });
        }
    }

    let audible_indices: Vec<usize> = (0..size).filter(|&i| centers[i] < nyquist).collect();
    let audible_centers: Vec<f64> = audible_indices.iter().map(|&i| centers[i]).collect();

    for shelf_index in 0..size {
        let filter_type = kinds[shelf_index];
        if !enabled_flags[shelf_index]
            || !matches!(
                filter_type,
                EqFilterType::LowShelf | EqFilterType::HighShelf
            )
            || gains_db[shelf_index].abs() < 3.0
        {
            continue;
        }
        let low_shelf = filter_type == EqFilterType::LowShelf;
        if (low_shelf && centers[shelf_index] > 320.0)
            || (!low_shelf && centers[shelf_index] < 7_000.0)
        {
            continue;
        }
        let mut shelf_effects = vec![0.0; size];
        if centers[shelf_index] < nyquist && !audible_centers.is_empty() {
            let eff = predict_eq_response(
                &audible_centers,
                &[gains_db[shelf_index]],
                &[q_values[shelf_index]],
                &[centers[shelf_index]],
                Some(&[filter_type]),
                None,
                None,
                sample_rate,
            )?;
            for (&orig_i, &val) in audible_indices.iter().zip(eff.iter()) {
                shelf_effects[orig_i] = val;
            }
        }
        for bell_index in 0..size {
            if shelf_index == bell_index
                || !enabled_flags[bell_index]
                || kinds[bell_index] != EqFilterType::Bell
                || gains_db[bell_index].abs() < 2.0
                || py_sign(gains_db[shelf_index]) != py_sign(gains_db[bell_index])
            {
                continue;
            }
            if (low_shelf && centers[bell_index] <= 320.0)
                || (!low_shelf && centers[bell_index] >= 7_000.0)
            {
                let shelf_response_db = shelf_effects[bell_index];
                if shelf_response_db.abs() < 0.5
                    || py_sign(shelf_response_db) != py_sign(gains_db[bell_index])
                {
                    continue;
                }
                shelf_stacking += 1;
                warnings.push(EqInteractionWarning {
                    kind: "shelf_stack",
                    frequency_hz: centers[bell_index],
                    severity: ((shelf_response_db.abs() + gains_db[bell_index].abs()) / 16.0)
                        .min(1.0),
                    message: "Shelf response stacks with a same-direction peak",
                });
            }
        }
    }

    for i in 0..size {
        if enabled_flags[i] && is_gain_filter(kinds[i]) && gains_db[i] > 5.0 && q_values[i] > 3.5 {
            narrow_boost += 1;
            warnings.push(EqInteractionWarning {
                kind: "narrow_boost",
                frequency_hz: centers[i],
                severity: (((gains_db[i] - 5.0) / 7.0) + ((q_values[i] - 3.5) / 5.0)).min(1.0),
                message: "Narrow high-gain boost",
            });
        }
    }

    if max_boost_db > MAX_BOOST_WARNING_DB {
        warnings.push(EqInteractionWarning {
            kind: "max_boost",
            frequency_hz: grid[max_resp_idx],
            severity: max_boost_warning_severity(max_boost_db),
            message: "Combined boost is high",
        });
    }
    if ripple_db > 11.0 {
        warnings.push(EqInteractionWarning {
            kind: "ripple",
            frequency_hz: grid[max_abs_idx],
            severity: ((ripple_db - 11.0) / 8.0).min(1.0),
            message: "Combined response is uneven",
        });
    }

    warnings.sort_by(|a, b| b.severity.total_cmp(&a.severity));
    Ok(EqQualityMetrics {
        max_boost_db,
        max_cut_db,
        ripple_db,
        overlapping_adjacent_bands: overlapping,
        shelf_peak_stacking: shelf_stacking,
        narrow_boost_risk: narrow_boost,
        warnings,
    })
}

/// Weighted RMS target error after applying an EQ curve.
#[allow(clippy::too_many_arguments)]
pub fn weighted_target_error(
    freqs: &[f64],
    measured_db: &[f64],
    target_db: &[f64],
    gains: &[f64],
    qs: &[f64],
    center_freqs: &[f64],
    weights: Option<&[f64]>,
    sample_rate: f64,
) -> Result<f64, String> {
    if freqs.len() != measured_db.len() || freqs.len() != target_db.len() {
        return Err("freqs, measured_db, and target_db must have the same length".to_string());
    }
    let response = predict_eq_response(
        freqs,
        gains,
        qs,
        center_freqs,
        None,
        None,
        None,
        sample_rate,
    )?;
    let sq_errors: Vec<f64> = (0..freqs.len())
        .map(|i| {
            let e = target_db[i] - (measured_db[i] + response[i]);
            e * e
        })
        .collect();
    if freqs.is_empty() {
        return Ok(f64::NAN);
    }
    let (denom, numer) = match weights {
        None => (freqs.len() as f64, numpy_sum(&sq_errors)),
        Some(w) => {
            if w.len() != freqs.len() {
                return Err("weights must have the same length as freqs".to_string());
            }
            let d = numpy_sum(w);
            if d <= 0.0 {
                return Ok((numpy_sum(&sq_errors) / freqs.len() as f64).sqrt());
            }
            let weighted_sq: Vec<f64> = w
                .iter()
                .zip(sq_errors.iter())
                .map(|(&wi, &ei)| wi * ei)
                .collect();
            (d, numpy_sum(&weighted_sq))
        }
    };
    if denom <= 0.0 {
        Ok((numpy_sum(&sq_errors) / freqs.len() as f64).sqrt())
    } else {
        Ok((numer / denom).sqrt())
    }
}

// ---------------------------------------------------------------------------------------
// PyO3 bindings (all under crate::catch_panic).
// ---------------------------------------------------------------------------------------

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

fn read_1d_f64(value: &Bound<'_, PyAny>, message: &str) -> PyResult<Vec<f64>> {
    let (shape, values) = py_buffer::flattened_f64(value)?;
    if shape.len() != 1 {
        return Err(PyValueError::new_err(message.to_string()));
    }
    Ok(values)
}

fn parse_filter_types(value: &Bound<'_, PyAny>) -> PyResult<Vec<EqFilterType>> {
    let items: Vec<Bound<'_, PyAny>> = value.try_iter()?.collect::<PyResult<_>>()?;
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        let text: String = item.str()?.extract()?;
        out.push(parse_filter_type(&text).map_err(PyValueError::new_err)?);
    }
    Ok(out)
}

fn parse_enabled(value: &Bound<'_, PyAny>, expected_len: usize) -> PyResult<Vec<bool>> {
    let items: Vec<Bound<'_, PyAny>> = value.try_iter()?.collect::<PyResult<_>>()?;
    if items.len() != expected_len {
        return Err(PyValueError::new_err(
            "EQ filter metadata must match the frequency array length",
        ));
    }
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        if !(item.is_instance_of::<PyBool>() || is_numpy_bool(&item)) {
            return Err(PyValueError::new_err("EQ enabled flags must be booleans"));
        }
        out.push(item.is_truthy()?);
    }
    Ok(out)
}

fn parse_slopes(value: &Bound<'_, PyAny>, expected_len: usize) -> PyResult<Vec<u8>> {
    let items: Vec<Bound<'_, PyAny>> = value.try_iter()?.collect::<PyResult<_>>()?;
    if items.len() != expected_len {
        return Err(PyValueError::new_err(
            "EQ filter metadata must match the frequency array length",
        ));
    }
    let integral_abc = value.py().import("numbers")?.getattr("Integral")?;
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        if item.is_instance_of::<PyBool>()
            || is_numpy_bool(&item)
            || !(item.is_instance_of::<PyInt>() || item.is_instance(&integral_abc)?)
        {
            return Err(PyValueError::new_err("EQ filter slopes must be integers"));
        }
        let slope: i64 = item.extract()?;
        out.push(u8::try_from(slope).unwrap_or(0));
    }
    Ok(out)
}

#[pyfunction(name = "max_boost_warning_severity")]
pub(crate) fn py_max_boost_warning_severity(max_boost_db: f64) -> PyResult<f64> {
    catch_panic(|| Ok(max_boost_warning_severity(max_boost_db)))
}

#[pyfunction]
#[pyo3(signature = (
    freqs,
    gains,
    qs,
    sample_rate = DEFAULT_SAMPLE_RATE,
    *,
    filter_types = None,
    enabled = None,
    slopes_db_per_octave = None,
))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn evaluate_eq_quality_native<'py>(
    py: Python<'py>,
    freqs: &Bound<'py, PyAny>,
    gains: &Bound<'py, PyAny>,
    qs: &Bound<'py, PyAny>,
    sample_rate: f64,
    filter_types: Option<&Bound<'py, PyAny>>,
    enabled: Option<&Bound<'py, PyAny>>,
    slopes_db_per_octave: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    catch_panic(|| {
        let freq_v = read_1d_f64(
            freqs,
            "frequency, gain, and Q arrays must have the same length",
        )?;
        let gain_v = read_1d_f64(
            gains,
            "frequency, gain, and Q arrays must have the same length",
        )?;
        let q_v = read_1d_f64(
            qs,
            "frequency, gain, and Q arrays must have the same length",
        )?;
        if freq_v.len() != gain_v.len() || freq_v.len() != q_v.len() {
            return Err(PyValueError::new_err(
                "frequency, gain, and Q arrays must have the same length",
            ));
        }
        let parsed_types = filter_types.map(parse_filter_types).transpose()?;
        let parsed_enabled = enabled
            .map(|v| parse_enabled(v, freq_v.len()))
            .transpose()?;
        let parsed_slopes = slopes_db_per_octave
            .map(|v| parse_slopes(v, freq_v.len()))
            .transpose()?;

        let metrics = evaluate_eq_quality(
            &freq_v,
            &gain_v,
            &q_v,
            sample_rate,
            parsed_types.as_deref(),
            parsed_enabled.as_deref(),
            parsed_slopes.as_deref(),
        )
        .map_err(PyValueError::new_err)?;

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
        out.set_item("warnings", warning_list)?;
        Ok(out)
    })
}

#[pyfunction]
#[pyo3(signature = (
    freqs,
    measured_db,
    target_db,
    gains,
    qs,
    center_freqs,
    weights = None,
    *,
    sample_rate = DEFAULT_SAMPLE_RATE,
))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn weighted_target_error_native(
    freqs: &Bound<'_, PyAny>,
    measured_db: &Bound<'_, PyAny>,
    target_db: &Bound<'_, PyAny>,
    gains: &Bound<'_, PyAny>,
    qs: &Bound<'_, PyAny>,
    center_freqs: &Bound<'_, PyAny>,
    weights: Option<&Bound<'_, PyAny>>,
    sample_rate: f64,
) -> PyResult<f64> {
    catch_panic(|| {
        let freq_v = read_1d_f64(freqs, "freqs must be one-dimensional")?;
        let meas_v = read_1d_f64(measured_db, "measured_db must be one-dimensional")?;
        let targ_v = read_1d_f64(target_db, "target_db must be one-dimensional")?;
        let gain_v = read_1d_f64(gains, "gains must be one-dimensional")?;
        let q_v = read_1d_f64(qs, "qs must be one-dimensional")?;
        let center_v = read_1d_f64(center_freqs, "center_freqs must be one-dimensional")?;
        let weight_v = match weights {
            None => None,
            Some(val) if val.is_none() => None,
            Some(val) => Some(read_1d_f64(val, "weights must be one-dimensional")?),
        };
        weighted_target_error(
            &freq_v,
            &meas_v,
            &targ_v,
            &gain_v,
            &q_v,
            &center_v,
            weight_v.as_deref(),
            sample_rate,
        )
        .map_err(PyValueError::new_err)
    })
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(py_max_boost_warning_severity, m)?)?;
    m.add_function(wrap_pyfunction!(evaluate_eq_quality_native, m)?)?;
    m.add_function(wrap_pyfunction!(weighted_target_error_native, m)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_bands_return_zero_metrics() {
        let metrics = evaluate_eq_quality(&[], &[], &[], 48_000.0, None, None, None).unwrap();
        assert_eq!(metrics.max_boost_db, 0.0);
        assert_eq!(metrics.max_cut_db, 0.0);
        assert_eq!(metrics.ripple_db, 0.0);
        assert!(metrics.safe_for_auto_eq());
        assert!(metrics.warnings.is_empty());
    }

    #[test]
    fn detects_shelf_stacking_and_overlap_with_reordered_bands() {
        let metrics = evaluate_eq_quality(
            &[200.0, 400.0, 240.0],
            &[4.0, 0.0, 4.0],
            &[1.0, 1.0, 1.0],
            48_000.0,
            Some(&[
                EqFilterType::LowShelf,
                EqFilterType::Bell,
                EqFilterType::Bell,
            ]),
            None,
            None,
        )
        .unwrap();
        assert_eq!(metrics.shelf_peak_stacking, 1);
        let w = metrics
            .warnings
            .iter()
            .find(|w| w.kind == "shelf_stack")
            .unwrap();
        assert_eq!(w.frequency_hz, 240.0);
    }

    #[test]
    fn weighted_target_error_zero_for_exact_match() {
        let freqs = [100.0, 1000.0, 8000.0];
        let err = weighted_target_error(
            &freqs,
            &[0.0, 0.0, 0.0],
            &[0.0, 0.0, 0.0],
            &[0.0, 0.0, 0.0],
            &[1.0, 1.0, 1.0],
            &[100.0, 1000.0, 8000.0],
            Some(&[1.0, 2.0, 1.0]),
            48_000.0,
        )
        .unwrap();
        assert!(err.abs() < 1e-12);
    }
}
