//! Dynamic band selection and reliability helpers for Auto-EQ.
//!
//! Direct port of `mic_eq.analysis.auto_eq_parts.dynamic_bands`, reusing
//! [`crate::analysis::spectral_ops`] and [`crate::config::settings::q_from_bandwidth_octaves`].

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyList, PyTuple};

use crate::analysis::spectral_ops::{
    np_clip_nan, np_interp, np_interp_scalar, np_median, snr_reliability_weight_scalar,
    snr_reliability_weight_slice,
};
use crate::analysis::{numpy_mean, numpy_sum};
use crate::catch_panic;
use crate::config::settings::q_from_bandwidth_octaves;
use crate::config_ranges::{EQ_DEFAULT_FREQUENCIES, EQ_NUM_BANDS};
use crate::py_buffer;

// Shared Auto-EQ constants mirroring `mic_eq.analysis.auto_eq_parts.constants`.
pub const SAMPLE_RATE: f64 = 48_000.0;
pub const NUM_EQ_BANDS: usize = EQ_NUM_BANDS;
pub const GAIN_MIN_DB: f64 = -12.0;
pub const GAIN_MAX_DB: f64 = 12.0;
pub const Q_PRIOR: f64 = 4.33;
pub const Q_MIN: f64 = 0.3;
pub const Q_MAX: f64 = 6.0;
pub const LOW_BAND_Q_MAX: f64 = 2.5;
pub const LOW_BAND_Q_MAX_HZ: f64 = 250.0;
pub const UNKNOWN_EVIDENCE_Q_MAX: f64 = 2.8;
pub const UNKNOWN_EVIDENCE_MAX_BOOST_DB: f64 = 3.0;
pub const DENSE_GRID_POINTS: usize = 256;
pub const VOICE_WEIGHT: f64 = 2.0;
pub const OUT_OF_BAND_WEIGHT: f64 = 0.8;
pub const LAMBDA_Q: f64 = 10.0;
pub const LAMBDA_G: f64 = 0.35;
pub const LAMBDA_CENTER: f64 = 16.0;
pub const LAMBDA_TILT: f64 = 0.08;
pub const LAMBDA_COUPLING: f64 = 8.0;
pub const MAX_ADJ_GAIN_DIFF_DB: f64 = 6.0;
pub const MAX_GAIN_SLOPE_DB_PER_OCTAVE: f64 = 12.0;
pub const TILT_FIT_MIN_HZ: f64 = 100.0;
pub const TILT_FIT_MAX_HZ: f64 = 8000.0;
pub const TILT_MIN_FIT_R2: f64 = 0.65;
pub const SNR_MIN_DB: f64 = 3.0;
pub const SNR_FULL_DB: f64 = 18.0;
pub const SNR_LOW_RELIABILITY_WEIGHT: f64 = 0.35;
pub const SNR_LOW_RELIABILITY_MAX_BOOST_DB: f64 = 1.5;
pub const DYNAMIC_LOW_SHELF_RANGE_HZ: (f64, f64) = (55.0, 180.0);
pub const DYNAMIC_PEAK_RANGE_HZ: (f64, f64) = (200.0, 9000.0);
pub const DYNAMIC_HIGH_SHELF_RANGE_HZ: (f64, f64) = (9500.0, 18_000.0);
pub const DYNAMIC_CENTER_REFINE_PCT: f64 = 0.25;
pub const DYNAMIC_SHELF_CENTER_REFINE_PCT: f64 = 0.18;
pub const DYNAMIC_PEAK_MIN_SEPARATION_OCT: f64 = 0.34;
pub const DYNAMIC_MEANINGFUL_CORRECTION_DB: f64 = 0.75;

fn geomspace(lo: f64, hi: f64, count: usize) -> Vec<f64> {
    if count == 0 {
        return Vec::new();
    }
    if count == 1 {
        return vec![lo];
    }
    let log_lo = lo.log10();
    let log_hi = hi.log10();
    let step = (log_hi - log_lo) / (count - 1) as f64;
    (0..count)
        .map(|i| {
            if i == 0 {
                lo
            } else if i == count - 1 {
                hi
            } else {
                10.0_f64.powf(log_lo + i as f64 * step)
            }
        })
        .collect()
}

pub fn build_dense_log_grid(freqs: &[f64]) -> Vec<f64> {
    if freqs.is_empty() {
        return Vec::new();
    }
    let mut min_f = f64::INFINITY;
    let mut max_f = f64::NEG_INFINITY;
    for &f in freqs {
        if f.is_nan() {
            min_f = f64::NAN;
            max_f = f64::NAN;
            break;
        }
        if f < min_f {
            min_f = f;
        }
        if f > max_f {
            max_f = f;
        }
    }
    let freq_min = 20.0_f64.max(min_f);
    let mut freq_max = 20_000.0_f64.min(max_f);
    if freq_max <= freq_min {
        freq_max = (freq_min * 1.001).max(freq_min + 1.0);
    }
    geomspace(freq_min, freq_max, DENSE_GRID_POINTS)
}

pub fn voice_weights(freqs: &[f64]) -> Vec<f64> {
    freqs
        .iter()
        .map(|&f| {
            if (100.0..=8000.0).contains(&f) {
                VOICE_WEIGHT
            } else {
                OUT_OF_BAND_WEIGHT
            }
        })
        .collect()
}

pub fn q_bounds(center_freqs: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let q_low = vec![Q_MIN; NUM_EQ_BANDS];
    let mut q_high = vec![Q_MAX; NUM_EQ_BANDS];
    for (i, &fc) in center_freqs.iter().enumerate().take(NUM_EQ_BANDS) {
        if fc < LOW_BAND_Q_MAX_HZ {
            q_high[i] = LOW_BAND_Q_MAX;
        }
    }
    (q_low, q_high)
}

pub fn high_shelf_range_hz(sample_rate: f64) -> (f64, f64) {
    let (lo_hz, hi_hz) = DYNAMIC_HIGH_SHELF_RANGE_HZ;
    let capped_hi = hi_hz.min(0.42 * sample_rate);
    (lo_hz, lo_hz.max(capped_hi))
}

pub fn role_center_limits(sample_rate: f64) -> (Vec<f64>, Vec<f64>) {
    let mut lower = vec![DYNAMIC_PEAK_RANGE_HZ.0; NUM_EQ_BANDS];
    let mut upper = vec![DYNAMIC_PEAK_RANGE_HZ.1; NUM_EQ_BANDS];
    lower[0] = DYNAMIC_LOW_SHELF_RANGE_HZ.0;
    upper[0] = DYNAMIC_LOW_SHELF_RANGE_HZ.1;
    let (hs_lo, hs_hi) = high_shelf_range_hz(sample_rate);
    lower[NUM_EQ_BANDS - 1] = hs_lo;
    upper[NUM_EQ_BANDS - 1] = hs_hi;
    (lower, upper)
}

pub fn center_bounds(base_centers_hz: &[f64], sample_rate: f64) -> (Vec<f64>, Vec<f64>) {
    let (role_low, role_high) = role_center_limits(sample_rate);
    let mut center_low = vec![0.0; NUM_EQ_BANDS];
    let mut center_high = vec![0.0; NUM_EQ_BANDS];

    for i in 0..NUM_EQ_BANDS {
        let refine_pct = if i == 0 || i == NUM_EQ_BANDS - 1 {
            DYNAMIC_SHELF_CENTER_REFINE_PCT
        } else {
            DYNAMIC_CENTER_REFINE_PCT
        };
        let c = base_centers_hz[i];
        center_low[i] = role_low[i].max(c * (1.0 - refine_pct));
        center_high[i] = role_high[i].min(c * (1.0 + refine_pct));
    }

    // Keep optimizer bounds ordered by using geometric midpoints between
    // selected centers. This prevents the peaking bands from swapping roles.
    for i in 0..(NUM_EQ_BANDS - 1) {
        let midpoint = (base_centers_hz[i] * base_centers_hz[i + 1]).sqrt();
        center_high[i] = center_high[i].min(midpoint * 0.999);
        center_low[i + 1] = center_low[i + 1].max(midpoint * 1.001);
    }

    for i in 0..NUM_EQ_BANDS {
        let center = base_centers_hz[i];
        if center_low[i] >= center_high[i] {
            center_low[i] = role_low[i].max(center * 0.995);
            center_high[i] = role_high[i].min(center * 1.005);
        }
    }

    (center_low, center_high)
}

fn max_score_frequency(
    freqs: &[f64],
    scores: &[f64],
    lower_hz: f64,
    upper_hz: f64,
    fallback_hz: f64,
) -> f64 {
    let mut found = false;
    let mut best_score = f64::NEG_INFINITY;
    let mut best_freq = fallback_hz;
    for (&f, &s) in freqs.iter().zip(scores.iter()) {
        if f >= lower_hz && f <= upper_hz && (!found || s > best_score) {
            found = true;
            best_score = s;
            best_freq = f;
        }
    }
    best_freq
}

fn is_separated_octaves(freq_hz: f64, selected: &[f64], min_octaves: f64) -> bool {
    selected
        .iter()
        .all(|&existing| (freq_hz / existing).log2().abs() >= min_octaves)
}

fn fallback_peak_centers(freqs: &[f64], scores: &[f64], selected: &[f64]) -> Vec<f64> {
    let (lower_hz, upper_hz) = DYNAMIC_PEAK_RANGE_HZ;
    let edges = geomspace(lower_hz, upper_hz, NUM_EQ_BANDS);
    let mut fillers: Vec<f64> = Vec::new();
    let max_peaks = NUM_EQ_BANDS - 2;

    for pair in edges.windows(2) {
        let lo = pair[0];
        let hi = pair[1];
        let center = max_score_frequency(freqs, scores, lo, hi, (lo * hi).sqrt());
        let mut combined = Vec::with_capacity(selected.len() + fillers.len());
        combined.extend_from_slice(selected);
        combined.extend_from_slice(&fillers);
        if is_separated_octaves(center, &combined, DYNAMIC_PEAK_MIN_SEPARATION_OCT * 0.75) {
            fillers.push(center);
        }
        if selected.len() + fillers.len() >= max_peaks {
            break;
        }
    }

    if selected.len() + fillers.len() < max_peaks {
        for center in geomspace(lower_hz, upper_hz, max_peaks) {
            let mut combined = Vec::with_capacity(selected.len() + fillers.len());
            combined.extend_from_slice(selected);
            combined.extend_from_slice(&fillers);
            if is_separated_octaves(center, &combined, DYNAMIC_PEAK_MIN_SEPARATION_OCT * 0.5) {
                fillers.push(center);
            }
            if selected.len() + fillers.len() >= max_peaks {
                break;
            }
        }
    }

    fillers
}

pub fn estimate_q_from_residual(
    dense_freqs: &[f64],
    residual_db: &[f64],
    center_hz: f64,
    q_min: f64,
    q_max: f64,
    fallback_q: f64,
    sample_rate: f64,
) -> f64 {
    if dense_freqs.is_empty() || residual_db.len() != dense_freqs.len() {
        return np_clip_nan(fallback_q, q_min, q_max);
    }

    let mut idx = 0usize;
    let mut best_dist = f64::INFINITY;
    for (i, &f) in dense_freqs.iter().enumerate() {
        let d = (f - center_hz).abs();
        if d < best_dist {
            best_dist = d;
            idx = i;
        }
    }

    let peak = residual_db[idx];
    let peak_abs = peak.abs();
    if peak_abs < DYNAMIC_MEANINGFUL_CORRECTION_DB {
        return np_clip_nan(fallback_q, q_min, q_max);
    }

    let sign = if peak >= 0.0 { 1.0 } else { -1.0 };
    let threshold = (peak_abs * 0.5).max(DYNAMIC_MEANINGFUL_CORRECTION_DB);
    let mut left = idx;
    let mut right = idx;

    while left > 0 {
        let value = residual_db[left - 1];
        if value * sign <= 0.0 || value.abs() < threshold {
            break;
        }
        left -= 1;
    }

    while right < dense_freqs.len() - 1 {
        let value = residual_db[right + 1];
        if value * sign <= 0.0 || value.abs() < threshold {
            break;
        }
        right += 1;
    }

    let crossing_log2 = |in_idx: usize, out_idx: Option<usize>| -> f64 {
        let f_in = dense_freqs[in_idx].max(1e-6);
        let log_in = f_in.log2();
        let Some(oi) = out_idx else {
            return log_in;
        };
        let y_in = residual_db[in_idx].abs();
        let y_out_raw = residual_db[oi];
        let y_out = if y_out_raw * sign > 0.0 {
            y_out_raw.abs()
        } else {
            0.0
        };
        let denom = y_in - y_out;
        if denom <= 1e-12 {
            return log_in;
        }
        let t = np_clip_nan((y_in - threshold) / denom, 0.0, 1.0);
        let log_out = dense_freqs[oi].max(1e-6).log2();
        log_in * (1.0 - t) + log_out * t
    };

    let log_f_left = if left > 0 {
        crossing_log2(left, Some(left - 1))
    } else {
        dense_freqs[left].max(1e-6).log2()
    };
    let log_f_right = if right < dense_freqs.len() - 1 {
        crossing_log2(right, Some(right + 1))
    } else {
        dense_freqs[right].max(1e-6).log2()
    };
    let f_left = 2.0_f64.powf(log_f_left);
    let f_right = 2.0_f64.powf(log_f_right);
    let bw_oct = (f_right.max(1e-6) / f_left.max(1e-6)).log2().max(0.05);
    let nyquist = sample_rate / 2.0;
    let mut estimated_q = if center_hz > 0.0 && center_hz < nyquist {
        match q_from_bandwidth_octaves(center_hz, bw_oct, sample_rate) {
            Ok(q) if q > 0.0 && q.is_finite() => q,
            _ => fallback_q,
        }
    } else {
        fallback_q
    };
    if !estimated_q.is_finite() || estimated_q <= 0.0 {
        estimated_q = fallback_q;
    }
    np_clip_nan(estimated_q, q_min, q_max)
}

pub fn select_dynamic_band_layout(
    dense_freqs: &[f64],
    residual_db: &[f64],
    weights: &[f64],
    sample_rate: f64,
) -> (Vec<f64>, Vec<f64>) {
    let scores: Vec<f64> = residual_db
        .iter()
        .zip(weights.iter())
        .map(|(&r, &w)| r.abs() * w)
        .collect();

    let low_center = max_score_frequency(
        dense_freqs,
        &scores,
        DYNAMIC_LOW_SHELF_RANGE_HZ.0,
        DYNAMIC_LOW_SHELF_RANGE_HZ.1,
        EQ_DEFAULT_FREQUENCIES[0],
    );
    let (high_lo_hz, high_hi_hz) = high_shelf_range_hz(sample_rate);
    let high_center = max_score_frequency(
        dense_freqs,
        &scores,
        high_lo_hz,
        high_hi_hz,
        EQ_DEFAULT_FREQUENCIES[EQ_DEFAULT_FREQUENCIES.len() - 1].min(high_hi_hz),
    );

    let peak_indices: Vec<usize> = dense_freqs
        .iter()
        .enumerate()
        .filter(|&(_, &f)| f >= DYNAMIC_PEAK_RANGE_HZ.0 && f <= DYNAMIC_PEAK_RANGE_HZ.1)
        .map(|(i, _)| i)
        .collect();

    let mut candidate_indices: Vec<usize> = peak_indices
        .iter()
        .copied()
        .filter(|&idx| {
            idx > 0
                && idx + 1 < scores.len()
                && scores[idx] >= scores[idx - 1]
                && scores[idx] >= scores[idx + 1]
        })
        .collect();
    if candidate_indices.is_empty() {
        candidate_indices = peak_indices;
    }
    candidate_indices.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]));

    let max_peaks = NUM_EQ_BANDS - 2;
    let mut selected_peaks: Vec<f64> = Vec::new();
    for idx in candidate_indices {
        let center = dense_freqs[idx];
        if residual_db[idx].abs() >= DYNAMIC_MEANINGFUL_CORRECTION_DB
            && is_separated_octaves(center, &selected_peaks, DYNAMIC_PEAK_MIN_SEPARATION_OCT)
        {
            selected_peaks.push(center);
        }
        if selected_peaks.len() >= max_peaks {
            break;
        }
    }

    if selected_peaks.len() < max_peaks {
        let fillers = fallback_peak_centers(dense_freqs, &scores, &selected_peaks);
        selected_peaks.extend(fillers);
    }
    if selected_peaks.len() < max_peaks {
        for center in geomspace(DYNAMIC_PEAK_RANGE_HZ.0, DYNAMIC_PEAK_RANGE_HZ.1, max_peaks) {
            if !selected_peaks
                .iter()
                .any(|&existing| (center / existing).log2().abs() < 0.02)
            {
                selected_peaks.push(center);
            }
            if selected_peaks.len() >= max_peaks {
                break;
            }
        }
    }
    selected_peaks.truncate(max_peaks);
    selected_peaks.sort_by(f64::total_cmp);

    let mut centers = Vec::with_capacity(NUM_EQ_BANDS);
    centers.push(low_center);
    centers.extend(selected_peaks);
    centers.push(high_center);

    let (role_low, role_high) = role_center_limits(sample_rate);
    for i in 0..NUM_EQ_BANDS {
        centers[i] = np_clip_nan(centers[i], role_low[i], role_high[i]);
    }
    centers[1..NUM_EQ_BANDS - 1].sort_by(f64::total_cmp);

    let (q_low, q_high) = q_bounds(&centers);
    let q_prior: Vec<f64> = (0..NUM_EQ_BANDS)
        .map(|i| {
            let fallback = np_clip_nan(Q_PRIOR, q_low[i], q_high[i]);
            estimate_q_from_residual(
                dense_freqs,
                residual_db,
                centers[i],
                q_low[i],
                q_high[i],
                fallback,
                sample_rate,
            )
        })
        .collect();

    (centers, q_prior)
}

pub fn spectral_tilt_fit(freqs: &[f64], measured_db: &[f64]) -> (Vec<f64>, f64, f64) {
    if freqs.len() != measured_db.len() {
        return (vec![0.0; measured_db.len()], 0.0, 0.0);
    }
    let mut x = Vec::new();
    let mut y = Vec::new();
    for (&f, &m) in freqs.iter().zip(measured_db.iter()) {
        if (TILT_FIT_MIN_HZ..=TILT_FIT_MAX_HZ).contains(&f) {
            x.push(f.log10());
            y.push(m);
        }
    }
    if x.len() < 2 {
        return (vec![0.0; measured_db.len()], 0.0, 0.0);
    }
    let x_mean = numpy_mean(&x);
    let x_center: Vec<f64> = x.iter().map(|&xi| xi - x_mean).collect();
    let denom = numpy_sum(&x_center.iter().map(|&xc| xc * xc).collect::<Vec<_>>());
    if denom <= 0.0 {
        return (vec![0.0; measured_db.len()], 0.0, 0.0);
    }
    let mut xy = 0.0;
    for (&xc, &yi) in x_center.iter().zip(y.iter()) {
        xy += xc * yi;
    }
    let slope = xy / denom;
    let intercept = numpy_mean(&y);
    let ss_tot = numpy_sum(
        &y.iter()
            .map(|&yi| {
                let d = yi - intercept;
                d * d
            })
            .collect::<Vec<_>>(),
    );
    if ss_tot <= 1e-12 {
        return (vec![0.0; measured_db.len()], 0.0, 0.0);
    }
    let ss_res = numpy_sum(
        &x_center
            .iter()
            .zip(y.iter())
            .map(|(&xc, &yi)| {
                let fit_y = slope * xc + intercept;
                let d = yi - fit_y;
                d * d
            })
            .collect::<Vec<_>>(),
    );
    let fit_r2 = 1.0 - (ss_res / ss_tot);
    if !fit_r2.is_finite() || fit_r2 < TILT_MIN_FIT_R2 {
        return (vec![0.0; measured_db.len()], 0.0, fit_r2.max(0.0));
    }
    let tilt_component: Vec<f64> = freqs
        .iter()
        .map(|&f| slope * (f.max(1e-6).log10() - x_mean))
        .collect();
    (tilt_component, slope, np_clip_nan(fit_r2, 0.0, 1.0))
}

pub fn snr_reliability(snr_db: &[f64]) -> Vec<f64> {
    snr_reliability_weight_slice(snr_db)
}

pub fn snr_aware_gain_upper_bounds(snr_db: &[f64]) -> Vec<f64> {
    let r_min = snr_reliability_weight_scalar(SNR_MIN_DB);
    let span = (1.0 - r_min).max(1e-6);
    snr_db
        .iter()
        .map(|&arr| {
            let r = snr_reliability_weight_scalar(arr);
            let rel = if arr.is_finite() && arr > SNR_MIN_DB {
                ((r - r_min) / span).clamp(0.0, 1.0)
            } else {
                0.0
            };
            SNR_LOW_RELIABILITY_MAX_BOOST_DB
                + rel * (GAIN_MAX_DB - SNR_LOW_RELIABILITY_MAX_BOOST_DB)
        })
        .collect()
}

pub fn snr_weight_scale_dense(
    dense_freqs: &[f64],
    band_centers_hz: &[f64],
    band_snr_db: &[f64],
) -> Vec<f64> {
    if band_centers_hz.is_empty() || band_snr_db.is_empty() {
        return vec![SNR_LOW_RELIABILITY_WEIGHT; dense_freqs.len()];
    }
    let reliability = snr_reliability(band_snr_db);
    let band_scale: Vec<f64> = reliability
        .iter()
        .map(|&r| SNR_LOW_RELIABILITY_WEIGHT + r * (1.0 - SNR_LOW_RELIABILITY_WEIGHT))
        .collect();
    np_interp(
        dense_freqs,
        band_centers_hz,
        &band_scale,
        band_scale[0],
        band_scale[band_scale.len() - 1],
    )
}

pub fn estimate_band_snr_db(
    dense_freqs: &[f64],
    spectral_snr_dense_db: Option<&[f64]>,
    band_centers_hz: &[f64],
) -> Vec<f64> {
    let Some(spectral_snr) = spectral_snr_dense_db else {
        return vec![f64::NAN; band_centers_hz.len()];
    };
    if spectral_snr.len() != dense_freqs.len() {
        return vec![f64::NAN; band_centers_hz.len()];
    }
    let half_oct = 2.0_f64.powf(1.0 / 6.0);
    let mut out = Vec::with_capacity(band_centers_hz.len());
    for &fc in band_centers_hz {
        let lo = fc / half_oct;
        let hi = fc * half_oct;
        let mut any_in_band = false;
        let mut finite_vals = Vec::new();
        for (&f, &s) in dense_freqs.iter().zip(spectral_snr.iter()) {
            if f >= lo && f <= hi {
                any_in_band = true;
                if s.is_finite() {
                    finite_vals.push(s);
                }
            }
        }
        if any_in_band {
            if finite_vals.is_empty() {
                out.push(f64::NAN);
            } else {
                out.push(np_median(&finite_vals));
            }
        } else {
            let left = spectral_snr.first().copied().unwrap_or(f64::NAN);
            let right = spectral_snr.last().copied().unwrap_or(f64::NAN);
            out.push(np_interp_scalar(fc, dense_freqs, spectral_snr, left, right));
        }
    }
    out
}

// ---------------------------------------------------------------------------------------
// PyO3 bindings (all under crate::catch_panic).
// ---------------------------------------------------------------------------------------

fn read_f64_vec(value: &Bound<'_, PyAny>) -> PyResult<(Vec<usize>, Vec<f64>)> {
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
pub(crate) fn auto_eq_build_dense_log_grid<'py>(
    py: Python<'py>,
    freqs: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    catch_panic(|| {
        let (_, f) = read_f64_vec(freqs)?;
        py_buffer::to_py_f64_array(py, &build_dense_log_grid(&f))
    })
}

#[pyfunction]
pub(crate) fn auto_eq_voice_weights<'py>(
    py: Python<'py>,
    freqs: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    catch_panic(|| {
        let (shape, f) = read_f64_vec(freqs)?;
        to_py_f64_shaped(py, &shape, &voice_weights(&f))
    })
}

#[pyfunction]
pub(crate) fn auto_eq_q_bounds<'py>(
    py: Python<'py>,
    center_freqs: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyTuple>> {
    catch_panic(|| {
        let (_, centers) = read_f64_vec(center_freqs)?;
        let (q_low, q_high) = q_bounds(&centers);
        PyTuple::new(
            py,
            [
                py_buffer::to_py_f64_array(py, &q_low)?,
                py_buffer::to_py_f64_array(py, &q_high)?,
            ],
        )
    })
}

#[pyfunction]
#[pyo3(signature = (sample_rate = SAMPLE_RATE))]
pub(crate) fn auto_eq_high_shelf_range_hz(sample_rate: f64) -> PyResult<(f64, f64)> {
    catch_panic(|| Ok(high_shelf_range_hz(sample_rate)))
}

#[pyfunction]
#[pyo3(signature = (sample_rate = SAMPLE_RATE))]
pub(crate) fn auto_eq_role_center_limits<'py>(
    py: Python<'py>,
    sample_rate: f64,
) -> PyResult<Bound<'py, PyTuple>> {
    catch_panic(|| {
        let (lo, hi) = role_center_limits(sample_rate);
        PyTuple::new(
            py,
            [
                py_buffer::to_py_f64_array(py, &lo)?,
                py_buffer::to_py_f64_array(py, &hi)?,
            ],
        )
    })
}

#[pyfunction]
#[pyo3(signature = (base_centers_hz, sample_rate = SAMPLE_RATE))]
pub(crate) fn auto_eq_center_bounds<'py>(
    py: Python<'py>,
    base_centers_hz: &Bound<'py, PyAny>,
    sample_rate: f64,
) -> PyResult<Bound<'py, PyTuple>> {
    catch_panic(|| {
        let (_, centers) = read_f64_vec(base_centers_hz)?;
        if centers.len() != NUM_EQ_BANDS {
            return Err(PyValueError::new_err(format!(
                "base_centers_hz must have length {NUM_EQ_BANDS}"
            )));
        }
        let (lo, hi) = center_bounds(&centers, sample_rate);
        PyTuple::new(
            py,
            [
                py_buffer::to_py_f64_array(py, &lo)?,
                py_buffer::to_py_f64_array(py, &hi)?,
            ],
        )
    })
}

#[pyfunction]
#[pyo3(signature = (
    dense_freqs,
    residual_db,
    center_hz,
    q_min,
    q_max,
    fallback_q,
    sample_rate = SAMPLE_RATE,
))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn auto_eq_estimate_q_from_residual(
    dense_freqs: &Bound<'_, PyAny>,
    residual_db: &Bound<'_, PyAny>,
    center_hz: f64,
    q_min: f64,
    q_max: f64,
    fallback_q: f64,
    sample_rate: f64,
) -> PyResult<f64> {
    catch_panic(|| {
        let (_, df) = read_f64_vec(dense_freqs)?;
        let (_, res) = read_f64_vec(residual_db)?;
        Ok(estimate_q_from_residual(
            &df,
            &res,
            center_hz,
            q_min,
            q_max,
            fallback_q,
            sample_rate,
        ))
    })
}

#[pyfunction]
#[pyo3(signature = (dense_freqs, residual_db, weights, sample_rate = SAMPLE_RATE))]
pub(crate) fn auto_eq_select_dynamic_band_layout<'py>(
    py: Python<'py>,
    dense_freqs: &Bound<'py, PyAny>,
    residual_db: &Bound<'py, PyAny>,
    weights: &Bound<'py, PyAny>,
    sample_rate: f64,
) -> PyResult<Bound<'py, PyTuple>> {
    catch_panic(|| {
        let (_, df) = read_f64_vec(dense_freqs)?;
        let (_, res) = read_f64_vec(residual_db)?;
        let (_, w) = read_f64_vec(weights)?;
        if df.len() != res.len() || df.len() != w.len() {
            return Err(PyValueError::new_err(
                "dense_freqs, residual_db, and weights must have the same length",
            ));
        }
        let (centers, q_prior) = select_dynamic_band_layout(&df, &res, &w, sample_rate);
        PyTuple::new(
            py,
            [
                py_buffer::to_py_f64_array(py, &centers)?,
                py_buffer::to_py_f64_array(py, &q_prior)?,
            ],
        )
    })
}

#[pyfunction]
pub(crate) fn auto_eq_spectral_tilt_fit<'py>(
    py: Python<'py>,
    freqs: &Bound<'py, PyAny>,
    measured_db: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyTuple>> {
    catch_panic(|| {
        let (_, f) = read_f64_vec(freqs)?;
        let (m_shape, m) = read_f64_vec(measured_db)?;
        let (tilt, slope, r2) = spectral_tilt_fit(&f, &m);
        let tilt_arr = to_py_f64_shaped(py, &m_shape, &tilt)?;
        PyTuple::new(
            py,
            [
                tilt_arr,
                slope.into_pyobject(py)?.to_owned().into_any(),
                r2.into_pyobject(py)?.to_owned().into_any(),
            ],
        )
    })
}

#[pyfunction]
pub(crate) fn auto_eq_snr_reliability<'py>(
    py: Python<'py>,
    snr_db: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    catch_panic(|| {
        let (shape, vals) = read_f64_vec(snr_db)?;
        to_py_f64_shaped(py, &shape, &snr_reliability(&vals))
    })
}

#[pyfunction]
pub(crate) fn auto_eq_snr_aware_gain_upper_bounds<'py>(
    py: Python<'py>,
    snr_db: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    catch_panic(|| {
        let (shape, vals) = read_f64_vec(snr_db)?;
        to_py_f64_shaped(py, &shape, &snr_aware_gain_upper_bounds(&vals))
    })
}

#[pyfunction]
pub(crate) fn auto_eq_snr_weight_scale_dense<'py>(
    py: Python<'py>,
    dense_freqs: &Bound<'py, PyAny>,
    band_centers_hz: &Bound<'py, PyAny>,
    band_snr_db: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    catch_panic(|| {
        let (_, df) = read_f64_vec(dense_freqs)?;
        let (_, bc) = read_f64_vec(band_centers_hz)?;
        let (_, bs) = read_f64_vec(band_snr_db)?;
        py_buffer::to_py_f64_array(py, &snr_weight_scale_dense(&df, &bc, &bs))
    })
}

#[pyfunction]
pub(crate) fn auto_eq_estimate_band_snr_db<'py>(
    py: Python<'py>,
    dense_freqs: &Bound<'py, PyAny>,
    spectral_snr_dense_db: Option<&Bound<'py, PyAny>>,
    band_centers_hz: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    catch_panic(|| {
        let (_, df) = read_f64_vec(dense_freqs)?;
        let (_, bc) = read_f64_vec(band_centers_hz)?;
        let snr_opt = match spectral_snr_dense_db {
            None => None,
            Some(val) if val.is_none() => None,
            Some(val) => {
                let (s_shape, s_vals) = read_f64_vec(val)?;
                if s_shape == [df.len()] {
                    Some(s_vals)
                } else {
                    Some(Vec::new())
                }
            }
        };
        py_buffer::to_py_f64_array(py, &estimate_band_snr_db(&df, snr_opt.as_deref(), &bc))
    })
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(auto_eq_build_dense_log_grid, m)?)?;
    m.add_function(wrap_pyfunction!(auto_eq_voice_weights, m)?)?;
    m.add_function(wrap_pyfunction!(auto_eq_q_bounds, m)?)?;
    m.add_function(wrap_pyfunction!(auto_eq_high_shelf_range_hz, m)?)?;
    m.add_function(wrap_pyfunction!(auto_eq_role_center_limits, m)?)?;
    m.add_function(wrap_pyfunction!(auto_eq_center_bounds, m)?)?;
    m.add_function(wrap_pyfunction!(auto_eq_estimate_q_from_residual, m)?)?;
    m.add_function(wrap_pyfunction!(auto_eq_select_dynamic_band_layout, m)?)?;
    m.add_function(wrap_pyfunction!(auto_eq_spectral_tilt_fit, m)?)?;
    m.add_function(wrap_pyfunction!(auto_eq_snr_reliability, m)?)?;
    m.add_function(wrap_pyfunction!(auto_eq_snr_aware_gain_upper_bounds, m)?)?;
    m.add_function(wrap_pyfunction!(auto_eq_snr_weight_scale_dense, m)?)?;
    m.add_function(wrap_pyfunction!(auto_eq_estimate_band_snr_db, m)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn high_shelf_range_caps_at_nyquist_fraction() {
        assert_eq!(high_shelf_range_hz(48_000.0), (9500.0, 18_000.0));
        assert_eq!(high_shelf_range_hz(32_000.0), (9500.0, 13_440.0));
    }

    #[test]
    fn dynamic_band_layout_produces_ordered_10_bands() {
        let grid = build_dense_log_grid(&[20.0, 20_000.0]);
        assert_eq!(grid.len(), DENSE_GRID_POINTS);
        let weights = voice_weights(&grid);
        let residual: Vec<f64> = grid
            .iter()
            .map(|&f| {
                4.0 * (-((f / 500.0).log2().powi(2)) / 0.2).exp()
                    - 3.0 * (-((f / 3000.0).log2().powi(2)) / 0.3).exp()
            })
            .collect();
        let (centers, qs) = select_dynamic_band_layout(&grid, &residual, &weights, SAMPLE_RATE);
        assert_eq!(centers.len(), NUM_EQ_BANDS);
        assert_eq!(qs.len(), NUM_EQ_BANDS);
        for i in 0..(NUM_EQ_BANDS - 1) {
            assert!(centers[i] <= centers[i + 1]);
        }
        assert!(qs
            .iter()
            .all(|q| q.is_finite() && *q >= Q_MIN && *q <= Q_MAX));
    }

    #[test]
    fn snr_bounds_anchor_at_snr_min_db() {
        let bounds = snr_aware_gain_upper_bounds(&[f64::NAN, SNR_MIN_DB - 5.0, SNR_MIN_DB, 30.0]);
        assert!((bounds[0] - SNR_LOW_RELIABILITY_MAX_BOOST_DB).abs() < 1e-12);
        assert!((bounds[1] - SNR_LOW_RELIABILITY_MAX_BOOST_DB).abs() < 1e-12);
        assert!((bounds[2] - SNR_LOW_RELIABILITY_MAX_BOOST_DB).abs() < 1e-12);
        assert!(bounds[3] > 11.5);
    }

    #[test]
    fn spectral_tilt_fit_recovers_linear_log_slope() {
        let freqs = geomspace(80.0, 12_000.0, 128);
        let measured: Vec<f64> = freqs.iter().map(|&f| -6.0 * f.log10() + 10.0).collect();
        let (tilt, slope, r2) = spectral_tilt_fit(&freqs, &measured);
        assert_eq!(tilt.len(), freqs.len());
        assert!((slope + 6.0).abs() < 1e-10);
        assert!((r2 - 1.0).abs() < 1e-10);
    }
}
