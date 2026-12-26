//! Shared spectral and statistical analysis primitives.
//!
//! Replaces the remaining Python/NumPy helpers from
//! `mic_eq.analysis.signal_processing` (`log_freq_quadrature_weights`,
//! `weighted_quantile`, `snr_reliability_weight`, `welch_hamming_density`) and
//! provides common FFT, windowing, percentile, median, interpolation, and VAD
//! alignment helpers used by both `spectrum` and `noise_reference`.

use std::cell::RefCell;
use std::collections::HashMap;
use std::f64::consts::PI;
use std::sync::Arc;

use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyList;
use realfft::num_complex::Complex;
use realfft::{RealFftPlanner, RealToComplex};

use super::{numpy_mean, numpy_sum, pairwise_sum};
use crate::catch_panic;
use crate::py_buffer;

/// Silero VAD window size in samples at 16 kHz (32 ms).
pub const SILERO_WINDOW_SAMPLES_F64: f64 = 512.0;
/// Silero VAD native sample rate in Hz.
pub const SILERO_SAMPLE_RATE_F64: f64 = 16_000.0;
/// Minimum Silero posterior counted as speech evidence (mirrors `vad.py`).
pub const VAD_SPEECH_EVIDENCE_THRESHOLD: f64 = 0.40;
/// Strong Silero posterior that admits quiet speech (mirrors `vad.py`).
pub const VAD_STRONG_SPEECH_THRESHOLD: f64 = 0.65;
/// Posterior threshold for flagging speech contamination in room noise.
pub const VAD_NOISE_CONTAMINATION_THRESHOLD: f64 = 0.35;

/// `np.fft.rfftfreq(n, d)`.
pub(crate) fn rfftfreq(n: usize, d: f64) -> Vec<f64> {
    if n == 0 {
        return Vec::new();
    }
    let val = 1.0 / (n as f64 * d);
    let out_len = n / 2 + 1;
    (0..out_len).map(|i| i as f64 * val).collect()
}

/// Symmetric Hamming window matching `np.hamming(size)`.
pub(crate) fn hamming_window(size: usize) -> Vec<f64> {
    if size == 0 {
        return Vec::new();
    }
    if size == 1 {
        return vec![1.0];
    }
    let denom = (size - 1) as f64;
    (0..size)
        .map(|i| 0.54 - 0.46 * (2.0 * PI * i as f64 / denom).cos())
        .collect()
}

/// Symmetric Hann window matching `np.hanning(size)`.
pub(crate) fn hanning_window(size: usize) -> Vec<f64> {
    if size == 0 {
        return Vec::new();
    }
    if size == 1 {
        return vec![1.0];
    }
    let denom = (size - 1) as f64;
    (0..size)
        .map(|i| 0.5 - 0.5 * (2.0 * PI * i as f64 / denom).cos())
        .collect()
}

/// Periodic Hamming window matching `scipy.signal.welch(..., window="hamming")`
/// and `0.54 - 0.46 * np.cos(2.0 * np.pi * np.arange(nperseg) / nperseg)`.
pub(crate) fn periodic_hamming_window(size: usize) -> Vec<f64> {
    if size == 0 {
        return Vec::new();
    }
    if size == 1 {
        return vec![1.0];
    }
    let denom = size as f64;
    (0..size)
        .map(|i| 0.54 - 0.46 * (2.0 * PI * i as f64 / denom).cos())
        .collect()
}

/// Return a cached forward real-FFT plan for `size` (thread-local, lock-free).
pub(crate) fn cached_r2c_plan(size: usize) -> Arc<dyn RealToComplex<f64>> {
    const MAX_CACHED_PLANS: usize = 16;
    type CachedPlanMap = HashMap<usize, Arc<dyn RealToComplex<f64>>>;
    thread_local! {
        static PLANNER: RefCell<(RealFftPlanner<f64>, CachedPlanMap)> =
            RefCell::new((RealFftPlanner::new(), HashMap::new()));
    }
    PLANNER.with(|cell| {
        let mut guard = cell.borrow_mut();
        if let Some(plan) = guard.1.get(&size) {
            return Arc::clone(plan);
        }
        let plan = guard.0.plan_fft_forward(size);
        let is_common = matches!(size, 1024 | 1920 | 2048 | 4096 | 8192 | 9600);
        if is_common || guard.1.len() < MAX_CACHED_PLANS {
            guard.1.insert(size, Arc::clone(&plan));
        }
        plan
    })
}

/// In-place median with NaN propagation using O(N) `select_nth_unstable_by`.
pub(crate) fn median_inplace(buf: &mut [f64]) -> f64 {
    let n = buf.len();
    if n == 0 || buf.iter().any(|v| v.is_nan()) {
        return f64::NAN;
    }
    let mid = n / 2;
    let (_, &mut upper, _) = buf.select_nth_unstable_by(mid, f64::total_cmp);
    if n.is_multiple_of(2) {
        let lower = buf[..mid]
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, |acc, v| {
                if v.total_cmp(&acc).is_gt() {
                    v
                } else {
                    acc
                }
            });
        0.5 * (lower + upper)
    } else {
        upper
    }
}

/// `np.percentile` with linear interpolation and NaN propagation.
pub(crate) fn np_percentile(values: &[f64], percentile: f64) -> f64 {
    np_quantile(values, percentile / 100.0)
}

/// `np.quantile` with linear interpolation and NaN propagation (O(N) selection).
pub(crate) fn np_quantile(values: &[f64], quantile: f64) -> f64 {
    let n = values.len();
    if n == 0 || quantile.is_nan() || values.iter().any(|v| v.is_nan()) {
        return f64::NAN;
    }
    if n == 1 {
        return values[0];
    }
    let idx = quantile * (n - 1) as f64;
    let lo = (idx.floor() as isize).clamp(0, (n - 1) as isize) as usize;
    let hi = (idx.ceil() as isize).clamp(0, (n - 1) as isize) as usize;
    let mut buf = values.to_vec();
    let (_, &mut lo_val, right) = buf.select_nth_unstable_by(lo, f64::total_cmp);
    if lo == hi {
        return lo_val;
    }
    let hi_val = right.iter().copied().fold(f64::INFINITY, |acc, v| {
        if v.total_cmp(&acc).is_lt() {
            v
        } else {
            acc
        }
    });
    if lo_val == hi_val {
        lo_val
    } else {
        let frac = idx - lo as f64;
        lo_val + frac * (hi_val - lo_val)
    }
}

/// Linear-interpolation quantile of a non-empty, sorted, NaN-free slice.
#[allow(dead_code)]
pub(crate) fn quantile_sorted(sorted: &[f64], quantile: f64) -> f64 {
    let n = sorted.len();
    if n == 1 {
        return sorted[0];
    }
    let idx = quantile * (n - 1) as f64;
    let lo = (idx.floor() as isize).clamp(0, (n - 1) as isize) as usize;
    let hi = (idx.ceil() as isize).clamp(0, (n - 1) as isize) as usize;
    if lo == hi || sorted[lo] == sorted[hi] {
        sorted[lo]
    } else {
        let frac = idx - lo as f64;
        sorted[lo] + frac * (sorted[hi] - sorted[lo])
    }
}

/// `np.median` with NaN propagation (O(N) selection).
pub(crate) fn np_median(values: &[f64]) -> f64 {
    let n = values.len();
    if n == 0 || values.iter().any(|v| v.is_nan()) {
        return f64::NAN;
    }
    let mut buf = values.to_vec();
    median_inplace(&mut buf)
}

/// Column-wise median of a row-major `rows x cols` slice using tiled transpose
/// for cache locality and in-place O(rows) selection.
pub(crate) fn column_medians(matrix: &[f64], rows: usize, cols: usize) -> Vec<f64> {
    if cols == 0 {
        return Vec::new();
    }
    if rows == 0 {
        return vec![f64::NAN; cols];
    }
    const TILE: usize = 32;
    let tile_cols = cols.min(TILE);
    let mut tile_buf = vec![0.0_f64; tile_cols * rows];
    let mut out = Vec::with_capacity(cols);
    let mut c0 = 0usize;
    while c0 < cols {
        let width = (cols - c0).min(TILE);
        for r in 0..rows {
            let row = &matrix[r * cols + c0..r * cols + c0 + width];
            for (k, &v) in row.iter().enumerate() {
                tile_buf[k * rows + r] = v;
            }
        }
        for k in 0..width {
            out.push(median_inplace(&mut tile_buf[k * rows..(k + 1) * rows]));
        }
        c0 += width;
    }
    out
}

/// `np.interp` for a single query point, matching NumPy's endpoint and plateau rules.
pub(crate) fn np_interp_scalar(x: f64, xp: &[f64], fp: &[f64], left: f64, right: f64) -> f64 {
    debug_assert_eq!(xp.len(), fp.len());
    let n = xp.len();
    if n == 0 || x.is_nan() {
        return f64::NAN;
    }
    if x < xp[0] {
        return left;
    }
    if x > xp[n - 1] {
        return right;
    }
    if n == 1 || x == xp[0] {
        return fp[0];
    }
    if x == xp[n - 1] {
        return fp[n - 1];
    }
    let mut lo = 0usize;
    let mut hi = n - 1;
    while hi - lo > 1 {
        let mid = lo + (hi - lo) / 2;
        if xp[mid] <= x {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    if x == xp[lo] {
        return fp[lo];
    }
    if x == xp[hi] {
        return fp[hi];
    }
    let dx = xp[hi] - xp[lo];
    if dx == 0.0 {
        return fp[lo];
    }
    let slope = (fp[hi] - fp[lo]) / dx;
    let mut y = slope * (x - xp[lo]) + fp[lo];
    if y.is_nan() {
        y = slope * (x - xp[hi]) + fp[hi];
    }
    if y.is_nan() && fp[lo] == fp[hi] {
        y = fp[lo];
    }
    y
}

/// `np.interp(x, xp, fp, left=left, right=right)`.
pub(crate) fn np_interp(x: &[f64], xp: &[f64], fp: &[f64], left: f64, right: f64) -> Vec<f64> {
    x.iter()
        .map(|&xi| np_interp_scalar(xi, xp, fp, left, right))
        .collect()
}

/// Map 32 ms Silero posteriors onto arbitrary analysis-frame centres.
///
/// Mirrors `spectrum._interpolate_vad_probabilities`. Callers that also require
/// `frame_size > 0` (such as `noise_reference._interpolate_vad`) check that
/// before calling.
pub fn interpolate_vad_probabilities(
    vad_probabilities: Option<&[f64]>,
    frame_starts: &[i64],
    frame_size: i64,
    sample_rate: i64,
) -> Option<Vec<f64>> {
    let probabilities = vad_probabilities?;
    if probabilities.is_empty() || frame_starts.is_empty() || sample_rate <= 0 {
        return None;
    }
    // Not rounded to whole samples: at 44.1 kHz a window is 1411.2 samples.
    let vad_window_samples =
        (sample_rate as f64) * SILERO_WINDOW_SAMPLES_F64 / SILERO_SAMPLE_RATE_F64;
    let clipped: Vec<f64> = probabilities
        .iter()
        .map(|&p| np_clip_nan(p, 0.0, 1.0))
        .collect();
    let vad_centres: Vec<f64> = (0..clipped.len())
        .map(|i| (i as f64 + 0.5) * vad_window_samples)
        .collect();
    let left = clipped[0];
    let right = clipped[clipped.len() - 1];
    let half_frame = (frame_size as f64) * 0.5;
    Some(
        frame_starts
            .iter()
            .map(|&start| {
                np_interp_scalar(
                    start as f64 + half_frame,
                    &vad_centres,
                    &clipped,
                    left,
                    right,
                )
            })
            .collect(),
    )
}

/// `np.clip(x, lo, hi)`: preserves NaN.
#[inline]
pub(crate) fn np_clip_nan(x: f64, lo: f64, hi: f64) -> f64 {
    if x.is_nan() {
        f64::NAN
    } else if x < lo {
        lo
    } else if x > hi {
        hi
    } else {
        x
    }
}

/// Normalized trapezoidal quadrature weights in log-frequency space.
///
/// Matches uniform-per-octave weighting (equivalent to `df / f` for positive
/// bins) and assigns zero weight to DC (`freq <= 0`) and non-finite bins.
pub fn log_freq_quadrature_weights(freqs: &[f64]) -> Vec<f64> {
    let n = freqs.len();
    if n == 0 {
        return Vec::new();
    }
    if n == 1 {
        return vec![1.0];
    }
    let valid: Vec<bool> = freqs.iter().map(|&f| f.is_finite() && f > 0.0).collect();
    let valid_count = valid.iter().filter(|&&v| v).count();
    if valid_count == 0 {
        return vec![1.0 / n as f64; n];
    }
    if valid_count == 1 {
        return valid.iter().map(|&v| if v { 1.0 } else { 0.0 }).collect();
    }

    let mut order: Vec<usize> = (0..n).collect();
    // Stable sort matching `np.argsort(np.where(valid, f, -np.inf), kind="stable")`.
    order.sort_by(|&a, &b| {
        let ka = if valid[a] {
            freqs[a]
        } else {
            f64::NEG_INFINITY
        };
        let kb = if valid[b] {
            freqs[b]
        } else {
            f64::NEG_INFINITY
        };
        ka.total_cmp(&kb)
    });

    let pos_indices: Vec<usize> = order.into_iter().filter(|&idx| valid[idx]).collect();
    let log_pos: Vec<f64> = pos_indices.iter().map(|&idx| freqs[idx].ln()).collect();
    let m = pos_indices.len();
    let mut widths = vec![0.0; m];
    widths[0] = (log_pos[1] - log_pos[0]).max(0.0);
    widths[m - 1] = (log_pos[m - 1] - log_pos[m - 2]).max(0.0);
    for i in 1..m - 1 {
        widths[i] = (0.5 * (log_pos[i + 1] - log_pos[i - 1])).max(0.0);
    }

    let mut weights = vec![0.0; n];
    for (&idx, &w) in pos_indices.iter().zip(&widths) {
        weights[idx] = w;
    }
    let total = numpy_sum(&weights);
    if total <= 0.0 || !total.is_finite() {
        let inv = 1.0 / valid_count as f64;
        return valid.iter().map(|&v| if v { inv } else { 0.0 }).collect();
    }
    for w in &mut weights {
        *w /= total;
    }
    weights
}

/// Weighted quantile in `[0, 1]` for 1-D slices.
///
/// Mirrors `signal_processing.weighted_quantile`. Returns an error if
/// `values.len() != weights.len()` when `values.len() >= 2` (matching NumPy's
/// broadcast error) or if falling back to `np.quantile` with an out-of-range
/// quantile.
pub fn weighted_quantile(
    values: &[f64],
    weights: &[f64],
    quantile: f64,
) -> Result<f64, &'static str> {
    if values.is_empty() {
        return Ok(0.0);
    }
    if values.len() == 1 {
        return Ok(values[0]);
    }
    if values.len() != weights.len() {
        return Err("values and weights must have the same length");
    }

    let mut pairs: Vec<(f64, f64)> = Vec::new();
    for (&v, &w) in values.iter().zip(weights.iter()) {
        if v.is_finite() && w.is_finite() && w > 0.0 {
            pairs.push((v, w));
        }
    }
    if pairs.is_empty() {
        let finite_vals: Vec<f64> = values.iter().copied().filter(|v| v.is_finite()).collect();
        if finite_vals.is_empty() {
            return Ok(0.0);
        }
        if !(0.0..=1.0).contains(&quantile) {
            return Err("Quantiles must be in the range [0, 1]");
        }
        return Ok(np_quantile(&finite_vals, quantile));
    }

    pairs.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut cdf = Vec::with_capacity(pairs.len());
    let mut sorted_vals = Vec::with_capacity(pairs.len());
    let mut running = 0.0;
    for (v, w) in pairs {
        running += w;
        cdf.push(running);
        sorted_vals.push(v);
    }
    let last_cdf = cdf[cdf.len() - 1];
    for c in &mut cdf {
        *c /= last_cdf;
    }
    let q = np_clip_nan(quantile, 0.0, 1.0);
    Ok(np_interp_scalar(
        q,
        &cdf,
        &sorted_vals,
        sorted_vals[0],
        sorted_vals[sorted_vals.len() - 1],
    ))
}

/// Smooth Wiener-based SNR reliability in `[0, 1]`: `(snr / (1 + snr))^2`.
///
/// NaN or `-inf` maps to `0.0`; `+inf` maps to `1.0`.
pub fn snr_reliability_weight_scalar(snr_db: f64) -> f64 {
    if snr_db.is_finite() {
        let clipped = snr_db.clamp(-60.0, 60.0);
        let snr_lin = 10.0_f64.powf(clipped / 10.0);
        let wiener = snr_lin / (1.0 + snr_lin);
        wiener * wiener
    } else if snr_db.is_infinite() && snr_db.is_sign_positive() {
        1.0
    } else {
        0.0
    }
}

/// Element-wise `snr_reliability_weight_scalar`.
pub fn snr_reliability_weight_slice(snr_db: &[f64]) -> Vec<f64> {
    snr_db
        .iter()
        .copied()
        .map(snr_reliability_weight_scalar)
        .collect()
}

/// Forward real FFT magnitude-squared per bin, reusing a single planner/buffer.
pub(crate) fn rfft_mag_sq_frames(
    centered_frames: &[f64],
    n_frames: usize,
    frame_size: usize,
    window: &[f64],
) -> Vec<f64> {
    let n_bins = frame_size / 2 + 1;
    let mut out = vec![0.0; n_frames * n_bins];
    if n_frames == 0 || frame_size == 0 {
        return out;
    }
    if frame_size == 1 {
        let w = window[0];
        for i in 0..n_frames {
            let x = centered_frames[i] * w;
            out[i] = x * x;
        }
        return out;
    }
    let plan = cached_r2c_plan(frame_size);
    let mut input = plan.make_input_vec();
    let mut spectrum: Vec<Complex<f64>> = plan.make_output_vec();
    let mut scratch = plan.make_scratch_vec();
    for f in 0..n_frames {
        let src = &centered_frames[f * frame_size..(f + 1) * frame_size];
        for ((dst, &s), &w) in input.iter_mut().zip(src.iter()).zip(window.iter()) {
            *dst = s * w;
        }
        plan.process_with_scratch(&mut input, &mut spectrum, &mut scratch)
            .expect("realfft buffers come from plan");
        let dst = &mut out[f * n_bins..(f + 1) * n_bins];
        for (d, c) in dst.iter_mut().zip(spectrum.iter()) {
            *d = c.re * c.re + c.im * c.im;
        }
    }
    out
}

/// 1-D, constant-detrended Hamming Welch power spectral density.
///
/// Matches `scipy.signal.welch(samples, fs=sample_rate, window="hamming",
/// nperseg=nperseg, noverlap=noverlap, detrend="constant")` up to `realfft` vs
/// `pocketfft` rounding (~1e-13 relative).
pub fn welch_hamming_density(
    samples: &[f64],
    sample_rate: f64,
    nperseg: usize,
    noverlap: usize,
) -> Result<(Vec<f64>, Vec<f64>), &'static str> {
    if !sample_rate.is_finite() || sample_rate <= 0.0 || nperseg < 1 || samples.len() < nperseg {
        return Err("sample rate and segment size must fit the input");
    }
    if noverlap >= nperseg {
        return Err("noverlap must be in [0, nperseg)");
    }

    let step = nperseg - noverlap;
    let n_frames = (samples.len() - nperseg) / step + 1;
    let window = periodic_hamming_window(nperseg);
    let win_energy: Vec<f64> = window.iter().map(|&w| w * w).collect();
    let scale = sample_rate * numpy_sum(&win_energy);
    let n_bins = nperseg / 2 + 1;

    let mut centered = vec![0.0; n_frames * nperseg];
    for f in 0..n_frames {
        let start = f * step;
        let frame = &samples[start..start + nperseg];
        let mean = numpy_mean(frame);
        let dst = &mut centered[f * nperseg..(f + 1) * nperseg];
        for (d, &s) in dst.iter_mut().zip(frame.iter()) {
            *d = s - mean;
        }
    }

    let mut mag_sq = rfft_mag_sq_frames(&centered, n_frames, nperseg, &window);
    let even = nperseg.is_multiple_of(2);
    let one_sided_end = if even && n_bins >= 2 {
        n_bins - 1
    } else {
        n_bins
    };

    for f in 0..n_frames {
        let row = &mut mag_sq[f * n_bins..(f + 1) * n_bins];
        for v in row.iter_mut() {
            *v /= scale;
        }
        if n_bins > 1 {
            for v in &mut row[1..one_sided_end] {
                *v *= 2.0;
            }
        }
    }

    let mut col_buf = Vec::with_capacity(n_frames);
    let mut psd = Vec::with_capacity(n_bins);
    for b in 0..n_bins {
        col_buf.clear();
        for f in 0..n_frames {
            col_buf.push(mag_sq[f * n_bins + b]);
        }
        psd.push(pairwise_sum(&col_buf) / n_frames as f64);
    }

    let freqs = rfftfreq(nperseg, 1.0 / sample_rate);
    Ok((freqs, psd))
}

/// Convert `nperseg` argument from Python, raising `ValueError` for invalid values.
pub(crate) fn py_nperseg_argument(value: isize) -> PyResult<usize> {
    if value < 1 {
        return Err(PyValueError::new_err(
            "sample rate and segment size must fit the input",
        ));
    }
    Ok(value as usize)
}

fn to_nested_f64_py<'py>(
    py: Python<'py>,
    shape: &[usize],
    values: &[f64],
) -> PyResult<Bound<'py, PyAny>> {
    match shape {
        [] => Ok(values
            .first()
            .copied()
            .unwrap_or(0.0)
            .into_pyobject(py)?
            .into_any()),
        [_] => py_buffer::to_py_f64_array(py, values),
        [rows, cols] => py_buffer::to_py_f64_matrix(py, *rows, *cols, values),
        [head, tail @ ..] => {
            let chunk = tail.iter().product::<usize>();
            let list = PyList::empty(py);
            for i in 0..*head {
                let start = i * chunk;
                list.append(to_nested_f64_py(py, tail, &values[start..start + chunk])?)?;
            }
            Ok(list.into_any())
        }
    }
}

#[pyfunction]
#[pyo3(name = "log_freq_quadrature_weights")]
pub(crate) fn py_log_freq_quadrature_weights<'py>(
    py: Python<'py>,
    freqs: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    catch_panic(|| {
        let (_shape, values) = py_buffer::flattened_f64(freqs)?;
        let weights = py.detach(|| log_freq_quadrature_weights(&values));
        py_buffer::to_py_f64_array(py, &weights)
    })
}

#[pyfunction]
#[pyo3(name = "weighted_quantile")]
pub(crate) fn py_weighted_quantile(
    values: &Bound<'_, PyAny>,
    weights: &Bound<'_, PyAny>,
    quantile: f64,
) -> PyResult<f64> {
    catch_panic(|| {
        let (_v_shape, vals) = py_buffer::flattened_f64(values)?;
        let (_w_shape, wts) = py_buffer::flattened_f64(weights)?;
        weighted_quantile(&vals, &wts, quantile).map_err(PyValueError::new_err)
    })
}

#[pyfunction]
#[pyo3(name = "snr_reliability_weight")]
pub(crate) fn py_snr_reliability_weight<'py>(
    py: Python<'py>,
    snr_db: &Bound<'py, PyAny>,
) -> PyResult<Py<PyAny>> {
    catch_panic(|| {
        let (shape, values) = py_buffer::flattened_f64(snr_db)?;
        if shape.is_empty() {
            let result = snr_reliability_weight_scalar(values[0]);
            return Ok(result.into_pyobject(py)?.into_any().unbind());
        }
        let weights = py.detach(|| snr_reliability_weight_slice(&values));
        Ok(to_nested_f64_py(py, &shape, &weights)?.unbind())
    })
}

type PyF64Pair<'py> = (Bound<'py, PyAny>, Bound<'py, PyAny>);

#[pyfunction]
#[pyo3(name = "welch_hamming_density")]
pub(crate) fn py_welch_hamming_density<'py>(
    py: Python<'py>,
    samples: &Bound<'py, PyAny>,
    sample_rate: f64,
    nperseg: isize,
    noverlap: isize,
) -> PyResult<PyF64Pair<'py>> {
    catch_panic(|| {
        let values = py_buffer::vec_f64_1d(samples, "audio spectrum input")?;
        let nperseg = py_nperseg_argument(nperseg)?;
        if noverlap < 0 || noverlap as usize >= nperseg {
            return Err(PyValueError::new_err("noverlap must be in [0, nperseg)"));
        }
        let noverlap = noverlap as usize;
        let (freqs, psd) = py
            .detach(|| welch_hamming_density(&values, sample_rate, nperseg, noverlap))
            .map_err(|msg| {
                if msg.contains("noverlap") || msg.contains("sample rate") {
                    PyValueError::new_err(msg)
                } else {
                    PyRuntimeError::new_err(msg)
                }
            })?;
        Ok((
            py_buffer::to_py_f64_array(py, &freqs)?,
            py_buffer::to_py_f64_array(py, &psd)?,
        ))
    })
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(py_log_freq_quadrature_weights, m)?)?;
    m.add_function(wrap_pyfunction!(py_weighted_quantile, m)?)?;
    m.add_function(wrap_pyfunction!(py_snr_reliability_weight, m)?)?;
    m.add_function(wrap_pyfunction!(py_welch_hamming_density, m)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn log_freq_quadrature_weights_edge_cases() {
        assert!(log_freq_quadrature_weights(&[]).is_empty());
        assert_eq!(log_freq_quadrature_weights(&[100.0]), vec![1.0]);
        assert_eq!(
            log_freq_quadrature_weights(&[0.0, -5.0, f64::NAN]),
            vec![1.0 / 3.0; 3]
        );
        assert_eq!(
            log_freq_quadrature_weights(&[0.0, 100.0, f64::INFINITY]),
            vec![0.0, 1.0, 0.0]
        );

        let w = log_freq_quadrature_weights(&[100.0, 200.0, 400.0, 800.0]);
        let total: f64 = w.iter().sum();
        assert!((total - 1.0).abs() < 1e-12);
        // Endpoints have half weight of interior points on uniform log grid.
        assert!((w[1] / w[0] - 1.0).abs() < 1e-12);
        assert!((w[2] / w[1] - 1.0).abs() < 1e-12);
        assert!((w[3] / w[0] - 1.0).abs() < 1e-12);
    }

    #[test]
    fn weighted_quantile_edge_cases() {
        assert_eq!(weighted_quantile(&[], &[], 0.5).unwrap(), 0.0);
        assert_eq!(weighted_quantile(&[42.0], &[0.0], 0.9).unwrap(), 42.0);
        assert!(weighted_quantile(&[1.0, 2.0], &[1.0], 0.5).is_err());
        assert_eq!(
            weighted_quantile(&[1.0, 2.0, 3.0], &[0.0, 1.0, 0.0], 0.5).unwrap(),
            2.0
        );
        // All-zero weights fall back to unweighted finite quantile.
        assert_eq!(
            weighted_quantile(&[10.0, 20.0, f64::NAN], &[0.0, 0.0, 1.0], 0.5).unwrap(),
            15.0
        );
        assert_eq!(
            weighted_quantile(&[f64::NAN, f64::INFINITY], &[1.0, 1.0], 0.5).unwrap(),
            0.0
        );
    }

    #[test]
    fn snr_reliability_weight_edge_cases() {
        assert_eq!(snr_reliability_weight_scalar(f64::NAN), 0.0);
        assert_eq!(snr_reliability_weight_scalar(f64::NEG_INFINITY), 0.0);
        assert_eq!(snr_reliability_weight_scalar(f64::INFINITY), 1.0);
        assert!((snr_reliability_weight_scalar(0.0) - 0.25).abs() < 1e-12);
        assert!(snr_reliability_weight_scalar(-10.0) < 0.02);
        assert!(snr_reliability_weight_scalar(15.0) > 0.93);
    }

    #[test]
    fn welch_hamming_density_even_odd_and_validation() {
        let signal: Vec<f64> = (0..4096)
            .map(|i| 0.5 * (2.0 * PI * 1000.0 * i as f64 / 48_000.0).sin())
            .collect();
        let (freqs, psd) = welch_hamming_density(&signal, 48_000.0, 1024, 512).unwrap();
        assert_eq!(freqs.len(), 513);
        assert_eq!(psd.len(), 513);
        assert!(psd.iter().all(|v| v.is_finite() && *v >= 0.0));

        // Odd nperseg
        let (freqs_odd, psd_odd) = welch_hamming_density(&signal, 48_000.0, 1025, 512).unwrap();
        assert_eq!(freqs_odd.len(), 513);
        assert_eq!(psd_odd.len(), 513);
        assert!(psd_odd.iter().all(|v| v.is_finite() && *v >= 0.0));

        // nperseg == 1 edge case
        let (f1, p1) = welch_hamming_density(&[1.0, 2.0, 3.0], 48_000.0, 1, 0).unwrap();
        assert_eq!(f1, vec![0.0]);
        assert_eq!(p1, vec![0.0]);

        // Validation
        assert!(welch_hamming_density(&signal, 0.0, 1024, 512).is_err());
        assert!(welch_hamming_density(&signal, 48_000.0, 0, 0).is_err());
        assert!(welch_hamming_density(&signal[..100], 48_000.0, 1024, 512).is_err());
        assert!(welch_hamming_density(&signal, 48_000.0, 1024, 1024).is_err());
    }
}
