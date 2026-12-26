//! Constrained least-squares optimizer for Auto-EQ.
//!
//! Direct port of `mic_eq.analysis.auto_eq_parts.optimizer`, reusing
//! [`crate::analysis::eq_fit`], [`crate::analysis::eq_response`],
//! [`crate::analysis::dynamic_bands`], [`crate::analysis::eq_quality`], and
//! [`crate::analysis::spectral_ops`] directly in Rust without Python
//! round-trips on the normal path.

use std::cell::RefCell;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyFloat, PyList, PyTuple};

use crate::analysis::cancel::CancelToken;
use crate::analysis::dynamic_bands::{
    build_dense_log_grid, center_bounds, estimate_band_snr_db, q_bounds,
    select_dynamic_band_layout, snr_aware_gain_upper_bounds, snr_weight_scale_dense,
    spectral_tilt_fit, voice_weights, GAIN_MAX_DB, GAIN_MIN_DB, LAMBDA_CENTER, LAMBDA_COUPLING,
    LAMBDA_G, LAMBDA_Q, LAMBDA_TILT, MAX_ADJ_GAIN_DIFF_DB, MAX_GAIN_SLOPE_DB_PER_OCTAVE,
    NUM_EQ_BANDS, SAMPLE_RATE, SNR_MIN_DB, UNKNOWN_EVIDENCE_MAX_BOOST_DB, UNKNOWN_EVIDENCE_Q_MAX,
};
use crate::analysis::eq_fit::{
    bounded_least_squares, bounded_least_squares_with_col_eval, project_gains,
    refine_gains_detailed, refine_gains_detailed_with_col_eval, FitError, LeastSquaresResult,
};
use crate::analysis::eq_quality::{evaluate_eq_quality, weighted_target_error, EqQualityMetrics};
use crate::analysis::eq_response::{predict_eq_response, EqResponseWorkspace};
use crate::analysis::spectral_ops::{
    np_clip_nan, np_interp, np_interp_scalar, np_median, snr_reliability_weight_slice,
};
use crate::analysis::{numpy_mean, numpy_sum};
use crate::catch_panic;
use crate::py_buffer;

pub const LOCAL_ABSTENTION_CONFIDENCE_THRESHOLD: f64 = 0.45;
pub const GLOBAL_CAPTURE_CONFIDENCE_THRESHOLD: f64 = 0.35;
pub const REDUCED_RECOMMENDATION_CONFIDENCE_THRESHOLD: f64 = 0.725;

const CONSTRAINT_MARGIN: f64 = 1.0e-7;
const FEASIBILITY_TOLERANCE: f64 = 1.0e-12;
const ADJACENCY_CHECK_EPS: f64 = 1.0e-9;

/// Error returned by the pure-Rust Auto-EQ optimizer.
#[derive(Clone, Debug, PartialEq)]
pub enum OptimizerError {
    /// Input validation or numerical precondition failed (`ValueError`).
    InvalidInput(String),
    /// Cooperative cancellation was triggered (`AnalysisCancelled`).
    Cancelled,
}

impl std::fmt::Display for OptimizerError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidInput(msg) => f.write_str(msg),
            Self::Cancelled => f.write_str("analysis cancelled"),
        }
    }
}

impl std::error::Error for OptimizerError {}

/// Diagnostics describing correction-residual smoothing and clamping.
#[derive(Clone, Debug, PartialEq)]
pub struct ResidualRegularization {
    pub smoothing_strength: String,
    pub max_requested_correction_db: f64,
    pub max_regularized_correction_db: f64,
    pub max_narrow_residual_db: f64,
}

/// Normalized log-frequency grid shared between fitting and headroom rescoring.
#[derive(Clone, Debug, PartialEq)]
pub struct FitContext {
    pub freqs: Vec<f64>,
    pub measured_db: Vec<f64>,
    pub target_db: Vec<f64>,
    pub weights: Option<Vec<f64>>,
    pub normalization_level_db: f64,
    pub spectral_tilt_policy: String,
    pub spectral_tilt_slope_db_per_decade: f64,
    pub spectral_tilt_fit_r2: f64,
    pub residual_regularization: ResidualRegularization,
}

/// Inputs to [`calculate_eq_bands_fit`].
#[derive(Clone, Debug)]
pub struct OptimizerRequest<'a> {
    pub freqs: &'a [f64],
    pub measured_db: &'a [f64],
    pub target_db: &'a [f64],
    pub spectral_repeatability: Option<&'a [f64]>,
    pub spectral_uncertainty_db: Option<&'a [f64]>,
    pub phonetic_coverage: Option<f64>,
    pub voiced_window_ratio: f64,
    pub analysis_confidence: Option<f64>,
    pub global_snr_db: Option<f64>,
    pub spectral_snr_db: Option<&'a [f64]>,
    pub noise_reference_source: &'a str,
    pub noise_reference_quality: f64,
    pub noise_reference_status: &'a str,
    pub noise_reference_reasons: Vec<String>,
    pub target_profile: &'a str,
    pub used_spectrum_fallback: bool,
    pub smoothing_strength: &'a str,
    pub tilt_policy: &'a str,
    pub sample_rate: f64,
}

/// Full result returned by [`calculate_eq_bands_fit`].
#[derive(Clone, Debug, PartialEq)]
pub struct OptimizerResult {
    pub band_gains: Vec<f64>,
    pub band_qs: Vec<f64>,
    pub band_freqs: Vec<f64>,
    pub band_confidences: Vec<f64>,
    pub pre_abstention_band_gains: Vec<f64>,
    pub band_snr_db: Vec<f64>,
    pub band_snr_available: Vec<bool>,
    pub noise_referenced_snr_db: Option<f64>,
    pub analysis_confidence: f64,
    pub eq_confidence: f64,
    pub capture_confidence: f64,
    pub validation_confidence: f64,
    pub low_confidence_active_bands: usize,
    pub active_band_count: usize,
    pub recommendation_status: String,
    pub apply_recommended: bool,
    pub abstention_reasons: Vec<String>,
    pub recommendation_reasons: Vec<String>,
    pub snr_reference_available: bool,
    pub noise_reference_source: String,
    pub noise_reference_quality: f64,
    pub noise_reference_status: String,
    pub noise_reference_reasons: Vec<String>,
    pub noise_reference_boost_cap_db: f64,
    pub q_upper_bounds: Vec<f64>,
    pub local_abstained_band_indices: Vec<usize>,
    pub spectral_uncertainty_available: bool,
    pub phonetic_coverage: Option<f64>,
    pub spectral_tilt_policy: String,
    pub spectral_tilt_slope_db_per_decade: f64,
    pub spectral_tilt_fit_r2: f64,
    pub nonlinear_solver_success: bool,
    pub constraint_solver_success: bool,
    pub max_adjacent_gain_difference_db: f64,
    pub max_adjacent_gain_slope_db_per_octave: f64,
    pub validation_before_error_db: f64,
    pub validation_after_error_db: f64,
    pub validation_gain_scale: f64,
    pub target_profile: String,
    pub smoothing_strength: String,
    pub residual_regularization: ResidualRegularization,
    pub used_spectrum_fallback: bool,
    pub eq_quality: EqQualityMetrics,
    pub fit_context: FitContext,
}

fn debug_log_if_enabled(message: &str) {
    let enabled = std::env::var("AUDIOFORGE_DEBUG")
        .map(|v| {
            matches!(
                v.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "on"
            )
        })
        .unwrap_or(false);
    if enabled {
        eprintln!("{message}");
    }
}

fn max_abs(values: &[f64]) -> f64 {
    let mut best = 0.0_f64;
    for &v in values {
        if v.is_nan() {
            return f64::NAN;
        }
        let a = v.abs();
        if a > best {
            best = a;
        }
    }
    best
}

fn min_slice(values: &[f64]) -> f64 {
    let mut best = f64::INFINITY;
    for &v in values {
        if v.is_nan() {
            return f64::NAN;
        }
        if v < best {
            best = v;
        }
    }
    best
}

fn max_slice(values: &[f64]) -> f64 {
    let mut best = f64::NEG_INFINITY;
    for &v in values {
        if v.is_nan() {
            return f64::NAN;
        }
        if v > best {
            best = v;
        }
    }
    best
}

/// Validate that `value` is finite and within `[0, 1]`.
pub fn validated_unit_interval(value: f64, label: &str) -> Result<f64, String> {
    if !value.is_finite() || !(0.0..=1.0).contains(&value) {
        return Err(format!("{label} must be a finite number in [0, 1]"));
    }
    Ok(value)
}

/// Gain-only residual vector for Stage 1 of the Auto-EQ optimizer.
#[allow(clippy::too_many_arguments)]
pub fn gain_only_residuals(
    gains: &[f64],
    dense_freqs: &[f64],
    measured_dense_db: &[f64],
    target_dense_db: &[f64],
    center_freqs: &[f64],
    fixed_qs: &[f64],
    weights: &[f64],
    sample_rate: f64,
) -> Result<Vec<f64>, String> {
    let eq_response = predict_eq_response(
        dense_freqs,
        gains,
        fixed_qs,
        center_freqs,
        None,
        None,
        None,
        sample_rate,
    )?;
    let grid_scale = 256.0 / dense_freqs.len().max(1) as f64;
    Ok((0..dense_freqs.len())
        .map(|i| {
            let error = target_dense_db[i] - (measured_dense_db[i] + eq_response[i]);
            (weights[i] * grid_scale).sqrt() * error
        })
        .collect())
}

/// Quadrature-weighted gain curvature on a log2-frequency grid.
pub fn log_frequency_gain_curvature(gains: &[f64], centers_hz: &[f64]) -> Vec<f64> {
    if gains.len() < 3 || centers_hz.len() != gains.len() {
        return Vec::new();
    }
    let log_centers: Vec<f64> = centers_hz
        .iter()
        .map(|&f| {
            let safe = if f.is_nan() { f64::NAN } else { f.max(1e-6) };
            safe.log2()
        })
        .collect();
    let spacing: Vec<f64> = log_centers
        .windows(2)
        .map(|w| {
            let d = w[1] - w[0];
            if d.is_nan() {
                f64::NAN
            } else {
                d.max(1e-6)
            }
        })
        .collect();
    let slopes: Vec<f64> = gains
        .windows(2)
        .zip(spacing.iter())
        .map(|(g, &s)| (g[1] - g[0]) / s)
        .collect();
    let local_span: Vec<f64> = spacing.windows(2).map(|w| 0.5 * (w[0] + w[1])).collect();
    let total_span = numpy_sum(&local_span);
    let denom = if total_span.is_nan() {
        f64::NAN
    } else {
        total_span.max(1e-6)
    };
    slopes
        .windows(2)
        .zip(local_span.iter())
        .map(|(sl, &ls)| {
            let curv = (sl[1] - sl[0]) / ls;
            curv * (ls / denom).sqrt()
        })
        .collect()
}

/// Per-pair adjacent gain difference limits bounded by slope per octave.
pub fn adjacent_gain_limits(centers_hz: &[f64]) -> Vec<f64> {
    let log_centers: Vec<f64> = centers_hz
        .iter()
        .map(|&f| {
            let safe = if f.is_nan() { f64::NAN } else { f.max(1e-6) };
            safe.log2()
        })
        .collect();
    log_centers
        .windows(2)
        .map(|w| {
            let d = w[1] - w[0];
            let oct = if d.is_nan() { f64::NAN } else { d.max(1e-6) };
            let slope_lim = MAX_GAIN_SLOPE_DB_PER_OCTAVE * oct;
            if slope_lim.is_nan() {
                f64::NAN
            } else {
                MAX_ADJ_GAIN_DIFF_DB.min(slope_lim)
            }
        })
        .collect()
}

/// Joint gain + Q + center residual vector for Stage 2 of the Auto-EQ optimizer.
#[allow(clippy::too_many_arguments)]
pub fn joint_gain_q_residuals(
    params: &[f64],
    dense_freqs: &[f64],
    measured_dense_db: &[f64],
    target_dense_db: &[f64],
    base_centers_hz: &[f64],
    weights: &[f64],
    q_prior: &[f64],
    sample_rate: f64,
) -> Result<Vec<f64>, String> {
    if params.len() != 3 * NUM_EQ_BANDS || base_centers_hz.len() != NUM_EQ_BANDS {
        return Err(format!(
            "joint residual parameter vector must have length {} matching base_centers_hz ({})",
            3 * NUM_EQ_BANDS,
            NUM_EQ_BANDS
        ));
    }
    let gains = &params[..NUM_EQ_BANDS];
    let qs = &params[NUM_EQ_BANDS..2 * NUM_EQ_BANDS];
    let centers_hz = &params[2 * NUM_EQ_BANDS..];

    let eq_response = predict_eq_response(
        dense_freqs,
        gains,
        qs,
        centers_hz,
        None,
        None,
        None,
        sample_rate,
    )?;

    let grid_scale = 256.0 / dense_freqs.len().max(1) as f64;
    let mut out = Vec::with_capacity(
        dense_freqs.len()
            + qs.len()
            + gains.len().saturating_sub(2)
            + centers_hz.len()
            + gains.len(),
    );

    for i in 0..dense_freqs.len() {
        let error = target_dense_db[i] - (measured_dense_db[i] + eq_response[i]);
        out.push((weights[i] * grid_scale).sqrt() * error);
    }

    let sqrt_lq = LAMBDA_Q.sqrt();
    for (&q, &qp) in qs.iter().zip(q_prior.iter()) {
        out.push(sqrt_lq * (q / qp).ln());
    }

    let sqrt_lg = LAMBDA_G.sqrt();
    for curv in log_frequency_gain_curvature(gains, centers_hz) {
        out.push(sqrt_lg * curv);
    }

    let sqrt_lc = LAMBDA_CENTER.sqrt();
    for (&fc, &base_fc) in centers_hz.iter().zip(base_centers_hz.iter()) {
        out.push(sqrt_lc * (fc / base_fc).ln());
    }

    let sqrt_lcoup = LAMBDA_COUPLING.sqrt();
    let limits = adjacent_gain_limits(centers_hz);
    for (g_pair, &lim) in gains.windows(2).zip(limits.iter()) {
        let excess = ((g_pair[1] - g_pair[0]).abs() - lim).max(0.0);
        out.push(sqrt_lcoup * excess);
    }

    let log_centers: Vec<f64> = centers_hz
        .iter()
        .map(|&f| {
            let safe = if f.is_nan() { f64::NAN } else { f.max(1e-6) };
            safe.log10()
        })
        .collect();
    let mean_log = numpy_mean(&log_centers);
    let centered: Vec<f64> = log_centers.iter().map(|&lc| lc - mean_log).collect();
    let sq: Vec<f64> = centered.iter().map(|&c| c * c).collect();
    let denom = numpy_sum(&sq);
    let tilt_slope = if denom > 0.0 {
        let mut dot = 0.0;
        for (&c, &g) in centered.iter().zip(gains.iter()) {
            dot += c * g;
        }
        dot / denom
    } else {
        0.0
    };
    out.push(LAMBDA_TILT.sqrt() * tilt_slope);

    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn fill_joint_gain_q_residuals(
    gains: &[f64],
    qs: &[f64],
    centers_hz: &[f64],
    measured_dense_db: &[f64],
    target_dense_db: &[f64],
    base_centers_hz: &[f64],
    sqrt_weighted_scale: &[f64],
    q_prior: &[f64],
    eq_response: &[f64],
    out: &mut [f64],
) {
    let nf = eq_response.len();
    for i in 0..nf {
        let error = target_dense_db[i] - (measured_dense_db[i] + eq_response[i]);
        out[i] = sqrt_weighted_scale[i] * error;
    }
    let mut pos = nf;

    let sqrt_lq = LAMBDA_Q.sqrt();
    for (&q, &qp) in qs.iter().zip(q_prior.iter()) {
        out[pos] = sqrt_lq * (q / qp).ln();
        pos += 1;
    }

    let sqrt_lg = LAMBDA_G.sqrt();
    let mut log2_centers = [0.0_f64; NUM_EQ_BANDS];
    for (i, &f) in centers_hz.iter().enumerate() {
        log2_centers[i] = if f.is_nan() { f64::NAN } else { f.max(1e-6) }.log2();
    }
    let mut spacing = [0.0_f64; NUM_EQ_BANDS - 1];
    let mut slopes = [0.0_f64; NUM_EQ_BANDS - 1];
    for i in 0..(NUM_EQ_BANDS - 1) {
        let d = log2_centers[i + 1] - log2_centers[i];
        let s = if d.is_nan() { f64::NAN } else { d.max(1e-6) };
        spacing[i] = s;
        slopes[i] = (gains[i + 1] - gains[i]) / s;
    }
    let mut local_span = [0.0_f64; NUM_EQ_BANDS - 2];
    let mut total_span = 0.0_f64;
    for i in 0..(NUM_EQ_BANDS - 2) {
        let ls = 0.5 * (spacing[i] + spacing[i + 1]);
        local_span[i] = ls;
        total_span += ls;
    }
    let span_denom = if total_span.is_nan() {
        f64::NAN
    } else {
        total_span.max(1e-6)
    };
    for i in 0..(NUM_EQ_BANDS - 2) {
        let curv = (slopes[i + 1] - slopes[i]) / local_span[i];
        out[pos] = sqrt_lg * curv * (local_span[i] / span_denom).sqrt();
        pos += 1;
    }

    let sqrt_lc = LAMBDA_CENTER.sqrt();
    for (&fc, &base_fc) in centers_hz.iter().zip(base_centers_hz.iter()) {
        out[pos] = sqrt_lc * (fc / base_fc).ln();
        pos += 1;
    }

    let sqrt_lcoup = LAMBDA_COUPLING.sqrt();
    for i in 0..(NUM_EQ_BANDS - 1) {
        let slope_lim = MAX_GAIN_SLOPE_DB_PER_OCTAVE * spacing[i];
        let lim = if slope_lim.is_nan() {
            f64::NAN
        } else {
            MAX_ADJ_GAIN_DIFF_DB.min(slope_lim)
        };
        let excess = ((gains[i + 1] - gains[i]).abs() - lim).max(0.0);
        out[pos] = sqrt_lcoup * excess;
        pos += 1;
    }

    let mut log10_centers = [0.0_f64; NUM_EQ_BANDS];
    let mut sum_log = 0.0_f64;
    for (i, &f) in centers_hz.iter().enumerate() {
        let lc = if f.is_nan() { f64::NAN } else { f.max(1e-6) }.log10();
        log10_centers[i] = lc;
        sum_log += lc;
    }
    let mean_log = sum_log / NUM_EQ_BANDS as f64;
    let mut denom = 0.0_f64;
    let mut dot = 0.0_f64;
    for i in 0..NUM_EQ_BANDS {
        let c = log10_centers[i] - mean_log;
        denom += c * c;
        dot += c * gains[i];
    }
    let tilt_slope = if denom > 0.0 { dot / denom } else { 0.0 };
    out[pos] = LAMBDA_TILT.sqrt() * tilt_slope;
}

/// Per-band confidence score combining residual support, coverage, SNR, and repeatability.
#[allow(clippy::too_many_arguments)]
pub fn band_confidence(
    dense_freqs: &[f64],
    centers_hz: &[f64],
    residual_db: &[f64],
    band_snr_db: &[f64],
    voiced_window_ratio: f64,
    repeatability_dense: Option<&[f64]>,
    active_gains: Option<&[f64]>,
    snr_available: bool,
    phonetic_coverage: Option<f64>,
) -> Vec<f64> {
    let snr_reliability = if snr_available {
        snr_reliability_weight_slice(band_snr_db)
    } else {
        Vec::new()
    };
    let r_left = residual_db.first().copied().unwrap_or(f64::NAN);
    let r_right = residual_db.last().copied().unwrap_or(f64::NAN);
    let coverage = match phonetic_coverage {
        Some(pc) => np_clip_nan(pc, 0.0, 1.0),
        None => np_clip_nan(voiced_window_ratio / 0.55, 0.0, 1.0),
    };
    let rep_bounds = repeatability_dense
        .filter(|rep| !rep.is_empty())
        .map(|rep| (rep, rep[0], rep[rep.len() - 1]));

    let mut out = Vec::with_capacity(centers_hz.len());
    for (i, &fc) in centers_hz.iter().enumerate() {
        let res_at_center = np_interp_scalar(fc, dense_freqs, residual_db, r_left, r_right).abs();
        let active = match active_gains {
            None => res_at_center >= 0.75,
            Some(gains) => gains[i].abs() >= 0.25,
        };
        let correction_support = if active {
            np_clip_nan(res_at_center / 2.0, 0.55, 1.0)
        } else {
            0.55
        };
        let mut conf = 0.25 * correction_support + 0.15 * coverage;
        let mut evidence_weight = 0.40;
        if snr_available {
            conf += 0.25 * snr_reliability[i];
            evidence_weight += 0.25;
        }
        if let Some((rep, left, right)) = rep_bounds {
            let rep_val = np_interp_scalar(fc, dense_freqs, rep, left, right);
            conf += 0.35 * rep_val;
            evidence_weight += 0.35;
        }
        out.push(np_clip_nan(conf / evidence_weight, 0.0, 1.0));
    }
    out
}

fn gains_within_adjacent_limits(gains: &[f64], limits: &[f64], tol: f64) -> bool {
    gains
        .windows(2)
        .zip(limits.iter())
        .all(|(g, &lim)| (g[1] - g[0]).abs() <= lim + tol)
}

#[allow(clippy::too_many_arguments)]
fn constrained_refinement_residuals(
    candidate: &[f64],
    dense_freqs: &[f64],
    measured_dense_db: &[f64],
    target_dense_db: &[f64],
    qs: &[f64],
    centers_hz: &[f64],
    sqrt_weights: &[f64],
    centered_log_centers: &[f64],
    denominator: f64,
    sample_rate: f64,
) -> Result<Vec<f64>, String> {
    let response = predict_eq_response(
        dense_freqs,
        candidate,
        qs,
        centers_hz,
        None,
        None,
        None,
        sample_rate,
    )?;
    let curvature = log_frequency_gain_curvature(candidate, centers_hz);
    let tilt = if denominator > 0.0 {
        let mut dot = 0.0;
        for (&c, &g) in centered_log_centers.iter().zip(candidate.iter()) {
            dot += c * g;
        }
        dot / denominator
    } else {
        0.0
    };
    let mut out = Vec::with_capacity(dense_freqs.len() + curvature.len() + 1);
    for i in 0..dense_freqs.len() {
        let error = target_dense_db[i] - (measured_dense_db[i] + response[i]);
        out.push(sqrt_weights[i] * error);
    }
    let sqrt_lg = LAMBDA_G.sqrt();
    for c in curvature {
        out.push(sqrt_lg * c);
    }
    out.push(LAMBDA_TILT.sqrt() * tilt);
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn fill_constrained_refinement_residuals(
    candidate: &[f64],
    measured_dense_db: &[f64],
    target_dense_db: &[f64],
    centers_hz: &[f64],
    sqrt_weights: &[f64],
    centered_log_centers: &[f64],
    denominator: f64,
    response: &[f64],
    out: &mut [f64],
) {
    let nf = response.len();
    for i in 0..nf {
        let error = target_dense_db[i] - (measured_dense_db[i] + response[i]);
        out[i] = sqrt_weights[i] * error;
    }
    let curvature = log_frequency_gain_curvature(candidate, centers_hz);
    let sqrt_lg = LAMBDA_G.sqrt();
    let mut pos = nf;
    for c in curvature {
        out[pos] = sqrt_lg * c;
        pos += 1;
    }
    let tilt = if denominator > 0.0 {
        let mut dot = 0.0;
        for (&c, &g) in centered_log_centers.iter().zip(candidate.iter()) {
            dot += c * g;
        }
        dot / denominator
    } else {
        0.0
    };
    out[pos] = LAMBDA_TILT.sqrt() * tilt;
}

/// Re-optimize gains symmetrically inside box and adjacent-slope bounds.
#[allow(clippy::too_many_arguments)]
pub fn constrained_gain_refinement<C>(
    gains: &[f64],
    dense_freqs: &[f64],
    measured_dense_db: &[f64],
    target_dense_db: &[f64],
    qs: &[f64],
    centers_hz: &[f64],
    weights: &[f64],
    gain_lower: Option<&[f64]>,
    gain_upper: Option<&[f64]>,
    check_cancel: C,
    sample_rate: f64,
) -> Result<(Vec<f64>, bool), OptimizerError>
where
    C: FnMut() -> Result<(), OptimizerError>,
{
    let mut ws = EqResponseWorkspace::new(dense_freqs, sample_rate, gains.len());
    let mut resp_buf = vec![0.0_f64; dense_freqs.len()];
    constrained_gain_refinement_with_ws(
        gains,
        measured_dense_db,
        target_dense_db,
        qs,
        centers_hz,
        weights,
        gain_lower,
        gain_upper,
        check_cancel,
        &mut ws,
        &mut resp_buf,
    )
}

#[allow(clippy::too_many_arguments)]
fn constrained_gain_refinement_with_ws<C>(
    gains: &[f64],
    measured_dense_db: &[f64],
    target_dense_db: &[f64],
    qs: &[f64],
    centers_hz: &[f64],
    weights: &[f64],
    gain_lower: Option<&[f64]>,
    gain_upper: Option<&[f64]>,
    mut check_cancel: C,
    ws: &mut EqResponseWorkspace,
    resp_buf: &mut [f64],
) -> Result<(Vec<f64>, bool), OptimizerError>
where
    C: FnMut() -> Result<(), OptimizerError>,
{
    let adjacent_limits = adjacent_gain_limits(centers_hz);
    let default_lower = vec![GAIN_MIN_DB; gains.len()];
    let default_upper = vec![GAIN_MAX_DB; gains.len()];
    let lower = gain_lower.unwrap_or(&default_lower);
    let upper = gain_upper.unwrap_or(&default_upper);

    let gains_clipped: Vec<f64> = gains
        .iter()
        .zip(lower.iter().zip(upper.iter()))
        .map(|(&g, (&lo, &hi))| np_clip_nan(g, lo, hi))
        .collect();

    let log_centers: Vec<f64> = centers_hz
        .iter()
        .map(|&f| {
            let safe = if f.is_nan() { f64::NAN } else { f.max(1e-6) };
            safe.log10()
        })
        .collect();
    let mean_log = numpy_mean(&log_centers);
    let centered_log_centers: Vec<f64> = log_centers.iter().map(|&lc| lc - mean_log).collect();
    let sq: Vec<f64> = centered_log_centers.iter().map(|&c| c * c).collect();
    let denominator = numpy_sum(&sq);
    let sqrt_weights: Vec<f64> = weights.iter().map(|&w| w.sqrt()).collect();

    let adjacent_slack_limit: Vec<f64> = adjacent_limits
        .iter()
        .map(|&lim| lim - CONSTRAINT_MARGIN)
        .collect();

    let (proj_x, proj_ok) = project_gains(
        &gains_clipped,
        lower,
        upper,
        &adjacent_slack_limit,
        FEASIBILITY_TOLERANCE,
    )
    .map_err(OptimizerError::InvalidInput)?;
    if lower.iter().zip(upper.iter()).any(|(&l, &u)| u > l) {
        check_cancel()?;
    }

    let projected = if proj_ok
        && proj_x.iter().all(|v| v.is_finite())
        && gains_within_adjacent_limits(&proj_x, &adjacent_limits, ADJACENCY_CHECK_EPS)
    {
        proj_x
    } else {
        vec![0.0; gains.len()]
    };

    let m = ws.freq_len() + gains.len().saturating_sub(2) + 1;
    let ws_ref = RefCell::new(ws);
    let resp_ref = RefCell::new(resp_buf);
    let result = refine_gains_detailed_with_col_eval(
        |candidate| {
            let mut ws_b = ws_ref.borrow_mut();
            let mut rb = resp_ref.borrow_mut();
            ws_b.eval_legacy_full_into(candidate, qs, centers_hz, &mut rb);
            let mut out = vec![0.0_f64; m];
            fill_constrained_refinement_residuals(
                candidate,
                measured_dense_db,
                target_dense_db,
                centers_hz,
                &sqrt_weights,
                &centered_log_centers,
                denominator,
                &rb,
                &mut out,
            );
            Ok(out)
        },
        |accepted| {
            ws_ref
                .borrow_mut()
                .set_baseline_legacy(accepted, qs, centers_hz);
        },
        |band_idx, candidate, out| {
            let ws_b = ws_ref.borrow();
            let mut rb = resp_ref.borrow_mut();
            ws_b.eval_single_band_perturbed(
                band_idx,
                candidate[band_idx],
                qs[band_idx],
                centers_hz[band_idx],
                &mut rb,
            );
            fill_constrained_refinement_residuals(
                candidate,
                measured_dense_db,
                target_dense_db,
                centers_hz,
                &sqrt_weights,
                &centered_log_centers,
                denominator,
                &rb,
                out,
            );
            Ok(())
        },
        &projected,
        lower,
        upper,
        &adjacent_slack_limit,
        1e-8,
        120,
        1e-5,
        |_| check_cancel(),
    );

    let (refined_x, refined_ok, _iters, _cost) = match result {
        Ok(val) => val,
        Err(FitError::InvalidInput(msg)) => return Err(OptimizerError::InvalidInput(msg)),
        Err(FitError::Callback(Some(err))) => return Err(err),
        Err(FitError::Callback(None)) => {
            return Err(OptimizerError::InvalidInput(
                "residual length changed between calls".to_string(),
            ));
        }
    };

    if refined_ok
        && refined_x.iter().all(|v| v.is_finite())
        && gains_within_adjacent_limits(&refined_x, &adjacent_limits, ADJACENCY_CHECK_EPS)
    {
        return Ok((refined_x, true));
    }
    Ok((projected, false))
}

/// Apply confidence- and low-frequency-based Q upper bounds for Stage 2.
pub fn confidence_q_upper_bounds(
    q_upper: &[f64],
    gains: &[f64],
    centers_hz: &[f64],
    confidence: Option<&[f64]>,
) -> Vec<f64> {
    let mut bounded = q_upper.to_vec();
    for (i, &gain) in gains.iter().enumerate().take(bounded.len()) {
        if gain.abs() < 0.25 {
            continue;
        }
        match confidence {
            None => {
                bounded[i] = bounded[i].min(UNKNOWN_EVIDENCE_Q_MAX);
            }
            Some(conf_slice) => {
                let conf = np_clip_nan(conf_slice[i], 0.0, 1.0);
                bounded[i] = bounded[i].min(1.0 + conf * 3.2);
            }
        }
        if centers_hz[i] < 250.0 {
            bounded[i] = bounded[i].min(if gain > 0.0 { 1.8 } else { 2.2 });
        }
    }
    for i in 1..bounded.len() {
        if gains[i - 1] > 2.0 && gains[i] > 2.0 {
            let octave_gap = (centers_hz[i] / centers_hz[i - 1]).log2().abs();
            if octave_gap < 0.45 {
                bounded[i - 1] = bounded[i - 1].min(2.5);
                bounded[i] = bounded[i].min(2.5);
            }
        }
    }
    bounded
}

/// Bounded validation confidence score derived from error reduction and gain scale.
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

/// Truncated Gaussian smoothing in log2-frequency space.
///
/// Uses a precomputed symmetric 1D kernel fast path on uniform log2 grids
/// (truncated at `|d| <= 8.5 * width`, where `exp(-0.5 * d^2) < f64::EPSILON`)
/// and a truncated sliding-window fallback for non-uniform grids.
pub fn smooth_log_frequency_values(freqs: &[f64], values: &[f64], width_octaves: f64) -> Vec<f64> {
    let n = values.len();
    if n == 0 || freqs.len() != n {
        return values.to_vec();
    }
    if n == 1 {
        return values.to_vec();
    }

    let width = width_octaves.max(1e-3);
    let cutoff = 8.5 * width;
    let inv_width = 1.0 / width;
    let log_freqs: Vec<f64> = freqs
        .iter()
        .map(|&f| {
            let safe = if f.is_nan() { f64::NAN } else { f.max(20.0) };
            safe.log2()
        })
        .collect();

    let all_finite = log_freqs.iter().all(|v| v.is_finite());
    if all_finite {
        let step = log_freqs[1] - log_freqs[0];
        let uniform = step > 0.0
            && log_freqs
                .windows(2)
                .all(|w| ((w[1] - w[0]) - step).abs() <= 1.0e-9 * step.max(1.0));
        if uniform {
            let half_radius = ((cutoff / step).ceil() as usize).min(n - 1);
            let kernel: Vec<f64> = (0..=half_radius)
                .map(|offset| {
                    let d = (offset as f64 * step) * inv_width;
                    (-0.5 * d * d).exp()
                })
                .collect();
            let mut smoothed = Vec::with_capacity(n);
            for index in 0..n {
                let lo = index.saturating_sub(half_radius);
                let hi = (index + half_radius).min(n - 1);
                let mut weight_sum = 0.0_f64;
                let mut weighted_sum = 0.0_f64;
                for j in lo..=hi {
                    let w = kernel[index.abs_diff(j)];
                    weight_sum += w;
                    weighted_sum += w * values[j];
                }
                if weight_sum <= 0.0 {
                    smoothed.push(values[index]);
                } else {
                    smoothed.push(weighted_sum / weight_sum);
                }
            }
            return smoothed;
        }

        let monotonic = log_freqs.windows(2).all(|w| w[1] >= w[0]);
        if monotonic {
            let mut smoothed = Vec::with_capacity(n);
            let mut lo = 0usize;
            let mut hi = 0usize;
            for (index, &center) in log_freqs.iter().enumerate() {
                while lo < n && center - log_freqs[lo] > cutoff {
                    lo += 1;
                }
                if hi < lo {
                    hi = lo;
                }
                while hi < n && log_freqs[hi] - center <= cutoff {
                    hi += 1;
                }
                let mut weight_sum = 0.0_f64;
                let mut weighted_sum = 0.0_f64;
                for j in lo..hi {
                    let d = (log_freqs[j] - center) * inv_width;
                    let w = (-0.5 * d * d).exp();
                    weight_sum += w;
                    weighted_sum += w * values[j];
                }
                if weight_sum <= 0.0 {
                    smoothed.push(values[index]);
                } else {
                    smoothed.push(weighted_sum / weight_sum);
                }
            }
            return smoothed;
        }
    }

    // Fallback for unsorted or NaN-containing frequency grids.
    let mut smoothed = Vec::with_capacity(n);
    for (index, &center) in log_freqs.iter().enumerate() {
        let mut weight_sum = 0.0_f64;
        let mut weighted_sum = 0.0_f64;
        for (&lf, &v) in log_freqs.iter().zip(values.iter()) {
            let diff = lf - center;
            if diff.abs() > cutoff {
                continue;
            }
            let d = diff * inv_width;
            let w = (-0.5 * d * d).exp();
            weight_sum += w;
            weighted_sum += w * v;
        }
        if weight_sum <= 0.0 {
            smoothed.push(values[index]);
        } else {
            smoothed.push(weighted_sum / weight_sum);
        }
    }
    smoothed
}

/// Regularize correction residual with medium/broad log-frequency smoothing.
pub fn regularize_correction_residual(
    dense_freqs: &[f64],
    residual_db: &[f64],
    smoothing_strength: &str,
) -> (Vec<f64>, ResidualRegularization) {
    let normalized = if smoothing_strength.trim().is_empty() {
        "conservative".to_string()
    } else {
        smoothing_strength.trim().to_ascii_lowercase()
    };
    let strength = match normalized.as_str() {
        "off" | "balanced" | "conservative" | "broad" => normalized,
        _ => "conservative".to_string(),
    };
    let max_requested = max_abs(residual_db);
    if strength == "off" {
        return (
            residual_db.to_vec(),
            ResidualRegularization {
                smoothing_strength: "off".to_string(),
                max_requested_correction_db: max_requested,
                max_regularized_correction_db: max_requested,
                max_narrow_residual_db: 0.0,
            },
        );
    }

    let medium = smooth_log_frequency_values(dense_freqs, residual_db, 0.16);
    let broad_width = match strength.as_str() {
        "conservative" => 0.40,
        "broad" => 0.55,
        _ => 0.28,
    };
    let broad = smooth_log_frequency_values(dense_freqs, residual_db, broad_width);
    let max_local_excursion = match strength.as_str() {
        "conservative" => 3.0,
        "broad" => 2.0,
        _ => 5.0,
    };
    let broad_blend = match strength.as_str() {
        "conservative" => 0.35,
        "broad" => 0.55,
        _ => 0.18,
    };

    let regularized: Vec<f64> = residual_db
        .iter()
        .zip(medium.iter().zip(broad.iter()))
        .map(|(&r, (&m, &b))| {
            let local = np_clip_nan(r - m, -max_local_excursion, max_local_excursion);
            let clamped = m + local;
            (1.0 - broad_blend) * clamped + broad_blend * b
        })
        .collect();
    let narrow_diff: Vec<f64> = residual_db
        .iter()
        .zip(broad.iter())
        .map(|(&r, &b)| r - b)
        .collect();
    let info = ResidualRegularization {
        smoothing_strength: strength,
        max_requested_correction_db: max_requested,
        max_regularized_correction_db: max_abs(&regularized),
        max_narrow_residual_db: max_abs(&narrow_diff),
    };
    (regularized, info)
}

/// Spectrum mean weighted uniformly per octave via the fixed dense log grid.
pub fn log_frequency_mean(freqs: &[f64], values: &[f64], low_hz: f64, high_hz: f64) -> f64 {
    if freqs.is_empty() {
        return 0.0;
    }
    let dense_freqs = build_dense_log_grid(freqs);
    let left = values.first().copied().unwrap_or(f64::NAN);
    let right = values.last().copied().unwrap_or(f64::NAN);
    let dense_values = np_interp(&dense_freqs, freqs, values, left, right);
    let voice_vals: Vec<f64> = dense_freqs
        .iter()
        .zip(dense_values.iter())
        .filter(|(&f, _)| f >= low_hz && f <= high_hz)
        .map(|(_, &v)| v)
        .collect();
    if voice_vals.is_empty() {
        numpy_mean(&dense_values)
    } else {
        numpy_mean(&voice_vals)
    }
}

/// Build the normalized dense log-frequency grid used by fitting and rescoring.
pub fn build_fit_context(
    freqs: &[f64],
    measured_db: &[f64],
    target_db: &[f64],
    tilt_policy: &str,
    smoothing_strength: &str,
    weights: Option<Vec<f64>>,
) -> Result<FitContext, String> {
    let voice_avg = log_frequency_mean(freqs, measured_db, 100.0, 8000.0);
    let measured_normalized: Vec<f64> = measured_db.iter().map(|&m| m - voice_avg).collect();
    let policy = if tilt_policy.trim().is_empty() {
        "voice_safe".to_string()
    } else {
        tilt_policy.trim().to_ascii_lowercase()
    };
    if policy != "preserve" && policy != "voice_safe" {
        return Err(format!("Unknown spectral tilt policy: {policy}"));
    }

    let (_tilt_component, tilt_slope, tilt_fit_r2) = spectral_tilt_fit(freqs, &measured_normalized);
    let dense_freqs = build_dense_log_grid(freqs);
    let m_left = measured_normalized.first().copied().unwrap_or(f64::NAN);
    let m_right = measured_normalized.last().copied().unwrap_or(f64::NAN);
    let measured_dense_db = np_interp(&dense_freqs, freqs, &measured_normalized, m_left, m_right);

    let t_left = target_db.first().copied().unwrap_or(f64::NAN);
    let t_right = target_db.last().copied().unwrap_or(f64::NAN);
    let mut target_dense_db = np_interp(&dense_freqs, freqs, target_db, t_left, t_right);
    if policy == "voice_safe" {
        for (t, &m) in target_dense_db.iter_mut().zip(measured_dense_db.iter()) {
            *t += m;
        }
    }

    let raw_residual: Vec<f64> = target_dense_db
        .iter()
        .zip(measured_dense_db.iter())
        .map(|(&t, &m)| t - m)
        .collect();
    let (reg_residual, residual_regularization) =
        regularize_correction_residual(&dense_freqs, &raw_residual, smoothing_strength);
    let final_target_dense_db: Vec<f64> = measured_dense_db
        .iter()
        .zip(reg_residual.iter())
        .map(|(&m, &r)| m + r)
        .collect();

    Ok(FitContext {
        freqs: dense_freqs,
        measured_db: measured_dense_db,
        target_db: final_target_dense_db,
        weights,
        normalization_level_db: voice_avg,
        spectral_tilt_policy: policy,
        spectral_tilt_slope_db_per_decade: tilt_slope,
        spectral_tilt_fit_r2: tilt_fit_r2,
        residual_regularization,
    })
}

/// Combine band, capture, and validation confidences into `(overall, eq, capture)`.
pub fn overall_confidence(
    band_confidences: &[f64],
    gains: &[f64],
    capture_confidence: Option<f64>,
    validation_confidence: f64,
) -> (f64, f64, f64) {
    let active: Vec<f64> = band_confidences
        .iter()
        .zip(gains.iter())
        .filter(|(_, &g)| g.abs() >= 0.25)
        .map(|(&c, _)| c)
        .collect();
    let eq_confidence = if active.is_empty() {
        numpy_mean(band_confidences)
    } else {
        numpy_mean(&active)
    };
    let capture_score = capture_confidence.unwrap_or(1.0);
    let overall = np_clip_nan(
        0.55 * eq_confidence + 0.25 * capture_score + 0.20 * validation_confidence,
        0.0,
        1.0,
    );
    (overall, eq_confidence, capture_score)
}

/// Uniformly attenuate the constrained solution until quality bounds and error improve.
#[allow(clippy::too_many_arguments)]
pub fn validate_and_attenuate_solution<C>(
    dense_freqs: &[f64],
    measured_dense_db: &[f64],
    target_dense_db: &[f64],
    gains: &[f64],
    qs: &[f64],
    centers_hz: &[f64],
    weights: &[f64],
    mut check_cancel: C,
    sample_rate: f64,
) -> Result<(Vec<f64>, f64, f64, f64, EqQualityMetrics), OptimizerError>
where
    C: FnMut() -> Result<(), OptimizerError>,
{
    let zero_gains = vec![0.0_f64; gains.len()];
    let before_error = weighted_target_error(
        dense_freqs,
        measured_dense_db,
        target_dense_db,
        &zero_gains,
        qs,
        centers_hz,
        Some(weights),
        sample_rate,
    )
    .map_err(OptimizerError::InvalidInput)?;

    let mut best_gains = gains.to_vec();
    let mut best_error = f64::INFINITY;
    let mut best_scale = 1.0;
    let mut best_metrics =
        evaluate_eq_quality(centers_hz, &best_gains, qs, sample_rate, None, None, None)
            .map_err(OptimizerError::InvalidInput)?;

    for scale in [1.0, 0.85, 0.70, 0.55, 0.40, 0.25] {
        check_cancel()?;
        let candidate: Vec<f64> = gains.iter().map(|&g| g * scale).collect();
        let metrics =
            evaluate_eq_quality(centers_hz, &candidate, qs, sample_rate, None, None, None)
                .map_err(OptimizerError::InvalidInput)?;
        let after_error = weighted_target_error(
            dense_freqs,
            measured_dense_db,
            target_dense_db,
            &candidate,
            qs,
            centers_hz,
            Some(weights),
            sample_rate,
        )
        .map_err(OptimizerError::InvalidInput)?;
        if after_error < best_error && metrics.risk_score() < 1.8 && metrics.safe_for_auto_eq() {
            best_error = after_error;
            best_gains = candidate.clone();
            best_scale = scale;
            best_metrics = metrics.clone();
        }
        if after_error <= before_error * 0.98
            && metrics.risk_score() < 1.0
            && metrics.safe_for_auto_eq()
        {
            return Ok((candidate, before_error, after_error, scale, metrics));
        }
    }

    if !best_error.is_finite() || best_error > before_error {
        let flat = vec![0.0_f64; gains.len()];
        let flat_metrics =
            evaluate_eq_quality(centers_hz, &flat, qs, sample_rate, None, None, None)
                .map_err(OptimizerError::InvalidInput)?;
        return Ok((flat, before_error, before_error, 0.0, flat_metrics));
    }

    Ok((
        best_gains,
        before_error,
        best_error,
        best_scale,
        best_metrics,
    ))
}

#[allow(clippy::type_complexity)]
fn validate_optimizer_request(
    req: &OptimizerRequest<'_>,
) -> Result<(String, f64, Option<f64>, Option<f64>, f64, Option<f64>), OptimizerError> {
    if !req.sample_rate.is_finite() || req.sample_rate <= 0.0 {
        return Err(OptimizerError::InvalidInput(
            "EQ analysis sample rate must be finite and positive".to_string(),
        ));
    }
    if req.measured_db.len() != req.freqs.len() {
        return Err(OptimizerError::InvalidInput(format!(
            "measured spectrum must be a one-dimensional numeric array matching shape ({},)",
            req.freqs.len()
        )));
    }
    if req.target_db.len() != req.freqs.len() {
        return Err(OptimizerError::InvalidInput(format!(
            "target spectrum must be a one-dimensional numeric array matching shape ({},)",
            req.freqs.len()
        )));
    }
    if req.freqs.len() < 3 {
        return Err(OptimizerError::InvalidInput(
            "frequency grid must contain at least three points".to_string(),
        ));
    }
    if req.freqs.iter().any(|&f| !f.is_finite() || f < 0.0)
        || req.freqs.windows(2).any(|w| w[1] <= w[0])
    {
        return Err(OptimizerError::InvalidInput(
            "frequency grid must be finite, non-negative, and strictly increasing".to_string(),
        ));
    }
    if req.measured_db.iter().any(|v| !v.is_finite()) {
        return Err(OptimizerError::InvalidInput(
            "measured spectrum must be finite".to_string(),
        ));
    }
    if req.target_db.iter().any(|v| !v.is_finite()) {
        return Err(OptimizerError::InvalidInput(
            "target spectrum must be finite".to_string(),
        ));
    }

    let voiced_window_ratio =
        validated_unit_interval(req.voiced_window_ratio, "voiced window ratio")
            .map_err(OptimizerError::InvalidInput)?;
    let analysis_confidence = req
        .analysis_confidence
        .map(|v| validated_unit_interval(v, "analysis confidence"))
        .transpose()
        .map_err(OptimizerError::InvalidInput)?;
    let phonetic_coverage = req
        .phonetic_coverage
        .map(|v| validated_unit_interval(v, "phonetic coverage"))
        .transpose()
        .map_err(OptimizerError::InvalidInput)?;
    let noise_reference_quality =
        validated_unit_interval(req.noise_reference_quality, "noise-reference quality")
            .map_err(OptimizerError::InvalidInput)?;

    let ref_status = if req.noise_reference_status.trim().is_empty() {
        "unavailable".to_string()
    } else {
        req.noise_reference_status.trim().to_ascii_lowercase()
    };
    if !matches!(
        ref_status.as_str(),
        "usable" | "questionable" | "invalid" | "unavailable"
    ) {
        return Err(OptimizerError::InvalidInput(format!(
            "unknown noise-reference status: {:?}",
            req.noise_reference_status
        )));
    }
    let global_snr_db = match req.global_snr_db {
        Some(v) if !v.is_finite() => {
            return Err(OptimizerError::InvalidInput(
                "global SNR must be finite when provided".to_string(),
            ));
        }
        other => other,
    };

    if let Some(rep) = req.spectral_repeatability {
        if rep.len() != req.freqs.len() {
            return Err(OptimizerError::InvalidInput(format!(
                "spectral repeatability must be a one-dimensional numeric array matching shape ({},)",
                req.freqs.len()
            )));
        }
        if rep.iter().any(|v| !v.is_finite()) {
            return Err(OptimizerError::InvalidInput(
                "spectral repeatability must be finite".to_string(),
            ));
        }
    }
    if let Some(unc) = req.spectral_uncertainty_db {
        if unc.len() != req.freqs.len() {
            return Err(OptimizerError::InvalidInput(format!(
                "spectral uncertainty must be a one-dimensional numeric array matching shape ({},)",
                req.freqs.len()
            )));
        }
        if unc.iter().any(|&v| v.is_nan() || v < 0.0) {
            return Err(OptimizerError::InvalidInput(
                "spectral uncertainty must be non-negative and may use +infinity only for unavailable evidence".to_string(),
            ));
        }
    }
    if let Some(snr) = req.spectral_snr_db {
        if snr.len() != req.freqs.len() {
            return Err(OptimizerError::InvalidInput(format!(
                "spectral SNR must be a one-dimensional numeric array matching shape ({},)",
                req.freqs.len()
            )));
        }
        if snr.iter().any(|v| v.is_infinite()) {
            return Err(OptimizerError::InvalidInput(
                "spectral SNR may contain finite values or NaN, not infinity".to_string(),
            ));
        }
    }

    Ok((
        ref_status,
        voiced_window_ratio,
        analysis_confidence,
        phonetic_coverage,
        noise_reference_quality,
        global_snr_db,
    ))
}

fn max_adjacent_stats(gains: &[f64], centers_hz: &[f64]) -> (f64, f64) {
    let mut max_diff = 0.0_f64;
    let mut max_slope = 0.0_f64;
    for (g_pair, c_pair) in gains.windows(2).zip(centers_hz.windows(2)) {
        let diff = (g_pair[1] - g_pair[0]).abs();
        let log_lo = if c_pair[0].is_nan() {
            f64::NAN
        } else {
            c_pair[0].max(1e-6).log2()
        };
        let log_hi = if c_pair[1].is_nan() {
            f64::NAN
        } else {
            c_pair[1].max(1e-6).log2()
        };
        let oct = (log_hi - log_lo).max(1e-6);
        let slope = diff / oct;
        if diff.is_nan() {
            max_diff = f64::NAN;
        } else if diff > max_diff {
            max_diff = diff;
        }
        if slope.is_nan() {
            max_slope = f64::NAN;
        } else if slope > max_slope {
            max_slope = slope;
        }
    }
    (max_diff, max_slope)
}

#[allow(clippy::too_many_arguments)]
fn finalize_optimizer_result(
    req: &OptimizerRequest<'_>,
    reference_status: String,
    reference_quality: f64,
    analysis_confidence: Option<f64>,
    phonetic_coverage: Option<f64>,
    global_snr_db: Option<f64>,
    fit_context: FitContext,
    band_snr_db: Vec<f64>,
    band_snr_available: Vec<bool>,
    snr_available: bool,
    dynamic_gain_upper: Vec<f64>,
    q_high: Vec<f64>,
    pre_abstention_gains: Vec<f64>,
    local_abstention_mask: Vec<bool>,
    band_confidences: Vec<f64>,
    optimal_qs: Vec<f64>,
    optimal_centers_hz: Vec<f64>,
    mut optimal_gains: Vec<f64>,
    before_error: f64,
    mut after_error: f64,
    mut validation_gain_scale: f64,
    mut quality_metrics: EqQualityMetrics,
    nonlinear_solver_success: bool,
    constraint_solver_success: bool,
    mut eval_quality: impl FnMut(
        &[f64],
        &[f64],
        &[f64],
        f64,
    ) -> Result<EqQualityMetrics, OptimizerError>,
) -> Result<OptimizerResult, OptimizerError> {
    let mut validation_conf =
        validation_confidence(before_error, after_error, validation_gain_scale);
    let (mut overall_confidence, mut eq_confidence, mut capture_confidence) = overall_confidence(
        &band_confidences,
        &optimal_gains,
        analysis_confidence,
        validation_conf,
    );

    let mut recommendation_status = "apply".to_string();
    let mut abstention_reasons: Vec<String> = Vec::new();
    let mut recommendation_reasons: Vec<String> = Vec::new();

    if req.used_spectrum_fallback {
        abstention_reasons.push("insufficient repeatable voiced windows".to_string());
    }
    if !constraint_solver_success && max_abs(&optimal_gains) < 0.25 {
        abstention_reasons.push("constrained gain solve produced no safe correction".to_string());
    }
    if validation_gain_scale <= 0.0 {
        abstention_reasons.push("no validated correction improved the target safely".to_string());
    }
    if analysis_confidence.is_some_and(|c| c < GLOBAL_CAPTURE_CONFIDENCE_THRESHOLD) {
        abstention_reasons.push("capture quality score is too low".to_string());
    }
    if snr_available {
        let non_nan: Vec<f64> = band_snr_db
            .iter()
            .copied()
            .filter(|v| !v.is_nan())
            .collect();
        if !non_nan.is_empty() && np_median(&non_nan) < 3.0 {
            abstention_reasons.push("noise-referenced SNR is too low".to_string());
        }
    }
    if reference_status == "invalid" || reference_quality < 0.30 {
        abstention_reasons.push("room-noise reference is invalid".to_string());
    }

    if !abstention_reasons.is_empty() {
        recommendation_status = "abstain".to_string();
        optimal_gains.fill(0.0);
        after_error = before_error;
        validation_gain_scale = 0.0;
        quality_metrics = eval_quality(
            &optimal_centers_hz,
            &optimal_gains,
            &optimal_qs,
            req.sample_rate,
        )?;
        validation_conf = validation_confidence(before_error, after_error, validation_gain_scale);
        let updated = self::overall_confidence(
            &band_confidences,
            &optimal_gains,
            analysis_confidence,
            validation_conf,
        );
        overall_confidence = updated.0;
        eq_confidence = updated.1;
        capture_confidence = updated.2;
    } else if overall_confidence < REDUCED_RECOMMENDATION_CONFIDENCE_THRESHOLD
        || validation_gain_scale < 0.70
        || reference_status == "questionable"
        || !nonlinear_solver_success
        || !constraint_solver_success
    {
        recommendation_status = "reduced".to_string();
        if overall_confidence < REDUCED_RECOMMENDATION_CONFIDENCE_THRESHOLD {
            recommendation_reasons
                .push("overall confidence is below full-strength threshold".to_string());
        }
        if validation_gain_scale < 0.70 {
            recommendation_reasons.push("validation reduced the fitted correction".to_string());
        }
        if reference_status == "questionable" {
            recommendation_reasons.push("room-noise reference is questionable".to_string());
        }
        if !nonlinear_solver_success {
            recommendation_reasons
                .push("nonlinear EQ solve used its bounded best estimate".to_string());
        }
        if !constraint_solver_success {
            recommendation_reasons
                .push("constrained gain solve used its feasible projection".to_string());
        }
    }

    // Keep `before_error` verbatim as computed by validation.

    let low_confidence_active_bands = local_abstention_mask.iter().filter(|&&m| m).count();
    let local_abstained_band_indices: Vec<usize> = local_abstention_mask
        .iter()
        .enumerate()
        .filter_map(|(i, &m)| m.then_some(i))
        .collect();
    let active_band_count = optimal_gains.iter().filter(|g| g.abs() >= 0.25).count();
    let (max_adj_diff, max_adj_slope) = max_adjacent_stats(&optimal_gains, &optimal_centers_hz);
    let apply_recommended = recommendation_status != "abstain";
    let noise_reference_boost_cap_db = max_slice(&dynamic_gain_upper);

    debug_log_if_enabled(&format!(
        "[EQ_CALC] Final gains: {:?}",
        optimal_gains
            .iter()
            .map(|g| (g * 100.0).round() / 100.0)
            .collect::<Vec<_>>()
    ));

    Ok(OptimizerResult {
        band_gains: optimal_gains,
        band_qs: optimal_qs,
        band_freqs: optimal_centers_hz,
        band_confidences,
        pre_abstention_band_gains: pre_abstention_gains,
        band_snr_db,
        band_snr_available,
        noise_referenced_snr_db: if snr_available { global_snr_db } else { None },
        analysis_confidence: overall_confidence,
        eq_confidence,
        capture_confidence,
        validation_confidence: validation_conf,
        low_confidence_active_bands,
        active_band_count,
        recommendation_status,
        apply_recommended,
        abstention_reasons,
        recommendation_reasons,
        snr_reference_available: snr_available,
        noise_reference_source: if snr_available {
            req.noise_reference_source.to_string()
        } else {
            "unavailable".to_string()
        },
        noise_reference_quality: reference_quality,
        noise_reference_status: reference_status,
        noise_reference_reasons: req.noise_reference_reasons.clone(),
        noise_reference_boost_cap_db,
        q_upper_bounds: q_high,
        local_abstained_band_indices,
        spectral_uncertainty_available: req.spectral_uncertainty_db.is_some(),
        phonetic_coverage: phonetic_coverage.map(|pc| np_clip_nan(pc, 0.0, 1.0)),
        spectral_tilt_policy: fit_context.spectral_tilt_policy.clone(),
        spectral_tilt_slope_db_per_decade: fit_context.spectral_tilt_slope_db_per_decade,
        spectral_tilt_fit_r2: fit_context.spectral_tilt_fit_r2,
        nonlinear_solver_success,
        constraint_solver_success,
        max_adjacent_gain_difference_db: max_adj_diff,
        max_adjacent_gain_slope_db_per_octave: max_adj_slope,
        validation_before_error_db: before_error,
        validation_after_error_db: after_error,
        validation_gain_scale,
        target_profile: req.target_profile.to_string(),
        smoothing_strength: fit_context
            .residual_regularization
            .smoothing_strength
            .clone(),
        residual_regularization: fit_context.residual_regularization.clone(),
        used_spectrum_fallback: req.used_spectrum_fallback,
        eq_quality: quality_metrics,
        fit_context,
    })
}

/// Core pure-Rust Auto-EQ optimizer pipeline.
pub fn calculate_eq_bands_fit<C>(
    req: &OptimizerRequest<'_>,
    mut check_cancel: C,
) -> Result<OptimizerResult, OptimizerError>
where
    C: FnMut() -> Result<(), OptimizerError>,
{
    check_cancel()?;
    let (
        reference_status,
        voiced_window_ratio,
        analysis_confidence,
        phonetic_coverage,
        reference_quality,
        global_snr_db,
    ) = validate_optimizer_request(req)?;

    debug_log_if_enabled(&format!(
        "[EQ_CALC] Measured spectrum range: [{:.1}, {:.1}] dB",
        min_slice(req.measured_db),
        max_slice(req.measured_db)
    ));
    debug_log_if_enabled(&format!(
        "[EQ_CALC] Target curve range: [{:.1}, {:.1}] dB",
        min_slice(req.target_db),
        max_slice(req.target_db)
    ));

    let mut fit = build_fit_context(
        req.freqs,
        req.measured_db,
        req.target_db,
        req.tilt_policy,
        req.smoothing_strength,
        None,
    )
    .map_err(OptimizerError::InvalidInput)?;

    let dense_freqs = fit.freqs.clone();
    let measured_dense_db = fit.measured_db.clone();
    let target_dense_db = fit.target_db.clone();
    let residual_dense: Vec<f64> = target_dense_db
        .iter()
        .zip(measured_dense_db.iter())
        .map(|(&t, &m)| t - m)
        .collect();

    let repeatability_dense = req.spectral_repeatability.map(|rep| {
        let clipped: Vec<f64> = rep.iter().map(|&v| np_clip_nan(v, 0.0, 1.0)).collect();
        let left = clipped.first().copied().unwrap_or(f64::NAN);
        let right = clipped.last().copied().unwrap_or(f64::NAN);
        np_interp(&dense_freqs, req.freqs, &clipped, left, right)
    });
    let spectral_snr_dense = req.spectral_snr_db.map(|snr| {
        let left = snr.first().copied().unwrap_or(f64::NAN);
        let right = snr.last().copied().unwrap_or(f64::NAN);
        np_interp(&dense_freqs, req.freqs, snr, left, right)
    });

    let center_selection_weights = voice_weights(&dense_freqs);
    let (base_centers_hz, q_initial) = select_dynamic_band_layout(
        &dense_freqs,
        &residual_dense,
        &center_selection_weights,
        req.sample_rate,
    );
    let band_snr_db = estimate_band_snr_db(
        &dense_freqs,
        spectral_snr_dense.as_deref(),
        &base_centers_hz,
    );
    let band_snr_available: Vec<bool> = band_snr_db.iter().map(|v| v.is_finite()).collect();
    let snr_available = band_snr_available.iter().any(|&a| a);
    let effective_band_snr_db: Vec<f64> = band_snr_db
        .iter()
        .zip(band_snr_available.iter())
        .map(|(&v, &avail)| if avail { v } else { SNR_MIN_DB })
        .collect();

    let measurement_metadata_available = req.spectral_repeatability.is_some()
        || req.spectral_uncertainty_db.is_some()
        || analysis_confidence.is_some()
        || phonetic_coverage.is_some();

    let preliminary_confidence = band_confidence(
        &dense_freqs,
        &base_centers_hz,
        &residual_dense,
        &effective_band_snr_db,
        voiced_window_ratio,
        repeatability_dense.as_deref(),
        None,
        snr_available,
        phonetic_coverage,
    );

    let mut dynamic_gain_upper = if snr_available {
        snr_aware_gain_upper_bounds(&effective_band_snr_db)
    } else {
        vec![GAIN_MAX_DB; NUM_EQ_BANDS]
    };
    if snr_available {
        for (ub, &avail) in dynamic_gain_upper.iter_mut().zip(band_snr_available.iter()) {
            if !avail {
                *ub = ub.min(UNKNOWN_EVIDENCE_MAX_BOOST_DB);
            }
        }
    }
    if reference_status == "invalid" {
        for ub in &mut dynamic_gain_upper {
            *ub = ub.min(0.0);
        }
    } else if reference_status == "questionable" {
        let cap = (2.0 * reference_quality).max(0.0);
        for ub in &mut dynamic_gain_upper {
            *ub = ub.min(cap);
        }
    } else if reference_quality < 0.75 {
        let cap = 1.5 + 3.0 * reference_quality;
        for ub in &mut dynamic_gain_upper {
            *ub = ub.min(cap);
        }
    }
    let mut dynamic_gain_lower = vec![GAIN_MIN_DB; NUM_EQ_BANDS];
    if measurement_metadata_available {
        for i in 0..NUM_EQ_BANDS {
            let pc = preliminary_confidence[i];
            let conf_ub = 0.35 + pc * pc * (GAIN_MAX_DB - 0.35);
            let conf_lb = -(1.0 + pc * (GAIN_MIN_DB.abs() - 1.0));
            dynamic_gain_upper[i] = dynamic_gain_upper[i].min(conf_ub);
            dynamic_gain_lower[i] = dynamic_gain_lower[i].max(conf_lb);
        }
    }
    if !snr_available {
        for ub in &mut dynamic_gain_upper {
            *ub = ub.min(UNKNOWN_EVIDENCE_MAX_BOOST_DB);
        }
    }

    let mut weights = voice_weights(&dense_freqs);
    if snr_available {
        let snr_scale =
            snr_weight_scale_dense(&dense_freqs, &base_centers_hz, &effective_band_snr_db);
        for (w, &s) in weights.iter_mut().zip(snr_scale.iter()) {
            *w *= s;
        }
    }
    fit.weights = Some(weights.clone());

    let m_left = measured_dense_db.first().copied().unwrap_or(f64::NAN);
    let m_right = measured_dense_db.last().copied().unwrap_or(f64::NAN);
    let t_left = target_dense_db.first().copied().unwrap_or(f64::NAN);
    let t_right = target_dense_db.last().copied().unwrap_or(f64::NAN);
    let measured_at_centers = np_interp(
        &base_centers_hz,
        &dense_freqs,
        &measured_dense_db,
        m_left,
        m_right,
    );
    let target_at_centers = np_interp(
        &base_centers_hz,
        &dense_freqs,
        &target_dense_db,
        t_left,
        t_right,
    );
    let gains_initial: Vec<f64> = (0..NUM_EQ_BANDS)
        .map(|i| {
            np_clip_nan(
                target_at_centers[i] - measured_at_centers[i],
                dynamic_gain_lower[i],
                dynamic_gain_upper[i],
            )
        })
        .collect();

    // Stage 1: gain-only solve with fixed Q prior (incremental single-band Jacobian).
    let mut ws = EqResponseWorkspace::new(&dense_freqs, req.sample_rate, NUM_EQ_BANDS);
    let mut resp_buf = vec![0.0_f64; dense_freqs.len()];
    let grid_scale = 256.0 / dense_freqs.len().max(1) as f64;
    let sqrt_weighted_scale: Vec<f64> = weights.iter().map(|&w| (w * grid_scale).sqrt()).collect();

    let stage1 = {
        let ws_ref = RefCell::new(&mut ws);
        let resp_ref = RefCell::new(&mut resp_buf);
        let cancel_ref = RefCell::new(&mut check_cancel);
        bounded_least_squares_with_col_eval(
            |candidate| {
                (cancel_ref.borrow_mut())()?;
                let mut ws_b = ws_ref.borrow_mut();
                let mut rb = resp_ref.borrow_mut();
                ws_b.eval_legacy_full_into(candidate, &q_initial, &base_centers_hz, &mut rb);
                let out = (0..dense_freqs.len())
                    .map(|i| {
                        let error = target_dense_db[i] - (measured_dense_db[i] + rb[i]);
                        sqrt_weighted_scale[i] * error
                    })
                    .collect();
                Ok(out)
            },
            |accepted| {
                ws_ref
                    .borrow_mut()
                    .set_baseline_legacy(accepted, &q_initial, &base_centers_hz);
            },
            |band_idx, candidate, out| {
                (cancel_ref.borrow_mut())()?;
                let ws_b = ws_ref.borrow();
                let mut rb = resp_ref.borrow_mut();
                ws_b.eval_single_band_perturbed(
                    band_idx,
                    candidate[band_idx],
                    q_initial[band_idx],
                    base_centers_hz[band_idx],
                    &mut rb,
                );
                for i in 0..dense_freqs.len() {
                    let error = target_dense_db[i] - (measured_dense_db[i] + rb[i]);
                    out[i] = sqrt_weighted_scale[i] * error;
                }
                Ok(())
            },
            &gains_initial,
            &dynamic_gain_lower,
            &dynamic_gain_upper,
            1e-6,
            1e-6,
            1e-6,
            Some(120),
            None,
        )
        .map_err(|err| match err {
            FitError::InvalidInput(msg) => OptimizerError::InvalidInput(msg),
            FitError::Callback(cb) => cb,
        })?
    };
    check_cancel()?;
    let gains_stage1 = stage1.x;

    // Stage 2: joint gains + Q + bounded center refinement (incremental single-band Jacobian).
    let (q_low, role_q_high) = q_bounds(&base_centers_hz);
    let q_high = confidence_q_upper_bounds(
        &role_q_high,
        &gains_stage1,
        &base_centers_hz,
        if measurement_metadata_available {
            Some(&preliminary_confidence)
        } else {
            None
        },
    );
    let (center_low, center_high) = center_bounds(&base_centers_hz, req.sample_rate);
    let q_prior: Vec<f64> = (0..NUM_EQ_BANDS)
        .map(|i| np_clip_nan(q_initial[i], q_low[i], q_high[i]))
        .collect();

    let mut params_initial = Vec::with_capacity(3 * NUM_EQ_BANDS);
    params_initial.extend_from_slice(&gains_stage1);
    params_initial.extend_from_slice(&q_prior);
    params_initial.extend_from_slice(&base_centers_hz);

    let mut params_lower = Vec::with_capacity(3 * NUM_EQ_BANDS);
    params_lower.extend_from_slice(&dynamic_gain_lower);
    params_lower.extend_from_slice(&q_low);
    params_lower.extend_from_slice(&center_low);

    let mut params_upper = Vec::with_capacity(3 * NUM_EQ_BANDS);
    params_upper.extend_from_slice(&dynamic_gain_upper);
    params_upper.extend_from_slice(&q_high);
    params_upper.extend_from_slice(&center_high);

    let stage2_m =
        dense_freqs.len() + NUM_EQ_BANDS + (NUM_EQ_BANDS - 2) + NUM_EQ_BANDS + NUM_EQ_BANDS;
    let stage2 = {
        let ws_ref = RefCell::new(&mut ws);
        let resp_ref = RefCell::new(&mut resp_buf);
        let cancel_ref = RefCell::new(&mut check_cancel);
        bounded_least_squares_with_col_eval(
            |candidate| {
                (cancel_ref.borrow_mut())()?;
                let gains = &candidate[..NUM_EQ_BANDS];
                let qs = &candidate[NUM_EQ_BANDS..2 * NUM_EQ_BANDS];
                let centers_hz = &candidate[2 * NUM_EQ_BANDS..];
                let mut ws_b = ws_ref.borrow_mut();
                let mut rb = resp_ref.borrow_mut();
                ws_b.eval_legacy_full_into(gains, qs, centers_hz, &mut rb);
                let mut out = vec![0.0_f64; stage2_m];
                fill_joint_gain_q_residuals(
                    gains,
                    qs,
                    centers_hz,
                    &measured_dense_db,
                    &target_dense_db,
                    &base_centers_hz,
                    &sqrt_weighted_scale,
                    &q_prior,
                    &rb,
                    &mut out,
                );
                Ok(out)
            },
            |accepted| {
                ws_ref.borrow_mut().set_baseline_legacy(
                    &accepted[..NUM_EQ_BANDS],
                    &accepted[NUM_EQ_BANDS..2 * NUM_EQ_BANDS],
                    &accepted[2 * NUM_EQ_BANDS..],
                );
            },
            |col_idx, candidate, out| {
                (cancel_ref.borrow_mut())()?;
                let band_idx = col_idx % NUM_EQ_BANDS;
                let gains = &candidate[..NUM_EQ_BANDS];
                let qs = &candidate[NUM_EQ_BANDS..2 * NUM_EQ_BANDS];
                let centers_hz = &candidate[2 * NUM_EQ_BANDS..];
                let ws_b = ws_ref.borrow();
                let mut rb = resp_ref.borrow_mut();
                ws_b.eval_single_band_perturbed(
                    band_idx,
                    gains[band_idx],
                    qs[band_idx],
                    centers_hz[band_idx],
                    &mut rb,
                );
                fill_joint_gain_q_residuals(
                    gains,
                    qs,
                    centers_hz,
                    &measured_dense_db,
                    &target_dense_db,
                    &base_centers_hz,
                    &sqrt_weighted_scale,
                    &q_prior,
                    &rb,
                    out,
                );
                Ok(())
            },
            &params_initial,
            &params_lower,
            &params_upper,
            1e-4,
            1e-4,
            1e-6,
            Some(180),
            None,
        )
        .map_err(|err| match err {
            FitError::InvalidInput(msg) => OptimizerError::InvalidInput(msg),
            FitError::Callback(cb) => cb,
        })?
    };
    check_cancel()?;

    let mut optimal_gains = stage2.x[..NUM_EQ_BANDS].to_vec();
    let optimal_qs = stage2.x[NUM_EQ_BANDS..2 * NUM_EQ_BANDS].to_vec();
    let optimal_centers_hz = stage2.x[2 * NUM_EQ_BANDS..].to_vec();

    let band_confidences = band_confidence(
        &dense_freqs,
        &optimal_centers_hz,
        &residual_dense,
        &effective_band_snr_db,
        voiced_window_ratio,
        repeatability_dense.as_deref(),
        Some(&optimal_gains),
        snr_available,
        phonetic_coverage,
    );

    debug_log_if_enabled(&format!("[EQ_CALC] Stage2 success: {}", stage2.success));
    debug_log_if_enabled(&format!("[EQ_CALC] Stage2 message: {}", stage2.message));

    let pre_abstention_gains = optimal_gains.clone();
    let local_abstention_mask: Vec<bool> = if measurement_metadata_available {
        optimal_gains
            .iter()
            .zip(band_confidences.iter())
            .map(|(&g, &c)| g.abs() >= 0.25 && c < LOCAL_ABSTENTION_CONFIDENCE_THRESHOLD)
            .collect()
    } else {
        vec![false; NUM_EQ_BANDS]
    };

    let mut final_gain_lower = dynamic_gain_lower.clone();
    let mut final_gain_upper = dynamic_gain_upper.clone();
    for i in 0..NUM_EQ_BANDS {
        if local_abstention_mask[i] {
            final_gain_lower[i] = 0.0;
            final_gain_upper[i] = 0.0;
        }
        optimal_gains[i] = np_clip_nan(optimal_gains[i], final_gain_lower[i], final_gain_upper[i]);
    }

    let (refined_gains, mut constraint_solver_success) = constrained_gain_refinement_with_ws(
        &optimal_gains,
        &measured_dense_db,
        &target_dense_db,
        &optimal_qs,
        &optimal_centers_hz,
        &weights,
        Some(&final_gain_lower),
        Some(&final_gain_upper),
        &mut check_cancel,
        &mut ws,
        &mut resp_buf,
    )?;
    optimal_gains = refined_gains;

    let inactive_mask: Vec<bool> = optimal_gains.iter().map(|g| g.abs() < 0.25).collect();
    if inactive_mask.iter().any(|&m| m) {
        let mut inactive_lower = final_gain_lower.clone();
        let mut inactive_upper = final_gain_upper.clone();
        for i in 0..NUM_EQ_BANDS {
            if inactive_mask[i] {
                optimal_gains[i] = 0.0;
                inactive_lower[i] = 0.0;
                inactive_upper[i] = 0.0;
            }
        }
        let (re_refined, re_ok) = constrained_gain_refinement_with_ws(
            &optimal_gains,
            &measured_dense_db,
            &target_dense_db,
            &optimal_qs,
            &optimal_centers_hz,
            &weights,
            Some(&inactive_lower),
            Some(&inactive_upper),
            &mut check_cancel,
            &mut ws,
            &mut resp_buf,
        )?;
        optimal_gains = re_refined;
        constraint_solver_success = constraint_solver_success && re_ok;
    }

    let (validated_gains, before_error, after_error, validation_gain_scale, quality_metrics) =
        validate_and_attenuate_solution(
            &dense_freqs,
            &measured_dense_db,
            &target_dense_db,
            &optimal_gains,
            &optimal_qs,
            &optimal_centers_hz,
            &weights,
            &mut check_cancel,
            req.sample_rate,
        )?;

    finalize_optimizer_result(
        req,
        reference_status,
        reference_quality,
        analysis_confidence,
        phonetic_coverage,
        global_snr_db,
        fit,
        band_snr_db,
        band_snr_available,
        snr_available,
        dynamic_gain_upper,
        q_high,
        pre_abstention_gains,
        local_abstention_mask,
        band_confidences,
        optimal_qs,
        optimal_centers_hz,
        validated_gains,
        before_error,
        after_error,
        validation_gain_scale,
        quality_metrics,
        stage1.success && stage2.success,
        constraint_solver_success,
        |c, g, q, sr| {
            evaluate_eq_quality(c, g, q, sr, None, None, None).map_err(OptimizerError::InvalidInput)
        },
    )
}

// ---------------------------------------------------------------------------------------
// PyO3 conversion helpers & monkeypatch-aware execution path.
// ---------------------------------------------------------------------------------------

pub(crate) fn optimizer_err_to_py(py: Python<'_>, err: OptimizerError) -> PyErr {
    match err {
        OptimizerError::InvalidInput(msg) => PyValueError::new_err(msg),
        OptimizerError::Cancelled => match py
            .import("mic_eq.analysis.cancellation")
            .and_then(|m| m.getattr("AnalysisCancelled"))
            .and_then(|cls| cls.call1(("analysis cancelled",)))
        {
            Ok(exc) => PyErr::from_value(exc),
            Err(e) => e,
        },
    }
}

pub(crate) fn check_py_cancelled(
    py: Python<'_>,
    cancel_check: Option<&Bound<'_, PyAny>>,
) -> PyResult<()> {
    if let Some(cb) = cancel_check {
        if !cb.is_none() && cb.call0()?.is_truthy()? {
            return Err(optimizer_err_to_py(py, OptimizerError::Cancelled));
        }
    }
    Ok(())
}

pub(crate) fn check_py_cancelled_with_token(
    py: Python<'_>,
    cancel_check: Option<&Bound<'_, PyAny>>,
    cancel_handle: Option<&Arc<AtomicBool>>,
) -> PyResult<()> {
    if cancel_handle.is_some_and(|h| h.load(Ordering::Acquire)) {
        return Err(optimizer_err_to_py(py, OptimizerError::Cancelled));
    }
    check_py_cancelled(py, cancel_check)
}

fn read_1d_f64_labeled(value: &Bound<'_, PyAny>, label: &str) -> PyResult<Vec<f64>> {
    let (shape, values) = py_buffer::flattened_f64(value).map_err(|_| {
        PyValueError::new_err(format!("{label} must be a one-dimensional numeric array"))
    })?;
    if shape.len() != 1 {
        return Err(PyValueError::new_err(format!(
            "{label} must be a one-dimensional numeric array"
        )));
    }
    Ok(values)
}

fn read_1d_f64_matching(
    value: &Bound<'_, PyAny>,
    label: &str,
    expected_len: usize,
) -> PyResult<Vec<f64>> {
    let (shape, values) = py_buffer::flattened_f64(value).map_err(|_| {
        PyValueError::new_err(format!(
            "{label} must be a one-dimensional numeric array matching shape ({expected_len},)"
        ))
    })?;
    if shape.len() != 1 || shape[0] != expected_len {
        return Err(PyValueError::new_err(format!(
            "{label} must be a one-dimensional numeric array matching shape ({expected_len},)"
        )));
    }
    Ok(values)
}

fn parse_py_float(value: &Bound<'_, PyAny>, err_msg: &str) -> PyResult<f64> {
    value
        .py()
        .get_type::<PyFloat>()
        .call1((value,))
        .map_err(|_| PyValueError::new_err(err_msg.to_string()))?
        .extract::<f64>()
        .map_err(|_| PyValueError::new_err(err_msg.to_string()))
}

fn parse_unit_interval_py(value: &Bound<'_, PyAny>, label: &str) -> PyResult<f64> {
    let msg = format!("{label} must be a finite number in [0, 1]");
    let parsed = parse_py_float(value, &msg)?;
    validated_unit_interval(parsed, label).map_err(PyValueError::new_err)
}

fn parse_opt_unit_interval_py(
    value: Option<&Bound<'_, PyAny>>,
    label: &str,
) -> PyResult<Option<f64>> {
    match value {
        None => Ok(None),
        Some(v) if v.is_none() => Ok(None),
        Some(v) => Ok(Some(parse_unit_interval_py(v, label)?)),
    }
}

fn parse_opt_str_py(value: Option<&Bound<'_, PyAny>>, default: &str) -> PyResult<String> {
    match value {
        None => Ok(default.to_string()),
        Some(v) if v.is_none() => Ok(String::new()),
        Some(v) => v.str()?.extract::<String>(),
    }
}

fn residual_reg_to_pydict<'py>(
    py: Python<'py>,
    reg: &ResidualRegularization,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("smoothing_strength", &reg.smoothing_strength)?;
    d.set_item(
        "max_requested_correction_db",
        reg.max_requested_correction_db,
    )?;
    d.set_item(
        "max_regularized_correction_db",
        reg.max_regularized_correction_db,
    )?;
    d.set_item("max_narrow_residual_db", reg.max_narrow_residual_db)?;
    Ok(d)
}

pub(crate) fn eq_quality_to_pydict<'py>(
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

pub(crate) fn fit_context_to_pydict<'py>(
    py: Python<'py>,
    fit: &FitContext,
) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    out.set_item("freqs", py_buffer::to_py_f64_array(py, &fit.freqs)?)?;
    out.set_item(
        "measured_db",
        py_buffer::to_py_f64_array(py, &fit.measured_db)?,
    )?;
    out.set_item("target_db", py_buffer::to_py_f64_array(py, &fit.target_db)?)?;
    match &fit.weights {
        Some(w) => out.set_item("weights", py_buffer::to_py_f64_array(py, w)?)?,
        None => out.set_item("weights", py.None())?,
    }
    out.set_item("normalization_level_db", fit.normalization_level_db)?;
    out.set_item("spectral_tilt_policy", &fit.spectral_tilt_policy)?;
    out.set_item(
        "spectral_tilt_slope_db_per_decade",
        fit.spectral_tilt_slope_db_per_decade,
    )?;
    out.set_item("spectral_tilt_fit_r2", fit.spectral_tilt_fit_r2)?;
    out.set_item(
        "residual_regularization",
        residual_reg_to_pydict(py, &fit.residual_regularization)?,
    )?;
    Ok(out)
}

fn optimizer_result_to_pydict<'py>(
    py: Python<'py>,
    res: &OptimizerResult,
    raw_reasons: Option<&Bound<'py, PyList>>,
    quality_override: Option<Py<PyAny>>,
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
    out.set_item(
        "residual_regularization",
        residual_reg_to_pydict(py, &res.residual_regularization)?,
    )?;
    out.set_item("used_spectrum_fallback", res.used_spectrum_fallback)?;
    match quality_override {
        Some(obj) => out.set_item("eq_quality", obj)?,
        None => out.set_item("eq_quality", eq_quality_to_pydict(py, &res.eq_quality)?)?,
    }
    Ok(out)
}

#[derive(Clone, Debug)]
struct PyHooks<'py> {
    bounded_least_squares: Option<Bound<'py, PyAny>>,
    project_gains: Option<Bound<'py, PyAny>>,
    refine_gains: Option<Bound<'py, PyAny>>,
    evaluate_eq_quality: Option<Bound<'py, PyAny>>,
    weighted_target_error: Option<Bound<'py, PyAny>>,
    constrained_gain_refinement: Option<Bound<'py, PyAny>>,
    validate_and_attenuate_solution: Option<Bound<'py, PyAny>>,
}

impl<'py> PyHooks<'py> {
    fn from_py(dict: Option<&Bound<'py, PyAny>>) -> PyResult<Self> {
        let get = |name: &str| -> PyResult<Option<Bound<'py, PyAny>>> {
            let Some(obj) = dict else {
                return Ok(None);
            };
            if obj.is_none() {
                return Ok(None);
            }
            let val = obj.call_method1("get", (name,))?;
            if val.is_none() {
                Ok(None)
            } else {
                Ok(Some(val))
            }
        };
        Ok(Self {
            bounded_least_squares: get("bounded_least_squares")?,
            project_gains: get("project_gains")?,
            refine_gains: get("refine_gains")?,
            evaluate_eq_quality: get("evaluate_eq_quality")?,
            weighted_target_error: get("weighted_target_error")?,
            constrained_gain_refinement: get("constrained_gain_refinement")?,
            validate_and_attenuate_solution: get("validate_and_attenuate_solution")?,
        })
    }

    fn is_empty(&self) -> bool {
        self.bounded_least_squares.is_none()
            && self.project_gains.is_none()
            && self.refine_gains.is_none()
            && self.evaluate_eq_quality.is_none()
            && self.weighted_target_error.is_none()
            && self.constrained_gain_refinement.is_none()
            && self.validate_and_attenuate_solution.is_none()
    }
}

/// Pure-Rust residual wrapper callable from Python solver hooks.
#[pyclass]
struct ResidualCallback {
    dense_freqs: Vec<f64>,
    measured_dense_db: Vec<f64>,
    target_dense_db: Vec<f64>,
    base_centers_hz: Vec<f64>,
    q_prior: Vec<f64>,
    weights: Vec<f64>,
    sample_rate: f64,
    kind: u8, // 0 = stage1, 1 = stage2, 2 = constrained refinement
    centered_log_centers: Vec<f64>,
    denominator: f64,
    sqrt_weights: Vec<f64>,
    cancel_check: Option<Py<PyAny>>,
}

#[pymethods]
impl ResidualCallback {
    fn __call__<'py>(&self, py: Python<'py>, x: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
        crate::catch_panic(|| {
            let cancel_bound = self.cancel_check.as_ref().map(|c| c.bind(py));
            check_py_cancelled(py, cancel_bound)?;
            let vals = read_1d_f64_labeled(x, "candidate")?;
            let out = match self.kind {
                0 => gain_only_residuals(
                    &vals,
                    &self.dense_freqs,
                    &self.measured_dense_db,
                    &self.target_dense_db,
                    &self.base_centers_hz,
                    &self.q_prior,
                    &self.weights,
                    self.sample_rate,
                ),
                1 => joint_gain_q_residuals(
                    &vals,
                    &self.dense_freqs,
                    &self.measured_dense_db,
                    &self.target_dense_db,
                    &self.base_centers_hz,
                    &self.weights,
                    &self.q_prior,
                    self.sample_rate,
                ),
                _ => constrained_refinement_residuals(
                    &vals,
                    &self.dense_freqs,
                    &self.measured_dense_db,
                    &self.target_dense_db,
                    &self.q_prior,
                    &self.base_centers_hz,
                    &self.sqrt_weights,
                    &self.centered_log_centers,
                    self.denominator,
                    self.sample_rate,
                ),
            }
            .map_err(PyValueError::new_err)?;
            py_buffer::to_py_f64_array(py, &out)
        })
    }
}

#[pyclass]
struct CancelCallback {
    cancel_check: Option<Py<PyAny>>,
}

#[pymethods]
impl CancelCallback {
    fn __call__(&self, py: Python<'_>, _candidate: &Bound<'_, PyAny>) -> PyResult<()> {
        crate::catch_panic(|| {
            let cancel_bound = self.cancel_check.as_ref().map(|c| c.bind(py));
            check_py_cancelled(py, cancel_bound)
        })
    }
}

fn call_eval_quality_py<'py>(
    py: Python<'py>,
    hook: Option<&Bound<'py, PyAny>>,
    centers: &[f64],
    gains: &[f64],
    qs: &[f64],
    sample_rate: f64,
) -> PyResult<Bound<'py, PyDict>> {
    if let Some(cb) = hook {
        let kwargs = PyDict::new(py);
        kwargs.set_item("sample_rate", sample_rate)?;
        let res = cb.call(
            (
                py_buffer::to_py_f64_array(py, centers)?,
                py_buffer::to_py_f64_array(py, gains)?,
                py_buffer::to_py_f64_array(py, qs)?,
            ),
            Some(&kwargs),
        )?;
        let dict_obj = res.call_method0("to_dict")?;
        return Ok(dict_obj.cast_into::<PyDict>()?);
    }
    let metrics = evaluate_eq_quality(centers, gains, qs, sample_rate, None, None, None)
        .map_err(PyValueError::new_err)?;
    eq_quality_to_pydict(py, &metrics)
}

#[allow(clippy::too_many_arguments)]
fn call_weighted_error_py(
    py: Python<'_>,
    hook: Option<&Bound<'_, PyAny>>,
    dense_freqs: &[f64],
    measured_dense_db: &[f64],
    target_dense_db: &[f64],
    gains: &[f64],
    qs: &[f64],
    centers: &[f64],
    weights: &[f64],
    sample_rate: f64,
) -> PyResult<f64> {
    if let Some(cb) = hook {
        let kwargs = PyDict::new(py);
        kwargs.set_item("sample_rate", sample_rate)?;
        let val = cb.call(
            (
                py_buffer::to_py_f64_array(py, dense_freqs)?,
                py_buffer::to_py_f64_array(py, measured_dense_db)?,
                py_buffer::to_py_f64_array(py, target_dense_db)?,
                py_buffer::to_py_f64_array(py, gains)?,
                py_buffer::to_py_f64_array(py, qs)?,
                py_buffer::to_py_f64_array(py, centers)?,
                py_buffer::to_py_f64_array(py, weights)?,
            ),
            Some(&kwargs),
        )?;
        return parse_py_float(&val, "weighted_target_error must return a float");
    }
    weighted_target_error(
        dense_freqs,
        measured_dense_db,
        target_dense_db,
        gains,
        qs,
        centers,
        Some(weights),
        sample_rate,
    )
    .map_err(PyValueError::new_err)
}

#[allow(clippy::too_many_arguments)]
fn run_with_py_hooks<'py>(
    py: Python<'py>,
    req: &OptimizerRequest<'_>,
    hooks: &PyHooks<'py>,
    fit_context_out: Option<&Bound<'py, PyAny>>,
    cancel_check: Option<&Bound<'py, PyAny>>,
    raw_reasons: Option<&Bound<'py, PyList>>,
) -> PyResult<Bound<'py, PyDict>> {
    check_py_cancelled(py, cancel_check)?;
    let (
        reference_status,
        voiced_window_ratio,
        analysis_confidence,
        phonetic_coverage,
        reference_quality,
        global_snr_db,
    ) = validate_optimizer_request(req).map_err(|e| optimizer_err_to_py(py, e))?;

    let mut fit = build_fit_context(
        req.freqs,
        req.measured_db,
        req.target_db,
        req.tilt_policy,
        req.smoothing_strength,
        None,
    )
    .map_err(PyValueError::new_err)?;
    if let Some(fc_dict) = fit_context_out {
        if !fc_dict.is_none() {
            fc_dict.call_method1("update", (fit_context_to_pydict(py, &fit)?,))?;
        }
    }

    let dense_freqs = fit.freqs.clone();
    let measured_dense_db = fit.measured_db.clone();
    let target_dense_db = fit.target_db.clone();
    let residual_dense: Vec<f64> = target_dense_db
        .iter()
        .zip(measured_dense_db.iter())
        .map(|(&t, &m)| t - m)
        .collect();
    let repeatability_dense = req.spectral_repeatability.map(|rep| {
        let clipped: Vec<f64> = rep.iter().map(|&v| np_clip_nan(v, 0.0, 1.0)).collect();
        np_interp(
            &dense_freqs,
            req.freqs,
            &clipped,
            clipped[0],
            clipped[clipped.len() - 1],
        )
    });
    let spectral_snr_dense = req
        .spectral_snr_db
        .map(|snr| np_interp(&dense_freqs, req.freqs, snr, snr[0], snr[snr.len() - 1]));

    let center_selection_weights = voice_weights(&dense_freqs);
    let (base_centers_hz, q_initial) = select_dynamic_band_layout(
        &dense_freqs,
        &residual_dense,
        &center_selection_weights,
        req.sample_rate,
    );
    let band_snr_db = estimate_band_snr_db(
        &dense_freqs,
        spectral_snr_dense.as_deref(),
        &base_centers_hz,
    );
    let band_snr_available: Vec<bool> = band_snr_db.iter().map(|v| v.is_finite()).collect();
    let snr_available = band_snr_available.iter().any(|&a| a);
    let effective_band_snr_db: Vec<f64> = band_snr_db
        .iter()
        .zip(band_snr_available.iter())
        .map(|(&v, &avail)| if avail { v } else { SNR_MIN_DB })
        .collect();

    let measurement_metadata_available = req.spectral_repeatability.is_some()
        || req.spectral_uncertainty_db.is_some()
        || analysis_confidence.is_some()
        || phonetic_coverage.is_some();

    let preliminary_confidence = band_confidence(
        &dense_freqs,
        &base_centers_hz,
        &residual_dense,
        &effective_band_snr_db,
        voiced_window_ratio,
        repeatability_dense.as_deref(),
        None,
        snr_available,
        phonetic_coverage,
    );

    let mut dynamic_gain_upper = if snr_available {
        snr_aware_gain_upper_bounds(&effective_band_snr_db)
    } else {
        vec![GAIN_MAX_DB; NUM_EQ_BANDS]
    };
    if snr_available {
        for (ub, &avail) in dynamic_gain_upper.iter_mut().zip(band_snr_available.iter()) {
            if !avail {
                *ub = ub.min(UNKNOWN_EVIDENCE_MAX_BOOST_DB);
            }
        }
    }
    if reference_status == "invalid" {
        for ub in &mut dynamic_gain_upper {
            *ub = ub.min(0.0);
        }
    } else if reference_status == "questionable" {
        let cap = (2.0 * reference_quality).max(0.0);
        for ub in &mut dynamic_gain_upper {
            *ub = ub.min(cap);
        }
    } else if reference_quality < 0.75 {
        let cap = 1.5 + 3.0 * reference_quality;
        for ub in &mut dynamic_gain_upper {
            *ub = ub.min(cap);
        }
    }
    let mut dynamic_gain_lower = vec![GAIN_MIN_DB; NUM_EQ_BANDS];
    if measurement_metadata_available {
        for i in 0..NUM_EQ_BANDS {
            let pc = preliminary_confidence[i];
            let conf_ub = 0.35 + pc * pc * (GAIN_MAX_DB - 0.35);
            let conf_lb = -(1.0 + pc * (GAIN_MIN_DB.abs() - 1.0));
            dynamic_gain_upper[i] = dynamic_gain_upper[i].min(conf_ub);
            dynamic_gain_lower[i] = dynamic_gain_lower[i].max(conf_lb);
        }
    }
    if !snr_available {
        for ub in &mut dynamic_gain_upper {
            *ub = ub.min(UNKNOWN_EVIDENCE_MAX_BOOST_DB);
        }
    }

    let mut weights = voice_weights(&dense_freqs);
    if snr_available {
        let snr_scale =
            snr_weight_scale_dense(&dense_freqs, &base_centers_hz, &effective_band_snr_db);
        for (w, &s) in weights.iter_mut().zip(snr_scale.iter()) {
            *w *= s;
        }
    }
    fit.weights = Some(weights.clone());
    if let Some(fc_dict) = fit_context_out {
        if !fc_dict.is_none() {
            fc_dict.set_item("weights", py_buffer::to_py_f64_array(py, &weights)?)?;
        }
    }

    let measured_at_centers = np_interp(
        &base_centers_hz,
        &dense_freqs,
        &measured_dense_db,
        measured_dense_db[0],
        measured_dense_db[measured_dense_db.len() - 1],
    );
    let target_at_centers = np_interp(
        &base_centers_hz,
        &dense_freqs,
        &target_dense_db,
        target_dense_db[0],
        target_dense_db[target_dense_db.len() - 1],
    );
    let gains_initial: Vec<f64> = (0..NUM_EQ_BANDS)
        .map(|i| {
            np_clip_nan(
                target_at_centers[i] - measured_at_centers[i],
                dynamic_gain_lower[i],
                dynamic_gain_upper[i],
            )
        })
        .collect();

    let cancel_py = cancel_check.map(|c| c.clone().unbind());

    // Stage 1
    let (gains_stage1, stage1_success) = if let Some(ref bls_hook) = hooks.bounded_least_squares {
        let resid = Py::new(
            py,
            ResidualCallback {
                dense_freqs: dense_freqs.clone(),
                measured_dense_db: measured_dense_db.clone(),
                target_dense_db: target_dense_db.clone(),
                base_centers_hz: base_centers_hz.clone(),
                q_prior: q_initial.clone(),
                weights: weights.clone(),
                sample_rate: req.sample_rate,
                kind: 0,
                centered_log_centers: Vec::new(),
                denominator: 0.0,
                sqrt_weights: Vec::new(),
                cancel_check: cancel_py.as_ref().map(|c| c.clone_ref(py)),
            },
        )?;
        let kwargs = PyDict::new(py);
        kwargs.set_item(
            "bounds",
            (
                py_buffer::to_py_f64_array(py, &dynamic_gain_lower)?,
                py_buffer::to_py_f64_array(py, &dynamic_gain_upper)?,
            ),
        )?;
        kwargs.set_item("ftol", 1e-6_f64)?;
        kwargs.set_item("xtol", 1e-6_f64)?;
        kwargs.set_item("gtol", 1e-6_f64)?;
        kwargs.set_item("max_nfev", 120usize)?;
        let res = bls_hook.call(
            (resid, py_buffer::to_py_f64_array(py, &gains_initial)?),
            Some(&kwargs),
        )?;
        let x = read_1d_f64_labeled(&res.getattr("x")?, "stage1.x")?;
        let success = res.getattr("success")?.is_truthy()?;
        (x, success)
    } else {
        let s1: LeastSquaresResult = bounded_least_squares(
            |candidate| {
                check_py_cancelled(py, cancel_check)?;
                gain_only_residuals(
                    candidate,
                    &dense_freqs,
                    &measured_dense_db,
                    &target_dense_db,
                    &base_centers_hz,
                    &q_initial,
                    &weights,
                    req.sample_rate,
                )
                .map_err(PyValueError::new_err)
            },
            &gains_initial,
            &dynamic_gain_lower,
            &dynamic_gain_upper,
            1e-6,
            1e-6,
            1e-6,
            Some(120),
        )
        .map_err(|err| match err {
            FitError::InvalidInput(msg) => PyValueError::new_err(msg),
            FitError::Callback(e) => e,
        })?;
        (s1.x, s1.success)
    };
    check_py_cancelled(py, cancel_check)?;

    // Stage 2
    let (q_low, role_q_high) = q_bounds(&base_centers_hz);
    let q_high = confidence_q_upper_bounds(
        &role_q_high,
        &gains_stage1,
        &base_centers_hz,
        if measurement_metadata_available {
            Some(&preliminary_confidence)
        } else {
            None
        },
    );
    let (center_low, center_high) = center_bounds(&base_centers_hz, req.sample_rate);
    let q_prior: Vec<f64> = (0..NUM_EQ_BANDS)
        .map(|i| np_clip_nan(q_initial[i], q_low[i], q_high[i]))
        .collect();
    let mut params_initial = Vec::with_capacity(3 * NUM_EQ_BANDS);
    params_initial.extend_from_slice(&gains_stage1);
    params_initial.extend_from_slice(&q_prior);
    params_initial.extend_from_slice(&base_centers_hz);
    let mut params_lower = Vec::with_capacity(3 * NUM_EQ_BANDS);
    params_lower.extend_from_slice(&dynamic_gain_lower);
    params_lower.extend_from_slice(&q_low);
    params_lower.extend_from_slice(&center_low);
    let mut params_upper = Vec::with_capacity(3 * NUM_EQ_BANDS);
    params_upper.extend_from_slice(&dynamic_gain_upper);
    params_upper.extend_from_slice(&q_high);
    params_upper.extend_from_slice(&center_high);

    let (stage2_x, stage2_success) = if let Some(ref bls_hook) = hooks.bounded_least_squares {
        let resid = Py::new(
            py,
            ResidualCallback {
                dense_freqs: dense_freqs.clone(),
                measured_dense_db: measured_dense_db.clone(),
                target_dense_db: target_dense_db.clone(),
                base_centers_hz: base_centers_hz.clone(),
                q_prior: q_prior.clone(),
                weights: weights.clone(),
                sample_rate: req.sample_rate,
                kind: 1,
                centered_log_centers: Vec::new(),
                denominator: 0.0,
                sqrt_weights: Vec::new(),
                cancel_check: cancel_py.as_ref().map(|c| c.clone_ref(py)),
            },
        )?;
        let kwargs = PyDict::new(py);
        kwargs.set_item(
            "bounds",
            (
                py_buffer::to_py_f64_array(py, &params_lower)?,
                py_buffer::to_py_f64_array(py, &params_upper)?,
            ),
        )?;
        kwargs.set_item("ftol", 1e-4_f64)?;
        kwargs.set_item("xtol", 1e-4_f64)?;
        kwargs.set_item("gtol", 1e-6_f64)?;
        kwargs.set_item("max_nfev", 180usize)?;
        let res = bls_hook.call(
            (resid, py_buffer::to_py_f64_array(py, &params_initial)?),
            Some(&kwargs),
        )?;
        let x = read_1d_f64_labeled(&res.getattr("x")?, "stage2.x")?;
        let success = res.getattr("success")?.is_truthy()?;
        (x, success)
    } else {
        let s2 = bounded_least_squares(
            |candidate| {
                check_py_cancelled(py, cancel_check)?;
                joint_gain_q_residuals(
                    candidate,
                    &dense_freqs,
                    &measured_dense_db,
                    &target_dense_db,
                    &base_centers_hz,
                    &weights,
                    &q_prior,
                    req.sample_rate,
                )
                .map_err(PyValueError::new_err)
            },
            &params_initial,
            &params_lower,
            &params_upper,
            1e-4,
            1e-4,
            1e-6,
            Some(180),
        )
        .map_err(|err| match err {
            FitError::InvalidInput(msg) => PyValueError::new_err(msg),
            FitError::Callback(e) => e,
        })?;
        (s2.x, s2.success)
    };
    check_py_cancelled(py, cancel_check)?;

    let mut optimal_gains = stage2_x[..NUM_EQ_BANDS].to_vec();
    let optimal_qs = stage2_x[NUM_EQ_BANDS..2 * NUM_EQ_BANDS].to_vec();
    let optimal_centers_hz = stage2_x[2 * NUM_EQ_BANDS..].to_vec();
    let band_confidences = band_confidence(
        &dense_freqs,
        &optimal_centers_hz,
        &residual_dense,
        &effective_band_snr_db,
        voiced_window_ratio,
        repeatability_dense.as_deref(),
        Some(&optimal_gains),
        snr_available,
        phonetic_coverage,
    );

    let pre_abstention_gains = optimal_gains.clone();
    let local_abstention_mask: Vec<bool> = if measurement_metadata_available {
        optimal_gains
            .iter()
            .zip(band_confidences.iter())
            .map(|(&g, &c)| g.abs() >= 0.25 && c < LOCAL_ABSTENTION_CONFIDENCE_THRESHOLD)
            .collect()
    } else {
        vec![false; NUM_EQ_BANDS]
    };
    let mut final_gain_lower = dynamic_gain_lower.clone();
    let mut final_gain_upper = dynamic_gain_upper.clone();
    for i in 0..NUM_EQ_BANDS {
        if local_abstention_mask[i] {
            final_gain_lower[i] = 0.0;
            final_gain_upper[i] = 0.0;
        }
        optimal_gains[i] = np_clip_nan(optimal_gains[i], final_gain_lower[i], final_gain_upper[i]);
    }

    let run_refinement =
        |gains_in: &[f64], lb: &[f64], ub: &[f64]| -> PyResult<(Vec<f64>, bool)> {
            if let Some(ref cgr_hook) = hooks.constrained_gain_refinement {
                let args = (
                    py_buffer::to_py_f64_array(py, gains_in)?,
                    py_buffer::to_py_f64_array(py, &dense_freqs)?,
                    py_buffer::to_py_f64_array(py, &measured_dense_db)?,
                    py_buffer::to_py_f64_array(py, &target_dense_db)?,
                    py_buffer::to_py_f64_array(py, &optimal_qs)?,
                    py_buffer::to_py_f64_array(py, &optimal_centers_hz)?,
                    py_buffer::to_py_f64_array(py, &weights)?,
                    py_buffer::to_py_f64_array(py, lb)?,
                    py_buffer::to_py_f64_array(py, ub)?,
                    match cancel_check {
                        Some(c) => c.clone().into_any(),
                        None => py.None().into_bound(py),
                    },
                    req.sample_rate,
                );
                let tup = cgr_hook.call1(args)?.cast_into::<PyTuple>()?;
                let g = read_1d_f64_labeled(&tup.get_item(0)?, "refined gains")?;
                let ok = tup.get_item(1)?.is_truthy()?;
                return Ok((g, ok));
            }

            if hooks.project_gains.is_some() || hooks.refine_gains.is_some() {
                let adjacent_limits = adjacent_gain_limits(&optimal_centers_hz);
                let adjacent_slack_limit: Vec<f64> = adjacent_limits
                    .iter()
                    .map(|&lim| lim - CONSTRAINT_MARGIN)
                    .collect();
                let gains_clipped: Vec<f64> = gains_in
                    .iter()
                    .zip(lb.iter().zip(ub.iter()))
                    .map(|(&g, (&lo, &hi))| np_clip_nan(g, lo, hi))
                    .collect();
                let on_iter = Py::new(
                    py,
                    CancelCallback {
                        cancel_check: cancel_py.as_ref().map(|c| c.clone_ref(py)),
                    },
                )?;
                let (proj_x, proj_ok) = if let Some(ref p_hook) = hooks.project_gains {
                    let p_res = p_hook.call1((
                        py_buffer::to_py_f64_array(py, &gains_clipped)?,
                        py_buffer::to_py_f64_array(py, lb)?,
                        py_buffer::to_py_f64_array(py, ub)?,
                        py_buffer::to_py_f64_array(py, &adjacent_slack_limit)?,
                        on_iter.clone_ref(py),
                    ))?;
                    (
                        read_1d_f64_labeled(&p_res.getattr("x")?, "projection.x")?,
                        p_res.getattr("success")?.is_truthy()?,
                    )
                } else {
                    let res = project_gains(
                        &gains_clipped,
                        lb,
                        ub,
                        &adjacent_slack_limit,
                        FEASIBILITY_TOLERANCE,
                    )
                    .map_err(PyValueError::new_err)?;
                    if lb.iter().zip(ub.iter()).any(|(&l, &u)| u > l) {
                        check_py_cancelled(py, cancel_check)?;
                    }
                    res
                };
                let projected = if proj_ok
                    && proj_x.iter().all(|v| v.is_finite())
                    && gains_within_adjacent_limits(&proj_x, &adjacent_limits, ADJACENCY_CHECK_EPS)
                {
                    proj_x
                } else {
                    vec![0.0; gains_in.len()]
                };

                let log_centers: Vec<f64> = optimal_centers_hz
                    .iter()
                    .map(|&f| f.max(1e-6).log10())
                    .collect();
                let mean_log = numpy_mean(&log_centers);
                let centered_log_centers: Vec<f64> =
                    log_centers.iter().map(|&lc| lc - mean_log).collect();
                let sq: Vec<f64> = centered_log_centers.iter().map(|&c| c * c).collect();
                let denominator = numpy_sum(&sq);
                let sqrt_weights: Vec<f64> = weights.iter().map(|&w| w.sqrt()).collect();

                let (ref_x, ref_ok) = if let Some(ref r_hook) = hooks.refine_gains {
                    let resid = Py::new(
                        py,
                        ResidualCallback {
                            dense_freqs: dense_freqs.clone(),
                            measured_dense_db: measured_dense_db.clone(),
                            target_dense_db: target_dense_db.clone(),
                            base_centers_hz: optimal_centers_hz.clone(),
                            q_prior: optimal_qs.clone(),
                            weights: weights.clone(),
                            sample_rate: req.sample_rate,
                            kind: 2,
                            centered_log_centers,
                            denominator,
                            sqrt_weights,
                            cancel_check: cancel_py.as_ref().map(|c| c.clone_ref(py)),
                        },
                    )?;
                    let r_res = r_hook.call1((
                        resid,
                        py_buffer::to_py_f64_array(py, &projected)?,
                        py_buffer::to_py_f64_array(py, lb)?,
                        py_buffer::to_py_f64_array(py, ub)?,
                        py_buffer::to_py_f64_array(py, &adjacent_slack_limit)?,
                        on_iter,
                    ))?;
                    (
                        read_1d_f64_labeled(&r_res.getattr("x")?, "refinement.x")?,
                        r_res.getattr("success")?.is_truthy()?,
                    )
                } else {
                    let res = refine_gains_detailed(
                        |candidate| {
                            constrained_refinement_residuals(
                                candidate,
                                &dense_freqs,
                                &measured_dense_db,
                                &target_dense_db,
                                &optimal_qs,
                                &optimal_centers_hz,
                                &sqrt_weights,
                                &centered_log_centers,
                                denominator,
                                req.sample_rate,
                            )
                            .map_err(PyValueError::new_err)
                        },
                        &projected,
                        lb,
                        ub,
                        &adjacent_slack_limit,
                        1e-8,
                        120,
                        1e-5,
                        |_| check_py_cancelled(py, cancel_check),
                    )
                    .map_err(|err| match err {
                        FitError::InvalidInput(msg) => PyValueError::new_err(msg),
                        FitError::Callback(e) => e,
                    })?;
                    (res.0, res.1)
                };
                if ref_ok
                    && ref_x.iter().all(|v| v.is_finite())
                    && gains_within_adjacent_limits(&ref_x, &adjacent_limits, ADJACENCY_CHECK_EPS)
                {
                    return Ok((ref_x, true));
                }
                return Ok((projected, false));
            }

            let mut cancel_err: Option<PyErr> = None;
            let out = constrained_gain_refinement(
                gains_in,
                &dense_freqs,
                &measured_dense_db,
                &target_dense_db,
                &optimal_qs,
                &optimal_centers_hz,
                &weights,
                Some(lb),
                Some(ub),
                || {
                    if let Err(e) = check_py_cancelled(py, cancel_check) {
                        cancel_err = Some(e);
                        return Err(OptimizerError::Cancelled);
                    }
                    Ok(())
                },
                req.sample_rate,
            );
            match out {
                Ok(v) => Ok(v),
                Err(OptimizerError::Cancelled) => Err(cancel_err
                    .unwrap_or_else(|| optimizer_err_to_py(py, OptimizerError::Cancelled))),
                Err(OptimizerError::InvalidInput(msg)) => Err(PyValueError::new_err(msg)),
            }
        };

    let (ref_gains, mut constraint_solver_success) =
        run_refinement(&optimal_gains, &final_gain_lower, &final_gain_upper)?;
    optimal_gains = ref_gains;

    let inactive_mask: Vec<bool> = optimal_gains.iter().map(|g| g.abs() < 0.25).collect();
    if inactive_mask.iter().any(|&m| m) {
        let mut inactive_lower = final_gain_lower.clone();
        let mut inactive_upper = final_gain_upper.clone();
        for i in 0..NUM_EQ_BANDS {
            if inactive_mask[i] {
                optimal_gains[i] = 0.0;
                inactive_lower[i] = 0.0;
                inactive_upper[i] = 0.0;
            }
        }
        let (re_gains, re_ok) = run_refinement(&optimal_gains, &inactive_lower, &inactive_upper)?;
        optimal_gains = re_gains;
        constraint_solver_success = constraint_solver_success && re_ok;
    }

    // Validation & attenuation step (respects hooks).
    let (val_gains, before_error, after_error, validation_gain_scale, val_quality_dict): (
        Vec<f64>,
        f64,
        f64,
        f64,
        Bound<'py, PyDict>,
    ) = if let Some(ref val_hook) = hooks.validate_and_attenuate_solution {
        let kwargs = PyDict::new(py);
        kwargs.set_item(
            "cancel_check",
            match cancel_check {
                Some(c) => c.clone().into_any(),
                None => py.None().into_bound(py),
            },
        )?;
        kwargs.set_item("sample_rate", req.sample_rate)?;
        let tup = val_hook
            .call(
                (
                    py_buffer::to_py_f64_array(py, &dense_freqs)?,
                    py_buffer::to_py_f64_array(py, &measured_dense_db)?,
                    py_buffer::to_py_f64_array(py, &target_dense_db)?,
                    py_buffer::to_py_f64_array(py, &optimal_gains)?,
                    py_buffer::to_py_f64_array(py, &optimal_qs)?,
                    py_buffer::to_py_f64_array(py, &optimal_centers_hz)?,
                    py_buffer::to_py_f64_array(py, &weights)?,
                ),
                Some(&kwargs),
            )?
            .cast_into::<PyTuple>()?;
        (
            read_1d_f64_labeled(&tup.get_item(0)?, "validated gains")?,
            parse_py_float(&tup.get_item(1)?, "before_error")?,
            parse_py_float(&tup.get_item(2)?, "after_error")?,
            parse_py_float(&tup.get_item(3)?, "validation_gain_scale")?,
            tup.get_item(4)?.cast_into::<PyDict>()?,
        )
    } else {
        let zero_gains = vec![0.0_f64; optimal_gains.len()];
        let b_err = call_weighted_error_py(
            py,
            hooks.weighted_target_error.as_ref(),
            &dense_freqs,
            &measured_dense_db,
            &target_dense_db,
            &zero_gains,
            &optimal_qs,
            &optimal_centers_hz,
            &weights,
            req.sample_rate,
        )?;
        let mut best_g = optimal_gains.clone();
        let mut best_err = f64::INFINITY;
        let mut best_sc = 1.0;
        let mut best_q = call_eval_quality_py(
            py,
            hooks.evaluate_eq_quality.as_ref(),
            &optimal_centers_hz,
            &best_g,
            &optimal_qs,
            req.sample_rate,
        )?;
        #[allow(clippy::type_complexity)]
        let mut early: Option<(Vec<f64>, f64, f64, f64, Bound<'py, PyDict>)> = None;
        for scale in [1.0, 0.85, 0.70, 0.55, 0.40, 0.25] {
            check_py_cancelled(py, cancel_check)?;
            let cand: Vec<f64> = optimal_gains.iter().map(|&g| g * scale).collect();
            let q_dict = call_eval_quality_py(
                py,
                hooks.evaluate_eq_quality.as_ref(),
                &optimal_centers_hz,
                &cand,
                &optimal_qs,
                req.sample_rate,
            )?;
            let risk: f64 = parse_py_float(
                &q_dict
                    .get_item("risk_score")?
                    .ok_or_else(|| PyValueError::new_err("eq_quality missing risk_score"))?,
                "risk_score",
            )?;
            let safe: bool = q_dict
                .get_item("safe_for_auto_eq")?
                .ok_or_else(|| PyValueError::new_err("eq_quality missing safe_for_auto_eq"))?
                .is_truthy()?;
            let a_err = call_weighted_error_py(
                py,
                hooks.weighted_target_error.as_ref(),
                &dense_freqs,
                &measured_dense_db,
                &target_dense_db,
                &cand,
                &optimal_qs,
                &optimal_centers_hz,
                &weights,
                req.sample_rate,
            )?;
            if a_err < best_err && risk < 1.8 && safe {
                best_err = a_err;
                best_g = cand.clone();
                best_sc = scale;
                best_q = q_dict.clone();
            }
            if a_err <= b_err * 0.98 && risk < 1.0 && safe {
                early = Some((cand, b_err, a_err, scale, q_dict));
                break;
            }
        }
        if let Some(found) = early {
            found
        } else if !best_err.is_finite() || best_err > b_err {
            let flat = vec![0.0_f64; optimal_gains.len()];
            let flat_q = call_eval_quality_py(
                py,
                hooks.evaluate_eq_quality.as_ref(),
                &optimal_centers_hz,
                &flat,
                &optimal_qs,
                req.sample_rate,
            )?;
            (flat, b_err, b_err, 0.0, flat_q)
        } else {
            (best_g, b_err, best_err, best_sc, best_q)
        }
    };

    let mut final_quality_override: Option<Py<PyAny>> = Some(val_quality_dict.into_any().unbind());
    let dummy_metrics = EqQualityMetrics {
        max_boost_db: 0.0,
        max_cut_db: 0.0,
        ripple_db: 0.0,
        overlapping_adjacent_bands: 0,
        shelf_peak_stacking: 0,
        narrow_boost_risk: 0,
        warnings: Vec::new(),
    };
    let result = finalize_optimizer_result(
        req,
        reference_status,
        reference_quality,
        analysis_confidence,
        phonetic_coverage,
        global_snr_db,
        fit,
        band_snr_db,
        band_snr_available,
        snr_available,
        dynamic_gain_upper,
        q_high,
        pre_abstention_gains,
        local_abstention_mask,
        band_confidences,
        optimal_qs,
        optimal_centers_hz,
        val_gains,
        before_error,
        after_error,
        validation_gain_scale,
        dummy_metrics,
        stage1_success && stage2_success,
        constraint_solver_success,
        |c, g, q, sr| {
            let qd = call_eval_quality_py(py, hooks.evaluate_eq_quality.as_ref(), c, g, q, sr)
                .map_err(|e| OptimizerError::InvalidInput(e.to_string()))?;
            final_quality_override = Some(qd.into_any().unbind());
            Ok(EqQualityMetrics {
                max_boost_db: 0.0,
                max_cut_db: 0.0,
                ripple_db: 0.0,
                overlapping_adjacent_bands: 0,
                shelf_peak_stacking: 0,
                narrow_boost_risk: 0,
                warnings: Vec::new(),
            })
        },
    )
    .map_err(|e| optimizer_err_to_py(py, e))?;

    optimizer_result_to_pydict(py, &result, raw_reasons, final_quality_override)
}

// ---------------------------------------------------------------------------------------
// PyO3 entry points (every #[pyfunction] runs under crate::catch_panic).
// ---------------------------------------------------------------------------------------

#[pyfunction]
pub(crate) fn auto_eq_validated_unit_interval(
    value: &Bound<'_, PyAny>,
    label: &str,
) -> PyResult<f64> {
    catch_panic(|| parse_unit_interval_py(value, label))
}

#[pyfunction]
#[pyo3(signature = (
    gains,
    dense_freqs,
    measured_dense_db,
    target_dense_db,
    center_freqs,
    fixed_qs,
    weights,
    sample_rate = SAMPLE_RATE,
))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn auto_eq_gain_only_residuals<'py>(
    py: Python<'py>,
    gains: &Bound<'py, PyAny>,
    dense_freqs: &Bound<'py, PyAny>,
    measured_dense_db: &Bound<'py, PyAny>,
    target_dense_db: &Bound<'py, PyAny>,
    center_freqs: &Bound<'py, PyAny>,
    fixed_qs: &Bound<'py, PyAny>,
    weights: &Bound<'py, PyAny>,
    sample_rate: f64,
) -> PyResult<Bound<'py, PyAny>> {
    catch_panic(|| {
        let g = read_1d_f64_labeled(gains, "gains")?;
        let df = read_1d_f64_labeled(dense_freqs, "dense_freqs")?;
        let m = read_1d_f64_labeled(measured_dense_db, "measured_dense_db")?;
        let t = read_1d_f64_labeled(target_dense_db, "target_dense_db")?;
        let fc = read_1d_f64_labeled(center_freqs, "center_freqs")?;
        let q = read_1d_f64_labeled(fixed_qs, "fixed_qs")?;
        let w = read_1d_f64_labeled(weights, "weights")?;
        let out = gain_only_residuals(&g, &df, &m, &t, &fc, &q, &w, sample_rate)
            .map_err(PyValueError::new_err)?;
        py_buffer::to_py_f64_array(py, &out)
    })
}

#[pyfunction]
pub(crate) fn auto_eq_log_frequency_gain_curvature<'py>(
    py: Python<'py>,
    gains: &Bound<'py, PyAny>,
    centers_hz: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    catch_panic(|| {
        let g = read_1d_f64_labeled(gains, "gains")?;
        let c = read_1d_f64_labeled(centers_hz, "centers_hz")?;
        py_buffer::to_py_f64_array(py, &log_frequency_gain_curvature(&g, &c))
    })
}

#[pyfunction]
pub(crate) fn auto_eq_adjacent_gain_limits<'py>(
    py: Python<'py>,
    centers_hz: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    catch_panic(|| {
        let c = read_1d_f64_labeled(centers_hz, "centers_hz")?;
        py_buffer::to_py_f64_array(py, &adjacent_gain_limits(&c))
    })
}

#[pyfunction]
#[pyo3(signature = (
    params,
    dense_freqs,
    measured_dense_db,
    target_dense_db,
    base_centers_hz,
    weights,
    q_prior,
    sample_rate = SAMPLE_RATE,
))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn auto_eq_joint_gain_q_residuals<'py>(
    py: Python<'py>,
    params: &Bound<'py, PyAny>,
    dense_freqs: &Bound<'py, PyAny>,
    measured_dense_db: &Bound<'py, PyAny>,
    target_dense_db: &Bound<'py, PyAny>,
    base_centers_hz: &Bound<'py, PyAny>,
    weights: &Bound<'py, PyAny>,
    q_prior: &Bound<'py, PyAny>,
    sample_rate: f64,
) -> PyResult<Bound<'py, PyAny>> {
    catch_panic(|| {
        let p = read_1d_f64_labeled(params, "params")?;
        let df = read_1d_f64_labeled(dense_freqs, "dense_freqs")?;
        let m = read_1d_f64_labeled(measured_dense_db, "measured_dense_db")?;
        let t = read_1d_f64_labeled(target_dense_db, "target_dense_db")?;
        let bc = read_1d_f64_labeled(base_centers_hz, "base_centers_hz")?;
        let w = read_1d_f64_labeled(weights, "weights")?;
        let qp = read_1d_f64_labeled(q_prior, "q_prior")?;
        let out = joint_gain_q_residuals(&p, &df, &m, &t, &bc, &w, &qp, sample_rate)
            .map_err(PyValueError::new_err)?;
        py_buffer::to_py_f64_array(py, &out)
    })
}

#[pyfunction]
#[pyo3(signature = (
    dense_freqs,
    centers_hz,
    residual_db,
    band_snr_db,
    voiced_window_ratio,
    repeatability_dense = None,
    active_gains = None,
    *,
    snr_available = true,
    phonetic_coverage = None,
))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn auto_eq_band_confidence<'py>(
    py: Python<'py>,
    dense_freqs: &Bound<'py, PyAny>,
    centers_hz: &Bound<'py, PyAny>,
    residual_db: &Bound<'py, PyAny>,
    band_snr_db: &Bound<'py, PyAny>,
    voiced_window_ratio: f64,
    repeatability_dense: Option<&Bound<'py, PyAny>>,
    active_gains: Option<&Bound<'py, PyAny>>,
    snr_available: bool,
    phonetic_coverage: Option<f64>,
) -> PyResult<Bound<'py, PyAny>> {
    catch_panic(|| {
        let df = read_1d_f64_labeled(dense_freqs, "dense_freqs")?;
        let c = read_1d_f64_labeled(centers_hz, "centers_hz")?;
        let r = read_1d_f64_labeled(residual_db, "residual_db")?;
        let snr = read_1d_f64_labeled(band_snr_db, "band_snr_db")?;
        let rep = match repeatability_dense {
            Some(v) if !v.is_none() => Some(read_1d_f64_labeled(v, "repeatability_dense")?),
            _ => None,
        };
        let ag = match active_gains {
            Some(v) if !v.is_none() => Some(read_1d_f64_labeled(v, "active_gains")?),
            _ => None,
        };
        let out = band_confidence(
            &df,
            &c,
            &r,
            &snr,
            voiced_window_ratio,
            rep.as_deref(),
            ag.as_deref(),
            snr_available,
            phonetic_coverage,
        );
        py_buffer::to_py_f64_array(py, &out)
    })
}

#[pyfunction]
#[pyo3(signature = (
    gains,
    dense_freqs,
    measured_dense_db,
    target_dense_db,
    qs,
    centers_hz,
    weights,
    gain_lower = None,
    gain_upper = None,
    cancel_check = None,
    sample_rate = SAMPLE_RATE,
))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn auto_eq_constrained_gain_refinement<'py>(
    py: Python<'py>,
    gains: &Bound<'py, PyAny>,
    dense_freqs: &Bound<'py, PyAny>,
    measured_dense_db: &Bound<'py, PyAny>,
    target_dense_db: &Bound<'py, PyAny>,
    qs: &Bound<'py, PyAny>,
    centers_hz: &Bound<'py, PyAny>,
    weights: &Bound<'py, PyAny>,
    gain_lower: Option<&Bound<'py, PyAny>>,
    gain_upper: Option<&Bound<'py, PyAny>>,
    cancel_check: Option<&Bound<'py, PyAny>>,
    sample_rate: f64,
) -> PyResult<Bound<'py, PyTuple>> {
    catch_panic(|| {
        let g = read_1d_f64_labeled(gains, "gains")?;
        let df = read_1d_f64_labeled(dense_freqs, "dense_freqs")?;
        let m = read_1d_f64_labeled(measured_dense_db, "measured_dense_db")?;
        let t = read_1d_f64_labeled(target_dense_db, "target_dense_db")?;
        let q = read_1d_f64_labeled(qs, "qs")?;
        let c = read_1d_f64_labeled(centers_hz, "centers_hz")?;
        let w = read_1d_f64_labeled(weights, "weights")?;
        let lo = match gain_lower {
            Some(v) if !v.is_none() => Some(read_1d_f64_labeled(v, "gain_lower")?),
            _ => None,
        };
        let hi = match gain_upper {
            Some(v) if !v.is_none() => Some(read_1d_f64_labeled(v, "gain_upper")?),
            _ => None,
        };
        let mut cancel_err: Option<PyErr> = None;
        let result = constrained_gain_refinement(
            &g,
            &df,
            &m,
            &t,
            &q,
            &c,
            &w,
            lo.as_deref(),
            hi.as_deref(),
            || {
                if let Err(e) = check_py_cancelled(py, cancel_check) {
                    cancel_err = Some(e);
                    return Err(OptimizerError::Cancelled);
                }
                Ok(())
            },
            sample_rate,
        );
        let (out_g, ok) = match result {
            Ok(v) => v,
            Err(OptimizerError::Cancelled) => {
                return Err(cancel_err
                    .unwrap_or_else(|| optimizer_err_to_py(py, OptimizerError::Cancelled)));
            }
            Err(OptimizerError::InvalidInput(msg)) => return Err(PyValueError::new_err(msg)),
        };
        PyTuple::new(
            py,
            [
                py_buffer::to_py_f64_array(py, &out_g)?,
                ok.into_pyobject(py)?.to_owned().into_any(),
            ],
        )
    })
}

#[pyfunction]
pub(crate) fn auto_eq_confidence_q_upper_bounds<'py>(
    py: Python<'py>,
    q_upper: &Bound<'py, PyAny>,
    gains: &Bound<'py, PyAny>,
    centers_hz: &Bound<'py, PyAny>,
    confidence: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    catch_panic(|| {
        let qu = read_1d_f64_labeled(q_upper, "q_upper")?;
        let g = read_1d_f64_labeled(gains, "gains")?;
        let c = read_1d_f64_labeled(centers_hz, "centers_hz")?;
        let conf = match confidence {
            Some(v) if !v.is_none() => Some(read_1d_f64_labeled(v, "confidence")?),
            _ => None,
        };
        py_buffer::to_py_f64_array(py, &confidence_q_upper_bounds(&qu, &g, &c, conf.as_deref()))
    })
}

#[pyfunction]
pub(crate) fn auto_eq_validation_confidence(
    before_error: f64,
    after_error: f64,
    validation_gain_scale: f64,
) -> PyResult<f64> {
    catch_panic(|| {
        Ok(validation_confidence(
            before_error,
            after_error,
            validation_gain_scale,
        ))
    })
}

#[pyfunction]
pub(crate) fn auto_eq_smooth_log_frequency_values<'py>(
    py: Python<'py>,
    freqs: &Bound<'py, PyAny>,
    values: &Bound<'py, PyAny>,
    width_octaves: f64,
) -> PyResult<Bound<'py, PyAny>> {
    catch_panic(|| {
        let f = read_1d_f64_labeled(freqs, "freqs")?;
        let v = read_1d_f64_labeled(values, "values")?;
        py_buffer::to_py_f64_array(py, &smooth_log_frequency_values(&f, &v, width_octaves))
    })
}

#[pyfunction]
pub(crate) fn auto_eq_regularize_correction_residual<'py>(
    py: Python<'py>,
    dense_freqs: &Bound<'py, PyAny>,
    residual_db: &Bound<'py, PyAny>,
    smoothing_strength: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyTuple>> {
    catch_panic(|| {
        let df = read_1d_f64_labeled(dense_freqs, "dense_freqs")?;
        let res = read_1d_f64_labeled(residual_db, "residual_db")?;
        let strength = parse_opt_str_py(smoothing_strength, "conservative")?;
        let (reg, info) = regularize_correction_residual(&df, &res, &strength);
        PyTuple::new(
            py,
            [
                py_buffer::to_py_f64_array(py, &reg)?,
                residual_reg_to_pydict(py, &info)?.into_any(),
            ],
        )
    })
}

#[pyfunction]
#[pyo3(signature = (freqs, values, low_hz = 100.0, high_hz = 8000.0))]
pub(crate) fn auto_eq_log_frequency_mean(
    freqs: &Bound<'_, PyAny>,
    values: &Bound<'_, PyAny>,
    low_hz: f64,
    high_hz: f64,
) -> PyResult<f64> {
    catch_panic(|| {
        let f = read_1d_f64_labeled(freqs, "freqs")?;
        let v = read_1d_f64_labeled(values, "values")?;
        Ok(log_frequency_mean(&f, &v, low_hz, high_hz))
    })
}

#[pyfunction]
#[pyo3(signature = (
    freqs,
    measured_db,
    target_db,
    *,
    tilt_policy = None,
    smoothing_strength = None,
    weights = None,
    fit_context = None,
))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn auto_eq_build_fit_context<'py>(
    py: Python<'py>,
    freqs: &Bound<'py, PyAny>,
    measured_db: &Bound<'py, PyAny>,
    target_db: &Bound<'py, PyAny>,
    tilt_policy: Option<&Bound<'py, PyAny>>,
    smoothing_strength: Option<&Bound<'py, PyAny>>,
    weights: Option<&Bound<'py, PyAny>>,
    fit_context: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    catch_panic(|| {
        let f = read_1d_f64_labeled(freqs, "freqs")?;
        let m = read_1d_f64_labeled(measured_db, "measured_db")?;
        let t = read_1d_f64_labeled(target_db, "target_db")?;
        let policy = parse_opt_str_py(tilt_policy, "voice_safe")?;
        let strength = parse_opt_str_py(smoothing_strength, "conservative")?;
        let w = match weights {
            Some(v) if !v.is_none() => Some(read_1d_f64_labeled(v, "weights")?),
            _ => None,
        };
        let ctx =
            build_fit_context(&f, &m, &t, &policy, &strength, w).map_err(PyValueError::new_err)?;
        let out = fit_context_to_pydict(py, &ctx)?;
        if let Some(fc) = fit_context {
            if !fc.is_none() {
                fc.call_method1("update", (&out,))?;
            }
        }
        Ok(out)
    })
}

#[pyfunction]
pub(crate) fn auto_eq_overall_confidence(
    band_confidences: &Bound<'_, PyAny>,
    gains: &Bound<'_, PyAny>,
    capture_confidence: Option<f64>,
    validation_confidence: f64,
) -> PyResult<(f64, f64, f64)> {
    catch_panic(|| {
        let bc = read_1d_f64_labeled(band_confidences, "band_confidences")?;
        let g = read_1d_f64_labeled(gains, "gains")?;
        Ok(overall_confidence(
            &bc,
            &g,
            capture_confidence,
            validation_confidence,
        ))
    })
}

#[pyfunction]
#[pyo3(signature = (
    dense_freqs,
    measured_dense_db,
    target_dense_db,
    gains,
    qs,
    centers_hz,
    weights,
    cancel_check = None,
    sample_rate = SAMPLE_RATE,
))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn auto_eq_validate_and_attenuate_solution<'py>(
    py: Python<'py>,
    dense_freqs: &Bound<'py, PyAny>,
    measured_dense_db: &Bound<'py, PyAny>,
    target_dense_db: &Bound<'py, PyAny>,
    gains: &Bound<'py, PyAny>,
    qs: &Bound<'py, PyAny>,
    centers_hz: &Bound<'py, PyAny>,
    weights: &Bound<'py, PyAny>,
    cancel_check: Option<&Bound<'py, PyAny>>,
    sample_rate: f64,
) -> PyResult<Bound<'py, PyTuple>> {
    catch_panic(|| {
        let df = read_1d_f64_labeled(dense_freqs, "dense_freqs")?;
        let m = read_1d_f64_labeled(measured_dense_db, "measured_dense_db")?;
        let t = read_1d_f64_labeled(target_dense_db, "target_dense_db")?;
        let g = read_1d_f64_labeled(gains, "gains")?;
        let q = read_1d_f64_labeled(qs, "qs")?;
        let c = read_1d_f64_labeled(centers_hz, "centers_hz")?;
        let w = read_1d_f64_labeled(weights, "weights")?;
        let mut cancel_err: Option<PyErr> = None;
        let out = validate_and_attenuate_solution(
            &df,
            &m,
            &t,
            &g,
            &q,
            &c,
            &w,
            || {
                if let Err(e) = check_py_cancelled(py, cancel_check) {
                    cancel_err = Some(e);
                    return Err(OptimizerError::Cancelled);
                }
                Ok(())
            },
            sample_rate,
        );
        let (out_g, b_err, a_err, scale, metrics) = match out {
            Ok(v) => v,
            Err(OptimizerError::Cancelled) => {
                return Err(cancel_err
                    .unwrap_or_else(|| optimizer_err_to_py(py, OptimizerError::Cancelled)));
            }
            Err(OptimizerError::InvalidInput(msg)) => return Err(PyValueError::new_err(msg)),
        };
        PyTuple::new(
            py,
            [
                py_buffer::to_py_f64_array(py, &out_g)?,
                b_err.into_pyobject(py)?.to_owned().into_any(),
                a_err.into_pyobject(py)?.to_owned().into_any(),
                scale.into_pyobject(py)?.to_owned().into_any(),
                eq_quality_to_pydict(py, &metrics)?.into_any(),
            ],
        )
    })
}

#[pyfunction]
#[pyo3(signature = (
    freqs,
    measured_db,
    target_db,
    *,
    spectral_repeatability = None,
    spectral_uncertainty_db = None,
    phonetic_coverage = None,
    voiced_window_ratio = None,
    analysis_confidence = None,
    global_snr_db = None,
    spectral_snr_db = None,
    noise_reference_source = None,
    noise_reference_quality = None,
    noise_reference_status = None,
    noise_reference_reasons = None,
    target_profile = "static",
    used_spectrum_fallback = false,
    smoothing_strength = None,
    tilt_policy = None,
    fit_context = None,
    cancel_check = None,
    cancel_token = None,
    sample_rate = None,
    hooks = None,
    headroom_callback = None,
))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn auto_eq_calculate_eq_bands<'py>(
    py: Python<'py>,
    freqs: &Bound<'py, PyAny>,
    measured_db: &Bound<'py, PyAny>,
    target_db: &Bound<'py, PyAny>,
    spectral_repeatability: Option<&Bound<'py, PyAny>>,
    spectral_uncertainty_db: Option<&Bound<'py, PyAny>>,
    phonetic_coverage: Option<&Bound<'py, PyAny>>,
    voiced_window_ratio: Option<&Bound<'py, PyAny>>,
    analysis_confidence: Option<&Bound<'py, PyAny>>,
    global_snr_db: Option<&Bound<'py, PyAny>>,
    spectral_snr_db: Option<&Bound<'py, PyAny>>,
    noise_reference_source: Option<&Bound<'py, PyAny>>,
    noise_reference_quality: Option<&Bound<'py, PyAny>>,
    noise_reference_status: Option<&Bound<'py, PyAny>>,
    noise_reference_reasons: Option<&Bound<'py, PyAny>>,
    target_profile: &str,
    used_spectrum_fallback: bool,
    smoothing_strength: Option<&Bound<'py, PyAny>>,
    tilt_policy: Option<&Bound<'py, PyAny>>,
    fit_context: Option<&Bound<'py, PyAny>>,
    cancel_check: Option<&Bound<'py, PyAny>>,
    cancel_token: Option<&CancelToken>,
    sample_rate: Option<&Bound<'py, PyAny>>,
    hooks: Option<&Bound<'py, PyAny>>,
    headroom_callback: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    catch_panic(|| {
        let cancel_handle = cancel_token.map(CancelToken::handle);
        check_py_cancelled_with_token(py, cancel_check, cancel_handle.as_ref())?;
        let sr = match sample_rate {
            Some(val) => {
                parse_py_float(val, "EQ analysis sample rate must be finite and positive")?
            }
            None => SAMPLE_RATE,
        };
        if !sr.is_finite() || sr <= 0.0 {
            return Err(PyValueError::new_err(
                "EQ analysis sample rate must be finite and positive",
            ));
        }

        let freqs_v = read_1d_f64_labeled(freqs, "frequency grid")?;
        let measured_v = read_1d_f64_matching(measured_db, "measured spectrum", freqs_v.len())?;
        let target_v = read_1d_f64_matching(target_db, "target spectrum", freqs_v.len())?;
        if freqs_v.len() < 3 {
            return Err(PyValueError::new_err(
                "frequency grid must contain at least three points",
            ));
        }
        if freqs_v.iter().any(|&f| !f.is_finite() || f < 0.0)
            || freqs_v.windows(2).any(|w| w[1] <= w[0])
        {
            return Err(PyValueError::new_err(
                "frequency grid must be finite, non-negative, and strictly increasing",
            ));
        }
        if measured_v.iter().any(|v| !v.is_finite()) {
            return Err(PyValueError::new_err("measured spectrum must be finite"));
        }
        if target_v.iter().any(|v| !v.is_finite()) {
            return Err(PyValueError::new_err("target spectrum must be finite"));
        }

        let vwr = match voiced_window_ratio {
            Some(v) => parse_unit_interval_py(v, "voiced window ratio")?,
            None => 1.0,
        };
        let ac = parse_opt_unit_interval_py(analysis_confidence, "analysis confidence")?;
        let pc = parse_opt_unit_interval_py(phonetic_coverage, "phonetic coverage")?;
        let nrq = match noise_reference_quality {
            Some(v) => parse_unit_interval_py(v, "noise-reference quality")?,
            None => 1.0,
        };
        let nr_status = parse_opt_str_py(noise_reference_status, "unavailable")?;
        let nr_status_norm = if nr_status.trim().is_empty() {
            "unavailable".to_string()
        } else {
            nr_status.trim().to_ascii_lowercase()
        };
        if !matches!(
            nr_status_norm.as_str(),
            "usable" | "questionable" | "invalid" | "unavailable"
        ) {
            return Err(PyValueError::new_err(format!(
                "unknown noise-reference status: {nr_status:?}"
            )));
        }
        let g_snr = match global_snr_db {
            None => None,
            Some(v) if v.is_none() => None,
            Some(v) => {
                let parsed = parse_py_float(v, "global SNR must be finite when provided")?;
                if !parsed.is_finite() {
                    return Err(PyValueError::new_err(
                        "global SNR must be finite when provided",
                    ));
                }
                Some(parsed)
            }
        };

        let rep_v = match spectral_repeatability {
            Some(v) if !v.is_none() => Some(read_1d_f64_matching(
                v,
                "spectral repeatability",
                freqs_v.len(),
            )?),
            _ => None,
        };
        let unc_v = match spectral_uncertainty_db {
            Some(v) if !v.is_none() => Some(read_1d_f64_matching(
                v,
                "spectral uncertainty",
                freqs_v.len(),
            )?),
            _ => None,
        };
        let snr_v = match spectral_snr_db {
            Some(v) if !v.is_none() => {
                Some(read_1d_f64_matching(v, "spectral SNR", freqs_v.len())?)
            }
            _ => None,
        };

        let nr_source = parse_opt_str_py(noise_reference_source, "unavailable")?;
        let strength = parse_opt_str_py(smoothing_strength, "conservative")?;
        let policy = parse_opt_str_py(tilt_policy, "preserve")?;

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

        let req = OptimizerRequest {
            freqs: &freqs_v,
            measured_db: &measured_v,
            target_db: &target_v,
            spectral_repeatability: rep_v.as_deref(),
            spectral_uncertainty_db: unc_v.as_deref(),
            phonetic_coverage: pc,
            voiced_window_ratio: vwr,
            analysis_confidence: ac,
            global_snr_db: g_snr,
            spectral_snr_db: snr_v.as_deref(),
            noise_reference_source: &nr_source,
            noise_reference_quality: nrq,
            noise_reference_status: &nr_status_norm,
            noise_reference_reasons: reasons_strings,
            target_profile,
            used_spectrum_fallback,
            smoothing_strength: &strength,
            tilt_policy: &policy,
            sample_rate: sr,
        };

        let parsed_hooks = PyHooks::from_py(hooks)?;
        let out_dict = if !parsed_hooks.is_empty() {
            run_with_py_hooks(
                py,
                &req,
                &parsed_hooks,
                fit_context,
                cancel_check,
                raw_reasons_list.as_ref(),
            )?
        } else {
            let result = if cancel_check.is_some_and(|c| !c.is_none()) {
                let mut cancel_err: Option<PyErr> = None;
                let res = calculate_eq_bands_fit(&req, || {
                    if let Err(e) =
                        check_py_cancelled_with_token(py, cancel_check, cancel_handle.as_ref())
                    {
                        cancel_err = Some(e);
                        return Err(OptimizerError::Cancelled);
                    }
                    Ok(())
                });
                match res {
                    Ok(v) => v,
                    Err(OptimizerError::Cancelled) => {
                        return Err(cancel_err.unwrap_or_else(|| {
                            optimizer_err_to_py(py, OptimizerError::Cancelled)
                        }));
                    }
                    Err(e) => return Err(optimizer_err_to_py(py, e)),
                }
            } else {
                let handle = cancel_handle.clone();
                py.detach(|| {
                    calculate_eq_bands_fit(&req, || {
                        if handle.as_ref().is_some_and(|h| h.load(Ordering::Acquire)) {
                            Err(OptimizerError::Cancelled)
                        } else {
                            Ok(())
                        }
                    })
                })
                .map_err(|e| optimizer_err_to_py(py, e))?
            };
            if let Some(fc) = fit_context {
                if !fc.is_none() {
                    fc.call_method1("update", (fit_context_to_pydict(py, &result.fit_context)?,))?;
                }
            }
            optimizer_result_to_pydict(py, &result, raw_reasons_list.as_ref(), None)?
        };

        if let Some(hc) = headroom_callback {
            if !hc.is_none() {
                if !hc.is_callable() {
                    return Err(PyTypeError::new_err("headroom_callback must be callable"));
                }
                let updated = hc.call1((&out_dict,))?;
                return Ok(updated.cast_into::<PyDict>()?);
            }
        }
        Ok(out_dict)
    })
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add(
        "LOCAL_ABSTENTION_CONFIDENCE_THRESHOLD",
        LOCAL_ABSTENTION_CONFIDENCE_THRESHOLD,
    )?;
    m.add(
        "GLOBAL_CAPTURE_CONFIDENCE_THRESHOLD",
        GLOBAL_CAPTURE_CONFIDENCE_THRESHOLD,
    )?;
    m.add(
        "REDUCED_RECOMMENDATION_CONFIDENCE_THRESHOLD",
        REDUCED_RECOMMENDATION_CONFIDENCE_THRESHOLD,
    )?;
    m.add_function(wrap_pyfunction!(auto_eq_validated_unit_interval, m)?)?;
    m.add_function(wrap_pyfunction!(auto_eq_gain_only_residuals, m)?)?;
    m.add_function(wrap_pyfunction!(auto_eq_log_frequency_gain_curvature, m)?)?;
    m.add_function(wrap_pyfunction!(auto_eq_adjacent_gain_limits, m)?)?;
    m.add_function(wrap_pyfunction!(auto_eq_joint_gain_q_residuals, m)?)?;
    m.add_function(wrap_pyfunction!(auto_eq_band_confidence, m)?)?;
    m.add_function(wrap_pyfunction!(auto_eq_constrained_gain_refinement, m)?)?;
    m.add_function(wrap_pyfunction!(auto_eq_confidence_q_upper_bounds, m)?)?;
    m.add_function(wrap_pyfunction!(auto_eq_validation_confidence, m)?)?;
    m.add_function(wrap_pyfunction!(auto_eq_smooth_log_frequency_values, m)?)?;
    m.add_function(wrap_pyfunction!(auto_eq_regularize_correction_residual, m)?)?;
    m.add_function(wrap_pyfunction!(auto_eq_log_frequency_mean, m)?)?;
    m.add_function(wrap_pyfunction!(auto_eq_build_fit_context, m)?)?;
    m.add_function(wrap_pyfunction!(auto_eq_overall_confidence, m)?)?;
    m.add_function(wrap_pyfunction!(
        auto_eq_validate_and_attenuate_solution,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(auto_eq_calculate_eq_bands, m)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn geomspace(lo: f64, hi: f64, n: usize) -> Vec<f64> {
        let l0 = lo.log10();
        let l1 = hi.log10();
        (0..n)
            .map(|i| 10.0_f64.powf(l0 + (l1 - l0) * i as f64 / (n - 1) as f64))
            .collect()
    }

    #[test]
    fn curvature_is_zero_for_linear_octave_tilt() {
        let centers = geomspace(80.0, 12_000.0, 10);
        let gains: Vec<f64> = centers.iter().map(|&f| -2.0 + 1.5 * f.log2()).collect();
        let curv = log_frequency_gain_curvature(&gains, &centers);
        assert_eq!(curv.len(), 8);
        assert!(curv.iter().all(|c| c.abs() < 1e-12));
    }

    #[test]
    fn adjacent_gain_limits_respect_slope_and_diff_cap() {
        let centers = [100.0, 125.0, 1000.0];
        let limits = adjacent_gain_limits(&centers);
        assert_eq!(limits.len(), 2);
        assert!(limits[0] < MAX_ADJ_GAIN_DIFF_DB);
        assert_eq!(limits[1], MAX_ADJ_GAIN_DIFF_DB);
    }

    #[test]
    fn flat_spectrum_to_flat_target_stays_near_zero() {
        let freqs = geomspace(20.0, 20_000.0, 256);
        let measured = vec![-70.0; freqs.len()];
        let target = vec![0.0; freqs.len()];
        let req = OptimizerRequest {
            freqs: &freqs,
            measured_db: &measured,
            target_db: &target,
            spectral_repeatability: None,
            spectral_uncertainty_db: None,
            phonetic_coverage: None,
            voiced_window_ratio: 1.0,
            analysis_confidence: None,
            global_snr_db: None,
            spectral_snr_db: None,
            noise_reference_source: "unavailable",
            noise_reference_quality: 1.0,
            noise_reference_status: "usable",
            noise_reference_reasons: Vec::new(),
            target_profile: "flat:static",
            used_spectrum_fallback: false,
            smoothing_strength: "conservative",
            tilt_policy: "preserve",
            sample_rate: SAMPLE_RATE,
        };
        let res = calculate_eq_bands_fit(&req, || Ok(())).expect("flat fit succeeds");
        assert_eq!(res.band_gains.len(), NUM_EQ_BANDS);
        assert!(res.band_gains.iter().all(|g| g.abs() < 1e-6));
        assert!(res.nonlinear_solver_success);
        assert!(res.constraint_solver_success);
    }

    #[test]
    fn bassy_spectrum_converges_and_respects_bounds() {
        let freqs = geomspace(20.0, 20_000.0, 256);
        let measured: Vec<f64> = freqs
            .iter()
            .map(|&f| -70.0 + 10.0 / (1.0 + (f / 200.0).powi(2)))
            .collect();
        let target = vec![0.0; freqs.len()];
        let req = OptimizerRequest {
            freqs: &freqs,
            measured_db: &measured,
            target_db: &target,
            spectral_repeatability: None,
            spectral_uncertainty_db: None,
            phonetic_coverage: None,
            voiced_window_ratio: 1.0,
            analysis_confidence: None,
            global_snr_db: None,
            spectral_snr_db: None,
            noise_reference_source: "unavailable",
            noise_reference_quality: 1.0,
            noise_reference_status: "usable",
            noise_reference_reasons: Vec::new(),
            target_profile: "flat:static",
            used_spectrum_fallback: false,
            smoothing_strength: "conservative",
            tilt_policy: "preserve",
            sample_rate: SAMPLE_RATE,
        };
        let res = calculate_eq_bands_fit(&req, || Ok(())).expect("bassy fit succeeds");
        assert!(res.nonlinear_solver_success);
        assert!(res.constraint_solver_success);
        assert!(res.band_gains.iter().all(|g| g.is_finite()));
        let limits = adjacent_gain_limits(&res.band_freqs);
        assert!(gains_within_adjacent_limits(&res.band_gains, &limits, 1e-9));
        assert!(res.max_adjacent_gain_difference_db <= MAX_ADJ_GAIN_DIFF_DB + 1e-9);
    }

    #[test]
    fn cancellation_stops_optimizer_immediately() {
        let freqs = geomspace(20.0, 20_000.0, 128);
        let measured = vec![-70.0; freqs.len()];
        let target = vec![0.0; freqs.len()];
        let req = OptimizerRequest {
            freqs: &freqs,
            measured_db: &measured,
            target_db: &target,
            spectral_repeatability: None,
            spectral_uncertainty_db: None,
            phonetic_coverage: None,
            voiced_window_ratio: 1.0,
            analysis_confidence: None,
            global_snr_db: None,
            spectral_snr_db: None,
            noise_reference_source: "unavailable",
            noise_reference_quality: 1.0,
            noise_reference_status: "usable",
            noise_reference_reasons: Vec::new(),
            target_profile: "static",
            used_spectrum_fallback: false,
            smoothing_strength: "conservative",
            tilt_policy: "preserve",
            sample_rate: SAMPLE_RATE,
        };
        let err = calculate_eq_bands_fit(&req, || Err(OptimizerError::Cancelled)).unwrap_err();
        assert_eq!(err, OptimizerError::Cancelled);
    }

    #[test]
    fn invalid_inputs_are_rejected() {
        assert!(validated_unit_interval(1.1, "x").is_err());
        assert!(validated_unit_interval(f64::NAN, "x").is_err());
        assert_eq!(validated_unit_interval(0.5, "x").unwrap(), 0.5);
        assert!(build_fit_context(
            &[100.0, 200.0, 400.0],
            &[0.0; 3],
            &[0.0; 3],
            "bogus",
            "off",
            None
        )
        .is_err());
    }

    #[test]
    fn low_capture_confidence_abstains_with_expected_reason() {
        let freqs = geomspace(20.0, 20_000.0, 128);
        let measured: Vec<f64> = freqs.iter().map(|&f| -70.0 + 3.0 * f.ln().sin()).collect();
        let target = vec![0.0; freqs.len()];
        let req = OptimizerRequest {
            freqs: &freqs,
            measured_db: &measured,
            target_db: &target,
            spectral_repeatability: None,
            spectral_uncertainty_db: None,
            phonetic_coverage: None,
            voiced_window_ratio: 1.0,
            analysis_confidence: Some(0.1),
            global_snr_db: None,
            spectral_snr_db: None,
            noise_reference_source: "unavailable",
            noise_reference_quality: 1.0,
            noise_reference_status: "usable",
            noise_reference_reasons: Vec::new(),
            target_profile: "static",
            used_spectrum_fallback: false,
            smoothing_strength: "conservative",
            tilt_policy: "preserve",
            sample_rate: SAMPLE_RATE,
        };
        let res = calculate_eq_bands_fit(&req, || Ok(())).unwrap();
        assert_eq!(res.recommendation_status, "abstain");
        assert!(!res.apply_recommended);
        assert!(res
            .abstention_reasons
            .contains(&"capture quality score is too low".to_string()));
        assert!(res.band_gains.iter().all(|&g| g == 0.0));
    }

    #[test]
    fn truncated_gaussian_matches_full_kernel_and_p2_guards() {
        let freqs = geomspace(20.0, 20_000.0, 256);
        let values: Vec<f64> = freqs
            .iter()
            .map(|&f| (f.log2() * 1.3).sin() * 4.0)
            .collect();
        let fast = smooth_log_frequency_values(&freqs, &values, 0.16);
        let log_freqs: Vec<f64> = freqs.iter().map(|&f| f.max(20.0).log2()).collect();
        for (i, &c) in log_freqs.iter().enumerate() {
            let mut ws = 0.0;
            let mut wv = 0.0;
            for (&lf, &v) in log_freqs.iter().zip(values.iter()) {
                let d = (lf - c) / 0.16;
                let w = (-0.5 * d * d).exp();
                ws += w;
                wv += w * v;
            }
            assert!((fast[i] - wv / ws).abs() < 1e-12);
        }

        // joint_gain_q_residuals rejects wrong-length params vector.
        let err = joint_gain_q_residuals(
            &[0.0; 25],
            &freqs,
            &values,
            &values,
            &[100.0; NUM_EQ_BANDS],
            &vec![1.0; freqs.len()],
            &[1.0; NUM_EQ_BANDS],
            SAMPLE_RATE,
        )
        .unwrap_err();
        assert!(err.contains("length"));
    }
}
