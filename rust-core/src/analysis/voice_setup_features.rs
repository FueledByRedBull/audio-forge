//! Signal feature extraction, clipping detection, K-weighted LUFS windowing,
//! gate/de-esser/compressor recommendations, and loudness-to-headroom fitting
//! ported from `mic_eq.analysis.voice_setup` (lines 1-1075).
//!
//! Pure-Rust structs and functions are exported for Wave 2E (`voice_setup.rs`),
//! and `#[pyfunction]` wrappers are registered via [`register`] with every
//! entry point running under [`crate::catch_panic`].

use std::collections::HashMap;
use std::f64::consts::PI;

use pyo3::exceptions::{PyKeyError, PyOverflowError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PyFloat, PyInt, PyMapping};

use super::deesser_fusion::{
    persistent_shape_evidence, predict_clip_probability, predict_frame_probabilities,
    PersistentShapeEvidence, CLIP_FEATURE_NAMES, ENABLE_PROBABILITY_THRESHOLD,
    MODEL_VERSION as DEESSER_MODEL_VERSION,
};
use super::headroom::{
    headroom_excess_db, HEADROOM_TARGET_DB, NATIVE_SAFETY_METRICS, TRUE_PEAK_GAIN_REDUCTION_WARN_DB,
};
use super::noise_reference::MIN_NOISE_DURATION_S;
use super::spectral_ops::{
    cached_r2c_plan, hanning_window, np_clip_nan, np_median, np_percentile, rfft_mag_sq_frames,
    rfftfreq, VAD_SPEECH_EVIDENCE_THRESHOLD, VAD_STRONG_SPEECH_THRESHOLD,
};
use super::{
    band_mean, clamp, map_causal_vad_probabilities, numpy_mean, numpy_sum, pairwise_sum_sq,
    reduced_rates, resample_poly,
};
use crate::audio::processor::python_api::{
    run_simulate_auto_eq_chain, OfflineChainMetrics, OfflineChainParams,
};
use crate::catch_panic;
use crate::config_ranges as defaults;
use crate::py_buffer::{
    extract_bool_flat, extract_f64_flat, flattened_f64, to_py_bool_list, to_py_f64_array,
    to_py_f64_matrix, to_py_i64_array,
};

pub const NOISE_MIN_DURATION_S: f64 = MIN_NOISE_DURATION_S;
pub const SPEECH_MIN_DURATION_S: f64 = 3.0;
pub const FRAME_MS: f64 = 40.0;
pub const HOP_MS: f64 = 20.0;
pub const SUPPRESSOR_DULLING_THRESHOLD_DB: f64 = 6.0;
pub const SUPPRESSOR_DULLING_MIN_FRAMES: usize = 8;
pub const DULLING_FRAME: usize = 1024;
pub const DULLING_HOP: usize = 512;
pub const TONAL_CHECK_BYPASSES_SUPPRESSOR: bool = true;
pub const CLIP_LEVEL: f64 = 0.999;
pub const CLIP_FLAT_TOP_S: f64 = 0.000125;
pub const CLIP_MAX_EVENTS: usize = 20;
pub const LIMITER_ALLOWANCE_DB: f64 = 3.0;

pub const GATE_MODE_LABELS: [(i64, &str); 3] =
    [(0, "Threshold Only"), (1, "VAD Assisted"), (2, "VAD Only")];

const LOUDNESS_REFERENCE_RATE: i64 = 48_000;
const MOMENTARY_WINDOW_SAMPLES: usize = 19_200; // 400 ms at 48 kHz
const MOMENTARY_HOP_SAMPLES: usize = 4_800; // 100 ms at 48 kHz
const SHORT_TERM_WINDOW_SAMPLES: usize = 144_000; // 3.0 s at 48 kHz
const SHORT_TERM_HOP_SAMPLES: usize = 48_000; // 1.0 s at 48 kHz

/// Target dynamics profile matching `DYNAMICS_PROFILES` in `voice_setup.py`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DynamicsProfile {
    pub target_p95_db: f64,
    pub target_median_db: f64,
    pub peak_cap_db: f64,
    pub ratio_scale: f64,
}

pub const DYNAMICS_PROFILE_GENTLE: DynamicsProfile = DynamicsProfile {
    target_p95_db: 2.0,
    target_median_db: 0.7,
    peak_cap_db: 6.0,
    ratio_scale: 0.82,
};

pub const DYNAMICS_PROFILE_BALANCED: DynamicsProfile = DynamicsProfile {
    target_p95_db: 3.5,
    target_median_db: 1.4,
    peak_cap_db: 8.0,
    ratio_scale: 1.0,
};

pub const DYNAMICS_PROFILE_DENSE: DynamicsProfile = DynamicsProfile {
    target_p95_db: 5.5,
    target_median_db: 2.5,
    peak_cap_db: 10.0,
    ratio_scale: 1.22,
};

pub const DYNAMICS_PROFILES: [(&str, DynamicsProfile); 3] = [
    ("gentle", DYNAMICS_PROFILE_GENTLE),
    ("balanced", DYNAMICS_PROFILE_BALANCED),
    ("dense", DYNAMICS_PROFILE_DENSE),
];

/// Look up a named dynamics profile, falling back to `"balanced"`.
pub fn dynamics_profile(name: &str) -> (&'static str, DynamicsProfile) {
    match name {
        "gentle" => ("gentle", DYNAMICS_PROFILE_GENTLE),
        "dense" => ("dense", DYNAMICS_PROFILE_DENSE),
        _ => ("balanced", DYNAMICS_PROFILE_BALANCED),
    }
}

/// Robust per-band speech energy medians in dB.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BandEnergyDb {
    pub low: f64,
    pub body: f64,
    pub presence: f64,
    pub sibilance: f64,
}

/// Frame- and clip-level sibilance evidence extracted for de-esser setup.
#[derive(Debug, Clone, PartialEq)]
pub struct DeesserFrameEvidence {
    pub available: bool,
    pub confidence: f64,
    pub frame_probabilities: Vec<f64>,
    /// Flat row-major `(frame_feature_rows_count x 6)` array.
    pub frame_feature_rows: Vec<f64>,
    pub frame_feature_rows_count: usize,
    pub frame_indices: Vec<usize>,
    pub frame_probability_p90: Option<f64>,
    pub frame_probability_top_mean: Option<f64>,
    pub temporal_score: Option<f64>,
    pub absolute_hf_strength_p90: Option<f64>,
    pub noise_reliability_p90: Option<f64>,
    pub excess_p90_db: f64,
    pub temporal_contrast_db: f64,
    pub candidate_frame_ratio: f64,
    pub candidate_snr_db: f64,
    pub peak_hz: f64,
    pub candidate_spectrum_db: Option<Vec<f64>>,
    pub candidate_freqs: Option<Vec<f64>>,
    pub persistent_shape: PersistentShapeEvidence,
}

/// Output of [`vad_masked_speech_features`].
#[derive(Debug, Clone, PartialEq)]
pub struct SpeechFeatures {
    pub frame_db: Vec<f64>,
    pub active_frame_mask: Vec<bool>,
    pub intra_phrase_gaps_ms: Vec<f64>,
    pub active_duration_s: f64,
    pub active_ratio: f64,
    pub vad_probability_used: bool,
    pub vad_active_frame_ratio: f64,
    pub short_term_lufs: f64,
    pub short_term_window_count: usize,
    pub short_term_lufs_source: &'static str,
    pub momentary_lufs: f64,
    pub active_loudness_spread_db: f64,
    /// Compatibility alias for `active_loudness_spread_db`.
    pub loudness_range_db: f64,
    pub loudness_window_count: usize,
    pub band_energy_db: BandEnergyDb,
    pub sibilance_excess_db: f64,
    pub deesser_frame_evidence: DeesserFrameEvidence,
}

/// Input parameters for [`recommend_gate_settings`].
#[derive(Debug, Clone, PartialEq)]
pub struct GateRecommendationInput<'a> {
    pub vad_available: bool,
    pub noise_rms_db: f64,
    pub speech_floor_db: f64,
    pub speech_body_db: f64,
    pub speech_snr_db: f64,
    pub speech_dynamic_range_db: f64,
    pub range_db: f64,
    pub noise_p95_db: Option<f64>,
    pub noise_rms_spread_db: Option<f64>,
    pub intra_phrase_gaps_ms: Option<&'a [f64]>,
}

/// Recommended noise-gate settings.
#[derive(Debug, Clone, PartialEq)]
pub struct GateRecommendation {
    pub enabled: bool,
    pub threshold_db: f64,
    pub attack_ms: f64,
    pub release_ms: f64,
    pub range_db: f64,
    pub gate_mode: i64,
    pub vad_threshold: f64,
    pub vad_hold_time_ms: f64,
    pub vad_pre_gain: f64,
    pub auto_threshold_enabled: bool,
    pub gate_margin_db: f64,
}

/// Factory defaults consulted when persistent HF resonance enables the de-esser.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DeesserFactoryDefaults {
    pub auto_amount: f64,
    pub low_cut_hz: f64,
    pub high_cut_hz: f64,
    pub max_reduction_db: f64,
}

impl Default for DeesserFactoryDefaults {
    fn default() -> Self {
        Self {
            auto_amount: defaults::DEESSER_AUTO_AMOUNT_DEFAULT,
            low_cut_hz: defaults::DEESSER_LOW_CUT_DEFAULT_HZ,
            high_cut_hz: defaults::DEESSER_HIGH_CUT_DEFAULT_HZ,
            max_reduction_db: defaults::DEESSER_MAX_REDUCTION_DEFAULT_DB,
        }
    }
}

/// Optional persistent-shape subset consumed by [`recommend_deesser_settings`].
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct PersistentShapeInput {
    pub supported: bool,
    pub score: Option<f64>,
}

/// Frame-evidence summary consumed by [`recommend_deesser_settings`].
#[derive(Debug, Clone, PartialEq, Default)]
pub struct DeesserEvidenceInput<'a> {
    pub available: bool,
    pub excess_p90_db: Option<f64>,
    pub peak_hz: Option<f64>,
    pub frame_probability_p90: f64,
    pub frame_probability_top_mean: f64,
    pub candidate_frame_ratio: f64,
    pub temporal_score: f64,
    pub absolute_hf_strength_p90: f64,
    pub noise_reliability_p90: f64,
    pub temporal_contrast_db: f64,
    pub candidate_snr_db: f64,
    pub candidate_freqs: Option<&'a [f64]>,
    pub candidate_spectrum_db: Option<&'a [f64]>,
    pub persistent_shape: PersistentShapeInput,
}

impl<'a> DeesserEvidenceInput<'a> {
    /// Borrow fields from an extracted [`DeesserFrameEvidence`].
    pub fn from_extracted(ev: &'a DeesserFrameEvidence) -> Self {
        Self {
            available: ev.available,
            excess_p90_db: Some(ev.excess_p90_db),
            peak_hz: Some(ev.peak_hz),
            frame_probability_p90: ev.frame_probability_p90.unwrap_or(0.0),
            frame_probability_top_mean: ev.frame_probability_top_mean.unwrap_or(0.0),
            candidate_frame_ratio: ev.candidate_frame_ratio,
            temporal_score: ev.temporal_score.unwrap_or(0.0),
            absolute_hf_strength_p90: ev.absolute_hf_strength_p90.unwrap_or(0.0),
            noise_reliability_p90: ev.noise_reliability_p90.unwrap_or(0.0),
            temporal_contrast_db: ev.temporal_contrast_db,
            candidate_snr_db: ev.candidate_snr_db,
            candidate_freqs: ev.candidate_freqs.as_deref(),
            candidate_spectrum_db: ev.candidate_spectrum_db.as_deref(),
            persistent_shape: PersistentShapeInput {
                supported: ev.persistent_shape.supported,
                score: ev.persistent_shape.score,
            },
        }
    }
}

/// Recommended de-esser settings.
#[derive(Debug, Clone, PartialEq)]
pub struct DeesserRecommendation {
    pub enabled: bool,
    pub auto_enabled: bool,
    pub auto_amount: f64,
    pub low_cut_hz: f64,
    pub high_cut_hz: f64,
    pub threshold_db: f64,
    pub ratio: f64,
    pub attack_ms: f64,
    pub release_ms: f64,
    pub max_reduction_db: f64,
}

/// Diagnostics returned alongside [`DeesserRecommendation`].
#[derive(Debug, Clone, PartialEq)]
pub struct DeesserDiagnostics {
    pub enabled: bool,
    pub sibilance_excess_db: f64,
    pub peak_hz: f64,
    pub frame_evidence_available: bool,
    pub frame_evidence_confidence: f64,
    pub detection_probability: f64,
    pub enable_probability_threshold: f64,
    pub model_version: &'static str,
    pub clip_features: [(&'static str, f64); 6],
    pub invalid_evidence: bool,
    pub persistent_shape_applied: bool,
    pub temporal_contrast_db: f64,
    pub candidate_frame_ratio: f64,
    pub candidate_snr_db: f64,
}

/// Input parameters for [`recommend_compressor_settings`].
#[derive(Debug, Clone, PartialEq)]
pub struct CompressorRecommendationInput<'a> {
    pub speech_body_db: f64,
    pub speech_loudness_lufs: f64,
    pub loudness_range_db: f64,
    pub speech_snr_db: f64,
    pub capture_confidence: f64,
    pub dynamics_intensity: &'a str,
    pub custom_target_p95_db: f64,
    pub custom_peak_cap_db: f64,
    pub target_lufs: Option<f64>,
    pub capture_reliable: bool,
    pub speech_peak_db: Option<f64>,
}

/// Recommended compressor settings.
#[derive(Debug, Clone, PartialEq)]
pub struct CompressorRecommendation {
    pub enabled: bool,
    pub threshold_db: f64,
    pub ratio: f64,
    pub attack_ms: f64,
    pub release_ms: f64,
    pub makeup_gain_db: f64,
    pub adaptive_release: bool,
    pub base_release_ms: f64,
    pub auto_makeup_enabled: bool,
    pub target_lufs: f64,
    pub sidechain_highpass_enabled: bool,
    pub measured_short_term_lufs: f64,
    pub measured_loudness_range_db: f64,
    pub dynamics_intensity: String,
    pub target_p95_reduction_db: f64,
    pub peak_reduction_cap_db: f64,
}

/// Diagnostics returned alongside [`CompressorRecommendation`].
#[derive(Debug, Clone, PartialEq)]
pub struct CompressorRecommendationDiagnostics {
    pub auto_makeup_enabled: bool,
    pub target_lufs: f64,
    pub dynamics_intensity: String,
    pub target_p95_reduction_db: f64,
    pub target_median_reduction_db: f64,
    pub peak_reduction_cap_db: f64,
}

/// The three safety metrics read from a simulation result.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HeadroomMetrics {
    pub pre_limiter_true_peak_headroom_db: f64,
    pub limiter_gain_reduction_db: f64,
    pub true_peak_limiter_gain_reduction_db: f64,
}

impl HeadroomMetrics {
    #[allow(dead_code)]
    pub(crate) fn from_offline_chain_metrics(metrics: &OfflineChainMetrics) -> Self {
        Self {
            pre_limiter_true_peak_headroom_db: f64::from(metrics.pre_limiter_true_peak_headroom_db),
            limiter_gain_reduction_db: f64::from(metrics.limiter_gain_reduction_db),
            true_peak_limiter_gain_reduction_db: f64::from(
                metrics.true_peak_limiter_gain_reduction_db,
            ),
        }
    }

    fn all_finite(self) -> bool {
        self.pre_limiter_true_peak_headroom_db.is_finite()
            && self.limiter_gain_reduction_db.is_finite()
            && self.true_peak_limiter_gain_reduction_db.is_finite()
    }
}

/// Weighted geometric mean of `(value, weight)` pairs clipped to `[0, 1]` with `0.03` floor.
pub fn bounded_quality_score(components: &[(f64, f64)]) -> f64 {
    if components.is_empty() {
        return 0.0;
    }
    let values: Vec<f64> = components
        .iter()
        .map(|&(v, _)| np_clip_nan(v, 0.0, 1.0))
        .collect();
    let weights: Vec<f64> = components
        .iter()
        .map(|&(_, w)| if w > 0.0 { w } else { 0.0 })
        .collect();
    let total_w = numpy_sum(&weights);
    if total_w <= 0.0 {
        return 0.0;
    }
    let terms: Vec<f64> = values
        .iter()
        .zip(&weights)
        .map(|(&v, &w)| {
            let floored = if v.is_nan() {
                f64::NAN
            } else if v > 0.03 {
                v
            } else {
                0.03
            };
            (w / total_w) * floored.ln()
        })
        .collect();
    numpy_sum(&terms).exp()
}

/// Overall RMS level in dBFS with `1e-9` amplitude floor (`-120 dB` when empty).
pub fn rms_db(audio: &[f64]) -> f64 {
    if audio.is_empty() {
        return -120.0;
    }
    let mean_sq = (0.0 + pairwise_sum_sq(audio)) / audio.len() as f64;
    20.0 * (mean_sq.sqrt() + 1e-9).log10()
}

/// Peak sample level in dBFS with `1e-9` amplitude floor (`-120 dB` when empty).
pub fn peak_db(audio: &[f64]) -> f64 {
    if audio.is_empty() {
        return -120.0;
    }
    let mut peak = 0.0_f64;
    for &x in audio {
        let a = x.abs();
        if a.is_nan() {
            return f64::NAN;
        }
        if a > peak {
            peak = a;
        }
    }
    20.0 * (peak + 1e-9).log10()
}

/// Whether a raw setup capture is non-finite or held at full scale.
///
/// Mirrors `voice_setup.raw_capture_is_clipped`: a flat top is a contiguous run
/// at or above [`CLIP_LEVEL`] lasting `max(2, round(sample_rate * CLIP_FLAT_TOP_S))`
/// samples, or more than [`CLIP_MAX_EVENTS`] separate runs of any length.
pub fn raw_capture_is_clipped(audio: &[f64], sample_rate: i64) -> bool {
    let flat_top = (sample_rate as f64 * CLIP_FLAT_TOP_S)
        .round_ties_even()
        .max(2.0) as usize;
    let mut in_run = false;
    let mut run_len = 0usize;
    let mut run_count = 0usize;
    for &sample in audio {
        if !sample.is_finite() {
            return true;
        }
        if sample.abs() >= CLIP_LEVEL {
            if !in_run {
                in_run = true;
                run_len = 1;
                run_count += 1;
                if run_count > CLIP_MAX_EVENTS {
                    return true;
                }
            } else {
                run_len += 1;
            }
            if run_len >= flat_top {
                return true;
            }
        } else {
            in_run = false;
            run_len = 0;
        }
    }
    false
}

/// Per-frame RMS in dB using `FRAME_MS` (40 ms) windows and `HOP_MS` (20 ms) hops.
///
/// Matches `voice_setup._frame_rms_db`.
pub fn frame_rms_db(audio: &[f64], sample_rate: i64) -> Vec<f64> {
    let frame_size = ((sample_rate as f64 * FRAME_MS / 1000.0) as isize).max(256) as usize;
    let hop_size = ((sample_rate as f64 * HOP_MS / 1000.0) as isize).max(128) as usize;
    if audio.len() < frame_size {
        return vec![rms_db(audio)];
    }
    let n_frames = (audio.len() - frame_size) / hop_size + 1;
    let mut out = Vec::with_capacity(n_frames);
    for f in 0..n_frames {
        let start = f * hop_size;
        let power = (0.0 + pairwise_sum_sq(&audio[start..start + frame_size])) / frame_size as f64;
        out.push(10.0 * (power + 1e-12).log10());
    }
    out
}

/// Median active-frame gain delta (`output_db - frame_db`), or `0.0` with `< 3` valid frames.
pub fn active_speech_gain_db(
    frame_db: &[f64],
    active_frame_mask: &[bool],
    output_db: &[f64],
) -> f64 {
    let count = frame_db
        .len()
        .min(active_frame_mask.len())
        .min(output_db.len());
    let mut diffs = Vec::new();
    for i in 0..count {
        if active_frame_mask[i] && frame_db[i].is_finite() && output_db[i].is_finite() {
            diffs.push(output_db[i] - frame_db[i]);
        }
    }
    if diffs.len() < 3 {
        return 0.0;
    }
    np_median(&diffs)
}

fn bessel_i0(x: f64) -> f64 {
    let y = 0.25 * x * x;
    let mut term = 1.0_f64;
    let mut sum = 1.0_f64;
    for k in 1..=64 {
        let kf = k as f64;
        term *= y / (kf * kf);
        sum += term;
        if term <= sum * f64::EPSILON {
            break;
        }
    }
    sum
}

fn sinc(x: f64) -> f64 {
    if x == 0.0 {
        1.0
    } else {
        let px = PI * x;
        px.sin() / px
    }
}

/// Pure-Rust 10-lobe Kaiser-windowed sinc filter (`beta = 5.0`) matching
/// SciPy `resample_poly`'s default filter design for reduced rates `up`/`down`.
pub fn design_resample_taps(up: usize, down: usize) -> Vec<f64> {
    const BETA: f64 = 5.0;
    let max_rate = up.max(down);
    let half_length = 10 * max_rate;
    let len = 2 * half_length + 1;
    let cutoff = 1.0 / max_rate as f64;
    let inv_i0_beta = 1.0 / bessel_i0(BETA);
    let denom = (len - 1) as f64;
    let mut taps = Vec::with_capacity(len);
    for i in 0..len {
        let pos = i as f64 - half_length as f64;
        let u = (2.0 * i as f64 / denom) - 1.0;
        let arg = (1.0 - u * u).max(0.0).sqrt();
        let window = bessel_i0(BETA * arg) * inv_i0_beta;
        taps.push(sinc(pos * cutoff) * cutoff * window);
    }
    let total = numpy_sum(&taps);
    let scale = (up as f64) / total;
    for tap in &mut taps {
        *tap *= scale;
    }
    taps
}

/// Return the BS.1770 K-weighted signal at 48 kHz.
pub fn k_weighted_48k(audio: &[f64], sample_rate: i64) -> Result<Vec<f64>, &'static str> {
    if sample_rate <= 0 {
        return Err("sample_rate must be positive");
    }
    let mut signal = if sample_rate == LOUDNESS_REFERENCE_RATE {
        audio.to_vec()
    } else {
        let (up, down) = reduced_rates(LOUDNESS_REFERENCE_RATE as usize, sample_rate as usize)?;
        let taps = design_resample_taps(up, down);
        resample_poly(audio, up, down, &taps)?
    };
    crate::dsp::loudness::k_weighted_48k_inplace(&mut signal);
    Ok(signal)
}

/// Compute BS.1770 loudness values over sliding windows with at least 55% active frames.
pub fn active_loudness_windows(
    weighted: &[f64],
    active_mask: &[bool],
    window_samples: usize,
    hop_samples: usize,
) -> Vec<f64> {
    let mut values = Vec::new();
    if window_samples == 0 || hop_samples == 0 || weighted.len() < window_samples {
        return values;
    }
    let last_start = weighted.len() - window_samples;
    let mut start = 0usize;
    while start <= last_start {
        let stop = start + window_samples;
        let mask_stop = stop.min(active_mask.len());
        if mask_stop <= start {
            start += hop_samples;
            continue;
        }
        let mask_slice = &active_mask[start..mask_stop];
        let active_count = mask_slice.iter().filter(|&&b| b).count();
        if (active_count as f64 / mask_slice.len() as f64) >= 0.55 {
            let mean_square =
                (0.0 + pairwise_sum_sq(&weighted[start..stop])) / window_samples as f64;
            values.push(-0.691 + 10.0 * (mean_square + 1e-12).log10());
        }
        start += hop_samples;
    }
    values
}

fn dot_slice(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum()
}

fn argmax_first(values: &[f64]) -> usize {
    let mut best_idx = 0usize;
    let mut best_val = f64::NEG_INFINITY;
    for (idx, &val) in values.iter().enumerate() {
        if val > best_val || (idx == 0 && val.is_nan()) {
            best_val = val;
            best_idx = idx;
        }
    }
    best_idx
}

/// Extract posterior/energy-masked loudness, range, band, and de-esser features.
pub fn vad_masked_speech_features(
    speech: &[f64],
    sample_rate: i64,
    noise_rms_db: f64,
    vad_probabilities: Option<&[f64]>,
    noise_audio: Option<&[f64]>,
) -> Result<SpeechFeatures, String> {
    if sample_rate <= 0 {
        return Err("sample_rate must be positive".to_string());
    }
    let fs = sample_rate as f64;
    let frame_size = ((fs * FRAME_MS / 1000.0) as isize).max(256) as usize;
    let hop_size = ((fs * HOP_MS / 1000.0) as isize).max(128) as usize;

    let (starts, frame_len, frame_db) = if speech.len() < frame_size {
        let power = if speech.is_empty() {
            0.0
        } else {
            (0.0 + pairwise_sum_sq(speech)) / speech.len() as f64
        };
        (
            vec![0usize],
            speech.len(),
            vec![10.0 * (power + 1e-12).log10()],
        )
    } else {
        let n_frames = (speech.len() - frame_size) / hop_size + 1;
        let mut starts = Vec::with_capacity(n_frames);
        let mut frame_db = Vec::with_capacity(n_frames);
        for f in 0..n_frames {
            let start = f * hop_size;
            starts.push(start);
            let power =
                (0.0 + pairwise_sum_sq(&speech[start..start + frame_size])) / frame_size as f64;
            frame_db.push(10.0 * (power + 1e-12).log10());
        }
        (starts, frame_size, frame_db)
    };

    let p30 = np_percentile(&frame_db, 30.0);
    let adaptive_floor = (noise_rms_db + 6.0).max(p30 + 2.0);
    let energy_active_frames: Vec<bool> = frame_db.iter().map(|&db| db >= adaptive_floor).collect();

    let positions: Vec<i64> = (0..frame_db.len())
        .map(|i| (i * hop_size + frame_size) as i64)
        .collect();
    let frame_vad_probabilities: Option<Vec<f32>> = match vad_probabilities {
        Some(probs) => map_causal_vad_probabilities(probs, &positions, || {
            Ok::<_, std::convert::Infallible>(sample_rate)
        })
        .expect("infallible"),
        None => None,
    };

    let mut active_frames = energy_active_frames.clone();
    if let Some(ref vad_probs) = frame_vad_probabilities {
        let supported_floor = (noise_rms_db + 2.0).max(adaptive_floor - 4.0);
        let posterior_active: Vec<bool> = frame_db
            .iter()
            .zip(vad_probs.iter())
            .map(|(&db, &p)| {
                let pf = f64::from(p);
                (pf >= VAD_SPEECH_EVIDENCE_THRESHOLD && db >= supported_floor)
                    || pf >= VAD_STRONG_SPEECH_THRESHOLD
            })
            .collect();
        if posterior_active.iter().filter(|&&b| b).count() >= 6 {
            active_frames = posterior_active;
        }
    }

    if active_frames.len() >= 3 {
        let original = active_frames.clone();
        for (i, slot) in active_frames.iter_mut().enumerate() {
            let left = i > 0 && original[i - 1];
            let right = i + 1 < original.len() && original[i + 1];
            *slot = original[i] || left || right;
        }
    }

    let mut sample_mask = vec![false; speech.len()];
    for (&start, &active) in starts.iter().zip(&active_frames) {
        if active {
            let end = speech.len().min(start + frame_len);
            for slot in &mut sample_mask[start..end] {
                *slot = true;
            }
        }
    }
    let active_samples = sample_mask.iter().filter(|&&b| b).count();
    let active_duration_s = active_samples as f64 / sample_rate.max(1) as f64;
    let active_ratio = if sample_mask.is_empty() {
        0.0
    } else {
        active_samples as f64 / sample_mask.len() as f64
    };

    let weighted = k_weighted_48k(speech, sample_rate).map_err(str::to_string)?;
    let mut weighted_mask = if sample_rate == LOUDNESS_REFERENCE_RATE {
        sample_mask
    } else {
        let (up, down) = reduced_rates(LOUDNESS_REFERENCE_RATE as usize, sample_rate as usize)
            .map_err(str::to_string)?;
        let taps = design_resample_taps(up, down);
        let mask_f64: Vec<f64> = sample_mask
            .iter()
            .map(|&b| if b { 1.0 } else { 0.0 })
            .collect();
        resample_poly(&mask_f64, up, down, &taps)
            .map_err(str::to_string)?
            .into_iter()
            .map(|v| v >= 0.5)
            .collect()
    };
    weighted_mask.resize(weighted.len(), false);

    let mut momentary_loudness = active_loudness_windows(
        &weighted,
        &weighted_mask,
        MOMENTARY_WINDOW_SAMPLES,
        MOMENTARY_HOP_SAMPLES,
    );
    let short_term_loudness = active_loudness_windows(
        &weighted,
        &weighted_mask,
        SHORT_TERM_WINDOW_SAMPLES,
        SHORT_TERM_HOP_SAMPLES,
    );
    if momentary_loudness.is_empty() {
        let active_sq: Vec<f64> = weighted
            .iter()
            .zip(&weighted_mask)
            .filter_map(|(&s, &m)| m.then_some(s * s))
            .collect();
        let mean_square = if active_sq.is_empty() {
            0.0
        } else {
            numpy_mean(&active_sq)
        };
        momentary_loudness.push(-0.691 + 10.0 * (mean_square + 1e-12).log10());
    }
    let momentary_lufs = np_median(&momentary_loudness);
    let short_term_window_count = short_term_loudness.len();
    let (short_term_lufs, short_term_lufs_source) = if short_term_window_count > 0 {
        (np_median(&short_term_loudness), "short_term_3s")
    } else {
        (momentary_lufs, "momentary_400ms_fallback")
    };
    let active_loudness_spread_db = if momentary_loudness.len() >= 4 {
        np_percentile(&momentary_loudness, 95.0) - np_percentile(&momentary_loudness, 10.0)
    } else {
        0.0
    };

    let window = hanning_window(frame_size);
    let frequencies = rfftfreq(frame_size, 1.0 / fs);
    let n_bins = frequencies.len();

    let active_indices: Vec<usize> = active_frames
        .iter()
        .zip(&energy_active_frames)
        .enumerate()
        .filter_map(|(i, (&a, &e))| (a || e).then_some(i))
        .collect();

    let sibilance_band_hi = 10_000.0_f64.min(fs * 0.45);
    let band_masks: [Vec<usize>; 4] = [
        band_indices(&frequencies, 80.0, 250.0),
        band_indices(&frequencies, 250.0, 2000.0),
        band_indices(&frequencies, 2000.0, 5000.0),
        band_indices(&frequencies, 5000.0, sibilance_band_hi),
    ];
    let mut band_rows: [Vec<f64>; 4] = [
        Vec::with_capacity(active_indices.len()),
        Vec::with_capacity(active_indices.len()),
        Vec::with_capacity(active_indices.len()),
        Vec::with_capacity(active_indices.len()),
    ];

    let active_power = if active_indices.is_empty() {
        Vec::new()
    } else {
        let mut centered = vec![0.0; active_indices.len() * frame_size];
        for (row_idx, &frame_idx) in active_indices.iter().enumerate() {
            let start = starts[frame_idx];
            let end = speech.len().min(start + frame_len);
            let frame = &speech[start..end];
            let mean = if frame.is_empty() {
                0.0
            } else {
                numpy_mean(frame)
            };
            let dst = &mut centered[row_idx * frame_size..(row_idx + 1) * frame_size];
            for (d, &s) in dst.iter_mut().zip(frame.iter()) {
                *d = s - mean;
            }
        }
        let mut power = rfft_mag_sq_frames(&centered, active_indices.len(), frame_size, &window);
        for p in &mut power {
            *p += 1e-18;
        }
        let mut buf = Vec::new();
        for row_idx in 0..active_indices.len() {
            let row = &power[row_idx * n_bins..(row_idx + 1) * n_bins];
            for (b, indices) in band_masks.iter().enumerate() {
                buf.clear();
                for &bin_idx in indices {
                    buf.push(row[bin_idx]);
                }
                band_rows[b].push(10.0 * (numpy_sum(&buf) + 1e-18).log10());
            }
        }
        power
    };

    let median_or_floor = |vals: &[f64]| {
        if vals.is_empty() {
            -120.0
        } else {
            np_median(vals)
        }
    };
    let robust_bands = BandEnergyDb {
        low: median_or_floor(&band_rows[0]),
        body: median_or_floor(&band_rows[1]),
        presence: median_or_floor(&band_rows[2]),
        sibilance: median_or_floor(&band_rows[3]),
    };

    let persistent_shape = persistent_shape_evidence(speech, sample_rate);
    let mut deesser_evidence = DeesserFrameEvidence {
        available: false,
        confidence: 0.0,
        frame_probabilities: Vec::new(),
        frame_feature_rows: Vec::new(),
        frame_feature_rows_count: 0,
        frame_indices: Vec::new(),
        frame_probability_p90: None,
        frame_probability_top_mean: None,
        temporal_score: None,
        absolute_hf_strength_p90: None,
        noise_reliability_p90: None,
        excess_p90_db: -120.0,
        temporal_contrast_db: 0.0,
        candidate_frame_ratio: 0.0,
        candidate_snr_db: 0.0,
        peak_hz: 6500.0,
        candidate_spectrum_db: None,
        candidate_freqs: None,
        persistent_shape,
    };

    if !active_indices.is_empty() {
        let voice_ref_indices = band_indices(&frequencies, 250.0, 4500.0);
        let sib_hi = 9500.0_f64.min(fs * 0.45);
        let sib_indices = band_indices(&frequencies, 5000.0, sib_hi);
        if !voice_ref_indices.is_empty() && !sib_indices.is_empty() {
            let n_active = active_indices.len();
            let mut voice_reference_rows = Vec::with_capacity(n_active);
            let mut sibilance_rows = Vec::with_capacity(n_active);
            let mut excess_rows = Vec::with_capacity(n_active);
            let mut buf = Vec::with_capacity(voice_ref_indices.len().max(sib_indices.len()));

            for r in 0..n_active {
                let row = &active_power[r * n_bins..(r + 1) * n_bins];
                buf.clear();
                for &idx in &voice_ref_indices {
                    buf.push(row[idx]);
                }
                let vr_db = 10.0 * (numpy_sum(&buf) + 1e-18).log10();

                buf.clear();
                for &idx in &sib_indices {
                    buf.push(row[idx]);
                }
                let sib_db = 10.0 * (numpy_sum(&buf) + 1e-18).log10();

                voice_reference_rows.push(vr_db);
                sibilance_rows.push(sib_db);
                excess_rows.push(sib_db - vr_db);
            }

            let mut noise_sibilance_db = np_percentile(&sibilance_rows, 10.0);
            if let Some(noise_arr) = noise_audio {
                if noise_arr.len() >= frame_size {
                    let n_noise = (noise_arr.len() - frame_size) / hop_size + 1;
                    let mut noise_levels = Vec::with_capacity(n_noise);
                    if frame_size == 1 {
                        let w = window[0];
                        for nf in 0..n_noise {
                            let start = nf * hop_size;
                            let frame = &noise_arr[start..start + 1];
                            let mean = numpy_mean(frame);
                            let x = (frame[0] - mean) * w;
                            let p = x * x;
                            buf.clear();
                            for &idx in &sib_indices {
                                if idx == 0 {
                                    buf.push(p + 1e-18);
                                }
                            }
                            noise_levels.push(10.0 * (numpy_sum(&buf) + 1e-18).log10());
                        }
                    } else {
                        let plan = cached_r2c_plan(frame_size);
                        let mut input = plan.make_input_vec();
                        let mut spectrum = plan.make_output_vec();
                        let mut scratch = plan.make_scratch_vec();
                        for nf in 0..n_noise {
                            let start = nf * hop_size;
                            let frame = &noise_arr[start..start + frame_size];
                            let mean = numpy_mean(frame);
                            for ((dst, &s), &w) in
                                input.iter_mut().zip(frame.iter()).zip(window.iter())
                            {
                                *dst = (s - mean) * w;
                            }
                            plan.process_with_scratch(&mut input, &mut spectrum, &mut scratch)
                                .expect("realfft buffers come from plan");
                            buf.clear();
                            for &idx in &sib_indices {
                                let c = spectrum[idx];
                                buf.push(c.re * c.re + c.im * c.im + 1e-18);
                            }
                            noise_levels.push(10.0 * (numpy_sum(&buf) + 1e-18).log10());
                        }
                    }
                    if !noise_levels.is_empty() {
                        noise_sibilance_db = np_median(&noise_levels);
                    }
                }
            }

            let sibilance_snr_rows: Vec<f64> = sibilance_rows
                .iter()
                .map(|&s| s - noise_sibilance_db)
                .collect();
            let excess_median = np_median(&excess_rows);
            let excess_p90 = np_percentile(&excess_rows, 90.0);
            let temporal_contrast = (excess_p90 - excess_median).max(0.0);

            let local_freqs: Vec<f64> = sib_indices.iter().map(|&idx| frequencies[idx]).collect();
            let mut frame_feature_rows = Vec::with_capacity(n_active * 6);
            let mut col0 = Vec::with_capacity(n_active);
            let mut col2 = Vec::with_capacity(n_active);
            let mut local_p = Vec::with_capacity(sib_indices.len());
            let mut local_db = Vec::with_capacity(sib_indices.len());

            for r in 0..n_active {
                let row = &active_power[r * n_bins..(r + 1) * n_bins];
                local_p.clear();
                local_db.clear();
                let mut max_db = f64::NEG_INFINITY;
                for &idx in &sib_indices {
                    let p = row[idx];
                    local_p.push(p);
                    let db = 10.0 * p.max(1e-18).log10();
                    if db > max_db {
                        max_db = db;
                    }
                    local_db.push(db);
                }
                let peak_local_idx = argmax_first(&local_p);
                let peak_freq = local_freqs[peak_local_idx];
                let peak_prominence_db = max_db - np_median(&local_db);
                let unvoiced_evidence = match &frame_vad_probabilities {
                    Some(vad_probs) => {
                        1.0 - np_clip_nan(f64::from(vad_probs[active_indices[r]]), 0.0, 1.0)
                    }
                    None => 0.5,
                };
                let log_ratio = (peak_freq.max(1.0) / 6500.0).log2() / 0.70;
                let peak_location_score = (-0.5 * log_ratio * log_ratio).exp();

                let f0 = np_clip_nan((excess_rows[r] - 0.50) / 5.0, 0.0, 1.0);
                let f1 = np_clip_nan((excess_rows[r] - excess_median - 0.20) / 3.0, 0.0, 1.0);
                let f2 = np_clip_nan((sibilance_snr_rows[r] - 3.0) / 15.0, 0.0, 1.0);
                let f3 = unvoiced_evidence;
                let f4 = np_clip_nan((peak_prominence_db - 1.0) / 8.0, 0.0, 1.0);
                let f5 = np_clip_nan(peak_location_score, 0.0, 1.0);
                col0.push(f0);
                col2.push(f2);
                frame_feature_rows.extend_from_slice(&[f0, f1, f2, f3, f4, f5]);
            }

            let frame_probabilities =
                predict_frame_probabilities(&frame_feature_rows, n_active, 6)?;
            let candidate_ratio = numpy_mean(&frame_probabilities);
            let probability_sum = numpy_sum(&frame_probabilities).max(1e-9);
            let candidate_snr =
                dot_slice(&frame_probabilities, &sibilance_snr_rows) / probability_sum;

            let weights: Vec<f64> = frame_probabilities.iter().map(|&p| p.max(1e-6)).collect();
            let weight_sum = numpy_sum(&weights);
            let mut candidate_spectrum = vec![0.0; n_bins];
            for r in 0..n_active {
                let row = &active_power[r * n_bins..(r + 1) * n_bins];
                let w = weights[r];
                for (dst, &val) in candidate_spectrum.iter_mut().zip(row.iter()) {
                    *dst += val * w;
                }
            }
            for dst in &mut candidate_spectrum {
                *dst /= weight_sum;
            }
            let candidate_spectrum_db: Vec<f64> = candidate_spectrum
                .iter()
                .map(|&p| 10.0 * p.max(1e-18).log10())
                .collect();
            let cand_sib: Vec<f64> = sib_indices
                .iter()
                .map(|&idx| candidate_spectrum[idx])
                .collect();
            let peak_hz = local_freqs[argmax_first(&cand_sib)];

            let temporal_score = clamp((temporal_contrast - 0.50) / 2.5, 0.0, 1.0);
            let frame_p90 = np_percentile(&frame_probabilities, 90.0);
            let top_count = ((frame_probabilities.len() as f64) * 0.10).ceil().max(1.0) as usize;
            let mut sorted_probs = frame_probabilities.clone();
            sorted_probs.sort_unstable_by(f64::total_cmp);
            let frame_top_mean = numpy_mean(&sorted_probs[sorted_probs.len() - top_count..]);

            deesser_evidence.available = true;
            deesser_evidence.confidence = frame_p90;
            deesser_evidence.frame_probabilities = frame_probabilities;
            deesser_evidence.frame_feature_rows = frame_feature_rows;
            deesser_evidence.frame_feature_rows_count = n_active;
            deesser_evidence.frame_indices = active_indices;
            deesser_evidence.frame_probability_p90 = Some(frame_p90);
            deesser_evidence.frame_probability_top_mean = Some(frame_top_mean);
            deesser_evidence.temporal_score = Some(temporal_score);
            deesser_evidence.absolute_hf_strength_p90 = Some(np_percentile(&col0, 90.0));
            deesser_evidence.noise_reliability_p90 = Some(np_percentile(&col2, 90.0));
            deesser_evidence.excess_p90_db = excess_p90;
            deesser_evidence.temporal_contrast_db = temporal_contrast;
            deesser_evidence.candidate_frame_ratio = candidate_ratio;
            deesser_evidence.candidate_snr_db = candidate_snr;
            deesser_evidence.peak_hz = peak_hz;
            deesser_evidence.candidate_spectrum_db = Some(candidate_spectrum_db);
            deesser_evidence.candidate_freqs = Some(frequencies);
        }
    }

    let mut intra_phrase_gaps_ms = Vec::new();
    let first_active = active_frames.iter().position(|&b| b);
    let last_active = active_frames.iter().rposition(|&b| b);
    if let (Some(first), Some(last)) = (first_active, last_active) {
        if first < last {
            let mut run_len = 0usize;
            for &is_active in &active_frames[first..=last] {
                if !is_active {
                    run_len += 1;
                } else if run_len > 0 {
                    let gap_ms = run_len as f64 * HOP_MS;
                    if gap_ms < 400.0 {
                        intra_phrase_gaps_ms.push(gap_ms);
                    }
                    run_len = 0;
                }
            }
        }
    }

    let vad_active_frame_ratio = match &frame_vad_probabilities {
        Some(probs) if !probs.is_empty() => {
            let count = probs
                .iter()
                .filter(|&&p| f64::from(p) >= VAD_SPEECH_EVIDENCE_THRESHOLD)
                .count();
            count as f64 / probs.len() as f64
        }
        _ => 0.0,
    };

    Ok(SpeechFeatures {
        frame_db,
        active_frame_mask: active_frames,
        intra_phrase_gaps_ms,
        active_duration_s,
        active_ratio,
        vad_probability_used: frame_vad_probabilities.is_some(),
        vad_active_frame_ratio,
        short_term_lufs,
        short_term_window_count,
        short_term_lufs_source,
        momentary_lufs,
        active_loudness_spread_db,
        loudness_range_db: active_loudness_spread_db,
        loudness_window_count: momentary_loudness.len(),
        band_energy_db: robust_bands,
        sibilance_excess_db: robust_bands.sibilance - robust_bands.presence,
        deesser_frame_evidence: deesser_evidence,
    })
}

fn band_indices(frequencies: &[f64], low_hz: f64, high_hz: f64) -> Vec<usize> {
    frequencies
        .iter()
        .enumerate()
        .filter_map(|(i, &f)| (f >= low_hz && f <= high_hz).then_some(i))
        .collect()
}

/// Allowed gate `range_db` bounds from the canonical DSP range table.
pub fn gate_range_db_bounds() -> (f64, f64) {
    (defaults::GATE_RANGE_MIN_DB, defaults::GATE_RANGE_MAX_DB)
}

/// Compute recommended noise-gate settings using CFAR noise floor and empirical gap hold.
pub fn recommend_gate_settings(input: &GateRecommendationInput<'_>) -> GateRecommendation {
    let margin_db = if input.noise_p95_db.is_some() || input.noise_rms_spread_db.is_some() {
        let spread = input.noise_rms_spread_db.unwrap_or(0.0).max(0.0);
        let p95 = input.noise_p95_db.unwrap_or(input.noise_rms_db);
        let cfar_floor = (p95 + 2.0).max(input.noise_rms_db + 2.0 * spread);
        let raw_threshold = (input.speech_floor_db - 3.0).min(cfar_floor);
        clamp(raw_threshold - input.noise_rms_db, 4.0, 12.0)
    } else {
        clamp(input.speech_floor_db - input.noise_rms_db - 3.0, 4.0, 12.0)
    };
    let threshold_db = clamp(input.noise_rms_db + margin_db, -80.0, -10.0);
    let vad_threshold = clamp(0.46 - (input.speech_snr_db - 10.0) / 800.0, 0.42, 0.50);
    let quietness_gap_db = (-22.0 - input.speech_body_db).max(0.0);
    let vad_pre_gain = clamp(10.0_f64.powf(quietness_gap_db / 20.0), 1.0, 3.0);
    let vad_hold_time_ms = match input.intra_phrase_gaps_ms {
        Some(gaps) if gaps.len() >= 3 => clamp(np_percentile(gaps, 80.0) + 20.0, 140.0, 260.0),
        _ => clamp(140.0 + input.speech_dynamic_range_db * 6.0, 140.0, 260.0),
    };
    let gate_mode = if input.vad_available { 1 } else { 0 };
    let (range_lo, range_hi) = gate_range_db_bounds();
    GateRecommendation {
        enabled: true,
        threshold_db,
        attack_ms: 5.0,
        release_ms: 120.0,
        range_db: clamp(input.range_db, range_lo, range_hi),
        gate_mode,
        vad_threshold,
        vad_hold_time_ms,
        vad_pre_gain,
        auto_threshold_enabled: input.vad_available,
        gate_margin_db: margin_db,
    }
}

/// Measure `-4.5 dB` sibilance crossings around `peak_hz` with constant-Q fallback.
pub fn measure_sibilance_band_hz(freqs: &[f64], spectrum_db: &[f64], peak_hz: f64) -> (f64, f64) {
    let low_min = defaults::DEESSER_LOW_CUT_MIN_HZ;
    let low_max = defaults::DEESSER_LOW_CUT_MAX_HZ;
    let high_min = defaults::DEESSER_HIGH_CUT_MIN_HZ;
    let high_max = defaults::DEESSER_HIGH_CUT_MAX_HZ;
    let effective_min_bw = defaults::DEESSER_MIN_BANDWIDTH_HZ.max(200.0);

    let fallback_low = peak_hz * 2.0_f64.powf(-0.45);
    let fallback_high = peak_hz * 2.0_f64.powf(0.45);
    let mut raw_low: Option<f64> = None;
    let mut raw_high: Option<f64> = None;

    if freqs.len() == spectrum_db.len() && freqs.len() >= 3 {
        let mut f_v = Vec::with_capacity(freqs.len());
        let mut s_v = Vec::with_capacity(spectrum_db.len());
        for (&f, &s) in freqs.iter().zip(spectrum_db.iter()) {
            if f.is_finite() && f > 0.0 && s.is_finite() {
                f_v.push(f);
                s_v.push(s);
            }
        }
        if f_v.len() >= 3 {
            let mut idx = 0usize;
            let mut best_dist = f64::INFINITY;
            for (i, &f) in f_v.iter().enumerate() {
                let d = (f - peak_hz).abs();
                if d < best_dist {
                    best_dist = d;
                    idx = i;
                }
            }
            let threshold_db = s_v[idx] - 4.5;

            let mut left = idx;
            while left > 0 && s_v[left - 1] >= threshold_db {
                left -= 1;
            }
            if left > 0 && s_v[left - 1] < threshold_db && threshold_db <= s_v[left] {
                let denom = s_v[left] - s_v[left - 1];
                let t = if denom > 1e-12 {
                    clamp((s_v[left] - threshold_db) / denom, 0.0, 1.0)
                } else {
                    0.0
                };
                let log_f = f_v[left].log2() * (1.0 - t) + f_v[left - 1].log2() * t;
                raw_low = Some(2.0_f64.powf(log_f));
            }

            let mut right = idx;
            while right + 1 < f_v.len() && s_v[right + 1] >= threshold_db {
                right += 1;
            }
            if right + 1 < f_v.len() && s_v[right + 1] < threshold_db && threshold_db <= s_v[right]
            {
                let denom = s_v[right] - s_v[right + 1];
                let t = if denom > 1e-12 {
                    clamp((s_v[right] - threshold_db) / denom, 0.0, 1.0)
                } else {
                    0.0
                };
                let log_f = f_v[right].log2() * (1.0 - t) + f_v[right + 1].log2() * t;
                raw_high = Some(2.0_f64.powf(log_f));
            }
        }
    }

    let (chosen_low, chosen_high) = match (raw_low, raw_high) {
        (Some(lo), Some(hi)) if lo > 0.0 && hi > lo && (0.25..=1.8).contains(&(hi / lo).log2()) => {
            (lo, hi)
        }
        _ => (fallback_low, fallback_high),
    };

    let low_cut_hz = clamp(
        chosen_low,
        low_min,
        low_max.min(high_max - effective_min_bw),
    );
    let high_cut_hz = clamp(
        chosen_high,
        high_min.max(low_cut_hz + effective_min_bw),
        high_max,
    );
    (low_cut_hz, high_cut_hz)
}

/// Recommend de-esser settings and fusion diagnostics from spectrum and frame evidence.
#[allow(clippy::too_many_arguments)]
pub fn recommend_deesser_settings(
    freqs: &[f64],
    spectrum_db: &[f64],
    capture_confidence: f64,
    noise_reference_quality: f64,
    noise_reference_status: &str,
    robust_sibilance_excess_db: Option<f64>,
    frame_evidence: Option<&DeesserEvidenceInput<'_>>,
    factory_defaults: Option<DeesserFactoryDefaults>,
) -> (DeesserRecommendation, DeesserDiagnostics) {
    let presence_db = band_mean(freqs, spectrum_db, 2500.0, 4500.0).unwrap_or(f64::NAN);
    let sibilance_db = band_mean(freqs, spectrum_db, 5000.0, 9000.0).unwrap_or(f64::NAN);

    let mut sib_peak_hz = 6500.0;
    let mut best_spec = f64::NEG_INFINITY;
    let mut found_sib = false;
    for (&f, &s) in freqs.iter().zip(spectrum_db.iter()) {
        if (4500.0..=9500.0).contains(&f) && (!found_sib || s > best_spec) {
            best_spec = s;
            sib_peak_hz = f;
            found_sib = true;
        }
    }

    let spectral_excess_db = sibilance_db - presence_db;
    let aggregate_excess_db = match robust_sibilance_excess_db {
        None => spectral_excess_db,
        Some(robust) => 0.35 * spectral_excess_db + 0.65 * robust,
    };

    let empty = DeesserEvidenceInput::default();
    let frame = frame_evidence.unwrap_or(&empty);
    let frame_available = frame.available;
    let sibilance_excess_db = if frame_available {
        frame.excess_p90_db.unwrap_or(aggregate_excess_db)
    } else {
        aggregate_excess_db
    };
    let peak_hz = if frame_available {
        frame.peak_hz.unwrap_or(sib_peak_hz)
    } else {
        sib_peak_hz
    };

    let clip_feature_values = [
        frame.frame_probability_p90,
        frame.frame_probability_top_mean,
        frame.candidate_frame_ratio,
        frame.temporal_score,
        frame.absolute_hf_strength_p90,
        frame.noise_reliability_p90,
    ];

    let (detection_probability, evidence_confidence) = if frame_available {
        let prob = predict_clip_probability(&clip_feature_values).unwrap_or(0.0);
        let conf = bounded_quality_score(&[
            (prob, 0.70),
            (noise_reference_quality, 0.20),
            (capture_confidence, 0.10),
        ]);
        (prob, conf)
    } else {
        (0.0, 0.0)
    };

    let invalid_evidence = !frame_available
        || noise_reference_status
            .trim()
            .eq_ignore_ascii_case("invalid")
        || clip_feature_values.iter().any(|v| !v.is_finite());

    let persistent_resonance = !invalid_evidence
        && frame.persistent_shape.supported
        && frame
            .persistent_shape
            .score
            .is_some_and(|score| score.is_finite() && score >= 0.0);

    let enabled = !invalid_evidence
        && (detection_probability >= ENABLE_PROBABILITY_THRESHOLD || persistent_resonance);

    let mut auto_amount = clamp(
        0.18 + 0.55 * detection_probability + 0.12 * clamp(sibilance_excess_db / 6.0, 0.0, 1.0),
        0.20,
        0.85,
    );

    let (mut low_cut_hz, mut high_cut_hz) =
        match (frame.candidate_freqs, frame.candidate_spectrum_db) {
            (Some(cf), Some(cs)) => measure_sibilance_band_hz(cf, cs, peak_hz),
            _ => measure_sibilance_band_hz(freqs, spectrum_db, peak_hz),
        };

    let excess_pos = if sibilance_excess_db > 0.0 {
        sibilance_excess_db
    } else {
        0.0
    };
    let ratio = clamp(2.5 + excess_pos * 0.45, 2.0, 5.5);
    let mut max_reduction_db = clamp(3.5 + excess_pos * 0.65, 3.0, 8.0);

    if persistent_resonance {
        let factory = factory_defaults.unwrap_or_default();
        low_cut_hz = factory.low_cut_hz;
        high_cut_hz = factory.high_cut_hz;
        auto_amount = auto_amount.max(factory.auto_amount);
        max_reduction_db = max_reduction_db.max(factory.max_reduction_db);
    }

    let settings = DeesserRecommendation {
        enabled,
        auto_enabled: true,
        auto_amount,
        low_cut_hz,
        high_cut_hz,
        threshold_db: -28.0,
        ratio,
        attack_ms: 2.0,
        release_ms: 80.0,
        max_reduction_db,
    };
    let clip_features = std::array::from_fn(|i| (CLIP_FEATURE_NAMES[i], clip_feature_values[i]));
    let diagnostics = DeesserDiagnostics {
        enabled,
        sibilance_excess_db,
        peak_hz,
        frame_evidence_available: frame_available,
        frame_evidence_confidence: evidence_confidence,
        detection_probability,
        enable_probability_threshold: ENABLE_PROBABILITY_THRESHOLD,
        model_version: DEESSER_MODEL_VERSION,
        clip_features,
        invalid_evidence,
        persistent_shape_applied: persistent_resonance,
        temporal_contrast_db: frame.temporal_contrast_db,
        candidate_frame_ratio: frame.candidate_frame_ratio,
        candidate_snr_db: frame.candidate_snr_db,
    };
    (settings, diagnostics)
}

/// Recommend compressor settings and target diagnostics from speech dynamics.
pub fn recommend_compressor_settings(
    input: &CompressorRecommendationInput<'_>,
) -> (
    CompressorRecommendation,
    CompressorRecommendationDiagnostics,
) {
    let lower = input.dynamics_intensity.to_ascii_lowercase();
    let (profile_name, profile) = if lower == "custom" {
        let bounded_target_p95 = clamp(input.custom_target_p95_db, 1.0, 8.0);
        (
            "custom",
            DynamicsProfile {
                target_p95_db: bounded_target_p95,
                target_median_db: clamp(bounded_target_p95 * 0.42, 0.3, 4.0),
                peak_cap_db: clamp(input.custom_peak_cap_db, bounded_target_p95 + 0.5, 12.0),
                ratio_scale: clamp(0.72 + bounded_target_p95 / 12.5, 0.8, 1.35),
            },
        )
    } else {
        dynamics_profile(&lower)
    };

    let requested_target_lufs = clamp(input.target_lufs.unwrap_or(-18.0), -24.0, -12.0);
    let threshold_db = clamp(input.speech_body_db - 5.5, -48.0, -14.0);
    let mut ratio = clamp(
        (2.2 + input.loudness_range_db / 5.0) * profile.ratio_scale,
        1.8,
        5.5,
    );
    let mut attack_ms = clamp(11.0 - input.loudness_range_db / 2.5, 4.0, 12.0);
    if let Some(peak) = input.speech_peak_db {
        if peak.is_finite() {
            let crest_db = peak - input.speech_body_db;
            if crest_db > 14.0 {
                let crest_t = clamp((crest_db - 14.0) / 8.0, 0.0, 1.0);
                attack_ms = attack_ms.min(6.0 - 2.0 * crest_t);
            } else if crest_db < 8.0 {
                let crest_t = clamp((8.0 - crest_db) / 4.0, 0.0, 1.0);
                attack_ms = attack_ms.max(9.0 + 3.0 * crest_t);
            }
            if crest_db < 5.0 {
                let ratio_t = clamp(crest_db / 5.0, 0.0, 1.0);
                ratio = clamp(1.8 + (ratio - 1.8) * ratio_t, 1.8, 5.5);
            }
        }
    }
    let release_ms = clamp(135.0 + input.loudness_range_db * 11.0, 120.0, 260.0);
    let base_release_ms = clamp(50.0 + input.loudness_range_db * 6.0, 50.0, 140.0);
    let auto_makeup_enabled =
        input.capture_reliable && input.capture_confidence >= 0.55 && input.speech_snr_db >= 10.0;
    let makeup_gain_db = if !auto_makeup_enabled {
        clamp(requested_target_lufs - input.speech_loudness_lufs, 0.0, 6.0)
    } else {
        0.0
    };

    let settings = CompressorRecommendation {
        enabled: true,
        threshold_db,
        ratio,
        attack_ms,
        release_ms,
        makeup_gain_db,
        adaptive_release: true,
        base_release_ms,
        auto_makeup_enabled,
        target_lufs: requested_target_lufs,
        sidechain_highpass_enabled: true,
        measured_short_term_lufs: input.speech_loudness_lufs,
        measured_loudness_range_db: input.loudness_range_db,
        dynamics_intensity: profile_name.to_string(),
        target_p95_reduction_db: profile.target_p95_db,
        peak_reduction_cap_db: profile.peak_cap_db,
    };
    let diagnostics = CompressorRecommendationDiagnostics {
        auto_makeup_enabled,
        target_lufs: requested_target_lufs,
        dynamics_intensity: profile_name.to_string(),
        target_p95_reduction_db: profile.target_p95_db,
        target_median_reduction_db: profile.target_median_db,
        peak_reduction_cap_db: profile.peak_cap_db,
    };
    (settings, diagnostics)
}

/// Setting name carrying loudness and its lowest permitted value.
pub fn loudness_floor(auto_makeup_enabled: bool) -> (&'static str, f64) {
    if auto_makeup_enabled {
        ("target_lufs", -24.0)
    } else {
        ("makeup_gain_db", 0.0)
    }
}

/// How far a render's peaks pass what the limiter allowance accepts; fits at `<= 0`.
pub fn limiter_excess_db(metrics: Option<HeadroomMetrics>, allowance_db: f64) -> f64 {
    let Some(m) = metrics else {
        return f64::INFINITY;
    };
    if !m.all_finite() {
        return f64::INFINITY;
    }
    (-m.pre_limiter_true_peak_headroom_db - allowance_db)
        .max(m.limiter_gain_reduction_db - allowance_db)
        .max(m.true_peak_limiter_gain_reduction_db - TRUE_PEAK_GAIN_REDUCTION_WARN_DB)
}

/// Released headroom excess from `analysis::headroom::headroom_excess_db`.
pub fn released_excess_db(metrics: HeadroomMetrics) -> f64 {
    if !metrics.all_finite() {
        return f64::INFINITY;
    }
    headroom_excess_db(
        metrics.pre_limiter_true_peak_headroom_db,
        metrics.limiter_gain_reduction_db,
        metrics.true_peak_limiter_gain_reduction_db,
    )
}

/// Apply the released headroom check, or the limiter allowance when `allowance_db > 0`.
pub fn headroom_safe(metrics: Option<HeadroomMetrics>, allowance_db: f64) -> bool {
    if allowance_db <= 0.0 {
        metrics.is_some_and(|m| released_excess_db(m) <= 0.0)
    } else {
        limiter_excess_db(metrics, allowance_db) <= 0.0
    }
}

/// Whether the voice receives no makeup at all, so only lower input gain can help.
pub fn input_too_hot(short_term_lufs: f64, auto_makeup_enabled: bool) -> bool {
    short_term_lufs >= -24.0 || !auto_makeup_enabled
}

/// Limiter allowance the final check may lean on, or `0.0` for the released rule.
pub fn limiter_allowance_db(
    limiter_enabled: bool,
    compressor_enabled: bool,
    auto_makeup_enabled: bool,
    input_too_hot: bool,
) -> f64 {
    if limiter_enabled && compressor_enabled && auto_makeup_enabled && !input_too_hot {
        LIMITER_ALLOWANCE_DB
    } else {
        0.0
    }
}

/// Pure-Rust loudness-to-headroom search in whole-decibel steps.
///
/// Mirrors `voice_setup._fit_loudness_to_headroom`. Returns `Ok(None)` when the
/// original request should be kept unchanged (already fits, at/below floor,
/// missing/non-finite shortfall, or no whole-dB step keeps headroom). Otherwise
/// returns `Ok(Some((key, selected_value, sim_result)))`.
pub fn fit_loudness_to_headroom<S, E>(
    auto_makeup_enabled: bool,
    requested: f64,
    initial_metrics: Option<HeadroomMetrics>,
    allowance_db: f64,
    mut render: impl FnMut(&'static str, f64) -> Result<(Option<HeadroomMetrics>, S), E>,
) -> Result<Option<(&'static str, f64, S)>, E> {
    let (key, floor) = loudness_floor(auto_makeup_enabled);
    let steps_f64 = (requested - floor).ceil();
    let steps = if steps_f64.is_finite() && steps_f64 > 0.0 {
        steps_f64 as usize
    } else {
        0
    };

    let shortfall = if allowance_db > 0.0 {
        limiter_excess_db(initial_metrics, allowance_db)
    } else {
        let Some(m) = initial_metrics else {
            return Ok(None);
        };
        if !m.all_finite() {
            return Ok(None);
        }
        (HEADROOM_TARGET_DB - m.pre_limiter_true_peak_headroom_db)
            .max(m.limiter_gain_reduction_db)
            .max(m.true_peak_limiter_gain_reduction_db)
    };

    if headroom_safe(initial_metrics, allowance_db) || steps < 1 || !shortfall.is_finite() {
        return Ok(None);
    }

    let mut tried: HashMap<usize, (f64, Option<HeadroomMetrics>, S)> = HashMap::new();
    let mut ensure_step = |step: usize| -> Result<(f64, Option<HeadroomMetrics>), E> {
        if let Some((val, metrics, _)) = tried.get(&step) {
            return Ok((*val, *metrics));
        }
        let val = floor.max(requested - step as f64);
        let (metrics, payload) = render(key, val)?;
        tried.insert(step, (val, metrics, payload));
        Ok((val, metrics))
    };

    let mut low = 1usize;
    let mut high = steps;
    let initial_guess = if shortfall.is_finite() {
        shortfall.ceil().max(1.0) as usize
    } else {
        1
    };
    let mut probe = initial_guess.min(low.max(high.saturating_sub(1)));

    while low < high {
        let (_, metrics) = ensure_step(probe)?;
        if headroom_safe(metrics, allowance_db) {
            high = probe;
            probe = low.max(high.saturating_sub(1));
        } else {
            low = probe + 1;
            probe = usize::midpoint(low, high);
        }
    }

    let _ = ensure_step(low)?;
    let Some((val, metrics, payload)) = tried.remove(&low) else {
        return Ok(None);
    };
    if headroom_safe(metrics, allowance_db) {
        Ok(Some((key, val, payload)))
    } else {
        Ok(None)
    }
}

/// Pure-Rust loudness-to-headroom fit backed directly by [`run_simulate_auto_eq_chain`].
#[allow(dead_code)]
pub(crate) fn fit_loudness_to_headroom_native(
    audio: &[f32],
    sample_rate: f64,
    params: &OfflineChainParams,
    initial: &OfflineChainMetrics,
    allowance_db: f64,
) -> Result<(OfflineChainParams, OfflineChainMetrics), String> {
    let auto_makeup = params.compressor_auto_makeup_enabled;
    let requested = if auto_makeup {
        params.compressor_target_lufs
    } else {
        params.compressor_makeup_gain_db
    };
    let initial_metrics = Some(HeadroomMetrics::from_offline_chain_metrics(initial));

    let fitted = fit_loudness_to_headroom(
        auto_makeup,
        requested,
        initial_metrics,
        allowance_db,
        |key, value| {
            let mut candidate = params.clone();
            if key == "target_lufs" {
                candidate.compressor_target_lufs = value;
            } else {
                candidate.compressor_makeup_gain_db = value;
            }
            let metrics = run_simulate_auto_eq_chain(audio, sample_rate, &candidate)?;
            let hm = Some(HeadroomMetrics::from_offline_chain_metrics(&metrics));
            Ok::<_, String>((hm, (candidate, metrics)))
        },
    )?;

    Ok(match fitted {
        Some((_key, _val, pair)) => pair,
        None => (params.clone(), initial.clone()),
    })
}

// ---------------------------------------------------------------------------
// PyO3 helpers and bindings
// ---------------------------------------------------------------------------

fn py_float(value: &Bound<'_, PyAny>) -> PyResult<f64> {
    value
        .py()
        .get_type::<PyFloat>()
        .call1((value,))?
        .extract::<f64>()
}

fn is_conversion_refusal(error: &PyErr, py: Python<'_>) -> bool {
    error.is_instance_of::<PyTypeError>(py)
        || error.is_instance_of::<PyValueError>(py)
        || error.is_instance_of::<PyOverflowError>(py)
}

fn is_missing_or_bad_metric(error: &PyErr, py: Python<'_>) -> bool {
    error.is_instance_of::<PyKeyError>(py)
        || error.is_instance_of::<PyTypeError>(py)
        || error.is_instance_of::<PyValueError>(py)
}

fn is_real_number_not_bool(value: &Bound<'_, PyAny>) -> PyResult<bool> {
    if value.is_instance_of::<PyBool>() {
        return Ok(false);
    }
    if value.is_instance_of::<PyInt>() || value.is_instance_of::<PyFloat>() {
        return Ok(true);
    }
    let real = value.py().import("numbers")?.getattr("Real")?;
    value.is_instance(&real)
}

fn extract_headroom_metrics_lenient(
    simulation: &Bound<'_, PyAny>,
) -> PyResult<Option<HeadroomMetrics>> {
    let mut vals = [0.0_f64; 3];
    for (slot, name) in vals.iter_mut().zip(NATIVE_SAFETY_METRICS) {
        let item = match simulation.get_item(name) {
            Ok(v) => v,
            Err(err) if is_missing_or_bad_metric(&err, simulation.py()) => return Ok(None),
            Err(err) => return Err(err),
        };
        let parsed = match py_float(&item) {
            Ok(v) => v,
            Err(err) if is_conversion_refusal(&err, simulation.py()) => return Ok(None),
            Err(err) => return Err(err),
        };
        *slot = parsed;
    }
    Ok(Some(HeadroomMetrics {
        pre_limiter_true_peak_headroom_db: vals[0],
        limiter_gain_reduction_db: vals[1],
        true_peak_limiter_gain_reduction_db: vals[2],
    }))
}

fn extract_headroom_metrics_strict(simulation: &Bound<'_, PyAny>) -> PyResult<HeadroomMetrics> {
    let mut vals = [0.0_f64; 3];
    for (slot, name) in vals.iter_mut().zip(NATIVE_SAFETY_METRICS) {
        let item = simulation.get_item(name)?;
        *slot = py_float(&item)?;
    }
    Ok(HeadroomMetrics {
        pre_limiter_true_peak_headroom_db: vals[0],
        limiter_gain_reduction_db: vals[1],
        true_peak_limiter_gain_reduction_db: vals[2],
    })
}

fn py_mapping_bool(mapping: &Bound<'_, PyAny>, key: &str, default: bool) -> PyResult<bool> {
    let val = mapping.call_method1("get", (key, default))?;
    val.is_truthy()
}

fn py_mapping_f64_opt(mapping: &Bound<'_, PyAny>, key: &str) -> PyResult<Option<f64>> {
    let val = mapping.call_method1("get", (key,))?;
    if val.is_none() {
        Ok(None)
    } else {
        Ok(Some(py_float(&val)?))
    }
}

fn py_mapping_f64(mapping: &Bound<'_, PyAny>, key: &str, default: f64) -> PyResult<f64> {
    Ok(py_mapping_f64_opt(mapping, key)?.unwrap_or(default))
}

fn copy_mapping_to_dict<'py>(
    py: Python<'py>,
    mapping: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyDict>> {
    let dict_ty = py.get_type::<PyDict>();
    Ok(dict_ty.call1((mapping,))?.cast_into::<PyDict>()?)
}

fn persistent_shape_to_py<'py>(
    py: Python<'py>,
    ev: &PersistentShapeEvidence,
) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    out.set_item("version", ev.version)?;
    out.set_item("supported", ev.supported)?;
    out.set_item("score", ev.score)?;
    out.set_item("reason", ev.reason)?;
    Ok(out)
}

#[pyfunction]
#[pyo3(name = "raw_capture_is_clipped", signature = (audio, sample_rate = 48_000))]
pub(crate) fn py_raw_capture_is_clipped(
    audio: &Bound<'_, PyAny>,
    sample_rate: i64,
) -> PyResult<bool> {
    catch_panic(|| {
        let samples = extract_f64_flat(audio)?;
        Ok(raw_capture_is_clipped(&samples, sample_rate))
    })
}

#[pyfunction]
#[pyo3(name = "voice_setup_bounded_quality_score")]
pub(crate) fn py_voice_setup_bounded_quality_score(components: Vec<(f64, f64)>) -> PyResult<f64> {
    catch_panic(|| Ok(bounded_quality_score(&components)))
}

#[pyfunction]
#[pyo3(name = "voice_setup_rms_db")]
pub(crate) fn py_voice_setup_rms_db(audio: &Bound<'_, PyAny>) -> PyResult<f64> {
    catch_panic(|| {
        let samples = extract_f64_flat(audio)?;
        Ok(rms_db(&samples))
    })
}

#[pyfunction]
#[pyo3(name = "voice_setup_peak_db")]
pub(crate) fn py_voice_setup_peak_db(audio: &Bound<'_, PyAny>) -> PyResult<f64> {
    catch_panic(|| {
        let samples = extract_f64_flat(audio)?;
        Ok(peak_db(&samples))
    })
}

#[pyfunction]
#[pyo3(name = "voice_setup_frame_rms_db")]
pub(crate) fn py_voice_setup_frame_rms_db<'py>(
    py: Python<'py>,
    audio: &Bound<'py, PyAny>,
    sample_rate: i64,
) -> PyResult<Bound<'py, PyAny>> {
    catch_panic(|| {
        let samples = extract_f64_flat(audio)?;
        let out = py.detach(|| frame_rms_db(&samples, sample_rate));
        to_py_f64_array(py, &out)
    })
}

#[pyfunction]
#[pyo3(name = "voice_setup_active_speech_gain_db")]
pub(crate) fn py_voice_setup_active_speech_gain_db(
    frame_db: &Bound<'_, PyAny>,
    active_frame_mask: &Bound<'_, PyAny>,
    output_db: &Bound<'_, PyAny>,
) -> PyResult<f64> {
    catch_panic(|| {
        let fd = extract_f64_flat(frame_db)?;
        let mask = extract_bool_flat(active_frame_mask)?;
        let od = extract_f64_flat(output_db)?;
        Ok(active_speech_gain_db(&fd, &mask, &od))
    })
}

#[pyfunction]
#[pyo3(
    name = "voice_setup_vad_masked_speech_features",
    signature = (speech, sample_rate, noise_rms_db, vad_probabilities = None, noise_audio = None)
)]
pub(crate) fn py_voice_setup_vad_masked_speech_features<'py>(
    py: Python<'py>,
    speech: &Bound<'py, PyAny>,
    sample_rate: i64,
    noise_rms_db: f64,
    vad_probabilities: Option<&Bound<'py, PyAny>>,
    noise_audio: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    catch_panic(|| {
        let speech_vec = extract_f64_flat(speech)?;
        let vad_vec = vad_probabilities.map(extract_f64_flat).transpose()?;
        let noise_vec = noise_audio.map(extract_f64_flat).transpose()?;
        let feats = py
            .detach(|| {
                vad_masked_speech_features(
                    &speech_vec,
                    sample_rate,
                    noise_rms_db,
                    vad_vec.as_deref(),
                    noise_vec.as_deref(),
                )
            })
            .map_err(PyValueError::new_err)?;

        let out = PyDict::new(py);
        out.set_item("frame_db", to_py_f64_array(py, &feats.frame_db)?)?;
        out.set_item(
            "active_frame_mask",
            to_py_bool_list(py, &feats.active_frame_mask)?,
        )?;
        out.set_item("intra_phrase_gaps_ms", feats.intra_phrase_gaps_ms)?;
        out.set_item("active_duration_s", feats.active_duration_s)?;
        out.set_item("active_ratio", feats.active_ratio)?;
        out.set_item("vad_probability_used", feats.vad_probability_used)?;
        out.set_item("vad_active_frame_ratio", feats.vad_active_frame_ratio)?;
        out.set_item("short_term_lufs", feats.short_term_lufs)?;
        out.set_item("short_term_window_count", feats.short_term_window_count)?;
        out.set_item("short_term_lufs_source", feats.short_term_lufs_source)?;
        out.set_item("momentary_lufs", feats.momentary_lufs)?;
        out.set_item("active_loudness_spread_db", feats.active_loudness_spread_db)?;
        out.set_item("loudness_range_db", feats.loudness_range_db)?;
        out.set_item("loudness_window_count", feats.loudness_window_count)?;

        let bands = PyDict::new(py);
        bands.set_item("low", feats.band_energy_db.low)?;
        bands.set_item("body", feats.band_energy_db.body)?;
        bands.set_item("presence", feats.band_energy_db.presence)?;
        bands.set_item("sibilance", feats.band_energy_db.sibilance)?;
        out.set_item("band_energy_db", bands)?;
        out.set_item("sibilance_excess_db", feats.sibilance_excess_db)?;

        let ev = feats.deesser_frame_evidence;
        let ev_dict = PyDict::new(py);
        ev_dict.set_item("available", ev.available)?;
        ev_dict.set_item("confidence", ev.confidence)?;
        ev_dict.set_item(
            "frame_probabilities",
            to_py_f64_array(py, &ev.frame_probabilities)?,
        )?;
        let rows_2d = to_py_f64_matrix(py, ev.frame_feature_rows_count, 6, &ev.frame_feature_rows)?;
        ev_dict.set_item("frame_feature_rows", rows_2d)?;
        let indices_i64: Vec<i64> = ev.frame_indices.into_iter().map(|i| i as i64).collect();
        ev_dict.set_item("frame_indices", to_py_i64_array(py, &indices_i64)?)?;
        ev_dict.set_item("excess_p90_db", ev.excess_p90_db)?;
        ev_dict.set_item("temporal_contrast_db", ev.temporal_contrast_db)?;
        ev_dict.set_item("candidate_frame_ratio", ev.candidate_frame_ratio)?;
        ev_dict.set_item("candidate_snr_db", ev.candidate_snr_db)?;
        ev_dict.set_item("peak_hz", ev.peak_hz)?;
        if ev.available {
            if let Some(v) = ev.frame_probability_p90 {
                ev_dict.set_item("frame_probability_p90", v)?;
            }
            if let Some(v) = ev.frame_probability_top_mean {
                ev_dict.set_item("frame_probability_top_mean", v)?;
            }
            if let Some(v) = ev.temporal_score {
                ev_dict.set_item("temporal_score", v)?;
            }
            if let Some(v) = ev.absolute_hf_strength_p90 {
                ev_dict.set_item("absolute_hf_strength_p90", v)?;
            }
            if let Some(v) = ev.noise_reliability_p90 {
                ev_dict.set_item("noise_reliability_p90", v)?;
            }
            if let Some(spec) = ev.candidate_spectrum_db {
                ev_dict.set_item("candidate_spectrum_db", to_py_f64_array(py, &spec)?)?;
            }
            if let Some(cf) = ev.candidate_freqs {
                ev_dict.set_item("candidate_freqs", to_py_f64_array(py, &cf)?)?;
            }
        }
        ev_dict.set_item(
            "persistent_shape",
            persistent_shape_to_py(py, &ev.persistent_shape)?,
        )?;
        out.set_item("deesser_frame_evidence", ev_dict)?;
        Ok(out)
    })
}

#[pyfunction]
#[pyo3(name = "voice_setup_gate_range_db_bounds")]
pub(crate) fn py_voice_setup_gate_range_db_bounds() -> PyResult<(f64, f64)> {
    catch_panic(|| Ok(gate_range_db_bounds()))
}

#[pyfunction]
#[pyo3(
    name = "voice_setup_recommend_gate",
    signature = (
        vad_available,
        noise_rms_db,
        speech_floor_db,
        speech_body_db,
        speech_snr_db,
        speech_dynamic_range_db,
        range_db = 36.0,
        noise_p95_db = None,
        noise_rms_spread_db = None,
        intra_phrase_gaps_ms = None,
    )
)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn py_voice_setup_recommend_gate<'py>(
    py: Python<'py>,
    vad_available: bool,
    noise_rms_db: f64,
    speech_floor_db: f64,
    speech_body_db: f64,
    speech_snr_db: f64,
    speech_dynamic_range_db: f64,
    range_db: f64,
    noise_p95_db: Option<f64>,
    noise_rms_spread_db: Option<f64>,
    intra_phrase_gaps_ms: Option<Vec<f64>>,
) -> PyResult<Bound<'py, PyDict>> {
    catch_panic(|| {
        let rec = recommend_gate_settings(&GateRecommendationInput {
            vad_available,
            noise_rms_db,
            speech_floor_db,
            speech_body_db,
            speech_snr_db,
            speech_dynamic_range_db,
            range_db,
            noise_p95_db,
            noise_rms_spread_db,
            intra_phrase_gaps_ms: intra_phrase_gaps_ms.as_deref(),
        });
        let out = PyDict::new(py);
        out.set_item("enabled", rec.enabled)?;
        out.set_item("threshold_db", rec.threshold_db)?;
        out.set_item("attack_ms", rec.attack_ms)?;
        out.set_item("release_ms", rec.release_ms)?;
        out.set_item("range_db", rec.range_db)?;
        out.set_item("gate_mode", rec.gate_mode)?;
        out.set_item("vad_threshold", rec.vad_threshold)?;
        out.set_item("vad_hold_time_ms", rec.vad_hold_time_ms)?;
        out.set_item("vad_pre_gain", rec.vad_pre_gain)?;
        out.set_item("auto_threshold_enabled", rec.auto_threshold_enabled)?;
        out.set_item("gate_margin_db", rec.gate_margin_db)?;
        Ok(out)
    })
}

#[pyfunction]
#[pyo3(name = "voice_setup_measure_sibilance_band")]
pub(crate) fn py_voice_setup_measure_sibilance_band(
    freqs: &Bound<'_, PyAny>,
    spectrum_db: &Bound<'_, PyAny>,
    peak_hz: f64,
) -> PyResult<(f64, f64)> {
    catch_panic(|| {
        let (fs, f_vec) = flattened_f64(freqs)?;
        let (ss, s_vec) = flattened_f64(spectrum_db)?;
        if fs.len() != 1 || fs != ss {
            return Ok(measure_sibilance_band_hz(&[], &[], peak_hz));
        }
        Ok(measure_sibilance_band_hz(&f_vec, &s_vec, peak_hz))
    })
}

#[pyfunction]
#[pyo3(
    name = "voice_setup_recommend_deesser",
    signature = (
        freqs,
        spectrum_db,
        capture_confidence,
        noise_reference_quality = 1.0,
        noise_reference_status = "usable",
        robust_sibilance_excess_db = None,
        frame_evidence = None,
        factory_defaults = None,
    )
)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn py_voice_setup_recommend_deesser<'py>(
    py: Python<'py>,
    freqs: &Bound<'py, PyAny>,
    spectrum_db: &Bound<'py, PyAny>,
    capture_confidence: f64,
    noise_reference_quality: f64,
    noise_reference_status: &str,
    robust_sibilance_excess_db: Option<f64>,
    frame_evidence: Option<&Bound<'py, PyAny>>,
    factory_defaults: Option<&Bound<'py, PyAny>>,
) -> PyResult<(Bound<'py, PyDict>, Bound<'py, PyDict>)> {
    catch_panic(|| {
        let f_vec = extract_f64_flat(freqs)?;
        let s_vec = extract_f64_flat(spectrum_db)?;

        let mut cand_freqs_owned: Option<Vec<f64>> = None;
        let mut cand_spec_owned: Option<Vec<f64>> = None;
        let mut shape_dict_out: Option<Bound<'py, PyDict>> = None;

        let parsed_frame = if let Some(fe) = frame_evidence {
            if fe.is_none() || !fe.is_truthy()? {
                None
            } else {
                let cf_obj = fe.call_method1("get", ("candidate_freqs",))?;
                let cs_obj = fe.call_method1("get", ("candidate_spectrum_db",))?;
                if !cf_obj.is_none() && !cs_obj.is_none() {
                    cand_freqs_owned = Some(extract_f64_flat(&cf_obj)?);
                    cand_spec_owned = Some(extract_f64_flat(&cs_obj)?);
                }
                let shape_obj = fe.call_method1("get", ("persistent_shape",))?;
                let shape_input = if !shape_obj.is_none() && shape_obj.is_instance_of::<PyMapping>()
                {
                    let s_dict = copy_mapping_to_dict(py, &shape_obj)?;
                    let supported = py_mapping_bool(&shape_obj, "supported", false)?;
                    let score_obj = shape_obj.call_method1("get", ("score",))?;
                    let score = if is_real_number_not_bool(&score_obj)? {
                        Some(py_float(&score_obj)?)
                    } else {
                        None
                    };
                    shape_dict_out = Some(s_dict);
                    PersistentShapeInput { supported, score }
                } else {
                    shape_dict_out = Some(PyDict::new(py));
                    PersistentShapeInput::default()
                };

                Some(DeesserEvidenceInput {
                    available: py_mapping_bool(fe, "available", false)?,
                    excess_p90_db: py_mapping_f64_opt(fe, "excess_p90_db")?,
                    peak_hz: py_mapping_f64_opt(fe, "peak_hz")?,
                    frame_probability_p90: py_mapping_f64(fe, "frame_probability_p90", 0.0)?,
                    frame_probability_top_mean: py_mapping_f64(
                        fe,
                        "frame_probability_top_mean",
                        0.0,
                    )?,
                    candidate_frame_ratio: py_mapping_f64(fe, "candidate_frame_ratio", 0.0)?,
                    temporal_score: py_mapping_f64(fe, "temporal_score", 0.0)?,
                    absolute_hf_strength_p90: py_mapping_f64(fe, "absolute_hf_strength_p90", 0.0)?,
                    noise_reliability_p90: py_mapping_f64(fe, "noise_reliability_p90", 0.0)?,
                    temporal_contrast_db: py_mapping_f64(fe, "temporal_contrast_db", 0.0)?,
                    candidate_snr_db: py_mapping_f64(fe, "candidate_snr_db", 0.0)?,
                    candidate_freqs: cand_freqs_owned.as_deref(),
                    candidate_spectrum_db: cand_spec_owned.as_deref(),
                    persistent_shape: shape_input,
                })
            }
        } else {
            None
        };

        let parsed_factory = match factory_defaults {
            Some(fd) if !fd.is_none() => {
                let d = DeesserFactoryDefaults::default();
                Some(DeesserFactoryDefaults {
                    auto_amount: py_mapping_f64(fd, "auto_amount", d.auto_amount)?,
                    low_cut_hz: py_mapping_f64(fd, "low_cut_hz", d.low_cut_hz)?,
                    high_cut_hz: py_mapping_f64(fd, "high_cut_hz", d.high_cut_hz)?,
                    max_reduction_db: py_mapping_f64(fd, "max_reduction_db", d.max_reduction_db)?,
                })
            }
            _ => None,
        };

        let (settings, diag) = recommend_deesser_settings(
            &f_vec,
            &s_vec,
            capture_confidence,
            noise_reference_quality,
            noise_reference_status,
            robust_sibilance_excess_db,
            parsed_frame.as_ref(),
            parsed_factory,
        );

        let s_out = PyDict::new(py);
        s_out.set_item("enabled", settings.enabled)?;
        s_out.set_item("auto_enabled", settings.auto_enabled)?;
        s_out.set_item("auto_amount", settings.auto_amount)?;
        s_out.set_item("low_cut_hz", settings.low_cut_hz)?;
        s_out.set_item("high_cut_hz", settings.high_cut_hz)?;
        s_out.set_item("threshold_db", settings.threshold_db)?;
        s_out.set_item("ratio", settings.ratio)?;
        s_out.set_item("attack_ms", settings.attack_ms)?;
        s_out.set_item("release_ms", settings.release_ms)?;
        s_out.set_item("max_reduction_db", settings.max_reduction_db)?;

        let d_out = PyDict::new(py);
        d_out.set_item("enabled", diag.enabled)?;
        d_out.set_item("sibilance_excess_db", diag.sibilance_excess_db)?;
        d_out.set_item("peak_hz", diag.peak_hz)?;
        d_out.set_item("frame_evidence_available", diag.frame_evidence_available)?;
        d_out.set_item("frame_evidence_confidence", diag.frame_evidence_confidence)?;
        d_out.set_item("detection_probability", diag.detection_probability)?;
        d_out.set_item(
            "enable_probability_threshold",
            diag.enable_probability_threshold,
        )?;
        d_out.set_item("model_version", diag.model_version)?;
        let cf_dict = PyDict::new(py);
        for (name, val) in diag.clip_features {
            cf_dict.set_item(name, val)?;
        }
        d_out.set_item("clip_features", cf_dict)?;
        d_out.set_item("invalid_evidence", diag.invalid_evidence)?;
        let shape_out = shape_dict_out.unwrap_or_else(|| PyDict::new(py));
        shape_out.set_item("applied", diag.persistent_shape_applied)?;
        d_out.set_item("persistent_shape", shape_out)?;
        d_out.set_item("temporal_contrast_db", diag.temporal_contrast_db)?;
        d_out.set_item("candidate_frame_ratio", diag.candidate_frame_ratio)?;
        d_out.set_item("candidate_snr_db", diag.candidate_snr_db)?;

        Ok((s_out, d_out))
    })
}

#[pyfunction]
#[pyo3(
    name = "voice_setup_recommend_compressor",
    signature = (
        speech_body_db,
        speech_loudness_lufs,
        loudness_range_db,
        speech_snr_db,
        capture_confidence,
        dynamics_intensity,
        custom_target_p95_db,
        custom_peak_cap_db,
        target_lufs = None,
        capture_reliable = true,
        speech_peak_db = None,
    )
)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn py_voice_setup_recommend_compressor<'py>(
    py: Python<'py>,
    speech_body_db: f64,
    speech_loudness_lufs: f64,
    loudness_range_db: f64,
    speech_snr_db: f64,
    capture_confidence: f64,
    dynamics_intensity: &str,
    custom_target_p95_db: f64,
    custom_peak_cap_db: f64,
    target_lufs: Option<f64>,
    capture_reliable: bool,
    speech_peak_db: Option<f64>,
) -> PyResult<(Bound<'py, PyDict>, Bound<'py, PyDict>)> {
    catch_panic(|| {
        let (settings, diag) = recommend_compressor_settings(&CompressorRecommendationInput {
            speech_body_db,
            speech_loudness_lufs,
            loudness_range_db,
            speech_snr_db,
            capture_confidence,
            dynamics_intensity,
            custom_target_p95_db,
            custom_peak_cap_db,
            target_lufs,
            capture_reliable,
            speech_peak_db,
        });
        let s_out = PyDict::new(py);
        s_out.set_item("enabled", settings.enabled)?;
        s_out.set_item("threshold_db", settings.threshold_db)?;
        s_out.set_item("ratio", settings.ratio)?;
        s_out.set_item("attack_ms", settings.attack_ms)?;
        s_out.set_item("release_ms", settings.release_ms)?;
        s_out.set_item("makeup_gain_db", settings.makeup_gain_db)?;
        s_out.set_item("adaptive_release", settings.adaptive_release)?;
        s_out.set_item("base_release_ms", settings.base_release_ms)?;
        s_out.set_item("auto_makeup_enabled", settings.auto_makeup_enabled)?;
        s_out.set_item("target_lufs", settings.target_lufs)?;
        s_out.set_item(
            "sidechain_highpass_enabled",
            settings.sidechain_highpass_enabled,
        )?;
        s_out.set_item(
            "measured_short_term_lufs",
            settings.measured_short_term_lufs,
        )?;
        s_out.set_item(
            "measured_loudness_range_db",
            settings.measured_loudness_range_db,
        )?;
        s_out.set_item("dynamics_intensity", settings.dynamics_intensity)?;
        s_out.set_item("target_p95_reduction_db", settings.target_p95_reduction_db)?;
        s_out.set_item("peak_reduction_cap_db", settings.peak_reduction_cap_db)?;

        let d_out = PyDict::new(py);
        d_out.set_item("auto_makeup_enabled", diag.auto_makeup_enabled)?;
        d_out.set_item("target_lufs", diag.target_lufs)?;
        d_out.set_item("dynamics_intensity", diag.dynamics_intensity)?;
        d_out.set_item("target_p95_reduction_db", diag.target_p95_reduction_db)?;
        d_out.set_item(
            "target_median_reduction_db",
            diag.target_median_reduction_db,
        )?;
        d_out.set_item("peak_reduction_cap_db", diag.peak_reduction_cap_db)?;
        Ok((s_out, d_out))
    })
}

#[pyfunction]
#[pyo3(name = "voice_setup_loudness_floor")]
pub(crate) fn py_voice_setup_loudness_floor(
    compressor: &Bound<'_, PyAny>,
) -> PyResult<(&'static str, f64)> {
    catch_panic(|| {
        let auto_makeup = py_mapping_bool(compressor, "auto_makeup_enabled", false)?;
        Ok(loudness_floor(auto_makeup))
    })
}

#[pyfunction]
#[pyo3(name = "voice_setup_limiter_excess_db")]
pub(crate) fn py_voice_setup_limiter_excess_db(
    simulation: &Bound<'_, PyAny>,
    allowance_db: f64,
) -> PyResult<f64> {
    catch_panic(|| {
        let metrics = extract_headroom_metrics_lenient(simulation)?;
        Ok(limiter_excess_db(metrics, allowance_db))
    })
}

#[pyfunction]
#[pyo3(name = "voice_setup_released_excess_db")]
pub(crate) fn py_voice_setup_released_excess_db(simulation: &Bound<'_, PyAny>) -> PyResult<f64> {
    catch_panic(|| {
        let metrics = extract_headroom_metrics_strict(simulation)?;
        Ok(released_excess_db(metrics))
    })
}

#[pyfunction]
#[pyo3(name = "voice_setup_headroom_safe")]
pub(crate) fn py_voice_setup_headroom_safe(
    simulation: &Bound<'_, PyAny>,
    allowance_db: f64,
) -> PyResult<bool> {
    catch_panic(|| {
        let metrics = extract_headroom_metrics_lenient(simulation)?;
        Ok(headroom_safe(metrics, allowance_db))
    })
}

#[pyfunction]
#[pyo3(name = "voice_setup_input_too_hot")]
pub(crate) fn py_voice_setup_input_too_hot(
    short_term_lufs: f64,
    compressor: &Bound<'_, PyAny>,
) -> PyResult<bool> {
    catch_panic(|| {
        let auto_makeup = py_mapping_bool(compressor, "auto_makeup_enabled", false)?;
        Ok(input_too_hot(short_term_lufs, auto_makeup))
    })
}

#[pyfunction]
#[pyo3(name = "voice_setup_limiter_allowance_db")]
pub(crate) fn py_voice_setup_limiter_allowance_db(
    limiter: &Bound<'_, PyAny>,
    compressor: &Bound<'_, PyAny>,
    input_too_hot: bool,
) -> PyResult<f64> {
    catch_panic(|| {
        let limiter_enabled = py_mapping_bool(limiter, "enabled", true)?;
        let compressor_enabled = py_mapping_bool(compressor, "enabled", true)?;
        let auto_makeup_enabled = py_mapping_bool(compressor, "auto_makeup_enabled", false)?;
        Ok(limiter_allowance_db(
            limiter_enabled,
            compressor_enabled,
            auto_makeup_enabled,
            input_too_hot,
        ))
    })
}

#[pyfunction]
#[pyo3(
    name = "voice_setup_fit_loudness_to_headroom",
    signature = (compressor, simulation, render, allowance_db = 0.0)
)]
pub(crate) fn py_voice_setup_fit_loudness_to_headroom<'py>(
    py: Python<'py>,
    compressor: &Bound<'py, PyAny>,
    simulation: &Bound<'py, PyAny>,
    render: &Bound<'py, PyAny>,
    allowance_db: f64,
) -> PyResult<(Bound<'py, PyDict>, Bound<'py, PyAny>)> {
    catch_panic(|| {
        let auto_makeup = py_mapping_bool(compressor, "auto_makeup_enabled", false)?;
        let (key, floor) = loudness_floor(auto_makeup);
        let requested = py_mapping_f64(compressor, key, floor)?;
        let initial_metrics = extract_headroom_metrics_lenient(simulation)?;
        let base_dict = copy_mapping_to_dict(py, compressor)?;

        #[allow(clippy::type_complexity)]
        let fitted = fit_loudness_to_headroom(
            auto_makeup,
            requested,
            initial_metrics,
            allowance_db,
            |cand_key,
             cand_val|
             -> PyResult<(
                Option<HeadroomMetrics>,
                (Bound<'py, PyDict>, Bound<'py, PyAny>),
            )> {
                let quieter = base_dict.copy()?;
                quieter.set_item(cand_key, cand_val)?;
                let rendered = render.call1((&quieter,))?;
                let metrics = extract_headroom_metrics_lenient(&rendered)?;
                Ok((metrics, (quieter, rendered)))
            },
        )?;

        Ok(match fitted {
            Some((_key, _val, pair)) => pair,
            None => (base_dict, simulation.clone()),
        })
    })
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("VOICE_SETUP_NOISE_MIN_DURATION_S", NOISE_MIN_DURATION_S)?;
    m.add("VOICE_SETUP_SPEECH_MIN_DURATION_S", SPEECH_MIN_DURATION_S)?;
    m.add("VOICE_SETUP_FRAME_MS", FRAME_MS)?;
    m.add("VOICE_SETUP_HOP_MS", HOP_MS)?;
    m.add(
        "VOICE_SETUP_SUPPRESSOR_DULLING_THRESHOLD_DB",
        SUPPRESSOR_DULLING_THRESHOLD_DB,
    )?;
    m.add(
        "VOICE_SETUP_SUPPRESSOR_DULLING_MIN_FRAMES",
        SUPPRESSOR_DULLING_MIN_FRAMES,
    )?;
    m.add(
        "VOICE_SETUP_TONAL_CHECK_BYPASSES_SUPPRESSOR",
        TONAL_CHECK_BYPASSES_SUPPRESSOR,
    )?;
    m.add("VOICE_SETUP_CLIP_LEVEL", CLIP_LEVEL)?;
    m.add("VOICE_SETUP_CLIP_FLAT_TOP_S", CLIP_FLAT_TOP_S)?;
    m.add("VOICE_SETUP_CLIP_MAX_EVENTS", CLIP_MAX_EVENTS)?;
    m.add("VOICE_SETUP_LIMITER_ALLOWANCE_DB", LIMITER_ALLOWANCE_DB)?;

    m.add_function(wrap_pyfunction!(py_raw_capture_is_clipped, m)?)?;
    m.add_function(wrap_pyfunction!(py_voice_setup_bounded_quality_score, m)?)?;
    m.add_function(wrap_pyfunction!(py_voice_setup_rms_db, m)?)?;
    m.add_function(wrap_pyfunction!(py_voice_setup_peak_db, m)?)?;
    m.add_function(wrap_pyfunction!(py_voice_setup_frame_rms_db, m)?)?;
    m.add_function(wrap_pyfunction!(py_voice_setup_active_speech_gain_db, m)?)?;
    m.add_function(wrap_pyfunction!(
        py_voice_setup_vad_masked_speech_features,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(py_voice_setup_gate_range_db_bounds, m)?)?;
    m.add_function(wrap_pyfunction!(py_voice_setup_recommend_gate, m)?)?;
    m.add_function(wrap_pyfunction!(py_voice_setup_measure_sibilance_band, m)?)?;
    m.add_function(wrap_pyfunction!(py_voice_setup_recommend_deesser, m)?)?;
    m.add_function(wrap_pyfunction!(py_voice_setup_recommend_compressor, m)?)?;
    m.add_function(wrap_pyfunction!(py_voice_setup_loudness_floor, m)?)?;
    m.add_function(wrap_pyfunction!(py_voice_setup_limiter_excess_db, m)?)?;
    m.add_function(wrap_pyfunction!(py_voice_setup_released_excess_db, m)?)?;
    m.add_function(wrap_pyfunction!(py_voice_setup_headroom_safe, m)?)?;
    m.add_function(wrap_pyfunction!(py_voice_setup_input_too_hot, m)?)?;
    m.add_function(wrap_pyfunction!(py_voice_setup_limiter_allowance_db, m)?)?;
    m.add_function(wrap_pyfunction!(
        py_voice_setup_fit_loudness_to_headroom,
        m
    )?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::TAU;

    fn sine_wave(sample_rate: i64, seconds: f64, freq_hz: f64, amplitude: f64) -> Vec<f64> {
        let len = (sample_rate as f64 * seconds) as usize;
        (0..len)
            .map(|i| amplitude * (TAU * freq_hz * i as f64 / sample_rate as f64).sin())
            .collect()
    }

    fn headroom_reading(headroom_db: f64) -> HeadroomMetrics {
        HeadroomMetrics {
            pre_limiter_true_peak_headroom_db: headroom_db,
            limiter_gain_reduction_db: (-headroom_db).max(0.0),
            true_peak_limiter_gain_reduction_db: 0.0,
        }
    }

    #[test]
    fn bounded_quality_score_handles_empty_zero_weight_and_floor() {
        assert_eq!(bounded_quality_score(&[]), 0.0);
        assert_eq!(bounded_quality_score(&[(0.8, 0.0), (0.5, -1.0)]), 0.0);
        assert!((bounded_quality_score(&[(0.0, 1.0)]) - 0.03).abs() < 1e-12);
        assert!((bounded_quality_score(&[(1.5, 1.0)]) - 1.0).abs() < 1e-12);
        assert!((bounded_quality_score(&[(0.5, 2.0), (0.5, 2.0)]) - 0.5).abs() < 1e-12);
        assert!(bounded_quality_score(&[(f64::NAN, 1.0)]).is_nan());
    }

    #[test]
    fn rms_peak_and_active_speech_gain_basics() {
        assert_eq!(rms_db(&[]), -120.0);
        assert_eq!(peak_db(&[]), -120.0);
        let sig = sine_wave(48_000, 0.1, 1000.0, 0.5);
        assert!((peak_db(&sig) - (-6.0206)).abs() < 0.01);
        assert!((rms_db(&sig) - (-9.0309)).abs() < 0.01);
        assert_eq!(frame_rms_db(&sig[..100], 48_000).len(), 1);
        assert!(frame_rms_db(&sig, 48_000).len() >= 2);

        let src = [-20.0, -18.0, -16.0, -14.0];
        let out = [-17.0, -15.0, -13.0, -100.0];
        let mask = [true, true, true, false];
        assert!((active_speech_gain_db(&src, &mask, &out) - 3.0).abs() < 1e-12);
        assert_eq!(
            active_speech_gain_db(&src, &[true, true, false, false], &out),
            0.0
        );
    }

    #[test]
    fn raw_capture_clipping_detects_non_finite_flat_tops_and_event_count() {
        let mut ok = vec![0.1; 100];
        assert!(!raw_capture_is_clipped(&ok, 48_000));

        ok[10] = f64::NAN;
        assert!(raw_capture_is_clipped(&ok, 48_000));

        // 5 samples at 48 kHz is below the 6-sample flat-top limit (0.000125 s).
        let mut five_samples = vec![0.0; 100];
        five_samples[20..25].fill(0.999);
        assert!(!raw_capture_is_clipped(&five_samples, 48_000));

        // 6 samples at 48 kHz (and 44.1 kHz) triggers flat-top clipping.
        five_samples[25] = 0.999;
        assert!(raw_capture_is_clipped(&five_samples, 48_000));
        assert!(raw_capture_is_clipped(&five_samples, 44_100));

        // 20 isolated clicks pass; 21 fail.
        let mut clicks = vec![0.0; 200];
        for i in 0..CLIP_MAX_EVENTS {
            clicks[i * 4] = 1.0;
        }
        assert!(!raw_capture_is_clipped(&clicks, 48_000));
        clicks[CLIP_MAX_EVENTS * 4] = -1.0;
        assert!(raw_capture_is_clipped(&clicks, 48_000));
    }

    #[test]
    fn k_weighted_and_loudness_windows_measure_tone_and_short_term_fallback() {
        let tone_48 = sine_wave(48_000, 2.0, 1000.0, 0.1);
        let weighted = k_weighted_48k(&tone_48, 48_000).unwrap();
        assert_eq!(weighted.len(), tone_48.len());
        let mask = vec![true; weighted.len()];
        let momentary = active_loudness_windows(
            &weighted,
            &mask,
            MOMENTARY_WINDOW_SAMPLES,
            MOMENTARY_HOP_SAMPLES,
        );
        assert!(!momentary.is_empty());
        let lufs = np_median(&momentary);
        assert!(
            lufs > -26.0 && lufs < -20.0,
            "unexpected 1 kHz LUFS: {lufs}"
        );

        // 2 s capture has no 3 s short-term window, so falls back to momentary.
        let feats = vad_masked_speech_features(&tone_48, 48_000, -80.0, None, None).unwrap();
        assert_eq!(feats.short_term_window_count, 0);
        assert_eq!(feats.short_term_lufs_source, "momentary_400ms_fallback");
        assert!(feats.short_term_lufs.is_finite());
        assert_eq!(feats.short_term_lufs, feats.momentary_lufs);

        // Resampling path works cleanly at 44.1 kHz.
        let tone_44 = sine_wave(44_100, 0.5, 1000.0, 0.1);
        let weighted_44 = k_weighted_48k(&tone_44, 44_100).unwrap();
        assert!(weighted_44.len() > tone_44.len());
        assert!(weighted_44.iter().all(|v| v.is_finite()));
        assert!(k_weighted_48k(&tone_48, 0).is_err());
    }

    #[test]
    fn vad_masked_speech_features_preserves_unmasked_persistent_shape() {
        let mut speech = Vec::with_capacity(480_000);
        let mut state: u64 = 0xdead_beef_cafe_babe;
        for _ in 0..480_000 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let unit = (state as f64) / (u64::MAX as f64);
            speech.push((unit * 2.0 - 1.0) * 0.01);
        }
        let expected_shape = persistent_shape_evidence(&speech, 48_000);
        let zeros = vec![0.0; 400];
        let feats = vad_masked_speech_features(&speech, 48_000, -20.0, Some(&zeros), None).unwrap();
        assert_eq!(
            feats.deesser_frame_evidence.persistent_shape,
            expected_shape
        );
        assert!(!feats.deesser_frame_evidence.available);
        assert!(feats.vad_probability_used);
        assert_eq!(feats.vad_active_frame_ratio, 0.0);
    }

    #[test]
    fn gate_recommendation_matches_calibrated_vad_and_cfar_contracts() {
        for (snr, expected) in [(0.0, 0.4725), (5.0, 0.46625), (10.0, 0.46), (20.0, 0.4475)] {
            let rec = recommend_gate_settings(&GateRecommendationInput {
                vad_available: true,
                noise_rms_db: -50.0,
                speech_floor_db: -36.0,
                speech_body_db: -22.0,
                speech_snr_db: snr,
                speech_dynamic_range_db: 8.0,
                range_db: 36.0,
                noise_p95_db: None,
                noise_rms_spread_db: None,
                intra_phrase_gaps_ms: None,
            });
            assert!((rec.vad_threshold - expected).abs() < 1e-12);
            assert_eq!(rec.gate_mode, 1);
        }

        let gaps = [100.0, 160.0, 200.0, 220.0];
        let cfar = recommend_gate_settings(&GateRecommendationInput {
            vad_available: true,
            noise_rms_db: -60.0,
            speech_floor_db: -35.0,
            speech_body_db: -20.0,
            speech_snr_db: 40.0,
            speech_dynamic_range_db: 6.0,
            range_db: 50.0,
            noise_p95_db: Some(-52.0),
            noise_rms_spread_db: Some(4.0),
            intra_phrase_gaps_ms: Some(&gaps),
        });
        assert!((cfar.gate_margin_db - 10.0).abs() < 1e-12);
        assert!((cfar.vad_hold_time_ms - 228.0).abs() < 1e-12);
        assert_eq!(cfar.range_db, 36.0);
    }

    #[test]
    fn sibilance_band_measurement_and_deesser_persistent_shape_compose() {
        let peak_hz = 6000.0;
        let freqs: Vec<f64> = (0..512)
            .map(|i| 1000.0 * (16_000.0_f64 / 1000.0).powf(i as f64 / 511.0))
            .collect();
        let spec: Vec<f64> = freqs
            .iter()
            .map(|&f| {
                let oct = (f / peak_hz).log2() / 0.3;
                -20.0 - 4.5 * oct * oct
            })
            .collect();
        let (lo, hi) = measure_sibilance_band_hz(&freqs, &spec, peak_hz);
        assert!((lo / (peak_hz * 2.0_f64.powf(-0.3)) - 1.0).abs() < 0.05);
        assert!((hi / (peak_hz * 2.0_f64.powf(0.3)) - 1.0).abs() < 0.05);

        let flat = vec![-20.0; freqs.len()];
        let (flo, fhi) = measure_sibilance_band_hz(&freqs, &flat, peak_hz);
        assert!((flo / (peak_hz * 2.0_f64.powf(-0.45)) - 1.0).abs() < 0.02);
        assert!((fhi / (peak_hz * 2.0_f64.powf(0.45)) - 1.0).abs() < 0.02);

        let ev = DeesserEvidenceInput {
            available: true,
            excess_p90_db: Some(-6.0),
            peak_hz: Some(7300.0),
            persistent_shape: PersistentShapeInput {
                supported: true,
                score: Some(0.0),
            },
            ..Default::default()
        };
        let (settings, diag) =
            recommend_deesser_settings(&freqs, &flat, 0.8, 1.0, "usable", None, Some(&ev), None);
        assert!(settings.enabled);
        assert!(diag.persistent_shape_applied);
        assert_eq!(settings.low_cut_hz, defaults::DEESSER_LOW_CUT_DEFAULT_HZ);
        assert_eq!(settings.high_cut_hz, defaults::DEESSER_HIGH_CUT_DEFAULT_HZ);
        assert!(settings.auto_amount >= defaults::DEESSER_AUTO_AMOUNT_DEFAULT);
        assert!(settings.max_reduction_db >= defaults::DEESSER_MAX_REDUCTION_DEFAULT_DB);

        // Invalid noise status disables even with strong persistent score.
        let (inv_settings, inv_diag) =
            recommend_deesser_settings(&freqs, &flat, 0.8, 1.0, " Invalid ", None, Some(&ev), None);
        assert!(!inv_settings.enabled);
        assert!(inv_diag.invalid_evidence);
        assert!(!inv_diag.persistent_shape_applied);
    }

    #[test]
    fn compressor_recommendation_respects_crest_factor_and_custom_profile() {
        let (sharp, _) = recommend_compressor_settings(&CompressorRecommendationInput {
            speech_body_db: -20.0,
            speech_loudness_lufs: -20.0,
            loudness_range_db: 2.0,
            speech_snr_db: 25.0,
            capture_confidence: 0.9,
            dynamics_intensity: "balanced",
            custom_target_p95_db: 3.5,
            custom_peak_cap_db: 8.0,
            target_lufs: None,
            capture_reliable: true,
            speech_peak_db: Some(-2.0),
        });
        assert!((4.0..=6.0).contains(&sharp.attack_ms));
        assert!(sharp.auto_makeup_enabled);
        assert_eq!(sharp.makeup_gain_db, 0.0);

        let (squashed, diag) = recommend_compressor_settings(&CompressorRecommendationInput {
            speech_body_db: -20.0,
            speech_loudness_lufs: -20.0,
            loudness_range_db: 10.0,
            speech_snr_db: 25.0,
            capture_confidence: 0.9,
            dynamics_intensity: "custom",
            custom_target_p95_db: 4.0,
            custom_peak_cap_db: 9.0,
            target_lufs: Some(-16.0),
            capture_reliable: false,
            speech_peak_db: Some(-17.0),
        });
        assert!((9.0..=12.0).contains(&squashed.attack_ms));
        assert!(squashed.ratio < 3.5);
        assert!(!squashed.auto_makeup_enabled);
        assert!((squashed.makeup_gain_db - 4.0).abs() < 1e-12);
        assert_eq!(diag.dynamics_intensity, "custom");
    }

    #[test]
    fn loudness_fit_and_limiter_allowance_match_released_and_allowed_rules() {
        assert_eq!(limiter_allowance_db(true, true, true, false), 3.0);
        assert_eq!(limiter_allowance_db(true, true, true, true), 0.0);
        assert_eq!(limiter_allowance_db(false, true, true, false), 0.0);
        assert!(input_too_hot(-24.0, true));
        assert!(input_too_hot(-26.0, false));
        assert!(!input_too_hot(-26.0, true));

        let mut renders = Vec::new();
        let headroom_at = |target: f64| -6.14 - (target + 14.0);
        let res = fit_loudness_to_headroom(
            true,
            -14.0,
            Some(headroom_reading(headroom_at(-14.0))),
            0.0,
            |_key, target| {
                renders.push(target);
                let hm = headroom_reading(headroom_at(target));
                Ok::<_, ()>((Some(hm), hm))
            },
        )
        .unwrap()
        .expect("should fit");
        assert_eq!(res.0, "target_lufs");
        assert_eq!(res.1, -22.0);
        assert!((res.2.pre_limiter_true_peak_headroom_db - 1.86).abs() < 1e-12);
        assert_eq!(renders, vec![-22.0, -21.0]);

        let mut allowed_renders = Vec::new();
        let allowed = fit_loudness_to_headroom(
            true,
            -14.0,
            Some(headroom_reading(headroom_at(-14.0))),
            LIMITER_ALLOWANCE_DB,
            |_key, target| {
                allowed_renders.push(target);
                let hm = headroom_reading(headroom_at(target));
                Ok::<_, ()>((Some(hm), hm))
            },
        )
        .unwrap()
        .expect("should fit with allowance");
        assert_eq!(allowed.1, -18.0);
        assert!((allowed.2.pre_limiter_true_peak_headroom_db - (-2.14)).abs() < 1e-12);
        assert_eq!(allowed_renders, vec![-18.0, -17.0]);

        // Already safe request performs zero renders.
        let mut none_renders = 0usize;
        let unchanged = fit_loudness_to_headroom(
            true,
            -14.0,
            Some(headroom_reading(1.5)),
            0.0,
            |_key, _target| {
                none_renders += 1;
                Ok::<_, ()>((None, ()))
            },
        )
        .unwrap();
        assert!(unchanged.is_none());
        assert_eq!(none_renders, 0);

        // Unfittable request returns None.
        let unfittable = fit_loudness_to_headroom(
            true,
            -18.0,
            Some(headroom_reading(-4.5)),
            LIMITER_ALLOWANCE_DB,
            |_key, _target| Ok::<_, ()>((Some(headroom_reading(-4.5)), ())),
        )
        .unwrap();
        assert!(unfittable.is_none());
    }
}
