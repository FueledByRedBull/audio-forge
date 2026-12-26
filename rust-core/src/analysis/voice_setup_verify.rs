//! Voice Setup verification, tonal shape error, sibilance change, full-chain
//! validation, and automatic verification reduction.
//!
//! Direct port of the verification and reduction section of
//! `mic_eq.analysis.voice_setup` (lines 1825–end), reusing existing Rust DSP
//! and analysis primitives (`spectral_ops`, `spectrum`, `target`, `headroom`,
//! `compressor_cal`, `dsp::loudness`, and `audio::processor::python_api`).
//!
//! Exposes pure-Rust `pub` types/functions for `voice_setup.rs` and
//! `catch_panic`-wrapped PyO3 bindings via [`register`].

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};

use pyo3::exceptions::{PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PyFloat, PyInt, PyList, PyTuple};

use super::compressor_cal::{
    compressor_p95_target_status, CompressorConfig, DeesserConfig, LimiterConfig, WarmthConfig,
    COMPRESSOR_P95_TARGET_TOLERANCE_DB,
};
use super::headroom::{
    band_array_eq_inputs, flatten_chain_settings, headroom_excess_db,
    LIMITER_GAIN_REDUCTION_WARN_DB,
};
use super::spectral_ops::{
    hanning_window, log_freq_quadrature_weights, np_interp, np_median, np_percentile,
    rfft_mag_sq_frames, rfftfreq, weighted_quantile,
};
use super::spectrum::{analyze_voice_spectrum, VoiceSpectrumResult};
use super::target::get_target_curve;
use super::{
    clamp, numpy_mean, numpy_sum, pairwise_sum_sq, pairwise_sum_sq_f32_as_f64, reduced_rates,
    resample_poly,
};
use crate::audio::processor::python_api::{run_simulate_auto_eq_chain, OfflineChainParams};
use crate::catch_panic;
use crate::config_ranges::{
    COMPRESSOR_TARGET_LUFS_MAX, COMPRESSOR_TARGET_LUFS_MIN, EQ_NUM_BANDS, NOISE_MODEL_DEFAULT,
};
use crate::dsp::eq::EqBandConfig;
use crate::dsp::loudness::k_weighted_48k_inplace;
use crate::py_buffer::{
    extract_bool_flat, extract_f32_flat, extract_f64_flat, flattened_f64, to_py_f32_array,
    to_py_f64_array,
};

/// Minimum required duration for a verification passage (seconds).
pub const SPEECH_MIN_DURATION_S: f64 = 3.0;
/// Analysis frame length for speech loudness/energy masking (milliseconds).
pub const FRAME_MS: f64 = 40.0;
/// Analysis frame hop for speech loudness/energy masking (milliseconds).
pub const HOP_MS: f64 = 20.0;

/// Full-chain verification advises when noise suppression takes more than this
/// many decibels off the voice's sibilants (advice only).
pub const SUPPRESSOR_DULLING_THRESHOLD_DB: f64 = 6.0;
/// Minimum qualifying sibilant frames required to report suppressor dulling.
pub const SUPPRESSOR_DULLING_MIN_FRAMES: usize = 8;
const DULLING_FRAME: usize = 1024;
const DULLING_HOP: usize = 512;

/// In full-chain verification with the noise suppressor enabled, the tonal
/// check measures a second render with only the suppressor switched off.
pub const TONAL_CHECK_BYPASSES_SUPPRESSOR: bool = true;

/// Raw-capture clipping detector thresholds.
pub const CLIP_LEVEL: f64 = 0.999;
pub const CLIP_FLAT_TOP_S: f64 = 0.000_125;
pub const CLIP_MAX_EVENTS: usize = 20;

/// Automatic verification reduction bounds.
pub const MAX_VERIFICATION_ADJUSTMENTS: usize = 3;
pub const MAX_VERIFICATION_BAD_CAPTURES: usize = 3;
pub const LIMITER_PRESSURE_STEP_DB: f64 = 1.0;
pub const TARGET_LUFS_MIN: f64 = COMPRESSOR_TARGET_LUFS_MIN;
pub const TARGET_LUFS_MAX: f64 = COMPRESSOR_TARGET_LUFS_MAX;
pub const REDUCIBLE_TARGETS: [&str; 3] = ["compressor", "limiter", "deesser"];

const LIMITER_REQUIRED_KEYS: [&str; 4] = [
    "enabled",
    "ceiling_db",
    "release_ms",
    "careful_output_enabled",
];

const REDUCTION_METRIC_KEYS: [(&str, &str); 3] = [
    ("compressor", "compressor_gain_reduction_p95_db"),
    ("limiter", "limiter_pressure_db"),
    ("deesser", "deesser_gain_reduction_p95_db"),
];

const SNR_BAND_RANGES: [(&str, f64, f64); 4] = [
    ("low", 80.0, 250.0),
    ("body", 250.0, 1_000.0),
    ("presence", 1_000.0, 4_500.0),
    ("sibilance", 4_500.0, 10_000.0),
];

const LOUDNESS_ANALYSIS_RATE: usize = 48_000;

/// Error returned by [`validate_voice_setup_verification`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VerificationError {
    /// Cooperative cancellation was requested between rendering/analysis stages.
    Cancelled,
    /// Invalid input or simulator failure.
    Message(String),
}

impl std::fmt::Display for VerificationError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Cancelled => f.write_str("analysis cancelled"),
            Self::Message(msg) => f.write_str(msg),
        }
    }
}

impl std::error::Error for VerificationError {}

/// Pure-Rust representation of a candidate simulation result consumed by the verifier.
#[derive(Debug, Clone)]
pub struct VerificationSimOutput {
    pub simulation_backend: String,
    pub output_audio: Option<Vec<f32>>,
    pub input_rms_db: Option<f64>,
    pub output_rms_db: Option<f64>,
    pub compressor_gain_reduction_median_db: f64,
    pub compressor_gain_reduction_p95_db: f64,
    pub compressor_gain_reduction_db: f64,
    pub deesser_gain_reduction_median_db: f64,
    pub deesser_gain_reduction_p95_db: f64,
    pub output_true_peak_db: f64,
    pub limiter_effective_ceiling_db: Option<f64>,
    pub true_peak_limited_events: u64,
    pub limiter_gain_reduction_db: f64,
    pub true_peak_limiter_gain_reduction_db: f64,
    pub pre_limiter_true_peak_headroom_db: Option<f64>,
}

impl Default for VerificationSimOutput {
    fn default() -> Self {
        Self {
            simulation_backend: "unavailable".to_string(),
            output_audio: None,
            input_rms_db: None,
            output_rms_db: None,
            compressor_gain_reduction_median_db: 0.0,
            compressor_gain_reduction_p95_db: 120.0,
            compressor_gain_reduction_db: 120.0,
            deesser_gain_reduction_median_db: 0.0,
            deesser_gain_reduction_p95_db: 0.0,
            output_true_peak_db: 120.0,
            limiter_effective_ceiling_db: None,
            true_peak_limited_events: 0,
            limiter_gain_reduction_db: 0.0,
            true_peak_limiter_gain_reduction_db: 0.0,
            pre_limiter_true_peak_headroom_db: None,
        }
    }
}

/// Which render pass the verifier is requesting from a simulation callback.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VerificationRenderPass {
    /// Normal candidate chain on the verification capture.
    MainVoice,
    /// Normal candidate chain on the room-noise capture.
    MainNoise,
    /// Frontend alone (pre-filter, gate, suppressor) with EQ/de-esser/comp/limiter off.
    FrontendVoice,
    /// Full chain with only the suppressor disabled, on the verification capture.
    TonalBypassVoice,
    /// Full chain with only the suppressor disabled, on the room-noise capture.
    TonalBypassNoise,
}

/// Pure-Rust speech frame energy/activity and momentary loudness spread summary.
#[derive(Debug, Clone, PartialEq)]
pub struct SpeechFeatures {
    pub frame_db: Vec<f64>,
    pub active_frame_mask: Vec<bool>,
    pub active_loudness_spread_db: f64,
}

/// Pure-Rust EQ layer configuration for native downstream verification renders.
#[derive(Debug, Clone)]
pub struct VerificationEqConfig {
    pub enabled: bool,
    pub bands: [(f64, f64, f64); EQ_NUM_BANDS],
    pub correction_bands: Option<[EqBandConfig; EQ_NUM_BANDS]>,
    pub tone_bands: Option<[EqBandConfig; EQ_NUM_BANDS]>,
}

/// Pure-Rust candidate setup parameters consumed by [`validate_voice_setup_verification`].
#[derive(Debug, Clone)]
pub struct VerificationSetupConfig {
    pub target_preset: String,
    pub full_chain: bool,
    pub suppressor_enabled: bool,
    pub suppressor_model: String,
    pub target_p95_reduction_db: f64,
    pub peak_reduction_cap_db: f64,
    pub deesser_max_reduction_db: f64,
    pub limiter_ceiling_db: f64,
    pub limiter_allowance_db: f64,
    pub tonal_check_bypasses_suppressor: bool,
}

/// Structured result of [`validate_voice_setup_verification`] and [`verification_outcome`].
#[derive(Debug, Clone, PartialEq)]
pub struct VerificationOutcome {
    pub decision: String,
    pub reasons: Vec<String>,
    pub reason_codes: Vec<String>,
    pub reduction_targets: Vec<String>,
    pub perceptual_validation: bool,
    pub evidence_scope: Option<String>,
    pub full_chain: Option<bool>,
    pub full_chain_active_gain_db: Option<f64>,
    pub full_chain_voice_dropout: Option<bool>,
    pub spectral_target_error_before_db: Option<f64>,
    pub spectral_target_error_after_db: Option<f64>,
    pub frequency_dependent_snr_db: Option<BTreeMap<String, f64>>,
    pub loudness_variation_before_db: Option<f64>,
    pub loudness_variation_after_db: Option<f64>,
    pub noise_floor_change_db: Option<f64>,
    pub relative_noise_floor_change_db: Option<f64>,
    pub snr_change_db: Option<f64>,
    pub compressor_gain_reduction_median_db: Option<f64>,
    pub compressor_gain_reduction_p95_db: Option<f64>,
    pub compressor_gain_reduction_peak_db: Option<f64>,
    pub deesser_gain_reduction_median_db: Option<f64>,
    pub deesser_gain_reduction_p95_db: Option<f64>,
    pub output_true_peak_db: Option<f64>,
    pub limiter_activity_events: Option<u64>,
    pub limiter_gain_reduction_db: Option<f64>,
    pub true_peak_limiter_gain_reduction_db: Option<f64>,
    pub limiter_pressure_db: Option<f64>,
    pub clipped: Option<bool>,
    pub simulation_backend: Option<String>,
    pub suppressor_dulling_present: bool,
    pub suppressor_dulling_db: Option<f64>,
    pub suppressor_dulling_abstained: Option<bool>,
    pub suppressor_dulling_advice: Option<String>,
}

/// Build a stable verifier result with empty optional diagnostic fields.
pub fn verification_outcome(
    decision: &str,
    reasons: Vec<String>,
    reason_codes: Vec<String>,
    reduction_targets: Vec<String>,
) -> VerificationOutcome {
    VerificationOutcome {
        decision: decision.to_string(),
        reasons,
        reason_codes,
        reduction_targets,
        perceptual_validation: false,
        evidence_scope: None,
        full_chain: None,
        full_chain_active_gain_db: None,
        full_chain_voice_dropout: None,
        spectral_target_error_before_db: None,
        spectral_target_error_after_db: None,
        frequency_dependent_snr_db: None,
        loudness_variation_before_db: None,
        loudness_variation_after_db: None,
        noise_floor_change_db: None,
        relative_noise_floor_change_db: None,
        snr_change_db: None,
        compressor_gain_reduction_median_db: None,
        compressor_gain_reduction_p95_db: None,
        compressor_gain_reduction_peak_db: None,
        deesser_gain_reduction_median_db: None,
        deesser_gain_reduction_p95_db: None,
        output_true_peak_db: None,
        limiter_activity_events: None,
        limiter_gain_reduction_db: None,
        true_peak_limiter_gain_reduction_db: None,
        limiter_pressure_db: None,
        clipped: None,
        simulation_backend: None,
        suppressor_dulling_present: false,
        suppressor_dulling_db: None,
        suppressor_dulling_abstained: None,
        suppressor_dulling_advice: None,
    }
}

/// One automatic verification reduction step (mirrors Python's `VerificationReduction`).
#[derive(Debug, Clone, PartialEq)]
pub struct VerificationReduction {
    pub compressor: BTreeMap<String, f64>,
    pub compressor_auto_makeup_enabled: Option<bool>,
    pub deesser: BTreeMap<String, f64>,
    pub notes: Vec<String>,
    pub adjusted_target_lufs: Option<f64>,
}

/// Voice-band RMS error (dB) for a house curve or a voice-safe tone delta.
pub fn shape_error_db(
    measured_freqs: &[f64],
    measured_db: &[f64],
    target_preset: &str,
    reference_db: Option<&[f64]>,
) -> Result<f64, String> {
    if measured_freqs.len() != measured_db.len() {
        return Err("measured_freqs and measured_db must have the same length".to_string());
    }
    if let Some(reference) = reference_db {
        if reference.len() != measured_db.len() {
            return Ok(f64::INFINITY);
        }
    }

    let mut freqs = Vec::new();
    let mut measured = Vec::new();
    let mut reference = Vec::new();
    for (idx, (&freq, &val)) in measured_freqs.iter().zip(measured_db.iter()).enumerate() {
        if (80.0..=12_000.0).contains(&freq) {
            freqs.push(freq);
            measured.push(val);
            if let Some(ref_slice) = reference_db {
                reference.push(ref_slice[idx]);
            } else {
                reference.push(val);
            }
        }
    }
    if freqs.len() < 8 {
        return Ok(f64::INFINITY);
    }

    let mut target = get_target_curve(&freqs, target_preset, Some(&reference), "adaptive")?;
    let weights = log_freq_quadrature_weights(&freqs);
    let target_med = weighted_quantile(&target, &weights, 0.5).map_err(str::to_string)?;
    for value in &mut target {
        *value -= target_med;
    }

    let sq_terms: Vec<f64> = if reference_db.is_none() {
        let measured_med = weighted_quantile(&measured, &weights, 0.5).map_err(str::to_string)?;
        measured
            .iter()
            .zip(target.iter())
            .zip(weights.iter())
            .map(|((&m, &t), &w)| {
                let diff = (m - measured_med) - t;
                w * diff * diff
            })
            .collect()
    } else {
        let delta: Vec<f64> = measured
            .iter()
            .zip(reference.iter())
            .map(|(&m, &r)| m - r)
            .collect();
        let delta_med = weighted_quantile(&delta, &weights, 0.5).map_err(str::to_string)?;
        delta
            .iter()
            .zip(target.iter())
            .zip(weights.iter())
            .map(|((&d, &t), &w)| {
                let diff = (d - delta_med) - t;
                w * diff * diff
            })
            .collect()
    };

    Ok(numpy_sum(&sq_terms).sqrt())
}

/// Per-frame band energy in dB for Hann-windowed 1024-sample / 512-hop frames.
///
/// Mirrors `voice_setup._band_levels_db`: sums bins with `low_hz <= freq < high_hz`.
pub fn band_levels_db(audio: &[f64], sample_rate: usize, low_hz: f64, high_hz: f64) -> Vec<f64> {
    if audio.len() < DULLING_FRAME || sample_rate == 0 {
        return Vec::new();
    }
    let n_frames = (audio.len() - DULLING_FRAME) / DULLING_HOP + 1;
    let window = hanning_window(DULLING_FRAME);
    let mut frames = Vec::with_capacity(n_frames * DULLING_FRAME);
    for frame_idx in 0..n_frames {
        let start = frame_idx * DULLING_HOP;
        frames.extend_from_slice(&audio[start..start + DULLING_FRAME]);
    }
    let power = rfft_mag_sq_frames(&frames, n_frames, DULLING_FRAME, &window);
    let freqs = rfftfreq(DULLING_FRAME, 1.0 / sample_rate as f64);
    let n_bins = freqs.len();
    let band_indices: Vec<usize> = freqs
        .iter()
        .enumerate()
        .filter_map(|(idx, &f)| (f >= low_hz && f < high_hz).then_some(idx))
        .collect();

    let mut levels = Vec::with_capacity(n_frames);
    let mut band_buf = Vec::with_capacity(band_indices.len());
    for frame_idx in 0..n_frames {
        let row = &power[frame_idx * n_bins..(frame_idx + 1) * n_bins];
        band_buf.clear();
        for &bin in &band_indices {
            band_buf.push(row[bin]);
        }
        levels.push(10.0 * (numpy_sum(&band_buf) + 1.0e-20).log10());
    }
    levels
}

/// How much the frontend took off the voice's own sibilants, from the take alone.
///
/// Negative is a loss. Returns `(None, count)` when fewer than
/// [`SUPPRESSOR_DULLING_MIN_FRAMES`] frames qualify.
pub fn sibilant_change_db(
    voice_in: &[f64],
    voice_out: &[f64],
    noise_in: &[f64],
    sample_rate: usize,
) -> (Option<f64>, usize) {
    if voice_in.len() != voice_out.len()
        || voice_in.len() < DULLING_FRAME
        || noise_in.len() < DULLING_FRAME
        || sample_rate == 0
    {
        return (None, 0);
    }
    let high_in = band_levels_db(voice_in, sample_rate, 5_000.0, 9_000.0);
    let high_out = band_levels_db(voice_out, sample_rate, 5_000.0, 9_000.0);
    let body_in = band_levels_db(voice_in, sample_rate, 250.0, 2_000.0);
    let body_out = band_levels_db(voice_out, sample_rate, 250.0, 2_000.0);
    let room_high_frames = band_levels_db(noise_in, sample_rate, 5_000.0, 9_000.0);
    let room_high = np_median(&room_high_frames);

    let high_p90 = np_percentile(&high_in, 90.0);
    let room_threshold = room_high + 10.0;
    let sibilant_deltas: Vec<f64> = high_in
        .iter()
        .zip(high_out.iter())
        .filter_map(|(&hi, &ho)| (hi >= high_p90 && hi >= room_threshold).then_some(ho - hi))
        .collect();
    let count = sibilant_deltas.len();
    if count < SUPPRESSOR_DULLING_MIN_FRAMES {
        return (None, count);
    }

    let body_p67 = np_percentile(&body_in, 67.0);
    let voiced_deltas: Vec<f64> = body_in
        .iter()
        .zip(body_out.iter())
        .filter_map(|(&bi, &bo)| (bi >= body_p67).then_some(bo - bi))
        .collect();
    (
        Some(numpy_mean(&sibilant_deltas) - numpy_mean(&voiced_deltas)),
        count,
    )
}

/// Whether a raw setup capture is non-finite or held at full scale.
pub fn raw_capture_is_clipped(audio: &[f32], sample_rate: usize) -> bool {
    let flat_top = ((sample_rate as f64 * CLIP_FLAT_TOP_S).round_ties_even() as usize).max(2);
    let mut runs = 0usize;
    let mut run_len = 0usize;
    for &sample in audio {
        if !sample.is_finite() {
            return true;
        }
        if f64::from(sample.abs()) >= CLIP_LEVEL {
            run_len += 1;
            if run_len >= flat_top {
                return true;
            }
        } else if run_len > 0 {
            runs += 1;
            run_len = 0;
            if runs > CLIP_MAX_EVENTS {
                return true;
            }
        }
    }
    if run_len > 0 {
        runs += 1;
    }
    runs > CLIP_MAX_EVENTS
}

/// Signal RMS level in dBFS (`-120.0` for empty input).
pub fn rms_db(audio: &[f32]) -> f64 {
    if audio.is_empty() {
        return -120.0;
    }
    let mean_sq = (0.0 + pairwise_sum_sq_f32_as_f64(audio)) / audio.len() as f64;
    20.0 * (mean_sq.sqrt() + 1.0e-9).log10()
}

/// Median active-frame level gain in dB between source and rendered frames.
pub fn active_speech_gain_db(
    source_db: &[f64],
    active_frame_mask: &[bool],
    output_db: &[f64],
) -> f64 {
    let count = source_db
        .len()
        .min(output_db.len())
        .min(active_frame_mask.len());
    let mut deltas = Vec::new();
    for idx in 0..count {
        if active_frame_mask[idx] && source_db[idx].is_finite() && output_db[idx].is_finite() {
            deltas.push(output_db[idx] - source_db[idx]);
        }
    }
    if deltas.len() < 3 {
        0.0
    } else {
        np_median(&deltas)
    }
}

fn bessel_i0(x: f64) -> f64 {
    let ax = x.abs();
    if ax < 3.75 {
        let y = (x / 3.75).powi(2);
        1.0 + y
            * (3.515_622_9
                + y * (3.089_942_4
                    + y * (1.206_749_2 + y * (0.265_973_2 + y * (0.036_076_8 + y * 0.004_581_3)))))
    } else {
        let y = 3.75 / ax;
        (ax.exp() / ax.sqrt())
            * (0.398_942_28
                + y * (0.013_285_92
                    + y * (0.002_253_19
                        + y * (-0.001_575_65
                            + y * (0.009_162_81
                                + y * (-0.020_577_06
                                    + y * (0.026_355_37
                                        + y * (-0.016_476_33 + y * 0.003_923_77))))))))
    }
}

fn kaiser_sinc_taps(up: usize, down: usize) -> Vec<f64> {
    let max_rate = up.max(down);
    let half_length = 10 * max_rate;
    let len = 2 * half_length + 1;
    let cutoff = 1.0 / max_rate as f64;
    let beta = 5.0;
    let denom = bessel_i0(beta);
    let mut taps = Vec::with_capacity(len);
    let mut sum = 0.0;
    for i in 0..len {
        let pos = i as f64 - half_length as f64;
        let scaled = pos * cutoff;
        let sinc = if scaled == 0.0 {
            1.0
        } else {
            let px = std::f64::consts::PI * scaled;
            px.sin() / px
        };
        let norm = (2.0 * i as f64) / ((len - 1).max(1) as f64) - 1.0;
        let window = bessel_i0(beta * (1.0 - norm * norm).max(0.0).sqrt()) / denom;
        let tap = sinc * cutoff * window;
        sum += tap;
        taps.push(tap);
    }
    if sum != 0.0 {
        for tap in &mut taps {
            *tap = *tap / sum * up as f64;
        }
    }
    taps
}

fn active_loudness_windows(
    weighted: &[f64],
    active_mask: &[bool],
    window_samples: usize,
    hop_samples: usize,
) -> Vec<f64> {
    let mut values = Vec::new();
    if window_samples == 0 || hop_samples == 0 || weighted.len() < window_samples {
        return values;
    }
    let mut start = 0usize;
    while start + window_samples <= weighted.len() {
        let stop = start + window_samples;
        let active_count = active_mask[start..stop].iter().filter(|&&v| v).count();
        if (active_count as f64 / window_samples as f64) >= 0.55 {
            let mean_sq = (0.0 + pairwise_sum_sq(&weighted[start..stop])) / window_samples as f64;
            values.push(-0.691 + 10.0 * (mean_sq + 1.0e-12).log10());
        }
        start += hop_samples;
    }
    values
}

/// Extract energy-masked frame levels, dilated active mask, and BS.1770
/// momentary active loudness spread (matching `_vad_masked_speech_features`
/// with `vad_probabilities=None`).
pub fn energy_masked_speech_features(
    speech: &[f32],
    sample_rate: usize,
    noise_rms_db: f64,
) -> Result<SpeechFeatures, String> {
    if sample_rate == 0 {
        return Err("sample_rate must be positive".to_string());
    }
    let signal: Vec<f64> = speech.iter().map(|&s| f64::from(s)).collect();
    let frame_size = ((sample_rate as f64 * FRAME_MS / 1000.0) as usize).max(256);
    let hop_size = ((sample_rate as f64 * HOP_MS / 1000.0) as usize).max(128);

    let (starts, frame_db): (Vec<usize>, Vec<f64>) = if signal.len() < frame_size {
        let db = if signal.is_empty() {
            -120.0
        } else {
            let mean_sq = (0.0 + pairwise_sum_sq(&signal)) / signal.len() as f64;
            10.0 * (mean_sq + 1.0e-12).log10()
        };
        (vec![0], vec![db])
    } else {
        let n_frames = (signal.len() - frame_size) / hop_size + 1;
        let mut starts = Vec::with_capacity(n_frames);
        let mut frame_db = Vec::with_capacity(n_frames);
        for frame_idx in 0..n_frames {
            let start = frame_idx * hop_size;
            starts.push(start);
            let mean_sq =
                (0.0 + pairwise_sum_sq(&signal[start..start + frame_size])) / frame_size as f64;
            frame_db.push(10.0 * (mean_sq + 1.0e-12).log10());
        }
        (starts, frame_db)
    };

    let adaptive_floor = (noise_rms_db + 6.0).max(np_percentile(&frame_db, 30.0) + 2.0);
    let raw_active: Vec<bool> = frame_db.iter().map(|&db| db >= adaptive_floor).collect();
    let active_frames: Vec<bool> = if raw_active.len() >= 3 {
        (0..raw_active.len())
            .map(|idx| {
                let left = idx.saturating_sub(1);
                let right = (idx + 1).min(raw_active.len() - 1);
                raw_active[left..=right].iter().any(|&v| v)
            })
            .collect()
    } else {
        raw_active
    };

    let mut sample_mask = vec![false; signal.len()];
    for (&start, &active) in starts.iter().zip(active_frames.iter()) {
        if active {
            let end = (start + frame_size).min(signal.len());
            sample_mask[start..end].fill(true);
        }
    }

    let (mut weighted, mut weighted_mask) = if sample_rate == LOUDNESS_ANALYSIS_RATE {
        (signal, sample_mask)
    } else {
        let (up, down) =
            reduced_rates(LOUDNESS_ANALYSIS_RATE, sample_rate).map_err(str::to_string)?;
        let taps = kaiser_sinc_taps(up, down);
        let resampled = resample_poly(&signal, up, down, &taps).map_err(str::to_string)?;
        let mask_f64: Vec<f64> = sample_mask
            .iter()
            .map(|&b| if b { 1.0 } else { 0.0 })
            .collect();
        let resampled_mask = resample_poly(&mask_f64, up, down, &taps).map_err(str::to_string)?;
        let mask_bool: Vec<bool> = resampled_mask.into_iter().map(|v| v >= 0.5).collect();
        (resampled, mask_bool)
    };
    k_weighted_48k_inplace(&mut weighted);

    if weighted_mask.len() < weighted.len() {
        weighted_mask.resize(weighted.len(), false);
    } else if weighted_mask.len() > weighted.len() {
        weighted_mask.truncate(weighted.len());
    }

    let momentary_loudness = active_loudness_windows(
        &weighted,
        &weighted_mask,
        (0.400 * LOUDNESS_ANALYSIS_RATE as f64) as usize,
        (0.100 * LOUDNESS_ANALYSIS_RATE as f64) as usize,
    );
    let active_loudness_spread_db = if momentary_loudness.len() >= 4 {
        np_percentile(&momentary_loudness, 95.0) - np_percentile(&momentary_loudness, 10.0)
    } else {
        0.0
    };

    Ok(SpeechFeatures {
        frame_db,
        active_frame_mask: active_frames,
        active_loudness_spread_db,
    })
}

/// Run a pure-Rust downstream (EQ -> de-esser -> compressor -> warmth -> limiter)
/// verification simulation via [`run_simulate_auto_eq_chain`].
pub fn run_downstream_simulation(
    audio: &[f32],
    sample_rate: usize,
    eq: &VerificationEqConfig,
    deesser: &DeesserConfig,
    compressor: &CompressorConfig,
    limiter: &LimiterConfig,
    warmth: &WarmthConfig,
) -> Result<VerificationSimOutput, String> {
    let params = OfflineChainParams {
        full_chain: false,
        processing_mode: "normal".to_string(),
        input_pre_filtered: false,
        frontend_latency_samples: 0,
        frontend_activity_evidence: None,
        eq_enabled: eq.enabled,
        bands: eq.bands,
        correction_bands: eq.correction_bands,
        tone_bands: eq.tone_bands,
        deesser_enabled: deesser.enabled,
        deesser_auto_enabled: deesser.auto_enabled,
        deesser_auto_amount: deesser.auto_amount,
        deesser_low_cut_hz: deesser.low_cut_hz,
        deesser_high_cut_hz: deesser.high_cut_hz,
        deesser_threshold_db: deesser.threshold_db,
        deesser_ratio: deesser.ratio,
        deesser_attack_ms: deesser.attack_ms,
        deesser_release_ms: deesser.release_ms,
        deesser_max_reduction_db: deesser.max_reduction_db,
        compressor_enabled: compressor.enabled,
        compressor_threshold_db: compressor.threshold_db,
        compressor_ratio: compressor.ratio,
        compressor_attack_ms: compressor.attack_ms,
        compressor_release_ms: compressor.release_ms,
        compressor_makeup_gain_db: compressor.makeup_gain_db,
        compressor_adaptive_release: compressor.adaptive_release,
        compressor_base_release_ms: compressor.base_release_ms,
        compressor_auto_makeup_enabled: compressor.auto_makeup_enabled,
        compressor_target_lufs: compressor.target_lufs,
        compressor_noise_reference_reliability: compressor.noise_reference_reliability,
        compressor_sidechain_highpass_enabled: compressor.sidechain_highpass_enabled,
        warmth_enabled: warmth.enabled,
        warmth_drive_db: warmth.drive_db,
        warmth_character: warmth.character,
        warmth_mix: warmth.mix,
        limiter_enabled: limiter.enabled,
        limiter_lookahead_ms: 0.5,
        limiter_ceiling_db: limiter.ceiling_db,
        limiter_release_ms: limiter.release_ms,
        limiter_careful_output_enabled: limiter.careful_output_enabled,
        return_output_audio: true,
        return_auto_makeup_activity: false,
    };
    let metrics = run_simulate_auto_eq_chain(audio, sample_rate as f64, &params)?;
    Ok(VerificationSimOutput {
        simulation_backend: "rust".to_string(),
        output_audio: metrics.output_audio,
        input_rms_db: Some(f64::from(metrics.input_rms_db)),
        output_rms_db: Some(f64::from(metrics.output_rms_db)),
        compressor_gain_reduction_median_db: f64::from(metrics.compressor_gain_reduction_median_db),
        compressor_gain_reduction_p95_db: f64::from(metrics.compressor_gain_reduction_p95_db),
        compressor_gain_reduction_db: f64::from(metrics.compressor_gain_reduction_db),
        deesser_gain_reduction_median_db: f64::from(metrics.deesser_gain_reduction_median_db),
        deesser_gain_reduction_p95_db: f64::from(metrics.deesser_gain_reduction_p95_db),
        output_true_peak_db: f64::from(metrics.output_true_peak_db),
        limiter_effective_ceiling_db: Some(f64::from(metrics.limiter_effective_ceiling_db)),
        true_peak_limited_events: metrics.true_peak_limited_events,
        limiter_gain_reduction_db: f64::from(metrics.limiter_gain_reduction_db),
        true_peak_limiter_gain_reduction_db: f64::from(metrics.true_peak_limiter_gain_reduction_db),
        pre_limiter_true_peak_headroom_db: Some(f64::from(
            metrics.pre_limiter_true_peak_headroom_db,
        )),
    })
}

/// Optional headroom safety check helper reusing existing `headroom::headroom_excess_db`.
pub fn sim_output_headroom_safe(sim: &VerificationSimOutput) -> bool {
    match sim.pre_limiter_true_peak_headroom_db {
        Some(pre)
            if pre.is_finite()
                && sim.limiter_gain_reduction_db.is_finite()
                && sim.true_peak_limiter_gain_reduction_db.is_finite() =>
        {
            headroom_excess_db(
                pre,
                sim.limiter_gain_reduction_db,
                sim.true_peak_limiter_gain_reduction_db,
            ) <= 0.0
        }
        _ => false,
    }
}

/// Validate a candidate chain against a second speech capture.
///
/// The simulator, spectrum analyzer, shape error, speech feature extractor, and
/// cancellation check are supplied as closures so the same core logic runs
/// natively in Rust and when Python callers/tests supply monkeypatched hooks.
#[allow(clippy::too_many_arguments, clippy::vec_init_then_push)]
pub fn validate_voice_setup_verification<SimFn, SpecFn, ShapeFn, FeatFn, CancelFn>(
    noise: &[f32],
    original: &[f32],
    verification: &[f32],
    render_noise: &[f32],
    render_verification: &[f32],
    sample_rate: usize,
    cfg: &VerificationSetupConfig,
    mut sim_fn: SimFn,
    mut analyze_spectrum_fn: SpecFn,
    mut shape_error_fn: ShapeFn,
    mut speech_features_fn: FeatFn,
    mut cancel_check: CancelFn,
) -> Result<VerificationOutcome, VerificationError>
where
    SimFn:
        FnMut(VerificationRenderPass, &[f32]) -> Result<VerificationSimOutput, VerificationError>,
    SpecFn: FnMut(&[f32], usize, Option<&[f32]>) -> Result<VoiceSpectrumResult, VerificationError>,
    ShapeFn: FnMut(&[f64], &[f64], &str, Option<&[f64]>) -> Result<f64, VerificationError>,
    FeatFn: FnMut(&[f32], usize, f64, Option<&[f32]>) -> Result<SpeechFeatures, VerificationError>,
    CancelFn: FnMut() -> Result<bool, VerificationError>,
{
    let check_cancel = |cancel: &mut CancelFn| -> Result<(), VerificationError> {
        if cancel()? {
            Err(VerificationError::Cancelled)
        } else {
            Ok(())
        }
    };

    let full_chain = cfg.full_chain;
    if full_chain {
        for (name, audio) in [
            ("noise", render_noise),
            ("verification", render_verification),
        ] {
            if raw_capture_is_clipped(audio, sample_rate) {
                let mut reasons = Vec::new();
                reasons.push(format!("raw {name} capture was non-finite or clipped"));
                return Ok(verification_outcome(
                    "retry",
                    reasons,
                    vec!["verification_capture_invalid".to_string()],
                    Vec::new(),
                ));
            }
        }
    }

    let processed = sim_fn(VerificationRenderPass::MainVoice, render_verification)?;
    check_cancel(&mut cancel_check)?;
    let processed_noise = sim_fn(VerificationRenderPass::MainNoise, render_noise)?;
    check_cancel(&mut cancel_check)?;

    if processed.simulation_backend != "rust"
        || processed.output_audio.is_none()
        || processed_noise.output_audio.is_none()
    {
        let mut reasons = Vec::new();
        reasons.push("native verification renderer is unavailable".to_string());
        let mut outcome = verification_outcome(
            "rollback",
            reasons,
            vec!["native_verification_unavailable".to_string()],
            Vec::new(),
        );
        outcome.simulation_backend = Some(processed.simulation_backend);
        return Ok(outcome);
    }

    let rendered = processed.output_audio.unwrap_or_default();
    let rendered_noise = processed_noise.output_audio.unwrap_or_default();

    let suppressor_on = full_chain && cfg.suppressor_enabled;
    let frontend_voice = if suppressor_on {
        let front = sim_fn(VerificationRenderPass::FrontendVoice, render_verification)?;
        check_cancel(&mut cancel_check)?;
        front.output_audio
    } else {
        None
    };

    let tone_audio = if cfg.tonal_check_bypasses_suppressor && suppressor_on {
        let tv = sim_fn(
            VerificationRenderPass::TonalBypassVoice,
            render_verification,
        )?
        .output_audio
        .ok_or_else(|| {
            VerificationError::Message(
                "tonal bypass simulation did not return output_audio".to_string(),
            )
        })?;
        let tn = sim_fn(VerificationRenderPass::TonalBypassNoise, render_noise)?
            .output_audio
            .ok_or_else(|| {
                VerificationError::Message(
                    "tonal bypass noise simulation did not return output_audio".to_string(),
                )
            })?;
        check_cancel(&mut cancel_check)?;
        Some((tv, tn))
    } else {
        None
    };

    let original_spectrum = analyze_spectrum_fn(original, sample_rate, None)?;
    check_cancel(&mut cancel_check)?;
    let before_spectrum = analyze_spectrum_fn(verification, sample_rate, Some(noise))?;
    check_cancel(&mut cancel_check)?;
    let after_spectrum = analyze_spectrum_fn(&rendered, sample_rate, Some(&rendered_noise))?;
    check_cancel(&mut cancel_check)?;
    let tone_spectrum_owned = if let Some((ref tv, ref tn)) = tone_audio {
        let spec = analyze_spectrum_fn(tv, sample_rate, Some(tn))?;
        check_cancel(&mut cancel_check)?;
        Some(spec)
    } else {
        check_cancel(&mut cancel_check)?;
        None
    };
    let tone_spectrum = tone_spectrum_owned.as_ref().unwrap_or(&after_spectrum);

    let before_error = shape_error_fn(
        &before_spectrum.freqs,
        &before_spectrum.median_spectrum_db,
        &cfg.target_preset,
        Some(&before_spectrum.median_spectrum_db),
    )?;
    let after_error = shape_error_fn(
        &tone_spectrum.freqs,
        &tone_spectrum.median_spectrum_db,
        &cfg.target_preset,
        Some(&before_spectrum.median_spectrum_db),
    )?;

    let orig_left = original_spectrum
        .median_spectrum_db
        .first()
        .copied()
        .unwrap_or(0.0);
    let orig_right = original_spectrum
        .median_spectrum_db
        .last()
        .copied()
        .unwrap_or(0.0);
    let original_shape = np_interp(
        &before_spectrum.freqs,
        &original_spectrum.freqs,
        &original_spectrum.median_spectrum_db,
        orig_left,
        orig_right,
    );
    let mut repeatability_delta: Vec<f64> = before_spectrum
        .freqs
        .iter()
        .zip(before_spectrum.median_spectrum_db.iter())
        .zip(original_shape.iter())
        .filter_map(|((&f, &b), &o)| (80.0..=12_000.0).contains(&f).then_some(b - o))
        .collect();
    let rep_median = np_median(&repeatability_delta);
    for value in &mut repeatability_delta {
        *value -= rep_median;
    }
    let rep_sq: Vec<f64> = repeatability_delta.iter().map(|&d| d * d).collect();
    let shape_delta = numpy_mean(&rep_sq).sqrt();

    let original_level = rms_db(original);
    let verification_level = rms_db(verification);
    let before_features =
        speech_features_fn(verification, sample_rate, rms_db(noise), Some(noise))?;
    check_cancel(&mut cancel_check)?;
    let after_features = speech_features_fn(
        &rendered,
        sample_rate,
        rms_db(&rendered_noise),
        Some(&rendered_noise),
    )?;
    check_cancel(&mut cancel_check)?;

    let mut full_chain_active_gain_db = 0.0;
    let mut full_chain_voice_dropout = false;
    if full_chain {
        full_chain_active_gain_db = active_speech_gain_db(
            &before_features.frame_db,
            &before_features.active_frame_mask,
            &after_features.frame_db,
        );
        full_chain_voice_dropout = full_chain_active_gain_db < -12.0;
    }

    let target_p95 = cfg.target_p95_reduction_db;
    let peak_cap = cfg.peak_reduction_cap_db;
    let measured_p95 = processed.compressor_gain_reduction_p95_db;
    let measured_peak = processed.compressor_gain_reduction_db;
    let output_true_peak = processed.output_true_peak_db;
    let ceiling = processed
        .limiter_effective_ceiling_db
        .unwrap_or(cfg.limiter_ceiling_db);
    let limiter_events = processed.true_peak_limited_events;
    let main_limiter_gain_reduction = processed.limiter_gain_reduction_db;
    let true_peak_limiter_gain_reduction = processed.true_peak_limiter_gain_reduction_db;
    let limiter_gain_reduction = main_limiter_gain_reduction.max(true_peak_limiter_gain_reduction);
    let compressor_p95_excess = measured_p95 > target_p95 + COMPRESSOR_P95_TARGET_TOLERANCE_DB;
    let deesser_p95 = processed.deesser_gain_reduction_p95_db;
    let deesser_limit = cfg.deesser_max_reduction_db;
    let deesser_excess = deesser_p95 > deesser_limit * 0.9;

    // Only a setup that recorded the limiter allowance may lean on it; its final
    // true-peak stage keeps its limit. Anything else keeps the released rule.
    let allowance_db = cfg.limiter_allowance_db;
    let main_limiter_limit = if allowance_db > 0.0 {
        allowance_db
    } else {
        LIMITER_GAIN_REDUCTION_WARN_DB
    };
    let limiter_pressure = if allowance_db > 0.0 {
        main_limiter_gain_reduction > allowance_db
            || true_peak_limiter_gain_reduction > LIMITER_GAIN_REDUCTION_WARN_DB
    } else {
        limiter_gain_reduction > LIMITER_GAIN_REDUCTION_WARN_DB
    };

    let mut reduction_targets = Vec::new();
    if compressor_p95_excess {
        reduction_targets.push("compressor".to_string());
    }
    if limiter_pressure {
        reduction_targets.push("limiter".to_string());
    }
    if deesser_excess {
        reduction_targets.push("deesser".to_string());
    }

    let noise_reference = if full_chain { render_noise } else { noise };
    let speech_reference = if full_chain {
        render_verification
    } else {
        verification
    };
    let noise_change_db = rms_db(&rendered_noise) - rms_db(noise_reference);
    let speech_input_db = if full_chain {
        rms_db(speech_reference)
    } else {
        processed
            .input_rms_db
            .unwrap_or_else(|| rms_db(verification))
    };
    let speech_gain_db =
        processed.output_rms_db.unwrap_or_else(|| rms_db(&rendered)) - speech_input_db;
    let relative_noise_change_db = noise_change_db - speech_gain_db;
    let snr_change_db = after_spectrum.snr_db - before_spectrum.snr_db;

    let mut reasons = Vec::new();
    let mut reason_codes = Vec::new();
    let mut delivery_reasons = Vec::new();
    let mut safety_reasons = Vec::new();
    let mut safety_codes = Vec::new();

    if full_chain_voice_dropout {
        safety_codes.push("voice_gate_silencing".to_string());
        safety_reasons.push(format!(
            "full-chain gate/suppressor reduced active speech by {:.1} dB",
            -full_chain_active_gain_db
        ));
    }
    if (verification_level - original_level).abs() > 8.0 {
        delivery_reasons.push(format!(
            "delivery level delta was {:.1} dB",
            (verification_level - original_level).abs()
        ));
    }
    if shape_delta > 5.0 {
        delivery_reasons.push(format!("delivery shape delta was {shape_delta:.1} dB"));
    }
    if delivery_reasons.is_empty() {
        if after_error > before_error + 1.0 {
            safety_codes.push("target_error".to_string());
            safety_reasons.push(format!(
                "target error worsened from {before_error:.1} to {after_error:.1} dB"
            ));
        }
        if relative_noise_change_db > 4.0 {
            safety_codes.push("noise_safety_limit".to_string());
            safety_reasons.push(format!(
                "relative noise floor increased by {relative_noise_change_db:.1} dB"
            ));
        }
        if snr_change_db < -4.0 {
            safety_codes.push("snr_safety_limit".to_string());
            safety_reasons.push(format!("SNR fell by {:.1} dB", -snr_change_db));
        }
        if measured_peak > peak_cap + 0.25 {
            safety_codes.push("compressor_peak_cap".to_string());
            safety_reasons.push(format!(
                "compressor peak reduction reached {measured_peak:.1} dB (cap {peak_cap:.1} dB)"
            ));
        }
        if output_true_peak > ceiling + 0.15 {
            safety_codes.push("true_peak_ceiling".to_string());
            safety_reasons.push(format!(
                "output true peak reached {output_true_peak:.1} dBTP (ceiling {ceiling:.1} dBTP)"
            ));
        }
    }

    let decision = if !delivery_reasons.is_empty() {
        reason_codes.push("verification_delivery_mismatch".to_string());
        reasons.push(format!(
            "verification delivery differs too much from the setup passage ({}). Repeat the same passage at the same microphone distance and natural speaking level.",
            delivery_reasons.join(", ")
        ));
        "retry"
    } else if !safety_reasons.is_empty() {
        reason_codes.extend(safety_codes);
        reasons.extend(safety_reasons);
        "rollback"
    } else if relative_noise_change_db > 3.0 && reduction_targets.is_empty() {
        reason_codes.push("noise_deterioration".to_string());
        reasons.push(format!(
            "candidate increased relative noise floor by {relative_noise_change_db:.1} dB"
        ));
        "rollback"
    } else if !reduction_targets.is_empty() {
        for target in &reduction_targets {
            reason_codes.push(format!("{target}_excess"));
            match target.as_str() {
                "compressor" => {
                    reasons.push(format!(
                        "compressor p95 reduction exceeded target by {:.1} dB",
                        measured_p95 - target_p95
                    ));
                }
                "limiter" => {
                    let mut limiter_reasons = Vec::new();
                    if main_limiter_gain_reduction > main_limiter_limit {
                        limiter_reasons.push(format!(
                            "limiter pressure reached {main_limiter_gain_reduction:.1} dB"
                        ));
                    }
                    if true_peak_limiter_gain_reduction > LIMITER_GAIN_REDUCTION_WARN_DB {
                        limiter_reasons.push(format!(
                            "true-peak limiter pressure reached {true_peak_limiter_gain_reduction:.1} dB"
                        ));
                    }
                    reasons.push(limiter_reasons.join(" and "));
                }
                "deesser" => {
                    reasons.push(format!(
                        "de-esser p95 reduction reached {deesser_p95:.1} dB"
                    ));
                }
                _ => {}
            }
        }
        "reduce"
    } else {
        reason_codes.push("accepted".to_string());
        let scope = if full_chain {
            "full-chain"
        } else {
            "downstream"
        };
        reasons.push(format!("repeatability and {scope} DSP constraints passed"));
        "accept"
    };

    // Keep compressor_p95_target_status referenced cleanly for parity with setup diagnostics.
    let _ = compressor_p95_target_status(
        Some(processed.simulation_backend.as_str()),
        Some(measured_p95),
        target_p95,
    );

    // Advice only: the decision above is already made and stays.
    let mut suppressor_dulling_present = false;
    let mut suppressor_dulling_db = None;
    let mut suppressor_dulling_abstained = None;
    let mut suppressor_dulling_advice = None;
    if let Some(ref front_voice) = frontend_voice {
        let ver_f64: Vec<f64> = verification.iter().map(|&s| f64::from(s)).collect();
        let front_f64: Vec<f64> = front_voice.iter().map(|&s| f64::from(s)).collect();
        let noise_f64: Vec<f64> = noise.iter().map(|&s| f64::from(s)).collect();
        let (sib_change, _) = sibilant_change_db(&ver_f64, &front_f64, &noise_f64, sample_rate);
        let dulling_db = sib_change.map(|v| -v);
        let mut advice = None;
        if let Some(d_db) = dulling_db {
            if d_db > SUPPRESSOR_DULLING_THRESHOLD_DB {
                reason_codes.push("suppressor_dulling".to_string());
                let mut msg = format!(
                    "noise suppression is dulling consonants by about {d_db:.0} dB; lower its strength"
                );
                if cfg.suppressor_model == "rnnoise" {
                    msg.push_str(" or use DeepFilterNet LL");
                }
                advice = Some(msg);
            }
        }
        suppressor_dulling_present = true;
        suppressor_dulling_db = dulling_db;
        suppressor_dulling_abstained = Some(dulling_db.is_none());
        suppressor_dulling_advice = advice;
    }

    let mut snr_bands = BTreeMap::new();
    if let Some(ref spectral_snr) = after_spectrum.spectral_snr_db {
        for (name, low, high) in SNR_BAND_RANGES {
            let vals: Vec<f64> = after_spectrum
                .freqs
                .iter()
                .zip(spectral_snr.iter())
                .filter_map(|(&f, &v)| (f >= low && f < high).then_some(v))
                .collect();
            if !vals.is_empty() {
                snr_bands.insert(name.to_string(), np_median(&vals));
            }
        }
    }

    let peak_abs = rendered
        .iter()
        .fold(0.0_f32, |acc, &sample| acc.max(sample.abs()));

    let mut outcome = verification_outcome(decision, reasons, reason_codes, reduction_targets);
    outcome.evidence_scope = Some(if full_chain {
        "repeatability_and_full_chain_dsp_constraints".to_string()
    } else {
        "repeatability_and_downstream_dsp_constraints".to_string()
    });
    outcome.full_chain = Some(full_chain);
    outcome.full_chain_active_gain_db = Some(full_chain_active_gain_db);
    outcome.full_chain_voice_dropout = Some(full_chain_voice_dropout);
    outcome.spectral_target_error_before_db = Some(before_error);
    outcome.spectral_target_error_after_db = Some(after_error);
    outcome.frequency_dependent_snr_db = Some(snr_bands);
    outcome.loudness_variation_before_db = Some(before_features.active_loudness_spread_db);
    outcome.loudness_variation_after_db = Some(after_features.active_loudness_spread_db);
    outcome.noise_floor_change_db = Some(noise_change_db);
    outcome.relative_noise_floor_change_db = Some(relative_noise_change_db);
    outcome.snr_change_db = Some(snr_change_db);
    outcome.compressor_gain_reduction_median_db =
        Some(processed.compressor_gain_reduction_median_db);
    outcome.compressor_gain_reduction_p95_db = Some(measured_p95);
    outcome.compressor_gain_reduction_peak_db = Some(measured_peak);
    outcome.deesser_gain_reduction_median_db = Some(processed.deesser_gain_reduction_median_db);
    outcome.deesser_gain_reduction_p95_db = Some(deesser_p95);
    outcome.output_true_peak_db = Some(output_true_peak);
    outcome.limiter_activity_events = Some(limiter_events);
    outcome.limiter_gain_reduction_db = Some(main_limiter_gain_reduction);
    outcome.true_peak_limiter_gain_reduction_db = Some(true_peak_limiter_gain_reduction);
    outcome.limiter_pressure_db = Some(limiter_gain_reduction);
    outcome.clipped = Some(peak_abs >= 1.0);
    outcome.simulation_backend = Some(processed.simulation_backend);
    outcome.suppressor_dulling_present = suppressor_dulling_present;
    outcome.suppressor_dulling_db = suppressor_dulling_db;
    outcome.suppressor_dulling_abstained = suppressor_dulling_abstained;
    outcome.suppressor_dulling_advice = suppressor_dulling_advice;
    Ok(outcome)
}

/// The verdict's reduction targets that a reduction can act on, in the verdict's order.
pub fn reducible_targets(targets: &[String]) -> Vec<String> {
    targets
        .iter()
        .filter(|target| REDUCIBLE_TARGETS.contains(&target.as_str()))
        .cloned()
        .collect()
}

/// The verdict's finite pressure reading for each reducible target.
pub fn reduction_metrics_from_outcome(outcome: &VerificationOutcome) -> BTreeMap<String, f64> {
    let mut values = BTreeMap::new();
    for (target, value_opt) in [
        ("compressor", outcome.compressor_gain_reduction_p95_db),
        ("limiter", outcome.limiter_pressure_db),
        ("deesser", outcome.deesser_gain_reduction_p95_db),
    ] {
        if let Some(value) = value_opt {
            if value.is_finite() {
                values.insert(target.to_string(), value);
            }
        }
    }
    values
}

/// Why verification stops reducing: no target, three adjustments made, or the
/// last one did not help.
pub fn verification_stop(
    adjustments: usize,
    targets: &[String],
    previous_metrics: Option<&BTreeMap<String, f64>>,
    metrics: &BTreeMap<String, f64>,
) -> Option<&'static str> {
    if targets.is_empty() {
        return Some("no_target");
    }
    if adjustments >= MAX_VERIFICATION_ADJUSTMENTS {
        return Some("three_adjustments");
    }
    if let Some(prev) = previous_metrics {
        let comparable: Vec<(f64, f64)> = targets
            .iter()
            .filter_map(|target| {
                let before = prev.get(target)?;
                let now = metrics.get(target)?;
                Some((*before, *now))
            })
            .collect();
        if !comparable.is_empty() && !comparable.iter().any(|&(before, now)| now < before - 0.05) {
            return Some("no_help");
        }
    }
    None
}

/// One automatic reduction of the targets a verification implicated; inputs are not modified.
pub fn reduce_for_verification(
    compressor: &BTreeMap<String, f64>,
    auto_makeup_enabled: Option<bool>,
    deesser: &BTreeMap<String, f64>,
    targets: &[String],
    verification_metrics: Option<&BTreeMap<String, f64>>,
) -> VerificationReduction {
    let target_set: BTreeSet<&str> = targets.iter().map(String::as_str).collect();
    let mut comp_out = compressor.clone();
    let mut deess_out = deesser.clone();
    let mut notes = Vec::new();
    let mut adjusted_target_lufs = None;

    if target_set.contains("compressor") {
        let ratio = comp_out.get("ratio").copied().unwrap_or(2.5);
        let measured_p95 = verification_metrics.and_then(|m| {
            m.get("compressor_gain_reduction_p95_db")
                .or_else(|| m.get("compressor"))
                .copied()
        });
        let target_p95 = comp_out.get("target_p95_reduction_db").copied();
        let delta_t = match (measured_p95, target_p95) {
            (Some(mp), Some(tp)) if mp.is_finite() && tp.is_finite() && ratio > 1.01 && mp > tp => {
                clamp((mp - tp) / (1.0 - 1.0 / ratio), 0.5, 12.0)
            }
            _ => 2.0,
        };
        let threshold = comp_out.get("threshold_db").copied().unwrap_or(-24.0);
        comp_out.insert("threshold_db".to_string(), (threshold + delta_t).min(0.0));
        comp_out.insert("ratio".to_string(), (ratio * 0.9).max(1.0));
        notes.push("reduced compressor intensity".to_string());
    }

    if target_set.contains("limiter") {
        let excess_limiter = verification_metrics
            .and_then(|m| m.get("excess_limiter_gr_db").copied())
            .filter(|v| v.is_finite() && *v > 0.0);
        let step_db = match excess_limiter {
            Some(ex) => clamp(ex, 0.5, 6.0),
            None => LIMITER_PRESSURE_STEP_DB,
        };
        if auto_makeup_enabled.unwrap_or(false) {
            let target_lufs = comp_out.get("target_lufs").copied().unwrap_or(-18.0);
            let adjusted = clamp(target_lufs - step_db, TARGET_LUFS_MIN, TARGET_LUFS_MAX);
            comp_out.insert("target_lufs".to_string(), adjusted);
            if adjusted != target_lufs {
                adjusted_target_lufs = Some(adjusted);
                notes.push(format!(
                    "lowered auto target loudness to {adjusted:.0} LUFS"
                ));
            }
        } else {
            let makeup_gain = comp_out.get("makeup_gain_db").copied().unwrap_or(0.0);
            let adjusted = (makeup_gain - step_db).max(0.0);
            comp_out.insert("makeup_gain_db".to_string(), adjusted);
            if adjusted != makeup_gain {
                notes.push(format!("lowered manual makeup to {adjusted:.1} dB"));
            }
        }
    }

    if target_set.contains("deesser") {
        let amount = deess_out.get("auto_amount").copied().unwrap_or(0.0);
        deess_out.insert("auto_amount".to_string(), (amount * 0.85).max(0.0));
        notes.push("reduced de-esser intensity".to_string());
    }

    VerificationReduction {
        compressor: comp_out,
        compressor_auto_makeup_enabled: auto_makeup_enabled,
        deesser: deess_out,
        notes,
        adjusted_target_lufs,
    }
}

/// Pure-Rust reduction loop driving a caller-supplied verification callback.
///
/// Repeatedly checks [`verification_stop`], calls [`reduce_for_verification`],
/// and re-runs `verify_fn` until the verdict leaves `"reduce"` or stops.
pub fn run_verification_reduction_loop<VerifyFn>(
    initial_outcome: VerificationOutcome,
    mut compressor: BTreeMap<String, f64>,
    auto_makeup_enabled: Option<bool>,
    mut deesser: BTreeMap<String, f64>,
    mut verify_fn: VerifyFn,
) -> Result<
    (
        VerificationOutcome,
        Vec<VerificationReduction>,
        Option<&'static str>,
    ),
    VerificationError,
>
where
    VerifyFn: FnMut(
        &BTreeMap<String, f64>,
        &BTreeMap<String, f64>,
    ) -> Result<VerificationOutcome, VerificationError>,
{
    let mut outcome = initial_outcome;
    let mut reductions = Vec::new();
    let mut previous_metrics: Option<BTreeMap<String, f64>> = None;

    while outcome.decision == "reduce" {
        let targets = reducible_targets(&outcome.reduction_targets);
        let metrics = reduction_metrics_from_outcome(&outcome);
        if let Some(reason) = verification_stop(
            reductions.len(),
            &targets,
            previous_metrics.as_ref(),
            &metrics,
        ) {
            return Ok((outcome, reductions, Some(reason)));
        }
        let step = reduce_for_verification(
            &compressor,
            auto_makeup_enabled,
            &deesser,
            &targets,
            Some(&metrics),
        );
        compressor = step.compressor.clone();
        deesser = step.deesser.clone();
        reductions.push(step);
        previous_metrics = Some(metrics);
        outcome = verify_fn(&compressor, &deesser)?;
    }

    Ok((outcome, reductions, None))
}

// ---------------------------------------------------------------------------
// PyO3 helpers & bindings
// ---------------------------------------------------------------------------

fn mapping_get<'py>(obj: &Bound<'py, PyAny>, key: &str) -> PyResult<Option<Bound<'py, PyAny>>> {
    let val = obj.call_method1("get", (key,))?;
    if val.is_none() {
        Ok(None)
    } else {
        Ok(Some(val))
    }
}

fn is_mapping(obj: &Bound<'_, PyAny>) -> PyResult<bool> {
    let mapping = obj.py().import("collections.abc")?.getattr("Mapping")?;
    obj.is_instance(&mapping)
}

fn is_real_number(val: &Bound<'_, PyAny>) -> PyResult<bool> {
    if val.is_instance_of::<PyBool>() {
        return Ok(false);
    }
    if val.is_instance_of::<PyInt>() || val.is_instance_of::<PyFloat>() {
        return Ok(true);
    }
    let real = val.py().import("numbers")?.getattr("Real")?;
    val.is_instance(&real)
}

fn py_to_f64(val: &Bound<'_, PyAny>) -> PyResult<f64> {
    val.py()
        .get_type::<PyFloat>()
        .call1((val,))?
        .extract::<f64>()
}

fn py_dict_to_f64_or(obj: &Bound<'_, PyAny>, key: &str, default: f64) -> PyResult<f64> {
    match mapping_get(obj, key)? {
        Some(val) => py_to_f64(&val),
        None => Ok(default),
    }
}

fn py_dict_to_opt_f64(obj: &Bound<'_, PyAny>, key: &str) -> PyResult<Option<f64>> {
    match mapping_get(obj, key)? {
        Some(val) => Ok(Some(py_to_f64(&val)?)),
        None => Ok(None),
    }
}

fn py_dict_to_u64_or(obj: &Bound<'_, PyAny>, key: &str, default: u64) -> PyResult<u64> {
    match mapping_get(obj, key)? {
        Some(val) => val.py().get_type::<PyInt>().call1((val,))?.extract::<u64>(),
        None => Ok(default),
    }
}

fn py_copy_dict<'py>(py: Python<'py>, mapping: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyDict>> {
    py.get_type::<PyDict>()
        .call1((mapping,))?
        .cast_into::<PyDict>()
        .map_err(Into::into)
}

fn py_deepcopy<'py>(py: Python<'py>, obj: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    py.import("copy")?.call_method1("deepcopy", (obj,))
}

fn py_f32_vec(obj: &Bound<'_, PyAny>) -> PyResult<Vec<f32>> {
    extract_f32_flat(obj)
}

fn py_f64_vec(obj: &Bound<'_, PyAny>) -> PyResult<Vec<f64>> {
    extract_f64_flat(obj)
}

fn py_opt_f64_vec(obj: &Bound<'_, PyAny>, key: &str) -> PyResult<Option<Vec<f64>>> {
    let attr = obj.getattr(key)?;
    if attr.is_none() {
        Ok(None)
    } else {
        Ok(Some(py_f64_vec(&attr)?))
    }
}

fn py_normalise_limiter<'py>(
    py: Python<'py>,
    raw: Option<Bound<'py, PyAny>>,
) -> PyResult<Option<Bound<'py, PyDict>>> {
    let Some(settings) = raw else {
        return Ok(None);
    };
    if settings.is_none() {
        return Ok(None);
    }
    if !is_mapping(&settings)? {
        return Err(PyValueError::new_err("limiter settings must be a mapping"));
    }
    for key in LIMITER_REQUIRED_KEYS {
        if !settings.contains(key)? {
            return Ok(None);
        }
    }
    Ok(Some(py_copy_dict(py, &settings)?))
}

fn py_comparison_chain_settings<'py>(
    py: Python<'py>,
    settings: &Bound<'py, PyAny>,
    override_chain: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyDict>> {
    let chain =
        py_deepcopy(py, &py_copy_dict(py, override_chain)?.into_any())?.cast_into::<PyDict>()?;

    let aliases: [(&str, &[&str]); 4] = [
        ("deesser", &["deesser", "deesser_settings"]),
        ("compressor", &["compressor", "compressor_settings"]),
        ("warmth", &["warmth", "warmth_settings"]),
        ("limiter", &["limiter", "limiter_settings"]),
    ];
    for (component, keys) in aliases {
        if chain.contains(component)? {
            continue;
        }
        for &key in keys {
            if let Some(candidate) = mapping_get(settings, key)? {
                if is_mapping(&candidate)? {
                    let copied = py_deepcopy(py, &py_copy_dict(py, &candidate)?.into_any())?;
                    chain.set_item(component, copied)?;
                    break;
                }
            }
        }
    }

    let first_mapping =
        |keys: &[(&Bound<'py, PyAny>, &str)]| -> PyResult<Option<Bound<'py, PyAny>>> {
            for &(src, key) in keys {
                if let Some(val) = mapping_get(src, key)? {
                    if is_mapping(&val)? {
                        return Ok(Some(val));
                    }
                }
            }
            Ok(None)
        };

    let chain_any = chain.as_any();
    if let Some(gate) = first_mapping(&[
        (chain_any, "gate"),
        (chain_any, "gate_settings"),
        (settings, "gate"),
        (settings, "gate_settings"),
    ])? {
        chain.set_item(
            "gate",
            py_deepcopy(py, &py_copy_dict(py, &gate)?.into_any())?,
        )?;
        if chain.contains("gate_settings")? {
            chain.del_item("gate_settings")?;
        }
    }

    if let Some(suppressor) = first_mapping(&[
        (chain_any, "suppressor"),
        (chain_any, "suppression"),
        (chain_any, "rnnoise"),
        (chain_any, "suppressor_settings"),
        (settings, "rnnoise"),
        (settings, "suppressor_settings"),
    ])? {
        chain.set_item(
            "suppressor",
            py_deepcopy(py, &py_copy_dict(py, &suppressor)?.into_any())?,
        )?;
        for alias in ["suppression", "rnnoise", "suppressor_settings"] {
            if chain.contains(alias)? {
                chain.del_item(alias)?;
            }
        }
    }

    for key in [
        "full_chain",
        "input_pre_filtered",
        "input_cleanup_mode",
        "processing_mode",
    ] {
        if !chain.contains(key)? {
            if let Some(val) = mapping_get(settings, key)? {
                chain.set_item(key, py_deepcopy(py, &val)?)?;
            }
        }
    }
    if chain
        .get_item("full_chain")?
        .is_some_and(|v| v.is_truthy().unwrap_or(false))
        && !chain.contains("input_pre_filtered")?
    {
        chain.set_item("input_pre_filtered", false)?;
    }
    chain.set_item("return_output_audio", true)?;
    Ok(chain)
}

fn py_native_simulate<'py>(
    py: Python<'py>,
    audio: &[f32],
    sample_rate: usize,
    eq_settings: &Bound<'py, PyDict>,
    chain_settings: &Bound<'py, PyDict>,
) -> PyResult<Bound<'py, PyDict>> {
    let flat = flatten_chain_settings(py, Some(chain_settings.as_any()))?;
    let bands = if eq_settings.contains("bands")? {
        let eq_cls = py.import("mic_eq.config")?.getattr("EQSettings")?;
        let payload = PyDict::new(py);
        for key in ["schema_version", "enabled", "bands", "layers"] {
            if let Some(val) = mapping_get(eq_settings.as_any(), key)? {
                payload.set_item(key, val)?;
            }
        }
        let typed = eq_cls.call_method1("from_dict", (payload,))?;
        let enabled: bool = typed.getattr("enabled")?.extract()?;
        let typed_bands = typed.getattr("bands")?;
        let mut band_tuples = Vec::with_capacity(EQ_NUM_BANDS);
        let native_bands = PyList::empty(py);
        let tone_dyn = PyList::empty(py);
        let mut has_tone_dyn = false;
        for item in typed_bands.try_iter()? {
            let b = item?;
            let freq: f64 = b.getattr("frequency_hz")?.extract()?;
            let gain: f64 = b.getattr("gain_db")?.extract()?;
            let q: f64 = b.getattr("q")?.extract()?;
            band_tuples.push((freq, gain, q));
            native_bands.append(b.call_method0("to_native")?)?;
            if b.getattr("dynamic_enabled")?.is_truthy()? {
                has_tone_dyn = true;
            }
            tone_dyn.append(b.call_method0("dynamic_to_native")?)?;
        }
        flat.set_item("eq_enabled", enabled)?;
        flat.set_item("eq_bands", native_bands)?;
        if has_tone_dyn {
            flat.set_item("eq_tone_dynamic_bands", tone_dyn)?;
        }
        let correction = typed.getattr("correction_bands")?;
        if !correction.is_none() && correction.is_truthy()? {
            let corr_native = PyList::empty(py);
            let corr_dyn = PyList::empty(py);
            let mut has_corr_dyn = false;
            for item in correction.try_iter()? {
                let b = item?;
                corr_native.append(b.call_method0("to_native")?)?;
                if b.getattr("dynamic_enabled")?.is_truthy()? {
                    has_corr_dyn = true;
                }
                corr_dyn.append(b.call_method0("dynamic_to_native")?)?;
            }
            flat.set_item("correction_bands", corr_native)?;
            if has_corr_dyn {
                flat.set_item("eq_correction_dynamic_bands", corr_dyn)?;
            }
        }
        band_tuples
    } else {
        let (b, eq_enabled) = band_array_eq_inputs(eq_settings.as_any())?;
        flat.set_item("eq_enabled", eq_enabled)?;
        b
    };

    let audio_arr = to_py_f32_array(py, audio)?;
    let result_any = crate::audio::processor::simulate_auto_eq_chain(
        py,
        &audio_arr,
        sample_rate as f64,
        bands,
        Some(&flat),
    )?;
    let dict = result_any.into_bound(py).cast_into::<PyDict>()?;
    dict.set_item("simulation_backend", "rust")?;
    dict.set_item("safety_authority", "authoritative")?;
    Ok(dict)
}

fn py_sim_output_from_dict(sim: &Bound<'_, PyAny>) -> PyResult<VerificationSimOutput> {
    let backend = mapping_get(sim, "simulation_backend")?
        .and_then(|v| v.extract::<String>().ok())
        .unwrap_or_else(|| "unavailable".to_string());
    let output_audio = match mapping_get(sim, "output_audio")? {
        Some(raw) => Some(py_f32_vec(&raw)?),
        None => None,
    };
    Ok(VerificationSimOutput {
        simulation_backend: backend,
        output_audio,
        input_rms_db: py_dict_to_opt_f64(sim, "input_rms_db")?,
        output_rms_db: py_dict_to_opt_f64(sim, "output_rms_db")?,
        compressor_gain_reduction_median_db: py_dict_to_f64_or(
            sim,
            "compressor_gain_reduction_median_db",
            0.0,
        )?,
        compressor_gain_reduction_p95_db: py_dict_to_f64_or(
            sim,
            "compressor_gain_reduction_p95_db",
            120.0,
        )?,
        compressor_gain_reduction_db: py_dict_to_f64_or(
            sim,
            "compressor_gain_reduction_db",
            120.0,
        )?,
        deesser_gain_reduction_median_db: py_dict_to_f64_or(
            sim,
            "deesser_gain_reduction_median_db",
            0.0,
        )?,
        deesser_gain_reduction_p95_db: py_dict_to_f64_or(
            sim,
            "deesser_gain_reduction_p95_db",
            0.0,
        )?,
        output_true_peak_db: py_dict_to_f64_or(sim, "output_true_peak_db", 120.0)?,
        limiter_effective_ceiling_db: py_dict_to_opt_f64(sim, "limiter_effective_ceiling_db")?,
        true_peak_limited_events: py_dict_to_u64_or(sim, "true_peak_limited_events", 0)?,
        limiter_gain_reduction_db: py_dict_to_f64_or(sim, "limiter_gain_reduction_db", 0.0)?,
        true_peak_limiter_gain_reduction_db: py_dict_to_f64_or(
            sim,
            "true_peak_limiter_gain_reduction_db",
            0.0,
        )?,
        pre_limiter_true_peak_headroom_db: py_dict_to_opt_f64(
            sim,
            "pre_limiter_true_peak_headroom_db",
        )?,
    })
}

fn outcome_to_py_dict<'py>(
    py: Python<'py>,
    outcome: &VerificationOutcome,
) -> PyResult<Bound<'py, PyDict>> {
    let dict = PyDict::new(py);
    dict.set_item("decision", &outcome.decision)?;
    dict.set_item("reasons", &outcome.reasons)?;
    dict.set_item("reason_codes", &outcome.reason_codes)?;
    dict.set_item("reduction_targets", &outcome.reduction_targets)?;
    dict.set_item("perceptual_validation", outcome.perceptual_validation)?;
    if let Some(ref v) = outcome.evidence_scope {
        dict.set_item("evidence_scope", v)?;
    }
    if let Some(v) = outcome.full_chain {
        dict.set_item("full_chain", v)?;
    }
    if let Some(v) = outcome.full_chain_active_gain_db {
        dict.set_item("full_chain_active_gain_db", v)?;
    }
    if let Some(v) = outcome.full_chain_voice_dropout {
        dict.set_item("full_chain_voice_dropout", v)?;
    }
    if let Some(v) = outcome.spectral_target_error_before_db {
        dict.set_item("spectral_target_error_before_db", v)?;
    }
    if let Some(v) = outcome.spectral_target_error_after_db {
        dict.set_item("spectral_target_error_after_db", v)?;
    }
    if let Some(ref bands) = outcome.frequency_dependent_snr_db {
        let snr_dict = PyDict::new(py);
        for (k, v) in bands {
            snr_dict.set_item(k, *v)?;
        }
        dict.set_item("frequency_dependent_snr_db", snr_dict)?;
    }
    if let Some(v) = outcome.loudness_variation_before_db {
        dict.set_item("loudness_variation_before_db", v)?;
    }
    if let Some(v) = outcome.loudness_variation_after_db {
        dict.set_item("loudness_variation_after_db", v)?;
    }
    if let Some(v) = outcome.noise_floor_change_db {
        dict.set_item("noise_floor_change_db", v)?;
    }
    if let Some(v) = outcome.relative_noise_floor_change_db {
        dict.set_item("relative_noise_floor_change_db", v)?;
    }
    if let Some(v) = outcome.snr_change_db {
        dict.set_item("snr_change_db", v)?;
    }
    if let Some(v) = outcome.compressor_gain_reduction_median_db {
        dict.set_item("compressor_gain_reduction_median_db", v)?;
    }
    if let Some(v) = outcome.compressor_gain_reduction_p95_db {
        dict.set_item("compressor_gain_reduction_p95_db", v)?;
    }
    if let Some(v) = outcome.compressor_gain_reduction_peak_db {
        dict.set_item("compressor_gain_reduction_peak_db", v)?;
    }
    if let Some(v) = outcome.deesser_gain_reduction_median_db {
        dict.set_item("deesser_gain_reduction_median_db", v)?;
    }
    if let Some(v) = outcome.deesser_gain_reduction_p95_db {
        dict.set_item("deesser_gain_reduction_p95_db", v)?;
    }
    if let Some(v) = outcome.output_true_peak_db {
        dict.set_item("output_true_peak_db", v)?;
    }
    if let Some(v) = outcome.limiter_activity_events {
        dict.set_item("limiter_activity_events", v)?;
    }
    if let Some(v) = outcome.limiter_gain_reduction_db {
        dict.set_item("limiter_gain_reduction_db", v)?;
    }
    if let Some(v) = outcome.true_peak_limiter_gain_reduction_db {
        dict.set_item("true_peak_limiter_gain_reduction_db", v)?;
    }
    if let Some(v) = outcome.limiter_pressure_db {
        dict.set_item("limiter_pressure_db", v)?;
    }
    if let Some(v) = outcome.clipped {
        dict.set_item("clipped", v)?;
    }
    if let Some(ref v) = outcome.simulation_backend {
        dict.set_item("simulation_backend", v)?;
    }
    if outcome.suppressor_dulling_present {
        dict.set_item("suppressor_dulling_db", outcome.suppressor_dulling_db)?;
        dict.set_item(
            "suppressor_dulling_abstained",
            outcome.suppressor_dulling_abstained.unwrap_or(true),
        )?;
        dict.set_item(
            "suppressor_dulling_advice",
            outcome.suppressor_dulling_advice.as_deref(),
        )?;
    }
    Ok(dict)
}

fn verification_error_to_py(py: Python<'_>, err: VerificationError) -> PyErr {
    match err {
        VerificationError::Cancelled => {
            if let Ok(cls) = py
                .import("mic_eq.analysis.cancellation")
                .and_then(|m| m.getattr("AnalysisCancelled"))
            {
                return match cls.call1(("analysis cancelled",)) {
                    Ok(val) => PyErr::from_value(val),
                    Err(_) => PyRuntimeError::new_err("analysis cancelled"),
                };
            }
            PyRuntimeError::new_err("analysis cancelled")
        }
        VerificationError::Message(msg) => PyRuntimeError::new_err(msg),
    }
}

fn voice_spectrum_from_py(obj: &Bound<'_, PyAny>) -> PyResult<VoiceSpectrumResult> {
    let freqs = py_f64_vec(&obj.getattr("freqs")?)?;
    let median_spectrum_db = py_f64_vec(&obj.getattr("median_spectrum_db")?)?;
    let snr_db = py_to_f64(&obj.getattr("snr_db")?)?;
    let spectral_snr_db = py_opt_f64_vec(obj, "spectral_snr_db")?;
    Ok(VoiceSpectrumResult {
        freqs,
        median_spectrum_db,
        window_spectra_db: Vec::new(),
        window_spectra_rows: 0,
        window_spectra_cols: 0,
        voiced_window_ratio: 0.0,
        snr_db,
        spectral_repeatability: Vec::new(),
        spectral_tilt_db_per_octave: 0.0,
        residual_confidence: 0.0,
        used_single_spectrum_fallback: false,
        measurement_coverage: 0.0,
        outlier_rejection_ratio: 0.0,
        vad_probability_used: false,
        vad_active_window_ratio: 0.0,
        spectral_snr_db,
        noise_spectrum_db: None,
        noise_reference_source: String::new(),
        measurement_uncertainty_db: Vec::new(),
        phonetic_coverage: 0.0,
        effective_measurement_blocks: 0.0,
    })
}

fn speech_features_from_py(obj: &Bound<'_, PyAny>) -> PyResult<SpeechFeatures> {
    let spread = py_dict_to_f64_or(obj, "active_loudness_spread_db", 0.0)?;
    let frame_db = match mapping_get(obj, "frame_db")? {
        Some(val) => py_f64_vec(&val)?,
        None => Vec::new(),
    };
    let active_frame_mask = match mapping_get(obj, "active_frame_mask")? {
        Some(val) => extract_bool_flat(&val)?,
        None => Vec::new(),
    };
    Ok(SpeechFeatures {
        frame_db,
        active_frame_mask,
        active_loudness_spread_db: spread,
    })
}

#[pyfunction]
#[pyo3(
    name = "voice_setup_shape_error_db",
    signature = (measured_freqs, measured_db, target_preset, *, reference_db=None)
)]
pub(crate) fn py_voice_setup_shape_error_db(
    measured_freqs: &Bound<'_, PyAny>,
    measured_db: &Bound<'_, PyAny>,
    target_preset: &str,
    reference_db: Option<&Bound<'_, PyAny>>,
) -> PyResult<f64> {
    catch_panic(|| {
        let (_fs, freqs) = flattened_f64(measured_freqs)?;
        let (ms, measured) = flattened_f64(measured_db)?;
        let ref_vals = match reference_db {
            Some(r) if !r.is_none() => {
                let (rs, vals) = flattened_f64(r)?;
                if rs != ms {
                    return Ok(f64::INFINITY);
                }
                Some(vals)
            }
            _ => None,
        };
        shape_error_db(&freqs, &measured, target_preset, ref_vals.as_deref())
            .map_err(PyValueError::new_err)
    })
}

#[pyfunction]
#[pyo3(name = "voice_setup_band_levels_db")]
pub(crate) fn py_voice_setup_band_levels_db<'py>(
    py: Python<'py>,
    audio: &Bound<'py, PyAny>,
    sample_rate: usize,
    low_hz: f64,
    high_hz: f64,
) -> PyResult<Bound<'py, PyAny>> {
    catch_panic(|| {
        if sample_rate == 0 {
            return Err(PyValueError::new_err("sample_rate must be positive"));
        }
        let samples = py_f64_vec(audio)?;
        if samples.len() < DULLING_FRAME {
            return Err(PyValueError::new_err(format!(
                "window shape {DULLING_FRAME} cannot be larger than input array size {}",
                samples.len()
            )));
        }
        let levels = py.detach(|| band_levels_db(&samples, sample_rate, low_hz, high_hz));
        to_py_f64_array(py, &levels)
    })
}

#[pyfunction]
#[pyo3(name = "voice_setup_sibilant_change_db")]
pub(crate) fn py_voice_setup_sibilant_change_db(
    py: Python<'_>,
    voice_in: &Bound<'_, PyAny>,
    voice_out: &Bound<'_, PyAny>,
    noise_in: &Bound<'_, PyAny>,
    sample_rate: usize,
) -> PyResult<(Option<f64>, usize)> {
    catch_panic(|| {
        let vi = py_f64_vec(voice_in)?;
        let vo = py_f64_vec(voice_out)?;
        let ni = py_f64_vec(noise_in)?;
        Ok(py.detach(|| sibilant_change_db(&vi, &vo, &ni, sample_rate)))
    })
}

#[pyfunction]
#[pyo3(
    name = "voice_setup_validate_verification",
    signature = (
        noise_audio,
        original_speech_audio,
        verification_speech_audio,
        sample_rate,
        setup_result,
        target_preset,
        *,
        raw_noise_audio=None,
        raw_verification_speech_audio=None,
        verification_chain_settings=None,
        cancel_check=None,
        simulate_fn=None,
        analyze_spectrum_fn=None,
        shape_error_fn=None,
        speech_features_fn=None,
        tonal_check_bypasses_suppressor=None
    )
)]
#[allow(clippy::too_many_arguments, clippy::vec_init_then_push)]
pub(crate) fn py_voice_setup_validate_verification<'py>(
    py: Python<'py>,
    noise_audio: &Bound<'py, PyAny>,
    original_speech_audio: &Bound<'py, PyAny>,
    verification_speech_audio: &Bound<'py, PyAny>,
    sample_rate: usize,
    setup_result: &Bound<'py, PyAny>,
    target_preset: &str,
    raw_noise_audio: Option<&Bound<'py, PyAny>>,
    raw_verification_speech_audio: Option<&Bound<'py, PyAny>>,
    verification_chain_settings: Option<&Bound<'py, PyAny>>,
    cancel_check: Option<&Bound<'py, PyAny>>,
    simulate_fn: Option<&Bound<'py, PyAny>>,
    analyze_spectrum_fn: Option<&Bound<'py, PyAny>>,
    shape_error_fn: Option<&Bound<'py, PyAny>>,
    speech_features_fn: Option<&Bound<'py, PyAny>>,
    tonal_check_bypasses_suppressor: Option<bool>,
) -> PyResult<Bound<'py, PyDict>> {
    catch_panic(|| {
        let check_cancel_py = || -> Result<bool, PyErr> {
            match cancel_check {
                Some(cb) if !cb.is_none() => cb.call0()?.is_truthy(),
                _ => Ok(false),
            }
        };
        if check_cancel_py()? {
            return Err(verification_error_to_py(py, VerificationError::Cancelled));
        }

        let noise = py_f32_vec(noise_audio)?;
        let original = py_f32_vec(original_speech_audio)?;
        let verification = py_f32_vec(verification_speech_audio)?;

        if verification.len() < (sample_rate as f64 * SPEECH_MIN_DURATION_S) as usize {
            let mut reasons = Vec::new();
            reasons.push(
                "verification passage was too short; repeat for at least 3 seconds".to_string(),
            );
            return outcome_to_py_dict(
                py,
                &verification_outcome(
                    "retry",
                    reasons,
                    vec!["verification_capture_too_short".to_string()],
                    Vec::new(),
                ),
            );
        }
        if raw_capture_is_clipped(&verification, sample_rate) {
            let mut reasons = Vec::new();
            reasons.push(
                "verification passage was non-finite or clipped; lower input gain and repeat"
                    .to_string(),
            );
            return outcome_to_py_dict(
                py,
                &verification_outcome(
                    "retry",
                    reasons,
                    vec!["verification_capture_invalid".to_string()],
                    Vec::new(),
                ),
            );
        }

        let effective_limiter =
            py_normalise_limiter(py, mapping_get(setup_result, "limiter_settings")?)?;
        let Some(effective_limiter) = effective_limiter else {
            let mut reasons = Vec::new();
            reasons.push("candidate limiter settings are missing".to_string());
            return outcome_to_py_dict(
                py,
                &verification_outcome(
                    "rollback",
                    reasons,
                    vec!["candidate_settings_incomplete".to_string()],
                    Vec::new(),
                ),
            );
        };

        let raw_eq = mapping_get(setup_result, "eq_settings")?;
        let Some(raw_eq) = raw_eq else {
            let mut reasons = Vec::new();
            reasons.push("candidate EQ settings are missing".to_string());
            return outcome_to_py_dict(
                py,
                &verification_outcome(
                    "rollback",
                    reasons,
                    vec!["candidate_settings_incomplete".to_string()],
                    Vec::new(),
                ),
            );
        };
        if !is_mapping(&raw_eq)? {
            let mut reasons = Vec::new();
            reasons.push("candidate EQ settings are missing".to_string());
            return outcome_to_py_dict(
                py,
                &verification_outcome(
                    "rollback",
                    reasons,
                    vec!["candidate_settings_incomplete".to_string()],
                    Vec::new(),
                ),
            );
        }
        let eq_settings = py_copy_dict(py, &raw_eq)?;
        if eq_settings.contains("bands")? {
            let eq_cls = py.import("mic_eq.config")?.getattr("EQSettings")?;
            let payload = PyDict::new(py);
            for key in ["schema_version", "enabled", "bands", "layers"] {
                if let Some(val) = mapping_get(eq_settings.as_any(), key)? {
                    payload.set_item(key, val)?;
                }
            }
            if let Err(err) = eq_cls.call_method1("from_dict", (payload,)) {
                if err.is_instance_of::<PyTypeError>(py) || err.is_instance_of::<PyValueError>(py) {
                    let mut reasons = Vec::new();
                    reasons.push("candidate EQ bands are incomplete".to_string());
                    return outcome_to_py_dict(
                        py,
                        &verification_outcome(
                            "rollback",
                            reasons,
                            vec!["candidate_settings_incomplete".to_string()],
                            Vec::new(),
                        ),
                    );
                }
                return Err(err);
            }
        } else {
            let mut incomplete = false;
            for key in ["band_freqs", "band_gains", "band_qs"] {
                match eq_settings.get_item(key)? {
                    Some(val) => {
                        if !(val.is_instance_of::<PyList>() || val.is_instance_of::<PyTuple>())
                            || val.len()? != EQ_NUM_BANDS
                        {
                            incomplete = true;
                            break;
                        }
                    }
                    None => {
                        incomplete = true;
                        break;
                    }
                }
            }
            if incomplete {
                let mut reasons = Vec::new();
                reasons.push("candidate EQ bands are incomplete".to_string());
                return outcome_to_py_dict(
                    py,
                    &verification_outcome(
                        "rollback",
                        reasons,
                        vec!["candidate_settings_incomplete".to_string()],
                        Vec::new(),
                    ),
                );
            }
        }

        let requested_chain = match verification_chain_settings {
            Some(c) if !c.is_none() => Some(c.clone()),
            _ => match mapping_get(setup_result, "verification_chain_settings")? {
                Some(c) if is_mapping(&c)? => Some(c),
                _ => None,
            },
        };
        let full_chain_rc = match requested_chain {
            Some(ref rc) if is_mapping(rc)? => match mapping_get(rc, "full_chain")? {
                Some(flag) if flag.is_truthy()? => Some(rc),
                _ => None,
            },
            _ => None,
        };
        let full_chain = full_chain_rc.is_some();

        let (chain, render_noise, render_verification): (Bound<'py, PyDict>, Vec<f32>, Vec<f32>) =
            if let Some(rc) = full_chain_rc {
                let chain = py_comparison_chain_settings(py, setup_result, rc)?;
                if rc.contains("vad_available")? {
                    if let Some(v) = mapping_get(rc, "vad_available")? {
                        chain.set_item("vad_available", v.is_truthy()?)?;
                    }
                } else if let Some(diag) = mapping_get(setup_result, "diagnostics")? {
                    if is_mapping(&diag)? && diag.contains("vad_available")? {
                        if let Some(v) = mapping_get(&diag, "vad_available")? {
                            chain.set_item("vad_available", v.is_truthy()?)?;
                        }
                    }
                }
                let raw_pair = (
                    raw_noise_audio.filter(|a| !a.is_none()),
                    raw_verification_speech_audio.filter(|a| !a.is_none()),
                );
                let (rn, rv) = if let (Some(rn_obj), Some(rv_obj)) = raw_pair {
                    let rn_vec = py_f32_vec(rn_obj)?;
                    let rv_vec = py_f32_vec(rv_obj)?;
                    if rn_vec.is_empty()
                        || rv_vec.is_empty()
                        || rn_vec.len() != noise.len()
                        || rv_vec.len() != verification.len()
                    {
                        return outcome_to_py_dict(
                            py,
                            &verification_outcome(
                                "retry",
                                vec!["raw and filtered verification captures must have matching non-empty lengths".to_string()],
                                vec!["verification_capture_invalid".to_string()],
                                Vec::new(),
                            ),
                        );
                    }
                    chain.set_item("input_pre_filtered", false)?;
                    (rn_vec, rv_vec)
                } else {
                    chain.set_item("input_pre_filtered", true)?;
                    (noise.clone(), verification.clone())
                };
                chain.set_item("return_output_audio", true)?;
                (chain, rn, rv)
            } else {
                let chain = PyDict::new(py);
                let deesser_dict = match mapping_get(setup_result, "deesser_settings")? {
                    Some(d) if d.is_truthy()? => py_copy_dict(py, &d)?,
                    _ => PyDict::new(py),
                };
                let comp_dict = match mapping_get(setup_result, "compressor_settings")? {
                    Some(c) if c.is_truthy()? => py_copy_dict(py, &c)?,
                    _ => PyDict::new(py),
                };
                chain.set_item("deesser", deesser_dict)?;
                chain.set_item("compressor", comp_dict)?;
                chain.set_item("limiter", effective_limiter.clone())?;
                chain.set_item("return_output_audio", true)?;
                if let Some(warmth) = mapping_get(setup_result, "warmth_settings")? {
                    if is_mapping(&warmth)? {
                        chain.set_item("warmth", py_copy_dict(py, &warmth)?)?;
                    }
                }
                (chain, noise.clone(), verification.clone())
            };

        let suppressor_dict = match mapping_get(chain.as_any(), "suppressor")? {
            Some(s) if s.is_truthy()? => py_copy_dict(py, &s)?,
            _ => PyDict::new(py),
        };
        let suppressor_enabled = match suppressor_dict.get_item("enabled")? {
            Some(v) => !v.is_instance_of::<PyBool>() || v.is_truthy()?,
            None => true,
        };
        let suppressor_model = suppressor_dict
            .get_item("model")?
            .and_then(|v| v.extract::<String>().ok())
            .unwrap_or_else(|| NOISE_MODEL_DEFAULT.id().to_string());

        let comp_setup = match mapping_get(setup_result, "compressor_settings")? {
            Some(c) if c.is_truthy()? => c,
            _ => PyDict::new(py).into_any(),
        };
        let deesser_setup = match mapping_get(setup_result, "deesser_settings")? {
            Some(d) if d.is_truthy()? => d,
            _ => PyDict::new(py).into_any(),
        };
        let allowance_db = match mapping_get(setup_result, "diagnostics")? {
            Some(diag) if is_mapping(&diag)? => {
                py_dict_to_f64_or(&diag, "limiter_allowance_db", 0.0)?
            }
            _ => 0.0,
        };

        let cfg = VerificationSetupConfig {
            target_preset: target_preset.to_string(),
            full_chain,
            suppressor_enabled,
            suppressor_model,
            target_p95_reduction_db: py_dict_to_f64_or(
                &comp_setup,
                "target_p95_reduction_db",
                3.5,
            )?,
            peak_reduction_cap_db: py_dict_to_f64_or(&comp_setup, "peak_reduction_cap_db", 8.0)?,
            deesser_max_reduction_db: py_dict_to_f64_or(&deesser_setup, "max_reduction_db", 6.0)?,
            limiter_ceiling_db: py_dict_to_f64_or(effective_limiter.as_any(), "ceiling_db", -1.0)?,
            limiter_allowance_db: allowance_db,
            tonal_check_bypasses_suppressor: tonal_check_bypasses_suppressor
                .unwrap_or(TONAL_CHECK_BYPASSES_SUPPRESSOR),
        };

        let py_err: RefCell<Option<PyErr>> = RefCell::new(None);
        let build_pass_args =
            |pass: VerificationRenderPass| -> PyResult<(Bound<'py, PyDict>, Bound<'py, PyDict>)> {
                match pass {
                    VerificationRenderPass::MainVoice | VerificationRenderPass::MainNoise => {
                        Ok((eq_settings.clone(), chain.clone()))
                    }
                    VerificationRenderPass::FrontendVoice => {
                        let eq_off = eq_settings.copy()?;
                        eq_off.set_item("enabled", false)?;
                        let fc = chain.copy()?;
                        let d_off = PyDict::new(py);
                        d_off.set_item("enabled", false)?;
                        let c_off = match mapping_get(chain.as_any(), "compressor")? {
                            Some(c) if c.is_truthy()? => py_copy_dict(py, &c)?,
                            _ => PyDict::new(py),
                        };
                        c_off.set_item("enabled", false)?;
                        let l_off = PyDict::new(py);
                        l_off.set_item("enabled", false)?;
                        fc.set_item("deesser", d_off)?;
                        fc.set_item("compressor", c_off)?;
                        fc.set_item("limiter", l_off)?;
                        Ok((eq_off, fc))
                    }
                    VerificationRenderPass::TonalBypassVoice
                    | VerificationRenderPass::TonalBypassNoise => {
                        let bc = chain.copy()?;
                        let sup_off = suppressor_dict.copy()?;
                        sup_off.set_item("enabled", false)?;
                        bc.set_item("suppressor", sup_off)?;
                        Ok((eq_settings.clone(), bc))
                    }
                }
            };

        let run_sim = |pass: VerificationRenderPass,
                       audio: &[f32]|
         -> Result<VerificationSimOutput, VerificationError> {
            let (eq_arg, chain_arg) = match build_pass_args(pass) {
                Ok(pair) => pair,
                Err(e) => {
                    *py_err.borrow_mut() = Some(e);
                    return Err(VerificationError::Message(
                        "failed to build simulation args".to_string(),
                    ));
                }
            };

            let sim_dict = match simulate_fn {
                Some(cb) if !cb.is_none() => {
                    let arr = match to_py_f32_array(py, audio) {
                        Ok(a) => a,
                        Err(e) => {
                            *py_err.borrow_mut() = Some(e);
                            return Err(VerificationError::Message(
                                "failed to convert audio".to_string(),
                            ));
                        }
                    };
                    cb.call1((arr, sample_rate, eq_arg, chain_arg))
                }
                _ => py_native_simulate(py, audio, sample_rate, &eq_arg, &chain_arg)
                    .map(Bound::into_any),
            };
            match sim_dict {
                Ok(dict) => py_sim_output_from_dict(&dict).map_err(|e| {
                    *py_err.borrow_mut() = Some(e);
                    VerificationError::Message("invalid simulation output".to_string())
                }),
                Err(e) => {
                    *py_err.borrow_mut() = Some(e);
                    Err(VerificationError::Message("simulation failed".to_string()))
                }
            }
        };

        let run_spec = |audio: &[f32],
                        sr: usize,
                        noise_opt: Option<&[f32]>|
         -> Result<VoiceSpectrumResult, VerificationError> {
            match analyze_spectrum_fn {
                Some(cb) if !cb.is_none() => {
                    let audio_arr = match to_py_f32_array(py, audio) {
                        Ok(a) => a,
                        Err(e) => {
                            *py_err.borrow_mut() = Some(e);
                            return Err(VerificationError::Message(
                                "failed to convert audio".to_string(),
                            ));
                        }
                    };
                    let call_res = if let Some(n) = noise_opt {
                        let kwargs = PyDict::new(py);
                        let noise_arr = match to_py_f32_array(py, n) {
                            Ok(a) => a,
                            Err(e) => {
                                *py_err.borrow_mut() = Some(e);
                                return Err(VerificationError::Message(
                                    "failed to convert noise audio".to_string(),
                                ));
                            }
                        };
                        if let Err(e) = kwargs.set_item("noise_audio", noise_arr) {
                            *py_err.borrow_mut() = Some(e);
                            return Err(VerificationError::Message("kwargs failed".to_string()));
                        }
                        cb.call((audio_arr, sr), Some(&kwargs))
                    } else {
                        cb.call1((audio_arr, sr))
                    };
                    match call_res {
                        Ok(spec_obj) => voice_spectrum_from_py(&spec_obj).map_err(|e| {
                            *py_err.borrow_mut() = Some(e);
                            VerificationError::Message("invalid spectrum object".to_string())
                        }),
                        Err(e) => {
                            *py_err.borrow_mut() = Some(e);
                            Err(VerificationError::Message(
                                "spectrum analysis failed".to_string(),
                            ))
                        }
                    }
                }
                _ => {
                    let audio_f64: Vec<f64> = audio.iter().map(|&s| f64::from(s)).collect();
                    let noise_f64: Option<Vec<f64>> =
                        noise_opt.map(|n| n.iter().map(|&s| f64::from(s)).collect());
                    py.detach(|| {
                        analyze_voice_spectrum(
                            &audio_f64,
                            sr as f64,
                            None,
                            None,
                            noise_f64.as_deref(),
                            None,
                            None,
                        )
                    })
                    .map_err(VerificationError::Message)
                }
            }
        };

        let run_shape = |freqs: &[f64],
                         spec_db: &[f64],
                         preset: &str,
                         ref_opt: Option<&[f64]>|
         -> Result<f64, VerificationError> {
            match shape_error_fn {
                Some(cb) if !cb.is_none() => {
                    let f_arr = match to_py_f64_array(py, freqs) {
                        Ok(a) => a,
                        Err(e) => {
                            *py_err.borrow_mut() = Some(e);
                            return Err(VerificationError::Message(
                                "failed to convert freqs".to_string(),
                            ));
                        }
                    };
                    let m_arr = match to_py_f64_array(py, spec_db) {
                        Ok(a) => a,
                        Err(e) => {
                            *py_err.borrow_mut() = Some(e);
                            return Err(VerificationError::Message(
                                "failed to convert spectrum".to_string(),
                            ));
                        }
                    };
                    let kwargs = PyDict::new(py);
                    if let Some(r) = ref_opt {
                        let r_arr = match to_py_f64_array(py, r) {
                            Ok(a) => a,
                            Err(e) => {
                                *py_err.borrow_mut() = Some(e);
                                return Err(VerificationError::Message(
                                    "failed to convert reference".to_string(),
                                ));
                            }
                        };
                        if let Err(e) = kwargs.set_item("reference_db", r_arr) {
                            *py_err.borrow_mut() = Some(e);
                            return Err(VerificationError::Message("kwargs failed".to_string()));
                        }
                    }
                    let res = cb.call((f_arr, m_arr, preset), Some(&kwargs));
                    match res {
                        Ok(val) => py_to_f64(&val).map_err(|e| {
                            *py_err.borrow_mut() = Some(e);
                            VerificationError::Message("invalid shape error value".to_string())
                        }),
                        Err(e) => {
                            *py_err.borrow_mut() = Some(e);
                            Err(VerificationError::Message("shape error failed".to_string()))
                        }
                    }
                }
                _ => shape_error_db(freqs, spec_db, preset, ref_opt)
                    .map_err(VerificationError::Message),
            }
        };

        let run_feat = |audio: &[f32],
                        sr: usize,
                        n_rms: f64,
                        noise_opt: Option<&[f32]>|
         -> Result<SpeechFeatures, VerificationError> {
            match speech_features_fn {
                Some(cb) if !cb.is_none() => {
                    let a_arr = match to_py_f32_array(py, audio) {
                        Ok(a) => a,
                        Err(e) => {
                            *py_err.borrow_mut() = Some(e);
                            return Err(VerificationError::Message(
                                "failed to convert audio".to_string(),
                            ));
                        }
                    };
                    let kwargs = PyDict::new(py);
                    if let Some(n) = noise_opt {
                        let n_arr = match to_py_f32_array(py, n) {
                            Ok(a) => a,
                            Err(e) => {
                                *py_err.borrow_mut() = Some(e);
                                return Err(VerificationError::Message(
                                    "failed to convert noise audio".to_string(),
                                ));
                            }
                        };
                        if let Err(e) = kwargs.set_item("noise_audio", n_arr) {
                            *py_err.borrow_mut() = Some(e);
                            return Err(VerificationError::Message("kwargs failed".to_string()));
                        }
                    }
                    let res = cb.call((a_arr, sr, n_rms), Some(&kwargs));
                    match res {
                        Ok(obj) => speech_features_from_py(&obj).map_err(|e| {
                            *py_err.borrow_mut() = Some(e);
                            VerificationError::Message("invalid speech features".to_string())
                        }),
                        Err(e) => {
                            *py_err.borrow_mut() = Some(e);
                            Err(VerificationError::Message(
                                "speech features failed".to_string(),
                            ))
                        }
                    }
                }
                _ => py
                    .detach(|| energy_masked_speech_features(audio, sr, n_rms))
                    .map_err(VerificationError::Message),
            }
        };

        let outcome_res = validate_voice_setup_verification(
            &noise,
            &original,
            &verification,
            &render_noise,
            &render_verification,
            sample_rate,
            &cfg,
            run_sim,
            run_spec,
            run_shape,
            run_feat,
            || match check_cancel_py() {
                Ok(flag) => Ok(flag),
                Err(e) => {
                    *py_err.borrow_mut() = Some(e);
                    Err(VerificationError::Message(
                        "cancel_check failed".to_string(),
                    ))
                }
            },
        );
        if let Some(err) = py_err.into_inner() {
            return Err(err);
        }
        let outcome = outcome_res.map_err(|e| verification_error_to_py(py, e))?;
        outcome_to_py_dict(py, &outcome)
    })
}

#[pyfunction]
#[pyo3(name = "voice_setup_reducible_targets", signature = (targets=None))]
pub(crate) fn py_voice_setup_reducible_targets(
    targets: Option<&Bound<'_, PyAny>>,
) -> PyResult<Vec<String>> {
    catch_panic(|| {
        let Some(seq) = targets else {
            return Ok(Vec::new());
        };
        if seq.is_none() {
            return Ok(Vec::new());
        }
        let mut raw = Vec::new();
        for item in seq.try_iter()? {
            let obj = item?;
            if let Ok(s) = obj.extract::<String>() {
                raw.push(s);
            }
        }
        Ok(reducible_targets(&raw))
    })
}

#[pyfunction]
#[pyo3(name = "voice_setup_reduction_metrics")]
pub(crate) fn py_voice_setup_reduction_metrics<'py>(
    py: Python<'py>,
    outcome: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyDict>> {
    catch_panic(|| {
        let out = PyDict::new(py);
        for (target, key) in REDUCTION_METRIC_KEYS {
            if let Some(val) = mapping_get(outcome, key)? {
                if is_real_number(&val)? {
                    let parsed = py_to_f64(&val)?;
                    if parsed.is_finite() {
                        out.set_item(target, parsed)?;
                    }
                }
            }
        }
        Ok(out)
    })
}

#[pyfunction]
#[pyo3(name = "voice_setup_verification_stop")]
pub(crate) fn py_voice_setup_verification_stop(
    adjustments: usize,
    targets: Vec<String>,
    previous_metrics: Option<&Bound<'_, PyAny>>,
    metrics: &Bound<'_, PyAny>,
) -> PyResult<Option<String>> {
    catch_panic(|| {
        let read_map = |obj: &Bound<'_, PyAny>| -> PyResult<BTreeMap<String, f64>> {
            let mut map = BTreeMap::new();
            let dict = py_copy_dict(obj.py(), obj)?;
            for (k, v) in dict.iter() {
                let key = k.extract::<String>()?;
                if is_real_number(&v)? {
                    map.insert(key, py_to_f64(&v)?);
                }
            }
            Ok(map)
        };
        let prev = match previous_metrics {
            Some(p) if !p.is_none() => Some(read_map(p)?),
            _ => None,
        };
        let cur = read_map(metrics)?;
        Ok(verification_stop(adjustments, &targets, prev.as_ref(), &cur).map(str::to_string))
    })
}

#[pyfunction]
#[pyo3(
    name = "voice_setup_reduce_for_verification",
    signature = (compressor, deesser, targets, *, verification_metrics=None)
)]
#[allow(clippy::type_complexity)]
pub(crate) fn py_voice_setup_reduce_for_verification<'py>(
    py: Python<'py>,
    compressor: &Bound<'py, PyAny>,
    deesser: &Bound<'py, PyAny>,
    targets: &Bound<'py, PyAny>,
    verification_metrics: Option<&Bound<'py, PyAny>>,
) -> PyResult<(
    Bound<'py, PyDict>,
    Bound<'py, PyDict>,
    Vec<String>,
    Option<f64>,
)> {
    catch_panic(|| {
        let comp_out = py_copy_dict(py, compressor)?;
        let deess_out = py_copy_dict(py, deesser)?;

        let mut target_vec = Vec::new();
        for item in targets.try_iter()? {
            if let Ok(s) = item?.extract::<String>() {
                target_vec.push(s);
            }
        }

        let mut comp_num = BTreeMap::new();
        for key in [
            "ratio",
            "target_p95_reduction_db",
            "threshold_db",
            "target_lufs",
            "makeup_gain_db",
        ] {
            if let Some(val) = mapping_get(comp_out.as_any(), key)? {
                comp_num.insert(key.to_string(), py_to_f64(&val)?);
            }
        }
        let auto_makeup_enabled = mapping_get(comp_out.as_any(), "auto_makeup_enabled")?
            .map(|v| v.is_truthy())
            .transpose()?;

        let mut deess_num = BTreeMap::new();
        if let Some(val) = mapping_get(deess_out.as_any(), "auto_amount")? {
            deess_num.insert("auto_amount".to_string(), py_to_f64(&val)?);
        }

        let metrics_map = match verification_metrics {
            Some(m) if !m.is_none() => {
                let mut map = BTreeMap::new();
                for key in [
                    "compressor_gain_reduction_p95_db",
                    "compressor",
                    "excess_limiter_gr_db",
                ] {
                    if let Some(val) = mapping_get(m, key)? {
                        if is_real_number(&val)? {
                            map.insert(key.to_string(), py_to_f64(&val)?);
                        }
                    }
                }
                Some(map)
            }
            _ => None,
        };

        let reduced = reduce_for_verification(
            &comp_num,
            auto_makeup_enabled,
            &deess_num,
            &target_vec,
            metrics_map.as_ref(),
        );
        for (k, v) in &reduced.compressor {
            comp_out.set_item(k, *v)?;
        }
        for (k, v) in &reduced.deesser {
            deess_out.set_item(k, *v)?;
        }
        Ok((
            comp_out,
            deess_out,
            reduced.notes,
            reduced.adjusted_target_lufs,
        ))
    })
}

/// Register Voice Setup verification constants and PyO3 functions.
pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("SPEECH_MIN_DURATION_S", SPEECH_MIN_DURATION_S)?;
    m.add(
        "SUPPRESSOR_DULLING_THRESHOLD_DB",
        SUPPRESSOR_DULLING_THRESHOLD_DB,
    )?;
    m.add(
        "SUPPRESSOR_DULLING_MIN_FRAMES",
        SUPPRESSOR_DULLING_MIN_FRAMES,
    )?;
    m.add(
        "TONAL_CHECK_BYPASSES_SUPPRESSOR",
        TONAL_CHECK_BYPASSES_SUPPRESSOR,
    )?;
    m.add("MAX_VERIFICATION_ADJUSTMENTS", MAX_VERIFICATION_ADJUSTMENTS)?;
    m.add(
        "MAX_VERIFICATION_BAD_CAPTURES",
        MAX_VERIFICATION_BAD_CAPTURES,
    )?;
    m.add("LIMITER_PRESSURE_STEP_DB", LIMITER_PRESSURE_STEP_DB)?;
    m.add("TARGET_LUFS_MIN", TARGET_LUFS_MIN)?;
    m.add("TARGET_LUFS_MAX", TARGET_LUFS_MAX)?;
    m.add(
        "REDUCIBLE_TARGETS",
        PyTuple::new(m.py(), REDUCIBLE_TARGETS)?,
    )?;
    m.add_function(wrap_pyfunction!(py_voice_setup_shape_error_db, m)?)?;
    m.add_function(wrap_pyfunction!(py_voice_setup_band_levels_db, m)?)?;
    m.add_function(wrap_pyfunction!(py_voice_setup_sibilant_change_db, m)?)?;
    m.add_function(wrap_pyfunction!(py_voice_setup_validate_verification, m)?)?;
    m.add_function(wrap_pyfunction!(py_voice_setup_reducible_targets, m)?)?;
    m.add_function(wrap_pyfunction!(py_voice_setup_reduction_metrics, m)?)?;
    m.add_function(wrap_pyfunction!(py_voice_setup_verification_stop, m)?)?;
    m.add_function(wrap_pyfunction!(py_voice_setup_reduce_for_verification, m)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::PI;

    fn sine_f32(freq_hz: f64, amp: f64, sr: usize, len: usize) -> Vec<f32> {
        (0..len)
            .map(|i| (amp * (2.0 * PI * freq_hz * i as f64 / sr as f64).sin()) as f32)
            .collect()
    }

    fn geomspace(start: f64, end: f64, n: usize) -> Vec<f64> {
        (0..n)
            .map(|i| start * (end / start).powf(i as f64 / (n - 1).max(1) as f64))
            .collect()
    }

    fn fake_spectrum(freqs: Vec<f64>, median_db: Vec<f64>, snr_db: f64) -> VoiceSpectrumResult {
        VoiceSpectrumResult {
            freqs,
            median_spectrum_db: median_db,
            window_spectra_db: Vec::new(),
            window_spectra_rows: 0,
            window_spectra_cols: 0,
            voiced_window_ratio: 1.0,
            snr_db,
            spectral_repeatability: Vec::new(),
            spectral_tilt_db_per_octave: 0.0,
            residual_confidence: 1.0,
            used_single_spectrum_fallback: false,
            measurement_coverage: 1.0,
            outlier_rejection_ratio: 0.0,
            vad_probability_used: false,
            vad_active_window_ratio: 1.0,
            spectral_snr_db: Some(vec![snr_db; 128]),
            noise_spectrum_db: None,
            noise_reference_source: "test".to_string(),
            measurement_uncertainty_db: Vec::new(),
            phonetic_coverage: 1.0,
            effective_measurement_blocks: 12.0,
        }
    }

    #[test]
    fn shape_error_scores_voice_safe_tone_delta_against_reference() {
        let freqs = geomspace(80.0, 12_000.0, 128);
        let reference: Vec<f64> = freqs
            .iter()
            .map(|&f| -60.0 - 5.0 * (f / 1000.0).log2())
            .collect();
        let target_delta =
            get_target_curve(&freqs, "broadcast", Some(&reference), "adaptive").unwrap();
        let rendered: Vec<f64> = reference
            .iter()
            .zip(target_delta.iter())
            .map(|(&r, &d)| r + d)
            .collect();

        let baseline = shape_error_db(&freqs, &reference, "broadcast", Some(&reference)).unwrap();
        let after = shape_error_db(&freqs, &rendered, "broadcast", Some(&reference)).unwrap();
        assert!(baseline > 0.0);
        assert!(after.abs() < 1.0e-9, "expected ~0 error, got {after}");

        // Too few voice-band bins or mismatched reference returns infinity.
        assert!(
            shape_error_db(&[100.0, 200.0], &[-10.0, -10.0], "broadcast", None)
                .unwrap()
                .is_infinite()
        );
        assert!(
            shape_error_db(&freqs, &reference, "broadcast", Some(&reference[..10]))
                .unwrap()
                .is_infinite()
        );
    }

    #[test]
    fn raw_capture_clipping_distinguishes_isolated_clicks_from_flat_tops() {
        let mut click = vec![0.1_f32; 1000];
        click[100] = 1.0;
        click[200] = -1.0;
        assert!(!raw_capture_is_clipped(&click, 48_000));

        let mut flat = vec![0.1_f32; 1000];
        for slot in &mut flat[50..56] {
            *slot = 1.0;
        }
        assert!(raw_capture_is_clipped(&flat, 48_000));

        let mut nan_buf = vec![0.0_f32; 100];
        nan_buf[10] = f32::NAN;
        assert!(raw_capture_is_clipped(&nan_buf, 48_000));

        let mut many_events = vec![0.0_f32; 1000];
        for i in 0..=CLIP_MAX_EVENTS {
            many_events[i * 10] = 1.0;
        }
        assert!(raw_capture_is_clipped(&many_events, 48_000));
    }

    #[test]
    fn sibilant_change_detects_high_band_attenuation_and_abstains_on_short_input() {
        let sr = 48_000;
        assert_eq!(
            sibilant_change_db(&[0.0; 100], &[0.0; 100], &[0.0; 100], sr),
            (None, 0)
        );

        let len = 48_000;
        let voice_in: Vec<f64> = (0..len)
            .map(|i| {
                let t = i as f64 / sr as f64;
                let body = 0.2 * (2.0 * PI * 600.0 * t).sin();
                let sib = if (i / 1024) % 4 == 0 {
                    0.2 * (2.0 * PI * 6_500.0 * t).sin()
                } else {
                    0.0
                };
                body + sib
            })
            .collect();
        let voice_out: Vec<f64> = (0..len)
            .map(|i| {
                let t = i as f64 / sr as f64;
                let body = 0.2 * (2.0 * PI * 600.0 * t).sin();
                let sib = if (i / 1024) % 4 == 0 {
                    0.05 * (2.0 * PI * 6_500.0 * t).sin()
                } else {
                    0.0
                };
                body + sib
            })
            .collect();
        let noise = vec![1.0e-5; len];
        let (delta, count) = sibilant_change_db(&voice_in, &voice_out, &noise, sr);
        assert!(count >= SUPPRESSOR_DULLING_MIN_FRAMES);
        let d = delta.expect("expected sibilant change reading");
        assert!(d < -10.0, "expected ~-12 dB change, got {d}");
    }

    #[test]
    fn band_levels_db_tracks_tone_in_band_only() {
        let sr = 48_000;
        let tone: Vec<f64> = sine_f32(6_500.0, 0.5, sr, 4096)
            .into_iter()
            .map(f64::from)
            .collect();
        let in_band = band_levels_db(&tone, sr, 5_000.0, 9_000.0);
        let out_band = band_levels_db(&tone, sr, 250.0, 2_000.0);
        assert!(!in_band.is_empty());
        assert_eq!(in_band.len(), out_band.len());
        assert!(numpy_mean(&in_band) > numpy_mean(&out_band) + 30.0);
    }

    #[test]
    fn validate_verification_enforces_limiter_allowance_and_names_stage() {
        let freqs = geomspace(80.0, 12_000.0, 128);
        let zeros = vec![0.0_f32; 48_000 * 3];

        let run_case = |allowance: f64, lim_db: f64, tp_db: f64| {
            let cfg = VerificationSetupConfig {
                target_preset: "broadcast".to_string(),
                full_chain: false,
                suppressor_enabled: false,
                suppressor_model: "rnnoise".to_string(),
                target_p95_reduction_db: 3.5,
                peak_reduction_cap_db: 8.0,
                deesser_max_reduction_db: 6.0,
                limiter_ceiling_db: -2.5,
                limiter_allowance_db: allowance,
                tonal_check_bypasses_suppressor: TONAL_CHECK_BYPASSES_SUPPRESSOR,
            };
            validate_voice_setup_verification(
                &zeros,
                &zeros,
                &zeros,
                &zeros,
                &zeros,
                48_000,
                &cfg,
                |_pass, audio| {
                    Ok(VerificationSimOutput {
                        simulation_backend: "rust".to_string(),
                        output_audio: Some(vec![0.0_f32; audio.len()]),
                        input_rms_db: Some(-30.0),
                        output_rms_db: Some(-30.0),
                        compressor_gain_reduction_p95_db: 1.0,
                        compressor_gain_reduction_db: 1.0,
                        output_true_peak_db: -3.0,
                        limiter_effective_ceiling_db: Some(-1.5),
                        limiter_gain_reduction_db: lim_db,
                        true_peak_limiter_gain_reduction_db: tp_db,
                        ..Default::default()
                    })
                },
                |_a, _sr, _n| Ok(fake_spectrum(freqs.clone(), vec![-30.0; 128], 20.0)),
                |_f, _m, _p, _r| Ok(0.0),
                |_a, _sr, _nr, _n| {
                    Ok(SpeechFeatures {
                        frame_db: Vec::new(),
                        active_frame_mask: Vec::new(),
                        active_loudness_spread_db: 0.0,
                    })
                },
                || Ok(false),
            )
            .unwrap()
        };

        let ok = run_case(3.0, 2.5, 0.0);
        assert_eq!(ok.decision, "accept");
        assert!(ok.reduction_targets.is_empty());

        let tp_only = run_case(3.0, 2.0, 1.3);
        assert_eq!(tp_only.decision, "reduce");
        assert_eq!(tp_only.reason_codes, vec!["limiter_excess"]);
        assert_eq!(
            tp_only.reasons,
            vec!["true-peak limiter pressure reached 1.3 dB"]
        );

        let both = run_case(0.0, 1.5, 1.3);
        assert_eq!(both.decision, "reduce");
        assert_eq!(
            both.reasons,
            vec!["limiter pressure reached 1.5 dB and true-peak limiter pressure reached 1.3 dB"]
        );
    }

    #[test]
    fn validate_verification_tonal_check_bypasses_suppressor() {
        let freqs = geomspace(80.0, 12_000.0, 128);
        let zeros = vec![0.0_f32; 48_000 * 3];
        let mut passes = Vec::new();
        let cfg = VerificationSetupConfig {
            target_preset: "broadcast".to_string(),
            full_chain: true,
            suppressor_enabled: true,
            suppressor_model: "rnnoise".to_string(),
            target_p95_reduction_db: 3.5,
            peak_reduction_cap_db: 8.0,
            deesser_max_reduction_db: 6.0,
            limiter_ceiling_db: -1.0,
            limiter_allowance_db: 0.0,
            tonal_check_bypasses_suppressor: true,
        };
        let outcome = validate_voice_setup_verification(
            &zeros,
            &zeros,
            &zeros,
            &zeros,
            &zeros,
            48_000,
            &cfg,
            |pass, audio| {
                passes.push(pass);
                Ok(VerificationSimOutput {
                    simulation_backend: "rust".to_string(),
                    output_audio: Some(vec![0.0_f32; audio.len()]),
                    compressor_gain_reduction_p95_db: 1.0,
                    compressor_gain_reduction_db: 1.0,
                    output_true_peak_db: -3.0,
                    limiter_effective_ceiling_db: Some(-1.0),
                    ..Default::default()
                })
            },
            |_a, _sr, _n| Ok(fake_spectrum(freqs.clone(), vec![-30.0; 128], 20.0)),
            |_f, _m, _p, _r| Ok(0.0),
            |_a, _sr, _nr, _n| {
                Ok(SpeechFeatures {
                    frame_db: vec![-20.0; 5],
                    active_frame_mask: vec![true; 5],
                    active_loudness_spread_db: 2.0,
                })
            },
            || Ok(false),
        )
        .unwrap();

        assert_eq!(outcome.decision, "accept");
        assert!(outcome.suppressor_dulling_present);
        assert_eq!(outcome.suppressor_dulling_abstained, Some(true));
        assert_eq!(
            passes,
            vec![
                VerificationRenderPass::MainVoice,
                VerificationRenderPass::MainNoise,
                VerificationRenderPass::FrontendVoice,
                VerificationRenderPass::TonalBypassVoice,
                VerificationRenderPass::TonalBypassNoise,
            ]
        );
    }

    #[test]
    fn reduce_for_verification_and_stop_rules_match_python() {
        let mut comp = BTreeMap::new();
        comp.insert("threshold_db".to_string(), -1.0);
        comp.insert("ratio".to_string(), 1.05);
        comp.insert("target_lufs".to_string(), -18.0);
        let mut deess = BTreeMap::new();
        deess.insert("auto_amount".to_string(), 0.6);

        let targets = vec![
            "compressor".to_string(),
            "limiter".to_string(),
            "deesser".to_string(),
        ];
        let step = reduce_for_verification(&comp, Some(true), &deess, &targets, None);
        assert_eq!(step.compressor["threshold_db"], 0.0);
        assert_eq!(step.compressor["ratio"], 1.0);
        assert_eq!(step.compressor["target_lufs"], -19.0);
        assert_eq!(step.adjusted_target_lufs, Some(-19.0));
        assert!((step.deesser["auto_amount"] - 0.51).abs() < 1.0e-12);
        assert_eq!(
            step.notes,
            vec![
                "reduced compressor intensity",
                "lowered auto target loudness to -19 LUFS",
                "reduced de-esser intensity",
            ]
        );
        // Original maps remain untouched.
        assert_eq!(comp["target_lufs"], -18.0);
        assert_eq!(deess["auto_amount"], 0.6);

        // Floor clamp reports no change.
        let mut floor_comp = BTreeMap::new();
        floor_comp.insert("target_lufs".to_string(), TARGET_LUFS_MIN);
        let floor_step = reduce_for_verification(
            &floor_comp,
            Some(true),
            &BTreeMap::new(),
            &["limiter".to_string()],
            None,
        );
        assert_eq!(floor_step.adjusted_target_lufs, None);
        assert!(floor_step.notes.is_empty());

        // Manual makeup mode.
        let mut manual = BTreeMap::new();
        manual.insert("makeup_gain_db".to_string(), 0.5);
        let manual_step = reduce_for_verification(
            &manual,
            Some(false),
            &BTreeMap::new(),
            &["limiter".to_string()],
            None,
        );
        assert_eq!(manual_step.compressor["makeup_gain_db"], 0.0);
        assert_eq!(manual_step.notes, vec!["lowered manual makeup to 0.0 dB"]);

        // Stop conditions.
        assert_eq!(
            reducible_targets(&[
                "limiter".to_string(),
                "bogus".to_string(),
                "deesser".to_string()
            ]),
            vec!["limiter", "deesser"]
        );
        let mut m4 = BTreeMap::new();
        m4.insert("limiter".to_string(), 4.0);
        let mut m396 = BTreeMap::new();
        m396.insert("limiter".to_string(), 3.96);
        let mut m39 = BTreeMap::new();
        m39.insert("limiter".to_string(), 3.9);

        assert_eq!(
            verification_stop(0, &[], None, &BTreeMap::new()),
            Some("no_target")
        );
        assert_eq!(
            verification_stop(
                MAX_VERIFICATION_ADJUSTMENTS,
                &["limiter".to_string()],
                None,
                &m4
            ),
            Some("three_adjustments")
        );
        assert_eq!(
            verification_stop(1, &["limiter".to_string()], None, &m4),
            None
        );
        assert_eq!(
            verification_stop(1, &["limiter".to_string()], Some(&m4), &m39),
            None
        );
        assert_eq!(
            verification_stop(1, &["limiter".to_string()], Some(&m4), &m396),
            Some("no_help")
        );
    }

    #[test]
    fn active_speech_gain_and_energy_features_smoke() {
        let sr = 48_000;
        let speech = sine_f32(440.0, 0.25, sr, sr);
        let feat = energy_masked_speech_features(&speech, sr, -60.0).unwrap();
        assert!(!feat.frame_db.is_empty());
        assert_eq!(feat.frame_db.len(), feat.active_frame_mask.len());
        assert!(feat.active_loudness_spread_db.is_finite());

        let src = vec![-20.0; 5];
        let mask = vec![true; 5];
        let out = vec![-26.0; 5];
        assert!((active_speech_gain_db(&src, &mask, &out) - (-6.0)).abs() < 1.0e-12);
        assert_eq!(active_speech_gain_db(&src[..2], &mask[..2], &out[..2]), 0.0);
    }
}
