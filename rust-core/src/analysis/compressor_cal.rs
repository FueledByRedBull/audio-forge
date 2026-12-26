//! Bounded threshold-only compressor calibration running natively in Rust.
//!
//! Replaces the Python search loop and `ThreadPoolExecutor` orchestration in
//! `mic_eq.analysis.compressor_calibration`. When called directly from Rust
//! (or from Python without a monkeypatched `simulate_candidate_chain`), each
//! batch of candidate simulations executes in parallel across
//! `std::thread::scope` directly against `run_simulate_auto_eq_chain` with
//! zero Python dict marshaling and zero GIL contention.

use std::collections::{BTreeMap, HashSet};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PyFloat, PyInt};

use super::headroom::headroom_excess_db;
use super::spectral_ops::np_percentile;
use crate::audio::processor::python_api::{
    run_simulate_auto_eq_chain, run_simulate_auto_eq_chain_with_reference_input, OfflineChainParams,
};
use crate::catch_panic;
use crate::config_ranges as defaults;
use crate::dsp::eq::{EqBandConfig, NUM_BANDS};
use crate::dsp::AutoMakeupActivityInput;
use crate::py_buffer::vec_f32_1d;

pub const COMPRESSOR_SEARCH_BUDGET: usize = 68;
pub const COMPRESSOR_REFINED_EVAL_BUDGET: usize = 20;
pub const COMPRESSOR_P95_TARGET_TOLERANCE_DB: f64 = 0.75;

pub const COMPRESSOR_THRESHOLD_BOUNDS: (f64, f64) = (-55.0, -6.0);
pub const COMPRESSOR_RATIO_BOUNDS: (f64, f64) = (1.5, 6.0);
pub const COMPRESSOR_ATTACK_BOUNDS_MS: (f64, f64) = (3.0, 25.0);
pub const COMPRESSOR_RELEASE_BOUNDS_MS: (f64, f64) = (60.0, 320.0);

const NORM_LOUDNESS_ERROR_DB: f64 = 2.0;
const NORM_MEDIAN_GR_ERROR_DB: f64 = 1.0;
const NORM_P95_GR_ERROR_DB: f64 = 1.0;
const NORM_HEADROOM_SHORTFALL_DB: f64 = 1.0;
const NORM_PUMPING_SCORE_DB: f64 = 1.0;
const NORM_SILENCE_GAIN_EXCESS_DB: f64 = 1.0;
const NORM_ACTIVITY_RATIO_DEFICIT: f64 = 0.20;

const WEIGHT_LOUDNESS: f64 = 1.00;
const WEIGHT_MEDIAN_GR: f64 = 0.35;
const WEIGHT_P95_GR: f64 = 0.90;
const WEIGHT_HEADROOM: f64 = 0.45;
const WEIGHT_PUMPING: f64 = 0.30;
const WEIGHT_SILENCE_GAIN: f64 = 1.50;
const WEIGHT_ACTIVITY: f64 = 0.25;
const WEIGHT_PRIOR: f64 = 0.08;

/// Error returned by [`calibrate_compressor_threshold`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CompressorCalError {
    /// Cooperative cancellation was requested.
    Cancelled,
    /// Invalid configuration or simulation failure.
    Message(String),
}

impl std::fmt::Display for CompressorCalError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Cancelled => f.write_str("analysis cancelled"),
            Self::Message(msg) => f.write_str(msg),
        }
    }
}

/// Limiter parameters passed into offline candidate evaluation.
#[derive(Debug, Clone, PartialEq)]
pub struct LimiterConfig {
    pub enabled: bool,
    pub ceiling_db: f64,
    pub release_ms: f64,
    pub careful_output_enabled: bool,
}

impl Default for LimiterConfig {
    fn default() -> Self {
        Self {
            enabled: defaults::LIMITER_ENABLED_DEFAULT,
            ceiling_db: defaults::LIMITER_CEILING_DEFAULT_DB,
            release_ms: defaults::LIMITER_RELEASE_DEFAULT_MS,
            careful_output_enabled: defaults::LIMITER_CAREFUL_OUTPUT_DEFAULT,
        }
    }
}

/// Warmth parameters passed into offline candidate evaluation.
#[derive(Debug, Clone, PartialEq)]
pub struct WarmthConfig {
    pub enabled: bool,
    pub drive_db: f64,
    pub character: f64,
    pub mix: f64,
}

impl Default for WarmthConfig {
    fn default() -> Self {
        Self {
            enabled: defaults::WARMTH_ENABLED_DEFAULT,
            drive_db: defaults::WARMTH_DRIVE_DEFAULT_DB,
            character: defaults::WARMTH_CHARACTER_DEFAULT,
            mix: defaults::WARMTH_MIX_DEFAULT,
        }
    }
}

/// De-esser parameters passed into offline candidate evaluation.
#[derive(Debug, Clone, PartialEq)]
pub struct DeesserConfig {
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

impl Default for DeesserConfig {
    fn default() -> Self {
        Self {
            enabled: defaults::DEESSER_ENABLED_DEFAULT,
            auto_enabled: defaults::DEESSER_AUTO_ENABLED_DEFAULT,
            auto_amount: defaults::DEESSER_AUTO_AMOUNT_DEFAULT,
            low_cut_hz: defaults::DEESSER_LOW_CUT_DEFAULT_HZ,
            high_cut_hz: defaults::DEESSER_HIGH_CUT_DEFAULT_HZ,
            threshold_db: defaults::DEESSER_THRESHOLD_DEFAULT_DB,
            ratio: defaults::DEESSER_RATIO_DEFAULT,
            attack_ms: defaults::DEESSER_ATTACK_DEFAULT_MS,
            release_ms: defaults::DEESSER_RELEASE_DEFAULT_MS,
            max_reduction_db: defaults::DEESSER_MAX_REDUCTION_DEFAULT_DB,
        }
    }
}

/// Compressor parameters used as the incumbent and preserved controls.
#[derive(Debug, Clone, PartialEq)]
pub struct CompressorConfig {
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
    pub noise_reference_reliability: f64,
    pub sidechain_highpass_enabled: bool,
    pub measured_short_term_lufs: f64,
}

impl Default for CompressorConfig {
    fn default() -> Self {
        Self {
            enabled: defaults::COMPRESSOR_ENABLED_DEFAULT,
            threshold_db: defaults::COMPRESSOR_THRESHOLD_DEFAULT_DB,
            ratio: defaults::COMPRESSOR_RATIO_DEFAULT,
            attack_ms: defaults::COMPRESSOR_ATTACK_DEFAULT_MS,
            release_ms: defaults::COMPRESSOR_RELEASE_DEFAULT_MS,
            makeup_gain_db: defaults::COMPRESSOR_MAKEUP_DEFAULT_DB,
            adaptive_release: defaults::COMPRESSOR_ADAPTIVE_RELEASE_DEFAULT,
            base_release_ms: defaults::COMPRESSOR_BASE_RELEASE_DEFAULT_MS,
            auto_makeup_enabled: defaults::COMPRESSOR_AUTO_MAKEUP_DEFAULT,
            target_lufs: defaults::COMPRESSOR_TARGET_LUFS_DEFAULT,
            noise_reference_reliability: defaults::COMPRESSOR_NOISE_REFERENCE_RELIABILITY_DEFAULT,
            sidechain_highpass_enabled: defaults::COMPRESSOR_SIDECHAIN_HIGHPASS_DEFAULT,
            measured_short_term_lufs: -18.0,
        }
    }
}

/// Complete pure-Rust input for [`calibrate_compressor_threshold`].
#[derive(Debug, Clone)]
pub struct CompressorCalInput {
    pub eq_enabled: bool,
    pub bands: [(f64, f64, f64); NUM_BANDS],
    pub correction_bands: Option<[EqBandConfig; NUM_BANDS]>,
    pub tone_bands: Option<[EqBandConfig; NUM_BANDS]>,
    pub deesser: DeesserConfig,
    pub compressor: CompressorConfig,
    pub target_p95_db: f64,
    pub target_median_db: f64,
    pub peak_cap_db: f64,
    pub limiter: LimiterConfig,
    pub warmth: WarmthConfig,
    pub auto_makeup_activity: Option<Vec<AutoMakeupActivityInput>>,
    pub workers: usize,
}

/// Diagnostics returned by [`calibrate_compressor_threshold`].
#[derive(Debug, Clone, PartialEq)]
pub struct CompressorCalDiagnostics {
    pub backend: String,
    pub target_p95_gain_reduction_db: f64,
    pub target_median_gain_reduction_db: f64,
    pub target_p95_tolerance_db: f64,
    pub target_p95_met: bool,
    pub peak_gain_reduction_cap_db: f64,
    pub measured_p95_gain_reduction_db: Option<f64>,
    pub measured_median_gain_reduction_db: Option<f64>,
    pub measured_peak_gain_reduction_db: Option<f64>,
    pub active_reduction_ratio: Option<f64>,
    pub peak_cap_passed: Option<bool>,
    pub total_objective: Option<f64>,
    pub incumbent_objective: Option<f64>,
    pub threshold_only_objective: Option<f64>,
    pub active_output_gain_db: Option<f64>,
    pub silence_level_delta_db: Option<f64>,
    pub silence_analysis_block_count: usize,
    pub compressor_pumping_score_db: Option<f64>,
    pub output_true_peak_db: Option<f64>,
    pub headroom_safe: Option<bool>,
    pub limiter_gain_reduction_db: Option<f64>,
    pub true_peak_limiter_gain_reduction_db: Option<f64>,
    pub auto_makeup_simulated: Option<bool>,
    pub pre_limiter_true_peak_headroom_db: Option<f64>,
    pub search_runtime_ms: f64,
    pub candidate_count: Option<usize>,
    pub iterations: usize,
    pub threshold_db: Option<f64>,
    pub ratio: Option<f64>,
    pub attack_ms: Option<f64>,
    pub release_ms: Option<f64>,
}

/// Output of [`calibrate_compressor_threshold`].
#[derive(Debug, Clone, PartialEq)]
pub struct CompressorCalResult {
    pub threshold_db: f64,
    pub ratio: f64,
    pub attack_ms: f64,
    pub release_ms: f64,
    pub diagnostics: CompressorCalDiagnostics,
}

/// Parsed EQ payload shared by `compressor_cal` and `joint_tuning`.
pub(crate) struct ParsedEqSettings {
    pub(crate) enabled: bool,
    pub(crate) bands: [(f64, f64, f64); NUM_BANDS],
    pub(crate) correction_bands: Option<[EqBandConfig; NUM_BANDS]>,
    pub(crate) tone_bands: Option<[EqBandConfig; NUM_BANDS]>,
}

/// Snapshot of scalar metrics needed to score one compressor candidate.
#[derive(Debug, Clone)]
struct CandidateMetrics {
    simulation_backend_is_rust: bool,
    compressor_gain_reduction_db: f64,
    compressor_gain_reduction_median_db: f64,
    compressor_gain_reduction_p95_db: f64,
    compressor_gain_reduction_active_ratio: f64,
    active_output_gain_db: f64,
    input_rms_db: f64,
    output_rms_db: f64,
    output_true_peak_db: f64,
    limiter_effective_ceiling_db: f64,
    pre_limiter_true_peak_headroom_db: f64,
    limiter_gain_reduction_db: f64,
    true_peak_limiter_gain_reduction_db: f64,
    compressor_pumping_score_db: f64,
    silence_level_delta_db: Option<f64>,
    silence_analysis_block_count: usize,
    non_finite_output: bool,
}

#[derive(Debug, Clone)]
struct EvaluatedCandidate {
    score: f64,
    metrics: CandidateMetrics,
    threshold_db: f64,
    ratio: f64,
    attack_ms: f64,
    release_ms: f64,
}

/// Mirrors `mic_eq.analysis.parallel.analysis_workers`.
pub fn analysis_workers() -> usize {
    let cpus = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);
    cpus.saturating_div(2)
        .clamp(4, 8)
        .min(cpus.saturating_sub(1).max(1))
}

/// Return compressor search threshold bounds clamped inside Rust config ranges.
pub fn compressor_threshold_bounds() -> (f64, f64) {
    let (lo, hi) = COMPRESSOR_THRESHOLD_BOUNDS;
    (
        lo.max(defaults::COMPRESSOR_THRESHOLD_MIN_DB),
        hi.min(defaults::COMPRESSOR_THRESHOLD_MAX_DB),
    )
}

/// Python-compatible rounding key (`round(value, 6)` using ties-to-even).
#[inline]
fn round_key_6(value: f64) -> i64 {
    (value * 1_000_000.0).round_ties_even() as i64
}

#[inline]
fn huber(value: f64) -> f64 {
    let magnitude = value.abs();
    if magnitude <= 1.0 {
        0.5 * magnitude * magnitude
    } else {
        magnitude - 0.5
    }
}

/// Estimate the 95th-percentile active frame RMS level (dBFS) for threshold seeding.
pub fn active_l95_db(speech_audio: &[f32], sample_rate: usize) -> f64 {
    if speech_audio.is_empty() {
        return -20.0;
    }
    let frame_size = ((sample_rate as f64 * 0.040) as usize).max(256);
    let hop_size = ((sample_rate as f64 * 0.020) as usize).max(128);
    if speech_audio.len() < frame_size {
        let mean_sq = speech_audio
            .iter()
            .map(|&s| {
                let v = f64::from(s);
                v * v
            })
            .sum::<f64>()
            / speech_audio.len() as f64;
        return 10.0 * (mean_sq + 1.0e-12).log10();
    }
    let mut frame_db = Vec::with_capacity((speech_audio.len() - frame_size) / hop_size + 1);
    let mut start = 0usize;
    while start + frame_size <= speech_audio.len() {
        let mut sum_sq = 0.0_f64;
        for &s in &speech_audio[start..start + frame_size] {
            let v = f64::from(s);
            sum_sq += v * v;
        }
        let mean_sq = sum_sq / frame_size as f64;
        frame_db.push(10.0 * (mean_sq + 1.0e-12).log10());
        start += hop_size;
    }
    let floor = np_percentile(&frame_db, 30.0) + 2.0;
    let active: Vec<f64> = frame_db.iter().copied().filter(|&v| v >= floor).collect();
    if active.len() < 4 {
        np_percentile(&frame_db, 95.0)
    } else {
        np_percentile(&active, 95.0)
    }
}

/// Analytical static-curve threshold seed: `T0 = L95 - target_gr / (1 - 1/ratio)`.
pub fn analytical_threshold_seed_db(
    l95_db: f64,
    target_p95_db: f64,
    ratio: f64,
    fallback_db: f64,
) -> f64 {
    let (lo, hi) = compressor_threshold_bounds();
    if !(l95_db.is_finite() && target_p95_db.is_finite() && ratio.is_finite()) || ratio <= 1.01 {
        return super::clamp(fallback_db, lo, hi);
    }
    let slope = 1.0 - 1.0 / ratio;
    let seed = l95_db - target_p95_db / slope;
    super::clamp(seed, lo, hi)
}

/// Evaluate whether measured compressor p95 gain reduction met the target within tolerance.
pub fn compressor_p95_target_status(
    backend: Option<&str>,
    measured_p95_db: Option<f64>,
    target_p95_db: f64,
) -> (bool, Option<String>) {
    let Some(measured_db) = measured_p95_db else {
        return (
            false,
            Some("compressor p95 gain reduction target is unavailable".to_string()),
        );
    };
    if backend != Some("rust") || !measured_db.is_finite() || !target_p95_db.is_finite() {
        return (
            false,
            Some("compressor p95 gain reduction target is unavailable".to_string()),
        );
    }
    if (measured_db - target_p95_db).abs() <= COMPRESSOR_P95_TARGET_TOLERANCE_DB {
        (true, None)
    } else {
        (
            false,
            Some(format!(
                "compressor p95 gain reduction target missed: \
                 measured {measured_db:.2} dB, target {target_p95_db:.2} dB \
                 (±{COMPRESSOR_P95_TARGET_TOLERANCE_DB:.2} dB)"
            )),
        )
    }
}

fn build_chain_params(
    input: &CompressorCalInput,
    threshold_db: f64,
    ratio: f64,
    attack_ms: f64,
    release_ms: f64,
    include_warmth: bool,
) -> OfflineChainParams {
    let warmth = if include_warmth {
        &input.warmth
    } else {
        &WarmthConfig::default()
    };
    OfflineChainParams {
        full_chain: false,
        processing_mode: "normal".to_string(),
        input_pre_filtered: false,
        frontend_latency_samples: 0,
        frontend_activity_evidence: input.auto_makeup_activity.clone(),
        eq_enabled: input.eq_enabled,
        bands: input.bands,
        correction_bands: input.correction_bands,
        tone_bands: input.tone_bands,
        deesser_enabled: input.deesser.enabled,
        deesser_auto_enabled: input.deesser.auto_enabled,
        deesser_auto_amount: input.deesser.auto_amount,
        deesser_low_cut_hz: input.deesser.low_cut_hz,
        deesser_high_cut_hz: input.deesser.high_cut_hz,
        deesser_threshold_db: input.deesser.threshold_db,
        deesser_ratio: input.deesser.ratio,
        deesser_attack_ms: input.deesser.attack_ms,
        deesser_release_ms: input.deesser.release_ms,
        deesser_max_reduction_db: input.deesser.max_reduction_db,
        compressor_enabled: input.compressor.enabled,
        compressor_threshold_db: threshold_db,
        compressor_ratio: ratio,
        compressor_attack_ms: attack_ms,
        compressor_release_ms: release_ms,
        compressor_makeup_gain_db: input.compressor.makeup_gain_db,
        compressor_adaptive_release: input.compressor.adaptive_release,
        compressor_base_release_ms: input.compressor.base_release_ms,
        compressor_auto_makeup_enabled: input.compressor.auto_makeup_enabled,
        compressor_target_lufs: input.compressor.target_lufs,
        compressor_noise_reference_reliability: input.compressor.noise_reference_reliability,
        compressor_sidechain_highpass_enabled: input.compressor.sidechain_highpass_enabled,
        warmth_enabled: warmth.enabled,
        warmth_drive_db: warmth.drive_db,
        warmth_character: warmth.character,
        warmth_mix: warmth.mix,
        limiter_enabled: input.limiter.enabled,
        limiter_lookahead_ms: 0.5,
        limiter_ceiling_db: input.limiter.ceiling_db,
        limiter_release_ms: input.limiter.release_ms,
        limiter_careful_output_enabled: input.limiter.careful_output_enabled,
        return_output_audio: false,
        return_auto_makeup_activity: false,
    }
}

#[allow(clippy::too_many_arguments)]
fn score_candidate(
    metrics: &CandidateMetrics,
    threshold_db: f64,
    incumbent_threshold_db: f64,
    target_lufs: f64,
    measured_lufs: f64,
    target_median_db: f64,
    target_p95_db: f64,
    peak_cap_db: f64,
) -> f64 {
    if !metrics.simulation_backend_is_rust {
        return f64::INFINITY;
    }
    let peak = metrics.compressor_gain_reduction_db;
    let median = metrics.compressor_gain_reduction_median_db;
    let p95 = metrics.compressor_gain_reduction_p95_db;
    let active_ratio = metrics.compressor_gain_reduction_active_ratio;
    let output_lufs = if metrics.input_rms_db.is_finite() && metrics.output_rms_db.is_finite() {
        measured_lufs + metrics.output_rms_db - metrics.input_rms_db
    } else {
        measured_lufs + metrics.active_output_gain_db
    };
    let output_true_peak = metrics.output_true_peak_db;
    let ceiling = metrics.limiter_effective_ceiling_db;
    let pre_limiter_headroom = metrics.pre_limiter_true_peak_headroom_db;
    let pumping = metrics.compressor_pumping_score_db;
    let silence_gain = metrics.silence_level_delta_db.unwrap_or(f64::INFINITY);
    let all_finite = [
        peak,
        median,
        p95,
        active_ratio,
        output_lufs,
        output_true_peak,
        pre_limiter_headroom,
        pumping,
        silence_gain,
    ]
    .iter()
    .all(|v| v.is_finite());

    let hard_rejected = metrics.non_finite_output
        || !all_finite
        || output_true_peak > ceiling + 0.10
        || peak > peak_cap_db + 1.0e-6;
    if hard_rejected {
        return f64::INFINITY;
    }

    let (lower, upper) = COMPRESSOR_THRESHOLD_BOUNDS;
    let prior = ((threshold_db - incumbent_threshold_db) / (upper - lower)).powi(2) / 4.0;
    WEIGHT_LOUDNESS * huber((output_lufs - target_lufs) / NORM_LOUDNESS_ERROR_DB)
        + WEIGHT_MEDIAN_GR * huber((median - target_median_db) / NORM_MEDIAN_GR_ERROR_DB)
        + WEIGHT_P95_GR * huber((p95 - target_p95_db) / NORM_P95_GR_ERROR_DB)
        + WEIGHT_HEADROOM
            * huber((1.0 - pre_limiter_headroom).max(0.0) / NORM_HEADROOM_SHORTFALL_DB)
        + WEIGHT_PUMPING * huber(pumping / NORM_PUMPING_SCORE_DB)
        + WEIGHT_SILENCE_GAIN * huber((silence_gain - 0.25).max(0.0) / NORM_SILENCE_GAIN_EXCESS_DB)
        + WEIGHT_ACTIVITY * huber((0.20 - active_ratio).max(0.0) / NORM_ACTIVITY_RATIO_DEFICIT)
        + WEIGHT_PRIOR * prior
}

fn headroom_is_safe(metrics: &CandidateMetrics) -> bool {
    let pre = metrics.pre_limiter_true_peak_headroom_db;
    let lim = metrics.limiter_gain_reduction_db;
    let tp = metrics.true_peak_limiter_gain_reduction_db;
    if !(pre.is_finite() && lim.is_finite() && tp.is_finite()) {
        return false;
    }
    headroom_excess_db(pre, lim, tp) <= 0.0
}

/// Pre-rendered invariant `EQ -> DeEsser` audio for the threshold search fast path.
struct PreRenderedSearchInput<'a> {
    audio: &'a [f32],
    eq_deesser_applied: bool,
    orig_input_rms_db: Option<f32>,
    orig_block_rms_db: Option<&'a [f32]>,
}

#[inline]
fn linear_to_db_f32(value: f32) -> f32 {
    20.0 * value.max(1.0e-12).log10()
}

/// Pre-render EQ + DeEsser ONCE before the 10–68× compressor threshold search.
///
/// Falls back to full-chain evaluation if the pre-render is non-finite or hits
/// `>= 0.999` (where normal-mode output protection would clamp samples that the
/// compressor inside a full chain sees unclamped).
fn prepare_prerendered_search_input<'a>(
    speech_audio: &'a [f32],
    sample_rate: usize,
    input: &CompressorCalInput,
    storage: &'a mut Option<(Vec<f32>, f32, Vec<f32>)>,
) -> PreRenderedSearchInput<'a> {
    let fallback = PreRenderedSearchInput {
        audio: speech_audio,
        eq_deesser_applied: false,
        orig_input_rms_db: None,
        orig_block_rms_db: None,
    };
    if !input.eq_enabled && !input.deesser.enabled {
        return fallback;
    }
    let mut pre_params = build_chain_params(
        input,
        input.compressor.threshold_db,
        input.compressor.ratio,
        input.compressor.attack_ms,
        input.compressor.release_ms,
        false,
    );
    pre_params.compressor_enabled = false;
    pre_params.warmth_enabled = false;
    pre_params.limiter_enabled = false;
    pre_params.return_output_audio = true;
    let Ok(pre_m) = run_simulate_auto_eq_chain(speech_audio, sample_rate as f64, &pre_params)
    else {
        return fallback;
    };
    let Some(pre_audio) = pre_m.output_audio else {
        return fallback;
    };
    if pre_m.non_finite_output || pre_audio.len() != speech_audio.len() {
        return fallback;
    }
    let pre_peak = pre_audio.iter().fold(0.0_f32, |acc, &s| acc.max(s.abs()));
    if !pre_peak.is_finite() || pre_peak >= 0.999 {
        return fallback;
    }
    let block_samples = (pre_m.analysis_block_ms * sample_rate as f64 / 1000.0)
        .round()
        .max(1.0) as usize;
    let mut orig_block_rms_db = Vec::with_capacity(speech_audio.len().div_ceil(block_samples));
    for chunk in speech_audio.chunks(block_samples) {
        let sum_sq: f64 = chunk
            .iter()
            .map(|&s| {
                let v = if s.is_finite() { f64::from(s) } else { 0.0 };
                v * v
            })
            .sum();
        let rms = if chunk.is_empty() {
            0.0
        } else {
            (sum_sq / chunk.len() as f64).sqrt() as f32
        };
        orig_block_rms_db.push(linear_to_db_f32(rms));
    }
    *storage = Some((pre_audio, pre_m.input_rms_db, orig_block_rms_db));
    let (audio, orig_rms, orig_blocks) = storage.as_ref().expect("just stored");
    PreRenderedSearchInput {
        audio: audio.as_slice(),
        eq_deesser_applied: true,
        orig_input_rms_db: Some(*orig_rms),
        orig_block_rms_db: Some(orig_blocks.as_slice()),
    }
}

#[allow(clippy::too_many_arguments)]
fn run_native_metrics_with_prerender(
    pre: &PreRenderedSearchInput<'_>,
    sample_rate: usize,
    input: &CompressorCalInput,
    threshold_db: f64,
    ratio: f64,
    attack_ms: f64,
    release_ms: f64,
    include_warmth: bool,
) -> Result<CandidateMetrics, String> {
    let mut params = build_chain_params(
        input,
        threshold_db,
        ratio,
        attack_ms,
        release_ms,
        include_warmth,
    );
    if pre.eq_deesser_applied {
        params.eq_enabled = false;
        params.deesser_enabled = false;
    }
    let m = run_simulate_auto_eq_chain_with_reference_input(
        pre.audio,
        sample_rate as f64,
        &params,
        pre.orig_input_rms_db,
        pre.orig_block_rms_db,
    )?;
    Ok(CandidateMetrics {
        simulation_backend_is_rust: true,
        compressor_gain_reduction_db: f64::from(m.compressor_gain_reduction_db),
        compressor_gain_reduction_median_db: f64::from(m.compressor_gain_reduction_median_db),
        compressor_gain_reduction_p95_db: f64::from(m.compressor_gain_reduction_p95_db),
        compressor_gain_reduction_active_ratio: f64::from(m.compressor_gain_reduction_active_ratio),
        active_output_gain_db: f64::from(m.active_output_gain_db),
        input_rms_db: f64::from(m.input_rms_db),
        output_rms_db: f64::from(m.output_rms_db),
        output_true_peak_db: f64::from(m.output_true_peak_db),
        limiter_effective_ceiling_db: f64::from(m.limiter_effective_ceiling_db),
        pre_limiter_true_peak_headroom_db: f64::from(m.pre_limiter_true_peak_headroom_db),
        limiter_gain_reduction_db: f64::from(m.limiter_gain_reduction_db),
        true_peak_limiter_gain_reduction_db: f64::from(m.true_peak_limiter_gain_reduction_db),
        compressor_pumping_score_db: f64::from(m.compressor_pumping_score_db),
        silence_level_delta_db: m.silence_level_delta_db.map(f64::from),
        silence_analysis_block_count: m.silence_analysis_block_count,
        non_finite_output: m.non_finite_output,
    })
}

#[allow(clippy::too_many_arguments)]
fn run_native_metrics(
    speech_audio: &[f32],
    sample_rate: usize,
    input: &CompressorCalInput,
    threshold_db: f64,
    ratio: f64,
    attack_ms: f64,
    release_ms: f64,
    include_warmth: bool,
) -> Result<CandidateMetrics, String> {
    let raw = PreRenderedSearchInput {
        audio: speech_audio,
        eq_deesser_applied: false,
        orig_input_rms_db: None,
        orig_block_rms_db: None,
    };
    run_native_metrics_with_prerender(
        &raw,
        sample_rate,
        input,
        threshold_db,
        ratio,
        attack_ms,
        release_ms,
        include_warmth,
    )
}

fn coarse_thresholds(
    speech_audio: &[f32],
    sample_rate: usize,
    incumbent_threshold_db: f64,
    target_p95_db: f64,
    ratio: f64,
) -> Vec<f64> {
    let (lo, hi) = compressor_threshold_bounds();
    let l95_db = active_l95_db(speech_audio, sample_rate);
    let seed = analytical_threshold_seed_db(l95_db, target_p95_db, ratio, incumbent_threshold_db);
    let raw = [
        incumbent_threshold_db,
        lo,
        hi,
        seed - 15.0,
        seed - 6.0,
        seed - 2.5,
        seed,
        seed + 2.5,
        seed + 6.0,
        seed + 15.0,
    ];
    let mut out = Vec::with_capacity(raw.len());
    let mut seen = HashSet::new();
    for threshold in raw {
        let clamped = super::clamp(threshold, lo, hi);
        if seen.insert(round_key_6(clamped)) {
            out.push(clamped);
        }
    }
    out
}

fn best_candidate(evaluated: &BTreeMap<i64, EvaluatedCandidate>) -> Option<&EvaluatedCandidate> {
    evaluated
        .values()
        .filter(|item| item.score.is_finite())
        .min_by(|a, b| {
            a.score
                .total_cmp(&b.score)
                .then_with(|| round_key_6(a.threshold_db).cmp(&round_key_6(b.threshold_db)))
        })
}

fn next_bisection_probes(
    evaluated: &BTreeMap<i64, EvaluatedCandidate>,
    lo: f64,
    hi: f64,
    max_evals: usize,
) -> Option<Vec<f64>> {
    let chosen = best_candidate(evaluated)?;
    let remaining = max_evals.saturating_sub(evaluated.len());
    if remaining == 0 {
        return None;
    }
    let best_t = chosen.threshold_db;
    let mut sorted_ts: Vec<f64> = evaluated.values().map(|e| e.threshold_db).collect();
    sorted_ts.sort_by(f64::total_cmp);
    let left = sorted_ts
        .iter()
        .copied()
        .rfind(|&t| t < best_t - 1.0e-6)
        .unwrap_or(lo);
    let right = sorted_ts
        .iter()
        .copied()
        .find(|&t| t > best_t + 1.0e-6)
        .unwrap_or(hi);
    if right - left < 0.1 {
        return None;
    }
    let left_gap = best_t - left;
    let right_gap = right - best_t;
    let mut probes = Vec::new();
    if remaining >= 2 && left_gap > 0.05 && right_gap > 0.05 {
        probes.push(0.5 * (left + best_t));
        probes.push(0.5 * (best_t + right));
    } else if left_gap >= right_gap && left_gap > 0.05 {
        probes.push(0.5 * (left + best_t));
    } else if right_gap > 0.05 {
        probes.push(0.5 * (best_t + right));
    }
    (!probes.is_empty()).then_some(probes)
}

fn pending_thresholds(
    evaluated: &BTreeMap<i64, EvaluatedCandidate>,
    thresholds: &[f64],
) -> Vec<(i64, f64)> {
    let cap = (COMPRESSOR_SEARCH_BUDGET - 1).saturating_sub(evaluated.len());
    let mut seen = HashSet::new();
    let mut out = Vec::new();
    for &threshold in thresholds {
        let key = round_key_6(threshold);
        if !evaluated.contains_key(&key) && seen.insert(key) {
            out.push((key, threshold));
            if out.len() >= cap {
                break;
            }
        }
    }
    out
}

fn unavailable_diagnostics(
    input: &CompressorCalInput,
    iterations: usize,
    started: Instant,
) -> CompressorCalDiagnostics {
    CompressorCalDiagnostics {
        backend: "unavailable".to_string(),
        target_p95_gain_reduction_db: input.target_p95_db,
        target_median_gain_reduction_db: input.target_median_db,
        target_p95_tolerance_db: COMPRESSOR_P95_TARGET_TOLERANCE_DB,
        target_p95_met: false,
        peak_gain_reduction_cap_db: input.peak_cap_db,
        measured_p95_gain_reduction_db: None,
        measured_median_gain_reduction_db: None,
        measured_peak_gain_reduction_db: None,
        active_reduction_ratio: None,
        peak_cap_passed: None,
        total_objective: None,
        incumbent_objective: None,
        threshold_only_objective: None,
        active_output_gain_db: None,
        silence_level_delta_db: None,
        silence_analysis_block_count: 0,
        compressor_pumping_score_db: None,
        output_true_peak_db: None,
        headroom_safe: None,
        limiter_gain_reduction_db: None,
        true_peak_limiter_gain_reduction_db: None,
        auto_makeup_simulated: None,
        pre_limiter_true_peak_headroom_db: None,
        search_runtime_ms: started.elapsed().as_secs_f64() * 1000.0,
        candidate_count: None,
        iterations,
        threshold_db: None,
        ratio: None,
        attack_ms: None,
        release_ms: None,
    }
}

fn build_finished_result(
    input: &CompressorCalInput,
    evaluated: &BTreeMap<i64, EvaluatedCandidate>,
    incumbent_threshold_db: f64,
    winner_override: Option<CandidateMetrics>,
    started: Instant,
) -> CompressorCalResult {
    let Some(chosen) = best_candidate(evaluated) else {
        return CompressorCalResult {
            threshold_db: input.compressor.threshold_db,
            ratio: input.compressor.ratio,
            attack_ms: input.compressor.attack_ms,
            release_ms: input.compressor.release_ms,
            diagnostics: unavailable_diagnostics(input, evaluated.len(), started),
        };
    };

    let has_winner_override = winner_override.is_some();
    let best_metrics = winner_override
        .filter(|m| m.simulation_backend_is_rust)
        .unwrap_or_else(|| chosen.metrics.clone());
    let median = best_metrics.compressor_gain_reduction_median_db;
    let p95 = best_metrics.compressor_gain_reduction_p95_db;
    let peak = best_metrics.compressor_gain_reduction_db;
    let active_ratio = best_metrics.compressor_gain_reduction_active_ratio;
    let (target_p95_met, _) =
        compressor_p95_target_status(Some("rust"), Some(p95), input.target_p95_db);
    let incumbent_objective = evaluated
        .get(&round_key_6(incumbent_threshold_db))
        .map(|entry| entry.score)
        .unwrap_or(f64::INFINITY);
    let threshold_only_objective = evaluated
        .values()
        .map(|entry| entry.score)
        .fold(f64::INFINITY, |acc, v| if v < acc { v } else { acc });
    let candidate_count = evaluated.len() + usize::from(has_winner_override);
    let diagnostics = CompressorCalDiagnostics {
        backend: "rust".to_string(),
        target_p95_gain_reduction_db: input.target_p95_db,
        target_median_gain_reduction_db: input.target_median_db,
        target_p95_tolerance_db: COMPRESSOR_P95_TARGET_TOLERANCE_DB,
        target_p95_met,
        peak_gain_reduction_cap_db: input.peak_cap_db,
        measured_p95_gain_reduction_db: Some(p95),
        measured_median_gain_reduction_db: Some(median),
        measured_peak_gain_reduction_db: Some(peak),
        active_reduction_ratio: Some(active_ratio),
        peak_cap_passed: Some(peak <= input.peak_cap_db + 1.0e-6),
        total_objective: Some(chosen.score),
        incumbent_objective: Some(incumbent_objective),
        threshold_only_objective: Some(threshold_only_objective),
        active_output_gain_db: Some(best_metrics.active_output_gain_db),
        silence_level_delta_db: best_metrics.silence_level_delta_db,
        silence_analysis_block_count: best_metrics.silence_analysis_block_count,
        compressor_pumping_score_db: Some(best_metrics.compressor_pumping_score_db),
        output_true_peak_db: Some(best_metrics.output_true_peak_db),
        headroom_safe: Some(headroom_is_safe(&best_metrics)),
        limiter_gain_reduction_db: Some(best_metrics.limiter_gain_reduction_db),
        true_peak_limiter_gain_reduction_db: Some(best_metrics.true_peak_limiter_gain_reduction_db),
        auto_makeup_simulated: Some(input.compressor.auto_makeup_enabled),
        pre_limiter_true_peak_headroom_db: Some(best_metrics.pre_limiter_true_peak_headroom_db),
        search_runtime_ms: started.elapsed().as_secs_f64() * 1000.0,
        candidate_count: Some(candidate_count),
        iterations: candidate_count,
        threshold_db: Some(chosen.threshold_db),
        ratio: Some(chosen.ratio),
        attack_ms: Some(chosen.attack_ms),
        release_ms: Some(chosen.release_ms),
    };
    CompressorCalResult {
        threshold_db: chosen.threshold_db,
        ratio: chosen.ratio,
        attack_ms: chosen.attack_ms,
        release_ms: chosen.release_ms,
        diagnostics,
    }
}

/// Core pure-Rust search engine parameterized over the single-batch evaluator.
fn run_search_with_evaluator<E>(
    speech_audio: &[f32],
    sample_rate: usize,
    input: &CompressorCalInput,
    mut check_cancel: impl FnMut() -> bool,
    mut on_progress: impl FnMut(usize),
    mut eval_batch: E,
) -> Result<CompressorCalResult, CompressorCalError>
where
    E: FnMut(
        &[(i64, f64)],
        f64,
        f64,
        f64,
        bool,
    ) -> Result<Vec<(i64, EvaluatedCandidate)>, CompressorCalError>,
{
    let started = Instant::now();
    let (lo, hi) = compressor_threshold_bounds();
    let inc_t = super::clamp(input.compressor.threshold_db, lo, hi);
    let inc_r = super::clamp(
        input.compressor.ratio,
        COMPRESSOR_RATIO_BOUNDS.0,
        COMPRESSOR_RATIO_BOUNDS.1,
    );
    let inc_a = super::clamp(
        input.compressor.attack_ms,
        COMPRESSOR_ATTACK_BOUNDS_MS.0,
        COMPRESSOR_ATTACK_BOUNDS_MS.1,
    );
    let inc_rel = super::clamp(
        input.compressor.release_ms,
        COMPRESSOR_RELEASE_BOUNDS_MS.0,
        COMPRESSOR_RELEASE_BOUNDS_MS.1,
    );
    let workers = input.workers.max(1);
    let mut evaluated: BTreeMap<i64, EvaluatedCandidate> = BTreeMap::new();

    if check_cancel() {
        return Err(CompressorCalError::Cancelled);
    }

    let mut run_batch = |evaluated: &mut BTreeMap<i64, EvaluatedCandidate>,
                         thresholds: &[f64]|
     -> Result<(), CompressorCalError> {
        let items = pending_thresholds(evaluated, thresholds);
        for chunk in items.chunks(workers) {
            if check_cancel() {
                return Err(CompressorCalError::Cancelled);
            }
            let results = eval_batch(chunk, inc_r, inc_a, inc_rel, true)?;
            for (key, candidate) in results {
                evaluated.insert(key, candidate);
                on_progress(evaluated.len());
            }
        }
        Ok(())
    };

    let coarse = coarse_thresholds(
        speech_audio,
        sample_rate,
        inc_t,
        input.target_p95_db,
        input.compressor.ratio,
    );
    run_batch(&mut evaluated, &coarse)?;

    if best_candidate(&evaluated).is_none() {
        let fallback: Vec<f64> = (0..17).map(|i| lo + (hi - lo) * i as f64 / 16.0).collect();
        run_batch(&mut evaluated, &fallback)?;
    }

    let max_evals = COMPRESSOR_REFINED_EVAL_BUDGET.max(evaluated.len());
    for _ in 0..6 {
        let Some(probes) = next_bisection_probes(&evaluated, lo, hi, max_evals) else {
            break;
        };
        let before = evaluated.len();
        run_batch(&mut evaluated, &probes)?;
        if evaluated.len() == before {
            break;
        }
    }

    let Some(chosen) = best_candidate(&evaluated).cloned() else {
        return Ok(build_finished_result(
            input, &evaluated, inc_t, None, started,
        ));
    };
    if check_cancel() {
        return Err(CompressorCalError::Cancelled);
    }
    // Winner verification omits warmth to match the existing Python `winner_chain`.
    let winner_override = eval_batch(
        &[(round_key_6(chosen.threshold_db), chosen.threshold_db)],
        chosen.ratio,
        chosen.attack_ms,
        chosen.release_ms,
        false,
    )
    .ok()
    .and_then(|mut v| v.pop())
    .map(|(_, c)| c.metrics);

    Ok(build_finished_result(
        input,
        &evaluated,
        inc_t,
        winner_override,
        started,
    ))
}

/// Progress callback passed to native compressor calibration.
pub type ProgressCallback<'a> = &'a (dyn Fn(&str, i64) + Sync);

/// Pure-Rust parallel threshold-only compressor calibration using `std::thread::scope`.
pub fn calibrate_compressor_threshold(
    speech_audio: &[f32],
    sample_rate: usize,
    input: &CompressorCalInput,
    cancel: Option<&AtomicBool>,
    progress: Option<ProgressCallback<'_>>,
) -> Result<CompressorCalResult, CompressorCalError> {
    let (lo, hi) = compressor_threshold_bounds();
    let inc_t = super::clamp(input.compressor.threshold_db, lo, hi);
    let workers = input.workers.max(1);
    let started = Instant::now();
    let inc_r = super::clamp(
        input.compressor.ratio,
        COMPRESSOR_RATIO_BOUNDS.0,
        COMPRESSOR_RATIO_BOUNDS.1,
    );
    let inc_a = super::clamp(
        input.compressor.attack_ms,
        COMPRESSOR_ATTACK_BOUNDS_MS.0,
        COMPRESSOR_ATTACK_BOUNDS_MS.1,
    );
    let inc_rel = super::clamp(
        input.compressor.release_ms,
        COMPRESSOR_RELEASE_BOUNDS_MS.0,
        COMPRESSOR_RELEASE_BOUNDS_MS.1,
    );
    let mut evaluated: BTreeMap<i64, EvaluatedCandidate> = BTreeMap::new();
    let is_cancelled = || cancel.is_some_and(|flag| flag.load(Ordering::Acquire));
    let mut pre_storage = None;
    let pre_input =
        prepare_prerendered_search_input(speech_audio, sample_rate, input, &mut pre_storage);
    let pre_ref = &pre_input;

    let eval_chunk =
        |chunk: &[(i64, f64)]| -> Result<Vec<(i64, EvaluatedCandidate)>, CompressorCalError> {
            let mut out = Vec::with_capacity(chunk.len());
            if chunk.len() <= 1 || workers <= 1 {
                for &(key, raw_t) in chunk {
                    if is_cancelled() {
                        return Err(CompressorCalError::Cancelled);
                    }
                    let t = super::clamp(
                        raw_t,
                        COMPRESSOR_THRESHOLD_BOUNDS.0,
                        COMPRESSOR_THRESHOLD_BOUNDS.1,
                    );
                    let metrics = run_native_metrics_with_prerender(
                        pre_ref,
                        sample_rate,
                        input,
                        t,
                        inc_r,
                        inc_a,
                        inc_rel,
                        true,
                    )
                    .map_err(CompressorCalError::Message)?;
                    let score = score_candidate(
                        &metrics,
                        t,
                        inc_t,
                        input.compressor.target_lufs,
                        input.compressor.measured_short_term_lufs,
                        input.target_median_db,
                        input.target_p95_db,
                        input.peak_cap_db,
                    );
                    out.push((
                        key,
                        EvaluatedCandidate {
                            score,
                            metrics,
                            threshold_db: t,
                            ratio: inc_r,
                            attack_ms: inc_a,
                            release_ms: inc_rel,
                        },
                    ));
                }
                return Ok(out);
            }

            let results: Vec<Result<(i64, EvaluatedCandidate), CompressorCalError>> =
                std::thread::scope(|scope| {
                    let handles: Vec<_> = chunk
                        .iter()
                        .copied()
                        .map(|(key, raw_t)| {
                            scope.spawn(move || {
                                if is_cancelled() {
                                    return Err(CompressorCalError::Cancelled);
                                }
                                let t = super::clamp(
                                    raw_t,
                                    COMPRESSOR_THRESHOLD_BOUNDS.0,
                                    COMPRESSOR_THRESHOLD_BOUNDS.1,
                                );
                                let metrics = run_native_metrics_with_prerender(
                                    pre_ref,
                                    sample_rate,
                                    input,
                                    t,
                                    inc_r,
                                    inc_a,
                                    inc_rel,
                                    true,
                                )
                                .map_err(CompressorCalError::Message)?;
                                let score = score_candidate(
                                    &metrics,
                                    t,
                                    inc_t,
                                    input.compressor.target_lufs,
                                    input.compressor.measured_short_term_lufs,
                                    input.target_median_db,
                                    input.target_p95_db,
                                    input.peak_cap_db,
                                );
                                Ok((
                                    key,
                                    EvaluatedCandidate {
                                        score,
                                        metrics,
                                        threshold_db: t,
                                        ratio: inc_r,
                                        attack_ms: inc_a,
                                        release_ms: inc_rel,
                                    },
                                ))
                            })
                        })
                        .collect();
                    handles
                        .into_iter()
                        .map(|handle| {
                            handle.join().unwrap_or_else(|_| {
                                Err(CompressorCalError::Message(
                                    "worker thread panicked".to_string(),
                                ))
                            })
                        })
                        .collect()
                });
            for item in results {
                out.push(item?);
            }
            Ok(out)
        };

    let run_batch = |evaluated: &mut BTreeMap<i64, EvaluatedCandidate>,
                     thresholds: &[f64]|
     -> Result<(), CompressorCalError> {
        let items = pending_thresholds(evaluated, thresholds);
        for chunk in items.chunks(workers) {
            if is_cancelled() {
                return Err(CompressorCalError::Cancelled);
            }
            for (key, candidate) in eval_chunk(chunk)? {
                evaluated.insert(key, candidate);
                if let Some(cb) = progress {
                    let count = evaluated.len();
                    let pct = 60 + (30 * count / COMPRESSOR_SEARCH_BUDGET) as i64;
                    cb(
                        &format!("Calibrating compression ({count} candidates checked)..."),
                        pct,
                    );
                }
            }
        }
        Ok(())
    };

    if is_cancelled() {
        return Err(CompressorCalError::Cancelled);
    }
    let coarse = coarse_thresholds(
        speech_audio,
        sample_rate,
        inc_t,
        input.target_p95_db,
        input.compressor.ratio,
    );
    run_batch(&mut evaluated, &coarse)?;

    if best_candidate(&evaluated).is_none() {
        let fallback: Vec<f64> = (0..17).map(|i| lo + (hi - lo) * i as f64 / 16.0).collect();
        run_batch(&mut evaluated, &fallback)?;
    }

    let max_evals = COMPRESSOR_REFINED_EVAL_BUDGET.max(evaluated.len());
    for _ in 0..6 {
        let Some(probes) = next_bisection_probes(&evaluated, lo, hi, max_evals) else {
            break;
        };
        let before = evaluated.len();
        run_batch(&mut evaluated, &probes)?;
        if evaluated.len() == before {
            break;
        }
    }

    let Some(chosen) = best_candidate(&evaluated).cloned() else {
        return Ok(build_finished_result(
            input, &evaluated, inc_t, None, started,
        ));
    };
    if is_cancelled() {
        return Err(CompressorCalError::Cancelled);
    }
    let winner_metrics = run_native_metrics(
        speech_audio,
        sample_rate,
        input,
        chosen.threshold_db,
        chosen.ratio,
        chosen.attack_ms,
        chosen.release_ms,
        false,
    )
    .map_err(CompressorCalError::Message)?;

    Ok(build_finished_result(
        input,
        &evaluated,
        inc_t,
        Some(winner_metrics),
        started,
    ))
}

// ---------------------------------------------------------------------------
// Python conversion helpers (shared with `joint_tuning.rs`)
// ---------------------------------------------------------------------------

fn mapping_get<'py>(obj: &Bound<'py, PyAny>, key: &str) -> PyResult<Option<Bound<'py, PyAny>>> {
    let val = obj.call_method1("get", (key,))?;
    if val.is_none() {
        Ok(None)
    } else {
        Ok(Some(val))
    }
}

pub(crate) fn py_map_f64(obj: &Bound<'_, PyAny>, key: &str, default: f64) -> PyResult<f64> {
    match mapping_get(obj, key)? {
        Some(val) => {
            if val.is_instance_of::<PyBool>() {
                return Err(PyValueError::new_err(format!("{key} must be a number")));
            }
            val.py()
                .get_type::<PyFloat>()
                .call1((val,))?
                .extract::<f64>()
        }
        None => Ok(default),
    }
}

pub(crate) fn py_map_bool(obj: &Bound<'_, PyAny>, key: &str, default: bool) -> PyResult<bool> {
    match mapping_get(obj, key)? {
        Some(val) => val.is_truthy(),
        None => Ok(default),
    }
}

pub(crate) fn py_map_opt_f64(obj: &Bound<'_, PyAny>, key: &str) -> PyResult<Option<f64>> {
    match mapping_get(obj, key)? {
        Some(val) => {
            if val.is_instance_of::<PyBool>() {
                return Ok(None);
            }
            if val.is_instance_of::<PyInt>() || val.is_instance_of::<PyFloat>() {
                return Ok(Some(val.extract::<f64>()?));
            }
            Ok(Some(
                val.py()
                    .get_type::<PyFloat>()
                    .call1((val,))?
                    .extract::<f64>()?,
            ))
        }
        None => Ok(None),
    }
}

pub(crate) fn parse_eq_settings_from_py(
    py: Python<'_>,
    eq_settings: &Bound<'_, PyAny>,
    sample_rate: f64,
) -> PyResult<ParsedEqSettings> {
    let has_bands = eq_settings.contains("bands")?;
    if has_bands {
        let eq_cls = py.import("mic_eq.config")?.getattr("EQSettings")?;
        let payload = PyDict::new(py);
        for key in ["schema_version", "enabled", "bands", "layers"] {
            if let Some(val) = mapping_get(eq_settings, key)? {
                payload.set_item(key, val)?;
            }
        }
        let typed = eq_cls.call_method1("from_dict", (payload,))?;
        let enabled: bool = typed.getattr("enabled")?.extract()?;
        let tone_list = typed.getattr("bands")?;
        let mut bands = [(0.0, 0.0, 0.0); NUM_BANDS];
        let mut native_tone = Vec::with_capacity(NUM_BANDS);
        let mut any_tone_dyn = false;
        let mut tone_dyn = Vec::with_capacity(NUM_BANDS);
        for (i, slot) in bands.iter_mut().enumerate().take(NUM_BANDS) {
            let b = tone_list.get_item(i)?;
            let freq: f64 = b.getattr("frequency_hz")?.extract()?;
            let gain: f64 = b.getattr("gain_db")?.extract()?;
            let q: f64 = b.getattr("q")?.extract()?;
            *slot = (freq, gain, q);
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
        let corr_attr = typed.getattr("correction_bands")?;
        let correction_bands = if corr_attr.is_truthy()? {
            let mut native_corr = Vec::with_capacity(NUM_BANDS);
            let mut any_corr_dyn = false;
            let mut corr_dyn = Vec::with_capacity(NUM_BANDS);
            for i in 0..NUM_BANDS {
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
        Ok(ParsedEqSettings {
            enabled,
            bands,
            correction_bands,
            tone_bands: Some(std::array::from_fn(|i| tone_configs[i])),
        })
    } else {
        let (vec_bands, enabled) = super::headroom::band_array_eq_inputs(eq_settings)?;
        if vec_bands.len() < NUM_BANDS {
            return Err(PyValueError::new_err(format!(
                "expected {NUM_BANDS} EQ bands, got {}",
                vec_bands.len()
            )));
        }
        Ok(ParsedEqSettings {
            enabled,
            bands: std::array::from_fn(|i| vec_bands[i]),
            correction_bands: None,
            tone_bands: None,
        })
    }
}

pub(crate) fn parse_deesser_from_py(obj: &Bound<'_, PyAny>) -> PyResult<DeesserConfig> {
    let d = DeesserConfig::default();
    Ok(DeesserConfig {
        enabled: py_map_bool(obj, "enabled", d.enabled)?,
        auto_enabled: py_map_bool(obj, "auto_enabled", d.auto_enabled)?,
        auto_amount: py_map_f64(obj, "auto_amount", d.auto_amount)?,
        low_cut_hz: py_map_f64(obj, "low_cut_hz", d.low_cut_hz)?,
        high_cut_hz: py_map_f64(obj, "high_cut_hz", d.high_cut_hz)?,
        threshold_db: py_map_f64(obj, "threshold_db", d.threshold_db)?,
        ratio: py_map_f64(obj, "ratio", d.ratio)?,
        attack_ms: py_map_f64(obj, "attack_ms", d.attack_ms)?,
        release_ms: py_map_f64(obj, "release_ms", d.release_ms)?,
        max_reduction_db: py_map_f64(obj, "max_reduction_db", d.max_reduction_db)?,
    })
}

pub(crate) fn parse_compressor_from_py(obj: &Bound<'_, PyAny>) -> PyResult<CompressorConfig> {
    let d = CompressorConfig::default();
    Ok(CompressorConfig {
        enabled: py_map_bool(obj, "enabled", d.enabled)?,
        threshold_db: py_map_f64(obj, "threshold_db", d.threshold_db)?,
        ratio: py_map_f64(obj, "ratio", d.ratio)?,
        attack_ms: py_map_f64(obj, "attack_ms", d.attack_ms)?,
        release_ms: py_map_f64(obj, "release_ms", d.release_ms)?,
        makeup_gain_db: py_map_f64(obj, "makeup_gain_db", d.makeup_gain_db)?,
        adaptive_release: py_map_bool(obj, "adaptive_release", d.adaptive_release)?,
        base_release_ms: py_map_f64(obj, "base_release_ms", d.base_release_ms)?,
        auto_makeup_enabled: py_map_bool(obj, "auto_makeup_enabled", d.auto_makeup_enabled)?,
        target_lufs: py_map_f64(obj, "target_lufs", d.target_lufs)?,
        noise_reference_reliability: py_map_f64(
            obj,
            "noise_reference_reliability",
            d.noise_reference_reliability,
        )?,
        sidechain_highpass_enabled: py_map_bool(
            obj,
            "sidechain_highpass_enabled",
            d.sidechain_highpass_enabled,
        )?,
        measured_short_term_lufs: py_map_f64(
            obj,
            "measured_short_term_lufs",
            d.measured_short_term_lufs,
        )?,
    })
}

pub(crate) fn parse_limiter_from_py(obj: Option<&Bound<'_, PyAny>>) -> PyResult<LimiterConfig> {
    let d = LimiterConfig::default();
    let Some(obj) = obj else {
        return Ok(d);
    };
    Ok(LimiterConfig {
        enabled: py_map_bool(obj, "enabled", d.enabled)?,
        ceiling_db: py_map_f64(obj, "ceiling_db", d.ceiling_db)?,
        release_ms: py_map_f64(obj, "release_ms", d.release_ms)?,
        careful_output_enabled: py_map_bool(
            obj,
            "careful_output_enabled",
            d.careful_output_enabled,
        )?,
    })
}

pub(crate) fn parse_warmth_from_py(obj: Option<&Bound<'_, PyAny>>) -> PyResult<WarmthConfig> {
    let d = WarmthConfig::default();
    let Some(obj) = obj else {
        return Ok(d);
    };
    Ok(WarmthConfig {
        enabled: py_map_bool(obj, "enabled", d.enabled)?,
        drive_db: py_map_f64(obj, "drive_db", d.drive_db)?,
        character: py_map_f64(obj, "character", d.character)?,
        mix: py_map_f64(obj, "mix", d.mix)?,
    })
}

fn parse_activity_from_py(
    obj: Option<&Bound<'_, PyAny>>,
) -> PyResult<Option<Vec<AutoMakeupActivityInput>>> {
    let Some(obj) = obj else {
        return Ok(None);
    };
    let rows = obj.extract::<Vec<(f64, f64, f64, f64)>>()?;
    Ok(Some(
        rows.into_iter()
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
            .collect(),
    ))
}

fn cancel_error_to_py(py: Python<'_>, err: CompressorCalError) -> PyErr {
    match err {
        CompressorCalError::Cancelled => {
            if let Ok(cls) = py
                .import("mic_eq.analysis.cancellation")
                .and_then(|m| m.getattr("AnalysisCancelled"))
            {
                return PyErr::from_value(cls.call1(("analysis cancelled",)).unwrap_or_else(
                    |_| {
                        PyRuntimeError::new_err("analysis cancelled")
                            .into_value(py)
                            .into_bound(py)
                            .into_any()
                    },
                ));
            }
            PyRuntimeError::new_err("analysis cancelled")
        }
        CompressorCalError::Message(msg) => PyRuntimeError::new_err(msg),
    }
}

fn candidate_metrics_from_py_dict(
    sim: &Bound<'_, PyAny>,
    default_ceiling_db: f64,
) -> PyResult<CandidateMetrics> {
    let backend_rust = mapping_get(sim, "simulation_backend")?
        .and_then(|v| v.extract::<String>().ok())
        .as_deref()
        == Some("rust");
    let peak = py_map_f64(sim, "compressor_gain_reduction_db", 0.0)?;
    let median = py_map_f64(sim, "compressor_gain_reduction_median_db", peak)?;
    let p95 = py_map_f64(sim, "compressor_gain_reduction_p95_db", peak)?;
    let active_ratio = py_map_f64(sim, "compressor_gain_reduction_active_ratio", 0.0)?;
    let active_output_gain_db = py_map_f64(sim, "active_output_gain_db", 0.0)?;
    let input_rms_db = py_map_f64(sim, "input_rms_db", f64::NAN)?;
    let output_rms_db = py_map_f64(sim, "output_rms_db", f64::NAN)?;
    let output_true_peak_db = py_map_f64(sim, "output_true_peak_db", 120.0)?;
    let limiter_effective_ceiling_db =
        py_map_f64(sim, "limiter_effective_ceiling_db", default_ceiling_db)?;
    let pre_limiter_true_peak_headroom_db =
        py_map_f64(sim, "pre_limiter_true_peak_headroom_db", -120.0)?;
    let limiter_gain_reduction_db = py_map_f64(sim, "limiter_gain_reduction_db", 0.0)?;
    let true_peak_limiter_gain_reduction_db =
        py_map_f64(sim, "true_peak_limiter_gain_reduction_db", 0.0)?;
    let compressor_pumping_score_db = py_map_f64(sim, "compressor_pumping_score_db", 120.0)?;
    let silence_level_delta_db = py_map_opt_f64(sim, "silence_level_delta_db")?;
    let silence_analysis_block_count = match mapping_get(sim, "silence_analysis_block_count")? {
        Some(v) => v.extract::<usize>().unwrap_or(0),
        None => 0,
    };
    let non_finite_output = py_map_bool(sim, "non_finite_output", true)?;
    Ok(CandidateMetrics {
        simulation_backend_is_rust: backend_rust,
        compressor_gain_reduction_db: peak,
        compressor_gain_reduction_median_db: median,
        compressor_gain_reduction_p95_db: p95,
        compressor_gain_reduction_active_ratio: active_ratio,
        active_output_gain_db,
        input_rms_db,
        output_rms_db,
        output_true_peak_db,
        limiter_effective_ceiling_db,
        pre_limiter_true_peak_headroom_db,
        limiter_gain_reduction_db,
        true_peak_limiter_gain_reduction_db,
        compressor_pumping_score_db,
        silence_level_delta_db,
        silence_analysis_block_count,
        non_finite_output,
    })
}

fn diagnostics_to_py_dict<'py>(
    py: Python<'py>,
    diag: &CompressorCalDiagnostics,
    input: &CompressorCalInput,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("backend", &diag.backend)?;
    d.set_item("objective", "bounded_multi_objective_compressor_search_v2")?;
    d.set_item(
        "target_p95_gain_reduction_db",
        diag.target_p95_gain_reduction_db,
    )?;
    d.set_item(
        "target_median_gain_reduction_db",
        diag.target_median_gain_reduction_db,
    )?;
    d.set_item("target_p95_tolerance_db", diag.target_p95_tolerance_db)?;
    d.set_item("target_p95_met", diag.target_p95_met)?;
    d.set_item(
        "peak_gain_reduction_cap_db",
        diag.peak_gain_reduction_cap_db,
    )?;
    d.set_item(
        "measured_p95_gain_reduction_db",
        diag.measured_p95_gain_reduction_db,
    )?;
    d.set_item(
        "measured_median_gain_reduction_db",
        diag.measured_median_gain_reduction_db,
    )?;
    d.set_item(
        "measured_peak_gain_reduction_db",
        diag.measured_peak_gain_reduction_db,
    )?;
    d.set_item("silence_level_delta_db", diag.silence_level_delta_db)?;
    d.set_item(
        "silence_analysis_block_count",
        diag.silence_analysis_block_count,
    )?;
    d.set_item("iterations", diag.iterations)?;
    d.set_item("candidate_budget", COMPRESSOR_SEARCH_BUDGET)?;

    let normalizers = PyDict::new(py);
    normalizers.set_item("loudness_error_db", NORM_LOUDNESS_ERROR_DB)?;
    normalizers.set_item("median_gr_error_db", NORM_MEDIAN_GR_ERROR_DB)?;
    normalizers.set_item("p95_gr_error_db", NORM_P95_GR_ERROR_DB)?;
    normalizers.set_item("headroom_shortfall_db", NORM_HEADROOM_SHORTFALL_DB)?;
    normalizers.set_item("pumping_score_db", NORM_PUMPING_SCORE_DB)?;
    normalizers.set_item("silence_gain_excess_db", NORM_SILENCE_GAIN_EXCESS_DB)?;
    normalizers.set_item("activity_ratio_deficit", NORM_ACTIVITY_RATIO_DEFICIT)?;
    d.set_item("objective_normalizers", normalizers)?;

    let weights = PyDict::new(py);
    weights.set_item("loudness", WEIGHT_LOUDNESS)?;
    weights.set_item("median_gr", WEIGHT_MEDIAN_GR)?;
    weights.set_item("p95_gr", WEIGHT_P95_GR)?;
    weights.set_item("headroom", WEIGHT_HEADROOM)?;
    weights.set_item("pumping", WEIGHT_PUMPING)?;
    weights.set_item("silence_gain", WEIGHT_SILENCE_GAIN)?;
    weights.set_item("activity", WEIGHT_ACTIVITY)?;
    weights.set_item("prior", WEIGHT_PRIOR)?;
    d.set_item("objective_weights", weights)?;

    d.set_item("search_runtime_ms", diag.search_runtime_ms)?;
    if diag.backend == "rust" {
        d.set_item("active_reduction_ratio", diag.active_reduction_ratio)?;
        d.set_item("peak_cap_passed", diag.peak_cap_passed)?;
        d.set_item("total_objective", diag.total_objective)?;
        d.set_item("incumbent_objective", diag.incumbent_objective)?;
        d.set_item("threshold_only_objective", diag.threshold_only_objective)?;
        d.set_item("active_output_gain_db", diag.active_output_gain_db)?;
        d.set_item(
            "compressor_pumping_score_db",
            diag.compressor_pumping_score_db,
        )?;
        d.set_item("output_true_peak_db", diag.output_true_peak_db)?;
        d.set_item("headroom_safe", diag.headroom_safe)?;
        d.set_item("limiter_gain_reduction_db", diag.limiter_gain_reduction_db)?;
        d.set_item(
            "true_peak_limiter_gain_reduction_db",
            diag.true_peak_limiter_gain_reduction_db,
        )?;
        d.set_item("auto_makeup_simulated", diag.auto_makeup_simulated)?;
        d.set_item(
            "pre_limiter_true_peak_headroom_db",
            diag.pre_limiter_true_peak_headroom_db,
        )?;
        d.set_item("candidate_count", diag.candidate_count)?;
        d.set_item("target_gain_reduction_db", input.target_p95_db)?;
        d.set_item(
            "measured_gain_reduction_db",
            diag.measured_p95_gain_reduction_db,
        )?;
        d.set_item("threshold_db", diag.threshold_db)?;
        d.set_item("ratio", diag.ratio)?;
        d.set_item("attack_ms", diag.attack_ms)?;
        d.set_item("release_ms", diag.release_ms)?;
    }
    Ok(d)
}

#[pyfunction]
#[pyo3(name = "active_l95_db")]
pub(crate) fn py_active_l95_db(
    speech_audio: &Bound<'_, PyAny>,
    sample_rate: usize,
) -> PyResult<f64> {
    catch_panic(|| {
        let audio = vec_f32_1d(speech_audio, "speech_audio")?;
        Ok(active_l95_db(&audio, sample_rate))
    })
}

#[pyfunction]
#[pyo3(name = "analytical_threshold_seed_db")]
pub(crate) fn py_analytical_threshold_seed_db(
    l95_db: f64,
    target_p95_db: f64,
    ratio: f64,
    fallback_db: f64,
) -> PyResult<f64> {
    catch_panic(|| {
        Ok(analytical_threshold_seed_db(
            l95_db,
            target_p95_db,
            ratio,
            fallback_db,
        ))
    })
}

#[pyfunction]
#[pyo3(name = "compressor_threshold_bounds")]
pub(crate) fn py_compressor_threshold_bounds() -> PyResult<(f64, f64)> {
    catch_panic(|| Ok(compressor_threshold_bounds()))
}

#[pyfunction]
#[pyo3(name = "compressor_p95_target_status")]
pub(crate) fn py_compressor_p95_target_status(
    calibration: &Bound<'_, PyAny>,
    target_p95_db: f64,
) -> PyResult<(bool, Option<String>)> {
    catch_panic(|| {
        let backend = mapping_get(calibration, "backend")?.and_then(|v| v.extract::<String>().ok());
        let measured = match mapping_get(calibration, "measured_p95_gain_reduction_db")? {
            Some(v) if !v.is_instance_of::<PyBool>() => {
                if v.is_instance_of::<PyInt>() || v.is_instance_of::<PyFloat>() {
                    Some(v.extract::<f64>()?)
                } else {
                    None
                }
            }
            _ => None,
        };
        Ok(compressor_p95_target_status(
            backend.as_deref(),
            measured,
            target_p95_db,
        ))
    })
}

#[pyfunction]
#[pyo3(
    name = "calibrate_compressor_threshold",
    signature = (
        speech_audio,
        sample_rate,
        eq_settings,
        deesser_settings,
        compressor_settings,
        target_p95_db,
        target_median_db,
        peak_cap_db,
        *,
        limiter_settings=None,
        warmth_settings=None,
        auto_makeup_activity=None,
        cancel_check=None,
        progress_callback=None,
        candidate_evaluator=None,
        workers=None
    )
)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn py_calibrate_compressor_threshold(
    py: Python<'_>,
    speech_audio: &Bound<'_, PyAny>,
    sample_rate: usize,
    eq_settings: &Bound<'_, PyAny>,
    deesser_settings: &Bound<'_, PyAny>,
    compressor_settings: &Bound<'_, PyAny>,
    target_p95_db: f64,
    target_median_db: f64,
    peak_cap_db: f64,
    limiter_settings: Option<&Bound<'_, PyAny>>,
    warmth_settings: Option<&Bound<'_, PyAny>>,
    auto_makeup_activity: Option<&Bound<'_, PyAny>>,
    cancel_check: Option<&Bound<'_, PyAny>>,
    progress_callback: Option<&Bound<'_, PyAny>>,
    candidate_evaluator: Option<&Bound<'_, PyAny>>,
    workers: Option<usize>,
) -> PyResult<(Py<PyDict>, Py<PyDict>)> {
    catch_panic(|| {
        let speech_vec = vec_f32_1d(speech_audio, "speech_audio")?;
        let limiter_cfg = parse_limiter_from_py(limiter_settings)?;
        let warmth_cfg = parse_warmth_from_py(warmth_settings)?;
        let deesser_cfg = parse_deesser_from_py(deesser_settings)?;
        let comp_cfg = parse_compressor_from_py(compressor_settings)?;
        let effective_workers = workers.unwrap_or_else(analysis_workers).max(1);

        let check_cancel_py = || -> Result<bool, PyErr> {
            if let Some(cb) = cancel_check {
                Ok(cb.call0()?.is_truthy()?)
            } else {
                Ok(false)
            }
        };

        let result = if let Some(evaluator) = candidate_evaluator {
            let parsed_eq = ParsedEqSettings {
                enabled: true,
                bands: std::array::from_fn(|index| {
                    let d = EqBandConfig::default_for_index(index);
                    (d.frequency_hz, d.gain_db, d.q)
                }),
                correction_bands: None,
                tone_bands: None,
            };
            let input = CompressorCalInput {
                eq_enabled: parsed_eq.enabled,
                bands: parsed_eq.bands,
                correction_bands: parsed_eq.correction_bands,
                tone_bands: parsed_eq.tone_bands,
                deesser: deesser_cfg,
                compressor: comp_cfg,
                target_p95_db,
                target_median_db,
                peak_cap_db,
                limiter: limiter_cfg,
                warmth: warmth_cfg,
                auto_makeup_activity: None,
                workers: effective_workers,
            };
            let (lo, hi) = compressor_threshold_bounds();
            let inc_t = super::clamp(input.compressor.threshold_db, lo, hi);
            let mut cancel_err: Option<PyErr> = None;
            let mut eval_err: Option<PyErr> = None;
            let res = run_search_with_evaluator(
                &speech_vec,
                sample_rate,
                &input,
                || match check_cancel_py() {
                    Ok(flag) => flag,
                    Err(e) => {
                        cancel_err = Some(e);
                        true
                    }
                },
                |count| {
                    if let Some(cb) = progress_callback {
                        let pct = 60 + (30 * count / COMPRESSOR_SEARCH_BUDGET) as i64;
                        let _ = cb.call1((
                            format!("Calibrating compression ({count} candidates checked)..."),
                            pct,
                        ));
                    }
                },
                |chunk, ratio, attack_ms, release_ms, include_warmth| {
                    let mut batch_out = Vec::with_capacity(chunk.len());
                    for &(key, raw_t) in chunk {
                        match check_cancel_py() {
                            Ok(true) => return Err(CompressorCalError::Cancelled),
                            Ok(false) => {}
                            Err(e) => {
                                eval_err = Some(e);
                                return Err(CompressorCalError::Message(
                                    "cancel_check failed".to_string(),
                                ));
                            }
                        }
                        let t = super::clamp(
                            raw_t,
                            COMPRESSOR_THRESHOLD_BOUNDS.0,
                            COMPRESSOR_THRESHOLD_BOUNDS.1,
                        );
                        let sim_res =
                            evaluator.call1((t, ratio, attack_ms, release_ms, include_warmth));
                        let sim_obj = match sim_res {
                            Ok(o) => o,
                            Err(e) => {
                                eval_err = Some(e);
                                return Err(CompressorCalError::Message(
                                    "candidate evaluator failed".to_string(),
                                ));
                            }
                        };
                        let metrics = match candidate_metrics_from_py_dict(
                            &sim_obj,
                            input.limiter.ceiling_db,
                        ) {
                            Ok(m) => m,
                            Err(e) => {
                                eval_err = Some(e);
                                return Err(CompressorCalError::Message(
                                    "invalid candidate metrics".to_string(),
                                ));
                            }
                        };
                        let score = score_candidate(
                            &metrics,
                            t,
                            inc_t,
                            input.compressor.target_lufs,
                            input.compressor.measured_short_term_lufs,
                            input.target_median_db,
                            input.target_p95_db,
                            input.peak_cap_db,
                        );
                        batch_out.push((
                            key,
                            EvaluatedCandidate {
                                score,
                                metrics,
                                threshold_db: t,
                                ratio,
                                attack_ms,
                                release_ms,
                            },
                        ));
                    }
                    Ok(batch_out)
                },
            );
            if let Some(e) = cancel_err.or(eval_err) {
                return Err(e);
            }
            let r = res.map_err(|e| cancel_error_to_py(py, e))?;
            (r, input)
        } else {
            let parsed_eq = parse_eq_settings_from_py(py, eq_settings, sample_rate as f64)?;
            let activity = parse_activity_from_py(auto_makeup_activity)?;
            let input = CompressorCalInput {
                eq_enabled: parsed_eq.enabled,
                bands: parsed_eq.bands,
                correction_bands: parsed_eq.correction_bands,
                tone_bands: parsed_eq.tone_bands,
                deesser: deesser_cfg,
                compressor: comp_cfg,
                target_p95_db,
                target_median_db,
                peak_cap_db,
                limiter: limiter_cfg,
                warmth: warmth_cfg,
                auto_makeup_activity: activity,
                workers: effective_workers,
            };
            let res = if cancel_check.is_none() && progress_callback.is_none() {
                py.detach(|| {
                    calibrate_compressor_threshold(&speech_vec, sample_rate, &input, None, None)
                })
            } else {
                let (lo, hi) = compressor_threshold_bounds();
                let inc_t = super::clamp(input.compressor.threshold_db, lo, hi);
                let inc_r = super::clamp(
                    input.compressor.ratio,
                    COMPRESSOR_RATIO_BOUNDS.0,
                    COMPRESSOR_RATIO_BOUNDS.1,
                );
                let inc_a = super::clamp(
                    input.compressor.attack_ms,
                    COMPRESSOR_ATTACK_BOUNDS_MS.0,
                    COMPRESSOR_ATTACK_BOUNDS_MS.1,
                );
                let inc_rel = super::clamp(
                    input.compressor.release_ms,
                    COMPRESSOR_RELEASE_BOUNDS_MS.0,
                    COMPRESSOR_RELEASE_BOUNDS_MS.1,
                );
                let mut evaluated: BTreeMap<i64, EvaluatedCandidate> = BTreeMap::new();
                let started = Instant::now();
                let input_ref: &CompressorCalInput = &input;
                let mut pre_storage = None;
                let pre_input = py.detach(|| {
                    prepare_prerendered_search_input(
                        &speech_vec,
                        sample_rate,
                        input_ref,
                        &mut pre_storage,
                    )
                });
                let pre_ref: &PreRenderedSearchInput<'_> = &pre_input;

                let run_batch = |evaluated: &mut BTreeMap<i64, EvaluatedCandidate>,
                                 thresholds: &[f64]|
                 -> PyResult<()> {
                    let items = pending_thresholds(evaluated, thresholds);
                    for chunk in items.chunks(effective_workers) {
                        if check_cancel_py()? {
                            return Err(cancel_error_to_py(py, CompressorCalError::Cancelled));
                        }
                        let chunk_vec = chunk.to_vec();
                        let results = py.detach(|| {
                            if chunk_vec.len() <= 1 || effective_workers <= 1 {
                                chunk_vec
                                    .iter()
                                    .copied()
                                    .map(|(key, raw_t)| {
                                        let t = super::clamp(
                                            raw_t,
                                            COMPRESSOR_THRESHOLD_BOUNDS.0,
                                            COMPRESSOR_THRESHOLD_BOUNDS.1,
                                        );
                                        let metrics = run_native_metrics_with_prerender(
                                            pre_ref,
                                            sample_rate,
                                            input_ref,
                                            t,
                                            inc_r,
                                            inc_a,
                                            inc_rel,
                                            true,
                                        )?;
                                        let score = score_candidate(
                                            &metrics,
                                            t,
                                            inc_t,
                                            input_ref.compressor.target_lufs,
                                            input_ref.compressor.measured_short_term_lufs,
                                            input_ref.target_median_db,
                                            input_ref.target_p95_db,
                                            input_ref.peak_cap_db,
                                        );
                                        Ok::<_, String>((
                                            key,
                                            EvaluatedCandidate {
                                                score,
                                                metrics,
                                                threshold_db: t,
                                                ratio: inc_r,
                                                attack_ms: inc_a,
                                                release_ms: inc_rel,
                                            },
                                        ))
                                    })
                                    .collect::<Vec<_>>()
                            } else {
                                std::thread::scope(|scope| {
                                    let handles: Vec<_> = chunk_vec
                                        .iter()
                                        .copied()
                                        .map(|(key, raw_t)| {
                                            scope.spawn(move || {
                                                let t = super::clamp(
                                                    raw_t,
                                                    COMPRESSOR_THRESHOLD_BOUNDS.0,
                                                    COMPRESSOR_THRESHOLD_BOUNDS.1,
                                                );
                                                let metrics = run_native_metrics_with_prerender(
                                                    pre_ref,
                                                    sample_rate,
                                                    input_ref,
                                                    t,
                                                    inc_r,
                                                    inc_a,
                                                    inc_rel,
                                                    true,
                                                )?;
                                                let score = score_candidate(
                                                    &metrics,
                                                    t,
                                                    inc_t,
                                                    input_ref.compressor.target_lufs,
                                                    input_ref.compressor.measured_short_term_lufs,
                                                    input_ref.target_median_db,
                                                    input_ref.target_p95_db,
                                                    input_ref.peak_cap_db,
                                                );
                                                Ok::<_, String>((
                                                    key,
                                                    EvaluatedCandidate {
                                                        score,
                                                        metrics,
                                                        threshold_db: t,
                                                        ratio: inc_r,
                                                        attack_ms: inc_a,
                                                        release_ms: inc_rel,
                                                    },
                                                ))
                                            })
                                        })
                                        .collect();
                                    handles
                                        .into_iter()
                                        .map(|h| {
                                            h.join().unwrap_or_else(|_| {
                                                Err("worker thread panicked".to_string())
                                            })
                                        })
                                        .collect()
                                })
                            }
                        });
                        for item in results {
                            let (key, candidate) = item.map_err(PyRuntimeError::new_err)?;
                            evaluated.insert(key, candidate);
                            if let Some(cb) = progress_callback {
                                let count = evaluated.len();
                                let pct = 60 + (30 * count / COMPRESSOR_SEARCH_BUDGET) as i64;
                                cb.call1((
                                    format!(
                                        "Calibrating compression ({count} candidates checked)..."
                                    ),
                                    pct,
                                ))?;
                            }
                        }
                    }
                    Ok(())
                };

                if check_cancel_py()? {
                    return Err(cancel_error_to_py(py, CompressorCalError::Cancelled));
                }
                let coarse = coarse_thresholds(
                    &speech_vec,
                    sample_rate,
                    inc_t,
                    input.target_p95_db,
                    input.compressor.ratio,
                );
                run_batch(&mut evaluated, &coarse)?;
                if best_candidate(&evaluated).is_none() {
                    let fallback: Vec<f64> =
                        (0..17).map(|i| lo + (hi - lo) * i as f64 / 16.0).collect();
                    run_batch(&mut evaluated, &fallback)?;
                }
                let max_evals = COMPRESSOR_REFINED_EVAL_BUDGET.max(evaluated.len());
                for _ in 0..6 {
                    let Some(probes) = next_bisection_probes(&evaluated, lo, hi, max_evals) else {
                        break;
                    };
                    let before = evaluated.len();
                    run_batch(&mut evaluated, &probes)?;
                    if evaluated.len() == before {
                        break;
                    }
                }
                let finished = if let Some(chosen) = best_candidate(&evaluated).cloned() {
                    if check_cancel_py()? {
                        return Err(cancel_error_to_py(py, CompressorCalError::Cancelled));
                    }
                    let winner = py
                        .detach(|| {
                            run_native_metrics(
                                &speech_vec,
                                sample_rate,
                                &input,
                                chosen.threshold_db,
                                chosen.ratio,
                                chosen.attack_ms,
                                chosen.release_ms,
                                false,
                            )
                        })
                        .map_err(PyRuntimeError::new_err)?;
                    build_finished_result(&input, &evaluated, inc_t, Some(winner), started)
                } else {
                    build_finished_result(&input, &evaluated, inc_t, None, started)
                };
                Ok(finished)
            };
            let r = res.map_err(|e| cancel_error_to_py(py, e))?;
            (r, input)
        };

        let (cal_result, input) = result;
        let out_comp = PyDict::new(py);
        if compressor_settings.is_instance(&py.import("collections.abc")?.getattr("Mapping")?)? {
            let items = compressor_settings.call_method0("items")?;
            for item in items.try_iter()? {
                let (k, v): (Bound<'_, PyAny>, Bound<'_, PyAny>) = item?.extract()?;
                out_comp.set_item(k, v)?;
            }
        }
        out_comp.set_item("threshold_db", cal_result.threshold_db)?;
        out_comp.set_item("ratio", cal_result.ratio)?;
        out_comp.set_item("attack_ms", cal_result.attack_ms)?;
        out_comp.set_item("release_ms", cal_result.release_ms)?;

        let out_diag = diagnostics_to_py_dict(py, &cal_result.diagnostics, &input)?;
        Ok((out_comp.unbind(), out_diag.unbind()))
    })
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("COMPRESSOR_SEARCH_BUDGET", COMPRESSOR_SEARCH_BUDGET)?;
    m.add(
        "COMPRESSOR_REFINED_EVAL_BUDGET",
        COMPRESSOR_REFINED_EVAL_BUDGET,
    )?;
    m.add(
        "COMPRESSOR_P95_TARGET_TOLERANCE_DB",
        COMPRESSOR_P95_TARGET_TOLERANCE_DB,
    )?;
    m.add_function(wrap_pyfunction!(py_active_l95_db, m)?)?;
    m.add_function(wrap_pyfunction!(py_analytical_threshold_seed_db, m)?)?;
    m.add_function(wrap_pyfunction!(py_compressor_threshold_bounds, m)?)?;
    m.add_function(wrap_pyfunction!(py_compressor_p95_target_status, m)?)?;
    m.add_function(wrap_pyfunction!(py_calibrate_compressor_threshold, m)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn analytical_seed_matches_formula_and_fallbacks() {
        let seed = analytical_threshold_seed_db(-20.0, 4.0, 5.0, -18.0);
        assert!((seed - (-25.0)).abs() < 1e-12);
        assert_eq!(analytical_threshold_seed_db(-20.0, 4.0, 1.0, -18.0), -18.0);
        assert_eq!(
            analytical_threshold_seed_db(f64::NAN, 4.0, 4.0, -18.0),
            -18.0
        );
        assert_eq!(analytical_threshold_seed_db(-80.0, 10.0, 2.0, -18.0), -55.0);
    }

    #[test]
    fn p95_target_status_formats_exact_messages() {
        assert_eq!(
            compressor_p95_target_status(Some("rust"), Some(3.5), 3.5),
            (true, None)
        );
        assert_eq!(
            compressor_p95_target_status(Some("rust"), Some(4.25), 3.5),
            (true, None)
        );
        let (met, msg) = compressor_p95_target_status(Some("rust"), Some(2.7), 3.5);
        assert!(!met);
        assert_eq!(
            msg.as_deref(),
            Some(
                "compressor p95 gain reduction target missed: \
                 measured 2.70 dB, target 3.50 dB (±0.75 dB)"
            )
        );
        let (met_u, msg_u) = compressor_p95_target_status(Some("unavailable"), Some(3.5), 3.5);
        assert!(!met_u);
        assert_eq!(
            msg_u.as_deref(),
            Some("compressor p95 gain reduction target is unavailable")
        );
    }

    #[test]
    fn active_l95_db_handles_empty_short_and_speech_like_signals() {
        assert_eq!(active_l95_db(&[], 48_000), -20.0);
        let short = vec![0.1_f32; 100];
        let short_db = active_l95_db(&short, 48_000);
        assert!((short_db - (-20.0)).abs() < 1e-4);

        let sr = 48_000usize;
        let speech: Vec<f32> = (0..sr)
            .map(|i| {
                let t = i as f64 / sr as f64;
                let env = 0.5 + 0.5 * (std::f64::consts::TAU * 3.0 * t).sin();
                (0.2 * env * (std::f64::consts::TAU * 180.0 * t).sin()) as f32
            })
            .collect();
        let l95 = active_l95_db(&speech, sr);
        assert!(l95 > -25.0 && l95 < -14.0, "unexpected l95={l95}");
    }

    #[test]
    fn native_calibrate_compressor_threshold_converges_on_synthetic_speech() {
        let sr = 48_000usize;
        let speech: Vec<f32> = (0..sr)
            .map(|i| {
                let t = i as f64 / sr as f64;
                let env = 0.5 + 0.5 * (std::f64::consts::TAU * 3.0 * t).sin();
                (0.2 * env * (std::f64::consts::TAU * 180.0 * t).sin()) as f32
            })
            .collect();
        let input = CompressorCalInput {
            eq_enabled: true,
            bands: std::array::from_fn(|index| {
                let d = EqBandConfig::default_for_index(index);
                (d.frequency_hz, d.gain_db, d.q)
            }),
            correction_bands: None,
            tone_bands: None,
            deesser: DeesserConfig::default(),
            compressor: CompressorConfig::default(),
            target_p95_db: 3.5,
            target_median_db: 1.4,
            peak_cap_db: 8.0,
            limiter: LimiterConfig::default(),
            warmth: WarmthConfig::default(),
            auto_makeup_activity: None,
            workers: 2,
        };
        let result = calibrate_compressor_threshold(&speech, sr, &input, None, None)
            .expect("calibration succeeds");
        assert_eq!(result.diagnostics.backend, "rust");
        assert!(result.diagnostics.iterations >= 10);
        assert!(result.diagnostics.iterations <= COMPRESSOR_REFINED_EVAL_BUDGET + 1);
        assert!(result.threshold_db.is_finite());
        assert_eq!(result.ratio, input.compressor.ratio);
        assert_eq!(result.attack_ms, input.compressor.attack_ms);
        assert_eq!(result.release_ms, input.compressor.release_ms);
        assert!(result.diagnostics.measured_p95_gain_reduction_db.is_some());
        assert!(result.diagnostics.headroom_safe.unwrap_or(false));
    }

    #[test]
    fn native_calibrate_respects_cancellation_flag() {
        let speech = vec![0.1_f32; 4800];
        let input = CompressorCalInput {
            eq_enabled: true,
            bands: std::array::from_fn(|index| {
                let d = EqBandConfig::default_for_index(index);
                (d.frequency_hz, d.gain_db, d.q)
            }),
            correction_bands: None,
            tone_bands: None,
            deesser: DeesserConfig::default(),
            compressor: CompressorConfig::default(),
            target_p95_db: 3.5,
            target_median_db: 1.4,
            peak_cap_db: 8.0,
            limiter: LimiterConfig::default(),
            warmth: WarmthConfig::default(),
            auto_makeup_activity: None,
            workers: 2,
        };
        let cancel = AtomicBool::new(true);
        let err = calibrate_compressor_threshold(&speech, 48_000, &input, Some(&cancel), None)
            .expect_err("should cancel");
        assert_eq!(err, CompressorCalError::Cancelled);
    }
}
