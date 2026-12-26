//! Bounded joint tuning for noise suppression and gating running natively in Rust.
//!
//! Replaces the Python search loop, render cache, scoring, and
//! `ThreadPoolExecutor` orchestration in `mic_eq.analysis.joint_tuning`.
//! When invoked from Rust or from Python without monkeypatched hooks, every
//! candidate runs directly against `run_simulate_gate_suppressor_order` and
//! `run_simulate_auto_eq_chain` across `std::thread::scope` with zero Python
//! dict marshaling per candidate and full-wet render reuse.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PyFloat, PyList};

use super::compressor_cal::{
    analysis_workers, parse_compressor_from_py, parse_deesser_from_py, parse_eq_settings_from_py,
    parse_limiter_from_py, py_map_bool, py_map_f64, py_map_opt_f64, CompressorConfig,
    DeesserConfig, LimiterConfig,
};
use super::spectral_ops::{np_median, VAD_SPEECH_EVIDENCE_THRESHOLD};
use crate::audio::processor::python_api::{run_simulate_auto_eq_chain, OfflineChainParams};
#[cfg(feature = "vad")]
use crate::audio::processor::python_api::{
    run_simulate_gate_suppressor_order, GateSuppressorOrderParams,
};
use crate::catch_panic;
use crate::config_ranges as defaults;
use crate::dsp::eq::{EqBandConfig, NUM_BANDS};
use crate::dsp::noise_suppressor::NoiseModel;
use crate::dsp::AutoMakeupActivityInput;
use crate::py_buffer::{extract_f32_flat, extract_f64_flat, to_py_f32_array, vec_f32_1d};

pub const SIMULATION_RATE: usize = 48_000;
pub const FRAME_SAMPLES: usize = 480;
pub const MIN_SPEECH_RETAINED: f64 = 0.72;
pub const MAX_FALSE_CLOSURE: f64 = 0.08;
pub const MIN_TAIL_RETAINED: f64 = 0.45;
pub const MIN_NOISE_ATTENUATION_DB: f64 = 2.0;
pub const MAX_CHATTER_EVENTS: f64 = 8.0;
pub const MAX_RUNTIME_FACTOR: f64 = 1.0;
pub const IMPROVEMENT_MARGIN: f64 = 0.03;
pub const MAX_CANDIDATES_PER_MODEL: usize = 10;
pub const SUPPORTED_NOISE_MODELS: [&str; 3] = ["rnnoise", "deepfilter-ll", "deepfilter"];
pub const DEEPFILTER_MODELS: [&str; 2] = ["deepfilter-ll", "deepfilter"];
pub const DEEPFILTER_SELECTION_POLICY: &str = "retain_deepfilter_family_v1";
pub const DEFAULT_MAX_SUPPRESSOR_LATENCY_MS: f64 = 35.0;
pub const MAX_CONFIGURED_SUPPRESSOR_LATENCY_MS: f64 = 100.0;
pub const POST_SPEECH_NOISE_SETTLE_SAMPLES: usize = 28_800; // 600 ms at 48 kHz
pub const MAX_POST_SPEECH_NOISE_INCREASE_DB: f64 = 1.0;

const LATENCY_TRADEOFF_NOTE: &str =
    "RNNoise and DeepFilterNet LL target 10 ms; standard DeepFilterNet \
     target is 30 ms and is accepted only within the configured bound";
const EVIDENCE_SCOPE: &str = "joint_noise_speech_gate_suppressor_downstream_compressor_bypassed";
const SELECTION_SPLIT_NOTE: &str =
    "first complete capture half selects candidates; second complete half \
     is the narrow holdout, with the training noise floor retained";
const OBJECTIVE_ID: &str = "speech_retention_noise_reduction_safety_v2";

const DELTAS: [(f64, f64, f64); 9] = [
    (0.0, 0.0, 0.0),
    (-0.25, -3.0, 0.0),
    (-0.25, 3.0, 0.0),
    (0.15, -3.0, 0.0),
    (0.15, 3.0, 0.0),
    (0.0, -3.0, -35.0),
    (0.0, 3.0, 35.0),
    (0.0, 0.0, -70.0),
    (0.0, 0.0, 70.0),
];

/// Error returned by [`tune_gate_suppression_dynamics`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum JointTuningError {
    /// Cooperative cancellation was requested.
    Cancelled,
    /// Invalid sample rate or latency bound.
    Value(String),
    /// Unexpected internal error.
    Runtime(String),
}

impl std::fmt::Display for JointTuningError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Cancelled => f.write_str("analysis cancelled"),
            Self::Value(msg) | Self::Runtime(msg) => f.write_str(msg),
        }
    }
}

/// Gate parameters read/written by joint tuning.
#[derive(Debug, Clone, PartialEq)]
pub struct GateConfig {
    pub enabled: bool,
    pub threshold_db: f64,
    pub range_db: f64,
    pub attack_ms: f64,
    pub release_ms: f64,
    pub gate_mode: i64,
    pub vad_threshold: f64,
    pub vad_hold_time_ms: f64,
    pub vad_pre_gain: f64,
    pub auto_threshold_enabled: bool,
    pub gate_margin_db: f64,
}

impl Default for GateConfig {
    fn default() -> Self {
        Self {
            enabled: defaults::GATE_ENABLED_DEFAULT,
            threshold_db: defaults::GATE_THRESHOLD_DEFAULT_DB,
            range_db: defaults::GATE_RANGE_DEFAULT_DB,
            attack_ms: defaults::GATE_ATTACK_DEFAULT_MS,
            release_ms: defaults::GATE_RELEASE_DEFAULT_MS,
            gate_mode: i64::from(defaults::GATE_MODE_DEFAULT),
            vad_threshold: defaults::VAD_THRESHOLD_DEFAULT,
            vad_hold_time_ms: defaults::VAD_HOLD_DEFAULT_MS,
            vad_pre_gain: defaults::VAD_PRE_GAIN_DEFAULT,
            auto_threshold_enabled: defaults::GATE_AUTO_THRESHOLD_DEFAULT,
            gate_margin_db: defaults::GATE_MARGIN_DEFAULT_DB,
        }
    }
}

/// Flattened gate settings passed to the offline gate/suppressor simulator.
#[derive(Debug, Clone, PartialEq)]
pub struct SimulatorGateSettings {
    pub gate_enabled: bool,
    pub gate_vad_threshold: f64,
    pub gate_vad_hold_time_ms: f64,
    pub gate_vad_pre_gain: f64,
    pub gate_auto_threshold_enabled: bool,
    pub gate_margin_db: f64,
    pub gate_threshold_db: f64,
    pub gate_attack_ms: f64,
    pub gate_release_ms: f64,
    pub gate_range_db: f64,
    pub gate_mode: i64,
}

impl SimulatorGateSettings {
    fn identity_key(&self) -> String {
        format!(
            "{}:{:.12}:{:.12}:{:.12}:{}:{:.12}:{:.12}:{:.12}:{:.12}:{:.12}:{}",
            self.gate_enabled,
            self.gate_vad_threshold,
            self.gate_vad_hold_time_ms,
            self.gate_vad_pre_gain,
            self.gate_auto_threshold_enabled,
            self.gate_margin_db,
            self.gate_threshold_db,
            self.gate_attack_ms,
            self.gate_release_ms,
            self.gate_range_db,
            self.gate_mode,
        )
    }
}

/// Suppressor configuration preserved or selected by joint tuning.
#[derive(Debug, Clone, PartialEq)]
pub struct SuppressorConfig {
    pub enabled: bool,
    pub strength: f64,
    pub model: String,
    pub auto_tuned: bool,
}

/// Policy metadata describing which suppressor models are eligible.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelSelectionPolicy {
    pub id: &'static str,
    pub incumbent_model: String,
    pub candidate_models: Vec<String>,
    pub excluded_models: Vec<String>,
    pub reason: &'static str,
}

/// Per-model availability and scoring summary.
#[derive(Debug, Clone, PartialEq)]
pub struct ModelEvaluation {
    pub model: String,
    pub status: String,
    pub candidate_count: usize,
    pub passing_candidate_count: usize,
    pub best_score: Option<f64>,
    pub best_latency_ms: Option<f64>,
    pub reason: Option<String>,
}

/// Metrics computed for one candidate gate/suppressor configuration.
#[derive(Debug, Clone, PartialEq)]
pub struct CandidateMetrics {
    pub speech_retained_ratio: f64,
    pub false_closure_rate: f64,
    pub tail_retained_ratio: f64,
    pub noise_attenuation_db: f64,
    pub post_speech_noise_db: f64,
    pub post_speech_noise_frame_count: f64,
    pub continuous_vad_available: f64,
    pub chatter_events: f64,
    pub compressor_p95_db: f64,
    pub compressor_median_db: f64,
    pub compressor_peak_db: f64,
    pub compressor_pumping_db: f64,
    pub compressor_target_p95_db: f64,
    pub compressor_peak_cap_db: f64,
    pub output_true_peak_db: f64,
    pub limiter_ceiling_db: f64,
    pub pre_limiter_headroom_db: f64,
    pub non_finite_output: f64,
    pub runtime_factor: f64,
    pub suppressor_latency_samples: f64,
    pub suppressor_latency_ms: f64,
    pub max_suppressor_latency_ms: f64,
}

/// One evaluated candidate in [`JointTuningResult`].
#[derive(Debug, Clone, PartialEq)]
pub struct EvaluatedJointCandidate {
    pub model: String,
    pub gate: GateConfig,
    pub suppressor_strength: f64,
    pub simulator_gate: SimulatorGateSettings,
    pub metrics: CandidateMetrics,
    pub gates: BTreeMap<String, bool>,
    pub score: f64,
    pub passes: bool,
    pub is_incumbent: bool,
}

/// Pure-Rust input configuration for [`tune_gate_suppression_dynamics`].
#[derive(Debug, Clone)]
pub struct JointTuningInput {
    pub sample_rate: usize,
    pub base_gate: GateConfig,
    pub incumbent_gate: GateConfig,
    pub incumbent_suppressor: SuppressorConfig,
    pub requested_model: String,
    pub requested_strength: f64,
    pub compressor_target_p95_db: f64,
    pub compressor_peak_cap_db: f64,
    pub eq_enabled: bool,
    pub bands: [(f64, f64, f64); NUM_BANDS],
    pub correction_bands: Option<[EqBandConfig; NUM_BANDS]>,
    pub tone_bands: Option<[EqBandConfig; NUM_BANDS]>,
    pub deesser: DeesserConfig,
    pub compressor: CompressorConfig,
    pub limiter: LimiterConfig,
    pub noise_floor_db: Option<f64>,
    pub max_suppressor_latency_ms: f64,
    pub withheld_for: Option<String>,
    pub workers: usize,
    pub model_order_override: Option<Vec<String>>,
    pub suppressor_latencies_ms: Option<BTreeMap<String, f64>>,
}

/// Complete output of [`tune_gate_suppression_dynamics`].
#[derive(Debug, Clone)]
pub struct JointTuningResult {
    pub status: String,
    pub decision: String,
    pub apply_recommended: bool,
    pub withheld_for: Option<String>,
    pub holdout_passed: Option<bool>,
    pub holdout_evaluated: Option<bool>,
    pub holdout_gates: BTreeMap<String, bool>,
    pub evidence_scope: Option<&'static str>,
    pub selection_split: Option<&'static str>,
    pub training_frame_count: Option<usize>,
    pub holdout_frame_count: Option<usize>,
    pub objective: Option<&'static str>,
    pub reason: Option<String>,
    pub reasons: Vec<String>,
    pub candidate_count: usize,
    pub selected_candidate: Option<EvaluatedJointCandidate>,
    pub suppressor_settings: Option<SuppressorConfig>,
    pub gate_settings: Option<GateConfig>,
    pub runtime_ms: f64,
    pub noise_floor_db: Option<f64>,
    pub noise_floor_source: Option<&'static str>,
    pub gates: BTreeMap<String, bool>,
    pub model_evaluations: Vec<ModelEvaluation>,
    pub model_selection_policy: Option<ModelSelectionPolicy>,
    pub max_suppressor_latency_ms: f64,
    pub candidates: Vec<EvaluatedJointCandidate>,
    pub failure_reasons: Vec<String>,
}

/// Cached full-wet suppressor render shared across candidates with identical inputs.
#[derive(Clone)]
struct RenderedSuppressor {
    output_audio: Vec<f32>,
    dry_audio: Arc<Vec<f32>>,
    auto_makeup_activity: Vec<AutoMakeupActivityInput>,
    suppressor_latency_samples: usize,
    gate_chatter_event_count: f64,
    runtime_ms: f64,
}

#[derive(Hash, PartialEq, Eq, Clone)]
struct RenderCacheKey {
    capture_name: String,
    audio_id: u64,
    probs_id: u64,
    model: String,
    settings_key: String,
    vad_available: bool,
}

#[derive(Hash, PartialEq, Eq, Clone)]
struct DryCacheKey {
    capture_name: String,
    audio_id: u64,
    probs_id: u64,
    settings_key: String,
    vad_available: bool,
}

#[derive(Default)]
struct RenderSlot {
    lock: Mutex<()>,
    result: Mutex<Option<RenderedSuppressor>>,
}

#[derive(Clone)]
struct DownstreamMetrics {
    compressor_p95_db: f64,
    compressor_median_db: f64,
    compressor_peak_db: f64,
    compressor_pumping_db: f64,
    output_true_peak_db: f64,
    limiter_ceiling_db: f64,
    pre_limiter_headroom_db: f64,
    non_finite_output: bool,
    candidate_runtime_ms: f64,
}

#[derive(Clone)]
struct DetectorEvidence {
    speech_probs: Vec<f32>,
    noise_probs: Vec<f32>,
    speech_vad_available: bool,
    noise_vad_available: bool,
}

#[derive(Clone)]
struct CandidateSpec {
    base_gate: GateConfig,
    requested_strength: f64,
    threshold_delta: f64,
    release_delta: f64,
    is_incumbent: bool,
}

#[derive(Debug, Clone, PartialEq)]
struct JoinedCapture {
    audio: Vec<f32>,
    probabilities: Vec<f32>,
    noise_start: usize,
}

// ---------------------------------------------------------------------------
// Math & utility helpers
// ---------------------------------------------------------------------------

#[inline]
pub fn db(value: f64) -> f64 {
    20.0 * value.max(1.0e-12).log10()
}

pub fn rms(audio: &[f32]) -> f64 {
    if audio.is_empty() {
        return 0.0;
    }
    let sum_sq: f64 = audio
        .iter()
        .map(|&s| {
            let v = f64::from(s);
            v * v
        })
        .sum();
    (sum_sq / audio.len() as f64).sqrt()
}

pub fn frame_rms(audio: &[f32]) -> Vec<f64> {
    if audio.is_empty() {
        return Vec::new();
    }
    audio.chunks(FRAME_SAMPLES).map(rms).collect()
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

/// Resample `audio` to [`SIMULATION_RATE`] (48 kHz) in pure Rust.
pub fn to_simulation_rate(audio: &[f32], sample_rate: usize) -> Result<Vec<f32>, String> {
    if sample_rate == SIMULATION_RATE {
        return Ok(audio.to_vec());
    }
    let (up, down) =
        super::reduced_rates(SIMULATION_RATE, sample_rate).map_err(|e| e.to_string())?;
    let taps = kaiser_sinc_taps(up, down);
    let widened: Vec<f64> = audio.iter().copied().map(f64::from).collect();
    let resampled = super::resample_poly(&widened, up, down, &taps).map_err(|e| e.to_string())?;
    Ok(resampled.into_iter().map(|s| s as f32).collect())
}

pub fn align_probabilities(probabilities: Option<&[f64]>, target_sample_count: usize) -> Vec<f32> {
    let target_count = target_sample_count.div_ceil(FRAME_SAMPLES).max(1);
    let Some(values) = probabilities else {
        return vec![0.0; target_count];
    };
    if values.is_empty() || values.iter().any(|v| !v.is_finite()) {
        return vec![0.0; target_count];
    }
    let positions: Vec<i64> = (0..target_count)
        .map(|i| (i as i64) * FRAME_SAMPLES as i64)
        .collect();
    super::map_causal_vad_probabilities::<()>(values, &positions, || Ok(SIMULATION_RATE as i64))
        .ok()
        .flatten()
        .unwrap_or_else(|| vec![0.0; target_count])
}

pub fn energy_probabilities(audio: &[f32], noise_floor_db: f64) -> Vec<f32> {
    let frames = frame_rms(audio);
    if frames.is_empty() {
        return vec![0.0];
    }
    frames
        .into_iter()
        .map(|v| super::clamp((db(v) - noise_floor_db - 4.0) / 18.0, 0.0, 1.0) as f32)
        .collect()
}

pub fn tail_mask(active: &[bool]) -> Vec<bool> {
    let mut tail = vec![false; active.len()];
    if active.len() < 2 {
        return tail;
    }
    let tail_frames =
        ((0.20 * SIMULATION_RATE as f64 / FRAME_SAMPLES as f64).round() as usize).max(1);
    for i in 0..active.len() - 1 {
        if active[i] && !active[i + 1] {
            let end = (i + 1 + tail_frames).min(active.len());
            for slot in &mut tail[i + 1..end] {
                *slot = true;
            }
        }
    }
    tail
}

pub fn retained_ratio(output_rms: &[f64], input_rms: &[f64], mask: &[bool]) -> f64 {
    let count = output_rms.len().min(input_rms.len()).min(mask.len());
    if count == 0 {
        return 1.0;
    }
    let ratios: Vec<f64> = (0..count)
        .filter(|&i| mask[i])
        .map(|i| output_rms[i] / input_rms[i].max(1.0e-9))
        .collect();
    if ratios.is_empty() {
        return 1.0;
    }
    let med = np_median(&ratios);
    super::clamp(med, 0.0, 4.0)
}

pub fn join_captures(
    speech: &[f32],
    noise: &[f32],
    speech_probabilities: &[f32],
    noise_probabilities: &[f32],
) -> (Vec<f32>, Vec<f32>, usize) {
    let speech_frames = speech.len().div_ceil(FRAME_SAMPLES);
    let noise_start = speech_frames * FRAME_SAMPLES;
    let mut audio = Vec::with_capacity(noise_start + noise.len());
    audio.extend_from_slice(speech);
    audio.resize(noise_start, 0.0);
    audio.extend_from_slice(noise);
    let mut probs = Vec::with_capacity(speech_probabilities.len() + noise_probabilities.len());
    probs.extend_from_slice(speech_probabilities);
    probs.extend_from_slice(noise_probabilities);
    (audio, probs, noise_start)
}

pub fn candidate_settings(
    gate_settings: &GateConfig,
    noise_floor_db: f64,
    threshold_delta_db: f64,
    release_delta_ms: f64,
) -> (GateConfig, SimulatorGateSettings) {
    let mut gate = gate_settings.clone();
    let auto_threshold = gate.auto_threshold_enabled && gate.gate_mode > 0;
    let threshold = if auto_threshold {
        let margin = super::clamp(
            gate.gate_margin_db + threshold_delta_db,
            defaults::GATE_MARGIN_MIN_DB,
            defaults::GATE_MARGIN_MAX_DB,
        );
        gate.gate_margin_db = margin;
        super::clamp(
            noise_floor_db + margin,
            defaults::GATE_THRESHOLD_MIN_DB,
            defaults::GATE_THRESHOLD_MAX_DB,
        )
    } else {
        let thresh = super::clamp(
            gate.threshold_db + threshold_delta_db,
            defaults::GATE_THRESHOLD_MIN_DB,
            defaults::GATE_THRESHOLD_MAX_DB,
        );
        gate.threshold_db = thresh;
        thresh
    };
    gate.release_ms = super::clamp(
        gate.release_ms + release_delta_ms,
        defaults::GATE_RELEASE_MIN_MS,
        defaults::GATE_RELEASE_MAX_MS,
    );
    let sim_gate = SimulatorGateSettings {
        gate_enabled: gate.enabled,
        gate_vad_threshold: super::clamp(
            gate.vad_threshold,
            defaults::VAD_THRESHOLD_MIN,
            defaults::VAD_THRESHOLD_MAX,
        ),
        gate_vad_hold_time_ms: gate.vad_hold_time_ms,
        gate_vad_pre_gain: gate.vad_pre_gain,
        gate_auto_threshold_enabled: gate.auto_threshold_enabled,
        gate_margin_db: gate.gate_margin_db,
        gate_threshold_db: threshold,
        gate_attack_ms: super::clamp(
            gate.attack_ms,
            defaults::GATE_ATTACK_MIN_MS,
            defaults::GATE_ATTACK_MAX_MS,
        ),
        gate_release_ms: gate.release_ms,
        gate_range_db: super::clamp(
            gate.range_db,
            defaults::GATE_RANGE_MIN_DB,
            defaults::GATE_RANGE_MAX_DB,
        ),
        gate_mode: super::clamp(
            gate.gate_mode as f64,
            defaults::GATE_MODE_MIN,
            defaults::GATE_MODE_MAX,
        ) as i64,
    };
    (gate, sim_gate)
}

pub fn canonical_noise_model(value: &str) -> String {
    let model = value.trim().to_ascii_lowercase();
    match model.as_str() {
        "deepfilterll" | "deepfilternet-ll" => "deepfilter-ll".to_string(),
        "deepfilternet" => "deepfilter".to_string(),
        _ => model,
    }
}

pub fn model_selection_metadata(incumbent_model: &str) -> ModelSelectionPolicy {
    if DEEPFILTER_MODELS.contains(&incumbent_model) {
        ModelSelectionPolicy {
            id: DEEPFILTER_SELECTION_POLICY,
            incumbent_model: incumbent_model.to_string(),
            candidate_models: DEEPFILTER_MODELS.iter().map(|&s| s.to_string()).collect(),
            excluded_models: vec!["rnnoise".to_string()],
            reason: "retain the DeepFilter family after unrestricted DeepFilterNet LL \
                     to RNNoise selections failed the independent clean-speech gate",
        }
    } else {
        ModelSelectionPolicy {
            id: "all_supported_models_v1",
            incumbent_model: incumbent_model.to_string(),
            candidate_models: SUPPORTED_NOISE_MODELS
                .iter()
                .map(|&s| s.to_string())
                .collect(),
            excluded_models: Vec::new(),
            reason: "evaluate every supported suppressor model",
        }
    }
}

pub fn model_order(incumbent_model: &str) -> Vec<String> {
    let meta = model_selection_metadata(incumbent_model);
    let mut order = Vec::with_capacity(meta.candidate_models.len() + 1);
    order.push(incumbent_model.to_string());
    for model in meta.candidate_models {
        if model != incumbent_model {
            order.push(model);
        }
    }
    order
}

pub fn validate_latency_limit(value: f64) -> Result<f64, String> {
    if !value.is_finite() || value <= 0.0 || value > MAX_CONFIGURED_SUPPRESSOR_LATENCY_MS {
        return Err(format!(
            "max_suppressor_latency_ms must be greater than 0 and at most {MAX_CONFIGURED_SUPPRESSOR_LATENCY_MS}"
        ));
    }
    Ok(value)
}

fn default_live_suppressor_latency_ms(canonical: &str) -> Option<f64> {
    match canonical {
        "rnnoise" => {
            Some(defaults::noise_model_live_latency_samples(NoiseModel::RNNoise) as f64 / 48.0)
        }
        #[cfg(feature = "deepfilter")]
        "deepfilter-ll" => Some(
            defaults::noise_model_live_latency_samples(NoiseModel::DeepFilterNetLL) as f64 / 48.0,
        ),
        #[cfg(not(feature = "deepfilter"))]
        "deepfilter-ll" => Some(15.0),
        #[cfg(feature = "deepfilter")]
        "deepfilter" => Some(
            defaults::noise_model_live_latency_samples(NoiseModel::DeepFilterNet) as f64 / 48.0,
        ),
        #[cfg(not(feature = "deepfilter"))]
        "deepfilter" => Some(35.0),
        _ => None,
    }
}

pub fn live_suppressor_latency_ms(
    model: &str,
    offline_latency_ms: f64,
    enabled: bool,
    strength: f64,
    latencies_override: Option<&BTreeMap<String, f64>>,
) -> f64 {
    let canonical = canonical_noise_model(model);
    if !enabled || strength <= 0.0 || canonical == "off" {
        return 0.0;
    }
    let live_ms = if let Some(map) = latencies_override {
        map.get(&canonical)
            .copied()
            .filter(|v| v.is_finite() && *v >= 0.0)
    } else {
        default_live_suppressor_latency_ms(&canonical)
    };
    match live_ms {
        Some(live) => offline_latency_ms.max(live),
        None => offline_latency_ms,
    }
}

pub fn compute_score(metrics: &CandidateMetrics) -> f64 {
    let noise_quality = super::clamp(
        (metrics.noise_attenuation_db - MIN_NOISE_ATTENUATION_DB) / 12.0,
        0.0,
        1.0,
    );
    1.4 * metrics.false_closure_rate
        + 0.85 * (1.0 - noise_quality)
        + 0.08 * metrics.chatter_events
        + 0.06 * metrics.suppressor_latency_ms / metrics.max_suppressor_latency_ms.max(1.0e-9)
}

pub fn compute_gates(
    metrics: &CandidateMetrics,
    incumbent_metrics: Option<&CandidateMetrics>,
) -> BTreeMap<String, bool> {
    let mut gates = BTreeMap::new();
    gates.insert(
        "active_speech_retention".to_string(),
        metrics.speech_retained_ratio >= MIN_SPEECH_RETAINED,
    );
    gates.insert(
        "false_closure".to_string(),
        metrics.false_closure_rate <= MAX_FALSE_CLOSURE,
    );
    gates.insert(
        "gate_tail".to_string(),
        metrics.tail_retained_ratio >= MIN_TAIL_RETAINED,
    );
    gates.insert(
        "noise_reduction".to_string(),
        metrics.noise_attenuation_db >= MIN_NOISE_ATTENUATION_DB,
    );
    gates.insert(
        "post_speech_noise_evidence".to_string(),
        metrics.post_speech_noise_frame_count > 0.0,
    );
    gates.insert(
        "chatter".to_string(),
        metrics.chatter_events <= MAX_CHATTER_EVENTS,
    );
    gates.insert(
        "headroom".to_string(),
        metrics.output_true_peak_db <= metrics.limiter_ceiling_db + 0.15
            && metrics.pre_limiter_headroom_db >= 0.0,
    );
    gates.insert("finite".to_string(), metrics.non_finite_output < 0.5);
    gates.insert(
        "runtime".to_string(),
        metrics.runtime_factor <= MAX_RUNTIME_FACTOR,
    );
    gates.insert(
        "suppressor_latency".to_string(),
        metrics.suppressor_latency_ms <= metrics.max_suppressor_latency_ms,
    );
    if let Some(inc) = incumbent_metrics {
        gates.insert(
            "post_speech_noise".to_string(),
            metrics.post_speech_noise_frame_count > 0.0
                && inc.post_speech_noise_frame_count > 0.0
                && metrics.post_speech_noise_db - inc.post_speech_noise_db
                    < MAX_POST_SPEECH_NOISE_INCREASE_DB,
        );
    }
    gates
}

fn mix_rendered_audio(wet: &[f32], dry: &[f32], strength: f64) -> Vec<f32> {
    let mix = super::clamp(strength, 0.0, 1.0) as f32;
    let inv = 1.0_f32 - mix;
    wet.iter()
        .zip(dry.iter())
        .map(|(&w, &d)| w * mix + d * inv)
        .collect()
}

fn build_model_evaluation(
    model: &str,
    candidates: &[EvaluatedJointCandidate],
    status: &str,
    reason: Option<String>,
) -> ModelEvaluation {
    let (best_score, best_latency_ms) =
        if let Some(best) = candidates.iter().min_by(|a, b| a.score.total_cmp(&b.score)) {
            (Some(best.score), Some(best.metrics.suppressor_latency_ms))
        } else {
            (None, None)
        };
    ModelEvaluation {
        model: model.to_string(),
        status: status.to_string(),
        candidate_count: candidates.len(),
        passing_candidate_count: candidates.iter().filter(|c| c.passes).count(),
        best_score,
        best_latency_ms,
        reason: reason.map(|s| s.chars().take(256).collect()),
    }
}

#[allow(clippy::too_many_arguments)]
fn unavailable_result(
    gate_settings: GateConfig,
    noise_model: &str,
    suppressor_strength: f64,
    suppressor_enabled: bool,
    incumbent_suppressor: &SuppressorConfig,
    reason: impl Into<String>,
    runtime_ms: f64,
    max_suppressor_latency_ms: f64,
    model_evaluations: Vec<ModelEvaluation>,
) -> JointTuningResult {
    let reason_str: String = reason.into().chars().take(256).collect();
    let mut retained = incumbent_suppressor.clone();
    if retained.model.is_empty() {
        retained.model = noise_model.to_string();
    }
    retained.enabled = suppressor_enabled;
    retained.strength = super::clamp(suppressor_strength, 0.0, 1.0);
    retained.auto_tuned = false;
    let reasons = vec![reason_str.clone()];
    JointTuningResult {
        status: "unavailable".to_string(),
        decision: "retain_incumbent".to_string(),
        apply_recommended: false,
        withheld_for: None,
        holdout_passed: None,
        holdout_evaluated: None,
        holdout_gates: BTreeMap::new(),
        evidence_scope: Some(EVIDENCE_SCOPE),
        selection_split: Some("no candidate evaluation; evidence unavailable or disabled"),
        training_frame_count: None,
        holdout_frame_count: None,
        objective: Some(OBJECTIVE_ID),
        reason: Some(reason_str),
        reasons,
        candidate_count: 0,
        selected_candidate: None,
        suppressor_settings: Some(retained),
        gate_settings: Some(gate_settings),
        runtime_ms,
        noise_floor_db: None,
        noise_floor_source: None,
        gates: BTreeMap::new(),
        model_evaluations,
        model_selection_policy: Some(model_selection_metadata(noise_model)),
        max_suppressor_latency_ms,
        candidates: Vec::new(),
        failure_reasons: Vec::new(),
    }
}

fn build_downstream_params(
    input: &JointTuningInput,
    activity: Vec<AutoMakeupActivityInput>,
) -> OfflineChainParams {
    OfflineChainParams {
        full_chain: false,
        processing_mode: "normal".to_string(),
        input_pre_filtered: false,
        frontend_latency_samples: 0,
        frontend_activity_evidence: Some(activity),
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
        // Compressor is bypassed during frontend selection; calibrated afterwards.
        compressor_enabled: false,
        compressor_threshold_db: input.compressor.threshold_db,
        compressor_ratio: input.compressor.ratio,
        compressor_attack_ms: input.compressor.attack_ms,
        compressor_release_ms: input.compressor.release_ms,
        compressor_makeup_gain_db: input.compressor.makeup_gain_db,
        compressor_adaptive_release: input.compressor.adaptive_release,
        compressor_base_release_ms: input.compressor.base_release_ms,
        compressor_auto_makeup_enabled: input.compressor.auto_makeup_enabled,
        compressor_target_lufs: input.compressor.target_lufs,
        compressor_noise_reference_reliability: input.compressor.noise_reference_reliability,
        compressor_sidechain_highpass_enabled: input.compressor.sidechain_highpass_enabled,
        warmth_enabled: defaults::WARMTH_ENABLED_DEFAULT,
        warmth_drive_db: defaults::WARMTH_DRIVE_DEFAULT_DB,
        warmth_character: defaults::WARMTH_CHARACTER_DEFAULT,
        warmth_mix: defaults::WARMTH_MIX_DEFAULT,
        limiter_enabled: input.limiter.enabled,
        limiter_lookahead_ms: 0.5,
        limiter_ceiling_db: input.limiter.ceiling_db,
        limiter_release_ms: input.limiter.release_ms,
        limiter_careful_output_enabled: input.limiter.careful_output_enabled,
        return_output_audio: false,
        return_auto_makeup_activity: false,
    }
}

fn run_native_downstream(
    audio: &[f32],
    input: &JointTuningInput,
    activity: Vec<AutoMakeupActivityInput>,
) -> Result<DownstreamMetrics, String> {
    let params = build_downstream_params(input, activity);
    let m = run_simulate_auto_eq_chain(audio, SIMULATION_RATE as f64, &params)?;
    Ok(DownstreamMetrics {
        compressor_p95_db: f64::from(m.compressor_gain_reduction_p95_db),
        compressor_median_db: f64::from(m.compressor_gain_reduction_median_db),
        compressor_peak_db: f64::from(m.compressor_gain_reduction_db),
        compressor_pumping_db: f64::from(m.compressor_pumping_score_db),
        output_true_peak_db: f64::from(m.output_true_peak_db),
        limiter_ceiling_db: f64::from(m.limiter_effective_ceiling_db),
        pre_limiter_headroom_db: f64::from(m.pre_limiter_true_peak_headroom_db),
        non_finite_output: m.non_finite_output,
        candidate_runtime_ms: m.candidate_runtime_ms,
    })
}

#[cfg(feature = "vad")]
fn run_native_suppressor(
    audio: &[f32],
    probabilities: &[f32],
    sim_gate: &SimulatorGateSettings,
    model_id: &str,
    vad_available: bool,
) -> Result<RenderedSuppressor, String> {
    let noise_model =
        NoiseModel::from_id(model_id).ok_or_else(|| format!("unknown noise model {model_id:?}"))?;
    let gate_mode = crate::dsp::vad::GateMode::from_u8(sim_gate.gate_mode as u8)
        .ok_or_else(|| format!("unknown gate mode {}", sim_gate.gate_mode))?;
    let params = GateSuppressorOrderParams {
        suppressor_before_gate: false,
        suppressor_strength: 1.0,
        noise_model,
        attenuation_limit_db: defaults::DEEPFILTER_ATTENUATION_LIMIT_DEFAULT_DB as f32,
        vad_available,
        return_dry_audio: true,
        return_auto_makeup_activity: true,
        gate_enabled: sim_gate.gate_enabled,
        gate_mode,
        gate_threshold_db: sim_gate.gate_threshold_db,
        gate_attack_ms: sim_gate.gate_attack_ms,
        gate_release_ms: sim_gate.gate_release_ms,
        gate_range_db: sim_gate.gate_range_db,
        gate_vad_threshold: sim_gate.gate_vad_threshold as f32,
        gate_vad_hold_time_ms: sim_gate.gate_vad_hold_time_ms as f32,
        gate_vad_pre_gain: sim_gate.gate_vad_pre_gain as f32,
        gate_auto_threshold_enabled: sim_gate.gate_auto_threshold_enabled,
        gate_margin_db: sim_gate.gate_margin_db as f32,
    };
    let res = run_simulate_gate_suppressor_order(audio, probabilities, &params)
        .map_err(|msg| format!("RuntimeError: {msg}"))?;
    let dry_audio = res
        .dry_audio
        .ok_or_else(|| "native gate/suppressor simulator did not return dry_audio".to_string())?;
    let auto_makeup_activity = res.auto_makeup_activity.ok_or_else(|| {
        "native gate/suppressor simulator did not return auto_makeup_activity".to_string()
    })?;
    Ok(RenderedSuppressor {
        output_audio: res.output_audio,
        dry_audio: Arc::new(dry_audio),
        auto_makeup_activity,
        suppressor_latency_samples: res.suppressor_latency_samples,
        gate_chatter_event_count: res.gate_chatter_event_count as f64,
        runtime_ms: res.runtime_ms,
    })
}

#[cfg(not(feature = "vad"))]
fn run_native_suppressor(
    _audio: &[f32],
    _probabilities: &[f32],
    _sim_gate: &SimulatorGateSettings,
    _model_id: &str,
    _vad_available: bool,
) -> Result<RenderedSuppressor, String> {
    Err("native gate/suppressor simulator is unavailable".to_string())
}

#[cfg(feature = "vad")]
fn run_native_offline_vad(audio: &[f32], threshold: f64, pre_gain: f64) -> Option<Vec<f64>> {
    let threshold_f32 = threshold as f32;
    super::offline_vad_probabilities::<(), ()>(
        audio,
        SIMULATION_RATE as i64,
        pre_gain,
        |_up, _down| Err(()),
        |prepared, rate| {
            std::panic::catch_unwind(|| {
                crate::audio::processor::silero_offline_probabilities(prepared, rate, threshold_f32)
            })
            .map_err(drop)?
            .map_err(drop)
        },
    )
    .ok()
    .flatten()
}

#[cfg(not(feature = "vad"))]
fn run_native_offline_vad(_audio: &[f32], _threshold: f64, _pre_gain: f64) -> Option<Vec<f64>> {
    None
}

fn gain_key_bits(gain: f64) -> u64 {
    let normalized = if gain == 0.0 { 0.0 } else { gain };
    normalized.to_bits()
}

fn build_candidate_specs(
    is_incumbent_model: bool,
    incumbent_gate: &GateConfig,
    incumbent_strength: f64,
    base_gate: &GateConfig,
    strength: f64,
    noise_floor_db: f64,
) -> Vec<CandidateSpec> {
    let mut specs = Vec::new();
    let mut seen: HashSet<(String, i64)> = HashSet::new();
    let mut push_spec = |candidate_base: &GateConfig,
                         req_strength: f64,
                         threshold_delta: f64,
                         release_delta: f64,
                         is_incumbent: bool| {
        if specs.len() >= MAX_CANDIDATES_PER_MODEL {
            return;
        }
        let (_cg, sim_gate) = candidate_settings(
            candidate_base,
            noise_floor_db,
            threshold_delta,
            release_delta,
        );
        let strength_key = (req_strength * 100_000_000.0).round_ties_even() as i64;
        if seen.insert((sim_gate.identity_key(), strength_key)) {
            specs.push(CandidateSpec {
                base_gate: candidate_base.clone(),
                requested_strength: req_strength,
                threshold_delta,
                release_delta,
                is_incumbent,
            });
        }
    };
    if is_incumbent_model {
        push_spec(incumbent_gate, incumbent_strength, 0.0, 0.0, true);
    } else {
        push_spec(base_gate, strength, 0.0, 0.0, false);
    }
    for (s_delta, t_delta, r_delta) in DELTAS {
        push_spec(
            base_gate,
            strength * (1.0 + s_delta),
            t_delta,
            r_delta,
            false,
        );
    }
    specs
}

#[derive(Clone)]
struct SplitView<'a> {
    noise: &'a [f32],
    speech: &'a [f32],
    noise_probs: &'a [f32],
    speech_probs: &'a [f32],
    noise_vad_available: bool,
    speech_vad_available: bool,
    active: &'a [bool],
    tails: &'a [bool],
    speech_in_rms: &'a [f64],
    namespace: &'static str,
    audio_id: u64,
    probs_id: u64,
}

#[derive(Default)]
struct SharedCaches {
    renders: Mutex<HashMap<RenderCacheKey, Arc<RenderSlot>>>,
    dry_audios: Mutex<HashMap<DryCacheKey, Arc<Vec<f32>>>>,
    joined: Mutex<HashMap<(String, u64, u64), JoinedCapture>>,
}

impl SharedCaches {
    fn get_or_join(&self, split: &SplitView<'_>) -> JoinedCapture {
        let key = (split.namespace.to_string(), split.audio_id, split.probs_id);
        let mut guard = self.joined.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(existing) = guard.get(&key) {
            return existing.clone();
        }
        let (audio, probabilities, noise_start) = join_captures(
            split.speech,
            split.noise,
            split.speech_probs,
            split.noise_probs,
        );
        let joined = JoinedCapture {
            audio,
            probabilities,
            noise_start,
        };
        guard.insert(key, joined.clone());
        joined
    }

    fn get_or_render(
        &self,
        key: RenderCacheKey,
        render_fn: impl FnOnce() -> Result<RenderedSuppressor, String>,
    ) -> Result<RenderedSuppressor, String> {
        let dry_key = DryCacheKey {
            capture_name: key.capture_name.clone(),
            audio_id: key.audio_id,
            probs_id: key.probs_id,
            settings_key: key.settings_key.clone(),
            vad_available: key.vad_available,
        };
        let slot = {
            let mut map = self.renders.lock().unwrap_or_else(|e| e.into_inner());
            map.entry(key)
                .or_insert_with(|| Arc::new(RenderSlot::default()))
                .clone()
        };
        let _singleflight = slot.lock.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(cached) = slot
            .result
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
        {
            return Ok(cached);
        }
        let mut rendered = render_fn()?;
        // Share identical gate-only dry audio across all noise models.
        let shared_dry = {
            let mut dry_map = self.dry_audios.lock().unwrap_or_else(|e| e.into_inner());
            dry_map
                .entry(dry_key)
                .or_insert_with(|| Arc::clone(&rendered.dry_audio))
                .clone()
        };
        rendered.dry_audio = shared_dry;
        *slot.result.lock().unwrap_or_else(|e| e.into_inner()) = Some(rendered.clone());
        Ok(rendered)
    }
}

/// Core joint-tuning engine shared by the pure-Rust entry point and the PyO3
/// wrapper (with optional overrides only when Python tests monkeypatch hooks).
#[allow(clippy::too_many_arguments)]
fn run_joint_tuning_core<FSup, FDown, FVad, FArrId>(
    noise_audio: &[f32],
    speech_audio: &[f32],
    input: &JointTuningInput,
    vad_probabilities: Option<&[f64]>,
    noise_vad_probabilities: Option<&[f64]>,
    simulation_noise_pre: Option<&[f32]>,
    simulation_speech_pre: Option<&[f32]>,
    simulator_available: bool,
    is_cancelled: &(dyn Fn() -> bool + Sync),
    on_progress: &(dyn Fn(&str, i64) + Sync),
    run_suppressor: &FSup,
    run_downstream: &FDown,
    run_vad: &FVad,
    array_id: &FArrId,
) -> Result<JointTuningResult, JointTuningError>
where
    FSup: Fn(&[f32], &[f32], &SimulatorGateSettings, &str, bool) -> Result<RenderedSuppressor, String>
        + Sync,
    FDown: Fn(&[f32], &[AutoMakeupActivityInput]) -> Result<DownstreamMetrics, String> + Sync,
    FVad: Fn(&[f32], f64, f64) -> Option<Vec<f64>> + Sync,
    FArrId: Fn(&str, bool) -> u64 + Sync,
{
    let started = Instant::now();
    if is_cancelled() {
        return Err(JointTuningError::Cancelled);
    }
    if !(8_000..=192_000).contains(&input.sample_rate) {
        return Err(JointTuningError::Value(
            "Unsupported capture sample rate".to_string(),
        ));
    }
    let latency_limit_ms =
        validate_latency_limit(input.max_suppressor_latency_ms).map_err(JointTuningError::Value)?;
    if let Some(withheld) = input.withheld_for.as_deref() {
        return Ok(JointTuningResult {
            status: "withheld".to_string(),
            decision: "retain_incumbent".to_string(),
            apply_recommended: false,
            withheld_for: Some(withheld.to_string()),
            holdout_passed: None,
            holdout_evaluated: None,
            holdout_gates: BTreeMap::new(),
            evidence_scope: None,
            selection_split: None,
            training_frame_count: None,
            holdout_frame_count: None,
            objective: None,
            reason: None,
            reasons: Vec::new(),
            candidate_count: 0,
            selected_candidate: None,
            suppressor_settings: None,
            gate_settings: None,
            runtime_ms: 0.0,
            noise_floor_db: None,
            noise_floor_source: None,
            gates: BTreeMap::new(),
            model_evaluations: Vec::new(),
            model_selection_policy: None,
            max_suppressor_latency_ms: latency_limit_ms,
            candidates: Vec::new(),
            failure_reasons: Vec::new(),
        });
    }

    let strength = super::clamp(input.requested_strength, 0.0, 1.0);
    let incumbent_enabled = input.incumbent_suppressor.enabled;
    let incumbent_strength = super::clamp(input.incumbent_suppressor.strength, 0.0, 1.0);
    let incumbent_model = canonical_noise_model(&input.incumbent_suppressor.model);
    let model_order_vec = input
        .model_order_override
        .clone()
        .unwrap_or_else(|| model_order(&incumbent_model));

    if !incumbent_enabled {
        let evals = model_order_vec
            .iter()
            .map(|m| {
                build_model_evaluation(
                    m,
                    &[],
                    if *m != incumbent_model {
                        "skipped"
                    } else {
                        "disabled"
                    },
                    Some("incumbent suppression is disabled".to_string()),
                )
            })
            .collect();
        return Ok(unavailable_result(
            input.incumbent_gate.clone(),
            &incumbent_model,
            incumbent_strength,
            false,
            &input.incumbent_suppressor,
            "noise suppression is disabled in the incumbent settings",
            started.elapsed().as_secs_f64() * 1000.0,
            latency_limit_ms,
            evals,
        ));
    }

    if noise_audio.is_empty()
        || speech_audio.is_empty()
        || noise_audio.iter().any(|s| !s.is_finite())
        || speech_audio.iter().any(|s| !s.is_finite())
    {
        let evals = model_order_vec
            .iter()
            .map(|m| {
                build_model_evaluation(
                    m,
                    &[],
                    "skipped",
                    Some("captures were empty or non-finite".to_string()),
                )
            })
            .collect();
        return Ok(unavailable_result(
            input.incumbent_gate.clone(),
            &incumbent_model,
            incumbent_strength,
            incumbent_enabled,
            &input.incumbent_suppressor,
            "joint tuning captures were empty or non-finite",
            started.elapsed().as_secs_f64() * 1000.0,
            latency_limit_ms,
            evals,
        ));
    }

    if vad_probabilities.is_some() != noise_vad_probabilities.is_some() {
        return Ok(unavailable_result(
            input.incumbent_gate.clone(),
            &incumbent_model,
            incumbent_strength,
            incumbent_enabled,
            &input.incumbent_suppressor,
            "speech/noise VAD availability differs; continuous evidence is unavailable",
            started.elapsed().as_secs_f64() * 1000.0,
            latency_limit_ms,
            Vec::new(),
        ));
    }

    if !simulator_available {
        let evals = model_order_vec
            .iter()
            .map(|m| {
                build_model_evaluation(
                    m,
                    &[],
                    "unavailable",
                    Some("native gate/suppressor simulator is unavailable".to_string()),
                )
            })
            .collect();
        return Ok(unavailable_result(
            input.incumbent_gate.clone(),
            &incumbent_model,
            incumbent_strength,
            incumbent_enabled,
            &input.incumbent_suppressor,
            "native gate/suppressor simulator is unavailable",
            started.elapsed().as_secs_f64() * 1000.0,
            latency_limit_ms,
            evals,
        ));
    }

    on_progress("Searching suppression candidates...", 25);

    let owned_noise;
    let simulation_noise: &[f32] = match simulation_noise_pre {
        Some(slice) => slice,
        None => {
            owned_noise = to_simulation_rate(noise_audio, input.sample_rate)
                .map_err(JointTuningError::Runtime)?;
            &owned_noise
        }
    };
    let owned_speech;
    let simulation_speech: &[f32] = match simulation_speech_pre {
        Some(slice) => slice,
        None => {
            owned_speech = to_simulation_rate(speech_audio, input.sample_rate)
                .map_err(JointTuningError::Runtime)?;
            &owned_speech
        }
    };

    let noise_split = (simulation_noise.len() / (2 * FRAME_SAMPLES)) * FRAME_SAMPLES;
    let speech_split = (simulation_speech.len() / (2 * FRAME_SAMPLES)) * FRAME_SAMPLES;
    if noise_split.min(speech_split) < FRAME_SAMPLES {
        let evals = model_order_vec
            .iter()
            .map(|m| {
                build_model_evaluation(
                    m,
                    &[],
                    "skipped",
                    Some("captures are too short for a held-out split".to_string()),
                )
            })
            .collect();
        return Ok(unavailable_result(
            input.incumbent_gate.clone(),
            &incumbent_model,
            incumbent_strength,
            incumbent_enabled,
            &input.incumbent_suppressor,
            "joint tuning captures are too short for a held-out split",
            started.elapsed().as_secs_f64() * 1000.0,
            latency_limit_ms,
            evals,
        ));
    }

    let (measured_noise_floor, noise_floor_source) = match input.noise_floor_db {
        Some(floor) => (floor, "explicit_precomputed_context"),
        None => (
            db(rms(&simulation_noise[..noise_split])),
            "training_noise_split",
        ),
    };

    let speech_probs = if vad_probabilities.is_some() {
        align_probabilities(vad_probabilities, simulation_speech.len())
    } else {
        energy_probabilities(simulation_speech, measured_noise_floor)
    };
    let noise_probs = if noise_vad_probabilities.is_some() {
        align_probabilities(noise_vad_probabilities, simulation_noise.len())
    } else {
        vec![0.0; simulation_noise.len().div_ceil(FRAME_SAMPLES).max(1)]
    };

    let evidence_active_frac = {
        let active_count = speech_probs
            .iter()
            .filter(|&&p| f64::from(p) >= VAD_SPEECH_EVIDENCE_THRESHOLD)
            .count();
        active_count as f64 / speech_probs.len().max(1) as f64
    };
    let speech_evidence_probs = if evidence_active_frac < 0.05 {
        energy_probabilities(simulation_speech, measured_noise_floor)
    } else {
        speech_probs.clone()
    };

    let base_detector_gain = input.base_gate.vad_pre_gain.max(0.1);
    let mut detector_cache: HashMap<u64, Option<DetectorEvidence>> = HashMap::new();
    detector_cache.insert(
        gain_key_bits(base_detector_gain),
        Some(DetectorEvidence {
            speech_probs: speech_probs.clone(),
            noise_probs: noise_probs.clone(),
            speech_vad_available: vad_probabilities.is_some(),
            noise_vad_available: noise_vad_probabilities.is_some(),
        }),
    );

    let mut get_detector_evidence = |gate: &GateConfig| -> Option<DetectorEvidence> {
        let gain = gate.vad_pre_gain.max(0.1);
        let threshold = super::clamp(gate.vad_threshold, 0.0, 1.0);
        let key = gain_key_bits(gain);
        if let Some(cached) = detector_cache.get(&key) {
            return cached.clone();
        }
        if vad_probabilities.is_none() {
            return Some(DetectorEvidence {
                speech_probs: speech_probs.clone(),
                noise_probs: noise_probs.clone(),
                speech_vad_available: false,
                noise_vad_available: noise_vad_probabilities.is_some(),
            });
        }
        let s_raw = run_vad(simulation_speech, threshold, gain);
        let n_raw = run_vad(simulation_noise, threshold, gain);
        let cached = match (s_raw, n_raw) {
            (Some(s), Some(n)) => Some(DetectorEvidence {
                speech_probs: align_probabilities(Some(&s), simulation_speech.len()),
                noise_probs: align_probabilities(Some(&n), simulation_noise.len()),
                speech_vad_available: true,
                noise_vad_available: true,
            }),
            _ => None,
        };
        detector_cache.insert(key, cached.clone());
        cached
    };

    let caches = SharedCaches::default();
    let eval_candidate = |model: &str,
                          spec: &CandidateSpec,
                          split: &SplitView<'_>,
                          model_runtime_factor: Option<f64>|
     -> Result<EvaluatedJointCandidate, JointTuningError> {
        if is_cancelled() {
            return Err(JointTuningError::Cancelled);
        }
        let cand_strength = super::clamp(spec.requested_strength, 0.0, 1.0);
        let (cand_gate, sim_gate) = candidate_settings(
            &spec.base_gate,
            measured_noise_floor,
            spec.threshold_delta,
            spec.release_delta,
        );
        let active = split.active;
        let tails = split.tails;
        let continuous_vad = split.speech_vad_available && split.noise_vad_available;

        let joined = caches.get_or_join(split);
        let cache_key = RenderCacheKey {
            capture_name: split.namespace.to_string(),
            audio_id: split.audio_id,
            probs_id: split.probs_id,
            model: model.to_string(),
            settings_key: sim_gate.identity_key(),
            vad_available: continuous_vad,
        };
        let rendered = caches
            .get_or_render(cache_key, || {
                run_suppressor(
                    &joined.audio,
                    &joined.probabilities,
                    &sim_gate,
                    model,
                    continuous_vad,
                )
            })
            .map_err(|msg| {
                if msg == "__AUDIOFORGE_CANCELLED__" {
                    JointTuningError::Cancelled
                } else {
                    JointTuningError::Runtime(msg)
                }
            })?;

        let mixed = mix_rendered_audio(&rendered.output_audio, &rendered.dry_audio, cand_strength);
        let speech_out = &mixed[..split.speech.len().min(mixed.len())];
        let noise_out = if joined.noise_start < mixed.len() {
            &mixed[joined.noise_start..]
        } else {
            &[]
        };
        let speech_frames = joined.noise_start / FRAME_SAMPLES;
        let speech_act_end = speech_frames.min(rendered.auto_makeup_activity.len());
        let speech_activity = &rendered.auto_makeup_activity[..speech_act_end];
        let noise_activity = &rendered.auto_makeup_activity[speech_act_end..];
        let speech_latency_samples = rendered.suppressor_latency_samples;
        let offline_latency_ms = speech_latency_samples as f64 * 1000.0 / SIMULATION_RATE as f64;
        let suppressor_latency_ms = live_suppressor_latency_ms(
            model,
            offline_latency_ms,
            model != "off",
            cand_strength,
            input.suppressor_latencies_ms.as_ref(),
        );
        if is_cancelled() {
            return Err(JointTuningError::Cancelled);
        }
        let speech_down =
            run_downstream(speech_out, speech_activity).map_err(JointTuningError::Runtime)?;
        let noise_down_runtime_ms =
            if model_runtime_factor.is_none() || split.namespace == "holdout" {
                run_downstream(noise_out, noise_activity)
                    .map_err(JointTuningError::Runtime)?
                    .candidate_runtime_ms
            } else {
                0.0
            };
        if is_cancelled() {
            return Err(JointTuningError::Cancelled);
        }

        let settled_noise = if POST_SPEECH_NOISE_SETTLE_SAMPLES < split.noise.len() {
            &split.noise[POST_SPEECH_NOISE_SETTLE_SAMPLES..]
        } else {
            &[]
        };
        let settled_output = if POST_SPEECH_NOISE_SETTLE_SAMPLES < noise_out.len() {
            &noise_out[POST_SPEECH_NOISE_SETTLE_SAMPLES..]
        } else {
            &[]
        };
        let noise_in_rms = rms(settled_noise);
        let noise_out_rms = rms(settled_output);
        let speech_in_rms = split.speech_in_rms;
        let speech_out_rms = frame_rms(speech_out);
        let active_count = active
            .len()
            .min(speech_in_rms.len())
            .min(speech_out_rms.len());
        let mut active_total = 0usize;
        let mut false_closures = 0usize;
        for i in 0..active_count {
            if active[i] {
                active_total += 1;
                if speech_out_rms[i] / speech_in_rms[i].max(1.0e-9) < 0.25 {
                    false_closures += 1;
                }
            }
        }
        let false_closure_rate = if active_total > 0 {
            false_closures as f64 / active_total as f64
        } else {
            1.0
        };
        let denom_ms = (1000.0 * (split.noise.len() + split.speech.len()) as f64
            / SIMULATION_RATE as f64)
            .max(1.0);
        let measured_runtime_factor =
            (rendered.runtime_ms + speech_down.candidate_runtime_ms + noise_down_runtime_ms)
                / denom_ms;

        let metrics = CandidateMetrics {
            speech_retained_ratio: retained_ratio(&speech_out_rms, speech_in_rms, active),
            false_closure_rate,
            tail_retained_ratio: retained_ratio(&speech_out_rms, speech_in_rms, tails),
            noise_attenuation_db: db(noise_in_rms) - db(noise_out_rms),
            post_speech_noise_db: db(noise_out_rms),
            post_speech_noise_frame_count: (settled_output.len() / FRAME_SAMPLES) as f64,
            continuous_vad_available: if continuous_vad { 1.0 } else { 0.0 },
            chatter_events: rendered.gate_chatter_event_count,
            compressor_p95_db: speech_down.compressor_p95_db,
            compressor_median_db: speech_down.compressor_median_db,
            compressor_peak_db: speech_down.compressor_peak_db,
            compressor_pumping_db: speech_down.compressor_pumping_db,
            compressor_target_p95_db: input.compressor_target_p95_db,
            compressor_peak_cap_db: input.compressor_peak_cap_db,
            output_true_peak_db: speech_down.output_true_peak_db,
            limiter_ceiling_db: speech_down.limiter_ceiling_db,
            pre_limiter_headroom_db: speech_down.pre_limiter_headroom_db,
            non_finite_output: if speech_down.non_finite_output {
                1.0
            } else {
                0.0
            },
            runtime_factor: model_runtime_factor.unwrap_or(measured_runtime_factor),
            suppressor_latency_samples: speech_latency_samples as f64,
            suppressor_latency_ms,
            max_suppressor_latency_ms: latency_limit_ms,
        };
        let gates = compute_gates(&metrics, None);
        let score = compute_score(&metrics);
        let passes = gates.values().all(|&p| p);
        Ok(EvaluatedJointCandidate {
            model: model.to_string(),
            gate: cand_gate,
            suppressor_strength: cand_strength,
            simulator_gate: sim_gate,
            metrics,
            gates,
            score,
            passes,
            is_incumbent: spec.is_incumbent,
        })
    };

    let progress_total = (model_order_vec.len() * MAX_CANDIDATES_PER_MODEL + 2).max(1);
    let mut progress_attempts = 0usize;
    let mut report_progress = |prefix: &str| {
        progress_attempts += 1;
        let pct = (25 + (30 * progress_attempts / progress_total)).min(55) as i64;
        on_progress(&format!("{prefix} ({progress_attempts} checked)..."), pct);
    };

    let workers = input.workers.max(1);
    let mut candidates: Vec<EvaluatedJointCandidate> = Vec::new();
    let mut failure_reasons: Vec<String> = Vec::new();
    let mut model_failures: HashMap<String, Vec<String>> = HashMap::new();
    let mut probe_runtime_factors: HashMap<String, f64> = HashMap::new();
    let mut model_evaluations: Vec<ModelEvaluation> = Vec::new();
    let training_noise_frames = noise_split / FRAME_SAMPLES;
    let training_speech_frames = speech_split / FRAME_SAMPLES;
    let training_evidence_probs = &speech_evidence_probs[..training_speech_frames];
    let training_active: Vec<bool> = training_evidence_probs
        .iter()
        .map(|&p| f64::from(p) >= VAD_SPEECH_EVIDENCE_THRESHOLD)
        .collect();
    let training_tails = tail_mask(&training_active);
    let training_speech_in_rms = frame_rms(&simulation_speech[..speech_split]);

    for candidate_model in &model_order_vec {
        if is_cancelled() {
            return Err(JointTuningError::Cancelled);
        }
        let is_inc_model = *candidate_model == incumbent_model;
        let specs = build_candidate_specs(
            is_inc_model,
            &input.incumbent_gate,
            incumbent_strength,
            &input.base_gate,
            strength,
            measured_noise_floor,
        );
        if specs.is_empty() {
            model_evaluations.push(build_model_evaluation(
                candidate_model,
                &[],
                "unavailable",
                Some("model unavailable".to_string()),
            ));
            continue;
        }

        // Pre-resolve detector evidence on the calling thread in deterministic order.
        let mut prepared_evidence: Vec<Result<DetectorEvidence, String>> =
            Vec::with_capacity(specs.len());
        for spec in &specs {
            let (cand_gate, _) = candidate_settings(
                &spec.base_gate,
                measured_noise_floor,
                spec.threshold_delta,
                spec.release_delta,
            );
            match get_detector_evidence(&cand_gate) {
                Some(ev) => prepared_evidence.push(Ok(ev)),
                None => prepared_evidence.push(Err(format!(
                    "VAD evidence unavailable for detector pre-gain {}",
                    cand_gate.vad_pre_gain
                ))),
            }
        }

        let mut evaluated_for_model: Vec<EvaluatedJointCandidate> = Vec::new();

        // First candidate runs alone as the model availability & runtime probe.
        let first_outcome = match &prepared_evidence[0] {
            Err(msg) => Err(JointTuningError::Runtime(msg.clone())),
            Ok(ev) => {
                let split = SplitView {
                    noise: &simulation_noise[..noise_split],
                    speech: &simulation_speech[..speech_split],
                    noise_probs: &ev.noise_probs[..training_noise_frames],
                    speech_probs: &ev.speech_probs[..training_speech_frames],
                    noise_vad_available: ev.noise_vad_available,
                    speech_vad_available: ev.speech_vad_available,
                    active: &training_active,
                    tails: &training_tails,
                    speech_in_rms: &training_speech_in_rms,
                    namespace: "training",
                    audio_id: array_id("training", false),
                    probs_id: array_id("training", true)
                        ^ gain_key_bits(specs[0].base_gate.vad_pre_gain),
                };
                eval_candidate(candidate_model, &specs[0], &split, None)
            }
        };
        match first_outcome {
            Err(JointTuningError::Cancelled) => return Err(JointTuningError::Cancelled),
            Err(err) => {
                let msg = err.to_string();
                failure_reasons.push(format!("{candidate_model} unavailable: {msg}"));
                model_failures
                    .entry(candidate_model.clone())
                    .or_default()
                    .push(msg);
                report_progress("Searching suppression candidates");
            }
            Ok(cand) => {
                let probe_rf = cand.metrics.runtime_factor;
                probe_runtime_factors.insert(candidate_model.clone(), probe_rf);
                candidates.push(cand.clone());
                evaluated_for_model.push(cand);
                report_progress("Searching suppression candidates");

                // Remaining candidates for this model run in parallel chunks via std::thread::scope.
                let rest_specs = &specs[1..];
                let rest_ev = &prepared_evidence[1..];
                let chunk_size = workers.max(1);
                for chunk_start in (0..rest_specs.len()).step_by(chunk_size) {
                    let chunk_end = (chunk_start + chunk_size).min(rest_specs.len());
                    let outcomes: Vec<Result<EvaluatedJointCandidate, JointTuningError>> =
                        if chunk_end - chunk_start <= 1 || workers <= 1 {
                            (chunk_start..chunk_end)
                                .map(|idx| match &rest_ev[idx] {
                                    Err(msg) => Err(JointTuningError::Runtime(msg.clone())),
                                    Ok(ev) => {
                                        let split = SplitView {
                                            noise: &simulation_noise[..noise_split],
                                            speech: &simulation_speech[..speech_split],
                                            noise_probs: &ev.noise_probs[..training_noise_frames],
                                            speech_probs: &ev.speech_probs
                                                [..training_speech_frames],
                                            noise_vad_available: ev.noise_vad_available,
                                            speech_vad_available: ev.speech_vad_available,
                                            active: &training_active,
                                            tails: &training_tails,
                                            speech_in_rms: &training_speech_in_rms,
                                            namespace: "training",
                                            audio_id: array_id("training", false),
                                            probs_id: array_id("training", true)
                                                ^ gain_key_bits(
                                                    rest_specs[idx].base_gate.vad_pre_gain,
                                                ),
                                        };
                                        eval_candidate(
                                            candidate_model,
                                            &rest_specs[idx],
                                            &split,
                                            Some(probe_rf),
                                        )
                                    }
                                })
                                .collect()
                        } else {
                            std::thread::scope(|scope| {
                                let handles: Vec<_> = (chunk_start..chunk_end)
                                    .map(|idx| {
                                        let spec_ref = &rest_specs[idx];
                                        let ev_ref = &rest_ev[idx];
                                        let eval_ref = &eval_candidate;
                                        let arr_ref = array_id;
                                        let active_ref: &[bool] = &training_active;
                                        let tails_ref: &[bool] = &training_tails;
                                        let speech_in_rms_ref: &[f64] = &training_speech_in_rms;
                                        scope.spawn(move || match ev_ref {
                                            Err(msg) => Err(JointTuningError::Runtime(msg.clone())),
                                            Ok(ev) => {
                                                let split = SplitView {
                                                    noise: &simulation_noise[..noise_split],
                                                    speech: &simulation_speech[..speech_split],
                                                    noise_probs: &ev.noise_probs
                                                        [..training_noise_frames],
                                                    speech_probs: &ev.speech_probs
                                                        [..training_speech_frames],
                                                    noise_vad_available: ev.noise_vad_available,
                                                    speech_vad_available: ev.speech_vad_available,
                                                    active: active_ref,
                                                    tails: tails_ref,
                                                    speech_in_rms: speech_in_rms_ref,
                                                    namespace: "training",
                                                    audio_id: arr_ref("training", false),
                                                    probs_id: arr_ref("training", true)
                                                        ^ gain_key_bits(
                                                            spec_ref.base_gate.vad_pre_gain,
                                                        ),
                                                };
                                                eval_ref(
                                                    candidate_model,
                                                    spec_ref,
                                                    &split,
                                                    Some(probe_rf),
                                                )
                                            }
                                        })
                                    })
                                    .collect();
                                handles
                                    .into_iter()
                                    .map(|h| {
                                        h.join().unwrap_or_else(|_| {
                                            Err(JointTuningError::Runtime(
                                                "worker thread panicked".to_string(),
                                            ))
                                        })
                                    })
                                    .collect()
                            })
                        };

                    for outcome in outcomes {
                        match outcome {
                            Err(JointTuningError::Cancelled) => {
                                return Err(JointTuningError::Cancelled);
                            }
                            Err(err) => {
                                let msg = err.to_string();
                                failure_reasons
                                    .push(format!("{candidate_model} unavailable: {msg}"));
                                model_failures
                                    .entry(candidate_model.clone())
                                    .or_default()
                                    .push(msg);
                            }
                            Ok(cand) => {
                                candidates.push(cand.clone());
                                evaluated_for_model.push(cand);
                            }
                        }
                        report_progress("Searching suppression candidates");
                    }
                }
            }
        }

        let eval_reason = if evaluated_for_model.is_empty() {
            Some(
                model_failures
                    .get(candidate_model)
                    .and_then(|v| v.first())
                    .cloned()
                    .unwrap_or_else(|| "model unavailable".to_string()),
            )
        } else {
            None
        };
        model_evaluations.push(build_model_evaluation(
            candidate_model,
            &evaluated_for_model,
            if evaluated_for_model.is_empty() {
                "unavailable"
            } else {
                "available"
            },
            eval_reason,
        ));
    }

    let Some(incumbent_metrics) = candidates
        .iter()
        .find(|c| c.is_incumbent)
        .map(|c| c.metrics.clone())
    else {
        return Ok(unavailable_result(
            input.incumbent_gate.clone(),
            &incumbent_model,
            incumbent_strength,
            incumbent_enabled,
            &input.incumbent_suppressor,
            failure_reasons
                .first()
                .map(String::as_str)
                .unwrap_or("joint candidate evaluation failed"),
            started.elapsed().as_secs_f64() * 1000.0,
            latency_limit_ms,
            model_evaluations,
        ));
    };

    for cand in &mut candidates {
        cand.gates = compute_gates(&cand.metrics, Some(&incumbent_metrics));
        cand.passes = cand.gates.values().all(|&p| p);
    }
    for eval in &mut model_evaluations {
        eval.passing_candidate_count = candidates
            .iter()
            .filter(|c| c.passes && c.model == eval.model)
            .count();
    }

    let passing_count = candidates.iter().filter(|c| c.passes).count();
    let incumbent_idx = candidates
        .iter()
        .position(|c| c.is_incumbent)
        .expect("incumbent verified above");
    let model_rank = |m: &str| {
        model_order_vec
            .iter()
            .position(|x| x == m)
            .unwrap_or(usize::MAX)
    };
    let best_idx = candidates
        .iter()
        .enumerate()
        .filter(|(_, c)| c.passes)
        .min_by(|(_, a), (_, b)| {
            a.score
                .total_cmp(&b.score)
                .then_with(|| {
                    a.metrics
                        .suppressor_latency_ms
                        .total_cmp(&b.metrics.suppressor_latency_ms)
                })
                .then_with(|| a.suppressor_strength.total_cmp(&b.suppressor_strength))
                .then_with(|| a.gate.release_ms.total_cmp(&b.gate.release_ms))
                .then_with(|| model_rank(&a.model).cmp(&model_rank(&b.model)))
        })
        .map(|(idx, _)| idx)
        .unwrap_or(incumbent_idx);

    let mut selected_idx = best_idx;
    let mut decision = "apply_candidate";
    if best_idx == incumbent_idx
        || (candidates[incumbent_idx].passes
            && candidates[incumbent_idx].score - candidates[best_idx].score <= IMPROVEMENT_MARGIN)
    {
        selected_idx = incumbent_idx;
        decision = "retain_incumbent";
    }

    let mut holdout_result: Option<EvaluatedJointCandidate> = None;
    let mut holdout_improved = false;
    if decision == "apply_candidate" {
        let sel_cand = candidates[selected_idx].clone();
        let sel_ev = get_detector_evidence(&sel_cand.gate);
        let inc_ev = get_detector_evidence(&input.incumbent_gate);
        match (sel_ev, inc_ev) {
            (Some(sel_ev), Some(inc_ev)) => {
                let holdout_noise_frame = noise_split / FRAME_SAMPLES;
                let holdout_speech_frame = speech_split / FRAME_SAMPLES;
                let holdout_evidence = &speech_evidence_probs[holdout_speech_frame..];
                let holdout_active: Vec<bool> = holdout_evidence
                    .iter()
                    .map(|&p| f64::from(p) >= VAD_SPEECH_EVIDENCE_THRESHOLD)
                    .collect();
                let holdout_tails = tail_mask(&holdout_active);
                let holdout_speech_in_rms = frame_rms(&simulation_speech[speech_split..]);
                let sel_spec = CandidateSpec {
                    base_gate: sel_cand.gate.clone(),
                    requested_strength: sel_cand.suppressor_strength,
                    threshold_delta: 0.0,
                    release_delta: 0.0,
                    is_incumbent: false,
                };
                let inc_spec = CandidateSpec {
                    base_gate: input.incumbent_gate.clone(),
                    requested_strength: incumbent_strength,
                    threshold_delta: 0.0,
                    release_delta: 0.0,
                    is_incumbent: true,
                };
                let sel_rf = probe_runtime_factors.get(&sel_cand.model).copied();
                let inc_rf = probe_runtime_factors.get(&incumbent_model).copied();
                let sel_split = SplitView {
                    noise: &simulation_noise[noise_split..],
                    speech: &simulation_speech[speech_split..],
                    noise_probs: &sel_ev.noise_probs[holdout_noise_frame..],
                    speech_probs: &sel_ev.speech_probs[holdout_speech_frame..],
                    noise_vad_available: sel_ev.noise_vad_available,
                    speech_vad_available: sel_ev.speech_vad_available,
                    active: &holdout_active,
                    tails: &holdout_tails,
                    speech_in_rms: &holdout_speech_in_rms,
                    namespace: "holdout",
                    audio_id: array_id("holdout", false),
                    probs_id: array_id("holdout", true) ^ gain_key_bits(sel_cand.gate.vad_pre_gain),
                };
                let inc_split = SplitView {
                    noise: &simulation_noise[noise_split..],
                    speech: &simulation_speech[speech_split..],
                    noise_probs: &inc_ev.noise_probs[holdout_noise_frame..],
                    speech_probs: &inc_ev.speech_probs[holdout_speech_frame..],
                    noise_vad_available: inc_ev.noise_vad_available,
                    speech_vad_available: inc_ev.speech_vad_available,
                    active: &holdout_active,
                    tails: &holdout_tails,
                    speech_in_rms: &holdout_speech_in_rms,
                    namespace: "holdout",
                    audio_id: array_id("holdout", false),
                    probs_id: array_id("holdout", true)
                        ^ gain_key_bits(input.incumbent_gate.vad_pre_gain),
                };

                let (h_sel_res, h_inc_res) = if workers <= 1 {
                    (
                        eval_candidate(&sel_cand.model, &sel_spec, &sel_split, sel_rf),
                        eval_candidate(&incumbent_model, &inc_spec, &inc_split, inc_rf),
                    )
                } else {
                    std::thread::scope(|scope| {
                        let a = scope.spawn(|| {
                            eval_candidate(&sel_cand.model, &sel_spec, &sel_split, sel_rf)
                        });
                        let b = scope.spawn(|| {
                            eval_candidate(&incumbent_model, &inc_spec, &inc_split, inc_rf)
                        });
                        let ra = a.join().unwrap_or_else(|_| {
                            Err(JointTuningError::Runtime(
                                "holdout worker panicked".to_string(),
                            ))
                        });
                        let rb = b.join().unwrap_or_else(|_| {
                            Err(JointTuningError::Runtime(
                                "holdout worker panicked".to_string(),
                            ))
                        });
                        (ra, rb)
                    })
                };

                let h_sel = match h_sel_res {
                    Err(JointTuningError::Cancelled) => return Err(JointTuningError::Cancelled),
                    Err(err) => {
                        let msg = err.to_string();
                        failure_reasons.push(format!("{} unavailable: {msg}", sel_cand.model));
                        None
                    }
                    Ok(v) => Some(v),
                };
                report_progress("Checking suppression holdout");
                let h_inc = match h_inc_res {
                    Err(JointTuningError::Cancelled) => return Err(JointTuningError::Cancelled),
                    Err(err) => {
                        let msg = err.to_string();
                        failure_reasons.push(format!("{incumbent_model} unavailable: {msg}"));
                        None
                    }
                    Ok(v) => Some(v),
                };
                report_progress("Checking suppression holdout");

                if let (Some(mut hs), Some(hi)) = (h_sel, h_inc) {
                    hs.gates = compute_gates(&hs.metrics, Some(&hi.metrics));
                    hs.passes = hs.gates.values().all(|&p| p);
                    holdout_improved =
                        hs.passes && (!hi.passes || hi.score - hs.score > IMPROVEMENT_MARGIN);
                    holdout_result = Some(hs);
                }
                if !holdout_improved {
                    decision = "retain_incumbent";
                    selected_idx = incumbent_idx;
                }
            }
            _ => {
                decision = "retain_incumbent";
                selected_idx = incumbent_idx;
                failure_reasons
                    .push("holdout skipped because detector evidence was unavailable".to_string());
            }
        }
    }

    let selected = candidates[selected_idx].clone();
    let (selected_gate, selected_strength, selected_model) = if decision == "retain_incumbent" {
        (
            input.incumbent_gate.clone(),
            incumbent_strength,
            incumbent_model.clone(),
        )
    } else {
        (
            selected.gate.clone(),
            selected.suppressor_strength,
            selected.model.clone(),
        )
    };
    on_progress("Suppression and gate search complete", 55);

    let mut reasons: Vec<String> = Vec::new();
    if decision == "retain_incumbent" {
        reasons.push(
            "incumbent retained unless a bounded candidate clearly improves all gates".to_string(),
        );
    } else {
        reasons.push(
            "bounded candidate passed speech, noise, safety, and runtime gates with compression bypassed"
                .to_string(),
        );
    }
    if passing_count == 0 {
        reasons.push("no candidate passed every predefined gate".to_string());
    }
    if incumbent_metrics.post_speech_noise_frame_count == 0.0 {
        reasons.push(
            "noise capture has no complete frame after the 600 ms settling interval".to_string(),
        );
    }
    if !failure_reasons.is_empty() {
        reasons.push(format!(
            "{} candidate evaluations were unavailable",
            failure_reasons.len()
        ));
    }

    let holdout_evaluated = holdout_result.is_some();
    let holdout_gates = holdout_result
        .as_ref()
        .map(|h| h.gates.clone())
        .unwrap_or_default();
    let selected_gates = selected.gates.clone();
    let selected_candidate = EvaluatedJointCandidate {
        model: selected_model.clone(),
        gate: selected_gate.clone(),
        suppressor_strength: selected_strength,
        simulator_gate: selected.simulator_gate.clone(),
        metrics: selected.metrics.clone(),
        gates: selected.gates.clone(),
        score: selected.score,
        passes: selected.passes,
        is_incumbent: selected.is_incumbent,
    };

    Ok(JointTuningResult {
        status: if decision == "apply_candidate" {
            "accepted"
        } else {
            "retained"
        }
        .to_string(),
        decision: decision.to_string(),
        apply_recommended: decision == "apply_candidate",
        withheld_for: None,
        holdout_passed: Some(holdout_improved),
        holdout_evaluated: Some(holdout_evaluated),
        holdout_gates,
        evidence_scope: Some(EVIDENCE_SCOPE),
        selection_split: Some(SELECTION_SPLIT_NOTE),
        training_frame_count: Some(noise_split.min(speech_split) / FRAME_SAMPLES),
        holdout_frame_count: Some(
            (simulation_noise.len() - noise_split).min(simulation_speech.len() - speech_split)
                / FRAME_SAMPLES,
        ),
        objective: Some(OBJECTIVE_ID),
        reason: None,
        reasons,
        candidate_count: candidates.len(),
        selected_candidate: Some(selected_candidate),
        suppressor_settings: Some(SuppressorConfig {
            enabled: incumbent_enabled,
            strength: selected_strength,
            model: selected_model,
            auto_tuned: decision == "apply_candidate",
        }),
        gate_settings: Some(selected_gate),
        runtime_ms: started.elapsed().as_secs_f64() * 1000.0,
        noise_floor_db: Some(measured_noise_floor),
        noise_floor_source: Some(noise_floor_source),
        gates: selected_gates,
        model_evaluations,
        model_selection_policy: Some(model_selection_metadata(&incumbent_model)),
        max_suppressor_latency_ms: latency_limit_ms,
        candidates,
        failure_reasons: failure_reasons.into_iter().take(4).collect(),
    })
}

/// Progress callback passed to native joint tuning.
pub type JointProgressCallback<'a> = &'a (dyn Fn(&str, i64) + Sync);

/// Pure-Rust entry point for Wave 2E (`voice_setup.rs`) and unit tests.
pub fn tune_gate_suppression_dynamics(
    noise_audio: &[f32],
    speech_audio: &[f32],
    input: &JointTuningInput,
    vad_probabilities: Option<&[f64]>,
    noise_vad_probabilities: Option<&[f64]>,
    cancel: Option<&AtomicBool>,
    progress: Option<JointProgressCallback<'_>>,
) -> Result<JointTuningResult, JointTuningError> {
    let is_cancelled = || cancel.is_some_and(|flag| flag.load(Ordering::Acquire));
    let on_progress = |msg: &str, pct: i64| {
        if let Some(cb) = progress {
            cb(msg, pct);
        }
    };
    run_joint_tuning_core(
        noise_audio,
        speech_audio,
        input,
        vad_probabilities,
        noise_vad_probabilities,
        None,
        None,
        cfg!(feature = "vad"),
        &is_cancelled,
        &on_progress,
        &|audio, probs, sim_gate, model, vad_avail| {
            run_native_suppressor(audio, probs, sim_gate, model, vad_avail)
        },
        &|audio, activity| run_native_downstream(audio, input, activity.to_vec()),
        &|audio, threshold, pre_gain| run_native_offline_vad(audio, threshold, pre_gain),
        &|_ns, _is_probs| 0,
    )
}

// ---------------------------------------------------------------------------
// Python serialization & bindings
// ---------------------------------------------------------------------------

fn gate_config_from_py(obj: &Bound<'_, PyAny>) -> PyResult<GateConfig> {
    let d = GateConfig::default();
    let gate_mode = match obj.call_method1("get", ("gate_mode",))? {
        v if v.is_none() => d.gate_mode,
        v => v.extract::<i64>()?,
    };
    Ok(GateConfig {
        enabled: py_map_bool(obj, "enabled", d.enabled)?,
        threshold_db: py_map_f64(obj, "threshold_db", d.threshold_db)?,
        range_db: py_map_f64(obj, "range_db", d.range_db)?,
        attack_ms: py_map_f64(obj, "attack_ms", d.attack_ms)?,
        release_ms: py_map_f64(obj, "release_ms", d.release_ms)?,
        gate_mode,
        vad_threshold: py_map_f64(obj, "vad_threshold", d.vad_threshold)?,
        vad_hold_time_ms: py_map_f64(obj, "vad_hold_time_ms", d.vad_hold_time_ms)?,
        vad_pre_gain: py_map_f64(obj, "vad_pre_gain", d.vad_pre_gain)?,
        auto_threshold_enabled: py_map_bool(
            obj,
            "auto_threshold_enabled",
            d.auto_threshold_enabled,
        )?,
        gate_margin_db: py_map_f64(obj, "gate_margin_db", d.gate_margin_db)?,
    })
}

fn gate_config_to_py<'py>(py: Python<'py>, gate: &GateConfig) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("enabled", gate.enabled)?;
    d.set_item("threshold_db", gate.threshold_db)?;
    d.set_item("range_db", gate.range_db)?;
    d.set_item("attack_ms", gate.attack_ms)?;
    d.set_item("release_ms", gate.release_ms)?;
    d.set_item("gate_mode", gate.gate_mode)?;
    d.set_item("vad_threshold", gate.vad_threshold)?;
    d.set_item("vad_hold_time_ms", gate.vad_hold_time_ms)?;
    d.set_item("vad_pre_gain", gate.vad_pre_gain)?;
    d.set_item("auto_threshold_enabled", gate.auto_threshold_enabled)?;
    d.set_item("gate_margin_db", gate.gate_margin_db)?;
    Ok(d)
}

fn sim_gate_to_py<'py>(
    py: Python<'py>,
    gate: &SimulatorGateSettings,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("gate_enabled", gate.gate_enabled)?;
    d.set_item("gate_vad_threshold", gate.gate_vad_threshold)?;
    d.set_item("gate_vad_hold_time_ms", gate.gate_vad_hold_time_ms)?;
    d.set_item("gate_vad_pre_gain", gate.gate_vad_pre_gain)?;
    d.set_item(
        "gate_auto_threshold_enabled",
        gate.gate_auto_threshold_enabled,
    )?;
    d.set_item("gate_margin_db", gate.gate_margin_db)?;
    d.set_item("gate_threshold_db", gate.gate_threshold_db)?;
    d.set_item("gate_attack_ms", gate.gate_attack_ms)?;
    d.set_item("gate_release_ms", gate.gate_release_ms)?;
    d.set_item("gate_range_db", gate.gate_range_db)?;
    d.set_item("gate_mode", gate.gate_mode)?;
    Ok(d)
}

fn metrics_to_py<'py>(py: Python<'py>, m: &CandidateMetrics) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("speech_retained_ratio", m.speech_retained_ratio)?;
    d.set_item("false_closure_rate", m.false_closure_rate)?;
    d.set_item("tail_retained_ratio", m.tail_retained_ratio)?;
    d.set_item("noise_attenuation_db", m.noise_attenuation_db)?;
    d.set_item("post_speech_noise_db", m.post_speech_noise_db)?;
    d.set_item(
        "post_speech_noise_frame_count",
        m.post_speech_noise_frame_count,
    )?;
    d.set_item("continuous_vad_available", m.continuous_vad_available)?;
    d.set_item("chatter_events", m.chatter_events)?;
    d.set_item("compressor_p95_db", m.compressor_p95_db)?;
    d.set_item("compressor_median_db", m.compressor_median_db)?;
    d.set_item("compressor_peak_db", m.compressor_peak_db)?;
    d.set_item("compressor_pumping_db", m.compressor_pumping_db)?;
    d.set_item("compressor_target_p95_db", m.compressor_target_p95_db)?;
    d.set_item("compressor_peak_cap_db", m.compressor_peak_cap_db)?;
    d.set_item("output_true_peak_db", m.output_true_peak_db)?;
    d.set_item("limiter_ceiling_db", m.limiter_ceiling_db)?;
    d.set_item("pre_limiter_headroom_db", m.pre_limiter_headroom_db)?;
    d.set_item("non_finite_output", m.non_finite_output)?;
    d.set_item("runtime_factor", m.runtime_factor)?;
    d.set_item("suppressor_latency_samples", m.suppressor_latency_samples)?;
    d.set_item("suppressor_latency_ms", m.suppressor_latency_ms)?;
    d.set_item("max_suppressor_latency_ms", m.max_suppressor_latency_ms)?;
    Ok(d)
}

fn gates_to_py<'py>(
    py: Python<'py>,
    gates: &BTreeMap<String, bool>,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    for (k, v) in gates {
        d.set_item(k, *v)?;
    }
    Ok(d)
}

fn candidate_to_py<'py>(
    py: Python<'py>,
    c: &EvaluatedJointCandidate,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("noise_model", &c.model)?;
    d.set_item("suppressor_strength", c.suppressor_strength)?;
    d.set_item("gate_settings", gate_config_to_py(py, &c.gate)?)?;
    d.set_item("score", c.score)?;
    d.set_item("passes", c.passes)?;
    d.set_item("metrics", metrics_to_py(py, &c.metrics)?)?;
    d.set_item("gates", gates_to_py(py, &c.gates)?)?;
    Ok(d)
}

fn policy_to_py<'py>(py: Python<'py>, p: &ModelSelectionPolicy) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("id", p.id)?;
    d.set_item("incumbent_model", &p.incumbent_model)?;
    d.set_item("candidate_models", &p.candidate_models)?;
    d.set_item("excluded_models", &p.excluded_models)?;
    d.set_item("reason", p.reason)?;
    Ok(d)
}

fn model_eval_to_py<'py>(py: Python<'py>, e: &ModelEvaluation) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("model", &e.model)?;
    d.set_item("status", &e.status)?;
    d.set_item("candidate_count", e.candidate_count)?;
    d.set_item("passing_candidate_count", e.passing_candidate_count)?;
    if let Some(s) = e.best_score {
        d.set_item("best_score", s)?;
    }
    if let Some(l) = e.best_latency_ms {
        d.set_item("best_latency_ms", l)?;
    }
    if let Some(ref r) = e.reason {
        d.set_item("reason", r)?;
    }
    Ok(d)
}

fn result_to_py(py: Python<'_>, res: &JointTuningResult) -> PyResult<Py<PyDict>> {
    let d = PyDict::new(py);
    if res.status == "withheld" {
        d.set_item("status", "withheld")?;
        d.set_item("decision", "retain_incumbent")?;
        d.set_item("apply_recommended", false)?;
        d.set_item("withheld_for", res.withheld_for.as_deref().unwrap_or(""))?;
        d.set_item("reasons", PyList::empty(py))?;
        return Ok(d.unbind());
    }

    d.set_item("status", &res.status)?;
    d.set_item("decision", &res.decision)?;
    d.set_item("apply_recommended", res.apply_recommended)?;
    if let Some(hp) = res.holdout_passed {
        d.set_item("holdout_passed", hp)?;
    }
    if let Some(he) = res.holdout_evaluated {
        d.set_item("holdout_evaluated", he)?;
        d.set_item("holdout_gates", gates_to_py(py, &res.holdout_gates)?)?;
    }
    d.set_item(
        "evidence_scope",
        res.evidence_scope.unwrap_or(EVIDENCE_SCOPE),
    )?;
    d.set_item(
        "selection_split",
        res.selection_split.unwrap_or(SELECTION_SPLIT_NOTE),
    )?;
    if let Some(tf) = res.training_frame_count {
        d.set_item("training_frame_count", tf)?;
    }
    if let Some(hf) = res.holdout_frame_count {
        d.set_item("holdout_frame_count", hf)?;
    }
    d.set_item("objective", res.objective.unwrap_or(OBJECTIVE_ID))?;
    if let Some(ref reason) = res.reason {
        d.set_item("reason", reason)?;
    }
    d.set_item("reasons", &res.reasons)?;
    d.set_item("candidate_count", res.candidate_count)?;
    match &res.selected_candidate {
        Some(sc) => d.set_item("selected_candidate", candidate_to_py(py, sc)?)?,
        None => d.set_item("selected_candidate", py.None())?,
    }
    if let Some(ref sup) = res.suppressor_settings {
        let sd = PyDict::new(py);
        sd.set_item("enabled", sup.enabled)?;
        sd.set_item("strength", sup.strength)?;
        sd.set_item("model", &sup.model)?;
        sd.set_item("auto_tuned", sup.auto_tuned)?;
        d.set_item("suppressor_settings", sd)?;
    }
    if let Some(ref gate) = res.gate_settings {
        d.set_item("gate_settings", gate_config_to_py(py, gate)?)?;
    }
    d.set_item("runtime_ms", res.runtime_ms)?;
    if let Some(nf) = res.noise_floor_db {
        d.set_item("noise_floor_db", nf)?;
    }
    if let Some(src) = res.noise_floor_source {
        d.set_item("noise_floor_source", src)?;
    }
    d.set_item("gates", gates_to_py(py, &res.gates)?)?;
    let evals_list = PyList::new(
        py,
        res.model_evaluations
            .iter()
            .map(|e| model_eval_to_py(py, e))
            .collect::<PyResult<Vec<_>>>()?,
    )?;
    d.set_item("model_evaluations", evals_list)?;
    if let Some(ref policy) = res.model_selection_policy {
        d.set_item("model_selection_policy", policy_to_py(py, policy)?)?;
    }
    d.set_item("max_suppressor_latency_ms", res.max_suppressor_latency_ms)?;
    d.set_item("latency_tradeoff", LATENCY_TRADEOFF_NOTE)?;
    let cands_list = PyList::new(
        py,
        res.candidates
            .iter()
            .map(|c| candidate_to_py(py, c))
            .collect::<PyResult<Vec<_>>>()?,
    )?;
    d.set_item("candidates", cands_list)?;
    if res.status != "unavailable" {
        d.set_item("failure_reasons", &res.failure_reasons)?;
    }
    Ok(d.unbind())
}

fn joint_error_to_py(py: Python<'_>, err: JointTuningError) -> PyErr {
    match err {
        JointTuningError::Cancelled => {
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
        JointTuningError::Value(msg) => PyValueError::new_err(msg),
        JointTuningError::Runtime(msg) => PyRuntimeError::new_err(msg),
    }
}

fn parse_py_f64_opt_vec(obj: Option<&Bound<'_, PyAny>>) -> PyResult<Option<Vec<f64>>> {
    obj.map(extract_f64_flat).transpose()
}

fn parse_py_f32_opt_vec(obj: Option<&Bound<'_, PyAny>>) -> PyResult<Option<Vec<f32>>> {
    obj.map(extract_f32_flat).transpose()
}

#[pyfunction]
#[pyo3(name = "joint_candidate_settings")]
pub(crate) fn py_joint_candidate_settings(
    py: Python<'_>,
    gate_settings: &Bound<'_, PyAny>,
    noise_floor_db: f64,
    threshold_delta_db: f64,
    release_delta_ms: f64,
) -> PyResult<(Py<PyDict>, Py<PyDict>)> {
    catch_panic(|| {
        let gate = gate_config_from_py(gate_settings)?;
        let (cg, sim) =
            candidate_settings(&gate, noise_floor_db, threshold_delta_db, release_delta_ms);
        Ok((
            gate_config_to_py(py, &cg)?.unbind(),
            sim_gate_to_py(py, &sim)?.unbind(),
        ))
    })
}

#[pyfunction]
#[pyo3(name = "joint_gates")]
pub(crate) fn py_joint_gates(
    py: Python<'_>,
    metrics: &Bound<'_, PyAny>,
    incumbent_metrics: Option<&Bound<'_, PyAny>>,
) -> PyResult<Py<PyDict>> {
    catch_panic(|| {
        let read = |obj: &Bound<'_, PyAny>| -> PyResult<CandidateMetrics> {
            Ok(CandidateMetrics {
                speech_retained_ratio: py_map_f64(obj, "speech_retained_ratio", 0.0)?,
                false_closure_rate: py_map_f64(obj, "false_closure_rate", 1.0)?,
                tail_retained_ratio: py_map_f64(obj, "tail_retained_ratio", 0.0)?,
                noise_attenuation_db: py_map_f64(obj, "noise_attenuation_db", 0.0)?,
                post_speech_noise_db: py_map_f64(obj, "post_speech_noise_db", 0.0)?,
                post_speech_noise_frame_count: py_map_f64(
                    obj,
                    "post_speech_noise_frame_count",
                    0.0,
                )?,
                continuous_vad_available: py_map_f64(obj, "continuous_vad_available", 0.0)?,
                chatter_events: py_map_f64(obj, "chatter_events", 0.0)?,
                compressor_p95_db: py_map_f64(obj, "compressor_p95_db", 0.0)?,
                compressor_median_db: py_map_f64(obj, "compressor_median_db", 0.0)?,
                compressor_peak_db: py_map_f64(obj, "compressor_peak_db", 0.0)?,
                compressor_pumping_db: py_map_f64(obj, "compressor_pumping_db", 0.0)?,
                compressor_target_p95_db: py_map_f64(obj, "compressor_target_p95_db", 3.5)?,
                compressor_peak_cap_db: py_map_f64(obj, "compressor_peak_cap_db", 8.0)?,
                output_true_peak_db: py_map_f64(obj, "output_true_peak_db", 0.0)?,
                limiter_ceiling_db: py_map_f64(obj, "limiter_ceiling_db", -0.5)?,
                pre_limiter_headroom_db: py_map_f64(obj, "pre_limiter_headroom_db", 0.0)?,
                non_finite_output: py_map_f64(obj, "non_finite_output", 0.0)?,
                runtime_factor: py_map_f64(obj, "runtime_factor", 0.0)?,
                suppressor_latency_samples: py_map_f64(obj, "suppressor_latency_samples", 0.0)?,
                suppressor_latency_ms: py_map_f64(obj, "suppressor_latency_ms", 0.0)?,
                max_suppressor_latency_ms: py_map_f64(
                    obj,
                    "max_suppressor_latency_ms",
                    DEFAULT_MAX_SUPPRESSOR_LATENCY_MS,
                )?,
            })
        };
        let m = read(metrics)?;
        let inc = incumbent_metrics.map(read).transpose()?;
        let g = compute_gates(&m, inc.as_ref());
        Ok(gates_to_py(py, &g)?.unbind())
    })
}

#[pyfunction]
#[pyo3(
    name = "tune_gate_suppression_dynamics",
    signature = (
        noise_audio,
        speech_audio,
        sample_rate,
        gate_settings,
        compressor_settings,
        eq_settings,
        deesser_settings,
        limiter_settings,
        *,
        vad_probabilities=None,
        noise_vad_probabilities=None,
        noise_model="rnnoise",
        suppressor_strength=1.0,
        suppressor_enabled=true,
        incumbent_settings=None,
        noise_floor_db=None,
        cancel_check=None,
        max_suppressor_latency_ms=DEFAULT_MAX_SUPPRESSOR_LATENCY_MS,
        progress_callback=None,
        withheld_for=None,
        simulation_noise_48k=None,
        simulation_speech_48k=None,
        model_order_override=None,
        suppressor_latencies_ms=None,
        simulator_available=true,
        suppressor_override=None,
        downstream_override=None,
        vad_override=None,
        disable_render_cache=false,
        workers=None
    )
)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn py_tune_gate_suppression_dynamics(
    py: Python<'_>,
    noise_audio: &Bound<'_, PyAny>,
    speech_audio: &Bound<'_, PyAny>,
    sample_rate: usize,
    gate_settings: &Bound<'_, PyAny>,
    compressor_settings: &Bound<'_, PyAny>,
    eq_settings: &Bound<'_, PyAny>,
    deesser_settings: &Bound<'_, PyAny>,
    limiter_settings: &Bound<'_, PyAny>,
    vad_probabilities: Option<&Bound<'_, PyAny>>,
    noise_vad_probabilities: Option<&Bound<'_, PyAny>>,
    noise_model: &str,
    suppressor_strength: f64,
    suppressor_enabled: bool,
    incumbent_settings: Option<&Bound<'_, PyAny>>,
    noise_floor_db: Option<f64>,
    cancel_check: Option<&Bound<'_, PyAny>>,
    max_suppressor_latency_ms: f64,
    progress_callback: Option<&Bound<'_, PyAny>>,
    withheld_for: Option<&str>,
    simulation_noise_48k: Option<&Bound<'_, PyAny>>,
    simulation_speech_48k: Option<&Bound<'_, PyAny>>,
    model_order_override: Option<Vec<String>>,
    suppressor_latencies_ms: Option<&Bound<'_, PyAny>>,
    simulator_available: bool,
    suppressor_override: Option<&Bound<'_, PyAny>>,
    downstream_override: Option<&Bound<'_, PyAny>>,
    vad_override: Option<&Bound<'_, PyAny>>,
    disable_render_cache: bool,
    workers: Option<usize>,
) -> PyResult<Py<PyDict>> {
    catch_panic(|| {
        let base_gate = gate_config_from_py(gate_settings)?;
        let requested_strength = super::clamp(suppressor_strength, 0.0, 1.0);
        let requested_model = canonical_noise_model(noise_model);
        let (incumbent_gate, incumbent_suppressor) = if let Some(inc) = incumbent_settings {
            let ig = match inc.call_method1("get", ("gate",))? {
                v if v.is_truthy()? => gate_config_from_py(&v)?,
                _ => base_gate.clone(),
            };
            let isup = match inc.call_method1("get", ("suppressor",))? {
                v if v.is_truthy()? => SuppressorConfig {
                    enabled: py_map_bool(&v, "enabled", suppressor_enabled)?,
                    strength: super::clamp(
                        py_map_f64(&v, "strength", requested_strength)?,
                        0.0,
                        1.0,
                    ),
                    model: match v.call_method1("get", ("model",))? {
                        m if m.is_none() => requested_model.clone(),
                        m => canonical_noise_model(&m.str()?.extract::<String>()?),
                    },
                    auto_tuned: false,
                },
                _ => SuppressorConfig {
                    enabled: suppressor_enabled,
                    strength: requested_strength,
                    model: requested_model.clone(),
                    auto_tuned: false,
                },
            };
            (ig, isup)
        } else {
            (
                base_gate.clone(),
                SuppressorConfig {
                    enabled: suppressor_enabled,
                    strength: requested_strength,
                    model: requested_model.clone(),
                    auto_tuned: false,
                },
            )
        };

        let deesser = parse_deesser_from_py(deesser_settings)?;
        let compressor = parse_compressor_from_py(compressor_settings)?;
        let limiter = parse_limiter_from_py(Some(limiter_settings))?;
        let compressor_target_p95_db =
            py_map_f64(compressor_settings, "target_p95_reduction_db", 3.5)?;
        let compressor_peak_cap_db = py_map_f64(compressor_settings, "peak_reduction_cap_db", 8.0)?;
        let latencies_map = if let Some(map_obj) = suppressor_latencies_ms {
            let mut map = BTreeMap::new();
            let items = map_obj.call_method0("items")?;
            for item in items.try_iter()? {
                let (k, v): (String, Bound<'_, PyAny>) = item?.extract()?;
                if !v.is_none() && !v.is_instance_of::<PyBool>() {
                    if let Ok(parsed) = v.extract::<f64>() {
                        if parsed.is_finite() && parsed >= 0.0 {
                            map.insert(canonical_noise_model(&k), parsed);
                        }
                    }
                }
            }
            Some(map)
        } else {
            None
        };

        let noise_vec = parse_py_f32_opt_vec(Some(noise_audio))?.unwrap_or_default();
        let speech_vec = parse_py_f32_opt_vec(Some(speech_audio))?.unwrap_or_default();
        let vad_vec = parse_py_f64_opt_vec(vad_probabilities)?;
        let noise_vad_vec = parse_py_f64_opt_vec(noise_vad_probabilities)?;
        let sim_noise_pre = simulation_noise_48k
            .map(|a| vec_f32_1d(a, "simulation_noise_48k"))
            .transpose()?;
        let sim_speech_pre = simulation_speech_48k
            .map(|a| vec_f32_1d(a, "simulation_speech_48k"))
            .transpose()?;

        // Parse EQ only when the native downstream simulator will run.
        let (eq_enabled, bands, correction_bands, tone_bands) = if downstream_override.is_none() {
            let parsed = parse_eq_settings_from_py(py, eq_settings, SIMULATION_RATE as f64)?;
            (
                parsed.enabled,
                parsed.bands,
                parsed.correction_bands,
                parsed.tone_bands,
            )
        } else {
            (
                true,
                std::array::from_fn(|i| {
                    let d = EqBandConfig::default_for_index(i);
                    (d.frequency_hz, d.gain_db, d.q)
                }),
                None,
                None,
            )
        };

        let input = JointTuningInput {
            sample_rate,
            base_gate,
            incumbent_gate,
            incumbent_suppressor,
            requested_model,
            requested_strength,
            compressor_target_p95_db,
            compressor_peak_cap_db,
            eq_enabled,
            bands,
            correction_bands,
            tone_bands,
            deesser,
            compressor,
            limiter,
            noise_floor_db,
            max_suppressor_latency_ms,
            withheld_for: withheld_for.map(|s| s.to_string()),
            workers: workers.unwrap_or_else(analysis_workers).max(1),
            model_order_override,
            suppressor_latencies_ms: latencies_map,
        };

        // Pre-clone optional Python callbacks as `Py<PyAny>` so they can be
        // called via `Python::attach` from `std::thread::scope` workers while
        // the GIL is detached everywhere else.
        let cancel_py: Option<Py<PyAny>> = cancel_check.map(|o| o.clone().unbind());
        let progress_py: Option<Py<PyAny>> = progress_callback.map(|o| o.clone().unbind());
        let sup_py: Option<Py<PyAny>> = suppressor_override.map(|o| o.clone().unbind());
        let down_py: Option<Py<PyAny>> = downstream_override.map(|o| o.clone().unbind());
        let vad_py: Option<Py<PyAny>> = vad_override.map(|o| o.clone().unbind());
        let unique_counter = std::sync::atomic::AtomicU64::new(1);

        let is_cancelled = || -> bool {
            let Some(ref cb) = cancel_py else {
                return false;
            };
            Python::attach(|py| {
                cb.bind(py)
                    .call0()
                    .and_then(|v| v.is_truthy())
                    .unwrap_or(false)
            })
        };
        let on_progress = |stage: &str, pct: i64| {
            if let Some(ref cb) = progress_py {
                Python::attach(|py| {
                    let _ = cb.bind(py).call1((stage, pct));
                });
            }
        };
        let run_suppressor = |audio: &[f32],
                              probs: &[f32],
                              sim_gate: &SimulatorGateSettings,
                              model: &str,
                              vad_avail: bool|
         -> Result<RenderedSuppressor, String> {
            match sup_py {
                None => run_native_suppressor(audio, probs, sim_gate, model, vad_avail),
                Some(ref cb) => Python::attach(|py| {
                    let audio_arr = to_py_f32_array(py, audio).map_err(|e| e.to_string())?;
                    let probs_arr = to_py_f32_array(py, probs).map_err(|e| e.to_string())?;
                    let sg_dict = sim_gate_to_py(py, sim_gate).map_err(|e| e.to_string())?;
                    let res = cb
                        .bind(py)
                        .call1((audio_arr, probs_arr, sg_dict, model, vad_avail))
                        .map_err(|e| e.to_string())?;
                    let out_obj = res
                        .call_method1("get", ("output_audio",))
                        .map_err(|e| e.to_string())?;
                    let out_vec =
                        vec_f32_1d(&out_obj, "output_audio").map_err(|e| e.to_string())?;
                    let dry_obj = res
                        .call_method1("get", ("dry_audio",))
                        .map_err(|e| e.to_string())?;
                    let dry_vec = vec_f32_1d(&dry_obj, "dry_audio").map_err(|e| e.to_string())?;
                    let act_rows = res
                        .call_method1("get", ("auto_makeup_activity",))
                        .map_err(|e| e.to_string())?
                        .extract::<Vec<(f64, f64, f64, f64)>>()
                        .map_err(|e| e.to_string())?;
                    let latency = match res.call_method1("get", ("suppressor_latency_samples",)) {
                        Ok(v) if !v.is_none() && !v.is_instance_of::<PyBool>() => {
                            let parsed = v
                                .py()
                                .get_type::<PyFloat>()
                                .call1((v,))
                                .and_then(|f| f.extract::<f64>())
                                .map_err(|_| {
                                    "native simulator did not report suppressor latency".to_string()
                                })?;
                            if !parsed.is_finite() || parsed < 0.0 || parsed != parsed.round() {
                                return Err(
                                    "native simulator returned an invalid suppressor latency"
                                        .to_string(),
                                );
                            }
                            parsed as usize
                        }
                        _ => {
                            return Err("native simulator returned an invalid suppressor latency"
                                .to_string());
                        }
                    };
                    let chatter = py_map_f64(&res, "gate_chatter_event_count", 0.0).unwrap_or(0.0);
                    let rt_ms = py_map_f64(&res, "runtime_ms", 0.0).unwrap_or(0.0);
                    Ok(RenderedSuppressor {
                        output_audio: out_vec,
                        dry_audio: Arc::new(dry_vec),
                        auto_makeup_activity: act_rows
                            .into_iter()
                            .map(|(a, b, c, d)| AutoMakeupActivityInput {
                                vad_probability: a,
                                vad_reliability: b,
                                noise_floor_db: c,
                                live_noise_reliability: d,
                            })
                            .collect(),
                        suppressor_latency_samples: latency,
                        gate_chatter_event_count: chatter,
                        runtime_ms: rt_ms,
                    })
                }),
            }
        };
        let run_downstream = |audio: &[f32],
                              activity: &[AutoMakeupActivityInput]|
         -> Result<DownstreamMetrics, String> {
            match down_py {
                None => run_native_downstream(audio, &input, activity.to_vec()),
                Some(ref cb) => Python::attach(|py| {
                    let audio_arr = to_py_f32_array(py, audio).map_err(|e| e.to_string())?;
                    let act_rows: Vec<(f64, f64, f64, f64)> = activity
                        .iter()
                        .map(|r| {
                            (
                                r.vad_probability,
                                r.vad_reliability,
                                r.noise_floor_db,
                                r.live_noise_reliability,
                            )
                        })
                        .collect();
                    let res = cb
                        .bind(py)
                        .call1((audio_arr, act_rows))
                        .map_err(|e| e.to_string())?;
                    let backend_ok = res
                        .call_method1("get", ("simulation_backend",))
                        .ok()
                        .and_then(|v| v.extract::<String>().ok())
                        .as_deref()
                        == Some("rust");
                    if !backend_ok {
                        return Err("native downstream simulator is unavailable".to_string());
                    }
                    let finite_or = |key: &str, default: f64| -> f64 {
                        py_map_opt_f64(&res, key)
                            .ok()
                            .flatten()
                            .filter(|v| v.is_finite())
                            .unwrap_or(default)
                    };
                    let nf = match res.call_method1("get", ("non_finite_output",)) {
                        Ok(v) if !v.is_none() => v.is_truthy().unwrap_or(true),
                        _ => true,
                    };
                    Ok(DownstreamMetrics {
                        compressor_p95_db: finite_or("compressor_gain_reduction_p95_db", 120.0),
                        compressor_median_db: finite_or(
                            "compressor_gain_reduction_median_db",
                            120.0,
                        ),
                        compressor_peak_db: finite_or("compressor_gain_reduction_db", 120.0),
                        compressor_pumping_db: finite_or("compressor_pumping_score_db", 120.0),
                        output_true_peak_db: finite_or("output_true_peak_db", 120.0),
                        limiter_ceiling_db: finite_or(
                            "limiter_effective_ceiling_db",
                            input.limiter.ceiling_db,
                        ),
                        pre_limiter_headroom_db: finite_or(
                            "pre_limiter_true_peak_headroom_db",
                            -120.0,
                        ),
                        non_finite_output: nf,
                        candidate_runtime_ms: finite_or("candidate_runtime_ms", 0.0),
                    })
                }),
            }
        };
        let run_vad = |audio: &[f32], threshold: f64, pre_gain: f64| -> Option<Vec<f64>> {
            match vad_py {
                None => run_native_offline_vad(audio, threshold, pre_gain),
                Some(ref cb) => Python::attach(|py| {
                    let audio_arr = to_py_f32_array(py, audio).ok()?;
                    let res = cb.bind(py).call1((audio_arr, threshold, pre_gain)).ok()?;
                    let (raw, backend): (Bound<'_, PyAny>, String) = res.extract().ok()?;
                    if backend != "silero" || raw.is_none() {
                        return None;
                    }
                    extract_f64_flat(&raw).ok()
                }),
            }
        };
        let array_id = |ns: &str, is_probs: bool| -> u64 {
            if disable_render_cache {
                unique_counter.fetch_add(1, Ordering::Relaxed)
            } else {
                let mut id = if ns == "training" { 100 } else { 200 };
                if is_probs {
                    id += 1;
                }
                id
            }
        };

        let result = py
            .detach(|| {
                run_joint_tuning_core(
                    &noise_vec,
                    &speech_vec,
                    &input,
                    vad_vec.as_deref(),
                    noise_vad_vec.as_deref(),
                    sim_noise_pre.as_deref(),
                    sim_speech_pre.as_deref(),
                    simulator_available,
                    &is_cancelled,
                    &on_progress,
                    &run_suppressor,
                    &run_downstream,
                    &run_vad,
                    &array_id,
                )
            })
            .map_err(|err| joint_error_to_py(py, err))?;

        result_to_py(py, &result)
    })
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add(
        "JOINT_DEFAULT_MAX_SUPPRESSOR_LATENCY_MS",
        DEFAULT_MAX_SUPPRESSOR_LATENCY_MS,
    )?;
    m.add_function(wrap_pyfunction!(py_joint_candidate_settings, m)?)?;
    m.add_function(wrap_pyfunction!(py_joint_gates, m)?)?;
    m.add_function(wrap_pyfunction!(py_tune_gate_suppression_dynamics, m)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn canonical_model_and_selection_policy_retain_deepfilter_family() {
        assert_eq!(canonical_noise_model("DeepFilterNet-LL"), "deepfilter-ll");
        assert_eq!(canonical_noise_model("deepfilternet"), "deepfilter");
        let policy = model_selection_metadata("deepfilter-ll");
        assert_eq!(policy.id, DEEPFILTER_SELECTION_POLICY);
        assert_eq!(policy.excluded_models, vec!["rnnoise".to_string()]);
        assert_eq!(
            model_order("deepfilter-ll"),
            vec!["deepfilter-ll", "deepfilter"]
        );
        assert_eq!(
            model_order("rnnoise"),
            vec!["rnnoise", "deepfilter-ll", "deepfilter"]
        );
    }

    #[test]
    fn join_captures_preserves_partial_frame_padding() {
        let speech = vec![0.1_f32; 481];
        let noise = vec![0.001_f32; 477];
        let (audio, probs, noise_start) = join_captures(&speech, &noise, &[0.2, 0.8], &[0.1]);
        assert_eq!(noise_start, 960);
        assert_eq!(audio.len(), 960 + 477);
        assert!(audio[481..960].iter().all(|&s| s == 0.0));
        assert_eq!(probs, vec![0.2, 0.8, 0.1]);
    }

    #[test]
    fn candidate_settings_clamps_to_rust_config_ranges() {
        let gate = GateConfig {
            enabled: true,
            gate_mode: 1,
            auto_threshold_enabled: false,
            threshold_db: -40.0,
            release_ms: 1.0,
            attack_ms: 0.01,
            vad_threshold: 0.99,
            range_db: 36.0,
            ..GateConfig::default()
        };
        let (_cg, sim) = candidate_settings(&gate, -60.0, 0.0, 0.0);
        assert!(sim.gate_release_ms >= defaults::GATE_RELEASE_MIN_MS);
        assert!(sim.gate_attack_ms >= defaults::GATE_ATTACK_MIN_MS);
        assert!((defaults::VAD_THRESHOLD_MIN..=defaults::VAD_THRESHOLD_MAX)
            .contains(&sim.gate_vad_threshold));
    }

    #[test]
    fn core_reuses_full_wet_renders_and_handles_post_speech_noise_gate() {
        use std::sync::atomic::AtomicUsize;

        let noise = vec![0.001_f32; 96_000];
        let speech = vec![0.1_f32; 19_200];
        let vad = vec![1.0_f64; 100];
        let noise_vad = vec![0.0_f64; 100];
        let calls = AtomicUsize::new(0);
        let input = JointTuningInput {
            sample_rate: 48_000,
            base_gate: GateConfig::default(),
            incumbent_gate: GateConfig::default(),
            incumbent_suppressor: SuppressorConfig {
                enabled: true,
                strength: 0.5,
                model: "rnnoise".to_string(),
                auto_tuned: false,
            },
            requested_model: "rnnoise".to_string(),
            requested_strength: 0.5,
            compressor_target_p95_db: 3.5,
            compressor_peak_cap_db: 8.0,
            eq_enabled: false,
            bands: std::array::from_fn(|i| {
                let d = EqBandConfig::default_for_index(i);
                (d.frequency_hz, d.gain_db, d.q)
            }),
            correction_bands: None,
            tone_bands: None,
            deesser: DeesserConfig::default(),
            compressor: CompressorConfig::default(),
            limiter: LimiterConfig::default(),
            noise_floor_db: None,
            max_suppressor_latency_ms: 35.0,
            withheld_for: None,
            workers: 4,
            model_order_override: Some(vec!["rnnoise".to_string()]),
            suppressor_latencies_ms: None,
        };
        let res = run_joint_tuning_core(
            &noise,
            &speech,
            &input,
            Some(&vad),
            Some(&noise_vad),
            None,
            None,
            true,
            &|| false,
            &|_, _| {},
            &|audio, _probs, _sg, _model, _va| {
                calls.fetch_add(1, Ordering::Relaxed);
                let wet: Vec<f32> = audio
                    .iter()
                    .map(|&s| s * if s.abs() < 0.01 { 0.4 } else { 0.98 })
                    .collect();
                let frames = audio.len().div_ceil(FRAME_SAMPLES);
                Ok(RenderedSuppressor {
                    output_audio: wet,
                    dry_audio: Arc::new(audio.to_vec()),
                    auto_makeup_activity: vec![
                        AutoMakeupActivityInput {
                            vad_probability: 0.8,
                            vad_reliability: 1.0,
                            noise_floor_db: -60.0,
                            live_noise_reliability: 0.0,
                        };
                        frames
                    ],
                    suppressor_latency_samples: 480,
                    gate_chatter_event_count: 0.0,
                    runtime_ms: 0.0,
                })
            },
            &|_audio, _act| {
                Ok(DownstreamMetrics {
                    compressor_p95_db: 0.0,
                    compressor_median_db: 0.0,
                    compressor_peak_db: 0.0,
                    compressor_pumping_db: 0.0,
                    output_true_peak_db: -3.0,
                    limiter_ceiling_db: -0.5,
                    pre_limiter_headroom_db: 2.0,
                    non_finite_output: false,
                    candidate_runtime_ms: 0.0,
                })
            },
            &|_audio, _th, _g| None,
            &|ns, is_probs| (if ns == "training" { 10 } else { 20 }) + u64::from(is_probs),
        )
        .expect("tuning succeeds");
        assert!(res.apply_recommended);
        // Incumbent deduplicates with delta (0, 0, 0), leaving 9 unique candidates
        // across 7 unique training gate configs + 2 holdout renders = 9 suppressor calls.
        assert_eq!(res.candidate_count, 9);
        assert_eq!(calls.load(Ordering::Relaxed), 9);
        assert_eq!(res.holdout_passed, Some(true));
    }

    #[test]
    fn withheld_and_cancelled_behave_as_specified() {
        let noise = vec![0.001_f32; 48_000];
        let speech = vec![0.1_f32; 48_000];
        let input = JointTuningInput {
            sample_rate: 48_000,
            base_gate: GateConfig::default(),
            incumbent_gate: GateConfig::default(),
            incumbent_suppressor: SuppressorConfig {
                enabled: true,
                strength: 1.0,
                model: "rnnoise".to_string(),
                auto_tuned: false,
            },
            requested_model: "rnnoise".to_string(),
            requested_strength: 1.0,
            compressor_target_p95_db: 3.5,
            compressor_peak_cap_db: 8.0,
            eq_enabled: false,
            bands: std::array::from_fn(|i| {
                let d = EqBandConfig::default_for_index(i);
                (d.frequency_hz, d.gain_db, d.q)
            }),
            correction_bands: None,
            tone_bands: None,
            deesser: DeesserConfig::default(),
            compressor: CompressorConfig::default(),
            limiter: LimiterConfig::default(),
            noise_floor_db: None,
            max_suppressor_latency_ms: 35.0,
            withheld_for: Some("questionable_noise_reference".to_string()),
            workers: 2,
            model_order_override: None,
            suppressor_latencies_ms: None,
        };
        let res = tune_gate_suppression_dynamics(&noise, &speech, &input, None, None, None, None)
            .expect("withheld returns Ok");
        assert_eq!(res.status, "withheld");
        assert_eq!(
            res.withheld_for.as_deref(),
            Some("questionable_noise_reference")
        );
        assert!(!res.apply_recommended);

        let cancel = AtomicBool::new(true);
        let err = tune_gate_suppression_dynamics(
            &noise,
            &speech,
            &input,
            None,
            None,
            Some(&cancel),
            None,
        )
        .expect_err("cancelled returns Err");
        assert_eq!(err, JointTuningError::Cancelled);
    }

    #[cfg(feature = "vad")]
    #[test]
    fn native_end_to_end_rnnoise_tuning_runs_without_python() {
        let sr = 48_000usize;
        let noise: Vec<f32> = (0..sr * 2)
            .map(|i| 0.002 * ((i as f32 * 0.37).sin()))
            .collect();
        let speech: Vec<f32> = (0..sr)
            .map(|i| {
                let t = i as f64 / sr as f64;
                let env = 0.5 + 0.5 * (std::f64::consts::TAU * 3.0 * t).sin();
                (0.12 * env * (std::f64::consts::TAU * 180.0 * t).sin()) as f32
            })
            .collect();
        let input = JointTuningInput {
            sample_rate: sr,
            base_gate: GateConfig::default(),
            incumbent_gate: GateConfig::default(),
            incumbent_suppressor: SuppressorConfig {
                enabled: true,
                strength: 1.0,
                model: "rnnoise".to_string(),
                auto_tuned: false,
            },
            requested_model: "rnnoise".to_string(),
            requested_strength: 1.0,
            compressor_target_p95_db: 3.5,
            compressor_peak_cap_db: 8.0,
            eq_enabled: false,
            bands: std::array::from_fn(|i| {
                let d = EqBandConfig::default_for_index(i);
                (d.frequency_hz, d.gain_db, d.q)
            }),
            correction_bands: None,
            tone_bands: None,
            deesser: DeesserConfig::default(),
            compressor: CompressorConfig::default(),
            limiter: LimiterConfig::default(),
            noise_floor_db: None,
            max_suppressor_latency_ms: 35.0,
            withheld_for: None,
            workers: 2,
            model_order_override: Some(vec!["rnnoise".to_string()]),
            suppressor_latencies_ms: None,
        };
        let res = tune_gate_suppression_dynamics(&noise, &speech, &input, None, None, None, None)
            .expect("native rnnoise tuning succeeds");
        assert!(res.candidate_count >= 1);
        assert!(matches!(res.status.as_str(), "accepted" | "retained"));
    }
}
