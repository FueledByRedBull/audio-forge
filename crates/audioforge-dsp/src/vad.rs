//! Voice Activity Detection using Silero VAD
//!
//! Silero VAD is a lightweight neural network model for speech detection.
//! Model: https://github.com/snakers4/silero-vad
//!
//! CRITICAL: Silero VAD v6.3 (16 kHz op15) is a STATEFUL model. Each inference call takes
//! one combined recurrent `state` tensor ([2, 1, 128]) and returns the next one
//! as `stateN`; the input is 64 samples of rolling context plus a 512-sample
//! frame (576 samples at 16 kHz). Only the pinned model's SHA-256 identifies it.

use ndarray::{Array3, ArrayView1, ArrayView2};
use ort::{session::builder::GraphOptimizationLevel, session::Session, value::TensorRef};
use std::env;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};

#[cfg(test)]
use super::ort_init::{ORT_TELEMETRY_INIT_ERROR, ORT_TELEMETRY_POLICY};
use super::sha256::sha256_hex;
use super::util::unit_or;
use thiserror::Error;

/// Gate operating modes
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GateMode {
    /// Traditional gate using only level threshold
    ThresholdOnly,
    /// Hybrid: gate opens when level exceeded OR speech detected
    VadAssisted,
    /// VAD-only: gate opens solely based on speech probability
    VadOnly,
}

impl GateMode {
    /// The mode for its wire value (0, 1 or 2), as Python and the atomics carry it.
    pub fn from_u8(value: u8) -> Option<Self> {
        match value {
            0 => Some(Self::ThresholdOnly),
            1 => Some(Self::VadAssisted),
            2 => Some(Self::VadOnly),
            _ => None,
        }
    }
}

/// Silero VAD sample rate (model trained at 16kHz)
const SILERO_SAMPLE_RATE: u32 = 16000;
/// Silero VAD window size (512 samples at 16kHz = 32ms)
const SILERO_WINDOW_SIZE: usize = 512;
/// Silero VAD v5.0+ rolling context at 16kHz (4ms).
const SILERO_CONTEXT_SIZE: usize = 64;
/// ONNX input combines the prior context and current inference window.
const SILERO_MODEL_INPUT_SIZE: usize = SILERO_CONTEXT_SIZE + SILERO_WINDOW_SIZE;
/// Platt-style calibration fitted on the deterministic AudioForge calibration
/// split for Silero v6.2.1 and validated on the speaker-disjoint general split
/// plus an external 44-speaker child corpus; retained for Silero v6.3.
const SILERO_CALIBRATION_A: f32 = 0.692_287_7;
const SILERO_CALIBRATION_B: f32 = 0.086_123_86;
const VAD_INPUT_COMPACT_THRESHOLD: usize = 4096;
const NOISE_FLOOR_HISTORY_FRAMES: usize = 250;
const NOISE_FLOOR_BIN_COUNT: usize = 61;
const NOISE_FLOOR_BIN_MIN_DB: f32 = -80.0;
const NOISE_FLOOR_BIN_STEP_DB: f32 = 1.0;
const NOISE_FLOOR_ELIGIBLE_PROB_MAX: f32 = 0.3;
/// Noise-floor history is sampled at a fixed audio cadence so callback block
/// size does not change the adaptation speed.
const NOISE_FLOOR_UPDATE_MS: f32 = 10.0;
const NOISE_FLOOR_UP_SLEW_DB_PER_UPDATE: f32 = 0.5;
const NOISE_FLOOR_DOWN_SLEW_DB_PER_UPDATE: f32 = 0.1;
/// A sustained near-full-scale model window can poison Silero's recurrent
/// state. Keep this recovery trigger narrow so ordinary speech is untouched.
const VAD_SEVERE_RMS_START_DB: f32 = -6.0;
const VAD_SEVERE_RMS_END_DB: f32 = -18.0;
const VAD_SEVERE_MIN_FRAMES: u16 = 8;
/// A confident speech run establishes a relative level reference. A long,
/// quiet low-confidence tail then marks a speech boundary and clears only the
/// recurrent model state. Relative levels cover attenuated clipped speech
/// without treating ordinary medium-level speech as overload.
const VAD_SPEECH_END_CONFIDENT_PROB_MIN: f32 = 0.65;
const VAD_SPEECH_END_LOW_PROB_MAX: f32 = 0.20;
const VAD_SPEECH_END_LEVEL_DROP_DB: f32 = 12.0;
const VAD_SPEECH_END_MIN_FRAMES: u16 = 8;
const VAD_RESAMPLER_MIN_TAPS: i32 = 31;
/// Duration of one Silero VAD frame at 16 kHz (512 / 16000 = 32 ms).
const SILERO_FRAME_MS: f32 = (SILERO_WINDOW_SIZE as f32 / SILERO_SAMPLE_RATE as f32) * 1000.0;
/// Probability smoothing time constant (`32 / ln(2) ~= 46.166 ms`) yielding an
/// exact 0.5 per-frame smoothing alpha at the 32 ms Silero frame cadence.
const VAD_SMOOTHING_TAU_MS: f32 = SILERO_FRAME_MS / std::f32::consts::LN_2;

/// Scale the Hann-windowed anti-aliasing FIR tap count with decimation ratio:
/// 31 taps at 48k->16k, 61 at 96k->16k, 121 at 192k->16k.
fn resample_taps_for_ratio(ratio: f32) -> i32 {
    let raw = (2.0 * 5.0 / ratio.max(1.0 / 32.0)).ceil() as usize;
    (raw | 1).max(VAD_RESAMPLER_MIN_TAPS as usize) as i32
}
/// LSTM hidden dimension
const LSTM_HIDDEN_DIM: usize = 64;
/// Number of LSTM layers
const LSTM_NUM_LAYERS: usize = 2;
/// Combined state dimension (h + c concatenated)
const LSTM_STATE_DIM: usize = LSTM_HIDDEN_DIM * 2; // 128
const SILERO_SR_TENSOR: [i64; 1] = [SILERO_SAMPLE_RATE as i64];

/// Errors related to VAD processing
#[derive(Debug, Error)]
pub enum VadError {
    #[error("Failed to load VAD model: {0}")]
    ModelLoadError(String),

    #[error("VAD model not found at {0}")]
    ModelNotFound(String),

    #[error("Invalid input size: expected {expected} samples, got {actual}")]
    InvalidInputSize { expected: usize, actual: usize },

    #[error("Unsupported VAD sample rate: {0} Hz")]
    InvalidSampleRate(u32),

    #[error("ONNX Runtime error: {0}")]
    OnnxError(String),

    #[error("VAD feature not enabled (build with --features vad)")]
    NotEnabled,
}

fn ensure_ort_telemetry_disabled() -> Result<&'static ort::environment::Environment, VadError> {
    crate::ort_init::ensure_ort_telemetry_disabled().map_err(VadError::ModelLoadError)
}

struct SileroIoLayout {
    in_input: usize,
    in_sr: usize,
    in_state: usize,
    out_prob: usize,
    out_state_n: usize,
}

const MAX_POOLED_SILERO_VADS_PER_KEY: usize = 8;

type SileroPoolKey = (u32, PathBuf, u64, Option<std::time::SystemTime>);
type SileroPool = std::collections::HashMap<SileroPoolKey, Vec<SileroVAD>>;

fn offline_silero_vad_pool() -> &'static Mutex<SileroPool> {
    static POOL: OnceLock<Mutex<SileroPool>> = OnceLock::new();
    POOL.get_or_init(|| Mutex::new(std::collections::HashMap::new()))
}

/// Borrow a pooled offline [`SileroVAD`] instance keyed by
/// `(sample_rate, canonical_model_path, file_len, mtime)`.
///
/// Respects `VAD_MODEL_PATH` overrides so tests swapping model files never
/// reuse a stale cached session. Returns the instance to the pool only when
/// `f` returns `Ok`.
pub fn with_cached_offline_silero_vad<R, F>(
    sample_rate: u32,
    threshold: f32,
    f: F,
) -> Result<R, String>
where
    F: FnOnce(&mut SileroVAD) -> Result<R, String>,
{
    let model_path =
        SileroVAD::find_model_path(env::var("VAD_MODEL_PATH").ok()).map_err(|e| e.to_string())?;
    let meta = std::fs::metadata(&model_path)
        .map_err(|e| format!("Failed to stat VAD model {}: {e}", model_path.display()))?;
    let key_path = std::fs::canonicalize(&model_path).unwrap_or(model_path);
    let key: SileroPoolKey = (sample_rate, key_path, meta.len(), meta.modified().ok());

    let cached = {
        let mut pool = offline_silero_vad_pool()
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        pool.get_mut(&key).and_then(Vec::pop)
    };

    let mut vad = match cached {
        Some(instance) => instance,
        None => SileroVAD::new(sample_rate, threshold).map_err(|e| e.to_string())?,
    };
    vad.reset();
    vad.set_threshold(threshold);
    vad.set_pre_gain(1.0);

    let result = f(&mut vad);
    if result.is_ok() {
        let mut pool = offline_silero_vad_pool()
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let entries = pool.entry(key).or_default();
        if entries.len() < MAX_POOLED_SILERO_VADS_PER_KEY {
            entries.push(vad);
        }
    }
    result
}

/// Silero VAD for voice activity detection
///
/// IMPORTANT: This is a stateful model. The combined recurrent `state` tensor
/// must persist between inference calls for accurate detection.
pub struct SileroVAD {
    /// ONNX Runtime session
    session: Session,
    /// Validated positional input/output tensor indices
    io: SileroIoLayout,
    /// Target sample rate (input audio rate, will be resampled to 16kHz)
    sample_rate: u32,
    /// Speech probability threshold (0.0-1.0)
    threshold: f32,
    /// Resampling ratio (silero_sr / target_sr)
    resample_ratio: f32,
    /// Window-specific sinc weights; built once because the input rate and
    /// Silero window size do not change after construction.
    resample_kernel: Option<ResampleKernel>,
    /// Internal buffer for accumulating samples
    buffer: Vec<f32>,
    /// Read cursor into the accumulated input buffer
    buffer_read_pos: usize,
    /// Number of input-rate samples consumed by completed model windows.
    ///
    /// The worker uses this to timestamp a probability against the source
    /// audio rather than against the worker's publication time.
    processed_input_samples: u64,
    /// Reusable input-rate window scratch
    input_window: Vec<f32>,
    /// Reusable 16kHz model input containing context plus the current frame
    gained_audio: [f32; SILERO_MODEL_INPUT_SIZE],
    /// Reusable fixed-size inference window
    audio_512: [f32; SILERO_WINDOW_SIZE],
    /// Rolling raw-audio context required by the Silero v5.0+ ONNX wrapper
    context_audio: [f32; SILERO_CONTEXT_SIZE],
    /// Reusable resample scratch
    resample_scratch: Vec<f32>,
    /// Combined LSTM state (h and c concatenated) - shape [2, 1, 128]
    /// Silero VAD uses a single combined state instead of separate h/c
    state: Array3<f32>,
    /// Moving average of speech probability (for smoothing)
    smoothed_prob: f32,
    /// Whether at least one inference result has been produced.
    has_inference: bool,
    /// Smoothing factor for probability (0-1)
    smoothing: f32,
    /// Pre-gain applied to audio before VAD processing (boosts weak signals)
    pre_gain: f32,
    /// Consecutive severe-level model windows not yet followed by recovery.
    severe_rms_frames: u16,
    /// Whether a sustained severe-level run has completed and awaits recovery.
    severe_rms_armed: bool,
    /// Highest effective model-window level during the current speech run.
    speech_end_anchor_db: Option<f32>,
    /// Consecutive low-confidence frames below the relative speech-end level.
    speech_end_low_frames: u16,
}

impl SileroVAD {
    /// Find Silero VAD model file
    fn find_model_path(env_override: Option<String>) -> Result<PathBuf, VadError> {
        // 1. Check environment variable. The bootstrap points it at the bundled
        // model, so an explicit path that is missing is an error rather than a
        // silent fall-through to a CWD-relative model.
        if let Some(path) = env_override {
            let path_buf = PathBuf::from(&path);
            if path_buf.exists() {
                return Ok(path_buf);
            }
            return Err(VadError::ModelNotFound(format!(
                "VAD_MODEL_PATH points to a missing file: {path}"
            )));
        }

        // 2. Check ./models/ directory
        let local_model = PathBuf::from("models/silero_vad.onnx");
        if local_model.exists() {
            return Ok(local_model);
        }

        // 3. Check ../models/ and ../../models/ directories (for workspace dev builds)
        for relative in ["../models/silero_vad.onnx", "../../models/silero_vad.onnx"] {
            let candidate = PathBuf::from(relative);
            if candidate.exists() {
                return Ok(candidate);
            }
        }

        // 4. Check user data directories
        #[cfg(any(target_os = "linux", target_os = "macos"))]
        {
            if let Ok(home) = env::var("HOME") {
                let user_model =
                    PathBuf::from(format!("{}/.local/share/audioforge/silero_vad.onnx", home));
                if user_model.exists() {
                    return Ok(user_model);
                }
            }
        }

        #[cfg(target_os = "windows")]
        {
            if let Ok(appdata) = env::var("LOCALAPPDATA") {
                let user_model =
                    PathBuf::from(format!("{}/audioforge/models/silero_vad.onnx", appdata));
                if user_model.exists() {
                    return Ok(user_model);
                }
            }
        }

        Err(VadError::ModelNotFound(
            "Silero VAD model not found. Download silero_vad.onnx from \
             https://github.com/snakers4/silero-vad/tree/master/files \
             and place in ./models/silero_vad.onnx or set VAD_MODEL_PATH"
                .to_string(),
        ))
    }

    /// Create a new Silero VAD instance using the default model lookup order.
    ///
    /// # Arguments
    /// * `sample_rate` - Audio sample rate (typically 48000)
    /// * `threshold` - Speech probability threshold (0.0-1.0), default 0.5
    pub fn new(sample_rate: u32, threshold: f32) -> Result<Self, VadError> {
        let model_path = Self::find_model_path(env::var("VAD_MODEL_PATH").ok())?;
        Self::new_from_path(sample_rate, threshold, &model_path)
    }

    /// Create a new Silero VAD instance from an explicit pinned model path.
    pub fn new_from_path(
        sample_rate: u32,
        threshold: f32,
        model_path: &Path,
    ) -> Result<Self, VadError> {
        // The native worker consumes complete input-rate windows. Require an
        // integral 512-sample-at-16-kHz conversion so a rate such as 44.1 kHz
        // cannot accumulate a one-sample truncation on every model frame.
        let has_integral_model_window = (u64::from(sample_rate) * SILERO_WINDOW_SIZE as u64)
            .is_multiple_of(u64::from(SILERO_SAMPLE_RATE));
        if !(8_000..=192_000).contains(&sample_rate) || !has_integral_model_window {
            return Err(VadError::InvalidSampleRate(sample_rate));
        }
        let env = ensure_ort_telemetry_disabled()?;
        // Hash and load the same bytes so the file cannot change in between.
        let model_bytes = cached_pinned_silero_model(model_path)?;

        // Create ONNX Runtime session with ort 2.0 API
        let session = Session::builder(env)
            .map_err(|e| {
                VadError::ModelLoadError(format!("Failed to create session builder: {}", e))
            })?
            .with_optimization_level(GraphOptimizationLevel::Level3)
            .map_err(|e| {
                VadError::ModelLoadError(format!("Failed to set optimization level: {}", e))
            })?
            // Run this small 32 ms workload on the caller to avoid an idle
            // spinning pool in the realtime path.
            .with_intra_threads(1)
            .map_err(|e| {
                VadError::ModelLoadError(format!("Failed to set intra-op thread count: {}", e))
            })?
            .with_inter_threads(1)
            .map_err(|e| {
                VadError::ModelLoadError(format!("Failed to set inter-op thread count: {}", e))
            })?
            .with_intra_op_spinning(false)
            .map_err(|e| {
                VadError::ModelLoadError(format!("Failed to disable intra-op spinning: {}", e))
            })?
            .with_inter_op_spinning(false)
            .map_err(|e| {
                VadError::ModelLoadError(format!("Failed to disable inter-op spinning: {}", e))
            })?
            .with_memory_pattern(true)
            .map_err(|e| {
                VadError::ModelLoadError(format!("Failed to enable memory pattern: {}", e))
            })?
            .commit_from_memory(&model_bytes)
            .map_err(|e| {
                VadError::ModelLoadError(format!(
                    "Failed to load model from {:?}: {}",
                    model_path, e
                ))
            })?;
        let io = validate_silero_outlets(&session)?;

        // Calculate resampling ratio and preallocate reusable buffers.
        let resample_ratio = SILERO_SAMPLE_RATE as f32 / sample_rate as f32;
        let window_size = ((SILERO_WINDOW_SIZE as f32 * sample_rate as f32)
            / SILERO_SAMPLE_RATE as f32)
            .ceil() as usize;
        let resample_kernel = (sample_rate != SILERO_SAMPLE_RATE)
            .then(|| ResampleKernel::new(window_size, resample_ratio));

        // Initialize combined LSTM state to zeros - shape [2, 1, 128]
        // Silero VAD uses a single combined state (h and c concatenated)
        let state = Array3::<f32>::zeros((LSTM_NUM_LAYERS, 1, LSTM_STATE_DIM));

        Ok(Self {
            session,
            io,
            sample_rate,
            threshold: unit_or(threshold, DEFAULT_VAD_THRESHOLD),
            resample_ratio,
            resample_kernel,
            buffer: Vec::with_capacity(window_size * 4),
            buffer_read_pos: 0,
            processed_input_samples: 0,
            input_window: Vec::with_capacity(window_size),
            gained_audio: [0.0; SILERO_MODEL_INPUT_SIZE],
            audio_512: [0.0; SILERO_WINDOW_SIZE],
            context_audio: [0.0; SILERO_CONTEXT_SIZE],
            resample_scratch: Vec::with_capacity(SILERO_WINDOW_SIZE),
            state,
            smoothed_prob: 0.0,
            has_inference: false,
            smoothing: 1.0 - (-SILERO_FRAME_MS / VAD_SMOOTHING_TAU_MS).exp(),
            pre_gain: 1.0, // Default: no gain boost
            severe_rms_frames: 0,
            severe_rms_armed: false,
            speech_end_anchor_db: None,
            speech_end_low_frames: 0,
        })
    }

    /// Get required window size for this sample rate
    pub fn window_size(&self) -> usize {
        // We need SILERO_WINDOW_SIZE samples at 16kHz
        // At our sample rate: window_size * (sample_rate / 16000)
        ((SILERO_WINDOW_SIZE as f32 * self.sample_rate as f32) / SILERO_SAMPLE_RATE as f32).ceil()
            as usize
    }

    /// Process audio samples and return speech probability
    pub fn process(&mut self, samples: &[f32]) -> Result<f32, VadError> {
        self.buffer.extend_from_slice(samples);
        let window_size = self.window_size();

        // Check if we have enough samples for inference
        if self.available_samples() < window_size {
            return Ok(self.current_probability());
        }

        self.process_window(window_size)
    }

    /// Process every complete buffered window and return the newest probability.
    pub fn process_latest(&mut self, samples: &[f32]) -> Result<Option<f32>, VadError> {
        self.buffer.extend_from_slice(samples);
        let window_size = self.window_size();
        let mut probability = None;
        while self.available_samples() >= window_size {
            probability = Some(self.process_window(window_size)?);
        }
        Ok(probability)
    }

    /// Return the input-rate position at the end of the newest completed
    /// inference window.
    pub fn processed_input_samples(&self) -> u64 {
        self.processed_input_samples
    }

    fn process_window(&mut self, window_size: usize) -> Result<f32, VadError> {
        self.input_window.clear();
        self.input_window.extend_from_slice(
            &self.buffer[self.buffer_read_pos..self.buffer_read_pos + window_size],
        );
        self.buffer_read_pos += window_size;
        self.processed_input_samples = self
            .processed_input_samples
            .saturating_add(window_size as u64);
        self.compact_buffer_if_needed();

        // Resample to 16kHz if needed
        let inference_input = if self.sample_rate != SILERO_SAMPLE_RATE {
            anti_aliased_resample_into_with_kernel(
                &self.input_window,
                self.resample_ratio,
                self.resample_kernel.as_ref(),
                &mut self.resample_scratch,
            );
            self.resample_scratch.as_slice()
        } else {
            self.input_window.as_slice()
        };

        // Ensure we have exactly 512 samples
        self.audio_512.fill(0.0);
        let copy_len = inference_input.len().min(SILERO_WINDOW_SIZE);
        self.audio_512[..copy_len].copy_from_slice(&inference_input[..copy_len]);

        // Keep the triggering low-confidence result visible until the next
        // complete model window. This preserves partial-buffer probability
        // reads and clears recurrent state at an actual inference boundary.
        if self.speech_end_low_frames >= VAD_SPEECH_END_MIN_FRAMES {
            self.reset_recurrent_state();
            self.clear_speech_end_tracking();
        }

        // Measure the actual 16 kHz model window before pre-gain. Include the
        // configured gain in dB so offline (gain-before-resample) and live
        // (gain-after-resample) paths use the same overload decision.
        let level_db = self.effective_window_level_db();
        self.update_severe_level_state(level_db);

        // Run inference
        let prob = self.run_inference()?;

        // Smooth the probability
        if self.has_inference {
            self.smoothed_prob =
                self.smoothing * prob + (1.0 - self.smoothing) * self.smoothed_prob;
        } else {
            self.smoothed_prob = prob;
            self.has_inference = true;
        }

        let probability = calibrate_silero_probability(self.smoothed_prob);
        self.update_speech_end_state_with_level(probability, level_db);
        Ok(probability)
    }

    #[inline]
    fn effective_window_level_db(&self) -> f32 {
        let gain_db = 20.0 * self.pre_gain.max(0.1).log10();
        compute_rms_db(&self.audio_512) + gain_db
    }

    fn update_severe_level_state(&mut self, rms_db: f32) {
        if self.severe_rms_armed {
            if rms_db < VAD_SEVERE_RMS_END_DB {
                self.reset_recurrent_state();
                self.severe_rms_frames = 0;
                self.severe_rms_armed = false;
                self.clear_speech_end_tracking();
            }
            return;
        }

        if rms_db > VAD_SEVERE_RMS_START_DB {
            self.severe_rms_frames = self.severe_rms_frames.saturating_add(1);
            if self.severe_rms_frames >= VAD_SEVERE_MIN_FRAMES {
                self.severe_rms_armed = true;
            }
        } else {
            // Frames below the start threshold break an unarmed run. Once
            // armed, the -18 dB hysteresis threshold above owns recovery.
            self.severe_rms_frames = 0;
        }
    }

    #[cfg(test)]
    fn update_speech_end_state(&mut self, probability: f32) {
        let level_db = self.effective_window_level_db();
        self.update_speech_end_state_with_level(probability, level_db);
    }

    fn update_speech_end_state_with_level(&mut self, probability: f32, level_db: f32) {
        if probability >= VAD_SPEECH_END_CONFIDENT_PROB_MIN {
            self.speech_end_low_frames = 0;
            self.speech_end_anchor_db = Some(
                self.speech_end_anchor_db
                    .map_or(level_db, |anchor_db| anchor_db.max(level_db)),
            );
            return;
        }

        let Some(anchor_db) = self.speech_end_anchor_db else {
            self.speech_end_low_frames = 0;
            return;
        };

        if probability <= VAD_SPEECH_END_LOW_PROB_MAX
            && level_db <= anchor_db - VAD_SPEECH_END_LEVEL_DROP_DB
        {
            self.speech_end_low_frames = self.speech_end_low_frames.saturating_add(1);
        } else {
            self.speech_end_low_frames = 0;
        }
    }

    fn clear_speech_end_tracking(&mut self) {
        self.speech_end_anchor_db = None;
        self.speech_end_low_frames = 0;
    }

    /// Clear only recurrent inference state. Input buffering and its source
    /// clock must survive this recovery boundary.
    fn reset_recurrent_state(&mut self) {
        self.context_audio.fill(0.0);
        self.smoothed_prob = 0.0;
        self.has_inference = false;
        self.state.fill(0.0);
    }

    /// Get current speech probability (smoothed)
    pub fn probability(&self) -> f32 {
        self.current_probability()
    }

    /// Set speech detection threshold
    pub fn set_threshold(&mut self, threshold: f32) {
        self.threshold = unit_or(threshold, self.threshold);
    }

    /// Get current threshold
    pub fn threshold(&self) -> f32 {
        self.threshold
    }

    /// Set pre-gain for VAD input (boosts weak signals)
    /// Default is 1.0 (no gain). Values > 1.0 boost the signal.
    pub fn set_pre_gain(&mut self, gain: f32) {
        if !gain.is_finite() {
            return;
        }
        self.pre_gain = gain.max(0.1); // Minimum gain to prevent division by zero
    }

    /// Get current pre-gain
    pub fn pre_gain(&self) -> f32 {
        self.pre_gain
    }

    /// Reset internal state (including LSTM states)
    pub fn reset(&mut self) {
        self.buffer.clear();
        self.buffer_read_pos = 0;
        self.processed_input_samples = 0;
        self.input_window.clear();
        self.resample_scratch.clear();
        self.gained_audio.fill(0.0);
        self.audio_512.fill(0.0);
        self.severe_rms_frames = 0;
        self.severe_rms_armed = false;
        self.clear_speech_end_tracking();
        self.reset_recurrent_state();
    }

    #[inline]
    fn current_probability(&self) -> f32 {
        if self.has_inference {
            calibrate_silero_probability(self.smoothed_prob)
        } else {
            self.threshold
        }
    }

    fn available_samples(&self) -> usize {
        self.buffer.len().saturating_sub(self.buffer_read_pos)
    }

    fn compact_buffer_if_needed(&mut self) {
        if self.buffer_read_pos < VAD_INPUT_COMPACT_THRESHOLD
            || self.buffer_read_pos * 2 < self.buffer.len()
        {
            return;
        }

        let unread = self.available_samples();
        self.buffer.copy_within(self.buffer_read_pos.., 0);
        self.buffer.truncate(unread);
        self.buffer_read_pos = 0;
    }

    /// Run ONNX inference with proper Silero VAD inputs
    fn run_inference(&mut self) -> Result<f32, VadError> {
        // Silero VAD v5.0+ expects these inputs:
        // - "input": audio tensor, shape [1, 576] at 16kHz. The first
        //   64 samples are rolling context and the remaining 512 are the
        //   current 32ms frame.
        // - "sr": sample rate tensor, scalar (16000)
        // - "state": combined LSTM state, shape [2, 1, 128] (h and c concatenated)

        prepare_silero_model_input(
            &self.context_audio,
            &self.audio_512,
            self.pre_gain,
            &mut self.gained_audio,
        );

        let audio_array =
            ArrayView2::from_shape((1, SILERO_MODEL_INPUT_SIZE), &self.gained_audio[..])
                .map_err(|e| VadError::OnnxError(format!("Failed to create audio view: {}", e)))?;
        let sr_array = ArrayView1::from(&SILERO_SR_TENSOR);

        // Create TensorRefs using ort 2.0 API
        let audio_ref = TensorRef::from_array_view(audio_array).map_err(|e| {
            VadError::OnnxError(format!("Failed to create audio tensor ref: {}", e))
        })?;

        let sr_ref = TensorRef::from_array_view(sr_array)
            .map_err(|e| VadError::OnnxError(format!("Failed to create sr tensor ref: {}", e)))?;

        let state_ref = TensorRef::from_array_view(&self.state).map_err(|e| {
            VadError::OnnxError(format!("Failed to create state tensor ref: {}", e))
        })?;
        // Run inference with positional array inputs and validated output indices
        // (zero per-frame Vec allocation or linear name scans).
        // Note: Silero VAD uses "state" not "h"/"c"
        let inputs: [ort::session::SessionInputValue<'_>; 3] =
            match (self.io.in_input, self.io.in_sr, self.io.in_state) {
                (0, 1, 2) => [audio_ref.into(), sr_ref.into(), state_ref.into()],
                (0, 2, 1) => [audio_ref.into(), state_ref.into(), sr_ref.into()],
                (1, 0, 2) => [sr_ref.into(), audio_ref.into(), state_ref.into()],
                (1, 2, 0) => [sr_ref.into(), state_ref.into(), audio_ref.into()],
                (2, 0, 1) => [state_ref.into(), audio_ref.into(), sr_ref.into()],
                (2, 1, 0) => [state_ref.into(), sr_ref.into(), audio_ref.into()],
                other => {
                    return Err(VadError::OnnxError(format!(
                        "Invalid validated Silero input layout: {other:?}"
                    )));
                }
            };
        let outputs = self
            .session
            .run(ort::session::SessionInputs::ValueArray(inputs))
            .map_err(|e| VadError::OnnxError(format!("Inference failed: {}", e)))?;

        if self.io.out_prob >= outputs.len() || self.io.out_state_n >= outputs.len() {
            return Err(VadError::OnnxError(format!(
                "Validated Silero model returned {} outputs, expected indices {}, {}",
                outputs.len(),
                self.io.out_prob,
                self.io.out_state_n
            )));
        }

        // Extract probability output
        // Silero VAD returns: "output" (probability), "stateN" (new combined state)
        let prob_output = &outputs[self.io.out_prob];

        let (_shape, prob_data) = prob_output
            .try_extract_tensor::<f32>()
            .map_err(|e| VadError::OnnxError(format!("Failed to extract output tensor: {}", e)))?;

        let prob = prob_data
            .first()
            .copied()
            .ok_or_else(|| VadError::OnnxError("Output tensor is empty".to_string()))?;
        if !prob.is_finite() {
            return Err(VadError::OnnxError(
                "Model returned a non-finite speech probability".to_string(),
            ));
        }

        // Update combined LSTM state from stateN output.
        let state_n_output = &outputs[self.io.out_state_n];
        let (_shape, state_n_data) = state_n_output
            .try_extract_tensor::<f32>()
            .map_err(|e| VadError::OnnxError(format!("Failed to extract stateN tensor: {}", e)))?;

        // Copy contiguous data directly into self.state - shape [2, 1, 128].
        let dst = self.state.as_slice_mut().ok_or_else(|| {
            VadError::OnnxError("Silero LSTM state buffer is not contiguous".to_string())
        })?;
        if state_n_data.len() != dst.len() {
            return Err(VadError::OnnxError(format!(
                "Invalid stateN size: expected {}, got {}",
                dst.len(),
                state_n_data.len()
            )));
        }
        dst.copy_from_slice(state_n_data);

        self.context_audio.copy_from_slice(
            &self.audio_512[SILERO_WINDOW_SIZE - SILERO_CONTEXT_SIZE..SILERO_WINDOW_SIZE],
        );

        Ok(prob.clamp(0.0, 1.0))
    }
}

fn calibrate_silero_probability(probability: f32) -> f32 {
    if !probability.is_finite() {
        return 0.0;
    }
    let epsilon = 1e-6_f32;
    let bounded = probability.clamp(epsilon, 1.0 - epsilon);
    let logit = (bounded / (1.0 - bounded)).ln();
    let transformed = (SILERO_CALIBRATION_A * logit + SILERO_CALIBRATION_B).clamp(-30.0, 30.0);
    (1.0 / (1.0 + (-transformed).exp())).clamp(0.0, 1.0)
}

fn validate_silero_outlets(session: &Session) -> Result<SileroIoLayout, VadError> {
    let input_names = session
        .inputs()
        .iter()
        .map(|input| input.name())
        .collect::<Vec<_>>();
    let output_names = session
        .outputs()
        .iter()
        .map(|output| output.name())
        .collect::<Vec<_>>();

    for required in ["input", "sr", "state"] {
        if !input_names.contains(&required) {
            return Err(VadError::ModelLoadError(format!(
                "Silero model is missing required input '{required}'; available inputs: {}",
                input_names.join(", ")
            )));
        }
    }
    if input_names.len() != 3 {
        return Err(VadError::ModelLoadError(format!(
            "Silero model must have exactly 3 inputs ('input', 'sr', 'state'); available inputs: {}",
            input_names.join(", ")
        )));
    }
    for required in ["output", "stateN"] {
        if !output_names.contains(&required) {
            return Err(VadError::ModelLoadError(format!(
                "Silero model is missing required output '{required}'; available outputs: {}",
                output_names.join(", ")
            )));
        }
    }
    let find_in = |name: &str| {
        input_names
            .iter()
            .position(|&n| n == name)
            .expect("validated input present")
    };
    let find_out = |name: &str| {
        output_names
            .iter()
            .position(|&n| n == name)
            .expect("validated output present")
    };
    Ok(SileroIoLayout {
        in_input: find_in("input"),
        in_sr: find_in("sr"),
        in_state: find_in("state"),
        out_prob: find_out("output"),
        out_state_n: find_out("stateN"),
    })
}

fn prepare_silero_model_input(
    context: &[f32; SILERO_CONTEXT_SIZE],
    frame: &[f32; SILERO_WINDOW_SIZE],
    gain: f32,
    output: &mut [f32; SILERO_MODEL_INPUT_SIZE],
) {
    for (dst, src) in output[..SILERO_CONTEXT_SIZE]
        .iter_mut()
        .zip(context.iter().copied())
    {
        *dst = src * gain;
    }
    for (dst, src) in output[SILERO_CONTEXT_SIZE..]
        .iter_mut()
        .zip(frame.iter().copied())
    {
        *dst = src * gain;
    }
}

struct ResampleKernelRow {
    start: usize,
    weight_offset: usize,
    weight_len: usize,
    weight_sum: f32,
}

struct ResampleKernel {
    input_len: usize,
    ratio_bits: u32,
    /// Shared truncated-row weight arena. Repeating interior polyphase rows
    /// point to the same slice while edge rows keep their own boundary slices.
    weights: Vec<f32>,
    rows: Vec<ResampleKernelRow>,
}

/// Low-pass cutoff (fraction of the input rate) matching the polyphase
/// reference at the lower Nyquist frequency. The finite Hann window supplies
/// the transition band and stop-band rolloff.
fn resample_cutoff(ratio: f32) -> f32 {
    (0.5 * ratio.min(1.0)).clamp(0.01, 0.49)
}

/// Windowed-sinc weight of the input sample `input_idx` for an output sample
/// centred at `center` (in input samples); `tap` is `input_idx - floor(center)`.
fn resample_tap_weight(center: f32, input_idx: i32, tap: i32, taps: i32, cutoff: f32) -> f32 {
    let half_taps = taps / 2;
    let distance = center - input_idx as f32;
    let sinc_arg = 2.0 * cutoff * distance;
    let sinc = if sinc_arg.abs() < 1e-6 {
        1.0
    } else {
        let x = std::f32::consts::PI * sinc_arg;
        x.sin() / x
    };
    let window_pos = (tap + half_taps) as f32 / (taps - 1) as f32;
    let window = 0.5 - 0.5 * (2.0 * std::f32::consts::PI * window_pos).cos();
    2.0 * cutoff * sinc * window
}

impl ResampleKernel {
    fn new(input_len: usize, ratio: f32) -> Self {
        let output_len = (input_len as f32 * ratio).ceil() as usize;
        let cutoff = resample_cutoff(ratio);
        let taps = resample_taps_for_ratio(ratio);
        let half_taps = taps / 2;
        let mut weights: Vec<f32> = Vec::new();
        let mut unique_rows: Vec<(usize, usize, f32)> = Vec::new();
        let mut rows = Vec::with_capacity(output_len);
        let mut row_scratch = Vec::with_capacity(taps as usize);

        for out_idx in 0..output_len {
            let center = out_idx as f32 / ratio;
            let center_idx = center.floor() as i32;
            let start_i32 = (center_idx - half_taps).max(0);
            let end_i32 = (center_idx + half_taps + 1)
                .min(input_len as i32)
                .max(start_i32);
            let start = start_i32 as usize;
            let end = end_i32 as usize;

            row_scratch.clear();
            let mut weight_sum = 0.0_f32;
            for input_idx in start..end {
                let tap = input_idx as i32 - center_idx;
                let weight = resample_tap_weight(center, input_idx as i32, tap, taps, cutoff);
                row_scratch.push(weight);
                weight_sum += weight;
            }

            let row_len = row_scratch.len();
            // Check the most recently inserted unique row first so repeating
            // interior polyphase rows hit in O(1).
            let weight_offset = if let Some(&(off, _, _)) =
                unique_rows.iter().rev().find(|&&(off, len, ws)| {
                    len == row_len
                        && ws.to_bits() == weight_sum.to_bits()
                        && weights[off..off + len]
                            .iter()
                            .zip(row_scratch.iter())
                            .all(|(a, b)| a.to_bits() == b.to_bits())
                }) {
                off
            } else {
                let off = weights.len();
                weights.extend_from_slice(&row_scratch);
                unique_rows.push((off, row_len, weight_sum));
                off
            };

            rows.push(ResampleKernelRow {
                start,
                weight_offset,
                weight_len: row_len,
                weight_sum,
            });
        }
        Self {
            input_len,
            ratio_bits: ratio.to_bits(),
            weights,
            rows,
        }
    }
}

fn anti_aliased_resample_into_with_kernel(
    input: &[f32],
    ratio: f32,
    kernel: Option<&ResampleKernel>,
    output: &mut Vec<f32>,
) {
    if (ratio - 1.0).abs() < f32::EPSILON {
        output.clear();
        output.extend_from_slice(input);
        return;
    }

    if let Some(kernel) = kernel
        .filter(|kernel| kernel.input_len == input.len() && kernel.ratio_bits == ratio.to_bits())
    {
        output.clear();
        output.resize(kernel.rows.len(), 0.0);
        for (sample, row) in output.iter_mut().zip(&kernel.rows) {
            if !row.weight_sum.is_finite() || row.weight_sum.abs() <= 1e-6 {
                *sample = 0.0;
                continue;
            }
            let weights = &kernel.weights[row.weight_offset..row.weight_offset + row.weight_len];
            let samples = &input[row.start..row.start + row.weight_len];
            let mut acc = 0.0_f32;
            for (&s, &w) in samples.iter().zip(weights.iter()) {
                acc += s * w;
            }
            *sample = acc / row.weight_sum;
        }
        return;
    }

    anti_aliased_resample_into(input, ratio, output);
}

fn anti_aliased_resample_into(input: &[f32], ratio: f32, output: &mut Vec<f32>) {
    output.clear();
    if (ratio - 1.0).abs() < f32::EPSILON {
        output.extend_from_slice(input);
        return;
    }

    let output_len = (input.len() as f32 * ratio).ceil() as usize;
    output.resize(output_len, 0.0);
    if input.is_empty() || output_len == 0 {
        return;
    }

    let cutoff = resample_cutoff(ratio);
    let taps = resample_taps_for_ratio(ratio);
    let half_taps = taps / 2;
    for (out_idx, sample) in output.iter_mut().enumerate() {
        let center = out_idx as f32 / ratio;
        let center_idx = center.floor() as i32;
        let mut acc = 0.0_f32;
        let mut weight_sum = 0.0_f32;

        for tap in -half_taps..=half_taps {
            let input_idx = center_idx + tap;
            if !(0..input.len() as i32).contains(&input_idx) {
                continue;
            }
            let weight = resample_tap_weight(center, input_idx, tap, taps, cutoff);
            acc += input[input_idx as usize] * weight;
            weight_sum += weight;
        }
        *sample = if weight_sum.abs() > 1e-6 {
            acc / weight_sum
        } else {
            0.0
        };
    }
}

/// VAD-based auto-gate controller
pub struct VadAutoGate {
    /// Current noise floor estimate (dB)
    noise_floor: f32,
    /// Margin above noise floor for gate threshold (dB)
    margin: f32,
    /// Minimum gate threshold (dB)
    min_threshold: f32,
    /// Maximum gate threshold (dB)
    max_threshold: f32,
    /// Manual gate threshold used when auto-threshold is disabled (dB)
    manual_threshold_db: f32,
    /// Auto-threshold mode enabled
    auto_threshold_enabled: bool,
    /// Enabled state
    enabled: bool,
    /// Gate operating mode
    gate_mode: GateMode,
    /// Speech probability threshold (0.0-1.0) for VAD-based gate
    vad_threshold: f32,
    /// Gate hold time in milliseconds
    hold_time_ms: f32,
    /// Remaining hold time in samples
    hold_timer: f32,
    /// Whether hold timer is currently active (prevents restarts)
    timer_running: bool,
    /// Previous raw gate state (for transition detection)
    prev_gate_open: bool,
    /// Counter for how long gate has been closed (for debounce)
    closed_counter_samples: f32,
    /// Minimum closed time before allowing timer restart (debounce, in ms)
    debounce_time_ms: f32,
    /// Sample rate for hold time calculation
    sample_rate: u32,
    /// Current VAD probability for metering
    current_probability: f32,
    /// Whether the external worker has a fresh probability.
    external_probability_available: bool,
    /// Circular history buffer of low-confidence frame levels for percentile floor estimation.
    noise_floor_history: [f32; NOISE_FLOOR_HISTORY_FRAMES],
    /// Number of valid entries currently in `noise_floor_history`.
    noise_floor_history_len: usize,
    /// Next write index into `noise_floor_history` once full.
    noise_floor_history_cursor: usize,
    /// Incremental 1 dB histogram for bounded percentile extraction.
    noise_floor_bins: [u16; NOISE_FLOOR_BIN_COUNT],
    /// Samples accumulated into the current fixed-duration floor-history bin.
    noise_floor_pending_samples: usize,
    /// Sum of squares accumulated into the current floor-history bin.
    noise_floor_pending_sum_sq: f64,
}

impl VadAutoGate {
    /// Create VAD gate logic that consumes probabilities from a non-realtime worker.
    pub fn without_backend(sample_rate: u32, vad_threshold: f32) -> Self {
        Self {
            noise_floor: -60.0,
            margin: 10.0,
            min_threshold: -80.0,
            max_threshold: -10.0,
            manual_threshold_db: -40.0,
            auto_threshold_enabled: true,
            enabled: true,
            gate_mode: GateMode::ThresholdOnly,
            vad_threshold: unit_or(vad_threshold, DEFAULT_VAD_THRESHOLD),
            hold_time_ms: 200.0,
            hold_timer: 0.0,
            timer_running: false,
            prev_gate_open: false,
            debounce_time_ms: 50.0,
            closed_counter_samples: sample_rate as f32 * 0.05,
            sample_rate,
            current_probability: 0.0,
            external_probability_available: false,
            noise_floor_history: [0.0; NOISE_FLOOR_HISTORY_FRAMES],
            noise_floor_history_len: 0,
            noise_floor_history_cursor: 0,
            noise_floor_bins: [0; NOISE_FLOOR_BIN_COUNT],
            noise_floor_pending_samples: 0,
            noise_floor_pending_sum_sq: 0.0,
        }
    }

    pub fn process_with_external_probability(
        &mut self,
        samples: &[f32],
        probability: Option<f32>,
    ) -> (bool, f32) {
        if !self.enabled {
            return (false, 0.0);
        }

        let Some(probability) = probability.filter(|value| !value.is_nan()) else {
            // Unknown is not silence: do not teach the auto-threshold that a
            // worker outage or stale result is a low-level background frame.
            // Advance the hold as closed audio so a worker outage cannot keep
            // an old speech tail open indefinitely.
            self.external_probability_available = false;
            self.current_probability = 0.0;
            self.noise_floor_pending_samples = 0;
            self.noise_floor_pending_sum_sq = 0.0;
            self.apply_hold_time(false, samples.len());
            return (false, 0.0);
        };

        self.external_probability_available = true;
        self.process_with_probability(samples, probability.clamp(0.0, 1.0))
    }

    fn update_noise_floor_estimate(&mut self, samples: &[f32], prob: f32) {
        if !self.auto_threshold_enabled || prob >= NOISE_FLOOR_ELIGIBLE_PROB_MAX {
            self.noise_floor_pending_samples = 0;
            self.noise_floor_pending_sum_sq = 0.0;
            return;
        }

        let update_samples = (NOISE_FLOOR_UPDATE_MS / 1000.0 * self.sample_rate as f32)
            .round()
            .max(1.0) as usize;
        let mut offset = 0;
        while offset < samples.len() {
            let remaining = update_samples - self.noise_floor_pending_samples;
            let count = remaining.min(samples.len() - offset);
            for &sample in &samples[offset..offset + count] {
                let sample = sample as f64;
                self.noise_floor_pending_sum_sq += sample * sample;
            }
            self.noise_floor_pending_samples += count;
            offset += count;

            if self.noise_floor_pending_samples == update_samples {
                let rms = (self.noise_floor_pending_sum_sq / update_samples as f64).sqrt();
                self.noise_floor_pending_samples = 0;
                self.noise_floor_pending_sum_sq = 0.0;
                if rms > 1e-5 {
                    let current_rms = 20.0 * (rms as f32).log10();
                    self.push_noise_floor_sample(current_rms);
                    if let Some(candidate_floor) = self.percentile_noise_floor() {
                        let delta = candidate_floor - self.noise_floor;
                        if delta > 0.0 {
                            self.noise_floor += delta.min(NOISE_FLOOR_UP_SLEW_DB_PER_UPDATE);
                        } else {
                            self.noise_floor += delta.max(-NOISE_FLOOR_DOWN_SLEW_DB_PER_UPDATE);
                        }
                        self.noise_floor = self.noise_floor.clamp(-80.0, -20.0);
                    }
                }
            }
        }
    }

    fn push_noise_floor_sample(&mut self, sample_db: f32) {
        let bin = Self::noise_floor_bin(sample_db);
        if self.noise_floor_history_len < NOISE_FLOOR_HISTORY_FRAMES {
            let index = self.noise_floor_history_len;
            self.noise_floor_history[index] = sample_db;
            self.noise_floor_history_len += 1;
            self.noise_floor_bins[bin] = self.noise_floor_bins[bin].saturating_add(1);
            return;
        }

        let old_bin =
            Self::noise_floor_bin(self.noise_floor_history[self.noise_floor_history_cursor]);
        self.noise_floor_bins[old_bin] = self.noise_floor_bins[old_bin].saturating_sub(1);
        self.noise_floor_history[self.noise_floor_history_cursor] = sample_db;
        self.noise_floor_bins[bin] = self.noise_floor_bins[bin].saturating_add(1);
        self.noise_floor_history_cursor =
            (self.noise_floor_history_cursor + 1) % NOISE_FLOOR_HISTORY_FRAMES;
    }

    fn percentile_noise_floor(&self) -> Option<f32> {
        self.noise_floor_percentile(0.20)
    }

    fn noise_floor_percentile(&self, percentile: f32) -> Option<f32> {
        if self.noise_floor_history_len == 0 {
            return None;
        }

        let target = ((self.noise_floor_history_len as f32 * percentile.clamp(0.0, 1.0)).floor()
            as usize)
            .min(self.noise_floor_history_len - 1);
        let mut cumulative = 0usize;
        for (bin, count) in self.noise_floor_bins.iter().copied().enumerate() {
            cumulative += count as usize;
            if cumulative > target {
                return Some(NOISE_FLOOR_BIN_MIN_DB + bin as f32 * NOISE_FLOOR_BIN_STEP_DB);
            }
        }
        Some(self.noise_floor)
    }

    /// Confidence that the live noise-floor estimate is mature and stationary.
    pub fn noise_floor_reliability(&self) -> f32 {
        if self.noise_floor_history_len == 0 {
            return 0.0;
        }
        let maturity = (self.noise_floor_history_len as f32 / NOISE_FLOOR_HISTORY_FRAMES as f32)
            .clamp(0.0, 1.0);
        let Some(p20) = self.noise_floor_percentile(0.20) else {
            return 0.0;
        };
        let Some(p80) = self.noise_floor_percentile(0.80) else {
            return 0.0;
        };
        let spread = (p80 - p20).max(0.0);
        let t = ((spread - 3.0) / 7.0).clamp(0.0, 1.0);
        let stationarity = 1.0 - t * t * (3.0 - 2.0 * t);
        (maturity * stationarity).clamp(0.0, 1.0)
    }

    fn noise_floor_bin(sample_db: f32) -> usize {
        let raw = ((sample_db - NOISE_FLOOR_BIN_MIN_DB) / NOISE_FLOOR_BIN_STEP_DB).round();
        raw.clamp(0.0, (NOISE_FLOOR_BIN_COUNT - 1) as f32) as usize
    }

    fn process_with_probability(&mut self, samples: &[f32], prob: f32) -> (bool, f32) {
        self.current_probability = prob;

        let vad_speech_detected = prob > self.vad_threshold;
        self.update_noise_floor_estimate(samples, prob);
        let level_above_threshold = self.level_above_threshold(samples);

        let gate_open = match self.gate_mode {
            GateMode::ThresholdOnly => level_above_threshold,
            GateMode::VadAssisted => level_above_threshold || vad_speech_detected,
            GateMode::VadOnly => vad_speech_detected,
        };

        let smoothed_gate_open = self.apply_hold_time(gate_open, samples.len());

        (smoothed_gate_open, prob)
    }

    fn level_above_threshold(&self, samples: &[f32]) -> bool {
        let threshold = self.effective_threshold_db();
        let rms_db = compute_rms_db(samples);
        rms_db >= threshold
    }

    fn apply_hold_time(&mut self, gate_open: bool, num_samples: usize) -> bool {
        // STANDARD GATE BEHAVIOR:
        // If the raw gate is open, we reset the hold timer to max.
        // This keeps the gate open for 'hold_time' AFTER the signal drops.
        let debounce_samples = self.debounce_time_ms / 1000.0 * self.sample_rate as f32;
        let rising_edge = gate_open && !self.prev_gate_open;
        let debounce_ready = self.closed_counter_samples >= debounce_samples;
        let debounced_gate_open = if rising_edge && !debounce_ready {
            false
        } else {
            gate_open
        };

        let held_open = self.timer_running && self.hold_timer > 0.0;
        if debounced_gate_open {
            // Signal is valid (Open) -> Reset timer and keep running
            self.hold_timer = self.hold_time_ms / 1000.0 * self.sample_rate as f32;
            self.timer_running = self.hold_timer > 0.0;
            self.closed_counter_samples = 0.0;
        } else {
            // Signal is invalid (Closed) -> Increment closed counter
            self.closed_counter_samples += num_samples as f32;
            if held_open {
                self.hold_timer = (self.hold_timer - num_samples as f32).max(0.0);
                self.timer_running = self.hold_timer > 0.0;
            }
        }

        self.prev_gate_open = debounced_gate_open;

        // Gate is open if raw signal is open OR timer is still running
        debounced_gate_open || held_open
    }

    pub fn is_available(&self) -> bool {
        self.external_probability_available
    }

    pub fn set_enabled(&mut self, enabled: bool) {
        self.enabled = enabled;
    }

    pub fn is_enabled(&self) -> bool {
        self.enabled
    }

    pub fn set_margin(&mut self, margin: f32) {
        if margin.is_nan() {
            return;
        }
        self.margin = margin.clamp(0.0, 20.0);
    }

    pub fn margin(&self) -> f32 {
        self.margin
    }

    pub fn noise_floor(&self) -> f32 {
        self.noise_floor
    }

    /// Return the level threshold currently used by the auto-gate.
    ///
    /// Auto mode follows the learned floor plus its configured margin;
    /// manual mode keeps the explicit user threshold. Keep the clamp here so
    /// callers that share the level detector cannot drift from the nested
    /// gate's opening decision.
    pub fn effective_threshold_db(&self) -> f32 {
        let threshold = if self.auto_threshold_enabled {
            self.noise_floor + self.margin
        } else {
            self.manual_threshold_db
        };
        threshold.clamp(self.min_threshold, self.max_threshold)
    }

    /// Set manual threshold used when auto-threshold is disabled
    pub fn set_manual_threshold(&mut self, threshold_db: f32) {
        if threshold_db.is_nan() {
            return;
        }
        self.manual_threshold_db = threshold_db.clamp(self.min_threshold, self.max_threshold);
    }

    /// Enable/disable auto-threshold mode
    pub fn set_auto_threshold(&mut self, enabled: bool) {
        self.auto_threshold_enabled = enabled;
        if !enabled {
            self.noise_floor_pending_samples = 0;
            self.noise_floor_pending_sum_sq = 0.0;
        }
    }

    /// Check if auto-threshold is enabled
    pub fn auto_threshold_enabled(&self) -> bool {
        self.auto_threshold_enabled
    }

    pub fn reset(&mut self) {
        self.noise_floor = -60.0;
        self.external_probability_available = false;
        self.hold_timer = 0.0;
        self.timer_running = false;
        self.prev_gate_open = false;
        self.closed_counter_samples = self.debounce_time_ms / 1000.0 * self.sample_rate as f32;
        self.current_probability = 0.0;
        self.noise_floor_history = [0.0; NOISE_FLOOR_HISTORY_FRAMES];
        self.noise_floor_history_len = 0;
        self.noise_floor_history_cursor = 0;
        self.noise_floor_bins = [0; NOISE_FLOOR_BIN_COUNT];
        self.noise_floor_pending_samples = 0;
        self.noise_floor_pending_sum_sq = 0.0;
    }

    pub fn set_gate_mode(&mut self, mode: GateMode) {
        self.gate_mode = mode;
        // Don't reset hold timer state - let it expire naturally
        // This prevents the timer from being cleared when switching modes
    }

    pub fn gate_mode(&self) -> GateMode {
        self.gate_mode
    }

    pub fn set_vad_threshold(&mut self, threshold: f32) {
        self.vad_threshold = unit_or(threshold, self.vad_threshold);
    }

    pub fn vad_threshold(&self) -> f32 {
        self.vad_threshold
    }

    pub fn set_hold_time(&mut self, hold_ms: f32) {
        if hold_ms.is_nan() {
            return;
        }
        self.hold_time_ms = hold_ms.clamp(0.0, 500.0);
    }

    pub fn hold_time(&self) -> f32 {
        self.hold_time_ms
    }

    pub fn probability(&self) -> f32 {
        self.current_probability
    }
}

const DEFAULT_VAD_THRESHOLD: f32 = crate::ranges::VAD_THRESHOLD_DEFAULT as f32;

/// SHA-256 of the pinned Silero VAD model, read from the release manifest at
/// build time so the manifest stays the single source of truth.
fn expected_silero_sha256() -> Option<&'static str> {
    const MANIFEST: &str = include_str!("../../../release-assets.json");
    let entry = &MANIFEST[MANIFEST.find("\"path\": \"models/silero_vad.onnx\"")?..];
    let key = "\"sha256\": \"";
    let start = entry.find(key)? + key.len();
    entry.get(start..start + 64)
}

/// Read the model and refuse anything but the pinned Silero v6.3 file; file
/// size is not a version signal (v5 and v6 are the same size).
fn read_pinned_silero_model(path: &Path) -> Result<Vec<u8>, VadError> {
    let bytes = std::fs::read(path).map_err(|e| {
        VadError::ModelLoadError(format!("Failed to read model {}: {e}", path.display()))
    })?;
    let expected = expected_silero_sha256().ok_or_else(|| {
        VadError::ModelLoadError("Release manifest has no Silero VAD SHA-256".to_string())
    })?;
    let actual = sha256_hex(&bytes);
    if actual != expected {
        return Err(VadError::ModelLoadError(format!(
            "Model {} has SHA-256 {actual}, but only the pinned Silero VAD v6.3 ({expected}) is supported",
            path.display()
        )));
    }
    Ok(bytes)
}

/// `read_pinned_silero_model`, remembering the last verified file so later VAD
/// instances (worker restarts, offline analyses) skip re-reading and re-hashing
/// its 1.25 MB for as long as its size and modification time stay the same.
/// Never called on the realtime path.
fn cached_pinned_silero_model(path: &Path) -> Result<Arc<[u8]>, VadError> {
    type VerifiedModel = (PathBuf, (u64, std::time::SystemTime), Arc<[u8]>);
    static VERIFIED: OnceLock<Mutex<Option<VerifiedModel>>> = OnceLock::new();
    let verified = VERIFIED.get_or_init(|| Mutex::new(None));
    // Read before the file, so a replacement in between is checked next time.
    // A file that cannot be stamped is read every time; an unreadable one fails
    // in `read_pinned_silero_model` with its own message.
    let stamp = std::fs::metadata(path)
        .and_then(|metadata| Ok((metadata.len(), metadata.modified()?)))
        .ok();
    if let (Some(stamp), Ok(cached)) = (stamp, verified.lock()) {
        if let Some((cached_path, cached_stamp, bytes)) = cached.as_ref() {
            if cached_path == path && *cached_stamp == stamp {
                return Ok(Arc::clone(bytes));
            }
        }
    }
    let bytes: Arc<[u8]> = read_pinned_silero_model(path)?.into();
    if let (Some(stamp), Ok(mut cached)) = (stamp, verified.lock()) {
        *cached = Some((path.to_path_buf(), stamp, Arc::clone(&bytes)));
    }
    Ok(bytes)
}

/// Compute RMS level in dB
fn compute_rms_db(samples: &[f32]) -> f32 {
    if samples.is_empty() {
        return crate::util::AUDIO_FLOOR_DB;
    }

    let rms_sq: f32 = samples.iter().map(|&x| x * x).sum::<f32>() / samples.len() as f32;
    crate::util::linear_to_db_f32(rms_sq.sqrt())
}

include!("vad/tests.rs");
