//! DeepFilterNet3 integration via native ONNX Runtime (`ort`).
//!
//! This module runs pinned `AFDF` v1 containers through
//! [`crate::deepfilter_ort::DeepFilterOrt`] with no C FFI library or
//! dynamic library loader:
//! - Uses safe, owned Rust state with automatic `Send` (no `unsafe` FFI).
//! - Falls back to passthrough, with the reason in `backend_error`, when the
//!   model is unavailable, fails its pinned SHA-256 identity check, fails to
//!   load, or encounters a runtime inference error.
//!
//! RUNTIME REQUIREMENTS (Optional):
//! The application bootstrap passes canonical bundled model paths directly to
//! Rust. Ambient `DEEPFILTER_MODEL_PATH` overrides are ignored unless
//! `AUDIOFORGE_ALLOW_EXTERNAL_DF=1` explicitly opts into external assets.
//!
//! MODEL FILES (Optional):
//! DeepFilterNet3 requires a pinned `.afdf` container supplied by the
//! application bootstrap, or by `DEEPFILTER_MODEL_PATH` under the
//! external-assets opt-in.
//!
//! Expected latency: ~10ms with LL variant (one 480-sample STFT frame)
//!
//! WHERE INFERENCE RUNS:
//! Offline callers get an inline processor: `process_frames` returns with every
//! complete frame answered. The live DSP loop gets one built with
//! `with_worker`, which moves the engine to a worker thread (`worker`): the
//! loop then only offers frames, collects finished ones and counts. The loop
//! calls `process_frames` on its idle passes too (`has_pending_work`), so a
//! frame comes out a few milliseconds after it was offered, not with the next
//! block. The worker owes at most `WORKER_QUEUE_FRAMES` results (a whole
//! 8192-sample period); more waits in `input_buffer` and is offered as results
//! come back, so a burst costs latency, not suppression. The frames stay in
//! `input_buffer` until their result is in, so `pending_input` counts them, but
//! the published latency (`reported_latency_samples`) counts the time at the
//! worker as a fixed `WORKER_TRANSIT_SAMPLES`. A worker that stops, panics,
//! stalls or returns a bad frame leaves dry passthrough with the reason in
//! `backend_error`, and is let go.

#[cfg(any(test, feature = "test-helpers"))]
pub mod fake;
mod identity;
mod worker;
mod worker_hooks;
#[cfg(test)]
mod worker_tests;

use crate::deepfilter_ort::DeepFilterOrt;
use crate::noise_suppressor::{
    ControlledNoiseSuppressor, ControlledSample, GateCompensation, GateControl, NoiseModel,
    NoiseSuppressor, GATE_COMPENSATION_MAX_DELAY,
};
use crate::rt::FixedAudioRing;
use crate::util::unit_or;
use crate::wake_signal::WakeSignal;
use std::env;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::Arc;
use std::sync::{Mutex, OnceLock};
use std::vec::Vec;
pub use worker::AdaptiveLadderTier;
pub use worker::{worker_scheduling_degraded, WORKER_TRANSIT_SAMPLES};
use worker::{InferenceWorker, WorkerLink, WORKER_QUEUE_FRAMES};
pub use worker_hooks::{set_worker_thread_hooks, WorkerGuard, WorkerThreadHooks};

/// DeepFilterNet frame size (same as RNNoise: 10ms at 48kHz)
pub const DEEPFILTER_FRAME_SIZE: usize = 480;
/// The most a worker can hand back in one pass: every frame it may owe at once.
/// The loop drains it into a fixed scratch buffer, which must hold it.
pub const WORKER_OWED_SAMPLES: usize = WORKER_QUEUE_FRAMES * DEEPFILTER_FRAME_SIZE;
/// What the input queue holds: the loop's backlog window (250 ms, read in at
/// most two passes of 8192 samples) and one frame. A frame stays queued while it
/// is at the worker, so a backlog read in two passes must find room for both.
const DEEPFILTER_BUFFER_CAPACITY: usize = 12_000 + DEEPFILTER_FRAME_SIZE;
const DEEPFILTER_MAX_LATENCY_SAMPLES: usize = DEEPFILTER_FRAME_SIZE * 3;
const _: () = assert!(DEEPFILTER_MAX_LATENCY_SAMPLES <= GATE_COMPENSATION_MAX_DELAY);
pub const DEFAULT_DEEPFILTER_ATTENUATION_LIMIT_DB: f32 = 30.0;
pub const DEFAULT_DEEPFILTER_POST_FILTER_BETA: f32 = 0.0;

#[cfg(any(test, feature = "test-helpers"))]
thread_local! {
    pub static TEST_FAIL_PROCESS_AFTER: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DeepFilterRuntimeConfig {
    attenuation_limit_db: f32,
    post_filter_beta: f32,
}

impl DeepFilterRuntimeConfig {
    pub fn try_new(attenuation_limit_db: f32, post_filter_beta: f32) -> Result<Self, String> {
        if !attenuation_limit_db.is_finite() || !(0.01..=100.0).contains(&attenuation_limit_db) {
            return Err(
                "DeepFilter attenuation limit must be finite and between 0.01 and 100 dB"
                    .to_string(),
            );
        }
        if !post_filter_beta.is_finite() || !(0.0..=0.05).contains(&post_filter_beta) {
            return Err(
                "DeepFilter post-filter beta must be finite and between 0 and 0.05".to_string(),
            );
        }
        Ok(Self {
            attenuation_limit_db,
            post_filter_beta,
        })
    }

    pub fn attenuation_limit_db(self) -> f32 {
        self.attenuation_limit_db
    }

    pub fn post_filter_beta(self) -> f32 {
        self.post_filter_beta
    }
}

impl Default for DeepFilterRuntimeConfig {
    fn default() -> Self {
        Self {
            attenuation_limit_db: DEFAULT_DEEPFILTER_ATTENUATION_LIMIT_DB,
            post_filter_beta: DEFAULT_DEEPFILTER_POST_FILTER_BETA,
        }
    }
}

const ALLOW_EXTERNAL_DF_ENV: &str = "AUDIOFORGE_ALLOW_EXTERNAL_DF";

fn external_deepfilter_paths_allowed() -> bool {
    crate::util::env_flag(ALLOW_EXTERNAL_DF_ENV)
}

#[derive(Clone, Debug, Default)]
struct AppOwnedDeepFilterPaths {
    model: Option<PathBuf>,
}

fn app_owned_paths() -> &'static Mutex<AppOwnedDeepFilterPaths> {
    static PATHS: OnceLock<Mutex<AppOwnedDeepFilterPaths>> = OnceLock::new();
    PATHS.get_or_init(|| Mutex::new(AppOwnedDeepFilterPaths::default()))
}

fn canonical_app_owned_path(path: Option<&str>, kind: &str) -> Result<Option<PathBuf>, String> {
    let Some(path) = path else {
        return Ok(None);
    };
    let canonical = Path::new(path)
        .canonicalize()
        .map_err(|error| format!("Invalid app-owned DeepFilter {kind} path: {error}"))?;
    if !canonical.exists() {
        return Err(format!(
            "App-owned DeepFilter {kind} path does not exist: {}",
            canonical.display()
        ));
    }
    Ok(Some(canonical))
}

/// Configure bundled DeepFilter assets discovered by the application bootstrap.
///
/// The `library_path` argument is retained for PyO3 ABI compatibility after
/// retiring `df.dll` / `libdf.so` and is intentionally ignored. Ambient
/// `DEEPFILTER_MODEL_PATH` overrides are ignored unless the caller also sets
/// `AUDIOFORGE_ALLOW_EXTERNAL_DF=1`.
pub fn configure_app_owned_paths(
    _library_path: Option<&str>,
    model_path: Option<&str>,
) -> Result<(), String> {
    let configured = AppOwnedDeepFilterPaths {
        model: canonical_app_owned_path(model_path, "model")?,
    };
    let mut paths = app_owned_paths()
        .lock()
        .map_err(|_| "App-owned DeepFilter path state is unavailable".to_string())?;
    *paths = configured;
    Ok(())
}

fn configured_app_owned_paths() -> AppOwnedDeepFilterPaths {
    app_owned_paths()
        .lock()
        .map(|paths| paths.clone())
        .unwrap_or_default()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
enum DeepFilterProcessError {
    InputSizeMismatch = 1,
    OutputSizeMismatch,
    NonFiniteSnr,
    NonFiniteOutput,
    InferenceFailed,
    WorkerPanicked,
    WorkerStopped,
    WorkerStalled,
}

impl DeepFilterProcessError {
    fn as_str(self) -> &'static str {
        match self {
            Self::InputSizeMismatch => "DeepFilterNet input buffer size mismatch",
            Self::OutputSizeMismatch => "DeepFilterNet output buffer size mismatch",
            Self::NonFiniteSnr => "DeepFilterNet processing failed with non-finite SNR",
            Self::NonFiniteOutput => "DeepFilterNet processing produced non-finite output",
            Self::InferenceFailed => "DeepFilterNet ONNX inference failed",
            Self::WorkerPanicked => "DeepFilterNet worker panicked",
            Self::WorkerStopped => "DeepFilterNet worker stopped unexpectedly",
            Self::WorkerStalled => "DeepFilterNet worker stopped answering",
        }
    }

    /// The value the worker publishes in an atomic; 0 is no error.
    fn code(self) -> u8 {
        self as u8
    }

    fn from_code(code: u8) -> Option<Self> {
        [
            Self::InputSizeMismatch,
            Self::OutputSizeMismatch,
            Self::NonFiniteSnr,
            Self::NonFiniteOutput,
            Self::InferenceFailed,
            Self::WorkerPanicked,
            Self::WorkerStopped,
            Self::WorkerStalled,
        ]
        .into_iter()
        .find(|error| error.code() == code)
    }
}

/// DeepFilterNet model variant
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeepFilterModel {
    /// Low Latency variant (~10ms, no lookahead)
    LowLatency,
    /// Standard variant (~30ms, 2-frame lookahead, best quality)
    Standard,
}

impl DeepFilterModel {
    /// Get model filename for this variant
    pub fn filename(&self) -> &'static str {
        match self {
            DeepFilterModel::LowLatency => "DeepFilterNet3_ll_ort.afdf",
            DeepFilterModel::Standard => "DeepFilterNet3_ort.afdf",
        }
    }

    /// Size and SHA-256 of the pinned model file (release-assets.json).
    fn identity(self) -> identity::ModelIdentity {
        match self {
            DeepFilterModel::LowLatency => identity::ModelIdentity {
                size: 15_462_772,
                sha256: "2c2ff7ccd9eb4736951507f9d5c407189ecb6c6fb51686d638884796ff2ab701",
            },
            DeepFilterModel::Standard => identity::ModelIdentity {
                size: 8_564_985,
                sha256: "7aa37d55d2497e394e51a373090b14f02e5fbaf90500a72596e63b83415f9d43",
            },
        }
    }

    pub fn latency_samples(self) -> usize {
        match self {
            // The 960-point STFT with a 480-sample hop contributes one frame.
            DeepFilterModel::LowLatency => DEEPFILTER_FRAME_SIZE,
            // The standard model adds two frames of convolution/DF lookahead.
            DeepFilterModel::Standard => DEEPFILTER_FRAME_SIZE * 3,
        }
    }
}

/// Resolve a DeepFilterNet model from app-owned paths or an opted-in override.
///
/// `external_model` is the caller's `DEEPFILTER_MODEL_PATH`; it is passed in so
/// tests need not mutate the process environment.
fn find_model_path(
    model: DeepFilterModel,
    app_paths: &AppOwnedDeepFilterPaths,
    allow_external: bool,
    external_model: Option<&Path>,
) -> Option<PathBuf> {
    let filename = model.filename();

    // 1. Honor an explicit external override only after the separate opt-in.
    if let Some(path_buf) = external_model.filter(|_| allow_external) {
        if path_buf.is_file() {
            return Some(path_buf.to_path_buf());
        }
        let candidate = path_buf.join(filename);
        if candidate.is_file() {
            return Some(candidate);
        }
    }

    // 2. Otherwise prefer the app-owned bundled model supplied by bootstrap.
    if let Some(path) = app_paths.model.as_ref() {
        if path.is_file() {
            return Some(path.clone());
        }
        let candidate = path.join(filename);
        if candidate.is_file() {
            return Some(candidate);
        }
    }

    // 3. Dev convenience (and release unit tests) anchored to the compiled manifest, never the CWD.
    #[cfg(any(debug_assertions, test))]
    {
        let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
        for root in [
            manifest_dir.parent(),
            manifest_dir.parent().and_then(Path::parent),
        ]
        .into_iter()
        .flatten()
        {
            let candidate = root.join("models").join(filename);
            if candidate.is_file() {
                return candidate.canonicalize().ok();
            }
        }
    }

    // 4. User data is an external location and therefore requires opt-in.
    #[cfg(any(target_os = "linux", target_os = "macos"))]
    {
        if allow_external {
            if let Ok(home) = env::var("HOME") {
                let user_model =
                    PathBuf::from(format!("{}/.local/share/deepfilter/{}", home, filename));
                if user_model.exists() {
                    return Some(user_model);
                }
            }
        }
    }

    None
}

// ============================================================================
// NATIVE ORT ENGINE WRAPPER
// ============================================================================

#[cfg(not(any(test, feature = "test-helpers")))]
enum DeepFilterBackend {
    Ort(Box<DeepFilterOrt>),
}

#[cfg(any(test, feature = "test-helpers"))]
enum DeepFilterBackend {
    Ort(Box<DeepFilterOrt>),
    Fake(Arc<fake::Fake>),
}

/// Owned, Send-safe wrapper around the native DeepFilterNet3 ORT engine.
pub struct DeepFilterFFI {
    backend: DeepFilterBackend,
    frame_size: usize,
}

fn resolve_model_with_identity(
    model: DeepFilterModel,
    app_paths: &AppOwnedDeepFilterPaths,
    allow_external: bool,
    external_model: Option<&Path>,
) -> Result<(PathBuf, Option<identity::ModelIdentity>), String> {
    let model_path = find_model_path(model, app_paths, allow_external, external_model).ok_or_else(
        || {
            format!(
                "DeepFilterNet model file not found. Bundle {} with the app, or opt in to an external DEEPFILTER_MODEL_PATH",
                model.filename()
            )
        },
    )?;
    let chosen_externally = allow_external
        && external_model.is_some_and(|external| {
            model_path == external || model_path == external.join(model.filename())
        });
    let identity = (!chosen_externally).then(|| model.identity());
    Ok((model_path, identity))
}

#[cfg(not(any(test, feature = "test-helpers")))]
#[inline]
fn maybe_inject_process_failure(lsnr: f32) -> f32 {
    lsnr
}

#[cfg(any(test, feature = "test-helpers"))]
#[inline]
fn maybe_inject_process_failure(lsnr: f32) -> f32 {
    TEST_FAIL_PROCESS_AFTER.with(|remaining| match remaining.get() {
        Some(0) => {
            remaining.set(None);
            f32::NAN
        }
        Some(count) => {
            remaining.set(Some(count - 1));
            lsnr
        }
        None => lsnr,
    })
}

impl DeepFilterFFI {
    /// Find the model file and create a native DeepFilterNet3 ORT instance.
    ///
    /// A model chosen through the external override is the user's own
    /// responsibility; every other model must match the pinned identity.
    fn new(
        model: DeepFilterModel,
        config: DeepFilterRuntimeConfig,
        app_paths: &AppOwnedDeepFilterPaths,
        allow_external: bool,
        external_model: Option<&Path>,
    ) -> Result<Self, String> {
        let (model_path, identity) =
            resolve_model_with_identity(model, app_paths, allow_external, external_model)?;
        Self::open(config, &model_path, identity)
    }

    /// Create a new DeepFilterNet3 ORT instance from `model_path`, verifying
    /// `identity` first when provided.
    fn open(
        config: DeepFilterRuntimeConfig,
        model_path: &Path,
        identity: Option<identity::ModelIdentity>,
    ) -> Result<Self, String> {
        if let Some(identity) = identity {
            identity::verify(model_path, &identity)?;
        }

        let engine = DeepFilterOrt::from_file(model_path).map_err(|error| {
            format!(
                "Failed to create DeepFilterNet instance with model {}: {error}",
                model_path.display()
            )
        })?;

        let mut wrapper = Self {
            backend: DeepFilterBackend::Ort(Box::new(engine)),
            frame_size: DEEPFILTER_FRAME_SIZE,
        };
        wrapper.set_atten_lim(config.attenuation_limit_db());
        wrapper.set_post_filter_beta(config.post_filter_beta());
        Ok(wrapper)
    }

    /// Process a frame of audio samples and return the local SNR estimate in dB.
    fn process_into(
        &mut self,
        input: &mut [f32],
        output: &mut [f32],
    ) -> Result<f32, DeepFilterProcessError> {
        if input.len() != self.frame_size {
            return Err(DeepFilterProcessError::InputSizeMismatch);
        }
        if output.len() != self.frame_size {
            return Err(DeepFilterProcessError::OutputSizeMismatch);
        }

        // Keep non-finite input samples out of the model state.
        for sample in input.iter_mut().filter(|sample| !sample.is_finite()) {
            *sample = 0.0;
        }

        let input_frame: &[f32; DEEPFILTER_FRAME_SIZE] = (&*input)
            .try_into()
            .map_err(|_| DeepFilterProcessError::InputSizeMismatch)?;
        let output_frame: &mut [f32; DEEPFILTER_FRAME_SIZE] = output
            .try_into()
            .map_err(|_| DeepFilterProcessError::OutputSizeMismatch)?;

        let lsnr = self.process_frame_backend(input_frame, output_frame)?;
        let lsnr = maybe_inject_process_failure(lsnr);

        if !lsnr.is_finite() {
            return Err(DeepFilterProcessError::NonFiniteSnr);
        }

        if output.iter().any(|sample| !sample.is_finite()) {
            return Err(DeepFilterProcessError::NonFiniteOutput);
        }

        Ok(lsnr)
    }
}

#[cfg(not(any(test, feature = "test-helpers")))]
impl DeepFilterFFI {
    fn process_frame_backend(
        &mut self,
        input: &[f32; DEEPFILTER_FRAME_SIZE],
        output: &mut [f32; DEEPFILTER_FRAME_SIZE],
    ) -> Result<f32, DeepFilterProcessError> {
        match &mut self.backend {
            DeepFilterBackend::Ort(engine) => engine
                .process_frame(input, output)
                .map_err(|_| DeepFilterProcessError::InferenceFailed),
        }
    }

    /// Set attenuation limit (dB)
    pub fn set_atten_lim(&mut self, lim_db: f32) {
        match &mut self.backend {
            DeepFilterBackend::Ort(engine) => engine.set_atten_lim(lim_db),
        }
    }

    /// Set post filter beta
    pub fn set_post_filter_beta(&mut self, beta: f32) {
        match &mut self.backend {
            DeepFilterBackend::Ort(engine) => engine.set_post_filter_beta(beta),
        }
    }

    /// Enable or disable recurrent-state Voice Hold on the ORT backend.
    pub fn set_voice_hold_enabled(&mut self, enabled: bool) {
        match &mut self.backend {
            DeepFilterBackend::Ort(engine) => engine.set_voice_hold_enabled(enabled),
        }
    }

    /// Whether recurrent-state Voice Hold is enabled.
    pub fn voice_hold_enabled(&self) -> bool {
        match &self.backend {
            DeepFilterBackend::Ort(engine) => engine.voice_hold_enabled(),
        }
    }

    /// Total number of recurrent-state Voice Hold restores performed.
    pub fn voice_hold_restore_count(&self) -> u64 {
        match &self.backend {
            DeepFilterBackend::Ort(engine) => engine.voice_hold_restore_count(),
        }
    }

    fn release_backend(&mut self) {}
}

#[cfg(any(test, feature = "test-helpers"))]
impl DeepFilterFFI {
    fn from_fake(
        fake: Arc<fake::Fake>,
        config: DeepFilterRuntimeConfig,
        model_path: &Path,
        identity: Option<identity::ModelIdentity>,
    ) -> Result<Self, String> {
        if let Some(identity) = identity {
            identity::verify(model_path, &identity)?;
        }
        fake.created.fetch_add(1, Ordering::AcqRel);
        if fake.fail_create.load(Ordering::Acquire) {
            return Err(format!(
                "Failed to create DeepFilterNet instance with model: {}",
                model_path.display()
            ));
        }
        let frame_size = fake.frame_length.load(Ordering::Acquire);
        if frame_size != DEEPFILTER_FRAME_SIZE {
            fake.freed.store(true, Ordering::Release);
            return Err(format!(
                "DeepFilterNet frame size mismatch: expected {}, got {}",
                DEEPFILTER_FRAME_SIZE, frame_size
            ));
        }
        let mut wrapper = Self {
            backend: DeepFilterBackend::Fake(fake),
            frame_size,
        };
        wrapper.set_atten_lim(config.attenuation_limit_db());
        wrapper.set_post_filter_beta(config.post_filter_beta());
        Ok(wrapper)
    }

    fn process_frame_backend(
        &mut self,
        input: &[f32; DEEPFILTER_FRAME_SIZE],
        output: &mut [f32; DEEPFILTER_FRAME_SIZE],
    ) -> Result<f32, DeepFilterProcessError> {
        match &mut self.backend {
            DeepFilterBackend::Ort(engine) => engine
                .process_frame(input, output)
                .map_err(|_| DeepFilterProcessError::InferenceFailed),
            DeepFilterBackend::Fake(fake) => Ok(fake.process_frame(input, output)),
        }
    }

    /// Set attenuation limit (dB)
    pub fn set_atten_lim(&mut self, lim_db: f32) {
        match &mut self.backend {
            DeepFilterBackend::Ort(engine) => engine.set_atten_lim(lim_db),
            DeepFilterBackend::Fake(fake) => {
                fake.atten_lim_bits
                    .store(lim_db.to_bits(), Ordering::Release);
            }
        }
    }

    /// Set post filter beta
    pub fn set_post_filter_beta(&mut self, beta: f32) {
        if let DeepFilterBackend::Ort(engine) = &mut self.backend {
            engine.set_post_filter_beta(beta);
        }
    }

    /// Enable or disable recurrent-state Voice Hold on the ORT backend.
    pub fn set_voice_hold_enabled(&mut self, enabled: bool) {
        if let DeepFilterBackend::Ort(engine) = &mut self.backend {
            engine.set_voice_hold_enabled(enabled);
        }
    }

    /// Whether recurrent-state Voice Hold is enabled.
    pub fn voice_hold_enabled(&self) -> bool {
        match &self.backend {
            DeepFilterBackend::Ort(engine) => engine.voice_hold_enabled(),
            DeepFilterBackend::Fake(_) => false,
        }
    }

    /// Total number of recurrent-state Voice Hold restores performed.
    pub fn voice_hold_restore_count(&self) -> u64 {
        match &self.backend {
            DeepFilterBackend::Ort(engine) => engine.voice_hold_restore_count(),
            DeepFilterBackend::Fake(_) => 0,
        }
    }

    fn release_backend(&mut self) {
        if let DeepFilterBackend::Fake(fake) = &self.backend {
            fake.freed.store(true, Ordering::Release);
        }
    }
}

impl Drop for DeepFilterFFI {
    fn drop(&mut self) {
        self.release_backend();
    }
}

// ============================================================================
// PROCESSOR IMPLEMENTATION
// ============================================================================

#[inline]
fn mix_wet_with_aligned_dry(
    wet: &mut [f32; DEEPFILTER_FRAME_SIZE],
    aligned_dry: &[f32; DEEPFILTER_FRAME_SIZE],
    strength: f32,
) {
    for (wet_sample, dry_sample) in wet.iter_mut().zip(aligned_dry.iter().copied()) {
        *wet_sample = *wet_sample * strength + dry_sample * (1.0 - strength);
    }
}

/// The 15 ms strength smoothing step, applied once per 10 ms frame.
fn strength_smoothing_alpha() -> f32 {
    const TAU_MS: f32 = 15.0;
    const SAMPLE_RATE: f32 = 48000.0;
    1.0 - (-1.0 / (TAU_MS / 1000.0 * SAMPLE_RATE / DEEPFILTER_FRAME_SIZE as f32)).exp()
}

pub struct DeepFilterProcessor {
    df: Option<DeepFilterFFI>, // Option for graceful fallback if FFI fails
    /// Set instead of `df` once the library has moved to a worker thread.
    link: Option<WorkerLink>,
    /// Optional wakeup signal passed to any existing or subsequently spawned worker.
    done_wake: OnceLock<Arc<WakeSignal>>,
    input_buffer: FixedAudioRing<ControlledSample, DEEPFILTER_BUFFER_CAPACITY>,
    output_buffer: FixedAudioRing<f32, DEEPFILTER_BUFFER_CAPACITY>,
    input_frame: [ControlledSample; DEEPFILTER_FRAME_SIZE],
    gate_compensation: GateCompensation,
    enabled: bool,
    strength: Arc<AtomicU32>,
    attenuation_limit_db: Arc<AtomicU32>,
    applied_atten_lim_bits: u32,
    smoothed_strength: f32,
    /// Per-frame step of the strength smoother.
    strength_alpha: f32,
    dry_frame: [f32; DEEPFILTER_FRAME_SIZE],
    frame_scratch: [f32; DEEPFILTER_FRAME_SIZE],
    output_frame: [f32; DEEPFILTER_FRAME_SIZE],
    aligned_dry_frame: [f32; DEEPFILTER_FRAME_SIZE],
    dry_delay: [f32; DEEPFILTER_MAX_LATENCY_SAMPLES],
    dry_delay_index: usize,
    invalid_wet_samples: usize,
    load_error: Option<String>, // Store load error for reporting
    model: DeepFilterModel,     // Track which model variant we're using
    backend_failed: bool,
    runtime_error: Option<DeepFilterProcessError>,
    successful_inference_frames: u64,
}

#[derive(Clone, PartialEq, Eq)]
struct VerifiedModelCacheEntry {
    model: DeepFilterModel,
    path: PathBuf,
    len: u64,
    modified: Option<std::time::SystemTime>,
    ok: bool,
}

fn verify_model_identity_cached(model: DeepFilterModel, path: &Path) -> bool {
    static CACHE: OnceLock<Mutex<Vec<VerifiedModelCacheEntry>>> = OnceLock::new();
    let Ok(meta) = std::fs::metadata(path) else {
        return false;
    };
    let len = meta.len();
    let modified = meta.modified().ok();
    let cache = CACHE.get_or_init(|| Mutex::new(Vec::new()));
    if let Ok(entries) = cache.lock() {
        if let Some(entry) = entries.iter().find(|entry| {
            entry.model == model
                && entry.path == path
                && entry.len == len
                && entry.modified == modified
        }) {
            return entry.ok;
        }
    }
    let ok = identity::verify(path, &model.identity()).is_ok();
    if let Ok(mut entries) = cache.lock() {
        entries.retain(|entry| !(entry.model == model && entry.path == path));
        entries.push(VerifiedModelCacheEntry {
            model,
            path: path.to_path_buf(),
            len,
            modified,
            ok,
        });
    }
    ok
}

impl DeepFilterProcessor {
    /// Resolve and verify the active `.afdf` model path for UI availability
    /// checks and pooled offline inference without loading ONNX graphs.
    pub fn verified_model_path(model: DeepFilterModel) -> Option<PathBuf> {
        if !crate::noise_suppressor::deepfilter_experimental_enabled() {
            return None;
        }
        let app_paths = configured_app_owned_paths();
        let allow_external = external_deepfilter_paths_allowed();
        let external_model = env::var_os("DEEPFILTER_MODEL_PATH").map(PathBuf::from);
        let model_path =
            find_model_path(model, &app_paths, allow_external, external_model.as_deref())?;
        let chosen_externally = allow_external
            && external_model.as_deref().is_some_and(|external| {
                model_path == external || model_path == external.join(model.filename())
            });
        if chosen_externally || verify_model_identity_cached(model, &model_path) {
            Some(model_path)
        } else {
            None
        }
    }

    /// Lightweight availability check for UI model listing: verifies that the
    /// requested `.afdf` model container exists on disk (and passes cached
    /// SHA-256 identity verification for bundled models) without loading ONNX
    /// graphs into RAM.
    pub fn is_model_available(model: DeepFilterModel) -> bool {
        Self::verified_model_path(model).is_some()
    }

    pub fn new(strength: Arc<AtomicU32>, model: DeepFilterModel) -> Self {
        Self::new_with_config(strength, model, DeepFilterRuntimeConfig::default())
    }

    pub fn new_with_config(
        strength: Arc<AtomicU32>,
        model: DeepFilterModel,
        runtime_config: DeepFilterRuntimeConfig,
    ) -> Self {
        if !crate::noise_suppressor::deepfilter_experimental_enabled() {
            return Self::with_backend(
                strength,
                model,
                None,
                Some(
                    "DeepFilterNet disabled; set AUDIOFORGE_ENABLE_DEEPFILTER=1 to enable"
                        .to_string(),
                ),
            );
        }

        // Snapshot bootstrap-owned paths before initialization. This happens
        // outside the realtime processing loop.
        let app_paths = configured_app_owned_paths();
        let allow_external = external_deepfilter_paths_allowed();
        let external_model = env::var_os("DEEPFILTER_MODEL_PATH").map(PathBuf::from);
        Self::from_paths(
            strength,
            model,
            runtime_config,
            &app_paths,
            allow_external,
            external_model.as_deref(),
        )
    }

    /// Build the processor by resolving and loading the model from the given
    /// path configuration. Whatever goes wrong while the model is loaded leaves
    /// a passthrough processor whose `backend_error` says why.
    fn from_paths(
        strength: Arc<AtomicU32>,
        model: DeepFilterModel,
        runtime_config: DeepFilterRuntimeConfig,
        app_paths: &AppOwnedDeepFilterPaths,
        allow_external: bool,
        external_model: Option<&Path>,
    ) -> Self {
        let backend = DeepFilterFFI::new(
            model,
            runtime_config,
            app_paths,
            allow_external,
            external_model,
        )
        .map_err(|e| format!("DeepFilterNet init failed: {}", e));
        match backend {
            Ok(df) => {
                let mut processor = Self::with_backend(strength, model, Some(df), None);
                let atten_bits = runtime_config.attenuation_limit_db().to_bits();
                processor
                    .attenuation_limit_db
                    .store(atten_bits, Ordering::Relaxed);
                processor.applied_atten_lim_bits = atten_bits;
                processor
            }
            Err(load_error) => {
                let mut processor = Self::with_backend(strength, model, None, Some(load_error));
                let atten_bits = runtime_config.attenuation_limit_db().to_bits();
                processor
                    .attenuation_limit_db
                    .store(atten_bits, Ordering::Relaxed);
                processor.applied_atten_lim_bits = atten_bits;
                processor
            }
        }
    }

    fn with_backend(
        strength: Arc<AtomicU32>,
        model: DeepFilterModel,
        df: Option<DeepFilterFFI>,
        load_error: Option<String>,
    ) -> Self {
        let initial_strength = unit_or(f32::from_bits(strength.load(Ordering::Relaxed)), 1.0);
        let compensation_delay = match model {
            DeepFilterModel::LowLatency => DEEPFILTER_FRAME_SIZE,
            DeepFilterModel::Standard => 0,
        };
        Self {
            df,
            link: None,
            done_wake: OnceLock::new(),
            input_buffer: FixedAudioRing::new(),
            output_buffer: FixedAudioRing::new(),
            input_frame: [ControlledSample::default(); DEEPFILTER_FRAME_SIZE],
            gate_compensation: GateCompensation::new(compensation_delay),
            enabled: true,
            strength,
            attenuation_limit_db: Arc::new(AtomicU32::new(
                DEFAULT_DEEPFILTER_ATTENUATION_LIMIT_DB.to_bits(),
            )),
            applied_atten_lim_bits: DEFAULT_DEEPFILTER_ATTENUATION_LIMIT_DB.to_bits(),
            smoothed_strength: initial_strength,
            strength_alpha: strength_smoothing_alpha(),
            dry_frame: [0.0; DEEPFILTER_FRAME_SIZE],
            frame_scratch: [0.0; DEEPFILTER_FRAME_SIZE],
            output_frame: [0.0; DEEPFILTER_FRAME_SIZE],
            aligned_dry_frame: [0.0; DEEPFILTER_FRAME_SIZE],
            dry_delay: [0.0; DEEPFILTER_MAX_LATENCY_SAMPLES],
            dry_delay_index: 0,
            invalid_wet_samples: 0,
            load_error,
            model,
            backend_failed: false,
            runtime_error: None,
            successful_inference_frames: 0,
        }
    }

    fn mark_backend_failed_rt(&mut self, error: DeepFilterProcessError) {
        self.backend_failed = true;
        self.runtime_error = Some(error);
    }

    fn push_samples_with_controls(
        &mut self,
        samples: &[f32],
        controls: Option<&[GateControl]>,
    ) -> usize {
        // Callers pass one control per sample. A shorter `controls` limits what
        // is taken, as a full queue does, and the caller sees the shortfall.
        let available =
            controls.map_or(samples.len(), |controls| samples.len().min(controls.len()));
        let accepted = available.min(self.input_buffer.remaining());
        for (index, &sample) in samples[..accepted].iter().enumerate() {
            let gate = controls.map_or(GateControl::BYPASS, |controls| controls[index]);
            self.input_buffer.push(ControlledSample { sample, gate });
        }
        if accepted < samples.len() && !self.backend_failed {
            // The caller answers an overflow by resetting this queue, which
            // restarts the worker's silence clock: a worker that is not
            // answering must be found out before that.
            if let Some(error) = self.worker_failure() {
                self.fail_worker(error);
            }
        }
        accepted
    }

    fn read_input_frame(&mut self) -> usize {
        let read = self.input_buffer.pop_into(&mut self.input_frame);
        for (dry, input) in self.dry_frame[..read].iter_mut().zip(&self.input_frame) {
            *dry = input.sample;
        }
        read
    }

    #[inline]
    fn delay_dry_frame(&mut self) {
        let delay_samples = self.model.latency_samples();
        debug_assert!(delay_samples <= self.dry_delay.len());
        for (input, delayed) in self
            .dry_frame
            .iter()
            .copied()
            .zip(self.aligned_dry_frame.iter_mut())
        {
            *delayed = self.dry_delay[self.dry_delay_index];
            self.dry_delay[self.dry_delay_index] = input;
            self.dry_delay_index += 1;
            if self.dry_delay_index == delay_samples {
                self.dry_delay_index = 0;
            }
        }
    }

    fn reset_dry_delay(&mut self) {
        self.dry_delay.fill(0.0);
        self.aligned_dry_frame.fill(0.0);
        self.dry_delay_index = 0;
        self.invalid_wet_samples = self.model.latency_samples();
        self.gate_compensation.reset();
        // Frames offered to the worker belong to the timeline just discarded.
        if let Some(link) = self.link.as_mut() {
            link.abandon();
        }
    }

    /// Process frames through FFI or fallback
    pub fn process_frames_internal(&mut self) {
        // Advance the 15 ms strength EMA once per processed 10 ms frame so
        // backlog size and callback chunking cannot change the ramp duration.
        // A producer that bypasses `set_strength` must not poison the smoother.
        let target_strength = unit_or(
            f32::from_bits(self.strength.load(Ordering::Relaxed)),
            self.smoothed_strength,
        );
        let alpha = self.strength_alpha;

        if self.link.is_some() {
            self.process_frames_with_worker(alpha, target_strength);
            return;
        }

        // Process complete frames (480 samples each)
        while self.input_buffer.len() >= DEEPFILTER_FRAME_SIZE
            && self.output_buffer.remaining() >= DEEPFILTER_FRAME_SIZE
        {
            let Some(use_aligned_dry) = self.begin_frame(alpha, target_strength) else {
                break;
            };

            // Process through FFI if available
            if self.enabled && !self.backend_failed {
                let target_atten_bits = self.attenuation_limit_db.load(Ordering::Relaxed);
                if let Some(ref mut df) = self.df {
                    if target_atten_bits != self.applied_atten_lim_bits {
                        let target_atten = f32::from_bits(target_atten_bits);
                        if target_atten.is_finite() {
                            df.set_atten_lim(target_atten);
                            self.applied_atten_lim_bits = target_atten_bits;
                        }
                    }
                    match df.process_into(&mut self.frame_scratch, &mut self.output_frame) {
                        Ok(_lsnr) => {
                            self.successful_inference_frames =
                                self.successful_inference_frames.saturating_add(1);
                            self.finish_wet_frame();
                            continue;
                        }
                        Err(error) => {
                            self.mark_backend_failed_rt(error);
                        }
                    }
                }
            }

            self.finish_dry_frame(use_aligned_dry);
        }
    }

    /// Take the next input frame and advance what every frame advances: the
    /// strength smoother and the dry delay. Returns whether the dry copy is
    /// aligned with the model's output (`None`: the queue held no full frame).
    fn begin_frame(&mut self, alpha: f32, target_strength: f32) -> Option<bool> {
        self.smoothed_strength += alpha * (target_strength - self.smoothed_strength);
        if self.read_input_frame() != DEEPFILTER_FRAME_SIZE {
            return None;
        }
        self.frame_scratch.copy_from_slice(&self.dry_frame);
        let use_aligned_dry = self.enabled && self.has_backend();
        if use_aligned_dry {
            self.delay_dry_frame();
        }
        Some(use_aligned_dry)
    }

    /// Queue a frame the model processed (`output_frame`) mixed with its
    /// aligned dry copy.
    fn finish_wet_frame(&mut self) {
        // Preserved model overlap predates a soft reset. Only the wet prefix
        // is invalid; aligned dry stays intact.
        let invalid = self.invalid_wet_samples.min(DEEPFILTER_FRAME_SIZE);
        self.output_frame[..invalid].fill(0.0);
        self.invalid_wet_samples -= invalid;
        for (wet, input) in self.output_frame.iter_mut().zip(&self.input_frame) {
            let ratio = self.gate_compensation.next_ratio(input.gate);
            if ratio != 1.0 {
                *wet *= ratio;
            }
        }
        mix_wet_with_aligned_dry(
            &mut self.output_frame,
            &self.aligned_dry_frame,
            self.smoothed_strength,
        );
        self.output_buffer.push_slice(&self.output_frame);
    }

    /// Queue a frame the model did not process. Passthrough preserves the
    /// selected backend's fixed latency after a runtime failure, but does not
    /// delay an unavailable backend.
    fn finish_dry_frame(&mut self, use_aligned_dry: bool) {
        if use_aligned_dry {
            self.output_frame.copy_from_slice(&self.aligned_dry_frame);
        } else {
            self.output_frame.copy_from_slice(&self.dry_frame);
        }
        self.output_buffer.push_slice(&self.output_frame);
    }

    /// Worker mode of `process_frames_internal`: queue the frames whose result
    /// is back, then hand the newly complete frames to the worker. A worker
    /// that has stopped or stalled turns the rest into dry passthrough.
    fn process_frames_with_worker(&mut self, alpha: f32, target_strength: f32) {
        let failure = self.worker_failure();
        while self.input_buffer.len() >= DEEPFILTER_FRAME_SIZE
            && self.output_buffer.remaining() >= DEEPFILTER_FRAME_SIZE
        {
            let mut wet = false;
            if self.enabled && !self.backend_failed {
                wet = self
                    .link
                    .as_mut()
                    .is_some_and(|link| link.take_head(&mut self.output_frame));
                if !wet {
                    let Some(error) = failure else {
                        break;
                    };
                    self.fail_worker(error);
                }
            }
            let Some(use_aligned_dry) = self.begin_frame(alpha, target_strength) else {
                break;
            };
            if wet {
                self.finish_wet_frame();
            } else {
                self.finish_dry_frame(use_aligned_dry);
            }
        }
        if let Some(error) = failure {
            if !self.backend_failed {
                self.fail_worker(error);
            }
        }
        self.offer_frames();
    }

    /// Why the worker will answer no more, if that is known now.
    fn worker_failure(&mut self) -> Option<DeepFilterProcessError> {
        self.link
            .as_mut()
            .and_then(|link| link.failure(&mut self.output_frame))
    }

    /// Hand complete frames not yet offered to the worker, as many as it will
    /// take; the rest wait in `input_buffer` for the next call. Only their
    /// samples are copied.
    fn offer_frames(&mut self) {
        if !self.enabled || self.backend_failed {
            return;
        }
        let Some(link) = self.link.as_mut() else {
            return;
        };
        while link.has_room()
            && (link.offered() + 1) * DEEPFILTER_FRAME_SIZE <= self.input_buffer.len()
        {
            self.input_buffer.peek_into(
                link.offered() * DEEPFILTER_FRAME_SIZE,
                &mut self.input_frame,
            );
            for (scratch, input) in self.frame_scratch.iter_mut().zip(&self.input_frame) {
                *scratch = input.sample;
            }
            if !link.offer(&self.frame_scratch) {
                break;
            }
        }
    }

    /// The worker will answer no more: pass the audio through dry from here
    /// on, and let the worker go (a stalled one would otherwise keep its
    /// thread and the library state until the engine is dropped).
    fn fail_worker(&mut self, error: DeepFilterProcessError) {
        self.mark_backend_failed_rt(error);
        if let Some(link) = self.link.as_mut() {
            link.abandon();
            link.stop();
        }
    }

    /// Whether a library is behind this processor: inline or at the worker.
    fn has_backend(&self) -> bool {
        self.df.is_some() || self.link.is_some()
    }

    /// Move the library to a worker thread, for the live DSP loop. Without
    /// this the processor answers inline, as offline callers need. A worker
    /// that cannot start leaves the unavailable-backend passthrough.
    pub fn with_worker(mut self) -> Self {
        if let Some(df) = self.df.take() {
            let initial_atten_db =
                f32::from_bits(self.attenuation_limit_db.load(Ordering::Relaxed));
            match InferenceWorker::spawn(df, initial_atten_db) {
                Ok(worker) => {
                    if let Some(wake) = self.done_wake.get() {
                        worker.set_done_wake(Arc::clone(wake));
                    }
                    if self.model == DeepFilterModel::Standard {
                        if let Some(ll_path) =
                            Self::verified_model_path(DeepFilterModel::LowLatency)
                        {
                            let _ = worker.set_adaptive_fallback_ll_path(ll_path);
                        }
                    }
                    self.link = Some(WorkerLink::new(worker));
                }
                Err(error) => {
                    self.load_error = Some(format!(
                        "DeepFilterNet init failed: worker thread did not start: {error}"
                    ));
                }
            }
        }
        self
    }

    /// Attach a lock-free wakeup signal notified when the worker finishes a
    /// frame or exits with a failure. Stored so a worker spawned later via
    /// [`Self::with_worker`] receives it too.
    pub fn set_done_wake(&self, wake: Arc<WakeSignal>) {
        if let Some(link) = self.link.as_ref() {
            link.set_done_wake(Arc::clone(&wake));
        }
        let _ = self.done_wake.set(wake);
    }

    /// Update the live DeepFilter attenuation limit (dB) lock-free.
    pub fn set_attenuation_limit_db(&self, limit_db: f32) {
        if !limit_db.is_finite() {
            return;
        }
        let clamped = limit_db.clamp(
            crate::ranges::DEEPFILTER_ATTENUATION_LIMIT_MIN_DB as f32,
            crate::ranges::DEEPFILTER_ATTENUATION_LIMIT_MAX_DB as f32,
        );
        self.attenuation_limit_db
            .store(clamped.to_bits(), Ordering::Relaxed);
        if let Some(link) = self.link.as_ref() {
            link.set_attenuation_limit_db(clamped);
        }
    }

    /// Return the configured DeepFilter attenuation limit (dB).
    pub fn get_attenuation_limit_db(&self) -> f32 {
        f32::from_bits(self.attenuation_limit_db.load(Ordering::Relaxed))
    }

    /// Enable or disable recurrent-state Voice Hold.
    pub fn set_voice_hold_enabled(&mut self, enabled: bool) {
        if let Some(link) = self.link.as_ref() {
            link.set_voice_hold_enabled(enabled);
        }
        if let Some(df) = self.df.as_mut() {
            df.set_voice_hold_enabled(enabled);
        }
    }

    /// Whether recurrent-state Voice Hold is currently enabled.
    pub fn voice_hold_enabled(&self) -> bool {
        if let Some(link) = self.link.as_ref() {
            link.voice_hold_enabled()
        } else if let Some(df) = self.df.as_ref() {
            df.voice_hold_enabled()
        } else {
            false
        }
    }

    /// Total number of recurrent-state Voice Hold restores performed.
    pub fn voice_hold_restore_count(&self) -> u64 {
        if let Some(link) = self.link.as_ref() {
            link.voice_hold_restore_count()
        } else if let Some(df) = self.df.as_ref() {
            df.voice_hold_restore_count()
        } else {
            0
        }
    }

    /// Wait-free speech activity hint for Voice Hold when running on a worker.
    pub fn set_speech_active_hint(&self, active: bool) {
        if let Some(link) = self.link.as_ref() {
            link.set_speech_active_hint(active);
        }
    }

    /// Clear any external speech activity hint so Voice Hold falls back to energy detection.
    pub fn clear_speech_active_hint(&self) {
        if let Some(link) = self.link.as_ref() {
            link.clear_speech_active_hint();
        }
    }

    /// Enable or disable the worker-side adaptive CPU model ladder.
    pub fn set_adaptive_ladder_enabled(&self, enabled: bool) {
        if let Some(link) = self.link.as_ref() {
            link.set_adaptive_ladder_enabled(enabled);
        }
    }

    /// Whether the worker-side adaptive CPU model ladder is enabled.
    pub fn adaptive_ladder_enabled(&self) -> bool {
        self.link
            .as_ref()
            .is_some_and(WorkerLink::adaptive_ladder_enabled)
    }

    /// Active tier of the worker-side adaptive CPU model ladder.
    pub fn adaptive_ladder_tier(&self) -> AdaptiveLadderTier {
        self.link.as_ref().map_or(
            AdaptiveLadderTier::Standard,
            WorkerLink::adaptive_ladder_tier,
        )
    }

    /// Number of step-downs performed by the adaptive CPU model ladder.
    pub fn adaptive_stepdown_count(&self) -> u64 {
        self.link
            .as_ref()
            .map_or(0, WorkerLink::adaptive_stepdown_count)
    }

    /// Most recent worker-thread DeepFilter frame inference duration (microseconds).
    pub fn last_inference_us(&self) -> u32 {
        self.link.as_ref().map_or(0, WorkerLink::last_inference_us)
    }

    /// Check if FFI is available (not in passthrough fallback mode)
    pub fn is_ffi_available(&self) -> bool {
        self.has_backend() && !self.backend_failed
    }

    /// True when inference runs asynchronously on a dedicated worker thread
    /// (adding one 480-sample transit frame of steady-state latency in polled hosts).
    #[inline]
    pub fn uses_worker(&self) -> bool {
        self.link.is_some()
    }

    /// Discard up to `count` oldest queued wet output samples without allocating,
    /// returning how many samples were dropped. Used by polled hosts (e.g. APO)
    /// to prevent permanent latency ratcheting after a late worker frame.
    #[inline]
    pub fn drop_oldest_output(&mut self, count: usize) -> usize {
        let mut remaining = count.min(self.output_buffer.len());
        let mut dropped = 0;
        let mut discard = [0.0_f32; DEEPFILTER_FRAME_SIZE];
        while remaining > 0 {
            let chunk = remaining.min(discard.len());
            let popped = self.output_buffer.pop_into(&mut discard[..chunk]);
            if popped == 0 {
                break;
            }
            dropped += popped;
            remaining -= popped;
        }
        dropped
    }

    /// Get load/runtime error if the backend is unavailable.
    pub fn backend_error(&self) -> Option<&str> {
        self.load_error
            .as_deref()
            .or_else(|| self.runtime_error.map(DeepFilterProcessError::as_str))
    }

    pub fn backend_failed(&self) -> bool {
        self.backend_failed
    }

    fn effective_latency_samples(&self) -> usize {
        if self.enabled && self.has_backend() {
            self.model.latency_samples()
        } else {
            // Disabled/unavailable passthrough still waits for one common
            // 480-sample frame, but does not enter the model lookahead.
            DEEPFILTER_FRAME_SIZE
        }
    }
}

// ============================================================================
// TRAIT IMPLEMENTATION
// ============================================================================

impl ControlledNoiseSuppressor for DeepFilterProcessor {
    fn push_controlled_samples(&mut self, samples: &[f32], controls: &[GateControl]) -> usize {
        self.push_samples_with_controls(samples, Some(controls))
    }

    fn set_done_wake(&mut self, wake: Arc<WakeSignal>) {
        DeepFilterProcessor::set_done_wake(self, wake);
    }
}

impl NoiseSuppressor for DeepFilterProcessor {
    fn push_samples(&mut self, samples: &[f32]) -> usize {
        self.push_samples_with_controls(samples, None)
    }

    fn process_frames(&mut self) {
        if self.enabled {
            self.process_frames_internal();
        } else {
            // Disabled: passthrough
            while self.input_buffer.len() >= DEEPFILTER_FRAME_SIZE
                && self.output_buffer.remaining() >= DEEPFILTER_FRAME_SIZE
            {
                let read = self.read_input_frame();
                if read != DEEPFILTER_FRAME_SIZE {
                    break;
                }
                self.output_buffer.push_slice(&self.dry_frame);
            }
        }
    }

    fn available_samples(&self) -> usize {
        self.output_buffer.len()
    }

    fn pop_samples_into(&mut self, buffer: &mut [f32]) -> usize {
        let count = buffer.len().min(self.available_samples());
        self.output_buffer.pop_into(&mut buffer[..count])
    }

    fn set_strength(&self, value: f32) {
        let clamped = unit_or(value, self.get_strength());
        let bits = clamped.to_bits();
        self.strength.store(bits, Ordering::Relaxed);
    }

    fn get_strength(&self) -> f32 {
        f32::from_bits(self.strength.load(Ordering::Relaxed))
    }

    fn set_attenuation_limit_db(&self, limit_db: f32) {
        DeepFilterProcessor::set_attenuation_limit_db(self, limit_db);
    }

    fn get_attenuation_limit_db(&self) -> f32 {
        DeepFilterProcessor::get_attenuation_limit_db(self)
    }

    fn set_voice_hold_enabled(&mut self, enabled: bool) {
        DeepFilterProcessor::set_voice_hold_enabled(self, enabled);
    }

    fn voice_hold_restore_count(&self) -> u64 {
        DeepFilterProcessor::voice_hold_restore_count(self)
    }

    fn set_speech_active_hint(&self, active: bool) {
        DeepFilterProcessor::set_speech_active_hint(self, active);
    }

    fn clear_speech_active_hint(&self) {
        DeepFilterProcessor::clear_speech_active_hint(self);
    }

    fn set_adaptive_ladder_enabled(&self, enabled: bool) {
        DeepFilterProcessor::set_adaptive_ladder_enabled(self, enabled);
    }

    fn adaptive_ladder_tier(&self) -> u8 {
        DeepFilterProcessor::adaptive_ladder_tier(self).as_u8()
    }

    fn adaptive_stepdown_count(&self) -> u64 {
        DeepFilterProcessor::adaptive_stepdown_count(self)
    }

    fn set_enabled(&mut self, enabled: bool) {
        if self.enabled != enabled {
            self.reset_dry_delay();
        }
        self.enabled = enabled;
    }

    fn is_enabled(&self) -> bool {
        self.enabled
    }

    fn soft_reset(&mut self) {
        // Clear all buffers without resetting the model/state
        self.input_buffer.clear();
        self.output_buffer.clear();
        self.dry_frame.fill(0.0);
        self.frame_scratch.fill(0.0);
        self.output_frame.fill(0.0);
        self.reset_dry_delay();
        // Keep smoothed_strength to avoid zipper noise
    }

    fn pending_input(&self) -> usize {
        self.input_buffer.len()
    }

    fn model_type(&self) -> NoiseModel {
        match self.model {
            DeepFilterModel::LowLatency => NoiseModel::DeepFilterNetLL,
            DeepFilterModel::Standard => NoiseModel::DeepFilterNet,
        }
    }

    fn latency_samples(&self) -> usize {
        self.effective_latency_samples()
    }

    fn backend_available(&self) -> bool {
        self.is_ffi_available()
    }

    fn backend_error(&self) -> Option<&str> {
        DeepFilterProcessor::backend_error(self)
    }

    fn backend_failed(&self) -> bool {
        DeepFilterProcessor::backend_failed(self)
    }

    fn successful_inference_frames(&self) -> u64 {
        self.link.as_ref().map_or(
            self.successful_inference_frames,
            WorkerLink::inferred_frames,
        )
    }

    fn retire(&mut self) {
        if let Some(link) = self.link.as_ref() {
            link.stop();
        }
    }

    fn reported_latency_samples(&self) -> usize {
        if !self.has_backend() {
            return 0;
        }
        match self.link.as_ref() {
            // A frame at the worker reports the smoothed measured transit EWMA
            // (clamped to `[48, 2400]` samples), and only frames it is late
            // with are counted one by one so a backlog shows.
            Some(link) if self.enabled && !self.backend_failed => {
                let unoffered = self
                    .input_buffer
                    .len()
                    .saturating_sub(link.offered() * DEEPFILTER_FRAME_SIZE);
                self.latency_samples()
                    + unoffered
                    + link.transit_samples()
                    + link.late_frames() * DEEPFILTER_FRAME_SIZE
            }
            _ => self.latency_samples() + self.pending_input(),
        }
    }

    fn has_pending_work(&self) -> bool {
        self.link.as_ref().is_some_and(|link| {
            self.enabled
                && !self.backend_failed
                && (link.offered() > 0 || self.input_buffer.len() >= DEEPFILTER_FRAME_SIZE)
        })
    }
}

impl Default for DeepFilterProcessor {
    fn default() -> Self {
        Self::new(
            Arc::new(AtomicU32::new(1.0_f32.to_bits())),
            DeepFilterModel::LowLatency,
        ) // 100% strength default, LL model
    }
}

// ============================================================================
// TESTS
// ============================================================================

include!("deepfilter_ffi/tests.rs");
