//! Background ONNX Runtime loader and Silero VAD worker thread for `audiodg.exe`.
//!
//! Resolves `audioforge_apo.dll`'s own admin-owned directory via
//! `GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS)` +
//! `GetModuleFileNameW`, initializes ONNX Runtime dynamically from that
//! directory (never from user-writable `%LOCALAPPDATA%`), configures
//! DeepFilterNet3 model paths, and runs Silero VAD off the realtime thread.
//!
//! Any missing or corrupt DLL/model degrades gracefully to passthrough
//! (`vad_available = false`, `df_available = false`) while RNNoise and all
//! classical DSP stages keep running unaffected.

use audioforge_apo_ipc::heartbeat::current_tick_ms;
use audioforge_dsp::deepfilter_ffi::{
    configure_app_owned_paths, set_worker_thread_hooks, DeepFilterModel, DeepFilterProcessor,
    DeepFilterRuntimeConfig, WorkerGuard, WorkerThreadHooks,
};
use audioforge_dsp::noise_suppressor::NoiseSuppressor;
use audioforge_dsp::ort_init;
use audioforge_dsp::vad::SileroVAD;
use core::cell::UnsafeCell;
use core::ptr::null_mut;
use core::sync::atomic::{AtomicBool, AtomicPtr, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::path::PathBuf;
use std::sync::{Arc, OnceLock};
use std::thread::{self, JoinHandle};
use std::time::Duration;

/// Capacity of the preallocated lock-free SPSC ring feeding mono samples to
/// the background Silero VAD worker thread (~341 ms at 48 kHz).
pub const VAD_RING_CAPACITY: usize = 16_384;

/// Wait-free single-owner RAII lease guard backed by an [`AtomicBool`].
/// Prevents aliasing/data-race UB across safe `&VadAudioRing` callers with
/// zero locking and zero heap allocation.
struct AtomicLeaseGuard<'a> {
    flag: &'a AtomicBool,
}

impl<'a> AtomicLeaseGuard<'a> {
    #[inline]
    fn try_acquire(flag: &'a AtomicBool) -> Option<Self> {
        if flag
            .compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed)
            .is_ok()
        {
            Some(Self { flag })
        } else {
            None
        }
    }
}

impl Drop for AtomicLeaseGuard<'_> {
    #[inline]
    fn drop(&mut self) {
        self.flag.store(false, Ordering::Release);
    }
}

/// Lock-free single-producer / single-consumer ring buffer for mono `f32` audio
/// sent from `APOProcess` to the background VAD worker thread.
pub struct VadAudioRing {
    data: Box<[UnsafeCell<f32>]>,
    mask: usize,
    write_idx: AtomicUsize,
    read_idx: AtomicUsize,
    producer_busy: AtomicBool,
    consumer_busy: AtomicBool,
}

// SAFETY: Active producer (`push_slice`) and active consumer (`pop_into`)
// synchronize slot ownership through Acquire/Release atomics on `write_idx`
// and `read_idx`, while `producer_busy` / `consumer_busy` enforce exclusive
// single-producer and single-consumer access across safe `&VadAudioRing` calls.
unsafe impl Send for VadAudioRing {}
unsafe impl Sync for VadAudioRing {}

impl Default for VadAudioRing {
    fn default() -> Self {
        Self::new(VAD_RING_CAPACITY)
    }
}

impl VadAudioRing {
    /// Allocate a power-of-two ring buffer (`capacity` rounded up if needed).
    pub fn new(capacity: usize) -> Self {
        let cap = capacity.max(2).next_power_of_two();
        let data = (0..cap)
            .map(|_| UnsafeCell::new(0.0_f32))
            .collect::<Vec<_>>()
            .into_boxed_slice();
        Self {
            data,
            mask: cap - 1,
            write_idx: AtomicUsize::new(0),
            read_idx: AtomicUsize::new(0),
            producer_busy: AtomicBool::new(false),
            consumer_busy: AtomicBool::new(false),
        }
    }

    /// Push as many samples as fit without blocking or allocating.
    #[inline]
    pub fn push_slice(&self, samples: &[f32]) -> usize {
        let Some(_producer_lease) = AtomicLeaseGuard::try_acquire(&self.producer_busy) else {
            return 0;
        };
        let write = self.write_idx.load(Ordering::Relaxed);
        let read = self.read_idx.load(Ordering::Acquire);
        let used = write.wrapping_sub(read);
        let free = self.data.len().saturating_sub(used);
        let count = samples.len().min(free);
        for (i, &sample) in samples.iter().take(count).enumerate() {
            let slot = write.wrapping_add(i) & self.mask;
            // SAFETY: Slot is owned by producer until `write_idx` advances.
            unsafe {
                *self.data[slot].get() = sample;
            }
        }
        if count > 0 {
            self.write_idx
                .store(write.wrapping_add(count), Ordering::Release);
        }
        count
    }

    /// Pop up to `out.len()` samples on the consumer thread.
    #[inline]
    pub fn pop_into(&self, out: &mut [f32]) -> usize {
        let Some(_consumer_lease) = AtomicLeaseGuard::try_acquire(&self.consumer_busy) else {
            return 0;
        };
        let read = self.read_idx.load(Ordering::Relaxed);
        let write = self.write_idx.load(Ordering::Acquire);
        let avail = write.wrapping_sub(read);
        let count = out.len().min(avail);
        for (i, dst) in out.iter_mut().take(count).enumerate() {
            let slot = read.wrapping_add(i) & self.mask;
            // SAFETY: Slot is owned by consumer until `read_idx` advances.
            *dst = unsafe { *self.data[slot].get() };
        }
        if count > 0 {
            self.read_idx
                .store(read.wrapping_add(count), Ordering::Release);
        }
        count
    }
}

/// Atomic status shared between the background neural loader / VAD worker and
/// the realtime `APOProcess` path.
pub struct NeuralSharedState {
    pub vad_ring: VadAudioRing,
    /// Shared suppressor strength atomic consumed by both inline RNNoise and
    /// background-constructed `DeepFilterProcessor` instances.
    pub suppressor_strength: Arc<AtomicU32>,
    sample_rate: AtomicU32,
    vad_probability_bits: AtomicU32,
    vad_last_update_ms: AtomicU64,
    vad_available: AtomicBool,
    vad_enabled: AtomicBool,
    vad_threshold_bits: AtomicU32,
    vad_pre_gain_bits: AtomicU32,
    df_ll_available: AtomicBool,
    df_std_available: AtomicBool,
    df_ll_needed: AtomicBool,
    df_std_needed: AtomicBool,
    pending_df_ll: AtomicPtr<DeepFilterProcessor>,
    pending_df_std: AtomicPtr<DeepFilterProcessor>,
    ort_ready: AtomicBool,
    stop: AtomicBool,
}

// SAFETY: `DeepFilterProcessor` is `Send`, and ownership of any non-null pointer
// stored in `pending_df_ll` / `pending_df_std` is transferred atomically via
// `swap(null_mut(), AcqRel)` (with `Drop` reclaiming any unclaimed pointer).
unsafe impl Send for NeuralSharedState {}
unsafe impl Sync for NeuralSharedState {}

impl Drop for NeuralSharedState {
    fn drop(&mut self) {
        let ll = self.pending_df_ll.get_mut();
        if !ll.is_null() {
            // SAFETY: Unclaimed pointer was allocated by `Box::into_raw` in `publish_df_ll`.
            let mut proc = unsafe { Box::from_raw(*ll) };
            proc.retire();
            *ll = null_mut();
        }
        let std_ptr = self.pending_df_std.get_mut();
        if !std_ptr.is_null() {
            // SAFETY: Unclaimed pointer was allocated by `Box::into_raw` in `publish_df_std`.
            let mut proc = unsafe { Box::from_raw(*std_ptr) };
            proc.retire();
            *std_ptr = null_mut();
        }
    }
}

impl Default for NeuralSharedState {
    fn default() -> Self {
        Self::new()
    }
}

impl NeuralSharedState {
    pub fn new() -> Self {
        Self {
            vad_ring: VadAudioRing::new(VAD_RING_CAPACITY),
            suppressor_strength: Arc::new(AtomicU32::new(1.0_f32.to_bits())),
            sample_rate: AtomicU32::new(0),
            vad_probability_bits: AtomicU32::new(0.0_f32.to_bits()),
            vad_last_update_ms: AtomicU64::new(0),
            vad_available: AtomicBool::new(false),
            vad_enabled: AtomicBool::new(false),
            vad_threshold_bits: AtomicU32::new(0.48_f32.to_bits()),
            vad_pre_gain_bits: AtomicU32::new(1.0_f32.to_bits()),
            df_ll_available: AtomicBool::new(false),
            df_std_available: AtomicBool::new(false),
            // Lazy by default: ONNX Runtime and DeepFilter/Silero sessions are
            // only initialized when the active parameters actually request them.
            df_ll_needed: AtomicBool::new(false),
            df_std_needed: AtomicBool::new(false),
            pending_df_ll: AtomicPtr::new(null_mut()),
            pending_df_std: AtomicPtr::new(null_mut()),
            ort_ready: AtomicBool::new(false),
            stop: AtomicBool::new(false),
        }
    }

    /// Record the negotiated stream sample rate from `LockForProcess`.
    #[inline]
    pub fn set_sample_rate(&self, sample_rate: u32) {
        let rate = if sample_rate == 0 {
            0
        } else {
            sample_rate.max(8_000)
        };
        self.sample_rate.store(rate, Ordering::Release);
    }

    /// Current negotiated stream sample rate (`0` until `LockForProcess`).
    #[inline]
    pub fn sample_rate(&self) -> u32 {
        self.sample_rate.load(Ordering::Acquire)
    }

    /// Request the background loader to construct fresh DeepFilter processors
    /// off-RT (e.g. after `UnlockForProcess` retired the previous instances).
    #[inline]
    pub fn request_df_ll(&self) {
        self.df_ll_needed.store(true, Ordering::Release);
    }

    /// Request the background loader to construct a fresh Standard DeepFilter
    /// processor off-RT.
    #[inline]
    pub fn request_df_std(&self) {
        self.df_std_needed.store(true, Ordering::Release);
    }

    /// Publish a freshly constructed Low-Latency DeepFilter processor off-RT,
    /// retiring and dropping any previous unclaimed pointer on the caller thread.
    pub fn publish_df_ll(&self, processor: Box<DeepFilterProcessor>) {
        let prev = self
            .pending_df_ll
            .swap(Box::into_raw(processor), Ordering::AcqRel);
        if !prev.is_null() {
            // SAFETY: Previous pointer came from `Box::into_raw` and is now exclusively owned here.
            let mut old = unsafe { Box::from_raw(prev) };
            old.retire();
        }
    }

    /// Publish a freshly constructed Standard DeepFilter processor off-RT,
    /// retiring and dropping any previous unclaimed pointer on the caller thread.
    pub fn publish_df_std(&self, processor: Box<DeepFilterProcessor>) {
        let prev = self
            .pending_df_std
            .swap(Box::into_raw(processor), Ordering::AcqRel);
        if !prev.is_null() {
            // SAFETY: Previous pointer came from `Box::into_raw` and is now exclusively owned here.
            let mut old = unsafe { Box::from_raw(prev) };
            old.retire();
        }
    }

    /// Take ownership of a ready Low-Latency DeepFilter processor without
    /// allocating, blocking, or dropping anything on the realtime thread.
    #[inline]
    pub fn try_take_df_ll(&self) -> Option<Box<DeepFilterProcessor>> {
        let ptr = self.pending_df_ll.swap(null_mut(), Ordering::AcqRel);
        if ptr.is_null() {
            None
        } else {
            // SAFETY: Non-null pointer originated from `Box::into_raw` in `publish_df_ll`.
            Some(unsafe { Box::from_raw(ptr) })
        }
    }

    /// Take ownership of a ready Standard DeepFilter processor without
    /// allocating, blocking, or dropping anything on the realtime thread.
    #[inline]
    pub fn try_take_df_std(&self) -> Option<Box<DeepFilterProcessor>> {
        let ptr = self.pending_df_std.swap(null_mut(), Ordering::AcqRel);
        if ptr.is_null() {
            None
        } else {
            // SAFETY: Non-null pointer originated from `Box::into_raw` in `publish_df_std`.
            Some(unsafe { Box::from_raw(ptr) })
        }
    }

    #[inline]
    pub fn vad_probability(&self) -> f32 {
        f32::from_bits(self.vad_probability_bits.load(Ordering::Acquire))
    }

    /// Monotonic tick (ms) of the last completed Silero VAD inference (`0` if none).
    #[inline]
    pub fn vad_last_update_ms(&self) -> u64 {
        self.vad_last_update_ms.load(Ordering::Acquire)
    }

    /// Smooth freshness reliability in `[0.0, 1.0]` matching `DspLoop`'s
    /// 500 ms staleness window (`1.0` <= 250 ms, smoothstep to `0.0` at 500 ms).
    #[inline]
    pub fn vad_reliability(&self, now_ms: u64) -> f64 {
        if !self.is_vad_available() {
            return 0.0;
        }
        let last_ms = self.vad_last_update_ms.load(Ordering::Acquire);
        if last_ms == 0 {
            return 0.0;
        }
        const STALE_MS: u64 = 500;
        const HALF_STALE_MS: u64 = STALE_MS / 2;
        let age_ms = now_ms.saturating_sub(last_ms);
        if age_ms > STALE_MS {
            return 0.0;
        }
        if age_ms <= HALF_STALE_MS {
            return 1.0;
        }
        let t = (1.0 - (age_ms - HALF_STALE_MS) as f64 / HALF_STALE_MS as f64).clamp(0.0, 1.0);
        t * t * (3.0 - 2.0 * t)
    }

    #[inline]
    pub fn is_df_ll_requested(&self) -> bool {
        self.df_ll_needed.load(Ordering::Acquire)
    }

    #[inline]
    pub fn is_df_std_requested(&self) -> bool {
        self.df_std_needed.load(Ordering::Acquire)
    }

    #[inline]
    pub fn is_vad_available(&self) -> bool {
        self.vad_available.load(Ordering::Acquire)
    }

    #[inline]
    pub fn is_df_ll_available(&self) -> bool {
        self.df_ll_available.load(Ordering::Acquire)
    }

    #[inline]
    pub fn is_df_std_available(&self) -> bool {
        self.df_std_available.load(Ordering::Acquire)
    }

    #[inline]
    pub fn is_ort_ready(&self) -> bool {
        self.ort_ready.load(Ordering::Acquire)
    }

    #[inline]
    pub fn set_vad_params(&self, enabled: bool, threshold: f32, pre_gain: f32) {
        self.vad_enabled.store(enabled, Ordering::Release);
        self.vad_threshold_bits
            .store(threshold.to_bits(), Ordering::Release);
        self.vad_pre_gain_bits
            .store(pre_gain.to_bits(), Ordering::Release);
    }

    #[inline]
    pub fn request_stop(&self) {
        self.stop.store(true, Ordering::Release);
    }
}

/// No-op promotion hook installed once so `audioforge-dsp`'s DeepFilter worker
/// never mutates `audiodg.exe` MMCSS or process scheduling policy.
fn noop_promote_worker(
    _sample_rate: u32,
    _timeout: Duration,
    answered: Box<dyn FnOnce(bool) + Send + 'static>,
) -> Option<WorkerGuard> {
    answered(false);
    None
}

fn noop_busy_limit() -> Option<Duration> {
    None
}

/// Install the no-op DeepFilter worker hooks once per process.
pub fn install_apo_worker_hooks() {
    static INSTALLED: OnceLock<()> = OnceLock::new();
    INSTALLED.get_or_init(|| {
        let _ = set_worker_thread_hooks(WorkerThreadHooks {
            promote: noop_promote_worker,
            busy_limit: noop_busy_limit,
        });
    });
}

/// Resolve the directory containing `audioforge_apo.dll` without trusting CWD
/// or user-writable `%LOCALAPPDATA%`.
pub fn resolve_dll_directory() -> Option<PathBuf> {
    #[cfg(windows)]
    {
        use core::ffi::c_void;
        use core::ptr::null_mut;

        const GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS: u32 = 0x0000_0004;
        const GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT: u32 = 0x0000_0002;
        const MAX_PATH_EXTENDED: usize = 32_768;

        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn GetModuleHandleExW(
                dw_flags: u32,
                lp_module_name: *const u16,
                ph_module: *mut *mut c_void,
            ) -> i32;
            fn GetModuleFileNameW(h_module: *mut c_void, lp_filename: *mut u16, n_size: u32)
                -> u32;
        }

        let mut hmodule: *mut c_void = null_mut();
        let anchor_ptr = (&crate::DLL_ANCHOR as *const u8).cast::<u16>();
        // SAFETY: `DLL_ANCHOR` is a static inside this DLL; UNCHANGED_REFCOUNT
        // keeps the handle valid for the lifetime of the loaded module.
        let ok = unsafe {
            GetModuleHandleExW(
                GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS
                    | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                anchor_ptr,
                &mut hmodule,
            )
        };
        if ok == 0 || hmodule.is_null() {
            return None;
        }

        let mut buf = vec![0_u16; 512];
        loop {
            // SAFETY: `hmodule` is valid and `buf` holds `buf.len()` UTF-16 code units.
            let len = unsafe { GetModuleFileNameW(hmodule, buf.as_mut_ptr(), buf.len() as u32) };
            if len == 0 {
                return None;
            }
            if (len as usize) < buf.len() {
                use std::os::windows::ffi::OsStringExt;
                let path = PathBuf::from(std::ffi::OsString::from_wide(&buf[..len as usize]));
                return path.parent().map(PathBuf::from);
            }
            if buf.len() >= MAX_PATH_EXTENDED {
                return None;
            }
            buf.resize((buf.len() * 2).min(MAX_PATH_EXTENDED), 0);
        }
    }
    #[cfg(not(windows))]
    {
        None
    }
}

/// Handle to the background ONNX Runtime loader + Silero VAD worker thread.
pub struct NeuralLoader {
    shared: Arc<NeuralSharedState>,
    worker: Option<JoinHandle<()>>,
}

impl NeuralLoader {
    /// Construct a loader handle without spawning a thread yet.
    pub fn new(shared: Arc<NeuralSharedState>) -> Self {
        Self {
            shared,
            worker: None,
        }
    }

    /// Borrow the shared atomic state.
    #[inline]
    pub fn shared(&self) -> &Arc<NeuralSharedState> {
        &self.shared
    }

    /// Spawn the background loader/VAD thread if not already running.
    ///
    /// If `sample_rate` is `Some(rate)`, records the negotiated stream rate
    /// before starting so Silero VAD is constructed with the real rate.
    /// When `None`, the worker initializes ORT and DeepFilterNet3 immediately
    /// and waits for `LockForProcess` to publish the negotiated rate before
    /// constructing Silero VAD.
    ///
    /// Called only from non-RT `Initialize` / `LockForProcess`, never from
    /// `APOProcess`.
    pub fn start(&mut self, sample_rate: Option<u32>) {
        if let Some(sr) = sample_rate {
            self.shared.set_sample_rate(sr);
        }
        if self.worker.is_some() {
            return;
        }
        install_apo_worker_hooks();
        let shared = Arc::clone(&self.shared);
        let handle = thread::Builder::new()
            .name("audioforge-apo-neural".to_owned())
            .spawn(move || {
                run_neural_worker(shared);
            });
        if let Ok(join) = handle {
            self.worker = Some(join);
        }
    }

    /// Signal the background thread to exit and join it (non-RT teardown only).
    pub fn stop(&mut self) {
        self.shared.request_stop();
        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }
    }
}

impl Drop for NeuralLoader {
    fn drop(&mut self) {
        self.stop();
    }
}

fn try_build_and_publish_df(shared: &NeuralSharedState, model: DeepFilterModel) {
    let available = DeepFilterProcessor::is_model_available(model);
    let avail_flag = match model {
        DeepFilterModel::LowLatency => &shared.df_ll_available,
        DeepFilterModel::Standard => &shared.df_std_available,
    };
    avail_flag.store(available, Ordering::Release);
    if !available {
        return;
    }

    let mut proc = Box::new(
        DeepFilterProcessor::new_with_config(
            Arc::clone(&shared.suppressor_strength),
            model,
            DeepFilterRuntimeConfig::default(),
        )
        .with_worker(),
    );
    if !proc.is_ffi_available() {
        proc.retire();
        avail_flag.store(false, Ordering::Release);
        return;
    }

    match model {
        DeepFilterModel::LowLatency => shared.publish_df_ll(proc),
        DeepFilterModel::Standard => shared.publish_df_std(proc),
    }
}

fn run_neural_worker(shared: Arc<NeuralSharedState>) {
    let Some(dll_dir) = resolve_dll_directory() else {
        return;
    };

    let models_dir = dll_dir.join("models");
    let vad_path = models_dir.join("silero_vad.onnx");
    let mut ort_initialized = false;
    let mut ort_init_failed = false;
    let mut df_paths_ready = false;
    let mut vad: Option<SileroVAD> = None;
    let mut active_vad_rate: u32 = 0;

    let mut scratch = vec![0.0_f32; 2048];
    while !shared.stop.load(Ordering::Acquire) {
        let need_ll = shared.df_ll_needed.load(Ordering::Acquire);
        let need_std = shared.df_std_needed.load(Ordering::Acquire);
        let need_vad = shared.vad_enabled.load(Ordering::Acquire);

        // Lazy initialization: stay completely dormant (0 ONNX sessions, ~0 MB
        // overhead, 0% CPU) until a neural feature is actually enabled.
        if !ort_initialized {
            if ort_init_failed || (!need_ll && !need_std && !need_vad) {
                thread::sleep(Duration::from_millis(40));
                continue;
            }
            if ort_init::init_from_dir(&dll_dir).is_err() {
                ort_init_failed = true;
                continue;
            }
            ort_initialized = true;
            shared.ort_ready.store(true, Ordering::Release);
            df_paths_ready = if let Some(models_str) = models_dir.to_str() {
                if configure_app_owned_paths(None, Some(models_str)).is_ok() {
                    audioforge_dsp::noise_suppressor::enable_deepfilter_programmatically();
                    true
                } else {
                    false
                }
            } else {
                false
            };
        }

        if df_paths_ready {
            if shared.df_ll_needed.swap(false, Ordering::AcqRel) {
                try_build_and_publish_df(&shared, DeepFilterModel::LowLatency);
            }
            if shared.df_std_needed.swap(false, Ordering::AcqRel) {
                try_build_and_publish_df(&shared, DeepFilterModel::Standard);
            }
        }

        if !need_vad {
            // Drain any stale audio silently so it does not lag if VAD is enabled later.
            let _ = shared.vad_ring.pop_into(&mut scratch);
            thread::sleep(Duration::from_millis(40));
            continue;
        }

        // Construct or rebuild Silero VAD strictly on demand and with the real
        // negotiated stream sample rate published by `LockForProcess`.
        let requested_sr = shared.sample_rate();
        if requested_sr != 0 && (vad.is_none() || requested_sr != active_vad_rate) {
            active_vad_rate = requested_sr;
            vad = if vad_path.is_file() {
                let initial_threshold =
                    f32::from_bits(shared.vad_threshold_bits.load(Ordering::Acquire));
                SileroVAD::new_from_path(requested_sr, initial_threshold, &vad_path).ok()
            } else {
                None
            };
            shared.vad_available.store(vad.is_some(), Ordering::Release);
        }

        let read = shared.vad_ring.pop_into(&mut scratch);
        if read == 0 {
            thread::sleep(Duration::from_millis(8));
            continue;
        }
        let Some(vad_engine) = vad.as_mut() else {
            continue;
        };
        let threshold = f32::from_bits(shared.vad_threshold_bits.load(Ordering::Acquire));
        let pre_gain = f32::from_bits(shared.vad_pre_gain_bits.load(Ordering::Acquire));
        vad_engine.set_threshold(threshold);
        vad_engine.set_pre_gain(pre_gain);

        match vad_engine.process_latest(&scratch[..read]) {
            Ok(Some(prob)) => {
                shared
                    .vad_probability_bits
                    .store(prob.clamp(0.0, 1.0).to_bits(), Ordering::Release);
                shared
                    .vad_last_update_ms
                    .store(current_tick_ms(), Ordering::Release);
            }
            Ok(None) => {}
            Err(_) => {
                shared.vad_available.store(false, Ordering::Release);
                vad = None;
            }
        }
    }
}

#[cfg(test)]
mod remediation_tests {
    use super::*;

    #[test]
    fn neural_shared_state_starts_unnegotiated_and_lazy_without_eager_df_requests() {
        let shared = NeuralSharedState::new();
        assert_eq!(shared.sample_rate(), 0);
        assert!(!shared.is_ort_ready());
        assert!(!shared.is_df_ll_requested());
        assert!(!shared.is_df_std_requested());
        assert!(shared.try_take_df_ll().is_none());
        assert!(shared.try_take_df_std().is_none());
        assert_eq!(shared.vad_reliability(1000), 0.0);

        shared.set_sample_rate(44_100);
        assert_eq!(shared.sample_rate(), 44_100);

        shared.set_sample_rate(96_000);
        assert_eq!(shared.sample_rate(), 96_000);

        shared.request_df_ll();
        assert!(shared.is_df_ll_requested());
        assert!(!shared.is_df_std_requested());
    }

    #[test]
    fn vad_audio_ring_skips_when_lease_already_held() {
        let ring = VadAudioRing::new(128);
        let samples = [0.5_f32; 16];
        let mut out = [0.0_f32; 16];

        ring.producer_busy.store(true, Ordering::Release);
        assert_eq!(ring.push_slice(&samples), 0);
        ring.producer_busy.store(false, Ordering::Release);

        assert_eq!(ring.push_slice(&samples), 16);

        ring.consumer_busy.store(true, Ordering::Release);
        assert_eq!(ring.pop_into(&mut out), 0);
        ring.consumer_busy.store(false, Ordering::Release);

        assert_eq!(ring.pop_into(&mut out), 16);
        assert_eq!(out, samples);
    }
}
