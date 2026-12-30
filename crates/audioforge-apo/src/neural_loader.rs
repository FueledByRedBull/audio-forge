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

use audioforge_dsp::deepfilter_ffi::{
    configure_app_owned_paths, set_worker_thread_hooks, DeepFilterModel, DeepFilterProcessor,
    WorkerGuard, WorkerThreadHooks,
};
use audioforge_dsp::ort_init;
use audioforge_dsp::vad::SileroVAD;
use core::cell::UnsafeCell;
use core::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};
use std::path::PathBuf;
use std::sync::{Arc, OnceLock};
use std::thread::{self, JoinHandle};
use std::time::Duration;

/// Capacity of the preallocated lock-free SPSC ring feeding mono samples to
/// the background Silero VAD worker thread (~341 ms at 48 kHz).
pub const VAD_RING_CAPACITY: usize = 16_384;

/// Lock-free single-producer / single-consumer ring buffer for mono `f32` audio
/// sent from `APOProcess` to the background VAD worker thread.
pub struct VadAudioRing {
    data: Box<[UnsafeCell<f32>]>,
    mask: usize,
    write_idx: AtomicUsize,
    read_idx: AtomicUsize,
}

// SAFETY: Single producer (`push_slice`) and single consumer (`pop_into`)
// synchronize slot ownership exclusively through Acquire/Release atomics on
// `write_idx` and `read_idx`.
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
        }
    }

    /// Push as many samples as fit without blocking or allocating.
    #[inline]
    pub fn push_slice(&self, samples: &[f32]) -> usize {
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
    vad_probability_bits: AtomicU32,
    vad_available: AtomicBool,
    vad_enabled: AtomicBool,
    vad_threshold_bits: AtomicU32,
    vad_pre_gain_bits: AtomicU32,
    df_ll_available: AtomicBool,
    df_std_available: AtomicBool,
    ort_ready: AtomicBool,
    stop: AtomicBool,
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
            vad_probability_bits: AtomicU32::new(0.0_f32.to_bits()),
            vad_available: AtomicBool::new(false),
            vad_enabled: AtomicBool::new(false),
            vad_threshold_bits: AtomicU32::new(0.48_f32.to_bits()),
            vad_pre_gain_bits: AtomicU32::new(1.0_f32.to_bits()),
            df_ll_available: AtomicBool::new(false),
            df_std_available: AtomicBool::new(false),
            ort_ready: AtomicBool::new(false),
            stop: AtomicBool::new(false),
        }
    }

    #[inline]
    pub fn vad_probability(&self) -> f32 {
        f32::from_bits(self.vad_probability_bits.load(Ordering::Acquire))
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
    /// Called only from non-RT `Initialize` / `LockForProcess`, never from
    /// `APOProcess`.
    pub fn start(&mut self, sample_rate: u32) {
        if self.worker.is_some() {
            return;
        }
        install_apo_worker_hooks();
        let shared = Arc::clone(&self.shared);
        let handle = thread::Builder::new()
            .name("audioforge-apo-neural".to_owned())
            .spawn(move || {
                run_neural_worker(shared, sample_rate);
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

fn run_neural_worker(shared: Arc<NeuralSharedState>, sample_rate: u32) {
    let Some(dll_dir) = resolve_dll_directory() else {
        return;
    };

    if ort_init::init_from_dir(&dll_dir).is_err() {
        return;
    }
    shared.ort_ready.store(true, Ordering::Release);

    let models_dir = dll_dir.join("models");
    if let Some(models_str) = models_dir.to_str() {
        if configure_app_owned_paths(None, Some(models_str)).is_ok() {
            audioforge_dsp::noise_suppressor::enable_deepfilter_programmatically();
            shared.df_ll_available.store(
                DeepFilterProcessor::is_model_available(DeepFilterModel::LowLatency),
                Ordering::Release,
            );
            shared.df_std_available.store(
                DeepFilterProcessor::is_model_available(DeepFilterModel::Standard),
                Ordering::Release,
            );
        }
    }

    let vad_path = models_dir.join("silero_vad.onnx");
    let mut vad = if vad_path.is_file() {
        let initial_threshold = f32::from_bits(shared.vad_threshold_bits.load(Ordering::Acquire));
        SileroVAD::new_from_path(sample_rate, initial_threshold, &vad_path).ok()
    } else {
        None
    };

    shared.vad_available.store(vad.is_some(), Ordering::Release);

    let mut scratch = vec![0.0_f32; 2048];
    while !shared.stop.load(Ordering::Acquire) {
        let read = shared.vad_ring.pop_into(&mut scratch);
        if read == 0 {
            thread::sleep(Duration::from_millis(8));
            continue;
        }
        let Some(vad_engine) = vad.as_mut() else {
            continue;
        };
        if !shared.vad_enabled.load(Ordering::Acquire) {
            continue;
        }
        let threshold = f32::from_bits(shared.vad_threshold_bits.load(Ordering::Acquire));
        let pre_gain = f32::from_bits(shared.vad_pre_gain_bits.load(Ordering::Acquire));
        vad_engine.set_threshold(threshold);
        vad_engine.set_pre_gain(pre_gain);

        match vad_engine.process_latest(&scratch[..read]) {
            Ok(Some(prob)) => {
                shared
                    .vad_probability_bits
                    .store(prob.clamp(0.0, 1.0).to_bits(), Ordering::Release);
            }
            Ok(None) => {}
            Err(_) => {
                shared.vad_available.store(false, Ordering::Release);
                vad = None;
            }
        }
    }
}
