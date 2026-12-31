//! Optional host-provided thread promotion and busy-limit hooks for the
//! DeepFilterNet worker thread.
//!
//! Keeps `audioforge-dsp` free of `rust-core`'s RTKit / scheduling internals
//! while allowing `audioforge-apo` (inside `audiodg.exe`) to opt out of MMCSS
//! registration or supply its own promotion policy.

use std::sync::OnceLock;
use std::time::Duration;

/// Guard returned by a worker-thread promotion hook; dropped on the registering
/// worker thread when the worker loop returns or unwinds.
pub struct WorkerGuard(Option<Box<dyn FnOnce()>>);

impl WorkerGuard {
    pub fn new(on_drop: impl FnOnce() + 'static) -> Self {
        Self(Some(Box::new(on_drop)))
    }
}

impl Drop for WorkerGuard {
    fn drop(&mut self) {
        if let Some(on_drop) = self.0.take() {
            on_drop();
        }
    }
}

/// Callback type for promoting the calling worker thread to realtime scheduling.
pub type PromoteWorkerFn = fn(
    sample_rate: u32,
    timeout: Duration,
    answered: Box<dyn FnOnce(bool) + Send + 'static>,
) -> Option<WorkerGuard>;

/// Callback hooks installed by the host embedding `audioforge-dsp`.
pub struct WorkerThreadHooks {
    /// Promote the calling worker thread to realtime/pro-audio scheduling.
    /// `answered` should be invoked with `true` if realtime priority was
    /// granted, or `false` if refused/unsupported.
    pub promote: PromoteWorkerFn,
    /// Maximum continuous busy duration before the worker yields briefly
    /// (used on Linux RTKit to avoid `SIGXCPU`). Return `None` to disable.
    pub busy_limit: fn() -> Option<Duration>,
}

static WORKER_HOOKS: OnceLock<WorkerThreadHooks> = OnceLock::new();

/// Install host worker-thread hooks once before spawning DeepFilter workers.
/// Returns `true` if installed, or `false` if hooks were already set.
pub fn set_worker_thread_hooks(hooks: WorkerThreadHooks) -> bool {
    WORKER_HOOKS.set(hooks).is_ok()
}

/// Return the host-reported continuous busy limit, if hooks are installed.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
#[inline]
pub(super) fn busy_limit() -> Option<Duration> {
    WORKER_HOOKS.get().and_then(|hooks| (hooks.busy_limit)())
}

/// Invoke the Linux promotion hook if installed; otherwise report `false`
/// immediately so callers never wait on an absent RTKit hook.
#[cfg(target_os = "linux")]
pub(super) fn promote_linux(
    sample_rate: u32,
    timeout: Duration,
    answered: impl FnOnce(bool) + Send + 'static,
) -> Option<WorkerGuard> {
    if let Some(hooks) = WORKER_HOOKS.get() {
        (hooks.promote)(sample_rate, timeout, Box::new(answered))
    } else {
        answered(false);
        None
    }
}

/// Enter Windows MMCSS "Pro Audio" scheduling for the calling worker thread
/// unless custom host hooks override promotion.
///
/// Intentionally omits process-wide `SetProcessInformation` throttling changes
/// so embedding hosts such as `audiodg.exe` are unaffected if they do not
/// install custom hooks.
#[cfg(windows)]
pub(super) fn enter_windows_scheduling() -> Option<WorkerGuard> {
    if let Some(hooks) = WORKER_HOOKS.get() {
        return (hooks.promote)(48_000, Duration::from_millis(100), Box::new(|_| {}));
    }
    windows_mmcss::enter_pro_audio().map(|handle| {
        WorkerGuard::new(move || {
            windows_mmcss::revert(handle);
        })
    })
}

#[cfg(windows)]
mod windows_mmcss {
    use std::ffi::c_void;
    use std::ptr::NonNull;

    #[link(name = "Avrt")]
    unsafe extern "system" {
        fn AvSetMmThreadCharacteristicsW(
            task_name: *const u16,
            task_index: *mut u32,
        ) -> *mut c_void;
        fn AvRevertMmThreadCharacteristics(handle: *mut c_void) -> i32;
    }

    const PRO_AUDIO_TASK: [u16; 10] = [80, 114, 111, 32, 65, 117, 100, 105, 111, 0];

    pub(super) struct MmcssHandle(NonNull<c_void>);

    pub(super) fn enter_pro_audio() -> Option<MmcssHandle> {
        let mut task_index = 0;
        // SAFETY: `PRO_AUDIO_TASK` is NUL-terminated and both pointers are valid for this call.
        // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
        let handle =
            unsafe { AvSetMmThreadCharacteristicsW(PRO_AUDIO_TASK.as_ptr(), &mut task_index) };
        NonNull::new(handle).map(MmcssHandle)
    }

    pub(super) fn revert(handle: MmcssHandle) {
        // SAFETY: Paired with `AvSetMmThreadCharacteristicsW` on the same registering thread.
        // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
        let _ = unsafe { AvRevertMmThreadCharacteristics(handle.0.as_ptr()) };
    }
}
