//! Calling-thread MMCSS registration for the Windows DSP worker.

use std::{ffi::c_void, io, marker::PhantomData, ptr::NonNull, rc::Rc, sync::Mutex};

#[link(name = "Avrt")]
unsafe extern "system" {
    fn AvSetMmThreadCharacteristicsW(task_name: *const u16, task_index: *mut u32) -> *mut c_void;
    fn AvRevertMmThreadCharacteristics(handle: *mut c_void) -> i32;
}

#[link(name = "winmm")]
unsafe extern "system" {
    fn timeBeginPeriod(uPeriod: u32) -> u32;
    fn timeEndPeriod(uPeriod: u32) -> u32;
}

#[link(name = "kernel32")]
unsafe extern "system" {
    fn GetCurrentProcess() -> *mut c_void;
    fn SetProcessInformation(
        hProcess: *mut c_void,
        ProcessInformationClass: i32,
        ProcessInformation: *const c_void,
        ProcessInformationSize: u32,
    ) -> i32;
    fn CreateWaitableTimerExW(
        lpTimerAttributes: *const c_void,
        lpTimerName: *const u16,
        dwFlags: u32,
        dwDesiredAccess: u32,
    ) -> *mut c_void;
    fn SetWaitableTimer(
        hTimer: *mut c_void,
        lpDueTime: *const i64,
        lPeriod: i32,
        pfnCompletionRoutine: *const c_void,
        lpArgToCompletionRoutine: *mut c_void,
        fResume: i32,
    ) -> i32;
    fn WaitForSingleObject(hHandle: *mut c_void, dwMilliseconds: u32) -> u32;
    fn CloseHandle(hObject: *mut c_void) -> i32;
}

const TIMERR_NOERROR: u32 = 0;
const PROCESS_POWER_THROTTLING_CLASS: i32 = 4;
const PROCESS_POWER_THROTTLING_CURRENT_VERSION: u32 = 1;
const PROCESS_POWER_THROTTLING_IGNORE_TIMER_RESOLUTION: u32 = 0x4;
const CREATE_WAITABLE_TIMER_HIGH_RESOLUTION: u32 = 0x0000_0002;
const TIMER_ALL_ACCESS: u32 = 0x001F_0003;
const INFINITE_WAIT_MS: u32 = 0xFFFF_FFFF;

#[repr(C)]
struct ProcessPowerThrottlingState {
    version: u32,
    control_mask: u32,
    state_mask: u32,
}

// Serialize the reference count together with `SetProcessInformation` so
// concurrent 1->0 and 0->1 transitions can never apply process-wide timer
// throttling policies out of order.
static TIMER_THROTTLE_OPT_OUT_REFCOUNT: Mutex<usize> = Mutex::new(0);

/// Configure Windows 11's process-wide background timer-resolution throttling.
/// Passing `disable_throttling = true` opts out so minimized / tray-hidden
/// audio threads keep honoring 1 ms sleeps; `false` restores the OS default
/// once the last active `HighResTimer` drops.
fn configure_timer_resolution_throttling(disable_throttling: bool) {
    let state = ProcessPowerThrottlingState {
        version: PROCESS_POWER_THROTTLING_CURRENT_VERSION,
        control_mask: if disable_throttling {
            PROCESS_POWER_THROTTLING_IGNORE_TIMER_RESOLUTION
        } else {
            0
        },
        state_mask: 0,
    };
    // Windows 10 rejects the timer-resolution flag with ERROR_INVALID_PARAMETER
    // and never throttles timer resolution there, so a failure is not a fault.
    // SAFETY: `GetCurrentProcess()` returns a pseudo-handle valid for this process,
    // and `state` matches the Win32 `PROCESS_POWER_THROTTLING_STATE` layout.
    // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
    let _ = unsafe {
        SetProcessInformation(
            GetCurrentProcess(),
            PROCESS_POWER_THROTTLING_CLASS,
            (&state as *const ProcessPowerThrottlingState).cast(),
            std::mem::size_of::<ProcessPowerThrottlingState>() as u32,
        )
    };
}

/// Scoped 1 ms Windows multimedia timer resolution so background/tray-hidden
/// audio worker sleeps remain accurate even when Windows 11 throttles idle apps.
/// Reference-counts the process-wide `ProcessPowerThrottling` opt-out so the OS
/// default power policy is restored when all audio threads stop.
pub(crate) struct HighResTimer {
    /// The period `timeBeginPeriod` accepted; `None` when it refused.
    period_ms: Option<u32>,
}

impl HighResTimer {
    pub(crate) fn enter() -> Self {
        Self::enter_period(1)
    }

    fn enter_period(period_ms: u32) -> Self {
        {
            let mut count = TIMER_THROTTLE_OPT_OUT_REFCOUNT
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            if *count == 0 {
                configure_timer_resolution_throttling(true);
            }
            *count += 1;
        }
        // SAFETY: `timeBeginPeriod` takes a plain integer millisecond value and
        // pairs with `timeEndPeriod` in Drop when it returns TIMERR_NOERROR.
        // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
        let active = unsafe { timeBeginPeriod(period_ms) } == TIMERR_NOERROR;
        #[cfg(test)]
        if active {
            tests::record_timer_begin();
        }
        Self {
            period_ms: active.then_some(period_ms),
        }
    }

    /// Whether the requested timer period took effect.
    pub(crate) fn is_active(&self) -> bool {
        self.period_ms.is_some()
    }
}

impl Drop for HighResTimer {
    fn drop(&mut self) {
        if let Some(period_ms) = self.period_ms.take() {
            // SAFETY: Paired with the successful `timeBeginPeriod` in `enter_period`.
            // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
            let ended = unsafe { timeEndPeriod(period_ms) } == TIMERR_NOERROR;
            #[cfg(test)]
            tests::record_timer_end(ended);
            #[cfg(not(test))]
            let _ = ended;
        }
        let mut count = TIMER_THROTTLE_OPT_OUT_REFCOUNT
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        *count = count.saturating_sub(1);
        if *count == 0 {
            configure_timer_resolution_throttling(false);
        }
    }
}

const PRO_AUDIO_TASK: [u16; 10] = [80, 114, 111, 32, 65, 117, 100, 105, 111, 0];

pub(crate) struct ProAudioThread {
    handle: Option<NonNull<c_void>>,
    timer: HighResTimer,
    // MMCSS must be reverted by the registering thread, including during unwind.
    _same_thread: PhantomData<Rc<()>>,
}

impl ProAudioThread {
    pub(crate) fn enter() -> io::Result<Self> {
        Self::enter_task(&PRO_AUDIO_TASK)
    }

    fn enter_task(task: &[u16]) -> io::Result<Self> {
        if task.last() != Some(&0) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "unterminated MMCSS task",
            ));
        }
        let mut task_index = 0;
        // SAFETY: The task is NUL-terminated and both pointers remain valid for this call.
        // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
        let handle = unsafe { AvSetMmThreadCharacteristicsW(task.as_ptr(), &mut task_index) };
        let handle = NonNull::new(handle).ok_or_else(io::Error::last_os_error)?;
        let timer = HighResTimer::enter();
        Ok(Self {
            handle: Some(handle),
            timer,
            _same_thread: PhantomData,
        })
    }

    /// Whether the 1 ms timer period this registration requested took effect.
    pub(crate) fn timer_active(&self) -> bool {
        self.timer.is_active()
    }

    pub(crate) fn finish(mut self) -> io::Result<()> {
        self.revert()
    }

    fn revert(&mut self) -> io::Result<()> {
        let Some(handle) = self.handle.take() else {
            return Ok(());
        };
        // SAFETY: This uniquely owned handle cannot leave its registering thread.
        // Take it first so a reported failure cannot cause another attempt in Drop.
        // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
        let success = unsafe { AvRevertMmThreadCharacteristics(handle.as_ptr()) };
        let result = if success == 0 {
            Err(io::Error::last_os_error())
        } else {
            Ok(())
        };
        #[cfg(test)]
        tests::record_revert(success != 0);
        result
    }
}

impl Drop for ProAudioThread {
    fn drop(&mut self) {
        // Normal shutdown checks finish(); unwinding must remain best-effort and nonpanicking.
        let _ = self.revert();
    }
}

/// Reusable Windows high-resolution waitable timer (~0.5 ms granularity on
/// Windows 10 1803+) with automatic fallback to `std::thread::sleep` when the
/// OS rejects `CREATE_WAITABLE_TIMER_HIGH_RESOLUTION`. Create once per thread
/// at startup so loops never allocate or recreate kernel handles.
pub(crate) struct HighResWaitTimer {
    handle: Option<NonNull<c_void>>,
}

// SAFETY: Waitable timer kernel handles can be waited on and closed across threads.
// nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
unsafe impl Send for HighResWaitTimer {}

impl HighResWaitTimer {
    pub(crate) fn new() -> Self {
        // SAFETY: Null attributes and name request an unnamed private timer.
        // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
        let handle = unsafe {
            CreateWaitableTimerExW(
                std::ptr::null(),
                std::ptr::null(),
                CREATE_WAITABLE_TIMER_HIGH_RESOLUTION,
                TIMER_ALL_ACCESS,
            )
        };
        Self {
            handle: NonNull::new(handle),
        }
    }

    #[cfg(test)]
    pub(crate) fn is_high_res(&self) -> bool {
        self.handle.is_some()
    }

    /// Wait for `duration` using the pre-allocated timer handle, falling back
    /// to `std::thread::sleep` when no handle is available or arming fails.
    pub(crate) fn wait(&self, duration: std::time::Duration) {
        if duration.is_zero() {
            return;
        }
        let Some(handle) = self.handle else {
            std::thread::sleep(duration);
            return;
        };
        // Relative wait times are negative 100-nanosecond intervals.
        let hns = (duration.as_nanos() / 100).clamp(1, i64::MAX as u128) as i64;
        let due_time = -hns;
        // SAFETY: `handle` stays open until `Drop`, and `due_time` outlives the call.
        // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
        let armed = unsafe {
            SetWaitableTimer(
                handle.as_ptr(),
                &due_time,
                0,
                std::ptr::null(),
                std::ptr::null_mut(),
                0,
            )
        };
        if armed == 0 {
            std::thread::sleep(duration);
            return;
        }
        // SAFETY: `handle` is a valid synchronization waitable timer handle.
        // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
        let _ = unsafe { WaitForSingleObject(handle.as_ptr(), INFINITE_WAIT_MS) };
    }
}

impl Drop for HighResWaitTimer {
    fn drop(&mut self) {
        if let Some(handle) = self.handle.take() {
            // SAFETY: Paired with the successful handle creation in `new`.
            // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
            unsafe { CloseHandle(handle.as_ptr()) };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetCurrentThreadId() -> u32;
    }

    thread_local! {
        static REVERT: Cell<(usize, bool, u32)> = const { Cell::new((0, false, 0)) };
        static TIMER_PAIRS: Cell<(usize, usize, bool)> = const { Cell::new((0, 0, true)) };
    }

    pub(super) fn record_timer_begin() {
        TIMER_PAIRS.with(|pairs| {
            let (begins, ends, ok) = pairs.get();
            pairs.set((begins + 1, ends, ok));
        });
    }

    pub(super) fn record_timer_end(success: bool) {
        TIMER_PAIRS.with(|pairs| {
            let (begins, ends, ok) = pairs.get();
            pairs.set((begins, ends + 1, ok && success));
        });
    }

    pub(super) fn record_revert(success: bool) {
        REVERT.with(|result| {
            let count = result.get().0;
            // SAFETY: This getter takes no arguments and only reads the calling thread ID.
            // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
            result.set((count + 1, success, unsafe { GetCurrentThreadId() }));
        });
    }

    #[test]
    fn pro_audio_finish_reverts_once_on_the_registering_thread() {
        std::thread::spawn(|| {
            // SAFETY: This getter takes no arguments and only reads the calling thread ID.
            // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
            let thread_id = unsafe { GetCurrentThreadId() };
            ProAudioThread::enter().unwrap().finish().unwrap();
            assert_eq!(REVERT.get(), (1, true, thread_id));
        })
        .join()
        .unwrap();
    }

    #[test]
    fn invalid_task_returns_the_win32_error_without_reverting() {
        std::thread::spawn(|| {
            let task: Vec<u16> = "AudioForge-Missing-Task-74DA\0".encode_utf16().collect();
            let error = ProAudioThread::enter_task(&task).err().unwrap();
            assert!(error.raw_os_error().is_some_and(|code| code != 0));
            eprintln!("invalid task: {error}");
            assert_eq!(REVERT.get().0, 0);
        })
        .join()
        .unwrap();
    }

    #[test]
    fn pro_audio_drop_reverts_once_on_unwind() {
        std::thread::spawn(|| {
            // SAFETY: This getter takes no arguments and only reads the calling thread ID.
            // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
            let thread_id = unsafe { GetCurrentThreadId() };
            assert!(std::panic::catch_unwind(|| {
                let _guard = ProAudioThread::enter().unwrap();
                panic!("exercise guard cleanup");
            })
            .is_err());
            assert_eq!(REVERT.get(), (1, true, thread_id));
        })
        .join()
        .unwrap();
    }

    #[test]
    fn high_res_timer_pairs_begin_and_end_on_normal_drop_and_unwind() {
        std::thread::spawn(|| {
            {
                let _timer = HighResTimer::enter();
            }
            assert_eq!(TIMER_PAIRS.get(), (1, 1, true));
            assert!(std::panic::catch_unwind(|| {
                let _timer = HighResTimer::enter();
                panic!("exercise timer drop on unwind");
            })
            .is_err());
            assert_eq!(TIMER_PAIRS.get(), (2, 2, true));
        })
        .join()
        .unwrap();
    }

    #[test]
    fn high_res_timer_reports_a_refused_period_as_inactive() {
        std::thread::spawn(|| {
            let accepted = HighResTimer::enter();
            assert!(accepted.is_active());
            drop(accepted);
            // winmm refuses a 0 ms period with TIMERR_NOCANDO.
            let refused = HighResTimer::enter_period(0);
            assert!(!refused.is_active());
            drop(refused);
            assert_eq!(TIMER_PAIRS.get(), (1, 1, true));
        })
        .join()
        .unwrap();
    }

    #[test]
    fn high_res_wait_timer_waits_and_falls_back_cleanly() {
        let timer = HighResWaitTimer::new();
        assert!(timer.is_high_res());
        let start = std::time::Instant::now();
        timer.wait(std::time::Duration::from_micros(500));
        let elapsed = start.elapsed();
        assert!(
            elapsed < std::time::Duration::from_millis(50),
            "{elapsed:?}"
        );

        let fallback = HighResWaitTimer { handle: None };
        assert!(!fallback.is_high_res());
        fallback.wait(std::time::Duration::from_micros(250));
    }
}
