//! Cross-platform, lock-free, RT-safe wakeup signal for audio worker threads.
//!
//! Producers call [`WakeSignal::notify`] from realtime callbacks or worker
//! threads with zero locks, zero allocations, and zero `.unpark(` calls.
//! Consumers follow the prepare-check-wait pattern:
//! 1. Call [`WakeSignal::prepare_wait`].
//! 2. Check the lock-free work queue / stop flag.
//! 3. If still empty, call [`WakeSignal::wait_timeout`].
//!
//! Total ordering between `prepare_wait` and `notify` guarantees that a
//! notification issued after `prepare_wait` is never lost.

use std::time::Duration;

#[cfg(windows)]
mod inner {
    use std::ffi::c_void;
    use std::ptr::NonNull;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::time::Duration;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn CreateEventW(
            lpEventAttributes: *const c_void,
            bManualReset: i32,
            bInitialState: i32,
            lpName: *const u16,
        ) -> *mut c_void;
        fn SetEvent(hEvent: *mut c_void) -> i32;
        fn WaitForSingleObject(hHandle: *mut c_void, dwMilliseconds: u32) -> u32;
        fn CloseHandle(hObject: *mut c_void) -> i32;
    }

    /// Cap finite waits below `INFINITE` (`u32::MAX`).
    const MAX_WAIT_MS: u128 = (u32::MAX - 1) as u128;

    pub(super) struct Inner {
        handle: Option<NonNull<c_void>>,
        pending: AtomicBool,
    }

    // SAFETY: Unnamed Win32 auto-reset event handles can be signaled, waited on,
    // and closed from any thread. `pending` is atomic.
    // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
    unsafe impl Send for Inner {}

    // SAFETY: `SetEvent` and `WaitForSingleObject` are thread-safe on an event
    // handle, and `handle` is immutable after construction until `Drop`.
    // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
    unsafe impl Sync for Inner {}

    impl Inner {
        pub(super) fn new() -> Self {
            // SAFETY: Null attributes and name create an unnamed auto-reset
            // event initialized to non-signaled.
            // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
            let handle = unsafe { CreateEventW(std::ptr::null(), 0, 0, std::ptr::null()) };
            Self {
                handle: NonNull::new(handle),
                pending: AtomicBool::new(false),
            }
        }

        #[inline]
        pub(super) fn notify(&self) {
            if !self.pending.swap(true, Ordering::SeqCst) {
                if let Some(handle) = self.handle {
                    // SAFETY: `handle` remains open until `Drop`.
                    // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
                    let _ = unsafe { SetEvent(handle.as_ptr()) };
                }
            }
        }

        #[inline]
        pub(super) fn prepare_wait(&self) {
            self.pending.store(false, Ordering::SeqCst);
        }

        #[inline]
        pub(super) fn wait_timeout(&self, timeout: Duration) {
            if timeout.is_zero() {
                return;
            }
            let Some(handle) = self.handle else {
                if !self.pending.load(Ordering::SeqCst) {
                    std::thread::sleep(timeout);
                }
                return;
            };
            let timeout_ms = if self.pending.load(Ordering::SeqCst) {
                0
            } else {
                timeout.as_millis().clamp(1, MAX_WAIT_MS) as u32
            };
            // SAFETY: `handle` is a valid synchronization event handle until `Drop`.
            // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
            let _ = unsafe { WaitForSingleObject(handle.as_ptr(), timeout_ms) };
        }
    }

    impl Drop for Inner {
        fn drop(&mut self) {
            if let Some(handle) = self.handle.take() {
                // SAFETY: Paired with successful event creation in `new`.
                // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
                unsafe { CloseHandle(handle.as_ptr()) };
            }
        }
    }
}

#[cfg(target_os = "linux")]
mod inner {
    use std::sync::atomic::{AtomicU32, Ordering};
    use std::time::Duration;

    const IDLE: u32 = 0;
    const SIGNALED: u32 = 1;
    const WAITING: u32 = 2;
    const FUTEX_WAIT_PRIVATE: libc::c_int = libc::FUTEX_WAIT | libc::FUTEX_PRIVATE_FLAG;
    const FUTEX_WAKE_PRIVATE: libc::c_int = libc::FUTEX_WAKE | libc::FUTEX_PRIVATE_FLAG;

    pub(super) struct Inner {
        state: AtomicU32,
    }

    impl Inner {
        pub(super) fn new() -> Self {
            Self {
                state: AtomicU32::new(IDLE),
            }
        }

        #[inline]
        pub(super) fn notify(&self) {
            if self.state.swap(SIGNALED, Ordering::SeqCst) == WAITING {
                // SAFETY: `FUTEX_WAKE_PRIVATE` only wakes threads waiting on
                // `&self.state` within this process.
                // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
                unsafe {
                    libc::syscall(
                        libc::SYS_futex,
                        &self.state as *const AtomicU32,
                        FUTEX_WAKE_PRIVATE,
                        1_i32,
                        std::ptr::null::<libc::timespec>(),
                        std::ptr::null::<u32>(),
                        0_i32,
                    );
                }
            }
        }

        #[inline]
        pub(super) fn prepare_wait(&self) {
            self.state.store(IDLE, Ordering::SeqCst);
        }

        #[inline]
        pub(super) fn wait_timeout(&self, timeout: Duration) {
            if timeout.is_zero() {
                return;
            }
            if self
                .state
                .compare_exchange(IDLE, WAITING, Ordering::SeqCst, Ordering::Acquire)
                .is_err()
            {
                return;
            }
            let ts = libc::timespec {
                tv_sec: timeout.as_secs().min(libc::time_t::MAX as u64) as libc::time_t,
                tv_nsec: timeout.subsec_nanos() as libc::c_long,
            };
            // SAFETY: `FUTEX_WAIT_PRIVATE` reads the valid atomic word
            // `&self.state` and the stack-local `timespec` `&ts`.
            // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
            unsafe {
                libc::syscall(
                    libc::SYS_futex,
                    &self.state as *const AtomicU32,
                    FUTEX_WAIT_PRIVATE,
                    WAITING,
                    &ts as *const libc::timespec,
                    std::ptr::null::<u32>(),
                    0_i32,
                );
            }
            let _ = self
                .state
                .compare_exchange(WAITING, IDLE, Ordering::AcqRel, Ordering::Relaxed);
        }
    }
}

#[cfg(not(any(windows, target_os = "linux")))]
mod inner {
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::time::Duration;

    pub(super) struct Inner {
        pending: AtomicBool,
    }

    impl Inner {
        pub(super) fn new() -> Self {
            Self {
                pending: AtomicBool::new(false),
            }
        }

        #[inline]
        pub(super) fn notify(&self) {
            self.pending.store(true, Ordering::SeqCst);
        }

        #[inline]
        pub(super) fn prepare_wait(&self) {
            self.pending.store(false, Ordering::SeqCst);
        }

        #[inline]
        pub(super) fn wait_timeout(&self, timeout: Duration) {
            if timeout.is_zero() || self.pending.load(Ordering::SeqCst) {
                return;
            }
            std::thread::sleep(timeout);
        }
    }
}

/// Lock-free, RT-safe cross-thread wakeup signal.
pub(crate) struct WakeSignal {
    inner: inner::Inner,
}

impl WakeSignal {
    pub(crate) fn new() -> Self {
        Self {
            inner: inner::Inner::new(),
        }
    }

    /// Wait-free / RT-safe notification. Safe in RT_REGION callbacks.
    /// Zero locks, zero allocations, zero `.unpark(`.
    #[inline]
    pub(crate) fn notify(&self) {
        self.inner.notify();
    }

    /// Call right BEFORE checking work queues so a concurrent `notify()` cannot be lost.
    #[inline]
    pub(crate) fn prepare_wait(&self) {
        self.inner.prepare_wait();
    }

    /// Sleep until `notify()` fires or `timeout` elapses.
    #[inline]
    pub(crate) fn wait_timeout(&self, timeout: Duration) {
        self.inner.wait_timeout(timeout);
    }
}

impl Default for WakeSignal {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::time::Instant;

    #[test]
    fn notify_wakes_waiter_promptly() {
        let signal = Arc::new(WakeSignal::new());
        let waiter_signal = Arc::clone(&signal);
        let ready = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let ready_for_waiter = Arc::clone(&ready);

        let handle = std::thread::spawn(move || {
            waiter_signal.prepare_wait();
            ready_for_waiter.store(true, std::sync::atomic::Ordering::Release);
            let start = Instant::now();
            waiter_signal.wait_timeout(Duration::from_millis(200));
            start.elapsed()
        });

        while !ready.load(std::sync::atomic::Ordering::Acquire) {
            std::thread::yield_now();
        }
        std::thread::sleep(Duration::from_millis(10));
        signal.notify();

        let elapsed = handle.join().unwrap();
        assert!(
            elapsed < Duration::from_millis(150),
            "notify did not wake waiter promptly: {elapsed:?}"
        );
    }

    #[test]
    fn notify_before_wait_is_not_missed() {
        let signal = WakeSignal::new();
        signal.prepare_wait();
        signal.notify();
        let start = Instant::now();
        signal.wait_timeout(Duration::from_millis(200));
        let elapsed = start.elapsed();
        assert!(
            elapsed < Duration::from_millis(50),
            "notification before wait was lost: {elapsed:?}"
        );
    }

    #[test]
    fn timeout_returns_when_unnotified() {
        let signal = WakeSignal::new();
        signal.prepare_wait();
        let start = Instant::now();
        signal.wait_timeout(Duration::from_millis(25));
        let elapsed = start.elapsed();
        assert!(
            elapsed >= Duration::from_millis(15),
            "unnotified wait returned too early: {elapsed:?}"
        );
        assert!(
            elapsed < Duration::from_millis(200),
            "unnotified wait took too long: {elapsed:?}"
        );
    }

    #[test]
    fn rt_clean_notify_zero_allocs() {
        crate::rt_scan::assert_functions_rt_clean(
            "audio/wake_signal.rs",
            include_str!("wake_signal.rs"),
            &[],
        );

        let signal = WakeSignal::new();
        crate::test_alloc::assert_no_allocations("WakeSignal::notify", || {
            for _ in 0..64 {
                signal.prepare_wait();
                signal.notify();
                signal.wait_timeout(Duration::ZERO);
            }
        });
    }
}
