//! Lock-free cooperative cancellation token shared between Python UI threads
//! and detached Rust analysis loops.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use pyo3::prelude::*;

/// Thread-safe cooperative cancellation token that can be polled from Rust
/// worker loops without holding the Python GIL.
#[pyclass(frozen, from_py_object)]
#[derive(Clone, Debug)]
pub struct CancelToken {
    cancelled: Arc<AtomicBool>,
}

impl Default for CancelToken {
    fn default() -> Self {
        Self::new()
    }
}

#[pymethods]
impl CancelToken {
    #[new]
    pub fn new() -> Self {
        Self {
            cancelled: Arc::new(AtomicBool::new(false)),
        }
    }

    pub fn cancel(&self) {
        self.cancelled.store(true, Ordering::Release);
    }

    pub fn reset(&self) {
        self.cancelled.store(false, Ordering::Release);
    }

    pub fn is_cancelled(&self) -> bool {
        self.is_cancelled_fast()
    }
}

impl CancelToken {
    #[inline]
    pub(crate) fn is_cancelled_fast(&self) -> bool {
        self.cancelled.load(Ordering::Acquire)
    }

    pub(crate) fn handle(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.cancelled)
    }
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<CancelToken>()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::thread;

    #[test]
    fn default_is_not_cancelled() {
        let token = CancelToken::new();
        assert!(!token.is_cancelled());
        assert!(!token.is_cancelled_fast());
    }

    #[test]
    fn cancel_and_reset_round_trip() {
        let token = CancelToken::default();
        token.cancel();
        assert!(token.is_cancelled());
        assert!(token.is_cancelled_fast());
        token.reset();
        assert!(!token.is_cancelled());
        assert!(!token.is_cancelled_fast());
    }

    #[test]
    fn handle_observes_cross_thread_cancellation() {
        let token = CancelToken::new();
        let handle = token.handle();
        let worker = thread::spawn(move || handle.load(Ordering::Acquire));
        assert!(!worker.join().unwrap());

        token.cancel();
        let handle2 = token.handle();
        let worker2 = thread::spawn(move || handle2.load(Ordering::Acquire));
        assert!(worker2.join().unwrap());
    }
}
