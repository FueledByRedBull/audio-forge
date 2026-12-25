//! Throttle / rate-limiter state machine for UI parameter updates.

use pyo3::prelude::*;
use pyo3::types::PyModule;

use crate::catch_panic;

/// Pure throttling state machine matching `mic_eq.ui.rate_limiter.RateLimiter`.
///
/// Unlike debouncing, throttling runs the first call immediately once at least
/// `interval_ms` has elapsed since the previous execution, and coalesces bursts
/// into a single pending call scheduled for the remaining interval.
#[pyclass(name = "RateLimiter", skip_from_py_object)]
#[derive(Debug, Clone)]
pub struct RateLimiter {
    interval_ms: f64,
    last_call_ms: f64,
    has_pending: bool,
}

impl RateLimiter {
    pub fn new_core(interval_ms: f64) -> Self {
        Self {
            interval_ms,
            last_call_ms: 0.0,
            has_pending: false,
        }
    }

    pub fn call_decision_core(&mut self, now_ms: f64) -> (bool, Option<i64>) {
        let elapsed = now_ms - self.last_call_ms;
        if elapsed >= self.interval_ms {
            self.has_pending = false;
            self.last_call_ms = now_ms;
            (true, None)
        } else {
            self.has_pending = true;
            let remaining = (self.interval_ms - elapsed).max(0.0);
            (false, Some(remaining as i64))
        }
    }

    pub fn execute_pending_core(&mut self, now_ms: f64) -> bool {
        if self.has_pending {
            self.has_pending = false;
            self.last_call_ms = now_ms;
            true
        } else {
            false
        }
    }

    pub fn cancel_core(&mut self) {
        self.has_pending = false;
    }

    pub fn call_now_core(&mut self, now_ms: f64) {
        self.has_pending = false;
        self.last_call_ms = now_ms;
    }
}

#[pymethods]
impl RateLimiter {
    #[new]
    #[pyo3(signature = (interval_ms=33.0))]
    fn new(interval_ms: f64) -> PyResult<Self> {
        catch_panic(|| Ok(Self::new_core(interval_ms)))
    }

    #[getter]
    fn interval_ms(&self) -> PyResult<f64> {
        catch_panic(|| Ok(self.interval_ms))
    }

    #[setter]
    fn set_interval_ms(&mut self, value: f64) -> PyResult<()> {
        catch_panic(|| {
            self.interval_ms = value;
            Ok(())
        })
    }

    #[getter]
    fn last_call_ms(&self) -> PyResult<f64> {
        catch_panic(|| Ok(self.last_call_ms))
    }

    #[setter]
    fn set_last_call_ms(&mut self, value: f64) -> PyResult<()> {
        catch_panic(|| {
            self.last_call_ms = value;
            Ok(())
        })
    }

    #[getter]
    fn has_pending(&self) -> PyResult<bool> {
        catch_panic(|| Ok(self.has_pending))
    }

    /// Decide whether to execute immediately or schedule a timer.
    ///
    /// Returns `(execute_now, delay_ms)`. When `execute_now` is true any prior
    /// pending call is discarded and `delay_ms` is `None`. When false, the
    /// caller should keep the newest callable and ensure a timer is running for
    /// `delay_ms` milliseconds.
    fn call_decision(&mut self, now_ms: f64) -> PyResult<(bool, Option<i64>)> {
        catch_panic(|| Ok(self.call_decision_core(now_ms)))
    }

    /// Non-Qt convenience check: returns `True` when a call at `now_ms` is allowed immediately.
    fn allow(&mut self, now_ms: f64) -> PyResult<bool> {
        catch_panic(|| Ok(self.call_decision_core(now_ms).0))
    }

    /// Mark a pending call as executed (or flushed) at `now_ms`.
    fn execute_pending(&mut self, now_ms: f64) -> PyResult<bool> {
        catch_panic(|| Ok(self.execute_pending_core(now_ms)))
    }

    /// Flush any pending call immediately; returns `True` if one should run.
    fn flush(&mut self, now_ms: f64) -> PyResult<bool> {
        catch_panic(|| Ok(self.execute_pending_core(now_ms)))
    }

    /// Discard any pending call without changing the last execution timestamp.
    fn cancel(&mut self) -> PyResult<()> {
        catch_panic(|| {
            self.cancel_core();
            Ok(())
        })
    }

    /// Cancel stale work and record an immediate synchronous call at `now_ms`.
    fn call_now(&mut self, now_ms: f64) -> PyResult<()> {
        catch_panic(|| {
            self.call_now_core(now_ms);
            Ok(())
        })
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<RateLimiter>()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn throttle_executes_first_queues_burst_and_supersedes_overdue() {
        let mut rl = RateLimiter::new_core(33.0);
        assert_eq!(rl.call_decision_core(100_000.0), (true, None));
        assert_eq!(rl.call_decision_core(100_005.0), (false, Some(28)));
        assert!(rl.has_pending);
        // After UI stall past interval, new call runs immediately and cancels pending.
        assert_eq!(rl.call_decision_core(100_065.0), (true, None));
        assert!(!rl.has_pending);
        assert!(!rl.execute_pending_core(100_065.0));
    }

    #[test]
    fn flush_and_call_now_clear_pending() {
        let mut rl = RateLimiter::new_core(500.0);
        assert_eq!(rl.call_decision_core(100_000.0), (true, None));
        assert_eq!(rl.call_decision_core(100_010.0), (false, Some(490)));
        rl.call_now_core(100_020.0);
        assert!(!rl.has_pending);
        assert!(!rl.execute_pending_core(100_020.0));
        assert_eq!(rl.call_decision_core(100_050.0), (false, Some(470)));
        assert!(rl.execute_pending_core(100_050.0));
        assert!(!rl.execute_pending_core(100_050.0));
    }
}
