//! Restart circuit breaker that pauses automatic restarts after repeated faults.
//!
//! Uses caller-provided monotonic timestamps (`now_secs: f64`) so state
//! transitions are completely deterministic and free of wall-clock flakiness.

use std::collections::VecDeque;

use pyo3::prelude::*;
use pyo3::types::PyModule;

use crate::catch_panic;

/// Default number of faults inside `DEFAULT_WINDOW_SECS` that trips the breaker.
pub const DEFAULT_MAX_FAULTS: usize = 3;
/// Default sliding window length in seconds.
pub const DEFAULT_WINDOW_SECS: f64 = 60.0;
/// Default cooldown duration in seconds before auto-restart may retry.
pub const DEFAULT_COOLDOWN_SECS: f64 = 30.0;

const MIN_MAX_FAULTS: usize = 1;
const MAX_MAX_FAULTS: usize = 100;
const MIN_WINDOW_SECS: f64 = 1.0;
const MAX_WINDOW_SECS: f64 = 3600.0;
const MAX_COOLDOWN_SECS: f64 = 3600.0;

fn clamp_window(window_secs: f64) -> f64 {
    if window_secs.is_finite() {
        window_secs.clamp(MIN_WINDOW_SECS, MAX_WINDOW_SECS)
    } else {
        DEFAULT_WINDOW_SECS
    }
}

fn clamp_cooldown(cooldown_secs: f64) -> f64 {
    if cooldown_secs.is_finite() {
        cooldown_secs.clamp(0.0, MAX_COOLDOWN_SECS)
    } else {
        DEFAULT_COOLDOWN_SECS
    }
}

/// Sliding-window circuit breaker protecting against audio restart thrashing.
#[pyclass(name = "RestartCircuitBreaker")]
#[derive(Debug, Clone)]
pub struct RestartCircuitBreaker {
    max_faults: usize,
    window_secs: f64,
    cooldown_secs: f64,
    fault_times: VecDeque<f64>,
    open_until_secs: Option<f64>,
    last_reason: Option<String>,
}

impl RestartCircuitBreaker {
    /// Construct a circuit breaker with validated, clamped configuration.
    pub fn new_core(max_faults: usize, window_secs: f64, cooldown_secs: f64) -> Self {
        Self {
            max_faults: max_faults.clamp(MIN_MAX_FAULTS, MAX_MAX_FAULTS),
            window_secs: clamp_window(window_secs),
            cooldown_secs: clamp_cooldown(cooldown_secs),
            fault_times: VecDeque::new(),
            open_until_secs: None,
            last_reason: None,
        }
    }

    pub fn max_faults(&self) -> usize {
        self.max_faults
    }

    pub fn window_secs(&self) -> f64 {
        self.window_secs
    }

    pub fn cooldown_secs(&self) -> f64 {
        self.cooldown_secs
    }

    fn prune_expired(&mut self, now_secs: f64) {
        while let Some(&oldest) = self.fault_times.front() {
            if now_secs - oldest >= self.window_secs {
                self.fault_times.pop_front();
            } else {
                break;
            }
        }
        // Guard against out-of-order entries if a caller ever jumps backwards.
        self.fault_times
            .retain(|&ts| ts <= now_secs && now_secs - ts < self.window_secs);
    }

    fn close_if_cooldown_elapsed(&mut self, now_secs: f64) {
        if let Some(open_until) = self.open_until_secs {
            if now_secs >= open_until {
                self.open_until_secs = None;
                self.fault_times.clear();
            }
        }
    }

    /// Record a fault at monotonic `now_secs` and return whether the breaker is open.
    ///
    /// Non-finite timestamps are ignored without corrupting internal state.
    pub fn record_fault_core(&mut self, now_secs: f64, reason: &str) -> bool {
        if !now_secs.is_finite() {
            return self.open_until_secs.is_some();
        }
        self.close_if_cooldown_elapsed(now_secs);
        self.prune_expired(now_secs);

        let trimmed = reason.trim();
        if !trimmed.is_empty() {
            self.last_reason = Some(trimmed.to_string());
        }

        self.fault_times.push_back(now_secs);
        if self.open_until_secs.is_none() && self.fault_times.len() >= self.max_faults {
            self.open_until_secs = Some(now_secs + self.cooldown_secs);
        }
        self.is_open_core(now_secs)
    }

    /// Return `true` when an automatic restart may proceed at `now_secs`.
    ///
    /// If the breaker was open and cooldown has elapsed, it auto-closes and
    /// clears prior fault timestamps so the next retry starts cleanly.
    pub fn can_attempt_restart_core(&mut self, now_secs: f64) -> bool {
        if !now_secs.is_finite() {
            return self.open_until_secs.is_none();
        }
        self.close_if_cooldown_elapsed(now_secs);
        self.prune_expired(now_secs);
        self.open_until_secs.is_none()
    }

    /// Return whether the breaker is currently tripped/open at `now_secs`.
    pub fn is_open_core(&self, now_secs: f64) -> bool {
        match self.open_until_secs {
            None => false,
            Some(_) if !now_secs.is_finite() => true,
            Some(open_until) => now_secs < open_until,
        }
    }

    /// Count recorded faults still inside the sliding window at `now_secs`.
    pub fn faults_in_window_core(&self, now_secs: f64) -> usize {
        if !now_secs.is_finite() {
            return self.fault_times.len();
        }
        self.fault_times
            .iter()
            .filter(|&&ts| ts <= now_secs && now_secs - ts < self.window_secs)
            .count()
    }

    /// Return remaining cooldown seconds at `now_secs`, or `0.0` when closed.
    pub fn cooldown_remaining_secs_core(&self, now_secs: f64) -> f64 {
        match self.open_until_secs {
            None => 0.0,
            Some(_) if !now_secs.is_finite() => self.cooldown_secs,
            Some(open_until) => (open_until - now_secs).max(0.0),
        }
    }

    /// Return the most recent non-empty fault reason, if any.
    pub fn last_reason_core(&self) -> Option<String> {
        self.last_reason.clone()
    }

    /// Return a plain-English explanation while open, or `None` when closed.
    pub fn status_message_core(&self, now_secs: f64) -> Option<String> {
        if !self.is_open_core(now_secs) {
            return None;
        }
        let remaining = self.cooldown_remaining_secs_core(now_secs).ceil() as u64;
        let fault_word = if self.max_faults == 1 {
            "fault"
        } else {
            "faults"
        };
        let reason_part = self
            .last_reason
            .as_deref()
            .map(|r| format!(" (last reason: {r})"))
            .unwrap_or_default();
        Some(format!(
            "Automatic audio restart paused after {} {fault_word} in {:.0}s{reason_part}. \
Retry allowed in {remaining}s or reset manually.",
            self.max_faults, self.window_secs
        ))
    }

    /// Manually close the breaker and clear recorded faults and last reason.
    pub fn reset_core(&mut self) {
        self.fault_times.clear();
        self.open_until_secs = None;
        self.last_reason = None;
    }
}

#[pymethods]
impl RestartCircuitBreaker {
    #[new]
    #[pyo3(signature = (
        max_faults = 3,
        window_secs = 60.0,
        cooldown_secs = 30.0,
    ))]
    fn new(max_faults: usize, window_secs: f64, cooldown_secs: f64) -> PyResult<Self> {
        catch_panic(|| Ok(Self::new_core(max_faults, window_secs, cooldown_secs)))
    }

    fn record_fault(&mut self, now_secs: f64, reason: &str) -> PyResult<bool> {
        catch_panic(|| Ok(self.record_fault_core(now_secs, reason)))
    }

    fn can_attempt_restart(&mut self, now_secs: f64) -> PyResult<bool> {
        catch_panic(|| Ok(self.can_attempt_restart_core(now_secs)))
    }

    fn is_open(&self, now_secs: f64) -> PyResult<bool> {
        catch_panic(|| Ok(self.is_open_core(now_secs)))
    }

    fn faults_in_window(&self, now_secs: f64) -> PyResult<usize> {
        catch_panic(|| Ok(self.faults_in_window_core(now_secs)))
    }

    fn cooldown_remaining_secs(&self, now_secs: f64) -> PyResult<f64> {
        catch_panic(|| Ok(self.cooldown_remaining_secs_core(now_secs)))
    }

    fn last_reason(&self) -> PyResult<Option<String>> {
        catch_panic(|| Ok(self.last_reason_core()))
    }

    fn status_message(&self, now_secs: f64) -> PyResult<Option<String>> {
        catch_panic(|| Ok(self.status_message_core(now_secs)))
    }

    fn reset(&mut self) -> PyResult<()> {
        catch_panic(|| {
            self.reset_core();
            Ok(())
        })
    }
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<RestartCircuitBreaker>()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_and_clamping_are_applied() {
        let cb = RestartCircuitBreaker::new_core(
            DEFAULT_MAX_FAULTS,
            DEFAULT_WINDOW_SECS,
            DEFAULT_COOLDOWN_SECS,
        );
        assert_eq!(cb.max_faults(), 3);
        assert_eq!(cb.window_secs(), 60.0);
        assert_eq!(cb.cooldown_secs(), 30.0);

        let clamped = RestartCircuitBreaker::new_core(0, f64::NAN, -10.0);
        assert_eq!(clamped.max_faults(), 1);
        assert_eq!(clamped.window_secs(), DEFAULT_WINDOW_SECS);
        assert_eq!(clamped.cooldown_secs(), 0.0);

        let high = RestartCircuitBreaker::new_core(999, 99_999.0, f64::INFINITY);
        assert_eq!(high.max_faults(), MAX_MAX_FAULTS);
        assert_eq!(high.window_secs(), MAX_WINDOW_SECS);
        assert_eq!(high.cooldown_secs(), DEFAULT_COOLDOWN_SECS);
    }

    #[test]
    fn first_two_faults_stay_closed_third_trips_breaker() {
        let mut cb = RestartCircuitBreaker::new_core(3, 60.0, 30.0);
        assert!(!cb.is_open_core(0.0));
        assert!(cb.status_message_core(0.0).is_none());

        assert!(!cb.record_fault_core(10.0, "stream error"));
        assert_eq!(cb.faults_in_window_core(10.0), 1);
        assert!(cb.can_attempt_restart_core(10.0));

        assert!(!cb.record_fault_core(25.0, "device lost"));
        assert_eq!(cb.faults_in_window_core(25.0), 2);
        assert!(cb.can_attempt_restart_core(25.0));

        assert!(cb.record_fault_core(40.0, "underrun stall"));
        assert!(cb.is_open_core(40.0));
        assert!(!cb.can_attempt_restart_core(50.0));
        assert_eq!(cb.cooldown_remaining_secs_core(50.0), 20.0);
        assert_eq!(cb.last_reason_core().as_deref(), Some("underrun stall"));

        let msg = cb.status_message_core(50.0).expect("open message expected");
        assert!(msg.contains("3 faults in 60s"));
        assert!(msg.contains("underrun stall"));
        assert!(msg.contains("20s"));
    }

    #[test]
    fn old_faults_outside_window_expire_without_tripping() {
        let mut cb = RestartCircuitBreaker::new_core(3, 60.0, 30.0);
        assert!(!cb.record_fault_core(0.0, "fault 1"));
        assert!(!cb.record_fault_core(20.0, "fault 2"));

        // At t = 60.0 the t = 0.0 fault has expired (60.0 - 0.0 >= 60.0).
        assert_eq!(cb.faults_in_window_core(60.0), 1);
        assert!(!cb.record_fault_core(60.0, "fault 3"));
        assert_eq!(cb.faults_in_window_core(60.0), 2);
        assert!(!cb.is_open_core(60.0));
    }

    #[test]
    fn cooldown_expiry_auto_closes_and_clears_old_faults() {
        let mut cb = RestartCircuitBreaker::new_core(3, 60.0, 30.0);
        assert!(!cb.record_fault_core(10.0, "a"));
        assert!(!cb.record_fault_core(11.0, "b"));
        assert!(cb.record_fault_core(12.0, "c"));

        assert!(!cb.can_attempt_restart_core(41.9));
        assert_eq!(cb.cooldown_remaining_secs_core(41.9), 42.0 - 41.9);

        assert!(cb.can_attempt_restart_core(42.0));
        assert!(!cb.is_open_core(42.0));
        assert_eq!(cb.cooldown_remaining_secs_core(42.0), 0.0);
        assert_eq!(cb.faults_in_window_core(42.0), 0);
        assert!(cb.status_message_core(42.0).is_none());

        // After auto-closing, a single fault does not immediately re-trip.
        assert!(!cb.record_fault_core(43.0, "fresh fault"));
        assert_eq!(cb.faults_in_window_core(43.0), 1);
    }

    #[test]
    fn manual_reset_clears_open_state_and_reason() {
        let mut cb = RestartCircuitBreaker::new_core(2, 60.0, 30.0);
        assert!(!cb.record_fault_core(1.0, "boom 1"));
        assert!(cb.record_fault_core(2.0, "boom 2"));
        assert!(cb.is_open_core(2.0));

        cb.reset_core();
        assert!(!cb.is_open_core(2.0));
        assert!(cb.can_attempt_restart_core(2.0));
        assert_eq!(cb.faults_in_window_core(2.0), 0);
        assert_eq!(cb.cooldown_remaining_secs_core(2.0), 0.0);
        assert!(cb.last_reason_core().is_none());
        assert!(cb.status_message_core(2.0).is_none());
    }

    #[test]
    fn non_finite_timestamps_do_not_corrupt_state() {
        let mut cb = RestartCircuitBreaker::new_core(2, 60.0, 30.0);
        assert!(!cb.record_fault_core(f64::NAN, "bad nan"));
        assert!(!cb.record_fault_core(f64::INFINITY, "bad inf"));
        assert_eq!(cb.faults_in_window_core(10.0), 0);
        assert!(cb.last_reason_core().is_none());
        assert!(cb.can_attempt_restart_core(f64::NAN));

        assert!(!cb.record_fault_core(10.0, "real 1"));
        assert!(cb.record_fault_core(12.0, "real 2"));
        assert!(cb.is_open_core(f64::NAN));
        assert!(!cb.can_attempt_restart_core(f64::NEG_INFINITY));
        assert_eq!(cb.cooldown_remaining_secs_core(f64::NAN), 30.0);
        assert!(cb.status_message_core(f64::NAN).is_some());
    }
}
