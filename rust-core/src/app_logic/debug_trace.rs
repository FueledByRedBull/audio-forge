//! Zero-audio structured event-delta debug trace ring buffer.
//!
//! Stores only numeric per-second telemetry and cumulative-counter deltas so
//! diagnostics can pinpoint clock drift, queue growth, restarts, and xruns
//! without ever retaining audio samples, device PII, or raw transcripts.

use pyo3::prelude::*;
use pyo3::types::PyModule;

use crate::app_logic::fmt_num_no_neg_zero;
use crate::catch_panic;

/// Default ring-buffer capacity (5 minutes at 1 Hz).
pub const DEFAULT_TRACE_CAPACITY: usize = 300;
/// Minimum allowed ring-buffer capacity.
pub const MIN_TRACE_CAPACITY: usize = 10;
/// Maximum allowed ring-buffer capacity (1 hour at 1 Hz).
pub const MAX_TRACE_CAPACITY: usize = 3600;

const MIN_PEAK_DB: f32 = -120.0;
const MAX_PEAK_DB: f32 = 24.0;
const SUMMARY_RECENT_WINDOW_SECS: usize = 60;

/// Monotonic cumulative audio-engine counters sampled on each trace tick.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct EventDeltaTotals {
    pub delay_resets: u64,
    pub discontinuities: u64,
    pub device_restarts: u64,
    pub queue_overflows: u64,
    pub xruns: u64,
}

/// One numeric telemetry snapshot and its counter deltas since the prior tick.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct EventDeltaSample {
    pub uptime_ms: u64,
    pub input_peak_db: f32,
    pub output_peak_db: f32,
    pub clock_drift_ppm: f32,
    pub input_queue_ms: f32,
    pub output_queue_ms: f32,
    pub delay_reset_delta: u64,
    pub discontinuity_delta: u64,
    pub device_restart_delta: u64,
    pub queue_overflow_delta: u64,
    pub xrun_delta: u64,
}

impl EventDeltaSample {
    fn total_events(&self) -> u64 {
        self.delay_reset_delta
            .saturating_add(self.discontinuity_delta)
            .saturating_add(self.device_restart_delta)
            .saturating_add(self.queue_overflow_delta)
            .saturating_add(self.xrun_delta)
    }
}

fn clamp_capacity(capacity: usize) -> usize {
    capacity.clamp(MIN_TRACE_CAPACITY, MAX_TRACE_CAPACITY)
}

fn normalize_zero(value: f32) -> f32 {
    if value == 0.0 {
        0.0
    } else {
        value
    }
}

fn sanitize_peak_db(value: f32) -> f32 {
    if value.is_finite() {
        normalize_zero(value.clamp(MIN_PEAK_DB, MAX_PEAK_DB))
    } else {
        MIN_PEAK_DB
    }
}

fn sanitize_finite(value: f32) -> f32 {
    if value.is_finite() {
        normalize_zero(value)
    } else {
        0.0
    }
}

fn sanitize_non_negative(value: f32) -> f32 {
    if value.is_finite() {
        normalize_zero(value.max(0.0))
    } else {
        0.0
    }
}

fn counter_delta(prev: u64, current: u64) -> u64 {
    if current >= prev {
        current.saturating_sub(prev)
    } else {
        // Counters decreased (for example after an engine restart reset them).
        current
    }
}

fn fmt_json_f32(value: f32) -> String {
    let safe = sanitize_finite(value);
    fmt_num_no_neg_zero(f64::from(safe), 2)
}

/// Fixed-capacity ring buffer of zero-audio event-delta telemetry samples.
#[pyclass(name = "EventDeltaTrace")]
#[derive(Debug, Clone)]
pub struct EventDeltaTrace {
    capacity: usize,
    buffer: Box<[EventDeltaSample]>,
    write_idx: usize,
    len: usize,
    prev_totals: Option<EventDeltaTotals>,
}

impl EventDeltaTrace {
    /// Create a trace ring buffer with capacity clamped to `10..=3600`.
    pub fn new_core(capacity: usize) -> Self {
        let cap = clamp_capacity(capacity);
        Self {
            capacity: cap,
            buffer: vec![EventDeltaSample::default(); cap].into_boxed_slice(),
            write_idx: 0,
            len: 0,
            prev_totals: None,
        }
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Record one telemetry tick and compute counter deltas from the previous tick.
    ///
    /// The first tick after construction or `reset_core()` establishes the
    /// cumulative-counter baseline (all deltas are `0`). If a counter decreases
    /// on a subsequent tick (for example after an engine restart), the new value
    /// is treated as the delta without underflow.
    #[allow(clippy::too_many_arguments)]
    pub fn record_core(
        &mut self,
        uptime_ms: u64,
        input_peak_db: f32,
        output_peak_db: f32,
        clock_drift_ppm: f32,
        input_queue_ms: f32,
        output_queue_ms: f32,
        totals: EventDeltaTotals,
    ) -> EventDeltaSample {
        let (
            delay_reset_delta,
            discontinuity_delta,
            device_restart_delta,
            queue_overflow_delta,
            xrun_delta,
        ) = match self.prev_totals {
            Some(prev) => (
                counter_delta(prev.delay_resets, totals.delay_resets),
                counter_delta(prev.discontinuities, totals.discontinuities),
                counter_delta(prev.device_restarts, totals.device_restarts),
                counter_delta(prev.queue_overflows, totals.queue_overflows),
                counter_delta(prev.xruns, totals.xruns),
            ),
            None => (0, 0, 0, 0, 0),
        };
        self.prev_totals = Some(totals);

        let sample = EventDeltaSample {
            uptime_ms,
            input_peak_db: sanitize_peak_db(input_peak_db),
            output_peak_db: sanitize_peak_db(output_peak_db),
            clock_drift_ppm: sanitize_finite(clock_drift_ppm),
            input_queue_ms: sanitize_non_negative(input_queue_ms),
            output_queue_ms: sanitize_non_negative(output_queue_ms),
            delay_reset_delta,
            discontinuity_delta,
            device_restart_delta,
            queue_overflow_delta,
            xrun_delta,
        };

        self.buffer[self.write_idx] = sample;
        self.write_idx = (self.write_idx + 1) % self.capacity;
        if self.len < self.capacity {
            self.len += 1;
        }
        sample
    }

    /// Clear all buffered samples and reset the baseline counters.
    pub fn reset_core(&mut self) {
        self.write_idx = 0;
        self.len = 0;
        self.prev_totals = None;
    }

    pub fn len_core(&self) -> usize {
        self.len
    }

    pub fn is_empty_core(&self) -> bool {
        self.len == 0
    }

    /// Iterate buffered samples in chronological order (oldest to newest).
    pub fn samples(&self) -> impl Iterator<Item = &EventDeltaSample> {
        let start = if self.len < self.capacity {
            0
        } else {
            self.write_idx
        };
        let cap = self.capacity;
        let buffer = &self.buffer;
        (0..self.len).map(move |offset| &buffer[(start + offset) % cap])
    }

    /// Sum all event deltas across the most recent `window_secs` samples.
    pub fn recent_events_count_core(&self, window_secs: usize) -> u64 {
        let count = window_secs.min(self.len);
        if count == 0 {
            return 0;
        }
        let skip = self.len - count;
        self.samples().skip(skip).fold(0_u64, |acc, sample| {
            acc.saturating_add(sample.total_events())
        })
    }

    /// Serialize buffered samples as a compact RFC 8259 JSON array.
    pub fn to_json_core(&self) -> String {
        let mut out = String::with_capacity(self.len.saturating_mul(220).saturating_add(2));
        out.push('[');
        for (idx, s) in self.samples().enumerate() {
            if idx > 0 {
                out.push(',');
            }
            out.push_str("{\"uptime_ms\":");
            out.push_str(&s.uptime_ms.to_string());
            out.push_str(",\"input_peak_db\":");
            out.push_str(&fmt_json_f32(s.input_peak_db));
            out.push_str(",\"output_peak_db\":");
            out.push_str(&fmt_json_f32(s.output_peak_db));
            out.push_str(",\"clock_drift_ppm\":");
            out.push_str(&fmt_json_f32(s.clock_drift_ppm));
            out.push_str(",\"input_queue_ms\":");
            out.push_str(&fmt_json_f32(s.input_queue_ms));
            out.push_str(",\"output_queue_ms\":");
            out.push_str(&fmt_json_f32(s.output_queue_ms));
            out.push_str(",\"delay_reset_delta\":");
            out.push_str(&s.delay_reset_delta.to_string());
            out.push_str(",\"discontinuity_delta\":");
            out.push_str(&s.discontinuity_delta.to_string());
            out.push_str(",\"device_restart_delta\":");
            out.push_str(&s.device_restart_delta.to_string());
            out.push_str(",\"queue_overflow_delta\":");
            out.push_str(&s.queue_overflow_delta.to_string());
            out.push_str(",\"xrun_delta\":");
            out.push_str(&s.xrun_delta.to_string());
            out.push('}');
        }
        out.push(']');
        out
    }

    /// Format a concise human-readable summary suitable for diagnostic bundles.
    pub fn format_summary_core(&self) -> String {
        if self.len == 0 {
            return format!(
                "EventDeltaTrace: empty (0/{} samples, zero-audio numeric telemetry)",
                self.capacity
            );
        }

        let mut first_uptime_ms = 0_u64;
        let mut last_uptime_ms = 0_u64;
        let mut max_in_peak_db = MIN_PEAK_DB;
        let mut max_out_peak_db = MIN_PEAK_DB;
        let mut max_abs_drift_ppm = 0.0_f32;
        let mut max_in_queue_ms = 0.0_f32;
        let mut max_out_queue_ms = 0.0_f32;
        let mut totals = EventDeltaTotals::default();

        for (idx, s) in self.samples().enumerate() {
            if idx == 0 {
                first_uptime_ms = s.uptime_ms;
            }
            last_uptime_ms = s.uptime_ms;
            max_in_peak_db = max_in_peak_db.max(s.input_peak_db);
            max_out_peak_db = max_out_peak_db.max(s.output_peak_db);
            max_abs_drift_ppm = max_abs_drift_ppm.max(s.clock_drift_ppm.abs());
            max_in_queue_ms = max_in_queue_ms.max(s.input_queue_ms);
            max_out_queue_ms = max_out_queue_ms.max(s.output_queue_ms);
            totals.delay_resets = totals.delay_resets.saturating_add(s.delay_reset_delta);
            totals.discontinuities = totals.discontinuities.saturating_add(s.discontinuity_delta);
            totals.device_restarts = totals
                .device_restarts
                .saturating_add(s.device_restart_delta);
            totals.queue_overflows = totals
                .queue_overflows
                .saturating_add(s.queue_overflow_delta);
            totals.xruns = totals.xruns.saturating_add(s.xrun_delta);
        }

        let recent_60 = self.recent_events_count_core(SUMMARY_RECENT_WINDOW_SECS);
        format!(
            "EventDeltaTrace: {}/{} samples (uptime {}..={} ms, zero-audio numeric telemetry)\n\
             Peaks max: input {} dB, output {} dB | Max |drift|: {} ppm | Queues max: in {} ms, out {} ms\n\
             Event deltas: delay_resets={}, discontinuities={}, device_restarts={}, queue_overflows={}, xruns={} | Recent {}s events: {}",
            self.len,
            self.capacity,
            first_uptime_ms,
            last_uptime_ms,
            fmt_num_no_neg_zero(f64::from(max_in_peak_db), 1),
            fmt_num_no_neg_zero(f64::from(max_out_peak_db), 1),
            fmt_num_no_neg_zero(f64::from(max_abs_drift_ppm), 2),
            fmt_num_no_neg_zero(f64::from(max_in_queue_ms), 1),
            fmt_num_no_neg_zero(f64::from(max_out_queue_ms), 1),
            totals.delay_resets,
            totals.discontinuities,
            totals.device_restarts,
            totals.queue_overflows,
            totals.xruns,
            SUMMARY_RECENT_WINDOW_SECS.min(self.len),
            recent_60,
        )
    }
}

#[pymethods]
impl EventDeltaTrace {
    #[new]
    #[pyo3(signature = (capacity = 300))]
    fn new(capacity: usize) -> PyResult<Self> {
        catch_panic(|| Ok(Self::new_core(capacity)))
    }

    #[pyo3(signature = (
        uptime_ms,
        input_peak_db = -120.0,
        output_peak_db = -120.0,
        clock_drift_ppm = 0.0,
        input_queue_ms = 0.0,
        output_queue_ms = 0.0,
        delay_resets = 0,
        discontinuities = 0,
        device_restarts = 0,
        queue_overflows = 0,
        xruns = 0,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn record(
        &mut self,
        uptime_ms: u64,
        input_peak_db: f32,
        output_peak_db: f32,
        clock_drift_ppm: f32,
        input_queue_ms: f32,
        output_queue_ms: f32,
        delay_resets: u64,
        discontinuities: u64,
        device_restarts: u64,
        queue_overflows: u64,
        xruns: u64,
    ) -> PyResult<()> {
        catch_panic(|| {
            let totals = EventDeltaTotals {
                delay_resets,
                discontinuities,
                device_restarts,
                queue_overflows,
                xruns,
            };
            self.record_core(
                uptime_ms,
                input_peak_db,
                output_peak_db,
                clock_drift_ppm,
                input_queue_ms,
                output_queue_ms,
                totals,
            );
            Ok(())
        })
    }

    fn reset(&mut self) -> PyResult<()> {
        catch_panic(|| {
            self.reset_core();
            Ok(())
        })
    }

    fn len(&self) -> PyResult<usize> {
        catch_panic(|| Ok(self.len_core()))
    }

    fn __len__(&self) -> PyResult<usize> {
        catch_panic(|| Ok(self.len_core()))
    }

    fn is_empty(&self) -> PyResult<bool> {
        catch_panic(|| Ok(self.is_empty_core()))
    }

    fn recent_events_count(&self, window_secs: usize) -> PyResult<u64> {
        catch_panic(|| Ok(self.recent_events_count_core(window_secs)))
    }

    fn to_json(&self) -> PyResult<String> {
        catch_panic(|| Ok(self.to_json_core()))
    }

    fn format_summary(&self) -> PyResult<String> {
        catch_panic(|| Ok(self.format_summary_core()))
    }
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<EventDeltaTrace>()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn totals(
        delay_resets: u64,
        discontinuities: u64,
        device_restarts: u64,
        queue_overflows: u64,
        xruns: u64,
    ) -> EventDeltaTotals {
        EventDeltaTotals {
            delay_resets,
            discontinuities,
            device_restarts,
            queue_overflows,
            xruns,
        }
    }

    #[test]
    fn capacity_is_clamped_to_supported_bounds() {
        assert_eq!(EventDeltaTrace::new_core(0).capacity(), MIN_TRACE_CAPACITY);
        assert_eq!(EventDeltaTrace::new_core(5).capacity(), MIN_TRACE_CAPACITY);
        assert_eq!(EventDeltaTrace::new_core(300).capacity(), 300);
        assert_eq!(
            EventDeltaTrace::new_core(99_999).capacity(),
            MAX_TRACE_CAPACITY
        );
    }

    #[test]
    fn monotonic_deltas_and_baseline_first_tick() {
        let mut trace = EventDeltaTrace::new_core(10);
        assert!(trace.is_empty_core());
        assert_eq!(trace.len_core(), 0);

        let s0 = trace.record_core(1000, -18.0, -6.0, 1.5, 4.0, 5.0, totals(10, 2, 1, 3, 4));
        assert_eq!(s0.delay_reset_delta, 0);
        assert_eq!(s0.discontinuity_delta, 0);
        assert_eq!(s0.device_restart_delta, 0);
        assert_eq!(s0.queue_overflow_delta, 0);
        assert_eq!(s0.xrun_delta, 0);

        let s1 = trace.record_core(2000, -12.0, -3.0, -2.0, 6.0, 7.0, totals(12, 3, 1, 5, 8));
        assert_eq!(s1.delay_reset_delta, 2);
        assert_eq!(s1.discontinuity_delta, 1);
        assert_eq!(s1.device_restart_delta, 0);
        assert_eq!(s1.queue_overflow_delta, 2);
        assert_eq!(s1.xrun_delta, 4);
        assert_eq!(trace.recent_events_count_core(1), 9);
        assert_eq!(trace.recent_events_count_core(5), 9);
    }

    #[test]
    fn counter_decrease_after_engine_restart_never_underflows() {
        let mut trace = EventDeltaTrace::new_core(10);
        trace.record_core(1000, -20.0, -10.0, 0.0, 1.0, 1.0, totals(5, 4, 3, 2, 10));
        let after_restart =
            trace.record_core(2000, -20.0, -10.0, 0.0, 1.0, 1.0, totals(1, 0, 2, 1, 3));
        assert_eq!(after_restart.delay_reset_delta, 1);
        assert_eq!(after_restart.discontinuity_delta, 0);
        assert_eq!(after_restart.device_restart_delta, 2);
        assert_eq!(after_restart.queue_overflow_delta, 1);
        assert_eq!(after_restart.xrun_delta, 3);
        assert_eq!(trace.recent_events_count_core(1), 7);
    }

    #[test]
    fn ring_buffer_wraps_without_growing_past_capacity() {
        let mut trace = EventDeltaTrace::new_core(10);
        for i in 0..25_u64 {
            trace.record_core(i * 1000, -30.0, -12.0, 0.0, 2.0, 3.0, totals(0, 0, 0, 0, i));
        }
        assert_eq!(trace.len_core(), 10);
        let uptimes: Vec<u64> = trace.samples().map(|s| s.uptime_ms).collect();
        assert_eq!(
            uptimes,
            vec![15_000, 16_000, 17_000, 18_000, 19_000, 20_000, 21_000, 22_000, 23_000, 24_000]
        );
        assert_eq!(trace.recent_events_count_core(3), 3);
        assert_eq!(trace.recent_events_count_core(10), 10);
        assert_eq!(trace.recent_events_count_core(100), 10);
        assert_eq!(trace.recent_events_count_core(0), 0);

        trace.reset_core();
        assert!(trace.is_empty_core());
        assert_eq!(trace.len_core(), 0);
        assert_eq!(trace.to_json_core(), "[]");
    }

    #[test]
    fn non_finite_and_out_of_range_values_are_sanitized() {
        let mut trace = EventDeltaTrace::new_core(10);
        let s = trace.record_core(
            500,
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            -5.0,
            f32::NAN,
            EventDeltaTotals::default(),
        );
        assert_eq!(s.input_peak_db, MIN_PEAK_DB);
        assert_eq!(s.output_peak_db, MIN_PEAK_DB);
        assert_eq!(s.clock_drift_ppm, 0.0);
        assert_eq!(s.input_queue_ms, 0.0);
        assert_eq!(s.output_queue_ms, 0.0);

        let clamped = trace.record_core(
            1500,
            -250.0,
            99.0,
            -0.0,
            -0.0,
            12.34,
            EventDeltaTotals::default(),
        );
        assert_eq!(clamped.input_peak_db, MIN_PEAK_DB);
        assert_eq!(clamped.output_peak_db, MAX_PEAK_DB);
        assert!(clamped.clock_drift_ppm.is_sign_positive());
        assert!(clamped.input_queue_ms.is_sign_positive());

        let json = trace.to_json_core();
        assert!(!json.contains("NaN"));
        assert!(!json.contains("inf"));
        assert!(!json.contains("Inf"));
        assert!(!json.contains("-0.00"));
    }

    #[test]
    fn json_and_summary_contain_expected_structure() {
        let mut trace = EventDeltaTrace::new_core(10);
        assert_eq!(trace.to_json_core(), "[]");
        assert!(trace.format_summary_core().contains("empty"));

        trace.record_core(1000, -18.5, -6.25, 1.25, 2.5, 3.75, totals(0, 0, 0, 0, 0));
        trace.record_core(2000, -10.0, -1.0, -0.5, 4.0, 5.0, totals(1, 0, 1, 0, 2));

        let json = trace.to_json_core();
        assert!(json.starts_with('[') && json.ends_with(']'));
        assert!(json.contains("\"uptime_ms\":1000"));
        assert!(json.contains("\"uptime_ms\":2000"));
        assert!(json.contains("\"input_peak_db\":-18.50"));
        assert!(json.contains("\"output_peak_db\":-6.25"));
        assert!(json.contains("\"clock_drift_ppm\":1.25"));
        assert!(json.contains("\"input_queue_ms\":2.50"));
        assert!(json.contains("\"output_queue_ms\":3.75"));
        assert!(json.contains("\"delay_reset_delta\":1"));
        assert!(json.contains("\"device_restart_delta\":1"));
        assert!(json.contains("\"xrun_delta\":2"));
        assert_eq!(json.matches("},{").count(), 1);

        let summary = trace.format_summary_core();
        assert!(summary.contains("2/10 samples"));
        assert!(summary.contains("delay_resets=1"));
        assert!(summary.contains("device_restarts=1"));
        assert!(summary.contains("xruns=2"));
        assert!(summary.contains("Recent 2s events: 4"));
    }
}
