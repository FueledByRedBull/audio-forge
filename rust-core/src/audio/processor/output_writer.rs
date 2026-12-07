use super::shared::Shared;
use super::{
    resampling::{duration_samples, retime_audio_block, DriftRetimer},
    routing::{
        record_level_extremes, sanitize_and_clamp_output_inplace_with_metrics,
        sanitize_non_finite_inplace, update_decaying_peak_db,
    },
};
use super::{
    OUTPUT_DRIFT_MAX_EXPANSION_RATIO, OUTPUT_DRIFT_MAX_RATIO_ADJUST,
    OUTPUT_LOW_PERIOD_CALLBACK_MAX_MS, OUTPUT_LOW_PERIOD_HARD_BACKLOG_MS,
    OUTPUT_LOW_PERIOD_TARGET_HIGH_MS, OUTPUT_LOW_PERIOD_TARGET_LOW_MS,
    OUTPUT_SHORT_CALLBACK_MAX_MS, OUTPUT_SHORT_HARD_BACKLOG_MS, OUTPUT_SHORT_TARGET_HIGH_MS,
    OUTPUT_SHORT_TARGET_LOW_MS,
};
use crate::audio::buffer::AudioProducer;
use crate::audio::clock::now_micros;
use crate::audio::rt::{store_rt_error, FixedAudioBuffer, RtErrorCode};
use crate::dsp::noise_suppressor::ControlledNoiseSuppressionEngine as NoiseSuppressionEngine;
use crate::dsp::{TruePeakDetector, TruePeakLimiter, TruePeakLimiterBlockStats};
use std::cell::Cell;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};

pub(super) struct OutputWriteCounters<'a> {
    pub(super) jitter_dropped_samples: &'a AtomicU64,
    pub(super) output_retime_adjustment_count: &'a AtomicU64,
    pub(super) output_recovery_event_count: &'a AtomicU64,
    pub(super) output_short_write_dropped_samples: &'a AtomicU64,
    pub(super) rt_buffer_overflow_count: &'a AtomicU64,
    pub(super) rt_error_code: &'a AtomicU32,
    pub(super) output_buffer_len: &'a AtomicU32,
    pub(super) last_output_write_time: &'a AtomicU64,
    pub(super) last_signal_write_time: &'a AtomicU64,
    pub(super) output_clip_event_count: &'a AtomicU64,
    pub(super) output_clip_peak_db: &'a AtomicU32,
    pub(super) output_final_peak_hold: &'a AtomicU32,
    pub(super) output_full_scale_count: &'a AtomicU64,
    pub(super) output_true_peak_event_count: &'a AtomicU64,
    pub(super) output_true_peak_db: &'a AtomicU32,
    pub(super) output_true_peak_input_db: &'a AtomicU32,
    pub(super) output_true_peak_gain_reduction_db: &'a AtomicU32,
    pub(super) output_true_peak_gain_reduction_history_db: &'a AtomicU32,
    pub(super) output_true_peak_headroom_db: &'a AtomicU32,
}

impl<'a> OutputWriteCounters<'a> {
    /// The counters the live output stage publishes through.
    pub(super) fn new(shared: &'a Shared) -> Self {
        Self {
            jitter_dropped_samples: &shared.output.jitter_dropped_samples,
            output_retime_adjustment_count: &shared.output.retime_adjustment_count,
            output_recovery_event_count: &shared.output.recovery_event_count,
            output_short_write_dropped_samples: &shared.output.short_write_dropped_samples,
            rt_buffer_overflow_count: &shared.dsp.rt_buffer_overflow_count,
            rt_error_code: &shared.dsp.rt_error_code,
            output_buffer_len: &shared.output.buffer_len,
            last_output_write_time: &shared.output.last_write_time_us,
            last_signal_write_time: &shared.output.last_signal_write_time_us,
            output_clip_event_count: &shared.output.clip_event_count,
            output_clip_peak_db: &shared.output.clip_peak_db,
            output_final_peak_hold: &shared.output.final_peak_hold,
            output_full_scale_count: &shared.output.full_scale_count,
            output_true_peak_event_count: &shared.output.true_peak_event_count,
            output_true_peak_db: &shared.output.true_peak_db,
            output_true_peak_input_db: &shared.output.true_peak_input_db,
            output_true_peak_gain_reduction_db: &shared.output.true_peak_gain_reduction_db,
            output_true_peak_gain_reduction_history_db: &shared
                .output
                .true_peak_gain_reduction_history_db,
            output_true_peak_headroom_db: &shared.output.true_peak_headroom_db,
        }
    }
}

#[derive(Clone, Copy)]
pub(super) struct OutputWriteLimits {
    pub(super) output_target_center_samples: usize,
    pub(super) output_hard_backlog_samples: usize,
    /// Linux only: the hard backlog also leaves room above the target for one
    /// whole output callback (a PipeWire cycle) plus this many samples.
    pub(super) output_cycle_reserve_samples: Option<usize>,
    pub(super) discontinuity_fade_samples: usize,
    pub(super) max_catchup_ratio: f32,
    pub(super) max_emergency_catchup_ratio: f32,
}

/// Queue targets for callbacks up to a given size.
#[derive(Clone, Copy)]
pub(super) struct QueueTier {
    pub(super) max_callback_frames: usize,
    pub(super) target_center_samples: usize,
    pub(super) hard_backlog_samples: usize,
}

impl QueueTier {
    fn at(sample_rate: u32, max_callback_ms: u32, low_ms: u32, high_ms: u32, hard_ms: u32) -> Self {
        Self {
            max_callback_frames: duration_samples(sample_rate, max_callback_ms),
            target_center_samples: (duration_samples(sample_rate, low_ms)
                + duration_samples(sample_rate, high_ms))
            .div_ceil(2),
            hard_backlog_samples: duration_samples(sample_rate, hard_ms),
        }
    }
}

/// Lower queue targets for a stream whose callbacks are short.
#[derive(Clone, Copy)]
pub(super) struct ShortCallbackQueue {
    pub(super) standard: QueueTier,
    pub(super) low_period: QueueTier,
}

/// The short queue is enabled on Windows whenever callback periods are short;
/// with the 256-sample (5.3 ms) resampler chunk size, resampled endpoints can
/// use the standard short-callback tier (15 ms center) but stay out of the
/// ultra-tight low-period tier (8 ms center).
pub(super) fn short_queue_for(
    is_windows: bool,
    input_resampled: bool,
    output_resampled: bool,
    output_sample_rate: u32,
) -> Option<ShortCallbackQueue> {
    let resampled = input_resampled || output_resampled;
    is_windows.then(|| {
        let mut low_period = QueueTier::at(
            output_sample_rate,
            OUTPUT_LOW_PERIOD_CALLBACK_MAX_MS,
            OUTPUT_LOW_PERIOD_TARGET_LOW_MS,
            OUTPUT_LOW_PERIOD_TARGET_HIGH_MS,
            OUTPUT_LOW_PERIOD_HARD_BACKLOG_MS,
        );
        if resampled {
            low_period.max_callback_frames = 0;
        }
        ShortCallbackQueue {
            standard: QueueTier::at(
                output_sample_rate,
                OUTPUT_SHORT_CALLBACK_MAX_MS,
                OUTPUT_SHORT_TARGET_LOW_MS,
                OUTPUT_SHORT_TARGET_HIGH_MS,
                OUTPUT_SHORT_HARD_BACKLOG_MS,
            ),
            low_period,
        }
    })
}

/// The targets for the callbacks seen so far: the qualified ones until the
/// callbacks are short, for good once they sustain a long request, and whenever
/// the DSP thread's scheduling is degraded. With a cycle reserve the hard
/// backlog never sits closer than one sustained callback above the target: a
/// write can land before that cycle's read, so the fill it sees may hold a whole
/// cycle more than the target, and the graph can lengthen the cycle while the
/// stream runs.
pub(super) fn active_queue_limits(
    qualified: OutputWriteLimits,
    short: Option<ShortCallbackQueue>,
    sustained_callback_frames: usize,
    scheduling_degraded: bool,
) -> OutputWriteLimits {
    let fits =
        |tier: &QueueTier| (1..=tier.max_callback_frames).contains(&sustained_callback_frames);
    let tier = short
        .filter(|_| !scheduling_degraded)
        .and_then(|short| [short.low_period, short.standard].into_iter().find(fits));
    let limits = match tier {
        Some(tier) => OutputWriteLimits {
            output_target_center_samples: tier.target_center_samples,
            output_hard_backlog_samples: tier.hard_backlog_samples,
            ..qualified
        },
        None => qualified,
    };
    match limits.output_cycle_reserve_samples {
        Some(reserve) => OutputWriteLimits {
            output_hard_backlog_samples: limits
                .output_hard_backlog_samples
                .max(limits.output_target_center_samples + sustained_callback_frames + reserve),
            ..limits
        },
        None => limits,
    }
}

pub(super) struct OutputWriteContext<
    'a,
    const OUTPUT_QUEUE_CONTROL_CAPACITY: usize,
    const DISCONTINUITY_FADE_CAPACITY: usize,
    const OUTPUT_SAFETY_CAPACITY: usize,
> {
    pub(super) output_producer: &'a mut AudioProducer,
    pub(super) output_queue_control_scratch:
        &'a mut FixedAudioBuffer<f32, OUTPUT_QUEUE_CONTROL_CAPACITY>,
    pub(super) discontinuity_fade_scratch:
        &'a mut FixedAudioBuffer<f32, DISCONTINUITY_FADE_CAPACITY>,
    pub(super) output_safety_scratch: &'a mut FixedAudioBuffer<f32, OUTPUT_SAFETY_CAPACITY>,
    pub(super) true_peak_detector: &'a mut TruePeakDetector,
    pub(super) true_peak_limiter: &'a mut TruePeakLimiter,
    pub(super) drift_error_ema: &'a mut f32,
    pub(super) drift_retimer: &'a mut DriftRetimer,
    pub(super) discontinuity_fade_remaining: &'a Cell<usize>,
    /// Fade-in owed to the output stream after a short write dropped samples.
    /// It applies after the true-peak delay, where the dropout happened.
    pub(super) output_fade_remaining: usize,
    pub(super) limiter_enabled: &'a AtomicBool,
    pub(super) output_ceiling_linear: &'a Cell<f32>,
    pub(super) counters: OutputWriteCounters<'a>,
    pub(super) limits: OutputWriteLimits,
}

impl<
        'a,
        const OUTPUT_QUEUE_CONTROL_CAPACITY: usize,
        const DISCONTINUITY_FADE_CAPACITY: usize,
        const OUTPUT_SAFETY_CAPACITY: usize,
    >
    OutputWriteContext<
        'a,
        OUTPUT_QUEUE_CONTROL_CAPACITY,
        DISCONTINUITY_FADE_CAPACITY,
        OUTPUT_SAFETY_CAPACITY,
    >
{
    pub(super) fn write_chunk(&mut self, write_source: &[f32], clean_path: bool) -> bool {
        if write_source.is_empty() {
            return false;
        }

        let capacity = self.output_producer.capacity();
        let free = self.output_producer.free_len();
        let fill = capacity.saturating_sub(free);

        let mut write_slice = write_source;
        if !clean_path {
            self.drift_retimer.raw_trim_active = false;
            write_slice = Self::apply_drift_retime(
                write_source,
                (fill, capacity),
                self.drift_error_ema,
                self.output_queue_control_scratch,
                self.drift_retimer,
                &self.counters,
                self.limits,
            );
            write_slice = Self::apply_discontinuity_fade(
                write_slice,
                self.discontinuity_fade_scratch,
                self.discontinuity_fade_remaining,
                self.limits.discontinuity_fade_samples,
                &self.counters,
            );
        } else {
            // Even in RawMonitor, trim runaway clock-drift backlog with hysteresis
            // so latency cannot grow unboundedly or oscillate at the hard ceiling.
            if fill >= self.limits.output_hard_backlog_samples {
                self.drift_retimer.raw_trim_active = true;
            } else if fill <= self.limits.output_target_center_samples {
                self.drift_retimer.raw_trim_active = false;
            }
            if self.drift_retimer.raw_trim_active {
                write_slice = Self::apply_drift_retime(
                    write_source,
                    (fill, capacity),
                    self.drift_error_ema,
                    self.output_queue_control_scratch,
                    self.drift_retimer,
                    &self.counters,
                    self.limits,
                );
            } else {
                self.drift_retimer.reset();
            }
        }

        let (_limiting, output_ceiling) = Self::sanitize_and_limit_samples(
            write_slice,
            self.output_safety_scratch,
            self.true_peak_limiter,
            self.limiter_enabled,
            self.output_ceiling_linear,
            &self.counters,
        );
        fade_in(
            self.output_safety_scratch.as_mut_slice(),
            &mut self.output_fade_remaining,
            self.limits.discontinuity_fade_samples,
        );
        let written = Self::write_to_output_queue(
            self.output_safety_scratch.as_slice(),
            free,
            self.output_producer,
            &mut self.output_fade_remaining,
            self.limits.discontinuity_fade_samples,
            &self.counters,
        );
        if written > 0 {
            // Measure true peak on the exact delivered slice (after final fade
            // and any short-write trim) unconditionally so telemetry never
            // silently degrades to sample peak and FIR history stays warm.
            Self::record_true_peak(
                self.true_peak_detector,
                &self.output_safety_scratch.as_slice()[..written],
                output_ceiling,
                &self.counters,
            );
        }
        Self::update_output_fill(self.output_producer, written, &self.counters);
        true
    }

    fn apply_drift_retime<'b>(
        write_source: &'b [f32],
        queue: (usize, usize),
        drift_error_ema: &mut f32,
        output_queue_control_scratch: &'b mut FixedAudioBuffer<f32, OUTPUT_QUEUE_CONTROL_CAPACITY>,
        drift_retimer: &mut DriftRetimer,
        counters: &OutputWriteCounters<'_>,
        limits: OutputWriteLimits,
    ) -> &'b [f32] {
        let (fill, producer_capacity) = queue;
        let error = fill as f32 - limits.output_target_center_samples as f32;
        *drift_error_ema = *drift_error_ema * 0.85 + error * 0.15;
        let positive_zone = limits
            .output_hard_backlog_samples
            .saturating_sub(limits.output_target_center_samples)
            .max(1) as f32;
        let negative_zone = limits.output_target_center_samples.max(1) as f32;
        let normalized_error = if *drift_error_ema >= 0.0 {
            (*drift_error_ema / positive_zone).clamp(0.0, 1.0)
        } else {
            (*drift_error_ema / negative_zone).clamp(-1.0, 0.0)
        };
        // Ramp positive backlog smoothly toward `max_catchup_ratio` so startup
        // or glitch surplus drains in ~1 s instead of staying capped at 0.8%.
        let ratio_delta = if normalized_error > 0.0 {
            let max_pos_delta = (limits.max_catchup_ratio - 1.0).max(OUTPUT_DRIFT_MAX_RATIO_ADJUST);
            normalized_error * max_pos_delta
        } else {
            normalized_error * OUTPUT_DRIFT_MAX_RATIO_ADJUST
        };
        let mut queue_speed_ratio =
            (1.0 + ratio_delta).clamp(OUTPUT_DRIFT_MAX_EXPANSION_RATIO, limits.max_catchup_ratio);
        if fill >= limits.output_hard_backlog_samples {
            queue_speed_ratio = limits.max_emergency_catchup_ratio;
        }

        let adjusted_slice = retime_audio_block(
            write_source,
            queue_speed_ratio,
            producer_capacity
                .max(1)
                .min(output_queue_control_scratch.capacity()),
            output_queue_control_scratch,
            drift_retimer,
        );
        if adjusted_slice.len() != write_source.len() {
            let delta = write_source.len().abs_diff(adjusted_slice.len());
            if adjusted_slice.len() < write_source.len() {
                counters
                    .jitter_dropped_samples
                    .fetch_add(delta as u64, Ordering::Relaxed);
            }
            counters
                .output_retime_adjustment_count
                .fetch_add(1, Ordering::Relaxed);
        }
        adjusted_slice
    }

    fn apply_discontinuity_fade<'b>(
        write_slice: &'b [f32],
        discontinuity_fade_scratch: &'b mut FixedAudioBuffer<f32, DISCONTINUITY_FADE_CAPACITY>,
        discontinuity_fade_remaining: &Cell<usize>,
        discontinuity_fade_samples: usize,
        counters: &OutputWriteCounters<'_>,
    ) -> &'b [f32] {
        let fade_remaining = discontinuity_fade_remaining.get();
        if fade_remaining == 0 || write_slice.is_empty() {
            return write_slice;
        }

        discontinuity_fade_scratch.clear();
        let written = discontinuity_fade_scratch.extend_from_slice(write_slice);
        if written < write_slice.len() {
            Self::record_fixed_buffer_overflow(counters);
        }
        let mut remaining = fade_remaining;
        fade_in(
            discontinuity_fade_scratch.as_mut_slice(),
            &mut remaining,
            discontinuity_fade_samples,
        );
        discontinuity_fade_remaining.set(remaining);
        discontinuity_fade_scratch.as_slice()
    }

    fn sanitize_and_limit_samples(
        write_slice: &[f32],
        output_safety_scratch: &mut FixedAudioBuffer<f32, OUTPUT_SAFETY_CAPACITY>,
        true_peak_limiter: &mut TruePeakLimiter,
        limiter_enabled: &AtomicBool,
        output_ceiling_linear: &Cell<f32>,
        counters: &OutputWriteCounters<'_>,
    ) -> (bool, f32) {
        output_safety_scratch.clear();
        let safety_written = output_safety_scratch.extend_from_slice(write_slice);
        if safety_written < write_slice.len() {
            Self::record_fixed_buffer_overflow(counters);
        }
        let limiting = limiter_enabled.load(Ordering::Acquire);
        let output_ceiling = if limiting {
            output_ceiling_linear.get()
        } else {
            1.0
        };
        sanitize_non_finite_inplace(output_safety_scratch.as_mut_slice());
        // The stage always runs so its delay never leaves or re-enters the
        // output timeline when the limiter is toggled.
        if limiting {
            true_peak_limiter.set_ceiling_linear(output_ceiling);
        }
        true_peak_limiter.set_enabled(limiting);
        let stats = true_peak_limiter.process_block_inplace(output_safety_scratch.as_mut_slice());
        if limiting {
            Self::record_true_peak_limiter_stats(stats, counters);
        } else {
            counters
                .output_true_peak_gain_reduction_db
                .store(0.0_f32.to_bits(), Ordering::Relaxed);
            update_decaying_peak_db(
                0.0,
                counters.output_true_peak_gain_reduction_history_db,
                0.15,
            );
        }
        sanitize_and_clamp_output_inplace_with_metrics(
            output_safety_scratch.as_mut_slice(),
            output_ceiling,
            counters.output_clip_event_count,
            counters.output_clip_peak_db,
        );
        (limiting, output_ceiling)
    }

    #[cfg(test)]
    pub(super) fn sanitize_and_limit<'b>(
        write_slice: &[f32],
        output_safety_scratch: &'b mut FixedAudioBuffer<f32, OUTPUT_SAFETY_CAPACITY>,
        true_peak_detector: &mut TruePeakDetector,
        true_peak_limiter: &mut TruePeakLimiter,
        limiter_enabled: &AtomicBool,
        output_ceiling_linear: &Cell<f32>,
        counters: &OutputWriteCounters<'_>,
    ) -> &'b [f32] {
        let (_limiting, output_ceiling) = Self::sanitize_and_limit_samples(
            write_slice,
            output_safety_scratch,
            true_peak_limiter,
            limiter_enabled,
            output_ceiling_linear,
            counters,
        );
        Self::record_true_peak(
            true_peak_detector,
            output_safety_scratch.as_slice(),
            output_ceiling,
            counters,
        );
        output_safety_scratch.as_slice()
    }

    fn record_true_peak(
        true_peak_detector: &mut TruePeakDetector,
        samples: &[f32],
        output_ceiling: f32,
        counters: &OutputWriteCounters<'_>,
    ) {
        let true_peak = true_peak_detector.process_block(samples);
        let peak_db = 20.0 * true_peak.max(1e-10).log10();
        counters
            .output_true_peak_db
            .store(peak_db.to_bits(), Ordering::Relaxed);
        let headroom_db = 20.0 * (output_ceiling.max(1e-10) / true_peak.max(1e-10)).log10();
        counters
            .output_true_peak_headroom_db
            .store(headroom_db.to_bits(), Ordering::Relaxed);
    }

    /// Output headroom is measured after the final clamp, in `record_true_peak`.
    fn record_true_peak_limiter_stats(
        stats: TruePeakLimiterBlockStats,
        counters: &OutputWriteCounters<'_>,
    ) {
        if stats.limited_events > 0 {
            counters
                .output_true_peak_event_count
                .fetch_add(stats.limited_events, Ordering::Relaxed);
        }
        let input_peak_db = 20.0 * stats.input_true_peak.max(1e-10).log10();
        counters
            .output_true_peak_input_db
            .store(input_peak_db.to_bits(), Ordering::Relaxed);
        counters
            .output_true_peak_gain_reduction_db
            .store(stats.max_gain_reduction_db.to_bits(), Ordering::Relaxed);
        update_decaying_peak_db(
            stats.max_gain_reduction_db,
            counters.output_true_peak_gain_reduction_history_db,
            0.15,
        );
    }

    fn write_to_output_queue(
        pending_slice: &[f32],
        free: usize,
        output_producer: &mut AudioProducer,
        output_fade_remaining: &mut usize,
        discontinuity_fade_samples: usize,
        counters: &OutputWriteCounters<'_>,
    ) -> usize {
        let mut pending_slice = pending_slice;
        if pending_slice.len() > free {
            let dropped = pending_slice.len() - free;
            counters
                .output_short_write_dropped_samples
                .fetch_add(dropped as u64, Ordering::Relaxed);
            counters
                .output_recovery_event_count
                .fetch_add(1, Ordering::Relaxed);
            *output_fade_remaining = discontinuity_fade_samples;
            pending_slice = &pending_slice[..free];
        }

        if pending_slice.is_empty() {
            return 0;
        }

        let written = output_producer.write(pending_slice);
        if written > 0 {
            // What was queued is what leaves the app: after the final limiter,
            // clamp and fade, and without samples a short write dropped.
            record_level_extremes(
                &pending_slice[..written],
                counters.output_final_peak_hold,
                Some(counters.output_full_scale_count),
            );
            let now = now_micros();
            counters
                .last_output_write_time
                .store(now, Ordering::Relaxed);
            // Exact zeros are what a loop that lost its audio writes, and no
            // stage makes them from a live signal: the supervisor looks for them.
            if pending_slice[..written].iter().any(|&sample| sample != 0.0) {
                counters
                    .last_signal_write_time
                    .store(now, Ordering::Relaxed);
            }
        }
        if written < pending_slice.len() {
            let dropped = pending_slice.len() - written;
            counters
                .output_short_write_dropped_samples
                .fetch_add(dropped as u64, Ordering::Relaxed);
            counters
                .output_recovery_event_count
                .fetch_add(1, Ordering::Relaxed);
            *output_fade_remaining = discontinuity_fade_samples;
        }
        written
    }

    /// Publish display-only mean sawtooth fill (never read by drift control,
    /// which reads live `capacity - free_len` directly).
    fn update_output_fill(
        output_producer: &AudioProducer,
        written: usize,
        counters: &OutputWriteCounters<'_>,
    ) {
        let new_fill = output_producer
            .capacity()
            .saturating_sub(output_producer.free_len());
        let mean_fill = new_fill.saturating_sub(written / 2);
        counters
            .output_buffer_len
            .store(mean_fill as u32, Ordering::Relaxed);
    }

    fn record_fixed_buffer_overflow(counters: &OutputWriteCounters<'_>) {
        counters
            .rt_buffer_overflow_count
            .fetch_add(1, Ordering::Relaxed);
        store_rt_error(counters.rt_error_code, RtErrorCode::FixedBufferOverflow);
    }
}

/// Recovery is tied to aligned model output, before downstream delay/resampling.
/// Counting the already-invalid prefix does not hold or buffer any audio.
pub(super) struct SuppressorRecoveryFade {
    pub(super) invalid_samples: usize,
    pub(super) remaining: usize,
    total: usize,
}

impl SuppressorRecoveryFade {
    pub(super) fn new(total: usize) -> Self {
        Self {
            invalid_samples: 0,
            remaining: 0,
            total: total.max(1),
        }
    }

    pub(super) fn restart(&mut self, latency: usize) {
        self.invalid_samples = latency;
        // Direct/unavailable backends retain the output writer's existing fade.
        self.remaining = if latency > 0 { self.total } else { 0 };
    }

    pub(super) fn restart_for_suppressor(
        &mut self,
        suppressor: &NoiseSuppressionEngine,
        writer_remaining: &Cell<usize>,
        writer_total: usize,
    ) {
        // Frame buffering alone does not make an invalid output prefix. An
        // unavailable/disabled backend emits valid dry audio immediately.
        let model_delay = if suppressor.is_enabled()
            && (suppressor.backend_available() || suppressor.backend_failed())
        {
            suppressor.latency_samples()
        } else {
            0
        };
        self.restart(model_delay);
        writer_remaining.set(if model_delay > 0 { 0 } else { writer_total });
    }

    pub(super) fn apply(&mut self, samples: &mut [f32]) {
        let skip = self.invalid_samples.min(samples.len());
        self.invalid_samples -= skip;
        fade_in(&mut samples[skip..], &mut self.remaining, self.total);
    }
}

/// Multiply the start of `samples` by the remaining part of a linear fade-in.
pub(super) fn fade_in(samples: &mut [f32], remaining: &mut usize, total: usize) {
    let count = (*remaining).min(samples.len());
    let elapsed = total.saturating_sub(*remaining);
    for (i, sample) in samples.iter_mut().take(count).enumerate() {
        *sample *= ((elapsed + i + 1) as f32 / total as f32).clamp(0.0, 1.0);
    }
    *remaining -= count;
}
