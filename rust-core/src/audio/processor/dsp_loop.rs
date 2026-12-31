//! The DSP thread: pulls capture audio from the input ring, runs it through
//! gate -> suppressor -> de-esser -> EQ -> compressor -> warmth -> limiter and
//! queues the result for the output stream. Setup (`DspLoop::new`) allocates
//! everything; the per-block code between the `RT_REGION` markers never does.

use super::control::{
    apply_compressor_control, apply_deesser_control, apply_eq_control, apply_gate_control,
    apply_limiter_control, apply_suppressor_control, apply_true_peak_limiter_control,
    apply_voice_guard_control, apply_warmth_control, release_ms_to_tenth_ms,
    sync_compressor_limiter_ceiling, AtomicLimiterControlState, CompressorControlState,
    DeesserControlState, EqControlSnapshot, GateControlState, LimiterControlState,
    SuppressorControlState, VoiceGuardControlState, WarmthControlState,
};
use super::diagnostics::{update_backend_status_rt, StreamRecoveryState};
use super::downstream_stages::{
    process_downstream_stages, DownstreamStageConfig, DownstreamStages,
};
use super::output_writer::{
    active_queue_limits_for_mode, peak_decay_db_for_block, short_queue_for, OutputWriteContext,
    OutputWriteCounters, OutputWriteLimits, ShortCallbackQueue, SuppressorRecoveryFade,
};
use super::raw_recording::record_raw_recording_block;
use super::resampling::{
    clear_resampler_output_samples, duration_samples, has_resampler_output_capacity,
    next_process_idle_sleep_us_with_prediction, signal_input_resampler_failure,
    smoothing_coeff_for_block, smoothing_coeff_for_time_constant, DriftRetimer, LatencyComponents,
};
use super::routing::{
    apply_input_pre_filter, new_input_pre_filter, publish_input_cleanup_bypassed,
    publish_input_cleanup_diagnostics, publish_reported_latency, record_level_extremes,
    sanitize_and_clamp_input_inplace, sanitize_non_finite_inplace, select_processing_path,
    update_decaying_peak_db, update_meter_block_stats, uses_clean_write_path,
    AdaptiveInputCleanupState, InputCleanupMode, InputPreFilterState, MeterState, ProcessingPath,
};
use super::shared::Shared;
#[cfg(feature = "vad")]
use super::VAD_PROBABILITY_STALE_US;
use super::{
    COMPRESSOR_DEFAULT_RELEASE_TENTH_MS, OUTPUT_HARD_BACKLOG_MS, OUTPUT_HARD_BACKLOG_RESERVE_MS,
    OUTPUT_PRIME_MS, OUTPUT_TARGET_HIGH_MS, RESAMPLER_CHUNK_SIZE, RT_INPUT_CHUNK_CAPACITY,
    RT_OUTPUT_SCRATCH_CAPACITY, RT_PROCESS_BUFFER_CAPACITY, RT_RESAMPLE_QUEUE_CAPACITY,
    RT_SUPPRESSOR_OUTPUT_CAPACITY,
};
use crate::audio::buffer::{AudioConsumer, AudioProducer};
use crate::audio::clock::now_micros;
use crate::audio::realtime::run_bounded;
#[cfg(target_os = "linux")]
use crate::audio::realtime::{ignore_sigxcpu, realtime_busy_limit};
use crate::audio::rt::{
    store_rt_error, store_suppressor_error, FixedAudioBuffer, FixedAudioRing, RtErrorCode,
};
use crate::config_ranges as ranges;
use crate::dsp::biquad::Biquad;
use crate::dsp::noise_suppressor::{
    ControlledNoiseSuppressionEngine as NoiseSuppressionEngine, GateControl,
};
#[cfg(feature = "vad")]
use crate::dsp::vad::VadAutoGate;
#[cfg(feature = "vad")]
use crate::dsp::AutoMakeupActivityInput;
use crate::dsp::{
    Compressor, DeEsser, Limiter, NoiseGate, ParametricEQ, TruePeakDetector, TruePeakLimiter,
    VoiceGuard, WarmthProcessor,
};
#[cfg(feature = "aec3")]
use audioforge_dsp::aec3::{Aec3Processor, AecSuppressionMode, AEC3_FRAME_SIZE};
use ringbuf::traits::{Consumer, Observer, Producer};
use ringbuf::{HeapCons, HeapProd};
use rubato::audioadapter_buffers::direct::SequentialSlice;
use rubato::{Async, Resampler};
use std::cell::Cell;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
#[cfg(not(any(windows, target_os = "linux")))]
use thread_priority::{set_current_thread_priority, ThreadPriority};

/// Read a control snapshot before the loop starts. An unstable snapshot falls
/// back to defaults but re-arms `dirty` (and counts the contention), so the
/// first pass applies the real state instead of leaving the defaults in place.
pub(super) fn startup_control<T>(
    snapshot: Option<T>,
    fallback: fn() -> T,
    dirty: &AtomicBool,
    contention: &AtomicU64,
) -> T {
    rearm_unless_stable(snapshot, dirty, contention).unwrap_or_else(fallback)
}

/// Pass a stable control snapshot through; for an unstable one (`None`)
/// re-arm `dirty` and count the contention, so the next pass retries.
pub(super) fn rearm_unless_stable<T>(
    snapshot: Option<T>,
    dirty: &AtomicBool,
    contention: &AtomicU64,
) -> Option<T> {
    if snapshot.is_none() {
        dirty.store(true, Ordering::Release);
        contention.fetch_add(1, Ordering::Relaxed);
    }
    snapshot
}

/// Consume a pending control change: swap `dirty` off and return a stable
/// snapshot, or re-arm it (see `rearm_unless_stable`). `None` when nothing
/// was pending or the snapshot was unstable.
pub(super) fn take_dirty<T>(
    dirty: &AtomicBool,
    snapshot: impl FnOnce() -> Option<T>,
    contention: &AtomicU64,
) -> Option<T> {
    if dirty.swap(false, Ordering::AcqRel) {
        rearm_unless_stable(snapshot(), dirty, contention)
    } else {
        None
    }
}

/// Consume a pending limiter change once per block, whatever the processing
/// path. Bypass and Raw monitor never run the lookahead limiter, but they still
/// write through the output stage, which reads the ceiling and release
/// published here. An unstable snapshot is re-armed and counted in `contention`.
#[allow(clippy::too_many_arguments)]
pub(super) fn apply_pending_limiter_control(
    limiter_dirty: &AtomicBool,
    limiter_rt_control: &AtomicLimiterControlState,
    limiter_rt: &mut Limiter,
    compressor_rt: &mut Compressor,
    output_limiter_release_ms: &Cell<f32>,
    output_ceiling_linear: &Cell<f32>,
    limiter_lookahead_samples: &AtomicU64,
    contention: &AtomicU64,
) {
    if let Some(control) = take_dirty(limiter_dirty, || limiter_rt_control.snapshot(), contention) {
        apply_limiter_control(limiter_rt, &control);
        let limiter_ceiling_db = if control.enabled || control.careful_output_enabled {
            limiter_rt.ceiling_db()
        } else {
            ranges::LIMITER_CEILING_MAX_DB
        };
        sync_compressor_limiter_ceiling(compressor_rt, limiter_ceiling_db);
        output_limiter_release_ms.set(control.release_ms as f32);
        output_ceiling_linear.set(10.0_f32.powf(limiter_rt.ceiling_db() as f32 / 20.0));
        limiter_lookahead_samples.store(limiter_rt.lookahead_samples() as u64, Ordering::Relaxed);
    }
}

#[cfg(test)]
thread_local! {
    static INPUT_DROP_AFTER_READ: Cell<bool> = const { Cell::new(false) };
    static INPUT_DROP_DURING_DRAIN: Cell<bool> = const { Cell::new(false) };
}

struct ContiguousInputRead {
    samples: usize,
    discarded: usize,
    discontinuity: bool,
}

fn read_contiguous_input(
    consumer: &mut AudioConsumer,
    capture_dropped: &AtomicU64,
    observed_dropped: &mut u64,
    buffer: &mut [f32],
    backlog_limits: (usize, usize),
) -> ContiguousInputRead {
    let dropped_before = capture_dropped.load(Ordering::Acquire);
    let capture_gap = dropped_before != *observed_dropped;
    let queued = consumer.len();
    // An overflow has no sample position in the capture queue. Discard only
    // this observed length, never chase a producer that continues writing.
    let mut remaining = if capture_gap {
        queued
    } else if queued > backlog_limits.0 {
        queued.saturating_sub(backlog_limits.1)
    } else {
        0
    };
    let mut discarded = 0;
    while remaining > 0 {
        let count = remaining.min(buffer.len());
        let read = consumer.read(&mut buffer[..count]);
        if read == 0 {
            break;
        }
        remaining -= read;
        discarded += read;
        #[cfg(test)]
        if INPUT_DROP_DURING_DRAIN.with(|flag| flag.replace(false)) {
            capture_dropped.fetch_add(1, Ordering::Release);
        }
    }
    // A newer overflow during the drain remains pending for the next call.
    *observed_dropped = dropped_before;
    if capture_dropped.load(Ordering::Acquire) != dropped_before {
        return ContiguousInputRead {
            samples: 0,
            discarded,
            discontinuity: true,
        };
    }
    let samples = consumer.read(buffer);
    #[cfg(test)]
    if INPUT_DROP_AFTER_READ.with(|flag| flag.replace(false)) {
        capture_dropped.fetch_add(1, Ordering::Release);
    }
    if capture_dropped.load(Ordering::Acquire) != dropped_before {
        return ContiguousInputRead {
            samples: 0,
            discarded: discarded + samples,
            discontinuity: true,
        };
    }
    ContiguousInputRead {
        samples,
        discarded,
        discontinuity: capture_gap || discarded > 0,
    }
}

/// Zero non-finite samples left by the downstream chain. Returns whether any
/// were found, so the caller can count the event and reset the stateful stages
/// (a NaN in a biquad or envelope state would otherwise repeat forever).
pub(super) fn contain_non_finite(buffer: &mut [f32]) -> bool {
    sanitize_non_finite_inplace(buffer)
}

/// Notices a suppressor that is fed but produces nothing: it counts the
/// samples handed to it since its last output (or since a reset) and calls it
/// starved once that is 0.4 s of audio. Counting audio instead of wall time
/// makes it independent of the block cadence, and a quiet or disabled input
/// feeds nothing, so it cannot add up to a false alarm.
pub(super) struct SuppressorStarvation {
    fed_samples: usize,
    limit_samples: usize,
}

impl SuppressorStarvation {
    pub(super) fn new(sample_rate: u32) -> Self {
        Self {
            fed_samples: 0,
            limit_samples: duration_samples(sample_rate, 400),
        }
    }

    /// Output arrived, or the suppressor was reset or is not in use.
    pub(super) fn restart(&mut self) {
        self.fed_samples = 0;
    }

    /// The suppressor was handed `samples`.
    pub(super) fn fed(&mut self, samples: usize) {
        self.fed_samples = self.fed_samples.saturating_add(samples);
    }

    pub(super) fn starved(&self) -> bool {
        self.fed_samples >= self.limit_samples
    }
}

/// Advance an exponential moving average by the wall time since its last update.
pub(super) fn advance_time_ema(
    state: &mut f32,
    sample: f32,
    elapsed_ms: f32,
    time_constant_ms: f32,
) {
    let alpha = 1.0 - (-elapsed_ms / time_constant_ms).exp();
    *state += alpha * (sample - *state);
}

/// Advance the smoothed output-queue fill by one latency update and return it
/// in samples. The first reading seeds the average.
pub(super) fn advance_queue_fill_ema(
    state: &mut Option<f32>,
    queued_samples: u32,
    elapsed_ms: f32,
) -> u64 {
    let sample = queued_samples as f32;
    let smoothed = state.get_or_insert(sample);
    advance_time_ema(smoothed, sample, elapsed_ms, LATENCY_QUEUE_TAU_MS);
    smoothed.round() as u64
}

/// Keep why the DSP thread died where `last_restart_reason` reports it; the
/// panic message otherwise goes to a stderr nobody reads in the windowed app.
/// `requests_restart` marks the reason as the cause of the pending restart.
pub(super) fn record_dsp_thread_panic(
    payload: &(dyn std::any::Any + Send),
    recovery_state: &Mutex<StreamRecoveryState>,
    requests_restart: bool,
) {
    let message = crate::panic_message(payload);
    if let Ok(mut state) = recovery_state.lock() {
        state.last_reason = Some(format!("DSP thread panicked: {message}"));
        state.reason_pending |= requests_restart;
    }
}

/// Run the DSP loop body. A panic is recorded and answered with a restart
/// request; otherwise the thread would die behind `is_running() == true` until
/// the write-stall watchdog noticed several seconds later.
pub(super) fn run_guarded_dsp_loop(
    body: impl FnOnce(),
    recovery_state: &Mutex<StreamRecoveryState>,
    restart_requested: &AtomicBool,
) {
    if let Err(payload) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(body)) {
        record_dsp_thread_panic(payload.as_ref(), recovery_state, true);
        restart_requested.store(true, Ordering::Release);
    }
}

/// Real-time scheduling is an optimisation: without it the DSP thread runs at
/// normal priority, which still works. Report the fallback through diagnostics.
#[cfg_attr(not(windows), allow(dead_code))]
pub(super) fn tolerate_scheduling_failure<G, E>(
    registration: Result<G, E>,
    degraded: &AtomicBool,
) -> Option<G> {
    degraded.store(registration.is_err(), Ordering::Relaxed);
    registration.ok()
}

/// The sinc resampler writes `output_frames_max` frames per call; a smaller
/// scratch would drop every chunk and leave the stream silent.
pub(super) fn ensure_resampler_scratch_capacity(
    resampler: &Async<f64>,
    scratch_capacity: usize,
    direction: &str,
) -> Result<(), String> {
    let needed = resampler.output_frames_max();
    if needed > scratch_capacity {
        return Err(format!(
            "The {direction} sample-rate conversion needs {needed} frames per chunk, above the {scratch_capacity} available"
        ));
    }
    Ok(())
}

/// Everything the DSP thread starts with. `start` builds it on the control
/// thread; `DspLoop::new` then allocates the working buffers on the DSP thread.
pub(super) struct DspLoopSetup {
    pub(super) shared: Arc<Shared>,
    /// Engine rate the whole chain runs at.
    pub(super) sample_rate: u32,
    pub(super) input_sample_rate: u32,
    pub(super) output_sample_rate: u32,
    pub(super) input: AudioConsumer,
    /// Dropped-sample counter of the capture ring.
    pub(super) input_dropped: Arc<AtomicU64>,
    pub(super) output: AudioProducer,
    /// Secondary headphone monitor tap (at engine sample rate, pre-output-resampler
    /// and pre-true-peak-limiter).
    pub(super) monitor: AudioProducer,
    /// Raw recording tap (calibration).
    pub(super) recording: AudioProducer,
    /// Queue feeding the input analyser's worker.
    pub(super) input_spectrum: AudioProducer,
    /// Queue feeding the VAD worker.
    #[cfg(feature = "vad")]
    pub(super) vad_queue: AudioProducer,
    pub(super) input_resampler: Option<Async<f64>>,
    pub(super) output_resampler: Option<Async<f64>>,
    /// First suppressor engine; built on the control thread because a DLL or
    /// model load must not run on the DSP thread.
    pub(super) suppressor: NoiseSuppressionEngine,
    pub(super) suppressor_control: SuppressorControlState,
    /// Engines queued by `set_noise_model` / rebuild.
    pub(super) suppressor_commands: HeapCons<NoiseSuppressionEngine>,
    /// Retired engines go back here so they are dropped off the DSP thread.
    pub(super) suppressor_retire: HeapProd<NoiseSuppressionEngine>,
}

/// What one pass over the input did.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Pass {
    /// A block was processed or an input gap was handled; go straight on.
    Busy,
    /// No usable input; sleep this long before the next pass.
    Idle { sleep_us: u64 },
}

/// The DSP thread's state: input stage, processing pipeline and pacing. `new`
/// does every allocation; `run` (or `pass`, in tests) never allocates.
pub(super) struct DspLoop {
    shared: Arc<Shared>,
    input: InputStage,
    pacing: Pacing,
    pipeline: Box<Pipeline>,
}

/// Time constant of the block-rate and fill-level metrics.
const TAU_MS: f32 = 200.0;
const LATENCY_UPDATE_INTERVAL: Duration = Duration::from_millis(100);
/// Time constant of the queue-fill term in the reported latency. The queue fill
/// saw-tooths by a callback period, so a raw reading every 100 ms would move
/// the figure by several milliseconds.
const LATENCY_QUEUE_TAU_MS: f32 = 1000.0;
/// How long start-up waits for RTKit's answer before running at normal priority.
/// The ready wait is 5 s, and RTKit's D-Bus calls can each block for 10 s.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
const REALTIME_PROMOTION_TIMEOUT: Duration = Duration::from_secs(2);
const NON_FINITE_REBUILD_THRESHOLD: u32 = 3;
const NON_FINITE_REBUILD_WINDOW_MS: u64 = 2000;
const OUTPUT_MAX_CATCHUP_RATIO: f32 = 1.012;
const OUTPUT_MAX_EMERGENCY_CATCHUP_RATIO: f32 = 1.06;
#[cfg(feature = "aec3")]
const AEC_FRAME_SIZE: usize = AEC3_FRAME_SIZE;
#[cfg(not(feature = "aec3"))]
const AEC_FRAME_SIZE: usize = 480;
const RT_AEC_RING_CAPACITY: usize = RT_PROCESS_BUFFER_CAPACITY + AEC_FRAME_SIZE * 2;
const RT_AEC_MAX_RENDER_FRAMES: usize = 4;
const RT_VG_DRY_CAPACITY: usize = 16_384;

/// Opt-in AEC3 acoustic echo cancellation framing and loopback reference state.
struct AecStage {
    #[cfg(feature = "aec3")]
    processor: Option<Aec3Processor>,
    enabled: bool,
    capture_ring: Box<FixedAudioRing<f32, RT_AEC_RING_CAPACITY>>,
    render_ring: Box<FixedAudioRing<f32, RT_AEC_RING_CAPACITY>>,
    output_ring: Box<FixedAudioRing<f32, RT_AEC_RING_CAPACITY>>,
    capture_frame: [f32; AEC_FRAME_SIZE],
    render_frame: [f32; AEC_FRAME_SIZE],
    drain_scratch: [f32; AEC_FRAME_SIZE],
    loopback_rx: Option<AudioConsumer>,
    loopback_cmd_rx: Option<HeapCons<Option<AudioConsumer>>>,
    loopback_retire_tx: Option<HeapProd<AudioConsumer>>,
    aux_underruns: u64,
}

/// Capture side: ring consumer, gap detection and the optional resampler.
struct InputStage {
    consumer: AudioConsumer,
    /// Dropped-sample counter of the capture ring and the value last acted on.
    capture_dropped: Arc<AtomicU64>,
    observed_capture_drops: u64,
    /// Backlog thresholds in input-rate samples: drain above `.0` down to `.1`.
    backlog_limits: (usize, usize),
    /// Raw device-rate read buffer.
    raw: FixedAudioBuffer<f32, RT_INPUT_CHUNK_CAPACITY>,
    /// The engine-rate block handed to the pipeline.
    block: FixedAudioBuffer<f32, RT_PROCESS_BUFFER_CAPACITY>,
    resampler: Option<Async<f64>>,
    resampler_out: Option<Vec<f64>>,
    resample_queue: Option<Box<FixedAudioRing<f64, RT_RESAMPLE_QUEUE_CAPACITY>>>,
    resampler_frame: [f64; RESAMPLER_CHUNK_SIZE],
}

/// Number of 100 ms gating blocks in the ITU-R BS.1770-4 short-term (3.0 s) window.
const LUFS_SHORT_TERM_SLOTS: usize = 30;

/// Single DF-II-transposed biquad stage for K-weighting.
#[derive(Clone, Copy)]
struct KWeightBiquad {
    b0: f64,
    b1: f64,
    b2: f64,
    a1: f64,
    a2: f64,
    z1: f64,
    z2: f64,
}

impl KWeightBiquad {
    #[inline]
    fn process(&mut self, input: f64) -> f64 {
        let output = self.z1 + self.b0 * input;
        self.z1 = self.z2 + self.b1 * input - self.a1 * output;
        self.z2 = self.b2 * input - self.a2 * output;
        output
    }

    fn reset(&mut self) {
        self.z1 = 0.0;
        self.z2 = 0.0;
    }
}

/// RT-safe ITU-R BS.1770-4 K-weighted 3.0 s Short-Term LUFS meter.
/// Bilinear coefficients are computed at startup for any sample rate;
/// runtime processing uses a fixed 30-slot circular buffer with zero allocations.
struct KWeightShortTermMeter {
    stage1: KWeightBiquad,
    stage2: KWeightBiquad,
    slots: [f64; LUFS_SHORT_TERM_SLOTS],
    slot_idx: usize,
    slots_filled: usize,
    slot_energy: f64,
    slot_samples: usize,
    slot_target_samples: usize,
}

impl KWeightShortTermMeter {
    fn new(sample_rate: u32) -> Self {
        let fs = f64::from(sample_rate.max(1));
        // Stage 1: +4 dB high-shelf head-model pre-filter.
        let f0_1 = 1_681.974_450_955_533_f64;
        let g_db = 3.999_843_853_973_347_f64;
        let q_1 = 0.707_175_236_955_419_6_f64;
        let k1 = (std::f64::consts::PI * f0_1 / fs).tan();
        let vh = 10.0_f64.powf(g_db / 20.0);
        let vb = vh.powf(0.499_666_774_154_541_6);
        let a0_1 = 1.0 + k1 / q_1 + k1 * k1;
        let stage1 = KWeightBiquad {
            b0: (vh + vb * k1 / q_1 + k1 * k1) / a0_1,
            b1: 2.0 * (k1 * k1 - vh) / a0_1,
            b2: (vh - vb * k1 / q_1 + k1 * k1) / a0_1,
            a1: 2.0 * (k1 * k1 - 1.0) / a0_1,
            a2: (1.0 - k1 / q_1 + k1 * k1) / a0_1,
            z1: 0.0,
            z2: 0.0,
        };
        // Stage 2: RLB high-pass weighting filter.
        let f0_2 = 38.135_470_876_024_44_f64;
        let q_2 = 0.500_327_037_323_877_3_f64;
        let k2 = (std::f64::consts::PI * f0_2 / fs).tan();
        let a0_2 = 1.0 + k2 / q_2 + k2 * k2;
        let stage2 = KWeightBiquad {
            b0: 1.0,
            b1: -2.0,
            b2: 1.0,
            a1: 2.0 * (k2 * k2 - 1.0) / a0_2,
            a2: (1.0 - k2 / q_2 + k2 * k2) / a0_2,
            z1: 0.0,
            z2: 0.0,
        };
        Self {
            stage1,
            stage2,
            slots: [0.0; LUFS_SHORT_TERM_SLOTS],
            slot_idx: 0,
            slots_filled: 0,
            slot_energy: 0.0,
            slot_samples: 0,
            slot_target_samples: (sample_rate.max(1) / 10).max(1) as usize,
        }
    }

    fn reset(&mut self) {
        self.stage1.reset();
        self.stage2.reset();
        self.slots = [0.0; LUFS_SHORT_TERM_SLOTS];
        self.slot_idx = 0;
        self.slots_filled = 0;
        self.slot_energy = 0.0;
        self.slot_samples = 0;
    }

    fn process_block(&mut self, buffer: &[f32]) -> f32 {
        for &sample in buffer {
            let x = f64::from(sample);
            let y1 = self.stage1.process(x);
            let y2 = self.stage2.process(y1);
            self.slot_energy += y2 * y2;
            self.slot_samples += 1;
            if self.slot_samples >= self.slot_target_samples {
                self.slots[self.slot_idx] = self.slot_energy / self.slot_samples as f64;
                self.slot_idx = (self.slot_idx + 1) % LUFS_SHORT_TERM_SLOTS;
                self.slots_filled = (self.slots_filled + 1).min(LUFS_SHORT_TERM_SLOTS);
                self.slot_energy = 0.0;
                self.slot_samples = 0;
            }
        }
        let mut weighted_sum = 0.0_f64;
        let mut total_weight = 0.0_f64;
        for i in 0..self.slots_filled {
            weighted_sum += self.slots[i];
            total_weight += 1.0;
        }
        if self.slot_samples > 0 {
            let partial_weight = self.slot_samples as f64 / self.slot_target_samples as f64;
            weighted_sum += (self.slot_energy / self.slot_samples as f64) * partial_weight;
            total_weight += partial_weight;
        }
        if total_weight <= 0.0 {
            return -120.0;
        }
        let mean_power = weighted_sum / total_weight;
        if mean_power > 1.0e-12 {
            (10.0 * mean_power.log10() - 0.691).max(-120.0) as f32
        } else {
            -120.0
        }
    }
}

/// Fill-level smoothing, latency publication and idle pacing.
struct Pacing {
    last_latency_update: Instant,
    last_input_smoothing: Instant,
    smoothed_input_len: f32,
    smoothed_output_queue_len: Option<f32>,
    consecutive_idle_wakeups: u32,
    last_seen_input_callback_us: u64,
    measured_input_period_us: u64,
    input_resampler_delay_samples: u64,
    output_resampler_delay_samples: u64,
    output_sample_rate: u32,
    true_peak_lookahead_samples: u64,
    sample_rate: u32,
}

/// Level meters of the input and output taps.
struct LevelMeters {
    input: MeterState,
    output: MeterState,
    output_lufs: KWeightShortTermMeter,
    coeff: f32,
}

/// De-esser, both EQ layers, compressor, warmth and the sample limiter.
struct DownstreamChain {
    deesser: DeEsser,
    correction_eq: ParametricEQ,
    tone_eq: ParametricEQ,
    compressor: Compressor,
    warmth: WarmthProcessor,
    limiter: Limiter,
    /// Processing sample rate for meter decay and VAD freshness conversion.
    sample_rate: u32,
}

/// The suppressor engine with its hand-off queues and health tracking.
struct SuppressorStage {
    engine: NoiseSuppressionEngine,
    commands: HeapCons<NoiseSuppressionEngine>,
    retired: HeapProd<NoiseSuppressionEngine>,
    /// Engine that could not be handed back yet because the retire queue was full.
    deferred_retire: Option<NoiseSuppressionEngine>,
    starvation: SuppressorStarvation,
    recovery_fade: SuppressorRecoveryFade,
    /// The engine was switched off and has given back all it owed.
    handed_over: bool,
    /// Samples popped from the engine for the current block.
    output: FixedAudioBuffer<f32, RT_SUPPRESSOR_OUTPUT_CAPACITY>,
    non_finite_window_started_at: Option<Instant>,
    non_finite_window_count: u32,
}

/// Output side: jitter control, true-peak limiting, resampling and the queue write.
struct OutputStage {
    producer: AudioProducer,
    monitor: AudioProducer,
    monitor_was_suppressed: bool,
    monitor_safety_scratch: FixedAudioBuffer<f32, RT_OUTPUT_SCRATCH_CAPACITY>,
    queue_control_scratch: FixedAudioBuffer<f32, RT_OUTPUT_SCRATCH_CAPACITY>,
    discontinuity_fade_scratch: FixedAudioBuffer<f32, RT_OUTPUT_SCRATCH_CAPACITY>,
    safety_scratch: FixedAudioBuffer<f32, RT_OUTPUT_SCRATCH_CAPACITY>,
    true_peak_detector: TruePeakDetector,
    true_peak_limiter: TruePeakLimiter,
    drift_error_ema: f32,
    /// Input blocks processed, and the one whose first write advanced
    /// `drift_error_ema`: a block's later writes (a worker's results come out
    /// on idle passes, one frame at a time) must not step the estimate again.
    block_clock: u64,
    drift_ema_block: u64,
    drift_retimer: DriftRetimer,
    /// Fade-in still owed after a discontinuity; shared by the pipeline and the writer.
    discontinuity_fade_remaining: Cell<usize>,
    discontinuity_fade_samples: usize,
    /// Fade-in owed after a short write dropped samples.
    output_fade_remaining: usize,
    ceiling_linear: Cell<f32>,
    limiter_release_ms: Cell<f32>,
    applied_limiter_release_ms: f32,
    limits: OutputWriteLimits,
    short_queue: Option<ShortCallbackQueue>,
    resampler: Option<Async<f64>>,
    resampler_out: Option<Vec<f64>>,
    resample_queue: Option<Box<FixedAudioRing<f64, RT_RESAMPLE_QUEUE_CAPACITY>>>,
    resampler_frame: [f64; RESAMPLER_CHUNK_SIZE],
    resampled_scratch: FixedAudioBuffer<f32, RT_OUTPUT_SCRATCH_CAPACITY>,
}

/// Everything that processes one block, whichever path it takes.
struct Pipeline {
    sample_rate: u32,
    /// Alpha of the per-block metric EMAs for the most recent block length (`TAU_MS`).
    last_metric_alpha: f32,
    pre_filter_state: InputPreFilterState,
    pre_filter: Biquad,
    adaptive_cleanup: AdaptiveInputCleanupState,
    aec: Box<AecStage>,
    voice_guard: Box<VoiceGuard>,
    vg_control: VoiceGuardControlState,
    vg_dry_ring: Box<FixedAudioRing<f32, RT_VG_DRY_CAPACITY>>,
    vg_dry_scratch: FixedAudioBuffer<f32, RT_SUPPRESSOR_OUTPUT_CAPACITY>,
    vg_dry_seeded_latency: usize,
    #[cfg(feature = "vad")]
    vg_speech_prob: f32,
    recording: AudioProducer,
    input_spectrum: AudioProducer,
    gate: NoiseGate,
    gate_controls: FixedAudioBuffer<GateControl, RT_PROCESS_BUFFER_CAPACITY>,
    suppressor: SuppressorStage,
    chain: DownstreamChain,
    meters: LevelMeters,
    output: OutputStage,
    limiter_lookahead_samples: AtomicU64,
    previous_path: ProcessingPath,
    #[cfg(feature = "vad")]
    vad_queue: AudioProducer,
    #[cfg(feature = "vad")]
    vad_source_sample_clock: u64,
    #[cfg(feature = "vad")]
    vad_was_skipped: bool,
}

impl AecStage {
    #[inline(never)]
    fn new_boxed(shared: &Shared, sample_rate: u32) -> Box<Self> {
        #[cfg(not(feature = "aec3"))]
        let _ = sample_rate;
        let (aec_loopback_cmd_rx, aec_loopback_retire_tx) = shared.aec.take_loopback_loop_ends();
        #[cfg(feature = "aec3")]
        let mut aec_processor = if sample_rate == audioforge_dsp::aec3::AEC3_SAMPLE_RATE {
            Aec3Processor::new(sample_rate).ok()
        } else {
            None
        };
        let aec_enabled_init = shared.aec.enabled.load(Ordering::Acquire);
        #[cfg(feature = "aec3")]
        if let Some(proc) = aec_processor.as_mut() {
            let control = startup_control(
                shared.aec.rt_control.snapshot(),
                super::control::AecControlState::new,
                &shared.aec.dirty,
                &shared.dsp.lock_contention_count,
            );
            proc.set_enabled(control.enabled);
            if let Some(mode) = AecSuppressionMode::from_u8(control.suppression_mode) {
                proc.set_suppression_mode(mode);
            }
            proc.set_fixed_delay_ms(control.fixed_delay_ms);
        }
        Box::new(Self {
            #[cfg(feature = "aec3")]
            processor: aec_processor,
            enabled: aec_enabled_init,
            capture_ring: Box::new(FixedAudioRing::new()),
            render_ring: Box::new(FixedAudioRing::new()),
            output_ring: Box::new(FixedAudioRing::new()),
            capture_frame: [0.0; AEC_FRAME_SIZE],
            render_frame: [0.0; AEC_FRAME_SIZE],
            drain_scratch: [0.0; AEC_FRAME_SIZE],
            loopback_rx: None,
            loopback_cmd_rx: aec_loopback_cmd_rx,
            loopback_retire_tx: aec_loopback_retire_tx,
            aux_underruns: 0,
        })
    }
}

#[inline(never)]
fn build_voice_guard_boxed(
    shared: &Shared,
    sample_rate_hz: f64,
) -> (Box<VoiceGuard>, VoiceGuardControlState) {
    let mut voice_guard = Box::new(VoiceGuard::new(sample_rate_hz));
    let vg_snapshot = startup_control(
        shared.voice_guard.rt_control.snapshot(),
        VoiceGuardControlState::new,
        &shared.voice_guard.dirty,
        &shared.dsp.lock_contention_count,
    );
    apply_voice_guard_control(&mut voice_guard, &vg_snapshot);
    (voice_guard, vg_snapshot)
}

impl DspLoop {
    /// Allocate every buffer and bring every stage to its configured state.
    /// This is the setup half; nothing after it allocates.
    pub(super) fn new(setup: DspLoopSetup) -> Self {
        let DspLoopSetup {
            shared,
            sample_rate,
            input_sample_rate,
            output_sample_rate,
            input,
            input_dropped,
            output,
            monitor,
            recording,
            input_spectrum,
            #[cfg(feature = "vad")]
            vad_queue,
            input_resampler,
            output_resampler,
            suppressor,
            suppressor_control,
            suppressor_commands,
            suppressor_retire,
        } = setup;
        let sample_rate_hz = f64::from(sample_rate);
        let input_resampler_delay_samples = input_resampler
            .as_ref()
            .map(|resampler| {
                let half_chunk_engine = (RESAMPLER_CHUNK_SIZE as u64 / 2)
                    .saturating_mul(u64::from(sample_rate))
                    / u64::from(input_sample_rate.max(1));
                resampler.output_delay() as u64 + half_chunk_engine
            })
            .unwrap_or(0);
        let output_resampler_delay_samples = output_resampler
            .as_ref()
            .map(|resampler| {
                let half_chunk_output = (RESAMPLER_CHUNK_SIZE as u64 / 2)
                    .saturating_mul(u64::from(output_sample_rate))
                    / u64::from(sample_rate.max(1));
                resampler.output_delay() as u64 + half_chunk_output
            })
            .unwrap_or(0);

        let mut gate = NoiseGate::new(
            ranges::GATE_THRESHOLD_DEFAULT_DB,
            ranges::GATE_ATTACK_DEFAULT_MS,
            ranges::GATE_RELEASE_DEFAULT_MS,
            sample_rate_hz,
        );
        let gate_snapshot = startup_control(
            shared.gate.rt_control.snapshot(),
            GateControlState::new,
            &shared.gate.dirty,
            &shared.dsp.lock_contention_count,
        );
        #[cfg(feature = "vad")]
        {
            let vad_auto_gate =
                VadAutoGate::without_backend(sample_rate, gate_snapshot.vad_threshold);
            gate.set_vad_auto_gate(Some(vad_auto_gate));
        }
        let mut correction_eq = ParametricEQ::new(sample_rate_hz);
        let mut tone_eq = ParametricEQ::new(sample_rate_hz);
        let mut compressor = Compressor::default_voice(sample_rate_hz);
        let mut deesser = DeEsser::new(sample_rate_hz);
        let mut warmth = WarmthProcessor::new(sample_rate_hz);
        let mut limiter = Limiter::default_settings(sample_rate_hz);
        let (voice_guard, vg_snapshot) = build_voice_guard_boxed(&shared, sample_rate_hz);
        let aec_stage = AecStage::new_boxed(&shared, sample_rate);
        let mut suppressor_engine = suppressor;
        let output_ceiling_linear = Cell::new(10.0_f32.powf(limiter.ceiling_db() as f32 / 20.0));
        let limiter_lookahead_samples = AtomicU64::new(limiter.lookahead_samples() as u64);
        apply_gate_control(&mut gate, &gate_snapshot);
        shared
            .gate
            .effective_threshold_db
            .store(gate.effective_threshold_db().to_bits(), Ordering::Relaxed);
        #[cfg(feature = "vad")]
        {
            shared
                .gate
                .noise_floor_db
                .store(gate.noise_floor().to_bits(), Ordering::Relaxed);
            shared.vad.available.store(false, Ordering::Relaxed);
        }
        apply_suppressor_control(&mut suppressor_engine, &suppressor_control);
        suppressor_engine.set_voice_hold_enabled(
            shared
                .suppressor
                .df_voice_hold_enabled
                .load(Ordering::Acquire),
        );
        suppressor_engine.set_adaptive_ladder_enabled(
            shared
                .suppressor
                .df_adaptive_ladder_enabled
                .load(Ordering::Acquire),
        );
        update_backend_status_rt(
            &shared.suppressor.backend_available,
            &shared.suppressor.backend_failed,
            shared.dsp.rt_error_code.as_ref(),
            &suppressor_engine,
        );
        let eq_snapshot = startup_control(
            shared.eq.control.snapshot(),
            EqControlSnapshot::new,
            &shared.eq.dirty,
            &shared.dsp.lock_contention_count,
        );
        apply_eq_control(&mut correction_eq, &mut tone_eq, &eq_snapshot);
        let compressor_snapshot = startup_control(
            shared.compressor.rt_control.snapshot(),
            CompressorControlState::new,
            &shared.compressor.dirty,
            &shared.dsp.lock_contention_count,
        );
        apply_compressor_control(&mut compressor, &compressor_snapshot);
        // Start in the configured state; enable ramps are for live changes.
        compressor.finish_enable_transition();
        correction_eq.reset();
        tone_eq.reset();
        let deesser_snapshot = startup_control(
            shared.deesser.rt_control.snapshot(),
            DeesserControlState::new,
            &shared.deesser.dirty,
            &shared.dsp.lock_contention_count,
        );
        apply_deesser_control(&mut deesser, &deesser_snapshot);
        deesser.finish_enable_transition();
        let warmth_snapshot = startup_control(
            shared.warmth.rt_control.snapshot(),
            WarmthControlState::new,
            &shared.warmth.dirty,
            &shared.dsp.lock_contention_count,
        );
        warmth.set_parameters_immediate(
            warmth_snapshot.enabled,
            warmth_snapshot.drive_db,
            warmth_snapshot.character,
            warmth_snapshot.mix,
        );
        let limiter_snapshot = startup_control(
            shared.limiter.rt_control.snapshot(),
            LimiterControlState::new,
            &shared.limiter.dirty,
            &shared.dsp.lock_contention_count,
        );
        apply_limiter_control(&mut limiter, &limiter_snapshot);
        let limiter_ceiling_db =
            if limiter_snapshot.enabled || limiter_snapshot.careful_output_enabled {
                limiter.ceiling_db()
            } else {
                ranges::LIMITER_CEILING_MAX_DB
            };
        sync_compressor_limiter_ceiling(&mut compressor, limiter_ceiling_db);
        output_ceiling_linear.set(10.0_f32.powf(limiter.ceiling_db() as f32 / 20.0));

        // Keep the existing priority policy outside Windows and Linux (see run()).
        #[cfg(not(any(windows, target_os = "linux")))]
        if let Err(_e) = set_current_thread_priority(ThreadPriority::Max) {
            processor_debug_log!("Warning: Could not set audio thread priority: {:?}", _e);
        }

        // Jitter-buffer write control: keep output queue in a healthy range.
        let output_target_low_samples = duration_samples(output_sample_rate, OUTPUT_PRIME_MS);
        let output_target_high_samples =
            duration_samples(output_sample_rate, OUTPUT_TARGET_HIGH_MS);
        let output_target_center_samples =
            (output_target_low_samples + output_target_high_samples).div_ceil(2);
        let output_hard_backlog_samples =
            duration_samples(output_sample_rate, OUTPUT_HARD_BACKLOG_MS);
        let discontinuity_fade_samples = duration_samples(output_sample_rate, 6).max(1);
        let mut true_peak_limiter = TruePeakLimiter::default_settings(output_sample_rate as f32);
        apply_true_peak_limiter_control(&mut true_peak_limiter, &limiter_snapshot);
        let true_peak_lookahead_samples = true_peak_limiter.lookahead_samples() as u64;

        // Time-based EMA smoothing for metrics (200 ms time constant), scaled
        // dynamically per block via `smoothing_coeff_for_block`.
        let metric_alpha = 1.0 - smoothing_coeff_for_block(sample_rate as f32, TAU_MS, 480);

        let previous_path = select_processing_path(
            shared.mode.raw_monitor.load(Ordering::Acquire),
            shared.mode.bypass.load(Ordering::SeqCst),
        );
        // Raw monitor and Bypass leave the suppressor latency at 0; the Full
        // path would only store it after its first block, which the first
        // latency tick can precede.
        if previous_path == ProcessingPath::Full
            && shared.suppressor.enabled.load(Ordering::Acquire)
        {
            shared.suppressor.latency_samples.store(
                suppressor_engine.reported_latency_samples() as u32,
                Ordering::Relaxed,
            );
        }

        let short_queue = short_queue_for(
            cfg!(windows),
            input_resampler.is_some(),
            output_resampler.is_some(),
            output_sample_rate,
        );

        let now = Instant::now();
        let input_stage = InputStage {
            consumer: input,
            capture_dropped: input_dropped,
            observed_capture_drops: 0,
            backlog_limits: (
                duration_samples(input_sample_rate, 250),
                duration_samples(input_sample_rate, 20),
            ),
            raw: FixedAudioBuffer::new(),
            block: FixedAudioBuffer::new(),
            resampler_out: input_resampler
                .as_ref()
                .map(|r| vec![0.0_f64; r.output_frames_max().max(1)]),
            resample_queue: input_resampler
                .as_ref()
                .map(|_| Box::new(FixedAudioRing::new())),
            resampler: input_resampler,
            resampler_frame: [0.0; RESAMPLER_CHUNK_SIZE],
        };
        let output_stage = OutputStage {
            producer: output,
            monitor,
            monitor_was_suppressed: false,
            monitor_safety_scratch: FixedAudioBuffer::new(),
            queue_control_scratch: FixedAudioBuffer::new(),
            discontinuity_fade_scratch: FixedAudioBuffer::new(),
            safety_scratch: FixedAudioBuffer::new(),
            true_peak_detector: TruePeakDetector::new(),
            true_peak_limiter,
            drift_error_ema: 0.0,
            block_clock: 0,
            drift_ema_block: 0,
            drift_retimer: DriftRetimer::with_sample_rate(output_sample_rate as f32),
            discontinuity_fade_remaining: Cell::new(0),
            discontinuity_fade_samples,
            output_fade_remaining: 0,
            ceiling_linear: output_ceiling_linear,
            limiter_release_ms: Cell::new(limiter_snapshot.release_ms as f32),
            applied_limiter_release_ms: limiter_snapshot.release_ms as f32,
            limits: OutputWriteLimits {
                output_target_center_samples,
                output_hard_backlog_samples,
                output_cycle_reserve_samples: cfg!(target_os = "linux")
                    .then(|| duration_samples(output_sample_rate, OUTPUT_HARD_BACKLOG_RESERVE_MS)),
                discontinuity_fade_samples,
                max_catchup_ratio: OUTPUT_MAX_CATCHUP_RATIO,
                max_emergency_catchup_ratio: OUTPUT_MAX_EMERGENCY_CATCHUP_RATIO,
            },
            short_queue,
            resampler_out: output_resampler
                .as_ref()
                .map(|r| vec![0.0_f64; r.output_frames_max().max(1)]),
            resample_queue: output_resampler
                .as_ref()
                .map(|_| Box::new(FixedAudioRing::new())),
            resampler: output_resampler,
            resampler_frame: [0.0; RESAMPLER_CHUNK_SIZE],
            resampled_scratch: FixedAudioBuffer::new(),
        };
        let pipeline = Box::new(Pipeline {
            sample_rate,
            last_metric_alpha: metric_alpha,
            pre_filter_state: InputPreFilterState::new(sample_rate_hz),
            // Pre-filter at 80Hz to remove rumble before gate/suppressor stages.
            pre_filter: new_input_pre_filter(sample_rate_hz),
            adaptive_cleanup: AdaptiveInputCleanupState::new(sample_rate as f32),
            aec: aec_stage,
            voice_guard,
            vg_control: vg_snapshot,
            vg_dry_ring: Box::new(FixedAudioRing::new()),
            vg_dry_scratch: FixedAudioBuffer::new(),
            vg_dry_seeded_latency: 0,
            #[cfg(feature = "vad")]
            vg_speech_prob: 0.0,
            recording,
            input_spectrum,
            gate,
            gate_controls: FixedAudioBuffer::new(),
            suppressor: SuppressorStage {
                engine: suppressor_engine,
                commands: suppressor_commands,
                retired: suppressor_retire,
                deferred_retire: None,
                starvation: SuppressorStarvation::new(sample_rate),
                recovery_fade: SuppressorRecoveryFade::new(duration_samples(sample_rate, 6)),
                handed_over: false,
                output: FixedAudioBuffer::new(),
                non_finite_window_started_at: None,
                non_finite_window_count: 0,
            },
            chain: DownstreamChain {
                deesser,
                correction_eq,
                tone_eq,
                compressor,
                warmth,
                limiter,
                sample_rate,
            },
            // Metering state (IIR smoothing for RMS + BS.1770 K-weighted LUFS)
            meters: LevelMeters {
                input: MeterState::default(),
                output: MeterState::default(),
                output_lufs: KWeightShortTermMeter::new(sample_rate),
                coeff: smoothing_coeff_for_time_constant(sample_rate as f32, 100.0),
            },
            output: output_stage,
            limiter_lookahead_samples,
            previous_path,
            #[cfg(feature = "vad")]
            vad_queue,
            #[cfg(feature = "vad")]
            vad_source_sample_clock: 0,
            #[cfg(feature = "vad")]
            vad_was_skipped: false,
        });
        Self {
            shared,
            input: input_stage,
            pacing: Pacing {
                last_latency_update: now,
                last_input_smoothing: now,
                smoothed_input_len: 0.0,
                smoothed_output_queue_len: None,
                consecutive_idle_wakeups: 0,
                last_seen_input_callback_us: 0,
                measured_input_period_us: 0,
                input_resampler_delay_samples,
                output_resampler_delay_samples,
                output_sample_rate,
                true_peak_lookahead_samples,
                sample_rate,
            },
            pipeline,
        }
    }

    #[cfg(all(test, feature = "deepfilter"))]
    pub(super) fn drift_error_ema(&self) -> f32 {
        self.pipeline.output.drift_error_ema
    }

    /// Run until `running` is cleared. A panic is caught and reported
    /// (recovery state plus a restart request) instead of leaving a dead
    /// thread behind a running processor.
    pub(super) fn run(mut self) {
        let shared = Arc::clone(&self.shared);
        // Run the whole loop with denormals flushed to zero so tiny values
        // cannot stall the CPU.
        // SAFETY: `no_denormals` sets the FTZ/DAZ bits of this thread's FP
        // control register and restores them when the closure returns or
        // unwinds. Its own documentation calls this technically undefined
        // behaviour, because the compiler may assume the default FP
        // environment. The risk is confined to this thread; the loop does
        // not rely on exact results of denormal arithmetic.
        // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
        let dsp_loop = || unsafe { no_denormals::no_denormals(|| self.run_passes()) };
        run_guarded_dsp_loop(
            dsp_loop,
            &shared.stream.recovery_state,
            &shared.stream.restart_requested,
        );
    }
}

/// `run_bounded` for the RTKit promotion, with the request thread recording its
/// own answer in the scheduling-degraded diagnostic so a grant that arrives
/// after the timeout still clears it. The answer is recorded only while no
/// `stop` has happened since the call: a request from an earlier start can
/// finish during a later session and must not overwrite that session's value.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
fn run_bounded_promotion(
    timeout: Duration,
    shared: &Arc<Shared>,
    request: impl FnOnce() -> Result<(), String> + Send + 'static,
) -> Result<(), String> {
    let stop_epoch = shared.stream.stop_epoch.load(Ordering::Acquire);
    let shared = Arc::clone(shared);
    run_bounded(timeout, move || {
        let answer = request();
        if shared.stream.stop_epoch.load(Ordering::Acquire) == stop_epoch {
            shared
                .dsp
                .scheduling_degraded
                .store(answer.is_err(), Ordering::Relaxed);
        }
        answer
    })
}

#[cfg(target_os = "linux")]
impl DspLoop {
    /// Ask RTKit to make the DSP thread realtime. It runs on the DSP thread
    /// before the thread reports ready, so the D-Bus round trips finish before
    /// the streams start (cpal's streams are built inactive, so its own
    /// promotions come after this one), and `run_bounded` keeps a slow RTKit
    /// from failing the start. SIGXCPU is ignored first. A refusal, an
    /// unreachable RTKit, a timeout or a SIGXCPU that cannot be ignored leaves
    /// the thread at normal priority and sets the scheduling-degraded
    /// diagnostic, like a missing MMCSS task on Windows. Only the live DSP thread is promoted;
    /// offline loops built by `new` stay ordinary threads.
    ///
    /// RTKit grants realtime within RLIMIT_RTTIME, a process-wide budget. Ask
    /// for a second, which RTKit caps at its maximum (the budget PipeWire's own
    /// threads here already have), rather than one block, which would cut the
    /// budget for those threads too. audio_thread_priority lowers the limit
    /// before it asks and cannot raise the hard limit again, so a refusal
    /// leaves it lowered. That is harmless: the limit only applies to realtime
    /// threads, and each later promotion in this process (cpal's included) sets
    /// it again with the same RTKit maximum as the hard limit.
    ///
    /// The diagnostic reads degraded until RTKit answers, and the request
    /// thread itself records the answer (see `run_bounded_promotion`), so a
    /// grant that arrives after the timeout still clears it.
    pub(super) fn promote_to_realtime(&self) {
        let sample_rate = self.pacing.sample_rate;
        self.shared
            .dsp
            .scheduling_degraded
            .store(true, Ordering::Relaxed);
        let _ = ignore_sigxcpu()
            .map_err(|error| format!("could not ignore SIGXCPU: {error}"))
            .and_then(|()| {
                audio_thread_priority::get_current_thread_info().map_err(|error| error.to_string())
            })
            .and_then(|thread| {
                run_bounded_promotion(REALTIME_PROMOTION_TIMEOUT, &self.shared, move || {
                    audio_thread_priority::promote_thread_to_real_time(
                        thread,
                        sample_rate,
                        sample_rate,
                    )
                    .map(|_| ())
                    .map_err(|error| error.to_string())
                })
            })
            .inspect_err(|_e| {
                processor_debug_log!("Warning: RTKit realtime priority unavailable: {}", _e);
            });
    }
}

// RT_REGION_START: dsp_processing_loop
impl DspLoop {
    fn run_passes(&mut self) {
        // A realtime thread that runs the hard RLIMIT_RTTIME without blocking
        // is killed. An overloaded loop finds input on every pass and never
        // idles, so it still sleeps briefly well inside the limit.
        #[cfg(target_os = "linux")]
        let mut busy_since = Instant::now();
        while self.shared.stream.running.load(Ordering::SeqCst) {
            self.shared.dsp.wake_signal.prepare_wait();
            match self.pass() {
                Pass::Idle { sleep_us } => {
                    self.shared
                        .dsp
                        .wake_signal
                        .wait_timeout(Duration::from_micros(sleep_us));
                    #[cfg(target_os = "linux")]
                    {
                        busy_since = Instant::now();
                    }
                }
                #[cfg(target_os = "linux")]
                _ if busy_since.elapsed() >= realtime_busy_limit() => {
                    std::thread::sleep(Duration::from_millis(1));
                    busy_since = Instant::now();
                }
                _ => {}
            }
        }
    }

    /// One pass of the loop: housekeeping, then at most one block of input.
    pub(super) fn pass(&mut self) -> Pass {
        let shared = &*self.shared;
        // Publish latency on every pass, before any path branch or early
        // return, so Raw monitor, Bypass and idle wakeups all keep it current.
        let pass_now = Instant::now();
        self.pacing.publish_latency(
            shared,
            pass_now,
            self.pipeline
                .limiter_lookahead_samples
                .load(Ordering::Relaxed),
        );

        // Installs engines queued by set_noise_model / rebuild and applies a
        // pending suppressor control change. It runs at the top of every pass,
        // whether or not the suppressor is in use and whether or not input
        // arrived, so the bounded command queue cannot fill up behind a
        // disabled suppressor and make later switches fail.
        // `suppressor_in_use` is true only when this pass feeds the
        // suppressor; otherwise the swap is silent (no fade), as the output
        // carries no suppressor audio. A swap inside the 10 ms hand-over after
        // a switch-off drops what is left of it.
        let suppressor_in_use = shared.suppressor.enabled.load(Ordering::Acquire)
            && select_processing_path(
                shared.mode.raw_monitor.load(Ordering::Acquire),
                shared.mode.bypass.load(Ordering::SeqCst),
            ) == ProcessingPath::Full;
        self.pipeline
            .suppressor
            .install_pending(shared, suppressor_in_use, &self.pipeline.output);
        self.pipeline.aec.poll_loopback_consumer();
        self.pipeline.aec.apply_pending_control(shared);
        self.pipeline.poll_voice_guard_control(shared);

        // Record input buffer fill level (samples waiting to be processed)
        self.pacing
            .record_input_fill(shared, self.input.consumer.len() as u32, pass_now);

        let input_read = self.input.read_block();
        if input_read.discontinuity {
            shared
                .input
                .backlog_recovery_count
                .fetch_add(1, Ordering::Relaxed);
            shared
                .input
                .backlog_dropped_samples
                .fetch_add(input_read.discarded as u64, Ordering::Relaxed);
            store_rt_error(
                shared.dsp.rt_error_code.as_ref(),
                RtErrorCode::InputBacklogDropped,
            );
            reset_input_continuity(&mut self.input, &mut self.pipeline, shared);
        }
        let n_raw = input_read.samples;
        if n_raw == 0 {
            if suppressor_in_use {
                let harvested = self.pipeline.harvest_suppressor_output(shared);
                if harvested {
                    self.pacing.consecutive_idle_wakeups = 0;
                }
            }
            let has_pending_work =
                suppressor_in_use && self.pipeline.suppressor.engine.has_pending_work();
            return self.pacing.idle(shared, has_pending_work);
        }

        if self.input.stage_block(shared, n_raw) == 0 {
            let has_pending_work =
                suppressor_in_use && self.pipeline.suppressor.engine.has_pending_work();
            return self.pacing.idle(shared, has_pending_work);
        }
        self.pacing.consecutive_idle_wakeups = 0;

        if !self
            .pipeline
            .process_block(shared, self.input.block.as_mut_slice())
        {
            reset_input_continuity(&mut self.input, &mut self.pipeline, shared);
        }
        Pass::Busy
    }
}

/// An input discontinuity (capture gap, backlog drop, dropped chunk) leaves
/// the resampler, gate and suppressor out of step with the audio: clear them.
fn reset_input_continuity(input: &mut InputStage, pipeline: &mut Pipeline, shared: &Shared) {
    input.reset();
    pipeline.reset_after_input_gap(shared);
}

impl Pacing {
    fn publish_latency(&mut self, shared: &Shared, now: Instant, limiter_lookahead_samples: u64) {
        if now.duration_since(self.last_latency_update) < LATENCY_UPDATE_INTERVAL {
            return;
        }
        let elapsed_ms = now.duration_since(self.last_latency_update).as_secs_f32() * 1000.0;
        self.last_latency_update = now;
        let output_buffer_samples = advance_queue_fill_ema(
            &mut self.smoothed_output_queue_len,
            shared.output.buffer_len.load(Ordering::Relaxed),
            elapsed_ms,
        );
        let suppressor_latency_samples = if shared.suppressor.enabled.load(Ordering::Acquire) {
            shared.suppressor.latency_samples.load(Ordering::Relaxed) as u64
        } else {
            0
        };
        publish_reported_latency(
            &shared.dsp.latency_us,
            LatencyComponents {
                input_resampler_delay_samples: self.input_resampler_delay_samples,
                output_buffer_samples,
                // PipeWire's 2 stream cycles are accounted for on the device
                // side in `runtime_metrics.rs` so calibrated routes don't
                // double-count them.
                stream_delay_samples: 0,
                output_sample_rate: self.output_sample_rate,
                output_resampler_delay_samples: self.output_resampler_delay_samples,
                suppressor_latency_samples,
                limiter_lookahead_samples,
                true_peak_lookahead_samples: self.true_peak_lookahead_samples,
                processing_sample_rate: self.sample_rate,
            },
            select_processing_path(
                shared.mode.raw_monitor.load(Ordering::Acquire),
                shared.mode.bypass.load(Ordering::SeqCst),
            ),
        );
    }

    /// The input fill level advances by measured wall time on every loop pass.
    fn record_input_fill(&mut self, shared: &Shared, raw_input_len: u32, now: Instant) {
        shared
            .input
            .buffer_len
            .store(raw_input_len, Ordering::Relaxed);
        advance_time_ema(
            &mut self.smoothed_input_len,
            raw_input_len as f32,
            now.duration_since(self.last_input_smoothing).as_secs_f32() * 1000.0,
            TAU_MS,
        );
        self.last_input_smoothing = now;
        shared
            .input
            .smoothed_buffer_len
            .store(self.smoothed_input_len.round() as u32, Ordering::Relaxed);
    }

    /// No usable input: note the wakeup and choose how long to sleep.
    fn idle(&mut self, shared: &Shared, has_pending_work: bool) -> Pass {
        self.consecutive_idle_wakeups = self.consecutive_idle_wakeups.saturating_add(1);
        let last_input_callback = shared.input.callback_time_us.load(Ordering::Relaxed);
        if last_input_callback > 0 && last_input_callback > self.last_seen_input_callback_us {
            if self.last_seen_input_callback_us > 0 {
                let delta = last_input_callback.saturating_sub(self.last_seen_input_callback_us);
                if (500..=50_000).contains(&delta) {
                    self.measured_input_period_us = if self.measured_input_period_us == 0 {
                        delta
                    } else {
                        (self.measured_input_period_us * 7 + delta + 4) / 8
                    };
                }
            }
            self.last_seen_input_callback_us = last_input_callback;
        }
        let input_callback_age_us = if last_input_callback == 0 {
            u64::MAX
        } else {
            now_micros().saturating_sub(last_input_callback)
        };
        let idle_sleep_us = next_process_idle_sleep_us_with_prediction(
            self.consecutive_idle_wakeups,
            input_callback_age_us,
            has_pending_work,
            self.measured_input_period_us,
        );
        shared.dsp.idle_wakeup_count.fetch_add(1, Ordering::Relaxed);
        shared
            .dsp
            .idle_sleep_us
            .store(idle_sleep_us, Ordering::Relaxed);
        Pass::Idle {
            sleep_us: idle_sleep_us,
        }
    }
}

impl InputStage {
    fn read_block(&mut self) -> ContiguousInputRead {
        read_contiguous_input(
            &mut self.consumer,
            self.capture_dropped.as_ref(),
            &mut self.observed_capture_drops,
            self.raw.as_mut_capacity_slice(),
            self.backlog_limits,
        )
    }

    /// Turn the `n_raw` samples just read into an engine-rate block, resampling
    /// when the device rate differs. Returns the block length.
    fn stage_block(&mut self, shared: &Shared, n_raw: usize) -> usize {
        let Some(resampler) = self.resampler.as_mut() else {
            self.block.clear();
            let written = self
                .block
                .extend_from_slice(&self.raw.as_mut_capacity_slice()[..n_raw]);
            if written < n_raw {
                shared
                    .dsp
                    .rt_buffer_overflow_count
                    .fetch_add(1, Ordering::Relaxed);
                store_rt_error(
                    shared.dsp.rt_error_code.as_ref(),
                    RtErrorCode::FixedBufferOverflow,
                );
            }
            return written;
        };
        let Some(resample_queue) = self.resample_queue.as_mut() else {
            return 0;
        };
        self.block.clear();
        for &sample in self.raw.as_mut_capacity_slice()[..n_raw].iter() {
            if !resample_queue.push(sample as f64) {
                shared
                    .dsp
                    .rt_buffer_overflow_count
                    .fetch_add(1, Ordering::Relaxed);
                store_rt_error(
                    shared.dsp.rt_error_code.as_ref(),
                    RtErrorCode::FixedBufferOverflow,
                );
                break;
            }
        }

        let input_frames_needed = resampler.input_frames_next();
        while resample_queue.len() >= input_frames_needed
            && input_frames_needed <= self.resampler_frame.len()
        {
            let Some(outbuf) = self.resampler_out.as_mut() else {
                break;
            };
            if !has_resampler_output_capacity(&self.block, outbuf) {
                break;
            }
            let read = resample_queue.pop_into(&mut self.resampler_frame[..input_frames_needed]);
            if read != input_frames_needed {
                break;
            }
            let out_len = outbuf.len();
            let result = match (
                SequentialSlice::new(
                    &self.resampler_frame[..input_frames_needed],
                    1,
                    input_frames_needed,
                ),
                SequentialSlice::new_mut(&mut outbuf[..], 1, out_len),
            ) {
                (Ok(in_adapter), Ok(mut out_adapter)) => resampler
                    .process_into_buffer(&in_adapter, &mut out_adapter, None)
                    .ok(),
                _ => None,
            };
            match result {
                Some((_nbr_in, nbr_out)) => {
                    for &sample in outbuf.iter().take(nbr_out) {
                        if !self.block.push(sample as f32) {
                            shared
                                .dsp
                                .rt_buffer_overflow_count
                                .fetch_add(1, Ordering::Relaxed);
                            store_rt_error(
                                shared.dsp.rt_error_code.as_ref(),
                                RtErrorCode::FixedBufferOverflow,
                            );
                            break;
                        }
                    }
                }
                None => {
                    signal_input_resampler_failure(
                        shared.dsp.rt_error_code.as_ref(),
                        shared.stream.restart_requested.as_ref(),
                    );
                    resample_queue.clear();
                    self.block.clear();
                    break;
                }
            }
        }
        self.block.len()
    }

    /// Drop everything buffered ahead of the resampler.
    fn reset(&mut self) {
        if let Some(resample_queue) = self.resample_queue.as_mut() {
            resample_queue.clear();
        }
        if let Some(resampler) = self.resampler.as_mut() {
            resampler.reset();
        }
        if let Some(outbuf) = self.resampler_out.as_mut() {
            clear_resampler_output_samples(outbuf);
        }
    }
}

impl Pipeline {
    /// Process one engine-rate block in place and queue it for output. Returns
    /// false when the block overran the suppressor's input buffer; the caller
    /// then resets the input continuity.
    fn process_block(&mut self, shared: &Shared, buffer: &mut [f32]) -> bool {
        self.output.block_clock += 1;
        // Closest tap to the converter in every processing path: after channel
        // mix-down and any resampling, before sanitizing, the pre-filter and
        // cleanup.
        record_level_extremes(
            buffer,
            &shared.input.peak_hold,
            Some(&shared.input.full_scale_count),
        );
        // The input analyser shows the same signal, also in every path.
        enqueue_input_spectrum_block(
            &mut self.input_spectrum,
            buffer,
            &shared.input_spectrum.dropped_blocks,
        );

        // Start DSP timing
        let dsp_start = Instant::now();
        let processing_path = select_processing_path(
            shared.mode.raw_monitor.load(Ordering::Acquire),
            shared.mode.bypass.load(Ordering::SeqCst),
        );
        if processing_path != self.previous_path {
            self.switch_path(shared, processing_path);
        }

        apply_pending_limiter_control(
            &shared.limiter.dirty,
            &shared.limiter.rt_control,
            &mut self.chain.limiter,
            &mut self.chain.compressor,
            &self.output.limiter_release_ms,
            &self.output.ceiling_linear,
            &self.limiter_lookahead_samples,
            &shared.dsp.lock_contention_count,
        );

        if processing_path == ProcessingPath::RawMonitor {
            self.process_raw_monitor(shared, buffer, dsp_start);
            return true;
        }

        sanitize_and_clamp_input_inplace(
            buffer,
            &shared.input.clip_event_count,
            &shared.input.clip_peak_db,
        );
        let cleanup_mode =
            InputCleanupMode::from_u8(shared.input.cleanup_mode.load(Ordering::Acquire))
                .unwrap_or_default();
        let recording_active_now = shared.recording.active.load(Ordering::Relaxed);
        let raw_tap_before_cleanup = shared.recording.before_cleanup.load(Ordering::Relaxed);
        let adaptive_cleanup_enabled = processing_path == ProcessingPath::Full
            && cleanup_mode.is_enabled()
            && (!recording_active_now || raw_tap_before_cleanup);
        self.adaptive_cleanup.set_mode(cleanup_mode);
        if adaptive_cleanup_enabled {
            self.adaptive_cleanup.analyze_input(buffer);
        } else {
            self.adaptive_cleanup.reset_dynamic_state();
            publish_input_cleanup_bypassed(
                &shared.input.cleanup_hum_detected,
                &shared.input.cleanup_rumble_detected,
                &shared.input.cleanup_high_pass_hz,
            );
        }
        // An explicit pre-cleanup audition captures the sanitized microphone
        // samples before either the fixed DC/80 Hz pre-filter or adaptive
        // cleanup.
        if recording_active_now && raw_tap_before_cleanup {
            self.record_raw_tap(shared, buffer);
        }
        apply_input_pre_filter(
            buffer,
            &mut self.pre_filter_state,
            &mut self.pre_filter,
            !adaptive_cleanup_enabled,
        );

        // === RAW AUDIO RECORDING TAP (for calibration) ===
        // Capture audio AFTER pre-filter, BEFORE noise gate
        // This is the raw microphone response needed for EQ analysis
        if recording_active_now && !raw_tap_before_cleanup {
            self.record_raw_tap(shared, buffer);
        }
        // === END RECORDING TAP ===

        if adaptive_cleanup_enabled {
            self.adaptive_cleanup.process_block(buffer);
            publish_input_cleanup_diagnostics(
                &self.adaptive_cleanup,
                &shared.input.cleanup_hum_detected,
                &shared.input.cleanup_rumble_detected,
                &shared.input.cleanup_high_pass_hz,
            );
        }

        // Measure INPUT levels after fixed pre-filter and optional adaptive cleanup.
        self.meters.measure_input(shared, buffer);

        if processing_path == ProcessingPath::Bypass {
            self.process_bypass(shared, buffer, dsp_start);
            true
        } else {
            self.process_full(shared, buffer, dsp_start)
        }
    }

    fn record_raw_tap(&mut self, shared: &Shared, buffer: &[f32]) {
        record_raw_recording_block(
            buffer,
            self.sample_rate,
            &mut self.recording,
            &shared.recording.pos,
            &shared.recording.target,
            &shared.recording.level_db,
        );
    }

    /// Publish how long the block took, raw and smoothed.
    fn record_dsp_time(&mut self, shared: &Shared, dsp_start: Instant, block_len: usize) {
        let alpha = 1.0 - smoothing_coeff_for_block(self.sample_rate as f32, TAU_MS, block_len);
        self.last_metric_alpha = alpha;
        let raw_dsp_us = dsp_start.elapsed().as_micros() as u64;
        let prev_smoothed = shared.dsp.time_smoothed_us.load(Ordering::Relaxed);
        let smoothed = smooth_dsp_time(alpha, raw_dsp_us, prev_smoothed);
        shared.dsp.time_us.store(raw_dsp_us, Ordering::Relaxed);
        shared
            .dsp
            .time_smoothed_us
            .store(smoothed, Ordering::Relaxed);
    }

    /// The processing path changed (Raw monitor, Bypass or Full): every stage
    /// and meter restarts so nothing from the old path leaks into the new one.
    fn switch_path(&mut self, shared: &Shared, processing_path: ProcessingPath) {
        #[cfg(feature = "vad")]
        if self.previous_path == ProcessingPath::Full || processing_path == ProcessingPath::Full {
            // Mode switches never drop ring samples; mark VAD skipped so the
            // next Full block publishes an exact `resume_source_pos` + `resume_reset`
            // boundary instead of an overflow discontinuity that could flush fresh audio.
            self.vad_was_skipped = true;
        }
        #[cfg(feature = "vad")]
        shared.vad.available.store(false, Ordering::Release);
        self.pre_filter_state.reset();
        self.output.true_peak_limiter.reset();
        self.adaptive_cleanup.reset_dynamic_state();
        self.aec.reset(shared);
        self.voice_guard.reset();
        self.vg_dry_ring.clear();
        self.vg_dry_seeded_latency = 0;
        publish_input_cleanup_bypassed(
            &shared.input.cleanup_hum_detected,
            &shared.input.cleanup_rumble_detected,
            &shared.input.cleanup_high_pass_hz,
        );
        self.meters.restart();
        shared
            .gate
            .gain_meter
            .store(1.0_f32.to_bits(), Ordering::Relaxed);
        shared.clear_stage_meters();
        shared
            .limiter
            .gain_reduction_history_db
            .store(0.0_f32.to_bits(), Ordering::Relaxed);
        shared
            .output
            .true_peak_gain_reduction_history_db
            .store(0.0_f32.to_bits(), Ordering::Relaxed);
        shared.clear_suppressor_meters();
        self.output
            .discontinuity_fade_remaining
            .set(self.output.discontinuity_fade_samples);

        self.gate.reset_signal_state();
        if let Some(control) = rearm_unless_stable(
            shared.gate.rt_control.snapshot(),
            &shared.gate.dirty,
            &shared.dsp.lock_contention_count,
        ) {
            apply_gate_control(&mut self.gate, &control);
        }
        self.chain.correction_eq.reset();
        self.chain.tone_eq.reset();
        self.chain.compressor.reset();
        self.chain.deesser.reset();
        self.chain.warmth.reset();
        self.chain.limiter.reset();
        self.suppressor.engine.soft_reset();
        self.suppressor.starvation.restart();
        if processing_path == ProcessingPath::Full
            && shared.suppressor.enabled.load(Ordering::Acquire)
        {
            self.suppressor.restart_fade(&self.output);
        } else {
            self.suppressor.recovery_fade.restart(0);
        }
        update_backend_status_rt(
            &shared.suppressor.backend_available,
            &shared.suppressor.backend_failed,
            shared.dsp.rt_error_code.as_ref(),
            &self.suppressor.engine,
        );
        self.previous_path = processing_path;
    }

    /// Raw monitor: the sanitized input goes straight to the output writer.
    fn process_raw_monitor(&mut self, shared: &Shared, buffer: &mut [f32], dsp_start: Instant) {
        #[cfg(feature = "vad")]
        {
            shared.vad.inference_needed.store(false, Ordering::Release);
            self.vad_was_skipped = true;
        }
        sanitize_non_finite_inplace(buffer);
        self.adaptive_cleanup.reset_dynamic_state();
        self.aec.reset(shared);
        self.voice_guard.reset();
        self.vg_dry_ring.clear();
        self.vg_dry_seeded_latency = 0;
        publish_input_cleanup_bypassed(
            &shared.input.cleanup_hum_detected,
            &shared.input.cleanup_rumble_detected,
            &shared.input.cleanup_high_pass_hz,
        );

        self.meters.measure_input(shared, buffer);

        if shared.recording.active.load(Ordering::Relaxed) {
            self.record_raw_tap(shared, buffer);
        }

        self.meters.measure_output(shared, buffer);
        let decay_db = peak_decay_db_for_block(buffer.len(), self.sample_rate as f32);
        shared
            .gate
            .gain_meter
            .store(1.0_f32.to_bits(), Ordering::Relaxed);
        shared.clear_stage_meters();
        update_decaying_peak_db(0.0, &shared.limiter.gain_reduction_history_db, decay_db);
        update_decaying_peak_db(
            0.0,
            &shared.output.true_peak_gain_reduction_history_db,
            decay_db,
        );
        shared.clear_suppressor_meters();

        self.output
            .write_for_path(shared, buffer, ProcessingPath::RawMonitor, false);
        self.record_dsp_time(shared, dsp_start, buffer.len());
    }

    /// Bypass: measure output = input and send it directly.
    fn process_bypass(&mut self, shared: &Shared, buffer: &mut [f32], dsp_start: Instant) {
        #[cfg(feature = "vad")]
        {
            shared.vad.inference_needed.store(false, Ordering::Release);
            self.vad_was_skipped = true;
        }
        let decay_db = peak_decay_db_for_block(buffer.len(), self.sample_rate as f32);
        self.meters.measure_output(shared, buffer);
        shared.clear_stage_meters();
        update_decaying_peak_db(0.0, &shared.limiter.gain_reduction_history_db, decay_db);
        update_decaying_peak_db(
            0.0,
            &shared.output.true_peak_gain_reduction_history_db,
            decay_db,
        );
        shared.suppressor.buffer_len.store(0, Ordering::Relaxed);
        shared
            .suppressor
            .latency_samples
            .store(0, Ordering::Relaxed);

        self.output
            .write_for_path(shared, buffer, ProcessingPath::Bypass, false);
        self.record_dsp_time(shared, dsp_start, buffer.len());
    }

    /// Full chain: optional AEC3, gate, suppressor, optional VoiceGuard, then
    /// the downstream chain. Returns false when the suppressor's input buffer overflowed.
    fn process_full(&mut self, shared: &Shared, buffer: &mut [f32], dsp_start: Instant) -> bool {
        let input_len = buffer.len();
        if self.aec.enabled {
            self.aec.enqueue_and_process(shared, buffer);
            let mut ok = true;
            while !self.aec.output_ring.is_empty() {
                let n = self.aec.output_ring.pop_into(buffer);
                if n == 0 {
                    break;
                }
                if !self.process_full_after_aec(shared, &mut buffer[..n]) {
                    ok = false;
                    break;
                }
            }
            self.record_dsp_time(shared, dsp_start, input_len);
            ok
        } else {
            let ok = self.process_full_after_aec(shared, buffer);
            self.record_dsp_time(shared, dsp_start, input_len);
            ok
        }
    }

    /// Process one engine-rate block after optional AEC3 framing.
    fn process_full_after_aec(&mut self, shared: &Shared, buffer: &mut [f32]) -> bool {
        // Apply pending gate and compressor control updates before deciding
        // whether the Silero VAD worker is needed on this block.
        if shared.gate.enabled.load(Ordering::Acquire) {
            if let Some(control) = take_dirty(
                &shared.gate.dirty,
                || shared.gate.rt_control.snapshot(),
                &shared.dsp.lock_contention_count,
            ) {
                apply_gate_control(&mut self.gate, &control);
            }
        }
        if let Some(control) = take_dirty(
            &shared.compressor.dirty,
            || shared.compressor.rt_control.snapshot(),
            &shared.dsp.lock_contention_count,
        ) {
            apply_compressor_control(&mut self.chain.compressor, &control);
        }
        #[cfg(feature = "vad")]
        let vad_needed = (shared.gate.enabled.load(Ordering::Acquire)
            && self.gate.gate_mode() != crate::dsp::GateMode::ThresholdOnly)
            || (shared.compressor.enabled.load(Ordering::Acquire)
                && self.chain.compressor.auto_makeup_enabled())
            || ((shared.suppressor.enabled.load(Ordering::Acquire)
                || self.suppressor.engine.is_handing_over())
                && self.vg_control.speech_protection_enabled);
        #[cfg(feature = "vad")]
        shared
            .vad
            .inference_needed
            .store(vad_needed, Ordering::Release);
        #[cfg(feature = "vad")]
        if vad_needed {
            if self.vad_was_skipped {
                // Record the exact sample boundary of the first post-resume
                // sample before publishing `resume_reset` so the worker drains
                // only pre-pause audio and retains every post-resume block.
                shared
                    .vad
                    .resume_source_pos
                    .store(self.vad_source_sample_clock, Ordering::Release);
                shared.vad.resume_reset.fetch_add(1, Ordering::Release);
                self.vad_was_skipped = false;
            }
            let written = enqueue_vad_block(
                &mut self.vad_queue,
                buffer,
                &mut self.vad_source_sample_clock,
                &shared.vad.source_discontinuity,
            );
            // Keep the source clock on samples the worker can actually
            // consume. Dropped blocks are absent from this analysis timeline;
            // the wall-clock watchdog still invalidates results if the worker
            // stalls.
            if written < buffer.len() {
                shared
                    .dsp
                    .rt_buffer_overflow_count
                    .fetch_add(1, Ordering::Relaxed);
                store_rt_error(
                    shared.dsp.rt_error_code.as_ref(),
                    RtErrorCode::FixedBufferOverflow,
                );
            }
        } else {
            self.vad_was_skipped = true;
        }

        #[cfg(feature = "vad")]
        let vad_snapshot = if vad_needed {
            shared.vad.result().snapshot()
        } else {
            None
        };
        #[cfg(feature = "vad")]
        let vad_worker_available = vad_snapshot
            .and_then(|snapshot| {
                snapshot
                    .is_fresh(self.vad_source_sample_clock, now_micros(), self.sample_rate)
                    .then_some(snapshot.backend_available)
            })
            .unwrap_or(false);
        #[cfg(feature = "vad")]
        shared
            .vad
            .available
            .store(vad_worker_available, Ordering::Relaxed);
        #[cfg(feature = "vad")]
        let vad_latest_prob = if vad_worker_available {
            vad_snapshot
                .map(|snapshot| snapshot.probability)
                .unwrap_or(0.0)
        } else {
            0.0
        };
        #[cfg(feature = "vad")]
        {
            self.vg_speech_prob = vad_latest_prob;
        }
        let gate_controls = &mut self.gate_controls.as_mut_capacity_slice()[..buffer.len()];
        gate_controls.fill(GateControl::BYPASS);
        if shared.gate.enabled.load(Ordering::Acquire) {
            #[cfg(feature = "vad")]
            {
                let latest_prob = vad_snapshot
                    .map(|snapshot| snapshot.probability)
                    .unwrap_or(0.0);
                self.gate
                    .set_external_vad_probability(latest_prob, vad_worker_available);
            }
            self.gate
                .process_block_with_gate_control(buffer, gate_controls);
            shared.gate.gain_meter.store(
                self.gate.current_gain().clamp(0.0, 1.0).to_bits(),
                Ordering::Relaxed,
            );
            shared.gate.detector_db.store(
                self.gate.detector_level_db().clamp(-120.0, 0.0).to_bits(),
                Ordering::Relaxed,
            );
            shared.gate.effective_threshold_db.store(
                self.gate.effective_threshold_db().to_bits(),
                Ordering::Relaxed,
            );
            shared
                .gate
                .chatter_event_count
                .store(self.gate.chatter_event_count(), Ordering::Relaxed);
            shared
                .gate
                .auto_relax_active
                .store(self.gate.auto_relax_active(), Ordering::Relaxed);
            #[cfg(feature = "vad")]
            {
                let prob = self.gate.get_vad_probability();
                shared
                    .vad
                    .meter_probability
                    .store(prob.to_bits(), Ordering::Relaxed);
                shared
                    .gate
                    .noise_floor_db
                    .store(self.gate.noise_floor().to_bits(), Ordering::Relaxed);
                shared
                    .gate
                    .fused_score
                    .store(self.gate.fused_gate_score().to_bits(), Ordering::Relaxed);
            }
        } else {
            shared
                .gate
                .gain_meter
                .store(1.0_f32.to_bits(), Ordering::Relaxed);
            shared
                .gate
                .detector_db
                .store((-120.0_f32).to_bits(), Ordering::Relaxed);
            shared
                .gate
                .effective_threshold_db
                .store(f32::NAN.to_bits(), Ordering::Relaxed);
            shared
                .gate
                .auto_relax_active
                .store(false, Ordering::Relaxed);
        }

        // Stage 2: Noise Suppression (RNNoise or DeepFilterNet)
        let enabled = shared.suppressor.enabled.load(Ordering::Acquire);
        // The switch can be seen here before its control change is installed.
        if enabled != self.suppressor.engine.is_enabled() {
            self.suppressor.engine.set_enabled(enabled);
        }
        // A disabled engine that still owes audio is fed until it has handed
        // over to the live input.
        let handing_over = !enabled && self.suppressor.engine.is_handing_over();
        if enabled || handing_over {
            if shared
                .suppressor
                .reset_requested
                .swap(false, Ordering::AcqRel)
            {
                if enabled {
                    self.suppressor.engine.soft_reset();
                    self.suppressor.starvation.restart();
                    self.suppressor.restart_fade(&self.output);
                }
                update_backend_status_rt(
                    &shared.suppressor.backend_available,
                    &shared.suppressor.backend_failed,
                    shared.dsp.rt_error_code.as_ref(),
                    &self.suppressor.engine,
                );
            }
            // Always feed suppressor first so frame accumulation is correct.
            let voice_hold_enabled = shared
                .suppressor
                .df_voice_hold_enabled
                .load(Ordering::Relaxed);
            self.suppressor
                .engine
                .set_voice_hold_enabled(voice_hold_enabled);
            self.suppressor.engine.set_adaptive_ladder_enabled(
                shared
                    .suppressor
                    .df_adaptive_ladder_enabled
                    .load(Ordering::Relaxed),
            );
            if voice_hold_enabled && shared.gate.enabled.load(Ordering::Relaxed) {
                let speech_active = gate_controls.iter().any(|c| c.open);
                self.suppressor.engine.set_speech_active_hint(speech_active);
            } else {
                self.suppressor.engine.clear_speech_active_hint();
            }
            let accepted = self
                .suppressor
                .engine
                .push_controlled_samples(buffer, gate_controls);
            if accepted < buffer.len() {
                shared
                    .dsp
                    .rt_buffer_overflow_count
                    .fetch_add(1, Ordering::Relaxed);
                store_rt_error(
                    shared.dsp.rt_error_code.as_ref(),
                    RtErrorCode::FixedBufferOverflow,
                );
                return false;
            }
            self.suppressor.starvation.fed(accepted);
            if self.vg_control.speech_protection_enabled {
                self.seed_vg_dry_ring_if_needed();
                let _ = self.vg_dry_ring.push_slice(&buffer[..accepted]);
            }
            let _ = self.drain_suppressor(shared, accepted);
            self.suppressor.handed_over = handing_over && !self.suppressor.engine.is_handing_over();
        } else {
            // Suppressor disabled: clear buffer counter
            self.suppressor.starvation.restart();
            shared.suppressor.buffer_len.store(0, Ordering::Relaxed);
            shared
                .suppressor
                .latency_samples
                .store(0, Ordering::Relaxed);
            shared
                .suppressor
                .successful_inference_frames
                .store(0, Ordering::Relaxed);
            shared
                .suppressor
                .smoothed_buffer_len
                .store(0, Ordering::Relaxed);
            if shared
                .suppressor
                .reset_requested
                .swap(false, Ordering::AcqRel)
            {
                self.suppressor.engine.soft_reset();
                self.suppressor.recovery_fade.restart(0);
                // After a hand-over the output already follows the live input.
                if !self.suppressor.handed_over {
                    self.output
                        .discontinuity_fade_remaining
                        .set(self.output.discontinuity_fade_samples);
                }
                update_backend_status_rt(
                    &shared.suppressor.backend_available,
                    &shared.suppressor.backend_failed,
                    shared.dsp.rt_error_code.as_ref(),
                    &self.suppressor.engine,
                );
            }
            // Suppressor disabled: apply remaining stages directly
            if self.vg_control.click_ducking_enabled || self.vg_control.pop_guard_enabled {
                self.voice_guard.process_block_inplace(buffer);
                shared.voice_guard.click_reduction_db.store(
                    self.voice_guard.last_click_reduction_db().to_bits(),
                    Ordering::Relaxed,
                );
                shared.voice_guard.pop_hpf_hz.store(
                    self.voice_guard.last_pop_hpf_hz().to_bits(),
                    Ordering::Relaxed,
                );
                shared
                    .voice_guard
                    .speech_blend_ratio
                    .store(0.0_f32.to_bits(), Ordering::Relaxed);
            }
            self.chain.process(
                shared,
                buffer,
                #[cfg(feature = "vad")]
                &self.gate,
                #[cfg(feature = "vad")]
                self.vad_source_sample_clock,
            );

            // Measure OUTPUT levels
            self.meters.measure_output(shared, buffer);

            // Send to output
            self.output
                .write_for_path(shared, buffer, ProcessingPath::Full, false);
        }
        true
    }

    /// Let the suppressor engine finish what it can, publish its state and send
    /// the output it has down the chain; true if there was output. `accepted` is
    /// what this call fed it; an idle pass, which feeds nothing, passes 0.
    fn drain_suppressor(&mut self, shared: &Shared, accepted: usize) -> bool {
        self.suppressor.engine.process_frames();
        shared.suppressor.successful_inference_frames.store(
            self.suppressor.engine.successful_inference_frames(),
            Ordering::Relaxed,
        );
        shared.suppressor.df_voice_hold_restores.store(
            self.suppressor.engine.voice_hold_restore_count(),
            Ordering::Relaxed,
        );
        shared.suppressor.df_adaptive_tier.store(
            self.suppressor.engine.adaptive_ladder_tier(),
            Ordering::Relaxed,
        );
        shared.suppressor.df_adaptive_stepdowns.store(
            self.suppressor.engine.adaptive_stepdown_count(),
            Ordering::Relaxed,
        );
        update_backend_status_rt(
            &shared.suppressor.backend_available,
            &shared.suppressor.backend_failed,
            shared.dsp.rt_error_code.as_ref(),
            &self.suppressor.engine,
        );

        // Track suppressor internal buffer fill level after processing.
        let suppressor_buffered =
            self.suppressor.engine.pending_input() + self.suppressor.engine.available_samples();
        let suppressor_latency = self.suppressor.engine.reported_latency_samples();
        let raw_buffer = suppressor_buffered as u32;
        shared
            .suppressor
            .buffer_len
            .store(raw_buffer, Ordering::Relaxed);
        shared
            .suppressor
            .latency_samples
            .store(suppressor_latency as u32, Ordering::Relaxed);
        // The smoothing scales with the accepted block length.
        if accepted > 0 {
            let alpha = 1.0 - smoothing_coeff_for_block(self.sample_rate as f32, TAU_MS, accepted);
            let prev_smoothed = shared
                .suppressor
                .smoothed_buffer_len
                .load(Ordering::Relaxed);
            let smoothed = smooth_buffer(alpha, raw_buffer, prev_smoothed);
            shared
                .suppressor
                .smoothed_buffer_len
                .store(smoothed, Ordering::Relaxed);
        }

        let available = self.suppressor.engine.available_samples();
        if available > 0 {
            self.suppressor.starvation.restart();
            self.suppressor.output.clear();
            let count = available.min(self.suppressor.output.capacity());
            let _ = self.suppressor.output.set_len_zeroed(count);
            let processed = self
                .suppressor
                .engine
                .pop_samples_into(self.suppressor.output.as_mut_slice());
            let _ = self.suppressor.output.set_len_zeroed(processed);
            let output_slice = self.suppressor.output.as_mut_slice();

            if contain_non_finite(output_slice) {
                shared
                    .suppressor
                    .non_finite_count
                    .fetch_add(1, Ordering::Relaxed);
                store_suppressor_error(
                    shared.dsp.rt_error_code.as_ref(),
                    RtErrorCode::SuppressorNonFinite,
                );
                let now = Instant::now();
                match self.suppressor.non_finite_window_started_at {
                    Some(start)
                        if now.duration_since(start).as_millis() as u64
                            <= NON_FINITE_REBUILD_WINDOW_MS => {}
                    _ => {
                        self.suppressor.non_finite_window_started_at = Some(now);
                        self.suppressor.non_finite_window_count = 0;
                    }
                }
                self.suppressor.non_finite_window_count =
                    self.suppressor.non_finite_window_count.saturating_add(1);
                if self.suppressor.non_finite_window_count >= NON_FINITE_REBUILD_THRESHOLD {
                    shared
                        .stream
                        .restart_requested
                        .store(true, Ordering::Release);
                    self.suppressor.non_finite_window_started_at = None;
                    self.suppressor.non_finite_window_count = 0;
                }
                update_backend_status_rt(
                    &shared.suppressor.backend_available,
                    &shared.suppressor.backend_failed,
                    shared.dsp.rt_error_code.as_ref(),
                    &self.suppressor.engine,
                );
            }

            self.suppressor.recovery_fade.apply(output_slice);
            if self.vg_control.speech_protection_enabled {
                let dry_count = output_slice.len().min(self.vg_dry_ring.len());
                if dry_count > 0 {
                    self.vg_dry_scratch.clear();
                    let _ = self.vg_dry_scratch.set_len_zeroed(dry_count);
                    let popped = self
                        .vg_dry_ring
                        .pop_into(self.vg_dry_scratch.as_mut_slice());
                    #[cfg(feature = "vad")]
                    let speech_conf = if shared.vad.available.load(Ordering::Relaxed) {
                        if shared.gate.enabled.load(Ordering::Relaxed) {
                            f32::from_bits(shared.vad.meter_probability.load(Ordering::Relaxed))
                        } else {
                            self.vg_speech_prob
                        }
                    } else {
                        0.0
                    };
                    #[cfg(not(feature = "vad"))]
                    let speech_conf = 0.0_f32;
                    self.voice_guard.apply_speech_protection_blend(
                        &self.vg_dry_scratch.as_slice()[..popped],
                        &mut output_slice[..popped],
                        speech_conf,
                    );
                }
            }
            if self.vg_control.click_ducking_enabled || self.vg_control.pop_guard_enabled {
                self.voice_guard.process_block_inplace(output_slice);
            }
            if self.vg_control.any_enabled() {
                shared.voice_guard.click_reduction_db.store(
                    self.voice_guard.last_click_reduction_db().to_bits(),
                    Ordering::Relaxed,
                );
                shared.voice_guard.pop_hpf_hz.store(
                    self.voice_guard.last_pop_hpf_hz().to_bits(),
                    Ordering::Relaxed,
                );
                shared.voice_guard.speech_blend_ratio.store(
                    self.voice_guard.last_speech_blend_ratio().to_bits(),
                    Ordering::Relaxed,
                );
            }
            self.chain.process(
                shared,
                output_slice,
                #[cfg(feature = "vad")]
                &self.gate,
                #[cfg(feature = "vad")]
                self.vad_source_sample_clock,
            );

            // Measure OUTPUT levels
            self.meters.measure_output(shared, output_slice);

            // Send processed samples to output
            #[cfg(feature = "deepfilter")]
            let deepfilter_active = shared.suppressor.enabled.load(Ordering::Acquire)
                && matches!(
                    self.suppressor.engine.model_type(),
                    crate::dsp::noise_suppressor::NoiseModel::DeepFilterNet
                        | crate::dsp::noise_suppressor::NoiseModel::DeepFilterNetLL
                );
            #[cfg(not(feature = "deepfilter"))]
            let deepfilter_active = false;
            self.output.write_for_path(
                shared,
                output_slice,
                ProcessingPath::Full,
                deepfilter_active,
            );
            true
        } else {
            if accepted > 0
                && !shared.recording.active.load(Ordering::Relaxed)
                && self.suppressor.starvation.starved()
            {
                store_suppressor_error(
                    shared.dsp.rt_error_code.as_ref(),
                    RtErrorCode::SuppressorBackendFailed,
                );
                shared
                    .stream
                    .restart_requested
                    .store(true, Ordering::Release);
                self.suppressor.starvation.restart();
            }
            false
        }
    }

    /// An idle pass: collect what a suppressor worker has finished since the
    /// last block, so its frames do not wait for the next one. The work it does
    /// is part of that block's processing time. Returns true if samples were harvested.
    fn harvest_suppressor_output(&mut self, shared: &Shared) -> bool {
        if !self.suppressor.engine.has_pending_work() {
            return false;
        }
        let start = Instant::now();
        if self.drain_suppressor(shared, 0) {
            let extra_us = start.elapsed().as_micros() as u64;
            let raw = shared.dsp.time_us.load(Ordering::Relaxed);
            let smoothed = shared.dsp.time_smoothed_us.load(Ordering::Relaxed);
            shared
                .dsp
                .time_us
                .store(raw.saturating_add(extra_us), Ordering::Relaxed);
            shared.dsp.time_smoothed_us.store(
                smoothed.saturating_add((self.last_metric_alpha * extra_us as f32) as u64),
                Ordering::Relaxed,
            );
            true
        } else {
            false
        }
    }

    /// Restart everything that depends on contiguous input after a gap.
    fn reset_after_input_gap(&mut self, shared: &Shared) {
        self.aec.reset(shared);
        self.voice_guard.reset();
        self.vg_dry_ring.clear();
        self.vg_dry_seeded_latency = 0;
        shared
            .voice_guard
            .click_reduction_db
            .store(0.0_f32.to_bits(), Ordering::Relaxed);
        shared
            .voice_guard
            .pop_hpf_hz
            .store(0.0_f32.to_bits(), Ordering::Relaxed);
        shared
            .voice_guard
            .speech_blend_ratio
            .store(0.0_f32.to_bits(), Ordering::Relaxed);
        self.gate.reset_signal_state();
        self.chain.warmth.reset();
        self.suppressor.engine.soft_reset();
        self.suppressor.output.clear();
        shared.suppressor.buffer_len.store(0, Ordering::Relaxed);
        shared
            .suppressor
            .smoothed_buffer_len
            .store(0, Ordering::Relaxed);
        let suppressor_active_path = !shared.mode.raw_monitor.load(Ordering::Acquire)
            && !shared.mode.bypass.load(Ordering::SeqCst)
            && shared.suppressor.enabled.load(Ordering::Acquire);
        shared.suppressor.latency_samples.store(
            if suppressor_active_path {
                self.suppressor.engine.reported_latency_samples() as u32
            } else {
                0
            },
            Ordering::Relaxed,
        );
        shared.suppressor.successful_inference_frames.store(
            self.suppressor.engine.successful_inference_frames(),
            Ordering::Relaxed,
        );
        shared
            .gate
            .gain_meter
            .store(0.0_f32.to_bits(), Ordering::Relaxed);
        shared
            .gate
            .detector_db
            .store((-120.0_f32).to_bits(), Ordering::Relaxed);
        shared
            .gate
            .effective_threshold_db
            .store(f32::NAN.to_bits(), Ordering::Relaxed);
        shared
            .gate
            .auto_relax_active
            .store(false, Ordering::Relaxed);
        self.suppressor.starvation.restart();
        #[cfg(feature = "vad")]
        {
            shared
                .vad
                .source_discontinuity
                .fetch_add(1, Ordering::Release);
            shared.vad.available.store(false, Ordering::Release);
        }
        if !shared.mode.raw_monitor.load(Ordering::Acquire)
            && !shared.mode.bypass.load(Ordering::SeqCst)
            && shared.suppressor.enabled.load(Ordering::Acquire)
        {
            self.suppressor.restart_fade(&self.output);
        } else {
            self.suppressor.recovery_fade.restart(0);
            if !shared.mode.raw_monitor.load(Ordering::Acquire) {
                self.output
                    .discontinuity_fade_remaining
                    .set(self.output.discontinuity_fade_samples);
            }
        }
    }
    fn poll_voice_guard_control(&mut self, shared: &Shared) {
        if let Some(control) = take_dirty(
            &shared.voice_guard.dirty,
            || shared.voice_guard.rt_control.snapshot(),
            &shared.dsp.lock_contention_count,
        ) {
            let prev_speech = self.vg_control.speech_protection_enabled;
            self.vg_control = control;
            apply_voice_guard_control(&mut self.voice_guard, &control);
            if !control.any_enabled() {
                self.vg_dry_ring.clear();
                self.vg_dry_seeded_latency = 0;
                shared
                    .voice_guard
                    .click_reduction_db
                    .store(0.0_f32.to_bits(), Ordering::Relaxed);
                shared
                    .voice_guard
                    .pop_hpf_hz
                    .store(0.0_f32.to_bits(), Ordering::Relaxed);
                shared
                    .voice_guard
                    .speech_blend_ratio
                    .store(0.0_f32.to_bits(), Ordering::Relaxed);
            } else if control.speech_protection_enabled && !prev_speech {
                self.vg_dry_ring.clear();
                self.vg_dry_seeded_latency = 0;
                self.seed_vg_dry_ring_if_needed();
            }
        }
    }

    fn seed_vg_dry_ring_if_needed(&mut self) {
        let target_latency = self
            .suppressor
            .engine
            .latency_samples()
            .min(self.vg_dry_ring.capacity() / 2);
        if self.vg_dry_seeded_latency == target_latency && !self.vg_dry_ring.is_empty() {
            return;
        }
        self.vg_dry_ring.clear();
        for _ in 0..target_latency {
            let _ = self.vg_dry_ring.push(0.0);
        }
        self.vg_dry_seeded_latency = target_latency;
    }
}

impl AecStage {
    fn poll_loopback_consumer(&mut self) {
        let Some(cmd_rx) = self.loopback_cmd_rx.as_mut() else {
            return;
        };
        while let Some(next_consumer) = cmd_rx.try_pop() {
            if let Some(prev) = self.loopback_rx.take() {
                if let Some(retire_tx) = self.loopback_retire_tx.as_mut() {
                    let _ = retire_tx.try_push(prev);
                }
            }
            self.loopback_rx = next_consumer;
            self.render_ring.clear();
        }
    }

    fn apply_pending_control(&mut self, shared: &Shared) {
        if let Some(control) = take_dirty(
            &shared.aec.dirty,
            || shared.aec.rt_control.snapshot(),
            &shared.dsp.lock_contention_count,
        ) {
            let was_enabled = self.enabled;
            self.enabled = control.enabled;
            #[cfg(feature = "aec3")]
            if let Some(proc) = self.processor.as_mut() {
                proc.set_enabled(control.enabled);
                if let Some(mode) = AecSuppressionMode::from_u8(control.suppression_mode) {
                    proc.set_suppression_mode(mode);
                }
                proc.set_fixed_delay_ms(control.fixed_delay_ms);
            }
            if was_enabled != control.enabled {
                self.reset(shared);
            }
        }
    }

    fn reset(&mut self, shared: &Shared) {
        self.capture_ring.clear();
        self.render_ring.clear();
        self.output_ring.clear();
        #[cfg(feature = "aec3")]
        if let Some(proc) = self.processor.as_mut() {
            proc.reset();
        }
        shared.aec.active.store(false, Ordering::Relaxed);
        shared
            .aec
            .erle_db
            .store(0.0_f32.to_bits(), Ordering::Relaxed);
        shared
            .aec
            .delay_ms
            .store(0.0_f32.to_bits(), Ordering::Relaxed);
    }

    fn enqueue_and_process(&mut self, shared: &Shared, input: &[f32]) {
        if let Some(rx) = self.loopback_rx.as_mut() {
            while self.render_ring.remaining() > 0 {
                let want = self.render_ring.remaining().min(self.drain_scratch.len());
                let read = rx.read(&mut self.drain_scratch[..want]);
                if read == 0 {
                    break;
                }
                let _ = self.render_ring.push_slice(&self.drain_scratch[..read]);
            }
        }
        // Gentle drift catch-up: cap render backlog at 4 frames (40 ms).
        let max_render_samples = AEC_FRAME_SIZE * RT_AEC_MAX_RENDER_FRAMES;
        while self.render_ring.len() > max_render_samples {
            let discard =
                (self.render_ring.len() - max_render_samples).min(self.drain_scratch.len());
            if self
                .render_ring
                .pop_into(&mut self.drain_scratch[..discard])
                == 0
            {
                break;
            }
        }

        let _ = self.capture_ring.push_slice(input);
        while self.capture_ring.len() >= AEC_FRAME_SIZE
            && self.output_ring.remaining() >= AEC_FRAME_SIZE
        {
            let _ = self.capture_ring.pop_into(&mut self.capture_frame);
            let has_render = self.render_ring.len() >= AEC_FRAME_SIZE;
            if has_render {
                let _ = self.render_ring.pop_into(&mut self.render_frame);
            } else {
                self.aux_underruns = self.aux_underruns.saturating_add(1);
                shared
                    .aec
                    .aux_underruns
                    .store(self.aux_underruns, Ordering::Relaxed);
            }
            #[cfg(feature = "aec3")]
            if let Some(proc) = self.processor.as_mut() {
                if has_render {
                    proc.analyze_render_frame(&self.render_frame);
                }
                let metrics = proc.process_capture_frame(&mut self.capture_frame, has_render);
                shared.aec.active.store(metrics.active, Ordering::Relaxed);
                shared
                    .aec
                    .erle_db
                    .store(metrics.erle_db.to_bits(), Ordering::Relaxed);
                shared
                    .aec
                    .delay_ms
                    .store(metrics.delay_ms.to_bits(), Ordering::Relaxed);
            } else {
                shared.aec.active.store(false, Ordering::Relaxed);
                shared
                    .aec
                    .erle_db
                    .store(0.0_f32.to_bits(), Ordering::Relaxed);
                shared
                    .aec
                    .delay_ms
                    .store(0.0_f32.to_bits(), Ordering::Relaxed);
            }
            #[cfg(not(feature = "aec3"))]
            {
                shared.aec.active.store(false, Ordering::Relaxed);
                shared
                    .aec
                    .erle_db
                    .store(0.0_f32.to_bits(), Ordering::Relaxed);
                shared
                    .aec
                    .delay_ms
                    .store(0.0_f32.to_bits(), Ordering::Relaxed);
            }
            let _ = self.output_ring.push_slice(&self.capture_frame);
        }
    }
}

impl SuppressorStage {
    /// Fade the suppressor back in after a reset or an engine swap.
    fn restart_fade(&mut self, output: &OutputStage) {
        self.recovery_fade.restart_for_suppressor(
            &self.engine,
            &output.discontinuity_fade_remaining,
            output.discontinuity_fade_samples,
        );
    }

    /// Install engines queued by `set_noise_model` / rebuild and apply a
    /// pending suppressor control change. `in_use` is true only when this pass
    /// feeds the suppressor; otherwise the swap is silent (no fade).
    fn install_pending(&mut self, shared: &Shared, in_use: bool, output: &OutputStage) {
        if let Some(retired) = self.deferred_retire.take() {
            if let Err(retired) = self.retired.try_push(retired) {
                self.deferred_retire = Some(retired);
            }
        }

        if let Some(control) = take_dirty(
            &shared.suppressor.dirty,
            || shared.suppressor.rt_control.snapshot(),
            &shared.dsp.lock_contention_count,
        ) {
            while self.deferred_retire.is_none() && !self.retired.is_full() {
                let candidate_matches = match self.commands.iter().next() {
                    Some(candidate) => candidate.model_type() == control.model,
                    None => break,
                };
                let Some(mut candidate) = self.commands.try_pop() else {
                    break;
                };
                // A retired engine is dropped later, on the control thread:
                // its background work ends now rather than then.
                if !candidate_matches {
                    candidate.retire();
                }

                if candidate_matches {
                    let mut retired = std::mem::replace(&mut self.engine, candidate);
                    retired.retire();
                    shared
                        .suppressor
                        .engine_model
                        .store(self.engine.model_type() as u8, Ordering::Release);
                    self.engine.soft_reset();
                    self.starvation.restart();
                    if in_use {
                        self.restart_fade(output);
                    }
                    if let Err(retired) = self.retired.try_push(retired) {
                        self.deferred_retire = Some(retired);
                        shared
                            .dsp
                            .rt_buffer_overflow_count
                            .fetch_add(1, Ordering::Relaxed);
                        store_rt_error(
                            shared.dsp.rt_error_code.as_ref(),
                            RtErrorCode::FixedBufferOverflow,
                        );
                        break;
                    }
                } else if let Err(candidate) = self.retired.try_push(candidate) {
                    self.deferred_retire = Some(candidate);
                    shared
                        .dsp
                        .rt_buffer_overflow_count
                        .fetch_add(1, Ordering::Relaxed);
                    store_rt_error(
                        shared.dsp.rt_error_code.as_ref(),
                        RtErrorCode::FixedBufferOverflow,
                    );
                    break;
                }
            }
            if self.engine.model_type() == control.model {
                apply_suppressor_control(&mut self.engine, &control);
                self.engine.set_voice_hold_enabled(
                    shared
                        .suppressor
                        .df_voice_hold_enabled
                        .load(Ordering::Acquire),
                );
                self.engine.set_adaptive_ladder_enabled(
                    shared
                        .suppressor
                        .df_adaptive_ladder_enabled
                        .load(Ordering::Acquire),
                );
                update_backend_status_rt(
                    &shared.suppressor.backend_available,
                    &shared.suppressor.backend_failed,
                    shared.dsp.rt_error_code.as_ref(),
                    &self.engine,
                );
            } else {
                shared.suppressor.dirty.store(true, Ordering::Release);
            }
        }
    }
}

// RT_REGION_END: dsp_processing_loop

// RT_REGION_START: dsp_level_meter
impl LevelMeters {
    fn restart(&mut self) {
        self.input = MeterState::default();
        self.output = MeterState::default();
        self.output_lufs.reset();
    }

    fn measure_input(&mut self, shared: &Shared, buffer: &[f32]) {
        let stats = update_meter_block_stats(buffer, &mut self.input, self.coeff);
        shared
            .input
            .peak
            .store(stats.peak_db.to_bits(), Ordering::Relaxed);
        shared
            .input
            .rms
            .store(stats.rms_db.to_bits(), Ordering::Relaxed);
        shared
            .input
            .crest_factor_db
            .store(stats.crest_factor_db.to_bits(), Ordering::Relaxed);
    }

    /// The OUT tap: before the final true-peak limiter and clamp.
    fn measure_output(&mut self, shared: &Shared, buffer: &[f32]) {
        let stats = update_meter_block_stats(buffer, &mut self.output, self.coeff);
        record_level_extremes(buffer, &shared.output.pre_limiter_peak_hold, None);
        shared
            .output
            .peak
            .store(stats.peak_db.to_bits(), Ordering::Relaxed);
        shared
            .output
            .rms
            .store(stats.rms_db.to_bits(), Ordering::Relaxed);
        shared
            .output
            .crest_factor_db
            .store(stats.crest_factor_db.to_bits(), Ordering::Relaxed);

        let loudness = self.output_lufs.process_block(buffer);
        shared
            .output
            .short_term_lufs
            .store(loudness.to_bits(), Ordering::Relaxed);
    }
}

// RT_REGION_END: dsp_level_meter

// RT_REGION_START: dsp_downstream_chain
impl DownstreamChain {
    /// De-esser, EQ layers, compressor, warmth, and limiter, in place. Pending control
    /// changes are applied first; a non-finite result is contained and the
    /// stateful stages are cleared.
    fn process(
        &mut self,
        shared: &Shared,
        buffer: &mut [f32],
        #[cfg(feature = "vad")] gate: &NoiseGate,
        #[cfg(feature = "vad")] vad_source_sample_clock: u64,
    ) {
        if let Some(control) = take_dirty(
            &shared.deesser.dirty,
            || shared.deesser.rt_control.snapshot(),
            &shared.dsp.lock_contention_count,
        ) {
            apply_deesser_control(&mut self.deesser, &control);
        }
        if let Some(eq_snapshot) = take_dirty(
            &shared.eq.dirty,
            || shared.eq.control.snapshot(),
            &shared.dsp.lock_contention_count,
        ) {
            apply_eq_control(&mut self.correction_eq, &mut self.tone_eq, &eq_snapshot);
        }
        if let Some(control) = take_dirty(
            &shared.compressor.dirty,
            || shared.compressor.rt_control.snapshot(),
            &shared.dsp.lock_contention_count,
        ) {
            apply_compressor_control(&mut self.compressor, &control);
        }
        if let Some(control) = take_dirty(
            &shared.warmth.dirty,
            || shared.warmth.rt_control.snapshot(),
            &shared.dsp.lock_contention_count,
        ) {
            apply_warmth_control(&mut self.warmth, &control);
        }

        // The de-esser and compressor own their enable ramps; keep processing
        // until a disable has faded out. Limiter always runs (disabled means
        // unity gain through the same delay, so toggling never shifts time).
        let deesser_active = self.deesser.is_active();
        let compressor_active = self.compressor.is_active();
        let limiter_feedback_db = if compressor_active {
            let true_peak_pressure = f32::from_bits(
                shared
                    .output
                    .true_peak_gain_reduction_db
                    .load(Ordering::Relaxed),
            ) as f64;
            Some(
                self.limiter
                    .current_gain_reduction()
                    .abs()
                    .max(true_peak_pressure),
            )
        } else {
            None
        };
        #[cfg(feature = "vad")]
        let compressor_activity = if compressor_active {
            let vad_snapshot = shared.vad.result().snapshot();
            let now_us = now_micros();
            let (vad_probability, vad_reliability) = vad_snapshot.map_or((0.0, 0.0), |snapshot| {
                let wall_age_us = if snapshot.last_update_us > 0 {
                    now_us.saturating_sub(snapshot.last_update_us)
                } else {
                    u64::MAX
                };
                let source_age_us = if snapshot.last_update_us > 0 {
                    vad_source_sample_clock
                        .saturating_sub(snapshot.source_sample_end)
                        .saturating_mul(1_000_000)
                        / u64::from(self.sample_rate.max(1))
                } else {
                    u64::MAX
                };
                // Source age reflects audio actually waiting
                // behind the worker; wall age remains a
                // watchdog for a stalled callback or worker.
                let age_us = source_age_us.max(wall_age_us);
                let reliability =
                    if snapshot.backend_available && age_us <= VAD_PROBABILITY_STALE_US {
                        let freshness = if age_us <= VAD_PROBABILITY_STALE_US / 2 {
                            1.0
                        } else {
                            1.0 - (age_us - VAD_PROBABILITY_STALE_US / 2) as f64
                                / (VAD_PROBABILITY_STALE_US / 2) as f64
                        };
                        let t = freshness.clamp(0.0, 1.0);
                        t * t * (3.0 - 2.0 * t)
                    } else {
                        0.0
                    };
                (f64::from(snapshot.probability), reliability)
            });
            let gate_is_enabled = shared.gate.enabled.load(Ordering::Acquire);
            Some(AutoMakeupActivityInput {
                vad_probability,
                vad_reliability,
                noise_floor_db: if gate_is_enabled {
                    gate.noise_floor() as f64
                } else {
                    -60.0
                },
                live_noise_reliability: if gate_is_enabled {
                    gate.noise_floor_reliability() as f64
                } else {
                    0.0
                },
            })
        } else {
            None
        };
        #[cfg(not(feature = "vad"))]
        let compressor_activity = None;

        process_downstream_stages(
            DownstreamStages {
                deesser: &mut self.deesser,
                correction_eq: &mut self.correction_eq,
                tone_eq: &mut self.tone_eq,
                compressor: &mut self.compressor,
                warmth: &mut self.warmth,
                limiter: &mut self.limiter,
            },
            DownstreamStageConfig {
                deesser_active,
                compressor_active,
                limiter_enabled: true,
                limiter_feedback_db,
                compressor_activity,
            },
            buffer,
            |_| {},
        );

        if deesser_active {
            shared.deesser.gain_reduction.store(
                self.deesser.current_gain_reduction_db().to_bits(),
                Ordering::Relaxed,
            );
            shared.deesser.detector_confidence.store(
                self.deesser.detector_confidence().to_bits(),
                Ordering::Relaxed,
            );
        } else {
            shared
                .deesser
                .gain_reduction
                .store(0.0_f32.to_bits(), Ordering::Relaxed);
            shared
                .deesser
                .detector_confidence
                .store(0.0_f32.to_bits(), Ordering::Relaxed);
        }

        let eq_dynamic_gains = self.tone_eq.dynamic_gains_db();
        for (slot, gain_db) in shared.eq.dynamic_gains_db.iter().zip(eq_dynamic_gains) {
            slot.store(gain_db.to_bits(), Ordering::Relaxed);
        }

        if compressor_active {
            shared.compressor.gain_reduction.store(
                (self.compressor.block_peak_gain_reduction() as f32).to_bits(),
                Ordering::Relaxed,
            );
            let current_release = self.compressor.current_release_time();
            shared
                .compressor
                .current_release_ms
                .store(release_ms_to_tenth_ms(current_release), Ordering::Relaxed);
            shared
                .compressor
                .current_lufs
                .store(self.compressor.current_lufs().to_bits(), Ordering::Relaxed);
            shared.compressor.current_makeup_gain.store(
                self.compressor.current_makeup_gain().to_bits(),
                Ordering::Relaxed,
            );
            shared
                .compressor
                .auto_makeup_error
                .store(self.compressor.auto_makeup_error_code(), Ordering::Relaxed);
        } else {
            shared
                .compressor
                .gain_reduction
                .store(0.0_f32.to_bits(), Ordering::Relaxed);
            shared
                .compressor
                .current_release_ms
                .store(COMPRESSOR_DEFAULT_RELEASE_TENTH_MS, Ordering::Relaxed);
            shared
                .compressor
                .current_lufs
                .store((-100.0_f64).to_bits(), Ordering::Relaxed);
            shared
                .compressor
                .current_makeup_gain
                .store(0.0_f64.to_bits(), Ordering::Relaxed);
            shared
                .compressor
                .auto_makeup_error
                .store(0, Ordering::Relaxed);
        }

        // Read the peak every block so a disabled limiter's release
        // tail is not published when limiting is turned back on.
        let limiter_peak_gr = self.limiter.peak_gain_reduction_and_reset() as f32;
        let decay_sr = self.sample_rate as f32;
        let limiter_decay_db = peak_decay_db_for_block(buffer.len(), decay_sr);
        if shared.limiter.enabled.load(Ordering::Acquire) {
            shared.limiter.gain_reduction_db.store(
                (self.limiter.current_gain_reduction().abs() as f32).to_bits(),
                Ordering::Relaxed,
            );
            shared
                .limiter
                .peak_gain_reduction_db
                .store(limiter_peak_gr.to_bits(), Ordering::Relaxed);
            update_decaying_peak_db(
                limiter_peak_gr,
                &shared.limiter.gain_reduction_history_db,
                limiter_decay_db,
            );
        } else {
            shared
                .limiter
                .gain_reduction_db
                .store(0.0_f32.to_bits(), Ordering::Relaxed);
            shared
                .limiter
                .peak_gain_reduction_db
                .store(0.0_f32.to_bits(), Ordering::Relaxed);
            update_decaying_peak_db(
                0.0,
                &shared.limiter.gain_reduction_history_db,
                limiter_decay_db,
            );
        }

        // One non-finite sample would poison the meters and latch in the
        // filter state of the de-esser and EQs, muting the stream for good,
        // and in the compressor's envelopes, which then never reduce gain
        // again. Count it, zero it and clear those stages; the compressor
        // clears only its detector and keeps its makeup state. The
        // limiter recovers on its own.
        if contain_non_finite(buffer) {
            shared
                .dsp
                .downstream_non_finite_count
                .fetch_add(1, Ordering::Relaxed);
            self.deesser.reset();
            self.correction_eq.reset();
            self.tone_eq.reset();
            self.compressor.reset_detector_state();
            self.warmth.reset();
        }
    }
}

// RT_REGION_END: dsp_downstream_chain

// RT_REGION_START: dsp_output_writer
impl OutputStage {
    /// Queue `samples` for the output device, resampling to the device rate
    /// when it differs from the engine rate.
    fn write_for_path(
        &mut self,
        shared: &Shared,
        samples: &[f32],
        path: ProcessingPath,
        deepfilter_active: bool,
    ) {
        if samples.is_empty() {
            return;
        }
        // Tap headphone monitoring at the 48 kHz engine rate before
        // output resampling, drift retiming, and the 2.0 ms TruePeakLimiter.
        sanitize_monitor_samples(
            samples,
            &mut self.monitor_safety_scratch,
            &shared.dsp.rt_buffer_overflow_count,
            shared.dsp.rt_error_code.as_ref(),
        );
        write_monitor_tap(
            &mut self.monitor,
            &mut self.monitor_was_suppressed,
            shared,
            self.monitor_safety_scratch.as_slice(),
        );

        let clean_path = uses_clean_write_path(path);
        let skip_true_peak_limiter = path != ProcessingPath::Full;
        let requested_release_ms = self.limiter_release_ms.get();
        if requested_release_ms != self.applied_limiter_release_ms {
            self.true_peak_limiter.set_release_ms(requested_release_ms);
            self.applied_limiter_release_ms = requested_release_ms;
        }
        // The drift estimate is a smoothed queue-level error that steers the
        // retiming of what is written. It advances once per input block, as it
        // did when every block wrote once; a later write of the same block
        // retimes with the estimate it would reach, and leaves it where it was.
        let advance_drift = !clean_path && self.drift_ema_block != self.block_clock;
        if advance_drift {
            self.drift_ema_block = self.block_clock;
        }
        let saved_integral = self.drift_retimer.integral_ratio;
        let mut tentative_drift = self.drift_error_ema;
        let drift_error_ema = if advance_drift {
            &mut self.drift_error_ema
        } else {
            &mut tentative_drift
        };
        let next_fade_remaining = {
            let mut writer = OutputWriteContext {
                output_producer: &mut self.producer,
                output_queue_control_scratch: &mut self.queue_control_scratch,
                discontinuity_fade_scratch: &mut self.discontinuity_fade_scratch,
                output_safety_scratch: &mut self.safety_scratch,
                true_peak_detector: &mut self.true_peak_detector,
                true_peak_limiter: &mut self.true_peak_limiter,
                drift_error_ema,
                drift_retimer: &mut self.drift_retimer,
                discontinuity_fade_remaining: &self.discontinuity_fade_remaining,
                output_fade_remaining: self.output_fade_remaining,
                limiter_enabled: &shared.limiter.enabled,
                output_ceiling_linear: &self.ceiling_linear,
                counters: OutputWriteCounters::new(shared),
                limits: active_queue_limits_for_mode(
                    self.limits,
                    self.short_queue,
                    shared
                        .output
                        .sustained_callback_frames
                        .load(Ordering::Relaxed) as usize,
                    shared.dsp.scheduling_degraded.load(Ordering::Relaxed),
                    deepfilter_active,
                ),
            };
            if let (Some(output_resampler), Some(resample_queue)) =
                (self.resampler.as_mut(), self.resample_queue.as_mut())
            {
                for &sample in samples {
                    if !resample_queue.push(sample as f64) {
                        shared
                            .dsp
                            .rt_buffer_overflow_count
                            .fetch_add(1, Ordering::Relaxed);
                        store_rt_error(
                            shared.dsp.rt_error_code.as_ref(),
                            RtErrorCode::FixedBufferOverflow,
                        );
                        break;
                    }
                }

                loop {
                    self.resampled_scratch.clear();
                    let input_frames_needed = output_resampler.input_frames_next();
                    while resample_queue.len() >= input_frames_needed
                        && input_frames_needed <= self.resampler_frame.len()
                    {
                        let Some(outbuf) = self.resampler_out.as_mut() else {
                            break;
                        };
                        if !has_resampler_output_capacity(&self.resampled_scratch, outbuf) {
                            break;
                        }
                        let read = resample_queue
                            .pop_into(&mut self.resampler_frame[..input_frames_needed]);
                        if read != input_frames_needed {
                            break;
                        }
                        let out_len = outbuf.len();
                        let result = match (
                            SequentialSlice::new(
                                &self.resampler_frame[..input_frames_needed],
                                1,
                                input_frames_needed,
                            ),
                            SequentialSlice::new_mut(&mut outbuf[..], 1, out_len),
                        ) {
                            (Ok(in_adapter), Ok(mut out_adapter)) => output_resampler
                                .process_into_buffer(&in_adapter, &mut out_adapter, None)
                                .ok(),
                            _ => None,
                        };
                        match result {
                            Some((_nbr_in, nbr_out)) => {
                                for &sample in outbuf.iter().take(nbr_out) {
                                    if !self.resampled_scratch.push(sample as f32) {
                                        shared
                                            .dsp
                                            .rt_buffer_overflow_count
                                            .fetch_add(1, Ordering::Relaxed);
                                        store_rt_error(
                                            shared.dsp.rt_error_code.as_ref(),
                                            RtErrorCode::FixedBufferOverflow,
                                        );
                                        break;
                                    }
                                }
                            }
                            None => {
                                // The dropped chunk is a hole in the output;
                                // count it and rebuild the stream like the
                                // input side does.
                                shared
                                    .output
                                    .resampler_error_count
                                    .fetch_add(1, Ordering::Relaxed);
                                shared
                                    .stream
                                    .restart_requested
                                    .store(true, Ordering::Release);
                                resample_queue.clear();
                                break;
                            }
                        }
                    }

                    if !writer.write_chunk_with_limiter(
                        self.resampled_scratch.as_slice(),
                        clean_path,
                        skip_true_peak_limiter,
                    ) {
                        break;
                    }
                    if resample_queue.len() < input_frames_needed {
                        break;
                    }
                }
            } else {
                writer.write_chunk_with_limiter(samples, clean_path, skip_true_peak_limiter);
            }
            writer.output_fade_remaining
        };
        if !advance_drift && !clean_path {
            self.drift_retimer.integral_ratio = saved_integral;
        }
        self.output_fade_remaining = next_fade_remaining;
    }
}

#[inline]
fn sanitize_monitor_samples<const CAPACITY: usize>(
    samples: &[f32],
    scratch: &mut FixedAudioBuffer<f32, CAPACITY>,
    overflow_count: &AtomicU64,
    rt_error_code: &AtomicU32,
) {
    scratch.clear();
    let written = scratch.extend_from_slice(samples);
    if written < samples.len() {
        overflow_count.fetch_add(1, Ordering::Relaxed);
        store_rt_error(rt_error_code, RtErrorCode::FixedBufferOverflow);
    }
    for sample in scratch.as_mut_slice() {
        *sample = if sample.is_finite() {
            sample.clamp(-1.0, 1.0)
        } else {
            0.0
        };
    }
}

#[inline]
fn write_monitor_tap(
    monitor: &mut AudioProducer,
    was_suppressed: &mut bool,
    shared: &Shared,
    chunk: &[f32],
) {
    let monitor_active = shared.monitor.enabled.load(Ordering::Acquire)
        && !shared.output.muted.load(Ordering::Relaxed)
        && !shared.recording.active.load(Ordering::Relaxed);
    if monitor_active {
        if *was_suppressed {
            shared.monitor.flush_epoch.fetch_add(1, Ordering::Release);
            *was_suppressed = false;
        }
        let dropped = chunk.len() - monitor.write(chunk);
        if dropped > 0 {
            shared
                .monitor
                .dropped_samples
                .fetch_add(dropped as u64, Ordering::Relaxed);
        }
    } else if !*was_suppressed {
        shared.monitor.flush_epoch.fetch_add(1, Ordering::Release);
        *was_suppressed = true;
    }
}
// RT_REGION_END: dsp_output_writer

/// Exponential smoothing of a per-block `u64` metric.
fn smooth_dsp_time(alpha: f32, raw_us: u64, prev_smoothed: u64) -> u64 {
    let raw_f = raw_us as f32;
    let prev_f = prev_smoothed as f32;
    (alpha * raw_f + (1.0 - alpha) * prev_f) as u64
}

/// Exponential smoothing of a per-block `u32` metric.
fn smooth_buffer(alpha: f32, raw: u32, prev_smoothed: u32) -> u32 {
    let raw_f = raw as f32;
    let prev_f = prev_smoothed as f32;
    (alpha * raw_f + (1.0 - alpha) * prev_f) as u32
}

// RT_REGION_START: dsp_input_spectrum_tap
/// Queue a block for the input analyser. It takes the samples read-only, so
/// the audio path cannot change; a block that does not fit is dropped whole
/// and counted, never waited for.
#[inline]
pub(super) fn enqueue_input_spectrum_block(
    producer: &mut AudioProducer,
    samples: &[f32],
    dropped_blocks: &AtomicU64,
) {
    if producer.free_len() < samples.len() {
        dropped_blocks.fetch_add(1, Ordering::Relaxed);
        return;
    }
    producer.write(samples);
}
// RT_REGION_END: dsp_input_spectrum_tap

/// Queue a block for the VAD worker. A block that does not fit is dropped
/// whole and the gap published, so the model never sees a bridged hole.
#[cfg(feature = "vad")]
#[inline]
pub(super) fn enqueue_vad_block(
    producer: &mut AudioProducer,
    samples: &[f32],
    source_sample_clock: &mut u64,
    source_discontinuity: &AtomicU64,
) -> usize {
    // A partial write would make the next accepted sample look contiguous
    // to Silero even though the dropped tail is a source gap. Drop the
    // whole block and publish the boundary before any later write.
    let queue_would_overflow = producer.free_len() < samples.len();
    if queue_would_overflow {
        source_discontinuity.fetch_add(1, Ordering::Release);
        return 0;
    }

    let written = producer.write(samples);
    *source_sample_clock = source_sample_clock.saturating_add(written as u64);
    if written < samples.len() {
        // The free-space check is conservative; preserve the marker if a
        // short write is reported despite sufficient space.
        source_discontinuity.fetch_add(1, Ordering::Release);
    }
    written
}

#[cfg(test)]
mod input_continuity_tests {
    use super::*;
    use crate::audio::buffer::AudioRingBuffer;
    use crate::audio::processor::resampling::build_sinc_resampler;

    #[test]
    fn capture_gap_discards_only_observed_queue_and_invalidates_block() {
        let (mut producer, mut consumer) = AudioRingBuffer::new(8).split();
        let drops = producer.dropped_counter();
        producer.write(&[1.0; 10]);
        let mut observed = 0;
        let mut scratch = [0.0; 3];
        let read =
            read_contiguous_input(&mut consumer, &drops, &mut observed, &mut scratch, (8, 4));
        assert_eq!(read.samples, 0);
        assert_eq!(read.discarded, 8);
        assert!(read.discontinuity);
        assert_eq!(observed, 2);
        assert_eq!(drops.load(Ordering::Relaxed), 2);
        producer.write(&[2.0; 2]);
        let next =
            read_contiguous_input(&mut consumer, &drops, &mut observed, &mut scratch, (8, 4));
        assert_eq!(next.samples, 2);
        assert_eq!(scratch[..2], [2.0; 2]);
        assert!(!next.discontinuity);
    }

    #[test]
    fn capture_gap_during_read_cannot_join_partial_frames() {
        let (mut producer, mut consumer) = AudioRingBuffer::new(8).split();
        let drops = producer.dropped_counter();
        producer.write(&[1.0; 6]);
        let mut observed = 0;
        let mut scratch = [0.0; 3];
        INPUT_DROP_AFTER_READ.with(|flag| flag.set(true));
        let read =
            read_contiguous_input(&mut consumer, &drops, &mut observed, &mut scratch, (8, 4));
        assert_eq!(read.samples, 0);
        assert_eq!(read.discarded, 3);
        assert!(read.discontinuity);
        assert_eq!(observed, 0, "new gap remains pending for a bounded drain");
        let next =
            read_contiguous_input(&mut consumer, &drops, &mut observed, &mut scratch, (8, 4));
        assert_eq!(next.samples, 0);
        assert_eq!(next.discarded, 3);
        assert!(next.discontinuity);
        assert_eq!(observed, 1);
    }

    #[test]
    fn capture_gap_during_drain_is_not_acknowledged_as_recovered() {
        let (mut producer, mut consumer) = AudioRingBuffer::new(8).split();
        let drops = producer.dropped_counter();
        producer.write(&[1.0; 10]);
        let mut observed = 0;
        let mut scratch = [0.0; 3];
        INPUT_DROP_DURING_DRAIN.with(|flag| flag.set(true));
        let read =
            read_contiguous_input(&mut consumer, &drops, &mut observed, &mut scratch, (8, 4));
        assert_eq!(read.samples, 0);
        assert_eq!(read.discarded, 8);
        assert_eq!(observed, 2);
        assert_eq!(drops.load(Ordering::Relaxed), 3);
        producer.write(&[2.0; 2]);
        let next =
            read_contiguous_input(&mut consumer, &drops, &mut observed, &mut scratch, (8, 4));
        assert_eq!(next.samples, 0);
        assert_eq!(next.discarded, 2);
        assert!(next.discontinuity);
        assert_eq!(observed, 3);
    }

    #[test]
    fn backlog_drop_is_bounded_and_empty_input_is_not_a_gap() {
        let (mut producer, mut consumer) = AudioRingBuffer::new(16).split();
        let drops = producer.dropped_counter();
        producer.write(&[1.0; 12]);
        let mut observed = 0;
        let mut scratch = [0.0; 2];
        let read =
            read_contiguous_input(&mut consumer, &drops, &mut observed, &mut scratch, (10, 4));
        assert_eq!(read.discarded, 8);
        assert_eq!(read.samples, 2);
        assert_eq!(consumer.len(), 2);
        assert!(read.discontinuity);
        consumer.read(&mut scratch);
        let empty =
            read_contiguous_input(&mut consumer, &drops, &mut observed, &mut scratch, (10, 4));
        assert_eq!(empty.samples, 0);
        assert!(!empty.discontinuity);
        assert_eq!(empty.discarded, 0);
    }

    #[test]
    fn input_gap_resampler_and_gate_reset_are_allocation_free() {
        let mut resampler = build_sinc_resampler(44_100, 48_000, RESAMPLER_CHUNK_SIZE).unwrap();
        let out_cap = resampler.output_frames_max().max(1);
        let mut output = vec![0.0_f64; out_cap];
        let warm_in = [0.25_f64; RESAMPLER_CHUNK_SIZE];
        let warm_adapter = SequentialSlice::new(&warm_in[..], 1, RESAMPLER_CHUNK_SIZE).unwrap();
        let mut warm_out = SequentialSlice::new_mut(&mut output[..], 1, out_cap).unwrap();
        resampler
            .process_into_buffer(&warm_adapter, &mut warm_out, None)
            .unwrap();
        let mut gate = NoiseGate::new(-40.0, 10.0, 100.0, 48_000.0);
        #[cfg(feature = "vad")]
        gate.set_vad_auto_gate(Some(VadAutoGate::without_backend(48_000, 0.5)));
        let mut audio = [0.1; 480];
        gate.process_block_inplace(&mut audio);
        let zero_in = [0.0_f64; RESAMPLER_CHUNK_SIZE];
        crate::test_alloc::assert_no_allocations("input gap resampler and gate reset", || {
            resampler.reset();
            gate.reset_signal_state();
            audio.fill(0.0);
            gate.process_block_inplace(&mut audio);
            let in_adapter = SequentialSlice::new(&zero_in[..], 1, RESAMPLER_CHUNK_SIZE).unwrap();
            let mut out_adapter = SequentialSlice::new_mut(&mut output[..], 1, out_cap).unwrap();
            let (_, written) = resampler
                .process_into_buffer(&in_adapter, &mut out_adapter, None)
                .unwrap();
            assert!(output[..written].iter().all(|sample| *sample == 0.0));
            assert!(audio.iter().all(|sample| *sample == 0.0));
        });
    }
}

#[cfg(test)]
mod realtime_tests {
    use super::*;
    use std::sync::mpsc;

    /// Time out a promotion whose answer is held back, then let the answer
    /// arrive after `after_timeout` ran, and wait for the request thread.
    fn late_promotion_answer(
        shared: &Arc<Shared>,
        answer: Result<(), String>,
        after_timeout: impl FnOnce(),
    ) {
        let (release_tx, release_rx) = mpsc::channel::<()>();
        let error = run_bounded_promotion(Duration::from_millis(50), shared, move || {
            let _ = release_rx.recv();
            answer
        })
        .unwrap_err();
        assert!(error.contains("did not answer"), "{error}");
        after_timeout();
        release_tx.send(()).unwrap();
        // The request thread holds its own `Arc` until it has recorded the
        // answer, so a count of one means it is done.
        let deadline = std::time::Instant::now() + Duration::from_secs(5);
        while Arc::strong_count(shared) > 1 {
            assert!(std::time::Instant::now() < deadline, "request thread hung");
            std::thread::sleep(Duration::from_millis(1));
        }
    }

    #[test]
    fn a_late_promotion_grant_clears_the_degraded_flag_of_the_same_start() {
        let shared = Arc::new(Shared::new(48_000));
        shared
            .dsp
            .scheduling_degraded
            .store(true, Ordering::Relaxed);
        late_promotion_answer(&shared, Ok(()), || {
            assert!(shared.dsp.scheduling_degraded.load(Ordering::Relaxed));
        });
        assert!(!shared.dsp.scheduling_degraded.load(Ordering::Relaxed));

        late_promotion_answer(&shared, Err("refused".to_string()), || {});
        assert!(shared.dsp.scheduling_degraded.load(Ordering::Relaxed));
    }

    #[test]
    fn a_promotion_answer_from_an_earlier_start_leaves_the_flag_alone() {
        let shared = Arc::new(Shared::new(48_000));
        shared
            .dsp
            .scheduling_degraded
            .store(true, Ordering::Relaxed);
        late_promotion_answer(&shared, Ok(()), || {
            // Stop, then a later start pre-sets the diagnostic.
            shared.stream.stop_epoch.fetch_add(1, Ordering::AcqRel);
            shared
                .dsp
                .scheduling_degraded
                .store(true, Ordering::Relaxed);
        });
        assert!(shared.dsp.scheduling_degraded.load(Ordering::Relaxed));

        shared
            .dsp
            .scheduling_degraded
            .store(false, Ordering::Relaxed);
        late_promotion_answer(&shared, Err("refused".to_string()), || {
            shared.stream.stop_epoch.fetch_add(1, Ordering::AcqRel);
        });
        assert!(!shared.dsp.scheduling_degraded.load(Ordering::Relaxed));
    }

    #[test]
    fn a_full_monitor_ring_counts_the_samples_it_drops() {
        let shared = Shared::new(48_000);
        shared.monitor.enabled.store(true, Ordering::Release);
        let (mut producer, _consumer) = crate::audio::buffer::AudioRingBuffer::new(8).split();
        let mut was_suppressed = false;

        write_monitor_tap(&mut producer, &mut was_suppressed, &shared, &[0.5; 6]);
        assert_eq!(shared.monitor.dropped_samples.load(Ordering::Relaxed), 0);
        write_monitor_tap(&mut producer, &mut was_suppressed, &shared, &[0.5; 6]);
        assert_eq!(shared.monitor.dropped_samples.load(Ordering::Relaxed), 4);
    }

    #[test]
    fn sanitize_monitor_samples_replaces_non_finite_clamps_and_does_not_allocate() {
        let mut scratch: FixedAudioBuffer<f32, 8> = FixedAudioBuffer::new();
        let overflow_count = AtomicU64::new(0);
        let rt_error_code = AtomicU32::new(RtErrorCode::None as u32);
        let input = [
            0.25,
            -0.5,
            2.5,
            -3.0,
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
        ];

        crate::test_alloc::assert_no_allocations("sanitize monitor samples", || {
            sanitize_monitor_samples(&input, &mut scratch, &overflow_count, &rt_error_code);
        });

        assert_eq!(scratch.as_slice(), &[0.25, -0.5, 1.0, -1.0, 0.0, 0.0, 0.0]);
        assert_eq!(overflow_count.load(Ordering::Relaxed), 0);
        assert_eq!(
            rt_error_code.load(Ordering::Relaxed),
            RtErrorCode::None as u32
        );

        let oversized = [0.5; 10];
        sanitize_monitor_samples(&oversized, &mut scratch, &overflow_count, &rt_error_code);
        assert_eq!(scratch.len(), 8);
        assert_eq!(overflow_count.load(Ordering::Relaxed), 1);
        assert_eq!(
            rt_error_code.load(Ordering::Relaxed),
            RtErrorCode::FixedBufferOverflow as u32
        );
    }

    #[test]
    fn write_for_path_taps_monitor_pre_resampler_and_pre_true_peak_limiter() {
        let shared = Shared::new(48_000);
        shared.monitor.enabled.store(true, Ordering::Release);
        let (output_producer, output_consumer) =
            crate::audio::buffer::AudioRingBuffer::new(4096).split();
        let (monitor_producer, mut monitor_consumer) =
            crate::audio::buffer::AudioRingBuffer::new(4096).split();
        let resampler = crate::audio::processor::resampling::build_sinc_resampler(
            48_000,
            44_100,
            RESAMPLER_CHUNK_SIZE,
        )
        .unwrap();
        let resampler_out = vec![0.0_f64; resampler.output_frames_max().max(1)];
        let mut stage = OutputStage {
            producer: output_producer,
            monitor: monitor_producer,
            monitor_was_suppressed: false,
            monitor_safety_scratch: FixedAudioBuffer::new(),
            queue_control_scratch: FixedAudioBuffer::new(),
            discontinuity_fade_scratch: FixedAudioBuffer::new(),
            safety_scratch: FixedAudioBuffer::new(),
            true_peak_detector: TruePeakDetector::new(),
            true_peak_limiter: TruePeakLimiter::default_settings(44_100.0),
            drift_error_ema: 0.0,
            block_clock: 1,
            drift_ema_block: 0,
            drift_retimer: DriftRetimer::with_sample_rate(44_100.0),
            discontinuity_fade_remaining: Cell::new(0),
            discontinuity_fade_samples: 265,
            output_fade_remaining: 0,
            ceiling_linear: Cell::new(1.0),
            limiter_release_ms: Cell::new(50.0),
            applied_limiter_release_ms: 50.0,
            limits: OutputWriteLimits {
                output_target_center_samples: 144,
                output_hard_backlog_samples: 1152,
                output_cycle_reserve_samples: None,
                discontinuity_fade_samples: 265,
                max_catchup_ratio: OUTPUT_MAX_CATCHUP_RATIO,
                max_emergency_catchup_ratio: OUTPUT_MAX_EMERGENCY_CATCHUP_RATIO,
            },
            short_queue: None,
            resampler: Some(resampler),
            resampler_out: Some(resampler_out),
            resample_queue: Some(Box::new(FixedAudioRing::new())),
            resampler_frame: [0.0; RESAMPLER_CHUNK_SIZE],
            resampled_scratch: FixedAudioBuffer::new(),
        };

        // Shorter than RESAMPLER_CHUNK_SIZE (128) and TruePeakLimiter lookahead (96):
        // primary output receives nothing yet, while monitor receives the sanitized
        // 48 kHz impulse immediately with zero delay.
        let mut block = [0.0_f32; 48];
        block[0] = 2.0;
        block[1] = f32::NAN;
        block[2] = -0.5;
        stage.write_for_path(&shared, &block, ProcessingPath::Full, false);

        assert_eq!(output_consumer.len(), 0);
        assert_eq!(monitor_consumer.len(), block.len());
        let mut received = [0.0_f32; 48];
        assert_eq!(monitor_consumer.read(&mut received), 48);
        assert_eq!(received[0], 1.0);
        assert_eq!(received[1], 0.0);
        assert_eq!(received[2], -0.5);
        assert!(received[3..].iter().all(|&sample| sample == 0.0));
    }

    #[test]
    fn k_weighted_short_term_lufs_matches_bs1770_response_without_allocating() {
        let measure = |sample_rate: u32, freq_hz: f64, amplitude: f32| {
            let mut meter = KWeightShortTermMeter::new(sample_rate);
            let total = sample_rate as usize * 4;
            let block_len = (sample_rate / 100) as usize;
            let mut last = -120.0_f32;
            let buf: Vec<f32> = (0..total)
                .map(|n| {
                    amplitude
                        * (std::f64::consts::TAU * freq_hz * n as f64 / f64::from(sample_rate))
                            .sin() as f32
                })
                .collect();
            crate::test_alloc::assert_no_allocations("k-weight lufs", || {
                for chunk in buf.chunks(block_len) {
                    last = meter.process_block(chunk);
                }
            });
            last
        };

        let silence = measure(48_000, 1_000.0, 0.0);
        assert_eq!(silence, -120.0);

        // Full-scale sine RMS is -3.01 dBFS; BS.1770 K-weighting at 1 kHz gives ~ -3.01 LUFS.
        let one_khz = measure(48_000, 1_000.0, 1.0);
        assert!((one_khz - (-3.01)).abs() < 0.2, "1 kHz LUFS = {one_khz}");

        // High-shelf (+4 dB) lifts 4 kHz above 1 kHz; RLB high-pass attenuates 40 Hz.
        let four_khz = measure(48_000, 4_000.0, 1.0);
        let forty_hz = measure(48_000, 40.0, 1.0);
        assert!(four_khz > one_khz + 2.5, "4k={four_khz} 1k={one_khz}");
        assert!(forty_hz < one_khz - 2.0, "40={forty_hz} 1k={one_khz}");

        // Scales cleanly across sample rates.
        let one_khz_96k = measure(96_000, 1_000.0, 1.0);
        assert!(
            (one_khz_96k - one_khz).abs() < 0.2,
            "96k={one_khz_96k} 48k={one_khz}"
        );
    }
}
