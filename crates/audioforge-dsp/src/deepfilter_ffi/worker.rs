//! Worker thread that runs DeepFilterNet inference for the live DSP loop.
//!
//! The loop must neither run the model nor wait for it. It offers whole frames
//! to this worker through one bounded queue and collects the results from a
//! second; both are allocated before the worker starts, and the loop only
//! pushes, pops and counts. The worker polls its queue with a short sleep, as
//! the VAD worker does, so the loop never has to wake it. It answers every
//! frame in order, so the loop pairs results with frames by position alone.

use super::{DeepFilterFFI, DeepFilterProcessError, DEEPFILTER_FRAME_SIZE};
use crate::ring::{AudioConsumer, AudioProducer, AudioRingBuffer};
use crate::wake_signal::WakeSignal;
use std::path::{Path, PathBuf};
#[cfg(target_os = "linux")]
use std::sync::atomic::AtomicU32;
use std::sync::atomic::{AtomicBool, AtomicU32 as TransitAtomicU32, AtomicU64, AtomicU8, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

/// Frames the worker may owe the loop at once (10 ms each): enough for one pass
/// to offer the longest device period the opt-in fixed buffer allows (8192
/// samples, 17 frames and a part that the remainder of the pass before completes
/// to 18). It is also the most latency a slow worker can add. Frames beyond it
/// wait in the processor's input queue.
pub(super) const WORKER_QUEUE_FRAMES: usize = 8192_usize.div_ceil(DEEPFILTER_FRAME_SIZE);
const QUEUE_SAMPLES: usize = WORKER_QUEUE_FRAMES * DEEPFILTER_FRAME_SIZE;
/// What the published suppressor latency adds for the time a frame spends at the
/// worker (5 ms): the worker's poll, the model, and the loop's next look on an
/// idle pass. Measured with the real library, input paced in real time, blocks
/// of 128, 256 and 480 samples: from the frame being offered to its output being
/// emitted, DeepFilterNet LL took 4.1 ms on average (95th percentile 4.8, worst
/// 6.2) and the standard model 2.6 ms (4.2, 4.8), whatever the block size. The
/// tools that check the published figure (`health_check.py`,
/// `evaluate_hardware_validation.py`) mirror this value, and a test compares them.
pub const WORKER_TRANSIT_SAMPLES: usize = 240;
/// A frame that has been at the worker longer than this (a frame's own length)
/// counts as a backlog in the published latency: the healthy transit is half of
/// it at most, and the worker is behind if a frame outlasts the next one.
pub(super) const WORKER_LATE_AFTER: Duration = Duration::from_millis(10);
/// The worker is stalled once it has owed a result for this long without
/// sending one, as the loop saw it. The loop's backlog recovery keeps 100 ms
/// of input, so a freeze of that length must never look like a stall.
const WORKER_STALL_TIME: Duration = Duration::from_millis(300);
/// What one look at the worker can add to that silence. A pause of the whole
/// process (the machine freezing, a suspend) stops the worker as well as the
/// loop, and it is no evidence against the worker: it counts for no more than
/// this.
const WORKER_STALL_STEP: Duration = Duration::from_millis(50);
/// How long the worker waits for RTKit before running at normal priority. Well
/// inside `WORKER_STALL_TIME`, so a slow RTKit never reads as a stalled worker.
#[cfg(target_os = "linux")]
const REALTIME_PROMOTION_TIMEOUT: Duration = Duration::from_millis(100);
/// How often an idle worker looks for a frame (500 us with high-res wait timer).
const POLL_INTERVAL: Duration = Duration::from_micros(500);
/// Minimum and maximum clamped bounds for the measured worker transit EWMA
/// (1 ms .. 50 ms at 48 kHz).
const MIN_TRANSIT_EWMA_SAMPLES: u32 = 48;
const MAX_TRANSIT_EWMA_SAMPLES: u32 = 2_400;
/// With no frame for this long (the stage is off, or processing stopped), the
/// worker looks less often, so a loaded but unused model costs no 1000 wakeups
/// a second.
pub(super) const IDLE_AFTER: Duration = Duration::from_millis(500);
/// How often a worker idle for `IDLE_AFTER` looks. The first frame after the
/// pause waits at most this much longer, which keeps it well inside
/// `WORKER_LATE_AFTER` with the model's worst measured time added.
pub(super) const IDLE_POLL_INTERVAL: Duration = Duration::from_millis(3);

/// How long to sleep before the next look, given how long no frame came.
pub(super) fn poll_interval(idle_for: Duration) -> Duration {
    if idle_for >= IDLE_AFTER {
        IDLE_POLL_INTERVAL
    } else {
        POLL_INTERVAL
    }
}

/// Active processing tier chosen by the worker-side adaptive CPU ladder.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum AdaptiveLadderTier {
    /// Primary model running at full quality.
    Standard = 0,
    /// Optional fallback Low-Latency model active under moderate CPU pressure.
    LowLatency = 1,
    /// Delay-matched dry passthrough active under severe CPU pressure.
    Bypass = 2,
}

impl AdaptiveLadderTier {
    #[inline]
    pub const fn as_u8(self) -> u8 {
        self as u8
    }

    #[inline]
    pub const fn from_u8(value: u8) -> Self {
        match value {
            1 => Self::LowLatency,
            2 => Self::Bypass,
            _ => Self::Standard,
        }
    }
}

/// EWMA threshold above which the ladder steps down (7.5 ms on a 10 ms frame).
pub(super) const ADAPTIVE_STEPDOWN_EWMA_US: u32 = 7_500;
/// Per-frame duration threshold counted as a window overrun (8.5 ms).
pub(super) const ADAPTIVE_OVERRUN_THRESHOLD_US: u32 = 8_500;
/// Sliding window length for burst overrun detection.
pub(super) const ADAPTIVE_OVERRUN_WINDOW_FRAMES: usize = 20;
/// Number of overruns within the 20-frame window required to trigger a step-down.
pub(super) const ADAPTIVE_OVERRUN_TRIGGER_COUNT: usize = 12;
/// EWMA threshold below which a frame counts toward recovery headroom (4.5 ms).
pub(super) const ADAPTIVE_RECOVERY_EWMA_US: u32 = 4_500;
/// Consecutive headroom frames (~5 s at 10 ms/frame) required to step back up.
pub(super) const ADAPTIVE_RECOVERY_FRAMES: usize = 500;
/// Clamp bound for per-frame inference duration fed into the integer EWMA (1 s).
const MAX_INFERENCE_DURATION_US: u32 = 1_000_000;
/// Maximum bypass ring delay in frames (Standard model = 1 STFT + 2 lookahead).
pub(super) const MAX_MODEL_DELAY_FRAMES: usize = 3;

const SPEECH_HINT_UNSET: u8 = 0;
const SPEECH_HINT_FALSE: u8 = 1;
const SPEECH_HINT_TRUE: u8 = 2;

/// Pure-Rust adaptive CPU ladder state machine with hysteresis.
///
/// Tracks an integer EWMA of worker inference durations (alpha = 1/8) plus a
/// 20-frame overrun window so brief spikes never trigger flapping. Recovery
/// requires `ADAPTIVE_RECOVERY_FRAMES` consecutive frames of headroom.
pub(super) struct AdaptiveLadderState {
    tier: AdaptiveLadderTier,
    ewma_us: u32,
    overrun_window: [bool; ADAPTIVE_OVERRUN_WINDOW_FRAMES],
    overrun_head: usize,
    overrun_count: usize,
    recovery_frames: usize,
    stepdown_count: u64,
}

impl Default for AdaptiveLadderState {
    fn default() -> Self {
        Self::new()
    }
}

impl AdaptiveLadderState {
    pub(super) const fn new() -> Self {
        Self {
            tier: AdaptiveLadderTier::Standard,
            ewma_us: 0,
            overrun_window: [false; ADAPTIVE_OVERRUN_WINDOW_FRAMES],
            overrun_head: 0,
            overrun_count: 0,
            recovery_frames: 0,
            stepdown_count: 0,
        }
    }

    #[inline]
    pub(super) const fn tier(&self) -> AdaptiveLadderTier {
        self.tier
    }

    #[cfg_attr(not(test), allow(dead_code))]
    #[inline]
    pub(super) const fn ewma_us(&self) -> u32 {
        self.ewma_us
    }

    #[inline]
    pub(super) const fn stepdown_count(&self) -> u64 {
        self.stepdown_count
    }

    fn reset_metrics(&mut self) {
        self.ewma_us = 0;
        self.overrun_window = [false; ADAPTIVE_OVERRUN_WINDOW_FRAMES];
        self.overrun_head = 0;
        self.overrun_count = 0;
        self.recovery_frames = 0;
    }

    /// Return to `Standard` and clear transient counters when disabled.
    pub(super) fn set_disabled(&mut self) -> bool {
        let changed = self.tier != AdaptiveLadderTier::Standard;
        self.tier = AdaptiveLadderTier::Standard;
        self.reset_metrics();
        changed
    }

    /// Force transition to `Bypass` (for example when a fallback LL load fails).
    #[cfg_attr(not(test), allow(dead_code))]
    pub(super) fn force_bypass(&mut self) {
        if self.tier != AdaptiveLadderTier::Bypass {
            self.tier = AdaptiveLadderTier::Bypass;
            self.stepdown_count = self.stepdown_count.saturating_add(1);
        }
        self.reset_metrics();
    }

    /// Complete a step-down into `Bypass` after a fallback LL load failed,
    /// without double-counting the transition in `stepdown_count`.
    pub(super) fn enter_bypass_fallback(&mut self) {
        self.tier = AdaptiveLadderTier::Bypass;
        self.reset_metrics();
    }

    /// Record one completed inference frame and return the resulting tier.
    pub(super) fn record_frame(
        &mut self,
        enabled: bool,
        duration_us: u32,
        has_fallback_ll: bool,
    ) -> AdaptiveLadderTier {
        if !enabled {
            self.set_disabled();
            return self.tier;
        }
        let clamped = duration_us.min(MAX_INFERENCE_DURATION_US);
        self.ewma_us = ((u64::from(self.ewma_us) * 7 + u64::from(clamped) + 4) / 8) as u32;

        let is_overrun = clamped > ADAPTIVE_OVERRUN_THRESHOLD_US;
        let replaced = self.overrun_window[self.overrun_head];
        self.overrun_window[self.overrun_head] = is_overrun;
        self.overrun_head += 1;
        if self.overrun_head == ADAPTIVE_OVERRUN_WINDOW_FRAMES {
            self.overrun_head = 0;
        }
        if is_overrun && !replaced {
            self.overrun_count += 1;
        } else if !is_overrun && replaced {
            self.overrun_count -= 1;
        }

        let pressure = self.ewma_us > ADAPTIVE_STEPDOWN_EWMA_US
            || self.overrun_count >= ADAPTIVE_OVERRUN_TRIGGER_COUNT;
        if pressure {
            self.recovery_frames = 0;
            let next = match self.tier {
                AdaptiveLadderTier::Standard => {
                    if has_fallback_ll {
                        AdaptiveLadderTier::LowLatency
                    } else {
                        AdaptiveLadderTier::Bypass
                    }
                }
                AdaptiveLadderTier::LowLatency => AdaptiveLadderTier::Bypass,
                AdaptiveLadderTier::Bypass => AdaptiveLadderTier::Bypass,
            };
            if next != self.tier {
                self.tier = next;
                self.stepdown_count = self.stepdown_count.saturating_add(1);
                self.reset_metrics();
            }
            return self.tier;
        }

        if clamped < ADAPTIVE_RECOVERY_EWMA_US && self.ewma_us < ADAPTIVE_RECOVERY_EWMA_US {
            if self.tier != AdaptiveLadderTier::Standard {
                self.recovery_frames = self.recovery_frames.saturating_add(1);
                if self.recovery_frames >= ADAPTIVE_RECOVERY_FRAMES {
                    self.tier = match self.tier {
                        AdaptiveLadderTier::Bypass if has_fallback_ll => {
                            AdaptiveLadderTier::LowLatency
                        }
                        AdaptiveLadderTier::Bypass | AdaptiveLadderTier::LowLatency => {
                            AdaptiveLadderTier::Standard
                        }
                        AdaptiveLadderTier::Standard => AdaptiveLadderTier::Standard,
                    };
                    self.reset_metrics();
                }
            }
        } else {
            self.recovery_frames = 0;
        }

        self.tier
    }

    /// Advance the recovery cooldown for one frame spent in delay-matched bypass
    /// without altering the inference EWMA.
    pub(super) fn record_bypass_frame(&mut self, has_fallback_ll: bool) -> AdaptiveLadderTier {
        if self.tier != AdaptiveLadderTier::Bypass {
            return self.tier;
        }
        self.recovery_frames = self.recovery_frames.saturating_add(1);
        if self.recovery_frames >= ADAPTIVE_RECOVERY_FRAMES {
            self.tier = if has_fallback_ll {
                AdaptiveLadderTier::LowLatency
            } else {
                AdaptiveLadderTier::Standard
            };
            self.reset_metrics();
        }
        self.tier
    }
}

/// Fixed-capacity frame delay ring used to preserve exact latency alignment
/// during adaptive ladder bypass or fallback-model transitions.
pub(super) struct DelayMatchedBypassRing {
    frames: [[f32; DEEPFILTER_FRAME_SIZE]; MAX_MODEL_DELAY_FRAMES],
    head: usize,
    delay_frames: usize,
}

impl DelayMatchedBypassRing {
    pub(super) const fn new(delay_frames: usize) -> Self {
        let clamped = if delay_frames > MAX_MODEL_DELAY_FRAMES {
            MAX_MODEL_DELAY_FRAMES
        } else {
            delay_frames
        };
        Self {
            frames: [[0.0; DEEPFILTER_FRAME_SIZE]; MAX_MODEL_DELAY_FRAMES],
            head: 0,
            delay_frames: clamped,
        }
    }

    #[cfg_attr(not(test), allow(dead_code))]
    #[inline]
    pub(super) const fn delay_frames(&self) -> usize {
        self.delay_frames
    }

    pub(super) fn reset(&mut self) {
        for slot in &mut self.frames {
            slot.fill(0.0);
        }
        self.head = 0;
    }

    /// Push `input` and write the frame from `delay_frames` ago into `output`.
    #[inline]
    pub(super) fn process_frame(
        &mut self,
        input: &[f32; DEEPFILTER_FRAME_SIZE],
        output: &mut [f32; DEEPFILTER_FRAME_SIZE],
    ) {
        if self.delay_frames == 0 {
            output.copy_from_slice(input);
            return;
        }
        output.copy_from_slice(&self.frames[self.head]);
        self.frames[self.head].copy_from_slice(input);
        self.head += 1;
        if self.head == self.delay_frames {
            self.head = 0;
        }
    }
}

struct WorkerShared {
    /// `DeepFilterProcessError` code of why the worker stopped, 0 while it runs.
    /// Stored once, after the last result it produced is queued.
    failure: AtomicU8,
    stop: AtomicBool,
    inferred_frames: AtomicU64,
    /// Smoothed measured transit time (in 48 kHz samples) from `offer` to `take_head`.
    transit_samples_ewma: TransitAtomicU32,
    /// Shared target attenuation limit (dB as `f32` bits), polled per frame.
    attenuation_limit_db: TransitAtomicU32,
    /// Whether recurrent-state Voice Hold is enabled (default `false`).
    voice_hold_enabled: AtomicBool,
    /// Monotonic count of Voice Hold recurrent-state restores performed.
    voice_hold_restore_count: AtomicU64,
    /// Wait-free speech-activity hint: 0 = unset (`None`), 1 = silence, 2 = speech.
    speech_active_hint: AtomicU8,
    /// Whether the worker-side adaptive CPU ladder is enabled (default `false`).
    adaptive_ladder_enabled: AtomicBool,
    /// Current `AdaptiveLadderTier` code (0 = Standard, 1 = LowLatency, 2 = Bypass).
    adaptive_ladder_tier: AtomicU8,
    /// Monotonic count of adaptive ladder step-downs performed.
    adaptive_stepdown_count: AtomicU64,
    /// Last measured per-frame inference duration in microseconds.
    last_inference_us: TransitAtomicU32,
    /// Set once an optional fallback Low-Latency model path has been installed.
    has_fallback_ll_path: AtomicBool,
    /// Optional path to a fallback Low-Latency `.afdf` model for ladder step-down.
    fallback_ll_path: OnceLock<PathBuf>,
    /// Lock-free wakeup signal notified when a frame is offered or stop is requested.
    work_wake: WakeSignal,
    /// Optional lock-free wakeup signal notified when a result or failure is ready.
    done_wake: OnceLock<Arc<WakeSignal>>,
    /// A `TestFault` the tests ask for; always 0 in production.
    #[cfg_attr(not(test), allow(dead_code))]
    fault: AtomicU8,
    /// Looks the worker took at the idle interval; counted by the tests only.
    #[cfg_attr(not(test), allow(dead_code))]
    idle_polls: AtomicU64,
}

impl WorkerShared {
    fn set_done_wake(&self, wake: Arc<WakeSignal>) {
        let _ = self.done_wake.set(wake);
    }

    #[inline]
    fn notify_done(&self) {
        if let Some(wake) = self.done_wake.get() {
            wake.notify();
        }
    }
}

impl Default for WorkerShared {
    fn default() -> Self {
        Self {
            failure: AtomicU8::new(0),
            stop: AtomicBool::new(false),
            inferred_frames: AtomicU64::new(0),
            transit_samples_ewma: TransitAtomicU32::new(WORKER_TRANSIT_SAMPLES as u32),
            attenuation_limit_db: TransitAtomicU32::new(
                super::DEFAULT_DEEPFILTER_ATTENUATION_LIMIT_DB.to_bits(),
            ),
            voice_hold_enabled: AtomicBool::new(false),
            voice_hold_restore_count: AtomicU64::new(0),
            speech_active_hint: AtomicU8::new(SPEECH_HINT_UNSET),
            adaptive_ladder_enabled: AtomicBool::new(false),
            adaptive_ladder_tier: AtomicU8::new(AdaptiveLadderTier::Standard.as_u8()),
            adaptive_stepdown_count: AtomicU64::new(0),
            last_inference_us: TransitAtomicU32::new(0),
            has_fallback_ll_path: AtomicBool::new(false),
            fallback_ll_path: OnceLock::new(),
            work_wake: WakeSignal::new(),
            done_wake: OnceLock::new(),
            fault: AtomicU8::new(0),
            idle_polls: AtomicU64::new(0),
        }
    }
}

/// The loop's end of the worker: its queues and a way to stop it. The thread
/// is detached: it owns the library state and frees it when it ends, so
/// dropping this never waits for the worker, however slow its current frame.
pub(super) struct InferenceWorker {
    shared: Arc<WorkerShared>,
    input: AudioProducer,
    output: AudioConsumer,
}

impl InferenceWorker {
    /// Start a worker that owns `df`. Runs on the control thread, where model
    /// loading already happens.
    pub(super) fn spawn(
        df: DeepFilterFFI,
        initial_attenuation_limit_db: f32,
    ) -> Result<Self, String> {
        let shared = Arc::new(WorkerShared::default());
        shared
            .attenuation_limit_db
            .store(initial_attenuation_limit_db.to_bits(), Ordering::Relaxed);
        let (input, worker_input) = AudioRingBuffer::new(QUEUE_SAMPLES).split();
        let (worker_output, output) = AudioRingBuffer::new(QUEUE_SAMPLES).split();
        let worker_shared = Arc::clone(&shared);
        let initial_atten_lim_bits = initial_attenuation_limit_db.to_bits();
        std::thread::Builder::new()
            .name("deepfilter-worker".to_string())
            .spawn(move || {
                run(
                    df,
                    &worker_shared,
                    worker_input,
                    worker_output,
                    initial_atten_lim_bits,
                )
            })
            .map_err(|error| error.to_string())?;
        Ok(Self {
            shared,
            input,
            output,
        })
    }

    pub(super) fn set_attenuation_limit_db(&self, limit_db: f32) {
        self.shared
            .attenuation_limit_db
            .store(limit_db.to_bits(), Ordering::Relaxed);
    }

    pub(super) fn set_done_wake(&self, wake: Arc<WakeSignal>) {
        self.shared.set_done_wake(wake);
    }

    #[allow(dead_code)]
    pub(super) fn set_voice_hold_enabled(&self, enabled: bool) {
        self.shared
            .voice_hold_enabled
            .store(enabled, Ordering::Relaxed);
    }

    #[allow(dead_code)]
    pub(super) fn voice_hold_enabled(&self) -> bool {
        self.shared.voice_hold_enabled.load(Ordering::Relaxed)
    }

    #[allow(dead_code)]
    pub(super) fn voice_hold_restore_count(&self) -> u64 {
        self.shared.voice_hold_restore_count.load(Ordering::Relaxed)
    }

    #[allow(dead_code)]
    pub(super) fn set_speech_active_hint(&self, active: bool) {
        let code = if active {
            SPEECH_HINT_TRUE
        } else {
            SPEECH_HINT_FALSE
        };
        self.shared
            .speech_active_hint
            .store(code, Ordering::Relaxed);
    }

    #[allow(dead_code)]
    pub(super) fn clear_speech_active_hint(&self) {
        self.shared
            .speech_active_hint
            .store(SPEECH_HINT_UNSET, Ordering::Relaxed);
    }

    #[allow(dead_code)]
    pub(super) fn set_adaptive_ladder_enabled(&self, enabled: bool) {
        self.shared
            .adaptive_ladder_enabled
            .store(enabled, Ordering::Relaxed);
    }

    #[allow(dead_code)]
    pub(super) fn adaptive_ladder_enabled(&self) -> bool {
        self.shared.adaptive_ladder_enabled.load(Ordering::Relaxed)
    }

    #[allow(dead_code)]
    pub(super) fn adaptive_ladder_tier(&self) -> AdaptiveLadderTier {
        AdaptiveLadderTier::from_u8(self.shared.adaptive_ladder_tier.load(Ordering::Relaxed))
    }

    #[allow(dead_code)]
    pub(super) fn adaptive_stepdown_count(&self) -> u64 {
        self.shared.adaptive_stepdown_count.load(Ordering::Relaxed)
    }

    #[allow(dead_code)]
    pub(super) fn last_inference_us(&self) -> u32 {
        self.shared.last_inference_us.load(Ordering::Relaxed)
    }

    #[allow(dead_code)]
    pub(super) fn set_adaptive_fallback_ll_path(&self, path: PathBuf) -> bool {
        if self.shared.fallback_ll_path.set(path).is_ok() {
            self.shared
                .has_fallback_ll_path
                .store(true, Ordering::Release);
            true
        } else {
            false
        }
    }

    /// Why the worker stopped, once it has. Read this before collecting
    /// results: it is stored after the last result is queued.
    pub(super) fn failure(&self) -> Option<DeepFilterProcessError> {
        DeepFilterProcessError::from_code(self.shared.failure.load(Ordering::Acquire))
    }

    /// Ask the worker to finish its current frame, free the library state and
    /// end. Does not wait for it.
    pub(super) fn stop(&self) {
        self.shared.stop.store(true, Ordering::Release);
        self.shared.work_wake.notify();
    }

    /// Queue one frame. The caller keeps at most `WORKER_QUEUE_FRAMES` frames
    /// unanswered, so there is always room; false means there was none.
    pub(super) fn offer(&mut self, frame: &[f32; DEEPFILTER_FRAME_SIZE]) -> bool {
        let ok = self.input.write(frame) == DEEPFILTER_FRAME_SIZE;
        if ok {
            self.shared.work_wake.notify();
        }
        ok
    }

    /// Whether a finished frame is waiting.
    pub(super) fn has_result(&self) -> bool {
        self.output.len() >= DEEPFILTER_FRAME_SIZE
    }

    /// Take the oldest finished frame.
    pub(super) fn take(&mut self, frame: &mut [f32; DEEPFILTER_FRAME_SIZE]) -> bool {
        self.has_result() && self.output.read(frame) == DEEPFILTER_FRAME_SIZE
    }

    pub(super) fn inferred_frames(&self) -> u64 {
        self.shared.inferred_frames.load(Ordering::Relaxed)
    }

    pub(super) fn record_transit_us(&self, transit_us: u64) {
        let measured = transit_us
            .saturating_mul(48)
            .checked_div(1_000)
            .unwrap_or(WORKER_TRANSIT_SAMPLES as u64)
            .clamp(
                u64::from(MIN_TRANSIT_EWMA_SAMPLES),
                u64::from(MAX_TRANSIT_EWMA_SAMPLES),
            ) as u32;
        let prev = self.shared.transit_samples_ewma.load(Ordering::Relaxed);
        let next = ((u64::from(prev) * 7 + u64::from(measured) + 4) / 8) as u32;
        self.shared.transit_samples_ewma.store(
            next.clamp(MIN_TRANSIT_EWMA_SAMPLES, MAX_TRANSIT_EWMA_SAMPLES),
            Ordering::Relaxed,
        );
    }

    #[allow(dead_code)]
    pub(super) fn transit_samples(&self) -> usize {
        self.shared.transit_samples_ewma.load(Ordering::Relaxed) as usize
    }

    #[cfg(test)]
    pub(super) fn inject_fault(&self, fault: TestFault) {
        self.shared.fault.store(fault as u8, Ordering::Release);
    }

    #[cfg(test)]
    pub(super) fn idle_polls(&self) -> u64 {
        self.shared.idle_polls.load(Ordering::Relaxed)
    }
}

impl Drop for InferenceWorker {
    fn drop(&mut self) {
        self.stop();
    }
}

/// The bookkeeping of the frames handed to the worker. The frames themselves
/// stay in the processor's input queue until their result is back, so nothing
/// is ever lost between the two.
pub(super) struct WorkerLink {
    worker: InferenceWorker,
    /// Frames at the front of the input queue already handed to the worker.
    offered: usize,
    /// Results the worker still owes for frames a reset dropped. They come
    /// first, and are discarded.
    stale: usize,
    /// How long the worker has owed a result without sending one, as seen in
    /// the loop's looks, and when it last looked.
    silent_for: Duration,
    last_look: Option<Instant>,
    /// When each owed result was asked for, oldest first from `owed_head`.
    owed_since: [Instant; WORKER_QUEUE_FRAMES],
    owed_head: usize,
    /// `WORKER_LATE_AFTER` unless a test sets its own. Unconditional: a
    /// `#[cfg(test)]` field would blank this impl out of the RT source scan.
    late_after: Duration,
}

impl WorkerLink {
    pub(super) fn new(worker: InferenceWorker) -> Self {
        Self {
            worker,
            offered: 0,
            stale: 0,
            silent_for: Duration::ZERO,
            last_look: None,
            owed_since: [Instant::now(); WORKER_QUEUE_FRAMES],
            owed_head: 0,
            late_after: WORKER_LATE_AFTER,
        }
    }

    /// Results the worker owes, stale ones included.
    fn owed(&self) -> usize {
        self.offered + self.stale
    }

    /// A result came back.
    fn heard_from_worker(&mut self) {
        let transit_us = self.owed_since[self.owed_head].elapsed().as_micros() as u64;
        self.worker.record_transit_us(transit_us);
        self.forget_silence();
        self.owed_head = (self.owed_head + 1) % WORKER_QUEUE_FRAMES;
    }

    #[allow(dead_code)]
    pub(super) fn transit_samples(&self) -> usize {
        self.worker.transit_samples()
    }

    fn forget_silence(&mut self) {
        self.silent_for = Duration::ZERO;
        self.last_look = None;
    }

    /// How many of the results the worker owes were asked for longer ago than
    /// `WORKER_LATE_AFTER`: the frames it is behind with, which the published
    /// latency counts one by one. Frames offered together in one pass are not
    /// late while the worker is working through them.
    pub(super) fn late_frames(&self) -> usize {
        let late_after = self.late_after;
        let now = Instant::now();
        (0..self.owed())
            .take_while(|index| {
                let since = self.owed_since[(self.owed_head + index) % WORKER_QUEUE_FRAMES];
                now.saturating_duration_since(since) > late_after
            })
            .count()
    }

    /// Add the time since the last look to the worker's silence, if it owes a
    /// result and none is waiting to be collected.
    fn look_at_silence(&mut self) {
        if self.owed() == 0 || self.worker.has_result() {
            self.forget_silence();
            return;
        }
        let now = Instant::now();
        if let Some(last) = self.last_look {
            self.silent_for += now.saturating_duration_since(last).min(WORKER_STALL_STEP);
        }
        self.last_look = Some(now);
    }

    /// The frames offered so far no longer matter (the queue was cleared, or
    /// the stage was switched off): their results are discarded on arrival.
    /// The worker's silence goes on, so a reset (an input overflow resets the
    /// queue) does not hide a stall.
    pub(super) fn abandon(&mut self) {
        self.stale += self.offered;
        self.offered = 0;
    }

    pub(super) fn offered(&self) -> usize {
        self.offered
    }

    pub(super) fn has_room(&self) -> bool {
        self.owed() < WORKER_QUEUE_FRAMES
    }

    pub(super) fn inferred_frames(&self) -> u64 {
        self.worker.inferred_frames()
    }

    pub(super) fn stop(&self) {
        self.worker.stop();
    }

    pub(super) fn set_attenuation_limit_db(&self, limit_db: f32) {
        self.worker.set_attenuation_limit_db(limit_db);
    }

    pub(super) fn set_done_wake(&self, wake: Arc<WakeSignal>) {
        self.worker.set_done_wake(wake);
    }

    #[allow(dead_code)]
    pub(super) fn set_voice_hold_enabled(&self, enabled: bool) {
        self.worker.set_voice_hold_enabled(enabled);
    }

    #[allow(dead_code)]
    pub(super) fn voice_hold_enabled(&self) -> bool {
        self.worker.voice_hold_enabled()
    }

    #[allow(dead_code)]
    pub(super) fn voice_hold_restore_count(&self) -> u64 {
        self.worker.voice_hold_restore_count()
    }

    #[allow(dead_code)]
    pub(super) fn set_speech_active_hint(&self, active: bool) {
        self.worker.set_speech_active_hint(active);
    }

    #[allow(dead_code)]
    pub(super) fn clear_speech_active_hint(&self) {
        self.worker.clear_speech_active_hint();
    }

    #[allow(dead_code)]
    pub(super) fn set_adaptive_ladder_enabled(&self, enabled: bool) {
        self.worker.set_adaptive_ladder_enabled(enabled);
    }

    #[allow(dead_code)]
    pub(super) fn adaptive_ladder_enabled(&self) -> bool {
        self.worker.adaptive_ladder_enabled()
    }

    #[allow(dead_code)]
    pub(super) fn adaptive_ladder_tier(&self) -> AdaptiveLadderTier {
        self.worker.adaptive_ladder_tier()
    }

    #[allow(dead_code)]
    pub(super) fn adaptive_stepdown_count(&self) -> u64 {
        self.worker.adaptive_stepdown_count()
    }

    #[allow(dead_code)]
    pub(super) fn last_inference_us(&self) -> u32 {
        self.worker.last_inference_us()
    }

    #[allow(dead_code)]
    pub(super) fn set_adaptive_fallback_ll_path(&self, path: PathBuf) -> bool {
        self.worker.set_adaptive_fallback_ll_path(path)
    }

    /// Drop the results of abandoned frames that are back. `scratch` takes them.
    fn reap(&mut self, scratch: &mut [f32; DEEPFILTER_FRAME_SIZE]) {
        while self.stale > 0 && self.worker.take(scratch) {
            self.stale -= 1;
            self.forget_silence();
            self.owed_head = (self.owed_head + 1) % WORKER_QUEUE_FRAMES;
        }
    }

    /// Why no more results will come, if that is known: the worker stopped, or
    /// it has been silent for `WORKER_STALL_TIME`. Call before `take_head`: the
    /// worker stores its failure after its last result.
    pub(super) fn failure(
        &mut self,
        scratch: &mut [f32; DEEPFILTER_FRAME_SIZE],
    ) -> Option<DeepFilterProcessError> {
        self.reap(scratch);
        if let Some(error) = self.worker.failure() {
            return Some(error);
        }
        self.look_at_silence();
        (self.silent_for >= WORKER_STALL_TIME).then_some(DeepFilterProcessError::WorkerStalled)
    }

    /// Take the result of the oldest offered frame into `wet`. False while it
    /// is not back, or when no frame has been offered.
    pub(super) fn take_head(&mut self, wet: &mut [f32; DEEPFILTER_FRAME_SIZE]) -> bool {
        if self.offered == 0 {
            return false;
        }
        self.reap(wet);
        if self.stale > 0 || !self.worker.take(wet) {
            return false;
        }
        self.offered -= 1;
        self.heard_from_worker();
        true
    }

    /// Hand the next complete frame to the worker. False when it already owes
    /// `WORKER_QUEUE_FRAMES` results: the frame waits for the next call.
    pub(super) fn offer(&mut self, samples: &[f32; DEEPFILTER_FRAME_SIZE]) -> bool {
        if !self.has_room() || !self.worker.offer(samples) {
            return false;
        }
        self.owed_since[(self.owed_head + self.owed()) % WORKER_QUEUE_FRAMES] = Instant::now();
        self.offered += 1;
        true
    }

    #[cfg(test)]
    pub(super) fn worker(&self) -> &InferenceWorker {
        &self.worker
    }

    /// Count a frame late after `late_after` instead of the usual time.
    #[cfg(test)]
    pub(super) fn set_late_after(&mut self, late_after: Duration) {
        self.late_after = late_after;
    }

    /// Results the worker still owes, stale ones included.
    #[cfg(test)]
    pub(super) fn owed_results(&self) -> usize {
        self.owed()
    }
}

#[cfg(test)]
#[derive(Clone, Copy)]
pub(super) enum TestFault {
    Panic = 1,
    Exit = 2,
}

/// Workers that run without the realtime priority they asked for, or still wait
/// for RTKit's answer. The diagnostics report scheduling as degraded meanwhile.
#[cfg(target_os = "linux")]
static DEGRADED_WORKERS: AtomicU32 = AtomicU32::new(0);

/// Whether a DeepFilter worker runs at normal priority on Linux; false elsewhere.
pub fn worker_scheduling_degraded() -> bool {
    #[cfg(target_os = "linux")]
    {
        DEGRADED_WORKERS.load(Ordering::Relaxed) > 0
    }
    #[cfg(not(target_os = "linux"))]
    {
        false
    }
}

#[cfg(target_os = "linux")]
const SCHEDULING_PENDING: u8 = 0;
#[cfg(target_os = "linux")]
const SCHEDULING_GRANTED: u8 = 1;
#[cfg(target_os = "linux")]
const SCHEDULING_ENDED: u8 = 2;

/// One worker's share of `DEGRADED_WORKERS`: counted from its request until
/// RTKit grants it, and never after the worker ends, however late the answer.
#[cfg(target_os = "linux")]
pub(super) struct WorkerScheduling {
    pub(super) state: Arc<AtomicU8>,
    degraded: &'static AtomicU32,
}

#[cfg(target_os = "linux")]
impl WorkerScheduling {
    fn promote() -> Self {
        let scheduling = Self::pending(&DEGRADED_WORKERS);
        let state = Arc::clone(&scheduling.state);
        let _ = super::worker_hooks::promote_linux(
            48_000,
            REALTIME_PROMOTION_TIMEOUT,
            move |granted| Self::answer(&state, &DEGRADED_WORKERS, granted),
        );
        scheduling
    }

    pub(super) fn pending(degraded: &'static AtomicU32) -> Self {
        degraded.fetch_add(1, Ordering::Relaxed);
        Self {
            state: Arc::new(AtomicU8::new(SCHEDULING_PENDING)),
            degraded,
        }
    }

    /// RTKit's verdict, from its request thread; ignored once the worker ended.
    pub(super) fn answer(state: &AtomicU8, degraded: &AtomicU32, granted: bool) {
        if granted
            && state
                .compare_exchange(
                    SCHEDULING_PENDING,
                    SCHEDULING_GRANTED,
                    Ordering::AcqRel,
                    Ordering::Relaxed,
                )
                .is_ok()
        {
            degraded.fetch_sub(1, Ordering::Relaxed);
        }
    }
}

#[cfg(target_os = "linux")]
impl Drop for WorkerScheduling {
    fn drop(&mut self) {
        if self.state.swap(SCHEDULING_ENDED, Ordering::AcqRel) == SCHEDULING_PENDING {
            self.degraded.fetch_sub(1, Ordering::Relaxed);
        }
    }
}

/// Records why the worker ended, unless it was asked to stop, so the loop never
/// waits on a worker that no longer answers.
struct Exit<'a>(&'a WorkerShared);

impl Drop for Exit<'_> {
    fn drop(&mut self) {
        if !self.0.stop.load(Ordering::Acquire) {
            let _ = self.0.failure.compare_exchange(
                0,
                DeepFilterProcessError::WorkerStopped.code(),
                Ordering::AcqRel,
                Ordering::Relaxed,
            );
        }
        self.0.notify_done();
    }
}

fn run(
    df: DeepFilterFFI,
    shared: &WorkerShared,
    input: AudioConsumer,
    output: AudioProducer,
    initial_atten_lim_bits: u32,
) {
    let _exit = Exit(shared);
    // Like the DSP thread, the worker needs the audio scheduling class to keep
    // up with it; without it the worker runs at normal priority, which still
    // works.
    #[cfg(windows)]
    let _scheduling = super::worker_hooks::enter_windows_scheduling();
    // RTKit can take seconds to answer; the worker would look stalled meanwhile.
    #[cfg(target_os = "linux")]
    let _scheduling = WorkerScheduling::promote();
    // The model ran under the DSP loop's floating-point mode and must keep
    // doing so: it is the mode the library's long-silence behaviour was
    // verified in.
    // SAFETY: `no_denormals` sets the FTZ/DAZ bits of this thread's FP control
    // register and restores them when the closure returns or unwinds. Its own
    // documentation calls this technically undefined behaviour, because the
    // compiler may assume the default FP environment; the risk is confined to
    // this thread, which does not rely on exact results of denormal arithmetic.
    // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
    unsafe {
        no_denormals::no_denormals(|| serve(df, shared, input, output, initial_atten_lim_bits))
    };
}

#[inline]
fn decode_speech_hint(code: u8) -> Option<bool> {
    match code {
        SPEECH_HINT_FALSE => Some(false),
        SPEECH_HINT_TRUE => Some(true),
        _ => None,
    }
}

#[cfg(not(any(test, feature = "test-helpers")))]
#[inline]
fn df_model_delay_frames(df: &DeepFilterFFI) -> usize {
    let super::DeepFilterBackend::Ort(engine) = &df.backend;
    1 + engine.lookahead_frames()
}

#[cfg(any(test, feature = "test-helpers"))]
#[inline]
fn df_model_delay_frames(df: &DeepFilterFFI) -> usize {
    match &df.backend {
        super::DeepFilterBackend::Ort(engine) => 1 + engine.lookahead_frames(),
        super::DeepFilterBackend::Fake(_) => 1,
    }
}

#[cfg(not(any(test, feature = "test-helpers")))]
#[inline]
fn df_set_voice_hold_enabled(df: &mut DeepFilterFFI, enabled: bool) {
    let super::DeepFilterBackend::Ort(engine) = &mut df.backend;
    engine.set_voice_hold_enabled(enabled);
}

#[cfg(any(test, feature = "test-helpers"))]
#[inline]
fn df_set_voice_hold_enabled(df: &mut DeepFilterFFI, enabled: bool) {
    if let super::DeepFilterBackend::Ort(engine) = &mut df.backend {
        engine.set_voice_hold_enabled(enabled);
    }
}

#[cfg(not(any(test, feature = "test-helpers")))]
#[inline]
fn df_voice_hold_restore_count(df: &DeepFilterFFI) -> u64 {
    let super::DeepFilterBackend::Ort(engine) = &df.backend;
    engine.voice_hold_restore_count()
}

#[cfg(any(test, feature = "test-helpers"))]
#[inline]
fn df_voice_hold_restore_count(df: &DeepFilterFFI) -> u64 {
    match &df.backend {
        super::DeepFilterBackend::Ort(engine) => engine.voice_hold_restore_count(),
        super::DeepFilterBackend::Fake(_) => 0,
    }
}

#[cfg(not(any(test, feature = "test-helpers")))]
#[inline]
fn df_reset(df: &mut DeepFilterFFI) {
    let super::DeepFilterBackend::Ort(engine) = &mut df.backend;
    engine.reset();
}

#[cfg(any(test, feature = "test-helpers"))]
#[inline]
fn df_reset(df: &mut DeepFilterFFI) {
    if let super::DeepFilterBackend::Ort(engine) = &mut df.backend {
        engine.reset();
    }
}

#[cfg(not(any(test, feature = "test-helpers")))]
fn df_process_into_with_speech(
    df: &mut DeepFilterFFI,
    input: &mut [f32],
    output: &mut [f32],
    speech_active: Option<bool>,
) -> Result<f32, DeepFilterProcessError> {
    if input.len() != df.frame_size {
        return Err(DeepFilterProcessError::InputSizeMismatch);
    }
    if output.len() != df.frame_size {
        return Err(DeepFilterProcessError::OutputSizeMismatch);
    }
    for sample in input.iter_mut().filter(|sample| !sample.is_finite()) {
        *sample = 0.0;
    }
    let input_frame: &[f32; DEEPFILTER_FRAME_SIZE] = (&*input)
        .try_into()
        .map_err(|_| DeepFilterProcessError::InputSizeMismatch)?;
    let output_frame: &mut [f32; DEEPFILTER_FRAME_SIZE] = output
        .try_into()
        .map_err(|_| DeepFilterProcessError::OutputSizeMismatch)?;
    let super::DeepFilterBackend::Ort(engine) = &mut df.backend;
    let lsnr = engine
        .process_frame_with_speech(input_frame, output_frame, speech_active)
        .map_err(|_| DeepFilterProcessError::InferenceFailed)?;
    let lsnr = super::maybe_inject_process_failure(lsnr);
    if !lsnr.is_finite() {
        return Err(DeepFilterProcessError::NonFiniteSnr);
    }
    if output.iter().any(|sample| !sample.is_finite()) {
        return Err(DeepFilterProcessError::NonFiniteOutput);
    }
    Ok(lsnr)
}

#[cfg(any(test, feature = "test-helpers"))]
fn df_process_into_with_speech(
    df: &mut DeepFilterFFI,
    input: &mut [f32],
    output: &mut [f32],
    speech_active: Option<bool>,
) -> Result<f32, DeepFilterProcessError> {
    if input.len() != df.frame_size {
        return Err(DeepFilterProcessError::InputSizeMismatch);
    }
    if output.len() != df.frame_size {
        return Err(DeepFilterProcessError::OutputSizeMismatch);
    }
    for sample in input.iter_mut().filter(|sample| !sample.is_finite()) {
        *sample = 0.0;
    }
    let input_frame: &[f32; DEEPFILTER_FRAME_SIZE] = (&*input)
        .try_into()
        .map_err(|_| DeepFilterProcessError::InputSizeMismatch)?;
    let output_frame: &mut [f32; DEEPFILTER_FRAME_SIZE] = output
        .try_into()
        .map_err(|_| DeepFilterProcessError::OutputSizeMismatch)?;
    let lsnr = match &mut df.backend {
        super::DeepFilterBackend::Ort(engine) => engine
            .process_frame_with_speech(input_frame, output_frame, speech_active)
            .map_err(|_| DeepFilterProcessError::InferenceFailed)?,
        super::DeepFilterBackend::Fake(fake) => fake.process_frame(input_frame, output_frame),
    };
    let lsnr = super::maybe_inject_process_failure(lsnr);
    if !lsnr.is_finite() {
        return Err(DeepFilterProcessError::NonFiniteSnr);
    }
    if output.iter().any(|sample| !sample.is_finite()) {
        return Err(DeepFilterProcessError::NonFiniteOutput);
    }
    Ok(lsnr)
}

fn try_load_fallback_ll(path: &Path, atten_lim_bits: u32) -> Option<DeepFilterFFI> {
    let identity = (!super::external_deepfilter_paths_allowed())
        .then(|| super::DeepFilterModel::LowLatency.identity());
    let mut ll =
        super::DeepFilterFFI::open(super::DeepFilterRuntimeConfig::default(), path, identity)
            .ok()?;
    let target_atten = f32::from_bits(atten_lim_bits);
    if target_atten.is_finite() {
        ll.set_atten_lim(target_atten);
    }
    Some(ll)
}

/// Answer frames until asked to stop or the library fails. `df` is dropped
/// here, so the library state is freed when the last frame ends.
fn serve(
    mut df: DeepFilterFFI,
    shared: &WorkerShared,
    mut input: AudioConsumer,
    mut output: AudioProducer,
    mut applied_atten_lim_bits: u32,
) {
    let mut frame = [0.0_f32; DEEPFILTER_FRAME_SIZE];
    let mut wet = [0.0_f32; DEEPFILTER_FRAME_SIZE];
    let mut ll_wet = [0.0_f32; DEEPFILTER_FRAME_SIZE];
    let mut bypass_out = [0.0_f32; DEEPFILTER_FRAME_SIZE];
    let primary_delay_frames = df_model_delay_frames(&df);
    let mut bypass_ring = DelayMatchedBypassRing::new(primary_delay_frames);
    let mut ll_align_ring = DelayMatchedBypassRing::new(primary_delay_frames.saturating_sub(1));
    let mut ladder = AdaptiveLadderState::new();
    let mut fallback_ll: Option<DeepFilterFFI> = None;
    let mut fallback_ll_attempted = false;
    let mut applied_ll_atten_lim_bits = applied_atten_lim_bits;
    let mut applied_voice_hold = false;
    let mut applied_ll_voice_hold = false;
    let mut last_frame = Instant::now();
    #[cfg(target_os = "linux")]
    let mut busy_since = Instant::now();
    while !shared.stop.load(Ordering::Acquire) {
        #[cfg(test)]
        if shared.fault.load(Ordering::Acquire) == TestFault::Exit as u8 {
            return;
        }
        shared.work_wake.prepare_wait();
        if shared.stop.load(Ordering::Acquire) {
            break;
        }
        if input.len() < DEEPFILTER_FRAME_SIZE {
            let interval = poll_interval(last_frame.elapsed());
            #[cfg(test)]
            if interval == IDLE_POLL_INTERVAL {
                shared.idle_polls.fetch_add(1, Ordering::Relaxed);
            }
            shared.work_wake.wait_timeout(interval);
            #[cfg(target_os = "linux")]
            {
                busy_since = Instant::now();
            }
            continue;
        }
        last_frame = Instant::now();
        // RTKit kills a realtime thread that never blocks with SIGXCPU, and a
        // model that cannot keep up always finds another frame waiting.
        #[cfg(target_os = "linux")]
        if let Some(limit) = super::worker_hooks::busy_limit() {
            if busy_since.elapsed() >= limit {
                std::thread::sleep(POLL_INTERVAL);
                busy_since = Instant::now();
            }
        }
        input.read(&mut frame);
        let adaptive_enabled = shared.adaptive_ladder_enabled.load(Ordering::Relaxed);
        if adaptive_enabled {
            bypass_ring.process_frame(&frame, &mut bypass_out);
        } else if ladder.set_disabled() {
            df_reset(&mut df);
            shared
                .adaptive_ladder_tier
                .store(AdaptiveLadderTier::Standard.as_u8(), Ordering::Relaxed);
        }

        let target_atten_bits = shared.attenuation_limit_db.load(Ordering::Relaxed);
        if target_atten_bits != applied_atten_lim_bits {
            let target_atten = f32::from_bits(target_atten_bits);
            if target_atten.is_finite() {
                df.set_atten_lim(target_atten);
                applied_atten_lim_bits = target_atten_bits;
            }
        }
        let target_voice_hold = shared.voice_hold_enabled.load(Ordering::Relaxed);
        if target_voice_hold != applied_voice_hold {
            df_set_voice_hold_enabled(&mut df, target_voice_hold);
            applied_voice_hold = target_voice_hold;
        }

        let can_try_fallback_ll = primary_delay_frames > 1
            && (fallback_ll.is_some()
                || (!fallback_ll_attempted && shared.has_fallback_ll_path.load(Ordering::Acquire)));

        if adaptive_enabled && ladder.tier() == AdaptiveLadderTier::Bypass {
            let next_tier = ladder.record_bypass_frame(can_try_fallback_ll);
            if next_tier != AdaptiveLadderTier::Bypass {
                if next_tier == AdaptiveLadderTier::LowLatency {
                    if let Some(ll) = fallback_ll.as_mut() {
                        df_reset(ll);
                        ll_align_ring.reset();
                    } else {
                        ladder.set_disabled();
                        df_reset(&mut df);
                    }
                } else {
                    df_reset(&mut df);
                }
                shared
                    .adaptive_ladder_tier
                    .store(ladder.tier().as_u8(), Ordering::Relaxed);
            }
            if output.write(&bypass_out) != DEEPFILTER_FRAME_SIZE {
                shared.failure.store(
                    DeepFilterProcessError::OutputSizeMismatch.code(),
                    Ordering::Release,
                );
                shared.notify_done();
                return;
            }
            shared.inferred_frames.fetch_add(1, Ordering::Release);
            shared.notify_done();
            continue;
        }

        let use_ll = adaptive_enabled && ladder.tier() == AdaptiveLadderTier::LowLatency;
        if use_ll {
            if let Some(ll) = fallback_ll.as_mut() {
                if target_atten_bits != applied_ll_atten_lim_bits {
                    let target_atten = f32::from_bits(target_atten_bits);
                    if target_atten.is_finite() {
                        ll.set_atten_lim(target_atten);
                        applied_ll_atten_lim_bits = target_atten_bits;
                    }
                }
                if target_voice_hold != applied_ll_voice_hold {
                    df_set_voice_hold_enabled(ll, target_voice_hold);
                    applied_ll_voice_hold = target_voice_hold;
                }
            }
        }

        let speech_hint = if target_voice_hold {
            decode_speech_hint(shared.speech_active_hint.load(Ordering::Relaxed))
        } else {
            None
        };
        let started = Instant::now();
        let inference = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            #[cfg(test)]
            if shared.fault.load(Ordering::Acquire) == TestFault::Panic as u8 {
                panic!("injected worker panic");
            }
            if use_ll {
                if let Some(ll) = fallback_ll.as_mut() {
                    if target_voice_hold {
                        df_process_into_with_speech(ll, &mut frame, &mut ll_wet, speech_hint)
                    } else {
                        ll.process_into(&mut frame, &mut ll_wet)
                    }
                } else {
                    Err(DeepFilterProcessError::InferenceFailed)
                }
            } else if target_voice_hold {
                df_process_into_with_speech(&mut df, &mut frame, &mut wet, speech_hint)
            } else {
                df.process_into(&mut frame, &mut wet)
            }
        }));
        let elapsed_us = started.elapsed().as_micros().min(u128::from(u32::MAX)) as u32;
        shared
            .last_inference_us
            .store(elapsed_us, Ordering::Relaxed);
        let failure = match inference {
            Ok(Ok(_)) => {
                if use_ll {
                    ll_align_ring.process_frame(&ll_wet, &mut wet);
                }
                if target_voice_hold {
                    let count = if use_ll {
                        fallback_ll
                            .as_ref()
                            .map_or(0, df_voice_hold_restore_count)
                            .saturating_add(df_voice_hold_restore_count(&df))
                    } else {
                        df_voice_hold_restore_count(&df)
                    };
                    shared
                        .voice_hold_restore_count
                        .store(count, Ordering::Relaxed);
                }
                if adaptive_enabled {
                    let prev_tier = ladder.tier();
                    let next_tier = ladder.record_frame(true, elapsed_us, can_try_fallback_ll);
                    if next_tier != prev_tier {
                        if next_tier == AdaptiveLadderTier::LowLatency {
                            if fallback_ll.is_none() && !fallback_ll_attempted {
                                fallback_ll_attempted = true;
                                if let Some(path) = shared.fallback_ll_path.get() {
                                    fallback_ll =
                                        try_load_fallback_ll(path, applied_atten_lim_bits);
                                    applied_ll_atten_lim_bits = applied_atten_lim_bits;
                                    applied_ll_voice_hold = false;
                                }
                            }
                            if let Some(ll) = fallback_ll.as_mut() {
                                df_reset(ll);
                                ll_align_ring.reset();
                            } else {
                                ladder.enter_bypass_fallback();
                            }
                        } else if next_tier == AdaptiveLadderTier::Standard {
                            df_reset(&mut df);
                        }
                        shared
                            .adaptive_ladder_tier
                            .store(ladder.tier().as_u8(), Ordering::Relaxed);
                        shared
                            .adaptive_stepdown_count
                            .store(ladder.stepdown_count(), Ordering::Relaxed);
                    }
                }
                if output.write(&wet) != DEEPFILTER_FRAME_SIZE {
                    DeepFilterProcessError::OutputSizeMismatch
                } else {
                    shared.inferred_frames.fetch_add(1, Ordering::Release);
                    shared.notify_done();
                    continue;
                }
            }
            Ok(Err(error)) => error,
            Err(_) => DeepFilterProcessError::WorkerPanicked,
        };
        shared.failure.store(failure.code(), Ordering::Release);
        shared.notify_done();
        return;
    }
}

#[cfg(test)]
mod speech_hint_tests {
    use super::*;

    #[test]
    fn clear_speech_active_hint_resets_to_unset() {
        let shared = Arc::new(WorkerShared::default());
        let (input, _worker_input) = AudioRingBuffer::new(DEEPFILTER_FRAME_SIZE).split();
        let (_worker_output, output) = AudioRingBuffer::new(DEEPFILTER_FRAME_SIZE).split();
        let worker = InferenceWorker {
            shared: Arc::clone(&shared),
            input,
            output,
        };

        assert_eq!(
            decode_speech_hint(shared.speech_active_hint.load(Ordering::Relaxed)),
            None
        );

        worker.set_speech_active_hint(true);
        assert_eq!(
            shared.speech_active_hint.load(Ordering::Relaxed),
            SPEECH_HINT_TRUE
        );
        assert_eq!(
            decode_speech_hint(shared.speech_active_hint.load(Ordering::Relaxed)),
            Some(true)
        );

        worker.clear_speech_active_hint();
        assert_eq!(
            shared.speech_active_hint.load(Ordering::Relaxed),
            SPEECH_HINT_UNSET
        );
        assert_eq!(
            decode_speech_hint(shared.speech_active_hint.load(Ordering::Relaxed)),
            None
        );

        worker.set_speech_active_hint(false);
        assert_eq!(
            shared.speech_active_hint.load(Ordering::Relaxed),
            SPEECH_HINT_FALSE
        );
        assert_eq!(
            decode_speech_hint(shared.speech_active_hint.load(Ordering::Relaxed)),
            Some(false)
        );

        worker.clear_speech_active_hint();
        assert_eq!(
            shared.speech_active_hint.load(Ordering::Relaxed),
            SPEECH_HINT_UNSET
        );
        assert_eq!(
            decode_speech_hint(shared.speech_active_hint.load(Ordering::Relaxed)),
            None
        );
    }
}
