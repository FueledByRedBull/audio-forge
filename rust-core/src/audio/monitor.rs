//! Secondary headphone monitoring ("Listen to myself") playback stream.
//!
//! Runs completely independently from the primary Discord / virtual-cable
//! output stream. A monitor device failure or stall never blocks, slows down,
//! or triggers recovery on the main output path.

use cpal::traits::{DeviceTrait, StreamTrait};
use cpal::{FromSample, SizedSample, Stream, StreamConfig};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use super::buffer::AudioConsumer;
use super::input::{AudioDeviceInfo, AudioError};
use super::output::{AudioOutput, OutputStreamSetup};

/// Maximum queued audio kept in the monitor ring before excess oldest frames
/// are trimmed back to the active target backlog to hold sidetone latency low
/// across mismatched hardware clocks.
const MONITOR_MAX_BACKLOG_MS: usize = 40;
const MONITOR_TARGET_BACKLOG_MS: usize = 10;
#[cfg(windows)]
const MONITOR_LOW_PERIOD_MAX_BACKLOG_MS: usize = 24;
#[cfg(windows)]
const MONITOR_LOW_PERIOD_TARGET_BACKLOG_MS: usize = 4;
/// Gentle fractional rate trim ceiling (+/-0.25%, <4 cents) to absorb USB
/// crystal clock skew continuously without clicks or hard drops.
const MONITOR_MAX_DRIFT_RATIO: f64 = 0.0025;
/// Critically damped PI gains ($\zeta = 1/\sqrt{2}$, $\omega_n = 1.5\text{ rad/s}$).
const MONITOR_PI_OMEGA_N: f64 = 1.5;
const MONITOR_PI_KP: f64 = std::f64::consts::SQRT_2 * MONITOR_PI_OMEGA_N;
const MONITOR_PI_KI: f64 = MONITOR_PI_OMEGA_N * MONITOR_PI_OMEGA_N;
/// Realistic crystal clock skew bound for the PI integrator (+/-500 ppm).
const MONITOR_PI_MAX_INTEGRAL: f64 = 500.0e-6;
/// Queue error smoothing time constant in milliseconds.
const MONITOR_DRIFT_EMA_TAU_MS: f64 = 60.0;
/// Gain smoothing time constant (4 ms) and underrun decay time constant (1.4 ms).
const MONITOR_GAIN_SMOOTH_TAU_S: f64 = 0.004;
const MONITOR_UNDERRUN_DECAY_TAU_S: f64 = 0.0014;
const MONITOR_SCRATCH_CAPACITY: usize = 4096;

/// 4-point cubic Hermite (Catmull-Rom) interpolation between `y1` (t=0) and `y2` (t=1).
#[inline]
fn cubic_hermite(y0: f32, y1: f32, y2: f32, y3: f32, t: f32) -> f32 {
    let c0 = y1;
    let c1 = 0.5 * (y2 - y0);
    let c2 = y0 - 2.5 * y1 + 2.0 * y2 - 0.5 * y3;
    let c3 = 0.5 * (y3 - y0) + 1.5 * (y1 - y2);
    ((c3 * t + c2) * t + c1) * t + c0
}

pub(crate) const MONITOR_ERR_NONE: u32 = 0;
pub(crate) const MONITOR_ERR_DEVICE_UNAVAILABLE: u32 = 1;
pub(crate) const MONITOR_ERR_STREAM_INVALIDATED: u32 = 2;

/// Decode an atomic monitor error code into a human-readable message off the
/// audio thread.
pub(crate) fn monitor_error_message(code: u32) -> Option<&'static str> {
    match code {
        MONITOR_ERR_NONE => None,
        MONITOR_ERR_DEVICE_UNAVAILABLE => {
            Some("Headphone device disconnected or became unavailable")
        }
        MONITOR_ERR_STREAM_INVALIDATED => Some("Headphone audio stream was invalidated"),
        _ => Some("Headphone audio stream failed"),
    }
}

fn classify_stream_error(error: &cpal::Error) -> Option<u32> {
    match error.kind() {
        cpal::ErrorKind::DeviceNotAvailable => Some(MONITOR_ERR_DEVICE_UNAVAILABLE),
        cpal::ErrorKind::StreamInvalidated => Some(MONITOR_ERR_STREAM_INVALIDATED),
        _ => None,
    }
}

/// Monitor stream error callback: count every error; a device loss or an
/// invalidated stream also publishes its code and stops monitoring.
fn handle_monitor_stream_error(
    error: &cpal::Error,
    error_count: &AtomicU64,
    error_code: &AtomicU32,
    enabled: &AtomicBool,
    failed: &AtomicBool,
) {
    // RT_REGION_START: monitor_error_callback
    error_count.fetch_add(1, Ordering::Relaxed);
    if let Some(code) = classify_stream_error(error) {
        error_code.store(code, Ordering::Release);
        enabled.store(false, Ordering::Release);
        failed.store(true, Ordering::Release);
    }
    // RT_REGION_END: monitor_error_callback
}

/// Wraps the monitor ring's consumer so dropping the CPAL stream hands the
/// consumer back to `MonitorShared::consumer`, allowing repeated ON/OFF toggles
/// while the DSP loop stays running.
pub(crate) struct ReclaimableConsumer {
    consumer: Option<AudioConsumer>,
    return_slot: Arc<Mutex<Option<AudioConsumer>>>,
}

impl ReclaimableConsumer {
    pub(crate) fn new(
        consumer: AudioConsumer,
        return_slot: Arc<Mutex<Option<AudioConsumer>>>,
    ) -> Self {
        Self {
            consumer: Some(consumer),
            return_slot,
        }
    }

    #[inline]
    fn consumer_mut(&mut self) -> Option<&mut AudioConsumer> {
        self.consumer.as_mut()
    }
}

impl Drop for ReclaimableConsumer {
    fn drop(&mut self) {
        if let Some(consumer) = self.consumer.take() {
            let mut slot = self
                .return_slot
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            if slot.is_none() {
                *slot = Some(consumer);
            }
        }
    }
}

/// Real-time callback state for the secondary headphone monitor stream.
pub(crate) struct MonitorRenderer {
    consumer: ReclaimableConsumer,
    num_channels: usize,
    source_sample_rate: u32,
    target_sample_rate: u32,
    rate_step: f64,
    phase: f64,
    history: [f32; 4],
    history_filled: u8,
    drift_error_ema: f64,
    drift_integral_ratio: f64,
    gain_alpha: f32,
    underrun_decay: f32,
    target_backlog_ms: usize,
    max_backlog_ms: usize,
    current_gain: f32,
    last_output: f32,
    scratch: Vec<f32>,
    scratch_pos: usize,
    scratch_len: usize,
    last_frames: usize,
    cached_ema_alpha: f64,
    mute_fade_len: usize,
    mute_fade_pos: usize,
    mute_fade_start: f32,
    mute_fading: bool,
    gain_bits: Arc<AtomicU32>,
    recording_active: Arc<AtomicBool>,
    output_muted: Arc<AtomicBool>,
    enabled: Arc<AtomicBool>,
    flush_epoch: Arc<AtomicU64>,
    seen_flush_epoch: u64,
}

impl MonitorRenderer {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        consumer: ReclaimableConsumer,
        num_channels: usize,
        source_sample_rate: u32,
        target_sample_rate: u32,
        gain_bits: Arc<AtomicU32>,
        recording_active: Arc<AtomicBool>,
        output_muted: Arc<AtomicBool>,
        enabled: Arc<AtomicBool>,
        flush_epoch: Arc<AtomicU64>,
    ) -> Self {
        let src = source_sample_rate.max(1);
        let dst = target_sample_rate.max(1);
        let dst_f = f64::from(dst);
        let seen_flush_epoch = flush_epoch.load(Ordering::Acquire);
        Self {
            consumer,
            num_channels: num_channels.max(1),
            source_sample_rate: src,
            target_sample_rate: dst,
            rate_step: f64::from(src) / dst_f,
            phase: 0.0,
            history: [0.0; 4],
            history_filled: 0,
            drift_error_ema: 0.0,
            drift_integral_ratio: 0.0,
            gain_alpha: (1.0 - (-1.0 / (MONITOR_GAIN_SMOOTH_TAU_S * dst_f)).exp()) as f32,
            underrun_decay: (-1.0 / (MONITOR_UNDERRUN_DECAY_TAU_S * dst_f)).exp() as f32,
            target_backlog_ms: MONITOR_TARGET_BACKLOG_MS,
            max_backlog_ms: MONITOR_MAX_BACKLOG_MS,
            current_gain: 0.0,
            last_output: 0.0,
            scratch: vec![0.0; MONITOR_SCRATCH_CAPACITY],
            scratch_pos: 0,
            scratch_len: 0,
            last_frames: 0,
            cached_ema_alpha: 0.0,
            mute_fade_len: (((u64::from(dst) * 3) + 1000) / 2000).max(1) as usize,
            mute_fade_pos: 0,
            mute_fade_start: 0.0,
            mute_fading: false,
            gain_bits,
            recording_active,
            output_muted,
            enabled,
            flush_epoch,
            seen_flush_epoch,
        }
    }

    #[cfg(windows)]
    fn set_backlog_window_ms(&mut self, target_ms: usize, max_ms: usize) {
        self.target_backlog_ms = target_ms;
        self.max_backlog_ms = max_ms;
    }

    #[inline]
    fn reset_resampler_state(&mut self) {
        self.phase = 0.0;
        self.history = [0.0; 4];
        self.history_filled = 0;
        self.drift_error_ema = 0.0;
        self.drift_integral_ratio = 0.0;
        self.scratch_pos = 0;
        self.scratch_len = 0;
    }

    #[inline]
    fn push_history(&mut self, sample: f32) {
        let s = if sample.is_finite() { sample } else { 0.0 };
        if self.history_filled == 0 {
            self.history = [s; 4];
            self.history_filled = 1;
        } else {
            self.history[0] = self.history[1];
            self.history[1] = self.history[2];
            self.history[2] = self.history[3];
            self.history[3] = s;
            self.history_filled = self.history_filled.saturating_add(1).min(4);
        }
    }

    #[inline]
    fn convert_sample<T: SizedSample + FromSample<f32>>(sample: f32) -> T {
        let clamped = if sample.is_finite() {
            sample.clamp(-1.0, 1.0)
        } else {
            0.0
        };
        T::from_sample(clamped)
    }

    #[inline]
    fn next_sample(&mut self) -> Option<f32> {
        if self.scratch_pos >= self.scratch_len {
            let consumer = self.consumer.consumer_mut()?;
            let read = consumer.read(&mut self.scratch);
            if read == 0 {
                self.scratch_pos = 0;
                self.scratch_len = 0;
                return None;
            }
            self.scratch_pos = 0;
            self.scratch_len = read;
        }
        let sample = self.scratch[self.scratch_pos];
        self.scratch_pos += 1;
        Some(sample)
    }

    fn drain_consumer(&mut self, max_samples: usize) {
        let Some(consumer) = self.consumer.consumer_mut() else {
            return;
        };
        let mut remaining = max_samples;
        while remaining > 0 {
            let batch = remaining.min(self.scratch.len());
            let read = consumer.read(&mut self.scratch[..batch]);
            if read == 0 {
                break;
            }
            remaining -= read;
            if read < batch {
                break;
            }
        }
    }

    pub(crate) fn render<T>(&mut self, data: &mut [T])
    where
        T: SizedSample + FromSample<f32>,
    {
        // RT_REGION_START: monitor_output_callback
        let num_channels = self.num_channels;
        let frames = data.len() / num_channels;
        if frames == 0 {
            return;
        }

        let epoch = self.flush_epoch.load(Ordering::Acquire);
        if epoch != self.seen_flush_epoch {
            self.seen_flush_epoch = epoch;
            let stale = self
                .consumer
                .consumer_mut()
                .map_or(0, |consumer| consumer.len());
            if stale > 0 {
                self.drain_consumer(stale);
            }
            self.reset_resampler_state();
            self.current_gain = 0.0;
            self.last_output = 0.0;
        }

        let muted = !self.enabled.load(Ordering::Acquire)
            || self.recording_active.load(Ordering::Relaxed)
            || self.output_muted.load(Ordering::Relaxed);
        if muted {
            let avail = self
                .consumer
                .consumer_mut()
                .map_or(0, |consumer| consumer.len());
            if avail > 0 {
                self.drain_consumer(avail);
            }
            if !self.mute_fading && self.last_output.abs() > 1.0e-5 {
                self.mute_fading = true;
                self.mute_fade_pos = 0;
                self.mute_fade_start = self.last_output;
            }
            self.reset_resampler_state();
            self.current_gain = 0.0;
            self.last_output = 0.0;
            let silence = Self::convert_sample::<T>(0.0);
            if self.mute_fading {
                let fade_len = self.mute_fade_len.max(1);
                for frame in 0..frames {
                    let sample = if self.mute_fade_pos < fade_len {
                        let t = (self.mute_fade_pos + 1) as f32 / fade_len as f32;
                        self.mute_fade_pos += 1;
                        self.mute_fade_start * (1.0 - t)
                    } else {
                        0.0
                    };
                    let converted = Self::convert_sample::<T>(sample);
                    let base = frame * num_channels;
                    for ch in 0..num_channels {
                        data[base + ch] = converted;
                    }
                }
                if self.mute_fade_pos >= fade_len {
                    self.mute_fading = false;
                    self.mute_fade_pos = 0;
                    self.mute_fade_start = 0.0;
                }
            } else {
                for slot in data.iter_mut() {
                    *slot = silence;
                }
            }
            return;
        }
        self.mute_fading = false;
        self.mute_fade_pos = 0;
        self.mute_fade_start = 0.0;

        let max_backlog = (self.source_sample_rate as usize * self.max_backlog_ms) / 1000;
        let target_backlog = (self.source_sample_rate as usize * self.target_backlog_ms) / 1000;
        let buffered = self.scratch_len.saturating_sub(self.scratch_pos);
        let mut avail = self
            .consumer
            .consumer_mut()
            .map_or(0, |consumer| consumer.len())
            .saturating_add(buffered);
        if avail > max_backlog.max(target_backlog + 1) {
            let mut to_drop = avail - target_backlog;
            if to_drop >= buffered {
                to_drop -= buffered;
                self.drain_consumer(to_drop);
                self.reset_resampler_state();
            } else {
                self.scratch_pos += to_drop;
                self.phase = 0.0;
                self.history = [0.0; 4];
                self.history_filled = 0;
                self.drift_error_ema = 0.0;
                self.drift_integral_ratio = 0.0;
            }
            avail = target_backlog;
            // Smoothly ramp back in over ~4 ms so an emergency trim never clicks.
            self.current_gain = 0.0;
        }

        // Critically damped PI controller on smoothed queue fill error absorbs
        // sustained crystal clock skew with zero steady-state lag while staying
        // bounded to +/-0.25% (<4 cents).
        let dt_s = frames as f64 / f64::from(self.target_sample_rate);
        if frames != self.last_frames {
            self.last_frames = frames;
            self.cached_ema_alpha = 1.0 - (-(dt_s * 1000.0) / MONITOR_DRIFT_EMA_TAU_MS).exp();
        }
        let ema_alpha = self.cached_ema_alpha;
        let raw_error_samples = avail as f64 - target_backlog as f64;
        self.drift_error_ema += ema_alpha * (raw_error_samples - self.drift_error_ema);
        let error_sec = self.drift_error_ema / f64::from(self.source_sample_rate);
        let raw_p = MONITOR_PI_KP * error_sec;
        let candidate_i = (self.drift_integral_ratio + MONITOR_PI_KI * error_sec * dt_s)
            .clamp(-MONITOR_PI_MAX_INTEGRAL, MONITOR_PI_MAX_INTEGRAL);
        let combined = raw_p + candidate_i;
        let drift_ratio = if combined.abs() <= MONITOR_MAX_DRIFT_RATIO
            || combined.signum() != error_sec.signum()
        {
            self.drift_integral_ratio = candidate_i;
            combined
        } else {
            (raw_p + self.drift_integral_ratio)
                .clamp(-MONITOR_MAX_DRIFT_RATIO, MONITOR_MAX_DRIFT_RATIO)
        };
        let effective_step = self.rate_step * (1.0 + drift_ratio);

        let raw_gain = f32::from_bits(self.gain_bits.load(Ordering::Relaxed));
        let target_gain = if raw_gain.is_finite() {
            raw_gain.clamp(0.0, 1.0)
        } else {
            0.0
        };

        for frame in 0..frames {
            self.current_gain += self.gain_alpha * (target_gain - self.current_gain);
            let mut produced = None;
            if self.consumer.consumer_mut().is_some() {
                while self.history_filled < 4 {
                    if let Some(first) = self.next_sample() {
                        self.push_history(first);
                    } else {
                        break;
                    }
                }
                if self.history_filled > 0 {
                    while self.phase >= 1.0 {
                        if let Some(next) = self.next_sample() {
                            self.push_history(next);
                            self.phase -= 1.0;
                        } else {
                            break;
                        }
                    }
                    if self.phase < 1.0 {
                        let frac = self.phase as f32;
                        let interp = cubic_hermite(
                            self.history[0],
                            self.history[1],
                            self.history[2],
                            self.history[3],
                            frac,
                        );
                        self.phase += effective_step;
                        let out = interp * self.current_gain;
                        self.last_output = out;
                        produced = Some(out);
                    }
                }
            }
            let mono = match produced {
                Some(out) => out,
                None => {
                    self.last_output *= self.underrun_decay;
                    self.last_output
                }
            };

            let converted = Self::convert_sample::<T>(mono);
            let base = frame * num_channels;
            for ch in 0..num_channels {
                data[base + ch] = converted;
            }
        }
        // RT_REGION_END: monitor_output_callback
    }
}

enum MonitorBackend {
    Cpal(Stream),
    #[cfg(windows)]
    LowPeriod(super::wasapi_render::LowPeriodStream),
}

/// Active headphone monitor playback stream.
pub(crate) struct MonitorStream {
    stream: MonitorBackend,
    device_info: AudioDeviceInfo,
}

impl MonitorStream {
    pub(crate) fn resolve_setup(
        device_name: Option<&str>,
        name_ordinal: u32,
        endpoint_id: Option<&str>,
    ) -> Result<OutputStreamSetup, AudioError> {
        match device_name {
            Some(name) => {
                AudioOutput::from_named_device_identity_setup(name, name_ordinal, endpoint_id)
            }
            None => AudioOutput::from_default_device_setup(),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn open_resolved(
        setup: OutputStreamSetup,
        source_sample_rate: u32,
        consumer: ReclaimableConsumer,
        gain_bits: Arc<AtomicU32>,
        recording_active: Arc<AtomicBool>,
        output_muted: Arc<AtomicBool>,
        enabled: Arc<AtomicBool>,
        flush_epoch: Arc<AtomicU64>,
        failed: Arc<AtomicBool>,
        error_code: Arc<AtomicU32>,
        error_count: Arc<AtomicU64>,
    ) -> Result<Self, AudioError> {
        let sample_format = setup.supported_config.sample_format();
        let stream_config: StreamConfig = setup.supported_config.config();
        let renderer = MonitorRenderer::new(
            consumer,
            setup.device_info.channels as usize,
            source_sample_rate,
            setup.device_info.sample_rate,
            gain_bits,
            recording_active,
            output_muted,
            Arc::clone(&enabled),
            flush_epoch,
        );

        #[cfg(windows)]
        let renderer = {
            let mut renderer = renderer;
            let opted_out = std::env::var_os("AUDIOFORGE_FIXED_OUTPUT_BUFFER_FRAMES").is_some();
            if let Some(endpoint_id) = setup.device_info.endpoint_id.clone().filter(|_| !opted_out)
            {
                renderer.set_backlog_window_ms(
                    MONITOR_LOW_PERIOD_TARGET_BACKLOG_MS,
                    MONITOR_LOW_PERIOD_MAX_BACKLOG_MS,
                );
                match super::wasapi_render::LowPeriodStream::open_monitor(
                    endpoint_id,
                    setup.device_info.name.clone(),
                    setup.device_info.sample_rate,
                    setup.device_info.channels,
                    renderer,
                    Arc::clone(&enabled),
                    Arc::clone(&failed),
                    Arc::clone(&error_code),
                    Arc::clone(&error_count),
                ) {
                    super::wasapi_render::MonitorOpened::Running(stream) => {
                        stream.start();
                        return Ok(Self {
                            stream: MonitorBackend::LowPeriod(stream),
                            device_info: setup.device_info,
                        });
                    }
                    super::wasapi_render::MonitorOpened::Declined { renderer: returned } => {
                        renderer = *returned;
                        renderer.set_backlog_window_ms(
                            MONITOR_TARGET_BACKLOG_MS,
                            MONITOR_MAX_BACKLOG_MS,
                        );
                    }
                }
            }
            renderer
        };

        let stream = dispatch_sample_format!(
            sample_format,
            S => Self::build_stream::<S>(
                setup.device,
                stream_config,
                renderer,
                enabled,
                failed,
                error_code,
                error_count,
            ),
            _ => Err(AudioError::UnsupportedSampleFormat(sample_format.to_string()))
        )?;
        stream
            .play()
            .map_err(|e| AudioError::PlayStream(e.to_string()))?;
        Ok(Self {
            stream: MonitorBackend::Cpal(stream),
            device_info: setup.device_info,
        })
    }

    fn build_stream<T>(
        device: cpal::Device,
        stream_config: StreamConfig,
        mut renderer: MonitorRenderer,
        enabled: Arc<AtomicBool>,
        failed: Arc<AtomicBool>,
        error_code: Arc<AtomicU32>,
        error_count: Arc<AtomicU64>,
    ) -> Result<Stream, AudioError>
    where
        T: SizedSample + FromSample<f32>,
    {
        device
            .build_output_stream(
                stream_config,
                move |data: &mut [T], _: &cpal::OutputCallbackInfo| renderer.render(data),
                move |err| {
                    handle_monitor_stream_error(&err, &error_count, &error_code, &enabled, &failed)
                },
                None,
            )
            .map_err(|e| AudioError::BuildStream(e.to_string()))
    }

    pub(crate) fn device_info(&self) -> &AudioDeviceInfo {
        &self.device_info
    }

    pub(crate) fn pause(&self) {
        match &self.stream {
            MonitorBackend::Cpal(stream) => {
                let _ = stream.pause();
            }
            #[cfg(windows)]
            MonitorBackend::LowPeriod(stream) => {
                stream.pause();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audio::buffer::AudioRingBuffer;

    struct MonitorHarness {
        producer: crate::audio::buffer::AudioProducer,
        renderer: MonitorRenderer,
        slot: Arc<Mutex<Option<AudioConsumer>>>,
        recording: Arc<AtomicBool>,
        muted: Arc<AtomicBool>,
        flush_epoch: Arc<AtomicU64>,
    }

    fn make_renderer(
        source_rate: u32,
        target_rate: u32,
        channels: usize,
        gain: f32,
    ) -> MonitorHarness {
        let rb = AudioRingBuffer::new(source_rate as usize);
        let (producer, consumer) = rb.split();
        let slot = Arc::new(Mutex::new(None));
        let recording = Arc::new(AtomicBool::new(false));
        let muted = Arc::new(AtomicBool::new(false));
        let enabled = Arc::new(AtomicBool::new(true));
        let flush_epoch = Arc::new(AtomicU64::new(0));
        let renderer = MonitorRenderer::new(
            ReclaimableConsumer::new(consumer, Arc::clone(&slot)),
            channels,
            source_rate,
            target_rate,
            Arc::new(AtomicU32::new(gain.to_bits())),
            Arc::clone(&recording),
            Arc::clone(&muted),
            enabled,
            Arc::clone(&flush_epoch),
        );
        MonitorHarness {
            producer,
            renderer,
            slot,
            recording,
            muted,
            flush_epoch,
        }
    }

    #[test]
    fn monitor_renderer_plays_stereo_with_gain_and_reclaims_consumer_on_drop() {
        let mut h = make_renderer(48_000, 48_000, 2, 0.5);
        // Feed in realistic 512-frame callbacks so the queue stays inside the
        // 40 ms max backlog window while settling past the 4 ms gain ramp.
        let input = vec![0.8_f32; 520];
        let mut out = vec![0.0_f32; 512 * 2];
        for _ in 0..4 {
            h.producer.write(&input);
            crate::test_alloc::assert_no_allocations("monitor render 1:1", || {
                h.renderer.render(&mut out);
            });
        }
        // After smooth gain ramp (~4 ms = ~192 frames), output settles near 0.8 * 0.5 = 0.4.
        let tail_left = out[out.len() - 2];
        let tail_right = out[out.len() - 1];
        assert!((tail_left - 0.4).abs() < 0.01, "tail_left={tail_left}");
        assert_eq!(tail_left, tail_right);

        assert!(h.slot.lock().unwrap().is_none());
        drop(h.renderer);
        assert!(h.slot.lock().unwrap().is_some());
    }

    #[test]
    fn monitor_renderer_resamples_across_rates_and_trims_excess_backlog() {
        for target_rate in [44_100_u32, 96_000_u32] {
            let mut h = make_renderer(48_000, target_rate, 2, 1.0);
            // Push 200 ms (> 55 ms max backlog) to verify excess backlog is trimmed.
            let input: Vec<f32> = (0..9_600).map(|i| 0.5 * (i as f32 * 0.05).sin()).collect();
            h.producer.write(&input);

            let mut out = vec![0.0_f32; 512 * 2];
            crate::test_alloc::assert_no_allocations("monitor render resampled", || {
                h.renderer.render(&mut out);
            });
            assert!(out.iter().all(|s| s.is_finite()));
            assert!(out.iter().any(|s| s.abs() > 0.05));
            let remaining = h.renderer.consumer.consumer_mut().unwrap().len();
            assert!(
                remaining <= (48_000 * MONITOR_MAX_BACKLOG_MS) / 1000,
                "target_rate={target_rate} remaining={remaining}"
            );
        }
    }

    #[test]
    fn monitor_renderer_silences_and_drains_when_muted_or_recording() {
        let mut h = make_renderer(48_000, 48_000, 1, 1.0);
        h.producer.write(&vec![0.7_f32; 1024]);
        let mut out = vec![0.0_f32; 512];
        h.renderer.render(&mut out);
        assert!(out[511].abs() > 0.5);

        h.muted.store(true, Ordering::Relaxed);
        h.producer.write(&vec![0.9_f32; 1024]);
        let mut muted_out = vec![1.0_f32; 512];
        h.renderer.render(&mut muted_out);
        let fade_len = h.renderer.mute_fade_len;
        assert!(muted_out[0].abs() <= out[511].abs() + 1e-6);
        assert!(muted_out[fade_len..].iter().all(|&s| s == 0.0));
        assert_eq!(h.renderer.consumer.consumer_mut().unwrap().len(), 0);

        h.muted.store(false, Ordering::Relaxed);
        h.recording.store(true, Ordering::Relaxed);
        h.producer.write(&vec![0.9_f32; 1024]);
        let mut rec_out = vec![1.0_f32; 512];
        h.renderer.render(&mut rec_out);
        assert!(rec_out.iter().all(|&s| s == 0.0));
        assert_eq!(h.renderer.consumer.consumer_mut().unwrap().len(), 0);

        // A flush epoch bump across a quick mute->unmute invalidates stale queued samples.
        h.recording.store(false, Ordering::Relaxed);
        h.producer.write(&vec![0.9_f32; 512]);
        h.flush_epoch.fetch_add(1, Ordering::Release);
        let mut flushed_out = vec![1.0_f32; 256];
        h.renderer.render(&mut flushed_out);
        assert!(flushed_out.iter().all(|&s| s == 0.0));
        assert_eq!(h.renderer.consumer.consumer_mut().unwrap().len(), 0);
    }

    #[test]
    fn monitor_renderer_absorbs_sustained_clock_drift_without_dropping() {
        let mut h = make_renderer(48_000, 48_000, 1, 1.0);
        // Pre-fill target backlog (10 ms = 480 samples).
        h.producer.write(&vec![0.5_f32; 480]);
        // Simulate a 200 ppm slower headphone clock: producer delivers 480 samples
        // every 10 ms while headphone consumes 479 samples every ~10 ms for 3 seconds.
        let mut out = vec![0.0_f32; 479];
        let mut max_seen_backlog = 0usize;
        for _ in 0..300 {
            h.producer.write(&vec![0.5_f32; 480]);
            let avail_before = h.renderer.consumer.consumer_mut().unwrap().len();
            max_seen_backlog = max_seen_backlog.max(avail_before);
            h.renderer.render(&mut out);
        }
        assert!(
            max_seen_backlog < (48_000 * MONITOR_MAX_BACKLOG_MS) / 1000,
            "PI drift control should stay well below hard trim: max={max_seen_backlog}"
        );
    }

    #[test]
    fn monitor_renderer_cubic_hermite_beats_linear_on_high_frequency_sine() {
        let sample_rate = 48_000.0_f32;
        let freq = 10_000.0_f32;
        let n = 480;
        let sig = |i: f32| (2.0 * std::f32::consts::PI * freq * i / sample_rate).sin();
        let mut hermite_err = 0.0_f32;
        let mut linear_err = 0.0_f32;
        for i in 2..(n - 2) {
            let y0 = sig((i - 1) as f32);
            let y1 = sig(i as f32);
            let y2 = sig((i + 1) as f32);
            let y3 = sig((i + 2) as f32);
            let exact = sig(i as f32 + 0.5);
            let h = cubic_hermite(y0, y1, y2, y3, 0.5);
            let l = 0.5 * (y1 + y2);
            hermite_err = hermite_err.max((h - exact).abs());
            linear_err = linear_err.max((l - exact).abs());
        }
        assert!(
            hermite_err < linear_err * 0.35,
            "hermite_err={hermite_err} linear_err={linear_err}"
        );
    }

    #[test]
    fn monitor_stream_error_counts_every_error_and_fails_only_on_device_loss() {
        let (unclassified, device_lost) = (
            cpal::Error::new(cpal::ErrorKind::Xrun),
            cpal::Error::new(cpal::ErrorKind::DeviceNotAvailable),
        );
        let count = AtomicU64::new(0);
        let code = AtomicU32::new(MONITOR_ERR_NONE);
        let enabled = AtomicBool::new(true);
        let failed = AtomicBool::new(false);

        handle_monitor_stream_error(&unclassified, &count, &code, &enabled, &failed);
        assert_eq!(count.load(Ordering::Relaxed), 1);
        assert_eq!(code.load(Ordering::Relaxed), MONITOR_ERR_NONE);
        assert!(enabled.load(Ordering::Relaxed));
        assert!(!failed.load(Ordering::Relaxed));

        handle_monitor_stream_error(&device_lost, &count, &code, &enabled, &failed);
        assert_eq!(count.load(Ordering::Relaxed), 2);
        assert_eq!(code.load(Ordering::Relaxed), MONITOR_ERR_DEVICE_UNAVAILABLE);
        assert!(!enabled.load(Ordering::Relaxed));
        assert!(failed.load(Ordering::Relaxed));
    }

    #[cfg(windows)]
    #[test]
    fn monitor_low_period_backlog_targets_4ms_and_trims_above_24ms() {
        assert_eq!(MONITOR_LOW_PERIOD_TARGET_BACKLOG_MS, 4);
        assert_eq!(MONITOR_LOW_PERIOD_MAX_BACKLOG_MS, 24);
        assert_eq!((48_000 * MONITOR_LOW_PERIOD_TARGET_BACKLOG_MS) / 1000, 192);
        assert_eq!((48_000 * MONITOR_LOW_PERIOD_MAX_BACKLOG_MS) / 1000, 1152);

        let mut h = make_renderer(48_000, 48_000, 1, 1.0);
        h.renderer.set_backlog_window_ms(
            MONITOR_LOW_PERIOD_TARGET_BACKLOG_MS,
            MONITOR_LOW_PERIOD_MAX_BACKLOG_MS,
        );
        // Push 40 ms (1920 samples) > 24 ms max backlog (1152) and render 96 samples (2 ms).
        h.producer.write(&vec![0.5_f32; 1920]);
        let mut out = vec![0.0_f32; 96];
        h.renderer.render(&mut out);
        let remaining = h.renderer.consumer.consumer_mut().unwrap().len()
            + h.renderer
                .scratch_len
                .saturating_sub(h.renderer.scratch_pos);
        // Trimmed back to 4 ms target (192 samples) minus ~96 rendered.
        assert!(remaining <= 192, "remaining={remaining}");
    }

    #[test]
    fn monitor_callback_region_is_rt_clean() {
        let source = include_str!("monitor.rs");
        let region = crate::rt_scan::marked_region(source, "monitor_output_callback");
        crate::rt_scan::assert_rt_clean("monitor.rs:monitor_output_callback", region);
        let err_region = crate::rt_scan::marked_region(source, "monitor_error_callback");
        crate::rt_scan::assert_rt_clean("monitor.rs:monitor_error_callback", err_region);
    }
}
