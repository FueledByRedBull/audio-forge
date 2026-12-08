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
use super::{stream_config_arg, StreamError};

/// Maximum queued audio kept in the monitor ring before excess oldest frames
/// are trimmed back to `MONITOR_TARGET_BACKLOG_MS` to hold sidetone latency low
/// across mismatched hardware clocks.
const MONITOR_MAX_BACKLOG_MS: usize = 55;
const MONITOR_TARGET_BACKLOG_MS: usize = 18;
/// Gentle fractional rate trim ceiling (+/-0.25%, <4 cents) to absorb USB
/// crystal clock skew continuously without clicks or hard drops.
const MONITOR_MAX_DRIFT_RATIO: f64 = 0.0025;
/// Per-frame gain smoothing factor (~4 ms at 48 kHz) to keep toggle and volume
/// changes click-free.
const MONITOR_GAIN_SMOOTH_ALPHA: f32 = 0.005;
/// Per-frame decay factor when the monitor ring underruns.
const MONITOR_UNDERRUN_DECAY: f32 = 0.985;
const MONITOR_SCRATCH_CAPACITY: usize = 4096;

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

#[cfg(windows)]
fn classify_stream_error(error: &StreamError) -> Option<u32> {
    match error {
        cpal::StreamError::DeviceNotAvailable => Some(MONITOR_ERR_DEVICE_UNAVAILABLE),
        cpal::StreamError::StreamInvalidated => Some(MONITOR_ERR_STREAM_INVALIDATED),
        _ => None,
    }
}

#[cfg(not(windows))]
fn classify_stream_error(error: &StreamError) -> Option<u32> {
    match error.kind() {
        cpal::ErrorKind::DeviceNotAvailable => Some(MONITOR_ERR_DEVICE_UNAVAILABLE),
        cpal::ErrorKind::StreamInvalidated => Some(MONITOR_ERR_STREAM_INVALIDATED),
        _ => None,
    }
}

/// Monitor stream error callback: count every error; a device loss or an
/// invalidated stream also publishes its code and stops monitoring.
fn handle_monitor_stream_error(
    error: &StreamError,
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
    rate_step: f64,
    phase: f64,
    prev_sample: f32,
    curr_sample: f32,
    has_curr: bool,
    current_gain: f32,
    last_output: f32,
    scratch: Vec<f32>,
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
        let seen_flush_epoch = flush_epoch.load(Ordering::Acquire);
        Self {
            consumer,
            num_channels: num_channels.max(1),
            source_sample_rate: src,
            rate_step: f64::from(src) / f64::from(dst),
            phase: 0.0,
            prev_sample: 0.0,
            curr_sample: 0.0,
            has_curr: false,
            current_gain: 0.0,
            last_output: 0.0,
            scratch: vec![0.0; MONITOR_SCRATCH_CAPACITY],
            gain_bits,
            recording_active,
            output_muted,
            enabled,
            flush_epoch,
            seen_flush_epoch,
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
    fn pop_one(consumer: &mut AudioConsumer) -> Option<f32> {
        let mut buf = [0.0_f32; 1];
        if consumer.read(&mut buf) == 1 {
            Some(buf[0])
        } else {
            None
        }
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
            self.has_curr = false;
            self.phase = 0.0;
            self.prev_sample = 0.0;
            self.curr_sample = 0.0;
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
            self.has_curr = false;
            self.phase = 0.0;
            self.prev_sample = 0.0;
            self.curr_sample = 0.0;
            self.current_gain = 0.0;
            self.last_output = 0.0;
            let silence = Self::convert_sample::<T>(0.0);
            for slot in data.iter_mut() {
                *slot = silence;
            }
            return;
        }

        let max_backlog = (self.source_sample_rate as usize * MONITOR_MAX_BACKLOG_MS) / 1000;
        let target_backlog = (self.source_sample_rate as usize * MONITOR_TARGET_BACKLOG_MS) / 1000;
        let mut avail = self
            .consumer
            .consumer_mut()
            .map_or(0, |consumer| consumer.len());
        if avail > max_backlog.max(target_backlog + 1) {
            self.drain_consumer(avail - target_backlog);
            avail = target_backlog;
            self.has_curr = false;
            self.phase = 0.0;
            // Smoothly ramp back in over ~4 ms so an emergency trim never clicks.
            self.current_gain = 0.0;
        }

        // Gently adjust the playback rate from queue fill (+/-0.25% max) so
        // sustained crystal clock drift between capture and headphone clocks
        // converges smoothly instead of periodically clicking or dropping.
        let drift_error = avail as f64 - target_backlog as f64;
        let drift_ratio = (drift_error / (f64::from(self.source_sample_rate) * 0.5))
            .clamp(-MONITOR_MAX_DRIFT_RATIO, MONITOR_MAX_DRIFT_RATIO);
        let effective_step = self.rate_step * (1.0 + drift_ratio);

        let raw_gain = f32::from_bits(self.gain_bits.load(Ordering::Relaxed));
        let target_gain = if raw_gain.is_finite() {
            raw_gain.clamp(0.0, 1.0)
        } else {
            0.0
        };

        for frame in 0..frames {
            self.current_gain += MONITOR_GAIN_SMOOTH_ALPHA * (target_gain - self.current_gain);
            let mut produced = None;
            if let Some(consumer) = self.consumer.consumer_mut() {
                if !self.has_curr {
                    if let Some(first) = Self::pop_one(consumer) {
                        self.prev_sample = self.curr_sample;
                        self.curr_sample = if first.is_finite() { first } else { 0.0 };
                        self.has_curr = true;
                    }
                }
                if self.has_curr {
                    while self.phase >= 1.0 {
                        if let Some(next) = Self::pop_one(consumer) {
                            self.prev_sample = self.curr_sample;
                            self.curr_sample = if next.is_finite() { next } else { 0.0 };
                            self.phase -= 1.0;
                        } else {
                            break;
                        }
                    }
                    if self.phase < 1.0 {
                        let frac = self.phase as f32;
                        let interp =
                            self.prev_sample + frac * (self.curr_sample - self.prev_sample);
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
                    self.last_output *= MONITOR_UNDERRUN_DECAY;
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

/// Active headphone monitor playback stream.
pub(crate) struct MonitorStream {
    stream: Stream,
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
            stream,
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
                stream_config_arg(&stream_config),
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
        let _ = self.stream.pause();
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
        // Provide slight headroom above 2048 frames since drift trim (+0.25% max)
        // advances slightly faster than 1:1 when the queue is above target backlog.
        let input = vec![0.8_f32; 2100];
        h.producer.write(&input);

        let mut out = vec![0.0_f32; 2048 * 2];
        crate::test_alloc::assert_no_allocations("monitor render 1:1", || {
            h.renderer.render(&mut out);
        });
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
        assert!(muted_out.iter().all(|&s| s == 0.0));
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
        // Pre-fill target backlog (~18 ms = 864 samples).
        h.producer.write(&vec![0.5_f32; 864]);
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
            "proportional drift control should stay well below hard trim: max={max_seen_backlog}"
        );
    }

    #[test]
    fn monitor_stream_error_counts_every_error_and_fails_only_on_device_loss() {
        #[cfg(windows)]
        let (unclassified, device_lost) = (
            cpal::StreamError::BufferUnderrun,
            cpal::StreamError::DeviceNotAvailable,
        );
        #[cfg(not(windows))]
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

    #[test]
    fn monitor_callback_region_is_rt_clean() {
        let source = include_str!("monitor.rs");
        let region = crate::rt_scan::marked_region(source, "monitor_output_callback");
        crate::rt_scan::assert_rt_clean("monitor.rs:monitor_output_callback", region);
        let err_region = crate::rt_scan::marked_region(source, "monitor_error_callback");
        crate::rt_scan::assert_rt_clean("monitor.rs:monitor_error_callback", err_region);
    }
}
