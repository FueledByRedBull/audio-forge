//! Audio input capture using cpal with automatic resampling
//!
//! Real-time audio capture from microphone or line-in.
//! Supports any device sample rate with automatic resampling to 48 kHz.
//!
//! Adapted from Spectral Workbench project.

use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{
    BufferSize, Device, FromSample, Sample, SampleFormat, SizedSample, Stream, StreamConfig,
    SupportedStreamConfig,
};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicU8, Ordering};
use std::sync::{Arc, OnceLock};
use thiserror::Error;

use super::buffer::AudioProducer;
use super::clock::now_micros;
use super::device::{device_for_endpoint_id, device_name, persisted_endpoint_id};
use super::output::RawModeOutcome;
#[cfg(windows)]
use super::rt::store_rt_error;
use super::rt::RtErrorCode;
use super::wake_signal::WakeSignal;
#[cfg(windows)]
use super::wasapi_capture::{probe_standard_capture_buffer, CaptureOpened, LowPeriodCaptureStream};
use super::{
    find_48khz_config, handle_stream_error, requested_fixed_buffer_frames,
    supported_fixed_buffer_frames, validate_stream_format,
};

/// Target sample rate for internal processing
pub const TARGET_SAMPLE_RATE: u32 = 48000;
pub const INPUT_PHASE_WARNING_CORRELATION: f32 = -0.75;
/// Reference 48 kHz values; live streams scale with `device_sample_rate`.
#[cfg(test)]
const PHASE_SAFE_MAX_DELAY_SAMPLES: i32 = 8;
const PHASE_SAFE_MAX_DELAY_CAPACITY: usize = 32;
const PHASE_SAFE_MIN_CORRELATION: f32 = 0.35;
const PHASE_SAFE_MIN_IMPROVEMENT: f32 = 0.04;
/// Power-of-two ring capacity (covers `PHASE_SAFE_MAX_DELAY_CAPACITY + PHASE_SAFE_INTERPOLATION_LATENCY + 4`).
const PHASE_SAFE_HISTORY_SAMPLES: usize = 64;
const PHASE_SAFE_HISTORY_MASK: usize = PHASE_SAFE_HISTORY_SAMPLES - 1;
const PHASE_SAFE_INTERPOLATION_LATENCY: f32 = 2.0;
const PHASE_SAFE_CORR_CACHE_FRAMES: usize = 512;

/// Maximum fractional-delay search window (~167 us) scaled by device sample rate
/// within fixed compile-time capacity.
#[inline]
fn phase_safe_max_delay_samples(sample_rate: u32) -> i32 {
    ((f64::from(sample_rate.max(1)) * 167.0e-6).round() as i32)
        .clamp(1, PHASE_SAFE_MAX_DELAY_CAPACITY as i32)
}

/// Strategy transition crossfade length (~1.0 ms) scaled by device sample rate.
#[inline]
fn phase_safe_transition_samples(sample_rate: u32) -> usize {
    ((f64::from(sample_rate.max(1)) * 1.0e-3).round() as usize).max(1)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PhaseRescueStrategy {
    None = 0,
    PolarityFlip = 1,
    FractionalDelay = 2,
    MaxRmsFallback = 3,
}

impl PhaseRescueStrategy {
    pub fn from_u8(value: u8) -> Self {
        match value {
            1 => Self::PolarityFlip,
            2 => Self::FractionalDelay,
            3 => Self::MaxRmsFallback,
            _ => Self::None,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::PolarityFlip => "polarity_flip",
            Self::FractionalDelay => "fractional_delay",
            Self::MaxRmsFallback => "max_rms_fallback",
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct PhaseSafeMixDiagnostics {
    strategy: PhaseRescueStrategy,
    estimated_delay_samples: f32,
    polarity_flipped: bool,
}

impl Default for PhaseSafeMixDiagnostics {
    fn default() -> Self {
        Self {
            strategy: PhaseRescueStrategy::None,
            estimated_delay_samples: 0.0,
            polarity_flipped: false,
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct PhaseAlignmentCandidate {
    strategy: PhaseRescueStrategy,
    delay_samples: f32,
    polarity: f32,
    correlation: f32,
}

/// Callback-persistent history for cubic Lagrange fractional-delay alignment.
///
/// Both channels receive the same two-sample causal base latency; only the
/// leading channel receives the additional estimated fractional delay.
#[derive(Debug, Clone)]
struct PhaseSafeMonoState {
    left_history: [f32; PHASE_SAFE_HISTORY_SAMPLES],
    right_history: [f32; PHASE_SAFE_HISTORY_SAMPLES],
    head: usize,
    filled: usize,
    max_delay_samples: i32,
    transition_samples: usize,
    last_candidate: Option<PhaseAlignmentCandidate>,
    last_diagnostics: PhaseSafeMixDiagnostics,
    last_output: f32,
    has_output: bool,
    transition_offset: f32,
    transition_remaining: usize,
}

impl Default for PhaseSafeMonoState {
    fn default() -> Self {
        Self::new(TARGET_SAMPLE_RATE)
    }
}

impl PhaseSafeMonoState {
    fn new(sample_rate: u32) -> Self {
        Self {
            left_history: [0.0; PHASE_SAFE_HISTORY_SAMPLES],
            right_history: [0.0; PHASE_SAFE_HISTORY_SAMPLES],
            head: 0,
            filled: 0,
            max_delay_samples: phase_safe_max_delay_samples(sample_rate),
            transition_samples: phase_safe_transition_samples(sample_rate),
            last_candidate: None,
            last_diagnostics: PhaseSafeMixDiagnostics::default(),
            last_output: 0.0,
            has_output: false,
            transition_offset: 0.0,
            transition_remaining: 0,
        }
    }

    fn reset_alignment(&mut self) {
        self.left_history.fill(0.0);
        self.right_history.fill(0.0);
        self.head = 0;
        self.filled = 0;
        self.last_candidate = None;
    }

    #[inline]
    fn push(&mut self, left: f32, right: f32) {
        self.head = self.head.wrapping_sub(1) & PHASE_SAFE_HISTORY_MASK;
        self.left_history[self.head] = left;
        self.right_history[self.head] = right;
        self.filled = (self.filled + 1).min(PHASE_SAFE_HISTORY_SAMPLES);
    }

    fn smooth_strategy_transition(
        &mut self,
        mono: &mut [f32],
        diagnostics: PhaseSafeMixDiagnostics,
    ) {
        if mono.is_empty() {
            return;
        }
        let transition_samples = self.transition_samples.max(1);
        let candidate_changed = diagnostics.strategy != self.last_diagnostics.strategy
            || (diagnostics.estimated_delay_samples
                - self.last_diagnostics.estimated_delay_samples)
                .abs()
                > 0.5
            || diagnostics.polarity_flipped != self.last_diagnostics.polarity_flipped;
        if self.has_output && candidate_changed {
            self.transition_offset = self.last_output - mono[0];
            self.transition_remaining = transition_samples;
        }
        for sample in mono.iter_mut() {
            if self.transition_remaining > 0 {
                let mix = self.transition_remaining as f32 / transition_samples as f32;
                *sample += self.transition_offset * mix;
                self.transition_remaining -= 1;
            }
            self.last_output = *sample;
            self.has_output = true;
        }
        self.last_diagnostics = diagnostics;
    }

    #[inline]
    /// Evaluate the four-point Lagrange/Farrow polynomial at a fractional delay.
    #[cfg(test)]
    fn lagrange_sample(history: &[f32; PHASE_SAFE_HISTORY_SAMPLES], delay: f32) -> f32 {
        Self::lagrange_sample_ring(history, 0, delay)
    }

    #[inline]
    /// Evaluate the four-point Lagrange/Farrow polynomial on a power-of-two ring.
    fn lagrange_sample_ring(
        history: &[f32; PHASE_SAFE_HISTORY_SAMPLES],
        head: usize,
        delay: f32,
    ) -> f32 {
        let delay = delay.clamp(2.0, (PHASE_SAFE_HISTORY_SAMPLES - 3) as f32);
        let upper_delay = delay.ceil() as usize;
        let t = upper_delay as f32 - delay;
        let x0 = history[(head + upper_delay + 1) & PHASE_SAFE_HISTORY_MASK];
        let x1 = history[(head + upper_delay) & PHASE_SAFE_HISTORY_MASK];
        let x2 = history[(head + upper_delay - 1) & PHASE_SAFE_HISTORY_MASK];
        let x3 = history[(head + upper_delay - 2) & PHASE_SAFE_HISTORY_MASK];
        let l0 = -t * (t - 1.0) * (t - 2.0) / 6.0;
        let l1 = (t + 1.0) * (t - 1.0) * (t - 2.0) / 2.0;
        let l2 = -(t + 1.0) * t * (t - 2.0) / 2.0;
        let l3 = (t + 1.0) * t * (t - 1.0) / 6.0;
        x0 * l0 + x1 * l1 + x2 * l2 + x3 * l3
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InputChannelMode {
    Average = 0,
    Left = 1,
    Right = 2,
    MaxRms = 3,
    PhaseSafeMono = 4,
}

impl InputChannelMode {
    pub fn from_u8(value: u8) -> Option<Self> {
        match value {
            0 => Some(Self::Average),
            1 => Some(Self::Left),
            2 => Some(Self::Right),
            3 => Some(Self::MaxRms),
            4 => Some(Self::PhaseSafeMono),
            _ => None,
        }
    }

    pub fn from_id(value: &str) -> Option<Self> {
        match value {
            "average" => Some(Self::Average),
            "left" => Some(Self::Left),
            "right" => Some(Self::Right),
            "max_rms" => Some(Self::MaxRms),
            "phase_safe_mono" => Some(Self::PhaseSafeMono),
            _ => None,
        }
    }

    pub fn id(self) -> &'static str {
        match self {
            Self::Average => "average",
            Self::Left => "left",
            Self::Right => "right",
            Self::MaxRms => "max_rms",
            Self::PhaseSafeMono => "phase_safe_mono",
        }
    }
}

pub struct InputStreamOptions {
    pub channel_mode: Arc<AtomicU8>,
    pub stereo_correlation: Arc<AtomicU32>,
    pub phase_warning_count: Arc<AtomicU64>,
    pub phase_rescue_strategy: Arc<AtomicU8>,
    pub phase_estimated_delay_samples: Arc<AtomicU32>,
    pub phase_polarity_flipped: Arc<AtomicBool>,
}

impl InputStreamOptions {
    pub fn new(
        channel_mode: Arc<AtomicU8>,
        stereo_correlation: Arc<AtomicU32>,
        phase_warning_count: Arc<AtomicU64>,
        phase_rescue_strategy: Arc<AtomicU8>,
        phase_estimated_delay_samples: Arc<AtomicU32>,
        phase_polarity_flipped: Arc<AtomicBool>,
    ) -> Self {
        Self {
            channel_mode,
            stereo_correlation,
            phase_warning_count,
            phase_rescue_strategy,
            phase_estimated_delay_samples,
            phase_polarity_flipped,
        }
    }
}

impl Default for InputStreamOptions {
    fn default() -> Self {
        Self {
            channel_mode: Arc::new(AtomicU8::new(InputChannelMode::PhaseSafeMono as u8)),
            stereo_correlation: Arc::new(AtomicU32::new(1.0_f32.to_bits())),
            phase_warning_count: Arc::new(AtomicU64::new(0)),
            phase_rescue_strategy: Arc::new(AtomicU8::new(PhaseRescueStrategy::None as u8)),
            phase_estimated_delay_samples: Arc::new(AtomicU32::new(0.0_f32.to_bits())),
            phase_polarity_flipped: Arc::new(AtomicBool::new(false)),
        }
    }
}

#[derive(Error, Debug)]
pub enum AudioError {
    #[error("No audio device found")]
    NoDevice,

    #[error("Failed to get device name: {0}")]
    DeviceName(String),

    #[error("Failed to get default config: {0}")]
    DefaultConfig(String),

    #[error("Failed to build stream: {0}")]
    BuildStream(String),

    #[error("Failed to play stream: {0}")]
    PlayStream(String),

    #[error("Device not found: {0}")]
    DeviceNotFound(String),

    #[error("Unsupported audio sample format: {0}")]
    UnsupportedSampleFormat(String),

    #[error("Unusable device format: {0}")]
    InvalidDeviceFormat(String),
}

/// Audio device information
#[derive(Debug, Clone)]
pub struct AudioDeviceInfo {
    pub name: String,
    pub endpoint_id: Option<String>,
    pub sample_rate: u32,
    pub channels: u16,
}

/// A selected input device and its negotiated format, before a stream exists.
pub(crate) struct InputStreamSetup {
    pub(crate) device: Device,
    pub(crate) supported_config: SupportedStreamConfig,
    pub(crate) device_info: AudioDeviceInfo,
}

/// Where a running capture stream reports that it has died.
#[derive(Clone)]
pub(crate) struct InputFailure {
    pub(crate) error_count: Arc<AtomicU64>,
    pub(crate) rt_error_code: Arc<AtomicU32>,
    pub(crate) restart_requested: Arc<AtomicBool>,
}

#[cfg(windows)]
impl InputFailure {
    pub(crate) fn report(&self) {
        self.error_count.fetch_add(1, Ordering::Relaxed);
        store_rt_error(&self.rt_error_code, RtErrorCode::InputStreamError);
        self.restart_requested.store(true, Ordering::Release);
    }
}

/// Callback state shared by both CPAL and low-period WASAPI capture backends.
pub(crate) struct InputCapturer {
    producer: AudioProducer,
    num_channels: usize,
    mono_scratch: Vec<f32>,
    phase_safe_state: PhaseSafeMonoState,
    channel_mode: Arc<AtomicU8>,
    stereo_correlation: Arc<AtomicU32>,
    phase_warning_count: Arc<AtomicU64>,
    phase_rescue_strategy: Arc<AtomicU8>,
    phase_estimated_delay_samples: Arc<AtomicU32>,
    phase_polarity_flipped: Arc<AtomicBool>,
    last_callback_time_us: Arc<AtomicU64>,
    wake_signal: Option<Arc<WakeSignal>>,
    wake_slot: Arc<OnceLock<Arc<WakeSignal>>>,
    wake_enabled: Arc<AtomicBool>,
}

impl InputCapturer {
    fn new(
        producer: AudioProducer,
        num_channels: usize,
        sample_rate: u32,
        last_callback_time_us: Arc<AtomicU64>,
        options: InputStreamOptions,
    ) -> Self {
        const INPUT_SCRATCH_CAPACITY: usize = 8192;
        Self {
            producer,
            num_channels,
            mono_scratch: vec![0.0; INPUT_SCRATCH_CAPACITY],
            phase_safe_state: PhaseSafeMonoState::new(sample_rate),
            channel_mode: options.channel_mode,
            stereo_correlation: options.stereo_correlation,
            phase_warning_count: options.phase_warning_count,
            phase_rescue_strategy: options.phase_rescue_strategy,
            phase_estimated_delay_samples: options.phase_estimated_delay_samples,
            phase_polarity_flipped: options.phase_polarity_flipped,
            last_callback_time_us,
            wake_signal: None,
            wake_slot: Arc::new(OnceLock::new()),
            wake_enabled: Arc::new(AtomicBool::new(false)),
        }
    }

    #[allow(dead_code)]
    pub(crate) fn with_wake_signal(mut self, wake: Option<Arc<WakeSignal>>) -> Self {
        self.wake_enabled.store(wake.is_some(), Ordering::Release);
        self.wake_signal = wake;
        self
    }

    pub(crate) fn capture<T>(&mut self, data: &[T])
    where
        T: SizedSample,
        f32: FromSample<T>,
    {
        // RT_REGION_START: cpal_input_callback
        self.last_callback_time_us
            .store(now_micros(), Ordering::Relaxed);
        let num_channels = self.num_channels;
        let scratch_cap = self.mono_scratch.len();
        if num_channels == 1 {
            self.phase_rescue_strategy
                .store(PhaseRescueStrategy::None as u8, Ordering::Relaxed);
            self.phase_estimated_delay_samples
                .store(0.0_f32.to_bits(), Ordering::Relaxed);
            self.phase_polarity_flipped.store(false, Ordering::Relaxed);
            let mut sample_idx = 0usize;
            while sample_idx < data.len() {
                let chunk_len = (data.len() - sample_idx).min(scratch_cap);
                for (dst, src) in self.mono_scratch[..chunk_len]
                    .iter_mut()
                    .zip(data[sample_idx..sample_idx + chunk_len].iter().copied())
                {
                    *dst = AudioInput::normalize_input_sample(src);
                }
                let written = self.producer.write(&self.mono_scratch[..chunk_len]);
                if written > 0 && self.wake_enabled.load(Ordering::Relaxed) {
                    if let Some(wake) = self.wake_signal.as_ref().or_else(|| self.wake_slot.get()) {
                        wake.notify();
                    }
                }
                sample_idx += chunk_len;
            }
        } else {
            let frames = data.len() / num_channels;
            let mut frame_idx = 0usize;
            while frame_idx < frames {
                let chunk_frames = (frames - frame_idx).min(scratch_cap);
                let start = frame_idx * num_channels;
                let end = start + chunk_frames * num_channels;
                let interleaved = &data[start..end];
                let mode = InputChannelMode::from_u8(self.channel_mode.load(Ordering::Relaxed))
                    .unwrap_or(InputChannelMode::PhaseSafeMono);
                let (written_frames, correlation, phase_diagnostics) =
                    AudioInput::mix_interleaved_to_mono_with_mode_and_state(
                        interleaved,
                        num_channels,
                        mode,
                        &mut self.mono_scratch,
                        &mut self.phase_safe_state,
                    );
                self.phase_rescue_strategy
                    .store(phase_diagnostics.strategy as u8, Ordering::Relaxed);
                self.phase_estimated_delay_samples.store(
                    phase_diagnostics.estimated_delay_samples.to_bits(),
                    Ordering::Relaxed,
                );
                self.phase_polarity_flipped
                    .store(phase_diagnostics.polarity_flipped, Ordering::Relaxed);
                if let Some(correlation) = correlation {
                    self.stereo_correlation
                        .store(correlation.to_bits(), Ordering::Relaxed);
                    if correlation < INPUT_PHASE_WARNING_CORRELATION {
                        self.phase_warning_count.fetch_add(1, Ordering::Relaxed);
                    }
                }
                let written = self.producer.write(&self.mono_scratch[..written_frames]);
                if written > 0 && self.wake_enabled.load(Ordering::Relaxed) {
                    if let Some(wake) = self.wake_signal.as_ref().or_else(|| self.wake_slot.get()) {
                        wake.notify();
                    }
                }
                frame_idx += chunk_frames;
            }
        }
        // RT_REGION_END: cpal_input_callback
    }

    #[cfg(windows)]
    pub(crate) fn capture_silence(&mut self, frames: usize) {
        self.last_callback_time_us
            .store(now_micros(), Ordering::Relaxed);
        let scratch_cap = self.mono_scratch.len();
        let mut remaining = frames;
        while remaining > 0 {
            let chunk = remaining.min(scratch_cap);
            self.mono_scratch[..chunk].fill(0.0);
            let written = self.producer.write(&self.mono_scratch[..chunk]);
            if written > 0 && self.wake_enabled.load(Ordering::Relaxed) {
                if let Some(wake) = self.wake_signal.as_ref().or_else(|| self.wake_slot.get()) {
                    wake.notify();
                }
            }
            remaining -= chunk;
        }
    }
}

enum InputBackend {
    Cpal(Stream),
    #[cfg(windows)]
    LowPeriod(LowPeriodCaptureStream),
}

/// What the input capture device's own buffering holds, read once when the
/// stream opens. Frames are at the stream's sample rate.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct InputDeviceBuffer {
    pub frames: u32,
    pub period_frames: u32,
    pub stream_latency_us: u32,
    pub failure_code: u32,
}

/// Audio input stream with optional resampling
pub struct AudioInput {
    stream: InputBackend,
    device_info: AudioDeviceInfo,
    fixed_buffer_frames: Option<u32>,
    device_buffer: InputDeviceBuffer,
    raw_mode_outcome: RawModeOutcome,
    exclusive_active: bool,
    exclusive_failure_code: u32,
    wake_signal: Option<Arc<WakeSignal>>,
    wake_slot: Arc<OnceLock<Arc<WakeSignal>>>,
    wake_enabled: Arc<AtomicBool>,
}

impl AudioInput {
    fn requested_fixed_buffer_frames() -> Option<u32> {
        let value = std::env::var("AUDIOFORGE_FIXED_INPUT_BUFFER_FRAMES").ok();
        requested_fixed_buffer_frames(value.as_deref())
    }

    fn named_input_device(
        name: &str,
        name_ordinal: u32,
        endpoint_id: Option<&str>,
    ) -> Result<Device, AudioError> {
        if let Some(endpoint_id) = endpoint_id {
            return device_for_endpoint_id(endpoint_id, true).map_err(AudioError::DeviceNotFound);
        }

        let host = cpal::default_host();
        host.input_devices()
            .map_err(|error| AudioError::DeviceName(error.to_string()))?
            .filter(|device| device_name(device).is_ok_and(|value| value == name))
            .nth(name_ordinal as usize)
            .ok_or_else(|| {
                AudioError::DeviceNotFound(format!("{name} (occurrence {name_ordinal})"))
            })
    }

    fn preflight_config<T>(device: &Device, config: &StreamConfig) -> bool
    where
        T: SizedSample,
        f32: FromSample<T>,
    {
        device
            .build_input_stream(
                *config,
                |_data: &[T], _: &cpal::InputCallbackInfo| {},
                |_error| {},
                None,
            )
            .is_ok()
    }

    fn preflight_sample_format(
        device: &Device,
        sample_format: SampleFormat,
        config: &StreamConfig,
    ) -> bool {
        dispatch_sample_format!(
            sample_format,
            S => Self::preflight_config::<S>(device, config),
            _ => false
        )
    }

    fn select_device(device: Device) -> Result<InputStreamSetup, AudioError> {
        let name = device_name(&device).map_err(AudioError::DeviceName)?;

        let supported_configs: Vec<_> = device
            .supported_input_configs()
            .map_err(|e| AudioError::DefaultConfig(e.to_string()))?
            .collect();
        let default_config = device.default_input_config().ok();

        let supported_config = default_config
            .as_ref()
            .and_then(|default| {
                find_48khz_config(
                    supported_configs
                        .iter()
                        .filter(|config| {
                            config.channels() == default.channels()
                                && config.sample_format() == default.sample_format()
                        })
                        .cloned(),
                    TARGET_SAMPLE_RATE,
                )
            })
            .or_else(|| find_48khz_config(supported_configs.iter().cloned(), TARGET_SAMPLE_RATE))
            .or(default_config)
            .ok_or_else(|| {
                AudioError::DefaultConfig("No suitable input config found".to_string())
            })?;
        validate_stream_format(supported_config.channels(), supported_config.sample_rate())?;

        let device_info = AudioDeviceInfo {
            name,
            endpoint_id: device
                .id()
                .ok()
                .map(|device_id| persisted_endpoint_id(&device_id)),
            sample_rate: supported_config.sample_rate(),
            channels: supported_config.channels(),
        };

        Ok(InputStreamSetup {
            device,
            supported_config,
            device_info,
        })
    }

    // RT_REGION_START: cpal_input_mixers
    // Everything from here to the matching end marker runs inside the CPAL input
    // callback and is covered by the RT source scan and allocation tests.
    fn normalize_input_sample<T>(sample: T) -> f32
    where
        T: Sample,
        f32: FromSample<T>,
    {
        f32::from_sample(sample)
    }

    fn strongest_channel_index<T>(
        interleaved: &[T],
        num_channels: usize,
        frame_count: usize,
    ) -> usize
    where
        T: Sample + Copy,
        f32: FromSample<T>,
    {
        let mut best_channel = 0usize;
        let mut best_energy = f32::NEG_INFINITY;
        for channel in 0..num_channels {
            let mut energy = 0.0_f32;
            for frame_idx in 0..frame_count {
                let sample =
                    Self::normalize_input_sample(interleaved[frame_idx * num_channels + channel]);
                energy += sample * sample;
            }
            if energy > best_energy {
                best_energy = energy;
                best_channel = channel;
            }
        }
        best_channel
    }

    fn single_active_stereo_channel<T>(interleaved: &[T], frame_count: usize) -> Option<usize>
    where
        T: Sample + Copy,
        f32: FromSample<T>,
    {
        if frame_count == 0 {
            return None;
        }
        let mut mean = [0.0_f64; 2];
        for frame in interleaved.as_chunks::<2>().0.iter().take(frame_count) {
            mean[0] += Self::normalize_input_sample(frame[0]) as f64;
            mean[1] += Self::normalize_input_sample(frame[1]) as f64;
        }
        mean[0] /= frame_count as f64;
        mean[1] /= frame_count as f64;

        let mut energy = [0.0_f64; 2];
        for frame in interleaved.as_chunks::<2>().0.iter().take(frame_count) {
            for channel in 0..2 {
                let centered = Self::normalize_input_sample(frame[channel]) as f64 - mean[channel];
                energy[channel] += centered * centered;
            }
        }

        let channel = usize::from(energy[1] > energy[0]);
        let stronger_energy = energy[channel];
        let weaker_energy = energy[1 - channel];
        (stronger_energy > frame_count as f64 * 1.0e-12
            && weaker_energy <= stronger_energy * 1.0e-6)
            .then_some(channel)
    }

    fn stereo_correlation<T>(interleaved: &[T], frame_count: usize) -> Option<f32>
    where
        T: Sample + Copy,
        f32: FromSample<T>,
    {
        if frame_count == 0 {
            return None;
        }

        let mut sum_l = 0.0_f32;
        let mut sum_r = 0.0_f32;
        for frame in interleaved.as_chunks::<2>().0.iter().take(frame_count) {
            let left = Self::normalize_input_sample(frame[0]);
            let right = Self::normalize_input_sample(frame[1]);
            sum_l += left;
            sum_r += right;
        }
        let mean_l = sum_l / frame_count as f32;
        let mean_r = sum_r / frame_count as f32;

        let mut sum_lr = 0.0_f32;
        let mut sum_l2 = 0.0_f32;
        let mut sum_r2 = 0.0_f32;
        for frame in interleaved.as_chunks::<2>().0.iter().take(frame_count) {
            let left = Self::normalize_input_sample(frame[0]) - mean_l;
            let right = Self::normalize_input_sample(frame[1]) - mean_r;
            sum_lr += left * right;
            sum_l2 += left * left;
            sum_r2 += right * right;
        }

        let denom = (sum_l2 * sum_r2).sqrt();
        if denom <= f32::EPSILON {
            None
        } else {
            Some((sum_lr / denom).clamp(-1.0, 1.0))
        }
    }

    fn delayed_correlation<T>(
        interleaved: &[T],
        frame_count: usize,
        delay: i32,
        polarity: f32,
    ) -> Option<f32>
    where
        T: Sample + Copy,
        f32: FromSample<T>,
    {
        let start = if delay < 0 { (-delay) as usize } else { 0 };
        let end = if delay > 0 {
            frame_count.saturating_sub(delay as usize)
        } else {
            frame_count
        };
        if end.saturating_sub(start) < 3 {
            return None;
        }

        let count = end - start;
        let mut sum_l = 0.0_f32;
        let mut sum_r = 0.0_f32;
        for left_idx in start..end {
            let right_idx = (left_idx as i32 + delay) as usize;
            let left = Self::normalize_input_sample(interleaved[left_idx * 2]);
            let right = Self::normalize_input_sample(interleaved[right_idx * 2 + 1]) * polarity;
            sum_l += left;
            sum_r += right;
        }
        let mean_l = sum_l / count as f32;
        let mean_r = sum_r / count as f32;

        let mut sum_lr = 0.0_f32;
        let mut sum_l2 = 0.0_f32;
        let mut sum_r2 = 0.0_f32;
        for left_idx in start..end {
            let right_idx = (left_idx as i32 + delay) as usize;
            let left = Self::normalize_input_sample(interleaved[left_idx * 2]) - mean_l;
            let right =
                Self::normalize_input_sample(interleaved[right_idx * 2 + 1]) * polarity - mean_r;
            sum_lr += left * right;
            sum_l2 += left * left;
            sum_r2 += right * right;
        }

        let denom = (sum_l2 * sum_r2).sqrt();
        if denom <= f32::EPSILON {
            None
        } else {
            Some((sum_lr / denom).clamp(-1.0, 1.0))
        }
    }

    fn delayed_correlation_from_normalized(
        left_norm: &[f32],
        right_norm: &[f32],
        frame_count: usize,
        delay: i32,
        polarity: f32,
    ) -> Option<f32> {
        let start = if delay < 0 { (-delay) as usize } else { 0 };
        let end = if delay > 0 {
            frame_count.saturating_sub(delay as usize)
        } else {
            frame_count
        };
        if end.saturating_sub(start) < 3 {
            return None;
        }

        let count = end - start;
        let mut sum_l = 0.0_f32;
        let mut sum_r = 0.0_f32;
        for (left_idx, &left) in left_norm.iter().enumerate().take(end).skip(start) {
            let right_idx = (left_idx as i32 + delay) as usize;
            let right = right_norm[right_idx] * polarity;
            sum_l += left;
            sum_r += right;
        }
        let mean_l = sum_l / count as f32;
        let mean_r = sum_r / count as f32;

        let mut sum_lr = 0.0_f32;
        let mut sum_l2 = 0.0_f32;
        let mut sum_r2 = 0.0_f32;
        for (left_idx, &raw_left) in left_norm.iter().enumerate().take(end).skip(start) {
            let right_idx = (left_idx as i32 + delay) as usize;
            let left = raw_left - mean_l;
            let right = right_norm[right_idx] * polarity - mean_r;
            sum_lr += left * right;
            sum_l2 += left * left;
            sum_r2 += right * right;
        }

        let denom = (sum_l2 * sum_r2).sqrt();
        if denom <= f32::EPSILON {
            None
        } else {
            Some((sum_lr / denom).clamp(-1.0, 1.0))
        }
    }

    fn best_phase_alignment<T>(
        interleaved: &[T],
        frame_count: usize,
        current_correlation: f32,
        max_delay_samples: i32,
    ) -> Option<PhaseAlignmentCandidate>
    where
        T: Sample + Copy,
        f32: FromSample<T>,
    {
        // A normalized correlation cannot exceed 1.0, so this route cannot
        // improve enough to produce an alignment candidate.
        if current_correlation > 1.0 - PHASE_SAFE_MIN_IMPROVEMENT {
            return None;
        }

        let max_delay = max_delay_samples.clamp(1, PHASE_SAFE_MAX_DELAY_CAPACITY as i32);
        let mut best_delay = 0_i32;
        let mut best_polarity = 1.0_f32;
        let mut best_corr = f32::NEG_INFINITY;
        let mut correlations = [None; PHASE_SAFE_MAX_DELAY_CAPACITY * 2 + 1];

        if frame_count <= PHASE_SAFE_CORR_CACHE_FRAMES {
            // Pre-normalize L/R once to avoid repeating sample conversions across delays,
            // while keeping per-slice mean subtraction for bit-exact parity.
            let mut left_norm = [0.0_f32; PHASE_SAFE_CORR_CACHE_FRAMES];
            let mut right_norm = [0.0_f32; PHASE_SAFE_CORR_CACHE_FRAMES];
            for idx in 0..frame_count {
                left_norm[idx] = Self::normalize_input_sample(interleaved[idx * 2]);
                right_norm[idx] = Self::normalize_input_sample(interleaved[idx * 2 + 1]);
            }
            for delay in -max_delay..=max_delay {
                let index = (delay + max_delay) as usize;
                correlations[index] = Self::delayed_correlation_from_normalized(
                    &left_norm[..frame_count],
                    &right_norm[..frame_count],
                    frame_count,
                    delay,
                    1.0,
                );
            }
        } else {
            for delay in -max_delay..=max_delay {
                let index = (delay + max_delay) as usize;
                correlations[index] =
                    Self::delayed_correlation(interleaved, frame_count, delay, 1.0);
            }
        }

        for polarity in [1.0_f32, -1.0_f32] {
            for delay in -max_delay..=max_delay {
                let index = (delay + max_delay) as usize;
                if let Some(base_corr) = correlations[index] {
                    let corr = if polarity < 0.0 {
                        -base_corr
                    } else {
                        base_corr
                    };
                    if corr > best_corr {
                        best_corr = corr;
                        best_delay = delay;
                        best_polarity = polarity;
                    }
                }
            }
        }

        if best_corr < PHASE_SAFE_MIN_CORRELATION
            || best_corr - current_correlation < PHASE_SAFE_MIN_IMPROVEMENT
        {
            return None;
        }

        let mut refined_delay = best_delay as f32;
        if best_delay > -max_delay && best_delay < max_delay {
            let correlation_for = |delay: i32| {
                let index = (delay + max_delay) as usize;
                correlations[index].map(|corr| if best_polarity < 0.0 { -corr } else { corr })
            };
            if let (Some(prev), Some(center), Some(next)) = (
                correlation_for(best_delay - 1),
                correlation_for(best_delay),
                correlation_for(best_delay + 1),
            ) {
                let denom = prev - 2.0 * center + next;
                if denom.abs() > 1e-6 {
                    let offset = (0.5 * (prev - next) / denom).clamp(-0.5, 0.5);
                    refined_delay += offset;
                }
            }
        }

        let strategy = if best_polarity < 0.0 && refined_delay.abs() < 0.25 {
            PhaseRescueStrategy::PolarityFlip
        } else {
            PhaseRescueStrategy::FractionalDelay
        };

        Some(PhaseAlignmentCandidate {
            strategy,
            delay_samples: refined_delay,
            polarity: best_polarity,
            correlation: best_corr,
        })
    }

    fn mix_phase_safe_stereo<T>(
        interleaved: &[T],
        frame_count: usize,
        mono: &mut [f32],
        stereo_correlation: Option<f32>,
        state: &mut PhaseSafeMonoState,
    ) -> PhaseSafeMixDiagnostics
    where
        T: Sample + Copy,
        f32: FromSample<T>,
    {
        if stereo_correlation.is_none() {
            if let Some(channel) = Self::single_active_stereo_channel(interleaved, frame_count) {
                // Rebuild alignment history from cold state after a silent-peer dropout.
                state.reset_alignment();
                for (frame_idx, frame) in interleaved
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .take(frame_count)
                    .enumerate()
                {
                    mono[frame_idx] = Self::normalize_input_sample(frame[channel]);
                }
                let diagnostics = PhaseSafeMixDiagnostics {
                    strategy: PhaseRescueStrategy::MaxRmsFallback,
                    estimated_delay_samples: 0.0,
                    polarity_flipped: false,
                };
                state.smooth_strategy_transition(&mut mono[..frame_count], diagnostics);
                return diagnostics;
            }
        }

        let current_correlation = stereo_correlation.unwrap_or(1.0);
        let detected_candidate = Self::best_phase_alignment(
            interleaved,
            frame_count,
            current_correlation,
            state.max_delay_samples,
        );
        if let Some(candidate) = detected_candidate {
            state.last_candidate = Some(candidate);
        } else if current_correlation >= INPUT_PHASE_WARNING_CORRELATION {
            state.last_candidate = None;
        }
        let candidate = detected_candidate.or(state.last_candidate);
        let Some(candidate) = candidate else {
            // No aligned samples are appended on these paths. A future delay
            // must warm up from contiguous input, never from before this gap.
            state.reset_alignment();
            if current_correlation < INPUT_PHASE_WARNING_CORRELATION {
                let channel = Self::strongest_channel_index(interleaved, 2, frame_count);
                for (frame_idx, chunk) in interleaved
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .take(frame_count)
                    .enumerate()
                {
                    mono[frame_idx] = Self::normalize_input_sample(chunk[channel]);
                }
                let diagnostics = PhaseSafeMixDiagnostics {
                    strategy: PhaseRescueStrategy::MaxRmsFallback,
                    estimated_delay_samples: 0.0,
                    polarity_flipped: false,
                };
                state.smooth_strategy_transition(&mut mono[..frame_count], diagnostics);
                return diagnostics;
            }

            for (frame_idx, chunk) in interleaved
                .as_chunks::<2>()
                .0
                .iter()
                .take(frame_count)
                .enumerate()
            {
                let left = Self::normalize_input_sample(chunk[0]);
                let right = Self::normalize_input_sample(chunk[1]);
                mono[frame_idx] = 0.5 * (left + right);
            }
            let diagnostics = PhaseSafeMixDiagnostics::default();
            state.smooth_strategy_transition(&mut mono[..frame_count], diagnostics);
            return diagnostics;
        };

        let mix_gain = (1.0 / (2.0 * (0.5 + 0.5 * candidate.correlation.max(0.0)).sqrt()))
            .clamp(0.5, std::f32::consts::FRAC_1_SQRT_2);
        for frame_idx in 0..frame_count {
            let left = Self::normalize_input_sample(interleaved[frame_idx * 2]);
            let right = Self::normalize_input_sample(interleaved[frame_idx * 2 + 1]);
            state.push(left, right);

            if candidate.strategy == PhaseRescueStrategy::PolarityFlip {
                mono[frame_idx] = (left + right * candidate.polarity) * mix_gain;
                continue;
            }

            let required_history =
                (PHASE_SAFE_INTERPOLATION_LATENCY + candidate.delay_samples.abs()).ceil() as usize
                    + 2;
            if state.filled <= required_history {
                mono[frame_idx] = if left.abs() >= right.abs() {
                    left
                } else {
                    right
                };
                continue;
            }

            let (aligned_left, aligned_right) = if candidate.delay_samples >= 0.0 {
                (
                    PhaseSafeMonoState::lagrange_sample_ring(
                        &state.left_history,
                        state.head,
                        PHASE_SAFE_INTERPOLATION_LATENCY + candidate.delay_samples,
                    ),
                    PhaseSafeMonoState::lagrange_sample_ring(
                        &state.right_history,
                        state.head,
                        PHASE_SAFE_INTERPOLATION_LATENCY,
                    ),
                )
            } else {
                (
                    PhaseSafeMonoState::lagrange_sample_ring(
                        &state.left_history,
                        state.head,
                        PHASE_SAFE_INTERPOLATION_LATENCY,
                    ),
                    PhaseSafeMonoState::lagrange_sample_ring(
                        &state.right_history,
                        state.head,
                        PHASE_SAFE_INTERPOLATION_LATENCY - candidate.delay_samples,
                    ),
                )
            };
            mono[frame_idx] = (aligned_left + aligned_right * candidate.polarity) * mix_gain;
        }

        let diagnostics = PhaseSafeMixDiagnostics {
            strategy: candidate.strategy,
            estimated_delay_samples: candidate.delay_samples,
            polarity_flipped: candidate.polarity < 0.0,
        };
        state.smooth_strategy_transition(&mut mono[..frame_count], diagnostics);
        diagnostics
    }

    #[cfg(test)]
    fn mix_interleaved_to_mono_with_mode<T>(
        interleaved: &[T],
        num_channels: usize,
        mode: InputChannelMode,
        mono: &mut [f32],
    ) -> (usize, Option<f32>, PhaseSafeMixDiagnostics)
    where
        T: Sample + Copy,
        f32: FromSample<T>,
    {
        let mut phase_state = PhaseSafeMonoState::default();
        Self::mix_interleaved_to_mono_with_mode_and_state(
            interleaved,
            num_channels,
            mode,
            mono,
            &mut phase_state,
        )
    }

    fn mix_interleaved_to_mono_with_mode_and_state<T>(
        interleaved: &[T],
        num_channels: usize,
        mode: InputChannelMode,
        mono: &mut [f32],
        phase_state: &mut PhaseSafeMonoState,
    ) -> (usize, Option<f32>, PhaseSafeMixDiagnostics)
    where
        T: Sample + Copy,
        f32: FromSample<T>,
    {
        if mode != InputChannelMode::PhaseSafeMono || num_channels != 2 {
            let max_delay = phase_state.max_delay_samples;
            let transition = phase_state.transition_samples;
            *phase_state = PhaseSafeMonoState {
                max_delay_samples: max_delay,
                transition_samples: transition,
                ..PhaseSafeMonoState::default()
            };
        }
        if num_channels == 0 || mono.is_empty() {
            return (0, None, PhaseSafeMixDiagnostics::default());
        }

        let frame_count = (interleaved.len() / num_channels).min(mono.len());
        let stereo_correlation = (num_channels == 2)
            .then(|| Self::stereo_correlation(interleaved, frame_count))
            .flatten();

        let mut diagnostics = PhaseSafeMixDiagnostics::default();
        match mode {
            InputChannelMode::Left => {
                for (frame_idx, chunk) in interleaved
                    .chunks_exact(num_channels)
                    .take(frame_count)
                    .enumerate()
                {
                    mono[frame_idx] = Self::normalize_input_sample(chunk[0]);
                }
            }
            InputChannelMode::Right => {
                let channel = if num_channels > 1 { 1 } else { 0 };
                for (frame_idx, chunk) in interleaved
                    .chunks_exact(num_channels)
                    .take(frame_count)
                    .enumerate()
                {
                    mono[frame_idx] = Self::normalize_input_sample(chunk[channel]);
                }
            }
            InputChannelMode::MaxRms => {
                let channel = Self::strongest_channel_index(interleaved, num_channels, frame_count);
                for (frame_idx, chunk) in interleaved
                    .chunks_exact(num_channels)
                    .take(frame_count)
                    .enumerate()
                {
                    mono[frame_idx] = Self::normalize_input_sample(chunk[channel]);
                }
            }
            InputChannelMode::PhaseSafeMono if num_channels == 2 => {
                diagnostics = Self::mix_phase_safe_stereo(
                    interleaved,
                    frame_count,
                    mono,
                    stereo_correlation,
                    phase_state,
                );
            }
            InputChannelMode::PhaseSafeMono => {
                let channel = Self::strongest_channel_index(interleaved, num_channels, frame_count);
                for (frame_idx, chunk) in interleaved
                    .chunks_exact(num_channels)
                    .take(frame_count)
                    .enumerate()
                {
                    mono[frame_idx] = Self::normalize_input_sample(chunk[channel]);
                }
            }
            InputChannelMode::Average => {
                let inv_channel_count = 1.0 / num_channels as f32;
                for (frame_idx, chunk) in interleaved
                    .chunks_exact(num_channels)
                    .take(frame_count)
                    .enumerate()
                {
                    let mut sum = 0.0_f32;
                    for sample in chunk.iter().copied() {
                        sum += Self::normalize_input_sample(sample);
                    }
                    mono[frame_idx] = sum * inv_channel_count;
                }
            }
        }

        (frame_count, stereo_correlation, diagnostics)
    }
    // RT_REGION_END: cpal_input_mixers

    #[cfg(test)]
    fn mix_interleaved_to_mono<T>(interleaved: &[T], num_channels: usize, mono: &mut [f32]) -> usize
    where
        T: Sample + Copy,
        f32: FromSample<T>,
    {
        Self::mix_interleaved_to_mono_with_mode(
            interleaved,
            num_channels,
            InputChannelMode::Average,
            mono,
        )
        .0
    }

    #[allow(clippy::too_many_arguments)]
    fn build_stream<T>(
        device: Device,
        stream_config: StreamConfig,
        mut capturer: InputCapturer,
        failure: InputFailure,
        device_info: AudioDeviceInfo,
        fixed_buffer_frames: Option<u32>,
        device_buffer: InputDeviceBuffer,
        raw_mode_outcome: RawModeOutcome,
        exclusive_failure_code: u32,
        wake_slot: Arc<OnceLock<Arc<WakeSignal>>>,
        wake_enabled: Arc<AtomicBool>,
    ) -> Result<Self, AudioError>
    where
        T: SizedSample,
        f32: FromSample<T>,
    {
        let stream = device
            .build_input_stream(
                stream_config,
                move |data: &[T], _: &cpal::InputCallbackInfo| capturer.capture(data),
                move |err| {
                    handle_stream_error(
                        &err,
                        RtErrorCode::InputStreamError,
                        &failure.error_count,
                        &failure.rt_error_code,
                        &failure.restart_requested,
                    );
                },
                None,
            )
            .map_err(|e| AudioError::BuildStream(e.to_string()))?;

        Ok(Self {
            stream: InputBackend::Cpal(stream),
            device_info,
            fixed_buffer_frames,
            device_buffer,
            raw_mode_outcome,
            exclusive_active: false,
            exclusive_failure_code,
            wake_signal: None,
            wake_slot,
            wake_enabled,
        })
    }

    pub(crate) fn from_default_device_setup() -> Result<InputStreamSetup, AudioError> {
        let host = cpal::default_host();
        let device = host.default_input_device().ok_or(AudioError::NoDevice)?;
        Self::select_device(device)
    }

    /// Select an input using a stable platform endpoint ID when one is
    /// available, falling back to the legacy friendly-name occurrence only
    /// when no ID was persisted.
    pub(crate) fn from_named_device_identity_setup(
        name: &str,
        name_ordinal: u32,
        endpoint_id: Option<&str>,
    ) -> Result<InputStreamSetup, AudioError> {
        let device = Self::named_input_device(name, name_ordinal, endpoint_id)?;
        Self::select_device(device)
    }

    /// Build the capture stream for a selected device. The caller sizes its
    /// capture ring from `setup.device_info` before the producer exists.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn from_setup(
        setup: InputStreamSetup,
        producer: AudioProducer,
        last_callback_time_us: Arc<AtomicU64>,
        error_count: Arc<AtomicU64>,
        rt_error_code: Arc<AtomicU32>,
        restart_requested: Arc<AtomicBool>,
        options: InputStreamOptions,
        exclusive_requested: bool,
    ) -> Result<Self, AudioError> {
        let InputStreamSetup {
            device,
            supported_config,
            device_info,
        } = setup;
        let device_sample_rate = supported_config.sample_rate();
        let sample_format = supported_config.sample_format();
        let mut stream_config = supported_config.config();
        let mut fixed_buffer_frames = None;
        if let Some(frames) = Self::requested_fixed_buffer_frames() {
            if supported_fixed_buffer_frames(frames, supported_config.buffer_size()) {
                let candidate = StreamConfig {
                    buffer_size: BufferSize::Fixed(frames),
                    ..stream_config
                };
                if Self::preflight_sample_format(&device, sample_format, &candidate) {
                    stream_config = candidate;
                    fixed_buffer_frames = Some(frames);
                }
            }
        }
        let failure = InputFailure {
            error_count,
            rt_error_code,
            restart_requested,
        };
        let capturer = InputCapturer::new(
            producer,
            device_info.channels as usize,
            device_sample_rate,
            last_callback_time_us,
            options,
        );
        let wake_slot = Arc::clone(&capturer.wake_slot);
        let wake_enabled = Arc::clone(&capturer.wake_enabled);

        #[cfg(not(windows))]
        let _ = exclusive_requested;
        #[cfg(not(windows))]
        let (exclusive_failure_code, raw_mode_outcome) = (0_u32, RawModeOutcome::not_requested());

        #[cfg(windows)]
        let (capturer, exclusive_failure_code, raw_mode_outcome) = {
            let mut capturer = capturer;
            let mut exclusive_failure_code = 0_u32;
            let mut raw_mode_outcome = RawModeOutcome::not_requested();
            let opted_out = std::env::var_os("AUDIOFORGE_FIXED_INPUT_BUFFER_FRAMES").is_some();
            if let Some(endpoint_id) = device_info.endpoint_id.clone().filter(|_| !opted_out) {
                if exclusive_requested {
                    match LowPeriodCaptureStream::open_exclusive(
                        endpoint_id.clone(),
                        device_info.sample_rate,
                        device_info.channels,
                        capturer,
                        failure.clone(),
                    ) {
                        CaptureOpened::Running(stream) => {
                            if device_sample_rate != TARGET_SAMPLE_RATE {
                                println!(
                                    "Device sample rate {} Hz differs from target {} Hz - resampling in DSP thread",
                                    device_sample_rate, TARGET_SAMPLE_RATE
                                );
                            }
                            let device_buffer = stream.device_buffer();
                            let raw_mode_outcome = stream.raw_mode_outcome();
                            let exclusive_active = stream.is_exclusive();
                            return Ok(Self {
                                stream: InputBackend::LowPeriod(stream),
                                device_info,
                                fixed_buffer_frames: None,
                                device_buffer,
                                raw_mode_outcome,
                                exclusive_active,
                                exclusive_failure_code: 0,
                                wake_signal: None,
                                wake_slot,
                                wake_enabled,
                            });
                        }
                        CaptureOpened::Declined {
                            capturer: returned,
                            failure_code,
                            ..
                        } => {
                            capturer = *returned;
                            exclusive_failure_code = failure_code;
                        }
                    }
                }
                match LowPeriodCaptureStream::open(
                    endpoint_id,
                    device_info.sample_rate,
                    device_info.channels,
                    capturer,
                    failure.clone(),
                ) {
                    CaptureOpened::Running(stream) => {
                        if device_sample_rate != TARGET_SAMPLE_RATE {
                            println!(
                                "Device sample rate {} Hz differs from target {} Hz - resampling in DSP thread",
                                device_sample_rate, TARGET_SAMPLE_RATE
                            );
                        }
                        let device_buffer = stream.device_buffer();
                        let raw_mode_outcome = stream.raw_mode_outcome();
                        return Ok(Self {
                            stream: InputBackend::LowPeriod(stream),
                            device_info,
                            fixed_buffer_frames: None,
                            device_buffer,
                            raw_mode_outcome,
                            exclusive_active: false,
                            exclusive_failure_code,
                            wake_signal: None,
                            wake_slot,
                            wake_enabled,
                        });
                    }
                    CaptureOpened::Declined {
                        capturer: returned,
                        raw_mode,
                        ..
                    } => {
                        capturer = *returned;
                        raw_mode_outcome = raw_mode;
                    }
                }
            }
            (capturer, exclusive_failure_code, raw_mode_outcome)
        };

        #[cfg(windows)]
        let device_buffer = probe_standard_capture_buffer(
            device_info.endpoint_id.as_deref(),
            device_info.sample_rate,
            device_info.channels,
            sample_format,
            fixed_buffer_frames,
        );
        #[cfg(not(windows))]
        let device_buffer = InputDeviceBuffer::default();

        if device_sample_rate != TARGET_SAMPLE_RATE {
            println!(
                "Device sample rate {} Hz differs from target {} Hz - resampling in DSP thread",
                device_sample_rate, TARGET_SAMPLE_RATE
            );
        }

        dispatch_sample_format!(
            sample_format,
            S => Self::build_stream::<S>(
                device,
                stream_config,
                capturer,
                failure,
                device_info,
                fixed_buffer_frames,
                device_buffer,
                raw_mode_outcome,
                exclusive_failure_code,
                wake_slot,
                wake_enabled,
            ),
            _ => Err(AudioError::UnsupportedSampleFormat(sample_format.to_string()))
        )
    }

    /// Attach (or disable with `None`) the lock-free wakeup signal notified by
    /// the capture callback whenever samples are written to the input ring.
    ///
    /// The shared slot binds once per opened stream with zero locks and zero
    /// allocations on the realtime callback; passing `None` disables wakeups.
    pub(crate) fn set_wake_signal(&mut self, wake: Option<Arc<WakeSignal>>) {
        match wake {
            Some(wake) => {
                if self.wake_slot.set(Arc::clone(&wake)).is_ok()
                    || self
                        .wake_slot
                        .get()
                        .is_some_and(|bound| Arc::ptr_eq(bound, &wake))
                {
                    self.wake_signal = Some(wake);
                }
                self.wake_enabled
                    .store(self.wake_signal.is_some(), Ordering::Release);
            }
            None => {
                self.wake_signal = None;
                self.wake_enabled.store(false, Ordering::Release);
            }
        }
    }

    /// Start capturing audio
    pub fn start(&self) -> Result<(), AudioError> {
        match &self.stream {
            InputBackend::Cpal(stream) => stream
                .play()
                .map_err(|e| AudioError::PlayStream(e.to_string())),
            #[cfg(windows)]
            InputBackend::LowPeriod(stream) => {
                stream.start();
                Ok(())
            }
        }
    }

    /// Pause audio capture
    pub fn pause(&self) -> Result<(), AudioError> {
        match &self.stream {
            InputBackend::Cpal(stream) => stream
                .pause()
                .map_err(|e| AudioError::PlayStream(e.to_string())),
            #[cfg(windows)]
            InputBackend::LowPeriod(stream) => {
                stream.pause();
                Ok(())
            }
        }
    }

    /// Get device information
    pub fn device_info(&self) -> &AudioDeviceInfo {
        &self.device_info
    }

    pub fn fixed_buffer_frames(&self) -> Option<u32> {
        self.fixed_buffer_frames
    }

    /// The capture device buffering read when the stream opened.
    pub fn device_buffer(&self) -> InputDeviceBuffer {
        self.device_buffer
    }

    /// Outcome of the engine-side `AUDCLNT_STREAMOPTIONS_RAW` attempt, if any.
    pub(crate) fn raw_mode_outcome(&self) -> RawModeOutcome {
        self.raw_mode_outcome
    }

    /// Whether capture is running in WASAPI exclusive mode.
    pub fn is_exclusive(&self) -> bool {
        self.exclusive_active
    }

    /// HRESULT from a declined exclusive-mode open attempt; 0 if none.
    pub fn exclusive_failure_code(&self) -> u32 {
        self.exclusive_failure_code
    }

    /// The short capture engine period this stream runs on; 0 on the cpal path.
    pub fn low_period_frames(&self) -> u32 {
        match &self.stream {
            InputBackend::Cpal(_) => 0,
            #[cfg(windows)]
            InputBackend::LowPeriod(stream) => stream.period_frames(),
        }
    }
}

/// List available audio input devices
pub fn list_input_devices() -> Result<Vec<AudioDeviceInfo>, AudioError> {
    let host = cpal::default_host();
    let mut devices = Vec::new();

    let device_iter = host
        .input_devices()
        .map_err(|e| AudioError::DeviceName(e.to_string()))?;

    for device in device_iter {
        if let Ok(name) = device_name(&device) {
            if let Ok(config) = device.default_input_config() {
                devices.push(AudioDeviceInfo {
                    name,
                    endpoint_id: device
                        .id()
                        .ok()
                        .map(|device_id| persisted_endpoint_id(&device_id)),
                    sample_rate: config.sample_rate(),
                    channels: config.channels(),
                });
            }
        }
    }

    Ok(devices)
}

#[cfg(test)]
mod tests {
    use super::super::preferred_sample_rate_from_ranges;
    use super::*;
    use cpal::SupportedBufferSize;

    #[test]
    #[ignore = "requires a Windows audio endpoint"]
    fn test_list_devices() {
        let _ = list_input_devices();
    }

    #[test]
    fn test_normalize_i16_input_sample() {
        let normalized = AudioInput::normalize_input_sample(i16::MAX);
        assert!(normalized > 0.99);
    }

    #[test]
    fn test_normalize_u16_input_sample() {
        let normalized = AudioInput::normalize_input_sample(0_u16);
        assert!(normalized <= -0.99);
    }

    #[test]
    fn test_phase_safe_parameters_scale_with_device_sample_rate() {
        assert_eq!(phase_safe_max_delay_samples(16_000), 3);
        assert_eq!(phase_safe_max_delay_samples(44_100), 7);
        assert_eq!(phase_safe_max_delay_samples(48_000), 8);
        assert_eq!(phase_safe_max_delay_samples(96_000), 16);
        assert_eq!(phase_safe_max_delay_samples(192_000), 32);
        assert_eq!(phase_safe_max_delay_samples(384_000), 32);
        assert_eq!(phase_safe_transition_samples(16_000), 16);
        assert_eq!(phase_safe_transition_samples(44_100), 44);
        assert_eq!(phase_safe_transition_samples(48_000), 48);
        assert_eq!(phase_safe_transition_samples(96_000), 96);
        assert_eq!(phase_safe_transition_samples(192_000), 192);
        let state_96k = PhaseSafeMonoState::new(96_000);
        assert_eq!(state_96k.max_delay_samples, 16);
        assert_eq!(state_96k.transition_samples, 96);
    }

    #[test]
    fn test_input_stream_defaults_to_phase_safe_mono() {
        let options = InputStreamOptions::default();

        assert_eq!(
            InputChannelMode::from_u8(options.channel_mode.load(Ordering::Relaxed)),
            Some(InputChannelMode::PhaseSafeMono)
        );
    }

    #[test]
    fn test_preferred_sample_rate_uses_target_when_supported() {
        let chosen = preferred_sample_rate_from_ranges(44_100, &[(44_100, 48_000)], 48_000);
        assert_eq!(chosen, 48_000);
    }

    #[test]
    fn test_preferred_sample_rate_falls_back_to_default_when_target_missing() {
        let chosen = preferred_sample_rate_from_ranges(44_100, &[(44_100, 44_100)], 48_000);
        assert_eq!(chosen, 44_100);
    }

    #[test]
    fn fixed_buffer_requests_use_the_variable_or_the_platform_default() {
        use super::super::{parse_fixed_buffer_frames, DEFAULT_FIXED_BUFFER_FRAMES};

        assert_eq!(parse_fixed_buffer_frames(None), None);
        assert_eq!(parse_fixed_buffer_frames(Some("bad")), None);
        assert_eq!(parse_fixed_buffer_frames(Some("15")), None);
        assert_eq!(parse_fixed_buffer_frames(Some("128")), Some(128));
        assert_eq!(parse_fixed_buffer_frames(Some("9000")), None);

        let expected = cfg!(target_os = "linux").then_some(128);
        assert_eq!(DEFAULT_FIXED_BUFFER_FRAMES, expected);
        assert_eq!(requested_fixed_buffer_frames(None), expected);
        assert_eq!(requested_fixed_buffer_frames(Some("256")), Some(256));
        // An invalid value is how to keep the driver's own size.
        assert_eq!(requested_fixed_buffer_frames(Some("0")), None);
    }

    #[test]
    fn test_fixed_buffer_request_respects_reported_driver_range() {
        let range = SupportedBufferSize::Range { min: 32, max: 2048 };
        assert!(!supported_fixed_buffer_frames(16, &range));
        assert!(supported_fixed_buffer_frames(32, &range));
        assert!(supported_fixed_buffer_frames(512, &range));
        assert!(supported_fixed_buffer_frames(2048, &range));
        assert!(!supported_fixed_buffer_frames(4096, &range));
        assert!(supported_fixed_buffer_frames(
            256,
            &SupportedBufferSize::Unknown
        ));
    }

    #[test]
    fn test_mix_interleaved_stereo_input_to_mono_average() {
        let interleaved = [1.0_f32, 1.0, 0.25, 0.75];
        let mut mono = [0.0_f32; 4];

        let written = AudioInput::mix_interleaved_to_mono(&interleaved, 2, &mut mono);

        assert_eq!(written, 2);
        assert!((mono[0] - 1.0).abs() < 1e-6);
        assert!((mono[1] - 0.5).abs() < 1e-6);
    }

    #[test]
    fn test_mix_interleaved_stereo_input_preserves_phase_cancellation() {
        let interleaved = [1.0_f32, -1.0, 0.5, -0.5];
        let mut mono = [1.0_f32; 4];

        let written = AudioInput::mix_interleaved_to_mono(&interleaved, 2, &mut mono);

        assert_eq!(written, 2);
        assert!(mono[..written].iter().all(|sample| sample.abs() < 1e-6));
    }

    #[test]
    fn test_mix_interleaved_multichannel_input_does_not_switch_with_alternating_loudness() {
        let interleaved = [1.0_f32, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0];
        let mut mono = [0.0_f32; 4];

        let written = AudioInput::mix_interleaved_to_mono(&interleaved, 2, &mut mono);

        assert_eq!(written, 4);
        assert!(mono[..written]
            .iter()
            .all(|sample| (*sample - 0.5).abs() < 1e-6));
    }

    #[test]
    fn test_mix_interleaved_multichannel_input_is_stable_and_bounded() {
        let interleaved = [1.0_f32, 0.5, -0.5, -1.0, -0.5, 0.5];
        let mut mono = [0.0_f32; 4];

        let written = AudioInput::mix_interleaved_to_mono(&interleaved, 3, &mut mono);

        assert_eq!(written, 2);
        assert!((mono[0] - (1.0 / 3.0)).abs() < 1e-6);
        assert!((mono[1] + (1.0 / 3.0)).abs() < 1e-6);
        assert!(mono[..written].iter().all(|sample| sample.abs() <= 1.0));
    }

    #[test]
    fn test_mix_interleaved_left_and_right_modes_select_channels() {
        let interleaved = [0.75_f32, -0.25, 0.5, -0.5];
        let mut mono = [0.0_f32; 2];

        let (written, _, _) = AudioInput::mix_interleaved_to_mono_with_mode(
            &interleaved,
            2,
            InputChannelMode::Left,
            &mut mono,
        );
        assert_eq!(written, 2);
        assert_eq!(mono, [0.75, 0.5]);

        let (written, _, _) = AudioInput::mix_interleaved_to_mono_with_mode(
            &interleaved,
            2,
            InputChannelMode::Right,
            &mut mono,
        );
        assert_eq!(written, 2);
        assert_eq!(mono, [-0.25, -0.5]);
    }

    #[test]
    fn test_mix_interleaved_max_rms_selects_one_channel_for_whole_block() {
        let interleaved = [0.1_f32, 0.9, 0.8, 0.2, 0.1, -0.9, 0.8, -0.2];
        let mut mono = [0.0_f32; 4];

        let (written, _, _) = AudioInput::mix_interleaved_to_mono_with_mode(
            &interleaved,
            2,
            InputChannelMode::MaxRms,
            &mut mono,
        );

        assert_eq!(written, 4);
        assert_eq!(mono, [0.9, 0.2, -0.9, -0.2]);
    }

    #[test]
    fn test_phase_safe_multichannel_fallback_preserves_single_active_channel() {
        let interleaved = [0.0_f32, 0.75, 0.0, 0.0, -0.5, 0.0];
        let mut mono = [0.0_f32; 2];

        let (written, _, _) = AudioInput::mix_interleaved_to_mono_with_mode(
            &interleaved,
            3,
            InputChannelMode::PhaseSafeMono,
            &mut mono,
        );

        assert_eq!(written, 2);
        assert_eq!(mono, [0.75, -0.5]);
    }

    #[test]
    fn test_mix_interleaved_reports_negative_stereo_correlation() {
        let interleaved = [1.0_f32, -1.0, 0.5, -0.5, -0.25, 0.25];
        let mut mono = [0.0_f32; 3];

        let (written, correlation, _) = AudioInput::mix_interleaved_to_mono_with_mode(
            &interleaved,
            2,
            InputChannelMode::Average,
            &mut mono,
        );

        assert_eq!(written, 3);
        assert!(correlation.unwrap() < INPUT_PHASE_WARNING_CORRELATION);
    }

    #[test]
    fn test_phase_correlation_ignores_common_dc_offset() {
        let interleaved = [0.6_f32, 0.4, 0.4, 0.6, 0.6, 0.4, 0.4, 0.6];
        let direct = AudioInput::stereo_correlation(&interleaved, 4).unwrap();
        let delayed = AudioInput::delayed_correlation(&interleaved, 4, 0, 1.0).unwrap();

        assert!(direct < -0.99, "direct={direct}");
        assert!(delayed < -0.99, "delayed={delayed}");
    }

    #[test]
    fn test_phase_safe_mono_recovers_anti_phase_with_polarity_flip() {
        let interleaved = [0.5_f32, -0.5, 0.25, -0.25, -0.5, 0.5];
        let mut mono = [0.0_f32; 3];

        let (written, correlation, diagnostics) = AudioInput::mix_interleaved_to_mono_with_mode(
            &interleaved,
            2,
            InputChannelMode::PhaseSafeMono,
            &mut mono,
        );

        assert_eq!(written, 3);
        assert!(correlation.unwrap() < INPUT_PHASE_WARNING_CORRELATION);
        assert_eq!(diagnostics.strategy, PhaseRescueStrategy::PolarityFlip);
        assert!(diagnostics.polarity_flipped);
        assert!((diagnostics.estimated_delay_samples).abs() < 0.25);
        assert!((mono[0] - 0.5).abs() < 1e-6);
        assert!((mono[1] - 0.25).abs() < 1e-6);
        assert!((mono[2] + 0.5).abs() < 1e-6);
    }

    #[test]
    fn test_phase_safe_mono_aligns_delayed_stereo() {
        let frames = 256usize;
        let delay = 3usize;
        let sr = 48_000.0_f32;
        let freq = 1_000.0_f32;
        let mut left = vec![0.0_f32; frames];
        for (idx, sample) in left.iter_mut().enumerate() {
            let t = idx as f32 / sr;
            *sample = (2.0 * std::f32::consts::PI * freq * t).sin() * 0.5;
        }

        let mut interleaved = vec![0.0_f32; frames * 2];
        for idx in 0..frames {
            interleaved[idx * 2] = left[idx];
            interleaved[idx * 2 + 1] = if idx >= delay { left[idx - delay] } else { 0.0 };
        }

        let mut mono = vec![0.0_f32; frames];
        let (written, _correlation, diagnostics) = AudioInput::mix_interleaved_to_mono_with_mode(
            &interleaved,
            2,
            InputChannelMode::PhaseSafeMono,
            &mut mono,
        );

        let mut average_error = 0.0_f32;
        let mut aligned_error = 0.0_f32;
        let output_delay = delay + PHASE_SAFE_INTERPOLATION_LATENCY as usize;
        for idx in (output_delay + PHASE_SAFE_HISTORY_SAMPLES)..written - delay {
            let reference = left[idx - output_delay];
            let average = 0.5 * (interleaved[idx * 2] + interleaved[idx * 2 + 1]);
            average_error += (average - reference).powi(2);
            aligned_error += (mono[idx] - reference).powi(2);
        }
        average_error = average_error.sqrt();
        aligned_error = aligned_error.sqrt();

        assert_eq!(diagnostics.strategy, PhaseRescueStrategy::FractionalDelay);
        assert!(
            (diagnostics.estimated_delay_samples - delay as f32).abs() < 0.6,
            "estimated delay {}",
            diagnostics.estimated_delay_samples
        );
        assert!(
            aligned_error < average_error * 0.6,
            "aligned_error={aligned_error} average_error={average_error}"
        );
    }

    #[test]
    fn test_phase_safe_mono_leaves_normal_stereo_average_unchanged() {
        let interleaved = [0.5_f32, 0.5, -0.25, -0.25, 0.1, 0.1];
        let mut mono = [0.0_f32; 3];

        let (written, correlation, diagnostics) = AudioInput::mix_interleaved_to_mono_with_mode(
            &interleaved,
            2,
            InputChannelMode::PhaseSafeMono,
            &mut mono,
        );

        assert_eq!(written, 3);
        assert_eq!(diagnostics.strategy, PhaseRescueStrategy::None);
        assert!(correlation.unwrap() > 0.99);
        assert_eq!(mono, [0.5, -0.25, 0.1]);
    }

    #[test]
    fn test_phase_safe_mono_preserves_level_when_one_stereo_channel_is_silent() {
        let interleaved = [0.75_f32, 0.0, -0.5, 0.0, 0.25, 0.0];
        let mut mono = [0.0_f32; 3];

        let (written, correlation, diagnostics) = AudioInput::mix_interleaved_to_mono_with_mode(
            &interleaved,
            2,
            InputChannelMode::PhaseSafeMono,
            &mut mono,
        );

        assert_eq!(correlation, None);
        assert_eq!(written, 3);
        assert_eq!(mono, [0.75, -0.5, 0.25]);
        assert_eq!(diagnostics.strategy, PhaseRescueStrategy::MaxRmsFallback);
    }

    #[test]
    fn test_phase_safe_mono_preserves_level_with_dc_only_peer() {
        let interleaved = [0.75_f32, 0.002, -0.5, 0.002, 0.25, 0.002];
        let mut mono = [0.0_f32; 3];

        let (written, correlation, diagnostics) = AudioInput::mix_interleaved_to_mono_with_mode(
            &interleaved,
            2,
            InputChannelMode::PhaseSafeMono,
            &mut mono,
        );

        assert_eq!(written, 3);
        assert_eq!(correlation, None);
        assert_eq!(mono, [0.75, -0.5, 0.25]);
        assert_eq!(diagnostics.strategy, PhaseRescueStrategy::MaxRmsFallback);
    }

    #[test]
    fn test_single_active_stereo_clears_phase_history_and_discards_stale_candidate() {
        let interleaved = [0.1_f32, 0.0, 0.2, 0.0, 0.3, 0.0, 0.4, 0.0];
        let mut mono = [0.0_f32; 4];
        let mut state = PhaseSafeMonoState::default();
        state.left_history.fill(0.8);
        state.right_history.fill(-0.6);
        state.filled = PHASE_SAFE_HISTORY_SAMPLES;
        state.last_candidate = Some(PhaseAlignmentCandidate {
            strategy: PhaseRescueStrategy::FractionalDelay,
            delay_samples: 3.0,
            polarity: 1.0,
            correlation: 0.95,
        });

        let (written, _, diagnostics) = AudioInput::mix_interleaved_to_mono_with_mode_and_state(
            &interleaved,
            2,
            InputChannelMode::PhaseSafeMono,
            &mut mono,
            &mut state,
        );

        assert_eq!(written, 4);
        assert_eq!(diagnostics.strategy, PhaseRescueStrategy::MaxRmsFallback);
        assert_eq!(state.filled, 0);
        assert!(state.left_history.iter().all(|sample| *sample == 0.0));
        assert!(state.right_history.iter().all(|sample| *sample == 0.0));
        assert!(state.last_candidate.is_none());
    }

    #[test]
    fn test_lagrange_fractional_delay_reduces_sweep_null_error_vs_linear() {
        let sample_rate = 48_000.0_f64;
        let duration_samples = 48_000usize;
        let delay = 5.35_f32;
        let mut history = [0.0_f32; PHASE_SAFE_HISTORY_SAMPLES];
        let mut lagrange_error = 0.0_f64;
        let mut linear_error = 0.0_f64;
        let mut measured = 0usize;

        let sweep_sample = |position: f64| -> f32 {
            let time = position / sample_rate;
            let sweep_rate = (18_000.0 - 500.0) / (duration_samples as f64 / sample_rate);
            let phase =
                2.0 * std::f64::consts::PI * (500.0 * time + 0.5 * sweep_rate * time * time);
            (0.5 * phase.sin()) as f32
        };

        for index in 0..duration_samples {
            history.copy_within(..PHASE_SAFE_HISTORY_SAMPLES - 1, 1);
            history[0] = sweep_sample(index as f64);
            if index < PHASE_SAFE_HISTORY_SAMPLES {
                continue;
            }

            let reference = sweep_sample(index as f64 - delay as f64);
            let lagrange = PhaseSafeMonoState::lagrange_sample(&history, delay);
            let lower = delay.floor() as usize;
            let fraction = delay - lower as f32;
            let linear = history[lower] * (1.0 - fraction) + history[lower + 1] * fraction;
            lagrange_error += (lagrange - reference).powi(2) as f64;
            linear_error += (linear - reference).powi(2) as f64;
            measured += 1;
        }

        let lagrange_rms = (lagrange_error / measured as f64).sqrt();
        let linear_rms = (linear_error / measured as f64).sqrt();
        assert!(
            lagrange_rms < linear_rms * 0.60,
            "lagrange_rms={lagrange_rms} linear_rms={linear_rms}"
        );
    }

    #[test]
    fn test_phase_safe_fractional_delay_state_survives_callback_boundaries() {
        let sample_rate = 48_000.0_f64;
        let frames = 2048usize;
        let delay = 3.4_f64;
        let source = |position: f64| -> f32 {
            let time = position / sample_rate;
            (0.22 * (2.0 * std::f64::consts::PI * 3100.0 * time).sin()
                + 0.16 * (2.0 * std::f64::consts::PI * 9100.0 * time).sin()
                + 0.09 * (2.0 * std::f64::consts::PI * 15_000.0 * time).sin()) as f32
        };
        let mut interleaved = vec![0.0_f32; frames * 2];
        for index in 0..frames {
            interleaved[index * 2] = source(index as f64);
            interleaved[index * 2 + 1] = source(index as f64 - delay);
        }

        let mut state = PhaseSafeMonoState::default();
        let mut output = vec![0.0_f32; frames];
        let callback_frames = 128usize;
        for start in (0..frames).step_by(callback_frames) {
            let end = (start + callback_frames).min(frames);
            let (_, _, diagnostics) = AudioInput::mix_interleaved_to_mono_with_mode_and_state(
                &interleaved[start * 2..end * 2],
                2,
                InputChannelMode::PhaseSafeMono,
                &mut output[start..end],
                &mut state,
            );
            assert_eq!(diagnostics.strategy, PhaseRescueStrategy::FractionalDelay);
        }

        let expected_delay = delay + PHASE_SAFE_INTERPOLATION_LATENCY as f64;
        let mut square_error = 0.0_f64;
        let mut square_reference = 0.0_f64;
        let mut max_boundary_error = 0.0_f32;
        let start = PHASE_SAFE_HISTORY_SAMPLES * 2;
        for (index, &aligned_sample) in output.iter().enumerate().take(frames).skip(start) {
            let reference = source(index as f64 - expected_delay);
            let error = aligned_sample - reference;
            square_error += (error * error) as f64;
            square_reference += (reference * reference) as f64;
            if index % callback_frames == 0 {
                max_boundary_error = max_boundary_error.max(error.abs());
            }
        }
        let relative_null = (square_error / square_reference.max(1e-12)).sqrt();
        assert!(relative_null < 0.18, "relative_null={relative_null}");
        assert!(
            max_boundary_error < 0.12,
            "max_boundary_error={max_boundary_error}"
        );
    }

    #[test]
    fn test_phase_safe_history_does_not_bridge_unaligned_or_mode_gaps() {
        let signal = |n: f64| {
            (0.22 * (2.0 * std::f64::consts::PI * 3100.0 * n / 48_000.0).sin()
                + 0.16 * (2.0 * std::f64::consts::PI * 9100.0 * n / 48_000.0).sin())
                as f32
        };
        let delayed: Vec<f32> = (0..128)
            .flat_map(|n| [signal(n as f64), signal(n as f64 - 3.4)])
            .collect();
        let resumed: Vec<f32> = (0..128)
            .flat_map(|n| {
                [
                    signal(n as f64 + 400.0) * 0.1,
                    signal(n as f64 + 396.6) * 0.1,
                ]
            })
            .collect();
        for mode in [
            InputChannelMode::PhaseSafeMono,
            InputChannelMode::Average,
            InputChannelMode::Left,
            InputChannelMode::Right,
            InputChannelMode::MaxRms,
        ] {
            for gap_frames in [2, 128] {
                let mut state = PhaseSafeMonoState::default();
                let mut output = [0.0; 128];
                let (_, _, first) = AudioInput::mix_interleaved_to_mono_with_mode_and_state(
                    &delayed,
                    2,
                    InputChannelMode::PhaseSafeMono,
                    &mut output,
                    &mut state,
                );
                assert_eq!(first.strategy, PhaseRescueStrategy::FractionalDelay);
                let gap: Vec<f32> = (0..gap_frames)
                    .flat_map(|n| [signal(n as f64 + 128.0); 2])
                    .collect();
                AudioInput::mix_interleaved_to_mono_with_mode_and_state(
                    &gap,
                    2,
                    mode,
                    &mut output,
                    &mut state,
                );
                // Preserve transition smoothing, but use no audio from before the gap.
                let mut reference = state.clone();
                reference.left_history.fill(0.0);
                reference.right_history.fill(0.0);
                reference.head = 0;
                reference.filled = 0;
                reference.last_candidate = None;
                let mut expected = [0.0; 128];
                AudioInput::mix_interleaved_to_mono_with_mode_and_state(
                    &resumed,
                    2,
                    InputChannelMode::PhaseSafeMono,
                    &mut expected,
                    &mut reference,
                );
                AudioInput::mix_interleaved_to_mono_with_mode_and_state(
                    &resumed,
                    2,
                    InputChannelMode::PhaseSafeMono,
                    &mut output,
                    &mut state,
                );
                let error = output
                    .iter()
                    .zip(expected)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0_f32, f32::max);
                assert!(error < 1e-6, "mode={mode:?} gap={gap_frames} error={error}");
            }
        }
    }

    #[test]
    fn test_phase_safe_strategy_change_has_no_added_boundary_jump() {
        let sample_rate = TARGET_SAMPLE_RATE as f32;
        let frames = 256usize;
        let frequency = 3_700.0_f32;
        let delay = 3.4_f32;
        let source = |position: f32| {
            0.25 * (2.0 * std::f32::consts::PI * frequency * position / sample_rate).sin()
        };
        let mut state = PhaseSafeMonoState::default();
        let mut delayed = vec![0.0_f32; frames * 2];
        let mut normal = vec![0.0_f32; frames * 2];
        for index in 0..frames {
            delayed[index * 2] = source(index as f32);
            delayed[index * 2 + 1] = source(index as f32 - delay);
            normal[index * 2] = source((frames + index) as f32);
            normal[index * 2 + 1] = normal[index * 2];
        }
        let mut before = vec![0.0_f32; frames];
        let mut after = vec![0.0_f32; frames];
        let (_, _, before_diagnostics) = AudioInput::mix_interleaved_to_mono_with_mode_and_state(
            &delayed,
            2,
            InputChannelMode::PhaseSafeMono,
            &mut before,
            &mut state,
        );
        let (_, _, after_diagnostics) = AudioInput::mix_interleaved_to_mono_with_mode_and_state(
            &normal,
            2,
            InputChannelMode::PhaseSafeMono,
            &mut after,
            &mut state,
        );

        let boundary_step = (after[0] - before[frames - 1]).abs();
        let natural_max_step = normal
            .as_chunks::<2>()
            .0
            .windows(2)
            .map(|pair| (pair[1][0] - pair[0][0]).abs())
            .fold(0.0_f32, f32::max);
        assert_eq!(
            before_diagnostics.strategy,
            PhaseRescueStrategy::FractionalDelay
        );
        assert_eq!(after_diagnostics.strategy, PhaseRescueStrategy::None);
        assert!(
            boundary_step <= natural_max_step * 1.25 + 1.0e-3,
            "boundary_step={boundary_step} natural_max_step={natural_max_step}"
        );
    }

    fn reference_best_phase_alignment<T>(
        interleaved: &[T],
        frame_count: usize,
        current_correlation: f32,
    ) -> Option<PhaseAlignmentCandidate>
    where
        T: Sample + Copy,
        f32: FromSample<T>,
    {
        let mut best_delay = 0_i32;
        let mut best_polarity = 1.0_f32;
        let mut best_corr = f32::NEG_INFINITY;
        for polarity in [1.0_f32, -1.0_f32] {
            for delay in -PHASE_SAFE_MAX_DELAY_SAMPLES..=PHASE_SAFE_MAX_DELAY_SAMPLES {
                if let Some(corr) =
                    AudioInput::delayed_correlation(interleaved, frame_count, delay, polarity)
                {
                    if corr > best_corr {
                        best_corr = corr;
                        best_delay = delay;
                        best_polarity = polarity;
                    }
                }
            }
        }

        if best_corr < PHASE_SAFE_MIN_CORRELATION
            || best_corr - current_correlation < PHASE_SAFE_MIN_IMPROVEMENT
        {
            return None;
        }

        let mut refined_delay = best_delay as f32;
        if best_delay > -PHASE_SAFE_MAX_DELAY_SAMPLES && best_delay < PHASE_SAFE_MAX_DELAY_SAMPLES {
            if let (Some(prev), Some(center), Some(next)) = (
                AudioInput::delayed_correlation(
                    interleaved,
                    frame_count,
                    best_delay - 1,
                    best_polarity,
                ),
                AudioInput::delayed_correlation(
                    interleaved,
                    frame_count,
                    best_delay,
                    best_polarity,
                ),
                AudioInput::delayed_correlation(
                    interleaved,
                    frame_count,
                    best_delay + 1,
                    best_polarity,
                ),
            ) {
                let denom = prev - 2.0 * center + next;
                if denom.abs() > 1e-6 {
                    refined_delay += (0.5 * (prev - next) / denom).clamp(-0.5, 0.5);
                }
            }
        }

        let strategy = if best_polarity < 0.0 && refined_delay.abs() < 0.25 {
            PhaseRescueStrategy::PolarityFlip
        } else {
            PhaseRescueStrategy::FractionalDelay
        };
        Some(PhaseAlignmentCandidate {
            strategy,
            delay_samples: refined_delay,
            polarity: best_polarity,
            correlation: best_corr,
        })
    }

    fn assert_same_phase_candidate(
        actual: Option<PhaseAlignmentCandidate>,
        expected: Option<PhaseAlignmentCandidate>,
    ) {
        match (actual, expected) {
            (None, None) => {}
            (Some(actual), Some(expected)) => {
                assert_eq!(actual.strategy, expected.strategy);
                assert_eq!(
                    actual.delay_samples.to_bits(),
                    expected.delay_samples.to_bits()
                );
                assert_eq!(actual.polarity.to_bits(), expected.polarity.to_bits());
                assert_eq!(actual.correlation.to_bits(), expected.correlation.to_bits());
            }
            pair => panic!("phase candidate changed: {pair:?}"),
        }
    }

    #[test]
    fn test_phase_alignment_decisions_match_full_reference_search() {
        for (delay, polarity) in [(0.0_f32, 1.0_f32), (3.4, 1.0), (0.0, -1.0), (-4.0, -1.0)] {
            let frame_count = 96;
            let source: Vec<f32> = (0..frame_count)
                .map(|index| {
                    let n = index as f32;
                    (0.31 * (n * 0.19).sin() + 0.17 * (n * 0.071).cos())
                        + if index % 13 == 0 { 0.03 } else { 0.0 }
                })
                .collect();
            let mut interleaved = vec![0.0_f32; frame_count * 2];
            for index in 0..frame_count {
                let right_position = index as f32 - delay;
                let left = source[index];
                let right = if right_position >= 0.0 && right_position < frame_count as f32 {
                    let lower = right_position.floor() as usize;
                    let fraction = right_position - lower as f32;
                    if lower + 1 < frame_count {
                        source[lower] * (1.0 - fraction) + source[lower + 1] * fraction
                    } else {
                        source[lower]
                    }
                } else {
                    0.0
                };
                interleaved[index * 2] = left;
                interleaved[index * 2 + 1] = right * polarity;
            }
            let current_correlation =
                AudioInput::stereo_correlation(&interleaved, frame_count).unwrap_or(1.0);
            let expected =
                reference_best_phase_alignment(&interleaved, frame_count, current_correlation);
            let actual = AudioInput::best_phase_alignment(
                &interleaved,
                frame_count,
                current_correlation,
                PHASE_SAFE_MAX_DELAY_SAMPLES,
            );
            assert_same_phase_candidate(actual, expected);
        }
    }

    #[test]
    #[ignore = "release-mode callback cost measurement"]
    fn benchmark_phase_safe_mono_callback_cost() {
        const FRAMES: usize = 128;
        const CALLBACKS: usize = 20_000;
        let mut interleaved = [0.0_f32; FRAMES * 2];
        for index in 0..FRAMES {
            let phase =
                2.0 * std::f32::consts::PI * 3_700.0 * index as f32 / TARGET_SAMPLE_RATE as f32;
            let delayed_phase =
                phase - 2.0 * std::f32::consts::PI * 3_700.0 * 3.4 / TARGET_SAMPLE_RATE as f32;
            interleaved[index * 2] = 0.25 * phase.sin();
            interleaved[index * 2 + 1] = 0.25 * delayed_phase.sin();
        }

        let measure = |mode| {
            let mut state = PhaseSafeMonoState::default();
            let mut output = [0.0_f32; FRAMES];
            for _ in 0..100 {
                let result = AudioInput::mix_interleaved_to_mono_with_mode_and_state(
                    std::hint::black_box(&interleaved),
                    2,
                    mode,
                    std::hint::black_box(&mut output),
                    &mut state,
                );
                std::hint::black_box(result);
            }
            let started = std::time::Instant::now();
            for _ in 0..CALLBACKS {
                let result = AudioInput::mix_interleaved_to_mono_with_mode_and_state(
                    std::hint::black_box(&interleaved),
                    2,
                    mode,
                    std::hint::black_box(&mut output),
                    &mut state,
                );
                std::hint::black_box(result);
            }
            started.elapsed()
        };

        let average = measure(InputChannelMode::Average);
        let phase_safe = measure(InputChannelMode::PhaseSafeMono);
        let frames = (FRAMES * CALLBACKS) as f64;
        println!(
            "phase-safe mono average={:.2} ns/frame phase-safe={:.2} ns/frame ratio={:.2}",
            average.as_nanos() as f64 / frames,
            phase_safe.as_nanos() as f64 / frames,
            phase_safe.as_secs_f64() / average.as_secs_f64(),
        );
    }

    #[test]
    fn test_24_bit_input_formats_mix_from_synthetic_buffers() {
        use cpal::{I24, U24};

        let signed = [
            I24::new(8_388_607).unwrap(),
            I24::new(-8_388_608).unwrap(),
            I24::new(4_194_304).unwrap(),
            I24::new(0).unwrap(),
        ];
        let mut mono = [0.0_f32; 2];
        let (written, _, _) = AudioInput::mix_interleaved_to_mono_with_mode(
            &signed,
            2,
            InputChannelMode::Left,
            &mut mono,
        );
        assert_eq!(written, 2);
        assert!(mono[0] > 0.999 && (mono[1] - 0.5).abs() < 1e-3, "{mono:?}");

        let unsigned = [
            U24::new(0).unwrap(),
            U24::new(16_777_215).unwrap(),
            U24::new(8_388_608).unwrap(),
            U24::new(12_582_912).unwrap(),
        ];
        let (written, _, _) = AudioInput::mix_interleaved_to_mono_with_mode(
            &unsigned,
            2,
            InputChannelMode::Right,
            &mut mono,
        );
        assert_eq!(written, 2);
        assert!(mono[0] > 0.999 && (mono[1] - 0.5).abs() < 1e-3, "{mono:?}");
    }

    #[test]
    fn test_input_mixers_are_inside_a_marked_rt_region_and_do_not_allocate() {
        let region = crate::rt_scan::marked_region(include_str!("input.rs"), "cpal_input_mixers");
        assert!(region.contains("fn mix_phase_safe_stereo"));
        assert!(region.contains("fn best_phase_alignment"));
        assert!(
            region.contains("fn smooth_strategy_transition")
                || region.contains("PhaseSafeMonoState")
        );
        assert!(region.contains("fn mix_interleaved_to_mono_with_mode_and_state"));
        // The forbidden-API scan of this region runs with the others in
        // processor/tests.rs.

        // A drifting, anti-phased stereo pair forces an alignment candidate and,
        // when the pair flips, a strategy change with its smoothing transition.
        let frames = 480;
        let tone = |index: usize, phase: f32| {
            (2.0 * std::f32::consts::PI * 220.0 * index as f32 / 48_000.0 + phase).sin() * 0.4
        };
        let mut aligned = Vec::with_capacity(frames * 2);
        let mut delayed_anti_phase = Vec::with_capacity(frames * 2);
        for index in 0..frames {
            aligned.push(tone(index, 0.0));
            aligned.push(tone(index, 0.0));
            delayed_anti_phase.push(tone(index, 0.0));
            delayed_anti_phase.push(-tone(index + 3, 0.0));
        }
        let mut mono = vec![0.0_f32; frames];
        let mut state = PhaseSafeMonoState::default();
        let run = |block: &[f32], state: &mut PhaseSafeMonoState, mono: &mut [f32]| {
            AudioInput::mix_interleaved_to_mono_with_mode_and_state(
                block,
                2,
                InputChannelMode::PhaseSafeMono,
                mono,
                state,
            )
        };
        // Warm up so the first measured call is a steady-state callback.
        run(&aligned, &mut state, &mut mono);
        let mut strategies = [0_u8; 3];
        crate::test_alloc::assert_no_allocations("phase-safe stereo mixer", || {
            for (slot, block) in
                strategies
                    .iter_mut()
                    .zip([&delayed_anti_phase, &aligned, &delayed_anti_phase])
            {
                let (_, _, diagnostics) = run(block, &mut state, &mut mono);
                *slot = diagnostics.strategy as u8;
            }
        });
        assert!(
            strategies.iter().any(|strategy| *strategy != strategies[0]),
            "the blocks must exercise an alignment candidate and a strategy change"
        );
    }
}
