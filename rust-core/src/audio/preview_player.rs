//! Dedicated CPAL preview playback engine for before/after listening comparisons.
//!
//! Plays pre-rendered mono `f32` clips ("original", "current", "proposed", or
//! any named set) on any output device enumerated by `list_output_devices`.
//! Resampling to the device sample rate happens off the audio thread via
//! `rubato` when preparing clips for a device, so the RT callback only reads
//! immutable device-rate buffers and atomics with zero allocations, locks, or I/O.
#![allow(clippy::useless_conversion)] // PyO3 proc-macro wrappers trigger false positives.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicU8, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use cpal::traits::{DeviceTrait, StreamTrait};
use cpal::{FromSample, SizedSample, Stream, StreamConfig};
use pyo3::exceptions::{PyKeyError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyAny;
use rubato::audioadapter_buffers::direct::SequentialSlice;
use rubato::{
    calculate_cutoff, Async, FixedAsync, Resampler, SincInterpolationParameters,
    SincInterpolationType, WindowFunction,
};

use super::output::{AudioOutput, OutputStreamSetup};
use crate::catch_panic;

const MAX_CLIPS: usize = 16;
const MAX_VOLUME: f32 = 2.0;
const MIN_SAMPLE_RATE: u32 = 8_000;
const MAX_SAMPLE_RATE: u32 = 768_000;
const CROSSFADE_MS: f64 = 5.0;
const ENVELOPE_FADE_MS: f64 = 5.0;
const GAIN_SMOOTH_TAU_S: f64 = 0.004;
const PREVIEW_RESAMPLER_CHUNK_SIZE: usize = 1024;
const PREVIEW_RESAMPLER_SINC_LEN: usize = 128;
const SEEK_NONE: u64 = u64::MAX;

const STATE_STOPPED: u8 = 0;
const STATE_PLAYING: u8 = 1;
const STATE_PAUSED: u8 = 2;
const STATE_FINISHED: u8 = 3;
const STATE_ERROR: u8 = 4;

const ERR_NONE: u32 = 0;
const ERR_DEVICE_UNAVAILABLE: u32 = 1;
const ERR_STREAM_INVALIDATED: u32 = 2;
const ERR_STREAM_FAILED: u32 = 3;

#[inline]
fn linear_from_db(db: f64) -> f32 {
    if !db.is_finite() {
        return 1.0;
    }
    10.0_f64.powf(db / 20.0) as f32
}

#[inline]
fn state_name(code: u8) -> &'static str {
    match code {
        STATE_PLAYING => "playing",
        STATE_PAUSED => "paused",
        STATE_FINISHED => "finished",
        STATE_ERROR => "error",
        _ => "stopped",
    }
}

fn error_message(code: u32) -> Option<&'static str> {
    match code {
        ERR_NONE => None,
        ERR_DEVICE_UNAVAILABLE => Some("Playback device disconnected or became unavailable"),
        ERR_STREAM_INVALIDATED => Some("Playback audio stream was invalidated"),
        _ => Some("Playback audio stream failed"),
    }
}

fn classify_stream_error(error: &cpal::Error) -> u32 {
    match error.kind() {
        cpal::ErrorKind::DeviceNotAvailable => ERR_DEVICE_UNAVAILABLE,
        cpal::ErrorKind::StreamInvalidated => ERR_STREAM_INVALIDATED,
        _ => ERR_STREAM_FAILED,
    }
}

fn handle_preview_stream_error(
    error: &cpal::Error,
    error_count: &AtomicU64,
    error_code: &AtomicU32,
    state: &AtomicU8,
    failed: &AtomicBool,
) {
    // RT_REGION_START: preview_error_callback
    error_count.fetch_add(1, Ordering::Relaxed);
    let code = classify_stream_error(error);
    error_code.store(code, Ordering::Release);
    if code == ERR_DEVICE_UNAVAILABLE || code == ERR_STREAM_INVALIDATED {
        failed.store(true, Ordering::Release);
        state.store(STATE_ERROR, Ordering::Release);
    }
    // RT_REGION_END: preview_error_callback
}

/// Resample mono `f32` audio from `source_rate` to `target_rate` using `rubato`.
fn resample_mono(samples: &[f32], source_rate: u32, target_rate: u32) -> Result<Vec<f32>, String> {
    if samples.is_empty() || source_rate == target_rate {
        return Ok(samples.to_vec());
    }
    let ratio = f64::from(target_rate) / f64::from(source_rate);
    let expected_len = ((samples.len() as f64) * ratio).round() as usize;
    if expected_len == 0 {
        return Ok(Vec::new());
    }

    let window = WindowFunction::Blackman;
    let params = SincInterpolationParameters {
        sinc_len: PREVIEW_RESAMPLER_SINC_LEN,
        f_cutoff: Some(calculate_cutoff(PREVIEW_RESAMPLER_SINC_LEN, window)),
        interpolation: SincInterpolationType::Cubic,
        oversampling_factor: 128,
        window,
    };
    let mut resampler = Async::<f64>::new_sinc(
        ratio,
        1.1,
        &params,
        PREVIEW_RESAMPLER_CHUNK_SIZE,
        1,
        FixedAsync::Input,
    )
    .map_err(|error| format!("failed to build preview resampler: {error}"))?;
    let delay = resampler.output_delay();
    let mut input_buf = vec![0.0_f64; PREVIEW_RESAMPLER_CHUNK_SIZE];
    let out_cap = resampler.output_frames_max().max(1);
    let mut output_buf = vec![0.0_f64; out_cap];
    let mut produced = Vec::with_capacity(expected_len + delay + PREVIEW_RESAMPLER_CHUNK_SIZE);

    let mut offset = 0usize;
    while offset < samples.len() {
        let end = (offset + PREVIEW_RESAMPLER_CHUNK_SIZE).min(samples.len());
        let chunk_len = end - offset;
        for (dst, &src) in input_buf[..chunk_len].iter_mut().zip(&samples[offset..end]) {
            *dst = if src.is_finite() { f64::from(src) } else { 0.0 };
        }
        if chunk_len < PREVIEW_RESAMPLER_CHUNK_SIZE {
            input_buf[chunk_len..].fill(0.0);
        }
        let in_adapter = SequentialSlice::new(&input_buf[..], 1, PREVIEW_RESAMPLER_CHUNK_SIZE)
            .map_err(|error| format!("preview input adapter failed: {error}"))?;
        let mut out_adapter = SequentialSlice::new_mut(&mut output_buf[..], 1, out_cap)
            .map_err(|error| format!("preview output adapter failed: {error}"))?;
        let (_, out_frames) = resampler
            .process_into_buffer(&in_adapter, &mut out_adapter, None)
            .map_err(|error| format!("preview resampling failed: {error}"))?;
        for &value in &output_buf[..out_frames] {
            produced.push(if value.is_finite() { value as f32 } else { 0.0 });
        }
        offset = end;
    }

    // Flush resampler delay tail with zeros.
    let needed_total = delay.saturating_add(expected_len);
    input_buf.fill(0.0);
    while produced.len() < needed_total {
        let in_adapter = SequentialSlice::new(&input_buf[..], 1, PREVIEW_RESAMPLER_CHUNK_SIZE)
            .map_err(|error| format!("preview flush input adapter failed: {error}"))?;
        let mut out_adapter = SequentialSlice::new_mut(&mut output_buf[..], 1, out_cap)
            .map_err(|error| format!("preview flush output adapter failed: {error}"))?;
        let (_, out_frames) = resampler
            .process_into_buffer(&in_adapter, &mut out_adapter, None)
            .map_err(|error| format!("preview resampler flush failed: {error}"))?;
        if out_frames == 0 {
            break;
        }
        for &value in &output_buf[..out_frames] {
            produced.push(if value.is_finite() { value as f32 } else { 0.0 });
        }
    }

    let start = delay.min(produced.len());
    let mut out = produced[start..].to_vec();
    out.resize(expected_len, 0.0);
    Ok(out)
}

/// Immutable device-rate clip buffers shared with the RT callback.
struct ClipSet {
    clips: Box<[Box<[f32]>]>,
    total_frames: usize,
    device_sample_rate: u32,
}

impl ClipSet {
    fn from_source_clips(
        source_clips: &[Vec<f32>],
        source_rate: u32,
        device_rate: u32,
    ) -> Result<Self, String> {
        let mut resampled: Vec<Box<[f32]>> = Vec::with_capacity(source_clips.len());
        let mut expected_len: Option<usize> = None;
        for clip in source_clips {
            let mut data = resample_mono(clip, source_rate, device_rate)?;
            let target_len = *expected_len.get_or_insert(data.len());
            if data.len() != target_len {
                data.resize(target_len, 0.0);
            }
            resampled.push(data.into_boxed_slice());
        }
        Ok(Self {
            clips: resampled.into_boxed_slice(),
            total_frames: expected_len.unwrap_or(0),
            device_sample_rate: device_rate,
        })
    }

    #[inline]
    fn sample_at(&self, clip_index: usize, frame: usize) -> f32 {
        if let Some(clip) = self.clips.get(clip_index) {
            if let Some(&sample) = clip.get(frame) {
                return sample;
            }
        }
        0.0
    }
}

/// Lock-free atomic state shared between the control thread and CPAL callback.
struct PreviewShared {
    state: AtomicU8,
    looping: AtomicBool,
    active_clip: AtomicUsize,
    position_frames: AtomicU64,
    seek_request: AtomicU64,
    play_epoch: AtomicU64,
    stop_fade_request: AtomicBool,
    volume_bits: AtomicU32,
    level_match_enabled: AtomicBool,
    clip_gains_bits: [AtomicU32; MAX_CLIPS],
    level_match_safety_bits: AtomicU32,
    raw_safety_bits: AtomicU32,
    error_count: AtomicU64,
    error_code: AtomicU32,
    failed: AtomicBool,
}

impl PreviewShared {
    fn new() -> Self {
        Self {
            state: AtomicU8::new(STATE_STOPPED),
            looping: AtomicBool::new(false),
            active_clip: AtomicUsize::new(0),
            position_frames: AtomicU64::new(0),
            seek_request: AtomicU64::new(SEEK_NONE),
            play_epoch: AtomicU64::new(0),
            stop_fade_request: AtomicBool::new(false),
            volume_bits: AtomicU32::new(1.0_f32.to_bits()),
            level_match_enabled: AtomicBool::new(false),
            clip_gains_bits: std::array::from_fn(|_| AtomicU32::new(1.0_f32.to_bits())),
            level_match_safety_bits: AtomicU32::new(1.0_f32.to_bits()),
            raw_safety_bits: AtomicU32::new(1.0_f32.to_bits()),
            error_count: AtomicU64::new(0),
            error_code: AtomicU32::new(ERR_NONE),
            failed: AtomicBool::new(false),
        }
    }

    #[inline]
    fn target_gain_for_clip(&self, clip_index: usize) -> f32 {
        let raw_volume = f32::from_bits(self.volume_bits.load(Ordering::Relaxed));
        let volume = if raw_volume.is_finite() {
            raw_volume.clamp(0.0, MAX_VOLUME)
        } else {
            0.0
        };
        let level_match = self.level_match_enabled.load(Ordering::Acquire);
        let raw_product = if level_match {
            let clip_gain = self
                .clip_gains_bits
                .get(clip_index)
                .map_or(1.0, |slot| f32::from_bits(slot.load(Ordering::Relaxed)));
            let clip_gain = if clip_gain.is_finite() {
                clip_gain.max(0.0)
            } else {
                1.0
            };
            let safety = f32::from_bits(self.level_match_safety_bits.load(Ordering::Relaxed));
            let safety = if safety.is_finite() {
                safety.max(0.0)
            } else {
                1.0
            };
            volume * clip_gain * safety
        } else {
            let safety = f32::from_bits(self.raw_safety_bits.load(Ordering::Relaxed));
            let safety = if safety.is_finite() {
                safety.max(0.0)
            } else {
                1.0
            };
            volume * safety
        };
        if raw_product.is_finite() {
            raw_product.clamp(0.0, 1.0e6)
        } else {
            0.0
        }
    }
}

/// Real-time callback renderer for multi-clip preview playback.
struct PreviewRenderer {
    clips: Arc<ClipSet>,
    shared: Arc<PreviewShared>,
    num_channels: usize,
    pos_frames: usize,
    current_clip: usize,
    prev_clip: usize,
    crossfade_pos: usize,
    crossfade_len: usize,
    fade_in_pos: usize,
    fade_len: usize,
    stop_fade_pos: usize,
    stop_fade_start_env: f32,
    stopping_with_fade: bool,
    gain_alpha: f32,
    current_gain: f32,
    seen_play_epoch: u64,
    was_playing: bool,
}

impl PreviewRenderer {
    fn new(clips: Arc<ClipSet>, shared: Arc<PreviewShared>, num_channels: usize) -> Self {
        let rate = clips.device_sample_rate.max(1) as f64;
        let crossfade_len = ((rate * CROSSFADE_MS) / 1000.0).round().max(1.0) as usize;
        let fade_len = ((rate * ENVELOPE_FADE_MS) / 1000.0).round().max(1.0) as usize;
        let gain_alpha = (1.0 - (-1.0 / (GAIN_SMOOTH_TAU_S * rate)).exp()) as f32;
        let initial_clip = shared
            .active_clip
            .load(Ordering::Acquire)
            .min(clips.clips.len().saturating_sub(1));
        let seen_play_epoch = shared.play_epoch.load(Ordering::Acquire);
        let initial_pos =
            (shared.position_frames.load(Ordering::Acquire) as usize).min(clips.total_frames);
        Self {
            clips,
            shared,
            num_channels: num_channels.max(1),
            pos_frames: initial_pos,
            current_clip: initial_clip,
            prev_clip: initial_clip,
            crossfade_pos: crossfade_len,
            crossfade_len,
            fade_in_pos: 0,
            fade_len,
            stop_fade_pos: 0,
            stop_fade_start_env: 1.0,
            stopping_with_fade: false,
            gain_alpha,
            current_gain: 0.0,
            seen_play_epoch,
            was_playing: false,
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

    fn render<T>(&mut self, data: &mut [T])
    where
        T: SizedSample + FromSample<f32>,
    {
        // RT_REGION_START: preview_output_callback
        let num_channels = self.num_channels;
        let frames = data.len() / num_channels;
        if frames == 0 {
            return;
        }
        let silence = Self::convert_sample::<T>(0.0);
        let total_frames = self.clips.total_frames;
        let clip_count = self.clips.clips.len();

        let state = self.shared.state.load(Ordering::Acquire);
        let epoch = self.shared.play_epoch.load(Ordering::Acquire);
        if epoch != self.seen_play_epoch {
            self.seen_play_epoch = epoch;
            self.fade_in_pos = 0;
            self.stopping_with_fade = false;
            self.stop_fade_pos = 0;
            self.stop_fade_start_env = 1.0;
            self.current_gain = 0.0;
        }

        let fade_req = self.shared.stop_fade_request.swap(false, Ordering::AcqRel);
        if fade_req && self.was_playing && !self.stopping_with_fade {
            let fade_len = self.fade_len.max(1);
            self.stopping_with_fade = true;
            self.stop_fade_pos = 0;
            self.stop_fade_start_env = (self.fade_in_pos as f32 / fade_len as f32).min(1.0);
        }

        if state == STATE_PLAYING || !self.stopping_with_fade {
            let seek = self.shared.seek_request.swap(SEEK_NONE, Ordering::AcqRel);
            if seek != SEEK_NONE {
                self.pos_frames = (seek as usize).min(total_frames);
                self.fade_in_pos = 0;
                self.crossfade_pos = self.crossfade_len;
                self.shared
                    .position_frames
                    .store(self.pos_frames as u64, Ordering::Release);
            }
        }

        if state != STATE_PLAYING || total_frames == 0 || clip_count == 0 {
            if self.stopping_with_fade && total_frames > 0 && clip_count > 0 {
                let fade_len = self.fade_len.max(1);
                let mut done = false;
                for frame in 0..frames {
                    let cursor = self.pos_frames.saturating_add(self.stop_fade_pos);
                    if done || self.stop_fade_pos >= fade_len || cursor >= total_frames {
                        done = true;
                        let base = frame * num_channels;
                        for ch in 0..num_channels {
                            data[base + ch] = silence;
                        }
                        continue;
                    }
                    let t = self.stop_fade_pos as f32 / fade_len as f32;
                    let fade_env =
                        self.stop_fade_start_env * 0.5 * (1.0 + (std::f32::consts::PI * t).cos());
                    let sample = self.clips.sample_at(self.current_clip, cursor)
                        * self.current_gain
                        * fade_env;
                    let converted = Self::convert_sample::<T>(sample);
                    let base = frame * num_channels;
                    for ch in 0..num_channels {
                        data[base + ch] = converted;
                    }
                    self.stop_fade_pos = self.stop_fade_pos.saturating_add(1);
                    if self.stop_fade_pos >= fade_len {
                        done = true;
                    }
                }
                if done {
                    self.stopping_with_fade = false;
                    self.was_playing = false;
                    self.current_gain = 0.0;
                    self.stop_fade_start_env = 1.0;
                    if state == STATE_STOPPED {
                        self.pos_frames = 0;
                    }
                }
                return;
            }
            if state == STATE_STOPPED {
                self.pos_frames = 0;
                self.shared.position_frames.store(0, Ordering::Release);
                self.stopping_with_fade = false;
                self.stop_fade_pos = 0;
                self.stop_fade_start_env = 1.0;
            }
            self.was_playing = false;
            self.current_gain = 0.0;
            for slot in data.iter_mut() {
                *slot = silence;
            }
            return;
        }

        let requested_clip = self
            .shared
            .active_clip
            .load(Ordering::Acquire)
            .min(clip_count - 1);
        if requested_clip != self.current_clip {
            if self.was_playing && !self.stopping_with_fade {
                self.prev_clip = self.current_clip;
                self.current_clip = requested_clip;
                self.crossfade_pos = 0;
            } else {
                self.prev_clip = requested_clip;
                self.current_clip = requested_clip;
                self.crossfade_pos = self.crossfade_len;
            }
        }

        let looping = self.shared.looping.load(Ordering::Relaxed);
        let target_gain = self.shared.target_gain_for_clip(self.current_clip);
        let prev_gain = if self.crossfade_pos < self.crossfade_len {
            self.shared.target_gain_for_clip(self.prev_clip)
        } else {
            target_gain
        };
        if !self.was_playing {
            self.was_playing = true;
            self.fade_in_pos = 0;
            self.current_gain = target_gain;
        }

        let mut finished = false;
        let fade_len = self.fade_len.max(1);
        let xfade_len = self.crossfade_len.max(1);
        let end_fade_start = total_frames.saturating_sub(fade_len);

        for frame in 0..frames {
            if finished || self.pos_frames >= total_frames {
                if looping && total_frames > 0 && !self.stopping_with_fade {
                    self.pos_frames = 0;
                } else {
                    finished = true;
                    let base = frame * num_channels;
                    for ch in 0..num_channels {
                        data[base + ch] = silence;
                    }
                    continue;
                }
            }

            let raw_sample = if self.crossfade_pos < xfade_len {
                let t = (self.crossfade_pos as f32 + 0.5) / xfade_len as f32;
                let w = 0.5 * (1.0 - (t * std::f32::consts::PI).cos());
                let prev_s = self.clips.sample_at(self.prev_clip, self.pos_frames) * prev_gain;
                let curr_s = self.clips.sample_at(self.current_clip, self.pos_frames) * target_gain;
                self.crossfade_pos = self.crossfade_pos.saturating_add(1);
                self.current_gain = target_gain;
                prev_s * (1.0 - w) + curr_s * w
            } else {
                if !self.current_gain.is_finite() {
                    self.current_gain = target_gain;
                }
                self.current_gain += self.gain_alpha * (target_gain - self.current_gain);
                self.clips.sample_at(self.current_clip, self.pos_frames) * self.current_gain
            };

            let mut env = 1.0_f32;
            if self.fade_in_pos < fade_len {
                let t = (self.fade_in_pos + 1) as f32 / fade_len as f32;
                env *= t;
                self.fade_in_pos = self.fade_in_pos.saturating_add(1);
            }
            if !looping && self.pos_frames >= end_fade_start {
                let rem = total_frames - self.pos_frames;
                env *= (rem as f32) / (fade_len as f32);
            }
            if self.stopping_with_fade {
                if self.stop_fade_pos >= fade_len {
                    finished = true;
                    env = 0.0;
                } else {
                    let t = self.stop_fade_pos as f32 / fade_len as f32;
                    env *=
                        self.stop_fade_start_env * 0.5 * (1.0 + (std::f32::consts::PI * t).cos());
                    self.stop_fade_pos = self.stop_fade_pos.saturating_add(1);
                }
            }

            let converted = Self::convert_sample::<T>(raw_sample * env);
            let base = frame * num_channels;
            for ch in 0..num_channels {
                data[base + ch] = converted;
            }
            self.pos_frames = self.pos_frames.saturating_add(1);
        }

        self.shared
            .position_frames
            .store(self.pos_frames as u64, Ordering::Release);
        if finished {
            self.was_playing = false;
            if self.stopping_with_fade {
                self.stopping_with_fade = false;
                self.stop_fade_start_env = 1.0;
                self.pos_frames = 0;
                self.shared.position_frames.store(0, Ordering::Release);
                self.shared.state.store(STATE_STOPPED, Ordering::Release);
            } else {
                self.shared.state.store(STATE_FINISHED, Ordering::Release);
            }
        }
        // RT_REGION_END: preview_output_callback
    }
}

struct OpenedDeviceInfo {
    name: String,
    endpoint_id: Option<String>,
    name_ordinal: u32,
    sample_rate: u32,
}

struct PreviewInner {
    shared: Arc<PreviewShared>,
    clip_names: Vec<String>,
    clip_indices: HashMap<String, usize>,
    source_clips: Vec<Vec<f32>>,
    source_sample_rate: u32,
    source_total_samples: usize,
    device_clips: Option<Arc<ClipSet>>,
    device_info: Option<OpenedDeviceInfo>,
    stream: Option<Stream>,
    active_clip_name: Option<String>,
}

impl PreviewInner {
    fn new() -> Self {
        Self {
            shared: Arc::new(PreviewShared::new()),
            clip_names: Vec::new(),
            clip_indices: HashMap::new(),
            source_clips: Vec::new(),
            source_sample_rate: 48_000,
            source_total_samples: 0,
            device_clips: None,
            device_info: None,
            stream: None,
            active_clip_name: None,
        }
    }

    fn resolve_device(
        endpoint_id: Option<&str>,
        device_name: Option<&str>,
        name_ordinal: u32,
    ) -> Result<OutputStreamSetup, String> {
        let trimmed_endpoint = endpoint_id.map(str::trim).filter(|s| !s.is_empty());
        let trimmed_name = device_name.map(str::trim).filter(|s| !s.is_empty());
        let setup = match (trimmed_endpoint, trimmed_name) {
            (Some(id), Some(name)) => {
                AudioOutput::from_named_device_identity_setup(name, name_ordinal, Some(id))
            }
            (Some(id), None) => AudioOutput::from_named_device_identity_setup("", 0, Some(id)),
            (None, Some(name)) => {
                AudioOutput::from_named_device_identity_setup(name, name_ordinal, None)
            }
            (None, None) => AudioOutput::from_default_device_setup(),
        };
        setup.map_err(|error| error.to_string())
    }

    fn build_stream<T>(
        device: cpal::Device,
        stream_config: StreamConfig,
        mut renderer: PreviewRenderer,
        shared: Arc<PreviewShared>,
    ) -> Result<Stream, String>
    where
        T: SizedSample + FromSample<f32>,
    {
        device
            .build_output_stream(
                stream_config,
                move |data: &mut [T], _: &cpal::OutputCallbackInfo| renderer.render(data),
                move |err| {
                    handle_preview_stream_error(
                        &err,
                        &shared.error_count,
                        &shared.error_code,
                        &shared.state,
                        &shared.failed,
                    );
                },
                None,
            )
            .map_err(|error| error.to_string())
    }

    fn stop_and_drop_stream(&mut self) {
        self.shared.state.store(STATE_STOPPED, Ordering::Release);
        self.shared.position_frames.store(0, Ordering::Release);
        self.shared.seek_request.store(SEEK_NONE, Ordering::Release);
        self.shared
            .stop_fade_request
            .store(false, Ordering::Release);
        if let Some(stream) = self.stream.take() {
            let _ = stream.pause();
            drop(stream);
        }
    }

    fn ensure_device_clips(&mut self, device_rate: u32) -> Result<Option<Arc<ClipSet>>, String> {
        if self.source_clips.is_empty() {
            self.device_clips = None;
            return Ok(None);
        }
        if let Some(existing) = &self.device_clips {
            if existing.device_sample_rate == device_rate {
                return Ok(Some(Arc::clone(existing)));
            }
        }
        let prepared = Arc::new(ClipSet::from_source_clips(
            &self.source_clips,
            self.source_sample_rate,
            device_rate,
        )?);
        self.device_clips = Some(Arc::clone(&prepared));
        Ok(Some(prepared))
    }

    fn open_stream_with_setup(&mut self, setup: OutputStreamSetup) -> Result<String, String> {
        self.stop_and_drop_stream();
        let sample_format = setup.supported_config.sample_format();
        let stream_config: StreamConfig = setup.supported_config.config();
        let device_rate = setup.device_info.sample_rate;
        let channels = setup.device_info.channels;
        let name = setup.device_info.name.clone();
        let endpoint_id = setup.device_info.endpoint_id.clone();

        let clip_set = self.ensure_device_clips(device_rate)?.unwrap_or_else(|| {
            Arc::new(ClipSet {
                clips: Box::new([]),
                total_frames: 0,
                device_sample_rate: device_rate,
            })
        });
        self.shared.error_code.store(ERR_NONE, Ordering::Release);
        self.shared.failed.store(false, Ordering::Release);
        self.shared.state.store(STATE_STOPPED, Ordering::Release);
        self.shared.position_frames.store(0, Ordering::Release);

        let renderer = PreviewRenderer::new(
            Arc::clone(&clip_set),
            Arc::clone(&self.shared),
            channels as usize,
        );
        let stream = dispatch_sample_format!(
            sample_format,
            S => Self::build_stream::<S>(
                setup.device,
                stream_config,
                renderer,
                Arc::clone(&self.shared),
            ),
            _ => Err(format!("unsupported output sample format: {sample_format}"))
        )?;
        stream.play().map_err(|error| error.to_string())?;
        self.stream = Some(stream);
        self.device_info = Some(OpenedDeviceInfo {
            name: name.clone(),
            endpoint_id,
            name_ordinal: 0,
            sample_rate: device_rate,
        });
        Ok(name)
    }

    fn current_rate(&self) -> u32 {
        self.device_info
            .as_ref()
            .map_or(self.source_sample_rate.max(1), |info| {
                info.sample_rate.max(1)
            })
    }

    fn duration_seconds(&self) -> f64 {
        if self.source_total_samples == 0 || self.source_sample_rate == 0 {
            return 0.0;
        }
        self.source_total_samples as f64 / f64::from(self.source_sample_rate)
    }

    fn position_seconds(&self) -> f64 {
        let rate = self.current_rate();
        let frames = self.shared.position_frames.load(Ordering::Acquire);
        (frames as f64 / f64::from(rate)).clamp(0.0, self.duration_seconds())
    }

    fn validate_and_stage_gains_db(
        clip_indices: &HashMap<String, usize>,
        gains_db: &HashMap<String, f64>,
        level_match_safety_gain_db: f64,
        raw_safety_gain_db: f64,
    ) -> Result<([u32; MAX_CLIPS], u32, u32), String> {
        if !level_match_safety_gain_db.is_finite() || !raw_safety_gain_db.is_finite() {
            return Err("safety gain must be finite".to_string());
        }
        let mut staged = [1.0_f32.to_bits(); MAX_CLIPS];
        for (name, &gain_db) in gains_db {
            if !gain_db.is_finite() {
                return Err(format!("level-match gain for clip {name:?} must be finite"));
            }
            if let Some(&idx) = clip_indices.get(name) {
                if let Some(slot) = staged.get_mut(idx) {
                    *slot = linear_from_db(gain_db.clamp(-120.0, 60.0)).to_bits();
                }
            }
        }
        let lm_safety_bits =
            linear_from_db(level_match_safety_gain_db.clamp(-120.0, 60.0)).to_bits();
        let raw_safety_bits = linear_from_db(raw_safety_gain_db.clamp(-120.0, 60.0)).to_bits();
        Ok((staged, lm_safety_bits, raw_safety_bits))
    }

    fn apply_gains_db(
        &self,
        gains_db: &HashMap<String, f64>,
        level_match_safety_gain_db: f64,
        raw_safety_gain_db: f64,
    ) -> Result<(), String> {
        let (staged, lm_safety_bits, raw_safety_bits) = Self::validate_and_stage_gains_db(
            &self.clip_indices,
            gains_db,
            level_match_safety_gain_db,
            raw_safety_gain_db,
        )?;
        for (slot, bits) in self.shared.clip_gains_bits.iter().zip(staged.iter()) {
            slot.store(*bits, Ordering::Relaxed);
        }
        self.shared
            .level_match_safety_bits
            .store(lm_safety_bits, Ordering::Release);
        self.shared
            .raw_safety_bits
            .store(raw_safety_bits, Ordering::Release);
        Ok(())
    }

    fn open_device_by_identity(
        &mut self,
        endpoint_id: Option<&str>,
        device_name: Option<&str>,
        name_ordinal: u32,
        fallback_to_default: bool,
    ) -> Result<String, String> {
        let setup = match Self::resolve_device(endpoint_id, device_name, name_ordinal) {
            Ok(setup) => setup,
            Err(primary_err) if fallback_to_default => {
                Self::resolve_device(None, None, 0).map_err(|_| primary_err)?
            }
            Err(error) => return Err(error),
        };
        let resolved_name = self.open_stream_with_setup(setup)?;
        if let Some(info) = &mut self.device_info {
            info.name_ordinal = name_ordinal;
        }
        Ok(resolved_name)
    }
}

impl Drop for PreviewInner {
    fn drop(&mut self) {
        self.stop_and_drop_stream();
    }
}

fn extract_mono_f32(value: &Bound<'_, PyAny>, name: &str) -> PyResult<Vec<f32>> {
    let (shape, array) = crate::py_buffer::flattened_f32(value)?;
    if shape.len() != 1 {
        return Err(PyValueError::new_err(format!(
            "preview clip {name:?} must be a mono one-dimensional array"
        )));
    }
    if array.iter().any(|sample| !sample.is_finite()) {
        return Err(PyValueError::new_err(format!(
            "preview clip {name:?} contains non-finite samples"
        )));
    }
    Ok(array)
}

/// Dedicated CPAL playback engine for listening comparison clips.
#[pyclass]
pub struct PreviewPlayer {
    inner: Mutex<PreviewInner>,
}

impl PreviewPlayer {
    fn lock_inner(&self) -> std::sync::MutexGuard<'_, PreviewInner> {
        self.inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }
}

#[pymethods]
impl PreviewPlayer {
    #[new]
    fn new() -> PyResult<Self> {
        catch_panic(|| {
            Ok(Self {
                inner: Mutex::new(PreviewInner::new()),
            })
        })
    }

    /// Load named mono `f32` clips (e.g. "original", "current", "proposed").
    /// All clips must share the same sample count and sample rate.
    #[pyo3(signature = (clips, sample_rate, *, level_match_gains_db=None, level_match_safety_gain_db=0.0, raw_safety_gain_db=0.0))]
    fn load_clips(
        &self,
        py: Python<'_>,
        clips: &Bound<'_, PyAny>,
        sample_rate: u32,
        level_match_gains_db: Option<HashMap<String, f64>>,
        level_match_safety_gain_db: f64,
        raw_safety_gain_db: f64,
    ) -> PyResult<()> {
        catch_panic(|| {
            if !(MIN_SAMPLE_RATE..=MAX_SAMPLE_RATE).contains(&sample_rate) {
                return Err(PyValueError::new_err(format!(
                    "sample_rate must be between {MIN_SAMPLE_RATE} and {MAX_SAMPLE_RATE} Hz"
                )));
            }
            let items = clips.call_method0("items")?;
            let mut names = Vec::new();
            let mut indices = HashMap::new();
            let mut buffers = Vec::new();
            let mut expected_len: Option<usize> = None;

            for item in items.try_iter()? {
                let pair = item?;
                let name: String = pair.get_item(0)?.extract()?;
                if name.is_empty() {
                    return Err(PyValueError::new_err("preview clip name must not be empty"));
                }
                if indices.contains_key(&name) {
                    return Err(PyValueError::new_err(format!(
                        "duplicate preview clip name {name:?}"
                    )));
                }
                if names.len() >= MAX_CLIPS {
                    return Err(PyValueError::new_err(format!(
                        "preview player supports at most {MAX_CLIPS} clips"
                    )));
                }
                let raw = pair.get_item(1)?;
                let samples = extract_mono_f32(&raw, &name)?;
                let length = *expected_len.get_or_insert(samples.len());
                if samples.len() != length {
                    return Err(PyValueError::new_err(
                        "all preview clips must have the same length",
                    ));
                }
                indices.insert(name.clone(), names.len());
                names.push(name);
                buffers.push(samples);
            }

            let gains = level_match_gains_db.unwrap_or_default();
            let (staged_gains, lm_safety_bits, raw_safety_bits) =
                PreviewInner::validate_and_stage_gains_db(
                    &indices,
                    &gains,
                    level_match_safety_gain_db,
                    raw_safety_gain_db,
                )
                .map_err(PyValueError::new_err)?;
            py.detach(|| {
                let mut inner = self.lock_inner();
                inner.stop_and_drop_stream();
                inner.clip_names = names;
                inner.clip_indices = indices;
                inner.source_clips = buffers;
                inner.source_sample_rate = sample_rate;
                inner.source_total_samples = expected_len.unwrap_or(0);
                inner.device_clips = None;
                inner.active_clip_name = inner.clip_names.first().cloned();
                inner.shared.active_clip.store(0, Ordering::Release);
                for (slot, bits) in inner.shared.clip_gains_bits.iter().zip(staged_gains.iter()) {
                    slot.store(*bits, Ordering::Relaxed);
                }
                inner
                    .shared
                    .level_match_safety_bits
                    .store(lm_safety_bits, Ordering::Release);
                inner
                    .shared
                    .raw_safety_bits
                    .store(raw_safety_bits, Ordering::Release);
                // Pre-resample for already selected device rate if one was opened.
                if let Some(info) = &inner.device_info {
                    let rate = info.sample_rate;
                    inner
                        .ensure_device_clips(rate)
                        .map_err(PyRuntimeError::new_err)?;
                }
                Ok(())
            })
        })
    }

    /// Update per-clip level-match gains and shared safety gains atomically.
    #[pyo3(signature = (gains_db, *, level_match_safety_gain_db=0.0, raw_safety_gain_db=0.0))]
    fn set_level_match_gains(
        &self,
        gains_db: HashMap<String, f64>,
        level_match_safety_gain_db: f64,
        raw_safety_gain_db: f64,
    ) -> PyResult<()> {
        catch_panic(|| {
            let inner = self.lock_inner();
            inner
                .apply_gains_db(&gains_db, level_match_safety_gain_db, raw_safety_gain_db)
                .map_err(PyValueError::new_err)
        })
    }

    fn set_level_match(&self, enabled: bool) -> PyResult<()> {
        catch_panic(|| {
            let inner = self.lock_inner();
            inner
                .shared
                .level_match_enabled
                .store(enabled, Ordering::Release);
            Ok(())
        })
    }

    fn level_match(&self) -> PyResult<bool> {
        catch_panic(|| {
            let inner = self.lock_inner();
            Ok(inner.shared.level_match_enabled.load(Ordering::Acquire))
        })
    }

    fn set_volume(&self, volume: f32) -> PyResult<()> {
        catch_panic(|| {
            if !volume.is_finite() || volume < 0.0 {
                return Err(PyValueError::new_err(
                    "volume must be a finite non-negative number",
                ));
            }
            let clamped = volume.clamp(0.0, MAX_VOLUME);
            let inner = self.lock_inner();
            inner
                .shared
                .volume_bits
                .store(clamped.to_bits(), Ordering::Relaxed);
            Ok(())
        })
    }

    fn volume(&self) -> PyResult<f32> {
        catch_panic(|| {
            let inner = self.lock_inner();
            Ok(f32::from_bits(
                inner.shared.volume_bits.load(Ordering::Relaxed),
            ))
        })
    }

    fn set_looping(&self, looping: bool) -> PyResult<()> {
        catch_panic(|| {
            let inner = self.lock_inner();
            inner.shared.looping.store(looping, Ordering::Release);
            Ok(())
        })
    }

    fn looping(&self) -> PyResult<bool> {
        catch_panic(|| {
            let inner = self.lock_inner();
            Ok(inner.shared.looping.load(Ordering::Acquire))
        })
    }

    /// Open an output device using the unified identity fields from `list_output_devices`.
    #[pyo3(signature = (endpoint_id=None, device_name=None, name_ordinal=0, *, fallback_to_default=false))]
    fn open_device(
        &self,
        py: Python<'_>,
        endpoint_id: Option<String>,
        device_name: Option<String>,
        name_ordinal: u32,
        fallback_to_default: bool,
    ) -> PyResult<String> {
        catch_panic(|| {
            py.detach(|| {
                let mut inner = self.lock_inner();
                inner
                    .open_device_by_identity(
                        endpoint_id.as_deref(),
                        device_name.as_deref(),
                        name_ordinal,
                        fallback_to_default,
                    )
                    .map_err(PyRuntimeError::new_err)
            })
        })
    }

    /// Start or resume playback of `clip_name` (or switch smoothly if already playing).
    #[pyo3(signature = (clip_name=None, start_seconds=None))]
    fn play(
        &self,
        py: Python<'_>,
        clip_name: Option<String>,
        start_seconds: Option<f64>,
    ) -> PyResult<()> {
        catch_panic(|| {
            py.detach(|| {
                let mut inner = self.lock_inner();
                if inner.source_clips.is_empty() {
                    return Err(PyRuntimeError::new_err("no preview clips are loaded"));
                }
                let target_index = if let Some(name) = clip_name {
                    let &idx = inner
                        .clip_indices
                        .get(&name)
                        .ok_or_else(|| PyKeyError::new_err(format!("unknown clip {name:?}")))?;
                    inner.active_clip_name = Some(name);
                    idx
                } else {
                    inner.shared.active_clip.load(Ordering::Acquire)
                };
                inner
                    .shared
                    .active_clip
                    .store(target_index, Ordering::Release);

                if inner.stream.is_none() {
                    let (endpoint_id, name, ordinal) = match &inner.device_info {
                        Some(info) => (
                            info.endpoint_id.clone(),
                            Some(info.name.clone()),
                            info.name_ordinal,
                        ),
                        None => (None, None, 0),
                    };
                    inner
                        .open_device_by_identity(
                            endpoint_id.as_deref(),
                            name.as_deref(),
                            ordinal,
                            true,
                        )
                        .map_err(PyRuntimeError::new_err)?;
                }

                let device_rate = inner.current_rate();
                let total_frames = inner
                    .device_clips
                    .as_ref()
                    .map_or(0, |set| set.total_frames);
                if let Some(seconds) = start_seconds {
                    if !seconds.is_finite() || seconds < 0.0 {
                        return Err(PyValueError::new_err(
                            "start_seconds must be a finite non-negative number",
                        ));
                    }
                    let frame =
                        ((seconds * f64::from(device_rate)).round() as usize).min(total_frames);
                    inner
                        .shared
                        .seek_request
                        .store(frame as u64, Ordering::Release);
                    inner
                        .shared
                        .position_frames
                        .store(frame as u64, Ordering::Release);
                } else {
                    let current_state = inner.shared.state.load(Ordering::Acquire);
                    if current_state == STATE_FINISHED || current_state == STATE_STOPPED {
                        inner.shared.seek_request.store(0, Ordering::Release);
                        inner.shared.position_frames.store(0, Ordering::Release);
                    }
                }
                let prev_state = inner.shared.state.load(Ordering::Acquire);
                if prev_state != STATE_PLAYING {
                    inner.shared.play_epoch.fetch_add(1, Ordering::AcqRel);
                }
                inner
                    .shared
                    .stop_fade_request
                    .store(false, Ordering::Release);
                inner.shared.state.store(STATE_PLAYING, Ordering::Release);
                Ok(())
            })
        })
    }

    /// Switch seamlessly to another loaded clip with a short click-free crossfade.
    fn switch_clip(&self, clip_name: String) -> PyResult<()> {
        catch_panic(|| {
            let mut inner = self.lock_inner();
            let &idx = inner
                .clip_indices
                .get(&clip_name)
                .ok_or_else(|| PyKeyError::new_err(format!("unknown clip {clip_name:?}")))?;
            inner.active_clip_name = Some(clip_name);
            inner.shared.active_clip.store(idx, Ordering::Release);
            Ok(())
        })
    }

    fn pause(&self) -> PyResult<()> {
        catch_panic(|| {
            let inner = self.lock_inner();
            if inner.shared.state.load(Ordering::Acquire) == STATE_PLAYING {
                if inner.stream.is_some() {
                    inner
                        .shared
                        .stop_fade_request
                        .store(true, Ordering::Release);
                }
                inner.shared.state.store(STATE_PAUSED, Ordering::Release);
            }
            Ok(())
        })
    }

    fn stop(&self) -> PyResult<()> {
        catch_panic(|| {
            let inner = self.lock_inner();
            let was_playing = inner.shared.state.load(Ordering::Acquire) == STATE_PLAYING;
            if inner.stream.is_some() && was_playing {
                inner
                    .shared
                    .stop_fade_request
                    .store(true, Ordering::Release);
            } else {
                inner
                    .shared
                    .stop_fade_request
                    .store(false, Ordering::Release);
            }
            inner.shared.position_frames.store(0, Ordering::Release);
            inner
                .shared
                .seek_request
                .store(SEEK_NONE, Ordering::Release);
            inner.shared.state.store(STATE_STOPPED, Ordering::Release);
            Ok(())
        })
    }

    fn seek(&self, seconds: f64) -> PyResult<()> {
        catch_panic(|| {
            if !seconds.is_finite() || seconds < 0.0 {
                return Err(PyValueError::new_err(
                    "seconds must be a finite non-negative number",
                ));
            }
            let inner = self.lock_inner();
            let total_frames = inner
                .device_clips
                .as_ref()
                .map_or(inner.source_total_samples, |set| set.total_frames);
            let rate = inner.current_rate();
            let target = ((seconds * f64::from(rate)).round() as usize).min(total_frames);
            inner
                .shared
                .seek_request
                .store(target as u64, Ordering::Release);
            inner
                .shared
                .position_frames
                .store(target as u64, Ordering::Release);
            Ok(())
        })
    }

    fn position_seconds(&self) -> PyResult<f64> {
        catch_panic(|| Ok(self.lock_inner().position_seconds()))
    }

    fn duration_seconds(&self) -> PyResult<f64> {
        catch_panic(|| Ok(self.lock_inner().duration_seconds()))
    }

    fn state(&self) -> PyResult<&'static str> {
        catch_panic(|| {
            let inner = self.lock_inner();
            Ok(state_name(inner.shared.state.load(Ordering::Acquire)))
        })
    }

    fn is_playing(&self) -> PyResult<bool> {
        catch_panic(|| {
            let inner = self.lock_inner();
            Ok(inner.shared.state.load(Ordering::Acquire) == STATE_PLAYING)
        })
    }

    fn active_clip(&self) -> PyResult<Option<String>> {
        catch_panic(|| Ok(self.lock_inner().active_clip_name.clone()))
    }

    fn clip_names(&self) -> PyResult<Vec<String>> {
        catch_panic(|| Ok(self.lock_inner().clip_names.clone()))
    }

    fn device_name(&self) -> PyResult<Option<String>> {
        catch_panic(|| {
            Ok(self
                .lock_inner()
                .device_info
                .as_ref()
                .map(|d| d.name.clone()))
        })
    }

    fn device_endpoint_id(&self) -> PyResult<Option<String>> {
        catch_panic(|| {
            Ok(self
                .lock_inner()
                .device_info
                .as_ref()
                .and_then(|d| d.endpoint_id.clone()))
        })
    }

    fn device_sample_rate(&self) -> PyResult<Option<u32>> {
        catch_panic(|| {
            Ok(self
                .lock_inner()
                .device_info
                .as_ref()
                .map(|d| d.sample_rate))
        })
    }

    fn last_error(&self) -> PyResult<Option<String>> {
        catch_panic(|| {
            let inner = self.lock_inner();
            let code = inner.shared.error_code.load(Ordering::Acquire);
            Ok(error_message(code).map(str::to_string))
        })
    }

    /// Close the active output stream and release audio resources.
    fn close(&self, py: Python<'_>) -> PyResult<()> {
        catch_panic(|| {
            py.detach(|| {
                let mut inner = self.lock_inner();
                inner.stop_and_drop_stream();
            });
            Ok(())
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_test_renderer(
        clips: Vec<Vec<f32>>,
        device_rate: u32,
        channels: usize,
    ) -> (PreviewRenderer, Arc<PreviewShared>) {
        let clip_set =
            Arc::new(ClipSet::from_source_clips(&clips, device_rate, device_rate).unwrap());
        let shared = Arc::new(PreviewShared::new());
        let renderer = PreviewRenderer::new(clip_set, Arc::clone(&shared), channels);
        (renderer, shared)
    }

    #[test]
    fn preview_callback_region_is_rt_clean() {
        let source = include_str!("preview_player.rs");
        let region = crate::rt_scan::marked_region(source, "preview_output_callback");
        crate::rt_scan::assert_rt_clean("preview_player.rs:preview_output_callback", region);
        let err_region = crate::rt_scan::marked_region(source, "preview_error_callback");
        crate::rt_scan::assert_rt_clean("preview_player.rs:preview_error_callback", err_region);
    }

    #[test]
    fn preview_renderer_plays_stereo_with_no_allocations() {
        let clip_a = vec![0.4_f32; 4_800];
        let clip_b = vec![-0.4_f32; 4_800];
        let (mut renderer, shared) = make_test_renderer(vec![clip_a, clip_b], 48_000, 2);
        shared.state.store(STATE_PLAYING, Ordering::Release);

        let mut out = vec![0.0_f32; 512 * 2];
        crate::test_alloc::assert_no_allocations("preview render steady", || {
            renderer.render(&mut out);
        });
        assert_eq!(out[out.len() - 2], out[out.len() - 1]);
        assert!((out[out.len() - 2] - 0.4).abs() < 0.01);
        assert_eq!(shared.position_frames.load(Ordering::Acquire), 512);
    }

    #[test]
    fn preview_renderer_crossfades_on_clip_switch_without_allocating_or_clicking() {
        let clip_a = vec![0.5_f32; 9_600];
        let clip_b = vec![-0.5_f32; 9_600];
        let (mut renderer, shared) = make_test_renderer(vec![clip_a, clip_b], 48_000, 1);
        shared.state.store(STATE_PLAYING, Ordering::Release);

        let mut first = vec![0.0_f32; 512];
        renderer.render(&mut first);
        assert!((first[511] - 0.5).abs() < 1e-4);

        // Switch from +0.5 to -0.5; should crossfade smoothly over 5 ms (240 frames).
        shared.active_clip.store(1, Ordering::Release);
        let mut second = vec![0.0_f32; 512];
        crate::test_alloc::assert_no_allocations("preview render crossfade", || {
            renderer.render(&mut second);
        });
        // No abrupt jump between adjacent samples during crossfade.
        let mut prev = first[511];
        for &sample in &second {
            assert!(
                (sample - prev).abs() < 0.02,
                "click detected: {prev} -> {sample}"
            );
            prev = sample;
        }
        assert!((second[511] - (-0.5)).abs() < 1e-4);
    }

    #[test]
    fn preview_renderer_toggles_level_match_and_respects_seek_pause_and_eof() {
        let clip_a = vec![0.4_f32; 2_400];
        let clip_b = vec![0.4_f32; 2_400];
        let (mut renderer, shared) = make_test_renderer(vec![clip_a, clip_b], 48_000, 1);
        shared.clip_gains_bits[0].store(0.5_f32.to_bits(), Ordering::Relaxed);
        shared.level_match_enabled.store(true, Ordering::Release);
        shared.state.store(STATE_PLAYING, Ordering::Release);

        let mut out = vec![0.0_f32; 512];
        crate::test_alloc::assert_no_allocations("preview render level match", || {
            renderer.render(&mut out);
        });
        assert!((out[511] - 0.2).abs() < 0.01);

        // Toggle level match off -> ramps back toward 0.4 without re-rendering.
        shared.level_match_enabled.store(false, Ordering::Release);
        renderer.render(&mut out);
        assert!(out[511] > 0.35);

        // Seek near end and play past EOF -> transitions to STATE_FINISHED.
        shared.seek_request.store(2_200, Ordering::Release);
        renderer.render(&mut out);
        assert_eq!(shared.state.load(Ordering::Acquire), STATE_FINISHED);

        // Looping wraps instead of finishing.
        shared.looping.store(true, Ordering::Release);
        shared.seek_request.store(2_200, Ordering::Release);
        shared.state.store(STATE_PLAYING, Ordering::Release);
        renderer.render(&mut out);
        assert_eq!(shared.state.load(Ordering::Acquire), STATE_PLAYING);
        assert_eq!(shared.position_frames.load(Ordering::Acquire), 312);

        // Pause outputs silence and holds position.
        shared.state.store(STATE_PAUSED, Ordering::Release);
        renderer.render(&mut out);
        assert!(out.iter().all(|&s| s == 0.0));
        assert_eq!(shared.position_frames.load(Ordering::Acquire), 312);
    }

    #[test]
    fn preview_resample_mono_preserves_length_ratio_and_energy() {
        let source_rate = 44_100_u32;
        let target_rate = 48_000_u32;
        let len = 4_410_usize; // 0.1 s
        let sine: Vec<f32> = (0..len)
            .map(|i| 0.5 * (std::f32::consts::TAU * 440.0 * i as f32 / source_rate as f32).sin())
            .collect();
        let resampled = resample_mono(&sine, source_rate, target_rate).unwrap();
        assert_eq!(resampled.len(), 4_800);
        assert!(resampled.iter().all(|s| s.is_finite()));
        let rms: f64 = (resampled
            .iter()
            .skip(200)
            .take(4_400)
            .map(|&s| f64::from(s) * f64::from(s))
            .sum::<f64>()
            / 4_400.0)
            .sqrt();
        assert!(
            (rms - 0.5 / std::f64::consts::SQRT_2).abs() < 0.02,
            "rms={rms}"
        );
    }

    #[test]
    fn preview_stream_error_marks_device_loss_as_error_state() {
        let device_lost = cpal::Error::new(cpal::ErrorKind::DeviceNotAvailable);
        let count = AtomicU64::new(0);
        let code = AtomicU32::new(ERR_NONE);
        let state = AtomicU8::new(STATE_PLAYING);
        let failed = AtomicBool::new(false);

        handle_preview_stream_error(&device_lost, &count, &code, &state, &failed);
        assert_eq!(count.load(Ordering::Relaxed), 1);
        assert_eq!(code.load(Ordering::Relaxed), ERR_DEVICE_UNAVAILABLE);
        assert_eq!(state.load(Ordering::Relaxed), STATE_ERROR);
        assert!(failed.load(Ordering::Relaxed));
    }

    #[test]
    fn preview_player_pymethods_guard_panics_and_report_defaults() {
        let player = PreviewPlayer::new().unwrap();
        assert_eq!(player.state().unwrap(), "stopped");
        assert!(!player.is_playing().unwrap());
        assert_eq!(player.duration_seconds().unwrap(), 0.0);
        assert_eq!(player.position_seconds().unwrap(), 0.0);
        assert_eq!(player.volume().unwrap(), 1.0);
        assert!(!player.level_match().unwrap());
        assert!(!player.looping().unwrap());
    }

    #[test]
    fn preview_renderer_gain_overflow_never_latches_nan() {
        let clips = Arc::new(ClipSet {
            clips: vec![vec![0.25_f32; 512].into_boxed_slice()].into_boxed_slice(),
            total_frames: 512,
            device_sample_rate: 48_000,
        });
        let shared = Arc::new(PreviewShared::new());
        shared
            .volume_bits
            .store(1.0_f32.to_bits(), Ordering::Release);
        shared.level_match_enabled.store(true, Ordering::Release);
        shared.clip_gains_bits[0].store(1.0e25_f32.to_bits(), Ordering::Release);
        shared
            .level_match_safety_bits
            .store(1.0e25_f32.to_bits(), Ordering::Release);
        shared.play_epoch.store(1, Ordering::Release);
        shared.state.store(STATE_PLAYING, Ordering::Release);

        let mut renderer = PreviewRenderer::new(clips, Arc::clone(&shared), 1);
        let mut out = vec![0.0_f32; 128];
        renderer.render(&mut out);
        assert!(out.iter().all(|s| s.is_finite()));

        // Restoring normal gains must immediately produce finite non-zero audio (never latched NaN).
        shared.clip_gains_bits[0].store(1.0_f32.to_bits(), Ordering::Release);
        shared
            .level_match_safety_bits
            .store(1.0_f32.to_bits(), Ordering::Release);
        renderer.render(&mut out);
        assert!(out.iter().all(|s| s.is_finite()));
        assert!(out.iter().any(|&s| s.abs() > 0.05));
    }

    #[test]
    fn preview_renderer_fades_out_click_free_on_pause_and_stop_without_allocating() {
        let clip = vec![0.5_f32; 9_600];
        let (mut renderer, shared) = make_test_renderer(vec![clip], 48_000, 1);
        shared.state.store(STATE_PLAYING, Ordering::Release);

        let mut warmup = vec![0.0_f32; 512];
        renderer.render(&mut warmup);
        assert!((warmup[511] - 0.5).abs() < 1e-4);
        assert_eq!(shared.position_frames.load(Ordering::Acquire), 512);

        // Pause fade-out: request fade before state transition, verify smooth ramp and intact pos.
        shared.stop_fade_request.store(true, Ordering::Release);
        shared.state.store(STATE_PAUSED, Ordering::Release);
        let mut tail_a = vec![0.0_f32; 128];
        let mut tail_b = vec![0.0_f32; 256];
        crate::test_alloc::assert_no_allocations("preview pause fade-out", || {
            renderer.render(&mut tail_a);
            renderer.render(&mut tail_b);
        });
        let mut prev = warmup[511];
        for &sample in tail_a.iter().chain(tail_b.iter()) {
            assert!(
                (sample - prev).abs() < 0.02,
                "pause fade click: {prev} -> {sample}"
            );
            prev = sample;
        }
        assert!(tail_b[200..].iter().all(|&s| s == 0.0));
        assert_eq!(renderer.pos_frames, 512);
        assert_eq!(shared.position_frames.load(Ordering::Acquire), 512);
        assert_eq!(shared.state.load(Ordering::Acquire), STATE_PAUSED);

        // Resume and test stop fade-out: shared.position_frames stays 0, local pos resets after tail.
        shared.play_epoch.fetch_add(1, Ordering::AcqRel);
        shared.stop_fade_request.store(false, Ordering::Release);
        shared.state.store(STATE_PLAYING, Ordering::Release);
        renderer.render(&mut warmup);
        assert!((warmup[511] - 0.5).abs() < 1e-4);

        shared.stop_fade_request.store(true, Ordering::Release);
        shared.position_frames.store(0, Ordering::Release);
        shared.seek_request.store(SEEK_NONE, Ordering::Release);
        shared.state.store(STATE_STOPPED, Ordering::Release);
        crate::test_alloc::assert_no_allocations("preview stop fade-out", || {
            renderer.render(&mut tail_a);
            renderer.render(&mut tail_b);
        });
        let mut prev = warmup[511];
        for &sample in tail_a.iter().chain(tail_b.iter()) {
            assert!(
                (sample - prev).abs() < 0.02,
                "stop fade click: {prev} -> {sample}"
            );
            prev = sample;
        }
        assert!(tail_b[200..].iter().all(|&s| s == 0.0));
        assert_eq!(renderer.pos_frames, 0);
        assert_eq!(shared.position_frames.load(Ordering::Acquire), 0);
        assert_eq!(shared.state.load(Ordering::Acquire), STATE_STOPPED);
    }

    #[test]
    fn preview_apply_gains_db_is_atomic_on_invalid_mid_map_entry() {
        let mut inner = PreviewInner::new();
        inner.clip_indices.insert("a".to_string(), 0);
        inner.clip_indices.insert("b".to_string(), 1);
        inner.shared.clip_gains_bits[0].store(0.25_f32.to_bits(), Ordering::Relaxed);
        inner.shared.clip_gains_bits[1].store(0.5_f32.to_bits(), Ordering::Relaxed);
        inner
            .shared
            .level_match_safety_bits
            .store(0.75_f32.to_bits(), Ordering::Relaxed);
        inner
            .shared
            .raw_safety_bits
            .store(0.85_f32.to_bits(), Ordering::Relaxed);

        let mut bad = HashMap::new();
        bad.insert("a".to_string(), -6.0);
        bad.insert("b".to_string(), f64::NAN);
        assert!(inner.apply_gains_db(&bad, -3.0, -1.0).is_err());

        assert_eq!(
            f32::from_bits(inner.shared.clip_gains_bits[0].load(Ordering::Relaxed)),
            0.25
        );
        assert_eq!(
            f32::from_bits(inner.shared.clip_gains_bits[1].load(Ordering::Relaxed)),
            0.5
        );
        assert_eq!(
            f32::from_bits(inner.shared.level_match_safety_bits.load(Ordering::Relaxed)),
            0.75
        );
        assert_eq!(
            f32::from_bits(inner.shared.raw_safety_bits.load(Ordering::Relaxed)),
            0.85
        );
    }
}
