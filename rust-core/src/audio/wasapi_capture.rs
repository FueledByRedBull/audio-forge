//! Windows capture stream on a short shared-mode engine period (`IAudioClient3`).
//!
//! At 48 kHz, period selection prefers exact divisors of 480 frames (`96` =
//! 2.0 ms, `120` = 2.5 ms, `160` = 3.33 ms, `240` = 5.0 ms) so RNNoise and
//! DeepFilterNet3 avoid frame-beat penalties while minimizing capture latency.
//! Any endpoint that offers nothing shorter, fails initialization, or fails
//! before capturing one second of audio falls back cleanly to cpal.

use super::bounded::{self, Unanswered};
use super::input::{InputCapturer, InputDeviceBuffer, InputFailure};
use super::output::{AtomicRawMode, RawModeOutcome};
use super::scheduling::ProAudioThread;
use super::wasapi_render::{
    buffer_duration_hns, check, classify_raw_mode_activate_err, hns_to_frames, is_float32_mix,
    query_stream_latency_us, short_period_frames, try_enable_raw_mode, wave_format, win32_hresult,
    Apartment, AudioClient3Vtbl, Client as RenderClient, Com, EnginePeriods, Event, Guid, Hresult,
    MixFormat, ProbeSlot, RunFailure, RunProgress, UnknownVtbl, AUDCLNT_E_BUFFER_SIZE_NOT_ALIGNED,
    AUDCLNT_SHAREMODE_EXCLUSIVE, AUDCLNT_SHAREMODE_SHARED, AUDCLNT_STREAMFLAGS_EVENTCALLBACK,
    E_FAIL, E_INVALIDARG, E_POINTER, FLOAT_SUBFORMAT, HNS_PER_SECOND, MAX_SILENT_WAITS,
    MAX_ZERO_FRAME_WAITS, PCM_SUBFORMAT, PROBE_TIMED_OUT, PROBE_TIMEOUT, TARGET_LOW_PERIOD_HNS,
    WAIT_MS, WAIT_OBJECT_0, WAIT_OBJECT_1, WAIT_TIMEOUT, WAVEFORMATEXTENSIBLE_LEN,
    WAVEFORMATEX_LEN, WAVE_FORMAT_EXTENSIBLE, WAVE_FORMAT_PCM,
};
use cpal::SampleFormat;
use std::ffi::c_void;
use std::ptr::{null, null_mut};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{sync_channel, SyncSender};
use std::sync::{Arc, Mutex, PoisonError};
use std::thread::JoinHandle;
use std::time::Duration;

const IID_AUDIO_CAPTURE_CLIENT: Guid = Guid(
    0xC8ADBD64,
    0xE71E,
    0x48A0,
    [0xA4, 0xDE, 0x18, 0x5C, 0x39, 0x5C, 0xD3, 0x17],
);
const AUDCLNT_BUFFERFLAGS_SILENT: u32 = 0x2;
/// Exact divisors of the 480-sample suppressor frame at 48 kHz (2.0 ms, 2.5 ms, 3.33 ms, 5.0 ms).
const PREFERRED_48K_CAPTURE_PERIODS: [u32; 4] = [96, 120, 160, 240];
/// Floor for requested exclusive capture period (2.0 ms in 100 ns units).
const MIN_EXCLUSIVE_PERIOD_HNS: i64 = 20_000;
const LOW_PERIOD_CAPTURE_OPEN_TIMEOUT: Duration = Duration::from_secs(5);
const MIN_CONVERT_SCRATCH_FRAMES: u32 = 4096;

/// Sample format negotiated for WASAPI capture.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ExclusiveFormat {
    F32,
    I24In32,
    I32,
    I16,
}

impl ExclusiveFormat {
    pub(super) const PROBE_ORDER: [Self; 4] = [Self::F32, Self::I24In32, Self::I32, Self::I16];

    pub(super) const fn bytes_per_sample(self) -> usize {
        match self {
            Self::F32 | Self::I24In32 | Self::I32 => 4,
            Self::I16 => 2,
        }
    }
}

/// Build the WAVEFORMAT buffer for an exclusive-mode format probe/open.
pub(super) fn build_exclusive_wave_format(
    sample_rate: u32,
    channels: u16,
    fmt: ExclusiveFormat,
) -> [u8; WAVEFORMATEXTENSIBLE_LEN] {
    let (tag, container_bits, valid_bits, subformat) = match fmt {
        ExclusiveFormat::F32 => (WAVE_FORMAT_EXTENSIBLE, 32_u16, 32_u16, FLOAT_SUBFORMAT),
        ExclusiveFormat::I24In32 => (WAVE_FORMAT_EXTENSIBLE, 32_u16, 24_u16, PCM_SUBFORMAT),
        ExclusiveFormat::I32 => (WAVE_FORMAT_EXTENSIBLE, 32_u16, 32_u16, PCM_SUBFORMAT),
        ExclusiveFormat::I16 => (WAVE_FORMAT_PCM, 16_u16, 16_u16, PCM_SUBFORMAT),
    };
    let sample_bytes = container_bits / 8;
    let block_align = channels.saturating_mul(sample_bytes);
    let extra = if tag == WAVE_FORMAT_PCM {
        0_u16
    } else {
        (WAVEFORMATEXTENSIBLE_LEN - WAVEFORMATEX_LEN) as u16
    };
    let mut format = [0_u8; WAVEFORMATEXTENSIBLE_LEN];
    format[0..2].copy_from_slice(&tag.to_le_bytes());
    format[2..4].copy_from_slice(&channels.to_le_bytes());
    format[4..8].copy_from_slice(&sample_rate.to_le_bytes());
    format[8..12].copy_from_slice(
        &sample_rate
            .saturating_mul(u32::from(block_align))
            .to_le_bytes(),
    );
    format[12..14].copy_from_slice(&block_align.to_le_bytes());
    format[14..16].copy_from_slice(&container_bits.to_le_bytes());
    format[16..18].copy_from_slice(&extra.to_le_bytes());
    if tag == WAVE_FORMAT_EXTENSIBLE {
        format[18..20].copy_from_slice(&valid_bits.to_le_bytes());
        // Keep channel mask 0 (direct-out layout).
        format[24..40].copy_from_slice(&subformat);
    }
    format
}

/// Convert raw integer PCM bytes (`I16`, `I24In32`, or `I32`) into `out`.
/// Returns the number of converted samples.
#[inline]
pub(super) fn convert_pcm_bytes_to_f32(raw: &[u8], fmt: ExclusiveFormat, out: &mut [f32]) -> usize {
    match fmt {
        ExclusiveFormat::I16 => {
            let count = (raw.len() / 2).min(out.len());
            for (dst, src) in out[..count].iter_mut().zip(raw.chunks_exact(2)) {
                let sample = i16::from_le_bytes([src[0], src[1]]);
                *dst = sample as f32 / 32_768.0;
            }
            count
        }
        ExclusiveFormat::I24In32 => {
            let count = (raw.len() / 4).min(out.len());
            for (dst, src) in out[..count].iter_mut().zip(raw.chunks_exact(4)) {
                let sample = i32::from_le_bytes([src[0], src[1], src[2], src[3]]);
                *dst = (sample >> 8) as f32 / 8_388_608.0;
            }
            count
        }
        ExclusiveFormat::I32 => {
            let count = (raw.len() / 4).min(out.len());
            for (dst, src) in out[..count].iter_mut().zip(raw.chunks_exact(4)) {
                let sample = i32::from_le_bytes([src[0], src[1], src[2], src[3]]);
                *dst = sample as f32 / 2_147_483_648.0;
            }
            count
        }
        ExclusiveFormat::F32 => 0,
    }
}

/// Compute aligned buffer duration in 100 ns units per WASAPI exclusive-mode retry docs.
fn aligned_buffer_hns(aligned_frames: u32, sample_rate: u32) -> i64 {
    let rate = i64::from(sample_rate.max(1));
    ((HNS_PER_SECOND * i64::from(aligned_frames)) + rate / 2) / rate
}

#[link(name = "kernel32")]
unsafe extern "system" {
    fn WaitForMultipleObjects(
        count: u32,
        handles: *const *mut c_void,
        wait_all: i32,
        milliseconds: u32,
    ) -> u32;
}

#[repr(C)]
struct CaptureClientVtbl {
    unknown: UnknownVtbl,
    get_buffer: unsafe extern "system" fn(
        *mut c_void,
        *mut *mut u8,
        *mut u32,
        *mut u32,
        *mut u64,
        *mut u64,
    ) -> Hresult,
    release_buffer: unsafe extern "system" fn(*mut c_void, u32) -> Hresult,
    get_next_packet_size: unsafe extern "system" fn(*mut c_void, *mut u32) -> Hresult,
}

/// Choose the shared-mode capture period. At 48 kHz, prefer exact divisors of
/// 480 in `[96, 120, 160, 240]` (lowest latency first) when offered by the
/// driver's fundamental period so neural suppressors avoid frame-beat
/// penalties. Only fall back to another shorter period when no divisor of 480
/// is offered.
pub(super) fn select_capture_period_frames(
    periods: EnginePeriods,
    sample_rate: u32,
) -> Option<u32> {
    if periods.fundamental == 0 || periods.default == 0 {
        return None;
    }
    let min_valid = periods.min.max(periods.fundamental);
    let max_valid = periods.max.min(periods.default.saturating_sub(1));
    if min_valid > max_valid {
        return None;
    }
    if sample_rate == 48_000 {
        for candidate in PREFERRED_48K_CAPTURE_PERIODS {
            if candidate >= min_valid
                && candidate <= max_valid
                && candidate % periods.fundamental == 0
            {
                return Some(candidate);
            }
        }
    }
    let wanted = hns_to_frames(TARGET_LOW_PERIOD_HNS, sample_rate).max(1);
    short_period_frames(periods, wanted)
}

/// Endpoints whose short-period capture stream failed before running 1 s;
/// cpal serves them until app restart.
static REFUSED_CAPTURE_ENDPOINTS: Mutex<Vec<(String, u32)>> = Mutex::new(Vec::new());
/// Separate list for exclusive-mode refusals so an exclusive failure never
/// blocks shared low-period capture on the same endpoint.
static REFUSED_EXCLUSIVE_CAPTURE_ENDPOINTS: Mutex<Vec<(String, u32)>> = Mutex::new(Vec::new());
static LOW_PERIOD_CAPTURE_OUTSTANDING: AtomicBool = AtomicBool::new(false);
static CAPTURE_PROBE_OUTSTANDING: AtomicBool = AtomicBool::new(false);

fn refused_code_in(list: &Mutex<Vec<(String, u32)>>, endpoint_id: &str) -> Option<u32> {
    let refused = list.lock().ok()?;
    refused
        .iter()
        .find(|(id, _)| id == endpoint_id)
        .map(|&(_, code)| code)
}

fn remember_refused_in(list: &Mutex<Vec<(String, u32)>>, endpoint_id: &str, hresult: Hresult) {
    if let Ok(mut refused) = list.lock() {
        if !refused.iter().any(|(id, _)| id == endpoint_id) {
            refused.push((endpoint_id.to_string(), hresult as u32));
        }
    }
}

fn refused_code(endpoint_id: &str) -> Option<u32> {
    refused_code_in(&REFUSED_CAPTURE_ENDPOINTS, endpoint_id)
}

fn remember_refused(endpoint_id: &str, hresult: Hresult) {
    remember_refused_in(&REFUSED_CAPTURE_ENDPOINTS, endpoint_id, hresult);
}

fn refused_exclusive_code(endpoint_id: &str) -> Option<u32> {
    refused_code_in(&REFUSED_EXCLUSIVE_CAPTURE_ENDPOINTS, endpoint_id)
}

fn remember_exclusive_refused(endpoint_id: &str, hresult: Hresult) {
    remember_refused_in(&REFUSED_EXCLUSIVE_CAPTURE_ENDPOINTS, endpoint_id, hresult);
}

fn failed_capture_probe(hresult: Hresult) -> InputDeviceBuffer {
    InputDeviceBuffer {
        failure_code: hresult as u32,
        ..InputDeviceBuffer::default()
    }
}

fn probe_capture_within(
    outstanding: &'static AtomicBool,
    timeout: Duration,
    read: impl FnOnce() -> Result<InputDeviceBuffer, Hresult> + Send + 'static,
) -> InputDeviceBuffer {
    if outstanding
        .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
        .is_err()
    {
        return failed_capture_probe(PROBE_TIMED_OUT);
    }
    let slot = ProbeSlot(outstanding);
    let read = move || {
        let _slot = slot;
        read()
    };
    match bounded::run_bounded("audioforge-input-probe", timeout, read) {
        Ok(Ok(buffer)) => buffer,
        Ok(Err(hresult)) => failed_capture_probe(hresult),
        Err(Unanswered::TimedOut) => failed_capture_probe(PROBE_TIMED_OUT),
        Err(Unanswered::NotStarted(error)) => failed_capture_probe(win32_hresult(&error)),
        Err(Unanswered::Ended) => failed_capture_probe(E_FAIL),
    }
}

fn read_standard_capture_buffer(
    endpoint_id: &str,
    sample_rate: u32,
    format: &[u8; WAVEFORMATEXTENSIBLE_LEN],
    fixed_frames: Option<u32>,
) -> Result<InputDeviceBuffer, Hresult> {
    let _apartment = Apartment::enter()?;
    // Declared before `audio` so the COM client releases before the event handle closes.
    let audio_event = Event::new()?;
    let audio = RenderClient::activate(endpoint_id)?;
    let (mut frames, mut default_period, mut minimum_period) = (0_u32, 0_i64, 0_i64);
    // SAFETY: The client is live, the format outlives the call, and out pointers are valid.
    // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
    unsafe {
        check((audio.vtbl().initialize)(
            audio.raw(),
            AUDCLNT_SHAREMODE_SHARED,
            AUDCLNT_STREAMFLAGS_EVENTCALLBACK,
            buffer_duration_hns(fixed_frames, sample_rate),
            0,
            format.as_ptr(),
            null(),
        ))?;
        check((audio.vtbl().set_event_handle)(
            audio.raw(),
            audio_event.raw(),
        ))?;
        check((audio.vtbl().get_buffer_size)(audio.raw(), &mut frames))?;
        check((audio.vtbl().get_device_period)(
            audio.raw(),
            &mut default_period,
            &mut minimum_period,
        ))?;
    }
    if frames == 0 {
        return Err(E_FAIL);
    }
    let stream_latency_us = query_stream_latency_us(&audio);
    Ok(InputDeviceBuffer {
        frames,
        period_frames: hns_to_frames(default_period, sample_rate),
        stream_latency_us,
        failure_code: 0,
    })
}

/// Probe the capture buffer, default period, and stream latency of a standard
/// CPAL shared-mode capture stream on Windows. Bounded by `PROBE_TIMEOUT`.
pub(crate) fn probe_standard_capture_buffer(
    endpoint_id: Option<&str>,
    sample_rate: u32,
    channels: u16,
    sample_format: SampleFormat,
    fixed_frames: Option<u32>,
) -> InputDeviceBuffer {
    let Some(endpoint_id) = endpoint_id else {
        return failed_capture_probe(E_POINTER);
    };
    let Some(format) = wave_format(sample_rate, channels, sample_format) else {
        return failed_capture_probe(E_INVALIDARG);
    };
    let endpoint_id = endpoint_id.to_owned();
    probe_capture_within(&CAPTURE_PROBE_OUTSTANDING, PROBE_TIMEOUT, move || {
        read_standard_capture_buffer(&endpoint_id, sample_rate, &format, fixed_frames)
    })
}

pub(crate) struct CaptureClient {
    audio: Com<AudioClient3Vtbl>,
    capture: Com<CaptureClientVtbl>,
    audio_event: Event,
    channels: usize,
    sample_rate: u32,
    format: ExclusiveFormat,
    convert_scratch: Vec<f32>,
    device_buffer: InputDeviceBuffer,
    exclusive: bool,
}

impl CaptureClient {
    fn open_with_raw_mode(
        endpoint_id: &str,
        sample_rate: u32,
        channels: u16,
        raw_mode_slot: &AtomicRawMode,
    ) -> Result<Option<Self>, Hresult> {
        let audio = match RenderClient::activate(endpoint_id) {
            Ok(audio) => audio,
            Err(hresult) => {
                raw_mode_slot.store(classify_raw_mode_activate_err(hresult));
                return Err(hresult);
            }
        };
        let raw_hr = try_enable_raw_mode(&audio);
        raw_mode_slot.store(RawModeOutcome::from_set_client_properties(raw_hr));
        let format = MixFormat::of(&audio)?;
        if !is_float32_mix(format.bytes(), sample_rate, channels) {
            return Ok(None);
        }
        let mut periods = EnginePeriods::default();
        // SAFETY: The client and format are live and the out pointers are valid.
        // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
        check(unsafe {
            (audio.vtbl().get_shared_mode_engine_period)(
                audio.raw(),
                format.as_ptr(),
                &mut periods.default,
                &mut periods.fundamental,
                &mut periods.min,
                &mut periods.max,
            )
        })?;
        let Some(period_frames) = select_capture_period_frames(periods, sample_rate) else {
            return Ok(None);
        };
        // SAFETY: As above; the format outlives the call, which copies it.
        // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
        check(unsafe {
            (audio.vtbl().initialize_shared_audio_stream)(
                audio.raw(),
                AUDCLNT_STREAMFLAGS_EVENTCALLBACK,
                period_frames,
                format.as_ptr(),
                null(),
            )
        })?;
        let audio_event = Event::new()?;
        let mut buffer_frames = 0_u32;
        let mut capture = null_mut();
        // SAFETY: The client is initialized and the out pointers are valid.
        // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
        let capture = unsafe {
            check((audio.vtbl().set_event_handle)(
                audio.raw(),
                audio_event.raw(),
            ))?;
            check((audio.vtbl().get_buffer_size)(
                audio.raw(),
                &mut buffer_frames,
            ))?;
            Com::own(
                (audio.vtbl().get_service)(audio.raw(), &IID_AUDIO_CAPTURE_CLIENT, &mut capture),
                capture,
            )?
        };
        let stream_latency_us = query_stream_latency_us(&audio);
        Ok(Some(Self {
            audio,
            capture,
            audio_event,
            channels: usize::from(channels),
            sample_rate,
            format: ExclusiveFormat::F32,
            convert_scratch: Vec::new(),
            device_buffer: InputDeviceBuffer {
                frames: buffer_frames,
                period_frames,
                stream_latency_us,
                failure_code: 0,
            },
            exclusive: false,
        }))
    }

    fn open_exclusive(
        endpoint_id: &str,
        sample_rate: u32,
        channels: u16,
    ) -> Result<Option<Self>, Hresult> {
        let mut audio = RenderClient::activate(endpoint_id)?;
        let (mut default_hns, mut min_hns) = (0_i64, 0_i64);
        // SAFETY: The client is live and the out pointers are valid.
        // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
        check(unsafe {
            (audio.vtbl().get_device_period)(audio.raw(), &mut default_hns, &mut min_hns)
        })?;
        let period_hns = min_hns.max(MIN_EXCLUSIVE_PERIOD_HNS);
        let mut selected = None;
        let mut last_format_hr: Hresult = 0;
        for fmt in ExclusiveFormat::PROBE_ORDER {
            let wave = build_exclusive_wave_format(sample_rate, channels, fmt);
            // SAFETY: In exclusive mode `ppClosestMatch` must be null; S_OK (0) means supported.
            // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
            let hr = unsafe {
                (audio.vtbl().is_format_supported)(
                    audio.raw(),
                    AUDCLNT_SHAREMODE_EXCLUSIVE,
                    wave.as_ptr(),
                    null_mut(),
                )
            };
            if hr == 0 {
                selected = Some((fmt, wave));
                break;
            }
            if hr < 0 {
                last_format_hr = hr;
            }
        }
        let Some((fmt, wave)) = selected else {
            return if last_format_hr < 0 {
                Err(last_format_hr)
            } else {
                Ok(None)
            };
        };
        // SAFETY: The client and format are live for the duration of Initialize.
        // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
        let init_hr = unsafe {
            (audio.vtbl().initialize)(
                audio.raw(),
                AUDCLNT_SHAREMODE_EXCLUSIVE,
                AUDCLNT_STREAMFLAGS_EVENTCALLBACK,
                period_hns,
                period_hns,
                wave.as_ptr(),
                null(),
            )
        };
        let mut effective_period_hns = period_hns;
        if init_hr == AUDCLNT_E_BUFFER_SIZE_NOT_ALIGNED {
            let mut aligned_frames = 0_u32;
            // SAFETY: After `AUDCLNT_E_BUFFER_SIZE_NOT_ALIGNED`, GetBufferSize returns
            // the driver's aligned frame count.
            // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
            check(unsafe { (audio.vtbl().get_buffer_size)(audio.raw(), &mut aligned_frames) })?;
            if aligned_frames == 0 {
                return Err(E_FAIL);
            }
            effective_period_hns = aligned_buffer_hns(aligned_frames, sample_rate);
            audio = RenderClient::activate(endpoint_id)?;
            // SAFETY: Fresh client initialized once with aligned duration and period.
            // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
            check(unsafe {
                (audio.vtbl().initialize)(
                    audio.raw(),
                    AUDCLNT_SHAREMODE_EXCLUSIVE,
                    AUDCLNT_STREAMFLAGS_EVENTCALLBACK,
                    effective_period_hns,
                    effective_period_hns,
                    wave.as_ptr(),
                    null(),
                )
            })?;
        } else {
            check(init_hr)?;
        }
        let audio_event = Event::new()?;
        let mut buffer_frames = 0_u32;
        let mut capture = null_mut();
        // SAFETY: The client is initialized and the out pointers are valid.
        // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
        let capture = unsafe {
            check((audio.vtbl().set_event_handle)(
                audio.raw(),
                audio_event.raw(),
            ))?;
            check((audio.vtbl().get_buffer_size)(
                audio.raw(),
                &mut buffer_frames,
            ))?;
            Com::own(
                (audio.vtbl().get_service)(audio.raw(), &IID_AUDIO_CAPTURE_CLIENT, &mut capture),
                capture,
            )?
        };
        let stream_latency_us = query_stream_latency_us(&audio);
        let period_frames = if buffer_frames > 0 {
            buffer_frames
        } else {
            hns_to_frames(effective_period_hns, sample_rate)
        };
        let channels_usize = usize::from(channels);
        let convert_scratch = if matches!(fmt, ExclusiveFormat::F32) {
            Vec::new()
        } else {
            vec![0.0_f32; buffer_frames.max(MIN_CONVERT_SCRATCH_FRAMES) as usize * channels_usize]
        };
        Ok(Some(Self {
            audio,
            capture,
            audio_event,
            channels: channels_usize,
            sample_rate,
            format: fmt,
            convert_scratch,
            device_buffer: InputDeviceBuffer {
                frames: buffer_frames,
                period_frames,
                stream_latency_us,
                failure_code: 0,
            },
            exclusive: true,
        }))
    }

    // RT_REGION_START: wasapi_capture_step
    /// Drain all packets currently queued by the capture engine.
    fn drain(&mut self, capturer: &mut InputCapturer) -> Result<u32, Hresult> {
        let mut captured_frames = 0_u32;
        loop {
            let mut packet_frames = 0_u32;
            // SAFETY: The client is live and `packet_frames` is valid.
            // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
            check(unsafe {
                (self.capture.vtbl().get_next_packet_size)(self.capture.raw(), &mut packet_frames)
            })?;
            if packet_frames == 0 {
                return Ok(captured_frames);
            }
            let mut data = null_mut();
            let mut frames = 0_u32;
            let mut flags = 0_u32;
            let mut device_pos = 0_u64;
            let mut qpc_pos = 0_u64;
            // SAFETY: `GetBuffer` returns `frames` frames of the negotiated format (or
            // signals `AUDCLNT_BUFFERFLAGS_SILENT`), valid until `ReleaseBuffer`.
            // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
            unsafe {
                check((self.capture.vtbl().get_buffer)(
                    self.capture.raw(),
                    &mut data,
                    &mut frames,
                    &mut flags,
                    &mut device_pos,
                    &mut qpc_pos,
                ))?;
                let mut slice_err: Option<Hresult> = None;
                if frames > 0 {
                    if (flags & AUDCLNT_BUFFERFLAGS_SILENT) != 0 || data.is_null() {
                        capturer.capture_silence(frames as usize);
                        captured_frames = captured_frames.saturating_add(frames);
                    } else if let Some(total_samples) = (frames as usize).checked_mul(self.channels)
                    {
                        if matches!(self.format, ExclusiveFormat::F32) {
                            if !(data as usize).is_multiple_of(std::mem::align_of::<f32>()) {
                                slice_err = Some(E_FAIL);
                            } else {
                                capturer.capture(std::slice::from_raw_parts(
                                    data.cast::<f32>(),
                                    total_samples,
                                ));
                                captured_frames = captured_frames.saturating_add(frames);
                            }
                        } else {
                            let sample_bytes = self.format.bytes_per_sample();
                            if let Some(total_bytes) = total_samples.checked_mul(sample_bytes) {
                                let raw =
                                    std::slice::from_raw_parts(data.cast::<u8>(), total_bytes);
                                let scratch_frames =
                                    (self.convert_scratch.len() / self.channels).max(1);
                                let chunk_samples = scratch_frames * self.channels;
                                let mut sample_offset = 0_usize;
                                while sample_offset < total_samples {
                                    let remaining = total_samples - sample_offset;
                                    let batch_samples = remaining.min(chunk_samples);
                                    let byte_start = sample_offset * sample_bytes;
                                    let byte_end = byte_start + batch_samples * sample_bytes;
                                    let converted = convert_pcm_bytes_to_f32(
                                        &raw[byte_start..byte_end],
                                        self.format,
                                        &mut self.convert_scratch[..batch_samples],
                                    );
                                    if converted > 0 {
                                        capturer.capture(&self.convert_scratch[..converted]);
                                    }
                                    sample_offset += batch_samples;
                                }
                                captured_frames = captured_frames.saturating_add(frames);
                            } else {
                                slice_err = Some(E_INVALIDARG);
                            }
                        }
                    } else {
                        slice_err = Some(E_INVALIDARG);
                    }
                }
                let release_res = check((self.capture.vtbl().release_buffer)(
                    self.capture.raw(),
                    frames,
                ));
                if let Some(err) = slice_err {
                    return Err(err);
                }
                release_res?;
            }
        }
    }
    // RT_REGION_END: wasapi_capture_step

    fn run(
        &mut self,
        capturer: &mut InputCapturer,
        started: &Event,
        stop: &Event,
    ) -> Result<(), RunFailure> {
        let waits = [stop.raw(), started.raw()];
        // SAFETY: Both handles stay open for the wait.
        // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
        if unsafe { WaitForMultipleObjects(2, waits.as_ptr(), 0, u32::MAX) } == WAIT_OBJECT_0 {
            return Ok(());
        }
        // SAFETY: The client is initialized and has its event handle.
        // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
        check(unsafe { (self.audio.vtbl().start)(self.audio.raw()) }).map_err(|hresult| {
            RunFailure {
                hresult,
                ran: false,
            }
        })?;
        let waits = [stop.raw(), self.audio_event.raw()];
        let mut silent_waits = 0;
        let mut zero_frame_waits = 0;
        let mut progress = RunProgress::new(self.sample_rate);
        let result = loop {
            // SAFETY: Both handles stay open for the wait.
            // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
            match unsafe { WaitForMultipleObjects(2, waits.as_ptr(), 0, WAIT_MS) } {
                WAIT_OBJECT_0 => break Ok(()),
                WAIT_OBJECT_1 => match self.drain(capturer) {
                    Ok(frames) => {
                        if frames > 0 {
                            silent_waits = 0;
                            zero_frame_waits = 0;
                            progress.filled(frames);
                        } else {
                            zero_frame_waits += 1;
                            if zero_frame_waits >= MAX_ZERO_FRAME_WAITS {
                                break Err(E_FAIL);
                            }
                        }
                    }
                    Err(hresult) => break Err(hresult),
                },
                WAIT_TIMEOUT => {
                    let mut padding = 0_u32;
                    // SAFETY: The client is live and `padding` is valid.
                    // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
                    let asked = check(unsafe {
                        (self.audio.vtbl().get_current_padding)(self.audio.raw(), &mut padding)
                    });
                    silent_waits += 1;
                    if let Err(hresult) = asked {
                        break Err(hresult);
                    }
                    if silent_waits >= MAX_SILENT_WAITS {
                        break Err(E_FAIL);
                    }
                }
                _ => break Err(E_FAIL),
            }
        };
        // SAFETY: The client was started above.
        // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
        unsafe { (self.audio.vtbl().stop)(self.audio.raw()) };
        result.map_err(|hresult| RunFailure {
            hresult,
            ran: progress.has_run(),
        })
    }
}

pub(crate) enum CaptureOpened {
    Running(LowPeriodCaptureStream),
    Declined {
        capturer: Box<InputCapturer>,
        failure_code: u32,
        raw_mode: RawModeOutcome,
    },
}

pub(crate) struct LowPeriodCaptureStream {
    started: Arc<Event>,
    stop: Arc<Event>,
    thread: Option<JoinHandle<()>>,
    device_buffer: InputDeviceBuffer,
    raw_mode: RawModeOutcome,
    exclusive: bool,
}

type CapturerSlot = Mutex<Option<InputCapturer>>;
type Ready = Result<(InputDeviceBuffer, bool), u32>;
type OpenCaptureClient = Box<dyn FnOnce() -> Result<Option<CaptureClient>, Hresult> + Send>;

fn declined(capturer: InputCapturer, failure_code: u32, raw_mode: RawModeOutcome) -> CaptureOpened {
    CaptureOpened::Declined {
        capturer: Box::new(capturer),
        failure_code,
        raw_mode,
    }
}

fn try_take_capturer(slot: &CapturerSlot) -> Option<InputCapturer> {
    slot.lock().unwrap_or_else(PoisonError::into_inner).take()
}

fn take_capturer(slot: &CapturerSlot) -> InputCapturer {
    try_take_capturer(slot)
        .expect("the capture thread takes the capturer only after it reports ready")
}

impl LowPeriodCaptureStream {
    pub(crate) fn open(
        endpoint_id: String,
        sample_rate: u32,
        channels: u16,
        capturer: InputCapturer,
        failure: InputFailure,
    ) -> CaptureOpened {
        if let Some(code) = refused_code(&endpoint_id) {
            return declined(capturer, code, RawModeOutcome::not_requested());
        }
        let raw_mode_slot = Arc::new(AtomicRawMode::new());
        let open_client: OpenCaptureClient = {
            let endpoint_id = endpoint_id.clone();
            let raw_mode_slot = Arc::clone(&raw_mode_slot);
            Box::new(move || {
                CaptureClient::open_with_raw_mode(
                    &endpoint_id,
                    sample_rate,
                    channels,
                    &raw_mode_slot,
                )
            })
        };
        Self::open_with_guard(
            &LOW_PERIOD_CAPTURE_OUTSTANDING,
            LOW_PERIOD_CAPTURE_OPEN_TIMEOUT,
            endpoint_id,
            false,
            open_client,
            raw_mode_slot,
            capturer,
            failure,
        )
    }

    pub(crate) fn open_exclusive(
        endpoint_id: String,
        sample_rate: u32,
        channels: u16,
        capturer: InputCapturer,
        failure: InputFailure,
    ) -> CaptureOpened {
        if let Some(code) = refused_exclusive_code(&endpoint_id) {
            return declined(capturer, code, RawModeOutcome::not_requested());
        }
        let open_client: OpenCaptureClient = {
            let endpoint_id = endpoint_id.clone();
            Box::new(move || CaptureClient::open_exclusive(&endpoint_id, sample_rate, channels))
        };
        Self::open_with_guard(
            &LOW_PERIOD_CAPTURE_OUTSTANDING,
            LOW_PERIOD_CAPTURE_OPEN_TIMEOUT,
            endpoint_id,
            true,
            open_client,
            Arc::new(AtomicRawMode::new()),
            capturer,
            failure,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn open_with_guard(
        outstanding: &'static AtomicBool,
        timeout: Duration,
        endpoint_id: String,
        exclusive_attempt: bool,
        open_client: OpenCaptureClient,
        raw_mode_slot: Arc<AtomicRawMode>,
        capturer: InputCapturer,
        failure: InputFailure,
    ) -> CaptureOpened {
        if outstanding
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            return declined(
                capturer,
                PROBE_TIMED_OUT as u32,
                RawModeOutcome::not_requested(),
            );
        }
        let open_slot = ProbeSlot(outstanding);
        let (started, stop) = match (Event::new(), Event::new()) {
            (Ok(started), Ok(stop)) => (Arc::new(started), Arc::new(stop)),
            (Err(hr), _) | (_, Err(hr)) => {
                return declined(capturer, hr as u32, RawModeOutcome::not_requested());
            }
        };
        let slot = Arc::new(CapturerSlot::new(Some(capturer)));
        let (ready_tx, ready_rx) = sync_channel::<Ready>(1);
        let spawned = {
            let (started, stop, slot) =
                (Arc::clone(&started), Arc::clone(&stop), Arc::clone(&slot));
            std::thread::Builder::new()
                .name("audioforge-input".into())
                .spawn(move || {
                    capture_thread(
                        open_slot,
                        &endpoint_id,
                        exclusive_attempt,
                        open_client,
                        &slot,
                        failure,
                        &started,
                        &stop,
                        ready_tx,
                    );
                })
        };
        let thread = match spawned {
            Ok(thread) => thread,
            Err(error) => {
                return declined(
                    take_capturer(&slot),
                    win32_hresult(&error) as u32,
                    RawModeOutcome::not_requested(),
                );
            }
        };
        match ready_rx.recv_timeout(timeout) {
            Ok(Ok((device_buffer, exclusive))) => CaptureOpened::Running(Self {
                started,
                stop,
                thread: Some(thread),
                device_buffer,
                raw_mode: raw_mode_slot.load(),
                exclusive,
            }),
            Ok(Err(failure_code)) => {
                let _ = thread.join();
                declined(
                    take_capturer(&slot),
                    failure_code,
                    raw_mode_slot.load().for_declined(),
                )
            }
            Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                if let Some(capturer) = try_take_capturer(&slot) {
                    stop.set();
                    declined(
                        capturer,
                        PROBE_TIMED_OUT as u32,
                        RawModeOutcome::not_requested(),
                    )
                } else {
                    match ready_rx.recv() {
                        Ok(Ok((device_buffer, exclusive))) => CaptureOpened::Running(Self {
                            started,
                            stop,
                            thread: Some(thread),
                            device_buffer,
                            raw_mode: raw_mode_slot.load(),
                            exclusive,
                        }),
                        Ok(Err(failure_code)) => {
                            stop.set();
                            let _ = thread.join();
                            declined(
                                take_capturer(&slot),
                                failure_code,
                                raw_mode_slot.load().for_declined(),
                            )
                        }
                        Err(_) => {
                            stop.set();
                            let _ = thread.join();
                            declined(
                                take_capturer(&slot),
                                PROBE_TIMED_OUT as u32,
                                raw_mode_slot.load().for_declined(),
                            )
                        }
                    }
                }
            }
            Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => {
                let _ = thread.join();
                declined(
                    take_capturer(&slot),
                    E_FAIL as u32,
                    raw_mode_slot.load().for_declined(),
                )
            }
        }
    }

    pub(crate) fn start(&self) {
        self.started.set();
    }

    pub(crate) fn pause(&self) {
        self.stop.set();
    }

    pub(crate) fn period_frames(&self) -> u32 {
        self.device_buffer.period_frames
    }

    pub(crate) fn device_buffer(&self) -> InputDeviceBuffer {
        self.device_buffer
    }

    pub(crate) fn raw_mode_outcome(&self) -> RawModeOutcome {
        self.raw_mode
    }

    pub(crate) fn is_exclusive(&self) -> bool {
        self.exclusive
    }
}

impl Drop for LowPeriodCaptureStream {
    fn drop(&mut self) {
        self.stop.set();
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn capture_thread(
    open_slot: ProbeSlot,
    endpoint_id: &str,
    exclusive_attempt: bool,
    open_client: OpenCaptureClient,
    capturer: &CapturerSlot,
    failure: InputFailure,
    started: &Event,
    stop: &Event,
    ready: SyncSender<Ready>,
) {
    let decline = |code: Hresult| {
        let _ = ready.send(Err(code as u32));
    };
    let _apartment = match Apartment::enter() {
        Ok(apartment) => apartment,
        Err(hresult) => return decline(hresult),
    };
    let mut client = {
        let _open_slot = open_slot;
        match open_client() {
            Ok(Some(client)) => client,
            Ok(None) => return decline(0),
            Err(hresult) => return decline(hresult),
        }
    };
    let pro_audio = match ProAudioThread::enter() {
        Ok(pro_audio) => pro_audio,
        Err(error) => return decline(win32_hresult(&error)),
    };
    if ready
        .send(Ok((client.device_buffer, client.exclusive)))
        .is_err()
    {
        return;
    }
    let Some(mut capturer) = try_take_capturer(capturer) else {
        return;
    };
    if let Err(run_failure) = client.run(&mut capturer, started, stop) {
        if run_failure.is_refusal() {
            if exclusive_attempt {
                remember_exclusive_refused(endpoint_id, run_failure.hresult);
            } else {
                remember_refused(endpoint_id, run_failure.hresult);
            }
        }
        failure.report();
    }
    let _ = pro_audio.finish();
}

#[cfg(test)]
mod tests {
    use super::*;

    fn periods(default: u32, fundamental: u32, min: u32, max: u32) -> EnginePeriods {
        EnginePeriods {
            default,
            fundamental,
            min,
            max,
        }
    }

    #[test]
    fn capture_period_prefers_480_divisors_at_48khz() {
        // Fine fundamental offering min=96 picks 96 (exact 480/5 = 2.0 ms).
        assert_eq!(
            select_capture_period_frames(periods(480, 1, 96, 480), 48_000),
            Some(96)
        );
        // Min 100 skips 96 and picks 120 (exact 480/4 = 2.5 ms).
        assert_eq!(
            select_capture_period_frames(periods(480, 1, 100, 480), 48_000),
            Some(120)
        );
        // Fine fundamental with min 128 (e.g. VB-Cable non-RAW) skips 96/120 and picks 160 (exact 480/3 = 3.33 ms).
        assert_eq!(
            select_capture_period_frames(periods(480, 1, 128, 480), 48_000),
            Some(160)
        );
        // 80-frame fundamental picks 160.
        assert_eq!(
            select_capture_period_frames(periods(480, 80, 80, 480), 48_000),
            Some(160)
        );
        // 120-frame fundamental picks 120 (exact 480/4 = 2.5 ms).
        assert_eq!(
            select_capture_period_frames(periods(480, 120, 120, 480), 48_000),
            Some(120)
        );
        // 96-frame fundamental picks 96 (exact 480/5 = 2.0 ms).
        assert_eq!(
            select_capture_period_frames(periods(480, 96, 96, 480), 48_000),
            Some(96)
        );
        // Min 200 skips 96/120/160 and picks 240.
        assert_eq!(
            select_capture_period_frames(periods(480, 1, 200, 480), 48_000),
            Some(240)
        );
        // If no divisor of 480 fits, falls back to shortest valid period below default.
        assert_eq!(
            select_capture_period_frames(periods(480, 128, 128, 480), 48_000),
            Some(128)
        );
        // If only default is offered, returns None (falls back to cpal).
        assert_eq!(
            select_capture_period_frames(periods(480, 480, 480, 480), 48_000),
            None
        );
    }

    #[test]
    fn capture_period_scales_outside_48khz() {
        assert_eq!(
            select_capture_period_frames(periods(441, 1, 128, 441), 44_100),
            Some(128)
        );
        assert_eq!(
            select_capture_period_frames(periods(960, 16, 256, 960), 96_000),
            Some(256)
        );
    }

    #[test]
    fn capture_refused_endpoint_keeps_first_code() {
        let id = "test-refused-capture-endpoint";
        assert_eq!(refused_code(id), None);
        remember_refused(id, E_FAIL);
        remember_refused(id, E_POINTER);
        assert_eq!(refused_code(id), Some(E_FAIL as u32));
    }

    #[test]
    fn exclusive_format_probe_order_and_wave_layouts() {
        assert_eq!(
            ExclusiveFormat::PROBE_ORDER,
            [
                ExclusiveFormat::F32,
                ExclusiveFormat::I24In32,
                ExclusiveFormat::I32,
                ExclusiveFormat::I16,
            ]
        );
        let f32_fmt = build_exclusive_wave_format(48_000, 2, ExclusiveFormat::F32);
        assert!(is_float32_mix(&f32_fmt, 48_000, 2));
        assert_eq!(u16::from_le_bytes([f32_fmt[18], f32_fmt[19]]), 32);

        let i24_fmt = build_exclusive_wave_format(48_000, 2, ExclusiveFormat::I24In32);
        assert_eq!(
            u16::from_le_bytes([i24_fmt[0], i24_fmt[1]]),
            WAVE_FORMAT_EXTENSIBLE
        );
        assert_eq!(u16::from_le_bytes([i24_fmt[12], i24_fmt[13]]), 8);
        assert_eq!(u16::from_le_bytes([i24_fmt[14], i24_fmt[15]]), 32);
        assert_eq!(u16::from_le_bytes([i24_fmt[18], i24_fmt[19]]), 24);
        assert_eq!(&i24_fmt[24..40], &PCM_SUBFORMAT);

        let i32_fmt = build_exclusive_wave_format(48_000, 1, ExclusiveFormat::I32);
        assert_eq!(
            u16::from_le_bytes([i32_fmt[0], i32_fmt[1]]),
            WAVE_FORMAT_EXTENSIBLE
        );
        assert_eq!(u16::from_le_bytes([i32_fmt[12], i32_fmt[13]]), 4);
        assert_eq!(u16::from_le_bytes([i32_fmt[14], i32_fmt[15]]), 32);
        assert_eq!(u16::from_le_bytes([i32_fmt[18], i32_fmt[19]]), 32);
        assert_eq!(&i32_fmt[24..40], &PCM_SUBFORMAT);

        let i16_fmt = build_exclusive_wave_format(48_000, 2, ExclusiveFormat::I16);
        assert_eq!(
            u16::from_le_bytes([i16_fmt[0], i16_fmt[1]]),
            WAVE_FORMAT_PCM
        );
        assert_eq!(u16::from_le_bytes([i16_fmt[12], i16_fmt[13]]), 4);
        assert_eq!(u16::from_le_bytes([i16_fmt[14], i16_fmt[15]]), 16);
        assert_eq!(u16::from_le_bytes([i16_fmt[16], i16_fmt[17]]), 0);
    }

    #[test]
    fn exclusive_pcm_conversion_scales_i16_i24_in_32_and_i32_without_allocating() {
        let mut out = [0.0_f32; 4];
        let mut i16_bytes = Vec::new();
        for sample in [0_i16, 16_384, -32_768, 32_767] {
            i16_bytes.extend_from_slice(&sample.to_le_bytes());
        }
        assert_eq!(
            convert_pcm_bytes_to_f32(&i16_bytes, ExclusiveFormat::I16, &mut out),
            4
        );
        assert!((out[0] - 0.0).abs() < 1e-6);
        assert!((out[1] - 0.5).abs() < 1e-6);
        assert!((out[2] - (-1.0)).abs() < 1e-6);
        assert!(out[3] > 0.9999 && out[3] < 1.0);

        let mut i24_bytes = Vec::new();
        for sample in [0_i32, 0x4000_0000, i32::MIN, 0x7FFF_FF00] {
            i24_bytes.extend_from_slice(&sample.to_le_bytes());
        }
        assert_eq!(
            convert_pcm_bytes_to_f32(&i24_bytes, ExclusiveFormat::I24In32, &mut out),
            4
        );
        assert!((out[0] - 0.0).abs() < 1e-6);
        assert!((out[1] - 0.5).abs() < 1e-6);
        assert!((out[2] - (-1.0)).abs() < 1e-6);
        assert!(out[3] > 0.99999 && out[3] < 1.0);

        let mut i32_bytes = Vec::new();
        for sample in [0_i32, 0x4000_0000, i32::MIN, i32::MAX] {
            i32_bytes.extend_from_slice(&sample.to_le_bytes());
        }
        assert_eq!(
            convert_pcm_bytes_to_f32(&i32_bytes, ExclusiveFormat::I32, &mut out),
            4
        );
        assert!((out[0] - 0.0).abs() < 1e-6);
        assert!((out[1] - 0.5).abs() < 1e-6);
        assert!((out[2] - (-1.0)).abs() < 1e-6);
        assert!(out[3] > 0.999999 && out[3] <= 1.0);

        assert_eq!(
            convert_pcm_bytes_to_f32(&i32_bytes, ExclusiveFormat::F32, &mut out),
            0
        );
    }

    #[test]
    fn exclusive_capture_refusal_does_not_block_shared_capture() {
        let id = "test-exclusive-only-refusal";
        assert_eq!(refused_exclusive_code(id), None);
        assert_eq!(refused_code(id), None);
        remember_exclusive_refused(id, E_FAIL);
        assert_eq!(refused_exclusive_code(id), Some(E_FAIL as u32));
        assert_eq!(refused_code(id), None);
    }

    #[test]
    fn capture_aligned_buffer_hns_rounds_to_nearest_100ns() {
        assert_eq!(aligned_buffer_hns(96, 48_000), 20_000);
        assert_eq!(aligned_buffer_hns(128, 48_000), 26_667);
        assert_eq!(aligned_buffer_hns(144, 48_000), 30_000);
    }

    #[test]
    fn wasapi_capture_probe_rejects_missing_endpoint_or_unsupported_format() {
        let no_endpoint = probe_standard_capture_buffer(None, 48_000, 2, SampleFormat::F32, None);
        assert_eq!(no_endpoint.frames, 0);
        assert_eq!(no_endpoint.failure_code, E_POINTER as u32);

        let bad_fmt =
            probe_standard_capture_buffer(Some("endpoint"), 48_000, 2, SampleFormat::F64, None);
        assert_eq!(bad_fmt.frames, 0);
        assert_eq!(bad_fmt.failure_code, E_INVALIDARG as u32);
    }

    #[test]
    fn wasapi_capture_step_is_rt_clean() {
        let source = include_str!("wasapi_capture.rs");
        let region = crate::rt_scan::marked_region(source, "wasapi_capture_step");
        crate::rt_scan::assert_rt_clean("wasapi_capture.rs:wasapi_capture_step", region);
    }
}
