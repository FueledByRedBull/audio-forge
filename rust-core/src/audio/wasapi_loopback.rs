//! Windows WASAPI speaker loopback capture feeding a bounded lock-free ring buffer.
//!
//! Produces mono 48 kHz `f32` reference samples for Acoustic Echo Cancellation
//! (AEC3) in Virtual Cable mode without blocking or allocating on the realtime
//! DSP thread. On non-Windows targets, [`WasapiLoopbackCapture::start`] returns
//! an explicit unsupported-platform error.

#[cfg(any(windows, test))]
use crate::audio::buffer::AudioRingBuffer;
use crate::audio::buffer::{AudioConsumer, AudioProducer};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
#[cfg(windows)]
use std::thread::JoinHandle;

/// Output sample rate expected by AudioForge's AEC3 stage.
#[cfg_attr(not(windows), allow(dead_code))]
const TARGET_SAMPLE_RATE: u32 = 48_000;
/// 10 ms silence block length at 48 kHz.
#[cfg_attr(not(windows), allow(dead_code))]
const SILENCE_BLOCK_SAMPLES: usize = 480;

#[cfg_attr(not(any(windows, test)), allow(dead_code))]
const AUDCLNT_E_DEVICE_INVALIDATED: i32 = 0x8889_0004_u32 as i32;
#[cfg_attr(not(any(windows, test)), allow(dead_code))]
const AUDCLNT_E_RESOURCES_INVALIDATED: i32 = 0x8889_0026_u32 as i32;
#[cfg_attr(not(any(windows, test)), allow(dead_code))]
const AUDCLNT_E_SERVICE_NOT_RUNNING: i32 = 0x8889_0010_u32 as i32;
#[cfg_attr(not(any(windows, test)), allow(dead_code))]
const E_INVALIDARG: i32 = 0x8007_0057_u32 as i32;

#[cfg_attr(not(any(windows, test)), allow(dead_code))]
const LOOPBACK_REOPEN_MIN_BACKOFF_MS: u64 = 250;
#[cfg_attr(not(any(windows, test)), allow(dead_code))]
const LOOPBACK_REOPEN_MAX_BACKOFF_MS: u64 = 2_000;
#[cfg_attr(not(windows), allow(dead_code))]
const LOOPBACK_REOPEN_POLL_SLICE_MS: u64 = 25;
#[cfg_attr(not(windows), allow(dead_code))]
const LOOPBACK_POLLING_SLEEP_MS: u64 = 5;
#[cfg_attr(not(windows), allow(dead_code))]
const LOOPBACK_INITIAL_OPEN_MAX_ATTEMPTS: u32 = 3;

#[cfg_attr(not(any(windows, test)), allow(dead_code))]
pub(crate) fn is_device_invalidated(hr: i32) -> bool {
    matches!(
        hr,
        AUDCLNT_E_DEVICE_INVALIDATED
            | AUDCLNT_E_RESOURCES_INVALIDATED
            | AUDCLNT_E_SERVICE_NOT_RUNNING
    )
}

#[cfg_attr(not(any(windows, test)), allow(dead_code))]
pub(crate) fn is_invalid_arg(hr: i32) -> bool {
    hr == E_INVALIDARG
}

/// Bounded exponential backoff (ms) before re-opening a loopback endpoint:
/// attempt 0 -> 250, 1 -> 500, 2 -> 1000, 3+ -> 2000.
#[cfg_attr(not(any(windows, test)), allow(dead_code))]
pub(crate) const fn loopback_reopen_backoff_ms(attempt: u32) -> u64 {
    let shift = if attempt >= 3 { 3 } else { attempt };
    let delay = LOOPBACK_REOPEN_MIN_BACKOFF_MS << shift;
    if delay > LOOPBACK_REOPEN_MAX_BACKOFF_MS {
        LOOPBACK_REOPEN_MAX_BACKOFF_MS
    } else {
        delay
    }
}

const WAVE_FORMAT_PCM: u16 = 1;
const WAVE_FORMAT_IEEE_FLOAT: u16 = 3;
const WAVE_FORMAT_EXTENSIBLE: u16 = 0xFFFE;
const WAVEFORMATEX_LEN: usize = 18;
const WAVEFORMATEXTENSIBLE_LEN: usize = 40;

/// KSDATAFORMAT_SUBTYPE_IEEE_FLOAT as it lies in memory.
const FLOAT_SUBFORMAT: [u8; 16] = [
    0x03, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71,
];
/// KSDATAFORMAT_SUBTYPE_PCM as it lies in memory.
const PCM_SUBFORMAT: [u8; 16] = [
    0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71,
];

/// Sample encoding reported by a WASAPI render endpoint's shared-mode mix format.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) enum LoopbackSampleFormat {
    F32,
    I16,
    I24In32,
    I32,
}

impl LoopbackSampleFormat {
    const fn bytes_per_sample(self) -> usize {
        match self {
            Self::F32 | Self::I24In32 | Self::I32 => 4,
            Self::I16 => 2,
        }
    }
}

/// Parsed subset of `WAVEFORMATEX` / `WAVEFORMATEXTENSIBLE`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) struct MixFormatInfo {
    pub(crate) sample_rate: u32,
    pub(crate) channels: u16,
    pub(crate) block_align: u16,
    pub(crate) format: LoopbackSampleFormat,
}

#[inline]
fn sanitize_sample(sample: f32) -> f32 {
    if sample.is_finite() {
        sample.clamp(-1.0, 1.0)
    } else {
        0.0
    }
}

/// Parse a `WAVEFORMATEX` or `WAVEFORMATEXTENSIBLE` byte slice returned by
/// `IAudioClient::GetMixFormat`.
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn parse_mix_format(bytes: &[u8]) -> Result<MixFormatInfo, String> {
    if bytes.len() < WAVEFORMATEX_LEN {
        return Err(format!(
            "WASAPI loopback mix format too short ({} bytes)",
            bytes.len()
        ));
    }
    let u16_at = |at: usize| u16::from_le_bytes([bytes[at], bytes[at + 1]]);
    let u32_at =
        |at: usize| u32::from_le_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]]);

    let tag = u16_at(0);
    let channels = u16_at(2);
    let sample_rate = u32_at(4);
    let block_align = u16_at(12);
    let bits_per_sample = u16_at(14);
    let cb_size = u16_at(16);

    if channels == 0 {
        return Err("WASAPI loopback mix format reports 0 channels".to_string());
    }
    if !(8_000..=384_000).contains(&sample_rate) {
        return Err(format!(
            "WASAPI loopback mix format sample rate {sample_rate} Hz is out of range"
        ));
    }

    let format = match tag {
        WAVE_FORMAT_IEEE_FLOAT if bits_per_sample == 32 => LoopbackSampleFormat::F32,
        WAVE_FORMAT_PCM if bits_per_sample == 16 => LoopbackSampleFormat::I16,
        WAVE_FORMAT_PCM if bits_per_sample == 32 => LoopbackSampleFormat::I32,
        WAVE_FORMAT_EXTENSIBLE => {
            if cb_size < 22 || bytes.len() < WAVEFORMATEXTENSIBLE_LEN {
                return Err("WASAPI loopback WAVEFORMATEXTENSIBLE payload truncated".to_string());
            }
            let valid_bits = u16_at(18);
            let subformat = &bytes[24..40];
            if subformat == FLOAT_SUBFORMAT && bits_per_sample == 32 {
                LoopbackSampleFormat::F32
            } else if subformat == PCM_SUBFORMAT && bits_per_sample == 16 {
                LoopbackSampleFormat::I16
            } else if subformat == PCM_SUBFORMAT && bits_per_sample == 32 && valid_bits <= 24 {
                LoopbackSampleFormat::I24In32
            } else if subformat == PCM_SUBFORMAT && bits_per_sample == 32 {
                LoopbackSampleFormat::I32
            } else {
                return Err(format!(
                    "unsupported WASAPI loopback extensible format ({bits_per_sample}-bit, valid={valid_bits})"
                ));
            }
        }
        other => {
            return Err(format!(
                "unsupported WASAPI loopback format tag {other:#x} ({bits_per_sample}-bit)"
            ));
        }
    };

    let expected_align = channels
        .checked_mul(format.bytes_per_sample() as u16)
        .ok_or_else(|| "WASAPI loopback block_align overflow".to_string())?;
    if block_align != expected_align {
        return Err(format!(
            "WASAPI loopback block_align mismatch: expected {expected_align}, got {block_align}"
        ));
    }

    Ok(MixFormatInfo {
        sample_rate,
        channels,
        block_align,
        format,
    })
}

/// Downmix interleaved `f32` frames to mono by averaging across channels,
/// replacing non-finite samples with `0.0`. Returns the number of frames written.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn downmix_interleaved_f32_to_mono(
    interleaved: &[f32],
    channels: usize,
    out: &mut [f32],
) -> usize {
    if channels == 0 || out.is_empty() {
        return 0;
    }
    let frames = (interleaved.len() / channels).min(out.len());
    let inv_channels = 1.0_f32 / channels as f32;
    for (frame_idx, dst) in out[..frames].iter_mut().enumerate() {
        let base = frame_idx * channels;
        let mut sum = 0.0_f32;
        for &s in &interleaved[base..base + channels] {
            if s.is_finite() {
                sum += s;
            }
        }
        *dst = sanitize_sample(sum * inv_channels);
    }
    frames
}

/// Convert raw interleaved loopback PCM/float bytes directly to mono `f32`.
/// Returns the number of mono frames written to `out`.
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn convert_and_downmix_to_mono(
    raw: &[u8],
    format: LoopbackSampleFormat,
    channels: usize,
    out: &mut [f32],
) -> usize {
    if channels == 0 || out.is_empty() {
        return 0;
    }
    let sample_bytes = format.bytes_per_sample();
    let Some(frame_bytes) = sample_bytes.checked_mul(channels) else {
        return 0;
    };
    let frames = (raw.len() / frame_bytes).min(out.len());
    let inv_channels = 1.0_f32 / channels as f32;

    for (frame_idx, dst) in out[..frames].iter_mut().enumerate() {
        let frame_start = frame_idx * frame_bytes;
        let mut sum = 0.0_f32;
        for ch in 0..channels {
            let offset = frame_start + ch * sample_bytes;
            let sample = match format {
                LoopbackSampleFormat::F32 => f32::from_le_bytes([
                    raw[offset],
                    raw[offset + 1],
                    raw[offset + 2],
                    raw[offset + 3],
                ]),
                LoopbackSampleFormat::I16 => {
                    let s = i16::from_le_bytes([raw[offset], raw[offset + 1]]);
                    f32::from(s) / 32_768.0
                }
                LoopbackSampleFormat::I24In32 => {
                    let s = i32::from_le_bytes([
                        raw[offset],
                        raw[offset + 1],
                        raw[offset + 2],
                        raw[offset + 3],
                    ]);
                    (s >> 8) as f32 / 8_388_608.0
                }
                LoopbackSampleFormat::I32 => {
                    let s = i32::from_le_bytes([
                        raw[offset],
                        raw[offset + 1],
                        raw[offset + 2],
                        raw[offset + 3],
                    ]);
                    s as f32 / 2_147_483_648.0
                }
            };
            if sample.is_finite() {
                sum += sample;
            }
        }
        *dst = sanitize_sample(sum * inv_channels);
    }
    frames
}

/// Push mono samples into the bounded ring buffer (overflow drops are tracked
/// automatically by [`AudioProducer::write`]).
#[cfg_attr(not(windows), allow(dead_code))]
#[inline]
fn push_mono_samples(producer: &mut AudioProducer, samples: &[f32]) -> usize {
    producer.write(samples)
}

/// Dedicated off-RT Windows WASAPI speaker loopback capture stream.
pub struct WasapiLoopbackCapture {
    stop_flag: Arc<AtomicBool>,
    running: Arc<AtomicBool>,
    dropped_samples: Arc<AtomicU64>,
    device_name: Option<String>,
    #[cfg(windows)]
    stop_event: Arc<win32_loopback::Event>,
    #[cfg(windows)]
    thread: Option<JoinHandle<()>>,
}

impl WasapiLoopbackCapture {
    /// Start capturing system speaker loopback audio (48 kHz mono) into a
    /// bounded lock-free ring buffer.
    ///
    /// When `device_name_hint` is `None` or empty, captures from the default
    /// `eRender` / `eConsole` endpoint.
    pub fn start(
        device_name_hint: Option<&str>,
        ring_capacity_samples: usize,
    ) -> Result<(Self, AudioConsumer), String> {
        if ring_capacity_samples == 0 {
            return Err("WASAPI loopback ring buffer capacity must be > 0".to_string());
        }

        #[cfg(windows)]
        {
            let hint = device_name_hint
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_owned);
            let ring = AudioRingBuffer::new(ring_capacity_samples);
            let (producer, consumer) = ring.split();
            let dropped_samples = producer.dropped_counter();
            let stop_flag = Arc::new(AtomicBool::new(false));
            let running = Arc::new(AtomicBool::new(false));
            let stop_event =
                Arc::new(win32_loopback::Event::new().map_err(|hr| {
                    format!("CreateEventW for WASAPI loopback failed: {hr:#010x}")
                })?);

            let (ready_tx, ready_rx) =
                std::sync::mpsc::sync_channel::<Result<Option<String>, String>>(1);

            let thread_stop_flag = Arc::clone(&stop_flag);
            let thread_stop_event = Arc::clone(&stop_event);
            let thread_running = Arc::clone(&running);

            let handle = std::thread::Builder::new()
                .name("audioforge-wasapi-loopback".to_string())
                .spawn(move || {
                    win32_loopback::run_loopback_thread(
                        hint.as_deref(),
                        producer,
                        thread_stop_flag,
                        thread_stop_event,
                        thread_running,
                        ready_tx,
                    );
                })
                .map_err(|e| format!("failed to spawn WASAPI loopback thread: {e}"))?;

            match ready_rx.recv() {
                Ok(Ok(resolved_name)) => Ok((
                    Self {
                        stop_flag,
                        running,
                        dropped_samples,
                        device_name: resolved_name,
                        stop_event,
                        thread: Some(handle),
                    },
                    consumer,
                )),
                Ok(Err(err)) => {
                    stop_flag.store(true, Ordering::Release);
                    stop_event.set();
                    let _ = handle.join();
                    Err(err)
                }
                Err(_) => {
                    stop_flag.store(true, Ordering::Release);
                    stop_event.set();
                    let _ = handle.join();
                    Err("WASAPI loopback thread exited before reporting readiness".to_string())
                }
            }
        }

        #[cfg(not(windows))]
        {
            let _ = device_name_hint;
            let _ = ring_capacity_samples;
            Err("WASAPI loopback is only available on Windows".to_string())
        }
    }

    /// Signal the capture thread to stop and wait for it to finish cleanly.
    pub fn stop(&mut self) {
        self.stop_flag.store(true, Ordering::Release);
        #[cfg(windows)]
        {
            self.stop_event.set();
            if let Some(handle) = self.thread.take() {
                let _ = handle.join();
            }
        }
        self.running.store(false, Ordering::Release);
    }

    /// Returns whether the loopback capture thread is currently running.
    pub fn is_running(&self) -> bool {
        self.running.load(Ordering::Acquire)
    }

    /// Total number of mono 48 kHz samples dropped due to ring buffer overflow.
    pub fn dropped_samples(&self) -> u64 {
        self.dropped_samples.load(Ordering::Relaxed)
    }

    /// Friendly name of the opened render endpoint, if available.
    pub fn device_name(&self) -> Option<&str> {
        self.device_name.as_deref()
    }
}

impl Drop for WasapiLoopbackCapture {
    fn drop(&mut self) {
        self.stop();
    }
}

#[cfg(windows)]
mod win32_loopback {
    use super::{
        convert_and_downmix_to_mono, is_device_invalidated, is_invalid_arg,
        loopback_reopen_backoff_ms, parse_mix_format, push_mono_samples, MixFormatInfo,
        LOOPBACK_INITIAL_OPEN_MAX_ATTEMPTS, LOOPBACK_POLLING_SLEEP_MS,
        LOOPBACK_REOPEN_POLL_SLICE_MS, SILENCE_BLOCK_SAMPLES, TARGET_SAMPLE_RATE,
    };
    use crate::audio::buffer::AudioProducer;
    use rubato::audioadapter_buffers::direct::SequentialSlice;
    use rubato::{
        calculate_cutoff, Async, FixedAsync, Resampler, SincInterpolationParameters,
        SincInterpolationType, WindowFunction,
    };
    use std::ffi::c_void;
    use std::marker::PhantomData;
    use std::os::windows::ffi::OsStringExt;
    use std::ptr::{null, null_mut, NonNull};
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::mpsc::SyncSender;
    use std::sync::Arc;
    use std::time::{Duration, Instant};

    type Hresult = i32;
    type Unused = usize;

    const MAX_WIDE_LEN: usize = 32_768;
    const MAX_MIX_FORMAT_EXTRA_BYTES: u16 = 64;
    const WAVEFORMATEX_LEN: usize = 18;

    const COINIT_MULTITHREADED: u32 = 0;
    const RPC_E_CHANGED_MODE: Hresult = 0x8001_0106_u32 as Hresult;
    const CLSCTX_ALL: u32 = 23;
    const STGM_READ: u32 = 0;
    const VT_LPWSTR: u16 = 31;

    const E_RENDER: i32 = 0;
    const E_CONSOLE: i32 = 0;
    const DEVICE_STATE_ACTIVE: u32 = 0x0000_0001;

    const AUDCLNT_SHAREMODE_SHARED: u32 = 0;
    const AUDCLNT_STREAMFLAGS_LOOPBACK: u32 = 0x0002_0000;
    const AUDCLNT_STREAMFLAGS_EVENTCALLBACK: u32 = 0x0004_0000;
    const AUDCLNT_BUFFERFLAGS_SILENT: u32 = 0x2;

    const E_FAIL: Hresult = 0x8000_4005_u32 as Hresult;
    const E_POINTER: Hresult = 0x8000_4003_u32 as Hresult;

    const WAIT_OBJECT_0: u32 = 0;
    const WAIT_OBJECT_1: u32 = 1;
    const WAIT_TIMEOUT: u32 = 258;
    const LOOPBACK_WAIT_TIMEOUT_MS: u32 = 10;
    /// 50 ms shared-mode buffer duration in 100 ns reference time units.
    const LOOPBACK_BUFFER_DURATION_HNS: i64 = 500_000;
    /// Emit a 10 ms silence block only after 20 ms without loopback packets so
    /// normal 10 ms engine jitter never injects spurious silence.
    const SILENCE_TIMEOUT_THRESHOLD: Duration = Duration::from_millis(20);
    const SILENCE_CADENCE: Duration = Duration::from_millis(10);

    const RESAMPLER_CHUNK_SIZE: usize = 256;
    const RESAMPLER_SINC_LEN: usize = 64;

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Guid(u32, u16, u16, [u8; 8]);

    #[repr(C)]
    struct PropertyKey {
        fmtid: Guid,
        pid: u32,
    }

    #[repr(C)]
    struct PropVariant {
        vt: u16,
        reserved1: u16,
        reserved2: u16,
        reserved3: u16,
        ptr_val: *mut u16,
        pad: usize,
    }

    impl PropVariant {
        fn zeroed() -> Self {
            Self {
                vt: 0,
                reserved1: 0,
                reserved2: 0,
                reserved3: 0,
                ptr_val: null_mut(),
                pad: 0,
            }
        }
    }

    struct OwnedPropVariant(PropVariant);

    impl Drop for OwnedPropVariant {
        fn drop(&mut self) {
            // SAFETY: Always initialized by `PropVariant::zeroed()` or a COM GetValue call.
            // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
            unsafe { PropVariantClear(&mut self.0) };
        }
    }

    // mmdeviceapi.h
    const CLSID_MM_DEVICE_ENUMERATOR: Guid = Guid(
        0xBCDE_0395,
        0xE52F,
        0x467C,
        [0x8E, 0x3D, 0xC4, 0x57, 0x92, 0x91, 0x69, 0x2E],
    );
    const IID_MM_DEVICE_ENUMERATOR: Guid = Guid(
        0xA956_64D2,
        0x9614,
        0x4F35,
        [0xA7, 0x46, 0xDE, 0x8D, 0xB6, 0x36, 0x17, 0xE6],
    );
    // audioclient.h
    const IID_AUDIO_CLIENT: Guid = Guid(
        0x1CB9_AD4C,
        0xDBFA,
        0x4C32,
        [0xB1, 0x78, 0xC2, 0xF5, 0x68, 0xA7, 0x03, 0xB2],
    );
    const IID_AUDIO_CAPTURE_CLIENT: Guid = Guid(
        0xC8AD_BD64,
        0xE71E,
        0x48A0,
        [0xA4, 0xDE, 0x18, 0x5C, 0x39, 0x5C, 0xD3, 0x17],
    );
    // functiondiscoverykeys_devpkey.h
    const PKEY_DEVICE_FRIENDLY_NAME: PropertyKey = PropertyKey {
        fmtid: Guid(
            0xA45C_254E,
            0xDF1C,
            0x4EFD,
            [0x80, 0x20, 0x67, 0xD1, 0x46, 0xA8, 0x50, 0xE0],
        ),
        pid: 14,
    };

    #[allow(clashing_extern_declarations)]
    #[link(name = "ole32")]
    unsafe extern "system" {
        fn CoInitializeEx(reserved: *const c_void, flags: u32) -> Hresult;
        fn CoUninitialize();
        fn CoCreateInstance(
            clsid: *const Guid,
            outer: *mut c_void,
            context: u32,
            iid: *const Guid,
            object: *mut *mut c_void,
        ) -> Hresult;
        fn CoTaskMemFree(memory: *mut c_void);
        fn PropVariantClear(pvar: *mut PropVariant) -> Hresult;
    }

    #[allow(clashing_extern_declarations)]
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn CreateEventW(
            attributes: *const c_void,
            manual_reset: i32,
            initial_state: i32,
            name: *const u16,
        ) -> *mut c_void;
        fn SetEvent(event: *mut c_void) -> i32;
        fn CloseHandle(handle: *mut c_void) -> i32;
        fn WaitForMultipleObjects(
            count: u32,
            handles: *const *mut c_void,
            wait_all: i32,
            milliseconds: u32,
        ) -> u32;
    }

    #[repr(C)]
    struct UnknownVtbl {
        _query_interface: Unused,
        _add_ref: Unused,
        release: unsafe extern "system" fn(*mut c_void) -> u32,
    }

    #[repr(C)]
    struct DeviceEnumeratorVtbl {
        unknown: UnknownVtbl,
        enum_audio_endpoints:
            unsafe extern "system" fn(*mut c_void, i32, u32, *mut *mut c_void) -> Hresult,
        get_default_audio_endpoint:
            unsafe extern "system" fn(*mut c_void, i32, i32, *mut *mut c_void) -> Hresult,
        _get_device: Unused,
    }

    #[repr(C)]
    struct DeviceCollectionVtbl {
        unknown: UnknownVtbl,
        get_count: unsafe extern "system" fn(*mut c_void, *mut u32) -> Hresult,
        item: unsafe extern "system" fn(*mut c_void, u32, *mut *mut c_void) -> Hresult,
    }

    #[repr(C)]
    struct DeviceVtbl {
        unknown: UnknownVtbl,
        activate: unsafe extern "system" fn(
            *mut c_void,
            *const Guid,
            u32,
            *const c_void,
            *mut *mut c_void,
        ) -> Hresult,
        open_property_store:
            unsafe extern "system" fn(*mut c_void, u32, *mut *mut c_void) -> Hresult,
        _get_id: Unused,
        _get_state: Unused,
    }

    #[repr(C)]
    struct PropertyStoreVtbl {
        unknown: UnknownVtbl,
        _get_count: Unused,
        _get_at: Unused,
        get_value:
            unsafe extern "system" fn(*mut c_void, *const PropertyKey, *mut PropVariant) -> Hresult,
        _set_value: Unused,
        _commit: Unused,
    }

    // Verified against Windows SDK 10.0.26100.0 audioclient.h IAudioClientVtbl.
    #[repr(C)]
    struct AudioClientVtbl {
        unknown: UnknownVtbl,
        initialize: unsafe extern "system" fn(
            *mut c_void,
            u32,
            u32,
            i64,
            i64,
            *const u8,
            *const Guid,
        ) -> Hresult,
        _get_buffer_size: Unused,
        _get_stream_latency: Unused,
        _get_current_padding: Unused,
        _is_format_supported: Unused,
        get_mix_format: unsafe extern "system" fn(*mut c_void, *mut *mut u8) -> Hresult,
        _get_device_period: Unused,
        start: unsafe extern "system" fn(*mut c_void) -> Hresult,
        stop: unsafe extern "system" fn(*mut c_void) -> Hresult,
        _reset: Unused,
        set_event_handle: unsafe extern "system" fn(*mut c_void, *mut c_void) -> Hresult,
        get_service:
            unsafe extern "system" fn(*mut c_void, *const Guid, *mut *mut c_void) -> Hresult,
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

    struct Com<V> {
        object: NonNull<c_void>,
        _vtable: PhantomData<*const V>,
    }

    impl<V> Com<V> {
        unsafe fn own(hresult: Hresult, object: *mut c_void) -> Result<Self, Hresult> {
            check(hresult)?;
            let object = NonNull::new(object).ok_or(E_POINTER)?;
            Ok(Self {
                object,
                _vtable: PhantomData,
            })
        }

        fn raw(&self) -> *mut c_void {
            self.object.as_ptr()
        }

        fn vtbl(&self) -> &V {
            // SAFETY: COM interface objects start with a vtable pointer matching `V`.
            // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
            unsafe { &**self.object.as_ptr().cast::<*const V>() }
        }
    }

    impl<V> Drop for Com<V> {
        fn drop(&mut self) {
            // SAFETY: Every COM vtable begins with IUnknown and `self` owns one ref.
            // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
            unsafe {
                let vtable = *self.object.as_ptr().cast::<*const UnknownVtbl>();
                ((*vtable).release)(self.object.as_ptr());
            }
        }
    }

    pub(super) struct Event(NonNull<c_void>);

    // SAFETY: Win32 event handles can be waited on and signaled across threads.
    // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
    unsafe impl Send for Event {}
    // SAFETY: As above; SetEvent and WaitForMultipleObjects are thread-safe.
    // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
    unsafe impl Sync for Event {}

    impl Event {
        pub(super) fn new() -> Result<Self, Hresult> {
            // SAFETY: Default security, unnamed, auto-reset, initially non-signaled.
            // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
            let handle = unsafe { CreateEventW(null(), 0, 0, null()) };
            NonNull::new(handle).map(Self).ok_or_else(|| {
                std::io::Error::last_os_error()
                    .raw_os_error()
                    .map_or(E_FAIL, |code| {
                        (0x8007_0000_u32 | (code as u32 & 0xFFFF)) as Hresult
                    })
            })
        }

        fn raw(&self) -> *mut c_void {
            self.0.as_ptr()
        }

        pub(super) fn set(&self) {
            // SAFETY: Handle remains open for the lifetime of `self`.
            // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
            unsafe { SetEvent(self.raw()) };
        }
    }

    impl Drop for Event {
        fn drop(&mut self) {
            // SAFETY: `self` uniquely owns the event handle.
            // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
            unsafe { CloseHandle(self.raw()) };
        }
    }

    struct ComApartment {
        should_uninitialize: bool,
    }

    impl ComApartment {
        fn enter() -> Result<Self, Hresult> {
            // SAFETY: Initializes COM MTA for this dedicated loopback capture thread.
            // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
            let hr = unsafe { CoInitializeEx(null(), COINIT_MULTITHREADED) };
            if hr >= 0 {
                Ok(Self {
                    should_uninitialize: true,
                })
            } else if hr == RPC_E_CHANGED_MODE {
                Ok(Self {
                    should_uninitialize: false,
                })
            } else {
                Err(hr)
            }
        }
    }

    impl Drop for ComApartment {
        fn drop(&mut self) {
            if self.should_uninitialize {
                // SAFETY: Paired with successful `CoInitializeEx` in `enter`.
                // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
                unsafe { CoUninitialize() };
            }
        }
    }

    struct MixFormat(NonNull<u8>);

    impl MixFormat {
        fn of(client: &Com<AudioClientVtbl>) -> Result<Self, Hresult> {
            let mut format = null_mut();
            // SAFETY: Valid IAudioClient pointer; receives a CoTaskMem allocation.
            // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
            check(unsafe { (client.vtbl().get_mix_format)(client.raw(), &mut format) })?;
            NonNull::new(format).map(Self).ok_or(E_POINTER)
        }

        fn as_ptr(&self) -> *const u8 {
            self.0.as_ptr()
        }

        fn bytes(&self) -> &[u8] {
            // SAFETY: Valid WAVEFORMATEX buffer allocated by GetMixFormat; bound cbSize.
            // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
            unsafe {
                let extra = u16::from_le_bytes([*self.as_ptr().add(16), *self.as_ptr().add(17)]);
                let safe_extra = if extra > MAX_MIX_FORMAT_EXTRA_BYTES {
                    0
                } else {
                    usize::from(extra)
                };
                std::slice::from_raw_parts(self.as_ptr(), WAVEFORMATEX_LEN + safe_extra)
            }
        }
    }

    impl Drop for MixFormat {
        fn drop(&mut self) {
            // SAFETY: Allocated by `GetMixFormat` with `CoTaskMemAlloc`.
            // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
            unsafe { CoTaskMemFree(self.0.as_ptr().cast()) };
        }
    }

    struct RunningGuard(Arc<AtomicBool>);

    impl Drop for RunningGuard {
        fn drop(&mut self) {
            self.0.store(false, Ordering::Release);
        }
    }

    fn check(hresult: Hresult) -> Result<(), Hresult> {
        if hresult >= 0 {
            Ok(())
        } else {
            Err(hresult)
        }
    }

    fn from_wide_ptr(ptr: *const u16) -> String {
        if ptr.is_null() {
            return String::new();
        }
        let mut len = 0_usize;
        while len < MAX_WIDE_LEN {
            // SAFETY: `ptr` points to a NUL-terminated UTF-16 string from COM.
            // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
            let code_unit = unsafe { *ptr.add(len) };
            if code_unit == 0 {
                break;
            }
            len += 1;
        }
        // SAFETY: `len` stops at or before the NUL terminator within MAX_WIDE_LEN.
        // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
        let slice = unsafe { std::slice::from_raw_parts(ptr, len) };
        std::ffi::OsString::from_wide(slice)
            .to_string_lossy()
            .into_owned()
    }

    fn device_friendly_name(device: &Com<DeviceVtbl>) -> Option<String> {
        let mut raw_store: *mut c_void = null_mut();
        // SAFETY: Read-only property store query on a valid IMMDevice.
        // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
        let hr =
            unsafe { (device.vtbl().open_property_store)(device.raw(), STGM_READ, &mut raw_store) };
        // SAFETY: `OpenPropertyStore` returns a valid `IPropertyStore` on success.
        // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
        let store = unsafe { Com::<PropertyStoreVtbl>::own(hr, raw_store) }.ok()?;
        let mut prop = OwnedPropVariant(PropVariant::zeroed());
        // SAFETY: Valid IPropertyStore pointer, static key, and writable PROPVARIANT.
        // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
        let hr = unsafe {
            (store.vtbl().get_value)(store.raw(), &PKEY_DEVICE_FRIENDLY_NAME, &mut prop.0)
        };
        if hr < 0 || prop.0.vt != VT_LPWSTR || prop.0.ptr_val.is_null() {
            return None;
        }
        Some(from_wide_ptr(prop.0.ptr_val))
    }

    fn open_render_device(hint: Option<&str>) -> Result<(Com<DeviceVtbl>, Option<String>), String> {
        let mut raw_enum = null_mut();
        // SAFETY: Instantiates MMDeviceEnumerator with valid GUIDs.
        // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
        let enumerator = unsafe {
            let hr = CoCreateInstance(
                &CLSID_MM_DEVICE_ENUMERATOR,
                null_mut(),
                CLSCTX_ALL,
                &IID_MM_DEVICE_ENUMERATOR,
                &mut raw_enum,
            );
            Com::<DeviceEnumeratorVtbl>::own(hr, raw_enum)
        }
        .map_err(|hr| format!("CoCreateInstance(MMDeviceEnumerator) failed: {hr:#010x}"))?;

        if let Some(needle) = hint {
            let needle_lower = needle.to_ascii_lowercase();
            let mut raw_col = null_mut();
            // SAFETY: Enumerates active render endpoints on a valid enumerator.
            // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
            let collection = unsafe {
                let hr = (enumerator.vtbl().enum_audio_endpoints)(
                    enumerator.raw(),
                    E_RENDER,
                    DEVICE_STATE_ACTIVE,
                    &mut raw_col,
                );
                Com::<DeviceCollectionVtbl>::own(hr, raw_col)
            }
            .map_err(|hr| format!("EnumAudioEndpoints(eRender) failed: {hr:#010x}"))?;

            let mut count = 0_u32;
            // SAFETY: Valid IMMDeviceCollection and writable count slot.
            // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
            check(unsafe { (collection.vtbl().get_count)(collection.raw(), &mut count) })
                .map_err(|hr| format!("IMMDeviceCollection::GetCount failed: {hr:#010x}"))?;

            for index in 0..count {
                let mut raw_dev = null_mut();
                // SAFETY: Valid collection and index within `0..count`.
                // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
                let dev = unsafe {
                    let hr = (collection.vtbl().item)(collection.raw(), index, &mut raw_dev);
                    Com::<DeviceVtbl>::own(hr, raw_dev)
                };
                let Ok(dev) = dev else {
                    continue;
                };
                let Some(friendly) = device_friendly_name(&dev) else {
                    continue;
                };
                if friendly.to_ascii_lowercase().contains(&needle_lower) {
                    return Ok((dev, Some(friendly)));
                }
            }
            return Err(format!(
                "no active WASAPI render endpoint matched '{needle}'"
            ));
        }

        let mut raw_dev = null_mut();
        // SAFETY: Valid enumerator requesting the default eRender/eConsole endpoint.
        // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
        let dev = unsafe {
            let hr = (enumerator.vtbl().get_default_audio_endpoint)(
                enumerator.raw(),
                E_RENDER,
                E_CONSOLE,
                &mut raw_dev,
            );
            Com::<DeviceVtbl>::own(hr, raw_dev)
        }
        .map_err(|hr| format!("GetDefaultAudioEndpoint(eRender, eConsole) failed: {hr:#010x}"))?;
        let name = device_friendly_name(&dev);
        Ok((dev, name))
    }

    struct LoopbackResampler {
        resampler: Async<f64>,
        input_buf: Vec<f64>,
        output_buf: Vec<f64>,
        staged: usize,
        out_f32: Vec<f32>,
    }

    impl LoopbackResampler {
        fn new(source_rate: u32) -> Result<Self, String> {
            let ratio = f64::from(TARGET_SAMPLE_RATE) / f64::from(source_rate);
            let window = WindowFunction::Blackman;
            let params = SincInterpolationParameters {
                sinc_len: RESAMPLER_SINC_LEN,
                f_cutoff: Some(calculate_cutoff(RESAMPLER_SINC_LEN, window)),
                interpolation: SincInterpolationType::Cubic,
                oversampling_factor: 128,
                window,
            };
            let resampler = Async::<f64>::new_sinc(
                ratio,
                1.1,
                &params,
                RESAMPLER_CHUNK_SIZE,
                1,
                FixedAsync::Input,
            )
            .map_err(|e| format!("failed to build WASAPI loopback resampler: {e}"))?;
            let input_buf = vec![0.0_f64; RESAMPLER_CHUNK_SIZE];
            let out_cap = resampler.output_frames_max().max(1);
            let output_buf = vec![0.0_f64; out_cap];
            Ok(Self {
                resampler,
                input_buf,
                output_buf,
                staged: 0,
                out_f32: Vec::with_capacity(out_cap),
            })
        }

        fn process_and_push(&mut self, mono: &[f32], producer: &mut AudioProducer) {
            let mut offset = 0_usize;
            while offset < mono.len() {
                let space = RESAMPLER_CHUNK_SIZE - self.staged;
                let take = (mono.len() - offset).min(space);
                for (dst, &src) in self.input_buf[self.staged..self.staged + take]
                    .iter_mut()
                    .zip(&mono[offset..offset + take])
                {
                    *dst = if src.is_finite() { f64::from(src) } else { 0.0 };
                }
                self.staged += take;
                offset += take;

                if self.staged == RESAMPLER_CHUNK_SIZE {
                    self.staged = 0;
                    let out_cap = self.output_buf.len();
                    if let (Ok(in_adapter), Ok(mut out_adapter)) = (
                        SequentialSlice::new(&self.input_buf[..], 1, RESAMPLER_CHUNK_SIZE),
                        SequentialSlice::new_mut(&mut self.output_buf[..], 1, out_cap),
                    ) {
                        if let Ok((_, out_frames)) =
                            self.resampler
                                .process_into_buffer(&in_adapter, &mut out_adapter, None)
                        {
                            self.out_f32.clear();
                            for &sample in &self.output_buf[..out_frames] {
                                let s = if sample.is_finite() {
                                    (sample as f32).clamp(-1.0, 1.0)
                                } else {
                                    0.0
                                };
                                self.out_f32.push(s);
                            }
                            if !self.out_f32.is_empty() {
                                push_mono_samples(producer, &self.out_f32);
                            }
                        }
                    }
                }
            }
        }
    }

    struct LoopbackPipeline {
        format: MixFormatInfo,
        mono_scratch: Vec<f32>,
        resampler: Option<LoopbackResampler>,
        silence_block: [f32; SILENCE_BLOCK_SAMPLES],
    }

    impl LoopbackPipeline {
        fn new(format: MixFormatInfo) -> Result<Self, String> {
            let resampler = if format.sample_rate != TARGET_SAMPLE_RATE {
                Some(LoopbackResampler::new(format.sample_rate)?)
            } else {
                None
            };
            Ok(Self {
                format,
                mono_scratch: vec![0.0_f32; 4096],
                resampler,
                silence_block: [0.0_f32; SILENCE_BLOCK_SAMPLES],
            })
        }

        fn emit_mono(&mut self, mono: &[f32], producer: &mut AudioProducer) {
            if let Some(resampler) = &mut self.resampler {
                resampler.process_and_push(mono, producer);
            } else {
                push_mono_samples(producer, mono);
            }
        }

        fn emit_raw_packet(&mut self, raw: &[u8], frames: usize, producer: &mut AudioProducer) {
            let channels = usize::from(self.format.channels);
            let frame_bytes = usize::from(self.format.block_align);
            let mut offset_frames = 0_usize;
            while offset_frames < frames {
                let batch = (frames - offset_frames).min(self.mono_scratch.len());
                let byte_start = offset_frames * frame_bytes;
                let byte_end = byte_start + batch * frame_bytes;
                if byte_end > raw.len() {
                    break;
                }
                let converted = convert_and_downmix_to_mono(
                    &raw[byte_start..byte_end],
                    self.format.format,
                    channels,
                    &mut self.mono_scratch[..batch],
                );
                if converted > 0 {
                    let scratch = std::mem::take(&mut self.mono_scratch);
                    self.emit_mono(&scratch[..converted], producer);
                    self.mono_scratch = scratch;
                }
                offset_frames += batch;
            }
        }

        fn emit_device_silence(&mut self, frames: usize, producer: &mut AudioProducer) {
            let mut remaining = frames;
            while remaining > 0 {
                let batch = remaining.min(self.mono_scratch.len());
                self.mono_scratch[..batch].fill(0.0);
                let scratch = std::mem::take(&mut self.mono_scratch);
                self.emit_mono(&scratch[..batch], producer);
                self.mono_scratch = scratch;
                remaining -= batch;
            }
        }

        fn emit_timeout_silence(&mut self, producer: &mut AudioProducer) {
            push_mono_samples(producer, &self.silence_block);
        }
    }

    fn drain_packets(
        capture: &Com<CaptureClientVtbl>,
        pipeline: &mut LoopbackPipeline,
        producer: &mut AudioProducer,
    ) -> Result<u32, Hresult> {
        let mut total_frames = 0_u32;
        loop {
            let mut packet_frames = 0_u32;
            // SAFETY: Valid IAudioCaptureClient and writable packet size slot.
            // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
            check(unsafe {
                (capture.vtbl().get_next_packet_size)(capture.raw(), &mut packet_frames)
            })?;
            if packet_frames == 0 {
                return Ok(total_frames);
            }

            let mut data = null_mut();
            let mut frames = 0_u32;
            let mut flags = 0_u32;
            let mut dev_pos = 0_u64;
            let mut qpc_pos = 0_u64;
            // SAFETY: GetBuffer grants access to `frames` frames until ReleaseBuffer.
            // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
            unsafe {
                check((capture.vtbl().get_buffer)(
                    capture.raw(),
                    &mut data,
                    &mut frames,
                    &mut flags,
                    &mut dev_pos,
                    &mut qpc_pos,
                ))?;

                if frames > 0 {
                    if (flags & AUDCLNT_BUFFERFLAGS_SILENT) != 0 || data.is_null() {
                        pipeline.emit_device_silence(frames as usize, producer);
                        total_frames = total_frames.saturating_add(frames);
                    } else if let Some(total_bytes) =
                        (frames as usize).checked_mul(usize::from(pipeline.format.block_align))
                    {
                        let raw = std::slice::from_raw_parts(data.cast::<u8>(), total_bytes);
                        pipeline.emit_raw_packet(raw, frames as usize, producer);
                        total_frames = total_frames.saturating_add(frames);
                    }
                }

                check((capture.vtbl().release_buffer)(capture.raw(), frames))?;
            }
        }
    }

    /// Owns an active WASAPI loopback stream. Field declaration order guarantees
    /// `capture` is released before `client`, and `client` before `audio_event`.
    struct LoopbackSession {
        capture: Com<CaptureClientVtbl>,
        client: Com<AudioClientVtbl>,
        audio_event: Option<Event>,
        pipeline: LoopbackPipeline,
        friendly_name: Option<String>,
    }

    impl Drop for LoopbackSession {
        fn drop(&mut self) {
            // SAFETY: Client was started successfully before constructing `LoopbackSession`.
            // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
            unsafe { (self.client.vtbl().stop)(self.client.raw()) };
        }
    }

    fn activate_audio_client(device: &Com<DeviceVtbl>) -> Result<Com<AudioClientVtbl>, String> {
        let mut raw_client = null_mut();
        // SAFETY: Activates IAudioClient on a valid IMMDevice.
        // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
        unsafe {
            let hr = (device.vtbl().activate)(
                device.raw(),
                &IID_AUDIO_CLIENT,
                CLSCTX_ALL,
                null(),
                &mut raw_client,
            );
            Com::<AudioClientVtbl>::own(hr, raw_client)
        }
        .map_err(|hr| format!("IMMDevice::Activate(IAudioClient) failed: {hr:#010x}"))
    }

    fn open_loopback_session(hint: Option<&str>) -> Result<LoopbackSession, String> {
        let (device, friendly_name) = open_render_device(hint)?;
        let mut client = activate_audio_client(&device)?;
        let mut mix_format = MixFormat::of(&client)
            .map_err(|hr| format!("IAudioClient::GetMixFormat failed: {hr:#010x}"))?;
        let mut format_info = parse_mix_format(mix_format.bytes())?;

        // SAFETY: Client is live, mix format outlives Initialize, flags request
        // shared-mode event-driven loopback capture.
        // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
        let init_hr = unsafe {
            (client.vtbl().initialize)(
                client.raw(),
                AUDCLNT_SHAREMODE_SHARED,
                AUDCLNT_STREAMFLAGS_LOOPBACK | AUDCLNT_STREAMFLAGS_EVENTCALLBACK,
                LOOPBACK_BUFFER_DURATION_HNS,
                0,
                mix_format.as_ptr(),
                null(),
            )
        };

        let audio_event = if init_hr >= 0 {
            let event = Event::new()
                .map_err(|hr| format!("CreateEventW for WASAPI loopback failed: {hr:#010x}"))?;
            // SAFETY: Client is initialized and `event` outlives `client` via `LoopbackSession`.
            // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
            check(unsafe { (client.vtbl().set_event_handle)(client.raw(), event.raw()) })
                .map_err(|hr| format!("IAudioClient::SetEventHandle failed: {hr:#010x}"))?;
            Some(event)
        } else if is_invalid_arg(init_hr) {
            // Older drivers reject EVENTCALLBACK with LOOPBACK (E_INVALIDARG);
            // re-activate a clean IAudioClient and fall back to polling mode.
            client = activate_audio_client(&device)?;
            mix_format = MixFormat::of(&client)
                .map_err(|hr| format!("IAudioClient::GetMixFormat failed: {hr:#010x}"))?;
            format_info = parse_mix_format(mix_format.bytes())?;
            // SAFETY: Fresh client, valid mix format, shared-mode polling loopback.
            // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
            check(unsafe {
                (client.vtbl().initialize)(
                    client.raw(),
                    AUDCLNT_SHAREMODE_SHARED,
                    AUDCLNT_STREAMFLAGS_LOOPBACK,
                    LOOPBACK_BUFFER_DURATION_HNS,
                    0,
                    mix_format.as_ptr(),
                    null(),
                )
            })
            .map_err(|hr| {
                format!("IAudioClient::Initialize(LOOPBACK polling fallback) failed: {hr:#010x}")
            })?;
            None
        } else {
            return Err(format!(
                "IAudioClient::Initialize(LOOPBACK) failed: {init_hr:#010x}"
            ));
        };

        let pipeline = LoopbackPipeline::new(format_info)?;

        let mut raw_capture = null_mut();
        // SAFETY: Valid initialized client requesting IAudioCaptureClient.
        // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
        let capture = unsafe {
            let hr = (client.vtbl().get_service)(
                client.raw(),
                &IID_AUDIO_CAPTURE_CLIENT,
                &mut raw_capture,
            );
            Com::<CaptureClientVtbl>::own(hr, raw_capture)
        }
        .map_err(|hr| {
            format!("IAudioClient::GetService(IAudioCaptureClient) failed: {hr:#010x}")
        })?;

        // SAFETY: Client is initialized and ready to start.
        // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
        check(unsafe { (client.vtbl().start)(client.raw()) })
            .map_err(|hr| format!("IAudioClient::Start(LOOPBACK) failed: {hr:#010x}"))?;

        Ok(LoopbackSession {
            capture,
            client,
            audio_event,
            pipeline,
            friendly_name,
        })
    }

    fn sleep_for_reopen(delay_ms: u64, stop_flag: &AtomicBool, stop_event: &Event) -> bool {
        let mut remaining_ms = delay_ms;
        while remaining_ms > 0 {
            if stop_flag.load(Ordering::Acquire) {
                return true;
            }
            let slice_ms = remaining_ms.min(LOOPBACK_REOPEN_POLL_SLICE_MS) as u32;
            let stop_handle = stop_event.raw();
            // SAFETY: `stop_event` stays open for the lifetime of the loopback thread.
            // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
            let wait_res = unsafe { WaitForMultipleObjects(1, &stop_handle, 0, slice_ms) };
            if wait_res == WAIT_OBJECT_0 || stop_flag.load(Ordering::Acquire) {
                return true;
            }
            remaining_ms = remaining_ms.saturating_sub(u64::from(slice_ms));
        }
        stop_flag.load(Ordering::Acquire)
    }

    pub(super) fn run_loopback_thread(
        hint: Option<&str>,
        mut producer: AudioProducer,
        stop_flag: Arc<AtomicBool>,
        stop_event: Arc<Event>,
        running: Arc<AtomicBool>,
        ready_tx: SyncSender<Result<Option<String>, String>>,
    ) {
        let _running_guard = RunningGuard(Arc::clone(&running));

        let _apartment = match ComApartment::enter() {
            Ok(apt) => apt,
            Err(hr) => {
                let _ = ready_tx.send(Err(format!(
                    "CoInitializeEx for WASAPI loopback failed: {hr:#010x}"
                )));
                return;
            }
        };

        let mut ready_tx = Some(ready_tx);
        let mut reopen_attempt = 0_u32;
        let mut initial_failures = 0_u32;

        while !stop_flag.load(Ordering::Acquire) {
            let mut session = match open_loopback_session(hint) {
                Ok(session) => session,
                Err(err) => {
                    if ready_tx.is_some() {
                        initial_failures = initial_failures.saturating_add(1);
                        if initial_failures >= LOOPBACK_INITIAL_OPEN_MAX_ATTEMPTS {
                            if let Some(tx) = ready_tx.take() {
                                let _ = tx.send(Err(err));
                            }
                            return;
                        }
                    }
                    let delay_ms = loopback_reopen_backoff_ms(reopen_attempt);
                    reopen_attempt = reopen_attempt.saturating_add(1);
                    if sleep_for_reopen(delay_ms, &stop_flag, &stop_event) {
                        break;
                    }
                    continue;
                }
            };

            if let Some(tx) = ready_tx.take() {
                running.store(true, Ordering::Release);
                let _ = tx.send(Ok(session.friendly_name.clone()));
            }

            let mut delivered_packets = false;
            let mut last_audio_or_silence = Instant::now();
            let mut reopen_needed = false;

            loop {
                if stop_flag.load(Ordering::Acquire) {
                    break;
                }

                if let Some(audio_event) = session.audio_event.as_ref() {
                    let waits = [stop_event.raw(), audio_event.raw()];
                    // SAFETY: Both event handles remain open for the duration of the wait.
                    // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
                    let wait_result = unsafe {
                        WaitForMultipleObjects(2, waits.as_ptr(), 0, LOOPBACK_WAIT_TIMEOUT_MS)
                    };
                    match wait_result {
                        WAIT_OBJECT_0 => break,
                        WAIT_OBJECT_1 => {
                            match drain_packets(
                                &session.capture,
                                &mut session.pipeline,
                                &mut producer,
                            ) {
                                Ok(frames) => {
                                    if frames > 0 {
                                        last_audio_or_silence = Instant::now();
                                        if !delivered_packets {
                                            delivered_packets = true;
                                            reopen_attempt = 0;
                                        }
                                    }
                                }
                                Err(hr) => {
                                    reopen_needed = is_device_invalidated(hr);
                                    break;
                                }
                            }
                        }
                        WAIT_TIMEOUT => {
                            if stop_flag.load(Ordering::Acquire) {
                                break;
                            }
                            // Drain any packets queued without firing an event, otherwise emit
                            // bounded 10 ms silence blocks so silent endpoints do not stall AEC3.
                            match drain_packets(
                                &session.capture,
                                &mut session.pipeline,
                                &mut producer,
                            ) {
                                Ok(frames) if frames > 0 => {
                                    last_audio_or_silence = Instant::now();
                                    if !delivered_packets {
                                        delivered_packets = true;
                                        reopen_attempt = 0;
                                    }
                                }
                                Ok(_) => {
                                    if last_audio_or_silence.elapsed() >= SILENCE_TIMEOUT_THRESHOLD
                                    {
                                        session.pipeline.emit_timeout_silence(&mut producer);
                                        last_audio_or_silence += SILENCE_CADENCE;
                                        if last_audio_or_silence.elapsed()
                                            >= SILENCE_TIMEOUT_THRESHOLD
                                        {
                                            last_audio_or_silence = Instant::now();
                                        }
                                    }
                                }
                                Err(hr) => {
                                    reopen_needed = is_device_invalidated(hr);
                                    break;
                                }
                            }
                        }
                        _ => break,
                    }
                } else {
                    match drain_packets(&session.capture, &mut session.pipeline, &mut producer) {
                        Ok(frames) if frames > 0 => {
                            last_audio_or_silence = Instant::now();
                            if !delivered_packets {
                                delivered_packets = true;
                                reopen_attempt = 0;
                            }
                        }
                        Ok(_) => {
                            if last_audio_or_silence.elapsed() >= SILENCE_TIMEOUT_THRESHOLD {
                                session.pipeline.emit_timeout_silence(&mut producer);
                                last_audio_or_silence += SILENCE_CADENCE;
                                if last_audio_or_silence.elapsed() >= SILENCE_TIMEOUT_THRESHOLD {
                                    last_audio_or_silence = Instant::now();
                                }
                            }
                        }
                        Err(hr) => {
                            reopen_needed = is_device_invalidated(hr);
                            break;
                        }
                    }
                    if sleep_for_reopen(LOOPBACK_POLLING_SLEEP_MS, &stop_flag, &stop_event) {
                        break;
                    }
                }
            }

            // Explicitly stop and release the capture client, audio client, and
            // event handle before backing off and re-opening the render endpoint.
            drop(session);

            if !reopen_needed || stop_flag.load(Ordering::Acquire) {
                break;
            }
            let delay_ms = loopback_reopen_backoff_ms(reopen_attempt);
            reopen_attempt = reopen_attempt.saturating_add(1);
            if sleep_for_reopen(delay_ms, &stop_flag, &stop_event) {
                break;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_wave_format_extensible(
        channels: u16,
        sample_rate: u32,
        container_bits: u16,
        valid_bits: u16,
        subformat: [u8; 16],
    ) -> [u8; WAVEFORMATEXTENSIBLE_LEN] {
        let block_align = channels * (container_bits / 8);
        let mut buf = [0_u8; WAVEFORMATEXTENSIBLE_LEN];
        buf[0..2].copy_from_slice(&WAVE_FORMAT_EXTENSIBLE.to_le_bytes());
        buf[2..4].copy_from_slice(&channels.to_le_bytes());
        buf[4..8].copy_from_slice(&sample_rate.to_le_bytes());
        buf[8..12].copy_from_slice(&(sample_rate * u32::from(block_align)).to_le_bytes());
        buf[12..14].copy_from_slice(&block_align.to_le_bytes());
        buf[14..16].copy_from_slice(&container_bits.to_le_bytes());
        buf[16..18].copy_from_slice(&22_u16.to_le_bytes());
        buf[18..20].copy_from_slice(&valid_bits.to_le_bytes());
        buf[24..40].copy_from_slice(&subformat);
        buf
    }

    #[test]
    fn downmix_stereo_and_surround_with_non_finite_sanitization() {
        let stereo = [0.5_f32, -0.5, f32::NAN, 0.8, f32::INFINITY, 0.4, 2.0, 2.0];
        let mut out = [0.0_f32; 4];
        let written = downmix_interleaved_f32_to_mono(&stereo, 2, &mut out);
        assert_eq!(written, 4);
        assert!((out[0] - 0.0).abs() < 1e-6);
        assert!((out[1] - 0.4).abs() < 1e-6); // (0.0 + 0.8) / 2
        assert!((out[2] - 0.2).abs() < 1e-6); // (0.0 + 0.4) / 2
        assert!((out[3] - 1.0).abs() < 1e-6); // clamped to 1.0

        // 5.1 surround (6 channels)
        let surround = [0.6_f32, 0.6, 0.0, 0.0, 0.6, 0.6];
        let mut mono_51 = [0.0_f32; 1];
        assert_eq!(
            downmix_interleaved_f32_to_mono(&surround, 6, &mut mono_51),
            1
        );
        assert!((mono_51[0] - 0.4).abs() < 1e-6);
    }

    #[test]
    fn pcm16_and_extensible_conversion_to_mono() {
        let samples_i16: [i16; 4] = [16_384, -16_384, 32_767, 32_767];
        let mut raw = Vec::with_capacity(8);
        for s in samples_i16 {
            raw.extend_from_slice(&s.to_le_bytes());
        }
        let mut out = [0.0_f32; 2];
        let frames = convert_and_downmix_to_mono(&raw, LoopbackSampleFormat::I16, 2, &mut out);
        assert_eq!(frames, 2);
        assert!(out[0].abs() < 1e-4);
        assert!((out[1] - (32_767.0 / 32_768.0)).abs() < 1e-4);

        let f32_fmt = make_wave_format_extensible(2, 48_000, 32, 32, FLOAT_SUBFORMAT);
        let parsed = parse_mix_format(&f32_fmt).expect("valid float extensible format");
        assert_eq!(parsed.sample_rate, 48_000);
        assert_eq!(parsed.channels, 2);
        assert_eq!(parsed.block_align, 8);
        assert_eq!(parsed.format, LoopbackSampleFormat::F32);

        let pcm16_fmt = make_wave_format_extensible(6, 44_100, 16, 16, PCM_SUBFORMAT);
        let parsed16 = parse_mix_format(&pcm16_fmt).expect("valid PCM16 extensible format");
        assert_eq!(parsed16.sample_rate, 44_100);
        assert_eq!(parsed16.channels, 6);
        assert_eq!(parsed16.format, LoopbackSampleFormat::I16);
    }

    #[test]
    fn ring_buffer_overflow_accounting() {
        let rb = AudioRingBuffer::new(8);
        let (mut producer, mut consumer) = rb.split();
        let dropped = producer.dropped_counter();

        let input = [0.25_f32; 14];
        let written = push_mono_samples(&mut producer, &input);
        assert!(written <= 8);
        assert_eq!(dropped.load(Ordering::Relaxed), (14 - written) as u64);

        let mut drained = [0.0_f32; 14];
        let read = consumer.read(&mut drained);
        assert_eq!(read, written);
    }

    #[test]
    fn reject_zero_capacity_ring_buffer() {
        assert!(WasapiLoopbackCapture::start(None, 0).is_err());
    }

    #[test]
    fn stop_is_idempotent_and_non_blocking_when_idle() {
        let stop_flag = Arc::new(AtomicBool::new(false));
        let running = Arc::new(AtomicBool::new(false));
        let dropped_samples = Arc::new(AtomicU64::new(0));
        #[cfg(windows)]
        let stop_event = Arc::new(win32_loopback::Event::new().expect("CreateEventW"));

        let mut capture = WasapiLoopbackCapture {
            stop_flag,
            running,
            dropped_samples,
            device_name: None,
            #[cfg(windows)]
            stop_event,
            #[cfg(windows)]
            thread: None,
        };
        assert!(!capture.is_running());
        assert_eq!(capture.dropped_samples(), 0);
        assert_eq!(capture.device_name(), None);
        capture.stop();
        capture.stop();
        assert!(!capture.is_running());
    }

    #[test]
    fn reopen_backoff_and_hresult_classification() {
        assert_eq!(loopback_reopen_backoff_ms(0), 250);
        assert_eq!(loopback_reopen_backoff_ms(1), 500);
        assert_eq!(loopback_reopen_backoff_ms(2), 1_000);
        assert_eq!(loopback_reopen_backoff_ms(3), 2_000);
        assert_eq!(loopback_reopen_backoff_ms(10), 2_000);
        assert_eq!(loopback_reopen_backoff_ms(u32::MAX), 2_000);

        assert!(is_device_invalidated(AUDCLNT_E_DEVICE_INVALIDATED));
        assert!(is_device_invalidated(AUDCLNT_E_RESOURCES_INVALIDATED));
        assert!(is_device_invalidated(AUDCLNT_E_SERVICE_NOT_RUNNING));
        assert!(!is_device_invalidated(E_INVALIDARG));
        assert!(!is_device_invalidated(0));

        assert!(is_invalid_arg(E_INVALIDARG));
        assert!(!is_invalid_arg(AUDCLNT_E_DEVICE_INVALIDATED));
        assert!(!is_invalid_arg(0));
    }

    #[cfg(not(windows))]
    #[test]
    fn non_windows_stub_returns_err() {
        assert!(WasapiLoopbackCapture::start(None, 4800).is_err());
    }
}
