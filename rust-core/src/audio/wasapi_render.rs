//! Windows output stream on a short shared-mode engine period.
//!
//! cpal opens WASAPI through `IAudioClient::Initialize`, which gives every
//! client a 22 ms buffer on a 10 ms engine period however short a buffer it asks
//! for. `IAudioClient3` runs the endpoint's engine on a shorter period when the
//! driver offers one; on VB-Cable a 128-frame period took about 48 ms off the
//! time from writing a sample to reading it back from CABLE Output. Any
//! endpoint advertising a shorter shared-mode period is tried; a device that
//! offers nothing shorter, or refuses the stream, stays on cpal, and so does
//! one whose short-period stream failed before it had run, until the app
//! restarts. A stream that ran and then failed, as when the driver or the audio
//! service restarts, is retried on the next start.

use super::bounded::{self, Unanswered};
use super::monitor::MonitorRenderer;
use super::output::{
    AtomicRawMode, OutputDeviceBuffer, OutputFailure, OutputRenderer, RawModeOutcome,
};
use super::scheduling::ProAudioThread;
use cpal::SampleFormat;
use std::ffi::c_void;
use std::marker::PhantomData;
use std::ptr::{null, null_mut, NonNull};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::mpsc::{sync_channel, SyncSender};
use std::sync::{Arc, Mutex, PoisonError};
use std::thread::JoinHandle;
use std::time::Duration;

pub(crate) type Hresult = i32;
type Unused = usize;

#[repr(C)]
pub(crate) struct Guid(
    pub(crate) u32,
    pub(crate) u16,
    pub(crate) u16,
    pub(crate) [u8; 8],
);

pub(crate) const CLSID_MM_DEVICE_ENUMERATOR: Guid = Guid(
    0xBCDE0395,
    0xE52F,
    0x467C,
    [0x8E, 0x3D, 0xC4, 0x57, 0x92, 0x91, 0x69, 0x2E],
);
pub(crate) const IID_MM_DEVICE_ENUMERATOR: Guid = Guid(
    0xA95664D2,
    0x9614,
    0x4F35,
    [0xA7, 0x46, 0xDE, 0x8D, 0xB6, 0x36, 0x17, 0xE6],
);
pub(super) const IID_AUDIO_CLIENT3: Guid = Guid(
    0x7ED4EE07,
    0x8E67,
    0x4CD4,
    [0x8C, 0x1A, 0x2B, 0x7A, 0x59, 0x87, 0xAD, 0x42],
);
const IID_AUDIO_RENDER_CLIENT: Guid = Guid(
    0xF294ACFC,
    0x3146,
    0x4483,
    [0xA7, 0xBF, 0xAD, 0xDC, 0xA7, 0xC2, 0x60, 0xE2],
);

const COINIT_MULTITHREADED: u32 = 0;
pub(crate) const CLSCTX_ALL: u32 = 23;
pub(crate) const AUDCLNT_SHAREMODE_SHARED: u32 = 0;
pub(super) const AUDCLNT_SHAREMODE_EXCLUSIVE: u32 = 1;
pub(crate) const AUDCLNT_STREAMFLAGS_EVENTCALLBACK: u32 = 0x0004_0000;
const AUDCLNT_STREAMFLAGS_SRC_DEFAULT_QUALITY: u32 = 0x0800_0000;
const AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM: u32 = 0x8000_0000;
/// `AUDCLNT_STREAMOPTIONS_RAW`: bypass endpoint signal processing when offered.
pub(crate) const AUDCLNT_STREAMOPTIONS_RAW: u32 = 1;
/// `AudioCategory_Other`.
pub(crate) const AUDIO_CATEGORY_OTHER: u32 = 0;
/// The flags cpal opens its shared-mode output streams with.
const CPAL_STREAM_FLAGS: u32 = AUDCLNT_STREAMFLAGS_EVENTCALLBACK
    | AUDCLNT_STREAMFLAGS_SRC_DEFAULT_QUALITY
    | AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM;
/// 100 ns units in a second, the unit of buffer durations and device periods.
pub(crate) const HNS_PER_SECOND: i64 = 10_000_000;
/// Target shared-mode engine period for VB-Audio endpoints (~2.67 ms = 128 frames @ 48 kHz).
pub(super) const TARGET_LOW_PERIOD_HNS: i64 = 26_667;
/// Target shared-mode engine period for general hardware endpoints (~2.67 ms = 128 frames @ 48 kHz).
const TARGET_GENERAL_LOW_PERIOD_HNS: i64 = 26_667;
/// Exact divisors of 480 at 48 kHz preferred for VB-Audio when offered below the 128-frame target.
const PREFERRED_48K_VBAUDIO_RAW_PERIODS: [u32; 2] = [96, 120];
/// Exact divisors of 480 at 48 kHz preferred for general hardware endpoints (lowest latency first).
const PREFERRED_48K_GENERAL_RENDER_PERIODS: [u32; 4] = [96, 120, 160, 240];
pub(crate) const WAIT_OBJECT_0: u32 = 0;
pub(crate) const WAIT_OBJECT_1: u32 = 1;
pub(crate) const WAIT_TIMEOUT: u32 = 258;
pub(super) const WAIT_MS: u32 = 500;
/// Waits with no event before the stream counts as dead: 2 s, under the watchdog's
/// limit, and the watchdog does not run during a recording.
pub(super) const MAX_SILENT_WAITS: u32 = 4;
/// Consecutive `WAIT_OBJECT_1` wakeups yielding 0 frames before treating a driver as wedged.
pub(super) const MAX_ZERO_FRAME_WAITS: u32 = 256;
/// Maximum plausible `WAVEFORMATEX::cbSize` extra bytes before rejecting malformed metadata.
const MAX_MIX_FORMAT_EXTRA_BYTES: u16 = 64;
pub(crate) const E_FAIL: Hresult = 0x8000_4005_u32 as Hresult;
pub(crate) const E_NOINTERFACE: Hresult = 0x8000_4002_u32 as Hresult;
pub(crate) const E_POINTER: Hresult = 0x8000_4003_u32 as Hresult;
const AUDCLNT_E_DEVICE_INVALIDATED: Hresult = 0x8889_0004_u32 as Hresult;
const AUDCLNT_E_RESOURCES_INVALIDATED: Hresult = 0x8889_0026_u32 as Hresult;
const AUDCLNT_E_SERVICE_NOT_RUNNING: Hresult = 0x8889_0010_u32 as Hresult;
pub(super) const AUDCLNT_E_BUFFER_SIZE_NOT_ALIGNED: Hresult = 0x8889_0019_u32 as Hresult;
pub(super) const E_INVALIDARG: Hresult = 0x8007_0057_u32 as Hresult;
/// HRESULT_FROM_WIN32(ERROR_TIMEOUT): the output-buffer probe did not answer in time.
pub(super) const PROBE_TIMED_OUT: Hresult = 0x8007_05B4_u32 as Hresult;
/// How long Start waits for the output-buffer probe, a display-only reading.
pub(super) const PROBE_TIMEOUT: Duration = Duration::from_secs(2);
pub(crate) const WAVE_FORMAT_IEEE_FLOAT: u16 = 3;
pub(crate) const WAVE_FORMAT_EXTENSIBLE: u16 = 0xFFFE;
pub(crate) const WAVEFORMATEX_LEN: usize = 18;
pub(crate) const WAVEFORMATEXTENSIBLE_LEN: usize = 40;
/// KSDATAFORMAT_SUBTYPE_IEEE_FLOAT as it lies in memory.
pub(super) const FLOAT_SUBFORMAT: [u8; 16] = [
    0x03, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71,
];
/// KSDATAFORMAT_SUBTYPE_PCM as it lies in memory.
pub(super) const PCM_SUBFORMAT: [u8; 16] = [
    0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71,
];
pub(crate) const WAVE_FORMAT_PCM: u16 = 1;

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
}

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
pub(crate) struct UnknownVtbl {
    pub(crate) query_interface:
        unsafe extern "system" fn(*mut c_void, *const Guid, *mut *mut c_void) -> Hresult,
    add_ref: Unused,
    pub(crate) release: unsafe extern "system" fn(*mut c_void) -> u32,
}

#[repr(C)]
pub(super) struct DeviceEnumeratorVtbl {
    unknown: UnknownVtbl,
    enum_audio_endpoints: Unused,
    get_default_audio_endpoint: Unused,
    pub(super) get_device:
        unsafe extern "system" fn(*mut c_void, *const u16, *mut *mut c_void) -> Hresult,
}

#[repr(C)]
pub(super) struct DeviceVtbl {
    unknown: UnknownVtbl,
    pub(super) activate: unsafe extern "system" fn(
        *mut c_void,
        *const Guid,
        u32,
        *const c_void,
        *mut *mut c_void,
    ) -> Hresult,
}

/// `AudioClientProperties` passed to `IAudioClient2::SetClientProperties`.
#[repr(C)]
pub(crate) struct AudioClientProperties {
    pub(crate) cb_size: u32,
    pub(crate) is_offload: i32,
    pub(crate) category: u32,
    pub(crate) options: u32,
}

#[repr(C)]
pub(super) struct AudioClient3Vtbl {
    unknown: UnknownVtbl,
    pub(super) initialize: unsafe extern "system" fn(
        *mut c_void,
        u32,
        u32,
        i64,
        i64,
        *const u8,
        *const Guid,
    ) -> Hresult,
    pub(super) get_buffer_size: unsafe extern "system" fn(*mut c_void, *mut u32) -> Hresult,
    pub(super) get_stream_latency: unsafe extern "system" fn(*mut c_void, *mut i64) -> Hresult,
    pub(super) get_current_padding: unsafe extern "system" fn(*mut c_void, *mut u32) -> Hresult,
    pub(super) is_format_supported:
        unsafe extern "system" fn(*mut c_void, u32, *const u8, *mut *mut u8) -> Hresult,
    get_mix_format: unsafe extern "system" fn(*mut c_void, *mut *mut u8) -> Hresult,
    pub(super) get_device_period:
        unsafe extern "system" fn(*mut c_void, *mut i64, *mut i64) -> Hresult,
    pub(super) start: unsafe extern "system" fn(*mut c_void) -> Hresult,
    pub(super) stop: unsafe extern "system" fn(*mut c_void) -> Hresult,
    reset: Unused,
    pub(super) set_event_handle: unsafe extern "system" fn(*mut c_void, *mut c_void) -> Hresult,
    pub(super) get_service:
        unsafe extern "system" fn(*mut c_void, *const Guid, *mut *mut c_void) -> Hresult,
    is_offload_capable: Unused,
    set_client_properties:
        unsafe extern "system" fn(*mut c_void, *const AudioClientProperties) -> Hresult,
    get_buffer_size_limits: Unused,
    pub(super) get_shared_mode_engine_period: unsafe extern "system" fn(
        *mut c_void,
        *const u8,
        *mut u32,
        *mut u32,
        *mut u32,
        *mut u32,
    ) -> Hresult,
    get_current_shared_mode_engine_period: Unused,
    pub(super) initialize_shared_audio_stream:
        unsafe extern "system" fn(*mut c_void, u32, u32, *const u8, *const Guid) -> Hresult,
}

#[repr(C)]
struct RenderClientVtbl {
    unknown: UnknownVtbl,
    get_buffer: unsafe extern "system" fn(*mut c_void, u32, *mut *mut u8) -> Hresult,
    release_buffer: unsafe extern "system" fn(*mut c_void, u32, u32) -> Hresult,
}

/// An owned COM interface whose vtable is `V`, which starts with `UnknownVtbl`.
pub(crate) struct Com<V> {
    object: NonNull<c_void>,
    vtable: PhantomData<*const V>,
}

impl<V> Com<V> {
    /// Takes the reference a COM call just returned through `object`.
    ///
    /// # Safety
    /// On success `object` must be an interface whose vtable is `V`.
    pub(crate) unsafe fn own(hresult: Hresult, object: *mut c_void) -> Result<Self, Hresult> {
        check(hresult)?;
        let object = NonNull::new(object).ok_or(E_POINTER)?;
        Ok(Self {
            object,
            vtable: PhantomData,
        })
    }

    pub(crate) fn raw(&self) -> *mut c_void {
        self.object.as_ptr()
    }

    pub(crate) fn vtbl(&self) -> &V {
        // SAFETY: A COM object starts with its vtable pointer, and `own` requires
        // the interface `V` describes, which lives as long as `self`.
        // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
        unsafe { &**self.object.as_ptr().cast::<*const V>() }
    }
}

impl<V> Drop for Com<V> {
    fn drop(&mut self) {
        // SAFETY: Every vtable starts with IUnknown's and `self` holds one reference.
        // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
        unsafe {
            let vtable = *self.object.as_ptr().cast::<*const UnknownVtbl>();
            ((*vtable).release)(self.object.as_ptr());
        }
    }
}

pub(crate) fn check(hresult: Hresult) -> Result<(), Hresult> {
    if hresult >= 0 {
        Ok(())
    } else {
        Err(hresult)
    }
}

/// Whether this endpoint is eligible for `IAudioClient3` low-period shared mode.
/// All endpoints advertising a shorter shared-mode period are attempted; drivers
/// that fail before serving one second of audio are remembered and fall back to cpal.
pub(crate) fn short_period_is_verified(_device_name: &str) -> bool {
    true
}

/// Best-effort opt into `AUDCLNT_STREAMOPTIONS_RAW` before querying engine
/// periods or initializing the stream. Drivers that decline stay in default mode.
/// Returns the `HRESULT` from `IAudioClient2::SetClientProperties`.
pub(super) fn try_enable_raw_mode(audio: &Com<AudioClient3Vtbl>) -> Hresult {
    let props = AudioClientProperties {
        cb_size: std::mem::size_of::<AudioClientProperties>() as u32,
        is_offload: 0,
        category: AUDIO_CATEGORY_OTHER,
        options: AUDCLNT_STREAMOPTIONS_RAW,
    };
    // SAFETY: `audio` is live and `props` outlives the call, which copies it.
    // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
    unsafe { (audio.vtbl().set_client_properties)(audio.raw(), &props) }
}

/// Classify a failure returned while activating `IID_AUDIO_CLIENT3` for RAW mode.
pub(super) const fn classify_raw_mode_activate_err(hresult: Hresult) -> RawModeOutcome {
    if hresult == E_NOINTERFACE {
        RawModeOutcome::interface_unavailable(hresult)
    } else {
        RawModeOutcome::not_requested()
    }
}

/// Best-effort query of `IAudioClient::GetStreamLatency` in microseconds.
pub(super) fn query_stream_latency_us(audio: &Com<AudioClient3Vtbl>) -> u32 {
    let mut latency_hns = 0_i64;
    // SAFETY: The client is initialized and `latency_hns` is valid.
    // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
    if check(unsafe { (audio.vtbl().get_stream_latency)(audio.raw(), &mut latency_hns) }).is_ok() {
        hns_to_us(latency_hns)
    } else {
        0
    }
}

/// Convert 100 ns reference time units to microseconds, clamping negatives to 0.
pub(super) fn hns_to_us(hns: i64) -> u32 {
    let us = hns.max(0) / 10;
    u32::try_from(us).unwrap_or(u32::MAX)
}

/// Preferred target period in frames for `device_name` at `sample_rate`.
/// VB-Audio virtual cables and general hardware endpoints both target ~2.67 ms
/// (128 frames @ 48 kHz) rounded up to the driver's fundamental period when a
/// preferred exact divisor of 480 is not selected.
pub(super) fn target_low_period_frames(device_name: &str, sample_rate: u32) -> u32 {
    let target_hns = if device_name.contains("VB-Audio") {
        TARGET_LOW_PERIOD_HNS
    } else {
        TARGET_GENERAL_LOW_PERIOD_HNS
    };
    hns_to_frames(target_hns, sample_rate).max(1)
}

/// Choose the shared-mode render period in frames.
/// At 48 kHz:
/// - VB-Audio endpoints prefer RAW exact divisors of 480 below 128 (`[96, 120]`),
///   otherwise fall back to `short_period_frames(periods, 128)` (so `min=128` picks `128`).
/// - General hardware endpoints prefer exact divisors of 480 in `[96, 120, 160, 240]`
///   (lowest latency first), else `short_period_frames(periods, target_low_period_frames(...))`.
pub(super) fn select_render_period_frames(
    periods: EnginePeriods,
    device_name: &str,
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
        if device_name.contains("VB-Audio") {
            for candidate in PREFERRED_48K_VBAUDIO_RAW_PERIODS {
                if candidate >= min_valid
                    && candidate <= max_valid
                    && candidate % periods.fundamental == 0
                {
                    return Some(candidate);
                }
            }
        } else {
            for candidate in PREFERRED_48K_GENERAL_RENDER_PERIODS {
                if candidate >= min_valid
                    && candidate <= max_valid
                    && candidate % periods.fundamental == 0
                {
                    return Some(candidate);
                }
            }
        }
    }
    let wanted = target_low_period_frames(device_name, sample_rate);
    short_period_frames(periods, wanted)
}

/// The shared-mode periods an endpoint offers, in frames.
#[derive(Clone, Copy, Default)]
pub(super) struct EnginePeriods {
    pub(super) default: u32,
    pub(super) fundamental: u32,
    pub(super) min: u32,
    pub(super) max: u32,
}

/// The shortest offered period not under `wanted`, if it beats the default.
/// Every offered period is a multiple of the fundamental one.
pub(super) fn short_period_frames(periods: EnginePeriods, wanted: u32) -> Option<u32> {
    if periods.fundamental == 0 {
        return None;
    }
    let frames = wanted
        .max(periods.min)
        .div_ceil(periods.fundamental)
        .checked_mul(periods.fundamental)?;
    (frames < periods.default && frames <= periods.max).then_some(frames)
}

/// Whether a mix format is 32-bit float at this rate and channel count, the only
/// form the renderer writes here. The rest go to cpal, which converts.
pub(super) fn is_float32_mix(format: &[u8], sample_rate: u32, channels: u16) -> bool {
    let u16_at = |at: usize| u16::from_le_bytes([format[at], format[at + 1]]);
    if format.len() < WAVEFORMATEX_LEN {
        return false;
    }
    let is_float = match u16_at(0) {
        WAVE_FORMAT_IEEE_FLOAT => true,
        WAVE_FORMAT_EXTENSIBLE => {
            format.len() >= WAVEFORMATEXTENSIBLE_LEN && format[24..40] == FLOAT_SUBFORMAT
        }
        _ => false,
    };
    is_float
        && u16_at(2) == channels
        && u32::from_le_bytes([format[4], format[5], format[6], format[7]]) == sample_rate
        && u16_at(12) == channels.saturating_mul(4)
        && u16_at(14) == 32
}

/// Whether a failure is the device or the audio service going away, which a
/// restart answers, and not the short period failing on it.
fn device_is_gone(hresult: Hresult) -> bool {
    matches!(
        hresult,
        AUDCLNT_E_DEVICE_INVALIDATED
            | AUDCLNT_E_RESOURCES_INVALIDATED
            | AUDCLNT_E_SERVICE_NOT_RUNNING
    )
}

/// Counts the frames a stream has handed to the device, to tell a stream that
/// worked from one that signalled a period or two and failed.
///
/// One second of audio is the line. A signal alone proves little: a broken
/// short-period stream often signals once and then fails or goes silent, and
/// counting that as "ran" would reopen it at every recovery restart, a loop of
/// dropouts. The supervisor's 10 s healthy-stream window is too long for this:
/// a stream that served audio for 5 s is not the endpoint refusing, and should
/// be tried again at the next start. A second is many periods, so a stream that
/// failed on its own is not mistaken for one that works, and short of the point
/// where a device's later transient fault would shut the short period off.
pub(super) struct RunProgress {
    needed_frames: u64,
    filled_frames: u64,
}

impl RunProgress {
    pub(super) fn new(sample_rate: u32) -> Self {
        Self {
            needed_frames: u64::from(sample_rate.max(1)),
            filled_frames: 0,
        }
    }

    /// A fill that handed the device `frames`.
    pub(super) fn filled(&mut self, frames: u32) {
        self.filled_frames = self.filled_frames.saturating_add(u64::from(frames));
    }

    pub(super) fn has_run(&self) -> bool {
        self.filled_frames >= self.needed_frames
    }
}

/// How a started stream ended in failure.
pub(super) struct RunFailure {
    pub(super) hresult: Hresult,
    /// Whether the stream had filled a second of audio (`RunProgress`) before
    /// the failure.
    pub(super) ran: bool,
}

impl RunFailure {
    /// Whether the endpoint is refusing the short period, as against a stream that
    /// worked and then lost its device or hit a transient error. A stream that
    /// failed before it had run is the refusal, unless the device is gone; the
    /// rest are retried at next start.
    pub(super) fn is_refusal(&self) -> bool {
        !self.ran && !device_is_gone(self.hresult)
    }
}

/// Endpoints whose short-period stream failed, with why; cpal serves them until
/// the app restarts. Only setup and a dying stream's thread touch this.
static REFUSED_ENDPOINTS: Mutex<Vec<(String, u32)>> = Mutex::new(Vec::new());

fn refused_code(endpoint_id: &str) -> Option<u32> {
    let refused = REFUSED_ENDPOINTS.lock().ok()?;
    refused
        .iter()
        .find(|(id, _)| id == endpoint_id)
        .map(|&(_, code)| code)
}

fn remember_refused(endpoint_id: &str, hresult: Hresult) {
    if let Ok(mut refused) = REFUSED_ENDPOINTS.lock() {
        if !refused.iter().any(|(id, _)| id == endpoint_id) {
            refused.push((endpoint_id.to_string(), hresult as u32));
        }
    }
}

pub(crate) fn win32_hresult(error: &std::io::Error) -> Hresult {
    error.raw_os_error().map_or(E_FAIL, |code| {
        (0x8007_0000_u32 | (code as u32 & 0xFFFF)) as Hresult
    })
}

pub(super) struct MixFormat(NonNull<u8>);

impl MixFormat {
    pub(super) fn of(client: &Com<AudioClient3Vtbl>) -> Result<Self, Hresult> {
        let mut format = null_mut();
        // SAFETY: The client is live and `format` receives a CoTaskMem allocation.
        // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
        check(unsafe { (client.vtbl().get_mix_format)(client.raw(), &mut format) })?;
        NonNull::new(format).map(Self).ok_or(E_POINTER)
    }

    pub(super) fn as_ptr(&self) -> *const u8 {
        self.0.as_ptr()
    }

    pub(super) fn bytes(&self) -> &[u8] {
        // SAFETY: A mix format is a WAVEFORMATEX followed by its cbSize extra bytes.
        // Reject implausible cbSize values so malformed driver data cannot read out of bounds.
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
        // SAFETY: GetMixFormat allocated this block with CoTaskMemAlloc.
        // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
        unsafe { CoTaskMemFree(self.0.as_ptr().cast()) };
    }
}

pub(crate) struct Event(NonNull<c_void>);

// SAFETY: A kernel event handle may be used from any thread.
// nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
unsafe impl Send for Event {}
// SAFETY: As above; SetEvent and the waits are thread-safe.
// nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
unsafe impl Sync for Event {}

impl Event {
    pub(crate) fn new() -> Result<Self, Hresult> {
        // SAFETY: All pointers may be null: default security, unnamed, auto-reset.
        // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
        let handle = unsafe { CreateEventW(null(), 0, 0, null()) };
        NonNull::new(handle)
            .map(Self)
            .ok_or_else(|| win32_hresult(&std::io::Error::last_os_error()))
    }

    pub(crate) fn raw(&self) -> *mut c_void {
        self.0.as_ptr()
    }

    pub(crate) fn set(&self) {
        // SAFETY: The handle stays open until this value drops.
        // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
        unsafe { SetEvent(self.raw()) };
    }
}

impl Drop for Event {
    fn drop(&mut self) {
        // SAFETY: This value owns the handle.
        // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
        unsafe { CloseHandle(self.raw()) };
    }
}

pub(super) struct Apartment;

impl Apartment {
    pub(super) fn enter() -> Result<Self, Hresult> {
        // SAFETY: A new thread has no apartment yet; `Drop` leaves it on this thread.
        // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
        check(unsafe { CoInitializeEx(null(), COINIT_MULTITHREADED) })?;
        Ok(Self)
    }
}

impl Drop for Apartment {
    fn drop(&mut self) {
        // SAFETY: Paired with the successful CoInitializeEx in `enter`.
        // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
        unsafe { CoUninitialize() };
    }
}

/// Target renderer driven by a low-period `IAudioClient3` render thread.
pub(crate) enum RenderTarget {
    Output(OutputRenderer),
    Monitor(MonitorRenderer),
}

impl RenderTarget {
    #[inline]
    fn render_f32(&mut self, data: &mut [f32]) {
        match self {
            Self::Output(renderer) => renderer.render(data),
            Self::Monitor(renderer) => renderer.render(data),
        }
    }
}

/// An initialized render client and what its loop needs.
pub(crate) struct Client {
    audio: Com<AudioClient3Vtbl>,
    render: Com<RenderClientVtbl>,
    audio_event: Event,
    buffer_frames: u32,
    channels: usize,
    period_frames: u32,
    stream_latency_us: u32,
    sample_rate: u32,
}

impl Client {
    /// `None` when the endpoint offers no short period or an unsuitable format.
    fn open_with_raw_mode(
        endpoint_id: &str,
        device_name: &str,
        sample_rate: u32,
        channels: u16,
        raw_mode_slot: &AtomicRawMode,
    ) -> Result<Option<Self>, Hresult> {
        let audio = match Self::activate(endpoint_id) {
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
        let Some(period_frames) = select_render_period_frames(periods, device_name, sample_rate)
        else {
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
        let mut buffer_frames = 0;
        let mut render = null_mut();
        // SAFETY: The client is initialized and the out pointers are valid.
        // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
        let render = unsafe {
            check((audio.vtbl().set_event_handle)(
                audio.raw(),
                audio_event.raw(),
            ))?;
            check((audio.vtbl().get_buffer_size)(
                audio.raw(),
                &mut buffer_frames,
            ))?;
            Com::own(
                (audio.vtbl().get_service)(audio.raw(), &IID_AUDIO_RENDER_CLIENT, &mut render),
                render,
            )?
        };
        let stream_latency_us = query_stream_latency_us(&audio);
        Ok(Some(Self {
            audio,
            render,
            audio_event,
            buffer_frames,
            channels: usize::from(channels),
            period_frames,
            stream_latency_us,
            sample_rate,
        }))
    }

    pub(super) fn activate(endpoint_id: &str) -> Result<Com<AudioClient3Vtbl>, Hresult> {
        let wide: Vec<u16> = endpoint_id.encode_utf16().chain([0]).collect();
        let (mut enumerator, mut device, mut client) = (null_mut(), null_mut(), null_mut());
        // SAFETY: The GUIDs and the NUL-terminated ID outlive these calls, and
        // each call fills the out pointer `Com::own` then takes.
        // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
        unsafe {
            let hresult = CoCreateInstance(
                &CLSID_MM_DEVICE_ENUMERATOR,
                null_mut(),
                CLSCTX_ALL,
                &IID_MM_DEVICE_ENUMERATOR,
                &mut enumerator,
            );
            let enumerator = Com::<DeviceEnumeratorVtbl>::own(hresult, enumerator)?;
            let hresult =
                (enumerator.vtbl().get_device)(enumerator.raw(), wide.as_ptr(), &mut device);
            let device = Com::<DeviceVtbl>::own(hresult, device)?;
            let hresult = (device.vtbl().activate)(
                device.raw(),
                &IID_AUDIO_CLIENT3,
                CLSCTX_ALL,
                null(),
                &mut client,
            );
            Com::own(hresult, client)
        }
    }

    // RT_REGION_START: wasapi_render_step
    /// Hand the device everything it has room for; returns the frames handed over.
    fn fill(&self, target: &mut RenderTarget) -> Result<u32, Hresult> {
        let mut padding = 0;
        // SAFETY: The client is live; GetBuffer returns room for `room` frames of
        // the float mix format, and the slice ends before ReleaseBuffer.
        // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
        unsafe {
            check((self.audio.vtbl().get_current_padding)(
                self.audio.raw(),
                &mut padding,
            ))?;
            let room = self.buffer_frames.saturating_sub(padding);
            if room == 0 {
                return Ok(0);
            }
            let mut data = null_mut();
            check((self.render.vtbl().get_buffer)(
                self.render.raw(),
                room,
                &mut data,
            ))?;
            if data.is_null() {
                let _ = (self.render.vtbl().release_buffer)(self.render.raw(), 0, 0);
                return Err(E_POINTER);
            }
            let Some(samples) = (room as usize).checked_mul(self.channels) else {
                let _ = (self.render.vtbl().release_buffer)(self.render.raw(), 0, 0);
                return Err(E_INVALIDARG);
            };
            if !(data as usize).is_multiple_of(std::mem::align_of::<f32>()) {
                let _ = (self.render.vtbl().release_buffer)(self.render.raw(), 0, 0);
                return Err(E_FAIL);
            }
            target.render_f32(std::slice::from_raw_parts_mut(data.cast::<f32>(), samples));
            check((self.render.vtbl().release_buffer)(
                self.render.raw(),
                room,
                0,
            ))
            .map(|()| room)
        }
    }
    // RT_REGION_END: wasapi_render_step

    fn run(
        &self,
        target: &mut RenderTarget,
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
                WAIT_OBJECT_1 => match self.fill(target) {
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
                    // A removed device may just stop signalling; asking finds out.
                    let mut padding = 0;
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

/// Frames of a duration in 100 ns units at `sample_rate`.
pub(super) fn hns_to_frames(hns: i64, sample_rate: u32) -> u32 {
    let frames = (hns.max(0) as u64 * u64::from(sample_rate) + 5_000_000) / HNS_PER_SECOND as u64;
    u32::try_from(frames).unwrap_or(u32::MAX)
}

/// The buffer duration cpal asks for: its fixed size, or 0 for the engine's default.
pub(super) fn buffer_duration_hns(fixed_frames: Option<u32>, sample_rate: u32) -> i64 {
    fixed_frames.map_or(0, |frames| {
        i64::from(frames) * HNS_PER_SECOND / i64::from(sample_rate.max(1))
    })
}

/// The WAVEFORMAT cpal builds for a stream of this sample format, or `None` for
/// a format cpal does not open. U8 and I16 are plain PCM; the rest extensible.
pub(super) fn wave_format(
    sample_rate: u32,
    channels: u16,
    sample_format: SampleFormat,
) -> Option<[u8; WAVEFORMATEXTENSIBLE_LEN]> {
    let (tag, subformat) = match sample_format {
        SampleFormat::U8 | SampleFormat::I16 => (WAVE_FORMAT_PCM, PCM_SUBFORMAT),
        SampleFormat::I24 | SampleFormat::U24 | SampleFormat::I32 | SampleFormat::I64 => {
            (WAVE_FORMAT_EXTENSIBLE, PCM_SUBFORMAT)
        }
        SampleFormat::F32 => (WAVE_FORMAT_EXTENSIBLE, FLOAT_SUBFORMAT),
        _ => return None,
    };
    let sample_bytes = u16::try_from(sample_format.sample_size()).ok()?;
    let bits = match sample_format {
        SampleFormat::I24 | SampleFormat::U24 => 24,
        _ => sample_bytes * 8,
    };
    let block_align = channels.saturating_mul(sample_bytes);
    let extra = if tag == WAVE_FORMAT_PCM {
        0
    } else {
        (WAVEFORMATEXTENSIBLE_LEN - WAVEFORMATEX_LEN) as u16
    };
    let mut format = [0; WAVEFORMATEXTENSIBLE_LEN];
    format[0..2].copy_from_slice(&tag.to_le_bytes());
    format[2..4].copy_from_slice(&channels.to_le_bytes());
    format[4..8].copy_from_slice(&sample_rate.to_le_bytes());
    format[8..12].copy_from_slice(
        &sample_rate
            .saturating_mul(u32::from(block_align))
            .to_le_bytes(),
    );
    format[12..14].copy_from_slice(&block_align.to_le_bytes());
    format[14..16].copy_from_slice(&bits.to_le_bytes());
    format[16..18].copy_from_slice(&extra.to_le_bytes());
    // Valid bits per sample; the channel mask stays 0, the direct-out layout.
    format[18..20].copy_from_slice(&bits.to_le_bytes());
    format[24..40].copy_from_slice(&subformat);
    Some(format)
}

/// The buffer and callback period a standard shared-mode stream of `sample_format`
/// gets on this endpoint, read from a client opened the way cpal opens its own and
/// dropped at once. The read runs on a thread of its own, which brings its own COM
/// apartment, and Start waits for it at most `PROBE_TIMEOUT`: the value is only
/// displayed. On failure the buffer stays 0 and `failure_code` holds the HRESULT.
pub(crate) fn probe_standard_buffer(
    endpoint_id: Option<&str>,
    sample_rate: u32,
    channels: u16,
    sample_format: SampleFormat,
    fixed_frames: Option<u32>,
) -> OutputDeviceBuffer {
    let Some(endpoint_id) = endpoint_id else {
        return failed_probe(E_POINTER);
    };
    let Some(format) = wave_format(sample_rate, channels, sample_format) else {
        return failed_probe(E_INVALIDARG);
    };
    let endpoint_id = endpoint_id.to_owned();
    probe_within(&PROBE_OUTSTANDING, PROBE_TIMEOUT, move || {
        read_standard_buffer(&endpoint_id, sample_rate, &format, fixed_frames)
    })
}

fn failed_probe(hresult: Hresult) -> OutputDeviceBuffer {
    OutputDeviceBuffer {
        failure_code: hresult as u32,
        ..OutputDeviceBuffer::default()
    }
}

/// Whether a probe thread is still running. One that timed out stays blocked in
/// the driver, and every later Start or restart would add another behind it, so
/// while it lives a new probe is not started.
static PROBE_OUTSTANDING: AtomicBool = AtomicBool::new(false);

/// Clears the flag when the probe's thread is done with it, however it ends.
pub(super) struct ProbeSlot(pub(super) &'static AtomicBool);

impl Drop for ProbeSlot {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Release);
    }
}

/// Run `read` on a helper thread. A read still blocked in the driver after
/// `timeout` leaves the buffer unknown with its own failure code, and so does
/// every probe asked for while that read has not returned (`outstanding`), at
/// once and without a thread.
fn probe_within(
    outstanding: &'static AtomicBool,
    timeout: Duration,
    read: impl FnOnce() -> Result<OutputDeviceBuffer, Hresult> + Send + 'static,
) -> OutputDeviceBuffer {
    if outstanding
        .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
        .is_err()
    {
        return failed_probe(PROBE_TIMED_OUT);
    }
    // The slot goes with the closure: it is cleared when `read` has returned or
    // unwound, and when the thread could not be started at all.
    let slot = ProbeSlot(outstanding);
    let read = move || {
        let _slot = slot;
        read()
    };
    match bounded::run_bounded("audioforge-output-probe", timeout, read) {
        Ok(Ok(buffer)) => buffer,
        Ok(Err(hresult)) => failed_probe(hresult),
        Err(Unanswered::TimedOut) => failed_probe(PROBE_TIMED_OUT),
        Err(Unanswered::NotStarted(error)) => failed_probe(win32_hresult(&error)),
        Err(Unanswered::Ended) => failed_probe(E_FAIL),
    }
}

fn read_standard_buffer(
    endpoint_id: &str,
    sample_rate: u32,
    format: &[u8; WAVEFORMATEXTENSIBLE_LEN],
    fixed_frames: Option<u32>,
) -> Result<OutputDeviceBuffer, Hresult> {
    let _apartment = Apartment::enter()?;
    // Declared before `audio` so the COM client releases before the event handle closes.
    let audio_event = Event::new()?;
    let audio = Client::activate(endpoint_id)?;
    let (mut frames, mut default_period, mut minimum_period) = (0, 0, 0);
    // SAFETY: The client is live, the format outlives the call, which copies it,
    // and the out pointers are valid.
    // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
    unsafe {
        check((audio.vtbl().initialize)(
            audio.raw(),
            AUDCLNT_SHAREMODE_SHARED,
            CPAL_STREAM_FLAGS,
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
    Ok(OutputDeviceBuffer {
        frames,
        period_frames: hns_to_frames(default_period, sample_rate),
        stream_latency_us,
        failure_code: 0,
    })
}

/// What the attempt came to; a refusal hands the renderer back for cpal.
pub(crate) enum Opened {
    Running(LowPeriodStream),
    /// `failure_code` is an HRESULT, 0 when the device simply offers nothing shorter.
    Declined {
        renderer: Box<OutputRenderer>,
        failure_code: u32,
        raw_mode: RawModeOutcome,
    },
}

/// Result of attempting to open a low-period monitor stream.
pub(crate) enum MonitorOpened {
    Running(LowPeriodStream),
    Declined { renderer: Box<MonitorRenderer> },
}

pub(crate) struct LowPeriodStream {
    started: Arc<Event>,
    stop: Arc<Event>,
    thread: Option<JoinHandle<()>>,
    device_buffer: OutputDeviceBuffer,
    raw_mode: RawModeOutcome,
}

/// The target waits here while the render thread sets up, so that a setup that
/// fails in any way, a panic included, still has it to give back. The thread
/// takes it once it has reported ready.
type TargetSlot = Mutex<Option<RenderTarget>>;
type Ready = Result<OutputDeviceBuffer, u32>;
pub(crate) type OpenClient = Box<dyn FnOnce() -> Result<Option<Client>, Hresult> + Send>;

enum OpenedTarget {
    Running(LowPeriodStream),
    Declined {
        target: Box<RenderTarget>,
        failure_code: u32,
        raw_mode: RawModeOutcome,
    },
}

fn declined_target(
    target: RenderTarget,
    failure_code: u32,
    raw_mode: RawModeOutcome,
) -> OpenedTarget {
    OpenedTarget::Declined {
        target: Box::new(target),
        failure_code,
        raw_mode,
    }
}

/// Whether a low-period WASAPI open thread is still blocked in the driver.
static LOW_PERIOD_OPEN_OUTSTANDING: AtomicBool = AtomicBool::new(false);
/// Separate guard slot for the secondary headphone monitor stream so it never
/// contends with primary output opens.
static LOW_PERIOD_MONITOR_OPEN_OUTSTANDING: AtomicBool = AtomicBool::new(false);
/// How long Start waits for a low-period WASAPI open before falling back to cpal.
const LOW_PERIOD_OPEN_TIMEOUT: Duration = Duration::from_secs(5);
/// HRESULT_FROM_WIN32(ERROR_TIMEOUT): the low-period open did not answer in time.
const LOW_PERIOD_OPEN_TIMED_OUT: Hresult = PROBE_TIMED_OUT;

impl LowPeriodStream {
    pub(crate) fn open(
        endpoint_id: String,
        device_name: String,
        sample_rate: u32,
        channels: u16,
        renderer: OutputRenderer,
        failure: OutputFailure,
    ) -> Opened {
        if let Some(failure_code) = refused_code(&endpoint_id) {
            return Opened::Declined {
                renderer: Box::new(renderer),
                failure_code,
                raw_mode: RawModeOutcome::not_requested(),
            };
        }
        let raw_mode_slot = Arc::new(AtomicRawMode::new());
        let open_client: OpenClient = {
            let endpoint_id = endpoint_id.clone();
            let raw_mode_slot = Arc::clone(&raw_mode_slot);
            Box::new(move || {
                Client::open_with_raw_mode(
                    &endpoint_id,
                    &device_name,
                    sample_rate,
                    channels,
                    &raw_mode_slot,
                )
            })
        };
        Self::open_with_raw_mode(endpoint_id, open_client, raw_mode_slot, renderer, failure)
    }

    /// Open a low-period `IAudioClient3` stream for the secondary headphone
    /// monitor without affecting primary output error/restart state.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn open_monitor(
        endpoint_id: String,
        device_name: String,
        sample_rate: u32,
        channels: u16,
        renderer: MonitorRenderer,
        enabled: Arc<AtomicBool>,
        failed: Arc<AtomicBool>,
        error_code: Arc<AtomicU32>,
        error_count: Arc<AtomicU64>,
    ) -> MonitorOpened {
        if refused_code(&endpoint_id).is_some() {
            return MonitorOpened::Declined {
                renderer: Box::new(renderer),
            };
        }
        let raw_mode_slot = Arc::new(AtomicRawMode::new());
        let open_client: OpenClient = {
            let endpoint_id = endpoint_id.clone();
            let raw_mode_slot = Arc::clone(&raw_mode_slot);
            Box::new(move || {
                Client::open_with_raw_mode(
                    &endpoint_id,
                    &device_name,
                    sample_rate,
                    channels,
                    &raw_mode_slot,
                )
            })
        };
        let on_failure = Box::new(move |hresult: u32| {
            error_count.fetch_add(1, Ordering::Relaxed);
            if device_is_gone(hresult as Hresult) {
                error_code.store(
                    super::monitor::MONITOR_ERR_DEVICE_UNAVAILABLE,
                    Ordering::Release,
                );
            } else {
                error_code.store(
                    super::monitor::MONITOR_ERR_STREAM_INVALIDATED,
                    Ordering::Release,
                );
            }
            enabled.store(false, Ordering::Release);
            failed.store(true, Ordering::Release);
        });
        match Self::open_target_with_guard(
            &LOW_PERIOD_MONITOR_OPEN_OUTSTANDING,
            LOW_PERIOD_OPEN_TIMEOUT,
            "audioforge-monitor",
            endpoint_id,
            open_client,
            raw_mode_slot,
            RenderTarget::Monitor(renderer),
            on_failure,
        ) {
            OpenedTarget::Running(stream) => MonitorOpened::Running(stream),
            OpenedTarget::Declined { target, .. } => match *target {
                RenderTarget::Monitor(renderer) => MonitorOpened::Declined {
                    renderer: Box::new(renderer),
                },
                RenderTarget::Output(_) => unreachable!("monitor open only wraps MonitorTarget"),
            },
        }
    }

    /// `open` with the render thread's client setup given. Anything that goes wrong
    /// before the thread reports ready declines and returns the renderer.
    #[cfg(test)]
    pub(crate) fn open_with(
        endpoint_id: String,
        open_client: OpenClient,
        renderer: OutputRenderer,
        failure: OutputFailure,
    ) -> Opened {
        static OPEN_WITH_LOCK: Mutex<()> = Mutex::new(());
        static OPEN_WITH_OUTSTANDING: AtomicBool = AtomicBool::new(false);
        let _guard = OPEN_WITH_LOCK
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        Self::open_with_guard(
            &OPEN_WITH_OUTSTANDING,
            LOW_PERIOD_OPEN_TIMEOUT,
            endpoint_id,
            open_client,
            Arc::new(AtomicRawMode::new()),
            renderer,
            failure,
        )
    }

    fn open_with_raw_mode(
        endpoint_id: String,
        open_client: OpenClient,
        raw_mode_slot: Arc<AtomicRawMode>,
        renderer: OutputRenderer,
        failure: OutputFailure,
    ) -> Opened {
        Self::open_with_guard(
            &LOW_PERIOD_OPEN_OUTSTANDING,
            LOW_PERIOD_OPEN_TIMEOUT,
            endpoint_id,
            open_client,
            raw_mode_slot,
            renderer,
            failure,
        )
    }

    fn open_with_guard(
        outstanding: &'static AtomicBool,
        timeout: Duration,
        endpoint_id: String,
        open_client: OpenClient,
        raw_mode_slot: Arc<AtomicRawMode>,
        renderer: OutputRenderer,
        failure: OutputFailure,
    ) -> Opened {
        let on_failure = Box::new(move |hresult: u32| failure.report(hresult));
        match Self::open_target_with_guard(
            outstanding,
            timeout,
            "audioforge-output",
            endpoint_id,
            open_client,
            raw_mode_slot,
            RenderTarget::Output(renderer),
            on_failure,
        ) {
            OpenedTarget::Running(stream) => Opened::Running(stream),
            OpenedTarget::Declined {
                target,
                failure_code,
                raw_mode,
            } => match *target {
                RenderTarget::Output(renderer) => Opened::Declined {
                    renderer: Box::new(renderer),
                    failure_code,
                    raw_mode,
                },
                RenderTarget::Monitor(_) => unreachable!("output open only wraps OutputTarget"),
            },
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn open_target_with_guard(
        outstanding: &'static AtomicBool,
        timeout: Duration,
        thread_name: &str,
        endpoint_id: String,
        open_client: OpenClient,
        raw_mode_slot: Arc<AtomicRawMode>,
        target: RenderTarget,
        on_failure: Box<dyn FnOnce(u32) + Send>,
    ) -> OpenedTarget {
        if outstanding
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            return declined_target(
                target,
                LOW_PERIOD_OPEN_TIMED_OUT as u32,
                RawModeOutcome::not_requested(),
            );
        }
        let open_slot = ProbeSlot(outstanding);
        let (started, stop) = match (Event::new(), Event::new()) {
            (Ok(started), Ok(stop)) => (Arc::new(started), Arc::new(stop)),
            (Err(hresult), _) | (_, Err(hresult)) => {
                return declined_target(target, hresult as u32, RawModeOutcome::not_requested());
            }
        };
        let slot = Arc::new(TargetSlot::new(Some(target)));
        let (ready_tx, ready_rx) = sync_channel::<Ready>(1);
        let spawned = {
            let (started, stop, slot) =
                (Arc::clone(&started), Arc::clone(&stop), Arc::clone(&slot));
            std::thread::Builder::new()
                .name(thread_name.into())
                .spawn(move || {
                    render_thread(
                        open_slot,
                        &endpoint_id,
                        open_client,
                        &slot,
                        on_failure,
                        &started,
                        &stop,
                        ready_tx,
                    );
                })
        };
        let thread = match spawned {
            Ok(thread) => thread,
            Err(error) => {
                return declined_target(
                    take_target(&slot),
                    win32_hresult(&error) as u32,
                    RawModeOutcome::not_requested(),
                );
            }
        };
        match ready_rx.recv_timeout(timeout) {
            Ok(Ok(device_buffer)) => OpenedTarget::Running(Self {
                started,
                stop,
                thread: Some(thread),
                device_buffer,
                raw_mode: raw_mode_slot.load(),
            }),
            Ok(Err(failure_code)) => {
                let _ = thread.join();
                declined_target(
                    take_target(&slot),
                    failure_code,
                    raw_mode_slot.load().for_declined(),
                )
            }
            Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                // Take the target before signaling stop: if the slot still
                // holds it, `render_thread` has not started running and will
                // exit as soon as it checks the slot or dropped channel. If the
                // slot is already empty, `render_thread` just reported ready
                // right on the deadline and owns the target.
                if let Some(target) = try_take_target(&slot) {
                    stop.set();
                    // Do not block forever joining a wedged COM/WASAPI driver call;
                    // `open_slot` remains held until the wedged open exits so
                    // repeated Starts cannot pile up blocked driver threads.
                    declined_target(
                        target,
                        LOW_PERIOD_OPEN_TIMED_OUT as u32,
                        RawModeOutcome::not_requested(),
                    )
                } else {
                    match ready_rx.recv() {
                        Ok(Ok(device_buffer)) => OpenedTarget::Running(Self {
                            started,
                            stop,
                            thread: Some(thread),
                            device_buffer,
                            raw_mode: raw_mode_slot.load(),
                        }),
                        Ok(Err(failure_code)) => {
                            stop.set();
                            let _ = thread.join();
                            declined_target(
                                take_target(&slot),
                                failure_code,
                                raw_mode_slot.load().for_declined(),
                            )
                        }
                        Err(_) => {
                            stop.set();
                            let _ = thread.join();
                            declined_target(
                                take_target(&slot),
                                LOW_PERIOD_OPEN_TIMED_OUT as u32,
                                raw_mode_slot.load().for_declined(),
                            )
                        }
                    }
                }
            }
            Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => {
                let _ = thread.join();
                declined_target(
                    take_target(&slot),
                    E_FAIL as u32,
                    raw_mode_slot.load().for_declined(),
                )
            }
        }
    }

    pub(crate) fn start(&self) {
        self.started.set();
    }

    /// Ends the stream for good; the processor only pauses to drop it.
    pub(crate) fn pause(&self) {
        self.stop.set();
    }

    pub(crate) fn period_frames(&self) -> u32 {
        self.device_buffer.period_frames
    }

    pub(crate) fn device_buffer(&self) -> OutputDeviceBuffer {
        self.device_buffer
    }

    pub(crate) fn raw_mode_outcome(&self) -> RawModeOutcome {
        self.raw_mode
    }
}

/// Take the target from the slot if the render thread has not claimed it yet.
fn try_take_target(slot: &TargetSlot) -> Option<RenderTarget> {
    slot.lock().unwrap_or_else(PoisonError::into_inner).take()
}

/// The target a thread that never reported ready left in the slot.
fn take_target(slot: &TargetSlot) -> RenderTarget {
    try_take_target(slot).expect("the render thread takes the target only after it reports ready")
}

impl Drop for LowPeriodStream {
    fn drop(&mut self) {
        self.stop.set();
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn render_thread(
    open_slot: ProbeSlot,
    endpoint_id: &str,
    open_client: OpenClient,
    target: &TargetSlot,
    on_failure: Box<dyn FnOnce(u32) + Send>,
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
    let client = {
        let _open_slot = open_slot;
        match open_client() {
            Ok(Some(client)) => client,
            Ok(None) => return decline(0),
            Err(hresult) => return decline(hresult),
        }
    };
    // A period this short does not hold without the priority.
    let pro_audio = match ProAudioThread::enter() {
        Ok(pro_audio) => pro_audio,
        Err(error) => return decline(win32_hresult(&error)),
    };
    let device_buffer = OutputDeviceBuffer {
        frames: client.buffer_frames,
        period_frames: client.period_frames,
        stream_latency_us: client.stream_latency_us,
        failure_code: 0,
    };
    if ready.send(Ok(device_buffer)).is_err() {
        return;
    }
    let Some(mut target) = target.lock().unwrap_or_else(PoisonError::into_inner).take() else {
        return;
    };
    if let Err(run_failure) = client.run(&mut target, started, stop) {
        if run_failure.is_refusal() {
            remember_refused(endpoint_id, run_failure.hresult);
        }
        on_failure(run_failure.hresult as u32);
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
    fn durations_in_100_ns_units_become_frames_at_the_stream_rate() {
        assert_eq!(hns_to_frames(100_000, 48_000), 480);
        assert_eq!(hns_to_frames(220_000, 48_000), 1056);
        assert_eq!(hns_to_frames(100_000, 44_100), 441);
        assert_eq!(hns_to_frames(-1, 48_000), 0);
    }

    #[test]
    fn cpal_asks_for_its_fixed_buffer_or_the_engine_default() {
        assert_eq!(buffer_duration_hns(None, 48_000), 0);
        assert_eq!(buffer_duration_hns(Some(480), 48_000), 100_000);
        assert_eq!(buffer_duration_hns(Some(480), 0), 4_800_000_000);
    }

    #[test]
    fn the_probe_format_is_cpals_float_format() {
        let format = wave_format(48_000, 2, SampleFormat::F32).unwrap();
        assert!(is_float32_mix(&format, 48_000, 2));
        assert_eq!(&format[8..12], &(48_000_u32 * 8).to_le_bytes());
        assert_eq!(&format[16..18], &22_u16.to_le_bytes());
        assert_eq!(&format[20..24], &[0; 4]);
    }

    #[test]
    fn the_probe_format_follows_the_sample_format_cpal_opens() {
        let pcm16 = wave_format(44_100, 2, SampleFormat::I16).unwrap();
        assert_eq!(&pcm16[0..2], &WAVE_FORMAT_PCM.to_le_bytes());
        assert_eq!(&pcm16[8..12], &(44_100_u32 * 4).to_le_bytes());
        assert_eq!(&pcm16[12..14], &4_u16.to_le_bytes());
        assert_eq!(&pcm16[14..16], &16_u16.to_le_bytes());
        assert_eq!(&pcm16[16..18], &[0; 2]);

        let pcm24 = wave_format(48_000, 1, SampleFormat::I24).unwrap();
        assert_eq!(&pcm24[0..2], &WAVE_FORMAT_EXTENSIBLE.to_le_bytes());
        assert_eq!(&pcm24[12..14], &4_u16.to_le_bytes());
        assert_eq!(&pcm24[14..16], &24_u16.to_le_bytes());
        assert_eq!(&pcm24[24..40], &PCM_SUBFORMAT);

        assert!(wave_format(48_000, 2, SampleFormat::F64).is_none());
    }

    #[test]
    fn a_probe_of_a_format_cpal_cannot_open_says_so() {
        let probe = probe_standard_buffer(Some("endpoint"), 48_000, 2, SampleFormat::F64, None);
        assert_eq!(probe.frames, 0);
        assert_eq!(probe.failure_code, E_INVALIDARG as u32);
    }

    #[test]
    fn a_probe_stuck_in_the_driver_times_out_with_its_own_code() {
        let (release_tx, release_rx) = std::sync::mpsc::channel::<()>();
        let started = std::time::Instant::now();
        let probe = probe_within(unused_probe_flag(), Duration::from_millis(50), move || {
            let _ = release_rx.recv();
            Ok(OutputDeviceBuffer {
                frames: 480,
                period_frames: 480,
                stream_latency_us: 0,
                failure_code: 0,
            })
        });
        assert!(started.elapsed() < Duration::from_secs(5));
        assert_eq!(probe.frames, 0);
        assert_eq!(probe.period_frames, 0);
        assert_eq!(probe.failure_code, PROBE_TIMED_OUT as u32);
        let _ = release_tx.send(());
    }

    #[test]
    fn a_probe_that_answers_keeps_its_reading_or_its_error() {
        let outstanding = unused_probe_flag();
        let read = probe_within(outstanding, Duration::from_secs(5), || {
            Ok(OutputDeviceBuffer {
                frames: 1056,
                period_frames: 480,
                stream_latency_us: 0,
                failure_code: 0,
            })
        });
        assert_eq!(
            (read.frames, read.period_frames, read.failure_code),
            (1056, 480, 0)
        );
        assert!(
            !outstanding.load(Ordering::Acquire),
            "a probe that answered"
        );
        let refused = probe_within(outstanding, Duration::from_secs(5), || Err(E_FAIL));
        assert_eq!((refused.frames, refused.failure_code), (0, E_FAIL as u32));
        assert!(!outstanding.load(Ordering::Acquire), "a probe that failed");
        let panicked = probe_within(outstanding, Duration::from_secs(5), || {
            panic!("driver fault")
        });
        assert_eq!((panicked.frames, panicked.failure_code), (0, E_FAIL as u32));
        assert!(
            !outstanding.load(Ordering::Acquire),
            "a probe that panicked"
        );
    }

    /// A probe slot of a test's own, so tests that time probes out do not hold
    /// each other's up.
    fn unused_probe_flag() -> &'static AtomicBool {
        Box::leak(Box::new(AtomicBool::new(false)))
    }

    #[test]
    fn a_probe_stuck_in_the_driver_is_not_followed_by_more_threads() {
        let outstanding = unused_probe_flag();
        let (release_tx, release_rx) = std::sync::mpsc::channel::<()>();
        let reading = || {
            Ok(OutputDeviceBuffer {
                frames: 1056,
                period_frames: 480,
                stream_latency_us: 0,
                failure_code: 0,
            })
        };
        let first = probe_within(outstanding, Duration::from_millis(50), move || {
            let _ = release_rx.recv();
            reading()
        });
        assert_eq!(first.failure_code, PROBE_TIMED_OUT as u32);

        // Later starts get the same answer at once, and their reads never run.
        let ran = Arc::new(AtomicBool::new(false));
        for _ in 0..3 {
            let ran = Arc::clone(&ran);
            let started = std::time::Instant::now();
            let later = probe_within(outstanding, Duration::from_secs(30), move || {
                ran.store(true, Ordering::SeqCst);
                reading()
            });
            assert!(started.elapsed() < Duration::from_secs(5));
            assert_eq!(
                (later.frames, later.failure_code),
                (0, PROBE_TIMED_OUT as u32)
            );
        }
        assert!(
            !ran.load(Ordering::SeqCst),
            "a second thread read the driver"
        );

        // Once the stuck read returns, probes are taken again.
        release_tx.send(()).unwrap();
        let deadline = std::time::Instant::now() + Duration::from_secs(10);
        while outstanding.load(Ordering::Acquire) {
            assert!(
                std::time::Instant::now() < deadline,
                "the slot never cleared"
            );
            std::thread::yield_now();
        }
        let after = probe_within(outstanding, Duration::from_secs(5), reading);
        assert_eq!((after.frames, after.failure_code), (1056, 0));
    }

    #[test]
    fn a_probe_that_cannot_read_leaves_the_buffer_unknown_with_its_code() {
        let no_endpoint = probe_standard_buffer(None, 48_000, 2, SampleFormat::F32, None);
        assert_eq!(no_endpoint.frames, 0);
        assert_eq!(no_endpoint.failure_code, E_POINTER as u32);

        let missing =
            probe_standard_buffer(Some("no-such-endpoint"), 48_000, 2, SampleFormat::F32, None);
        assert_eq!(missing.frames, 0);
        assert_eq!(missing.period_frames, 0);
        assert_ne!(missing.failure_code, 0);
    }

    #[test]
    fn short_period_is_allowed_for_all_endpoints_with_safe_target_floor() {
        assert!(short_period_is_verified(
            "CABLE Input (VB-Audio Virtual Cable)"
        ));
        assert!(short_period_is_verified(
            "Realtek Digital Output (Realtek USB Audio)"
        ));
        assert!(short_period_is_verified("Speakers (High Definition Audio)"));
        assert_eq!(
            target_low_period_frames("CABLE Input (VB-Audio Virtual Cable)", 48_000),
            128
        );
        assert_eq!(
            target_low_period_frames("Speakers (High Definition Audio)", 48_000),
            128
        );
        assert_eq!(
            target_low_period_frames("CABLE Input (VB-Audio Virtual Cable)", 44_100),
            118
        );
        assert_eq!(
            target_low_period_frames("CABLE Input (VB-Audio Virtual Cable)", 96_000),
            256
        );
    }

    #[test]
    fn raw_render_period_selection_prefers_96_on_vbaudio_and_falls_back_to_128() {
        // VB-Audio with RAW mode offering min=96 picks 96 (2.00 ms, exact 480/5).
        assert_eq!(
            select_render_period_frames(
                periods(480, 1, 96, 480),
                "CABLE Input (VB-Audio Virtual Cable)",
                48_000
            ),
            Some(96)
        );
        // VB-Audio offering min=120 picks 120 (2.50 ms, exact 480/4).
        assert_eq!(
            select_render_period_frames(
                periods(480, 1, 120, 480),
                "CABLE Input (VB-Audio Virtual Cable)",
                48_000
            ),
            Some(120)
        );
        // VB-Audio without RAW offering min=128 falls back to 128.
        assert_eq!(
            select_render_period_frames(
                periods(480, 1, 128, 480),
                "CABLE Input (VB-Audio Virtual Cable)",
                48_000
            ),
            Some(128)
        );
        // General hardware prefers 96 (2.00 ms) when offered, matching VB-Audio.
        assert_eq!(
            select_render_period_frames(
                periods(480, 1, 96, 480),
                "Speakers (Realtek Audio)",
                48_000
            ),
            Some(96)
        );
        // General hardware falls back to 120 when min is above 96.
        assert_eq!(
            select_render_period_frames(
                periods(480, 1, 100, 480),
                "Speakers (Realtek Audio)",
                48_000
            ),
            Some(120)
        );
        // General hardware falls back to 160 when min is above 120.
        assert_eq!(
            select_render_period_frames(
                periods(480, 1, 128, 480),
                "Speakers (Realtek Audio)",
                48_000
            ),
            Some(160)
        );
        // General hardware skips 96 if fundamental is 120 and picks 120.
        assert_eq!(
            select_render_period_frames(
                periods(480, 120, 120, 480),
                "Speakers (Realtek Audio)",
                48_000
            ),
            Some(120)
        );
        // General hardware picks 240 when min is 200.
        assert_eq!(
            select_render_period_frames(
                periods(480, 1, 200, 480),
                "Speakers (Realtek Audio)",
                48_000
            ),
            Some(240)
        );
        // Only default offered returns None.
        assert_eq!(
            select_render_period_frames(
                periods(480, 480, 480, 480),
                "CABLE Input (VB-Audio Virtual Cable)",
                48_000
            ),
            None
        );
        assert_eq!(std::mem::size_of::<AudioClientProperties>(), 16);
        assert_eq!(hns_to_us(12_345), 1_234);
        assert_eq!(hns_to_us(-1), 0);
    }

    #[test]
    fn wasapi_render_step_is_rt_clean() {
        let source = include_str!("wasapi_render.rs");
        let region = crate::rt_scan::marked_region(source, "wasapi_render_step");
        crate::rt_scan::assert_rt_clean("wasapi_render.rs:wasapi_render_step", region);
    }

    #[test]
    fn short_period_takes_what_vb_cable_offers() {
        assert_eq!(
            short_period_frames(periods(480, 1, 128, 480), 128),
            Some(128)
        );
    }

    #[test]
    fn short_period_is_refused_when_only_the_default_is_offered() {
        assert_eq!(short_period_frames(periods(480, 480, 480, 480), 128), None);
    }

    #[test]
    fn short_period_rounds_up_to_the_fundamental_and_never_under_the_minimum() {
        assert_eq!(
            short_period_frames(periods(480, 48, 96, 480), 128),
            Some(144)
        );
        assert_eq!(
            short_period_frames(periods(480, 1, 240, 480), 128),
            Some(240)
        );
    }

    #[test]
    fn short_period_that_would_not_beat_the_default_is_refused() {
        assert_eq!(short_period_frames(periods(480, 400, 400, 800), 450), None);
        assert_eq!(short_period_frames(periods(480, 0, 0, 0), 128), None);
    }

    #[test]
    fn only_a_short_period_failure_refuses_the_endpoint() {
        assert!(device_is_gone(AUDCLNT_E_DEVICE_INVALIDATED));
        assert!(device_is_gone(AUDCLNT_E_RESOURCES_INVALIDATED));
        assert!(!device_is_gone(E_FAIL));
    }

    #[test]
    fn a_stream_that_ran_and_then_failed_does_not_refuse_the_endpoint() {
        let failure = |hresult, ran| RunFailure { hresult, ran };
        // The silent-wait E_FAIL after the stream ran, a service restart, a
        // transient buffer error: all retried at the next start.
        assert!(!failure(E_FAIL, true).is_refusal());
        assert!(!failure(AUDCLNT_E_SERVICE_NOT_RUNNING, false).is_refusal());
        assert!(!failure(AUDCLNT_E_SERVICE_NOT_RUNNING, true).is_refusal());
        assert!(!failure(AUDCLNT_E_DEVICE_INVALIDATED, false).is_refusal());
        // A stream that failed before it had run is the endpoint refusing.
        assert!(failure(E_FAIL, false).is_refusal());
    }

    #[test]
    fn a_stream_has_run_after_a_second_of_filled_frames_not_after_one_signal() {
        let mut progress = RunProgress::new(48_000);
        // The engine signalled once and the fill that followed handed over a
        // buffer, or failed and handed over nothing: not a stream that works.
        assert!(!progress.has_run());
        progress.filled(1056);
        assert!(!progress.has_run());
        progress.filled(0);
        assert!(!progress.has_run());
        // The periods add up; the threshold is one second of audio exactly.
        for _ in 0..97 {
            progress.filled(480);
        }
        progress.filled(383);
        assert!(!progress.has_run(), "47 999 frames");
        progress.filled(1);
        assert!(progress.has_run(), "48 000 frames");
        // It stays run.
        progress.filled(0);
        assert!(progress.has_run());
    }

    #[test]
    fn the_second_of_frames_follows_the_stream_rate() {
        for (rate, frames) in [(44_100_u32, 44_100_u32), (48_000, 48_000), (96_000, 96_000)] {
            let mut progress = RunProgress::new(rate);
            progress.filled(frames - 1);
            assert!(!progress.has_run(), "{rate} Hz");
            progress.filled(1);
            assert!(progress.has_run(), "{rate} Hz");
        }
        // A rate of 0 never makes a stream that has run out of nothing.
        let mut unknown = RunProgress::new(0);
        assert!(!unknown.has_run());
        unknown.filled(1);
        assert!(unknown.has_run());
    }

    #[test]
    fn a_null_interface_from_a_successful_call_is_e_pointer() {
        // SAFETY: A null object is rejected before the vtable is read.
        // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
        let owned = unsafe { Com::<UnknownVtbl>::own(0, null_mut()) };
        assert_eq!(owned.err(), Some(E_POINTER));
        // SAFETY: As above.
        // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
        let owned = unsafe { Com::<UnknownVtbl>::own(1, null_mut()) };
        assert_eq!(owned.err(), Some(E_POINTER));
    }

    #[test]
    fn refused_endpoint_keeps_its_first_code() {
        let id = "test-refused-endpoint";
        assert_eq!(refused_code(id), None);
        remember_refused(id, E_FAIL);
        remember_refused(id, E_POINTER);
        assert_eq!(refused_code(id), Some(E_FAIL as u32));
        assert_eq!(refused_code("another-endpoint"), None);
    }

    #[test]
    fn win32_error_becomes_an_hresult() {
        let error = std::io::Error::from_raw_os_error(1552);
        assert_eq!(win32_hresult(&error) as u32, 0x8007_0610);
    }

    fn extensible_format(
        sample_rate: u32,
        channels: u16,
        bits: u16,
        subformat: [u8; 16],
    ) -> Vec<u8> {
        let mut format = vec![0; WAVEFORMATEXTENSIBLE_LEN];
        format[..2].copy_from_slice(&WAVE_FORMAT_EXTENSIBLE.to_le_bytes());
        format[2..4].copy_from_slice(&channels.to_le_bytes());
        format[4..8].copy_from_slice(&sample_rate.to_le_bytes());
        format[12..14].copy_from_slice(&(channels * 4).to_le_bytes());
        format[14..16].copy_from_slice(&bits.to_le_bytes());
        format[16..18].copy_from_slice(&22_u16.to_le_bytes());
        format[24..40].copy_from_slice(&subformat);
        format
    }

    #[test]
    fn mix_format_must_be_float32_at_the_opened_rate_and_channels() {
        let good = extensible_format(48_000, 2, 32, FLOAT_SUBFORMAT);
        assert!(is_float32_mix(&good, 48_000, 2));
        assert!(!is_float32_mix(&good, 44_100, 2));
        assert!(!is_float32_mix(&good, 48_000, 1));
        assert!(!is_float32_mix(
            &extensible_format(48_000, 2, 16, FLOAT_SUBFORMAT),
            48_000,
            2
        ));
        let mut pcm = FLOAT_SUBFORMAT;
        pcm[0] = 1;
        assert!(!is_float32_mix(
            &extensible_format(48_000, 2, 32, pcm),
            48_000,
            2
        ));
    }

    #[test]
    fn mix_format_with_an_unexpected_frame_size_is_refused() {
        let mut format = extensible_format(48_000, 2, 32, FLOAT_SUBFORMAT);
        format[12..14].copy_from_slice(&16_u16.to_le_bytes());
        assert!(!is_float32_mix(&format, 48_000, 2));
    }

    #[test]
    fn mix_format_too_short_to_read_is_refused() {
        assert!(!is_float32_mix(&[0; 4], 48_000, 2));
        let good = extensible_format(48_000, 2, 32, FLOAT_SUBFORMAT);
        assert!(!is_float32_mix(&good[..WAVEFORMATEX_LEN], 48_000, 2));
    }

    #[test]
    fn low_period_timeout_guards_against_concurrent_opens_until_worker_exits() {
        use std::sync::atomic::AtomicUsize;

        static TEST_OUTSTANDING: AtomicBool = AtomicBool::new(false);
        let (release_tx, release_rx) = std::sync::mpsc::channel::<()>();
        let open_calls = Arc::new(AtomicUsize::new(0));

        let make_renderer = || {
            let rb = crate::audio::AudioRingBuffer::new(480);
            let (_producer, consumer) = rb.split();
            OutputRenderer::for_test(consumer)
        };
        let make_failure = || OutputFailure {
            error_count: Arc::new(std::sync::atomic::AtomicU64::new(0)),
            rt_error_code: Arc::new(std::sync::atomic::AtomicU32::new(0)),
            restart_requested: Arc::new(AtomicBool::new(false)),
            low_period_failure_code: Arc::new(std::sync::atomic::AtomicU32::new(0)),
        };

        let calls_first = Arc::clone(&open_calls);
        let first = LowPeriodStream::open_with_guard(
            &TEST_OUTSTANDING,
            Duration::from_millis(40),
            "test-endpoint".to_string(),
            Box::new(move || {
                calls_first.fetch_add(1, Ordering::SeqCst);
                let _ = release_rx.recv();
                Ok(None)
            }),
            Arc::new(AtomicRawMode::new()),
            make_renderer(),
            make_failure(),
        );
        match first {
            Opened::Declined { failure_code, .. } => {
                assert_eq!(failure_code, LOW_PERIOD_OPEN_TIMED_OUT as u32);
            }
            Opened::Running(_) => panic!("blocked open unexpectedly succeeded"),
        }
        assert!(TEST_OUTSTANDING.load(Ordering::Acquire));

        let calls_second = Arc::clone(&open_calls);
        let second = LowPeriodStream::open_with_guard(
            &TEST_OUTSTANDING,
            Duration::from_millis(40),
            "test-endpoint".to_string(),
            Box::new(move || {
                calls_second.fetch_add(1, Ordering::SeqCst);
                Ok(None)
            }),
            Arc::new(AtomicRawMode::new()),
            make_renderer(),
            make_failure(),
        );
        match second {
            Opened::Declined { failure_code, .. } => {
                assert_eq!(failure_code, LOW_PERIOD_OPEN_TIMED_OUT as u32);
            }
            Opened::Running(_) => panic!("guarded second open unexpectedly succeeded"),
        }
        assert_eq!(open_calls.load(Ordering::SeqCst), 1);

        // Unblock the first open and wait for its slot to clear.
        let _ = release_tx.send(());
        let deadline = std::time::Instant::now() + Duration::from_secs(2);
        while TEST_OUTSTANDING.load(Ordering::Acquire) {
            assert!(std::time::Instant::now() < deadline);
            std::thread::sleep(Duration::from_millis(5));
        }

        let calls_third = Arc::clone(&open_calls);
        let third = LowPeriodStream::open_with_guard(
            &TEST_OUTSTANDING,
            Duration::from_millis(200),
            "test-endpoint".to_string(),
            Box::new(move || {
                calls_third.fetch_add(1, Ordering::SeqCst);
                Ok(None)
            }),
            Arc::new(AtomicRawMode::new()),
            make_renderer(),
            make_failure(),
        );
        match third {
            Opened::Declined { failure_code, .. } => assert_eq!(failure_code, 0),
            Opened::Running(_) => panic!("expected Ok(None) decline"),
        }
        assert_eq!(open_calls.load(Ordering::SeqCst), 2);
    }

    #[test]
    fn raw_mode_outcome_classification_and_atomic_reset() {
        use super::super::output::RawModeStatus;

        assert_eq!(
            classify_raw_mode_activate_err(E_NOINTERFACE),
            RawModeOutcome {
                status: RawModeStatus::InterfaceUnavailable,
                hresult: Some(E_NOINTERFACE),
            }
        );
        assert_eq!(
            classify_raw_mode_activate_err(E_FAIL),
            RawModeOutcome::not_requested()
        );

        let accepted = RawModeOutcome::from_set_client_properties(0);
        assert_eq!(accepted.status, RawModeStatus::Accepted);
        assert_eq!(accepted.status.as_str(), "raw_accepted");
        assert_eq!(accepted.hresult, Some(0));
        assert_eq!(accepted.for_declined(), RawModeOutcome::not_requested());

        let rejected = RawModeOutcome::from_set_client_properties(0x8889_000E_u32 as i32);
        assert_eq!(rejected.status, RawModeStatus::RejectedFallback);
        assert_eq!(rejected.status.as_str(), "raw_rejected_fallback");
        assert_eq!(rejected.hresult, Some(0x8889_000E_u32 as i32));
        assert_eq!(rejected.for_declined(), rejected);

        let unavail = RawModeOutcome::interface_unavailable(E_NOINTERFACE);
        assert_eq!(unavail.status.as_str(), "raw_interface_unavailable");
        assert_eq!(unavail.for_declined(), unavail);

        let cell = AtomicRawMode::new();
        assert_eq!(cell.load(), RawModeOutcome::not_requested());
        cell.store(rejected);
        assert_eq!(cell.load(), rejected);
        cell.reset();
        assert_eq!(cell.load(), RawModeOutcome::not_requested());
    }
}
