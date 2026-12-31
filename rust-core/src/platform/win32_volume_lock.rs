//! Off-RT Windows capture-endpoint volume lock ("Gain Guardian").
//!
//! Prevents external apps (browsers/WebRTC, conferencing tools, games) from
//! silently changing the user's Windows microphone gain slider via
//! `IAudioEndpointVolume`, while recording diagnostics whenever an external
//! change is blocked.
//!
//! **OFF-RT ONLY:** Never call anything in this module from audio callbacks,
//! WASAPI render loops, monitor streams, or the DSP thread. All COM activation
//! and endpoint notifications run on a dedicated background thread
//! (`"af-vol-lock"`).
//!
//! Uses direct Win32/COM `extern "system"` FFI with zero extra crates,
//! matching [`crate::platform::win32_sessions`].

use std::collections::VecDeque;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyModule};

use crate::catch_panic;

/// Tolerance around the locked scalar volume (`0.5%`).
pub const VOLUME_TOLERANCE_SCALAR: f32 = 0.005;
/// Anti-spin guard: stop retrying if the driver clamps a restored scalar within
/// `1.5%` of what was just read back after our restore write.
pub const HW_CLAMP_GUARD_SCALAR: f32 = 0.015;
/// Maximum number of automatic restore writes allowed inside any 1-second window.
pub const MAX_RESTORES_PER_SEC: usize = 5;
/// Sliding window length for rate-limiting restore writes, in milliseconds.
pub const RESTORE_RATE_WINDOW_MS: u64 = 1_000;
/// Lower bound for user-configured lock target percentage.
pub const MIN_TARGET_PERCENT: f64 = 1.0;
/// Upper bound for user-configured lock target percentage.
pub const MAX_TARGET_PERCENT: f64 = 100.0;

/// Win32 `GUID` layout matching `guiddef.h`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Guid(pub u32, pub u16, pub u16, pub [u8; 8]);

/// Unique event-context GUID passed to `IAudioEndpointVolume::SetMasterVolumeLevelScalar`
/// so AudioForge ignores its own notifications in `OnNotify`.
pub(crate) const AUDIOFORGE_VOLUME_LOCK_CONTEXT: Guid = Guid(
    0xA4F0_9E21,
    0x7C38,
    0x4B5A,
    [0x9D, 0x16, 0xE2, 0x8F, 0x43, 0xB7, 0x05, 0xC1],
);

/// Win32 `AUDIO_VOLUME_NOTIFICATION_DATA` layout matching `endpointvolume.h`.
#[allow(non_camel_case_types)]
#[cfg_attr(not(any(windows, test)), allow(dead_code))]
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct AUDIO_VOLUME_NOTIFICATION_DATA {
    pub guid_event_context: Guid,
    pub muted: i32,
    pub master_volume: f32,
    pub channels: u32,
    pub channel_volumes: [f32; 1],
}

/// Pure decision outcome for a single observed capture-endpoint volume level.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum VolumeRestoreAction {
    /// Notification originated from AudioForge's own `AUDIOFORGE_VOLUME_LOCK_CONTEXT`.
    IgnoreSameContext,
    /// Observed or target scalar is NaN/infinite.
    IgnoreInvalidInput,
    /// Observed scalar is within [`VOLUME_TOLERANCE_SCALAR`] of target.
    IgnoreWithinTolerance,
    /// Restore skipped because the driver previously clamped the scalar here.
    HardwareClamped,
    /// Restore skipped because [`MAX_RESTORES_PER_SEC`] was reached.
    RateLimited,
    /// External drift detected; write `target_scalar` back with AudioForge's context GUID.
    Restore {
        target_scalar: f32,
        external_percent: f64,
        target_percent: f64,
        message: String,
    },
}

/// Validate and clamp a user-facing target volume percentage into `[1.0, 100.0]`.
pub(crate) fn clamp_target_percent(target_percent: f64) -> Result<f64, String> {
    if !target_percent.is_finite() {
        return Err("target_percent must be a finite number".to_string());
    }
    Ok(target_percent.clamp(MIN_TARGET_PERCENT, MAX_TARGET_PERCENT))
}

/// Convert a validated percentage (`[1.0, 100.0]`) to a COM scalar (`[0.01, 1.0]`).
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn percent_to_scalar(target_percent: f64) -> f32 {
    (target_percent.clamp(MIN_TARGET_PERCENT, MAX_TARGET_PERCENT) / 100.0) as f32
}

/// Convert a COM scalar (`[0.0, 1.0]`) to a finite percentage (`[0.0, 100.0]`).
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn scalar_to_percent(scalar: f32) -> Option<f64> {
    if !scalar.is_finite() {
        return None;
    }
    Some(f64::from(scalar.clamp(0.0, 1.0)) * 100.0)
}

/// Evaluate whether an observed capture-endpoint volume should trigger a restore,
/// including the optional hardware-quantization clamp guard.
pub(crate) fn evaluate_volume_restore_guarded(
    observed_scalar: f32,
    target_scalar: f32,
    event_context: Option<Guid>,
    last_restore_times: &mut VecDeque<u64>,
    now_ms: u64,
    last_clamped_readback: Option<f32>,
) -> VolumeRestoreAction {
    if event_context == Some(AUDIOFORGE_VOLUME_LOCK_CONTEXT) {
        return VolumeRestoreAction::IgnoreSameContext;
    }
    if !observed_scalar.is_finite() || !target_scalar.is_finite() {
        return VolumeRestoreAction::IgnoreInvalidInput;
    }

    let observed = observed_scalar.clamp(0.0, 1.0);
    let min_target = (MIN_TARGET_PERCENT / 100.0) as f32;
    let target = target_scalar.clamp(min_target, 1.0);

    if (observed - target).abs() <= VOLUME_TOLERANCE_SCALAR {
        return VolumeRestoreAction::IgnoreWithinTolerance;
    }

    if let Some(clamped) = last_clamped_readback {
        if clamped.is_finite()
            && (observed - clamped.clamp(0.0, 1.0)).abs() <= HW_CLAMP_GUARD_SCALAR
        {
            return VolumeRestoreAction::HardwareClamped;
        }
    }

    // Prune timestamps outside the 1-second window (and any future timestamps
    // if a synthetic caller clock ever moves backwards).
    last_restore_times
        .retain(|&ts| ts <= now_ms && now_ms.saturating_sub(ts) < RESTORE_RATE_WINDOW_MS);

    if last_restore_times.len() >= MAX_RESTORES_PER_SEC {
        return VolumeRestoreAction::RateLimited;
    }

    last_restore_times.push_back(now_ms);
    let external_percent = (f64::from(observed) * 100.0).round();
    let target_percent = (f64::from(target) * 100.0).round();
    let message = format!(
        "Restored mic volume to {target_percent:.0}% after external change from {external_percent:.0}%"
    );
    VolumeRestoreAction::Restore {
        target_scalar: target,
        external_percent,
        target_percent,
        message,
    }
}

/// Evaluate whether an observed capture-endpoint volume should trigger a restore.
///
/// Convenience wrapper around [`evaluate_volume_restore_guarded`] with no prior
/// hardware-clamp readback recorded.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn evaluate_volume_restore(
    observed_scalar: f32,
    target_scalar: f32,
    event_context: Option<Guid>,
    last_restore_times: &mut VecDeque<u64>,
    now_ms: u64,
) -> VolumeRestoreAction {
    evaluate_volume_restore_guarded(
        observed_scalar,
        target_scalar,
        event_context,
        last_restore_times,
        now_ms,
        None,
    )
}

/// Point-in-time diagnostic snapshot exposed via [`MicVolumeLock::snapshot`].
#[derive(Debug, Clone, PartialEq)]
pub struct VolumeLockSnapshot {
    pub active: bool,
    pub target_percent: f64,
    pub current_percent: Option<f64>,
    pub restore_count: u64,
    pub last_external_percent: Option<f64>,
    pub last_message: Option<String>,
    pub last_error: Option<String>,
}

impl Default for VolumeLockSnapshot {
    fn default() -> Self {
        Self {
            active: false,
            target_percent: MAX_TARGET_PERCENT,
            current_percent: None,
            restore_count: 0,
            last_external_percent: None,
            last_message: None,
            last_error: None,
        }
    }
}

fn snapshot_to_pydict<'py>(
    py: Python<'py>,
    snap: &VolumeLockSnapshot,
) -> PyResult<Bound<'py, PyDict>> {
    let dict = PyDict::new(py);
    dict.set_item("active", snap.active)?;
    dict.set_item("target_percent", snap.target_percent)?;
    dict.set_item("current_percent", snap.current_percent)?;
    dict.set_item("restore_count", snap.restore_count)?;
    dict.set_item("last_external_percent", snap.last_external_percent)?;
    dict.set_item("last_message", snap.last_message.as_deref())?;
    dict.set_item("last_error", snap.last_error.as_deref())?;
    Ok(dict)
}

/// Read the current Windows capture-endpoint master volume in `[0.0, 100.0]`.
///
/// Returns `Ok(None)` on non-Windows platforms or when the endpoint cannot be read.
pub fn read_mic_volume_percent_core(device_name_hint: Option<&str>) -> Option<f64> {
    #[cfg(windows)]
    {
        win32_impl::read_mic_volume_percent(device_name_hint)
    }
    #[cfg(not(windows))]
    {
        let _ = device_name_hint;
        None
    }
}

/// Read the current Windows capture-endpoint master volume percentage.
///
/// **OFF-RT ONLY:** performs COM activation on Windows.
#[pyfunction]
#[pyo3(signature = (device_name_hint = None))]
pub fn read_mic_volume_percent(device_name_hint: Option<String>) -> PyResult<Option<f64>> {
    catch_panic(|| Ok(read_mic_volume_percent_core(device_name_hint.as_deref())))
}

/// Off-RT Windows capture-endpoint volume lock controller.
///
/// On non-Windows platforms every method is a safe no-op with the same API.
#[pyclass(name = "MicVolumeLock")]
pub struct MicVolumeLock {
    #[cfg(windows)]
    inner: win32_impl::VolumeLockController,
    #[cfg(not(windows))]
    inner: noop_impl::VolumeLockController,
}

impl Default for MicVolumeLock {
    fn default() -> Self {
        Self::new_core()
    }
}

impl MicVolumeLock {
    /// Construct an inactive volume-lock controller.
    pub fn new_core() -> Self {
        Self {
            #[cfg(windows)]
            inner: win32_impl::VolumeLockController::new(),
            #[cfg(not(windows))]
            inner: noop_impl::VolumeLockController::new(),
        }
    }

    /// Start watching and locking the specified capture endpoint.
    ///
    /// Never mutates the endpoint until explicitly started. Returns `Ok(true)`
    /// when the background watcher is active, or `Ok(false)` if unavailable.
    pub fn start_core(
        &self,
        device_name_hint: Option<&str>,
        target_percent: f64,
    ) -> Result<bool, String> {
        let clamped = clamp_target_percent(target_percent)?;
        Ok(self.inner.start(device_name_hint, clamped))
    }

    /// Update the locked target percentage without restarting the watcher.
    pub fn set_target_percent_core(&self, target_percent: f64) -> Result<(), String> {
        let clamped = clamp_target_percent(target_percent)?;
        self.inner.set_target_percent(clamped);
        Ok(())
    }

    /// Stop watching and release the background thread and COM references.
    pub fn stop_core(&self) {
        self.inner.stop();
    }

    /// Return whether the background volume-lock watcher is currently active.
    pub fn is_active_core(&self) -> bool {
        self.inner.is_active()
    }

    /// Return a diagnostic snapshot of the controller state.
    pub fn snapshot_core(&self) -> VolumeLockSnapshot {
        self.inner.snapshot()
    }

    /// Clear restore counters, last external level, last message, and last error.
    pub fn reset_counters_core(&self) {
        self.inner.reset_counters();
    }
}

impl Drop for MicVolumeLock {
    fn drop(&mut self) {
        self.stop_core();
    }
}

#[pymethods]
impl MicVolumeLock {
    #[new]
    pub fn new() -> PyResult<Self> {
        catch_panic(|| Ok(Self::new_core()))
    }

    #[pyo3(signature = (device_name_hint = None, target_percent = 100.0))]
    pub fn start(&self, device_name_hint: Option<String>, target_percent: f64) -> PyResult<bool> {
        catch_panic(|| {
            self.start_core(device_name_hint.as_deref(), target_percent)
                .map_err(PyValueError::new_err)
        })
    }

    pub fn set_target_percent(&self, target_percent: f64) -> PyResult<()> {
        catch_panic(|| {
            self.set_target_percent_core(target_percent)
                .map_err(PyValueError::new_err)
        })
    }

    pub fn stop(&self) -> PyResult<()> {
        catch_panic(|| {
            self.stop_core();
            Ok(())
        })
    }

    pub fn is_active(&self) -> PyResult<bool> {
        catch_panic(|| Ok(self.is_active_core()))
    }

    pub fn snapshot<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        catch_panic(|| {
            let snap = self.snapshot_core();
            snapshot_to_pydict(py, &snap)
        })
    }

    pub fn reset_counters(&self) -> PyResult<()> {
        catch_panic(|| {
            self.reset_counters_core();
            Ok(())
        })
    }
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<MicVolumeLock>()?;
    m.add_function(wrap_pyfunction!(read_mic_volume_percent, m)?)?;
    Ok(())
}

#[cfg(not(windows))]
mod noop_impl {
    use super::VolumeLockSnapshot;
    use std::sync::Mutex;

    pub(super) struct VolumeLockController {
        state: Mutex<VolumeLockSnapshot>,
    }

    impl VolumeLockController {
        pub(super) fn new() -> Self {
            Self {
                state: Mutex::new(VolumeLockSnapshot::default()),
            }
        }

        pub(super) fn start(&self, _device_name_hint: Option<&str>, target_percent: f64) -> bool {
            if let Ok(mut state) = self.state.lock() {
                state.active = false;
                state.target_percent = target_percent;
                state.last_error = Some("Mic volume lock is only supported on Windows".to_string());
            }
            false
        }

        pub(super) fn set_target_percent(&self, target_percent: f64) {
            if let Ok(mut state) = self.state.lock() {
                state.target_percent = target_percent;
            }
        }

        pub(super) fn stop(&self) {
            if let Ok(mut state) = self.state.lock() {
                state.active = false;
            }
        }

        pub(super) fn is_active(&self) -> bool {
            false
        }

        pub(super) fn snapshot(&self) -> VolumeLockSnapshot {
            self.state
                .lock()
                .map(|s| s.clone())
                .unwrap_or_else(|e| e.into_inner().clone())
        }

        pub(super) fn reset_counters(&self) {
            if let Ok(mut state) = self.state.lock() {
                state.restore_count = 0;
                state.last_external_percent = None;
                state.last_message = None;
                state.last_error = None;
            }
        }
    }
}

#[cfg(windows)]
mod win32_impl {
    use super::{
        evaluate_volume_restore_guarded, percent_to_scalar, scalar_to_percent, Guid,
        VolumeLockSnapshot, VolumeRestoreAction, AUDIOFORGE_VOLUME_LOCK_CONTEXT,
        AUDIO_VOLUME_NOTIFICATION_DATA, VOLUME_TOLERANCE_SCALAR,
    };
    use std::collections::VecDeque;
    use std::ffi::c_void;
    use std::os::windows::ffi::OsStringExt;
    use std::ptr::{null, null_mut};
    use std::sync::atomic::{AtomicU32, Ordering};
    use std::sync::{Arc, Condvar, Mutex};
    use std::thread::{self, JoinHandle};
    use std::time::{Duration, Instant};

    type Hresult = i32;

    #[repr(C)]
    struct PropertyKey {
        fmtid: Guid,
        pid: u32,
    }

    /// Win32 `PROPVARIANT` layout (16 bytes on x86, 24 bytes on x64).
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

    const S_OK: Hresult = 0;
    const E_NOINTERFACE: Hresult = 0x8000_4002_u32 as Hresult;
    const COINIT_MULTITHREADED: u32 = 0;
    const RPC_E_CHANGED_MODE: Hresult = 0x8001_0106_u32 as Hresult;
    const CLSCTX_ALL: u32 = 23;
    const STGM_READ: u32 = 0;
    const VT_LPWSTR: u16 = 31;
    const MAX_WIDE_LEN: usize = 32_768;

    const E_CAPTURE: i32 = 1;
    const E_CONSOLE: i32 = 0;
    const DEVICE_STATE_ACTIVE: u32 = 0x0000_0001;

    const WATCHER_POLL_INTERVAL: Duration = Duration::from_secs(2);
    const STARTUP_WAIT_TIMEOUT: Duration = Duration::from_secs(2);

    // unknwn.h
    const IID_IUNKNOWN: Guid = Guid(
        0x0000_0000,
        0x0000,
        0x0000,
        [0xC0, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x46],
    );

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

    // endpointvolume.h
    const IID_IAUDIO_ENDPOINT_VOLUME: Guid = Guid(
        0x5CDF_2C82,
        0x841E,
        0x4546,
        [0x97, 0x22, 0x0C, 0xF7, 0x40, 0x78, 0x22, 0x9A],
    );
    const IID_IAUDIO_ENDPOINT_VOLUME_CALLBACK: Guid = Guid(
        0x6578_04FA,
        0xD6AD,
        0x4496,
        [0x8A, 0x60, 0x35, 0x27, 0x52, 0xAF, 0x4F, 0x89],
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
        fn CoInitializeEx(pv_reserved: *const c_void, dw_co_init: u32) -> Hresult;
        fn CoUninitialize();
        fn CoCreateInstance(
            rclsid: *const Guid,
            p_unk_outer: *mut c_void,
            dw_cls_context: u32,
            riid: *const Guid,
            ppv: *mut *mut c_void,
        ) -> Hresult;
        fn PropVariantClear(pvar: *mut PropVariant) -> Hresult;
    }

    // Verified against Windows SDK 10.0.26100.0 headers:
    // IUnknownVtbl: 3 slots (0..=2)
    #[repr(C)]
    struct IUnknownVtbl {
        query_interface:
            unsafe extern "system" fn(*mut c_void, *const Guid, *mut *mut c_void) -> Hresult,
        add_ref: unsafe extern "system" fn(*mut c_void) -> u32,
        release: unsafe extern "system" fn(*mut c_void) -> u32,
    }

    // mmdeviceapi.h IMMDeviceEnumeratorVtbl: 8 slots (0..=7)
    #[repr(C)]
    struct IMMDeviceEnumeratorVtbl {
        base: IUnknownVtbl,
        enum_audio_endpoints:
            unsafe extern "system" fn(*mut c_void, i32, u32, *mut *mut c_void) -> Hresult,
        get_default_audio_endpoint:
            unsafe extern "system" fn(*mut c_void, i32, i32, *mut *mut c_void) -> Hresult,
        _get_device: *const c_void,
        _register_endpoint_notification_callback: *const c_void,
        _unregister_endpoint_notification_callback: *const c_void,
    }

    // mmdeviceapi.h IMMDeviceCollectionVtbl: 5 slots (0..=4)
    #[repr(C)]
    struct IMMDeviceCollectionVtbl {
        base: IUnknownVtbl,
        get_count: unsafe extern "system" fn(*mut c_void, *mut u32) -> Hresult,
        item: unsafe extern "system" fn(*mut c_void, u32, *mut *mut c_void) -> Hresult,
    }

    // mmdeviceapi.h IMMDeviceVtbl: 7 slots (0..=6)
    #[repr(C)]
    struct IMMDeviceVtbl {
        base: IUnknownVtbl,
        activate: unsafe extern "system" fn(
            *mut c_void,
            *const Guid,
            u32,
            *const c_void,
            *mut *mut c_void,
        ) -> Hresult,
        open_property_store:
            unsafe extern "system" fn(*mut c_void, u32, *mut *mut c_void) -> Hresult,
        _get_id: *const c_void,
        _get_state: *const c_void,
    }

    // propsys.h IPropertyStoreVtbl: 8 slots (0..=7)
    #[repr(C)]
    struct IPropertyStoreVtbl {
        base: IUnknownVtbl,
        _get_count: *const c_void,
        _get_at: *const c_void,
        get_value:
            unsafe extern "system" fn(*mut c_void, *const PropertyKey, *mut PropVariant) -> Hresult,
        _set_value: *const c_void,
        _commit: *const c_void,
    }

    // endpointvolume.h IAudioEndpointVolumeCallbackVtbl: 4 slots (0..=3)
    // 0: QueryInterface, 1: AddRef, 2: Release, 3: OnNotify
    #[repr(C)]
    struct IAudioEndpointVolumeCallbackVtbl {
        base: IUnknownVtbl,
        on_notify:
            unsafe extern "system" fn(*mut c_void, *mut AUDIO_VOLUME_NOTIFICATION_DATA) -> Hresult,
    }

    // endpointvolume.h IAudioEndpointVolumeVtbl: 21 slots (0..=20)
    // 0..=2: IUnknown
    // 3: RegisterControlChangeNotify
    // 4: UnregisterControlChangeNotify
    // 5: GetChannelCount
    // 6: SetMasterVolumeLevel
    // 7: SetMasterVolumeLevelScalar
    // 8: GetMasterVolumeLevel
    // 9: GetMasterVolumeLevelScalar
    // 10: SetChannelVolumeLevel
    // 11: SetChannelVolumeLevelScalar
    // 12: GetChannelVolumeLevel
    // 13: GetChannelVolumeLevelScalar
    // 14: SetMute
    // 15: GetMute
    // 16: GetVolumeStepInfo
    // 17: VolumeStepUp
    // 18: VolumeStepDown
    // 19: QueryHardwareSupport
    // 20: GetVolumeRange
    #[repr(C)]
    struct IAudioEndpointVolumeVtbl {
        base: IUnknownVtbl,
        register_control_change_notify:
            unsafe extern "system" fn(*mut c_void, *mut c_void) -> Hresult,
        unregister_control_change_notify:
            unsafe extern "system" fn(*mut c_void, *mut c_void) -> Hresult,
        _get_channel_count: *const c_void,
        _set_master_volume_level: *const c_void,
        set_master_volume_level_scalar:
            unsafe extern "system" fn(*mut c_void, f32, *const Guid) -> Hresult,
        _get_master_volume_level: *const c_void,
        get_master_volume_level_scalar: unsafe extern "system" fn(*mut c_void, *mut f32) -> Hresult,
        _set_channel_volume_level: *const c_void,
        _set_channel_volume_level_scalar: *const c_void,
        _get_channel_volume_level: *const c_void,
        _get_channel_volume_level_scalar: *const c_void,
        _set_mute: *const c_void,
        _get_mute: *const c_void,
        _get_volume_step_info: *const c_void,
        _volume_step_up: *const c_void,
        _volume_step_down: *const c_void,
        _query_hardware_support: *const c_void,
        _get_volume_range: *const c_void,
    }

    struct ComGuard {
        uninitialize: bool,
    }

    impl ComGuard {
        fn enter_mta() -> Result<Self, String> {
            // SAFETY: Initializes COM MTA on the calling off-RT thread.
            // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
            let hr = unsafe { CoInitializeEx(null(), COINIT_MULTITHREADED) };
            if hr >= 0 {
                Ok(Self { uninitialize: true })
            } else if hr == RPC_E_CHANGED_MODE {
                // Caller already initialized COM with STA; do not pair with CoUninitialize.
                Ok(Self {
                    uninitialize: false,
                })
            } else {
                Err(hresult_msg(hr, "CoInitializeEx"))
            }
        }
    }

    impl Drop for ComGuard {
        fn drop(&mut self) {
            if self.uninitialize {
                // SAFETY: Paired with a successful CoInitializeEx on this thread.
                // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
                unsafe { CoUninitialize() };
            }
        }
    }

    struct ComPtr(*mut c_void);

    impl ComPtr {
        fn vtbl<T>(&self) -> &T {
            // SAFETY: Non-null COM interface pointers start with a pointer to a static vtable.
            // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
            unsafe { &*(*(self.0 as *const *const T)) }
        }
    }

    impl Drop for ComPtr {
        fn drop(&mut self) {
            if !self.0.is_null() {
                let vtbl = self.vtbl::<IUnknownVtbl>();
                // SAFETY: Releases the single owned COM reference.
                // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
                unsafe { (vtbl.release)(self.0) };
            }
        }
    }

    fn hresult_msg(hr: Hresult, context: &str) -> String {
        format!("{context} failed (HRESULT 0x{:08X})", hr as u32)
    }

    fn from_wide_ptr(ptr: *const u16) -> String {
        if ptr.is_null() {
            return String::new();
        }
        let mut len = 0_usize;
        // SAFETY: Caller passes a NUL-terminated UTF-16 string from a Win32/COM API.
        // Length is bounded to prevent unbounded scanning on malformed data.
        // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
        unsafe {
            while len < MAX_WIDE_LEN && *ptr.add(len) != 0 {
                len += 1;
            }
            let slice = std::slice::from_raw_parts(ptr, len);
            std::ffi::OsString::from_wide(slice)
                .to_string_lossy()
                .into_owned()
        }
    }

    fn device_friendly_name(device: &ComPtr) -> Option<String> {
        let mut raw_store: *mut c_void = null_mut();
        let dev_vtbl = device.vtbl::<IMMDeviceVtbl>();
        // SAFETY: Read-only property store query on a valid IMMDevice.
        // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
        let hr = unsafe { (dev_vtbl.open_property_store)(device.0, STGM_READ, &mut raw_store) };
        if hr < 0 || raw_store.is_null() {
            return None;
        }
        let store = ComPtr(raw_store);
        let store_vtbl = store.vtbl::<IPropertyStoreVtbl>();
        let mut prop = OwnedPropVariant(PropVariant::zeroed());
        // SAFETY: Valid IPropertyStore pointer, static key, and writable PROPVARIANT.
        // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
        let hr =
            unsafe { (store_vtbl.get_value)(store.0, &PKEY_DEVICE_FRIENDLY_NAME, &mut prop.0) };
        if hr < 0 || prop.0.vt != VT_LPWSTR || prop.0.ptr_val.is_null() {
            return None;
        }
        Some(from_wide_ptr(prop.0.ptr_val))
    }

    fn resolve_capture_endpoint_volume(device_name_hint: Option<&str>) -> Result<ComPtr, String> {
        let mut raw_enum: *mut c_void = null_mut();
        // SAFETY: Standard in-proc MMDeviceEnumerator COM object.
        // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
        let hr = unsafe {
            CoCreateInstance(
                &CLSID_MM_DEVICE_ENUMERATOR,
                null_mut(),
                CLSCTX_ALL,
                &IID_MM_DEVICE_ENUMERATOR,
                &mut raw_enum,
            )
        };
        if hr < 0 || raw_enum.is_null() {
            return Err(hresult_msg(hr, "CoCreateInstance(MMDeviceEnumerator)"));
        }
        let enumerator = ComPtr(raw_enum);
        let enum_vtbl = enumerator.vtbl::<IMMDeviceEnumeratorVtbl>();

        let needle = device_name_hint.map(str::trim).filter(|s| !s.is_empty());

        let device = if let Some(sub) = needle {
            let lower_sub = sub.to_ascii_lowercase();
            let mut raw_col: *mut c_void = null_mut();
            // SAFETY: Enumerates active capture endpoints on a valid IMMDeviceEnumerator.
            // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
            let hr = unsafe {
                (enum_vtbl.enum_audio_endpoints)(
                    enumerator.0,
                    E_CAPTURE,
                    DEVICE_STATE_ACTIVE,
                    &mut raw_col,
                )
            };
            if hr < 0 || raw_col.is_null() {
                return Err(hresult_msg(hr, "IMMDeviceEnumerator::EnumAudioEndpoints"));
            }
            let collection = ComPtr(raw_col);
            let col_vtbl = collection.vtbl::<IMMDeviceCollectionVtbl>();
            let mut count = 0_u32;
            // SAFETY: Valid IMMDeviceCollection pointer and writable count slot.
            // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
            let hr = unsafe { (col_vtbl.get_count)(collection.0, &mut count) };
            if hr < 0 {
                return Err(hresult_msg(hr, "IMMDeviceCollection::GetCount"));
            }

            let mut exact_match: Option<ComPtr> = None;
            let mut substring_match: Option<ComPtr> = None;
            for index in 0..count {
                let mut raw_dev: *mut c_void = null_mut();
                // SAFETY: Valid collection pointer and index within `0..count`.
                // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
                let hr = unsafe { (col_vtbl.item)(collection.0, index, &mut raw_dev) };
                if hr < 0 || raw_dev.is_null() {
                    continue;
                }
                let dev = ComPtr(raw_dev);
                let Some(friendly) = device_friendly_name(&dev) else {
                    continue;
                };
                let lower_friendly = friendly.to_ascii_lowercase();
                if lower_friendly == lower_sub {
                    exact_match = Some(dev);
                    break;
                }
                if substring_match.is_none() && lower_friendly.contains(&lower_sub) {
                    substring_match = Some(dev);
                }
            }
            exact_match
                .or(substring_match)
                .ok_or_else(|| format!("Capture device not found: {sub}"))?
        } else {
            let mut raw_dev: *mut c_void = null_mut();
            // SAFETY: Requests the default console capture endpoint.
            // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
            let hr = unsafe {
                (enum_vtbl.get_default_audio_endpoint)(
                    enumerator.0,
                    E_CAPTURE,
                    E_CONSOLE,
                    &mut raw_dev,
                )
            };
            if hr < 0 || raw_dev.is_null() {
                return Err(hresult_msg(
                    hr,
                    "IMMDeviceEnumerator::GetDefaultAudioEndpoint",
                ));
            }
            ComPtr(raw_dev)
        };

        let mut raw_vol: *mut c_void = null_mut();
        let dev_vtbl = device.vtbl::<IMMDeviceVtbl>();
        // SAFETY: Activates IAudioEndpointVolume on a valid IMMDevice.
        // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
        let hr = unsafe {
            (dev_vtbl.activate)(
                device.0,
                &IID_IAUDIO_ENDPOINT_VOLUME,
                CLSCTX_ALL,
                null(),
                &mut raw_vol,
            )
        };
        if hr < 0 || raw_vol.is_null() {
            return Err(hresult_msg(hr, "IMMDevice::Activate(IAudioEndpointVolume)"));
        }
        Ok(ComPtr(raw_vol))
    }

    fn get_master_volume_scalar(volume: &ComPtr) -> Result<f32, Hresult> {
        let mut level = 0.0_f32;
        let vtbl = volume.vtbl::<IAudioEndpointVolumeVtbl>();
        // SAFETY: Valid IAudioEndpointVolume pointer and writable float output slot.
        // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
        let hr = unsafe { (vtbl.get_master_volume_level_scalar)(volume.0, &mut level) };
        if hr < 0 {
            Err(hr)
        } else {
            Ok(level)
        }
    }

    fn set_master_volume_scalar(volume: &ComPtr, scalar: f32) -> Result<(), Hresult> {
        let vtbl = volume.vtbl::<IAudioEndpointVolumeVtbl>();
        // SAFETY: Valid IAudioEndpointVolume pointer and static event-context GUID.
        // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
        let hr = unsafe {
            (vtbl.set_master_volume_level_scalar)(
                volume.0,
                scalar.clamp(0.0, 1.0),
                &AUDIOFORGE_VOLUME_LOCK_CONTEXT,
            )
        };
        if hr < 0 {
            Err(hr)
        } else {
            Ok(())
        }
    }

    pub(super) fn read_mic_volume_percent(device_name_hint: Option<&str>) -> Option<f64> {
        let _com = ComGuard::enter_mta().ok()?;
        let volume = resolve_capture_endpoint_volume(device_name_hint).ok()?;
        let scalar = get_master_volume_scalar(&volume).ok()?;
        scalar_to_percent(scalar)
    }

    #[derive(Debug, Clone, Copy)]
    struct PendingVolumeEvent {
        event_context: Guid,
        master_volume: f32,
    }

    struct SharedState {
        stop_requested: bool,
        init_done: bool,
        target_dirty: bool,
        pending_event: Option<PendingVolumeEvent>,
        snapshot: VolumeLockSnapshot,
    }

    struct SharedWatcher {
        mutex: Mutex<SharedState>,
        condvar: Condvar,
    }

    impl SharedWatcher {
        fn new() -> Self {
            Self {
                mutex: Mutex::new(SharedState {
                    stop_requested: false,
                    init_done: false,
                    target_dirty: false,
                    pending_event: None,
                    snapshot: VolumeLockSnapshot::default(),
                }),
                condvar: Condvar::new(),
            }
        }
    }

    #[repr(C)]
    struct VolumeCallback {
        lp_vtbl: *const IAudioEndpointVolumeCallbackVtbl,
        ref_count: AtomicU32,
        shared: Arc<SharedWatcher>,
    }

    static VOLUME_CALLBACK_VTBL: IAudioEndpointVolumeCallbackVtbl =
        IAudioEndpointVolumeCallbackVtbl {
            base: IUnknownVtbl {
                query_interface: callback_query_interface,
                add_ref: callback_add_ref,
                release: callback_release,
            },
            on_notify: callback_on_notify,
        };

    unsafe extern "system" fn callback_query_interface(
        this: *mut c_void,
        riid: *const Guid,
        ppv_object: *mut *mut c_void,
    ) -> Hresult {
        if ppv_object.is_null() {
            return E_NOINTERFACE;
        }
        // SAFETY: Checked non-null output pointer above.
        // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
        *ppv_object = null_mut();
        if this.is_null() || riid.is_null() {
            return E_NOINTERFACE;
        }
        // SAFETY: Caller passes a valid COM IID pointer.
        // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
        let iid = *riid;
        if iid == IID_IUNKNOWN || iid == IID_IAUDIO_ENDPOINT_VOLUME_CALLBACK {
            *ppv_object = this;
            callback_add_ref(this);
            S_OK
        } else {
            E_NOINTERFACE
        }
    }

    unsafe extern "system" fn callback_add_ref(this: *mut c_void) -> u32 {
        if this.is_null() {
            return 0;
        }
        // SAFETY: `this` points to a heap-allocated `VolumeCallback` kept alive while ref_count > 0.
        // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
        let cb = &*(this as *const VolumeCallback);
        cb.ref_count.fetch_add(1, Ordering::Relaxed) + 1
    }

    unsafe extern "system" fn callback_release(this: *mut c_void) -> u32 {
        if this.is_null() {
            return 0;
        }
        // SAFETY: `this` points to a heap-allocated `VolumeCallback` allocated via `Box::into_raw`.
        // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
        let prev = (*(this as *const VolumeCallback))
            .ref_count
            .fetch_sub(1, Ordering::AcqRel);
        if prev == 1 {
            // SAFETY: Last COM reference dropped; reclaim the Box once.
            // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
            drop(Box::from_raw(this as *mut VolumeCallback));
        }
        prev.saturating_sub(1)
    }

    unsafe extern "system" fn callback_on_notify(
        this: *mut c_void,
        p_notify: *mut AUDIO_VOLUME_NOTIFICATION_DATA,
    ) -> Hresult {
        // Never allow a Rust panic to unwind across the COM ABI boundary.
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            if this.is_null() || p_notify.is_null() {
                return;
            }
            // SAFETY: Core Audio passes a valid `AUDIO_VOLUME_NOTIFICATION_DATA` pointer for the
            // duration of `OnNotify`. We copy the plain scalar fields and never call COM back here.
            // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
            let notify = *p_notify;
            if notify.guid_event_context == AUDIOFORGE_VOLUME_LOCK_CONTEXT {
                return;
            }
            // SAFETY: `this` is valid for the duration of the registered callback invocation.
            // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
            let cb = &*(this as *const VolumeCallback);
            // The watcher thread never holds `shared.mutex` while calling COM APIs,
            // so locking briefly here cannot deadlock AudioSrv or the watcher.
            if let Ok(mut state) = cb.shared.mutex.lock() {
                state.pending_event = Some(PendingVolumeEvent {
                    event_context: notify.guid_event_context,
                    master_volume: notify.master_volume,
                });
                cb.shared.condvar.notify_one();
            }
        }));
        S_OK
    }

    struct CallbackRegistration {
        callback: ComPtr,
        volume: ComPtr,
        registered: bool,
    }

    impl Drop for CallbackRegistration {
        fn drop(&mut self) {
            if self.registered {
                let vtbl = self.volume.vtbl::<IAudioEndpointVolumeVtbl>();
                // SAFETY: Paired with a successful `RegisterControlChangeNotify`.
                // `callback` stays alive until after this returns.
                // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
                unsafe {
                    (vtbl.unregister_control_change_notify)(self.volume.0, self.callback.0);
                }
                self.registered = false;
            }
        }
    }

    fn apply_restore_if_needed(
        volume: &ComPtr,
        shared: &SharedWatcher,
        observed_scalar: f32,
        event_context: Option<Guid>,
        restore_times: &mut VecDeque<u64>,
        start_instant: Instant,
        last_clamped_readback: &mut Option<f32>,
    ) {
        let target_percent = match shared.mutex.lock() {
            Ok(state) => state.snapshot.target_percent,
            Err(e) => e.into_inner().snapshot.target_percent,
        };
        let target_scalar = percent_to_scalar(target_percent);
        let now_ms = start_instant.elapsed().as_millis() as u64;

        let action = evaluate_volume_restore_guarded(
            observed_scalar,
            target_scalar,
            event_context,
            restore_times,
            now_ms,
            *last_clamped_readback,
        );

        match action {
            VolumeRestoreAction::Restore {
                target_scalar,
                external_percent,
                target_percent,
                message,
            } => match set_master_volume_scalar(volume, target_scalar) {
                Ok(()) => {
                    let readback = get_master_volume_scalar(volume).ok();
                    if let Some(actual) = readback {
                        if actual.is_finite()
                            && (actual.clamp(0.0, 1.0) - target_scalar).abs()
                                > VOLUME_TOLERANCE_SCALAR
                        {
                            *last_clamped_readback = Some(actual.clamp(0.0, 1.0));
                        } else {
                            *last_clamped_readback = None;
                        }
                    }
                    let current_percent = readback
                        .and_then(scalar_to_percent)
                        .or(Some(target_percent));
                    if let Ok(mut state) = shared.mutex.lock() {
                        state.snapshot.current_percent = current_percent;
                        state.snapshot.restore_count =
                            state.snapshot.restore_count.saturating_add(1);
                        state.snapshot.last_external_percent = Some(external_percent);
                        state.snapshot.last_message = Some(message);
                        state.snapshot.last_error = None;
                    }
                }
                Err(hr) => {
                    if let Ok(mut state) = shared.mutex.lock() {
                        state.snapshot.last_error = Some(hresult_msg(
                            hr,
                            "IAudioEndpointVolume::SetMasterVolumeLevelScalar",
                        ));
                    }
                }
            },
            VolumeRestoreAction::HardwareClamped => {
                if let Ok(mut state) = shared.mutex.lock() {
                    if state.snapshot.last_message.is_none() {
                        state.snapshot.last_message = Some(
                            "Stopped retrying mic volume restore: driver clamped level".to_string(),
                        );
                    }
                }
            }
            VolumeRestoreAction::IgnoreSameContext
            | VolumeRestoreAction::IgnoreInvalidInput
            | VolumeRestoreAction::IgnoreWithinTolerance
            | VolumeRestoreAction::RateLimited => {}
        }
    }

    fn run_watcher(device_name_hint: Option<String>, shared: Arc<SharedWatcher>) {
        let _com = match ComGuard::enter_mta() {
            Ok(guard) => guard,
            Err(err) => {
                if let Ok(mut state) = shared.mutex.lock() {
                    state.snapshot.active = false;
                    state.snapshot.last_error = Some(err);
                    state.init_done = true;
                    shared.condvar.notify_all();
                }
                return;
            }
        };

        let volume = match resolve_capture_endpoint_volume(device_name_hint.as_deref()) {
            Ok(vol) => vol,
            Err(err) => {
                if let Ok(mut state) = shared.mutex.lock() {
                    state.snapshot.active = false;
                    state.snapshot.last_error = Some(err);
                    state.init_done = true;
                    shared.condvar.notify_all();
                }
                return;
            }
        };

        let cb_raw = Box::into_raw(Box::new(VolumeCallback {
            lp_vtbl: &VOLUME_CALLBACK_VTBL,
            ref_count: AtomicU32::new(1),
            shared: Arc::clone(&shared),
        }));
        let callback = ComPtr(cb_raw.cast());

        let vol_vtbl = volume.vtbl::<IAudioEndpointVolumeVtbl>();
        // SAFETY: Valid IAudioEndpointVolume and valid ref-counted VolumeCallback COM pointer.
        // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
        let hr = unsafe { (vol_vtbl.register_control_change_notify)(volume.0, callback.0) };
        if hr < 0 {
            if let Ok(mut state) = shared.mutex.lock() {
                state.snapshot.active = false;
                state.snapshot.last_error = Some(hresult_msg(
                    hr,
                    "IAudioEndpointVolume::RegisterControlChangeNotify",
                ));
                state.init_done = true;
                shared.condvar.notify_all();
            }
            return;
        }

        let reg = CallbackRegistration {
            volume,
            callback,
            registered: true,
        };

        let start_instant = Instant::now();
        let mut restore_times: VecDeque<u64> = VecDeque::new();
        let mut last_clamped_readback: Option<f32> = None;

        // Read initial scalar and enforce target once before signalling startup complete.
        match get_master_volume_scalar(&reg.volume) {
            Ok(scalar) => {
                if let Ok(mut state) = shared.mutex.lock() {
                    state.snapshot.active = true;
                    state.snapshot.current_percent = scalar_to_percent(scalar);
                    state.snapshot.last_error = None;
                }
                apply_restore_if_needed(
                    &reg.volume,
                    &shared,
                    scalar,
                    None,
                    &mut restore_times,
                    start_instant,
                    &mut last_clamped_readback,
                );
                if let Ok(mut state) = shared.mutex.lock() {
                    state.init_done = true;
                    shared.condvar.notify_all();
                }
            }
            Err(hr) => {
                if let Ok(mut state) = shared.mutex.lock() {
                    state.snapshot.active = false;
                    state.snapshot.last_error = Some(hresult_msg(
                        hr,
                        "IAudioEndpointVolume::GetMasterVolumeLevelScalar",
                    ));
                    state.init_done = true;
                    shared.condvar.notify_all();
                }
                return;
            }
        }

        loop {
            let (stop_requested, target_dirty, pending_event) = {
                let mut guard = match shared.mutex.lock() {
                    Ok(g) => g,
                    Err(e) => e.into_inner(),
                };
                if !guard.stop_requested && !guard.target_dirty && guard.pending_event.is_none() {
                    let wait_res = shared.condvar.wait_timeout(guard, WATCHER_POLL_INTERVAL);
                    guard = match wait_res {
                        Ok((g, _)) => g,
                        Err(e) => e.into_inner().0,
                    };
                }
                let stop = guard.stop_requested;
                let dirty = guard.target_dirty;
                guard.target_dirty = false;
                let event = guard.pending_event.take();
                (stop, dirty, event)
            };

            if stop_requested {
                break;
            }

            if target_dirty {
                last_clamped_readback = None;
            }

            // Always read current scalar from the endpoint (handles both event wakeups
            // and periodic 2-second checks for device disappearance).
            let observed = match get_master_volume_scalar(&reg.volume) {
                Ok(scalar) => {
                    if let Ok(mut state) = shared.mutex.lock() {
                        state.snapshot.current_percent = scalar_to_percent(scalar);
                    }
                    scalar
                }
                Err(hr) => {
                    // Use last error and exit cleanly if the endpoint vanished.
                    if let Ok(mut state) = shared.mutex.lock() {
                        state.snapshot.last_error = Some(hresult_msg(
                            hr,
                            "IAudioEndpointVolume::GetMasterVolumeLevelScalar",
                        ));
                        state.snapshot.active = false;
                    }
                    break;
                }
            };

            let event_ctx = pending_event.map(|ev| ev.event_context);
            // Prefer the live readback scalar; fall back to notification payload only
            // if somehow needed (already verified `observed` above).
            let effective_scalar = if observed.is_finite() {
                observed
            } else {
                pending_event.map_or(observed, |ev| ev.master_volume)
            };

            apply_restore_if_needed(
                &reg.volume,
                &shared,
                effective_scalar,
                event_ctx,
                &mut restore_times,
                start_instant,
                &mut last_clamped_readback,
            );
        }

        // Mark inactive before dropping `reg` (which unregisters the callback and
        // releases COM pointers before `_com` calls `CoUninitialize`).
        if let Ok(mut state) = shared.mutex.lock() {
            state.snapshot.active = false;
            shared.condvar.notify_all();
        }
        drop(reg);
    }

    struct WatcherHandle {
        shared: Arc<SharedWatcher>,
        join: Option<JoinHandle<()>>,
    }

    pub(super) struct VolumeLockController {
        watcher: Mutex<Option<WatcherHandle>>,
        last_snapshot: Mutex<VolumeLockSnapshot>,
    }

    impl VolumeLockController {
        pub(super) fn new() -> Self {
            Self {
                watcher: Mutex::new(None),
                last_snapshot: Mutex::new(VolumeLockSnapshot::default()),
            }
        }

        pub(super) fn start(&self, device_name_hint: Option<&str>, target_percent: f64) -> bool {
            self.stop();

            let shared = Arc::new(SharedWatcher::new());
            if let Ok(mut state) = shared.mutex.lock() {
                state.snapshot.target_percent = target_percent;
            }
            if let Ok(mut last) = self.last_snapshot.lock() {
                last.target_percent = target_percent;
                last.active = false;
                last.last_error = None;
            }

            let hint_owned = device_name_hint.map(ToOwned::to_owned);
            let thread_shared = Arc::clone(&shared);
            let handle = match thread::Builder::new()
                .name("af-vol-lock".to_string())
                .spawn(move || run_watcher(hint_owned, thread_shared))
            {
                Ok(h) => h,
                Err(err) => {
                    if let Ok(mut last) = self.last_snapshot.lock() {
                        last.active = false;
                        last.last_error =
                            Some(format!("Failed to spawn volume lock thread: {err}"));
                    }
                    return false;
                }
            };

            let active = {
                let mut guard = match shared.mutex.lock() {
                    Ok(g) => g,
                    Err(e) => e.into_inner(),
                };
                if !guard.init_done {
                    let wait_res = shared.condvar.wait_timeout(guard, STARTUP_WAIT_TIMEOUT);
                    guard = match wait_res {
                        Ok((g, _)) => g,
                        Err(e) => e.into_inner().0,
                    };
                }
                guard.snapshot.active
            };

            if active {
                if let Ok(mut slot) = self.watcher.lock() {
                    *slot = Some(WatcherHandle {
                        shared,
                        join: Some(handle),
                    });
                }
                true
            } else {
                // Ensure startup failure does not leave a lingering thread or lose last_error.
                if let Ok(mut state) = shared.mutex.lock() {
                    state.stop_requested = true;
                    shared.condvar.notify_all();
                }
                let _ = handle.join();
                if let Ok(state) = shared.mutex.lock() {
                    if let Ok(mut last) = self.last_snapshot.lock() {
                        *last = state.snapshot.clone();
                        last.active = false;
                    }
                }
                false
            }
        }

        pub(super) fn set_target_percent(&self, target_percent: f64) {
            if let Ok(mut last) = self.last_snapshot.lock() {
                last.target_percent = target_percent;
            }
            if let Ok(slot) = self.watcher.lock() {
                if let Some(watcher) = slot.as_ref() {
                    if let Ok(mut state) = watcher.shared.mutex.lock() {
                        state.snapshot.target_percent = target_percent;
                        state.target_dirty = true;
                        watcher.shared.condvar.notify_one();
                    }
                }
            }
        }

        pub(super) fn stop(&self) {
            let taken = match self.watcher.lock() {
                Ok(mut slot) => slot.take(),
                Err(e) => e.into_inner().take(),
            };
            let Some(mut watcher) = taken else {
                if let Ok(mut last) = self.last_snapshot.lock() {
                    last.active = false;
                }
                return;
            };
            if let Ok(mut state) = watcher.shared.mutex.lock() {
                state.stop_requested = true;
                watcher.shared.condvar.notify_all();
            }
            if let Some(handle) = watcher.join.take() {
                let _ = handle.join();
            }
            if let Ok(state) = watcher.shared.mutex.lock() {
                if let Ok(mut last) = self.last_snapshot.lock() {
                    *last = state.snapshot.clone();
                    last.active = false;
                }
            };
        }

        pub(super) fn is_active(&self) -> bool {
            if let Ok(slot) = self.watcher.lock() {
                if let Some(watcher) = slot.as_ref() {
                    return watcher
                        .shared
                        .mutex
                        .lock()
                        .map(|s| s.snapshot.active)
                        .unwrap_or(false);
                }
            }
            false
        }

        pub(super) fn snapshot(&self) -> VolumeLockSnapshot {
            if let Ok(slot) = self.watcher.lock() {
                if let Some(watcher) = slot.as_ref() {
                    let snap = watcher
                        .shared
                        .mutex
                        .lock()
                        .map(|s| s.snapshot.clone())
                        .unwrap_or_else(|e| e.into_inner().snapshot.clone());
                    if let Ok(mut last) = self.last_snapshot.lock() {
                        *last = snap.clone();
                    }
                    return snap;
                }
            }
            self.last_snapshot
                .lock()
                .map(|s| s.clone())
                .unwrap_or_else(|e| e.into_inner().clone())
        }

        pub(super) fn reset_counters(&self) {
            if let Ok(mut last) = self.last_snapshot.lock() {
                last.restore_count = 0;
                last.last_external_percent = None;
                last.last_message = None;
                last.last_error = None;
            }
            if let Ok(slot) = self.watcher.lock() {
                if let Some(watcher) = slot.as_ref() {
                    if let Ok(mut state) = watcher.shared.mutex.lock() {
                        state.snapshot.restore_count = 0;
                        state.snapshot.last_external_percent = None;
                        state.snapshot.last_message = None;
                        state.snapshot.last_error = None;
                    }
                }
            }
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use std::mem::size_of;

        #[test]
        fn com_vtbl_slot_counts_match_endpointvolume_h() {
            let ptr = size_of::<*const c_void>();
            assert_eq!(size_of::<IUnknownVtbl>(), 3 * ptr);
            assert_eq!(size_of::<IMMDeviceEnumeratorVtbl>(), 8 * ptr);
            assert_eq!(size_of::<IMMDeviceCollectionVtbl>(), 5 * ptr);
            assert_eq!(size_of::<IMMDeviceVtbl>(), 7 * ptr);
            assert_eq!(size_of::<IPropertyStoreVtbl>(), 8 * ptr);
            assert_eq!(size_of::<IAudioEndpointVolumeCallbackVtbl>(), 4 * ptr);
            assert_eq!(size_of::<IAudioEndpointVolumeVtbl>(), 21 * ptr);
        }

        #[test]
        fn propvariant_size_matches_windows_abi() {
            if cfg!(target_pointer_width = "64") {
                assert_eq!(size_of::<PropVariant>(), 24);
            } else {
                assert_eq!(size_of::<PropVariant>(), 16);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::{align_of, size_of};

    #[test]
    fn audio_volume_notification_data_layout_matches_windows_abi() {
        assert_eq!(size_of::<Guid>(), 16);
        assert_eq!(align_of::<Guid>(), 4);
        assert_eq!(size_of::<AUDIO_VOLUME_NOTIFICATION_DATA>(), 32);
        assert_eq!(align_of::<AUDIO_VOLUME_NOTIFICATION_DATA>(), 4);
    }

    #[test]
    fn clamp_target_percent_handles_bounds_and_non_finite() {
        assert_eq!(clamp_target_percent(0.0).unwrap(), 1.0);
        assert_eq!(clamp_target_percent(-50.0).unwrap(), 1.0);
        assert_eq!(clamp_target_percent(1.0).unwrap(), 1.0);
        assert_eq!(clamp_target_percent(78.5).unwrap(), 78.5);
        assert_eq!(clamp_target_percent(150.0).unwrap(), 100.0);
        assert!(clamp_target_percent(f64::NAN).is_err());
        assert!(clamp_target_percent(f64::INFINITY).is_err());
        assert!(clamp_target_percent(f64::NEG_INFINITY).is_err());
        assert!((percent_to_scalar(0.0) - 0.01).abs() < 1e-6);
        assert!((percent_to_scalar(80.0) - 0.80).abs() < 1e-6);
        assert!((percent_to_scalar(150.0) - 1.0).abs() < 1e-6);
        assert_eq!(scalar_to_percent(f32::NAN), None);
        assert_eq!(scalar_to_percent(-0.5), Some(0.0));
        assert!((scalar_to_percent(0.8).unwrap() - 80.0).abs() < 1e-4);
        assert_eq!(scalar_to_percent(1.5), Some(100.0));
    }

    #[test]
    fn evaluate_ignores_same_context_without_consuming_rate_limit() {
        let mut times = VecDeque::new();
        for ms in 0..10 {
            let action = evaluate_volume_restore(
                1.0,
                0.8,
                Some(AUDIOFORGE_VOLUME_LOCK_CONTEXT),
                &mut times,
                ms * 10,
            );
            assert_eq!(action, VolumeRestoreAction::IgnoreSameContext);
        }
        assert!(times.is_empty());
    }

    #[test]
    fn evaluate_ignores_within_tolerance_and_sanitizes_non_finite() {
        let mut times = VecDeque::new();
        assert_eq!(
            evaluate_volume_restore(0.804, 0.80, None, &mut times, 100),
            VolumeRestoreAction::IgnoreWithinTolerance
        );
        assert_eq!(
            evaluate_volume_restore(f32::NAN, 0.80, None, &mut times, 100),
            VolumeRestoreAction::IgnoreInvalidInput
        );
        assert_eq!(
            evaluate_volume_restore(0.50, f32::INFINITY, None, &mut times, 100),
            VolumeRestoreAction::IgnoreInvalidInput
        );
        assert!(times.is_empty());
    }

    #[test]
    fn evaluate_external_drift_formats_exact_restore_message() {
        let mut times = VecDeque::new();
        let other_ctx = Guid(1, 2, 3, [4, 5, 6, 7, 8, 9, 10, 11]);
        let action = evaluate_volume_restore(1.0, 0.8, Some(other_ctx), &mut times, 1000);
        assert_eq!(
            action,
            VolumeRestoreAction::Restore {
                target_scalar: 0.8,
                external_percent: 100.0,
                target_percent: 80.0,
                message: "Restored mic volume to 80% after external change from 100%".to_string(),
            }
        );
        assert_eq!(times.len(), 1);
    }

    #[test]
    fn evaluate_rate_limits_to_five_restores_per_second() {
        let mut times = VecDeque::new();
        for i in 0..5 {
            let action = evaluate_volume_restore(1.0, 0.8, None, &mut times, i * 100);
            assert!(matches!(action, VolumeRestoreAction::Restore { .. }));
        }
        // 6th attempt within the same 1-second window must be rate-limited.
        assert_eq!(
            evaluate_volume_restore(1.0, 0.8, None, &mut times, 500),
            VolumeRestoreAction::RateLimited
        );
        // Once the oldest restore (t=0) ages out at t=1000, another restore is permitted.
        assert!(matches!(
            evaluate_volume_restore(1.0, 0.8, None, &mut times, 1000),
            VolumeRestoreAction::Restore { .. }
        ));
    }

    #[test]
    fn evaluate_hardware_clamp_guard_stops_spin() {
        let mut times = VecDeque::new();
        // Driver clamped a requested 0.80 restore down to 0.72.
        let action = evaluate_volume_restore_guarded(0.73, 0.80, None, &mut times, 500, Some(0.72));
        assert_eq!(action, VolumeRestoreAction::HardwareClamped);
        assert!(times.is_empty());

        // A genuinely different external change (e.g. to 1.00) still triggers a restore.
        let action = evaluate_volume_restore_guarded(1.00, 0.80, None, &mut times, 600, Some(0.72));
        assert!(matches!(action, VolumeRestoreAction::Restore { .. }));
    }
}
