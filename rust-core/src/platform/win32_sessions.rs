//! Off-RT Windows audio capture session detector ("Used by: Discord").
//!
//! Uses direct Win32/COM calls (`IMMDeviceEnumerator`, `IAudioSessionManager2`,
//! `IAudioSessionEnumerator`, `IAudioSessionControl2`) and Toolhelp32 process
//! snapshots (`CreateToolhelp32Snapshot`, strictly zero `OpenProcess` calls)
//! with zero extra crate dependencies.
//!
//! **OFF-RT ONLY:** Never call anything in this module from audio callbacks,
//! WASAPI render loops, monitor streams, or the DSP thread.

/// Active process currently capturing from a monitored audio input endpoint.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConsumerAppInfo {
    /// Operating-system process identifier.
    pub process_id: u32,
    /// Process executable file name (e.g. `"Discord.exe"`).
    pub exe_name: String,
    /// Human-friendly display name (e.g. `"Discord"`).
    pub display_name: String,
}

/// System/background process names filtered out from consumer-app reporting.
const IGNORED_SYSTEM_EXES: &[&str] = &["audiodg.exe"];

/// Extract the file-name portion of a Windows or POSIX path string.
fn exe_basename(path_or_name: &str) -> &str {
    path_or_name
        .rsplit(['\\', '/'])
        .next()
        .unwrap_or(path_or_name)
        .trim()
}

/// Map a process executable name to a friendly display name.
///
/// Known conferencing, streaming, browser, and chat apps map to curated labels;
/// unknown executables fall back to a title-cased stem without `.exe`.
pub fn friendly_app_name(exe_name: &str) -> String {
    let base = exe_basename(exe_name);
    let lower = base.to_ascii_lowercase();
    let mapped = match lower.as_str() {
        "discord.exe" | "discordptb.exe" | "discordcanary.exe" => Some("Discord"),
        "obs64.exe" | "obs32.exe" | "obs.exe" => Some("OBS Studio"),
        "ms-teams.exe" | "teams.exe" => Some("Microsoft Teams"),
        "zoom.exe" => Some("Zoom"),
        "chrome.exe" => Some("Chrome"),
        "firefox.exe" => Some("Firefox"),
        "msedge.exe" => Some("Edge"),
        "brave.exe" => Some("Brave"),
        "opera.exe" | "opera_gx.exe" => Some("Opera"),
        "vivaldi.exe" => Some("Vivaldi"),
        "zen.exe" => Some("Zen Browser"),
        "arc.exe" => Some("Arc"),
        "slack.exe" => Some("Slack"),
        "telegram.exe" => Some("Telegram"),
        "steam.exe" | "steamwebhelper.exe" => Some("Steam"),
        "skype.exe" => Some("Skype"),
        "signal.exe" => Some("Signal"),
        "whatsapp.exe" => Some("WhatsApp"),
        "twitchstudio.exe" => Some("Twitch Studio"),
        "streamlabs obs.exe" | "slobs.exe" => Some("Streamlabs"),
        "audacity.exe" => Some("Audacity"),
        "reaper.exe" => Some("REAPER"),
        "fl64.exe" | "fl.exe" => Some("FL Studio"),
        "voicemeeter.exe" | "voicemeeterpro.exe" | "voicemeeter8.exe" | "voicemeeter8x64.exe" => {
            Some("Voicemeeter")
        }
        "nvidia broadcast.exe" => Some("NVIDIA Broadcast"),
        _ => None,
    };
    if let Some(name) = mapped {
        return name.to_string();
    }

    let stem = if lower.ends_with(".exe") && base.len() > 4 {
        &base[..base.len() - 4]
    } else {
        base
    };
    let mut words = Vec::new();
    for part in stem.split(['-', '_', ' ']) {
        let trimmed = part.trim();
        if trimmed.is_empty() {
            continue;
        }
        let mut chars = trimmed.chars();
        if let Some(first) = chars.next() {
            let mut word = String::with_capacity(trimmed.len());
            for ch in first.to_uppercase() {
                word.push(ch);
            }
            word.push_str(chars.as_str());
            words.push(word);
        }
    }
    if words.is_empty() {
        "Unknown App".to_string()
    } else {
        words.join(" ")
    }
}

/// Filter, normalize, deduplicate, and deterministically sort raw `(pid, exe_name)`
/// capture-session entries.
///
/// Drops PID `0`, `self_pid`, empty executable names, and system noise such as
/// `audiodg.exe`. Deduplicates by case-insensitive `display_name`, keeping the
/// lowest `process_id` for deterministic output.
#[cfg_attr(not(any(windows, test)), allow(dead_code))]
pub(crate) fn filter_and_normalize_consumers(
    raw_sessions: &[(u32, String)],
    self_pid: u32,
) -> Vec<ConsumerAppInfo> {
    let mut out = Vec::with_capacity(raw_sessions.len());
    for (pid, exe_name) in raw_sessions {
        if *pid == 0 || *pid == self_pid {
            continue;
        }
        let base = exe_basename(exe_name);
        if base.is_empty() {
            continue;
        }
        let lower = base.to_ascii_lowercase();
        if IGNORED_SYSTEM_EXES.contains(&lower.as_str()) {
            continue;
        }
        out.push(ConsumerAppInfo {
            process_id: *pid,
            exe_name: base.to_string(),
            display_name: friendly_app_name(base),
        });
    }
    out.sort_by(|a, b| {
        a.display_name
            .to_ascii_lowercase()
            .cmp(&b.display_name.to_ascii_lowercase())
            .then_with(|| a.process_id.cmp(&b.process_id))
            .then_with(|| {
                a.exe_name
                    .to_ascii_lowercase()
                    .cmp(&b.exe_name.to_ascii_lowercase())
            })
    });
    out.dedup_by(|later, earlier| {
        later
            .display_name
            .eq_ignore_ascii_case(&earlier.display_name)
    });
    out
}

/// List active applications currently capturing from matching capture endpoint(s).
///
/// **OFF-RT ONLY:** performs COM activation and Toolhelp32 snapshot iteration.
///
/// If `endpoint_name_substring` is `Some(sub)` and non-empty after trimming,
/// inspects all active capture endpoints whose `PKEY_Device_FriendlyName`
/// contains `sub` (case-insensitive). Otherwise inspects the default
/// communications and console capture endpoints (deduplicated by endpoint ID).
#[cfg(windows)]
pub fn list_capture_endpoint_consumers(
    endpoint_name_substring: Option<&str>,
) -> Result<Vec<ConsumerAppInfo>, String> {
    win32_impl::list_capture_endpoint_consumers(endpoint_name_substring)
}

/// Non-Windows stub: returns an empty list.
#[cfg(not(windows))]
pub fn list_capture_endpoint_consumers(
    _endpoint_name_substring: Option<&str>,
) -> Result<Vec<ConsumerAppInfo>, String> {
    Ok(Vec::new())
}

#[cfg(windows)]
mod win32_impl {
    use super::{filter_and_normalize_consumers, ConsumerAppInfo};
    use std::collections::{HashMap, HashSet};
    use std::ffi::c_void;
    use std::os::windows::ffi::OsStringExt;
    use std::ptr::{null, null_mut};

    type Hresult = i32;
    type Bool = i32;
    type Handle = *mut c_void;

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Guid(u32, u16, u16, [u8; 8]);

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

    const MAX_PATH: usize = 260;
    const MAX_WIDE_LEN: usize = 32_768;

    #[repr(C)]
    struct ProcessEntry32W {
        dw_size: u32,
        cnt_usage: u32,
        th32_process_id: u32,
        th32_default_heap_id: usize,
        th32_module_id: u32,
        cnt_threads: u32,
        th32_parent_process_id: u32,
        pc_pri_class_base: i32,
        dw_flags: u32,
        sz_exe_file: [u16; MAX_PATH],
    }

    const COINIT_MULTITHREADED: u32 = 0;
    const RPC_E_CHANGED_MODE: Hresult = 0x8001_0106_u32 as Hresult;
    const CLSCTX_ALL: u32 = 23;
    const STGM_READ: u32 = 0;
    const VT_LPWSTR: u16 = 31;

    const E_CAPTURE: i32 = 1;
    const E_CONSOLE: i32 = 0;
    const E_COMMUNICATIONS: i32 = 2;
    const DEVICE_STATE_ACTIVE: u32 = 0x0000_0001;
    const AUDIO_SESSION_STATE_ACTIVE: i32 = 1;

    const TH32CS_SNAPPROCESS: u32 = 0x0000_0002;
    const INVALID_HANDLE_VALUE: Handle = (-1_isize) as Handle;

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

    // audiopolicy.h
    const IID_IAUDIO_SESSION_MANAGER2: Guid = Guid(
        0x77AA_99A0,
        0x1BD6,
        0x484F,
        [0x8B, 0xC7, 0x2C, 0x65, 0x4C, 0x9A, 0x9B, 0x6F],
    );
    const IID_IAUDIO_SESSION_CONTROL2: Guid = Guid(
        0xBFB7_FF88,
        0x7239,
        0x4FC9,
        [0x8F, 0xA2, 0x07, 0xC9, 0x50, 0xBE, 0x9C, 0x6D],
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
        fn CoTaskMemFree(pv: *mut c_void);
        fn PropVariantClear(pvar: *mut PropVariant) -> Hresult;
    }

    #[allow(clashing_extern_declarations)]
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn CloseHandle(h_object: Handle) -> Bool;
        fn CreateToolhelp32Snapshot(dw_flags: u32, th32_process_id: u32) -> Handle;
        fn Process32FirstW(h_snapshot: Handle, lppe: *mut ProcessEntry32W) -> Bool;
        fn Process32NextW(h_snapshot: Handle, lppe: *mut ProcessEntry32W) -> Bool;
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
    // 0: QueryInterface, 1: AddRef, 2: Release,
    // 3: EnumAudioEndpoints, 4: GetDefaultAudioEndpoint, 5: GetDevice,
    // 6: RegisterEndpointNotificationCallback, 7: UnregisterEndpointNotificationCallback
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
    // 0: QueryInterface, 1: AddRef, 2: Release, 3: GetCount, 4: Item
    #[repr(C)]
    struct IMMDeviceCollectionVtbl {
        base: IUnknownVtbl,
        get_count: unsafe extern "system" fn(*mut c_void, *mut u32) -> Hresult,
        item: unsafe extern "system" fn(*mut c_void, u32, *mut *mut c_void) -> Hresult,
    }

    // mmdeviceapi.h IMMDeviceVtbl: 7 slots (0..=6)
    // 0: QueryInterface, 1: AddRef, 2: Release,
    // 3: Activate, 4: OpenPropertyStore, 5: GetId, 6: GetState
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
        get_id: unsafe extern "system" fn(*mut c_void, *mut *mut u16) -> Hresult,
        _get_state: *const c_void,
    }

    // propsys.h IPropertyStoreVtbl: 8 slots (0..=7)
    // 0: QueryInterface, 1: AddRef, 2: Release,
    // 3: GetCount, 4: GetAt, 5: GetValue, 6: SetValue, 7: Commit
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

    // audiopolicy.h IAudioSessionManager2Vtbl: 10 slots (0..=9)
    // 0..=2: IUnknown
    // 3: GetAudioSessionControl (IAudioSessionManager)
    // 4: GetSimpleAudioVolume (IAudioSessionManager)
    // 5: GetSessionEnumerator (IAudioSessionManager2)
    // 6: RegisterSessionNotification
    // 7: UnregisterSessionNotification
    // 8: RegisterDuckNotification
    // 9: UnregisterDuckNotification
    #[repr(C)]
    struct IAudioSessionManager2Vtbl {
        base: IUnknownVtbl,
        _get_audio_session_control: *const c_void,
        _get_simple_audio_volume: *const c_void,
        get_session_enumerator: unsafe extern "system" fn(*mut c_void, *mut *mut c_void) -> Hresult,
        _register_session_notification: *const c_void,
        _unregister_session_notification: *const c_void,
        _register_duck_notification: *const c_void,
        _unregister_duck_notification: *const c_void,
    }

    // audiopolicy.h IAudioSessionEnumeratorVtbl: 5 slots (0..=4)
    // 0..=2: IUnknown, 3: GetCount, 4: GetSession
    #[repr(C)]
    struct IAudioSessionEnumeratorVtbl {
        base: IUnknownVtbl,
        get_count: unsafe extern "system" fn(*mut c_void, *mut i32) -> Hresult,
        get_session: unsafe extern "system" fn(*mut c_void, i32, *mut *mut c_void) -> Hresult,
    }

    // audiopolicy.h IAudioSessionControl2Vtbl: 17 slots (0..=16)
    // 0..=2: IUnknown
    // 3: GetState (IAudioSessionControl)
    // 4: GetDisplayName
    // 5: SetDisplayName
    // 6: GetIconPath
    // 7: SetIconPath
    // 8: GetGroupingParam
    // 9: SetGroupingParam
    // 10: RegisterAudioSessionNotification
    // 11: UnregisterAudioSessionNotification
    // 12: GetSessionIdentifier (IAudioSessionControl2)
    // 13: GetSessionInstanceIdentifier
    // 14: GetProcessId
    // 15: IsSystemSoundsSession
    // 16: SetDuckingPreference
    #[repr(C)]
    struct IAudioSessionControl2Vtbl {
        base: IUnknownVtbl,
        get_state: unsafe extern "system" fn(*mut c_void, *mut i32) -> Hresult,
        _get_display_name: *const c_void,
        _set_display_name: *const c_void,
        _get_icon_path: *const c_void,
        _set_icon_path: *const c_void,
        _get_grouping_param: *const c_void,
        _set_grouping_param: *const c_void,
        _register_audio_session_notification: *const c_void,
        _unregister_audio_session_notification: *const c_void,
        _get_session_identifier: *const c_void,
        _get_session_instance_identifier: *const c_void,
        get_process_id: unsafe extern "system" fn(*mut c_void, *mut u32) -> Hresult,
        _is_system_sounds_session: *const c_void,
        _set_ducking_preference: *const c_void,
    }

    struct OwnedHandle(Handle);

    impl Drop for OwnedHandle {
        fn drop(&mut self) {
            if !self.0.is_null() && self.0 != INVALID_HANDLE_VALUE {
                // SAFETY: Valid owned kernel handle returned by CreateToolhelp32Snapshot.
                // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
                unsafe { CloseHandle(self.0) };
            }
        }
    }

    struct OwnedCoTaskMem(*mut u16);

    impl Drop for OwnedCoTaskMem {
        fn drop(&mut self) {
            if !self.0.is_null() {
                // SAFETY: Buffer allocated by IMMDevice::GetId via CoTaskMemAlloc.
                // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
                unsafe { CoTaskMemFree(self.0.cast()) };
            }
        }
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

        fn query_interface(&self, iid: &Guid) -> Result<ComPtr, String> {
            let mut out: *mut c_void = null_mut();
            let vtbl = self.vtbl::<IUnknownVtbl>();
            // SAFETY: Valid COM pointer and writable output slot.
            // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
            let hr = unsafe { (vtbl.query_interface)(self.0, iid, &mut out) };
            if hr < 0 || out.is_null() {
                return Err(hresult_msg(hr, "QueryInterface"));
            }
            Ok(ComPtr(out))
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

    fn from_wide_buf(buf: &[u16]) -> String {
        let len = buf.iter().position(|&c| c == 0).unwrap_or(buf.len());
        std::ffi::OsString::from_wide(&buf[..len])
            .to_string_lossy()
            .into_owned()
    }

    fn build_process_exe_map() -> Result<HashMap<u32, String>, String> {
        // SAFETY: TH32CS_SNAPPROCESS needs no OpenProcess and works for elevated/protected PIDs.
        // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
        let snap_raw = unsafe { CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0) };
        if snap_raw.is_null() || snap_raw == INVALID_HANDLE_VALUE {
            return Err("CreateToolhelp32Snapshot failed".to_string());
        }
        let snap = OwnedHandle(snap_raw);
        let mut entry = ProcessEntry32W {
            dw_size: std::mem::size_of::<ProcessEntry32W>() as u32,
            cnt_usage: 0,
            th32_process_id: 0,
            th32_default_heap_id: 0,
            th32_module_id: 0,
            cnt_threads: 0,
            th32_parent_process_id: 0,
            pc_pri_class_base: 0,
            dw_flags: 0,
            sz_exe_file: [0; MAX_PATH],
        };
        let mut map = HashMap::new();
        // SAFETY: `entry.dw_size` matches `sizeof(PROCESSENTRY32W)` and `snap` is valid.
        // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
        if unsafe { Process32FirstW(snap.0, &mut entry) } == 0 {
            return Ok(map);
        }
        loop {
            if entry.th32_process_id != 0 {
                let name = from_wide_buf(&entry.sz_exe_file);
                if !name.is_empty() {
                    map.insert(entry.th32_process_id, name);
                }
            }
            entry.dw_size = std::mem::size_of::<ProcessEntry32W>() as u32;
            // SAFETY: Valid snapshot handle and properly sized `entry`.
            // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
            if unsafe { Process32NextW(snap.0, &mut entry) } == 0 {
                break;
            }
        }
        Ok(map)
    }

    fn device_id(device: &ComPtr) -> Option<String> {
        let mut raw_id: *mut u16 = null_mut();
        let vtbl = device.vtbl::<IMMDeviceVtbl>();
        // SAFETY: Valid IMMDevice pointer and writable output pointer.
        // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
        let hr = unsafe { (vtbl.get_id)(device.0, &mut raw_id) };
        if hr < 0 || raw_id.is_null() {
            return None;
        }
        let id = OwnedCoTaskMem(raw_id);
        Some(from_wide_ptr(id.0))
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

    fn collect_active_session_pids(device: &ComPtr, pids: &mut Vec<u32>) -> Result<(), String> {
        let mut raw_mgr: *mut c_void = null_mut();
        let dev_vtbl = device.vtbl::<IMMDeviceVtbl>();
        // SAFETY: Activates IAudioSessionManager2 on a valid IMMDevice.
        // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
        let hr = unsafe {
            (dev_vtbl.activate)(
                device.0,
                &IID_IAUDIO_SESSION_MANAGER2,
                CLSCTX_ALL,
                null(),
                &mut raw_mgr,
            )
        };
        if hr < 0 || raw_mgr.is_null() {
            return Err(hresult_msg(
                hr,
                "IMMDevice::Activate(IAudioSessionManager2)",
            ));
        }
        let mgr = ComPtr(raw_mgr);
        let mgr_vtbl = mgr.vtbl::<IAudioSessionManager2Vtbl>();

        let mut raw_enum: *mut c_void = null_mut();
        // SAFETY: Valid IAudioSessionManager2 pointer and writable output slot.
        // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
        let hr = unsafe { (mgr_vtbl.get_session_enumerator)(mgr.0, &mut raw_enum) };
        if hr < 0 || raw_enum.is_null() {
            return Err(hresult_msg(
                hr,
                "IAudioSessionManager2::GetSessionEnumerator",
            ));
        }
        let enumerator = ComPtr(raw_enum);
        let enum_vtbl = enumerator.vtbl::<IAudioSessionEnumeratorVtbl>();

        let mut count = 0_i32;
        // SAFETY: Valid IAudioSessionEnumerator pointer and writable count slot.
        // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
        let hr = unsafe { (enum_vtbl.get_count)(enumerator.0, &mut count) };
        if hr < 0 {
            return Err(hresult_msg(hr, "IAudioSessionEnumerator::GetCount"));
        }
        if count <= 0 {
            return Ok(());
        }

        for index in 0..count {
            let mut raw_ctrl: *mut c_void = null_mut();
            // SAFETY: Valid enumerator pointer and index within `0..count`.
            // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
            let hr = unsafe { (enum_vtbl.get_session)(enumerator.0, index, &mut raw_ctrl) };
            if hr < 0 || raw_ctrl.is_null() {
                continue;
            }
            let ctrl = ComPtr(raw_ctrl);
            let Ok(ctrl2) = ctrl.query_interface(&IID_IAUDIO_SESSION_CONTROL2) else {
                continue;
            };
            let ctrl2_vtbl = ctrl2.vtbl::<IAudioSessionControl2Vtbl>();

            let mut state = 0_i32;
            // SAFETY: Valid IAudioSessionControl2 pointer and writable state slot.
            // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
            let hr = unsafe { (ctrl2_vtbl.get_state)(ctrl2.0, &mut state) };
            if hr < 0 || state != AUDIO_SESSION_STATE_ACTIVE {
                continue;
            }

            let mut pid = 0_u32;
            // SAFETY: Valid IAudioSessionControl2 pointer and writable PID slot.
            // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
            let hr = unsafe { (ctrl2_vtbl.get_process_id)(ctrl2.0, &mut pid) };
            if hr >= 0 && pid != 0 {
                pids.push(pid);
            }
        }
        Ok(())
    }

    fn collect_matching_devices(
        enumerator: &ComPtr,
        needle: Option<&str>,
    ) -> Result<Vec<ComPtr>, String> {
        let enum_vtbl = enumerator.vtbl::<IMMDeviceEnumeratorVtbl>();
        let mut devices = Vec::new();
        let mut seen_ids = HashSet::new();

        if let Some(sub) = needle {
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
                if !friendly.to_ascii_lowercase().contains(&lower_sub) {
                    continue;
                }
                if let Some(id) = device_id(&dev) {
                    if !seen_ids.insert(id) {
                        continue;
                    }
                }
                devices.push(dev);
            }
            return Ok(devices);
        }

        // No endpoint filter: inspect default communications and console capture endpoints.
        for role in [E_COMMUNICATIONS, E_CONSOLE] {
            let mut raw_dev: *mut c_void = null_mut();
            // SAFETY: Valid enumerator pointer requesting a default capture endpoint.
            // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
            let hr = unsafe {
                (enum_vtbl.get_default_audio_endpoint)(enumerator.0, E_CAPTURE, role, &mut raw_dev)
            };
            if hr < 0 || raw_dev.is_null() {
                continue;
            }
            let dev = ComPtr(raw_dev);
            if let Some(id) = device_id(&dev) {
                if !seen_ids.insert(id) {
                    continue;
                }
            }
            devices.push(dev);
        }
        Ok(devices)
    }

    pub(super) fn list_capture_endpoint_consumers(
        endpoint_name_substring: Option<&str>,
    ) -> Result<Vec<ConsumerAppInfo>, String> {
        let _com = ComGuard::enter_mta()?;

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

        let needle = endpoint_name_substring
            .map(str::trim)
            .filter(|s| !s.is_empty());
        let devices = collect_matching_devices(&enumerator, needle)?;
        if devices.is_empty() {
            return Ok(Vec::new());
        }

        let mut pids = Vec::new();
        for device in &devices {
            // Skip individual endpoints that fail session activation (e.g. removed mid-scan).
            let _ = collect_active_session_pids(device, &mut pids);
        }
        if pids.is_empty() {
            return Ok(Vec::new());
        }

        let process_map = build_process_exe_map()?;
        let mut raw_sessions = Vec::with_capacity(pids.len());
        for pid in pids {
            if let Some(exe_name) = process_map.get(&pid) {
                raw_sessions.push((pid, exe_name.clone()));
            }
        }
        Ok(filter_and_normalize_consumers(
            &raw_sessions,
            std::process::id(),
        ))
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use std::mem::size_of;

        #[test]
        fn com_vtbl_slot_counts_match_windows_sdk() {
            let ptr = size_of::<*const c_void>();
            assert_eq!(size_of::<IUnknownVtbl>(), 3 * ptr);
            assert_eq!(size_of::<IMMDeviceEnumeratorVtbl>(), 8 * ptr);
            assert_eq!(size_of::<IMMDeviceCollectionVtbl>(), 5 * ptr);
            assert_eq!(size_of::<IMMDeviceVtbl>(), 7 * ptr);
            assert_eq!(size_of::<IPropertyStoreVtbl>(), 8 * ptr);
            assert_eq!(size_of::<IAudioSessionManager2Vtbl>(), 10 * ptr);
            assert_eq!(size_of::<IAudioSessionEnumeratorVtbl>(), 5 * ptr);
            assert_eq!(size_of::<IAudioSessionControl2Vtbl>(), 17 * ptr);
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

    #[test]
    fn friendly_app_name_maps_known_and_unknown_exes() {
        assert_eq!(friendly_app_name("Discord.exe"), "Discord");
        assert_eq!(friendly_app_name("C:\\Apps\\obs64.exe"), "OBS Studio");
        assert_eq!(friendly_app_name("ms-teams.exe"), "Microsoft Teams");
        assert_eq!(friendly_app_name("Teams.exe"), "Microsoft Teams");
        assert_eq!(friendly_app_name("Zoom.exe"), "Zoom");
        assert_eq!(friendly_app_name("chrome.exe"), "Chrome");
        assert_eq!(friendly_app_name("firefox.exe"), "Firefox");
        assert_eq!(friendly_app_name("msedge.exe"), "Edge");
        assert_eq!(friendly_app_name("Slack.exe"), "Slack");
        assert_eq!(friendly_app_name("Telegram.exe"), "Telegram");
        assert_eq!(friendly_app_name("steamwebhelper.exe"), "Steam");
        assert_eq!(friendly_app_name("my_voice-app.exe"), "My Voice App");
        assert_eq!(friendly_app_name("  "), "Unknown App");
    }

    #[test]
    fn filter_and_normalize_dedups_and_excludes_self_and_noise() {
        let raw = vec![
            (0, "System.exe".to_string()),
            (4242, "AudioForge.exe".to_string()),
            (101, "audiodg.exe".to_string()),
            (102, "AUDIODG.EXE".to_string()),
            (200, "Discord.exe".to_string()),
            (150, "discordptb.exe".to_string()),
            (300, "obs64.exe".to_string()),
            (301, "chrome.exe".to_string()),
            (302, "   ".to_string()),
        ];

        let consumers = filter_and_normalize_consumers(&raw, 4242);
        assert_eq!(
            consumers,
            vec![
                ConsumerAppInfo {
                    process_id: 301,
                    exe_name: "chrome.exe".to_string(),
                    display_name: "Chrome".to_string(),
                },
                ConsumerAppInfo {
                    process_id: 150,
                    exe_name: "discordptb.exe".to_string(),
                    display_name: "Discord".to_string(),
                },
                ConsumerAppInfo {
                    process_id: 300,
                    exe_name: "obs64.exe".to_string(),
                    display_name: "OBS Studio".to_string(),
                },
            ]
        );
    }
}
