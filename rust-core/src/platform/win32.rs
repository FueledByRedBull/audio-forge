//! Raw Win32 and COM platform glue with RAII guards and zero extra crates.
//!
//! Replaces Python `ctypes`, `win32com`, `pythoncom`, and `winreg` calls in
//! `desktop_integration.py`, `login_startup.py`, `system_preferences.py`,
//! `app_bootstrap.py`, and `theme.py`.

use std::collections::HashMap;
use std::ffi::{c_void, OsStr};
use std::io;
use std::os::windows::ffi::{OsStrExt, OsStringExt};
use std::path::Path;
use std::ptr::{null, null_mut};
use std::sync::atomic::{AtomicU64, Ordering};

type Hresult = i32;
type Bool = i32;
type Handle = *mut c_void;
type Hkey = *mut c_void;
type Hwnd = *mut c_void;
type Hicon = *mut c_void;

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

#[repr(C)]
struct HighContrastW {
    cb_size: u32,
    dw_flags: u32,
    lpsz_default_scheme: *mut u16,
}

#[repr(C)]
struct WinMsg {
    hwnd: Hwnd,
    message: u32,
    w_param: usize,
    l_param: isize,
    time: u32,
    pt_x: i32,
    pt_y: i32,
}

const TOKEN_QUERY: u32 = 0x0008;
const TOKEN_USER_CLASS: i32 = 1;
const ERROR_INSUFFICIENT_BUFFER: i32 = 122;
const ERROR_FILE_NOT_FOUND: i32 = 2;

const CLSCTX_INPROC_SERVER: u32 = 1;
const COINIT_APARTMENTTHREADED: u32 = 2;
const RPC_E_CHANGED_MODE: Hresult = 0x8001_0106_u32 as Hresult;
const STGM_READ: u32 = 0;
const SLGP_RAWPATH: u32 = 0x4;
const VT_LPWSTR: u16 = 31;

const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x0400;
const FILE_ATTRIBUTE_DIRECTORY: u32 = 0x0010;
const INVALID_FILE_ATTRIBUTES: u32 = u32::MAX;

const SPI_GETHIGHCONTRAST: u32 = 0x0042;
const SPI_GETCLIENTAREAANIMATION: u32 = 0x1042;
const HCF_HIGHCONTRASTON: u32 = 0x1;

const COLOR_WINDOW: i32 = 5;
const COLOR_WINDOWTEXT: i32 = 8;
const COLOR_HIGHLIGHT: i32 = 13;
const COLOR_HIGHLIGHTTEXT: i32 = 14;
const COLOR_GRAYTEXT: i32 = 17;

const WM_SETICON: u32 = 0x0080;

const HKEY_CURRENT_USER: Hkey = 0x8000_0001_u32 as i32 as isize as Hkey;
const KEY_READ: u32 = 0x2_0019;
const REG_DWORD: u32 = 4;

const CREATE_NEW: u32 = 1;
const GENERIC_WRITE: u32 = 0x4000_0000;
const FILE_ATTRIBUTE_NORMAL: u32 = 0x80;
const INVALID_HANDLE_VALUE: Handle = (-1_isize) as Handle;

const CLSID_SHELL_LINK: Guid = Guid(
    0x0002_1401,
    0x0000,
    0x0000,
    [0xC0, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x46],
);
const IID_ISHELL_LINK_W: Guid = Guid(
    0x0002_14F9,
    0x0000,
    0x0000,
    [0xC0, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x46],
);
const IID_IPERSIST_FILE: Guid = Guid(
    0x0000_010B,
    0x0000,
    0x0000,
    [0xC0, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x46],
);
const FOLDERID_STARTUP: Guid = Guid(
    0xB97D_20BB,
    0xF46A,
    0x4C97,
    [0xBA, 0x10, 0x5E, 0x36, 0x08, 0x43, 0x08, 0x54],
);
const IID_IPROPERTY_STORE: Guid = Guid(
    0x886D_8EEB,
    0x8CF2,
    0x4446,
    [0x8D, 0x02, 0xCD, 0xBA, 0x1D, 0xBD, 0xCF, 0x99],
);
const FMTID_APP_USER_MODEL: Guid = Guid(
    0x9F4C_2855,
    0x9F79,
    0x4B39,
    [0xA8, 0xD0, 0xE1, 0xD4, 0x2D, 0xE1, 0xD5, 0xF3],
);
const PKEY_APP_USER_MODEL_ID: PropertyKey = PropertyKey {
    fmtid: FMTID_APP_USER_MODEL,
    pid: 5,
};
const PKEY_APP_USER_MODEL_RELAUNCH_COMMAND: PropertyKey = PropertyKey {
    fmtid: FMTID_APP_USER_MODEL,
    pid: 2,
};
const PKEY_APP_USER_MODEL_RELAUNCH_ICON_RESOURCE: PropertyKey = PropertyKey {
    fmtid: FMTID_APP_USER_MODEL,
    pid: 3,
};
const PKEY_APP_USER_MODEL_RELAUNCH_DISPLAY_NAME_RESOURCE: PropertyKey = PropertyKey {
    fmtid: FMTID_APP_USER_MODEL,
    pid: 4,
};

#[link(name = "kernel32")]
unsafe extern "system" {
    fn GetCurrentProcess() -> Handle;
    fn GetCurrentProcessId() -> u32;
    fn CloseHandle(h_object: Handle) -> Bool;
    fn LocalFree(h_mem: *mut c_void) -> *mut c_void;
    fn GetFileAttributesW(lp_file_name: *const u16) -> u32;
    fn CreateFileW(
        lp_file_name: *const u16,
        dw_desired_access: u32,
        dw_share_mode: u32,
        lp_security_attributes: *const c_void,
        dw_creation_disposition: u32,
        dw_flags_and_attributes: u32,
        h_template_file: Handle,
    ) -> Handle;
    fn MoveFileW(lp_existing_file_name: *const u16, lp_new_file_name: *const u16) -> Bool;
    fn DeleteFileW(lp_file_name: *const u16) -> Bool;
}

#[link(name = "advapi32")]
unsafe extern "system" {
    fn OpenProcessToken(
        process_handle: Handle,
        desired_access: u32,
        token_handle: *mut Handle,
    ) -> Bool;
    fn GetTokenInformation(
        token_handle: Handle,
        token_information_class: i32,
        token_information: *mut c_void,
        token_information_length: u32,
        return_length: *mut u32,
    ) -> Bool;
    fn ConvertSidToStringSidW(sid: *const c_void, string_sid: *mut *mut u16) -> Bool;
    fn RegOpenKeyExW(
        h_key: Hkey,
        lp_sub_key: *const u16,
        ul_options: u32,
        sam_desired: u32,
        phk_result: *mut Hkey,
    ) -> i32;
    fn RegQueryValueExW(
        h_key: Hkey,
        lp_value_name: *const u16,
        lp_reserved: *mut u32,
        lp_type: *mut u32,
        lp_data: *mut u8,
        lpcb_data: *mut u32,
    ) -> i32;
    fn RegCloseKey(h_key: Hkey) -> i32;
}

#[link(name = "user32")]
unsafe extern "system" {
    fn RegisterHotKey(h_wnd: Hwnd, id: i32, fs_modifiers: u32, vk: u32) -> Bool;
    fn UnregisterHotKey(h_wnd: Hwnd, id: i32) -> Bool;
    fn GetAsyncKeyState(v_key: i32) -> i16;
    fn SystemParametersInfoW(
        ui_action: u32,
        ui_param: u32,
        pv_param: *mut c_void,
        f_win_ini: u32,
    ) -> Bool;
    fn GetSysColor(n_index: i32) -> u32;
    fn SendMessageW(h_wnd: Hwnd, msg: u32, w_param: usize, l_param: isize) -> isize;
    fn DestroyIcon(h_icon: Hicon) -> Bool;
}

#[link(name = "shell32")]
unsafe extern "system" {
    fn SHGetKnownFolderPath(
        rfid: *const Guid,
        dw_flags: u32,
        h_token: Handle,
        ppsz_path: *mut *mut u16,
    ) -> Hresult;
    fn SetCurrentProcessExplicitAppUserModelID(app_id: *const u16) -> Hresult;
    fn ExtractIconExW(
        lpsz_file: *const u16,
        n_icon_index: i32,
        phicon_large: *mut Hicon,
        phicon_small: *mut Hicon,
        n_icons: u32,
    ) -> u32;
    fn SHGetPropertyStoreForWindow(hwnd: Hwnd, riid: *const Guid, ppv: *mut *mut c_void)
        -> Hresult;
}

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
}

#[repr(C)]
struct IUnknownVtbl {
    query_interface:
        unsafe extern "system" fn(*mut c_void, *const Guid, *mut *mut c_void) -> Hresult,
    add_ref: unsafe extern "system" fn(*mut c_void) -> u32,
    release: unsafe extern "system" fn(*mut c_void) -> u32,
}

#[repr(C)]
struct IPersistFileVtbl {
    base: IUnknownVtbl,
    _get_class_id: *const c_void,
    _is_dirty: *const c_void,
    load: unsafe extern "system" fn(*mut c_void, *const u16, u32) -> Hresult,
    save: unsafe extern "system" fn(*mut c_void, *const u16, Bool) -> Hresult,
    _save_completed: *const c_void,
    _get_cur_file: *const c_void,
}

#[repr(C)]
struct IShellLinkWVtbl {
    base: IUnknownVtbl,
    get_path: unsafe extern "system" fn(*mut c_void, *mut u16, i32, *mut c_void, u32) -> Hresult,
    _get_id_list: *const c_void,
    _set_id_list: *const c_void,
    get_description: unsafe extern "system" fn(*mut c_void, *mut u16, i32) -> Hresult,
    set_description: unsafe extern "system" fn(*mut c_void, *const u16) -> Hresult,
    _get_working_directory: *const c_void,
    set_working_directory: unsafe extern "system" fn(*mut c_void, *const u16) -> Hresult,
    get_arguments: unsafe extern "system" fn(*mut c_void, *mut u16, i32) -> Hresult,
    set_arguments: unsafe extern "system" fn(*mut c_void, *const u16) -> Hresult,
    _get_hotkey: *const c_void,
    _set_hotkey: *const c_void,
    _get_show_cmd: *const c_void,
    _set_show_cmd: *const c_void,
    _get_icon_location: *const c_void,
    _set_icon_location: *const c_void,
    _set_relative_path: *const c_void,
    _resolve: *const c_void,
    set_path: unsafe extern "system" fn(*mut c_void, *const u16) -> Hresult,
}

#[repr(C)]
struct IPropertyStoreVtbl {
    base: IUnknownVtbl,
    _get_count: *const c_void,
    _get_at: *const c_void,
    _get_value: *const c_void,
    set_value:
        unsafe extern "system" fn(*mut c_void, *const PropertyKey, *const PropVariant) -> Hresult,
    commit: unsafe extern "system" fn(*mut c_void) -> Hresult,
}

struct OwnedHandle(Handle);

impl Drop for OwnedHandle {
    fn drop(&mut self) {
        if !self.0.is_null() && self.0 != INVALID_HANDLE_VALUE {
            // SAFETY: Owned kernel handle obtained from a successful Win32 call.
            // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
            unsafe { CloseHandle(self.0) };
        }
    }
}

struct OwnedLocalAlloc(*mut u16);

impl Drop for OwnedLocalAlloc {
    fn drop(&mut self) {
        if !self.0.is_null() {
            // SAFETY: Buffer allocated by ConvertSidToStringSidW.
            // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
            unsafe { LocalFree(self.0.cast()) };
        }
    }
}

struct OwnedCoTaskMem(*mut u16);

impl Drop for OwnedCoTaskMem {
    fn drop(&mut self) {
        if !self.0.is_null() {
            // SAFETY: Buffer allocated by SHGetKnownFolderPath.
            // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
            unsafe { CoTaskMemFree(self.0.cast()) };
        }
    }
}

struct OwnedRegKey(Hkey);

impl Drop for OwnedRegKey {
    fn drop(&mut self) {
        if !self.0.is_null() {
            // SAFETY: Key handle opened by RegOpenKeyExW.
            // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
            unsafe { RegCloseKey(self.0) };
        }
    }
}

struct ComGuard {
    uninitialize: bool,
}

impl ComGuard {
    fn enter() -> io::Result<Self> {
        // SAFETY: Apartment-threaded COM init for ShellLink / PropertyStore calls.
        // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
        let hr = unsafe { CoInitializeEx(null(), COINIT_APARTMENTTHREADED) };
        if hr >= 0 {
            Ok(Self { uninitialize: true })
        } else if hr == RPC_E_CHANGED_MODE {
            // The thread already initialized COM in another apartment model (e.g. Qt MTA).
            Ok(Self {
                uninitialize: false,
            })
        } else {
            Err(hresult_error(hr, "CoInitializeEx"))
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
        // SAFETY: COM interface pointers point to a pointer to a static vtable.
        // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
        unsafe { &*(*(self.0 as *const *const T)) }
    }

    fn query_interface(&self, iid: &Guid) -> io::Result<ComPtr> {
        let mut out: *mut c_void = null_mut();
        let vtbl = self.vtbl::<IUnknownVtbl>();
        // SAFETY: Valid COM pointer and output slot.
        // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
        let hr = unsafe { (vtbl.query_interface)(self.0, iid, &mut out) };
        if hr < 0 || out.is_null() {
            return Err(hresult_error(hr, "QueryInterface"));
        }
        Ok(ComPtr(out))
    }
}

impl Drop for ComPtr {
    fn drop(&mut self) {
        if !self.0.is_null() {
            let vtbl = self.vtbl::<IUnknownVtbl>();
            // SAFETY: Releases the single owned reference.
            // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
            unsafe { (vtbl.release)(self.0) };
        }
    }
}

struct TempFileGuard(Vec<u16>);

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        if !self.0.is_empty() {
            // SAFETY: Best-effort cleanup of a NUL-terminated temp file path.
            // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
            unsafe { DeleteFileW(self.0.as_ptr()) };
        }
    }
}

const MAX_WIDE_LEN: usize = 32_768;

fn to_wide(value: &str) -> io::Result<Vec<u16>> {
    if value.contains('\0') {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "string contains interior NUL byte",
        ));
    }
    Ok(OsStr::new(value)
        .encode_wide()
        .chain(std::iter::once(0))
        .collect())
}

fn from_wide_ptr(ptr: *const u16) -> String {
    if ptr.is_null() {
        return String::new();
    }
    let mut len = 0_usize;
    // SAFETY: Caller passes a NUL-terminated UTF-16 string from a Win32 API.
    // Cap scan length to guard against malformed unterminated buffers.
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

fn hresult_error(hr: Hresult, context: &str) -> io::Error {
    if (hr as u32) & 0xFFFF_0000 == 0x8007_0000 {
        return io::Error::from_raw_os_error(hr & 0xFFFF);
    }
    io::Error::other(format!("{context} failed (HRESULT 0x{hr:08X})"))
}

fn colorref_to_hex(value: u32) -> String {
    format!(
        "#{:02x}{:02x}{:02x}",
        value & 0xFF,
        (value >> 8) & 0xFF,
        (value >> 16) & 0xFF
    )
}

/// Return the account SID of the current process (e.g. `S-1-5-21-...`).
pub(crate) fn current_user_sid() -> io::Result<String> {
    let mut token_raw: Handle = null_mut();
    // SAFETY: GetCurrentProcess returns a valid pseudo-handle.
    // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
    if unsafe { OpenProcessToken(GetCurrentProcess(), TOKEN_QUERY, &mut token_raw) } == 0 {
        return Err(io::Error::last_os_error());
    }
    let token = OwnedHandle(token_raw);

    let mut required = 0_u32;
    // SAFETY: Probe buffer size with null output pointer.
    // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
    unsafe {
        GetTokenInformation(token.0, TOKEN_USER_CLASS, null_mut(), 0, &mut required);
    }
    if required == 0 {
        let err = io::Error::last_os_error();
        if err.raw_os_error() != Some(ERROR_INSUFFICIENT_BUFFER) {
            return Err(err);
        }
    }
    let words = (required as usize)
        .div_ceil(std::mem::size_of::<usize>())
        .max(1);
    let mut aligned = vec![0_usize; words];
    // SAFETY: `aligned` is pointer-aligned and holds at least `required` bytes.
    // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
    let ok = unsafe {
        GetTokenInformation(
            token.0,
            TOKEN_USER_CLASS,
            aligned.as_mut_ptr().cast(),
            required,
            &mut required,
        )
    };
    if ok == 0 {
        return Err(io::Error::last_os_error());
    }
    if (required as usize) < std::mem::size_of::<*const c_void>() {
        return Err(io::Error::other("short TOKEN_USER buffer"));
    }
    // TOKEN_USER begins with the SID pointer.
    let sid = aligned[0] as *const c_void;
    if sid.is_null() {
        return Err(io::Error::other("null SID pointer in TOKEN_USER"));
    }
    let mut text_raw: *mut u16 = null_mut();
    // SAFETY: `sid` is non-null and points into `aligned` which stays live for this call.
    // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
    if unsafe { ConvertSidToStringSidW(sid, &mut text_raw) } == 0 {
        return Err(io::Error::last_os_error());
    }
    let text = OwnedLocalAlloc(text_raw);
    Ok(from_wide_ptr(text.0))
}

/// Read `(message, wParam, lParam)` from a Win32 `MSG*` integer pointer supplied
/// by Qt's `nativeEventFilter`.
pub(crate) fn read_msg(ptr: usize) -> (u32, usize, isize) {
    if ptr == 0 {
        return (0, 0, 0);
    }
    // SAFETY: Caller must pass a valid readable `MSG*` pointer from Qt's
    // `nativeEventFilter`; `read_unaligned` relaxes alignment only.
    // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
    let msg = unsafe { std::ptr::read_unaligned(ptr as *const WinMsg) };
    (msg.message, msg.w_param, msg.l_param)
}

/// Register a process-owned Win32 global hotkey with `MOD_NOREPEAT` already set
/// by the caller.
pub(crate) fn register_hotkey(hotkey_id: i32, modifiers: u32, virtual_key: u32) -> io::Result<()> {
    // SAFETY: Null hwnd binds the hotkey to the calling thread's message queue.
    // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
    if unsafe { RegisterHotKey(null_mut(), hotkey_id, modifiers, virtual_key) } == 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

/// Unregister a Win32 hotkey owned by the calling thread.
pub(crate) fn unregister_hotkey(hotkey_id: i32) -> bool {
    // SAFETY: Null hwnd matches `register_hotkey`.
    // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
    unsafe { UnregisterHotKey(null_mut(), hotkey_id) != 0 }
}

/// Return whether the given virtual key is currently pressed down.
pub(crate) fn key_down(virtual_key: i32) -> bool {
    // SAFETY: Pure state query taking a virtual-key integer.
    // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
    let state = unsafe { GetAsyncKeyState(virtual_key) };
    (state as u16 & 0x8000) != 0
}

/// Return the per-user Windows Startup folder path via `SHGetKnownFolderPath`.
pub(crate) fn startup_dir() -> io::Result<String> {
    let mut raw: *mut u16 = null_mut();
    // SAFETY: Returns a CoTaskMem-allocated UTF-16 path freed by `OwnedCoTaskMem`.
    // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
    let hr = unsafe { SHGetKnownFolderPath(&FOLDERID_STARTUP, 0, null_mut(), &mut raw) };
    if hr < 0 || raw.is_null() {
        return Err(hresult_error(hr, "SHGetKnownFolderPath"));
    }
    let path = OwnedCoTaskMem(raw);
    Ok(from_wide_ptr(path.0))
}

fn create_shell_link() -> io::Result<ComPtr> {
    let mut raw: *mut c_void = null_mut();
    // SAFETY: Creates a standard in-proc ShellLink COM object.
    // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
    let hr = unsafe {
        CoCreateInstance(
            &CLSID_SHELL_LINK,
            null_mut(),
            CLSCTX_INPROC_SERVER,
            &IID_ISHELL_LINK_W,
            &mut raw,
        )
    };
    if hr < 0 || raw.is_null() {
        return Err(hresult_error(hr, "CoCreateInstance(CLSID_ShellLink)"));
    }
    Ok(ComPtr(raw))
}

/// Inspect a `.lnk` file without resolving targets or following reparse points.
///
/// Returns `(raw_target, arguments, description)`. Missing files return
/// `ErrorKind::NotFound`.
pub(crate) fn read_shortcut(path: &str) -> io::Result<(String, String, String)> {
    let wide_path = to_wide(path)?;
    // SAFETY: NUL-terminated path passed to Win32 attribute query.
    // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
    let attrs = unsafe { GetFileAttributesW(wide_path.as_ptr()) };
    if attrs == INVALID_FILE_ATTRIBUTES {
        let err = io::Error::last_os_error();
        if err.raw_os_error() == Some(ERROR_FILE_NOT_FOUND) || err.kind() == io::ErrorKind::NotFound
        {
            return Err(io::Error::from(io::ErrorKind::NotFound));
        }
        return Err(err);
    }
    if (attrs & FILE_ATTRIBUTE_DIRECTORY) != 0 || (attrs & FILE_ATTRIBUTE_REPARSE_POINT) != 0 {
        return Err(io::Error::other("shortcut path is not a regular file"));
    }

    let _com = ComGuard::enter()?;
    let link = create_shell_link()?;
    let persist = link.query_interface(&IID_IPERSIST_FILE)?;
    let persist_vtbl = persist.vtbl::<IPersistFileVtbl>();
    // SAFETY: Valid IPersistFile pointer and NUL-terminated path.
    // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
    let hr = unsafe { (persist_vtbl.load)(persist.0, wide_path.as_ptr(), STGM_READ) };
    if hr < 0 {
        return Err(hresult_error(hr, "IPersistFile::Load"));
    }

    let link_vtbl = link.vtbl::<IShellLinkWVtbl>();
    let mut target_buf = vec![0_u16; 1024];
    // SAFETY: Buffer capacity passed as i32; null WIN32_FIND_DATAW is allowed.
    // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
    let hr = unsafe {
        (link_vtbl.get_path)(
            link.0,
            target_buf.as_mut_ptr(),
            target_buf.len() as i32,
            null_mut(),
            SLGP_RAWPATH,
        )
    };
    if hr < 0 {
        return Err(hresult_error(hr, "IShellLinkW::GetPath"));
    }
    if hr == 1 {
        return Err(io::Error::other(
            "IShellLinkW::GetPath returned S_FALSE (empty or truncated path)",
        ));
    }

    let mut args_buf = vec![0_u16; 2048];
    // SAFETY: Buffer capacity passed as i32.
    // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
    let hr =
        unsafe { (link_vtbl.get_arguments)(link.0, args_buf.as_mut_ptr(), args_buf.len() as i32) };
    if hr < 0 {
        return Err(hresult_error(hr, "IShellLinkW::GetArguments"));
    }
    if hr == 1 {
        return Err(io::Error::other(
            "IShellLinkW::GetArguments returned S_FALSE (truncated arguments)",
        ));
    }

    let mut desc_buf = vec![0_u16; 1024];
    // SAFETY: Buffer capacity passed as i32.
    // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
    let hr = unsafe {
        (link_vtbl.get_description)(link.0, desc_buf.as_mut_ptr(), desc_buf.len() as i32)
    };
    if hr < 0 {
        return Err(hresult_error(hr, "IShellLinkW::GetDescription"));
    }
    if hr == 1 {
        return Err(io::Error::other(
            "IShellLinkW::GetDescription returned S_FALSE (truncated description)",
        ));
    }

    Ok((
        from_wide_buf(&target_buf),
        from_wide_buf(&args_buf),
        from_wide_buf(&desc_buf),
    ))
}

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Create a `.lnk` shortcut atomically without overwriting an existing file.
pub(crate) fn write_shortcut(
    path: &str,
    target: &str,
    arguments: &str,
    description: &str,
    working_directory: &str,
) -> io::Result<()> {
    let dest = Path::new(path);
    let parent = dest.parent().ok_or_else(|| {
        io::Error::new(io::ErrorKind::InvalidInput, "shortcut path has no parent")
    })?;

    let _com = ComGuard::enter()?;
    let link = create_shell_link()?;
    let link_vtbl = link.vtbl::<IShellLinkWVtbl>();

    let wide_target = to_wide(target)?;
    let wide_args = to_wide(arguments)?;
    let wide_desc = to_wide(description)?;
    let wide_dir = to_wide(working_directory)?;

    // SAFETY: All strings are NUL-terminated UTF-16 buffers outliving the calls.
    // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
    let set_path = unsafe { (link_vtbl.set_path)(link.0, wide_target.as_ptr()) };
    if set_path < 0 {
        return Err(hresult_error(set_path, "IShellLinkW::SetPath"));
    }
    // SAFETY: Valid COM pointer and NUL-terminated UTF-16 buffers.
    // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
    let hr = unsafe { (link_vtbl.set_arguments)(link.0, wide_args.as_ptr()) };
    if hr < 0 {
        return Err(hresult_error(hr, "IShellLinkW::SetArguments"));
    }
    // SAFETY: Valid COM pointer and NUL-terminated UTF-16 buffers.
    // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
    let hr = unsafe { (link_vtbl.set_description)(link.0, wide_desc.as_ptr()) };
    if hr < 0 {
        return Err(hresult_error(hr, "IShellLinkW::SetDescription"));
    }
    // SAFETY: Valid COM pointer and NUL-terminated UTF-16 buffers.
    // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
    let hr = unsafe { (link_vtbl.set_working_directory)(link.0, wide_dir.as_ptr()) };
    if hr < 0 {
        return Err(hresult_error(hr, "IShellLinkW::SetWorkingDirectory"));
    }

    // Reserve a unique temporary file in the destination directory.
    // SAFETY: Process ID getter takes no arguments.
    // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
    let pid = unsafe { GetCurrentProcessId() };
    let mut temp_wide = Vec::new();
    let mut reserved = None;
    for _ in 0..64 {
        let seq = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let candidate = parent.join(format!(".audioforge-{pid}-{seq}.tmp.lnk"));
        let wide = to_wide(&candidate.to_string_lossy())?;
        // SAFETY: CREATE_NEW fails if another process already owns the name.
        // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
        let handle = unsafe {
            CreateFileW(
                wide.as_ptr(),
                GENERIC_WRITE,
                0,
                null(),
                CREATE_NEW,
                FILE_ATTRIBUTE_NORMAL,
                null_mut(),
            )
        };
        if handle != INVALID_HANDLE_VALUE {
            reserved = Some(OwnedHandle(handle));
            temp_wide = wide;
            break;
        }
    }
    let Some(handle) = reserved else {
        return Err(io::Error::other(
            "could not reserve a temporary shortcut file",
        ));
    };
    drop(handle);
    let mut cleanup = TempFileGuard(temp_wide.clone());

    let persist = link.query_interface(&IID_IPERSIST_FILE)?;
    let persist_vtbl = persist.vtbl::<IPersistFileVtbl>();
    // SAFETY: Valid IPersistFile pointer and NUL-terminated UTF-16 temp path.
    // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
    let hr = unsafe { (persist_vtbl.save)(persist.0, temp_wide.as_ptr(), 1) };
    if hr < 0 {
        return Err(hresult_error(hr, "IPersistFile::Save"));
    }

    let wide_dest = to_wide(path)?;
    // MoveFileW refuses to overwrite an existing destination file.
    // SAFETY: Both paths are NUL-terminated UTF-16 strings.
    // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
    if unsafe { MoveFileW(temp_wide.as_ptr(), wide_dest.as_ptr()) } == 0 {
        return Err(io::Error::last_os_error());
    }
    cleanup.0.clear();
    Ok(())
}

/// Set the process-wide Windows AppUserModelID for taskbar grouping.
pub(crate) fn set_app_user_model_id(app_id: &str) -> io::Result<()> {
    let wide = to_wide(app_id)?;
    // SAFETY: NUL-terminated UTF-16 app ID string.
    // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
    let hr = unsafe { SetCurrentProcessExplicitAppUserModelID(wide.as_ptr()) };
    if hr < 0 {
        return Err(hresult_error(hr, "SetCurrentProcessExplicitAppUserModelID"));
    }
    Ok(())
}

/// Extract `(hicon_large, hicon_small)` from an executable/icon resource as
/// full pointer-width integers so handles above 32 bits never overflow.
pub(crate) fn extract_icons(path: &str, index: i32) -> Option<(usize, usize)> {
    let wide = to_wide(path).ok()?;
    let mut large: Hicon = null_mut();
    let mut small: Hicon = null_mut();
    // SAFETY: Valid UTF-16 path and output icon slots.
    // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
    let extracted = unsafe { ExtractIconExW(wide.as_ptr(), index, &mut large, &mut small, 1) };
    if extracted == 0 || extracted == u32::MAX {
        return None;
    }
    Some((large as usize, small as usize))
}

/// Destroy a Win32 `HICON` handle returned by `extract_icons`.
pub fn destroy_icon(hicon: usize) -> bool {
    if hicon == 0 {
        return false;
    }
    // SAFETY: Caller passes an owned HICON handle returned by ExtractIconExW.
    // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
    unsafe { DestroyIcon(hicon as Hicon) != 0 }
}

/// Send `WM_SETICON` using pointer-width `HWND`, `WPARAM`, and `LPARAM` types
/// (prevents issue #239 where 64-bit `HICON` handles overflowed `c_int`).
pub(crate) fn set_window_icon(hwnd: usize, icon_type: usize, hicon: usize) -> isize {
    // SAFETY: Caller passes the live window handle and extracted icon handle.
    // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
    unsafe { SendMessageW(hwnd as Hwnd, WM_SETICON, icon_type, hicon as isize) }
}

/// Set Explorer taskbar relaunch metadata on a top-level window via `IPropertyStore`.
pub(crate) fn set_taskbar_properties(
    hwnd: usize,
    app_id: &str,
    relaunch_command: &str,
    display_name: &str,
    icon_resource: &str,
) -> io::Result<()> {
    let _com = ComGuard::enter()?;
    let mut raw: *mut c_void = null_mut();
    // SAFETY: Queries the window's property store; freed by ComPtr on drop.
    // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
    let hr = unsafe { SHGetPropertyStoreForWindow(hwnd as Hwnd, &IID_IPROPERTY_STORE, &mut raw) };
    if hr < 0 || raw.is_null() {
        return Err(hresult_error(hr, "SHGetPropertyStoreForWindow"));
    }
    let store = ComPtr(raw);
    let vtbl = store.vtbl::<IPropertyStoreVtbl>();

    let entries = [
        (&PKEY_APP_USER_MODEL_ID, to_wide(app_id)?),
        (
            &PKEY_APP_USER_MODEL_RELAUNCH_COMMAND,
            to_wide(relaunch_command)?,
        ),
        (
            &PKEY_APP_USER_MODEL_RELAUNCH_DISPLAY_NAME_RESOURCE,
            to_wide(display_name)?,
        ),
        (
            &PKEY_APP_USER_MODEL_RELAUNCH_ICON_RESOURCE,
            to_wide(icon_resource)?,
        ),
    ];

    for (key, value) in &entries {
        let propvar = PropVariant {
            vt: VT_LPWSTR,
            reserved1: 0,
            reserved2: 0,
            reserved3: 0,
            // `IPropertyStore::SetValue` copies the string during the call.
            ptr_val: value.as_ptr() as *mut u16,
            pad: 0,
        };
        // SAFETY: Both `key` and `value` stay alive for the synchronous call.
        // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
        let hr = unsafe { (vtbl.set_value)(store.0, *key, &propvar) };
        if hr < 0 {
            return Err(hresult_error(hr, "IPropertyStore::SetValue"));
        }
    }

    // SAFETY: Commits all four properties on the owned store.
    // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
    let hr = unsafe { (vtbl.commit)(store.0) };
    if hr < 0 {
        return Err(hresult_error(hr, "IPropertyStore::Commit"));
    }
    Ok(())
}

/// Query Windows client-area animation preference.
///
/// Returns `Some(true)` when reduced motion is requested (animations off),
/// `Some(false)` when animations are enabled, or `None` if the query fails.
pub(crate) fn reduced_motion() -> Option<bool> {
    let mut enabled: Bool = 1;
    // SAFETY: `pv_param` points to a valid `BOOL` matching SPI_GETCLIENTAREAANIMATION.
    // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
    let ok = unsafe {
        SystemParametersInfoW(
            SPI_GETCLIENTAREAANIMATION,
            0,
            (&mut enabled as *mut Bool).cast(),
            0,
        )
    };
    if ok == 0 {
        return None;
    }
    Some(enabled == 0)
}

/// Query `HKCU\Software\Microsoft\Windows\CurrentVersion\Themes\Personalize\EnableTransparency`.
///
/// Returns `Some(true)` when transparency is enabled, `Some(false)` when `0`,
/// or `None` when the key/value is absent or unreadable.
pub(crate) fn transparency_enabled() -> Option<bool> {
    let subkey = to_wide(r"Software\Microsoft\Windows\CurrentVersion\Themes\Personalize").ok()?;
    let value_name = to_wide("EnableTransparency").ok()?;
    let mut hkey_raw: Hkey = null_mut();
    // SAFETY: Standard HKCU read-only registry query; closed by OwnedRegKey.
    // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
    let status = unsafe {
        RegOpenKeyExW(
            HKEY_CURRENT_USER,
            subkey.as_ptr(),
            0,
            KEY_READ,
            &mut hkey_raw,
        )
    };
    if status != 0 || hkey_raw.is_null() {
        return None;
    }
    let key = OwnedRegKey(hkey_raw);

    let mut reg_type = 0_u32;
    let mut data = 0_u32;
    let mut data_len = std::mem::size_of::<u32>() as u32;
    // SAFETY: Buffer holds exactly one DWORD matching `data_len`.
    // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
    let status = unsafe {
        RegQueryValueExW(
            key.0,
            value_name.as_ptr(),
            null_mut(),
            &mut reg_type,
            (&mut data as *mut u32).cast(),
            &mut data_len,
        )
    };
    if status != 0 || reg_type != REG_DWORD || data_len != std::mem::size_of::<u32>() as u32 {
        return None;
    }
    Some(data != 0)
}

/// Return Windows High Contrast system colors while a contrast theme is on.
pub(crate) fn contrast_colors() -> Option<HashMap<String, String>> {
    let mut info = HighContrastW {
        cb_size: std::mem::size_of::<HighContrastW>() as u32,
        dw_flags: 0,
        lpsz_default_scheme: null_mut(),
    };
    // SAFETY: `info.cb_size` matches `sizeof(HIGHCONTRASTW)`.
    // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
    let ok = unsafe {
        SystemParametersInfoW(
            SPI_GETHIGHCONTRAST,
            info.cb_size,
            (&mut info as *mut HighContrastW).cast(),
            0,
        )
    };
    if ok == 0 || (info.dw_flags & HCF_HIGHCONTRASTON) == 0 {
        return None;
    }

    let color = |index: i32| {
        // SAFETY: Pure color lookup for standard Win32 COLOR_* constants.
        // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
        colorref_to_hex(unsafe { GetSysColor(index) })
    };

    let mut map = HashMap::with_capacity(5);
    map.insert("window".to_string(), color(COLOR_WINDOW));
    map.insert("window_text".to_string(), color(COLOR_WINDOWTEXT));
    map.insert("gray_text".to_string(), color(COLOR_GRAYTEXT));
    map.insert("highlight".to_string(), color(COLOR_HIGHLIGHT));
    map.insert("highlight_text".to_string(), color(COLOR_HIGHLIGHTTEXT));
    Some(map)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn current_user_sid_returns_windows_sid() {
        let sid = current_user_sid().expect("read process account SID");
        assert!(sid.starts_with("S-1-"), "unexpected SID: {sid}");
    }

    #[test]
    fn read_msg_handles_null_and_valid_pointer() {
        assert_eq!(read_msg(0), (0, 0, 0));
        let msg = WinMsg {
            hwnd: null_mut(),
            message: 0x0312,
            w_param: 0xAF01,
            l_param: 0x1234_5678,
            time: 0,
            pt_x: 0,
            pt_y: 0,
        };
        let ptr = &msg as *const WinMsg as usize;
        assert_eq!(read_msg(ptr), (0x0312, 0xAF01, 0x1234_5678));
    }

    #[test]
    fn colorref_formats_bbggrr_to_rgb_hex() {
        assert_eq!(colorref_to_hex(0x0030_2010), "#102030");
        assert_eq!(colorref_to_hex(0x00D0_E0F0), "#f0e0d0");
        assert_eq!(colorref_to_hex(0x0011_0000), "#000011");
    }

    #[test]
    fn startup_dir_returns_existing_folder() {
        let dir = startup_dir().expect("SHGetKnownFolderPath(FOLDERID_Startup)");
        assert!(
            Path::new(&dir).is_absolute(),
            "expected absolute path: {dir}"
        );
    }

    #[test]
    fn shortcut_roundtrip_and_exclusive_create() {
        let temp = std::env::temp_dir().join(format!("audioforge-shortcut-test-{}.lnk", unsafe {
            GetCurrentProcessId()
        }));
        let _ = std::fs::remove_file(&temp);
        let path_str = temp.to_string_lossy().into_owned();

        assert_eq!(
            read_shortcut(&path_str).unwrap_err().kind(),
            io::ErrorKind::NotFound
        );

        let exe = std::env::current_exe().expect("current_exe");
        let exe_str = exe.to_string_lossy().into_owned();
        let exe_dir = exe.parent().unwrap().to_string_lossy().into_owned();

        write_shortcut(
            &path_str,
            &exe_str,
            "--login-startup",
            "AudioForge login startup",
            &exe_dir,
        )
        .expect("write shortcut");

        let (target, args, desc) = read_shortcut(&path_str).expect("read shortcut");
        assert_eq!(target.to_lowercase(), exe_str.to_lowercase());
        assert_eq!(args, "--login-startup");
        assert_eq!(desc, "AudioForge login startup");

        // Writing over an existing shortcut must fail atomically.
        assert!(write_shortcut(&path_str, &exe_str, "--other", "other", &exe_dir,).is_err());

        let _ = std::fs::remove_file(&temp);
    }

    #[test]
    fn accessibility_queries_do_not_panic() {
        let _ = reduced_motion();
        let _ = transparency_enabled();
        let _ = contrast_colors();
    }

    #[test]
    fn hotkey_handles_are_pointer_width() {
        assert_eq!(
            std::mem::size_of::<usize>(),
            std::mem::size_of::<*mut c_void>()
        );
        assert_eq!(std::mem::size_of::<isize>(), std::mem::size_of::<Hicon>());
    }

    #[test]
    fn unregister_unused_hotkey_returns_false() {
        assert!(!unregister_hotkey(0xBEEF));
    }

    #[test]
    fn invalid_hotkey_preserves_os_error_code() {
        // Register an unused hotkey, then registering the same combo twice must
        // report ERROR_HOTKEY_ALREADY_REGISTERED (1409).
        let id = 0xBFE0;
        let _ = unregister_hotkey(id);
        let first = register_hotkey(id, 0x0001 | 0x0002 | 0x0004 | 0x0008 | 0x4000, 0x7B);
        if first.is_ok() {
            let second = register_hotkey(id + 1, 0x0001 | 0x0002 | 0x0004 | 0x0008 | 0x4000, 0x7B);
            let _ = unregister_hotkey(id);
            let _ = unregister_hotkey(id + 1);
            let err = second.expect_err("duplicate hotkey must fail");
            assert_eq!(err.raw_os_error(), Some(1409));
        }
    }

    #[test]
    fn propvariant_matches_win64_layout() {
        if cfg!(target_pointer_width = "64") {
            assert_eq!(std::mem::size_of::<PropVariant>(), 24);
        }
    }
}
