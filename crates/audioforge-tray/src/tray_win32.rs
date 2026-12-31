//! Minimal native Win32 hidden message window and `Shell_NotifyIconW` tray host.

use crate::hotkey::GlobalHotkeyConfig;
use audioforge_apo_ipc::MappedApoState;
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// Configuration required to run the resident tray host message loop.
pub struct TrayHostOptions {
    pub pipe_name: String,
    pub ui_exe: PathBuf,
    pub transport_mode: String,
    pub state: Arc<MappedApoState>,
    pub hotkey: GlobalHotkeyConfig,
    pub lock_mutes: bool,
}

/// Apply a Windows session lock transition to `state`.
///
/// Only records `lock_engaged_mute = true` when locking transitioned the mic
/// from unmuted to muted, so unlocking never unmutes a previously muted mic.
#[cfg(any(windows, test))]
fn apply_session_lock(state: &MappedApoState, lock_engaged_mute: &mut bool) -> bool {
    let newly_muted = state.update_params(|p| {
        let was_muted = p.output_muted != 0;
        p.output_muted = 1;
        !was_muted
    });
    if !*lock_engaged_mute {
        *lock_engaged_mute = newly_muted;
    }
    newly_muted
}

/// Apply a Windows session unlock transition to `state`.
///
/// Unmutes only when the matching session lock had engaged mute.
#[cfg(any(windows, test))]
fn apply_session_unlock(state: &MappedApoState, lock_engaged_mute: &mut bool) -> bool {
    if !*lock_engaged_mute {
        return false;
    }
    *lock_engaged_mute = false;
    state.update_params(|p| {
        p.output_muted = 0;
    });
    true
}

/// Classify a raw response returned by the open UI window pipe for `set-preset`.
#[cfg(any(windows, test))]
fn classify_ui_pipe_response(response: &str) -> Result<(), String> {
    let trimmed = response.trim();
    if trimmed.is_empty() {
        return Err("UI pipe returned an empty response".to_owned());
    }
    if trimmed == "ok" {
        return Ok(());
    }
    if let Some(err) = trimmed.strip_prefix("error:") {
        let reason = err.trim();
        return Err(if reason.is_empty() {
            "UI pipe returned an error".to_owned()
        } else {
            reason.to_owned()
        });
    }
    if trimmed.starts_with('{') {
        let compact: String = trimmed
            .chars()
            .filter(|c| !c.is_ascii_whitespace())
            .collect();
        if compact.contains(r#""ok":true"#) {
            return Ok(());
        }
        if compact.contains(r#""ok":false"#) {
            if let Some(reason) = extract_json_error_field(trimmed) {
                return Err(reason);
            }
            return Err("UI pipe rejected set-preset".to_owned());
        }
    }
    Err(format!("unexpected UI pipe response: {trimmed}"))
}

#[cfg(any(windows, test))]
fn extract_json_error_field(json: &str) -> Option<String> {
    let marker = r#""error""#;
    let idx = json.find(marker)?;
    let after_key = json[idx + marker.len()..].trim_start();
    let after_colon = after_key.strip_prefix(':')?.trim_start();
    let rest = after_colon.strip_prefix('"')?;
    let mut out = String::new();
    let mut chars = rest.chars();
    while let Some(ch) = chars.next() {
        match ch {
            '"' => {
                let trimmed = out.trim();
                return (!trimmed.is_empty()).then(|| trimmed.to_owned());
            }
            '\\' => match chars.next()? {
                '"' => out.push('"'),
                '\\' => out.push('\\'),
                'n' => out.push('\n'),
                'r' => out.push('\r'),
                't' => out.push('\t'),
                other => out.push(other),
            },
            other => out.push(other),
        }
    }
    None
}

#[cfg(any(windows, test))]
enum ForwardOutcome {
    Accepted,
    Rejected(String),
    TransportError(String),
}

#[cfg(any(windows, test))]
fn resolve_set_preset_outcome(
    child_running: bool,
    forward: impl FnOnce() -> ForwardOutcome,
    spawn_fallback: impl FnOnce() -> Result<(), String>,
) -> Result<(), String> {
    let transport_err = if child_running {
        match forward() {
            ForwardOutcome::Accepted => return Ok(()),
            ForwardOutcome::Rejected(reason) => return Err(reason),
            ForwardOutcome::TransportError(err) => Some(err),
        }
    } else {
        None
    };

    match spawn_fallback() {
        Ok(()) => Ok(()),
        Err(spawn_err) => match transport_err {
            Some(pipe_err) => Err(format!(
                "UI pipe failed ({pipe_err}); fallback launch failed: {spawn_err}"
            )),
            None => Err(format!("fallback launch failed: {spawn_err}")),
        },
    }
}

/// Resolve `AudioForge.exe` from a configured path and the tray binary location.
///
/// Resolution order:
/// 1. Explicit `configured` path when non-empty and it exists (or is not the
///    default sibling path `<exe_dir>\AudioForge.exe`).
/// 2. Sibling `<exe_dir>\AudioForge.exe` (flat dev or bundle-root layout).
/// 3. Parent `<exe_dir>\..\AudioForge.exe` (PyInstaller `_internal\` layout).
pub fn resolve_ui_exe(configured: &Path, current_exe: Option<&Path>) -> PathBuf {
    let is_empty = configured.as_os_str().is_empty();
    if !is_empty && configured.exists() {
        return configured.to_path_buf();
    }

    let Some(exe_dir) = current_exe.and_then(Path::parent) else {
        return if is_empty {
            PathBuf::from("AudioForge.exe")
        } else {
            configured.to_path_buf()
        };
    };

    let sibling = exe_dir.join("AudioForge.exe");
    let is_default_sibling = configured == sibling;
    if is_empty || is_default_sibling {
        if sibling.exists() {
            return sibling;
        }
        if let Some(parent_dir) = exe_dir.parent() {
            let parent_exe = parent_dir.join("AudioForge.exe");
            if parent_exe.exists() {
                return parent_exe;
            }
        }
        return sibling;
    }

    configured.to_path_buf()
}

#[cfg(windows)]
mod imp {
    use super::*;
    use crate::hotkey::{GlobalMuteHotkey, HotkeyMode, HOTKEY_ID_MUTE};
    use crate::pipe_server::{send_pipe_command_to, CommandHandler, PipeServer};
    use crate::protocol::{
        derive_tray_view, format_status_response, write_json_string, IpcCommand, TrayView,
    };
    use crate::{
        current_user_ui_window_pipe_name, set_output_muted, toggle_aec_enabled, toggle_output_muted,
    };
    use audioforge_apo_ipc::{
        current_boot_id_hash, current_tick_ms, is_apo_alive, APO_HEARTBEAT_TIMEOUT_MS,
        APO_STATUS_FAULT_PASSTHROUGH,
    };
    use core::ffi::c_void;
    use core::mem::{size_of, zeroed};
    use core::ptr::{null, null_mut};
    use std::ffi::OsStr;
    use std::io;
    use std::os::windows::ffi::OsStrExt;
    use std::os::windows::io::AsRawHandle;
    use std::path::Path;
    use std::process::{Child, Command};
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::sync::mpsc::{self, SyncSender};
    use std::sync::Mutex;
    use std::time::Duration;

    type Bool = i32;
    type Hwnd = *mut c_void;
    type Hicon = *mut c_void;
    type Hmenu = *mut c_void;
    type Hmodule = *mut c_void;
    type WndProc = unsafe extern "system" fn(Hwnd, u32, usize, isize) -> isize;

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Guid(u32, u16, u16, [u8; 8]);

    #[repr(C)]
    struct Point {
        x: i32,
        y: i32,
    }

    #[repr(C)]
    struct WinMsg {
        hwnd: Hwnd,
        message: u32,
        w_param: usize,
        l_param: isize,
        time: u32,
        pt: Point,
    }

    #[repr(C)]
    struct WndClassExW {
        cb_size: u32,
        style: u32,
        lpfn_wnd_proc: WndProc,
        cb_cls_extra: i32,
        cb_wnd_extra: i32,
        h_instance: Hmodule,
        h_icon: Hicon,
        h_cursor: *mut c_void,
        hbr_background: *mut c_void,
        lpsz_menu_name: *const u16,
        lpsz_class_name: *const u16,
        h_icon_sm: Hicon,
    }

    #[repr(C)]
    struct NotifyIconDataW {
        cb_size: u32,
        h_wnd: Hwnd,
        u_id: u32,
        u_flags: u32,
        u_callback_message: u32,
        h_icon: Hicon,
        sz_tip: [u16; 128],
        dw_state: u32,
        dw_state_mask: u32,
        sz_info: [u16; 256],
        u_timeout_or_version: u32,
        sz_info_title: [u16; 64],
        dw_info_flags: u32,
        guid_item: Guid,
        h_balloon_icon: Hicon,
    }

    const WM_DESTROY: u32 = 0x0002;
    const WM_CLOSE: u32 = 0x0010;
    const WM_QUERYENDSESSION: u32 = 0x0011;
    const WM_ENDSESSION: u32 = 0x0016;
    const WM_NULL: u32 = 0x0000;
    const WM_TIMER: u32 = 0x0113;
    const WM_HOTKEY: u32 = 0x0312;
    const WM_LBUTTONDBLCLK: u32 = 0x0203;
    const WM_RBUTTONUP: u32 = 0x0205;
    const WM_CONTEXTMENU: u32 = 0x007B;
    const WM_WTSSESSION_CHANGE: u32 = 0x02B1;
    const WM_APP: u32 = 0x8000;

    const NOTIFY_FOR_THIS_SESSION: u32 = 0;
    const WTS_SESSION_LOCK: usize = 0x7;
    const WTS_SESSION_UNLOCK: usize = 0x8;

    const WM_TRAYICON: u32 = WM_APP + 1;
    const WM_PIPE_ACTIVATE: u32 = WM_APP + 2;
    const WM_PIPE_QUIT: u32 = WM_APP + 3;
    const WM_PIPE_TOGGLE_MUTE: u32 = WM_APP + 4;
    const WM_PIPE_WINDOW_CLOSING: u32 = WM_APP + 5;
    const WM_PIPE_SET_PRESET: u32 = WM_APP + 6;
    const WM_PIPE_SET_HOTKEY: u32 = WM_APP + 7;

    const GWLP_USERDATA: i32 = -21;
    const TIMER_ID: usize = 1;
    const HOLD_TIMER_ID: usize = 2;
    const POLL_INTERVAL_MS: u32 = 500;
    const TRAY_ICON_ID: u32 = 1;

    const NIF_MESSAGE: u32 = 0x0000_0001;
    const NIF_ICON: u32 = 0x0000_0002;
    const NIF_TIP: u32 = 0x0000_0004;
    const NIM_ADD: u32 = 0x0000_0000;
    const NIM_MODIFY: u32 = 0x0000_0001;
    const NIM_DELETE: u32 = 0x0000_0002;

    const MF_STRING: u32 = 0x0000;
    const MF_CHECKED: u32 = 0x0008;
    const MF_SEPARATOR: u32 = 0x0800;

    const TPM_RIGHTBUTTON: u32 = 0x0002;
    const TPM_BOTTOMALIGN: u32 = 0x0020;
    const TPM_NONOTIFY: u32 = 0x0080;
    const TPM_RETURNCMD: u32 = 0x0100;

    const SW_RESTORE: i32 = 9;
    const IDI_APPLICATION: *const u16 = 32_512 as *const u16;

    const IDM_OPEN: usize = 1001;
    const IDM_MUTE: usize = 1002;
    const IDM_BYPASS: usize = 1003;
    const IDM_QUIT: usize = 1004;

    const UI_PIPE_TIMEOUT_MS: u32 = 400;
    const PRESET_REPLY_TIMEOUT_MS: u64 = 2_500;
    const UI_QUIT_WAIT_MS: u32 = 1_500;
    const UI_CLOSE_FALLBACK_WAIT_MS: u32 = 500;
    const WAIT_OBJECT_0: u32 = 0;

    const CLASS_NAME: &str = "AudioForgeTrayHostWindow";

    struct PendingPresetUpdate {
        preset: String,
        reply: SyncSender<Result<String, String>>,
    }

    struct PendingHotkeyUpdate {
        config: GlobalHotkeyConfig,
        reply: SyncSender<Result<(), String>>,
    }

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetModuleHandleW(lp_module_name: *const u16) -> Hmodule;
        fn WaitForSingleObject(h_handle: *mut c_void, dw_milliseconds: u32) -> u32;
    }

    #[link(name = "user32")]
    unsafe extern "system" {
        fn RegisterClassExW(lp_wnd_class: *const WndClassExW) -> u16;
        fn UnregisterClassW(lp_class_name: *const u16, h_instance: Hmodule) -> Bool;
        fn CreateWindowExW(
            dw_ex_style: u32,
            lp_class_name: *const u16,
            lp_window_name: *const u16,
            dw_style: u32,
            x: i32,
            y: i32,
            n_width: i32,
            n_height: i32,
            h_wnd_parent: Hwnd,
            h_menu: Hmenu,
            h_instance: Hmodule,
            lp_param: *mut c_void,
        ) -> Hwnd;
        fn DestroyWindow(h_wnd: Hwnd) -> Bool;
        fn DefWindowProcW(h_wnd: Hwnd, msg: u32, w_param: usize, l_param: isize) -> isize;
        fn GetMessageW(
            lp_msg: *mut WinMsg,
            h_wnd: Hwnd,
            w_msg_filter_min: u32,
            w_msg_filter_max: u32,
        ) -> Bool;
        fn TranslateMessage(lp_msg: *const WinMsg) -> Bool;
        fn DispatchMessageW(lp_msg: *const WinMsg) -> isize;
        fn PostMessageW(h_wnd: Hwnd, msg: u32, w_param: usize, l_param: isize) -> Bool;
        fn PostQuitMessage(n_exit_code: i32);
        fn RegisterWindowMessageW(lp_string: *const u16) -> u32;
        fn SetTimer(
            h_wnd: Hwnd,
            n_id_event: usize,
            u_elapse: u32,
            lp_timer_func: *const c_void,
        ) -> usize;
        fn KillTimer(h_wnd: Hwnd, u_id_event: usize) -> Bool;
        fn LoadIconW(h_instance: Hmodule, lp_icon_name: *const u16) -> Hicon;
        fn DestroyIcon(h_icon: Hicon) -> Bool;
        fn CreatePopupMenu() -> Hmenu;
        fn AppendMenuW(
            h_menu: Hmenu,
            u_flags: u32,
            u_id_new_item: usize,
            lp_new_item: *const u16,
        ) -> Bool;
        fn TrackPopupMenu(
            h_menu: Hmenu,
            u_flags: u32,
            x: i32,
            y: i32,
            n_reserved: i32,
            h_wnd: Hwnd,
            prc_rect: *const c_void,
        ) -> Bool;
        fn DestroyMenu(h_menu: Hmenu) -> Bool;
        fn GetCursorPos(lp_point: *mut Point) -> Bool;
        fn SetForegroundWindow(h_wnd: Hwnd) -> Bool;
        fn EnumWindows(
            lp_enum_func: unsafe extern "system" fn(Hwnd, isize) -> Bool,
            l_param: isize,
        ) -> Bool;
        fn GetWindowThreadProcessId(h_wnd: Hwnd, lpdw_process_id: *mut u32) -> u32;
        fn IsWindow(h_wnd: Hwnd) -> Bool;
        fn IsWindowVisible(h_wnd: Hwnd) -> Bool;
        fn IsIconic(h_wnd: Hwnd) -> Bool;
        fn ShowWindow(h_wnd: Hwnd, n_cmd_show: i32) -> Bool;
        #[cfg(target_pointer_width = "64")]
        fn SetWindowLongPtrW(h_wnd: Hwnd, n_index: i32, dw_new_long: isize) -> isize;
        #[cfg(target_pointer_width = "64")]
        fn GetWindowLongPtrW(h_wnd: Hwnd, n_index: i32) -> isize;
        #[cfg(target_pointer_width = "32")]
        fn SetWindowLongW(h_wnd: Hwnd, n_index: i32, dw_new_long: i32) -> i32;
        #[cfg(target_pointer_width = "32")]
        fn GetWindowLongW(h_wnd: Hwnd, n_index: i32) -> i32;
    }

    #[link(name = "shell32")]
    unsafe extern "system" {
        fn Shell_NotifyIconW(dw_message: u32, lp_data: *const NotifyIconDataW) -> Bool;
        fn ExtractIconExW(
            lpsz_file: *const u16,
            n_icon_index: i32,
            phicon_large: *mut Hicon,
            phicon_small: *mut Hicon,
            n_icons: u32,
        ) -> u32;
    }

    #[link(name = "wtsapi32")]
    unsafe extern "system" {
        fn WTSRegisterSessionNotification(hwnd: Hwnd, dw_flags: u32) -> Bool;
        fn WTSUnRegisterSessionNotification(hwnd: Hwnd) -> Bool;
    }

    fn set_userdata(hwnd: Hwnd, value: isize) {
        #[cfg(target_pointer_width = "64")]
        // SAFETY: Valid window handle created by this thread.
        // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
        unsafe {
            SetWindowLongPtrW(hwnd, GWLP_USERDATA, value);
        }
        #[cfg(target_pointer_width = "32")]
        // SAFETY: Valid window handle created by this thread.
        // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
        unsafe {
            SetWindowLongW(hwnd, GWLP_USERDATA, value as i32);
        }
    }

    fn get_userdata(hwnd: Hwnd) -> isize {
        #[cfg(target_pointer_width = "64")]
        // SAFETY: Valid window handle.
        // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
        unsafe {
            GetWindowLongPtrW(hwnd, GWLP_USERDATA)
        }
        #[cfg(target_pointer_width = "32")]
        // SAFETY: Valid window handle.
        // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
        unsafe {
            GetWindowLongW(hwnd, GWLP_USERDATA) as isize
        }
    }

    fn to_wide(value: &str) -> Vec<u16> {
        OsStr::new(value)
            .encode_wide()
            .filter(|&c| c != 0)
            .chain(core::iter::once(0))
            .collect()
    }

    fn copy_wide_tip(dst: &mut [u16; 128], text: &str) {
        dst.fill(0);
        for (slot, unit) in dst.iter_mut().take(127).zip(OsStr::new(text).encode_wide()) {
            *slot = unit;
        }
    }

    fn load_tray_icon(ui_exe: &Path) -> (Hicon, bool) {
        if ui_exe.exists() {
            let wide = to_wide(&ui_exe.to_string_lossy());
            let mut large: Hicon = null_mut();
            let mut small: Hicon = null_mut();
            // SAFETY: NUL-terminated path and valid output slots.
            // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
            let count = unsafe { ExtractIconExW(wide.as_ptr(), 0, &mut large, &mut small, 1) };
            if count > 0 {
                if !small.is_null() {
                    if !large.is_null() {
                        // SAFETY: Unused extracted icon handle.
                        // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
                        unsafe { DestroyIcon(large) };
                    }
                    return (small, true);
                }
                if !large.is_null() {
                    return (large, true);
                }
            }
        }
        // SAFETY: Stock system icon handle must not be destroyed.
        // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
        let stock = unsafe { LoadIconW(null_mut(), IDI_APPLICATION) };
        (stock, false)
    }

    struct StateSnapshot {
        alive: bool,
        muted: bool,
        bypass: bool,
        fault_passthrough: bool,
    }

    fn read_snapshot(state: &MappedApoState) -> StateSnapshot {
        let params = state.try_read_params();
        let telemetry = state.try_read_telemetry();
        let now_tick = current_tick_ms();
        let boot_hash = current_boot_id_hash();

        let (alive, fault_passthrough) = match telemetry {
            Some(tel) => (
                is_apo_alive(&tel, now_tick, boot_hash, APO_HEARTBEAT_TIMEOUT_MS),
                tel.apo_status == APO_STATUS_FAULT_PASSTHROUGH,
            ),
            None => (false, false),
        };
        let (muted, bypass) = match params {
            Some(p) => (p.output_muted != 0, p.bypass != 0),
            None => (false, false),
        };
        StateSnapshot {
            alive,
            muted,
            bypass,
            fault_passthrough,
        }
    }

    unsafe extern "system" fn enum_focus_proc(hwnd: Hwnd, l_param: isize) -> Bool {
        let target_pid = l_param as u32;
        if IsWindowVisible(hwnd) == 0 {
            return 1;
        }
        let mut window_pid = 0_u32;
        GetWindowThreadProcessId(hwnd, &mut window_pid);
        if window_pid == target_pid {
            if IsIconic(hwnd) != 0 {
                ShowWindow(hwnd, SW_RESTORE);
            }
            SetForegroundWindow(hwnd);
            return 0;
        }
        1
    }

    fn focus_process_window(pid: u32) {
        // SAFETY: `pid` is passed by value as `l_param`; callback stops after focusing first visible window.
        // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
        unsafe {
            EnumWindows(enum_focus_proc, pid as isize);
        }
    }

    unsafe extern "system" fn enum_close_proc(hwnd: Hwnd, l_param: isize) -> Bool {
        let target_pid = l_param as u32;
        let mut window_pid = 0_u32;
        GetWindowThreadProcessId(hwnd, &mut window_pid);
        if window_pid == target_pid {
            PostMessageW(hwnd, WM_CLOSE, 0, 0);
        }
        1
    }

    fn close_process_windows(pid: u32) {
        // SAFETY: `pid` is passed by value as `l_param`; posts `WM_CLOSE` to matching top-level windows.
        // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
        unsafe {
            EnumWindows(enum_close_proc, pid as isize);
        }
    }

    fn wait_for_process_handle(handle: *mut c_void, timeout_ms: u32) -> bool {
        if handle.is_null() {
            return true;
        }
        // SAFETY: Valid process handle borrowed from `std::process::Child`.
        // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
        unsafe { WaitForSingleObject(handle, timeout_ms) == WAIT_OBJECT_0 }
    }

    fn format_set_preset_payload(preset_name: &str) -> String {
        let mut payload = String::from(r#"{"cmd":"set-preset","preset":"#);
        write_json_string(&mut payload, preset_name);
        payload.push_str("}\n");
        payload
    }

    struct TrayContext {
        hwnd: Hwnd,
        hwnd_atomic: Arc<AtomicUsize>,
        state: Arc<MappedApoState>,
        ui_exe: PathBuf,
        transport_mode: String,
        icon: Hicon,
        owns_icon: bool,
        icon_added: bool,
        taskbar_created_msg: u32,
        last_view: Option<TrayView>,
        ui_child: Option<Child>,
        ui_running: Arc<AtomicBool>,
        hotkey: GlobalMuteHotkey,
        lock_mutes: bool,
        lock_engaged_mute: bool,
        wts_registered: bool,
        pending_preset: Arc<Mutex<Option<PendingPresetUpdate>>>,
        pending_hotkey: Arc<Mutex<Option<PendingHotkeyUpdate>>>,
        last_preset: Option<String>,
    }

    impl TrayContext {
        fn build_nid(&self, tooltip: &str) -> NotifyIconDataW {
            // SAFETY: All-zero initialization is valid for `NOTIFYICONDATAW`.
            // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
            let mut nid: NotifyIconDataW = unsafe { zeroed() };
            nid.cb_size = size_of::<NotifyIconDataW>() as u32;
            nid.h_wnd = self.hwnd;
            nid.u_id = TRAY_ICON_ID;
            nid.u_flags = NIF_MESSAGE | NIF_ICON | NIF_TIP;
            nid.u_callback_message = WM_TRAYICON;
            nid.h_icon = self.icon;
            copy_wide_tip(&mut nid.sz_tip, tooltip);
            nid
        }

        fn add_icon(&mut self) {
            let snap = read_snapshot(&self.state);
            let view = derive_tray_view(
                snap.alive,
                snap.muted,
                snap.bypass,
                snap.fault_passthrough,
                &self.transport_mode,
            );
            let nid = self.build_nid(&view.tooltip);
            // SAFETY: Valid populated `NOTIFYICONDATAW` bound to `self.hwnd`.
            // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
            if unsafe { Shell_NotifyIconW(NIM_ADD, &nid) } != 0 {
                self.icon_added = true;
                self.last_view = Some(view);
            }
        }

        fn remove_icon(&mut self) {
            if !self.icon_added {
                return;
            }
            let nid = self.build_nid("");
            // SAFETY: Removes previously added icon for `self.hwnd`.
            // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
            unsafe { Shell_NotifyIconW(NIM_DELETE, &nid) };
            self.icon_added = false;
        }

        fn refresh_ui_child_state(&mut self) {
            let still_running = match self.ui_child.as_mut() {
                Some(child) => match child.try_wait() {
                    Ok(None) => true,
                    Ok(Some(_)) | Err(_) => {
                        self.ui_child = None;
                        false
                    }
                },
                None => false,
            };
            self.ui_running.store(still_running, Ordering::Release);
        }

        fn update_tray_if_changed(&mut self) {
            self.refresh_ui_child_state();
            if !self.icon_added {
                return;
            }
            let snap = read_snapshot(&self.state);
            let view = derive_tray_view(
                snap.alive,
                snap.muted,
                snap.bypass,
                snap.fault_passthrough,
                &self.transport_mode,
            );
            if self.last_view.as_ref() == Some(&view) {
                return;
            }
            let nid = self.build_nid(&view.tooltip);
            // SAFETY: Modifies existing tray icon tooltip without re-adding.
            // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
            unsafe { Shell_NotifyIconW(NIM_MODIFY, &nid) };
            self.last_view = Some(view);
        }

        fn activate_or_spawn_ui(&mut self) {
            self.refresh_ui_child_state();
            if let Some(child) = self.ui_child.as_ref() {
                focus_process_window(child.id());
                return;
            }
            if let Ok(child) = Command::new(&self.ui_exe).arg("--ui-window").spawn() {
                self.ui_child = Some(child);
                self.ui_running.store(true, Ordering::Release);
            }
        }

        fn is_child_running(&mut self) -> bool {
            self.refresh_ui_child_state();
            self.ui_child.is_some()
        }

        fn close_ui_child_gracefully(&mut self) {
            if !self.is_child_running() {
                return;
            }
            if let Ok(pipe) = current_user_ui_window_pipe_name() {
                let _ = send_pipe_command_to(&pipe, "quit\n", UI_PIPE_TIMEOUT_MS);
            }
            let Some(mut child) = self.ui_child.take() else {
                self.ui_running.store(false, Ordering::Release);
                return;
            };
            let pid = child.id();
            let proc_handle = child.as_raw_handle();
            if wait_for_process_handle(proc_handle, UI_QUIT_WAIT_MS) {
                let _ = child.try_wait();
                self.ui_running.store(false, Ordering::Release);
                return;
            }
            close_process_windows(pid);
            let _ = wait_for_process_handle(proc_handle, UI_CLOSE_FALLBACK_WAIT_MS);
            let _ = child.try_wait();
            self.ui_running.store(false, Ordering::Release);
        }

        fn unregister_wts(&mut self) {
            if self.wts_registered && !self.hwnd.is_null() {
                // SAFETY: Matches the successful `WTSRegisterSessionNotification` call in `run`.
                // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
                unsafe { WTSUnRegisterSessionNotification(self.hwnd) };
                self.wts_registered = false;
            }
        }

        fn handle_session_lock(&mut self) {
            apply_session_lock(&self.state, &mut self.lock_engaged_mute);
            self.update_tray_if_changed();
        }

        fn handle_session_unlock(&mut self) {
            apply_session_unlock(&self.state, &mut self.lock_engaged_mute);
            self.update_tray_if_changed();
        }

        fn handle_set_preset(&mut self) {
            let update = self
                .pending_preset
                .lock()
                .ok()
                .and_then(|mut slot| slot.take());
            let Some(req) = update else {
                return;
            };
            let preset_name = req.preset;
            let child_running = self.is_child_running();
            let ui_exe = self.ui_exe.clone();
            let mut spawned_child: Option<Child> = None;
            let mut forwarded_ok = false;

            let result = resolve_set_preset_outcome(
                child_running,
                || {
                    let payload = format_set_preset_payload(&preset_name);
                    let pipe_reply = current_user_ui_window_pipe_name()
                        .and_then(|pipe| send_pipe_command_to(&pipe, &payload, UI_PIPE_TIMEOUT_MS));
                    match pipe_reply {
                        Ok(reply) => match classify_ui_pipe_response(&reply) {
                            Ok(()) => {
                                forwarded_ok = true;
                                ForwardOutcome::Accepted
                            }
                            Err(reason) => ForwardOutcome::Rejected(reason),
                        },
                        Err(err) => ForwardOutcome::TransportError(err),
                    }
                },
                || {
                    let child = Command::new(&ui_exe)
                        .args(["--ui-window", "--apply-preset", &preset_name])
                        .spawn()
                        .map_err(|err| format!("failed to launch {}: {err}", ui_exe.display()))?;
                    spawned_child = Some(child);
                    Ok(())
                },
            );

            let response = match result {
                Ok(()) => {
                    self.last_preset = Some(preset_name.clone());
                    if forwarded_ok {
                        if let Some(child) = self.ui_child.as_ref() {
                            focus_process_window(child.id());
                        }
                    } else if let Some(child) = spawned_child {
                        self.ui_child = Some(child);
                        self.ui_running.store(true, Ordering::Release);
                    }
                    Ok(preset_name)
                }
                Err(err) => Err(err),
            };
            let _ = req.reply.send(response);
        }

        fn handle_set_hotkey(&mut self) {
            let update = self
                .pending_hotkey
                .lock()
                .ok()
                .and_then(|mut slot| slot.take());
            if let Some(req) = update {
                let result = self.hotkey.apply(req.config);
                let _ = req.reply.send(result);
            }
        }

        fn toggle_bypass(&mut self) {
            self.state.update_params(|params| {
                params.bypass = u8::from(params.bypass == 0);
            });
            self.update_tray_if_changed();
        }

        fn show_context_menu(&mut self) {
            let snap = read_snapshot(&self.state);
            // SAFETY: Creates a temporary popup menu destroyed before returning.
            // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
            let menu = unsafe { CreatePopupMenu() };
            if menu.is_null() {
                return;
            }

            let open_label = to_wide("Open AudioForge");
            let mute_label = to_wide(if snap.muted { "Unmute" } else { "Mute" });
            let bypass_label = to_wide("Bypass Processing");
            let quit_label = to_wide("Quit");
            let mute_flags = MF_STRING | if snap.muted { MF_CHECKED } else { 0 };
            let bypass_flags = MF_STRING | if snap.bypass { MF_CHECKED } else { 0 };

            // SAFETY: Valid menu handle and NUL-terminated UTF-16 labels.
            // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
            unsafe {
                AppendMenuW(menu, MF_STRING, IDM_OPEN, open_label.as_ptr());
                AppendMenuW(menu, mute_flags, IDM_MUTE, mute_label.as_ptr());
                AppendMenuW(menu, bypass_flags, IDM_BYPASS, bypass_label.as_ptr());
                AppendMenuW(menu, MF_SEPARATOR, 0, null());
                AppendMenuW(menu, MF_STRING, IDM_QUIT, quit_label.as_ptr());
            }

            let mut pt = Point { x: 0, y: 0 };
            // SAFETY: Output cursor coordinates in screen space.
            // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
            unsafe {
                GetCursorPos(&mut pt);
                // Required by MSDN so clicking outside dismisses the tray popup menu.
                SetForegroundWindow(self.hwnd);
            }

            // SAFETY: `TPM_RETURNCMD` returns the selected item ID synchronously.
            // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
            let selected = unsafe {
                TrackPopupMenu(
                    menu,
                    TPM_RIGHTBUTTON | TPM_BOTTOMALIGN | TPM_NONOTIFY | TPM_RETURNCMD,
                    pt.x,
                    pt.y,
                    0,
                    self.hwnd,
                    null(),
                )
            } as usize;

            // SAFETY: Post `WM_NULL` to finalize menu dismissal and free menu resources.
            // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
            unsafe {
                PostMessageW(self.hwnd, WM_NULL, 0, 0);
                DestroyMenu(menu);
            }

            match selected {
                IDM_OPEN => self.activate_or_spawn_ui(),
                IDM_MUTE => {
                    let _ = toggle_output_muted(&self.state);
                    self.update_tray_if_changed();
                }
                IDM_BYPASS => self.toggle_bypass(),
                IDM_QUIT => {
                    // SAFETY: Triggers clean teardown via `WM_CLOSE` -> `WM_DESTROY`.
                    // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
                    unsafe { PostMessageW(self.hwnd, WM_CLOSE, 0, 0) };
                }
                _ => {}
            }
        }
    }

    impl Drop for TrayContext {
        fn drop(&mut self) {
            self.unregister_wts();
            self.hotkey.unregister();
            self.remove_icon();
            if self.owns_icon && !self.icon.is_null() {
                // SAFETY: Icon was extracted via `ExtractIconExW`.
                // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
                unsafe { DestroyIcon(self.icon) };
                self.icon = null_mut();
            }
        }
    }

    unsafe extern "system" fn wnd_proc(
        hwnd: Hwnd,
        msg: u32,
        w_param: usize,
        l_param: isize,
    ) -> isize {
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let ctx_ptr = get_userdata(hwnd) as *mut TrayContext;
            if ctx_ptr.is_null() {
                return DefWindowProcW(hwnd, msg, w_param, l_param);
            }
            let ctx = &mut *ctx_ptr;

            if msg == ctx.taskbar_created_msg && ctx.taskbar_created_msg != 0 {
                ctx.icon_added = false;
                ctx.add_icon();
                return 0;
            }

            match msg {
                WM_TIMER if w_param == TIMER_ID => {
                    ctx.update_tray_if_changed();
                    0
                }
                WM_TIMER if w_param == HOLD_TIMER_ID => {
                    if ctx.hotkey.poll_hold_release(&ctx.state).is_some() {
                        ctx.update_tray_if_changed();
                    }
                    0
                }
                WM_HOTKEY if w_param == HOTKEY_ID_MUTE as usize => {
                    if ctx.hotkey.handle_wm_hotkey(&ctx.state).is_some() {
                        ctx.update_tray_if_changed();
                    }
                    0
                }
                WM_WTSSESSION_CHANGE if ctx.lock_mutes => {
                    match w_param {
                        WTS_SESSION_LOCK => ctx.handle_session_lock(),
                        WTS_SESSION_UNLOCK => ctx.handle_session_unlock(),
                        _ => {}
                    }
                    0
                }
                WM_TRAYICON => {
                    let event = (l_param as usize & 0xFFFF) as u32;
                    match event {
                        WM_LBUTTONDBLCLK => {
                            ctx.activate_or_spawn_ui();
                            0
                        }
                        WM_RBUTTONUP | WM_CONTEXTMENU => {
                            ctx.show_context_menu();
                            0
                        }
                        _ => 0,
                    }
                }
                WM_PIPE_ACTIVATE => {
                    ctx.activate_or_spawn_ui();
                    0
                }
                WM_PIPE_TOGGLE_MUTE => {
                    ctx.update_tray_if_changed();
                    0
                }
                WM_PIPE_WINDOW_CLOSING => {
                    ctx.refresh_ui_child_state();
                    0
                }
                WM_PIPE_SET_PRESET => {
                    ctx.handle_set_preset();
                    0
                }
                WM_PIPE_SET_HOTKEY => {
                    ctx.handle_set_hotkey();
                    0
                }
                WM_PIPE_QUIT | WM_CLOSE => {
                    ctx.close_ui_child_gracefully();
                    DestroyWindow(hwnd);
                    0
                }
                WM_QUERYENDSESSION => 1,
                WM_ENDSESSION => {
                    if w_param != 0 {
                        ctx.hwnd_atomic.store(0, Ordering::Release);
                        ctx.unregister_wts();
                        ctx.hotkey.unregister();
                        KillTimer(hwnd, TIMER_ID);
                        KillTimer(hwnd, HOLD_TIMER_ID);
                        ctx.remove_icon();
                        PostQuitMessage(0);
                    }
                    0
                }
                WM_DESTROY => {
                    ctx.hwnd_atomic.store(0, Ordering::Release);
                    ctx.unregister_wts();
                    ctx.hotkey.unregister();
                    KillTimer(hwnd, TIMER_ID);
                    KillTimer(hwnd, HOLD_TIMER_ID);
                    ctx.remove_icon();
                    PostQuitMessage(0);
                    0
                }
                _ => DefWindowProcW(hwnd, msg, w_param, l_param),
            }
        }));
        result.unwrap_or(0)
    }

    struct ClassGuard {
        class_wide: Vec<u16>,
        h_instance: Hmodule,
        registered: bool,
    }

    impl Drop for ClassGuard {
        fn drop(&mut self) {
            if self.registered {
                // SAFETY: Matches the successful `RegisterClassExW` call in `run`.
                // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
                unsafe { UnregisterClassW(self.class_wide.as_ptr(), self.h_instance) };
                self.registered = false;
            }
        }
    }

    struct WindowGuard {
        hwnd: Hwnd,
        hwnd_atomic: Arc<AtomicUsize>,
        wts_registered: bool,
        ctx: Option<Box<TrayContext>>,
    }

    impl Drop for WindowGuard {
        fn drop(&mut self) {
            self.hwnd_atomic.store(0, Ordering::Release);
            if !self.hwnd.is_null() {
                // SAFETY: Check handle validity before tearing down WTS notification,
                // shell icon, hotkey, timers, `GWLP_USERDATA`, and the window itself.
                // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
                if unsafe { IsWindow(self.hwnd) } != 0 {
                    if let Some(ctx) = self.ctx.as_mut() {
                        ctx.unregister_wts();
                        self.wts_registered = false;
                        ctx.hotkey.unregister();
                        ctx.remove_icon();
                    } else if self.wts_registered {
                        // SAFETY: Matches the successful `WTSRegisterSessionNotification` call in `run`.
                        // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
                        unsafe { WTSUnRegisterSessionNotification(self.hwnd) };
                        self.wts_registered = false;
                    }
                    // SAFETY: Stop timers owned by this window before clearing `GWLP_USERDATA`.
                    // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
                    unsafe {
                        KillTimer(self.hwnd, TIMER_ID);
                        KillTimer(self.hwnd, HOLD_TIMER_ID);
                    }
                    set_userdata(self.hwnd, 0);
                    // SAFETY: Destroy window strictly before dropping `TrayContext` or
                    // unregistering its class.
                    // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
                    unsafe { DestroyWindow(self.hwnd) };
                }
            }
            drop(self.ctx.take());
        }
    }

    pub(super) fn run(options: TrayHostOptions) -> Result<(), String> {
        let class_wide = to_wide(CLASS_NAME);
        let window_title = to_wide("AudioForge Tray Host");
        let taskbar_msg_name = to_wide("TaskbarCreated");

        // SAFETY: Query module handle for the current executable.
        // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
        let h_instance = unsafe { GetModuleHandleW(null()) };
        // SAFETY: Register Explorer restart notification message.
        // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
        let taskbar_created_msg = unsafe { RegisterWindowMessageW(taskbar_msg_name.as_ptr()) };

        let wc = WndClassExW {
            cb_size: size_of::<WndClassExW>() as u32,
            style: 0,
            lpfn_wnd_proc: wnd_proc,
            cb_cls_extra: 0,
            cb_wnd_extra: 0,
            h_instance,
            h_icon: null_mut(),
            h_cursor: null_mut(),
            hbr_background: null_mut(),
            lpsz_menu_name: null(),
            lpsz_class_name: class_wide.as_ptr(),
            h_icon_sm: null_mut(),
        };

        // SAFETY: Registers a private window class for the hidden tray host window.
        // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
        if unsafe { RegisterClassExW(&wc) } == 0 {
            return Err(format!(
                "RegisterClassExW failed: {}",
                io::Error::last_os_error()
            ));
        }
        let class_guard = ClassGuard {
            class_wide,
            h_instance,
            registered: true,
        };

        // Hidden top-level window (NOT `HWND_MESSAGE`) so Windows delivers
        // broadcast messages: `WM_QUERYENDSESSION`, `WM_ENDSESSION`, and `TaskbarCreated`.
        // SAFETY: Valid registered class name and zeroed hidden style.
        // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
        let hwnd = unsafe {
            CreateWindowExW(
                0,
                class_guard.class_wide.as_ptr(),
                window_title.as_ptr(),
                0,
                0,
                0,
                0,
                0,
                null_mut(),
                null_mut(),
                h_instance,
                null_mut(),
            )
        };
        if hwnd.is_null() {
            return Err(format!(
                "CreateWindowExW failed: {}",
                io::Error::last_os_error()
            ));
        }

        let current_exe = std::env::current_exe().ok();
        let ui_exe = resolve_ui_exe(&options.ui_exe, current_exe.as_deref());
        let (icon, owns_icon) = load_tray_icon(&ui_exe);
        let hwnd_atomic = Arc::new(AtomicUsize::new(hwnd as usize));
        let ui_running = Arc::new(AtomicBool::new(false));
        let pending_preset = Arc::new(Mutex::new(None));
        let pending_hotkey = Arc::new(Mutex::new(None));
        let mut hotkey = GlobalMuteHotkey::new(hwnd as usize, HOLD_TIMER_ID);
        if options.hotkey.enabled {
            if let Err(err) = hotkey.apply(options.hotkey) {
                eprintln!("audioforge-tray: failed to register initial global hotkey: {err}");
            }
        }

        let wts_registered = if options.lock_mutes {
            // SAFETY: Valid hidden top-level window handle owned by this thread.
            // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
            let ok = unsafe { WTSRegisterSessionNotification(hwnd, NOTIFY_FOR_THIS_SESSION) };
            if ok == 0 {
                eprintln!(
                    "audioforge-tray: WTSRegisterSessionNotification failed: {}",
                    io::Error::last_os_error()
                );
                false
            } else {
                true
            }
        } else {
            false
        };

        let mut ctx = Box::new(TrayContext {
            hwnd,
            hwnd_atomic: Arc::clone(&hwnd_atomic),
            state: Arc::clone(&options.state),
            ui_exe,
            transport_mode: options.transport_mode,
            icon,
            owns_icon,
            icon_added: false,
            taskbar_created_msg,
            last_view: None,
            ui_child: None,
            ui_running: Arc::clone(&ui_running),
            hotkey,
            lock_mutes: options.lock_mutes,
            lock_engaged_mute: false,
            wts_registered,
            pending_preset: Arc::clone(&pending_preset),
            pending_hotkey: Arc::clone(&pending_hotkey),
            last_preset: None,
        });
        ctx.add_icon();

        // Guard owns `hwnd` and `ctx` before starting `PipeServer` so startup
        // failures cleanly tear down timers, `GWLP_USERDATA`, tray icon, hotkey,
        // WTS registration, and `hwnd` before `class_guard` unregisters the class.
        let mut window_guard = WindowGuard {
            hwnd,
            hwnd_atomic: Arc::clone(&hwnd_atomic),
            wts_registered,
            ctx: Some(ctx),
        };
        let ctx_ptr: *mut TrayContext = window_guard
            .ctx
            .as_deref_mut()
            .expect("TrayContext initialized")
            as *mut TrayContext;
        set_userdata(hwnd, ctx_ptr as isize);

        // SAFETY: Start 500 ms timer to refresh tooltip only when state changes.
        // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
        unsafe { SetTimer(hwnd, TIMER_ID, POLL_INTERVAL_MS, null()) };

        let pipe_state = Arc::clone(&options.state);
        let pipe_hwnd = Arc::clone(&hwnd_atomic);
        let pipe_ui_running = Arc::clone(&ui_running);
        let pipe_preset = Arc::clone(&pending_preset);
        let pipe_hotkey = Arc::clone(&pending_hotkey);
        let handler: CommandHandler = Arc::new(move |cmd| {
            let post = |msg: u32| {
                let raw = pipe_hwnd.load(Ordering::Acquire);
                if raw != 0 {
                    // SAFETY: Window handle is cleared before `TrayContext` teardown.
                    // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
                    unsafe { PostMessageW(raw as Hwnd, msg, 0, 0) };
                }
            };
            match cmd {
                IpcCommand::Activate => {
                    post(WM_PIPE_ACTIVATE);
                    r#"{"ok":true,"cmd":"activate"}"#.to_owned()
                }
                IpcCommand::ToggleMute => {
                    let muted = toggle_output_muted(&pipe_state).unwrap_or(false);
                    post(WM_PIPE_TOGGLE_MUTE);
                    format!(r#"{{"ok":true,"cmd":"toggle-mute","muted":{muted}}}"#)
                }
                IpcCommand::Mute => {
                    let muted = set_output_muted(&pipe_state, true).unwrap_or(true);
                    post(WM_PIPE_TOGGLE_MUTE);
                    format!(r#"{{"ok":true,"cmd":"mute","muted":{muted}}}"#)
                }
                IpcCommand::Unmute => {
                    let muted = set_output_muted(&pipe_state, false).unwrap_or(false);
                    post(WM_PIPE_TOGGLE_MUTE);
                    format!(r#"{{"ok":true,"cmd":"unmute","muted":{muted}}}"#)
                }
                IpcCommand::ToggleAec => {
                    let aec_enabled = toggle_aec_enabled(&pipe_state).unwrap_or(false);
                    post(WM_PIPE_TOGGLE_MUTE);
                    format!(r#"{{"ok":true,"cmd":"toggle-aec","aec_enabled":{aec_enabled}}}"#)
                }
                IpcCommand::SetPreset(preset) => {
                    if pipe_hwnd.load(Ordering::Acquire) == 0 {
                        return r#"{"ok":false,"cmd":"set-preset","error":"tray host is shutting down"}"#
                            .to_owned();
                    }
                    let (tx, rx) = mpsc::sync_channel(1);
                    if let Ok(mut slot) = pipe_preset.lock() {
                        *slot = Some(PendingPresetUpdate {
                            preset: preset.clone(),
                            reply: tx,
                        });
                    }
                    post(WM_PIPE_SET_PRESET);
                    match rx.recv_timeout(Duration::from_millis(PRESET_REPLY_TIMEOUT_MS)) {
                        Ok(Ok(applied_preset)) => {
                            let mut resp =
                                String::from(r#"{"ok":true,"cmd":"set-preset","preset":"#);
                            write_json_string(&mut resp, &applied_preset);
                            resp.push('}');
                            resp
                        }
                        Ok(Err(err)) => {
                            let mut resp =
                                String::from(r#"{"ok":false,"cmd":"set-preset","error":"#);
                            write_json_string(&mut resp, &err);
                            resp.push('}');
                            resp
                        }
                        Err(_) => {
                            r#"{"ok":false,"cmd":"set-preset","error":"set-preset timed out"}"#
                                .to_owned()
                        }
                    }
                }
                IpcCommand::SetHotkey {
                    shortcut,
                    mode,
                    enabled,
                } => {
                    let parsed_mode = match mode.parse::<HotkeyMode>() {
                        Ok(m) => m,
                        Err(err) => {
                            let mut resp =
                                String::from(r#"{"ok":false,"cmd":"set-hotkey","error":"#);
                            write_json_string(&mut resp, &err);
                            resp.push('}');
                            return resp;
                        }
                    };
                    if enabled {
                        if let Err(err) = crate::hotkey::parse_hotkey_shortcut(&shortcut) {
                            let mut resp =
                                String::from(r#"{"ok":false,"cmd":"set-hotkey","error":"#);
                            write_json_string(&mut resp, &err);
                            resp.push('}');
                            return resp;
                        }
                    }
                    let cfg = GlobalHotkeyConfig {
                        shortcut: shortcut.clone(),
                        mode: parsed_mode,
                        enabled,
                    };
                    let (tx, rx) = mpsc::sync_channel(1);
                    if let Ok(mut slot) = pipe_hotkey.lock() {
                        *slot = Some(PendingHotkeyUpdate {
                            config: cfg,
                            reply: tx,
                        });
                    }
                    post(WM_PIPE_SET_HOTKEY);
                    match rx.recv_timeout(Duration::from_secs(1)) {
                        Ok(Ok(())) => {
                            let mut resp =
                                String::from(r#"{"ok":true,"cmd":"set-hotkey","shortcut":"#);
                            write_json_string(&mut resp, &shortcut);
                            resp.push_str(r#","mode":"#);
                            write_json_string(&mut resp, parsed_mode.as_str());
                            resp.push_str(&format!(r#","enabled":{enabled}}}"#));
                            resp
                        }
                        Ok(Err(err)) => {
                            let mut resp =
                                String::from(r#"{"ok":false,"cmd":"set-hotkey","error":"#);
                            write_json_string(&mut resp, &err);
                            resp.push('}');
                            resp
                        }
                        Err(_) => {
                            r#"{"ok":false,"cmd":"set-hotkey","error":"hotkey update timed out"}"#
                                .to_owned()
                        }
                    }
                }
                IpcCommand::WindowClosing => {
                    post(WM_PIPE_WINDOW_CLOSING);
                    r#"{"ok":true,"cmd":"window-closing"}"#.to_owned()
                }
                IpcCommand::Status => {
                    let snap = read_snapshot(&pipe_state);
                    format_status_response(
                        snap.alive,
                        snap.muted,
                        snap.bypass,
                        snap.fault_passthrough,
                        pipe_ui_running.load(Ordering::Acquire),
                    )
                }
                IpcCommand::Quit => {
                    post(WM_PIPE_QUIT);
                    r#"{"ok":true,"cmd":"quit"}"#.to_owned()
                }
            }
        });

        let mut pipe_server = PipeServer::start(options.pipe_name, handler)?;

        // SAFETY: Standard Win32 message loop for the hidden tray host window.
        // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
        let mut msg: WinMsg = unsafe { zeroed() };
        loop {
            // SAFETY: Valid `MSG` buffer and thread message queue.
            // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
            let ret = unsafe { GetMessageW(&mut msg, null_mut(), 0, 0) };
            if ret <= 0 {
                break;
            }
            // SAFETY: Forward message to `wnd_proc`.
            // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
            unsafe {
                TranslateMessage(&msg);
                DispatchMessageW(&msg);
            }
        }

        // Stop pipe server before `window_guard` clears `GWLP_USERDATA`, destroys
        // `hwnd`, and drops `TrayContext`, and before `class_guard` unregisters
        // the window class.
        pipe_server.stop();
        drop(window_guard);
        drop(class_guard);
        Ok(())
    }
}

#[cfg(not(windows))]
mod imp {
    use super::*;

    pub(super) fn run(_options: TrayHostOptions) -> Result<(), String> {
        Err("audioforge-tray native Win32 host is only supported on Windows".to_owned())
    }
}

/// Run the resident tray host message loop until quit or session end.
pub fn run_tray_host(options: TrayHostOptions) -> Result<(), String> {
    imp::run(options)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::time::{SystemTime, UNIX_EPOCH};

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(label: &str) -> Self {
            let unique = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .expect("clock")
                .as_nanos();
            let dir = std::env::temp_dir().join(format!(
                "audioforge-tray-{label}-{}-{unique}",
                std::process::id()
            ));
            fs::create_dir_all(&dir).expect("create temp dir");
            Self(dir)
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn resolve_ui_exe_prefers_explicit_then_sibling_then_parent() {
        let tmp = TempDir::new("resolve-ui");
        let bundle_root = tmp.0.join("AudioForge");
        let internal_dir = bundle_root.join("_internal");
        fs::create_dir_all(&internal_dir).expect("create _internal");

        let tray_exe = internal_dir.join("audioforge-tray.exe");
        let sibling_exe = internal_dir.join("AudioForge.exe");
        let parent_exe = bundle_root.join("AudioForge.exe");
        let explicit_dir = tmp.0.join("custom");
        fs::create_dir_all(&explicit_dir).expect("create custom");
        let explicit_exe = explicit_dir.join("CustomAudioForge.exe");

        // Parent `_internal\..\AudioForge.exe` resolves when sibling is absent.
        fs::write(&parent_exe, b"parent").expect("write parent");
        assert_eq!(resolve_ui_exe(Path::new(""), Some(&tray_exe)), parent_exe);
        assert_eq!(resolve_ui_exe(&sibling_exe, Some(&tray_exe)), parent_exe);

        // Sibling `<exe_dir>\AudioForge.exe` wins over parent when both exist.
        fs::write(&sibling_exe, b"sibling").expect("write sibling");
        assert_eq!(resolve_ui_exe(Path::new(""), Some(&tray_exe)), sibling_exe);
        assert_eq!(resolve_ui_exe(&sibling_exe, Some(&tray_exe)), sibling_exe);

        // Explicit existing path wins over sibling and parent.
        fs::write(&explicit_exe, b"explicit").expect("write explicit");
        assert_eq!(resolve_ui_exe(&explicit_exe, Some(&tray_exe)), explicit_exe);

        // Explicit missing non-default path is preserved rather than redirected.
        let missing_explicit = explicit_dir.join("Missing.exe");
        assert_eq!(
            resolve_ui_exe(&missing_explicit, Some(&tray_exe)),
            missing_explicit
        );

        // Without current_exe, empty path falls back to bare executable name.
        assert_eq!(
            resolve_ui_exe(Path::new(""), None),
            PathBuf::from("AudioForge.exe")
        );
    }

    #[test]
    fn session_lock_and_unlock_unmutes_only_when_lock_engaged_mute() {
        let state = MappedApoState::new_in_memory();
        let mut lock_engaged_mute = false;

        // Unmuted -> lock mutes -> unlock unmutes.
        assert!(apply_session_lock(&state, &mut lock_engaged_mute));
        assert!(lock_engaged_mute);
        assert_eq!(state.try_read_params().unwrap().output_muted, 1);

        // Repeated lock keeps ownership.
        assert!(!apply_session_lock(&state, &mut lock_engaged_mute));
        assert!(lock_engaged_mute);
        assert_eq!(state.try_read_params().unwrap().output_muted, 1);

        assert!(apply_session_unlock(&state, &mut lock_engaged_mute));
        assert!(!lock_engaged_mute);
        assert_eq!(state.try_read_params().unwrap().output_muted, 0);

        // Already muted -> lock keeps muted -> unlock stays muted.
        state.update_params(|p| p.output_muted = 1);
        assert!(!apply_session_lock(&state, &mut lock_engaged_mute));
        assert!(!lock_engaged_mute);
        assert_eq!(state.try_read_params().unwrap().output_muted, 1);

        assert!(!apply_session_unlock(&state, &mut lock_engaged_mute));
        assert!(!lock_engaged_mute);
        assert_eq!(state.try_read_params().unwrap().output_muted, 1);
    }

    #[test]
    fn classify_ui_pipe_response_handles_json_and_plain_replies() {
        assert!(classify_ui_pipe_response("ok").is_ok());
        assert!(classify_ui_pipe_response(
            r#"{"ok": true, "command": "set-preset", "preset_id": "Studio"}"#
        )
        .is_ok());
        assert_eq!(
            classify_ui_pipe_response(r#"{"ok": false, "error": "missing preset_id"}"#),
            Err("missing preset_id".to_owned())
        );
        assert_eq!(
            classify_ui_pipe_response(r#"{"ok":false,"preset_id":"Bad"}"#),
            Err("UI pipe rejected set-preset".to_owned())
        );
        assert_eq!(
            classify_ui_pipe_response("error: preset not found"),
            Err("preset not found".to_owned())
        );
        assert!(classify_ui_pipe_response("   ").is_err());
        assert!(classify_ui_pipe_response("unexpected").is_err());
    }

    #[test]
    fn resolve_set_preset_outcome_propagates_errors_honestly() {
        // UI pipe accepts preset -> no fallback spawn.
        let mut spawned = false;
        let ok = resolve_set_preset_outcome(
            true,
            || ForwardOutcome::Accepted,
            || {
                spawned = true;
                Ok(())
            },
        );
        assert_eq!(ok, Ok(()));
        assert!(!spawned);

        // UI pipe explicitly rejects preset -> error returned, no duplicate spawn.
        let mut spawned = false;
        let err = resolve_set_preset_outcome(
            true,
            || ForwardOutcome::Rejected("missing preset_id".to_owned()),
            || {
                spawned = true;
                Ok(())
            },
        );
        assert_eq!(err, Err("missing preset_id".to_owned()));
        assert!(!spawned);

        // UI pipe fails + fallback spawn succeeds -> Ok.
        let ok = resolve_set_preset_outcome(
            true,
            || ForwardOutcome::TransportError("pipe busy".to_owned()),
            || Ok(()),
        );
        assert_eq!(ok, Ok(()));

        // UI pipe fails + fallback spawn fails -> Err with both reasons.
        let err = resolve_set_preset_outcome(
            true,
            || ForwardOutcome::TransportError("pipe busy".to_owned()),
            || Err("file not found".to_owned()),
        )
        .unwrap_err();
        assert!(err.contains("pipe busy"), "missing pipe error: {err}");
        assert!(err.contains("file not found"), "missing spawn error: {err}");

        // No child running + fallback spawn fails -> Err with spawn reason.
        let err = resolve_set_preset_outcome(
            false,
            || unreachable!("forward should not run when child is stopped"),
            || Err("permission denied".to_owned()),
        )
        .unwrap_err();
        assert!(
            err.contains("permission denied"),
            "missing spawn error: {err}"
        );

        // No child running + fallback spawn succeeds -> Ok.
        let ok = resolve_set_preset_outcome(
            false,
            || unreachable!("forward should not run when child is stopped"),
            || Ok(()),
        );
        assert_eq!(ok, Ok(()));
    }
}
