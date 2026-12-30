//! Cross-platform single-instance pipe naming, command parsing, and tray view derivation.

/// Windows named-pipe prefix matching `python/mic_eq/ui/desktop_integration.py`.
pub const PIPE_PREFIX: &str = r"\\.\pipe\AudioForge.SingleInstance.v1.";

/// Windows limits tray notification tooltip text to 127 visible characters.
pub const TRAY_TOOLTIP_LIMIT: usize = 127;

/// Commands accepted over the single-instance named pipe.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IpcCommand {
    Activate,
    ToggleMute,
    Quit,
    WindowClosing,
    Status,
}

/// Visual tone derived from current APO / processing state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TrayTone {
    Active,
    Muted,
    Bypass,
    Fault,
    Inactive,
}

/// Pure presentation model for the system tray icon tooltip and state label.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TrayView {
    pub tooltip: String,
    pub tone: TrayTone,
    pub status_label: &'static str,
}

/// Build the per-user Windows named pipe path matching `SingleInstanceCoordinator`.
pub fn pipe_name_for_scope(user_scope: &str) -> String {
    format!("{PIPE_PREFIX}{user_scope}")
}

/// Return whether `candidate` looks like a valid Windows SID string (`S-1-...`).
pub fn is_valid_sid_string(candidate: &str) -> bool {
    let Some(rest) = candidate.strip_prefix("S-") else {
        return false;
    };
    !rest.is_empty()
        && rest
            .split('-')
            .all(|part| !part.is_empty() && part.bytes().all(|b| b.is_ascii_digit()))
}

/// Query the current Windows account SID string when available.
#[cfg(windows)]
pub fn current_user_sid() -> Option<String> {
    use core::ffi::c_void;
    use core::ptr::null_mut;
    use std::ffi::OsString;
    use std::os::windows::ffi::OsStringExt;

    type Bool = i32;
    type Handle = *mut c_void;

    const TOKEN_QUERY: u32 = 0x0008;
    const TOKEN_USER_CLASS: i32 = 1;
    const MAX_WIDE_LEN: usize = 512;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetCurrentProcess() -> Handle;
        fn CloseHandle(h_object: Handle) -> Bool;
        fn LocalFree(h_mem: *mut c_void) -> *mut c_void;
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
    }

    struct OwnedHandle(Handle);
    impl Drop for OwnedHandle {
        fn drop(&mut self) {
            if !self.0.is_null() {
                // SAFETY: Owned token handle opened by `OpenProcessToken`.
                unsafe { CloseHandle(self.0) };
            }
        }
    }

    struct OwnedLocalAlloc(*mut u16);
    impl Drop for OwnedLocalAlloc {
        fn drop(&mut self) {
            if !self.0.is_null() {
                // SAFETY: Buffer allocated by `ConvertSidToStringSidW`.
                unsafe { LocalFree(self.0.cast()) };
            }
        }
    }

    let mut raw_token: Handle = null_mut();
    // SAFETY: `GetCurrentProcess` returns a valid pseudo-handle.
    if unsafe { OpenProcessToken(GetCurrentProcess(), TOKEN_QUERY, &mut raw_token) } == 0 {
        return None;
    }
    let token = OwnedHandle(raw_token);

    let mut required = 0_u32;
    // SAFETY: Probe buffer size with null output pointer.
    unsafe {
        GetTokenInformation(token.0, TOKEN_USER_CLASS, null_mut(), 0, &mut required);
    }
    if required == 0 {
        return None;
    }

    let words = (required as usize)
        .div_ceil(core::mem::size_of::<usize>())
        .max(1);
    let mut aligned = vec![0_usize; words];
    // SAFETY: `aligned` is pointer-aligned and holds at least `required` bytes.
    let ok = unsafe {
        GetTokenInformation(
            token.0,
            TOKEN_USER_CLASS,
            aligned.as_mut_ptr().cast(),
            required,
            &mut required,
        )
    };
    if ok == 0 || (required as usize) < core::mem::size_of::<*const c_void>() {
        return None;
    }

    let sid = aligned[0] as *const c_void;
    if sid.is_null() {
        return None;
    }

    let mut raw_sid_str: *mut u16 = null_mut();
    // SAFETY: `sid` points into `aligned` which stays live for this call.
    if unsafe { ConvertSidToStringSidW(sid, &mut raw_sid_str) } == 0 || raw_sid_str.is_null() {
        return None;
    }
    let sid_str = OwnedLocalAlloc(raw_sid_str);

    let mut len = 0_usize;
    // SAFETY: Bounded scan over NUL-terminated UTF-16 buffer returned by Win32.
    unsafe {
        while len < MAX_WIDE_LEN && *sid_str.0.add(len) != 0 {
            len += 1;
        }
        let slice = core::slice::from_raw_parts(sid_str.0, len);
        let text = OsString::from_wide(slice).to_string_lossy().into_owned();
        if is_valid_sid_string(&text) {
            Some(text)
        } else {
            None
        }
    }
}

/// Non-Windows stub returning `None` (no Windows account SID exists).
#[cfg(not(windows))]
pub fn current_user_sid() -> Option<String> {
    None
}

fn hex_encode(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0F) as usize] as char);
    }
    out
}

/// Return the default per-user pipe scope matching `desktop_integration.py`.
pub fn default_user_scope() -> String {
    if let Some(sid) = current_user_sid() {
        return sid;
    }
    for var in ["USERNAME", "USER", "LOGNAME"] {
        if let Ok(value) = std::env::var(var) {
            if !value.is_empty() {
                return hex_encode(value.as_bytes());
            }
        }
    }
    "default".to_owned()
}

fn parse_plain_token(token: &str) -> Option<IpcCommand> {
    match token {
        "activate" => Some(IpcCommand::Activate),
        "toggle-mute" => Some(IpcCommand::ToggleMute),
        "quit" => Some(IpcCommand::Quit),
        "window-closing" => Some(IpcCommand::WindowClosing),
        "status" => Some(IpcCommand::Status),
        _ => None,
    }
}

/// Minimal zero-dependency extractor for simple JSON objects containing `"cmd":"<token>"`.
fn parse_json_cmd_field(input: &str) -> Option<&str> {
    let inner = input.strip_prefix('{')?.strip_suffix('}')?.trim();
    let rest = inner.strip_prefix("\"cmd\"")?.trim_start();
    let rest = rest.strip_prefix(':')?.trim_start();
    let rest = rest.strip_prefix('"')?;
    let end = rest.find('"')?;
    let value = &rest[..end];
    if value.contains('\\') {
        return None;
    }
    let tail = rest[end + 1..].trim_start();
    if tail.is_empty() || tail.starts_with(',') {
        Some(value)
    } else {
        None
    }
}

/// Parse either a plain IPC token (`"toggle-mute"`) or simple JSON (`{"cmd":"toggle-mute"}`).
pub fn parse_command(line: &str) -> Option<IpcCommand> {
    let trimmed = line.trim();
    if trimmed.is_empty() {
        return None;
    }
    if trimmed.starts_with('{') {
        return parse_json_cmd_field(trimmed).and_then(parse_plain_token);
    }
    parse_plain_token(trimmed)
}

/// Format a compact valid JSON status response returned for [`IpcCommand::Status`].
pub fn format_status_response(
    alive: bool,
    muted: bool,
    bypass: bool,
    fault_passthrough: bool,
    ui_running: bool,
) -> String {
    format!(
        r#"{{"ok":true,"alive":{alive},"muted":{muted},"bypass":{bypass},"fault_passthrough":{fault_passthrough},"ui_running":{ui_running}}}"#
    )
}

fn truncate_chars(text: &str, max_chars: usize) -> String {
    if text.chars().count() <= max_chars {
        return text.to_owned();
    }
    text.chars().take(max_chars).collect()
}

/// Derive tooltip text and icon tone from live APO / processing state.
pub fn derive_tray_view(
    alive: bool,
    muted: bool,
    bypass: bool,
    fault_passthrough: bool,
    transport_mode: &str,
) -> TrayView {
    let mode_label = match transport_mode {
        "direct_apo" => "Direct APO",
        "virtual_cable" => "Virtual Cable",
        _ => "Unknown",
    };

    let (tone, status_label) = if fault_passthrough {
        (TrayTone::Fault, "Fault (passthrough)")
    } else if !alive {
        let label = if transport_mode == "direct_apo" {
            "APO inactive"
        } else {
            "Inactive"
        };
        (TrayTone::Inactive, label)
    } else if muted {
        (TrayTone::Muted, "Muted")
    } else if bypass {
        (TrayTone::Bypass, "Bypass")
    } else {
        (TrayTone::Active, "Active")
    };

    let tooltip = truncate_chars(
        &format!("AudioForge ({mode_label}) - {status_label}"),
        TRAY_TOOLTIP_LIMIT,
    );
    TrayView {
        tooltip,
        tone,
        status_label,
    }
}
