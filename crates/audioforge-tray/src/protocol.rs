//! Cross-platform single-instance pipe naming, command parsing, and tray view derivation.

use std::collections::BTreeMap;
use std::fmt::Write as _;

/// Windows named-pipe prefix matching `python/mic_eq/ui/desktop_integration.py`.
pub const PIPE_PREFIX: &str = r"\\.\pipe\AudioForge.SingleInstance.v1.";

/// Windows limits tray notification tooltip text to 127 visible characters.
pub const TRAY_TOOLTIP_LIMIT: usize = 127;

/// Commands accepted over the single-instance named pipe.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum IpcCommand {
    Activate,
    ToggleMute,
    Mute,
    Unmute,
    ToggleAec,
    SetPreset(String),
    SetHotkey {
        shortcut: String,
        mode: String,
        enabled: bool,
    },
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
                // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
                unsafe { CloseHandle(self.0) };
            }
        }
    }

    struct OwnedLocalAlloc(*mut u16);
    impl Drop for OwnedLocalAlloc {
        fn drop(&mut self) {
            if !self.0.is_null() {
                // SAFETY: Buffer allocated by `ConvertSidToStringSidW`.
                // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
                unsafe { LocalFree(self.0.cast()) };
            }
        }
    }

    let mut raw_token: Handle = null_mut();
    // SAFETY: `GetCurrentProcess` returns a valid pseudo-handle.
    // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
    if unsafe { OpenProcessToken(GetCurrentProcess(), TOKEN_QUERY, &mut raw_token) } == 0 {
        return None;
    }
    let token = OwnedHandle(raw_token);

    let mut required = 0_u32;
    // SAFETY: Probe buffer size with null output pointer.
    // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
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
    if ok == 0 || (required as usize) < core::mem::size_of::<*const c_void>() {
        return None;
    }

    let sid = aligned[0] as *const c_void;
    if sid.is_null() {
        return None;
    }

    let mut raw_sid_str: *mut u16 = null_mut();
    // SAFETY: `sid` points into `aligned` which stays live for this call.
    // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
    if unsafe { ConvertSidToStringSidW(sid, &mut raw_sid_str) } == 0 || raw_sid_str.is_null() {
        return None;
    }
    let sid_str = OwnedLocalAlloc(raw_sid_str);

    let mut len = 0_usize;
    // SAFETY: Bounded scan over NUL-terminated UTF-16 buffer returned by Win32.
    // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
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

/// Append a properly escaped JSON string literal (including surrounding quotes).
pub fn write_json_string(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0C}' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum FlatJsonValue {
    String(String),
    Bool(bool),
    Number,
    Null,
}

impl FlatJsonValue {
    fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s.as_str()),
            _ => None,
        }
    }

    fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(b) => Some(*b),
            _ => None,
        }
    }
}

struct FlatJsonParser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> FlatJsonParser<'a> {
    fn new(input: &'a str) -> Self {
        Self {
            bytes: input.as_bytes(),
            pos: 0,
        }
    }

    fn skip_ws(&mut self) {
        while let Some(&b) = self.bytes.get(self.pos) {
            if matches!(b, b' ' | b'\t' | b'\r' | b'\n') {
                self.pos += 1;
            } else {
                break;
            }
        }
    }

    fn consume_byte(&mut self, expected: u8) -> Option<()> {
        if self.bytes.get(self.pos) == Some(&expected) {
            self.pos += 1;
            Some(())
        } else {
            None
        }
    }

    fn consume_literal(&mut self, lit: &[u8]) -> Option<()> {
        if self.bytes.get(self.pos..self.pos + lit.len()) == Some(lit) {
            self.pos += lit.len();
            Some(())
        } else {
            None
        }
    }

    fn parse_hex4(&mut self) -> Option<u16> {
        let mut val = 0_u16;
        for _ in 0..4 {
            let b = *self.bytes.get(self.pos)?;
            self.pos += 1;
            let digit = match b {
                b'0'..=b'9' => u16::from(b - b'0'),
                b'a'..=b'f' => u16::from(b - b'a' + 10),
                b'A'..=b'F' => u16::from(b - b'A' + 10),
                _ => return None,
            };
            val = (val << 4) | digit;
        }
        Some(val)
    }

    fn parse_string(&mut self) -> Option<String> {
        self.consume_byte(b'"')?;
        let mut out = String::new();
        while let Some(&b) = self.bytes.get(self.pos) {
            self.pos += 1;
            match b {
                b'"' => return Some(out),
                b'\\' => {
                    let esc = *self.bytes.get(self.pos)?;
                    self.pos += 1;
                    match esc {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\u{08}'),
                        b'f' => out.push('\u{0C}'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            let code = self.parse_hex4()?;
                            let ch = if (0xD800..=0xDBFF).contains(&code) {
                                self.consume_literal(br"\u")?;
                                let low = self.parse_hex4()?;
                                if !(0xDC00..=0xDFFF).contains(&low) {
                                    return None;
                                }
                                let combined = 0x1_0000
                                    + ((u32::from(code) - 0xD800) << 10)
                                    + (u32::from(low) - 0xDC00);
                                char::from_u32(combined)?
                            } else {
                                char::from_u32(u32::from(code))?
                            };
                            out.push(ch);
                        }
                        _ => return None,
                    }
                }
                c if c < 0x20 => return None,
                c if c < 0x80 => out.push(c as char),
                _ => {
                    // Decode UTF-8 sequence starting at `self.pos - 1`.
                    let start = self.pos - 1;
                    let rest = core::str::from_utf8(&self.bytes[start..]).ok()?;
                    let ch = rest.chars().next()?;
                    out.push(ch);
                    self.pos = start + ch.len_utf8();
                }
            }
        }
        None
    }

    fn parse_number(&mut self) -> Option<()> {
        let start = self.pos;
        if self.bytes.get(self.pos) == Some(&b'-') {
            self.pos += 1;
        }
        let mut saw_digit = false;
        while let Some(&b) = self.bytes.get(self.pos) {
            if b.is_ascii_digit() {
                saw_digit = true;
                self.pos += 1;
            } else {
                break;
            }
        }
        if !saw_digit {
            return None;
        }
        if self.bytes.get(self.pos) == Some(&b'.') {
            self.pos += 1;
            let mut saw_frac = false;
            while let Some(&b) = self.bytes.get(self.pos) {
                if b.is_ascii_digit() {
                    saw_frac = true;
                    self.pos += 1;
                } else {
                    break;
                }
            }
            if !saw_frac {
                return None;
            }
        }
        if matches!(self.bytes.get(self.pos), Some(b'e' | b'E')) {
            self.pos += 1;
            if matches!(self.bytes.get(self.pos), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            let mut saw_exp = false;
            while let Some(&b) = self.bytes.get(self.pos) {
                if b.is_ascii_digit() {
                    saw_exp = true;
                    self.pos += 1;
                } else {
                    break;
                }
            }
            if !saw_exp {
                return None;
            }
        }
        if self.pos > start {
            Some(())
        } else {
            None
        }
    }

    fn parse_value(&mut self) -> Option<FlatJsonValue> {
        self.skip_ws();
        match self.bytes.get(self.pos)? {
            b'"' => self.parse_string().map(FlatJsonValue::String),
            b't' => {
                self.consume_literal(b"true")?;
                Some(FlatJsonValue::Bool(true))
            }
            b'f' => {
                self.consume_literal(b"false")?;
                Some(FlatJsonValue::Bool(false))
            }
            b'n' => {
                self.consume_literal(b"null")?;
                Some(FlatJsonValue::Null)
            }
            b'-' | b'0'..=b'9' => {
                self.parse_number()?;
                Some(FlatJsonValue::Number)
            }
            _ => None,
        }
    }

    fn parse_object(&mut self) -> Option<BTreeMap<String, FlatJsonValue>> {
        self.skip_ws();
        self.consume_byte(b'{')?;
        let mut map = BTreeMap::new();
        self.skip_ws();
        if self.bytes.get(self.pos) == Some(&b'}') {
            self.pos += 1;
            self.skip_ws();
            return if self.pos == self.bytes.len() {
                Some(map)
            } else {
                None
            };
        }
        loop {
            self.skip_ws();
            let key = self.parse_string()?;
            self.skip_ws();
            self.consume_byte(b':')?;
            let value = self.parse_value()?;
            map.insert(key, value);
            self.skip_ws();
            match self.bytes.get(self.pos)? {
                b',' => self.pos += 1,
                b'}' => {
                    self.pos += 1;
                    break;
                }
                _ => return None,
            }
        }
        self.skip_ws();
        if self.pos == self.bytes.len() {
            Some(map)
        } else {
            None
        }
    }
}

fn parse_plain_token(token: &str) -> Option<IpcCommand> {
    if let Some(rest) = token.strip_prefix("set-preset ") {
        let name = rest.trim();
        return if name.is_empty() {
            None
        } else {
            Some(IpcCommand::SetPreset(name.to_owned()))
        };
    }
    match token {
        "activate" => Some(IpcCommand::Activate),
        "toggle-mute" => Some(IpcCommand::ToggleMute),
        "mute" => Some(IpcCommand::Mute),
        "unmute" => Some(IpcCommand::Unmute),
        "toggle-aec" => Some(IpcCommand::ToggleAec),
        "quit" => Some(IpcCommand::Quit),
        "window-closing" => Some(IpcCommand::WindowClosing),
        "status" => Some(IpcCommand::Status),
        _ => None,
    }
}

fn parse_json_command(input: &str) -> Option<IpcCommand> {
    let fields = FlatJsonParser::new(input).parse_object()?;
    let cmd = fields.get("cmd")?.as_str()?;
    match cmd {
        "activate" => Some(IpcCommand::Activate),
        "toggle-mute" => Some(IpcCommand::ToggleMute),
        "mute" => Some(IpcCommand::Mute),
        "unmute" => Some(IpcCommand::Unmute),
        "toggle-aec" => Some(IpcCommand::ToggleAec),
        "quit" => Some(IpcCommand::Quit),
        "window-closing" => Some(IpcCommand::WindowClosing),
        "status" => Some(IpcCommand::Status),
        "set-preset" => {
            let preset = fields.get("preset")?.as_str()?.trim();
            if preset.is_empty() {
                None
            } else {
                Some(IpcCommand::SetPreset(preset.to_owned()))
            }
        }
        "set-hotkey" => {
            let shortcut = fields
                .get("shortcut")
                .and_then(FlatJsonValue::as_str)
                .unwrap_or("")
                .trim()
                .to_owned();
            let mode = fields
                .get("mode")
                .and_then(FlatJsonValue::as_str)
                .unwrap_or("toggle")
                .trim()
                .to_ascii_lowercase();
            let enabled = match fields.get("enabled") {
                Some(val) => val.as_bool()?,
                None => true,
            };
            if mode != "toggle" && mode != "hold" {
                return None;
            }
            if enabled && shortcut.is_empty() {
                return None;
            }
            Some(IpcCommand::SetHotkey {
                shortcut,
                mode,
                enabled,
            })
        }
        _ => None,
    }
}

/// Parse either a plain IPC token (`"toggle-mute"`, `"set-preset Studio Warm"`)
/// or a flat JSON command (`{"cmd":"set-hotkey","shortcut":"Ctrl+Alt+M","mode":"toggle","enabled":true}`).
pub fn parse_command(line: &str) -> Option<IpcCommand> {
    let trimmed = line.trim();
    if trimmed.is_empty() {
        return None;
    }
    if trimmed.starts_with('{') {
        return parse_json_command(trimmed);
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
