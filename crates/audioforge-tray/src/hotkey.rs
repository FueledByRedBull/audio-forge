//! Global mute hotkey parsing and Win32 `RegisterHotKey` management.
//!
//! Shortcut parsing mirrors `rust-core/src/platform/mod.rs::parse_global_hotkey_impl`
//! so the resident tray host and main UI interpret shortcuts identically.

use audioforge_apo_ipc::MappedApoState;
use std::fmt;
use std::str::FromStr;

/// Win32 `MOD_ALT` flag.
pub const MOD_ALT: u32 = 0x0001;
/// Win32 `MOD_CONTROL` flag.
pub const MOD_CONTROL: u32 = 0x0002;
/// Win32 `MOD_SHIFT` flag.
pub const MOD_SHIFT: u32 = 0x0004;
/// Win32 `MOD_WIN` flag.
pub const MOD_WIN: u32 = 0x0008;
/// Win32 `MOD_NOREPEAT` flag preventing auto-repeat `WM_HOTKEY` storms.
pub const MOD_NOREPEAT: u32 = 0x4000;

/// Win32 hotkey identifier registered for global mute (`"AF"`).
pub const HOTKEY_ID_MUTE: i32 = 0x4146;

/// Lightweight release-check timer interval used only while a Hold mute key is pressed.
pub const HOLD_RELEASE_POLL_MS: u32 = 40;

/// Behavior when the global mute hotkey is triggered.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum HotkeyMode {
    /// Each press flips `output_muted`.
    #[default]
    Toggle,
    /// Holding the key keeps `output_muted = 1`; releasing restores `output_muted = 0`.
    Hold,
}

impl HotkeyMode {
    /// Canonical lowercase wire/CLI name.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Toggle => "toggle",
            Self::Hold => "hold",
        }
    }
}

impl fmt::Display for HotkeyMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for HotkeyMode {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "toggle" => Ok(Self::Toggle),
            "hold" => Ok(Self::Hold),
            other => Err(format!(
                "invalid hotkey mode '{other}' (expected toggle or hold)"
            )),
        }
    }
}

/// Configuration for the resident tray host's native global mute hotkey.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GlobalHotkeyConfig {
    pub shortcut: String,
    pub mode: HotkeyMode,
    pub enabled: bool,
}

impl Default for GlobalHotkeyConfig {
    fn default() -> Self {
        Self {
            shortcut: "Ctrl+Alt+M".to_owned(),
            mode: HotkeyMode::Toggle,
            enabled: false,
        }
    }
}

/// Parse a compact `Ctrl+Alt+M` shortcut into Win32 `(modifiers, virtual_key)`.
///
/// Semantics match `rust-core/src/platform/mod.rs::parse_global_hotkey_impl`.
pub fn parse_hotkey_shortcut(shortcut: &str) -> Result<(u32, u32), String> {
    let parts: Vec<String> = shortcut
        .split('+')
        .map(|part| part.trim().to_ascii_uppercase())
        .collect();
    if parts.len() < 2 || parts.iter().any(String::is_empty) {
        return Err("shortcut must contain a modifier and a key".to_string());
    }

    let mut modifiers = 0_u32;
    for part in &parts[..parts.len() - 1] {
        let modifier = match part.as_str() {
            "ALT" => MOD_ALT,
            "CTRL" | "CONTROL" => MOD_CONTROL,
            "SHIFT" => MOD_SHIFT,
            "WIN" | "WINDOWS" | "META" => MOD_WIN,
            _ => return Err(format!("unsupported hotkey modifier: {part}")),
        };
        modifiers |= modifier;
    }

    let key = &parts[parts.len() - 1];
    let virtual_key = if key.len() == 1 && key.as_bytes()[0].is_ascii_alphanumeric() {
        u32::from(key.as_bytes()[0])
    } else if let Some(vk) = special_virtual_key(key) {
        vk
    } else if let Some(rest) = key.strip_prefix('F') {
        if !rest.is_empty() && rest.bytes().all(|b| b.is_ascii_digit()) {
            let number = rest
                .parse::<u32>()
                .map_err(|_| "function key must be F1 through F24".to_string())?;
            if !(1..=24).contains(&number) {
                return Err("function key must be F1 through F24".to_string());
            }
            0x70 + number - 1
        } else {
            return Err(format!("unsupported hotkey key: {key}"));
        }
    } else {
        return Err(format!("unsupported hotkey key: {key}"));
    };

    Ok((modifiers, virtual_key))
}

fn special_virtual_key(key: &str) -> Option<u32> {
    match key {
        "BACKSPACE" => Some(0x08),
        "TAB" => Some(0x09),
        "ENTER" | "RETURN" => Some(0x0D),
        "ESC" | "ESCAPE" => Some(0x1B),
        "SPACE" => Some(0x20),
        "DELETE" => Some(0x2E),
        "INSERT" => Some(0x2D),
        "HOME" => Some(0x24),
        "END" => Some(0x23),
        "PAGEUP" => Some(0x21),
        "PAGEDOWN" => Some(0x22),
        "UP" => Some(0x26),
        "DOWN" => Some(0x28),
        "LEFT" => Some(0x25),
        "RIGHT" => Some(0x27),
        _ => None,
    }
}

#[cfg(windows)]
mod imp {
    use super::*;
    use crate::set_output_muted;
    use core::ffi::c_void;
    use core::ptr::null;
    use std::io;

    type Bool = i32;
    type Hwnd = *mut c_void;

    #[link(name = "user32")]
    unsafe extern "system" {
        fn RegisterHotKey(h_wnd: Hwnd, id: i32, fs_modifiers: u32, vk: u32) -> Bool;
        fn UnregisterHotKey(h_wnd: Hwnd, id: i32) -> Bool;
        fn GetAsyncKeyState(v_key: i32) -> i16;
        fn SetTimer(
            h_wnd: Hwnd,
            n_id_event: usize,
            u_elapse: u32,
            lp_timer_func: *const c_void,
        ) -> usize;
        fn KillTimer(h_wnd: Hwnd, u_id_event: usize) -> Bool;
    }

    /// Resident Win32 global mute hotkey controller bound to the hidden tray window.
    pub struct GlobalMuteHotkey {
        hwnd: Hwnd,
        hold_timer_id: usize,
        config: GlobalHotkeyConfig,
        modifiers: u32,
        vk: u32,
        registered: bool,
        hold_active: bool,
        hold_engaged_mute: bool,
    }

    impl GlobalMuteHotkey {
        /// Create an unregistered hotkey controller bound to `hwnd`.
        pub fn new(hwnd: usize, hold_timer_id: usize) -> Self {
            Self {
                hwnd: hwnd as Hwnd,
                hold_timer_id,
                config: GlobalHotkeyConfig::default(),
                modifiers: 0,
                vk: 0,
                registered: false,
                hold_active: false,
                hold_engaged_mute: false,
            }
        }

        /// Return the active configuration.
        pub fn config(&self) -> &GlobalHotkeyConfig {
            &self.config
        }

        /// Return whether `RegisterHotKey` currently holds an OS registration.
        pub fn is_registered(&self) -> bool {
            self.registered
        }

        /// Return whether a Hold-mode mute press is currently active.
        pub fn is_hold_active(&self) -> bool {
            self.hold_active
        }

        /// Atomically replace or disable the registered global mute hotkey.
        pub fn apply(&mut self, config: GlobalHotkeyConfig) -> Result<(), String> {
            self.unregister();

            if !config.enabled || config.shortcut.trim().is_empty() {
                self.config = config;
                return Ok(());
            }

            let (modifiers, vk) = parse_hotkey_shortcut(&config.shortcut)?;
            // SAFETY: Valid window handle owned by the calling thread, unique ID,
            // validated modifier flags, and virtual-key code.
            // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
            let ok =
                unsafe { RegisterHotKey(self.hwnd, HOTKEY_ID_MUTE, modifiers | MOD_NOREPEAT, vk) };
            if ok == 0 {
                return Err(format!(
                    "RegisterHotKey({}) failed: {}",
                    config.shortcut,
                    io::Error::last_os_error()
                ));
            }

            self.modifiers = modifiers;
            self.vk = vk;
            self.registered = true;
            self.config = config;
            Ok(())
        }

        /// Unregister the global hotkey and stop any active Hold release timer.
        pub fn unregister(&mut self) {
            if self.hold_active && !self.hwnd.is_null() {
                // SAFETY: Stops the hold-release timer bound to this thread's window.
                // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
                unsafe { KillTimer(self.hwnd, self.hold_timer_id) };
            }
            self.hold_active = false;
            self.hold_engaged_mute = false;
            if self.registered && !self.hwnd.is_null() {
                // SAFETY: Releases the hotkey previously registered with `HOTKEY_ID_MUTE`.
                // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
                unsafe { UnregisterHotKey(self.hwnd, HOTKEY_ID_MUTE) };
                self.registered = false;
            }
        }

        /// Handle a Hold-mode press (including OS key-repeat events).
        ///
        /// Only takes ownership of unmuting on release when the initial press
        /// transitioned the microphone from unmuted to muted.
        pub fn handle_hold_press(&mut self, state: &MappedApoState) -> Option<bool> {
            if !self.hold_active {
                let newly_muted = state.update_params(|p| {
                    let was_muted = p.output_muted != 0;
                    p.output_muted = 1;
                    !was_muted
                });
                self.hold_engaged_mute = newly_muted;
                self.hold_active = true;
            } else {
                let _ = set_output_muted(state, true);
            }
            Some(true)
        }

        /// Handle a Hold-mode release, unmuting only if this hold engaged mute.
        pub fn handle_hold_release(&mut self, state: &MappedApoState) -> Option<bool> {
            if !self.hold_active {
                self.hold_engaged_mute = false;
                return None;
            }
            let should_unmute = self.hold_engaged_mute;
            self.hold_active = false;
            self.hold_engaged_mute = false;
            if !self.hwnd.is_null() {
                // SAFETY: Stops the hold-release timer now that the key is released.
                // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
                unsafe { KillTimer(self.hwnd, self.hold_timer_id) };
            }
            if should_unmute {
                set_output_muted(state, false)
            } else {
                Some(true)
            }
        }

        /// Handle `WM_HOTKEY` for `HOTKEY_ID_MUTE` directly against `state.bin`.
        pub fn handle_wm_hotkey(&mut self, state: &MappedApoState) -> Option<bool> {
            if !self.registered {
                return None;
            }
            match self.config.mode {
                HotkeyMode::Toggle => state.toggle_output_muted(),
                HotkeyMode::Hold => {
                    let muted = self.handle_hold_press(state);
                    if !self.hwnd.is_null() {
                        // SAFETY: Starts a 40 ms timer only while the hold key is pressed.
                        // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
                        unsafe {
                            SetTimer(self.hwnd, self.hold_timer_id, HOLD_RELEASE_POLL_MS, null());
                        }
                    }
                    muted
                }
            }
        }

        /// Poll key release in Hold mode; stops the timer once released (0% idle CPU).
        pub fn poll_hold_release(&mut self, state: &MappedApoState) -> Option<bool> {
            if !self.hold_active {
                if !self.hwnd.is_null() {
                    // SAFETY: Ensures stray hold timer is killed immediately.
                    // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
                    unsafe { KillTimer(self.hwnd, self.hold_timer_id) };
                }
                return None;
            }
            // SAFETY: Pure key-state query for a validated Win32 virtual-key code.
            // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
            let key_down = unsafe { GetAsyncKeyState(self.vk as i32) } < 0;
            if key_down {
                return None;
            }
            self.handle_hold_release(state)
        }
    }

    impl Drop for GlobalMuteHotkey {
        fn drop(&mut self) {
            self.unregister();
        }
    }
}

#[cfg(not(windows))]
mod imp {
    use super::*;
    use crate::set_output_muted;

    /// Non-Windows no-op stub mirroring the Win32 `GlobalMuteHotkey` API.
    pub struct GlobalMuteHotkey {
        config: GlobalHotkeyConfig,
        registered: bool,
        hold_active: bool,
        hold_engaged_mute: bool,
    }

    impl GlobalMuteHotkey {
        pub fn new(_hwnd: usize, _hold_timer_id: usize) -> Self {
            Self {
                config: GlobalHotkeyConfig::default(),
                registered: false,
                hold_active: false,
                hold_engaged_mute: false,
            }
        }

        pub fn config(&self) -> &GlobalHotkeyConfig {
            &self.config
        }

        pub fn is_registered(&self) -> bool {
            self.registered
        }

        pub fn is_hold_active(&self) -> bool {
            self.hold_active
        }

        pub fn apply(&mut self, config: GlobalHotkeyConfig) -> Result<(), String> {
            self.unregister();
            if !config.enabled || config.shortcut.trim().is_empty() {
                self.config = config;
                return Ok(());
            }
            let _ = parse_hotkey_shortcut(&config.shortcut)?;
            self.config = config;
            self.registered = false;
            Ok(())
        }

        pub fn unregister(&mut self) {
            self.registered = false;
            self.hold_active = false;
            self.hold_engaged_mute = false;
        }

        pub fn handle_hold_press(&mut self, state: &MappedApoState) -> Option<bool> {
            if !self.hold_active {
                let newly_muted = state.update_params(|p| {
                    let was_muted = p.output_muted != 0;
                    p.output_muted = 1;
                    !was_muted
                });
                self.hold_engaged_mute = newly_muted;
                self.hold_active = true;
            } else {
                let _ = set_output_muted(state, true);
            }
            Some(true)
        }

        pub fn handle_hold_release(&mut self, state: &MappedApoState) -> Option<bool> {
            if !self.hold_active {
                self.hold_engaged_mute = false;
                return None;
            }
            let should_unmute = self.hold_engaged_mute;
            self.hold_active = false;
            self.hold_engaged_mute = false;
            if should_unmute {
                set_output_muted(state, false)
            } else {
                Some(true)
            }
        }

        pub fn handle_wm_hotkey(&mut self, _state: &MappedApoState) -> Option<bool> {
            None
        }

        pub fn poll_hold_release(&mut self, _state: &MappedApoState) -> Option<bool> {
            None
        }
    }
}

pub use imp::GlobalMuteHotkey;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_valid_shortcuts_matching_rust_core() {
        assert_eq!(
            parse_hotkey_shortcut("Ctrl+Alt+M").unwrap(),
            (MOD_CONTROL | MOD_ALT, u32::from(b'M'))
        );
        assert_eq!(
            parse_hotkey_shortcut("Shift+F12").unwrap(),
            (MOD_SHIFT, 0x70 + 11)
        );
        assert_eq!(parse_hotkey_shortcut("Win+Space").unwrap(), (MOD_WIN, 0x20));
        assert_eq!(
            parse_hotkey_shortcut("control + meta + 9").unwrap(),
            (MOD_CONTROL | MOD_WIN, u32::from(b'9'))
        );
        assert_eq!(
            parse_hotkey_shortcut("Alt+PageDown").unwrap(),
            (MOD_ALT, 0x22)
        );
        assert_eq!(
            parse_hotkey_shortcut("Ctrl+Return").unwrap(),
            (MOD_CONTROL, 0x0D)
        );
    }

    #[test]
    fn rejects_invalid_shortcuts() {
        assert!(parse_hotkey_shortcut("").is_err());
        assert!(parse_hotkey_shortcut("M").is_err());
        assert!(parse_hotkey_shortcut("Ctrl+").is_err());
        assert!(parse_hotkey_shortcut("+M").is_err());
        assert!(parse_hotkey_shortcut("Super+M").is_err());
        assert!(parse_hotkey_shortcut("Ctrl+F0").is_err());
        assert!(parse_hotkey_shortcut("Ctrl+F25").is_err());
        assert!(parse_hotkey_shortcut("Ctrl+Unknown").is_err());
    }

    #[test]
    fn hotkey_mode_round_trips() {
        assert_eq!("toggle".parse::<HotkeyMode>().unwrap(), HotkeyMode::Toggle);
        assert_eq!("HOLD".parse::<HotkeyMode>().unwrap(), HotkeyMode::Hold);
        assert!("double-tap".parse::<HotkeyMode>().is_err());
    }

    #[test]
    fn hold_press_and_release_unmutes_when_initially_unmuted() {
        let state = MappedApoState::new_in_memory();
        let mut hotkey = GlobalMuteHotkey::new(0, 0);

        assert_eq!(state.try_read_params().unwrap().output_muted, 0);
        assert_eq!(hotkey.handle_hold_press(&state), Some(true));
        assert!(hotkey.is_hold_active());
        assert_eq!(state.try_read_params().unwrap().output_muted, 1);

        assert_eq!(hotkey.handle_hold_release(&state), Some(false));
        assert!(!hotkey.is_hold_active());
        assert_eq!(state.try_read_params().unwrap().output_muted, 0);
    }

    #[test]
    fn hold_press_and_release_keeps_mic_muted_when_already_muted() {
        let state = MappedApoState::new_in_memory();
        state.update_params(|p| p.output_muted = 1);
        let mut hotkey = GlobalMuteHotkey::new(0, 0);

        assert_eq!(hotkey.handle_hold_press(&state), Some(true));
        assert!(hotkey.is_hold_active());
        assert_eq!(state.try_read_params().unwrap().output_muted, 1);

        assert_eq!(hotkey.handle_hold_release(&state), Some(true));
        assert!(!hotkey.is_hold_active());
        assert_eq!(state.try_read_params().unwrap().output_muted, 1);
    }

    #[test]
    fn hold_key_repeat_preserves_ownership_and_unmutes_on_release() {
        let state = MappedApoState::new_in_memory();
        let mut hotkey = GlobalMuteHotkey::new(0, 0);

        assert_eq!(hotkey.handle_hold_press(&state), Some(true));
        assert_eq!(hotkey.handle_hold_press(&state), Some(true));
        assert_eq!(hotkey.handle_hold_press(&state), Some(true));
        assert!(hotkey.is_hold_active());
        assert_eq!(state.try_read_params().unwrap().output_muted, 1);

        assert_eq!(hotkey.handle_hold_release(&state), Some(false));
        assert!(!hotkey.is_hold_active());
        assert_eq!(state.try_read_params().unwrap().output_muted, 0);
    }

    #[test]
    fn hold_key_repeat_keeps_mic_muted_when_already_muted() {
        let state = MappedApoState::new_in_memory();
        state.update_params(|p| p.output_muted = 1);
        let mut hotkey = GlobalMuteHotkey::new(0, 0);

        assert_eq!(hotkey.handle_hold_press(&state), Some(true));
        assert_eq!(hotkey.handle_hold_press(&state), Some(true));
        assert!(hotkey.is_hold_active());
        assert_eq!(state.try_read_params().unwrap().output_muted, 1);

        assert_eq!(hotkey.handle_hold_release(&state), Some(true));
        assert!(!hotkey.is_hold_active());
        assert_eq!(state.try_read_params().unwrap().output_muted, 1);
    }

    #[test]
    fn hold_unregister_clears_ownership_and_release_is_noop() {
        let state = MappedApoState::new_in_memory();
        let mut hotkey = GlobalMuteHotkey::new(0, 0);

        assert_eq!(hotkey.handle_hold_press(&state), Some(true));
        hotkey.unregister();
        assert!(!hotkey.is_hold_active());
        assert_eq!(hotkey.handle_hold_release(&state), None);
        assert_eq!(state.try_read_params().unwrap().output_muted, 1);
    }
}
