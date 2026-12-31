//! Native Win32 resident tray host library for AudioForge Direct APO mode.

pub mod hotkey;
pub mod pipe_server;
pub mod protocol;
pub mod tray_win32;

use audioforge_apo_ipc::MappedApoState;
use std::path::PathBuf;

pub use hotkey::{
    parse_hotkey_shortcut, GlobalHotkeyConfig, GlobalMuteHotkey, HotkeyMode, HOLD_RELEASE_POLL_MS,
    HOTKEY_ID_MUTE, MOD_ALT, MOD_CONTROL, MOD_NOREPEAT, MOD_SHIFT, MOD_WIN,
};
pub use pipe_server::{send_pipe_command, send_pipe_command_to, CommandHandler, PipeServer};
pub use protocol::{
    default_user_scope, derive_tray_view, format_status_response, parse_command,
    pipe_name_for_scope, write_json_string, IpcCommand, TrayTone, TrayView, PIPE_PREFIX,
    TRAY_TOOLTIP_LIMIT,
};
pub use tray_win32::{run_tray_host, TrayHostOptions};

/// Windows named-pipe prefix for the open UI window IPC endpoint.
pub const UI_WINDOW_PIPE_PREFIX: &str = r"\\.\pipe\AudioForge.UiWindow.v1.";

/// Build the per-user named-pipe path for the open UI window IPC endpoint.
pub fn ui_window_pipe_name_for_sid(sid: &str) -> Result<String, String> {
    if !protocol::is_valid_sid_string(sid) {
        return Err(format!(
            "invalid Windows SID string for UI window pipe: {sid:?}"
        ));
    }
    Ok(format!("{UI_WINDOW_PIPE_PREFIX}{sid}"))
}

/// Return the UI window named-pipe path for the current Windows user SID.
pub fn current_user_ui_window_pipe_name() -> Result<String, String> {
    let sid = protocol::current_user_sid()
        .ok_or_else(|| "unable to determine current Windows user SID".to_owned())?;
    ui_window_pipe_name_for_sid(&sid)
}

/// Set `params.output_muted` idempotently in `state.bin`.
pub fn set_output_muted(state: &MappedApoState, muted: bool) -> Option<bool> {
    Some(state.update_params(|params| {
        params.output_muted = u8::from(muted);
        muted
    }))
}

/// Flip `params.output_muted` atomically in `state.bin`, returning the new state.
pub fn toggle_output_muted(state: &MappedApoState) -> Option<bool> {
    Some(state.update_params(|params| {
        let next = params.output_muted == 0;
        params.output_muted = u8::from(next);
        next
    }))
}

/// Flip `params.aec_enabled` atomically in `state.bin`, returning the new state.
pub fn toggle_aec_enabled(state: &MappedApoState) -> Option<bool> {
    Some(state.update_params(|params| {
        let next = params.aec_enabled == 0;
        params.aec_enabled = u8::from(next);
        next
    }))
}

/// One-shot CLI client command sent over the named pipe to a running tray host.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CliCommand {
    Mute,
    Unmute,
    ToggleMute,
    ToggleAec,
    Preset(String),
    StatusJson,
}

impl CliCommand {
    /// Encode this CLI command as a wire payload understood by [`parse_command`].
    pub fn to_wire_payload(&self) -> String {
        match self {
            Self::Mute => "mute".to_owned(),
            Self::Unmute => "unmute".to_owned(),
            Self::ToggleMute => "toggle-mute".to_owned(),
            Self::ToggleAec => "toggle-aec".to_owned(),
            Self::Preset(name) => {
                let mut out = String::from(r#"{"cmd":"set-preset","preset":"#);
                write_json_string(&mut out, name);
                out.push('}');
                out
            }
            Self::StatusJson => "status".to_owned(),
        }
    }
}

/// Parsed command-line options for `audioforge-tray`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TrayConfig {
    pub smoke_test: bool,
    pub show_help: bool,
    pub ui_exe: PathBuf,
    pub state_path: Option<PathBuf>,
    pub user_scope: Option<String>,
    pub transport_mode: String,
    pub hotkey: Option<String>,
    pub hotkey_mode: HotkeyMode,
    pub lock_mutes: bool,
    pub cli_command: Option<CliCommand>,
}

impl Default for TrayConfig {
    fn default() -> Self {
        let ui_exe = std::env::current_exe()
            .ok()
            .and_then(|exe| exe.parent().map(|dir| dir.join("AudioForge.exe")))
            .unwrap_or_else(|| PathBuf::from("AudioForge.exe"));
        Self {
            smoke_test: false,
            show_help: false,
            ui_exe,
            state_path: None,
            user_scope: None,
            transport_mode: "direct_apo".to_owned(),
            hotkey: None,
            hotkey_mode: HotkeyMode::Toggle,
            lock_mutes: false,
            cli_command: None,
        }
    }
}

fn set_cli_command(slot: &mut Option<CliCommand>, cmd: CliCommand) -> Result<(), String> {
    if slot.is_some() {
        return Err("specify only one CLI client command per invocation".to_owned());
    }
    *slot = Some(cmd);
    Ok(())
}

/// Parse CLI arguments (excluding `argv[0]`).
pub fn parse_args<I, S>(args: I) -> Result<TrayConfig, String>
where
    I: IntoIterator<Item = S>,
    S: Into<String>,
{
    let mut cfg = TrayConfig::default();
    let mut iter = args.into_iter().map(Into::into);
    while let Some(arg) = iter.next() {
        match arg.as_str() {
            "--smoke-test" => cfg.smoke_test = true,
            "--help" | "-h" => cfg.show_help = true,
            "--ui-exe" => {
                let value = iter
                    .next()
                    .ok_or_else(|| "missing value for --ui-exe".to_owned())?;
                cfg.ui_exe = PathBuf::from(value);
            }
            "--state-path" => {
                let value = iter
                    .next()
                    .ok_or_else(|| "missing value for --state-path".to_owned())?;
                cfg.state_path = Some(PathBuf::from(value));
            }
            "--user-scope" => {
                let value = iter
                    .next()
                    .ok_or_else(|| "missing value for --user-scope".to_owned())?;
                if value.is_empty() {
                    return Err("--user-scope must not be empty".to_owned());
                }
                cfg.user_scope = Some(value);
            }
            "--transport" => {
                let value = iter
                    .next()
                    .ok_or_else(|| "missing value for --transport".to_owned())?;
                match value.as_str() {
                    "direct_apo" | "virtual_cable" => cfg.transport_mode = value,
                    other => {
                        return Err(format!(
                            "invalid --transport value '{other}' (expected direct_apo or virtual_cable)"
                        ));
                    }
                }
            }
            "--hotkey" => {
                let value = iter
                    .next()
                    .ok_or_else(|| "missing value for --hotkey".to_owned())?;
                parse_hotkey_shortcut(&value)?;
                cfg.hotkey = Some(value);
            }
            "--hotkey-mode" => {
                let value = iter
                    .next()
                    .ok_or_else(|| "missing value for --hotkey-mode".to_owned())?;
                cfg.hotkey_mode = value.parse::<HotkeyMode>()?;
            }
            "--lock-mutes" => cfg.lock_mutes = true,
            "--mute" => set_cli_command(&mut cfg.cli_command, CliCommand::Mute)?,
            "--unmute" => set_cli_command(&mut cfg.cli_command, CliCommand::Unmute)?,
            "--toggle-mute" => set_cli_command(&mut cfg.cli_command, CliCommand::ToggleMute)?,
            "--toggle-aec" => set_cli_command(&mut cfg.cli_command, CliCommand::ToggleAec)?,
            "--preset" => {
                let value = iter
                    .next()
                    .ok_or_else(|| "missing value for --preset".to_owned())?;
                let trimmed = value.trim();
                if trimmed.is_empty() {
                    return Err("--preset must not be empty".to_owned());
                }
                set_cli_command(&mut cfg.cli_command, CliCommand::Preset(trimmed.to_owned()))?;
            }
            "--status-json" => set_cli_command(&mut cfg.cli_command, CliCommand::StatusJson)?,
            other => return Err(format!("unknown argument: {other}")),
        }
    }
    Ok(cfg)
}

/// Validate ABI header, IPC command parsing, hotkey parser, pipe naming, and tray view logic in memory.
///
/// Touches neither `%ProgramData%`, pipes, hotkeys, nor the Win32 shell/tray icon.
pub fn run_smoke_test() -> Result<(), String> {
    let state = MappedApoState::new_in_memory();
    if !state.validate_header() {
        return Err("SharedApoState header validation failed".to_owned());
    }
    if toggle_output_muted(&state) != Some(true) || toggle_output_muted(&state) != Some(false) {
        return Err("toggle_output_muted smoke check failed".to_owned());
    }
    if set_output_muted(&state, true) != Some(true)
        || set_output_muted(&state, false) != Some(false)
    {
        return Err("set_output_muted smoke check failed".to_owned());
    }
    if toggle_aec_enabled(&state) != Some(true) || toggle_aec_enabled(&state) != Some(false) {
        return Err("toggle_aec_enabled smoke check failed".to_owned());
    }

    let _ = parse_hotkey_shortcut("Ctrl+Alt+M")?;

    let cases = [
        ("activate", IpcCommand::Activate),
        ("toggle-mute", IpcCommand::ToggleMute),
        ("mute", IpcCommand::Mute),
        ("unmute", IpcCommand::Unmute),
        ("toggle-aec", IpcCommand::ToggleAec),
        (
            "set-preset Studio Warm",
            IpcCommand::SetPreset("Studio Warm".to_owned()),
        ),
        ("quit", IpcCommand::Quit),
        ("window-closing", IpcCommand::WindowClosing),
        ("status", IpcCommand::Status),
        (r#"{"cmd":"activate"}"#, IpcCommand::Activate),
        (r#"{"cmd":"toggle-mute"}"#, IpcCommand::ToggleMute),
        (r#"{"cmd":"mute"}"#, IpcCommand::Mute),
        (r#"{"cmd":"unmute"}"#, IpcCommand::Unmute),
        (r#"{"cmd":"toggle-aec"}"#, IpcCommand::ToggleAec),
        (
            r#"{"cmd":"set-preset","preset":"Studio Warm"}"#,
            IpcCommand::SetPreset("Studio Warm".to_owned()),
        ),
        (
            r#"{"cmd":"set-hotkey","shortcut":"Ctrl+Alt+M","mode":"hold","enabled":true}"#,
            IpcCommand::SetHotkey {
                shortcut: "Ctrl+Alt+M".to_owned(),
                mode: "hold".to_owned(),
                enabled: true,
            },
        ),
        (r#"{"cmd":"quit"}"#, IpcCommand::Quit),
        (r#"{"cmd":"window-closing"}"#, IpcCommand::WindowClosing),
        (r#"{"cmd":"status"}"#, IpcCommand::Status),
    ];
    for (input, expected) in cases {
        if parse_command(input) != Some(expected) {
            return Err(format!("parse_command({input:?}) failed smoke check"));
        }
    }
    if parse_command("nonexistent").is_some() {
        return Err("parse_command accepted unknown token".to_owned());
    }

    let pipe = pipe_name_for_scope("S-1-5-21-smoke");
    if pipe != r"\\.\pipe\AudioForge.SingleInstance.v1.S-1-5-21-smoke" {
        return Err(format!("unexpected pipe name: {pipe}"));
    }

    let ui_pipe = ui_window_pipe_name_for_sid("S-1-5-21-100-200-300-1001")?;
    if ui_pipe != r"\\.\pipe\AudioForge.UiWindow.v1.S-1-5-21-100-200-300-1001" {
        return Err(format!("unexpected UI window pipe name: {ui_pipe}"));
    }

    let status = format_status_response(true, false, false, false, true);
    if !status.contains(r#""ok":true"#) || !status.contains(r#""alive":true"#) {
        return Err(format!("unexpected status JSON: {status}"));
    }

    let view = derive_tray_view(true, false, false, false, "direct_apo");
    if view.tone != TrayTone::Active || view.tooltip.len() > TRAY_TOOLTIP_LIMIT {
        return Err("derive_tray_view smoke check failed".to_owned());
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::protocol::is_valid_sid_string;

    #[test]
    fn parses_plain_and_json_ipc_commands() {
        assert_eq!(parse_command("activate"), Some(IpcCommand::Activate));
        assert_eq!(
            parse_command("  toggle-mute\r\n"),
            Some(IpcCommand::ToggleMute)
        );
        assert_eq!(parse_command("mute"), Some(IpcCommand::Mute));
        assert_eq!(parse_command("unmute"), Some(IpcCommand::Unmute));
        assert_eq!(parse_command("toggle-aec"), Some(IpcCommand::ToggleAec));
        assert_eq!(
            parse_command("set-preset Studio Warm"),
            Some(IpcCommand::SetPreset("Studio Warm".to_owned()))
        );
        assert_eq!(parse_command("set-preset   "), None);
        assert_eq!(parse_command("quit"), Some(IpcCommand::Quit));
        assert_eq!(
            parse_command("window-closing"),
            Some(IpcCommand::WindowClosing)
        );
        assert_eq!(parse_command("status"), Some(IpcCommand::Status));

        assert_eq!(
            parse_command(r#"{"cmd":"activate"}"#),
            Some(IpcCommand::Activate)
        );
        assert_eq!(
            parse_command(r#"{ "cmd" : "toggle-mute" }"#),
            Some(IpcCommand::ToggleMute)
        );
        assert_eq!(
            parse_command(r#"{"cmd":"status","extra":1}"#),
            Some(IpcCommand::Status)
        );
        assert_eq!(
            parse_command(r#"{"preset":"Studio \"Warm\" \\ v2","cmd":"set-preset"}"#),
            Some(IpcCommand::SetPreset(r#"Studio "Warm" \ v2"#.to_owned()))
        );
        assert_eq!(
            parse_command(
                r#"{"cmd":"set-hotkey","shortcut":"Ctrl+Alt+M","mode":"hold","enabled":true}"#
            ),
            Some(IpcCommand::SetHotkey {
                shortcut: "Ctrl+Alt+M".to_owned(),
                mode: "hold".to_owned(),
                enabled: true,
            })
        );
        assert_eq!(
            parse_command(r#"{"cmd":"set-hotkey","enabled":false,"mode":"toggle"}"#),
            Some(IpcCommand::SetHotkey {
                shortcut: String::new(),
                mode: "toggle".to_owned(),
                enabled: false,
            })
        );

        assert_eq!(parse_command(""), None);
        assert_eq!(parse_command("   "), None);
        assert_eq!(parse_command("unknown"), None);
        assert_eq!(parse_command(r#"{"cmd":"unknown"}"#), None);
        assert_eq!(parse_command(r#"{"other":"status"}"#), None);
        assert_eq!(parse_command(r#"{"cmd":"status""#), None);
        assert_eq!(
            parse_command(r#"{"cmd":"set-preset","preset":"   "}"#),
            None
        );
        assert_eq!(
            parse_command(
                r#"{"cmd":"set-hotkey","shortcut":"Ctrl+Alt+M","mode":"bogus","enabled":true}"#
            ),
            None
        );
    }

    #[test]
    fn state_mutation_round_trips_mute_unmute_and_toggle_aec() {
        let state = MappedApoState::new_in_memory();

        assert_eq!(set_output_muted(&state, true), Some(true));
        assert_eq!(state.try_read_params().unwrap().output_muted, 1);
        // Idempotent second call keeps muted = 1.
        assert_eq!(set_output_muted(&state, true), Some(true));
        assert_eq!(state.try_read_params().unwrap().output_muted, 1);

        assert_eq!(set_output_muted(&state, false), Some(false));
        assert_eq!(state.try_read_params().unwrap().output_muted, 0);
        assert_eq!(set_output_muted(&state, false), Some(false));
        assert_eq!(state.try_read_params().unwrap().output_muted, 0);

        assert_eq!(toggle_output_muted(&state), Some(true));
        assert_eq!(state.try_read_params().unwrap().output_muted, 1);
        assert_eq!(toggle_output_muted(&state), Some(false));
        assert_eq!(state.try_read_params().unwrap().output_muted, 0);

        assert_eq!(state.try_read_params().unwrap().aec_enabled, 0);
        assert_eq!(toggle_aec_enabled(&state), Some(true));
        assert_eq!(state.try_read_params().unwrap().aec_enabled, 1);
        assert_eq!(toggle_aec_enabled(&state), Some(false));
        assert_eq!(state.try_read_params().unwrap().aec_enabled, 0);
    }

    #[test]
    fn update_params_backed_mutations_preserve_unrelated_fields() {
        let state = MappedApoState::new_in_memory();
        state.update_params(|params| {
            params.bypass = 1;
            params.aec_suppression_mode = 2;
            params.gate_threshold_db = -42.5;
            params.reset_epoch = 17;
        });

        assert_eq!(set_output_muted(&state, true), Some(true));
        assert_eq!(toggle_aec_enabled(&state), Some(true));
        assert_eq!(toggle_output_muted(&state), Some(false));

        let params = state.try_read_params().expect("read params");
        assert_eq!(params.output_muted, 0);
        assert_eq!(params.aec_enabled, 1);
        assert_eq!(params.bypass, 1);
        assert_eq!(params.aec_suppression_mode, 2);
        assert_eq!(params.gate_threshold_db, -42.5);
        assert_eq!(params.reset_epoch, 17);
    }

    #[test]
    fn ui_window_pipe_name_validates_sid_and_formats_path() {
        assert_eq!(
            ui_window_pipe_name_for_sid("S-1-5-21-100-200-300-1001").unwrap(),
            r"\\.\pipe\AudioForge.UiWindow.v1.S-1-5-21-100-200-300-1001"
        );
        assert!(ui_window_pipe_name_for_sid("").is_err());
        assert!(ui_window_pipe_name_for_sid("not-a-sid").is_err());
        assert!(ui_window_pipe_name_for_sid("S-1-5-21-smoke").is_err());
        assert!(ui_window_pipe_name_for_sid(r"S-1-5\..\evil").is_err());
        assert!(ui_window_pipe_name_for_sid("S-1-5)(A;;GA;;;WD").is_err());
    }

    #[test]
    fn formats_status_json_response() {
        assert_eq!(
            format_status_response(true, false, true, false, true),
            r#"{"ok":true,"alive":true,"muted":false,"bypass":true,"fault_passthrough":false,"ui_running":true}"#
        );
        assert_eq!(
            format_status_response(false, true, false, true, false),
            r#"{"ok":true,"alive":false,"muted":true,"bypass":false,"fault_passthrough":true,"ui_running":false}"#
        );
    }

    #[test]
    fn builds_per_user_pipe_names_and_validates_sids() {
        assert_eq!(
            pipe_name_for_scope("S-1-5-21-100-200-300-1001"),
            r"\\.\pipe\AudioForge.SingleInstance.v1.S-1-5-21-100-200-300-1001"
        );
        assert!(is_valid_sid_string("S-1-5-21-100-200-300-1001"));
        assert!(!is_valid_sid_string(""));
        assert!(!is_valid_sid_string("S-1-5)(A;;GA;;;WD"));
        assert!(!is_valid_sid_string("not-a-sid"));
    }

    #[test]
    fn derives_tray_tooltip_state_machine() {
        let fault = derive_tray_view(true, true, true, true, "direct_apo");
        assert_eq!(fault.tone, TrayTone::Fault);
        assert!(fault.tooltip.contains("Fault"));

        let inactive_apo = derive_tray_view(false, false, false, false, "direct_apo");
        assert_eq!(inactive_apo.tone, TrayTone::Inactive);
        assert_eq!(inactive_apo.status_label, "APO inactive");

        let inactive_vc = derive_tray_view(false, false, false, false, "virtual_cable");
        assert_eq!(inactive_vc.tone, TrayTone::Inactive);
        assert_eq!(inactive_vc.status_label, "Inactive");

        let muted = derive_tray_view(true, true, true, false, "direct_apo");
        assert_eq!(muted.tone, TrayTone::Muted);
        assert!(muted.tooltip.contains("Muted"));

        let bypass = derive_tray_view(true, false, true, false, "virtual_cable");
        assert_eq!(bypass.tone, TrayTone::Bypass);
        assert!(bypass.tooltip.contains("Virtual Cable"));

        let active = derive_tray_view(true, false, false, false, "direct_apo");
        assert_eq!(active.tone, TrayTone::Active);
        assert_eq!(active.tooltip, "AudioForge (Direct APO) - Active");
        assert!(active.tooltip.chars().count() <= TRAY_TOOLTIP_LIMIT);
    }

    #[test]
    fn parses_cli_flags_daemon_and_client_commands() {
        let default_cfg = parse_args(std::iter::empty::<String>()).expect("default parse_args");
        assert!(!default_cfg.lock_mutes);

        let cfg = parse_args([
            "--smoke-test",
            "--ui-exe",
            r"C:\Apps\AudioForge.exe",
            "--state-path",
            r"C:\Temp\state.bin",
            "--user-scope",
            "S-1-5-21-99",
            "--transport",
            "virtual_cable",
            "--hotkey",
            "Ctrl+Alt+M",
            "--hotkey-mode",
            "hold",
            "--lock-mutes",
        ])
        .expect("parse_args");
        assert!(cfg.smoke_test);
        assert_eq!(cfg.ui_exe, PathBuf::from(r"C:\Apps\AudioForge.exe"));
        assert_eq!(cfg.state_path, Some(PathBuf::from(r"C:\Temp\state.bin")));
        assert_eq!(cfg.user_scope.as_deref(), Some("S-1-5-21-99"));
        assert_eq!(cfg.transport_mode, "virtual_cable");
        assert_eq!(cfg.hotkey.as_deref(), Some("Ctrl+Alt+M"));
        assert_eq!(cfg.hotkey_mode, HotkeyMode::Hold);
        assert!(cfg.lock_mutes);
        assert_eq!(cfg.cli_command, None);

        assert_eq!(
            parse_args(["--mute"]).unwrap().cli_command,
            Some(CliCommand::Mute)
        );
        assert_eq!(
            parse_args(["--unmute"]).unwrap().cli_command,
            Some(CliCommand::Unmute)
        );
        assert_eq!(
            parse_args(["--toggle-mute"]).unwrap().cli_command,
            Some(CliCommand::ToggleMute)
        );
        assert_eq!(
            parse_args(["--toggle-aec"]).unwrap().cli_command,
            Some(CliCommand::ToggleAec)
        );
        assert_eq!(
            parse_args(["--preset", "Studio Warm"]).unwrap().cli_command,
            Some(CliCommand::Preset("Studio Warm".to_owned()))
        );
        assert_eq!(
            parse_args(["--status-json"]).unwrap().cli_command,
            Some(CliCommand::StatusJson)
        );

        assert_eq!(
            CliCommand::Preset("Studio \"Warm\"".to_owned()).to_wire_payload(),
            r#"{"cmd":"set-preset","preset":"Studio \"Warm\""}"#
        );

        assert!(parse_args(["--mute", "--unmute"]).is_err());
        assert!(parse_args(["--preset", "  "]).is_err());
        assert!(parse_args(["--hotkey", "M"]).is_err());
        assert!(parse_args(["--hotkey-mode", "bogus"]).is_err());
        assert!(parse_args(["--transport", "bogus"]).is_err());
        assert!(parse_args(["--unknown"]).is_err());
        assert!(parse_args(["--ui-exe"]).is_err());
    }

    #[test]
    fn smoke_test_passes_in_memory() {
        assert!(run_smoke_test().is_ok());
    }
}
