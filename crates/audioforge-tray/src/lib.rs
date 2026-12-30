//! Native Win32 resident tray host library for AudioForge Direct APO mode.

pub mod pipe_server;
pub mod protocol;
pub mod tray_win32;

use audioforge_apo_ipc::MappedApoState;
use std::path::PathBuf;

pub use pipe_server::{CommandHandler, PipeServer};
pub use protocol::{
    default_user_scope, derive_tray_view, format_status_response, parse_command,
    pipe_name_for_scope, IpcCommand, TrayTone, TrayView, PIPE_PREFIX, TRAY_TOOLTIP_LIMIT,
};
pub use tray_win32::{run_tray_host, TrayHostOptions};

/// Parsed command-line options for `audioforge-tray`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TrayConfig {
    pub smoke_test: bool,
    pub show_help: bool,
    pub ui_exe: PathBuf,
    pub state_path: Option<PathBuf>,
    pub user_scope: Option<String>,
    pub transport_mode: String,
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
        }
    }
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
            other => return Err(format!("unknown argument: {other}")),
        }
    }
    Ok(cfg)
}

/// Validate ABI header, IPC command parsing, pipe naming, and tray view logic in memory.
///
/// Touches neither `%ProgramData%` nor the Win32 shell/tray icon.
pub fn run_smoke_test() -> Result<(), String> {
    let state = MappedApoState::new_in_memory();
    if !state.validate_header() {
        return Err("SharedApoState header validation failed".to_owned());
    }
    if state.toggle_output_muted() != Some(true) || state.toggle_output_muted() != Some(false) {
        return Err("SharedApoState toggle_output_muted smoke check failed".to_owned());
    }

    let cases = [
        ("activate", IpcCommand::Activate),
        ("toggle-mute", IpcCommand::ToggleMute),
        ("quit", IpcCommand::Quit),
        ("window-closing", IpcCommand::WindowClosing),
        ("status", IpcCommand::Status),
        (r#"{"cmd":"activate"}"#, IpcCommand::Activate),
        (r#"{"cmd":"toggle-mute"}"#, IpcCommand::ToggleMute),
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

        assert_eq!(parse_command(""), None);
        assert_eq!(parse_command("   "), None);
        assert_eq!(parse_command("unknown"), None);
        assert_eq!(parse_command(r#"{"cmd":"unknown"}"#), None);
        assert_eq!(parse_command(r#"{"other":"status"}"#), None);
        assert_eq!(parse_command(r#"{"cmd":"status""#), None);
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
    fn parses_cli_flags_and_rejects_bad_transport() {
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
        ])
        .expect("parse_args");
        assert!(cfg.smoke_test);
        assert_eq!(cfg.ui_exe, PathBuf::from(r"C:\Apps\AudioForge.exe"));
        assert_eq!(cfg.state_path, Some(PathBuf::from(r"C:\Temp\state.bin")));
        assert_eq!(cfg.user_scope.as_deref(), Some("S-1-5-21-99"));
        assert_eq!(cfg.transport_mode, "virtual_cable");

        assert!(parse_args(["--transport", "bogus"]).is_err());
        assert!(parse_args(["--unknown"]).is_err());
        assert!(parse_args(["--ui-exe"]).is_err());
    }

    #[test]
    fn smoke_test_passes_in_memory() {
        assert!(run_smoke_test().is_ok());
    }
}
