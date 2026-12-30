//! Entry point for `audioforge-tray.exe`.

use audioforge_apo_ipc::{default_state_path, MappedApoState};
use audioforge_tray::{
    default_user_scope, parse_args, pipe_name_for_scope, run_smoke_test, run_tray_host,
    send_pipe_command, GlobalHotkeyConfig, TrayHostOptions,
};
use std::process::ExitCode;
use std::sync::Arc;

fn print_usage() {
    println!(
        "Usage: audioforge-tray [OPTIONS]\n\
         \n\
         Daemon options:\n\
         \x20 --smoke-test                  Validate ABI, IPC parser, hotkey parser, and pipe naming, then exit 0\n\
         \x20 --ui-exe <path>               Path to AudioForge.exe (default: sibling executable)\n\
         \x20 --state-path <path>           Override path to shared-memory state.bin\n\
         \x20 --user-scope <scope>          Override per-user named-pipe SID scope\n\
         \x20 --transport <mode>            direct_apo (default) or virtual_cable\n\
         \x20 --hotkey <shortcut>           Register global mute hotkey (e.g. Ctrl+Alt+M)\n\
         \x20 --hotkey-mode <mode>          toggle (default) or hold\n\
         \x20 --lock-mutes                  Mute microphone while Windows session is locked\n\
         \n\
         Client options (send one command to the running tray host and exit):\n\
         \x20 --mute                        Set output_muted = 1\n\
         \x20 --unmute                      Set output_muted = 0\n\
         \x20 --toggle-mute                 Toggle output_muted\n\
         \x20 --toggle-aec                  Toggle aec_enabled\n\
         \x20 --preset <name>               Send set-preset command\n\
         \x20 --status-json                 Query status JSON\n\
         \x20 -h, --help                    Show this help message"
    );
}

fn run() -> Result<ExitCode, String> {
    let config = parse_args(std::env::args().skip(1))?;
    if config.show_help {
        print_usage();
        return Ok(ExitCode::SUCCESS);
    }
    if config.smoke_test {
        run_smoke_test()?;
        println!("audioforge-tray smoke-test: ok");
        return Ok(ExitCode::SUCCESS);
    }

    let scope = config.user_scope.unwrap_or_else(default_user_scope);
    let pipe_name = pipe_name_for_scope(&scope);

    if let Some(cli_cmd) = config.cli_command {
        let response = send_pipe_command(&pipe_name, &cli_cmd.to_wire_payload())?;
        println!("{response}");
        if response.contains(r#""ok":false"#) {
            return Ok(ExitCode::FAILURE);
        }
        return Ok(ExitCode::SUCCESS);
    }

    let (state_path, apply_sddl) = match config.state_path {
        Some(path) => (path, false),
        None => (default_state_path(), true),
    };
    let state = Arc::new(MappedApoState::open_or_create(&state_path, apply_sddl)?);
    let hotkey = match config.hotkey {
        Some(shortcut) => GlobalHotkeyConfig {
            shortcut,
            mode: config.hotkey_mode,
            enabled: true,
        },
        None => GlobalHotkeyConfig {
            mode: config.hotkey_mode,
            ..GlobalHotkeyConfig::default()
        },
    };

    run_tray_host(TrayHostOptions {
        pipe_name,
        ui_exe: config.ui_exe,
        transport_mode: config.transport_mode,
        state,
        hotkey,
        lock_mutes: config.lock_mutes,
    })?;
    Ok(ExitCode::SUCCESS)
}

fn main() -> ExitCode {
    match run() {
        Ok(code) => code,
        Err(err) => {
            eprintln!("audioforge-tray: {err}");
            ExitCode::FAILURE
        }
    }
}
