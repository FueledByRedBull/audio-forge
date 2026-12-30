//! Entry point for `audioforge-tray.exe`.

use audioforge_apo_ipc::{default_state_path, MappedApoState};
use audioforge_tray::{
    default_user_scope, parse_args, pipe_name_for_scope, run_smoke_test, run_tray_host,
    TrayHostOptions,
};
use std::process::ExitCode;
use std::sync::Arc;

fn print_usage() {
    println!(
        "Usage: audioforge-tray [OPTIONS]\n\
         \n\
         Options:\n\
         \x20 --smoke-test                  Validate ABI, IPC parser, and pipe naming, then exit 0\n\
         \x20 --ui-exe <path>               Path to AudioForge.exe (default: sibling executable)\n\
         \x20 --state-path <path>           Override path to shared-memory state.bin\n\
         \x20 --user-scope <scope>          Override per-user named-pipe SID scope\n\
         \x20 --transport <mode>            direct_apo (default) or virtual_cable\n\
         \x20 -h, --help                    Show this help message"
    );
}

fn run() -> Result<(), String> {
    let config = parse_args(std::env::args().skip(1))?;
    if config.show_help {
        print_usage();
        return Ok(());
    }
    if config.smoke_test {
        run_smoke_test()?;
        println!("audioforge-tray smoke-test: ok");
        return Ok(());
    }

    let (state_path, apply_sddl) = match config.state_path {
        Some(path) => (path, false),
        None => (default_state_path(), true),
    };
    let state = Arc::new(MappedApoState::open_or_create(&state_path, apply_sddl)?);
    let scope = config.user_scope.unwrap_or_else(default_user_scope);
    let pipe_name = pipe_name_for_scope(&scope);

    run_tray_host(TrayHostOptions {
        pipe_name,
        ui_exe: config.ui_exe,
        transport_mode: config.transport_mode,
        state,
    })
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("audioforge-tray: {err}");
            ExitCode::FAILURE
        }
    }
}
