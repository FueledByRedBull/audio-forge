//! CLI entry point for `audioforge-apo-ctl.exe`.

use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::atomic::{AtomicBool, Ordering};

#[cfg(windows)]
use audioforge_apo_ctl::canary::{
    install_with_canary_fallback, CanaryInstallOptions, Win32AudioServiceRestarter,
};
use audioforge_apo_ctl::canary::{
    CanaryConfig, CanaryProbe, Win32CanaryProbe, DEFAULT_CANARY_TIMEOUT_MS,
};
#[cfg(windows)]
use audioforge_apo_ctl::clsid::{
    endpoint_fx_properties_key, endpoint_properties_key,
    PKEY_DEVICES_AUDIO_DEVICE_RAW_PROCESSING_SUPPORTED,
};
use audioforge_apo_ctl::clsid::{
    normalize_guid, ApoSlot, AUDIOFORGE_AEC_MFX_APO_CLSID, AUDIOFORGE_CAPTURE_APO_CLSID,
};
#[cfg(windows)]
use audioforge_apo_ctl::journal::RegValue;
use audioforge_apo_ctl::journal::{default_journal_path, write_json_string, RollbackJournal};
#[cfg(windows)]
use audioforge_apo_ctl::raw_policy::is_raw_processing_enabled;
use audioforge_apo_ctl::raw_policy::watch_capture_properties_for_raw_reset;
use audioforge_apo_ctl::registry::SlotRequest;
#[cfg(windows)]
use audioforge_apo_ctl::registry::{
    install_endpoint_apo, reconcile_endpoint, repair_from_journal, set_endpoint_raw_bypass,
    uninstall_all_from_journal, InstallOptions, RegistryStore, Win32RegistryStore,
};
#[cfg(windows)]
use audioforge_apo_ctl::tasks::stage_apo_binaries;
use audioforge_apo_ctl::tasks::{
    canonical_program_files_apo_dir, install_scheduled_tasks, remove_scheduled_tasks,
    TASK_RECONCILE_NAME, TASK_REPAIR_NAME,
};

static WATCH_STOP: AtomicBool = AtomicBool::new(false);

fn print_usage() {
    println!(
        "\
audioforge-apo-ctl - AudioForge Windows APO registration and recovery CLI

USAGE:
  audioforge-apo-ctl status [--dry-run] [--json]
  audioforge-apo-ctl --smoke-test
  audioforge-apo-ctl install --endpoint <id> [--slot auto|efx|sfx|mfx] [--aec] [--disable-raw] [--dll <path>] [--source-dir <path>] [--no-com] [--verify] [--canary-timeout-ms <ms>] [--state-path <path>] [--dry-run]
  audioforge-apo-ctl canary --endpoint <id> [--timeout-ms 2500] [--state-path <path>] [--json]
  audioforge-apo-ctl uninstall
  audioforge-apo-ctl repair
  audioforge-apo-ctl reconcile [--endpoint <id>]
  audioforge-apo-ctl raw-bypass --endpoint <id> (--enable | --disable)
  audioforge-apo-ctl tasks (--install | --remove) [--exe <path>]
  audioforge-apo-ctl watch-raw --endpoint <id>
"
    );
}

#[cfg(windows)]
fn open_live_store() -> Win32RegistryStore {
    Win32RegistryStore
}

#[cfg(not(windows))]
fn open_live_store() -> Result<(), String> {
    Err("live HKLM registry access is only supported on Windows".to_string())
}

#[cfg(windows)]
fn install_ctrl_c_handler() {
    unsafe extern "system" fn handler(_ctrl_type: u32) -> i32 {
        WATCH_STOP.store(true, Ordering::Release);
        1
    }

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn SetConsoleCtrlHandler(
            handler_routine: Option<unsafe extern "system" fn(u32) -> i32>,
            add: i32,
        ) -> i32;
    }

    // SAFETY: Registers a static extern "system" callback that only sets an AtomicBool.
    // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
    unsafe {
        let _ = SetConsoleCtrlHandler(Some(handler), 1);
    }
}

fn cmd_status(args: &[String]) -> Result<(), String> {
    let mut dry_run = false;
    let mut as_json = false;
    for arg in args {
        match arg.as_str() {
            "--dry-run" => dry_run = true,
            "--json" => as_json = true,
            other => return Err(format!("unknown flag '{other}' for status")),
        }
    }

    let journal_path = default_journal_path();
    let apo_dir = canonical_program_files_apo_dir();

    if dry_run {
        if as_json {
            let mut out = String::new();
            out.push_str("{\n  \"mode\": \"dry-run\",\n  \"platform\": ");
            write_json_string(&mut out, std::env::consts::OS);
            out.push_str(",\n  \"journal_path\": ");
            write_json_string(&mut out, &journal_path.to_string_lossy());
            out.push_str(",\n  \"apo_dir\": ");
            write_json_string(&mut out, &apo_dir.to_string_lossy());
            out.push_str(",\n  \"capture_clsid\": ");
            write_json_string(&mut out, AUDIOFORGE_CAPTURE_APO_CLSID);
            out.push_str(",\n  \"aec_mfx_clsid\": ");
            write_json_string(&mut out, AUDIOFORGE_AEC_MFX_APO_CLSID);
            out.push_str(",\n  \"tasks\": [");
            write_json_string(&mut out, TASK_REPAIR_NAME);
            out.push_str(", ");
            write_json_string(&mut out, TASK_RECONCILE_NAME);
            out.push_str("]\n}");
            println!("{out}");
        } else {
            println!("audioforge-apo-ctl status (dry-run)");
            println!("  platform:      {}", std::env::consts::OS);
            println!("  journal:       {}", journal_path.display());
            println!("  apo_dir:       {}", apo_dir.display());
            println!("  capture_clsid: {AUDIOFORGE_CAPTURE_APO_CLSID}");
            println!("  aec_mfx_clsid: {AUDIOFORGE_AEC_MFX_APO_CLSID}");
            println!("  tasks:         {TASK_REPAIR_NAME}, {TASK_RECONCILE_NAME}");
        }
        return Ok(());
    }

    let journal = RollbackJournal::load(&journal_path)
        .map_err(|e| format!("failed to read journal '{}': {e}", journal_path.display()))?;

    #[cfg(windows)]
    let store = open_live_store();

    if as_json {
        let mut out = String::new();
        out.push_str("{\n  \"mode\": \"live\",\n  \"journal_path\": ");
        write_json_string(&mut out, &journal_path.to_string_lossy());
        out.push_str(",\n  \"journal_present\": ");
        out.push_str(if journal.is_some() { "true" } else { "false" });
        out.push_str(",\n  \"endpoints\": [");
        if let Some(ref j) = journal {
            for (idx, ep) in j.endpoints.iter().enumerate() {
                if idx > 0 {
                    out.push(',');
                }
                let raw_enabled = query_raw_enabled_json(
                    #[cfg(windows)]
                    &store,
                    &ep.endpoint_id,
                );
                out.push_str("\n    { \"endpoint_id\": ");
                write_json_string(&mut out, &ep.endpoint_id);
                out.push_str(", \"slot\": ");
                write_json_string(&mut out, ep.slot.as_str());
                out.push_str(", \"installed_clsid\": ");
                write_json_string(&mut out, &ep.installed_clsid);
                out.push_str(&format!(
                    ", \"aec_enabled\": {}, \"raw_disabled\": {}, \"raw_enabled_live\": {raw_enabled} }}",
                    ep.aec_enabled, ep.raw_disabled
                ));
            }
            if !j.endpoints.is_empty() {
                out.push('\n');
                out.push_str("  ");
            }
        }
        out.push_str("]\n}");
        println!("{out}");
    } else {
        println!("journal: {}", journal_path.display());
        match journal {
            None => println!("no AudioForge APO installations recorded"),
            Some(j) => {
                println!(
                    "installed_clsids: {}",
                    if j.installed_clsids.is_empty() {
                        "(none)".to_string()
                    } else {
                        j.installed_clsids.join(", ")
                    }
                );
                for ep in &j.endpoints {
                    #[cfg(windows)]
                    let present = endpoint_fx_properties_key(&ep.endpoint_id)
                        .ok()
                        .and_then(|k| store.key_exists(&k).ok())
                        .unwrap_or(false);
                    #[cfg(not(windows))]
                    let present = false;
                    println!(
                        "  endpoint {} slot={} clsid={} aec={} raw_disabled={} present={}",
                        ep.endpoint_id,
                        ep.slot,
                        ep.installed_clsid,
                        ep.aec_enabled,
                        ep.raw_disabled,
                        present
                    );
                }
            }
        }
    }
    Ok(())
}

#[cfg(windows)]
fn query_raw_enabled_json(store: &dyn RegistryStore, endpoint_id: &str) -> &'static str {
    let Ok(props) = endpoint_properties_key(endpoint_id) else {
        return "null";
    };
    match store.read_value(&props, PKEY_DEVICES_AUDIO_DEVICE_RAW_PROCESSING_SUPPORTED) {
        Ok(Some(RegValue::Binary(bytes))) => match is_raw_processing_enabled(&bytes) {
            Ok(true) => "true",
            Ok(false) => "false",
            Err(_) => "null",
        },
        _ => "null",
    }
}

#[cfg(not(windows))]
fn query_raw_enabled_json(_endpoint_id: &str) -> &'static str {
    "null"
}

fn require_arg_value<'a>(
    args: &'a [String],
    idx: &mut usize,
    flag: &str,
) -> Result<&'a str, String> {
    *idx += 1;
    args.get(*idx)
        .map(String::as_str)
        .ok_or_else(|| format!("missing value for '{flag}'"))
}

fn parse_u64_flag(raw: &str, flag: &str) -> Result<u64, String> {
    raw.parse::<u64>()
        .map_err(|_| format!("invalid integer value '{raw}' for '{flag}'"))
}

fn cmd_install(args: &[String]) -> Result<(), String> {
    let mut endpoint_id: Option<String> = None;
    let mut slot_request = SlotRequest::Auto;
    let mut want_aec = false;
    let mut disable_raw = false;
    let mut dll_path: Option<PathBuf> = None;
    let mut source_dir: Option<PathBuf> = None;
    let mut register_com = true;
    let mut verify = false;
    let mut dry_run = false;
    let mut canary_timeout_ms = DEFAULT_CANARY_TIMEOUT_MS;
    let mut state_path: Option<PathBuf> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--endpoint" => {
                endpoint_id = Some(require_arg_value(args, &mut i, "--endpoint")?.to_string());
            }
            "--slot" => {
                let raw = require_arg_value(args, &mut i, "--slot")?;
                slot_request = if raw.eq_ignore_ascii_case("auto") {
                    SlotRequest::Auto
                } else {
                    SlotRequest::Explicit(raw.parse::<ApoSlot>()?)
                };
            }
            "--aec" => want_aec = true,
            "--disable-raw" => disable_raw = true,
            "--dll" => {
                dll_path = Some(PathBuf::from(require_arg_value(args, &mut i, "--dll")?));
            }
            "--source-dir" => {
                source_dir = Some(PathBuf::from(require_arg_value(
                    args,
                    &mut i,
                    "--source-dir",
                )?));
            }
            "--no-com" => register_com = false,
            "--verify" => verify = true,
            "--dry-run" => dry_run = true,
            "--canary-timeout-ms" => {
                let raw = require_arg_value(args, &mut i, "--canary-timeout-ms")?;
                canary_timeout_ms = parse_u64_flag(raw, "--canary-timeout-ms")?;
            }
            "--state-path" => {
                state_path = Some(PathBuf::from(require_arg_value(
                    args,
                    &mut i,
                    "--state-path",
                )?));
            }
            other => return Err(format!("unknown flag '{other}' for install")),
        }
        i += 1;
    }

    let endpoint_id = endpoint_id.ok_or_else(|| "install requires --endpoint <id>".to_string())?;
    let normalized_endpoint = normalize_guid(&endpoint_id)?;
    let apo_dir = canonical_program_files_apo_dir();

    if dry_run {
        let staged_dll = dll_path
            .clone()
            .unwrap_or_else(|| apo_dir.join("audioforge_apo.dll"));
        let planned_src = source_dir.or_else(|| {
            if dll_path.is_none() {
                std::env::current_exe()
                    .ok()
                    .and_then(|p| p.parent().map(PathBuf::from))
            } else {
                None
            }
        });
        println!("audioforge-apo-ctl install (dry-run)");
        println!("  endpoint:   {normalized_endpoint}");
        println!("  apo_dir:    {}", apo_dir.display());
        println!("  dll_path:   {}", staged_dll.display());
        if let Some(src) = planned_src {
            println!("  source_dir: {}", src.display());
        }
        return Ok(());
    }

    #[cfg(windows)]
    {
        let dll_path = if source_dir.is_some() || (register_com && dll_path.is_none()) {
            let src = source_dir
                .or_else(|| {
                    std::env::current_exe()
                        .ok()
                        .and_then(|p| p.parent().map(PathBuf::from))
                })
                .ok_or_else(|| {
                    "cannot determine APO source directory; pass --source-dir <path>".to_string()
                })?;
            let _staged_dll = stage_apo_binaries(&src, &apo_dir)?;
            Some(apo_dir.join("audioforge_apo.dll"))
        } else if register_com {
            Some(dll_path.unwrap_or_else(|| apo_dir.join("audioforge_apo.dll")))
        } else {
            dll_path
        };

        let resolved_state_path = state_path
            .clone()
            .unwrap_or_else(audioforge_apo_ipc::default_state_path);
        let apply_sddl = resolved_state_path == audioforge_apo_ipc::default_state_path();
        let _ =
            audioforge_apo_ipc::MappedApoState::open_or_create(&resolved_state_path, apply_sddl)
                .map_err(|e| {
                    format!(
                        "failed to initialize APO state file '{}': {e}",
                        resolved_state_path.display()
                    )
                })?;

        let journal_path = default_journal_path();
        let mut journal = RollbackJournal::load(&journal_path)
            .map_err(|e| format!("failed to load journal: {e}"))?
            .unwrap_or_default();
        let mut store = open_live_store();

        if verify {
            let probe = Win32CanaryProbe::new(state_path);
            let restarter = Win32AudioServiceRestarter;
            let result = install_with_canary_fallback(
                &mut store,
                &mut journal,
                &journal_path,
                &CanaryInstallOptions {
                    endpoint_id: normalized_endpoint,
                    slot_request,
                    want_aec,
                    disable_raw,
                    dll_path,
                    register_com,
                    canary_config: CanaryConfig {
                        timeout_ms: canary_timeout_ms,
                        ..CanaryConfig::default()
                    },
                },
                &probe,
                &restarter,
            )?;
            println!("{}", result.summary);
            for attempt in &result.attempts {
                let detail = attempt
                    .error
                    .as_deref()
                    .or_else(|| attempt.outcome.as_ref().map(|o| o.reason.as_str()))
                    .unwrap_or("ok");
                println!("  attempt slot={}: {detail}", attempt.slot);
            }
            if result.installed_slot.is_none() {
                return Err(result.summary);
            }
            return Ok(());
        }

        let _ = (canary_timeout_ms, state_path);
        let outcome = install_endpoint_apo(
            &mut store,
            &mut journal,
            &journal_path,
            &InstallOptions {
                endpoint_id: normalized_endpoint,
                slot_request,
                want_aec,
                disable_raw,
                dll_path,
                register_com,
            },
        )?;
        println!(
            "installed {} on {} (slot={}, aec={}, raw_disabled={})",
            outcome.clsid,
            outcome.endpoint_id,
            outcome.slot,
            outcome.aec_active,
            outcome.raw_disabled
        );
        println!("  reason: {}", outcome.probe_reason);
        if let Some(vendor) = outcome.promoted_vendor_clsid {
            println!("  promoted vendor CLSID: {vendor}");
        }
        Ok(())
    }
    #[cfg(not(windows))]
    {
        let _ = (
            normalized_endpoint,
            apo_dir,
            slot_request,
            want_aec,
            disable_raw,
            dll_path,
            source_dir,
            register_com,
            verify,
            canary_timeout_ms,
            state_path,
        );
        open_live_store()
    }
}

fn cmd_canary(args: &[String]) -> Result<(), String> {
    let mut endpoint_id: Option<String> = None;
    let mut timeout_ms = DEFAULT_CANARY_TIMEOUT_MS;
    let mut state_path: Option<PathBuf> = None;
    let mut as_json = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--endpoint" => {
                endpoint_id = Some(normalize_guid(require_arg_value(
                    args,
                    &mut i,
                    "--endpoint",
                )?)?);
            }
            "--timeout-ms" => {
                let raw = require_arg_value(args, &mut i, "--timeout-ms")?;
                timeout_ms = parse_u64_flag(raw, "--timeout-ms")?;
            }
            "--state-path" => {
                state_path = Some(PathBuf::from(require_arg_value(
                    args,
                    &mut i,
                    "--state-path",
                )?));
            }
            "--json" => as_json = true,
            other => return Err(format!("unknown flag '{other}' for canary")),
        }
        i += 1;
    }

    let endpoint_id = endpoint_id.ok_or_else(|| "canary requires --endpoint <id>".to_string())?;
    let probe = Win32CanaryProbe::new(state_path);
    let outcome = probe.probe_endpoint(
        &endpoint_id,
        &CanaryConfig {
            timeout_ms,
            ..CanaryConfig::default()
        },
    )?;

    if as_json {
        println!("{}", outcome.to_json());
    } else {
        println!(
            "canary {}: slot={} status={} blocks_delta={} fault_delta={} non_finite_delta={} rate={} ch={} elapsed={}ms",
            if outcome.passed { "PASS" } else { "FAIL" },
            outcome.slot_reported,
            outcome.status_reported,
            outcome.blocks_delta,
            outcome.fault_count_delta,
            outcome.non_finite_delta,
            outcome.sample_rate,
            outcome.channels,
            outcome.elapsed_ms
        );
        println!("  reason: {}", outcome.reason);
    }

    if outcome.passed {
        Ok(())
    } else {
        Err(outcome.reason)
    }
}

fn cmd_uninstall() -> Result<(), String> {
    #[cfg(windows)]
    {
        let journal_path = default_journal_path();
        let Some(journal) = RollbackJournal::load(&journal_path)
            .map_err(|e| format!("failed to load journal: {e}"))?
        else {
            println!("nothing to uninstall (journal not present)");
            return Ok(());
        };
        // Remove scheduled repair/reconcile tasks BEFORE uninstalling so a
        // logon/periodic trigger cannot race uninstall and re-add CLSIDs.
        let task_result = remove_scheduled_tasks();
        let mut store = open_live_store();
        let report = uninstall_all_from_journal(&mut store, &journal)?;
        if let Err(err) = std::fs::remove_file(&journal_path) {
            if err.kind() != std::io::ErrorKind::NotFound {
                return Err(format!(
                    "failed to remove rollback journal '{}': {err}",
                    journal_path.display()
                ));
            }
        }
        println!(
            "uninstalled: endpoints={}, clsids_removed={}, com_keys_cleaned={}, raw_restored={}",
            report.endpoints_processed,
            report.clsids_removed,
            report.com_keys_cleaned,
            report.raw_restored
        );
        if !report.preserved_third_party.is_empty() {
            println!(
                "preserved third-party CLSIDs: {}",
                report.preserved_third_party.join(", ")
            );
        }
        for note in report.notes {
            println!("  note: {note}");
        }
        if let Err(err) = task_result {
            eprintln!("  note: scheduled task cleanup failed: {err}");
            return Err(err);
        }
        Ok(())
    }
    #[cfg(not(windows))]
    {
        open_live_store()
    }
}

fn cmd_repair() -> Result<(), String> {
    #[cfg(windows)]
    {
        let journal_path = default_journal_path();
        let Some(mut journal) = RollbackJournal::load(&journal_path)
            .map_err(|e| format!("failed to load journal: {e}"))?
        else {
            println!("no rollback journal found; nothing to repair");
            return Ok(());
        };
        let mut store = open_live_store();
        let report = repair_from_journal(&mut store, &mut journal, &journal_path)?;
        println!(
            "repair complete: checked={}, repaired={}, raw_re_disabled={}",
            report.endpoints_checked, report.endpoints_repaired, report.raw_re_disabled
        );
        for note in report.notes {
            println!("  note: {note}");
        }
        Ok(())
    }
    #[cfg(not(windows))]
    {
        open_live_store()
    }
}

fn cmd_reconcile(args: &[String]) -> Result<(), String> {
    let mut endpoint_id: Option<String> = None;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--endpoint" => {
                endpoint_id = Some(normalize_guid(require_arg_value(
                    args,
                    &mut i,
                    "--endpoint",
                )?)?);
            }
            other => return Err(format!("unknown flag '{other}' for reconcile")),
        }
        i += 1;
    }

    #[cfg(windows)]
    {
        let journal_path = default_journal_path();
        let Some(mut journal) = RollbackJournal::load(&journal_path)
            .map_err(|e| format!("failed to load journal: {e}"))?
        else {
            println!("no rollback journal found; nothing to reconcile");
            return Ok(());
        };
        let mut store = open_live_store();
        if let Some(ep) = endpoint_id {
            let report = reconcile_endpoint(&mut store, &mut journal, &journal_path, &ep)?;
            println!(
                "reconcile complete for {ep}: checked={}, actions={}",
                report.endpoints_checked,
                report.actions_taken.len()
            );
            for action in report.actions_taken {
                println!("  action: {action}");
            }
            for note in report.notes {
                println!("  note: {note}");
            }
        } else {
            let report = repair_from_journal(&mut store, &mut journal, &journal_path)?;
            println!(
                "reconcile complete: checked={}, repaired={}, raw_re_disabled={}",
                report.endpoints_checked, report.endpoints_repaired, report.raw_re_disabled
            );
            for note in report.notes {
                println!("  note: {note}");
            }
        }
        Ok(())
    }
    #[cfg(not(windows))]
    {
        let _ = endpoint_id;
        open_live_store()
    }
}

fn cmd_raw_bypass(args: &[String]) -> Result<(), String> {
    let mut endpoint_id: Option<String> = None;
    let mut target_enabled: Option<bool> = None;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--endpoint" => {
                endpoint_id = Some(normalize_guid(require_arg_value(
                    args,
                    &mut i,
                    "--endpoint",
                )?)?);
            }
            "--enable" => target_enabled = Some(true),
            "--disable" => target_enabled = Some(false),
            other => return Err(format!("unknown flag '{other}' for raw-bypass")),
        }
        i += 1;
    }
    let endpoint_id =
        endpoint_id.ok_or_else(|| "raw-bypass requires --endpoint <id>".to_string())?;
    let enabled =
        target_enabled.ok_or_else(|| "raw-bypass requires --enable or --disable".to_string())?;

    #[cfg(windows)]
    {
        let journal_path = default_journal_path();
        let mut journal = RollbackJournal::load(&journal_path)
            .map_err(|e| format!("failed to load journal: {e}"))?
            .unwrap_or_default();
        let mut store = open_live_store();
        set_endpoint_raw_bypass(
            &mut store,
            &mut journal,
            &journal_path,
            &endpoint_id,
            enabled,
        )?;
        println!(
            "RawProcessingSupported set to {} on {}",
            if enabled { "enabled" } else { "disabled" },
            endpoint_id
        );
        Ok(())
    }
    #[cfg(not(windows))]
    {
        let _ = (endpoint_id, enabled);
        open_live_store()
    }
}

fn cmd_tasks(args: &[String]) -> Result<(), String> {
    let mut install = false;
    let mut remove = false;
    let mut exe_path: Option<PathBuf> = None;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--install" => install = true,
            "--remove" => remove = true,
            "--exe" => exe_path = Some(PathBuf::from(require_arg_value(args, &mut i, "--exe")?)),
            other => return Err(format!("unknown flag '{other}' for tasks")),
        }
        i += 1;
    }
    match (install, remove) {
        (true, false) => {
            let exe = exe_path.unwrap_or_else(|| {
                canonical_program_files_apo_dir().join("audioforge-apo-ctl.exe")
            });
            install_scheduled_tasks(&exe)?;
            println!("installed scheduled tasks: {TASK_REPAIR_NAME}, {TASK_RECONCILE_NAME}");
            Ok(())
        }
        (false, true) => {
            remove_scheduled_tasks()?;
            println!("removed scheduled tasks: {TASK_REPAIR_NAME}, {TASK_RECONCILE_NAME}");
            Ok(())
        }
        _ => Err("tasks requires exactly one of --install or --remove".to_string()),
    }
}

fn cmd_watch_raw(args: &[String]) -> Result<(), String> {
    let mut endpoint_id: Option<String> = None;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--endpoint" => {
                endpoint_id = Some(normalize_guid(require_arg_value(
                    args,
                    &mut i,
                    "--endpoint",
                )?)?);
            }
            other => return Err(format!("unknown flag '{other}' for watch-raw")),
        }
        i += 1;
    }
    let endpoint_id =
        endpoint_id.ok_or_else(|| "watch-raw requires --endpoint <id>".to_string())?;
    WATCH_STOP.store(false, Ordering::Release);
    #[cfg(windows)]
    install_ctrl_c_handler();

    watch_capture_properties_for_raw_reset(&endpoint_id, &WATCH_STOP, || {
        eprintln!("RAW processing reset detected on {endpoint_id}; triggering repair");
        if let Err(err) = cmd_repair() {
            eprintln!("repair failed after RAW reset: {err}");
        }
    })
    .map_err(|e| format!("watch-raw failed: {e}"))
}

fn run(args: &[String]) -> Result<(), String> {
    let Some(cmd) = args.first() else {
        print_usage();
        return Err("missing subcommand".to_string());
    };
    let rest = &args[1..];
    match cmd.as_str() {
        "--help" | "-h" | "help" => {
            print_usage();
            Ok(())
        }
        "--smoke-test" => cmd_status(&["--dry-run".to_string()]),
        "status" => cmd_status(rest),
        "install" => cmd_install(rest),
        "canary" => cmd_canary(rest),
        "uninstall" => {
            if !rest.is_empty() {
                return Err("uninstall does not accept extra arguments".to_string());
            }
            cmd_uninstall()
        }
        "repair" => {
            if !rest.is_empty() {
                return Err("repair does not accept extra arguments".to_string());
            }
            cmd_repair()
        }
        "reconcile" => cmd_reconcile(rest),
        "raw-bypass" => cmd_raw_bypass(rest),
        "tasks" => cmd_tasks(rest),
        "watch-raw" => cmd_watch_raw(rest),
        other => {
            print_usage();
            Err(format!("unknown subcommand '{other}'"))
        }
    }
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match run(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(msg) => {
            eprintln!("error: {msg}");
            ExitCode::FAILURE
        }
    }
}
