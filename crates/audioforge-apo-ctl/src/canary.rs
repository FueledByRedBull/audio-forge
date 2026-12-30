//! Automated post-install APO canary probe and auto-fallback/rollback orchestrator.
//!
//! Opens a brief silent WASAPI shared capture stream on the target endpoint while
//! watching `%ProgramData%\AudioForge\state.bin` telemetry. If the APO does not
//! come alive, produces zero processed blocks, faults, or emits non-finite
//! samples, the orchestrator cleanly rolls back the failed slot via the
//! write-ahead rollback journal before trying the next candidate slot.

use std::fs;
use std::path::{Path, PathBuf};

use audioforge_apo_ipc::{
    is_apo_alive, ApoTelemetry, APO_HEARTBEAT_TIMEOUT_MS, APO_STATUS_ACTIVE, APO_STATUS_BYPASS,
    APO_STATUS_FAULT_PASSTHROUGH,
};

use crate::clsid::{normalize_guid, ApoSlot};
use crate::journal::{EndpointRecord, RollbackJournal};
use crate::registry::{
    install_endpoint_apo, uninstall_all_from_journal, InstallOptions, RegistryStore, SlotRequest,
};

/// Default post-install canary probe timeout in milliseconds.
pub const DEFAULT_CANARY_TIMEOUT_MS: u64 = 2_500;
/// Default telemetry polling interval in milliseconds.
pub const DEFAULT_CANARY_POLL_INTERVAL_MS: u64 = 50;
/// Default minimum processed block delta required to prove the APO is running.
pub const DEFAULT_CANARY_MIN_BLOCKS: u64 = 3;

/// Configuration controlling a single post-install APO canary probe.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CanaryConfig {
    pub timeout_ms: u64,
    pub poll_interval_ms: u64,
    pub min_blocks: u64,
}

impl Default for CanaryConfig {
    fn default() -> Self {
        Self {
            timeout_ms: DEFAULT_CANARY_TIMEOUT_MS,
            poll_interval_ms: DEFAULT_CANARY_POLL_INTERVAL_MS,
            min_blocks: DEFAULT_CANARY_MIN_BLOCKS,
        }
    }
}

/// Structured result of probing one endpoint's APO health.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CanaryOutcome {
    pub passed: bool,
    pub slot_reported: u32,
    pub status_reported: u32,
    pub blocks_delta: u64,
    pub fault_count_delta: u64,
    pub non_finite_delta: u64,
    pub sample_rate: u32,
    pub channels: u32,
    pub elapsed_ms: u64,
    pub reason: String,
}

impl CanaryOutcome {
    /// Serialize this outcome as deterministic JSON.
    pub fn to_json(&self) -> String {
        let mut out = String::with_capacity(256);
        out.push_str("{\n");
        out.push_str(&format!("  \"passed\": {},\n", self.passed));
        out.push_str(&format!("  \"slot_reported\": {},\n", self.slot_reported));
        out.push_str(&format!(
            "  \"status_reported\": {},\n",
            self.status_reported
        ));
        out.push_str(&format!("  \"blocks_delta\": {},\n", self.blocks_delta));
        out.push_str(&format!(
            "  \"fault_count_delta\": {},\n",
            self.fault_count_delta
        ));
        out.push_str(&format!(
            "  \"non_finite_delta\": {},\n",
            self.non_finite_delta
        ));
        out.push_str(&format!("  \"sample_rate\": {},\n", self.sample_rate));
        out.push_str(&format!("  \"channels\": {},\n", self.channels));
        out.push_str(&format!("  \"elapsed_ms\": {},\n", self.elapsed_ms));
        out.push_str("  \"reason\": ");
        crate::journal::write_json_string(&mut out, &self.reason);
        out.push_str("\n}");
        out
    }
}

/// Record of a single slot attempt performed by [`install_with_canary_fallback`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CanaryAttempt {
    pub slot: ApoSlot,
    pub install_clsid: Option<String>,
    pub outcome: Option<CanaryOutcome>,
    pub error: Option<String>,
}

/// Overall result of [`install_with_canary_fallback`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InstallCanaryResult {
    pub installed_slot: Option<ApoSlot>,
    pub rolled_back: bool,
    pub attempts: Vec<CanaryAttempt>,
    pub outcome: Option<CanaryOutcome>,
    pub summary: String,
}

/// Endpoint telemetry/audio probe abstraction for deterministic testing.
pub trait CanaryProbe {
    fn probe_endpoint(
        &self,
        endpoint_id: &str,
        config: &CanaryConfig,
    ) -> Result<CanaryOutcome, String>;
}

/// Audio service restart hook invoked between slot install and canary probe.
pub trait ServiceRestarter {
    fn restart_audio_service(&self) -> Result<(), String>;
}

/// No-op service restarter for mock/unit tests.
#[derive(Debug, Default, Clone, Copy)]
pub struct NoopServiceRestarter;

impl ServiceRestarter for NoopServiceRestarter {
    fn restart_audio_service(&self) -> Result<(), String> {
        Ok(())
    }
}

/// Evaluate telemetry progress between `baseline` and `current` against canary criteria.
pub fn evaluate_canary_delta(
    baseline: &ApoTelemetry,
    current: &ApoTelemetry,
    now_tick_ms: u64,
    current_boot_hash: u64,
    elapsed_ms: u64,
    config: &CanaryConfig,
) -> CanaryOutcome {
    let blocks_delta = current
        .processed_blocks
        .saturating_sub(baseline.processed_blocks);
    let fault_count_delta = current.fault_count.saturating_sub(baseline.fault_count);
    let non_finite_delta = current
        .non_finite_count
        .saturating_sub(baseline.non_finite_count);

    let (passed, reason) = if fault_count_delta > 0 {
        (
            false,
            format!("APO fault_count increased by {fault_count_delta}"),
        )
    } else if non_finite_delta > 0 {
        (
            false,
            format!("APO non_finite_count increased by {non_finite_delta}"),
        )
    } else if current.apo_status == APO_STATUS_FAULT_PASSTHROUGH {
        (false, "APO entered fault passthrough status".to_string())
    } else if !is_apo_alive(
        current,
        now_tick_ms,
        current_boot_hash,
        APO_HEARTBEAT_TIMEOUT_MS,
    ) {
        (
            false,
            "APO heartbeat is missing, stale, or from a prior boot".to_string(),
        )
    } else if current.apo_status != APO_STATUS_ACTIVE && current.apo_status != APO_STATUS_BYPASS {
        (
            false,
            format!(
                "APO status is {} (expected active = {APO_STATUS_ACTIVE} or bypass = {APO_STATUS_BYPASS})",
                current.apo_status
            ),
        )
    } else if blocks_delta < config.min_blocks {
        (
            false,
            format!(
                "APO processed {blocks_delta} blocks (need at least {})",
                config.min_blocks
            ),
        )
    } else {
        (
            true,
            format!(
                "canary passed: {blocks_delta} blocks at {} Hz ({} ch)",
                current.sample_rate, current.channels
            ),
        )
    };

    CanaryOutcome {
        passed,
        slot_reported: current.active_slot,
        status_reported: current.apo_status,
        blocks_delta,
        fault_count_delta,
        non_finite_delta,
        sample_rate: current.sample_rate,
        channels: current.channels,
        elapsed_ms,
        reason,
    }
}

/// Build the ordered list of APO slots to probe during install verification.
///
/// - `SlotRequest::Auto` with `want_aec == true`: `[Mfx, Efx, Sfx]`
/// - `SlotRequest::Auto` with `want_aec == false`: `[Efx, Mfx, Sfx]`
/// - `SlotRequest::Explicit(slot)`: tries `slot` first, then falls back through the remaining slots.
pub fn candidate_slot_order(slot_request: SlotRequest, want_aec: bool) -> Vec<ApoSlot> {
    let fallback_order = if want_aec {
        [ApoSlot::Mfx, ApoSlot::Efx, ApoSlot::Sfx]
    } else {
        [ApoSlot::Efx, ApoSlot::Mfx, ApoSlot::Sfx]
    };
    match slot_request {
        SlotRequest::Auto => fallback_order.to_vec(),
        SlotRequest::Explicit(first) => {
            let mut order = Vec::with_capacity(3);
            order.push(first);
            for slot in fallback_order {
                if slot != first {
                    order.push(slot);
                }
            }
            order
        }
    }
}

fn rollback_attempt(
    store: &mut dyn RegistryStore,
    base_journal: &RollbackJournal,
    attempt_journal: &RollbackJournal,
    journal_path: &Path,
    endpoint_id: &str,
) -> Result<(), String> {
    let has_other_endpoints = base_journal
        .endpoints
        .iter()
        .any(|ep| !ep.endpoint_id.eq_ignore_ascii_case(endpoint_id));

    let rollback_journal = if has_other_endpoints {
        // Keep previously installed endpoints and shared COM keys untouched.
        let new_clsids: Vec<String> = attempt_journal
            .installed_clsids
            .iter()
            .filter(|clsid| {
                !base_journal
                    .installed_clsids
                    .iter()
                    .any(|existing| existing.eq_ignore_ascii_case(clsid))
            })
            .cloned()
            .collect();
        let target_endpoints: Vec<EndpointRecord> = attempt_journal
            .endpoints
            .iter()
            .filter(|ep| ep.endpoint_id.eq_ignore_ascii_case(endpoint_id))
            .cloned()
            .collect();
        RollbackJournal {
            schema_version: attempt_journal.schema_version,
            installed_clsids: new_clsids,
            endpoints: target_endpoints,
            entries: attempt_journal.entries.clone(),
        }
    } else {
        attempt_journal.clone()
    };

    uninstall_all_from_journal(store, &rollback_journal)?;

    if base_journal.endpoints.is_empty() && base_journal.installed_clsids.is_empty() {
        if journal_path.exists() {
            fs::remove_file(journal_path).map_err(|e| {
                format!(
                    "failed to remove rolled-back journal '{}': {e}",
                    journal_path.display()
                )
            })?;
        }
    } else {
        base_journal.save_atomic(journal_path).map_err(|e| {
            format!(
                "failed to restore journal '{}': {e}",
                journal_path.display()
            )
        })?;
    }
    Ok(())
}

fn merge_winning_journal(
    base_journal: &RollbackJournal,
    attempt_journal: &RollbackJournal,
    endpoint_id: &str,
) -> RollbackJournal {
    let mut merged = base_journal.clone();
    for clsid in &attempt_journal.installed_clsids {
        merged.add_installed_clsid(clsid);
    }
    for ep in &attempt_journal.endpoints {
        if ep.endpoint_id.eq_ignore_ascii_case(endpoint_id) {
            merged.upsert_endpoint(ep.clone());
        }
    }
    for entry in &attempt_journal.entries {
        merged.record_prior_once(&entry.key_path, &entry.value_name, entry.prior.clone());
    }
    merged
}

/// Parameters for [`install_with_canary_fallback`].
#[derive(Debug, Clone)]
pub struct CanaryInstallOptions {
    pub endpoint_id: String,
    pub slot_request: SlotRequest,
    pub want_aec: bool,
    pub disable_raw: bool,
    pub dll_path: Option<PathBuf>,
    pub register_com: bool,
    pub canary_config: CanaryConfig,
}

/// Transactionally install AudioForge onto an endpoint, restart `Audiosrv`, and
/// verify live DSP processing via `probe`. Automatically rolls back any failed
/// slot and tries the next candidate; if every slot fails, leaves the registry
/// cleanly restored to its pre-install state.
pub fn install_with_canary_fallback(
    store: &mut dyn RegistryStore,
    journal: &mut RollbackJournal,
    journal_path: &Path,
    options: &CanaryInstallOptions,
    probe: &dyn CanaryProbe,
    restarter: &dyn ServiceRestarter,
) -> Result<InstallCanaryResult, String> {
    let endpoint_id = normalize_guid(&options.endpoint_id)?;
    let base_journal = journal.clone();
    let slots = candidate_slot_order(options.slot_request, options.want_aec);
    let mut attempts = Vec::with_capacity(slots.len());
    let mut any_rolled_back = false;

    for slot in slots {
        // Clone base_journal so the write-ahead save inside install_endpoint_apo
        // never drops previously installed endpoint rollback entries on a crash.
        let mut attempt_journal = base_journal.clone();
        let install_opts = InstallOptions {
            endpoint_id: endpoint_id.clone(),
            slot_request: SlotRequest::Explicit(slot),
            want_aec: options.want_aec,
            disable_raw: options.disable_raw,
            dll_path: options.dll_path.clone(),
            register_com: options.register_com,
        };

        let install_outcome =
            match install_endpoint_apo(store, &mut attempt_journal, journal_path, &install_opts) {
                Ok(outcome) => outcome,
                Err(err) => {
                    let error_msg = if attempt_journal != base_journal {
                        match rollback_attempt(
                            store,
                            &base_journal,
                            &attempt_journal,
                            journal_path,
                            &endpoint_id,
                        ) {
                            Ok(()) => {
                                any_rolled_back = true;
                                format!("install failed (rolled back partial writes): {err}")
                            }
                            Err(rb_err) => {
                                format!("install failed: {err}; rollback also failed: {rb_err}")
                            }
                        }
                    } else {
                        format!("install failed: {err}")
                    };
                    attempts.push(CanaryAttempt {
                        slot,
                        install_clsid: None,
                        outcome: None,
                        error: Some(error_msg),
                    });
                    continue;
                }
            };

        if let Err(err) = restarter.restart_audio_service() {
            rollback_attempt(
                store,
                &base_journal,
                &attempt_journal,
                journal_path,
                &endpoint_id,
            )?;
            any_rolled_back = true;
            attempts.push(CanaryAttempt {
                slot,
                install_clsid: Some(install_outcome.clsid),
                outcome: None,
                error: Some(format!("audio service restart failed: {err}")),
            });
            continue;
        }

        match probe.probe_endpoint(&endpoint_id, &options.canary_config) {
            Ok(outcome) if outcome.passed => {
                let merged = merge_winning_journal(&base_journal, &attempt_journal, &endpoint_id);
                merged.save_atomic(journal_path).map_err(|e| {
                    format!(
                        "failed to persist winning journal '{}': {e}",
                        journal_path.display()
                    )
                })?;
                *journal = merged;

                let summary = format!(
                    "installed {} on {} (slot={}) and passed canary ({})",
                    install_outcome.clsid, endpoint_id, slot, outcome.reason
                );
                attempts.push(CanaryAttempt {
                    slot,
                    install_clsid: Some(install_outcome.clsid),
                    outcome: Some(outcome.clone()),
                    error: None,
                });
                return Ok(InstallCanaryResult {
                    installed_slot: Some(slot),
                    rolled_back: false,
                    attempts,
                    outcome: Some(outcome),
                    summary,
                });
            }
            Ok(outcome) => {
                rollback_attempt(
                    store,
                    &base_journal,
                    &attempt_journal,
                    journal_path,
                    &endpoint_id,
                )?;
                any_rolled_back = true;
                let err_reason = outcome.reason.clone();
                attempts.push(CanaryAttempt {
                    slot,
                    install_clsid: Some(install_outcome.clsid),
                    outcome: Some(outcome),
                    error: Some(err_reason),
                });
            }
            Err(err) => {
                rollback_attempt(
                    store,
                    &base_journal,
                    &attempt_journal,
                    journal_path,
                    &endpoint_id,
                )?;
                any_rolled_back = true;
                attempts.push(CanaryAttempt {
                    slot,
                    install_clsid: Some(install_outcome.clsid),
                    outcome: None,
                    error: Some(format!("canary probe error: {err}")),
                });
            }
        }
    }

    *journal = base_journal;
    let final_restart_note = if any_rolled_back {
        match restarter.restart_audio_service() {
            Ok(()) => String::new(),
            Err(err) => format!("; final Audiosrv restart failed: {err}"),
        }
    } else {
        String::new()
    };
    let details = attempts
        .iter()
        .map(|attempt| {
            let reason = attempt
                .error
                .as_deref()
                .or_else(|| attempt.outcome.as_ref().map(|o| o.reason.as_str()))
                .unwrap_or("unknown failure");
            format!("{} ({reason})", attempt.slot)
        })
        .collect::<Vec<_>>()
        .join("; ");
    let summary = format!(
        "all APO candidate slots failed canary on {endpoint_id}; rolled back to original state: {details}{final_restart_note}"
    );

    Ok(InstallCanaryResult {
        installed_slot: None,
        rolled_back: true,
        attempts,
        outcome: None,
        summary,
    })
}

/// Real Windows WASAPI + `state.bin` canary probe.
#[derive(Debug, Clone)]
pub struct Win32CanaryProbe {
    state_path: PathBuf,
}

impl Win32CanaryProbe {
    /// Create a probe reading `state_path` (or the default `%ProgramData%\AudioForge\state.bin`).
    pub fn new(state_path: Option<PathBuf>) -> Self {
        Self {
            state_path: state_path.unwrap_or_else(audioforge_apo_ipc::default_state_path),
        }
    }

    /// Return the backing shared-memory state path.
    pub fn state_path(&self) -> &Path {
        &self.state_path
    }
}

impl Default for Win32CanaryProbe {
    fn default() -> Self {
        Self::new(None)
    }
}

/// Real Windows `Audiosrv` service restarter via `advapi32.dll` SCM APIs.
#[derive(Debug, Default, Clone, Copy)]
pub struct Win32AudioServiceRestarter;

#[cfg(windows)]
mod win32_impl {
    use super::*;
    use audioforge_apo_ipc::{current_boot_id_hash, current_tick_ms, MappedApoState};
    use core::ffi::c_void;
    use core::mem::size_of;
    use core::ptr::{null, null_mut};
    use std::ffi::OsStr;
    use std::io;
    use std::os::windows::ffi::OsStrExt;
    use std::thread;
    use std::time::{Duration, Instant};

    type Hresult = i32;
    type Bool = i32;
    type ScHandle = *mut c_void;

    #[repr(C)]
    #[derive(Clone, Copy, PartialEq, Eq)]
    struct Guid(u32, u16, u16, [u8; 8]);

    #[repr(C, packed)]
    #[derive(Clone, Copy)]
    struct WaveFormatEx {
        w_format_tag: u16,
        n_channels: u16,
        n_samples_per_sec: u32,
        n_avg_bytes_per_sec: u32,
        n_block_align: u16,
        w_bits_per_sample: u16,
        cb_size: u16,
    }

    #[repr(C, packed)]
    #[derive(Clone, Copy)]
    struct WaveFormatExtensible {
        format: WaveFormatEx,
        w_valid_bits_per_sample: u16,
        dw_channel_mask: u32,
        sub_format: Guid,
    }

    /// 7-field Win32 `SERVICE_STATUS` layout passed to `ControlService`.
    #[repr(C)]
    struct ServiceStatus {
        dw_service_type: u32,
        dw_current_state: u32,
        dw_controls_accepted: u32,
        dw_win32_exit_code: u32,
        dw_service_specific_exit_code: u32,
        dw_check_point: u32,
        dw_wait_hint: u32,
    }

    /// 9-field Win32 `SERVICE_STATUS_PROCESS` layout passed to `QueryServiceStatusEx`.
    #[repr(C)]
    struct ServiceStatusProcess {
        dw_service_type: u32,
        dw_current_state: u32,
        dw_controls_accepted: u32,
        dw_win32_exit_code: u32,
        dw_service_specific_exit_code: u32,
        dw_check_point: u32,
        dw_wait_hint: u32,
        dw_process_id: u32,
        dw_service_flags: u32,
    }

    const _: () = assert!(size_of::<ServiceStatus>() == 28);
    const _: () = assert!(size_of::<ServiceStatusProcess>() == 36);

    const COINIT_MULTITHREADED: u32 = 0;
    const RPC_E_CHANGED_MODE: Hresult = 0x8001_0106_u32 as Hresult;
    const CLSCTX_ALL: u32 = 23;
    const AUDCLNT_SHAREMODE_SHARED: i32 = 0;
    const AUDCLNT_BUFFERFLAGS_SILENT: u32 = 0x2;
    const WAVE_FORMAT_IEEE_FLOAT: u16 = 3;
    const WAVE_FORMAT_EXTENSIBLE: u16 = 0xFFFE;
    const HNS_PER_MS: i64 = 10_000;

    // mmdeviceapi.h
    const CLSID_MM_DEVICE_ENUMERATOR: Guid = Guid(
        0xBCDE_0395,
        0xE52F,
        0x467C,
        [0x8E, 0x3D, 0xC4, 0x57, 0x92, 0x91, 0x69, 0x2E],
    );
    const IID_IMM_DEVICE_ENUMERATOR: Guid = Guid(
        0xA956_64D2,
        0x9614,
        0x4F35,
        [0xA7, 0x46, 0xDE, 0x8D, 0xB6, 0x36, 0x17, 0xE6],
    );
    // audioclient.h
    const IID_IAUDIO_CLIENT: Guid = Guid(
        0x1CB9_AD4C,
        0xDBFA,
        0x4C32,
        [0xB1, 0x78, 0xC2, 0xF5, 0x68, 0xA7, 0x03, 0xB2],
    );
    const IID_IAUDIO_CAPTURE_CLIENT: Guid = Guid(
        0xC8AD_BD64,
        0xE71E,
        0x48A0,
        [0xA4, 0xDE, 0x18, 0x5C, 0x39, 0x5C, 0xD3, 0x17],
    );
    // ksmedia.h
    const KSDATAFORMAT_SUBTYPE_IEEE_FLOAT: Guid = Guid(
        0x0000_0003,
        0x0000,
        0x0010,
        [0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71],
    );

    // winsvc.h
    const SC_MANAGER_CONNECT: u32 = 0x0001;
    const SERVICE_QUERY_STATUS: u32 = 0x0004;
    const SERVICE_START: u32 = 0x0010;
    const SERVICE_STOP: u32 = 0x0020;
    const SERVICE_CONTROL_STOP: u32 = 0x0000_0001;
    const SERVICE_STOPPED: u32 = 0x0000_0001;
    const SERVICE_RUNNING: u32 = 0x0000_0004;
    const SC_STATUS_PROCESS_INFO: i32 = 0;
    const ERROR_SERVICE_NOT_ACTIVE: i32 = 1062;
    const ERROR_SERVICE_ALREADY_RUNNING: i32 = 1056;
    const ERROR_DEPENDENT_SERVICES_RUNNING: i32 = 1051;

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

    #[link(name = "advapi32")]
    unsafe extern "system" {
        fn OpenSCManagerW(
            lp_machine_name: *const u16,
            lp_database_name: *const u16,
            dw_desired_access: u32,
        ) -> ScHandle;
        fn OpenServiceW(
            h_sc_manager: ScHandle,
            lp_service_name: *const u16,
            dw_desired_access: u32,
        ) -> ScHandle;
        fn ControlService(
            h_service: ScHandle,
            dw_control: u32,
            lp_service_status: *mut ServiceStatus,
        ) -> Bool;
        fn StartServiceW(
            h_service: ScHandle,
            dw_num_service_args: u32,
            lp_service_arg_vectors: *const *const u16,
        ) -> Bool;
        fn QueryServiceStatusEx(
            h_service: ScHandle,
            info_level: i32,
            lp_buffer: *mut u8,
            cb_buf_size: u32,
            pcb_bytes_needed: *mut u32,
        ) -> Bool;
        fn CloseServiceHandle(h_sc_object: ScHandle) -> Bool;
    }

    #[repr(C)]
    struct IUnknownVtbl {
        _query_interface:
            unsafe extern "system" fn(*mut c_void, *const Guid, *mut *mut c_void) -> Hresult,
        _add_ref: unsafe extern "system" fn(*mut c_void) -> u32,
        release: unsafe extern "system" fn(*mut c_void) -> u32,
    }

    // mmdeviceapi.h IMMDeviceEnumeratorVtbl (slots 0..=7)
    #[repr(C)]
    struct IMMDeviceEnumeratorVtbl {
        base: IUnknownVtbl,
        _enum_audio_endpoints: *const c_void,
        _get_default_audio_endpoint: *const c_void,
        get_device: unsafe extern "system" fn(*mut c_void, *const u16, *mut *mut c_void) -> Hresult,
        _register_endpoint_notification_callback: *const c_void,
        _unregister_endpoint_notification_callback: *const c_void,
    }

    // mmdeviceapi.h IMMDeviceVtbl (slot 3 = Activate)
    #[repr(C)]
    struct IMMDeviceVtbl {
        base: IUnknownVtbl,
        activate: unsafe extern "system" fn(
            *mut c_void,
            *const Guid,
            u32,
            *mut c_void,
            *mut *mut c_void,
        ) -> Hresult,
    }

    // audioclient.h IAudioClientVtbl (slots 0..=14)
    #[repr(C)]
    struct IAudioClientVtbl {
        base: IUnknownVtbl,
        initialize: unsafe extern "system" fn(
            *mut c_void,
            i32,
            u32,
            i64,
            i64,
            *const WaveFormatEx,
            *const Guid,
        ) -> Hresult,
        _get_buffer_size: *const c_void,
        _get_stream_latency: *const c_void,
        _get_current_padding: *const c_void,
        _is_format_supported: *const c_void,
        get_mix_format: unsafe extern "system" fn(*mut c_void, *mut *mut WaveFormatEx) -> Hresult,
        _get_device_period: *const c_void,
        start: unsafe extern "system" fn(*mut c_void) -> Hresult,
        stop: unsafe extern "system" fn(*mut c_void) -> Hresult,
        _reset: *const c_void,
        _set_event_handle: *const c_void,
        get_service:
            unsafe extern "system" fn(*mut c_void, *const Guid, *mut *mut c_void) -> Hresult,
    }

    // audioclient.h IAudioCaptureClientVtbl (slots 0..=5)
    #[repr(C)]
    struct IAudioCaptureClientVtbl {
        base: IUnknownVtbl,
        get_buffer: unsafe extern "system" fn(
            *mut c_void,
            *mut *mut u8,
            *mut u32,
            *mut u32,
            *mut u64,
            *mut u64,
        ) -> Hresult,
        release_buffer: unsafe extern "system" fn(*mut c_void, u32) -> Hresult,
        get_next_packet_size: unsafe extern "system" fn(*mut c_void, *mut u32) -> Hresult,
    }

    struct ComGuard {
        should_uninit: bool,
    }

    impl ComGuard {
        fn enter() -> Result<Self, String> {
            // SAFETY: Initializes COM on the current thread; pairs with CoUninitialize on drop.
            // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
            let hr = unsafe { CoInitializeEx(null(), COINIT_MULTITHREADED) };
            if hr == RPC_E_CHANGED_MODE {
                Ok(Self {
                    should_uninit: false,
                })
            } else if hr < 0 {
                Err(format!("CoInitializeEx failed: 0x{:08X}", hr as u32))
            } else {
                Ok(Self {
                    should_uninit: true,
                })
            }
        }
    }

    impl Drop for ComGuard {
        fn drop(&mut self) {
            if self.should_uninit {
                // SAFETY: Matches a successful CoInitializeEx call on this thread.
                // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
                unsafe { CoUninitialize() };
            }
        }
    }

    struct ComPtr(*mut c_void);

    impl ComPtr {
        fn vtbl<T>(&self) -> &T {
            // SAFETY: `self.0` is a live COM interface pointer whose first field is its vtable pointer.
            // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
            unsafe { &*(*(self.0 as *const *const T)) }
        }
    }

    impl Drop for ComPtr {
        fn drop(&mut self) {
            if !self.0.is_null() {
                let vtbl = self.vtbl::<IUnknownVtbl>();
                // SAFETY: Releases owned COM interface reference exactly once.
                // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
                unsafe { (vtbl.release)(self.0) };
            }
        }
    }

    struct OwnedCoTaskMem(*mut WaveFormatEx);

    impl Drop for OwnedCoTaskMem {
        fn drop(&mut self) {
            if !self.0.is_null() {
                // SAFETY: Buffer allocated by COM `IAudioClient::GetMixFormat`.
                // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
                unsafe { CoTaskMemFree(self.0.cast()) };
            }
        }
    }

    struct StartedAudioClient<'a> {
        client: &'a ComPtr,
        started: bool,
    }

    impl Drop for StartedAudioClient<'_> {
        fn drop(&mut self) {
            if self.started {
                let vtbl = self.client.vtbl::<IAudioClientVtbl>();
                // SAFETY: Stops an active IAudioClient stream before releasing it.
                // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
                unsafe { (vtbl.stop)(self.client.0) };
                self.started = false;
            }
        }
    }

    struct OwnedScHandle(ScHandle);

    impl Drop for OwnedScHandle {
        fn drop(&mut self) {
            if !self.0.is_null() {
                // SAFETY: Closes owned SCM or service handle obtained from advapi32.
                // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
                unsafe { CloseServiceHandle(self.0) };
            }
        }
    }

    fn to_wide(value: &str) -> Result<Vec<u16>, String> {
        if value.contains('\0') {
            return Err("string contains interior NUL".to_string());
        }
        Ok(OsStr::new(value)
            .encode_wide()
            .chain(core::iter::once(0))
            .collect())
    }

    fn format_is_f32(mix_format: *const WaveFormatEx) -> (bool, u16) {
        // SAFETY: `mix_format` is a valid pointer returned by `IAudioClient::GetMixFormat`.
        // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
        let fmt = unsafe { core::ptr::read_unaligned(mix_format) };
        let channels = fmt.n_channels;
        if fmt.w_format_tag == WAVE_FORMAT_IEEE_FLOAT && fmt.w_bits_per_sample == 32 {
            return (true, channels);
        }
        if fmt.w_format_tag == WAVE_FORMAT_EXTENSIBLE
            && fmt.cb_size >= 22
            && fmt.w_bits_per_sample == 32
        {
            // SAFETY: `cb_size >= 22` guarantees a full `WAVEFORMATEXTENSIBLE` allocation.
            // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
            let ext =
                unsafe { core::ptr::read_unaligned(mix_format.cast::<WaveFormatExtensible>()) };
            let sub = ext.sub_format;
            if sub == KSDATAFORMAT_SUBTYPE_IEEE_FLOAT {
                return (true, channels);
            }
        }
        (false, channels)
    }

    fn drain_capture_packets(capture: &ComPtr, is_f32: bool, channels: u16) -> Result<u64, String> {
        let cap_vtbl = capture.vtbl::<IAudioCaptureClientVtbl>();
        let mut non_finite_samples = 0_u64;
        for _ in 0..64 {
            let mut packet_frames = 0_u32;
            // SAFETY: Valid `IAudioCaptureClient` pointer and output stack variable.
            // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
            let hr = unsafe { (cap_vtbl.get_next_packet_size)(capture.0, &mut packet_frames) };
            if hr < 0 {
                return Err(format!(
                    "IAudioCaptureClient::GetNextPacketSize failed: 0x{:08X}",
                    hr as u32
                ));
            }
            if packet_frames == 0 {
                break;
            }
            let mut data_ptr: *mut u8 = null_mut();
            let mut frames_read = 0_u32;
            let mut flags = 0_u32;
            // SAFETY: Valid `IAudioCaptureClient` pointer and output slots.
            // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
            let hr = unsafe {
                (cap_vtbl.get_buffer)(
                    capture.0,
                    &mut data_ptr,
                    &mut frames_read,
                    &mut flags,
                    null_mut(),
                    null_mut(),
                )
            };
            if hr < 0 {
                return Err(format!(
                    "IAudioCaptureClient::GetBuffer failed: 0x{:08X}",
                    hr as u32
                ));
            }
            if is_f32 && (flags & AUDCLNT_BUFFERFLAGS_SILENT) == 0 && !data_ptr.is_null() {
                let sample_count = (frames_read as usize).saturating_mul(channels as usize);
                let byte_len = sample_count.saturating_mul(4);
                // SAFETY: `data_ptr` stays valid for `frames_read * channels` float samples until ReleaseBuffer.
                // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
                let bytes = unsafe { core::slice::from_raw_parts(data_ptr, byte_len) };
                for chunk in bytes.chunks_exact(4) {
                    let sample = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                    if !sample.is_finite() {
                        non_finite_samples += 1;
                    }
                }
            }
            // SAFETY: Releases the exact frame count returned by `GetBuffer`.
            // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
            let _ = unsafe { (cap_vtbl.release_buffer)(capture.0, frames_read) };
        }
        Ok(non_finite_samples)
    }

    impl CanaryProbe for Win32CanaryProbe {
        fn probe_endpoint(
            &self,
            endpoint_id: &str,
            config: &CanaryConfig,
        ) -> Result<CanaryOutcome, String> {
            let normalized = normalize_guid(endpoint_id)?;
            let mmdevice_id = format!("{{0.0.1.00000000}}.{normalized}");
            let wide_id = to_wide(&mmdevice_id)?;

            let apply_sddl = self.state_path == audioforge_apo_ipc::default_state_path();
            let state = MappedApoState::open_or_create(&self.state_path, apply_sddl)?;
            let baseline = state.try_read_telemetry().unwrap_or_default();

            let _com = ComGuard::enter()?;
            let mut enum_raw: *mut c_void = null_mut();
            // SAFETY: Instantiates standard Windows MMDeviceEnumerator COM object.
            // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
            let hr = unsafe {
                CoCreateInstance(
                    &CLSID_MM_DEVICE_ENUMERATOR,
                    null_mut(),
                    CLSCTX_ALL,
                    &IID_IMM_DEVICE_ENUMERATOR,
                    &mut enum_raw,
                )
            };
            if hr < 0 || enum_raw.is_null() {
                return Err(format!(
                    "CoCreateInstance(MMDeviceEnumerator) failed: 0x{:08X}",
                    hr as u32
                ));
            }
            let enumerator = ComPtr(enum_raw);
            let enum_vtbl = enumerator.vtbl::<IMMDeviceEnumeratorVtbl>();

            let mut dev_raw: *mut c_void = null_mut();
            // SAFETY: Valid enumerator pointer and NUL-terminated MMDevice capture ID.
            // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
            let hr =
                unsafe { (enum_vtbl.get_device)(enumerator.0, wide_id.as_ptr(), &mut dev_raw) };
            if hr < 0 || dev_raw.is_null() {
                return Err(format!(
                    "IMMDeviceEnumerator::GetDevice({mmdevice_id}) failed: 0x{:08X}",
                    hr as u32
                ));
            }
            let device = ComPtr(dev_raw);
            let dev_vtbl = device.vtbl::<IMMDeviceVtbl>();

            let mut client_raw: *mut c_void = null_mut();
            // SAFETY: Activates IAudioClient on the target capture endpoint.
            // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
            let hr = unsafe {
                (dev_vtbl.activate)(
                    device.0,
                    &IID_IAUDIO_CLIENT,
                    CLSCTX_ALL,
                    null_mut(),
                    &mut client_raw,
                )
            };
            if hr < 0 || client_raw.is_null() {
                return Err(format!(
                    "IMMDevice::Activate(IAudioClient) failed: 0x{:08X}",
                    hr as u32
                ));
            }
            let audio_client = ComPtr(client_raw);
            let client_vtbl = audio_client.vtbl::<IAudioClientVtbl>();

            let mut mix_raw: *mut WaveFormatEx = null_mut();
            // SAFETY: Queries the shared-mode engine mix format for this capture endpoint.
            // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
            let hr = unsafe { (client_vtbl.get_mix_format)(audio_client.0, &mut mix_raw) };
            if hr < 0 || mix_raw.is_null() {
                return Err(format!(
                    "IAudioClient::GetMixFormat failed: 0x{:08X}",
                    hr as u32
                ));
            }
            let mix_format = OwnedCoTaskMem(mix_raw);
            let (is_f32, channels) = format_is_f32(mix_format.0);

            // 100 ms shared-mode capture buffer.
            // SAFETY: Initializes silent shared-mode capture using the endpoint mix format.
            // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
            let hr = unsafe {
                (client_vtbl.initialize)(
                    audio_client.0,
                    AUDCLNT_SHAREMODE_SHARED,
                    0,
                    100 * HNS_PER_MS,
                    0,
                    mix_format.0,
                    null(),
                )
            };
            if hr < 0 {
                return Err(format!(
                    "IAudioClient::Initialize(shared) failed: 0x{:08X}",
                    hr as u32
                ));
            }

            let mut cap_raw: *mut c_void = null_mut();
            // SAFETY: Obtains IAudioCaptureClient service from initialized IAudioClient.
            // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
            let hr = unsafe {
                (client_vtbl.get_service)(audio_client.0, &IID_IAUDIO_CAPTURE_CLIENT, &mut cap_raw)
            };
            if hr < 0 || cap_raw.is_null() {
                return Err(format!(
                    "IAudioClient::GetService(IAudioCaptureClient) failed: 0x{:08X}",
                    hr as u32
                ));
            }
            let capture_client = ComPtr(cap_raw);

            // SAFETY: Starts the initialized capture stream; stopped by `StartedAudioClient` drop.
            // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
            let hr = unsafe { (client_vtbl.start)(audio_client.0) };
            if hr < 0 {
                return Err(format!("IAudioClient::Start failed: 0x{:08X}", hr as u32));
            }
            let _stream_guard = StartedAudioClient {
                client: &audio_client,
                started: true,
            };

            let start = Instant::now();
            let timeout = Duration::from_millis(config.timeout_ms.max(50));
            let poll_interval = Duration::from_millis(config.poll_interval_ms.max(10));
            let mut captured_non_finite = 0_u64;
            let mut last_outcome = evaluate_canary_delta(
                &baseline,
                &baseline,
                current_tick_ms(),
                current_boot_id_hash(),
                0,
                config,
            );

            loop {
                captured_non_finite = captured_non_finite.saturating_add(drain_capture_packets(
                    &capture_client,
                    is_f32,
                    channels,
                )?);
                let elapsed_ms = start.elapsed().as_millis() as u64;

                if captured_non_finite > 0 {
                    let current = state.try_read_telemetry().unwrap_or(baseline);
                    return Ok(CanaryOutcome {
                        passed: false,
                        slot_reported: current.active_slot,
                        status_reported: current.apo_status,
                        blocks_delta: current
                            .processed_blocks
                            .saturating_sub(baseline.processed_blocks),
                        fault_count_delta: current
                            .fault_count
                            .saturating_sub(baseline.fault_count),
                        non_finite_delta: captured_non_finite,
                        sample_rate: current.sample_rate,
                        channels: current.channels,
                        elapsed_ms,
                        reason: format!(
                            "captured WASAPI stream contained {captured_non_finite} non-finite float samples"
                        ),
                    });
                }

                if let Some(current) = state.try_read_telemetry() {
                    let outcome = evaluate_canary_delta(
                        &baseline,
                        &current,
                        current_tick_ms(),
                        current_boot_id_hash(),
                        elapsed_ms,
                        config,
                    );
                    if outcome.passed
                        || outcome.fault_count_delta > 0
                        || outcome.non_finite_delta > 0
                        || outcome.status_reported == APO_STATUS_FAULT_PASSTHROUGH
                    {
                        return Ok(outcome);
                    }
                    last_outcome = outcome;
                }

                if start.elapsed() >= timeout {
                    last_outcome.elapsed_ms = start.elapsed().as_millis() as u64;
                    return Ok(last_outcome);
                }
                thread::sleep(poll_interval);
            }
        }
    }

    fn query_service_state(service: ScHandle) -> Result<u32, String> {
        let mut ssp = ServiceStatusProcess {
            dw_service_type: 0,
            dw_current_state: 0,
            dw_controls_accepted: 0,
            dw_win32_exit_code: 0,
            dw_service_specific_exit_code: 0,
            dw_check_point: 0,
            dw_wait_hint: 0,
            dw_process_id: 0,
            dw_service_flags: 0,
        };
        let mut needed = 0_u32;
        // SAFETY: Queries status into an initialized `ServiceStatusProcess` buffer.
        // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
        let ok = unsafe {
            QueryServiceStatusEx(
                service,
                SC_STATUS_PROCESS_INFO,
                (&mut ssp as *mut ServiceStatusProcess).cast::<u8>(),
                size_of::<ServiceStatusProcess>() as u32,
                &mut needed,
            )
        };
        if ok == 0 {
            return Err(format!(
                "QueryServiceStatusEx(Audiosrv) failed: {}",
                io::Error::last_os_error()
            ));
        }
        Ok(ssp.dw_current_state)
    }

    fn wait_for_service_state(
        service: ScHandle,
        target: u32,
        timeout: Duration,
    ) -> Result<(), String> {
        let deadline = Instant::now() + timeout;
        loop {
            let state = query_service_state(service)?;
            if state == target {
                return Ok(());
            }
            if Instant::now() >= deadline {
                return Err(format!(
                    "timed out waiting for Audiosrv state {target} (last state={state})"
                ));
            }
            thread::sleep(Duration::from_millis(100));
        }
    }

    impl ServiceRestarter for Win32AudioServiceRestarter {
        fn restart_audio_service(&self) -> Result<(), String> {
            let service_name = to_wide("Audiosrv")?;
            // SAFETY: Opens local Service Control Manager with connect access.
            // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
            let scm_raw = unsafe { OpenSCManagerW(null(), null(), SC_MANAGER_CONNECT) };
            if scm_raw.is_null() {
                return Err(format!(
                    "OpenSCManagerW failed: {}",
                    io::Error::last_os_error()
                ));
            }
            let scm = OwnedScHandle(scm_raw);

            // SAFETY: Opens the Audiosrv service handle for query/stop/start.
            // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
            let svc_raw = unsafe {
                OpenServiceW(
                    scm.0,
                    service_name.as_ptr(),
                    SERVICE_QUERY_STATUS | SERVICE_STOP | SERVICE_START,
                )
            };
            if svc_raw.is_null() {
                return Err(format!(
                    "OpenServiceW(Audiosrv) failed: {}",
                    io::Error::last_os_error()
                ));
            }
            let svc = OwnedScHandle(svc_raw);

            let current_state = query_service_state(svc.0)?;
            if current_state != SERVICE_STOPPED {
                let mut status = ServiceStatus {
                    dw_service_type: 0,
                    dw_current_state: 0,
                    dw_controls_accepted: 0,
                    dw_win32_exit_code: 0,
                    dw_service_specific_exit_code: 0,
                    dw_check_point: 0,
                    dw_wait_hint: 0,
                };
                // SAFETY: Sends stop control to the open Audiosrv service handle.
                // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
                let ok = unsafe { ControlService(svc.0, SERVICE_CONTROL_STOP, &mut status) };
                if ok == 0 {
                    let err = io::Error::last_os_error();
                    let raw = err.raw_os_error();
                    if raw == Some(ERROR_DEPENDENT_SERVICES_RUNNING) {
                        return Err(
                            "Audiosrv has dependent services running; reboot or stop dependents first"
                                .to_string(),
                        );
                    }
                    if raw != Some(ERROR_SERVICE_NOT_ACTIVE) {
                        return Err(format!("ControlService(STOP Audiosrv) failed: {err}"));
                    }
                }
                wait_for_service_state(svc.0, SERVICE_STOPPED, Duration::from_secs(10))?;
            }

            // SAFETY: Starts the stopped Audiosrv service with no arguments.
            // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
            let started = unsafe { StartServiceW(svc.0, 0, null()) };
            if started == 0 {
                let err = io::Error::last_os_error();
                if err.raw_os_error() != Some(ERROR_SERVICE_ALREADY_RUNNING) {
                    return Err(format!("StartServiceW(Audiosrv) failed: {err}"));
                }
            }
            wait_for_service_state(svc.0, SERVICE_RUNNING, Duration::from_secs(10))
        }
    }
}

#[cfg(not(windows))]
mod non_win32_impl {
    use super::*;

    impl CanaryProbe for Win32CanaryProbe {
        fn probe_endpoint(
            &self,
            _endpoint_id: &str,
            _config: &CanaryConfig,
        ) -> Result<CanaryOutcome, String> {
            Err("Win32 WASAPI canary probe is only supported on Windows".to_string())
        }
    }

    impl ServiceRestarter for Win32AudioServiceRestarter {
        fn restart_audio_service(&self) -> Result<(), String> {
            Err("restarting Audiosrv is only supported on Windows".to_string())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::clsid::{
        endpoint_fx_properties_key, endpoint_root_key, PKEY_FX_ENDPOINT_EFFECT_CLSID,
    };
    use crate::journal::RegValue;
    use crate::registry::MockRegistryStore;
    use audioforge_apo_ipc::{APO_SLOT_EFX, APO_SLOT_MFX, APO_STATUS_UNLOADED};
    use std::cell::RefCell;
    use std::collections::VecDeque;
    use std::sync::atomic::{AtomicU64, Ordering};

    const TEST_EP: &str = "{11111111-2222-3333-4444-555555555555}";
    const VENDOR_EFX: &str = "{AAAAAAAA-BBBB-CCCC-DDDD-EEEEEEEEEEEE}";
    static TEST_COUNTER: AtomicU64 = AtomicU64::new(0);

    fn temp_journal_path(label: &str) -> PathBuf {
        let id = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
        std::env::temp_dir().join(format!(
            "audioforge-canary-test-{label}-{}-{id}.json",
            std::process::id()
        ))
    }

    fn seeded_store() -> MockRegistryStore {
        let mut store = MockRegistryStore::new();
        let root = endpoint_root_key(TEST_EP).unwrap();
        let fx = endpoint_fx_properties_key(TEST_EP).unwrap();
        store.ensure_key(&root);
        store
            .write_value(
                &fx,
                PKEY_FX_ENDPOINT_EFFECT_CLSID,
                &RegValue::Sz(VENDOR_EFX.to_string()),
            )
            .unwrap();
        store
    }

    struct ScriptedProbe {
        outcomes: RefCell<VecDeque<Result<CanaryOutcome, String>>>,
    }

    impl ScriptedProbe {
        fn new(items: Vec<Result<CanaryOutcome, String>>) -> Self {
            Self {
                outcomes: RefCell::new(VecDeque::from(items)),
            }
        }
    }

    impl CanaryProbe for ScriptedProbe {
        fn probe_endpoint(
            &self,
            _endpoint_id: &str,
            _config: &CanaryConfig,
        ) -> Result<CanaryOutcome, String> {
            self.outcomes
                .borrow_mut()
                .pop_front()
                .unwrap_or_else(|| Err("unexpected extra probe call".to_string()))
        }
    }

    fn live_telemetry(blocks: u64, tick_ms: u64, boot_hash: u64) -> ApoTelemetry {
        ApoTelemetry {
            apo_heartbeat_ms: tick_ms,
            boot_id_hash: boot_hash,
            active_slot: APO_SLOT_EFX,
            apo_status: APO_STATUS_ACTIVE,
            sample_rate: 48_000,
            channels: 1,
            processed_blocks: blocks,
            ..ApoTelemetry::default()
        }
    }

    fn make_outcome(
        passed: bool,
        slot_reported: u32,
        blocks_delta: u64,
        reason: &str,
    ) -> CanaryOutcome {
        CanaryOutcome {
            passed,
            slot_reported,
            status_reported: if passed {
                APO_STATUS_ACTIVE
            } else {
                APO_STATUS_UNLOADED
            },
            blocks_delta,
            fault_count_delta: 0,
            non_finite_delta: 0,
            sample_rate: 48_000,
            channels: 1,
            elapsed_ms: 120,
            reason: reason.to_string(),
        }
    }

    #[test]
    fn evaluate_canary_delta_accepts_healthy_live_apo() {
        let cfg = CanaryConfig::default();
        let baseline = live_telemetry(10, 5_000, 42);
        let current = live_telemetry(15, 5_100, 42);
        let outcome = evaluate_canary_delta(&baseline, &current, 5_200, 42, 200, &cfg);
        assert!(outcome.passed);
        assert_eq!(outcome.blocks_delta, 5);
        assert_eq!(outcome.fault_count_delta, 0);
        assert_eq!(outcome.non_finite_delta, 0);

        let mut bypass = live_telemetry(15, 5_100, 42);
        bypass.apo_status = APO_STATUS_BYPASS;
        let bypass_out = evaluate_canary_delta(&baseline, &bypass, 5_200, 42, 200, &cfg);
        assert!(bypass_out.passed);
        assert_eq!(bypass_out.status_reported, APO_STATUS_BYPASS);
    }

    #[test]
    fn evaluate_canary_delta_rejects_faults_non_finite_stale_and_low_blocks() {
        let cfg = CanaryConfig::default();
        let baseline = live_telemetry(10, 5_000, 42);

        let mut fault_status = live_telemetry(20, 5_100, 42);
        fault_status.apo_status = APO_STATUS_FAULT_PASSTHROUGH;
        let out = evaluate_canary_delta(&baseline, &fault_status, 5_200, 42, 200, &cfg);
        assert!(!out.passed);
        assert!(out.reason.contains("fault passthrough"));

        let mut fault_inc = live_telemetry(20, 5_100, 42);
        fault_inc.fault_count = 1;
        let out = evaluate_canary_delta(&baseline, &fault_inc, 5_200, 42, 200, &cfg);
        assert!(!out.passed);
        assert_eq!(out.fault_count_delta, 1);

        let mut non_finite = live_telemetry(20, 5_100, 42);
        non_finite.non_finite_count = 2;
        let out = evaluate_canary_delta(&baseline, &non_finite, 5_200, 42, 200, &cfg);
        assert!(!out.passed);
        assert_eq!(out.non_finite_delta, 2);

        let stale = live_telemetry(20, 5_000, 42);
        let out = evaluate_canary_delta(
            &baseline,
            &stale,
            5_000 + APO_HEARTBEAT_TIMEOUT_MS + 1,
            42,
            200,
            &cfg,
        );
        assert!(!out.passed);
        assert!(out.reason.contains("stale"));

        let wrong_boot = live_telemetry(
            20,
            5_100,
            42 + audioforge_apo_ipc::BOOT_EPOCH_TOLERANCE_MS + 1,
        );
        let out = evaluate_canary_delta(&baseline, &wrong_boot, 5_200, 42, 200, &cfg);
        assert!(!out.passed);

        let too_few = live_telemetry(12, 5_100, 42);
        let out = evaluate_canary_delta(&baseline, &too_few, 5_200, 42, 200, &cfg);
        assert!(!out.passed);
        assert!(out.reason.contains("need at least 3"));
    }

    #[test]
    fn install_with_canary_passes_on_first_slot_efx() {
        let mut store = seeded_store();
        let mut journal = RollbackJournal::new();
        let journal_path = temp_journal_path("first-pass");
        let probe = ScriptedProbe::new(vec![Ok(make_outcome(true, APO_SLOT_EFX, 5, "ok"))]);

        let opts = CanaryInstallOptions {
            endpoint_id: TEST_EP.to_string(),
            slot_request: SlotRequest::Auto,
            want_aec: false,
            disable_raw: false,
            dll_path: None,
            register_com: false,
            canary_config: CanaryConfig::default(),
        };

        let res = install_with_canary_fallback(
            &mut store,
            &mut journal,
            &journal_path,
            &opts,
            &probe,
            &NoopServiceRestarter,
        )
        .unwrap();

        assert!(!res.rolled_back);
        assert_eq!(res.installed_slot, Some(ApoSlot::Efx));
        assert_eq!(res.attempts.len(), 1);
        assert_eq!(journal.endpoints.len(), 1);
        assert_eq!(journal.endpoints[0].slot, ApoSlot::Efx);
        let _ = fs::remove_file(&journal_path);
    }

    #[test]
    fn install_with_canary_rolls_back_efx_and_succeeds_on_mfx() {
        let mut store = seeded_store();
        let mut journal = RollbackJournal::new();
        let journal_path = temp_journal_path("fallback-mfx");
        let probe = ScriptedProbe::new(vec![
            Ok(make_outcome(
                false,
                APO_SLOT_EFX,
                0,
                "EFX ignored by driver",
            )),
            Ok(make_outcome(true, APO_SLOT_MFX, 4, "MFX active")),
        ]);

        let opts = CanaryInstallOptions {
            endpoint_id: TEST_EP.to_string(),
            slot_request: SlotRequest::Auto,
            want_aec: false,
            disable_raw: false,
            dll_path: None,
            register_com: false,
            canary_config: CanaryConfig::default(),
        };

        let res = install_with_canary_fallback(
            &mut store,
            &mut journal,
            &journal_path,
            &opts,
            &probe,
            &NoopServiceRestarter,
        )
        .unwrap();

        assert!(!res.rolled_back);
        assert_eq!(res.installed_slot, Some(ApoSlot::Mfx));
        assert_eq!(res.attempts.len(), 2);
        assert_eq!(res.attempts[0].slot, ApoSlot::Efx);
        assert_eq!(res.attempts[1].slot, ApoSlot::Mfx);

        // Vendor EFX REG_SZ must be cleanly restored after EFX rollback.
        let fx = endpoint_fx_properties_key(TEST_EP).unwrap();
        assert_eq!(
            store
                .read_value(&fx, PKEY_FX_ENDPOINT_EFFECT_CLSID)
                .unwrap(),
            Some(RegValue::Sz(VENDOR_EFX.to_string()))
        );
        assert_eq!(journal.endpoints[0].slot, ApoSlot::Mfx);
        let _ = fs::remove_file(&journal_path);
    }

    #[test]
    fn install_with_canary_rolls_back_everything_when_all_slots_fail() {
        let mut store = seeded_store();
        let pristine = store.clone();
        let mut journal = RollbackJournal::new();
        let journal_path = temp_journal_path("all-fail");
        let probe = ScriptedProbe::new(vec![
            Ok(CanaryOutcome {
                fault_count_delta: 1,
                ..make_outcome(false, APO_SLOT_EFX, 0, "EFX faulted")
            }),
            Ok(make_outcome(false, APO_SLOT_MFX, 0, "MFX zero blocks")),
            Ok(make_outcome(false, APO_SLOT_EFX, 0, "SFX zero blocks")),
        ]);

        let opts = CanaryInstallOptions {
            endpoint_id: TEST_EP.to_string(),
            slot_request: SlotRequest::Auto,
            want_aec: false,
            disable_raw: false,
            dll_path: None,
            register_com: false,
            canary_config: CanaryConfig::default(),
        };

        let res = install_with_canary_fallback(
            &mut store,
            &mut journal,
            &journal_path,
            &opts,
            &probe,
            &NoopServiceRestarter,
        )
        .unwrap();

        assert!(res.rolled_back);
        assert_eq!(res.installed_slot, None);
        assert_eq!(res.attempts.len(), 3);
        assert!(res.summary.contains("rolled back to original state"));
        assert!(journal.endpoints.is_empty());
        assert!(!journal_path.exists());

        // Vendor EFX CLSID is preserved and no AudioForge keys remain.
        let fx = endpoint_fx_properties_key(TEST_EP).unwrap();
        assert_eq!(
            store
                .read_value(&fx, PKEY_FX_ENDPOINT_EFFECT_CLSID)
                .unwrap(),
            pristine
                .read_value(&fx, PKEY_FX_ENDPOINT_EFFECT_CLSID)
                .unwrap()
        );
        assert_eq!(
            store
                .read_value(&fx, ApoSlot::Efx.composite_value_name())
                .unwrap(),
            None
        );
        assert_eq!(
            store
                .read_value(&fx, ApoSlot::Mfx.composite_value_name())
                .unwrap(),
            None
        );
        assert_eq!(
            store
                .read_value(&fx, ApoSlot::Sfx.composite_value_name())
                .unwrap(),
            None
        );
    }

    #[test]
    fn candidate_slot_order_respects_aec_and_explicit_override() {
        assert_eq!(
            candidate_slot_order(SlotRequest::Auto, false),
            vec![ApoSlot::Efx, ApoSlot::Mfx, ApoSlot::Sfx]
        );
        assert_eq!(
            candidate_slot_order(SlotRequest::Auto, true),
            vec![ApoSlot::Mfx, ApoSlot::Efx, ApoSlot::Sfx]
        );
        assert_eq!(
            candidate_slot_order(SlotRequest::Explicit(ApoSlot::Sfx), false),
            vec![ApoSlot::Sfx, ApoSlot::Efx, ApoSlot::Mfx]
        );
    }

    #[test]
    fn install_with_canary_restarts_service_after_final_all_slot_rollback() {
        struct CountingRestarter(std::sync::atomic::AtomicUsize);
        impl ServiceRestarter for CountingRestarter {
            fn restart_audio_service(&self) -> Result<(), String> {
                self.0.fetch_add(1, Ordering::Relaxed);
                Ok(())
            }
        }

        let mut store = seeded_store();
        let mut journal = RollbackJournal::new();
        let journal_path = temp_journal_path("final-restart");
        let probe = ScriptedProbe::new(vec![
            Ok(make_outcome(false, APO_SLOT_EFX, 0, "EFX failed")),
            Ok(make_outcome(false, APO_SLOT_MFX, 0, "MFX failed")),
            Ok(make_outcome(false, APO_SLOT_EFX, 0, "SFX failed")),
        ]);
        let restarter = CountingRestarter(std::sync::atomic::AtomicUsize::new(0));

        let opts = CanaryInstallOptions {
            endpoint_id: TEST_EP.to_string(),
            slot_request: SlotRequest::Auto,
            want_aec: false,
            disable_raw: false,
            dll_path: None,
            register_com: false,
            canary_config: CanaryConfig::default(),
        };

        let res = install_with_canary_fallback(
            &mut store,
            &mut journal,
            &journal_path,
            &opts,
            &probe,
            &restarter,
        )
        .unwrap();

        assert!(res.rolled_back);
        assert_eq!(res.installed_slot, None);
        // 3 slot attempts + 1 final restart after rolling back the last failed slot.
        assert_eq!(restarter.0.load(Ordering::Relaxed), 4);
    }

    #[test]
    fn install_with_canary_preserves_other_endpoint_journal_during_attempt_and_rollback() {
        const OTHER_EP: &str = "{99999999-2222-3333-4444-555555555555}";

        struct JournalCheckingProbe {
            journal_path: PathBuf,
            outcomes: RefCell<VecDeque<Result<CanaryOutcome, String>>>,
        }
        impl CanaryProbe for JournalCheckingProbe {
            fn probe_endpoint(
                &self,
                _endpoint_id: &str,
                _config: &CanaryConfig,
            ) -> Result<CanaryOutcome, String> {
                let on_disk = RollbackJournal::load(&self.journal_path)
                    .unwrap()
                    .expect("journal must remain on disk during attempt");
                assert!(
                    on_disk
                        .endpoints
                        .iter()
                        .any(|ep| ep.endpoint_id.eq_ignore_ascii_case(OTHER_EP)),
                    "other endpoint must remain in write-ahead journal during canary attempt"
                );
                self.outcomes
                    .borrow_mut()
                    .pop_front()
                    .unwrap_or_else(|| Err("unexpected probe".to_string()))
            }
        }

        let mut store = seeded_store();
        let other_root = endpoint_root_key(OTHER_EP).unwrap();
        let other_fx = endpoint_fx_properties_key(OTHER_EP).unwrap();
        store.ensure_key(&other_root);
        store.ensure_key(&other_fx);

        let journal_path = temp_journal_path("preserve-other");
        let mut journal = RollbackJournal::new();
        install_endpoint_apo(
            &mut store,
            &mut journal,
            &journal_path,
            &InstallOptions {
                endpoint_id: OTHER_EP.to_string(),
                slot_request: SlotRequest::Explicit(ApoSlot::Efx),
                want_aec: false,
                disable_raw: false,
                dll_path: None,
                register_com: false,
            },
        )
        .unwrap();

        let probe = JournalCheckingProbe {
            journal_path: journal_path.clone(),
            outcomes: RefCell::new(VecDeque::from(vec![
                Ok(make_outcome(false, APO_SLOT_EFX, 0, "EFX failed")),
                Ok(make_outcome(false, APO_SLOT_MFX, 0, "MFX failed")),
                Ok(make_outcome(false, APO_SLOT_EFX, 0, "SFX failed")),
            ])),
        };
        let res = install_with_canary_fallback(
            &mut store,
            &mut journal,
            &journal_path,
            &CanaryInstallOptions {
                endpoint_id: TEST_EP.to_string(),
                slot_request: SlotRequest::Auto,
                want_aec: false,
                disable_raw: false,
                dll_path: None,
                register_com: false,
                canary_config: CanaryConfig::default(),
            },
            &probe,
            &NoopServiceRestarter,
        )
        .unwrap();

        assert!(res.rolled_back);
        assert_eq!(journal.endpoints.len(), 1);
        assert_eq!(journal.endpoints[0].endpoint_id, OTHER_EP);
        let persisted = RollbackJournal::load(&journal_path).unwrap().unwrap();
        assert_eq!(persisted.endpoints.len(), 1);
        assert_eq!(persisted.endpoints[0].endpoint_id, OTHER_EP);
        // OTHER_EP's registry registration remains intact.
        assert!(store
            .read_value(&other_fx, ApoSlot::Efx.composite_value_name())
            .unwrap()
            .is_some());
        let _ = fs::remove_file(&journal_path);
    }

    #[test]
    fn install_with_canary_rolls_back_partial_install_error_before_next_slot() {
        struct FailModesOnceStore {
            inner: MockRegistryStore,
            failed_once: bool,
        }

        impl RegistryStore for FailModesOnceStore {
            fn read_value(
                &self,
                key_path: &str,
                value_name: &str,
            ) -> std::io::Result<Option<RegValue>> {
                self.inner.read_value(key_path, value_name)
            }
            fn write_value(
                &mut self,
                key_path: &str,
                value_name: &str,
                value: &RegValue,
            ) -> std::io::Result<()> {
                if !self.failed_once
                    && value_name.eq_ignore_ascii_case(ApoSlot::Efx.processing_modes_value_name())
                {
                    self.failed_once = true;
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::PermissionDenied,
                        "simulated mid-install write failure",
                    ));
                }
                self.inner.write_value(key_path, value_name, value)
            }
            fn delete_value(&mut self, key_path: &str, value_name: &str) -> std::io::Result<bool> {
                self.inner.delete_value(key_path, value_name)
            }
            fn list_subkeys(&self, key_path: &str) -> std::io::Result<Vec<String>> {
                self.inner.list_subkeys(key_path)
            }
            fn key_exists(&self, key_path: &str) -> std::io::Result<bool> {
                self.inner.key_exists(key_path)
            }
            fn delete_empty_key(&mut self, key_path: &str) -> std::io::Result<bool> {
                self.inner.delete_empty_key(key_path)
            }
        }

        let mut store = FailModesOnceStore {
            inner: seeded_store(),
            failed_once: false,
        };
        let mut journal = RollbackJournal::new();
        let journal_path = temp_journal_path("partial-install-err");
        let probe = ScriptedProbe::new(vec![Ok(make_outcome(true, APO_SLOT_MFX, 5, "MFX ok"))]);

        let res = install_with_canary_fallback(
            &mut store,
            &mut journal,
            &journal_path,
            &CanaryInstallOptions {
                endpoint_id: TEST_EP.to_string(),
                slot_request: SlotRequest::Auto,
                want_aec: false,
                disable_raw: false,
                dll_path: None,
                register_com: false,
                canary_config: CanaryConfig::default(),
            },
            &probe,
            &NoopServiceRestarter,
        )
        .unwrap();

        assert!(store.failed_once);
        assert!(!res.rolled_back);
        assert_eq!(res.installed_slot, Some(ApoSlot::Mfx));
        assert_eq!(res.attempts.len(), 2);
        assert!(res.attempts[0]
            .error
            .as_deref()
            .is_some_and(|e| e.contains("rolled back partial writes")));

        // Partial EFX composite write must have been rolled back and vendor EFX restored.
        let fx = endpoint_fx_properties_key(TEST_EP).unwrap();
        assert_eq!(
            store
                .read_value(&fx, ApoSlot::Efx.composite_value_name())
                .unwrap(),
            None
        );
        assert_eq!(
            store
                .read_value(&fx, PKEY_FX_ENDPOINT_EFFECT_CLSID)
                .unwrap(),
            Some(RegValue::Sz(VENDOR_EFX.to_string()))
        );
        let _ = fs::remove_file(&journal_path);
    }
}
