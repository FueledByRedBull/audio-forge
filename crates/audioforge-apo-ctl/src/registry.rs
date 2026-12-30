//! Registry abstraction (`RegistryStore`), Win32 `advapi32.dll` backend,
//! cross-platform `MockRegistryStore`, slot probing (`EFX -> SFX / MFX`),
//! composite vendor-APO preservation, COM registration, and third-party-safe
//! uninstall / repair / reconcile operations.

use std::collections::BTreeMap;
use std::io;
use std::path::{Path, PathBuf};

use crate::clsid::{
    endpoint_fx_properties_key, endpoint_properties_key, endpoint_root_key, is_audioforge_clsid,
    is_null_clsid, normalize_guid, ApoSlot, APO_FLAG_DEFAULT_INPLACE, AUDIOFORGE_AEC_MFX_APO_CLSID,
    AUDIOFORGE_CAPTURE_APO_CLSID, CLASSES_APO_ROOT, CLASSES_CLSID_ROOT,
    IID_IAPO_ACOUSTIC_ECHO_CANCELLATION, IID_IAPO_ACOUSTIC_ECHO_CANCELLATION2,
    IID_IAPO_AUXILIARY_INPUT_CONFIGURATION, IID_IAPO_AUXILIARY_INPUT_RT,
    IID_IAUDIO_PROCESSING_OBJECT, IID_IAUDIO_PROCESSING_OBJECT_CONFIGURATION,
    IID_IAUDIO_PROCESSING_OBJECT_RT, IID_IAUDIO_SYSTEM_EFFECTS, IID_IAUDIO_SYSTEM_EFFECTS2,
    IID_IAUDIO_SYSTEM_EFFECTS3, PKEY_DEVICES_AUDIO_DEVICE_RAW_PROCESSING_SUPPORTED,
    REQUIRED_STREAMING_MODES,
};
use crate::journal::{EndpointRecord, JournalEntry, RegValue, RollbackJournal};
use crate::raw_policy::{
    is_raw_processing_enabled, raw_header_matches, set_raw_processing_enabled,
};
use crate::tasks::validate_program_files_binary;

/// Abstract HKLM-relative registry backend.
///
/// The default value of a key is represented by `value_name == ""`.
pub trait RegistryStore {
    fn read_value(&self, key_path: &str, value_name: &str) -> io::Result<Option<RegValue>>;
    fn write_value(&mut self, key_path: &str, value_name: &str, value: &RegValue)
        -> io::Result<()>;
    fn delete_value(&mut self, key_path: &str, value_name: &str) -> io::Result<bool>;
    fn list_subkeys(&self, key_path: &str) -> io::Result<Vec<String>>;
    fn key_exists(&self, key_path: &str) -> io::Result<bool>;
    fn delete_empty_key(&mut self, key_path: &str) -> io::Result<bool>;
}

// ---- Win32 advapi32 backend ----

/// Live `HKEY_LOCAL_MACHINE` registry store (native 64-bit view).
#[cfg(windows)]
pub struct Win32RegistryStore;

#[cfg(windows)]
mod win32_reg {
    use std::ffi::{c_void, OsStr, OsString};
    use std::io;
    use std::os::windows::ffi::{OsStrExt, OsStringExt};
    use std::ptr::{null, null_mut};

    use super::{RegValue, RegistryStore, Win32RegistryStore};

    type Hkey = *mut c_void;

    const HKEY_LOCAL_MACHINE: Hkey = 0x8000_0002_u32 as i32 as isize as Hkey;
    const KEY_READ: u32 = 0x2_0019;
    const KEY_SET_VALUE: u32 = 0x0002;
    const KEY_CREATE_SUB_KEY: u32 = 0x0004;
    const KEY_WOW64_64KEY: u32 = 0x0100;
    const REG_OPTION_NON_VOLATILE: u32 = 0;

    const REG_SZ: u32 = 1;
    const REG_BINARY: u32 = 3;
    const REG_DWORD: u32 = 4;
    const REG_MULTI_SZ: u32 = 7;

    const ERROR_FILE_NOT_FOUND: i32 = 2;
    const ERROR_PATH_NOT_FOUND: i32 = 3;
    const ERROR_MORE_DATA: i32 = 234;
    const ERROR_NO_MORE_ITEMS: i32 = 259;

    #[link(name = "advapi32")]
    unsafe extern "system" {
        fn RegOpenKeyExW(
            h_key: Hkey,
            lp_sub_key: *const u16,
            ul_options: u32,
            sam_desired: u32,
            phk_result: *mut Hkey,
        ) -> i32;
        fn RegCreateKeyExW(
            h_key: Hkey,
            lp_sub_key: *const u16,
            reserved: u32,
            lp_class: *mut u16,
            dw_options: u32,
            sam_desired: u32,
            lp_security_attributes: *const c_void,
            phk_result: *mut Hkey,
            lpdw_disposition: *mut u32,
        ) -> i32;
        fn RegQueryValueExW(
            h_key: Hkey,
            lp_value_name: *const u16,
            lp_reserved: *mut u32,
            lp_type: *mut u32,
            lp_data: *mut u8,
            lpcb_data: *mut u32,
        ) -> i32;
        fn RegSetValueExW(
            h_key: Hkey,
            lp_value_name: *const u16,
            reserved: u32,
            dw_type: u32,
            lp_data: *const u8,
            cb_data: u32,
        ) -> i32;
        fn RegDeleteValueW(h_key: Hkey, lp_value_name: *const u16) -> i32;
        fn RegEnumKeyExW(
            h_key: Hkey,
            dw_index: u32,
            lp_name: *mut u16,
            lpcch_name: *mut u32,
            lp_reserved: *mut u32,
            lp_class: *mut u16,
            lpcch_class: *mut u32,
            lpft_last_write_time: *mut c_void,
        ) -> i32;
        fn RegQueryInfoKeyW(
            h_key: Hkey,
            lp_class: *mut u16,
            lpcch_class: *mut u32,
            lp_reserved: *mut u32,
            lpc_sub_keys: *mut u32,
            lpcb_max_sub_key_len: *mut u32,
            lpcb_max_class_len: *mut u32,
            lpc_values: *mut u32,
            lpcb_max_value_name_len: *mut u32,
            lpcb_max_value_len: *mut u32,
            lpcb_security_descriptor: *mut u32,
            lpft_last_write_time: *mut c_void,
        ) -> i32;
        fn RegDeleteKeyExW(
            h_key: Hkey,
            lp_sub_key: *const u16,
            sam_desired: u32,
            reserved: u32,
        ) -> i32;
        fn RegCloseKey(h_key: Hkey) -> i32;
    }

    struct OwnedRegKey(Hkey);

    impl Drop for OwnedRegKey {
        fn drop(&mut self) {
            if !self.0.is_null() {
                // SAFETY: Owned registry handle obtained from RegOpenKeyExW/RegCreateKeyExW.
                // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
                unsafe { RegCloseKey(self.0) };
            }
        }
    }

    fn to_wide(value: &str) -> io::Result<Vec<u16>> {
        if value.contains('\0') {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "registry string contains interior NUL",
            ));
        }
        Ok(OsStr::new(value)
            .encode_wide()
            .chain(std::iter::once(0))
            .collect())
    }

    fn open_key(key_path: &str, access: u32) -> io::Result<Option<OwnedRegKey>> {
        let wide_key = to_wide(key_path)?;
        let mut raw: Hkey = null_mut();
        // SAFETY: Valid HKLM handle and NUL-terminated UTF-16 subkey path.
        // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
        let status =
            unsafe { RegOpenKeyExW(HKEY_LOCAL_MACHINE, wide_key.as_ptr(), 0, access, &mut raw) };
        if status == ERROR_FILE_NOT_FOUND || status == ERROR_PATH_NOT_FOUND {
            return Ok(None);
        }
        if status != 0 || raw.is_null() {
            return Err(io::Error::from_raw_os_error(status));
        }
        Ok(Some(OwnedRegKey(raw)))
    }

    fn decode_utf16_bytes(raw: &[u8]) -> Vec<u16> {
        raw.chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect()
    }

    fn encode_utf16_sz(s: &str) -> io::Result<Vec<u8>> {
        let wide = to_wide(s)?;
        let mut bytes = Vec::with_capacity(wide.len() * 2);
        for unit in wide {
            bytes.extend_from_slice(&unit.to_le_bytes());
        }
        Ok(bytes)
    }

    fn encode_utf16_multi_sz(items: &[String]) -> io::Result<Vec<u8>> {
        let mut bytes = Vec::new();
        for item in items {
            if item.is_empty() {
                continue;
            }
            let wide = to_wide(item)?;
            for unit in wide {
                bytes.extend_from_slice(&unit.to_le_bytes());
            }
        }
        if bytes.is_empty() {
            // Windows represents an empty REG_MULTI_SZ as a double NUL (4 zero bytes).
            bytes.extend_from_slice(&[0, 0, 0, 0]);
        } else {
            // Final terminating NUL for REG_MULTI_SZ.
            bytes.extend_from_slice(&[0, 0]);
        }
        Ok(bytes)
    }

    impl RegistryStore for Win32RegistryStore {
        fn read_value(&self, key_path: &str, value_name: &str) -> io::Result<Option<RegValue>> {
            let Some(key) = open_key(key_path, KEY_READ | KEY_WOW64_64KEY)? else {
                return Ok(None);
            };
            let wide_name = to_wide(value_name)?;

            for _ in 0..4 {
                let mut reg_type = 0_u32;
                let mut len = 0_u32;
                // SAFETY: Size-probe call with null output buffer.
                // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
                let status = unsafe {
                    RegQueryValueExW(
                        key.0,
                        wide_name.as_ptr(),
                        null_mut(),
                        &mut reg_type,
                        null_mut(),
                        &mut len,
                    )
                };
                if status == ERROR_FILE_NOT_FOUND || status == ERROR_PATH_NOT_FOUND {
                    return Ok(None);
                }
                if status != 0 && status != ERROR_MORE_DATA {
                    return Err(io::Error::from_raw_os_error(status));
                }

                let mut buf = vec![0_u8; len as usize];
                let mut actual_len = len;
                let buf_ptr = if buf.is_empty() {
                    null_mut()
                } else {
                    buf.as_mut_ptr()
                };
                // SAFETY: Buffer capacity matches `actual_len`.
                // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
                let status = unsafe {
                    RegQueryValueExW(
                        key.0,
                        wide_name.as_ptr(),
                        null_mut(),
                        &mut reg_type,
                        buf_ptr,
                        &mut actual_len,
                    )
                };
                if status == ERROR_MORE_DATA {
                    continue;
                }
                if status == ERROR_FILE_NOT_FOUND || status == ERROR_PATH_NOT_FOUND {
                    return Ok(None);
                }
                if status != 0 {
                    return Err(io::Error::from_raw_os_error(status));
                }
                buf.truncate(actual_len as usize);

                return match reg_type {
                    REG_SZ => {
                        let units = decode_utf16_bytes(&buf);
                        let end = units.iter().position(|&u| u == 0).unwrap_or(units.len());
                        Ok(Some(RegValue::Sz(
                            OsString::from_wide(&units[..end])
                                .to_string_lossy()
                                .into_owned(),
                        )))
                    }
                    REG_MULTI_SZ => {
                        let units = decode_utf16_bytes(&buf);
                        let items = units
                            .split(|&u| u == 0)
                            .filter(|part| !part.is_empty())
                            .map(|part| OsString::from_wide(part).to_string_lossy().into_owned())
                            .collect();
                        Ok(Some(RegValue::MultiSz(items)))
                    }
                    REG_BINARY => Ok(Some(RegValue::Binary(buf))),
                    REG_DWORD => {
                        if buf.len() != 4 {
                            return Err(io::Error::new(
                                io::ErrorKind::InvalidData,
                                format!("REG_DWORD expected 4 bytes, got {}", buf.len()),
                            ));
                        }
                        Ok(Some(RegValue::Dword(u32::from_le_bytes([
                            buf[0], buf[1], buf[2], buf[3],
                        ]))))
                    }
                    other => Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("unsupported registry value type {other} for '{value_name}'"),
                    )),
                };
            }

            Err(io::Error::other(format!(
                "registry value '{value_name}' kept growing while reading"
            )))
        }

        fn write_value(
            &mut self,
            key_path: &str,
            value_name: &str,
            value: &RegValue,
        ) -> io::Result<()> {
            let wide_key = to_wide(key_path)?;
            let mut raw: Hkey = null_mut();
            let mut disp = 0_u32;
            // SAFETY: Creates/opens key under HKLM with 64-bit view.
            // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
            let status = unsafe {
                RegCreateKeyExW(
                    HKEY_LOCAL_MACHINE,
                    wide_key.as_ptr(),
                    0,
                    null_mut(),
                    REG_OPTION_NON_VOLATILE,
                    KEY_SET_VALUE | KEY_CREATE_SUB_KEY | KEY_WOW64_64KEY,
                    null(),
                    &mut raw,
                    &mut disp,
                )
            };
            if status != 0 || raw.is_null() {
                return Err(io::Error::from_raw_os_error(status));
            }
            let key = OwnedRegKey(raw);
            let wide_name = to_wide(value_name)?;

            let (reg_type, bytes) = match value {
                RegValue::Sz(s) => (REG_SZ, encode_utf16_sz(s)?),
                RegValue::MultiSz(items) => (REG_MULTI_SZ, encode_utf16_multi_sz(items)?),
                RegValue::Binary(b) => (REG_BINARY, b.clone()),
                RegValue::Dword(v) => (REG_DWORD, v.to_le_bytes().to_vec()),
            };
            let data_ptr = if bytes.is_empty() {
                null()
            } else {
                bytes.as_ptr()
            };
            // SAFETY: `bytes` outlives the synchronous RegSetValueExW call.
            // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
            let status = unsafe {
                RegSetValueExW(
                    key.0,
                    wide_name.as_ptr(),
                    0,
                    reg_type,
                    data_ptr,
                    bytes.len() as u32,
                )
            };
            if status != 0 {
                return Err(io::Error::from_raw_os_error(status));
            }
            Ok(())
        }

        fn delete_value(&mut self, key_path: &str, value_name: &str) -> io::Result<bool> {
            let Some(key) = open_key(key_path, KEY_SET_VALUE | KEY_WOW64_64KEY)? else {
                return Ok(false);
            };
            let wide_name = to_wide(value_name)?;
            // SAFETY: Valid owned key handle and NUL-terminated UTF-16 value name.
            // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
            let status = unsafe { RegDeleteValueW(key.0, wide_name.as_ptr()) };
            if status == ERROR_FILE_NOT_FOUND || status == ERROR_PATH_NOT_FOUND {
                return Ok(false);
            }
            if status != 0 {
                return Err(io::Error::from_raw_os_error(status));
            }
            Ok(true)
        }

        fn list_subkeys(&self, key_path: &str) -> io::Result<Vec<String>> {
            let Some(key) = open_key(key_path, KEY_READ | KEY_WOW64_64KEY)? else {
                return Ok(Vec::new());
            };
            let mut out = Vec::new();
            let mut index = 0_u32;
            let mut name_buf = vec![0_u16; 512];
            loop {
                let mut name_len = name_buf.len() as u32;
                // SAFETY: Valid key handle and writable UTF-16 buffer matching `name_len`.
                // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
                let status = unsafe {
                    RegEnumKeyExW(
                        key.0,
                        index,
                        name_buf.as_mut_ptr(),
                        &mut name_len,
                        null_mut(),
                        null_mut(),
                        null_mut(),
                        null_mut(),
                    )
                };
                if status == ERROR_NO_MORE_ITEMS {
                    break;
                }
                if status == ERROR_MORE_DATA {
                    name_buf.resize(name_buf.len() * 2, 0);
                    continue;
                }
                if status != 0 {
                    return Err(io::Error::from_raw_os_error(status));
                }
                out.push(
                    OsString::from_wide(&name_buf[..name_len as usize])
                        .to_string_lossy()
                        .into_owned(),
                );
                index += 1;
            }
            Ok(out)
        }

        fn key_exists(&self, key_path: &str) -> io::Result<bool> {
            Ok(open_key(key_path, KEY_READ | KEY_WOW64_64KEY)?.is_some())
        }

        fn delete_empty_key(&mut self, key_path: &str) -> io::Result<bool> {
            let Some(key) = open_key(key_path, KEY_READ | KEY_WOW64_64KEY)? else {
                return Ok(false);
            };
            let mut sub_keys = 0_u32;
            let mut values = 0_u32;
            // SAFETY: Valid owned key handle; output pointers point to local u32s.
            // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
            let status = unsafe {
                RegQueryInfoKeyW(
                    key.0,
                    null_mut(),
                    null_mut(),
                    null_mut(),
                    &mut sub_keys,
                    null_mut(),
                    null_mut(),
                    &mut values,
                    null_mut(),
                    null_mut(),
                    null_mut(),
                    null_mut(),
                )
            };
            if status != 0 {
                return Err(io::Error::from_raw_os_error(status));
            }
            drop(key);
            if sub_keys != 0 || values != 0 {
                return Ok(false);
            }
            let wide_key = to_wide(key_path)?;
            // SAFETY: Valid HKLM handle and NUL-terminated UTF-16 key path.
            // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
            let del_status = unsafe {
                RegDeleteKeyExW(HKEY_LOCAL_MACHINE, wide_key.as_ptr(), KEY_WOW64_64KEY, 0)
            };
            if del_status == ERROR_FILE_NOT_FOUND || del_status == ERROR_PATH_NOT_FOUND {
                return Ok(false);
            }
            if del_status != 0 {
                return Err(io::Error::from_raw_os_error(del_status));
            }
            Ok(true)
        }
    }
}

// ---- Deterministic in-memory mock backend (for unit tests on every OS) ----

/// Case-insensitive in-memory HKLM registry store for deterministic testing.
#[derive(Debug, Default, Clone)]
pub struct MockRegistryStore {
    keys: BTreeMap<String, (String, BTreeMap<String, RegValue>)>,
}

impl MockRegistryStore {
    pub fn new() -> Self {
        Self::default()
    }

    fn normalize_key(path: &str) -> String {
        path.trim_matches('\\').to_ascii_lowercase()
    }

    /// Ensure a key exists (even with zero values), preserving segment casing.
    pub fn ensure_key(&mut self, key_path: &str) {
        let trimmed = key_path.trim_matches('\\');
        let norm = Self::normalize_key(trimmed);
        self.keys
            .entry(norm)
            .or_insert_with(|| (trimmed.to_string(), BTreeMap::new()));
    }
}

impl RegistryStore for MockRegistryStore {
    fn read_value(&self, key_path: &str, value_name: &str) -> io::Result<Option<RegValue>> {
        let norm_key = Self::normalize_key(key_path);
        let norm_val = value_name.to_ascii_lowercase();
        Ok(self
            .keys
            .get(&norm_key)
            .and_then(|(_, values)| values.get(&norm_val))
            .cloned())
    }

    fn write_value(
        &mut self,
        key_path: &str,
        value_name: &str,
        value: &RegValue,
    ) -> io::Result<()> {
        let trimmed = key_path.trim_matches('\\');
        let norm_key = Self::normalize_key(trimmed);
        let norm_val = value_name.to_ascii_lowercase();
        let entry = self
            .keys
            .entry(norm_key)
            .or_insert_with(|| (trimmed.to_string(), BTreeMap::new()));
        entry.1.insert(norm_val, value.clone());
        Ok(())
    }

    fn delete_value(&mut self, key_path: &str, value_name: &str) -> io::Result<bool> {
        let norm_key = Self::normalize_key(key_path);
        let norm_val = value_name.to_ascii_lowercase();
        Ok(self
            .keys
            .get_mut(&norm_key)
            .and_then(|(_, values)| values.remove(&norm_val))
            .is_some())
    }

    fn list_subkeys(&self, key_path: &str) -> io::Result<Vec<String>> {
        let norm_parent = Self::normalize_key(key_path);
        let prefix = if norm_parent.is_empty() {
            String::new()
        } else {
            format!("{norm_parent}\\")
        };
        let mut children = BTreeMap::new();
        for (norm_key, (orig_key, _)) in &self.keys {
            if let Some(rest) = norm_key.strip_prefix(&prefix) {
                if let Some(child_lower) = rest.split('\\').next().filter(|s| !s.is_empty()) {
                    // Extract original-case child segment.
                    let orig_rest = if prefix.is_empty() {
                        orig_key.as_str()
                    } else {
                        &orig_key[prefix.len()..]
                    };
                    let orig_child = orig_rest.split('\\').next().unwrap_or(child_lower);
                    children
                        .entry(child_lower.to_string())
                        .or_insert_with(|| orig_child.to_string());
                }
            }
        }
        Ok(children.into_values().collect())
    }

    fn key_exists(&self, key_path: &str) -> io::Result<bool> {
        let norm = Self::normalize_key(key_path);
        if self.keys.contains_key(&norm) {
            return Ok(true);
        }
        let prefix = format!("{norm}\\");
        Ok(self.keys.keys().any(|k| k.starts_with(&prefix)))
    }

    fn delete_empty_key(&mut self, key_path: &str) -> io::Result<bool> {
        let norm = Self::normalize_key(key_path);
        let Some((_, values)) = self.keys.get(&norm) else {
            return Ok(false);
        };
        if !values.is_empty() {
            return Ok(false);
        }
        let prefix = format!("{norm}\\");
        if self.keys.keys().any(|k| k.starts_with(&prefix)) {
            return Ok(false);
        }
        self.keys.remove(&norm);
        Ok(true)
    }
}

// ---- High-level slot probing, install, uninstall, repair, reconcile ----

/// Requested APO slot selection policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SlotRequest {
    Auto,
    Explicit(ApoSlot),
}

/// Result of probing a capture endpoint for the safest APO slot.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SlotProbeResult {
    pub selected: ApoSlot,
    pub reason: String,
    pub vendor_clsid_present: bool,
    pub aec_conflict: bool,
}

/// Options controlling transactional APO installation onto one endpoint.
#[derive(Debug, Clone)]
pub struct InstallOptions {
    pub endpoint_id: String,
    pub slot_request: SlotRequest,
    pub want_aec: bool,
    pub disable_raw: bool,
    pub dll_path: Option<PathBuf>,
    pub register_com: bool,
}

/// Summary of an `install_endpoint_apo` operation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InstallOutcome {
    pub endpoint_id: String,
    pub slot: ApoSlot,
    pub clsid: String,
    pub aec_active: bool,
    pub promoted_vendor_clsid: Option<String>,
    pub raw_disabled: bool,
    pub probe_reason: String,
}

/// Summary of an `uninstall_all_from_journal` operation.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct UninstallReport {
    pub endpoints_processed: usize,
    pub clsids_removed: usize,
    pub com_keys_cleaned: usize,
    pub raw_restored: usize,
    pub preserved_third_party: Vec<String>,
    pub notes: Vec<String>,
}

/// Summary of a `repair_from_journal` operation.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RepairReport {
    pub endpoints_checked: usize,
    pub endpoints_repaired: usize,
    pub raw_re_disabled: usize,
    pub notes: Vec<String>,
}

/// Summary of a `reconcile_endpoint` / `reconcile_all` operation.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ReconcileReport {
    pub endpoints_checked: usize,
    pub actions_taken: Vec<String>,
    pub notes: Vec<String>,
}

fn collect_non_af_clsids(
    store: &dyn RegistryStore,
    fx_key: &str,
    slot: ApoSlot,
) -> Result<Vec<String>, String> {
    let mut clsids = Vec::new();
    let mut push_unique = |s: &str| {
        let trimmed = s.trim();
        if trimmed.is_empty() || is_null_clsid(trimmed) || is_audioforge_clsid(trimmed) {
            return;
        }
        if !clsids
            .iter()
            .any(|existing: &String| existing.eq_ignore_ascii_case(trimmed))
        {
            clsids.push(trimmed.to_string());
        }
    };

    if let Some(RegValue::Sz(single)) = store
        .read_value(fx_key, slot.single_value_name())
        .map_err(|e| format!("failed to read {}: {e}", slot.single_value_name()))?
    {
        push_unique(&single);
    }
    if let Some(RegValue::MultiSz(items)) = store
        .read_value(fx_key, slot.composite_value_name())
        .map_err(|e| format!("failed to read {}: {e}", slot.composite_value_name()))?
    {
        for item in items {
            push_unique(&item);
        }
    }
    Ok(clsids)
}

fn apo_registers_aec_interface(store: &dyn RegistryStore, clsid: &str) -> Result<bool, String> {
    let normalized = match normalize_guid(clsid) {
        Ok(g) => g,
        Err(_) => return Ok(false),
    };
    let apo_key = format!(r"{CLASSES_APO_ROOT}\{normalized}");
    if !store
        .key_exists(&apo_key)
        .map_err(|e| format!("failed to check APO key '{apo_key}': {e}"))?
    {
        return Ok(false);
    }
    let count = match store
        .read_value(&apo_key, "NumAPOInterfaces")
        .map_err(|e| format!("failed to read NumAPOInterfaces for '{normalized}': {e}"))?
    {
        Some(RegValue::Dword(n)) => n.min(64),
        _ => 16,
    };
    for idx in 0..count {
        let value_name = format!("APOInterface{idx}");
        if let Some(RegValue::Sz(iid)) = store
            .read_value(&apo_key, &value_name)
            .map_err(|e| format!("failed to read {value_name} for '{normalized}': {e}"))?
        {
            if iid
                .trim()
                .eq_ignore_ascii_case(IID_IAPO_ACOUSTIC_ECHO_CANCELLATION)
                || iid
                    .trim()
                    .eq_ignore_ascii_case(IID_IAPO_ACOUSTIC_ECHO_CANCELLATION2)
            {
                return Ok(true);
            }
        }
    }
    Ok(false)
}

fn slot_auto_probe_blocker(
    store: &dyn RegistryStore,
    fx_key: &str,
    slot: ApoSlot,
) -> Result<Option<String>, String> {
    match store
        .read_value(fx_key, slot.single_value_name())
        .map_err(|e| format!("failed to read {}: {e}", slot.single_value_name()))?
    {
        Some(RegValue::Sz(_)) | None => {}
        Some(other) => {
            return Ok(Some(format!(
                "{slot} single value has unexpected type {}",
                other.type_name()
            )));
        }
    }
    match store
        .read_value(fx_key, slot.composite_value_name())
        .map_err(|e| format!("failed to read {}: {e}", slot.composite_value_name()))?
    {
        Some(RegValue::MultiSz(_)) | None => {}
        Some(other) => {
            return Ok(Some(format!(
                "{slot} composite value has unexpected type {}",
                other.type_name()
            )));
        }
    }
    match store
        .read_value(fx_key, slot.processing_modes_value_name())
        .map_err(|e| format!("failed to read {}: {e}", slot.processing_modes_value_name()))?
    {
        Some(RegValue::MultiSz(modes)) if !modes.is_empty() => {
            let supports_standard = modes.iter().any(|m| {
                REQUIRED_STREAMING_MODES
                    .iter()
                    .any(|req| m.trim().eq_ignore_ascii_case(req))
            });
            if !supports_standard {
                return Ok(Some(format!(
                    "{slot} streaming modes do not include DEFAULT/SPEECH/COMMUNICATIONS"
                )));
            }
        }
        Some(RegValue::MultiSz(_)) | None => {}
        Some(other) => {
            return Ok(Some(format!(
                "{slot} streaming modes value has unexpected type {}",
                other.type_name()
            )));
        }
    }
    Ok(None)
}

/// Auto-probe the best capture APO slot (`MFX` for AEC3 when free of vendor
/// AEC conflict; otherwise `EFX -> SFX -> MFX`).
pub fn probe_best_slot(
    store: &dyn RegistryStore,
    endpoint_id: &str,
    want_aec: bool,
    request: SlotRequest,
) -> Result<SlotProbeResult, String> {
    let fx_key = endpoint_fx_properties_key(endpoint_id)?;
    let mfx_vendors = collect_non_af_clsids(store, &fx_key, ApoSlot::Mfx)?;
    let mut aec_conflict = false;
    for clsid in &mfx_vendors {
        if apo_registers_aec_interface(store, clsid)? {
            aec_conflict = true;
            break;
        }
    }

    if let SlotRequest::Explicit(slot) = request {
        let vendor_present = !collect_non_af_clsids(store, &fx_key, slot)?.is_empty();
        let reason = if slot == ApoSlot::Mfx && want_aec && aec_conflict {
            "explicit MFX selected, but vendor AEC detected (disabling AudioForge AEC interface)"
                .to_string()
        } else {
            format!("explicit slot override: {slot}")
        };
        return Ok(SlotProbeResult {
            selected: slot,
            reason,
            vendor_clsid_present: vendor_present,
            aec_conflict: slot == ApoSlot::Mfx && aec_conflict,
        });
    }

    if want_aec {
        if !aec_conflict && slot_auto_probe_blocker(store, &fx_key, ApoSlot::Mfx)?.is_none() {
            return Ok(SlotProbeResult {
                selected: ApoSlot::Mfx,
                reason: "AEC3 requested; MFX slot available without vendor AEC conflict"
                    .to_string(),
                vendor_clsid_present: !mfx_vendors.is_empty(),
                aec_conflict: false,
            });
        }
        // Fall back to EFX -> SFX when vendor AEC owns MFX or MFX is blocked.
        for fallback in [ApoSlot::Efx, ApoSlot::Sfx] {
            if slot_auto_probe_blocker(store, &fx_key, fallback)?.is_none() {
                let vendor_present = !collect_non_af_clsids(store, &fx_key, fallback)?.is_empty();
                let reason = if aec_conflict {
                    format!(
                        "vendor AEC occupies MFX; falling back to {fallback} without IApoAcousticEchoCancellation"
                    )
                } else {
                    format!("MFX slot blocked; falling back to {fallback}")
                };
                return Ok(SlotProbeResult {
                    selected: fallback,
                    reason,
                    vendor_clsid_present: vendor_present,
                    aec_conflict,
                });
            }
        }
        return Err(
            "no usable capture APO slot found for AEC fallback (EFX/SFX/MFX blocked)".to_string(),
        );
    }

    // Default non-AEC probe order: EFX -> SFX -> MFX.
    let mut reasons = Vec::new();
    for slot in ApoSlot::ALL_PROBE_ORDER {
        match slot_auto_probe_blocker(store, &fx_key, slot)? {
            None => {
                let vendor_present = !collect_non_af_clsids(store, &fx_key, slot)?.is_empty();
                let reason = if reasons.is_empty() {
                    format!("selected {slot} (default probe order EFX -> SFX -> MFX)")
                } else {
                    format!("selected {slot} after skipping: {}", reasons.join("; "))
                };
                return Ok(SlotProbeResult {
                    selected: slot,
                    reason,
                    vendor_clsid_present: vendor_present,
                    aec_conflict,
                });
            }
            Some(why) => reasons.push(why),
        }
    }

    Err(format!(
        "all capture APO slots blocked: {}",
        reasons.join("; ")
    ))
}

fn com_entries_for_clsid(
    dll_path: &str,
    clsid: &str,
    is_aec_mfx: bool,
) -> Vec<(String, String, RegValue)> {
    let friendly = if is_aec_mfx {
        "AudioForge Capture AEC3 MFX APO"
    } else {
        "AudioForge Capture APO"
    };
    let clsid_key = format!(r"{CLASSES_CLSID_ROOT}\{clsid}");
    let inproc_key = format!(r"{clsid_key}\InprocServer32");
    let apo_key = format!(r"{CLASSES_APO_ROOT}\{clsid}");

    let mut interfaces = vec![
        IID_IAUDIO_PROCESSING_OBJECT,
        IID_IAUDIO_PROCESSING_OBJECT_RT,
        IID_IAUDIO_PROCESSING_OBJECT_CONFIGURATION,
        IID_IAUDIO_SYSTEM_EFFECTS,
        IID_IAUDIO_SYSTEM_EFFECTS2,
        IID_IAUDIO_SYSTEM_EFFECTS3,
    ];
    if is_aec_mfx {
        interfaces.push(IID_IAPO_ACOUSTIC_ECHO_CANCELLATION);
        interfaces.push(IID_IAPO_AUXILIARY_INPUT_CONFIGURATION);
        interfaces.push(IID_IAPO_AUXILIARY_INPUT_RT);
    }

    let mut entries = vec![
        (clsid_key, String::new(), RegValue::Sz(friendly.to_string())),
        (
            inproc_key.clone(),
            String::new(),
            RegValue::Sz(dll_path.to_string()),
        ),
        (
            inproc_key,
            "ThreadingModel".to_string(),
            RegValue::Sz("Both".to_string()),
        ),
        (
            apo_key.clone(),
            "FriendlyName".to_string(),
            RegValue::Sz(friendly.to_string()),
        ),
        (
            apo_key.clone(),
            "Copyright".to_string(),
            RegValue::Sz("Copyright (c) AudioForge contributors".to_string()),
        ),
        (
            apo_key.clone(),
            "MajorVersion".to_string(),
            RegValue::Dword(audioforge_apo_ipc::abi::APO_VERSION_MAJOR),
        ),
        (
            apo_key.clone(),
            "MinorVersion".to_string(),
            RegValue::Dword(audioforge_apo_ipc::abi::APO_VERSION_MINOR),
        ),
        (
            apo_key.clone(),
            "Flags".to_string(),
            RegValue::Dword(APO_FLAG_DEFAULT_INPLACE),
        ),
        (
            apo_key.clone(),
            "MinInputConnections".to_string(),
            RegValue::Dword(1),
        ),
        (
            apo_key.clone(),
            "MaxInputConnections".to_string(),
            RegValue::Dword(1),
        ),
        (
            apo_key.clone(),
            "MinOutputConnections".to_string(),
            RegValue::Dword(1),
        ),
        (
            apo_key.clone(),
            "MaxOutputConnections".to_string(),
            RegValue::Dword(1),
        ),
        (
            apo_key.clone(),
            "MaxInstances".to_string(),
            RegValue::Dword(u32::MAX),
        ),
        (
            apo_key.clone(),
            "NumAPOInterfaces".to_string(),
            RegValue::Dword(interfaces.len() as u32),
        ),
    ];
    for (idx, iid) in interfaces.iter().enumerate() {
        entries.push((
            apo_key.clone(),
            format!("APOInterface{idx}"),
            RegValue::Sz((*iid).to_string()),
        ));
    }
    entries
}

fn push_unique_ci(list: &mut Vec<String>, item: &str) {
    let trimmed = item.trim();
    if trimmed.is_empty() {
        return;
    }
    if !list.iter().any(|x| x.eq_ignore_ascii_case(trimmed)) {
        list.push(trimmed.to_string());
    }
}

fn merge_required_modes(existing: Option<&RegValue>) -> Vec<String> {
    let mut modes = Vec::new();
    if let Some(RegValue::MultiSz(items)) = existing {
        for item in items {
            push_unique_ci(&mut modes, item);
        }
    }
    for required in REQUIRED_STREAMING_MODES {
        push_unique_ci(&mut modes, required);
    }
    modes
}

/// Snapshot and register AudioForge COM + `AudioProcessingObjects` keys.
/// Strictly requires `dll_path` to live at `%ProgramFiles%\AudioForge\apo\audioforge_apo.dll`.
pub fn register_com_classes(
    store: &mut dyn RegistryStore,
    journal: &mut RollbackJournal,
    journal_path: &Path,
    dll_path: &Path,
    include_aec_mfx: bool,
) -> Result<(), String> {
    let validated_dll = validate_program_files_binary(dll_path, "audioforge_apo.dll")?;
    let mut all_entries =
        com_entries_for_clsid(&validated_dll, AUDIOFORGE_CAPTURE_APO_CLSID, false);
    journal.add_installed_clsid(AUDIOFORGE_CAPTURE_APO_CLSID);
    if include_aec_mfx {
        all_entries.extend(com_entries_for_clsid(
            &validated_dll,
            AUDIOFORGE_AEC_MFX_APO_CLSID,
            true,
        ));
        journal.add_installed_clsid(AUDIOFORGE_AEC_MFX_APO_CLSID);
    }

    for (key, name, _) in &all_entries {
        let prior = store
            .read_value(key, name)
            .map_err(|e| format!("failed to snapshot '{key}\\{name}': {e}"))?;
        journal.record_prior_once(key, name, prior);
    }
    journal
        .save_atomic(journal_path)
        .map_err(|e| format!("failed to persist write-ahead journal: {e}"))?;

    for (key, name, value) in &all_entries {
        store
            .write_value(key, name, value)
            .map_err(|e| format!("failed to write COM value '{key}\\{name}': {e}"))?;
    }
    Ok(())
}

/// Transactionally install AudioForge onto a capture endpoint:
/// 1. Validates endpoint GUID and existence.
/// 2. Probes the best slot (`EFX -> SFX / MFX`, or `MFX` for conflict-free AEC3).
/// 3. Snapshots every value to be touched and atomically persists the rollback
///    journal BEFORE mutating HKLM.
/// 4. Promotes any single-string vendor `REG_SZ` into `PKEY_CompositeFX_*`
///    `REG_MULTI_SZ` preserving the vendor CLSID and deleting the shadowed
///    single-string entry.
/// 5. Ensures `DEFAULT`, `SPEECH`, and `COMMUNICATIONS` streaming modes exist
///    without dropping vendor modes.
/// 6. Optionally disables `PKEY_Devices_AudioDevice_RawProcessingSupported`
///    using the verified 12-byte `VT_BOOL` patcher.
pub fn install_endpoint_apo(
    store: &mut dyn RegistryStore,
    journal: &mut RollbackJournal,
    journal_path: &Path,
    options: &InstallOptions,
) -> Result<InstallOutcome, String> {
    let endpoint_id = normalize_guid(&options.endpoint_id)?;
    let root_key = endpoint_root_key(&endpoint_id)?;
    let fx_key = endpoint_fx_properties_key(&endpoint_id)?;
    let props_key = endpoint_properties_key(&endpoint_id)?;

    if !store
        .key_exists(&root_key)
        .map_err(|e| format!("failed to inspect endpoint '{endpoint_id}': {e}"))?
        && !store
            .key_exists(&fx_key)
            .map_err(|e| format!("failed to inspect FxProperties for '{endpoint_id}': {e}"))?
    {
        return Err(format!(
            "capture endpoint '{endpoint_id}' not found in registry"
        ));
    }

    let probe = probe_best_slot(store, &endpoint_id, options.want_aec, options.slot_request)?;
    let aec_active = options.want_aec && probe.selected == ApoSlot::Mfx && !probe.aec_conflict;
    let target_clsid = if aec_active {
        AUDIOFORGE_AEC_MFX_APO_CLSID
    } else {
        AUDIOFORGE_CAPTURE_APO_CLSID
    };

    let single_name = probe.selected.single_value_name();
    let composite_name = probe.selected.composite_value_name();
    let modes_name = probe.selected.processing_modes_value_name();

    // Validate COM DLL path BEFORE modifying journal or registry.
    let validated_dll = if options.register_com {
        let dll = options
            .dll_path
            .as_deref()
            .ok_or_else(|| "register_com requested without dll_path".to_string())?;
        Some(validate_program_files_binary(dll, "audioforge_apo.dll")?)
    } else {
        None
    };

    let prev_endpoint = journal
        .endpoints
        .iter()
        .find(|e| e.endpoint_id.eq_ignore_ascii_case(&endpoint_id))
        .cloned();

    // Snapshot all prior values before any write.
    let prior_single = store
        .read_value(&fx_key, single_name)
        .map_err(|e| format!("failed to read {single_name}: {e}"))?;
    let prior_composite = store
        .read_value(&fx_key, composite_name)
        .map_err(|e| format!("failed to read {composite_name}: {e}"))?;
    let prior_modes = store
        .read_value(&fx_key, modes_name)
        .map_err(|e| format!("failed to read {modes_name}: {e}"))?;
    let prior_raw = if options.disable_raw {
        store
            .read_value(
                &props_key,
                PKEY_DEVICES_AUDIO_DEVICE_RAW_PROCESSING_SUPPORTED,
            )
            .map_err(|e| format!("failed to read RawProcessingSupported: {e}"))?
    } else {
        None
    };

    // Validate RAW blob (if present) before writing journal or registry.
    let patched_raw = match (&prior_raw, options.disable_raw) {
        (Some(RegValue::Binary(bytes)), true) => {
            Some(set_raw_processing_enabled(bytes, false)?.to_vec())
        }
        (Some(other), true) => {
            return Err(format!(
                "RawProcessingSupported has unexpected type {}",
                other.type_name()
            ));
        }
        _ => None,
    };

    // Validate COM entries and snapshot priors.
    let com_entries = if let Some(ref dll_str) = validated_dll {
        let mut entries = com_entries_for_clsid(dll_str, AUDIOFORGE_CAPTURE_APO_CLSID, false);
        if aec_active {
            entries.extend(com_entries_for_clsid(
                dll_str,
                AUDIOFORGE_AEC_MFX_APO_CLSID,
                true,
            ));
        }
        entries
    } else {
        Vec::new()
    };

    for (key, name, _) in &com_entries {
        let prior = store
            .read_value(key, name)
            .map_err(|e| format!("failed to snapshot '{key}\\{name}': {e}"))?;
        journal.record_prior_once(key, name, prior);
    }

    if let Some(ref prev) = prev_endpoint {
        if prev.slot != probe.selected {
            let prev_single = store
                .read_value(&fx_key, prev.slot.single_value_name())
                .map_err(|e| format!("failed to read {}: {e}", prev.slot.single_value_name()))?;
            let prev_composite = store
                .read_value(&fx_key, prev.slot.composite_value_name())
                .map_err(|e| format!("failed to read {}: {e}", prev.slot.composite_value_name()))?;
            let prev_modes = store
                .read_value(&fx_key, prev.slot.processing_modes_value_name())
                .map_err(|e| {
                    format!(
                        "failed to read {}: {e}",
                        prev.slot.processing_modes_value_name()
                    )
                })?;
            journal.record_prior_once(&fx_key, prev.slot.single_value_name(), prev_single);
            journal.record_prior_once(&fx_key, prev.slot.composite_value_name(), prev_composite);
            journal.record_prior_once(&fx_key, prev.slot.processing_modes_value_name(), prev_modes);
        }
    }

    journal.record_prior_once(&fx_key, single_name, prior_single.clone());
    journal.record_prior_once(&fx_key, composite_name, prior_composite.clone());
    journal.record_prior_once(&fx_key, modes_name, prior_modes.clone());
    if options.disable_raw && prior_raw.is_some() {
        journal.record_prior_once(
            &props_key,
            PKEY_DEVICES_AUDIO_DEVICE_RAW_PROCESSING_SUPPORTED,
            prior_raw.clone(),
        );
    }

    if options.register_com {
        journal.add_installed_clsid(AUDIOFORGE_CAPTURE_APO_CLSID);
    }
    journal.add_installed_clsid(target_clsid);
    journal.upsert_endpoint(EndpointRecord {
        endpoint_id: endpoint_id.clone(),
        slot: probe.selected,
        installed_clsid: target_clsid.to_string(),
        aec_enabled: aec_active,
        raw_disabled: patched_raw.is_some(),
    });

    // Write-ahead persistence MUST succeed before any HKLM mutation.
    journal
        .save_atomic(journal_path)
        .map_err(|e| format!("failed to persist write-ahead journal: {e}"))?;

    // Apply COM registration (if requested).
    for (key, name, value) in &com_entries {
        store
            .write_value(key, name, value)
            .map_err(|e| format!("failed to write COM value '{key}\\{name}': {e}"))?;
    }

    // Remove AudioForge from the previous slot when migrating the same endpoint
    // across slots (e.g. EFX -> MFX) so stale registrations are never left behind.
    if let Some(ref prev) = prev_endpoint {
        if prev.slot != probe.selected {
            let _ = remove_af_from_slot(
                store,
                journal,
                &journal.installed_clsids,
                &endpoint_id,
                &fx_key,
                prev.slot,
            )?;
        }
    }

    let replacing_clsid_same_slot = prev_endpoint.as_ref().is_some_and(|prev| {
        prev.slot == probe.selected && !prev.installed_clsid.eq_ignore_ascii_case(target_clsid)
    });

    // Build updated composite REG_MULTI_SZ preserving vendor order.
    let mut composite = Vec::new();
    let mut promoted_vendor_clsid = None;
    if let Some(RegValue::Sz(vendor)) = &prior_single {
        let trimmed = vendor.trim();
        let skip_replaced_af =
            replacing_clsid_same_slot && is_tracked_af_clsid(trimmed, &journal.installed_clsids);
        if !trimmed.is_empty() && !is_null_clsid(trimmed) && !skip_replaced_af {
            if !is_audioforge_clsid(trimmed) {
                promoted_vendor_clsid = Some(trimmed.to_string());
            }
            push_unique_ci(&mut composite, trimmed);
        }
    }
    if let Some(RegValue::MultiSz(existing)) = &prior_composite {
        for item in existing {
            if replacing_clsid_same_slot && is_tracked_af_clsid(item, &journal.installed_clsids) {
                continue;
            }
            push_unique_ci(&mut composite, item);
        }
    }
    push_unique_ci(&mut composite, target_clsid);

    store
        .write_value(&fx_key, composite_name, &RegValue::MultiSz(composite))
        .map_err(|e| format!("failed to write {composite_name}: {e}"))?;

    // Remove shadowed single-string PKEY_FX_* only after composite write succeeded.
    if prior_single.is_some() {
        store
            .delete_value(&fx_key, single_name)
            .map_err(|e| format!("failed to delete shadowed {single_name}: {e}"))?;
    }

    // Ensure DEFAULT, SPEECH, COMMUNICATIONS modes exist without dropping vendor modes.
    let modes = merge_required_modes(prior_modes.as_ref());
    store
        .write_value(&fx_key, modes_name, &RegValue::MultiSz(modes))
        .map_err(|e| format!("failed to write {modes_name}: {e}"))?;

    // Patch RawProcessingSupported if requested and present.
    let raw_disabled = if let Some(bytes) = patched_raw {
        store
            .write_value(
                &props_key,
                PKEY_DEVICES_AUDIO_DEVICE_RAW_PROCESSING_SUPPORTED,
                &RegValue::Binary(bytes),
            )
            .map_err(|e| format!("failed to write RawProcessingSupported: {e}"))?;
        true
    } else {
        false
    };

    Ok(InstallOutcome {
        endpoint_id,
        slot: probe.selected,
        clsid: target_clsid.to_string(),
        aec_active,
        promoted_vendor_clsid,
        raw_disabled,
        probe_reason: probe.reason,
    })
}

fn normalize_strict_guid(value: &str) -> Result<String, String> {
    let trimmed = value.trim();
    if trimmed.len() != 38 || !trimmed.starts_with('{') || !trimmed.ends_with('}') {
        return Err(format!("expected braced GUID, got '{value}'"));
    }
    normalize_guid(trimmed)
}

/// Strictly validate that a journal entry targets only allowlisted AudioForge
/// HKLM locations:
/// - An MMDevice capture endpoint `FxProperties` key (validated GUID),
/// - An MMDevice capture endpoint `Properties` key solely for
///   `PKEY_Devices_AudioDevice_RawProcessingSupported`, or
/// - AudioForge's own two CLSIDs under `SOFTWARE\Classes\CLSID\{CLSID}` /
///   `...\InprocServer32` or
///   `SOFTWARE\Classes\AudioEngine\AudioProcessingObjects\{CLSID}`.
pub fn validate_restorable_journal_entry(entry: &JournalEntry) -> Result<(), String> {
    let raw = entry.key_path.as_str();
    if raw.is_empty()
        || raw.contains('\0')
        || raw.contains('/')
        || raw.starts_with('\\')
        || raw.ends_with('\\')
    {
        return Err(format!("invalid journal registry key path '{raw}'"));
    }

    let segs: Vec<&str> = raw.split('\\').collect();
    if segs.iter().any(|s| s.is_empty() || *s == "." || *s == "..") {
        return Err(format!(
            "journal registry key path contains invalid segment '{raw}'"
        ));
    }

    // (a) SOFTWARE\Microsoft\Windows\CurrentVersion\MMDevices\Audio\Capture\{GUID}\FxProperties
    //     (or ...\Properties strictly for RawProcessingSupported).
    if segs.len() == 9
        && segs[0].eq_ignore_ascii_case("SOFTWARE")
        && segs[1].eq_ignore_ascii_case("Microsoft")
        && segs[2].eq_ignore_ascii_case("Windows")
        && segs[3].eq_ignore_ascii_case("CurrentVersion")
        && segs[4].eq_ignore_ascii_case("MMDevices")
        && segs[5].eq_ignore_ascii_case("Audio")
        && segs[6].eq_ignore_ascii_case("Capture")
        && normalize_strict_guid(segs[7]).is_ok()
    {
        if segs[8].eq_ignore_ascii_case("FxProperties") {
            return Ok(());
        }
        if segs[8].eq_ignore_ascii_case("Properties")
            && entry
                .value_name
                .eq_ignore_ascii_case(PKEY_DEVICES_AUDIO_DEVICE_RAW_PROCESSING_SUPPORTED)
        {
            return Ok(());
        }
        return Err(format!(
            "disallowed endpoint property path/value '{raw}' ('{}')",
            entry.value_name
        ));
    }

    // (b) AudioForge's own two CLSIDs under CLASSES_CLSID_ROOT or CLASSES_APO_ROOT.
    if segs.len() == 4
        && segs[0].eq_ignore_ascii_case("SOFTWARE")
        && segs[1].eq_ignore_ascii_case("Classes")
        && segs[2].eq_ignore_ascii_case("CLSID")
        && normalize_strict_guid(segs[3]).is_ok()
        && is_audioforge_clsid(segs[3])
    {
        return Ok(());
    }

    if segs.len() == 5
        && segs[0].eq_ignore_ascii_case("SOFTWARE")
        && segs[1].eq_ignore_ascii_case("Classes")
        && segs[2].eq_ignore_ascii_case("CLSID")
        && normalize_strict_guid(segs[3]).is_ok()
        && is_audioforge_clsid(segs[3])
        && segs[4].eq_ignore_ascii_case("InprocServer32")
    {
        return Ok(());
    }

    if segs.len() == 5
        && segs[0].eq_ignore_ascii_case("SOFTWARE")
        && segs[1].eq_ignore_ascii_case("Classes")
        && segs[2].eq_ignore_ascii_case("AudioEngine")
        && segs[3].eq_ignore_ascii_case("AudioProcessingObjects")
        && normalize_strict_guid(segs[4]).is_ok()
        && is_audioforge_clsid(segs[4])
    {
        return Ok(());
    }

    Err(format!("disallowed journal registry key path '{raw}'"))
}

fn is_tracked_af_clsid(clsid: &str, all_af_clsids: &[String]) -> bool {
    is_audioforge_clsid(clsid)
        || all_af_clsids
            .iter()
            .any(|af| af.eq_ignore_ascii_case(clsid.trim()))
}

struct SlotRemovalStats {
    clsids_removed: usize,
    preserved_third_party: Vec<String>,
    notes: Vec<String>,
}

fn remove_af_from_slot(
    store: &mut dyn RegistryStore,
    journal: &RollbackJournal,
    tracked_af_clsids: &[String],
    endpoint_id: &str,
    fx_key: &str,
    slot: ApoSlot,
) -> Result<SlotRemovalStats, String> {
    let mut stats = SlotRemovalStats {
        clsids_removed: 0,
        preserved_third_party: Vec::new(),
        notes: Vec::new(),
    };
    let single_name = slot.single_value_name();
    let composite_name = slot.composite_value_name();
    let modes_name = slot.processing_modes_value_name();

    let prior_single = journal
        .find_prior(fx_key, single_name)
        .and_then(|v| v.as_ref());
    let prior_composite = journal
        .find_prior(fx_key, composite_name)
        .and_then(|v| v.as_ref());
    let prior_modes = journal
        .find_prior(fx_key, modes_name)
        .and_then(|v| v.as_ref());

    let current_composite = store
        .read_value(fx_key, composite_name)
        .map_err(|e| format!("failed to read {composite_name} for '{endpoint_id}': {e}"))?;

    let mut others_remain = false;
    let mut restored_single = false;

    match current_composite {
        Some(RegValue::MultiSz(items)) => {
            let mut remaining = Vec::new();
            for item in items {
                if is_tracked_af_clsid(&item, tracked_af_clsids) {
                    stats.clsids_removed += 1;
                } else {
                    push_unique_ci(&mut remaining, &item);
                }
            }

            if remaining.is_empty() {
                store
                    .delete_value(fx_key, composite_name)
                    .map_err(|e| format!("failed to delete {composite_name}: {e}"))?;
                if let Some(RegValue::Sz(orig_vendor)) = prior_single {
                    if !is_tracked_af_clsid(orig_vendor, tracked_af_clsids) {
                        match normalize_strict_guid(orig_vendor) {
                            Ok(valid_guid) => {
                                store
                                    .write_value(fx_key, single_name, &RegValue::Sz(valid_guid))
                                    .map_err(|e| format!("failed to restore {single_name}: {e}"))?;
                                restored_single = true;
                            }
                            Err(_) => {
                                stats.notes.push(format!(
                                    "skipped restoring malformed {single_name} GUID '{orig_vendor}' on {endpoint_id}"
                                ));
                            }
                        }
                    }
                }
            } else if remaining.len() == 1
                && prior_composite.is_none()
                && matches!(
                    prior_single,
                    Some(RegValue::Sz(orig)) if orig.eq_ignore_ascii_case(&remaining[0])
                )
            {
                // Clean demotion back to the exact original vendor REG_SZ.
                match normalize_strict_guid(&remaining[0]) {
                    Ok(orig_vendor) => {
                        store
                            .write_value(fx_key, single_name, &RegValue::Sz(orig_vendor))
                            .map_err(|e| format!("failed to demote {single_name}: {e}"))?;
                        store
                            .delete_value(fx_key, composite_name)
                            .map_err(|e| format!("failed to delete {composite_name}: {e}"))?;
                        restored_single = true;
                    }
                    Err(_) => {
                        stats.notes.push(format!(
                            "skipped demoting malformed {single_name} GUID '{}' on {endpoint_id}",
                            remaining[0]
                        ));
                    }
                }
            } else {
                // Third-party or additional vendor CLSIDs exist: keep composite intact!
                others_remain = true;
                for third in &remaining {
                    stats.preserved_third_party.push(third.clone());
                }
                store
                    .write_value(fx_key, composite_name, &RegValue::MultiSz(remaining))
                    .map_err(|e| format!("failed to update {composite_name}: {e}"))?;
            }
        }
        Some(other) => {
            stats.notes.push(format!(
                "skipped unexpected {composite_name} type {} on {endpoint_id}",
                other.type_name()
            ));
        }
        None => {
            // Also handle edge case where AudioForge ended up in single REG_SZ.
            if let Some(RegValue::Sz(cur_single)) = store
                .read_value(fx_key, single_name)
                .map_err(|e| format!("failed to read {single_name}: {e}"))?
            {
                if is_tracked_af_clsid(&cur_single, tracked_af_clsids) {
                    store
                        .delete_value(fx_key, single_name)
                        .map_err(|e| format!("failed to delete {single_name}: {e}"))?;
                    stats.clsids_removed += 1;
                } else {
                    others_remain = true;
                }
            }
        }
    }

    // Only restore/remove processing modes when no other APOs remain on the slot.
    if !others_remain && !restored_single {
        if let Some(prior_m) = prior_modes {
            match prior_m {
                RegValue::MultiSz(items) => {
                    let mut valid_modes = Vec::with_capacity(items.len());
                    for item in items {
                        match normalize_strict_guid(item) {
                            Ok(guid) => push_unique_ci(&mut valid_modes, &guid),
                            Err(_) => stats.notes.push(format!(
                                "skipped malformed mode GUID '{item}' in {modes_name} on {endpoint_id}"
                            )),
                        }
                    }
                    if valid_modes.is_empty() {
                        store
                            .delete_value(fx_key, modes_name)
                            .map_err(|e| format!("failed to delete {modes_name}: {e}"))?;
                    } else {
                        store
                            .write_value(fx_key, modes_name, &RegValue::MultiSz(valid_modes))
                            .map_err(|e| format!("failed to restore {modes_name}: {e}"))?;
                    }
                }
                RegValue::Sz(item) => match normalize_strict_guid(item) {
                    Ok(guid) => {
                        store
                            .write_value(fx_key, modes_name, &RegValue::Sz(guid))
                            .map_err(|e| format!("failed to restore {modes_name}: {e}"))?;
                    }
                    Err(_) => stats.notes.push(format!(
                        "skipped malformed mode GUID '{item}' in {modes_name} on {endpoint_id}"
                    )),
                },
                other => {
                    stats.notes.push(format!(
                        "skipped unexpected prior {modes_name} type {} on {endpoint_id}",
                        other.type_name()
                    ));
                }
            }
        } else if journal.find_prior(fx_key, modes_name).is_some() {
            store
                .delete_value(fx_key, modes_name)
                .map_err(|e| format!("failed to delete {modes_name}: {e}"))?;
        }
    }

    Ok(stats)
}

/// Clean-room third-party-safe uninstall across all endpoints and COM keys
/// recorded in `journal`.
///
/// Never blindly overwrites a composite `REG_MULTI_SZ` with a stale snapshot:
/// removes only AudioForge CLSID(s), demotes back to `REG_SZ` only when the
/// journal recorded an original `REG_SZ` AND the sole remaining CLSID matches
/// it, and preserves any third-party CLSIDs added after install.
pub fn uninstall_all_from_journal(
    store: &mut dyn RegistryStore,
    journal: &RollbackJournal,
) -> Result<UninstallReport, String> {
    // Validate every journal entry before touching HKLM.
    for entry in &journal.entries {
        validate_restorable_journal_entry(entry)?;
    }

    // Only trust AudioForge's own two CLSIDs during uninstall cleanup.
    let mut allowed_clsids = Vec::new();
    for clsid in &journal.installed_clsids {
        if let Ok(normalized) = normalize_strict_guid(clsid) {
            if is_audioforge_clsid(&normalized)
                && !allowed_clsids
                    .iter()
                    .any(|existing: &String| existing.eq_ignore_ascii_case(&normalized))
            {
                allowed_clsids.push(normalized);
            }
        }
    }

    let mut report = UninstallReport::default();

    for ep in &journal.endpoints {
        report.endpoints_processed += 1;
        let fx_key = endpoint_fx_properties_key(&ep.endpoint_id)?;
        let props_key = endpoint_properties_key(&ep.endpoint_id)?;

        let stats = remove_af_from_slot(
            store,
            journal,
            &allowed_clsids,
            &ep.endpoint_id,
            &fx_key,
            ep.slot,
        )?;
        report.clsids_removed += stats.clsids_removed;
        report
            .preserved_third_party
            .extend(stats.preserved_third_party);
        report.notes.extend(stats.notes);

        // Restore RawProcessingSupported only if its non-bool header still matches.
        if ep.raw_disabled {
            let cur_raw = store
                .read_value(
                    &props_key,
                    PKEY_DEVICES_AUDIO_DEVICE_RAW_PROCESSING_SUPPORTED,
                )
                .map_err(|e| format!("failed to read RawProcessingSupported: {e}"))?;
            let prior_raw = journal
                .find_prior(
                    &props_key,
                    PKEY_DEVICES_AUDIO_DEVICE_RAW_PROCESSING_SUPPORTED,
                )
                .and_then(|v| v.as_ref());
            if let (Some(RegValue::Binary(cur_bytes)), Some(RegValue::Binary(prior_bytes))) =
                (cur_raw, prior_raw)
            {
                if raw_header_matches(&cur_bytes, prior_bytes) {
                    store
                        .write_value(
                            &props_key,
                            PKEY_DEVICES_AUDIO_DEVICE_RAW_PROCESSING_SUPPORTED,
                            &RegValue::Binary(prior_bytes.clone()),
                        )
                        .map_err(|e| format!("failed to restore RawProcessingSupported: {e}"))?;
                    report.raw_restored += 1;
                } else {
                    report.notes.push(format!(
                        "skipped RawProcessingSupported restore on {}: header mismatch",
                        ep.endpoint_id
                    ));
                }
            }
        }
    }

    // Clean up AudioForge COM / AudioProcessingObjects registration keys.
    // Only AudioForge's own two CLSIDs are permitted, and values are ALWAYS
    // deleted rather than restoring arbitrary InprocServer32 paths from JSON.
    for normalized in &allowed_clsids {
        let clsid_key = format!(r"{CLASSES_CLSID_ROOT}\{normalized}");
        let inproc_key = format!(r"{clsid_key}\InprocServer32");
        let apo_key = format!(r"{CLASSES_APO_ROOT}\{normalized}");

        for entry in &journal.entries {
            let in_our_com = entry.key_path.eq_ignore_ascii_case(&clsid_key)
                || entry.key_path.eq_ignore_ascii_case(&inproc_key)
                || entry.key_path.eq_ignore_ascii_case(&apo_key);
            if !in_our_com {
                continue;
            }
            if store
                .delete_value(&entry.key_path, &entry.value_name)
                .map_err(|e| format!("failed to delete COM value: {e}"))?
            {
                report.com_keys_cleaned += 1;
            }
        }

        // Remove empty leaf keys bottom-up.
        for key in [&inproc_key, &clsid_key, &apo_key] {
            let _ = store.delete_empty_key(key);
        }
    }

    Ok(report)
}

/// Self-heal registered endpoints from the rollback journal (e.g. after USB mic
/// replug or driver update wipes `FxProperties`), preserving third-party edits.
pub fn repair_from_journal(
    store: &mut dyn RegistryStore,
    journal: &mut RollbackJournal,
    journal_path: &Path,
) -> Result<RepairReport, String> {
    let mut report = RepairReport::default();
    let mut journal_dirty = false;

    let endpoints = journal.endpoints.clone();
    for ep in endpoints {
        report.endpoints_checked += 1;
        let fx_key = endpoint_fx_properties_key(&ep.endpoint_id)?;
        let props_key = endpoint_properties_key(&ep.endpoint_id)?;
        if !store
            .key_exists(&endpoint_root_key(&ep.endpoint_id)?)
            .map_err(|e| format!("failed to check endpoint '{}': {e}", ep.endpoint_id))?
            && !store
                .key_exists(&fx_key)
                .map_err(|e| format!("failed to check FxProperties '{}': {e}", ep.endpoint_id))?
        {
            report.notes.push(format!(
                "endpoint {} currently absent; skipped",
                ep.endpoint_id
            ));
            continue;
        }

        let single_name = ep.slot.single_value_name();
        let composite_name = ep.slot.composite_value_name();
        let modes_name = ep.slot.processing_modes_value_name();

        let cur_single = store
            .read_value(&fx_key, single_name)
            .map_err(|e| format!("failed to read {single_name}: {e}"))?;
        let cur_composite = store
            .read_value(&fx_key, composite_name)
            .map_err(|e| format!("failed to read {composite_name}: {e}"))?;
        let cur_modes = store
            .read_value(&fx_key, modes_name)
            .map_err(|e| format!("failed to read {modes_name}: {e}"))?;

        let mut list = Vec::new();
        let mut needs_write = false;

        if let Some(RegValue::Sz(vendor)) = &cur_single {
            let trimmed = vendor.trim();
            if !trimmed.is_empty() && !is_null_clsid(trimmed) {
                push_unique_ci(&mut list, trimmed);
                needs_write = true;
            }
        }
        if let Some(RegValue::MultiSz(existing)) = &cur_composite {
            for item in existing {
                let prev_len = list.len();
                push_unique_ci(&mut list, item);
                if list.len() == prev_len {
                    needs_write = true; // deduplicated
                }
            }
        }
        if !list
            .iter()
            .any(|c| c.eq_ignore_ascii_case(&ep.installed_clsid))
        {
            push_unique_ci(&mut list, &ep.installed_clsid);
            needs_write = true;
        }

        let merged_modes = merge_required_modes(cur_modes.as_ref());
        let modes_need_write = match &cur_modes {
            Some(RegValue::MultiSz(existing)) => existing.len() != merged_modes.len(),
            _ => true,
        };

        if needs_write || modes_need_write {
            journal.record_prior_once(&fx_key, single_name, cur_single.clone());
            journal.record_prior_once(&fx_key, composite_name, cur_composite.clone());
            journal.record_prior_once(&fx_key, modes_name, cur_modes.clone());
            journal_dirty = true;
            journal
                .save_atomic(journal_path)
                .map_err(|e| format!("failed to save journal before repair: {e}"))?;
        }

        if needs_write {
            store
                .write_value(&fx_key, composite_name, &RegValue::MultiSz(list))
                .map_err(|e| format!("failed to repair {composite_name}: {e}"))?;
            if cur_single.is_some() {
                store
                    .delete_value(&fx_key, single_name)
                    .map_err(|e| format!("failed to remove shadowed {single_name}: {e}"))?;
            }
            report.endpoints_repaired += 1;
        }

        if modes_need_write {
            store
                .write_value(&fx_key, modes_name, &RegValue::MultiSz(merged_modes))
                .map_err(|e| format!("failed to repair {modes_name}: {e}"))?;
        }

        if ep.raw_disabled {
            if let Some(RegValue::Binary(bytes)) = store
                .read_value(
                    &props_key,
                    PKEY_DEVICES_AUDIO_DEVICE_RAW_PROCESSING_SUPPORTED,
                )
                .map_err(|e| format!("failed to read RawProcessingSupported: {e}"))?
            {
                if is_raw_processing_enabled(&bytes) == Ok(true) {
                    let patched = set_raw_processing_enabled(&bytes, false)?;
                    journal.record_prior_once(
                        &props_key,
                        PKEY_DEVICES_AUDIO_DEVICE_RAW_PROCESSING_SUPPORTED,
                        Some(RegValue::Binary(bytes)),
                    );
                    journal
                        .save_atomic(journal_path)
                        .map_err(|e| format!("failed to save journal before RAW repair: {e}"))?;
                    journal_dirty = false;
                    store
                        .write_value(
                            &props_key,
                            PKEY_DEVICES_AUDIO_DEVICE_RAW_PROCESSING_SUPPORTED,
                            &RegValue::Binary(patched.to_vec()),
                        )
                        .map_err(|e| format!("failed to re-disable RawProcessingSupported: {e}"))?;
                    report.raw_re_disabled += 1;
                }
            }
        }
    }

    if journal_dirty {
        journal
            .save_atomic(journal_path)
            .map_err(|e| format!("failed to persist repaired journal: {e}"))?;
    }

    Ok(report)
}

/// Reconcile a single endpoint (or all endpoints in the journal) without
/// disturbing third-party APO registrations.
pub fn reconcile_endpoint(
    store: &mut dyn RegistryStore,
    journal: &mut RollbackJournal,
    journal_path: &Path,
    endpoint_id: &str,
) -> Result<ReconcileReport, String> {
    let normalized = normalize_guid(endpoint_id)?;
    let mut report = ReconcileReport::default();
    let Some(ep) = journal
        .endpoints
        .iter()
        .find(|e| e.endpoint_id.eq_ignore_ascii_case(&normalized))
        .cloned()
    else {
        report
            .notes
            .push(format!("endpoint {normalized} not tracked in journal"));
        return Ok(report);
    };

    report.endpoints_checked = 1;
    let fx_key = endpoint_fx_properties_key(&ep.endpoint_id)?;
    let single_name = ep.slot.single_value_name();
    let composite_name = ep.slot.composite_value_name();

    let cur_single = store
        .read_value(&fx_key, single_name)
        .map_err(|e| format!("failed to read {single_name}: {e}"))?;
    let cur_composite = store
        .read_value(&fx_key, composite_name)
        .map_err(|e| format!("failed to read {composite_name}: {e}"))?;

    let mut list = Vec::new();
    let mut changed = false;

    if let Some(RegValue::Sz(vendor)) = &cur_single {
        let trimmed = vendor.trim();
        if !trimmed.is_empty() && !is_null_clsid(trimmed) {
            push_unique_ci(&mut list, trimmed);
            changed = true;
            report.actions_taken.push(format!(
                "promoted shadowed {single_name} into {composite_name}"
            ));
        }
    }
    if let Some(RegValue::MultiSz(existing)) = &cur_composite {
        for item in existing {
            let before = list.len();
            push_unique_ci(&mut list, item);
            if list.len() == before {
                changed = true;
                report
                    .actions_taken
                    .push(format!("deduplicated {item} in {composite_name}"));
            }
        }
    }
    if !list
        .iter()
        .any(|c| c.eq_ignore_ascii_case(&ep.installed_clsid))
    {
        push_unique_ci(&mut list, &ep.installed_clsid);
        changed = true;
        report.actions_taken.push(format!(
            "re-added {} to {composite_name}",
            ep.installed_clsid
        ));
    }

    if changed {
        journal.record_prior_once(&fx_key, single_name, cur_single.clone());
        journal.record_prior_once(&fx_key, composite_name, cur_composite.clone());
        journal
            .save_atomic(journal_path)
            .map_err(|e| format!("failed to persist journal during reconcile: {e}"))?;
        store
            .write_value(&fx_key, composite_name, &RegValue::MultiSz(list))
            .map_err(|e| format!("failed to reconcile {composite_name}: {e}"))?;
        if cur_single.is_some() {
            store
                .delete_value(&fx_key, single_name)
                .map_err(|e| format!("failed to delete shadowed {single_name}: {e}"))?;
        }
    }

    // Also ensure streaming modes and RAW flag match recorded intent for this endpoint only.
    let modes_name = ep.slot.processing_modes_value_name();
    let cur_modes = store
        .read_value(&fx_key, modes_name)
        .map_err(|e| format!("failed to read {modes_name}: {e}"))?;
    let merged_modes = merge_required_modes(cur_modes.as_ref());
    let modes_need_write = match &cur_modes {
        Some(RegValue::MultiSz(existing)) => existing.len() != merged_modes.len(),
        _ => true,
    };
    if modes_need_write {
        journal.record_prior_once(&fx_key, modes_name, cur_modes);
        journal
            .save_atomic(journal_path)
            .map_err(|e| format!("failed to persist journal during mode reconcile: {e}"))?;
        store
            .write_value(&fx_key, modes_name, &RegValue::MultiSz(merged_modes))
            .map_err(|e| format!("failed to reconcile {modes_name}: {e}"))?;
        report
            .actions_taken
            .push(format!("restored required streaming modes in {modes_name}"));
    }

    if ep.raw_disabled {
        let props_key = endpoint_properties_key(&ep.endpoint_id)?;
        if let Some(RegValue::Binary(bytes)) = store
            .read_value(
                &props_key,
                PKEY_DEVICES_AUDIO_DEVICE_RAW_PROCESSING_SUPPORTED,
            )
            .map_err(|e| format!("failed to read RawProcessingSupported: {e}"))?
        {
            if is_raw_processing_enabled(&bytes) == Ok(true) {
                let patched = set_raw_processing_enabled(&bytes, false)?;
                journal.record_prior_once(
                    &props_key,
                    PKEY_DEVICES_AUDIO_DEVICE_RAW_PROCESSING_SUPPORTED,
                    Some(RegValue::Binary(bytes)),
                );
                journal
                    .save_atomic(journal_path)
                    .map_err(|e| format!("failed to persist journal before RAW reconcile: {e}"))?;
                store
                    .write_value(
                        &props_key,
                        PKEY_DEVICES_AUDIO_DEVICE_RAW_PROCESSING_SUPPORTED,
                        &RegValue::Binary(patched.to_vec()),
                    )
                    .map_err(|e| format!("failed to re-disable RawProcessingSupported: {e}"))?;
                report
                    .actions_taken
                    .push("re-disabled RawProcessingSupported".to_string());
            }
        }
    }
    Ok(report)
}

/// Explicitly toggle `PKEY_Devices_AudioDevice_RawProcessingSupported` on one
/// endpoint with write-ahead journaling.
pub fn set_endpoint_raw_bypass(
    store: &mut dyn RegistryStore,
    journal: &mut RollbackJournal,
    journal_path: &Path,
    endpoint_id: &str,
    enabled: bool,
) -> Result<(), String> {
    let id = normalize_guid(endpoint_id)?;
    let props_key = endpoint_properties_key(&id)?;
    let current = store
        .read_value(
            &props_key,
            PKEY_DEVICES_AUDIO_DEVICE_RAW_PROCESSING_SUPPORTED,
        )
        .map_err(|e| format!("failed to read RawProcessingSupported: {e}"))?
        .ok_or_else(|| format!("RawProcessingSupported property not present on endpoint '{id}'"))?;
    let RegValue::Binary(bytes) = current else {
        return Err("RawProcessingSupported is not REG_BINARY".to_string());
    };
    let patched = set_raw_processing_enabled(&bytes, enabled)?;

    journal.record_prior_once(
        &props_key,
        PKEY_DEVICES_AUDIO_DEVICE_RAW_PROCESSING_SUPPORTED,
        Some(RegValue::Binary(bytes)),
    );
    if let Some(ep) = journal
        .endpoints
        .iter_mut()
        .find(|e| e.endpoint_id.eq_ignore_ascii_case(&id))
    {
        ep.raw_disabled = !enabled;
    }
    journal
        .save_atomic(journal_path)
        .map_err(|e| format!("failed to persist write-ahead journal: {e}"))?;

    store
        .write_value(
            &props_key,
            PKEY_DEVICES_AUDIO_DEVICE_RAW_PROCESSING_SUPPORTED,
            &RegValue::Binary(patched.to_vec()),
        )
        .map_err(|e| format!("failed to update RawProcessingSupported: {e}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::clsid::{
        AUDIO_SIGNALPROCESSINGMODE_COMMUNICATIONS, AUDIO_SIGNALPROCESSINGMODE_DEFAULT,
        AUDIO_SIGNALPROCESSINGMODE_RAW, AUDIO_SIGNALPROCESSINGMODE_SPEECH,
    };
    use crate::raw_policy::canonical_raw_processing_blob;
    use crate::tasks::CANONICAL_APO_DLL;

    const EP1: &str = "{11111111-2222-3333-4444-555555555555}";
    const VENDOR_CLSID: &str = "{AAAAAAAA-1111-2222-3333-444444444444}";
    const THIRD_PARTY_CLSID: &str = "{BBBBBBBB-1111-2222-3333-444444444444}";

    fn temp_journal_path(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "audioforge-apo-ctl-reg-{tag}-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        dir.join("apo-rollback.json")
    }

    fn seed_blank_endpoint(store: &mut MockRegistryStore, ep: &str) {
        let fx = endpoint_fx_properties_key(ep).unwrap();
        let props = endpoint_properties_key(ep).unwrap();
        store.ensure_key(&fx);
        store
            .write_value(
                &props,
                PKEY_DEVICES_AUDIO_DEVICE_RAW_PROCESSING_SUPPORTED,
                &RegValue::Binary(canonical_raw_processing_blob(true).to_vec()),
            )
            .unwrap();
    }

    #[test]
    fn clean_install_on_blank_endpoint_selects_efx_and_adds_modes() {
        let journal_path = temp_journal_path("clean");
        let mut store = MockRegistryStore::new();
        seed_blank_endpoint(&mut store, EP1);
        let mut journal = RollbackJournal::new();

        let outcome = install_endpoint_apo(
            &mut store,
            &mut journal,
            &journal_path,
            &InstallOptions {
                endpoint_id: EP1.to_string(),
                slot_request: SlotRequest::Auto,
                want_aec: false,
                disable_raw: false,
                dll_path: Some(PathBuf::from(CANONICAL_APO_DLL)),
                register_com: true,
            },
        )
        .unwrap();

        assert_eq!(outcome.slot, ApoSlot::Efx);
        assert_eq!(outcome.clsid, AUDIOFORGE_CAPTURE_APO_CLSID);
        assert!(!outcome.aec_active);
        assert_eq!(outcome.promoted_vendor_clsid, None);
        assert!(!outcome.raw_disabled);

        let fx = endpoint_fx_properties_key(EP1).unwrap();
        assert_eq!(
            store
                .read_value(&fx, ApoSlot::Efx.composite_value_name())
                .unwrap(),
            Some(RegValue::MultiSz(vec![
                AUDIOFORGE_CAPTURE_APO_CLSID.to_string()
            ]))
        );
        assert_eq!(
            store
                .read_value(&fx, ApoSlot::Efx.processing_modes_value_name())
                .unwrap(),
            Some(RegValue::MultiSz(vec![
                AUDIO_SIGNALPROCESSINGMODE_DEFAULT.to_string(),
                AUDIO_SIGNALPROCESSINGMODE_SPEECH.to_string(),
                AUDIO_SIGNALPROCESSINGMODE_COMMUNICATIONS.to_string(),
            ]))
        );
        // Journal persisted write-ahead to disk.
        assert!(journal_path.exists());
        let _ = std::fs::remove_dir_all(journal_path.parent().unwrap());
    }

    #[test]
    fn vendor_reg_sz_promoted_to_composite_and_demoted_cleanly_on_uninstall() {
        let journal_path = temp_journal_path("promote");
        let mut store = MockRegistryStore::new();
        seed_blank_endpoint(&mut store, EP1);
        let fx = endpoint_fx_properties_key(EP1).unwrap();
        store
            .write_value(
                &fx,
                ApoSlot::Efx.single_value_name(),
                &RegValue::Sz(VENDOR_CLSID.to_string()),
            )
            .unwrap();
        store
            .write_value(
                &fx,
                ApoSlot::Efx.processing_modes_value_name(),
                &RegValue::MultiSz(vec![
                    AUDIO_SIGNALPROCESSINGMODE_DEFAULT.to_string(),
                    AUDIO_SIGNALPROCESSINGMODE_RAW.to_string(),
                ]),
            )
            .unwrap();

        let mut journal = RollbackJournal::new();
        let outcome = install_endpoint_apo(
            &mut store,
            &mut journal,
            &journal_path,
            &InstallOptions {
                endpoint_id: EP1.to_string(),
                slot_request: SlotRequest::Auto,
                want_aec: false,
                disable_raw: false,
                dll_path: None,
                register_com: false,
            },
        )
        .unwrap();

        assert_eq!(outcome.promoted_vendor_clsid.as_deref(), Some(VENDOR_CLSID));
        // Shadowed single-string REG_SZ deleted; composite holds [vendor, audioforge].
        assert_eq!(
            store
                .read_value(&fx, ApoSlot::Efx.single_value_name())
                .unwrap(),
            None
        );
        assert_eq!(
            store
                .read_value(&fx, ApoSlot::Efx.composite_value_name())
                .unwrap(),
            Some(RegValue::MultiSz(vec![
                VENDOR_CLSID.to_string(),
                AUDIOFORGE_CAPTURE_APO_CLSID.to_string(),
            ]))
        );
        // Existing vendor RAW mode preserved alongside required modes.
        let modes = match store
            .read_value(&fx, ApoSlot::Efx.processing_modes_value_name())
            .unwrap()
        {
            Some(RegValue::MultiSz(m)) => m,
            other => panic!("unexpected modes: {other:?}"),
        };
        assert!(modes.contains(&AUDIO_SIGNALPROCESSINGMODE_RAW.to_string()));
        assert!(modes.contains(&AUDIO_SIGNALPROCESSINGMODE_SPEECH.to_string()));
        assert!(modes.contains(&AUDIO_SIGNALPROCESSINGMODE_COMMUNICATIONS.to_string()));

        // Uninstall demotes back to original vendor REG_SZ cleanly.
        let report = uninstall_all_from_journal(&mut store, &journal).unwrap();
        assert_eq!(report.clsids_removed, 1);
        assert_eq!(
            store
                .read_value(&fx, ApoSlot::Efx.single_value_name())
                .unwrap(),
            Some(RegValue::Sz(VENDOR_CLSID.to_string()))
        );
        assert_eq!(
            store
                .read_value(&fx, ApoSlot::Efx.composite_value_name())
                .unwrap(),
            None
        );
        let _ = std::fs::remove_dir_all(journal_path.parent().unwrap());
    }

    #[test]
    fn uninstall_preserves_third_party_clsid_added_after_install() {
        let journal_path = temp_journal_path("thirdparty");
        let mut store = MockRegistryStore::new();
        seed_blank_endpoint(&mut store, EP1);
        let fx = endpoint_fx_properties_key(EP1).unwrap();
        store
            .write_value(
                &fx,
                ApoSlot::Efx.single_value_name(),
                &RegValue::Sz(VENDOR_CLSID.to_string()),
            )
            .unwrap();

        let mut journal = RollbackJournal::new();
        install_endpoint_apo(
            &mut store,
            &mut journal,
            &journal_path,
            &InstallOptions {
                endpoint_id: EP1.to_string(),
                slot_request: SlotRequest::Auto,
                want_aec: false,
                disable_raw: false,
                dll_path: None,
                register_com: false,
            },
        )
        .unwrap();

        // Simulate Equalizer APO / Realtek appending another CLSID post-install.
        let mut list = match store
            .read_value(&fx, ApoSlot::Efx.composite_value_name())
            .unwrap()
        {
            Some(RegValue::MultiSz(v)) => v,
            other => panic!("unexpected composite: {other:?}"),
        };
        list.push(THIRD_PARTY_CLSID.to_string());
        store
            .write_value(
                &fx,
                ApoSlot::Efx.composite_value_name(),
                &RegValue::MultiSz(list),
            )
            .unwrap();

        let report = uninstall_all_from_journal(&mut store, &journal).unwrap();
        assert_eq!(report.clsids_removed, 1);
        assert_eq!(
            report.preserved_third_party,
            vec![VENDOR_CLSID.to_string(), THIRD_PARTY_CLSID.to_string()]
        );
        // BOTH vendor and third-party CLSIDs remain intact; AudioForge is gone.
        assert_eq!(
            store
                .read_value(&fx, ApoSlot::Efx.composite_value_name())
                .unwrap(),
            Some(RegValue::MultiSz(vec![
                VENDOR_CLSID.to_string(),
                THIRD_PARTY_CLSID.to_string(),
            ]))
        );
        assert_eq!(
            store
                .read_value(&fx, ApoSlot::Efx.single_value_name())
                .unwrap(),
            None
        );
        let _ = std::fs::remove_dir_all(journal_path.parent().unwrap());
    }

    #[test]
    fn auto_probe_falls_back_efx_to_sfx_to_mfx_and_handles_aec_conflict() {
        let mut store = MockRegistryStore::new();
        seed_blank_endpoint(&mut store, EP1);
        let fx = endpoint_fx_properties_key(EP1).unwrap();

        // Blank endpoint prefers EFX.
        assert_eq!(
            probe_best_slot(&store, EP1, false, SlotRequest::Auto)
                .unwrap()
                .selected,
            ApoSlot::Efx
        );

        // AEC3 requested with clear MFX selects MFX.
        assert_eq!(
            probe_best_slot(&store, EP1, true, SlotRequest::Auto)
                .unwrap()
                .selected,
            ApoSlot::Mfx
        );

        // Block EFX (RAW-only streaming mode) -> falls back to SFX.
        store
            .write_value(
                &fx,
                ApoSlot::Efx.processing_modes_value_name(),
                &RegValue::MultiSz(vec![AUDIO_SIGNALPROCESSINGMODE_RAW.to_string()]),
            )
            .unwrap();
        assert_eq!(
            probe_best_slot(&store, EP1, false, SlotRequest::Auto)
                .unwrap()
                .selected,
            ApoSlot::Sfx
        );

        // Block SFX too -> falls back to MFX.
        store
            .write_value(&fx, ApoSlot::Sfx.single_value_name(), &RegValue::Dword(99))
            .unwrap();
        assert_eq!(
            probe_best_slot(&store, EP1, false, SlotRequest::Auto)
                .unwrap()
                .selected,
            ApoSlot::Mfx
        );

        // Register a vendor AEC APO on MFX -> AEC3 auto-probe detects conflict and
        // falls back without advertising IApoAcousticEchoCancellation.
        let mut store2 = MockRegistryStore::new();
        seed_blank_endpoint(&mut store2, EP1);
        let fx2 = endpoint_fx_properties_key(EP1).unwrap();
        store2
            .write_value(
                &fx2,
                ApoSlot::Mfx.composite_value_name(),
                &RegValue::MultiSz(vec![VENDOR_CLSID.to_string()]),
            )
            .unwrap();
        let vendor_apo_key = format!(r"{CLASSES_APO_ROOT}\{VENDOR_CLSID}");
        store2
            .write_value(&vendor_apo_key, "NumAPOInterfaces", &RegValue::Dword(1))
            .unwrap();
        store2
            .write_value(
                &vendor_apo_key,
                "APOInterface0",
                &RegValue::Sz(IID_IAPO_ACOUSTIC_ECHO_CANCELLATION.to_string()),
            )
            .unwrap();
        let res = probe_best_slot(&store2, EP1, true, SlotRequest::Auto).unwrap();
        assert!(res.aec_conflict);
        assert_eq!(res.selected, ApoSlot::Efx);
    }

    #[test]
    fn raw_processing_supported_disabled_repaired_and_restored() {
        let journal_path = temp_journal_path("raw");
        let mut store = MockRegistryStore::new();
        seed_blank_endpoint(&mut store, EP1);
        let props = endpoint_properties_key(EP1).unwrap();

        let mut journal = RollbackJournal::new();
        let outcome = install_endpoint_apo(
            &mut store,
            &mut journal,
            &journal_path,
            &InstallOptions {
                endpoint_id: EP1.to_string(),
                slot_request: SlotRequest::Auto,
                want_aec: false,
                disable_raw: true,
                dll_path: None,
                register_com: false,
            },
        )
        .unwrap();
        assert!(outcome.raw_disabled);
        assert_eq!(
            store
                .read_value(&props, PKEY_DEVICES_AUDIO_DEVICE_RAW_PROCESSING_SUPPORTED)
                .unwrap(),
            Some(RegValue::Binary(
                canonical_raw_processing_blob(false).to_vec()
            ))
        );

        // Simulate Windows Update resetting RAW back to enabled.
        store
            .write_value(
                &props,
                PKEY_DEVICES_AUDIO_DEVICE_RAW_PROCESSING_SUPPORTED,
                &RegValue::Binary(canonical_raw_processing_blob(true).to_vec()),
            )
            .unwrap();
        let repair = repair_from_journal(&mut store, &mut journal, &journal_path).unwrap();
        assert_eq!(repair.raw_re_disabled, 1);
        assert_eq!(
            store
                .read_value(&props, PKEY_DEVICES_AUDIO_DEVICE_RAW_PROCESSING_SUPPORTED)
                .unwrap(),
            Some(RegValue::Binary(
                canonical_raw_processing_blob(false).to_vec()
            ))
        );

        // Uninstall restores the exact original enabled 12-byte blob.
        let uninst = uninstall_all_from_journal(&mut store, &journal).unwrap();
        assert_eq!(uninst.raw_restored, 1);
        assert_eq!(
            store
                .read_value(&props, PKEY_DEVICES_AUDIO_DEVICE_RAW_PROCESSING_SUPPORTED)
                .unwrap(),
            Some(RegValue::Binary(
                canonical_raw_processing_blob(true).to_vec()
            ))
        );
        let _ = std::fs::remove_dir_all(journal_path.parent().unwrap());
    }

    #[test]
    fn com_registration_uses_shared_ipc_version_constants() {
        let entries = com_entries_for_clsid(CANONICAL_APO_DLL, AUDIOFORGE_CAPTURE_APO_CLSID, false);
        let apo_key = format!(r"{CLASSES_APO_ROOT}\{AUDIOFORGE_CAPTURE_APO_CLSID}");
        let major = entries
            .iter()
            .find(|(k, n, _)| k == &apo_key && n == "MajorVersion")
            .map(|(_, _, v)| v);
        let minor = entries
            .iter()
            .find(|(k, n, _)| k == &apo_key && n == "MinorVersion")
            .map(|(_, _, v)| v);
        assert_eq!(
            major,
            Some(&RegValue::Dword(audioforge_apo_ipc::abi::APO_VERSION_MAJOR))
        );
        assert_eq!(
            minor,
            Some(&RegValue::Dword(audioforge_apo_ipc::abi::APO_VERSION_MINOR))
        );
    }

    #[test]
    fn validate_restorable_journal_entry_enforces_strict_allowlist() {
        let fx_entry = JournalEntry {
            key_path: endpoint_fx_properties_key(EP1).unwrap(),
            value_name: ApoSlot::Efx.composite_value_name().to_string(),
            prior: None,
        };
        assert!(validate_restorable_journal_entry(&fx_entry).is_ok());

        let raw_props_entry = JournalEntry {
            key_path: endpoint_properties_key(EP1).unwrap(),
            value_name: PKEY_DEVICES_AUDIO_DEVICE_RAW_PROCESSING_SUPPORTED.to_string(),
            prior: None,
        };
        assert!(validate_restorable_journal_entry(&raw_props_entry).is_ok());

        let other_props_entry = JournalEntry {
            key_path: endpoint_properties_key(EP1).unwrap(),
            value_name: "ArbitraryProp".to_string(),
            prior: None,
        };
        assert!(validate_restorable_journal_entry(&other_props_entry).is_err());

        for af_clsid in [AUDIOFORGE_CAPTURE_APO_CLSID, AUDIOFORGE_AEC_MFX_APO_CLSID] {
            for ok_path in [
                format!(r"{CLASSES_CLSID_ROOT}\{af_clsid}"),
                format!(r"{CLASSES_CLSID_ROOT}\{af_clsid}\InprocServer32"),
                format!(r"{CLASSES_APO_ROOT}\{af_clsid}"),
            ] {
                let entry = JournalEntry {
                    key_path: ok_path,
                    value_name: String::new(),
                    prior: None,
                };
                assert!(validate_restorable_journal_entry(&entry).is_ok());
            }
        }

        for bad_path in [
            r"SOFTWARE\Microsoft\Windows\CurrentVersion\Run".to_string(),
            format!(r"{CLASSES_CLSID_ROOT}\{THIRD_PARTY_CLSID}"),
            format!(r"{CLASSES_CLSID_ROOT}\{THIRD_PARTY_CLSID}\InprocServer32"),
            format!(r"{CLASSES_APO_ROOT}\{THIRD_PARTY_CLSID}"),
            format!(r"{CLASSES_CLSID_ROOT}\{AUDIOFORGE_CAPTURE_APO_CLSID}\..\{THIRD_PARTY_CLSID}"),
            format!(
                r"SOFTWARE\Microsoft\Windows\CurrentVersion\MMDevices\Audio\Capture\{{0.0.1.00000000}}.{EP1}\FxProperties"
            ),
            r"SOFTWARE\Microsoft\Windows\CurrentVersion\MMDevices\Audio\Capture\not-a-guid\FxProperties".to_string(),
            format!(r"\{CLASSES_CLSID_ROOT}\{AUDIOFORGE_CAPTURE_APO_CLSID}"),
            "SOFTWARE/Classes/CLSID/{6C197249-50BC-455B-8911-61A2138AAF52}".to_string(),
        ] {
            let entry = JournalEntry {
                key_path: bad_path.clone(),
                value_name: "Evil".to_string(),
                prior: Some(RegValue::Sz("payload".to_string())),
            };
            assert!(
                validate_restorable_journal_entry(&entry).is_err(),
                "expected rejection for '{bad_path}'"
            );
        }
    }

    #[test]
    fn uninstall_rejects_forged_hklm_entries_and_never_restores_arbitrary_inproc_server() {
        let mut store = MockRegistryStore::new();
        let run_key = r"SOFTWARE\Microsoft\Windows\CurrentVersion\Run";
        store
            .write_value(run_key, "Legit", &RegValue::Sz("keep.exe".to_string()))
            .unwrap();

        let mut forged = RollbackJournal::new();
        forged.add_installed_clsid(AUDIOFORGE_CAPTURE_APO_CLSID);
        forged.entries.push(JournalEntry {
            key_path: run_key.to_string(),
            value_name: "Evil".to_string(),
            prior: Some(RegValue::Sz(r"C:\evil.exe".to_string())),
        });
        assert!(uninstall_all_from_journal(&mut store, &forged).is_err());
        assert_eq!(store.read_value(run_key, "Evil").unwrap(), None);
        assert_eq!(
            store.read_value(run_key, "Legit").unwrap(),
            Some(RegValue::Sz("keep.exe".to_string()))
        );

        // Even for AudioForge's own CLSID, uninstall must DELETE InprocServer32
        // instead of restoring an arbitrary DLL path from JSON.
        let inproc_key =
            format!(r"{CLASSES_CLSID_ROOT}\{AUDIOFORGE_CAPTURE_APO_CLSID}\InprocServer32");
        store
            .write_value(
                &inproc_key,
                "",
                &RegValue::Sz(CANONICAL_APO_DLL.to_string()),
            )
            .unwrap();
        let mut com_forged = RollbackJournal::new();
        com_forged.add_installed_clsid(AUDIOFORGE_CAPTURE_APO_CLSID);
        com_forged.entries.push(JournalEntry {
            key_path: inproc_key.clone(),
            value_name: String::new(),
            prior: Some(RegValue::Sz(r"C:\Users\attacker\evil.dll".to_string())),
        });
        let report = uninstall_all_from_journal(&mut store, &com_forged).unwrap();
        assert_eq!(report.com_keys_cleaned, 1);
        assert_eq!(store.read_value(&inproc_key, "").unwrap(), None);
        assert!(!store.key_exists(&inproc_key).unwrap());
    }

    #[test]
    fn uninstall_skips_malformed_guid_when_restoring_fx_properties() {
        let mut store = MockRegistryStore::new();
        let fx = endpoint_fx_properties_key(EP1).unwrap();
        store
            .write_value(
                &fx,
                ApoSlot::Efx.composite_value_name(),
                &RegValue::MultiSz(vec![AUDIOFORGE_CAPTURE_APO_CLSID.to_string()]),
            )
            .unwrap();

        let mut journal = RollbackJournal::new();
        journal.add_installed_clsid(AUDIOFORGE_CAPTURE_APO_CLSID);
        journal.upsert_endpoint(EndpointRecord {
            endpoint_id: EP1.to_string(),
            slot: ApoSlot::Efx,
            installed_clsid: AUDIOFORGE_CAPTURE_APO_CLSID.to_string(),
            aec_enabled: false,
            raw_disabled: false,
        });
        journal.record_prior_once(
            &fx,
            ApoSlot::Efx.single_value_name(),
            Some(RegValue::Sz("not-a-valid-guid".to_string())),
        );
        let report = uninstall_all_from_journal(&mut store, &journal).unwrap();
        assert_eq!(
            store
                .read_value(&fx, ApoSlot::Efx.single_value_name())
                .unwrap(),
            None
        );
        assert!(report
            .notes
            .iter()
            .any(|n| n.contains("malformed") && n.contains("not-a-valid-guid")));
    }

    #[test]
    fn reinstall_on_different_slot_cleans_previous_slot_and_preserves_vendor() {
        let journal_path = temp_journal_path("cross-slot");
        let mut store = MockRegistryStore::new();
        seed_blank_endpoint(&mut store, EP1);
        let fx = endpoint_fx_properties_key(EP1).unwrap();
        store
            .write_value(
                &fx,
                ApoSlot::Efx.single_value_name(),
                &RegValue::Sz(VENDOR_CLSID.to_string()),
            )
            .unwrap();

        let mut journal = RollbackJournal::new();
        install_endpoint_apo(
            &mut store,
            &mut journal,
            &journal_path,
            &InstallOptions {
                endpoint_id: EP1.to_string(),
                slot_request: SlotRequest::Explicit(ApoSlot::Efx),
                want_aec: false,
                disable_raw: false,
                dll_path: None,
                register_com: false,
            },
        )
        .unwrap();

        // Reinstall the same endpoint onto MFX.
        let outcome = install_endpoint_apo(
            &mut store,
            &mut journal,
            &journal_path,
            &InstallOptions {
                endpoint_id: EP1.to_string(),
                slot_request: SlotRequest::Explicit(ApoSlot::Mfx),
                want_aec: false,
                disable_raw: false,
                dll_path: None,
                register_com: false,
            },
        )
        .unwrap();
        assert_eq!(outcome.slot, ApoSlot::Mfx);

        // EFX must be cleanly demoted back to vendor REG_SZ with AudioForge gone.
        assert_eq!(
            store
                .read_value(&fx, ApoSlot::Efx.single_value_name())
                .unwrap(),
            Some(RegValue::Sz(VENDOR_CLSID.to_string()))
        );
        assert_eq!(
            store
                .read_value(&fx, ApoSlot::Efx.composite_value_name())
                .unwrap(),
            None
        );
        // MFX must hold AudioForge.
        assert_eq!(
            store
                .read_value(&fx, ApoSlot::Mfx.composite_value_name())
                .unwrap(),
            Some(RegValue::MultiSz(vec![
                AUDIOFORGE_CAPTURE_APO_CLSID.to_string()
            ]))
        );

        // Reinstall on MFX with AEC enabled -> replaces non-AEC CLSID instead of stacking both.
        let aec_outcome = install_endpoint_apo(
            &mut store,
            &mut journal,
            &journal_path,
            &InstallOptions {
                endpoint_id: EP1.to_string(),
                slot_request: SlotRequest::Explicit(ApoSlot::Mfx),
                want_aec: true,
                disable_raw: false,
                dll_path: None,
                register_com: false,
            },
        )
        .unwrap();
        assert_eq!(aec_outcome.clsid, AUDIOFORGE_AEC_MFX_APO_CLSID);
        assert_eq!(
            store
                .read_value(&fx, ApoSlot::Mfx.composite_value_name())
                .unwrap(),
            Some(RegValue::MultiSz(vec![
                AUDIOFORGE_AEC_MFX_APO_CLSID.to_string()
            ]))
        );
        let _ = std::fs::remove_dir_all(journal_path.parent().unwrap());
    }
}
