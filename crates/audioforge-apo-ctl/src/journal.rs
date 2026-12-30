//! Write-ahead JSON rollback journal (`%ProgramData%\AudioForge\admin\apo-rollback.json`)
//! with zero-dependency base64 and deterministic JSON codecs plus atomic writes.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::fs::{self, File};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use crate::clsid::{normalize_guid, ApoSlot};

/// Current rollback journal schema version.
pub const JOURNAL_SCHEMA_VERSION: u32 = 1;

/// Relative journal path beneath `%ProgramData%`.
pub const DEFAULT_JOURNAL_REL_PATH: &str = r"AudioForge\admin\apo-rollback.json";

/// Protected SDDL applied to `%ProgramData%\AudioForge\admin` and the default
/// rollback journal: `SYSTEM` and `Built-in Administrators` only, inheritance
/// disabled (`P`), with zero write or read access for standard/interactive users.
pub const ADMIN_DIR_SDDL: &str = "D:P(A;OICI;GA;;;SY)(A;OICI;GA;;;BA)";

#[cfg(windows)]
const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x0400;

/// Maximum nesting depth allowed by the JSON parser.
const MAX_JSON_DEPTH: usize = 32;

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Return the default journal path (`%ProgramData%\AudioForge\admin\apo-rollback.json`).
pub fn default_journal_path() -> PathBuf {
    let base = std::env::var_os("ProgramData")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            if cfg!(windows) {
                PathBuf::from(r"C:\ProgramData")
            } else {
                PathBuf::from("/var/lib")
            }
        });
    base.join("AudioForge")
        .join("admin")
        .join("apo-rollback.json")
}

fn normalize_path_for_compare(path: &Path) -> String {
    path.to_string_lossy()
        .replace('/', "\\")
        .trim_end_matches('\\')
        .to_ascii_lowercase()
}

fn is_default_journal_path(path: &Path) -> bool {
    normalize_path_for_compare(path) == normalize_path_for_compare(&default_journal_path())
}

fn inspect_no_reparse(path: &Path, label: &str) -> io::Result<Option<fs::Metadata>> {
    match fs::symlink_metadata(path) {
        Ok(meta) => {
            if meta.file_type().is_symlink() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("refusing symlink for {label} '{}'", path.display()),
                ));
            }
            #[cfg(windows)]
            {
                use std::os::windows::fs::MetadataExt;
                if (meta.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT) != 0 {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidInput,
                        format!("refusing reparse point for {label} '{}'", path.display()),
                    ));
                }
            }
            Ok(Some(meta))
        }
        Err(err) if err.kind() == io::ErrorKind::NotFound => Ok(None),
        Err(err) => Err(err),
    }
}

/// Reject symlinks and Windows reparse points on `path` and its existing parent
/// directory chain. When `path` is the default journal path, explicitly checks
/// `%ProgramData%\AudioForge`, `%ProgramData%\AudioForge\admin`, and the file.
fn reject_reparse_point_chain(path: &Path) -> io::Result<()> {
    if is_default_journal_path(path) {
        if let Some(admin_dir) = path.parent() {
            if let Some(af_dir) = admin_dir.parent() {
                let _ = inspect_no_reparse(af_dir, "AudioForge ProgramData directory")?;
            }
            let _ = inspect_no_reparse(admin_dir, "admin journal directory")?;
        }
        let _ = inspect_no_reparse(path, "rollback journal file")?;
        return Ok(());
    }

    // For non-default paths, walk existing non-root ancestors plus the target file.
    for (idx, ancestor) in path.ancestors().enumerate() {
        if ancestor.as_os_str().is_empty() || ancestor.parent().is_none() {
            break;
        }
        let label = if idx == 0 {
            "rollback journal file"
        } else {
            "journal parent directory"
        };
        let _ = inspect_no_reparse(ancestor, label)?;
    }
    Ok(())
}

/// Supported Windows registry value types stored in the rollback journal.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RegValue {
    Sz(String),
    MultiSz(Vec<String>),
    Binary(Vec<u8>),
    Dword(u32),
}

impl RegValue {
    /// Human-readable registry type name matching Win32 conventions.
    pub const fn type_name(&self) -> &'static str {
        match self {
            Self::Sz(_) => "REG_SZ",
            Self::MultiSz(_) => "REG_MULTI_SZ",
            Self::Binary(_) => "REG_BINARY",
            Self::Dword(_) => "REG_DWORD",
        }
    }
}

/// Pre-mutation snapshot for a single registry value.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct JournalEntry {
    pub key_path: String,
    pub value_name: String,
    pub prior: Option<RegValue>,
}

/// Active AudioForge registration metadata for one capture endpoint.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EndpointRecord {
    pub endpoint_id: String,
    pub slot: ApoSlot,
    pub installed_clsid: String,
    pub aec_enabled: bool,
    pub raw_disabled: bool,
}

/// Persistent write-ahead rollback journal.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RollbackJournal {
    pub schema_version: u32,
    pub installed_clsids: Vec<String>,
    pub endpoints: Vec<EndpointRecord>,
    pub entries: Vec<JournalEntry>,
}

impl Default for RollbackJournal {
    fn default() -> Self {
        Self::new()
    }
}

impl RollbackJournal {
    /// Create an empty v1 rollback journal.
    pub fn new() -> Self {
        Self {
            schema_version: JOURNAL_SCHEMA_VERSION,
            installed_clsids: Vec::new(),
            endpoints: Vec::new(),
            entries: Vec::new(),
        }
    }

    /// Add an AudioForge CLSID if not already recorded (case-insensitive).
    pub fn add_installed_clsid(&mut self, clsid: &str) {
        let normalized =
            normalize_guid(clsid).unwrap_or_else(|_| clsid.trim().to_ascii_uppercase());
        if !self
            .installed_clsids
            .iter()
            .any(|existing| existing.eq_ignore_ascii_case(&normalized))
        {
            self.installed_clsids.push(normalized);
        }
    }

    /// Insert or update the endpoint record for `record.endpoint_id`.
    pub fn upsert_endpoint(&mut self, record: EndpointRecord) {
        if let Some(existing) = self
            .endpoints
            .iter_mut()
            .find(|e| e.endpoint_id.eq_ignore_ascii_case(&record.endpoint_id))
        {
            *existing = record;
        } else {
            self.endpoints.push(record);
        }
    }

    /// Record the original pre-AudioForge snapshot for `(key_path, value_name)`
    /// only if it has not been recorded before.
    ///
    /// Preserving the first recorded snapshot ensures repeated repairs or
    /// re-installs never overwrite the user's true original vendor state.
    pub fn record_prior_once(&mut self, key_path: &str, value_name: &str, prior: Option<RegValue>) {
        let exists = self.entries.iter().any(|e| {
            e.key_path.eq_ignore_ascii_case(key_path)
                && e.value_name.eq_ignore_ascii_case(value_name)
        });
        if !exists {
            self.entries.push(JournalEntry {
                key_path: key_path.to_string(),
                value_name: value_name.to_string(),
                prior,
            });
        }
    }

    /// Look up the originally recorded snapshot for `(key_path, value_name)`.
    pub fn find_prior(&self, key_path: &str, value_name: &str) -> Option<&Option<RegValue>> {
        self.entries
            .iter()
            .find(|e| {
                e.key_path.eq_ignore_ascii_case(key_path)
                    && e.value_name.eq_ignore_ascii_case(value_name)
            })
            .map(|e| &e.prior)
    }

    /// Serialize deterministically to pretty-printed JSON.
    pub fn to_json(&self) -> String {
        let mut out = String::with_capacity(512);
        out.push_str("{\n");
        let _ = writeln!(out, "  \"schema_version\": {},", self.schema_version);

        out.push_str("  \"installed_clsids\": [");
        if !self.installed_clsids.is_empty() {
            out.push('\n');
            for (idx, clsid) in self.installed_clsids.iter().enumerate() {
                out.push_str("    ");
                write_json_string(&mut out, clsid);
                if idx + 1 < self.installed_clsids.len() {
                    out.push(',');
                }
                out.push('\n');
            }
            out.push_str("  ");
        }
        out.push_str("],\n");

        out.push_str("  \"endpoints\": [");
        if !self.endpoints.is_empty() {
            out.push('\n');
            for (idx, ep) in self.endpoints.iter().enumerate() {
                out.push_str("    {\n");
                out.push_str("      \"endpoint_id\": ");
                write_json_string(&mut out, &ep.endpoint_id);
                out.push_str(",\n      \"slot\": ");
                write_json_string(&mut out, ep.slot.as_str());
                out.push_str(",\n      \"installed_clsid\": ");
                write_json_string(&mut out, &ep.installed_clsid);
                let _ = writeln!(out, ",\n      \"aec_enabled\": {},", ep.aec_enabled);
                let _ = writeln!(out, "      \"raw_disabled\": {}", ep.raw_disabled);
                out.push_str("    }");
                if idx + 1 < self.endpoints.len() {
                    out.push(',');
                }
                out.push('\n');
            }
            out.push_str("  ");
        }
        out.push_str("],\n");

        out.push_str("  \"entries\": [");
        if !self.entries.is_empty() {
            out.push('\n');
            for (idx, entry) in self.entries.iter().enumerate() {
                out.push_str("    {\n");
                out.push_str("      \"key_path\": ");
                write_json_string(&mut out, &entry.key_path);
                out.push_str(",\n      \"value_name\": ");
                write_json_string(&mut out, &entry.value_name);
                out.push_str(",\n      \"prior\": ");
                match &entry.prior {
                    None => out.push_str("null"),
                    Some(value) => write_reg_value_json(&mut out, value),
                }
                out.push_str("\n    }");
                if idx + 1 < self.entries.len() {
                    out.push(',');
                }
                out.push('\n');
            }
            out.push_str("  ");
        }
        out.push_str("]\n}\n");
        out
    }

    /// Parse and validate a rollback journal from JSON text.
    pub fn from_json(input: &str) -> Result<Self, String> {
        let mut parser = JsonParser::new(input);
        let root = parser.parse_value(0)?;
        parser.skip_ws();
        if !parser.is_eof() {
            return Err("unexpected trailing content after JSON root object".to_string());
        }

        let obj = root
            .as_object()
            .ok_or_else(|| "journal root must be a JSON object".to_string())?;
        let schema_version = expect_u64(obj, "schema_version").and_then(|v| {
            u32::try_from(v).map_err(|_| "schema_version out of range".to_string())
        })?;
        if schema_version != JOURNAL_SCHEMA_VERSION {
            return Err(format!(
                "unsupported journal schema_version {schema_version} (expected {JOURNAL_SCHEMA_VERSION})"
            ));
        }

        let installed_clsids = expect_array(obj, "installed_clsids")?
            .iter()
            .map(|v| {
                v.as_string()
                    .map(str::to_string)
                    .ok_or_else(|| "installed_clsids entry must be a string".to_string())
            })
            .collect::<Result<Vec<_>, _>>()?;

        let endpoints = expect_array(obj, "endpoints")?
            .iter()
            .map(parse_endpoint_record)
            .collect::<Result<Vec<_>, _>>()?;

        let entries = expect_array(obj, "entries")?
            .iter()
            .map(parse_journal_entry)
            .collect::<Result<Vec<_>, _>>()?;

        Ok(Self {
            schema_version,
            installed_clsids,
            endpoints,
            entries,
        })
    }

    /// Load a rollback journal from disk. Returns `Ok(None)` when missing.
    ///
    /// Rejects symlinks and Windows reparse points on the file and parent
    /// directory chain. On Windows, when loading the default journal path,
    /// also verifies that both `%ProgramData%\AudioForge\admin` and the file
    /// are owned by `SYSTEM` or `Built-in Administrators`.
    pub fn load(path: &Path) -> io::Result<Option<Self>> {
        reject_reparse_point_chain(path)?;

        let file_meta = match fs::symlink_metadata(path) {
            Ok(meta) => meta,
            Err(err) if err.kind() == io::ErrorKind::NotFound => return Ok(None),
            Err(err) => return Err(err),
        };
        if !file_meta.is_file() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("rollback journal path '{}' is not a file", path.display()),
            ));
        }

        #[cfg(windows)]
        if is_default_journal_path(path) {
            if let Some(parent) = path.parent() {
                win32_security::verify_admin_or_system_owner(parent, "admin journal directory")?;
            }
            win32_security::verify_admin_or_system_owner(path, "rollback journal file")?;
        }

        match fs::read_to_string(path) {
            Ok(text) => Self::from_json(&text)
                .map(Some)
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e)),
            Err(err) if err.kind() == io::ErrorKind::NotFound => Ok(None),
            Err(err) => Err(err),
        }
    }

    /// Atomically persist the journal (`write temp -> flush -> sync -> replace`)
    /// before any registry mutation occurs.
    ///
    /// Rejects symlinks and Windows reparse points on the file and parent
    /// directory chain. On Windows, when writing to the default journal path,
    /// creates `%ProgramData%\AudioForge\admin` and enforces [`ADMIN_DIR_SDDL`].
    pub fn save_atomic(&self, path: &Path) -> io::Result<()> {
        let parent = path.parent().ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidInput, "journal path has no parent")
        })?;
        reject_reparse_point_chain(path)?;

        let is_default = is_default_journal_path(path);
        #[cfg(windows)]
        if is_default {
            win32_security::ensure_admin_dir_with_sddl(parent, ADMIN_DIR_SDDL)?;
            reject_reparse_point_chain(path)?;
        }
        #[cfg(not(windows))]
        let _ = is_default;

        if !parent.as_os_str().is_empty() && !parent.exists() {
            fs::create_dir_all(parent)?;
        }
        reject_reparse_point_chain(path)?;

        let file_name = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("apo-rollback.json");
        let pid = std::process::id();

        let mut temp_path = None;
        let mut temp_file = None;
        for _ in 0..64 {
            let seq = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
            let candidate = parent.join(format!(".{file_name}.{pid}.{seq}.tmp"));
            match File::options()
                .write(true)
                .create_new(true)
                .open(&candidate)
            {
                Ok(file) => {
                    temp_path = Some(candidate);
                    temp_file = Some(file);
                    break;
                }
                Err(err) if err.kind() == io::ErrorKind::AlreadyExists => continue,
                Err(err) => return Err(err),
            }
        }

        let (Some(temp_path), Some(mut file)) = (temp_path, temp_file) else {
            return Err(io::Error::other(
                "failed to create unique temporary journal file",
            ));
        };

        let mut cleanup = TempPathGuard(Some(temp_path.clone()));
        let serialized = self.to_json();
        file.write_all(serialized.as_bytes())?;
        file.flush()?;
        file.sync_all()?;
        drop(file);

        replace_file_atomic(&temp_path, path)?;
        cleanup.0 = None;

        #[cfg(windows)]
        if is_default {
            win32_security::apply_protected_sddl(path, ADMIN_DIR_SDDL)?;
        }
        Ok(())
    }
}

struct TempPathGuard(Option<PathBuf>);

impl Drop for TempPathGuard {
    fn drop(&mut self) {
        if let Some(path) = self.0.take() {
            let _ = fs::remove_file(path);
        }
    }
}

#[cfg(windows)]
fn replace_file_atomic(src: &Path, dst: &Path) -> io::Result<()> {
    use std::os::windows::ffi::OsStrExt;

    const MOVEFILE_REPLACE_EXISTING: u32 = 0x1;
    const MOVEFILE_WRITE_THROUGH: u32 = 0x8;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn MoveFileExW(
            lp_existing_file_name: *const u16,
            lp_new_file_name: *const u16,
            dw_flags: u32,
        ) -> i32;
    }

    let wide_src: Vec<u16> = src
        .as_os_str()
        .encode_wide()
        .chain(std::iter::once(0))
        .collect();
    let wide_dst: Vec<u16> = dst
        .as_os_str()
        .encode_wide()
        .chain(std::iter::once(0))
        .collect();

    // SAFETY: Both paths are NUL-terminated UTF-16 buffers outliving the call.
    // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
    let ok = unsafe {
        MoveFileExW(
            wide_src.as_ptr(),
            wide_dst.as_ptr(),
            MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH,
        )
    };
    if ok == 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

#[cfg(windows)]
mod win32_security {
    use std::ffi::{c_void, OsStr};
    use std::fs;
    use std::io;
    use std::mem::size_of;
    use std::os::windows::ffi::OsStrExt;
    use std::path::Path;
    use std::ptr::null_mut;

    const SDDL_REVISION_1: u32 = 1;
    const SE_FILE_OBJECT: u32 = 1;
    const OWNER_SECURITY_INFORMATION: u32 = 0x0000_0001;
    const DACL_SECURITY_INFORMATION: u32 = 0x0000_0004;
    const PROTECTED_DACL_SECURITY_INFORMATION: u32 = 0x8000_0000;
    const ERROR_SUCCESS: u32 = 0;
    const ERROR_ALREADY_EXISTS: i32 = 183;
    const WIN_LOCAL_SYSTEM_SID: i32 = 22;
    const WIN_BUILTIN_ADMINISTRATORS_SID: i32 = 26;

    #[repr(C)]
    struct SecurityAttributes {
        n_length: u32,
        lp_security_descriptor: *mut c_void,
        b_inherit_handle: i32,
    }

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn CreateDirectoryW(
            lp_path_name: *const u16,
            lp_security_attributes: *const SecurityAttributes,
        ) -> i32;
        fn LocalFree(h_mem: *mut c_void) -> *mut c_void;
    }

    #[link(name = "advapi32")]
    unsafe extern "system" {
        fn ConvertStringSecurityDescriptorToSecurityDescriptorW(
            string_security_descriptor: *const u16,
            string_sd_revision: u32,
            security_descriptor: *mut *mut c_void,
            security_descriptor_size: *mut u32,
        ) -> i32;
        fn GetSecurityDescriptorDacl(
            p_security_descriptor: *mut c_void,
            lpb_dacl_present: *mut i32,
            p_dacl: *mut *mut c_void,
            lpb_dacl_defaulted: *mut i32,
        ) -> i32;
        fn SetNamedSecurityInfoW(
            p_object_name: *mut u16,
            object_type: u32,
            security_info: u32,
            psid_owner: *mut c_void,
            psid_group: *mut c_void,
            p_dacl: *mut c_void,
            p_sacl: *mut c_void,
        ) -> u32;
        fn GetNamedSecurityInfoW(
            p_object_name: *mut u16,
            object_type: u32,
            security_info: u32,
            ppsid_owner: *mut *mut c_void,
            ppsid_group: *mut *mut c_void,
            pp_dacl: *mut *mut c_void,
            pp_sacl: *mut *mut c_void,
            pp_security_descriptor: *mut *mut c_void,
        ) -> u32;
        fn IsWellKnownSid(p_sid: *mut c_void, well_known_sid_type: i32) -> i32;
    }

    struct OwnedSecurityDescriptor(*mut c_void);

    impl Drop for OwnedSecurityDescriptor {
        fn drop(&mut self) {
            if !self.0.is_null() {
                // SAFETY: Buffer allocated by ConvertStringSecurityDescriptorToSecurityDescriptorW
                // or GetNamedSecurityInfoW.
                // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
                unsafe { LocalFree(self.0) };
            }
        }
    }

    fn to_wide_os(value: &OsStr) -> io::Result<Vec<u16>> {
        let wide: Vec<u16> = value.encode_wide().collect();
        if wide.contains(&0) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "path contains interior NUL character",
            ));
        }
        let mut out = Vec::with_capacity(wide.len() + 1);
        out.extend_from_slice(&wide);
        out.push(0);
        Ok(out)
    }

    fn build_security_descriptor(sddl: &str) -> io::Result<OwnedSecurityDescriptor> {
        let wide = to_wide_os(OsStr::new(sddl))?;
        let mut sd: *mut c_void = null_mut();
        // SAFETY: `wide` is NUL-terminated UTF-16 and `sd` is a valid output slot.
        // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
        let ok = unsafe {
            ConvertStringSecurityDescriptorToSecurityDescriptorW(
                wide.as_ptr(),
                SDDL_REVISION_1,
                &mut sd,
                null_mut(),
            )
        };
        if ok == 0 || sd.is_null() {
            return Err(io::Error::last_os_error());
        }
        Ok(OwnedSecurityDescriptor(sd))
    }

    pub(super) fn apply_protected_sddl(path: &Path, sddl: &str) -> io::Result<()> {
        let sd = build_security_descriptor(sddl)?;
        let mut dacl_present = 0_i32;
        let mut dacl: *mut c_void = null_mut();
        let mut dacl_defaulted = 0_i32;
        // SAFETY: `sd.0` is a live security descriptor allocated above.
        // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
        let ok = unsafe {
            GetSecurityDescriptorDacl(sd.0, &mut dacl_present, &mut dacl, &mut dacl_defaulted)
        };
        if ok == 0 {
            return Err(io::Error::last_os_error());
        }
        if dacl_present == 0 || dacl.is_null() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "ADMIN_DIR_SDDL did not yield a present DACL",
            ));
        }

        let mut wide = to_wide_os(path.as_os_str())?;
        // SAFETY: `wide` is NUL-terminated UTF-16 and `dacl` lives inside `sd`.
        // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
        let status = unsafe {
            SetNamedSecurityInfoW(
                wide.as_mut_ptr(),
                SE_FILE_OBJECT,
                DACL_SECURITY_INFORMATION | PROTECTED_DACL_SECURITY_INFORMATION,
                null_mut(),
                null_mut(),
                dacl,
                null_mut(),
            )
        };
        if status != ERROR_SUCCESS {
            return Err(io::Error::from_raw_os_error(status as i32));
        }
        Ok(())
    }

    pub(super) fn ensure_admin_dir_with_sddl(admin_dir: &Path, sddl: &str) -> io::Result<()> {
        if let Some(af_dir) = admin_dir.parent() {
            if !af_dir.as_os_str().is_empty() && !af_dir.exists() {
                fs::create_dir_all(af_dir)?;
            }
        }
        if !admin_dir.exists() {
            let sd = build_security_descriptor(sddl)?;
            let sa = SecurityAttributes {
                n_length: size_of::<SecurityAttributes>() as u32,
                lp_security_descriptor: sd.0,
                b_inherit_handle: 0,
            };
            let wide = to_wide_os(admin_dir.as_os_str())?;
            // SAFETY: `wide` is NUL-terminated UTF-16 and `sa` references live `sd`.
            // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
            let ok = unsafe { CreateDirectoryW(wide.as_ptr(), &sa) };
            if ok == 0 {
                let err = io::Error::last_os_error();
                if err.raw_os_error() != Some(ERROR_ALREADY_EXISTS) {
                    return Err(err);
                }
            }
        }
        apply_protected_sddl(admin_dir, sddl)
    }

    pub(super) fn verify_admin_or_system_owner(path: &Path, label: &str) -> io::Result<()> {
        let mut wide = to_wide_os(path.as_os_str())?;
        let mut owner_sid: *mut c_void = null_mut();
        let mut sd_raw: *mut c_void = null_mut();
        // SAFETY: `wide` is NUL-terminated UTF-16; output pointers reference stack slots.
        // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
        let status = unsafe {
            GetNamedSecurityInfoW(
                wide.as_mut_ptr(),
                SE_FILE_OBJECT,
                OWNER_SECURITY_INFORMATION,
                &mut owner_sid,
                null_mut(),
                null_mut(),
                null_mut(),
                &mut sd_raw,
            )
        };
        if status != ERROR_SUCCESS {
            return Err(io::Error::from_raw_os_error(status as i32));
        }
        let _sd = OwnedSecurityDescriptor(sd_raw);
        if owner_sid.is_null() {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                format!("missing owner SID for {label} '{}'", path.display()),
            ));
        }
        // SAFETY: `owner_sid` points inside the live security descriptor `_sd`.
        // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
        let is_system = unsafe { IsWellKnownSid(owner_sid, WIN_LOCAL_SYSTEM_SID) } != 0;
        // SAFETY: `owner_sid` points inside the live security descriptor `_sd`.
        // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
        let is_admin = unsafe { IsWellKnownSid(owner_sid, WIN_BUILTIN_ADMINISTRATORS_SID) } != 0;
        if !is_system && !is_admin {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                format!(
                    "refusing untrusted {label} '{}': owner must be SYSTEM or Administrators",
                    path.display()
                ),
            ));
        }
        Ok(())
    }
}

#[cfg(not(windows))]
fn replace_file_atomic(src: &Path, dst: &Path) -> io::Result<()> {
    fs::rename(src, dst)
}

fn write_reg_value_json(out: &mut String, value: &RegValue) {
    match value {
        RegValue::Sz(s) => {
            out.push_str("{ \"type\": \"REG_SZ\", \"data\": ");
            write_json_string(out, s);
            out.push_str(" }");
        }
        RegValue::MultiSz(items) => {
            out.push_str("{ \"type\": \"REG_MULTI_SZ\", \"data\": [");
            for (idx, item) in items.iter().enumerate() {
                if idx > 0 {
                    out.push_str(", ");
                }
                write_json_string(out, item);
            }
            out.push_str("] }");
        }
        RegValue::Binary(bytes) => {
            out.push_str("{ \"type\": \"REG_BINARY\", \"data\": ");
            write_json_string(out, &base64_encode(bytes));
            out.push_str(" }");
        }
        RegValue::Dword(v) => {
            let _ = write!(out, "{{ \"type\": \"REG_DWORD\", \"data\": {v} }}");
        }
    }
}

fn parse_endpoint_record(value: &JsonValue) -> Result<EndpointRecord, String> {
    let obj = value
        .as_object()
        .ok_or_else(|| "endpoint record must be a JSON object".to_string())?;
    let endpoint_id = normalize_guid(expect_str(obj, "endpoint_id")?)?;
    let slot = expect_str(obj, "slot")?.parse::<ApoSlot>()?;
    let installed_clsid = normalize_guid(expect_str(obj, "installed_clsid")?)?;
    let aec_enabled = expect_bool(obj, "aec_enabled")?;
    let raw_disabled = expect_bool(obj, "raw_disabled")?;
    Ok(EndpointRecord {
        endpoint_id,
        slot,
        installed_clsid,
        aec_enabled,
        raw_disabled,
    })
}

fn parse_journal_entry(value: &JsonValue) -> Result<JournalEntry, String> {
    let obj = value
        .as_object()
        .ok_or_else(|| "journal entry must be a JSON object".to_string())?;
    let key_path = expect_str(obj, "key_path")?.to_string();
    let value_name = expect_str(obj, "value_name")?.to_string();
    let prior_val = obj
        .get("prior")
        .ok_or_else(|| "journal entry missing 'prior' field".to_string())?;
    let prior = match prior_val {
        JsonValue::Null => None,
        JsonValue::Object(pobj) => Some(parse_reg_value(pobj)?),
        _ => return Err("journal entry 'prior' must be null or object".to_string()),
    };
    Ok(JournalEntry {
        key_path,
        value_name,
        prior,
    })
}

fn parse_reg_value(obj: &BTreeMap<String, JsonValue>) -> Result<RegValue, String> {
    let ty = expect_str(obj, "type")?;
    let data = obj
        .get("data")
        .ok_or_else(|| "RegValue missing 'data' field".to_string())?;
    match ty {
        "REG_SZ" => Ok(RegValue::Sz(
            data.as_string()
                .ok_or_else(|| "REG_SZ data must be a string".to_string())?
                .to_string(),
        )),
        "REG_MULTI_SZ" => {
            let items = data
                .as_array()
                .ok_or_else(|| "REG_MULTI_SZ data must be an array".to_string())?
                .iter()
                .map(|v| {
                    v.as_string()
                        .map(str::to_string)
                        .ok_or_else(|| "REG_MULTI_SZ item must be a string".to_string())
                })
                .collect::<Result<Vec<_>, _>>()?;
            Ok(RegValue::MultiSz(items))
        }
        "REG_BINARY" => {
            let b64 = data
                .as_string()
                .ok_or_else(|| "REG_BINARY data must be a base64 string".to_string())?;
            Ok(RegValue::Binary(base64_decode(b64)?))
        }
        "REG_DWORD" => {
            let num = data
                .as_u64()
                .ok_or_else(|| "REG_DWORD data must be an unsigned integer".to_string())?;
            let dword =
                u32::try_from(num).map_err(|_| "REG_DWORD value exceeds u32".to_string())?;
            Ok(RegValue::Dword(dword))
        }
        other => Err(format!("unsupported registry value type '{other}'")),
    }
}

// ---- Zero-dependency RFC 4648 base64 codec ----

const B64_ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

/// Encode raw bytes as standard padded base64 (RFC 4648).
pub fn base64_encode(input: &[u8]) -> String {
    let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
    let mut idx = 0_usize;
    while idx + 3 <= input.len() {
        let n = (u32::from(input[idx]) << 16)
            | (u32::from(input[idx + 1]) << 8)
            | u32::from(input[idx + 2]);
        out.push(B64_ALPHABET[((n >> 18) & 0x3F) as usize] as char);
        out.push(B64_ALPHABET[((n >> 12) & 0x3F) as usize] as char);
        out.push(B64_ALPHABET[((n >> 6) & 0x3F) as usize] as char);
        out.push(B64_ALPHABET[(n & 0x3F) as usize] as char);
        idx += 3;
    }
    let rem = input.len() - idx;
    if rem == 1 {
        let n = u32::from(input[idx]) << 16;
        out.push(B64_ALPHABET[((n >> 18) & 0x3F) as usize] as char);
        out.push(B64_ALPHABET[((n >> 12) & 0x3F) as usize] as char);
        out.push('=');
        out.push('=');
    } else if rem == 2 {
        let n = (u32::from(input[idx]) << 16) | (u32::from(input[idx + 1]) << 8);
        out.push(B64_ALPHABET[((n >> 18) & 0x3F) as usize] as char);
        out.push(B64_ALPHABET[((n >> 12) & 0x3F) as usize] as char);
        out.push(B64_ALPHABET[((n >> 6) & 0x3F) as usize] as char);
        out.push('=');
    }
    out
}

fn b64_val(b: u8) -> Result<u8, String> {
    match b {
        b'A'..=b'Z' => Ok(b - b'A'),
        b'a'..=b'z' => Ok(b - b'a' + 26),
        b'0'..=b'9' => Ok(b - b'0' + 52),
        b'+' => Ok(62),
        b'/' => Ok(63),
        _ => Err(format!("invalid base64 byte 0x{b:02X}")),
    }
}

/// Decode standard padded base64 (RFC 4648), rejecting malformed padding or
/// non-canonical characters.
pub fn base64_decode(input: &str) -> Result<Vec<u8>, String> {
    if input.is_empty() {
        return Ok(Vec::new());
    }
    let bytes = input.as_bytes();
    if !bytes.len().is_multiple_of(4) {
        return Err(format!("invalid base64 length {}", bytes.len()));
    }
    let mut out = Vec::with_capacity((bytes.len() / 4) * 3);
    let chunks = bytes.len() / 4;
    for chunk_idx in 0..chunks {
        let base = chunk_idx * 4;
        let is_last = chunk_idx + 1 == chunks;
        let c0 = b64_val(bytes[base])?;
        let c1 = b64_val(bytes[base + 1])?;
        let b2 = bytes[base + 2];
        let b3 = bytes[base + 3];

        if b2 == b'=' {
            if !is_last || b3 != b'=' {
                return Err("invalid base64 padding".to_string());
            }
            if (c1 & 0x0F) != 0 {
                return Err("non-zero base64 padding bits".to_string());
            }
            out.push((c0 << 2) | (c1 >> 4));
        } else if b3 == b'=' {
            if !is_last {
                return Err("invalid base64 padding".to_string());
            }
            let c2 = b64_val(b2)?;
            if (c2 & 0x03) != 0 {
                return Err("non-zero base64 padding bits".to_string());
            }
            out.push((c0 << 2) | (c1 >> 4));
            out.push((c1 << 4) | (c2 >> 2));
        } else {
            let c2 = b64_val(b2)?;
            let c3 = b64_val(b3)?;
            out.push((c0 << 2) | (c1 >> 4));
            out.push((c1 << 4) | (c2 >> 2));
            out.push((c2 << 6) | c3);
        }
    }
    Ok(out)
}

// ---- Zero-dependency JSON serializer & parser ----

/// Write a properly escaped JSON string literal (including surrounding quotes).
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

#[derive(Debug, Clone, PartialEq, Eq)]
enum JsonValue {
    Null,
    Bool(bool),
    Uint(u64),
    String(String),
    Array(Vec<JsonValue>),
    Object(BTreeMap<String, JsonValue>),
}

impl JsonValue {
    fn as_object(&self) -> Option<&BTreeMap<String, JsonValue>> {
        match self {
            Self::Object(map) => Some(map),
            _ => None,
        }
    }

    fn as_array(&self) -> Option<&[JsonValue]> {
        match self {
            Self::Array(items) => Some(items),
            _ => None,
        }
    }

    fn as_string(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s.as_str()),
            _ => None,
        }
    }

    fn as_u64(&self) -> Option<u64> {
        match self {
            Self::Uint(v) => Some(*v),
            _ => None,
        }
    }

    fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(v) => Some(*v),
            _ => None,
        }
    }
}

fn expect_str<'a>(obj: &'a BTreeMap<String, JsonValue>, key: &str) -> Result<&'a str, String> {
    obj.get(key)
        .and_then(JsonValue::as_string)
        .ok_or_else(|| format!("missing or non-string field '{key}'"))
}

fn expect_bool(obj: &BTreeMap<String, JsonValue>, key: &str) -> Result<bool, String> {
    obj.get(key)
        .and_then(JsonValue::as_bool)
        .ok_or_else(|| format!("missing or non-bool field '{key}'"))
}

fn expect_u64(obj: &BTreeMap<String, JsonValue>, key: &str) -> Result<u64, String> {
    obj.get(key)
        .and_then(JsonValue::as_u64)
        .ok_or_else(|| format!("missing or non-integer field '{key}'"))
}

fn expect_array<'a>(
    obj: &'a BTreeMap<String, JsonValue>,
    key: &str,
) -> Result<&'a [JsonValue], String> {
    obj.get(key)
        .and_then(JsonValue::as_array)
        .ok_or_else(|| format!("missing or non-array field '{key}'"))
}

struct JsonParser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> JsonParser<'a> {
    fn new(input: &'a str) -> Self {
        Self {
            bytes: input.as_bytes(),
            pos: 0,
        }
    }

    fn is_eof(&self) -> bool {
        self.pos >= self.bytes.len()
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn skip_ws(&mut self) {
        while let Some(b) = self.peek() {
            if matches!(b, b' ' | b'\t' | b'\r' | b'\n') {
                self.pos += 1;
            } else {
                break;
            }
        }
    }

    fn expect_byte(&mut self, expected: u8) -> Result<(), String> {
        match self.peek() {
            Some(b) if b == expected => {
                self.pos += 1;
                Ok(())
            }
            Some(b) => Err(format!(
                "expected '{}' at byte {}, found '{}'",
                expected as char, self.pos, b as char
            )),
            None => Err(format!(
                "expected '{}' at byte {}, found EOF",
                expected as char, self.pos
            )),
        }
    }

    fn parse_literal(&mut self, lit: &[u8]) -> Result<(), String> {
        if self.bytes.len().saturating_sub(self.pos) < lit.len()
            || &self.bytes[self.pos..self.pos + lit.len()] != lit
        {
            return Err(format!("invalid literal at byte {}", self.pos));
        }
        self.pos += lit.len();
        Ok(())
    }

    fn parse_value(&mut self, depth: usize) -> Result<JsonValue, String> {
        if depth > MAX_JSON_DEPTH {
            return Err("JSON nesting depth limit exceeded".to_string());
        }
        self.skip_ws();
        match self.peek() {
            Some(b'{') => self.parse_object(depth + 1),
            Some(b'[') => self.parse_array(depth + 1),
            Some(b'"') => self.parse_string().map(JsonValue::String),
            Some(b't') => {
                self.parse_literal(b"true")?;
                Ok(JsonValue::Bool(true))
            }
            Some(b'f') => {
                self.parse_literal(b"false")?;
                Ok(JsonValue::Bool(false))
            }
            Some(b'n') => {
                self.parse_literal(b"null")?;
                Ok(JsonValue::Null)
            }
            Some(b'0'..=b'9') => self.parse_uint().map(JsonValue::Uint),
            Some(b) => Err(format!("unexpected byte '{}' at {}", b as char, self.pos)),
            None => Err("unexpected EOF while parsing JSON value".to_string()),
        }
    }

    fn parse_object(&mut self, depth: usize) -> Result<JsonValue, String> {
        self.expect_byte(b'{')?;
        let mut map = BTreeMap::new();
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(JsonValue::Object(map));
        }
        loop {
            self.skip_ws();
            let key = self.parse_string()?;
            self.skip_ws();
            self.expect_byte(b':')?;
            let val = self.parse_value(depth)?;
            map.insert(key, val);
            self.skip_ws();
            match self.peek() {
                Some(b',') => {
                    self.pos += 1;
                }
                Some(b'}') => {
                    self.pos += 1;
                    break;
                }
                _ => {
                    return Err(format!(
                        "expected ',' or '}}' in JSON object at byte {}",
                        self.pos
                    ));
                }
            }
        }
        Ok(JsonValue::Object(map))
    }

    fn parse_array(&mut self, depth: usize) -> Result<JsonValue, String> {
        self.expect_byte(b'[')?;
        let mut items = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(JsonValue::Array(items));
        }
        loop {
            items.push(self.parse_value(depth)?);
            self.skip_ws();
            match self.peek() {
                Some(b',') => {
                    self.pos += 1;
                }
                Some(b']') => {
                    self.pos += 1;
                    break;
                }
                _ => {
                    return Err(format!(
                        "expected ',' or ']' in JSON array at byte {}",
                        self.pos
                    ));
                }
            }
        }
        Ok(JsonValue::Array(items))
    }

    fn parse_uint(&mut self) -> Result<u64, String> {
        let start = self.pos;
        while let Some(b'0'..=b'9') = self.peek() {
            self.pos += 1;
        }
        if self.pos == start {
            return Err(format!("expected integer at byte {}", self.pos));
        }
        let text = std::str::from_utf8(&self.bytes[start..self.pos])
            .map_err(|_| "invalid UTF-8 in integer".to_string())?;
        if text.len() > 1 && text.starts_with('0') {
            return Err(format!("leading zeros disallowed in JSON number '{text}'"));
        }
        text.parse::<u64>()
            .map_err(|_| format!("invalid unsigned integer '{text}'"))
    }

    fn parse_hex4(&mut self) -> Result<u16, String> {
        if self.bytes.len().saturating_sub(self.pos) < 4 {
            return Err("truncated \\uXXXX escape".to_string());
        }
        let slice = std::str::from_utf8(&self.bytes[self.pos..self.pos + 4])
            .map_err(|_| "invalid UTF-8 in \\uXXXX escape".to_string())?;
        self.pos += 4;
        u16::from_str_radix(slice, 16).map_err(|_| format!("invalid \\uXXXX escape '{slice}'"))
    }

    fn parse_string(&mut self) -> Result<String, String> {
        self.expect_byte(b'"')?;
        let mut out = String::new();
        loop {
            let Some(b) = self.peek() else {
                return Err("unterminated JSON string".to_string());
            };
            match b {
                b'"' => {
                    self.pos += 1;
                    return Ok(out);
                }
                b'\\' => {
                    self.pos += 1;
                    let esc = self
                        .peek()
                        .ok_or_else(|| "unterminated JSON escape".to_string())?;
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
                            if (0xD800..=0xDBFF).contains(&code) {
                                if self.bytes.len().saturating_sub(self.pos) < 2
                                    || self.bytes[self.pos] != b'\\'
                                    || self.bytes[self.pos + 1] != b'u'
                                {
                                    return Err("missing low surrogate in JSON string".to_string());
                                }
                                self.pos += 2;
                                let low = self.parse_hex4()?;
                                if !(0xDC00..=0xDFFF).contains(&low) {
                                    return Err("invalid low surrogate in JSON string".to_string());
                                }
                                let scalar = 0x10000
                                    + ((u32::from(code) - 0xD800) << 10)
                                    + (u32::from(low) - 0xDC00);
                                let ch = char::from_u32(scalar)
                                    .ok_or_else(|| "invalid Unicode scalar".to_string())?;
                                out.push(ch);
                            } else if (0xDC00..=0xDFFF).contains(&code) {
                                return Err("unexpected low surrogate in JSON string".to_string());
                            } else {
                                let ch = char::from_u32(u32::from(code))
                                    .ok_or_else(|| "invalid Unicode scalar".to_string())?;
                                out.push(ch);
                            }
                        }
                        other => return Err(format!("invalid JSON escape '\\{}'", other as char)),
                    }
                }
                0x00..=0x1F => {
                    return Err("unescaped control character in JSON string".to_string());
                }
                _ => {
                    let start = self.pos;
                    while let Some(c) = self.peek() {
                        if c == b'"' || c == b'\\' || c < 0x20 {
                            break;
                        }
                        self.pos += 1;
                    }
                    let slice = std::str::from_utf8(&self.bytes[start..self.pos])
                        .map_err(|_| "invalid UTF-8 in JSON string".to_string())?;
                    out.push_str(slice);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::clsid::{AUDIOFORGE_AEC_MFX_APO_CLSID, AUDIOFORGE_CAPTURE_APO_CLSID};

    #[test]
    fn base64_round_trips_all_remainders_and_rejects_bad_input() {
        for sample in [
            b"".as_slice(),
            b"f",
            b"fo",
            b"foo",
            b"foob",
            b"fooba",
            b"foobar",
            &[
                0x0B, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0xFF, 0xFF, 0x00, 0x00,
            ],
        ] {
            let encoded = base64_encode(sample);
            let decoded = base64_decode(&encoded).unwrap();
            assert_eq!(decoded.as_slice(), sample);
        }
        assert!(base64_decode("abc").is_err());
        assert!(base64_decode("ab$d").is_err());
        assert!(base64_decode("AB==ABCD").is_err());
    }

    #[test]
    fn journal_json_round_trips_all_reg_value_variants() {
        let mut journal = RollbackJournal::new();
        journal.add_installed_clsid(AUDIOFORGE_CAPTURE_APO_CLSID);
        journal.add_installed_clsid(AUDIOFORGE_AEC_MFX_APO_CLSID);
        // Duplicate (different case) must not be added twice.
        journal.add_installed_clsid(&AUDIOFORGE_CAPTURE_APO_CLSID.to_ascii_lowercase());
        assert_eq!(journal.installed_clsids.len(), 2);

        journal.upsert_endpoint(EndpointRecord {
            endpoint_id: "{11111111-2222-3333-4444-555555555555}".to_string(),
            slot: ApoSlot::Mfx,
            installed_clsid: AUDIOFORGE_AEC_MFX_APO_CLSID.to_string(),
            aec_enabled: true,
            raw_disabled: true,
        });

        journal.record_prior_once(
            r"SOFTWARE\Test\Key",
            "sz_val",
            Some(RegValue::Sz("quote\"slash\\nl\n".to_string())),
        );
        journal.record_prior_once(
            r"SOFTWARE\Test\Key",
            "multi_val",
            Some(RegValue::MultiSz(vec![
                "{AAAA}".to_string(),
                "{BBBB}".to_string(),
            ])),
        );
        journal.record_prior_once(
            r"SOFTWARE\Test\Key",
            "bin_val",
            Some(RegValue::Binary(vec![
                0x0B, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0xFF, 0xFF, 0x00, 0x00,
            ])),
        );
        journal.record_prior_once(
            r"SOFTWARE\Test\Key",
            "dword_val",
            Some(RegValue::Dword(0xDEAD_BEEF)),
        );
        journal.record_prior_once(r"SOFTWARE\Test\Key", "missing_val", None);

        // Recording again for the same key/value must NOT overwrite original snapshot.
        journal.record_prior_once(
            r"software\test\key",
            "SZ_VAL",
            Some(RegValue::Sz("overwritten".to_string())),
        );

        let json = journal.to_json();
        let parsed = RollbackJournal::from_json(&json).unwrap();
        assert_eq!(parsed, journal);
        assert_eq!(
            parsed.find_prior(r"SOFTWARE\Test\Key", "sz_val"),
            Some(&Some(RegValue::Sz("quote\"slash\\nl\n".to_string())))
        );
    }

    #[test]
    fn journal_save_atomic_persists_and_loads_cleanly() {
        let dir = std::env::temp_dir().join(format!(
            "audioforge-apo-ctl-journal-test-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        let path = dir.join("apo-rollback.json");

        assert_eq!(RollbackJournal::load(&path).unwrap(), None);

        let mut journal = RollbackJournal::new();
        journal.add_installed_clsid(AUDIOFORGE_CAPTURE_APO_CLSID);
        journal.record_prior_once(r"SOFTWARE\Example", "Value", Some(RegValue::Dword(42)));
        journal.save_atomic(&path).unwrap();

        let loaded = RollbackJournal::load(&path).unwrap().unwrap();
        assert_eq!(loaded, journal);

        // Second atomic save replaces cleanly without leaving temp files.
        journal.record_prior_once(r"SOFTWARE\Example", "Second", None);
        journal.save_atomic(&path).unwrap();
        let reloaded = RollbackJournal::load(&path).unwrap().unwrap();
        assert_eq!(reloaded, journal);

        let entries: Vec<_> = fs::read_dir(&dir).unwrap().collect();
        assert_eq!(entries.len(), 1);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn default_journal_path_uses_admin_subdirectory() {
        let path = default_journal_path();
        let norm = normalize_path_for_compare(&path);
        assert!(
            norm.ends_with(&DEFAULT_JOURNAL_REL_PATH.to_ascii_lowercase()),
            "expected '{norm}' to end with '{DEFAULT_JOURNAL_REL_PATH}'"
        );
        assert_eq!(ADMIN_DIR_SDDL, "D:P(A;OICI;GA;;;SY)(A;OICI;GA;;;BA)");
    }

    #[test]
    fn json_parser_rejects_bad_schema_and_trailing_tokens() {
        let mut journal = RollbackJournal::new();
        journal.schema_version = 99;
        let bad = journal.to_json();
        assert!(RollbackJournal::from_json(&bad).is_err());

        let valid = RollbackJournal::new().to_json();
        assert!(RollbackJournal::from_json(&format!("{valid} {{}}")).is_err());
    }
}
