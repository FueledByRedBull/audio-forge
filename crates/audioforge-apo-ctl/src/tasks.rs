//! Fixed-command SYSTEM scheduled task XML generation and `schtasks.exe`
//! helpers for self-healing APO registration.
//!
//! Security invariant: scheduled tasks MUST point strictly to an admin-owned
//! `%ProgramFiles%\AudioForge\apo\audioforge-apo-ctl.exe` binary and pass only
//! fixed literal arguments (`"repair"` or `"reconcile"`). No shell wrappers
//! (`cmd.exe`, `powershell.exe`) and no user-writable paths are permitted.

use std::fs::{self, File};
use std::io;
use std::path::{Path, PathBuf};

/// Required APO binaries that must exist in `source_dir` when staging.
const REQUIRED_APO_BINARIES: [&str; 2] = ["audioforge_apo.dll", "audioforge-apo-ctl.exe"];
/// Optional runtime DLLs staged alongside the APO binaries when present.
const OPTIONAL_APO_DLLS: [&str; 2] = ["onnxruntime.dll", "onnxruntime_providers_shared.dll"];
/// Allowlisted model files staged into `<target_dir>\models\` when present.
const ALLOWLISTED_APO_MODELS: [&str; 3] = [
    "DeepFilterNet3_ll_ort.afdf",
    "DeepFilterNet3_ort.afdf",
    "silero_vad.onnx",
];

#[cfg(windows)]
const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x0400;

/// Task name for boot / UAC-free repair of `FxProperties`.
pub const TASK_REPAIR_NAME: &str = "AudioForgeApoRepair";
/// Task name for periodic / post-update journal reconciliation.
pub const TASK_RECONCILE_NAME: &str = "AudioForgeApoReconcile";

/// Default canonical admin-owned directory for APO binaries and models.
pub const CANONICAL_APO_DIR: &str = r"C:\Program Files\AudioForge\apo";
/// Default canonical path for `audioforge-apo-ctl.exe`.
pub const CANONICAL_CTL_EXE: &str = r"C:\Program Files\AudioForge\apo\audioforge-apo-ctl.exe";
/// Default canonical path for `audioforge_apo.dll`.
pub const CANONICAL_APO_DLL: &str = r"C:\Program Files\AudioForge\apo\audioforge_apo.dll";

/// Fixed, argument-locked SYSTEM scheduled tasks managed by AudioForge.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FixedTask {
    Repair,
    Reconcile,
}

impl FixedTask {
    /// Registered Windows Task Scheduler task name.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Repair => TASK_REPAIR_NAME,
            Self::Reconcile => TASK_RECONCILE_NAME,
        }
    }

    /// Fixed literal CLI argument passed to `audioforge-apo-ctl.exe`.
    pub const fn argument(self) -> &'static str {
        match self {
            Self::Repair => "repair",
            Self::Reconcile => "reconcile",
        }
    }

    /// Human-readable description stored inside the task XML.
    pub const fn description(self) -> &'static str {
        match self {
            Self::Repair => "AudioForge APO self-healing repair for capture endpoint FxProperties.",
            Self::Reconcile => {
                "AudioForge APO journal reconciliation preserving third-party APO registrations."
            }
        }
    }

    /// All managed tasks.
    pub const ALL: [Self; 2] = [Self::Repair, Self::Reconcile];
}

/// Resolve the canonical `%ProgramFiles%\AudioForge\apo` directory.
pub fn canonical_program_files_apo_dir() -> PathBuf {
    if let Some(pf) = std::env::var_os("ProgramFiles").and_then(|v| v.into_string().ok()) {
        if is_local_drive_absolute(&pf) {
            let trimmed = pf.trim_end_matches(['\\', '/']);
            return PathBuf::from(format!(r"{trimmed}\AudioForge\apo"));
        }
    }
    PathBuf::from(CANONICAL_APO_DIR)
}

/// Check that a Windows path starts with an ASCII drive letter and `:\`.
fn is_local_drive_absolute(raw: &str) -> bool {
    let bytes = raw.as_bytes();
    bytes.len() >= 3
        && bytes[0].is_ascii_alphabetic()
        && bytes[1] == b':'
        && (bytes[2] == b'\\' || bytes[2] == b'/')
}

/// Reject paths that are relative, UNC, contain traversal or shell metachars,
/// have the wrong filename, or lie outside `%ProgramFiles%\AudioForge\apo\`.
pub fn validate_program_files_binary(
    exe_path: &Path,
    expected_filename: &str,
) -> Result<String, String> {
    let raw = exe_path
        .to_str()
        .ok_or_else(|| "binary path must be valid UTF-8".to_string())?
        .trim();

    if raw.is_empty() {
        return Err("binary path must not be empty".to_string());
    }
    if raw.starts_with(r"\\") || raw.starts_with("//") {
        return Err(format!("UNC binary path is not allowed: '{raw}'"));
    }
    if !is_local_drive_absolute(raw) {
        return Err(format!(
            "binary path must be an absolute local drive path: '{raw}'"
        ));
    }
    if raw
        .chars()
        .any(|c| c.is_control() || matches!(c, '"' | '\'' | ';' | '&' | '|' | '<' | '>' | '`'))
    {
        return Err(format!(
            "binary path contains disallowed characters: '{raw}'"
        ));
    }

    // Normalize slashes purely for strict structural comparison (never touch filesystem).
    let normalized = raw.replace('/', "\\");
    if normalized.split('\\').any(|seg| seg == ".." || seg == ".") {
        return Err(format!(
            "binary path must not contain '.' or '..' segments: '{raw}'"
        ));
    }
    let lower = normalized.to_ascii_lowercase();
    let expected_suffix = format!(
        r"\audioforge\apo\{}",
        expected_filename.to_ascii_lowercase()
    );

    // Build allowlisted base directories (`C:\Program Files` and active `%ProgramFiles%`).
    let mut allowed_prefixes = vec![r"c:\program files".to_string()];
    if let Some(pf) = std::env::var_os("ProgramFiles").and_then(|v| v.into_string().ok()) {
        if is_local_drive_absolute(&pf) {
            let pf_norm = pf
                .replace('/', "\\")
                .trim_end_matches('\\')
                .to_ascii_lowercase();
            // Refuse a spoofed %ProgramFiles% pointing into a user-writable directory.
            let suspicious = pf_norm.contains(r"\users\")
                || pf_norm.contains(r"\appdata\")
                || pf_norm.contains(r"\temp")
                || pf_norm.contains(r"\programdata\");
            if !suspicious && !allowed_prefixes.contains(&pf_norm) {
                allowed_prefixes.push(pf_norm);
            }
        }
    }

    let matches_allowed = allowed_prefixes.iter().any(|prefix| {
        let expected_full = format!("{prefix}{expected_suffix}");
        lower == expected_full
    });

    if !matches_allowed {
        return Err(format!(
            "binary path must be strictly '%ProgramFiles%\\AudioForge\\apo\\{expected_filename}', got '{normalized}'"
        ));
    }

    Ok(normalized)
}

/// Escape text for safe inclusion in XML element content.
pub fn xml_escape(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for ch in input.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&apos;"),
            c => out.push(c),
        }
    }
    out
}

/// Encode an XML string as UTF-16LE with BOM (required by Windows `schtasks.exe`
/// when importing `encoding="UTF-16"` task XML files).
pub fn encode_utf16le_bom(text: &str) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(2 + text.len() * 2);
    bytes.extend_from_slice(&[0xFF, 0xFE]);
    for unit in text.encode_utf16() {
        bytes.extend_from_slice(&unit.to_le_bytes());
    }
    bytes
}

/// Render a Windows Task Scheduler 1.2 XML definition for a fixed SYSTEM task.
///
/// Validates `exe_path` strictly against `%ProgramFiles%\AudioForge\apo\audioforge-apo-ctl.exe`.
pub fn render_task_xml(task: FixedTask, exe_path: &Path) -> Result<String, String> {
    let validated = validate_program_files_binary(exe_path, "audioforge-apo-ctl.exe")?;
    let command = xml_escape(&validated);
    let arguments = xml_escape(task.argument());
    let description = xml_escape(task.description());
    let uri = xml_escape(&format!(r"\{}", task.name()));

    let triggers = match task {
        FixedTask::Repair => {
            "    <BootTrigger>\n      <Enabled>true</Enabled>\n    </BootTrigger>"
        }
        FixedTask::Reconcile => {
            "    <BootTrigger>\n      <Enabled>true</Enabled>\n      <Delay>PT2M</Delay>\n    </BootTrigger>\n    <CalendarTrigger>\n      <StartBoundary>2026-01-01T03:00:00</StartBoundary>\n      <Enabled>true</Enabled>\n      <ScheduleByDay>\n        <DaysInterval>1</DaysInterval>\n      </ScheduleByDay>\n    </CalendarTrigger>"
        }
    };

    Ok(format!(
        "<?xml version=\"1.0\" encoding=\"UTF-16\"?>\n\
<Task version=\"1.2\" xmlns=\"http://schemas.microsoft.com/windows/2004/02/mit/task\">\n\
  <RegistrationInfo>\n\
    <Author>AudioForge</Author>\n\
    <Description>{description}</Description>\n\
    <URI>{uri}</URI>\n\
  </RegistrationInfo>\n\
  <Triggers>\n\
{triggers}\n\
  </Triggers>\n\
  <Principals>\n\
    <Principal id=\"Author\">\n\
      <UserId>S-1-5-18</UserId>\n\
      <RunLevel>HighestAvailable</RunLevel>\n\
    </Principal>\n\
  </Principals>\n\
  <Settings>\n\
    <MultipleInstancesPolicy>IgnoreNew</MultipleInstancesPolicy>\n\
    <DisallowStartIfOnBatteries>false</DisallowStartIfOnBatteries>\n\
    <StopIfGoingOnBatteries>false</StopIfGoingOnBatteries>\n\
    <AllowHardTerminate>true</AllowHardTerminate>\n\
    <StartWhenAvailable>true</StartWhenAvailable>\n\
    <RunOnlyIfNetworkAvailable>false</RunOnlyIfNetworkAvailable>\n\
    <AllowStartOnDemand>true</AllowStartOnDemand>\n\
    <Enabled>true</Enabled>\n\
    <Hidden>false</Hidden>\n\
    <ExecutionTimeLimit>PT2M</ExecutionTimeLimit>\n\
    <Priority>7</Priority>\n\
  </Settings>\n\
  <Actions Context=\"Author\">\n\
    <Exec>\n\
      <Command>{command}</Command>\n\
      <Arguments>{arguments}</Arguments>\n\
    </Exec>\n\
  </Actions>\n\
</Task>\n"
    ))
}

/// Build a unique temporary task XML path strictly inside an admin-owned directory.
pub fn task_xml_temp_path(admin_dir: &Path, task: FixedTask, pid: u32, nonce: u64) -> PathBuf {
    admin_dir.join(format!("audioforge-task-{}-{pid}-{nonce}.xml", task.name()))
}

fn reject_reparse_point(path: &Path, label: &str) -> Result<fs::Metadata, String> {
    let meta = fs::symlink_metadata(path)
        .map_err(|e| format!("failed to inspect {label} '{}': {e}", path.display()))?;
    if meta.file_type().is_symlink() {
        return Err(format!("refusing symlink for {label} '{}'", path.display()));
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        if (meta.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT) != 0 {
            return Err(format!(
                "refusing reparse point for {label} '{}'",
                path.display()
            ));
        }
    }
    Ok(meta)
}

fn reject_reparse_point_if_exists(
    path: &Path,
    label: &str,
) -> Result<Option<fs::Metadata>, String> {
    match fs::symlink_metadata(path) {
        Ok(meta) => {
            if meta.file_type().is_symlink() {
                return Err(format!("refusing symlink for {label} '{}'", path.display()));
            }
            #[cfg(windows)]
            {
                use std::os::windows::fs::MetadataExt;
                if (meta.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT) != 0 {
                    return Err(format!(
                        "refusing reparse point for {label} '{}'",
                        path.display()
                    ));
                }
            }
            Ok(Some(meta))
        }
        Err(err) if err.kind() == io::ErrorKind::NotFound => Ok(None),
        Err(err) => Err(format!(
            "failed to inspect {label} '{}': {err}",
            path.display()
        )),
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

#[cfg(not(windows))]
fn replace_file_atomic(src: &Path, dst: &Path) -> io::Result<()> {
    fs::rename(src, dst)
}

fn atomic_stage_file(src: &Path, dst: &Path) -> Result<(), String> {
    use std::io::Write;

    struct Cleanup(Option<PathBuf>);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            if let Some(path) = self.0.take() {
                let _ = fs::remove_file(path);
            }
        }
    }

    let src_meta = reject_reparse_point(src, "source file")?;
    if !src_meta.is_file() {
        return Err(format!(
            "source path '{}' is not a regular file",
            src.display()
        ));
    }

    let dst_meta = reject_reparse_point_if_exists(dst, "target file")?;
    if let Some(ref meta) = dst_meta {
        if meta.is_dir() {
            return Err(format!(
                "target path '{}' is a directory, expected a file",
                dst.display()
            ));
        }
    }

    let src_canon = fs::canonicalize(src)
        .map_err(|e| format!("failed to canonicalize source '{}': {e}", src.display()))?;
    if dst_meta.is_some() {
        let dst_canon = fs::canonicalize(dst)
            .map_err(|e| format!("failed to canonicalize target '{}': {e}", dst.display()))?;
        if src_canon == dst_canon {
            return Ok(());
        }
    }

    let parent = dst
        .parent()
        .ok_or_else(|| format!("target path '{}' has no parent directory", dst.display()))?;
    let file_name = dst
        .file_name()
        .and_then(|n| n.to_str())
        .ok_or_else(|| format!("target path '{}' has invalid file name", dst.display()))?;
    let temp_path = parent.join(format!("{file_name}.tmp.{}", std::process::id()));

    if reject_reparse_point_if_exists(&temp_path, "staging temp file")?.is_some() {
        fs::remove_file(&temp_path).map_err(|e| {
            format!(
                "failed to remove stale staging temp file '{}': {e}",
                temp_path.display()
            )
        })?;
    }

    let mut input = File::open(src)
        .map_err(|e| format!("failed to open source file '{}': {e}", src.display()))?;
    let mut output = File::options()
        .write(true)
        .create_new(true)
        .open(&temp_path)
        .map_err(|e| {
            format!(
                "failed to create staging temp file '{}': {e}",
                temp_path.display()
            )
        })?;
    let mut cleanup = Cleanup(Some(temp_path.clone()));

    io::copy(&mut input, &mut output).map_err(|e| {
        format!(
            "failed to copy '{}' to '{}': {e}",
            src.display(),
            temp_path.display()
        )
    })?;
    output
        .flush()
        .map_err(|e| format!("failed to flush '{}': {e}", temp_path.display()))?;
    output
        .sync_all()
        .map_err(|e| format!("failed to sync '{}': {e}", temp_path.display()))?;
    drop(output);

    replace_file_atomic(&temp_path, dst).map_err(|e| {
        format!(
            "failed to replace '{}' with '{}': {e}",
            dst.display(),
            temp_path.display()
        )
    })?;
    cleanup.0 = None;
    Ok(())
}

/// Atomically stage `audioforge_apo.dll`, `audioforge-apo-ctl.exe`, optional
/// ONNX Runtime DLLs, and allowlisted models from `source_dir` into
/// `target_dir` (typically `%ProgramFiles%\AudioForge\apo`).
///
/// Rejects symlinks and Windows reparse points on source and target paths,
/// skips self-copy when canonical source and target match, and returns the
/// canonical path to `<target_dir>\audioforge_apo.dll`.
pub fn stage_apo_binaries(source_dir: &Path, target_dir: &Path) -> Result<PathBuf, String> {
    let src_dir_meta = reject_reparse_point(source_dir, "source directory")?;
    if !src_dir_meta.is_dir() {
        return Err(format!(
            "source directory '{}' is not a directory",
            source_dir.display()
        ));
    }

    if let Some(target_meta) = reject_reparse_point_if_exists(target_dir, "target directory")? {
        if !target_meta.is_dir() {
            return Err(format!(
                "target path '{}' exists and is not a directory",
                target_dir.display()
            ));
        }
    }

    for name in REQUIRED_APO_BINARIES {
        let src = source_dir.join(name);
        let meta = reject_reparse_point(&src, "required source binary")?;
        if !meta.is_file() {
            return Err(format!(
                "required source binary '{}' is not a regular file",
                src.display()
            ));
        }
    }

    let src_models_dir = source_dir.join("models");
    let src_models_present =
        if let Some(meta) = reject_reparse_point_if_exists(&src_models_dir, "source models dir")? {
            if !meta.is_dir() {
                return Err(format!(
                    "source models path '{}' is not a directory",
                    src_models_dir.display()
                ));
            }
            true
        } else {
            false
        };

    let target_models_dir = target_dir.join("models");
    if let Some(meta) = reject_reparse_point_if_exists(&target_models_dir, "target models dir")? {
        if !meta.is_dir() {
            return Err(format!(
                "target models path '{}' exists and is not a directory",
                target_models_dir.display()
            ));
        }
    }

    fs::create_dir_all(&target_models_dir).map_err(|e| {
        format!(
            "failed to create target directory '{}': {e}",
            target_models_dir.display()
        )
    })?;
    reject_reparse_point(target_dir, "target directory")?;
    reject_reparse_point(&target_models_dir, "target models dir")?;

    for name in REQUIRED_APO_BINARIES {
        atomic_stage_file(&source_dir.join(name), &target_dir.join(name))?;
    }

    for name in OPTIONAL_APO_DLLS {
        let src = source_dir.join(name);
        if reject_reparse_point_if_exists(&src, "optional source DLL")?.is_some() {
            atomic_stage_file(&src, &target_dir.join(name))?;
        }
    }

    if src_models_present {
        for name in ALLOWLISTED_APO_MODELS {
            let src = src_models_dir.join(name);
            if reject_reparse_point_if_exists(&src, "source model file")?.is_some() {
                atomic_stage_file(&src, &target_models_dir.join(name))?;
            }
        }
    }

    let staged_dll = target_dir.join("audioforge_apo.dll");
    fs::canonicalize(&staged_dll).map_err(|e| {
        format!(
            "failed to canonicalize staged APO DLL '{}': {e}",
            staged_dll.display()
        )
    })
}

/// Register both `AudioForgeApoRepair` and `AudioForgeApoReconcile` via
/// `C:\Windows\System32\schtasks.exe` with discrete arguments (no shell).
#[cfg(windows)]
pub fn install_scheduled_tasks(exe_path: &Path) -> Result<(), String> {
    use std::io::Write;
    use std::process::Command;
    use std::time::{SystemTime, UNIX_EPOCH};

    struct Cleanup(PathBuf);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            let _ = fs::remove_file(&self.0);
        }
    }

    let validated = validate_program_files_binary(exe_path, "audioforge-apo-ctl.exe")?;
    let validated_path = PathBuf::from(&validated);
    let admin_dir = validated_path
        .parent()
        .ok_or_else(|| format!("validated binary path has no parent directory: '{validated}'"))?;
    let admin_meta = reject_reparse_point(admin_dir, "admin task directory")?;
    if !admin_meta.is_dir() {
        return Err(format!(
            "admin task directory '{}' is not a directory",
            admin_dir.display()
        ));
    }

    let schtasks = system_schtasks_path();
    let pid = std::process::id();
    for task in FixedTask::ALL {
        let xml = render_task_xml(task, &validated_path)?;
        let bytes = encode_utf16le_bom(&xml);
        let base_nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos() as u64;

        let mut opened = None;
        for attempt in 0_u64..64 {
            let candidate =
                task_xml_temp_path(admin_dir, task, pid, base_nonce.wrapping_add(attempt));
            match File::options()
                .write(true)
                .create_new(true)
                .open(&candidate)
            {
                Ok(file) => {
                    opened = Some((candidate, file));
                    break;
                }
                Err(err) if err.kind() == io::ErrorKind::AlreadyExists => continue,
                Err(err) => {
                    return Err(format!("failed to write temporary task XML: {err}"));
                }
            }
        }
        let (temp_path, mut file) =
            opened.ok_or_else(|| "failed to allocate unique temporary task XML".to_string())?;
        let _cleanup = Cleanup(temp_path.clone());
        file.write_all(&bytes)
            .map_err(|e| format!("failed to write task XML bytes: {e}"))?;
        file.flush()
            .map_err(|e| format!("failed to flush task XML bytes: {e}"))?;
        drop(file);

        let output = Command::new(&schtasks)
            .arg("/Create")
            .arg("/TN")
            .arg(task.name())
            .arg("/XML")
            .arg(&temp_path)
            .arg("/F")
            .output()
            .map_err(|e| format!("failed to launch schtasks.exe: {e}"))?;
        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr);
            let stdout = String::from_utf8_lossy(&output.stdout);
            return Err(format!(
                "schtasks /Create failed for {} (exit {:?}): {}{}",
                task.name(),
                output.status.code(),
                stdout.trim(),
                stderr.trim()
            ));
        }
    }
    Ok(())
}

/// Non-Windows stub for `install_scheduled_tasks`.
#[cfg(not(windows))]
pub fn install_scheduled_tasks(_exe_path: &Path) -> Result<(), String> {
    Err("scheduled tasks are only supported on Windows".to_string())
}

/// Remove `AudioForgeApoRepair` and `AudioForgeApoReconcile` via
/// `C:\Windows\System32\schtasks.exe`. Missing tasks are treated as already removed.
#[cfg(windows)]
pub fn remove_scheduled_tasks() -> Result<(), String> {
    use std::process::Command;

    let schtasks = system_schtasks_path();
    let mut errors = Vec::new();
    for task in FixedTask::ALL {
        let output = Command::new(&schtasks)
            .arg("/Delete")
            .arg("/TN")
            .arg(task.name())
            .arg("/F")
            .output()
            .map_err(|e| format!("failed to launch schtasks.exe: {e}"))?;
        if !output.status.success() {
            let combined = format!(
                "{} {}",
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr)
            )
            .to_ascii_lowercase();
            // Ignore benign "cannot find the file specified" when not yet registered.
            if !combined.contains("cannot find") && !combined.contains("does not exist") {
                errors.push(format!("{}: {}", task.name(), combined.trim()));
            }
        }
    }
    if errors.is_empty() {
        Ok(())
    } else {
        Err(format!("schtasks /Delete failed: {}", errors.join("; ")))
    }
}

/// Non-Windows stub for `remove_scheduled_tasks`.
#[cfg(not(windows))]
pub fn remove_scheduled_tasks() -> Result<(), String> {
    Err("scheduled tasks are only supported on Windows".to_string())
}

#[cfg(windows)]
fn system_schtasks_path() -> PathBuf {
    let windir = std::env::var_os("SystemRoot")
        .or_else(|| std::env::var_os("WINDIR"))
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(r"C:\Windows"));
    windir.join("System32").join("schtasks.exe")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn xml_escape_escapes_all_five_xml_entities() {
        assert_eq!(
            xml_escape(r#"a & b < c > d "e" 'f'"#),
            "a &amp; b &lt; c &gt; d &quot;e&quot; &apos;f&apos;"
        );
    }

    #[test]
    fn validate_binary_accepts_canonical_program_files_path_only() {
        let ok =
            validate_program_files_binary(Path::new(CANONICAL_CTL_EXE), "audioforge-apo-ctl.exe")
                .unwrap();
        assert_eq!(ok, CANONICAL_CTL_EXE);

        let dll_ok =
            validate_program_files_binary(Path::new(CANONICAL_APO_DLL), "audioforge_apo.dll")
                .unwrap();
        assert_eq!(dll_ok, CANONICAL_APO_DLL);

        // Reject user-writable, traversal, UNC, wrong filename, and shell metachar paths.
        for bad in [
            r"C:\Users\alice\AppData\Local\AudioForge\apo\audioforge-apo-ctl.exe",
            r"C:\ProgramData\AudioForge\apo\audioforge-apo-ctl.exe",
            r"C:\Temp\audioforge-apo-ctl.exe",
            r"C:\Program Files\AudioForge\apo\..\evil\audioforge-apo-ctl.exe",
            r"\\server\share\Program Files\AudioForge\apo\audioforge-apo-ctl.exe",
            r"C:\Program Files\AudioForge\apo\cmd.exe",
            r"C:\Program Files\AudioForge\apo\audioforge-apo-ctl.exe&calc",
            r"audioforge-apo-ctl.exe",
            "",
        ] {
            assert!(
                validate_program_files_binary(Path::new(bad), "audioforge-apo-ctl.exe").is_err(),
                "expected rejection for '{bad}'"
            );
        }
    }

    #[test]
    fn render_task_xml_uses_fixed_command_and_literal_arguments() {
        let repair_xml = render_task_xml(FixedTask::Repair, Path::new(CANONICAL_CTL_EXE)).unwrap();
        assert!(repair_xml.contains("<UserId>S-1-5-18</UserId>"));
        assert!(repair_xml.contains(
            "<Command>C:\\Program Files\\AudioForge\\apo\\audioforge-apo-ctl.exe</Command>"
        ));
        assert!(repair_xml.contains("<Arguments>repair</Arguments>"));
        assert!(repair_xml.contains("<BootTrigger>"));
        assert!(!repair_xml.to_ascii_lowercase().contains("cmd.exe"));
        assert!(!repair_xml.to_ascii_lowercase().contains("powershell"));

        let reconcile_xml =
            render_task_xml(FixedTask::Reconcile, Path::new(CANONICAL_CTL_EXE)).unwrap();
        assert!(reconcile_xml.contains("<Arguments>reconcile</Arguments>"));
        assert!(reconcile_xml.contains("<CalendarTrigger>"));

        let bom = encode_utf16le_bom(&repair_xml);
        assert_eq!(&bom[..2], &[0xFF, 0xFE]);

        assert!(render_task_xml(
            FixedTask::Repair,
            Path::new(r"C:\Users\bob\AppData\Local\AudioForge\apo\audioforge-apo-ctl.exe"),
        )
        .is_err());
    }

    #[test]
    fn task_xml_temp_path_stays_in_admin_dir() {
        let admin_dir = Path::new(CANONICAL_APO_DIR);
        let path = task_xml_temp_path(admin_dir, FixedTask::Repair, 4242, 999_001);
        assert_eq!(path.parent(), Some(admin_dir));
        assert_eq!(
            path.file_name().and_then(|n| n.to_str()),
            Some("audioforge-task-AudioForgeApoRepair-4242-999001.xml")
        );
        assert_ne!(path.parent(), Some(std::env::temp_dir().as_path()));
    }

    #[test]
    fn stage_apo_binaries_stages_required_optional_and_allowlisted_models() {
        let root =
            std::env::temp_dir().join(format!("audioforge-stage-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let src = root.join("src");
        let dst = root.join("dst");
        fs::create_dir_all(src.join("models")).unwrap();

        fs::write(src.join("audioforge_apo.dll"), b"dll-bytes").unwrap();
        fs::write(src.join("audioforge-apo-ctl.exe"), b"exe-bytes").unwrap();
        fs::write(src.join("onnxruntime.dll"), b"ort-bytes").unwrap();
        fs::write(src.join("unrelated.dll"), b"skip-me").unwrap();
        fs::write(src.join("models").join("silero_vad.onnx"), b"vad-bytes").unwrap();
        fs::write(
            src.join("models").join("DeepFilterNet3_ll_ort.afdf"),
            b"df-ll",
        )
        .unwrap();
        fs::write(src.join("models").join("extra.bin"), b"skip-model").unwrap();

        let staged_dll = stage_apo_binaries(&src, &dst).unwrap();
        assert_eq!(
            staged_dll,
            fs::canonicalize(dst.join("audioforge_apo.dll")).unwrap()
        );
        assert_eq!(
            fs::read(dst.join("audioforge_apo.dll")).unwrap(),
            b"dll-bytes"
        );
        assert_eq!(
            fs::read(dst.join("audioforge-apo-ctl.exe")).unwrap(),
            b"exe-bytes"
        );
        assert_eq!(fs::read(dst.join("onnxruntime.dll")).unwrap(), b"ort-bytes");
        assert!(!dst.join("onnxruntime_providers_shared.dll").exists());
        assert!(!dst.join("unrelated.dll").exists());
        assert_eq!(
            fs::read(dst.join("models").join("silero_vad.onnx")).unwrap(),
            b"vad-bytes"
        );
        assert_eq!(
            fs::read(dst.join("models").join("DeepFilterNet3_ll_ort.afdf")).unwrap(),
            b"df-ll"
        );
        assert!(!dst.join("models").join("extra.bin").exists());

        // Self-staging skips copy and succeeds.
        let self_staged = stage_apo_binaries(&dst, &dst).unwrap();
        assert_eq!(self_staged, staged_dll);

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn stage_apo_binaries_rejects_missing_required_binaries() {
        let root =
            std::env::temp_dir().join(format!("audioforge-stage-missing-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let src = root.join("src");
        let dst = root.join("dst");
        fs::create_dir_all(&src).unwrap();
        fs::write(src.join("audioforge_apo.dll"), b"dll-only").unwrap();

        let err = stage_apo_binaries(&src, &dst).unwrap_err();
        assert!(err.contains("audioforge-apo-ctl.exe"));
        let _ = fs::remove_dir_all(&root);
    }
}
