//! Fixed-command SYSTEM scheduled task XML generation and `schtasks.exe`
//! helpers for self-healing APO registration.
//!
//! Security invariant: scheduled tasks MUST point strictly to an admin-owned
//! `%ProgramFiles%\AudioForge\apo\audioforge-apo-ctl.exe` binary and pass only
//! fixed literal arguments (`"repair"` or `"reconcile"`). No shell wrappers
//! (`cmd.exe`, `powershell.exe`) and no user-writable paths are permitted.

use std::path::{Path, PathBuf};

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

/// Register both `AudioForgeApoRepair` and `AudioForgeApoReconcile` via
/// `C:\Windows\System32\schtasks.exe` with discrete arguments (no shell).
#[cfg(windows)]
pub fn install_scheduled_tasks(exe_path: &Path) -> Result<(), String> {
    use std::fs::{self, File};
    use std::io::Write;
    use std::process::Command;

    struct Cleanup(PathBuf);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            let _ = fs::remove_file(&self.0);
        }
    }

    let schtasks = system_schtasks_path();
    for task in FixedTask::ALL {
        let xml = render_task_xml(task, exe_path)?;
        let bytes = encode_utf16le_bom(&xml);
        let temp_path = std::env::temp_dir().join(format!(
            "audioforge-{}-{}.xml",
            task.name(),
            std::process::id()
        ));
        let _ = fs::remove_file(&temp_path);
        let mut file = File::options()
            .write(true)
            .create_new(true)
            .open(&temp_path)
            .map_err(|e| format!("failed to write temporary task XML: {e}"))?;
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
}
