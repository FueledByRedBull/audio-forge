//! Preset schema validation, filename sanitization, and atomic file persistence.

use std::collections::BTreeSet;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use crate::config::json::{parse_json, serialize_json, JsonObject, JsonValue, SerializeOptions};
use crate::config::settings::{
    CompressorSettings, DeEsserSettings, EQSettings, GateSettings, LimiterSettings,
    RNNoiseSettings, WarmthSettings,
};

pub(crate) const PRESET_FORMAT_VERSION: &str = "1.27.0";
pub(crate) const OLDEST_OPENED_VERSION: &str = "1.12.0";
pub(crate) const LAST_CONVERTING_VERSION: &str = "1.23.0";
pub(crate) const MAX_PRESET_FILE_BYTES: u64 = 1 << 20;

const COMBINED_STAGE_EQ_SCHEMA: i64 = 2;
const PROVENANCE_EXPLICIT: &str = "explicit";
const PROVENANCE_MIGRATION_DEFAULT: &str = "migration_default";
const MAX_AUTO_STEM_LENGTH: usize = 100;

const PRESET_SETTING_SECTIONS: [&str; 7] = [
    "gate",
    "eq",
    "rnnoise",
    "deesser",
    "compressor",
    "warmth",
    "limiter",
];

const WINDOWS_DEVICE_NAMES: [&str; 22] = [
    "CON", "PRN", "AUX", "NUL", "COM1", "COM2", "COM3", "COM4", "COM5", "COM6", "COM7", "COM8",
    "COM9", "LPT1", "LPT2", "LPT3", "LPT4", "LPT5", "LPT6", "LPT7", "LPT8", "LPT9",
];

const ROOT_FIELDS: [&str; 12] = [
    "name",
    "description",
    "version",
    "gate",
    "eq",
    "rnnoise",
    "deesser",
    "compressor",
    "warmth",
    "limiter",
    "bypass",
    "value_provenance",
];

const GATE_FIELDS: [&str; 11] = [
    "enabled",
    "threshold_db",
    "range_db",
    "attack_ms",
    "release_ms",
    "gate_mode",
    "vad_threshold",
    "vad_hold_time_ms",
    "vad_pre_gain",
    "auto_threshold_enabled",
    "gate_margin_db",
];
const RNNOISE_FIELDS: [&str; 4] = ["enabled", "strength", "model", "attenuation_limit_db"];
const RNNOISE_OPTIONAL_FIELDS: [&str; 1] = ["attenuation_limit_db"];
const DEESSER_FIELDS: [&str; 10] = [
    "enabled",
    "auto_enabled",
    "auto_amount",
    "low_cut_hz",
    "high_cut_hz",
    "threshold_db",
    "ratio",
    "attack_ms",
    "release_ms",
    "max_reduction_db",
];
const COMPRESSOR_FIELDS: [&str; 11] = [
    "enabled",
    "threshold_db",
    "ratio",
    "attack_ms",
    "release_ms",
    "makeup_gain_db",
    "adaptive_release",
    "base_release_ms",
    "auto_makeup_enabled",
    "target_lufs",
    "sidechain_highpass_enabled",
];
const WARMTH_FIELDS: [&str; 4] = ["enabled", "drive_db", "character", "mix"];
const LIMITER_FIELDS: [&str; 4] = [
    "enabled",
    "ceiling_db",
    "release_ms",
    "careful_output_enabled",
];

#[derive(Debug)]
pub(crate) enum PresetError {
    TooOld(String),
    Validation(String),
}

impl std::fmt::Display for PresetError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::TooOld(msg) | Self::Validation(msg) => f.write_str(msg),
        }
    }
}

/// Convert semantic version string to `(major, minor, patch)`.
pub(crate) fn version_tuple(version: &str) -> (i64, i64, i64) {
    let mut parts = version.split('.');
    let parse = |p: Option<&str>| p.and_then(|s| s.parse::<i64>().ok()).unwrap_or(0);
    (
        parse(parts.next()),
        parse(parts.next()),
        parse(parts.next()),
    )
}

fn eq_needs_conversion(eq: Option<&JsonValue>) -> bool {
    let Some(obj) = eq.and_then(JsonValue::as_object) else {
        return false;
    };
    match obj.get("schema_version") {
        None | Some(JsonValue::Null) => !obj.contains_key("bands"),
        Some(v) => v.as_i64() == Some(COMBINED_STAGE_EQ_SCHEMA),
    }
}

fn collect_preset_value_paths(data: &JsonObject) -> BTreeSet<String> {
    let mut paths = BTreeSet::new();
    for section in PRESET_SETTING_SECTIONS {
        let Some(values) = data.get(section).and_then(JsonValue::as_object) else {
            continue;
        };
        if section == "eq" {
            if let Some(bands) = values.get("bands").and_then(JsonValue::as_array) {
                if values.contains_key("enabled") {
                    paths.insert("eq.enabled".to_string());
                }
                for (index, band) in bands.iter().enumerate() {
                    if let Some(band_obj) = band.as_object() {
                        for key in band_obj.keys() {
                            paths.insert(format!("eq.bands.{index}.{key}"));
                        }
                    }
                }
                if let Some(layers) = values.get("layers").and_then(JsonValue::as_object) {
                    for layer_name in ["correction", "tone"] {
                        if let Some(layer) = layers.get(layer_name).and_then(JsonValue::as_array) {
                            for (index, band) in layer.iter().enumerate() {
                                if let Some(band_obj) = band.as_object() {
                                    for key in band_obj.keys() {
                                        paths.insert(format!(
                                            "eq.layers.{layer_name}.{index}.{key}"
                                        ));
                                    }
                                }
                            }
                        }
                    }
                }
                continue;
            }
        }
        for key in values.keys() {
            paths.insert(format!("{section}.{key}"));
        }
    }
    if data.contains_key("bypass") {
        paths.insert("bypass".to_string());
    }
    paths
}

fn validate_value_provenance(
    value: Option<&JsonValue>,
) -> Result<std::collections::BTreeMap<String, String>, PresetError> {
    let mut out = std::collections::BTreeMap::new();
    let Some(val) = value else {
        return Ok(out);
    };
    if val.is_null() {
        return Ok(out);
    }
    let obj = val.as_object().ok_or_else(|| {
        PresetError::Validation("Preset value_provenance must be an object".to_string())
    })?;
    for (path, source) in obj.iter() {
        let src = source.as_str().ok_or_else(|| {
            PresetError::Validation(
                "Preset value_provenance contains an invalid path or source".to_string(),
            )
        })?;
        if src != PROVENANCE_EXPLICIT && src != PROVENANCE_MIGRATION_DEFAULT {
            return Err(PresetError::Validation(
                "Preset value_provenance contains an invalid path or source".to_string(),
            ));
        }
        out.insert(path.to_string(), src.to_string());
    }
    Ok(out)
}

fn is_omitted_strict_eq_dynamic_path(raw_eq: Option<&JsonObject>, path: &str) -> bool {
    let Some(rest) = path.strip_prefix("eq.") else {
        return false;
    };
    if !rest.contains(".dynamic_") {
        return false;
    }
    let Some(eq_obj) = raw_eq else {
        return true;
    };
    if let Some(after_bands) = rest.strip_prefix("bands.") {
        if let Some((idx_str, field)) = after_bands.split_once('.') {
            if let Ok(index) = idx_str.parse::<usize>() {
                return eq_obj
                    .get("bands")
                    .and_then(JsonValue::as_array)
                    .and_then(|bands| bands.get(index))
                    .and_then(JsonValue::as_object)
                    .is_none_or(|band| !band.contains_key(field));
            }
        }
    } else if let Some(after_layers) = rest.strip_prefix("layers.") {
        let mut parts = after_layers.splitn(3, '.');
        if let (Some(layer_name), Some(idx_str), Some(field)) =
            (parts.next(), parts.next(), parts.next())
        {
            if let Ok(index) = idx_str.parse::<usize>() {
                return eq_obj
                    .get("layers")
                    .and_then(JsonValue::as_object)
                    .and_then(|layers| layers.get(layer_name))
                    .and_then(JsonValue::as_array)
                    .and_then(|bands| bands.get(index))
                    .and_then(JsonValue::as_object)
                    .is_none_or(|band| !band.contains_key(field));
            }
        }
    }
    false
}

fn check_section_fields(
    section: &str,
    data: &JsonObject,
    expected: &[&str],
    optional: &[&str],
) -> Result<(), PresetError> {
    let mut unknown: Vec<&str> = data.keys().filter(|k| !expected.contains(k)).collect();
    let mut missing: Vec<&str> = expected
        .iter()
        .copied()
        .filter(|k| !data.contains_key(k) && !optional.contains(k))
        .collect();
    if unknown.is_empty() && missing.is_empty() {
        return Ok(());
    }
    unknown.sort_unstable();
    missing.sort_unstable();
    let mut details = Vec::new();
    if !unknown.is_empty() {
        details.push(format!("unknown fields: {}", unknown.join(", ")));
    }
    if !missing.is_empty() {
        details.push(format!("missing fields: {}", missing.join(", ")));
    }
    Err(PresetError::Validation(format!(
        "Current preset section {section} {}",
        details.join("; ")
    )))
}

fn wrap_validation_err(err: impl std::fmt::Display) -> PresetError {
    PresetError::Validation(format!("Preset data is invalid or corrupted: {err}"))
}

/// Validate and normalize a preset JSON object, returning the canonical preset JSON.
pub(crate) fn validate_preset_value(data: &JsonValue) -> Result<JsonValue, PresetError> {
    let obj = data
        .as_object()
        .ok_or_else(|| wrap_validation_err("preset root must be an object"))?;

    let name = match obj.get("name") {
        None => "Unnamed".to_string(),
        Some(v) => v
            .as_str()
            .ok_or_else(|| wrap_validation_err("preset name must be a string"))?
            .to_string(),
    };
    let description = match obj.get("description") {
        None => String::new(),
        Some(v) => v
            .as_str()
            .ok_or_else(|| wrap_validation_err("preset description must be a string"))?
            .to_string(),
    };
    let mut provenance = validate_value_provenance(obj.get("value_provenance"))?;

    let version_str = match obj.get("version") {
        None => "",
        Some(JsonValue::Null) => "None",
        Some(JsonValue::String(s)) => s.as_str(),
        Some(_) => {
            return Err(wrap_validation_err("preset version must be a string"));
        }
    };
    let version_display = match obj.get("version") {
        Some(JsonValue::String(s)) => s.clone(),
        Some(v) => v.py_repr(),
        None => String::new(),
    };
    let ver = version_tuple(version_str);
    let format_ver = version_tuple(PRESET_FORMAT_VERSION);
    if ver > format_ver {
        return Err(wrap_validation_err(
            "preset version is newer than this AudioForge build",
        ));
    }
    if ver < version_tuple(OLDEST_OPENED_VERSION)
        || (ver < format_ver && eq_needs_conversion(obj.get("eq")))
    {
        let saved_by = if ver != (0, 0, 0) {
            format!("AudioForge {version_display}")
        } else {
            "an AudioForge version that did not stamp presets".to_string()
        };
        return Err(PresetError::TooOld(format!(
            "This preset was saved by {saved_by} in a format this version no longer converts. Open it in AudioForge {LAST_CONVERTING_VERSION}, save it again, then open it here."
        )));
    }

    let strict = ver == format_ver;
    if strict {
        let mut unknown_root: Vec<&str> = obj.keys().filter(|k| !ROOT_FIELDS.contains(k)).collect();
        if !unknown_root.is_empty() {
            unknown_root.sort_unstable();
            return Err(PresetError::Validation(format!(
                "Current preset contains unknown fields: {}",
                unknown_root.join(", ")
            )));
        }
        let mut missing_root: Vec<&str> = ROOT_FIELDS
            .iter()
            .copied()
            .filter(|k| *k != "value_provenance" && *k != "warmth" && !obj.contains_key(k))
            .collect();
        if !missing_root.is_empty() {
            missing_root.sort_unstable();
            return Err(PresetError::Validation(format!(
                "Current preset is missing fields: {}",
                missing_root.join(", ")
            )));
        }
        for (section, fields, optional) in [
            ("gate", &GATE_FIELDS[..], &[][..]),
            ("rnnoise", &RNNOISE_FIELDS[..], &RNNOISE_OPTIONAL_FIELDS[..]),
            ("deesser", &DEESSER_FIELDS[..], &[][..]),
            ("compressor", &COMPRESSOR_FIELDS[..], &[][..]),
            ("warmth", &WARMTH_FIELDS[..], &[][..]),
            ("limiter", &LIMITER_FIELDS[..], &[][..]),
        ] {
            if section == "warmth" && !obj.contains_key("warmth") {
                continue;
            }
            let sec_obj = obj
                .get(section)
                .and_then(JsonValue::as_object)
                .ok_or_else(|| {
                    PresetError::Validation(format!(
                        "Current preset section {section} must be an object"
                    ))
                })?;
            check_section_fields(section, sec_obj, fields, optional)?;
        }
        let eq_obj = obj
            .get("eq")
            .and_then(JsonValue::as_object)
            .ok_or_else(|| {
                PresetError::Validation("Current preset section eq must be an object".to_string())
            })?;
        for req in ["schema_version", "enabled", "bands"] {
            if !eq_obj.contains_key(req) {
                return Err(PresetError::Validation(
                    "Current preset EQ must use the typed bands schema".to_string(),
                ));
            }
        }
        let mut unknown_eq: Vec<&str> = eq_obj
            .keys()
            .filter(|k| !["schema_version", "enabled", "bands", "layers"].contains(k))
            .collect();
        if !unknown_eq.is_empty() {
            unknown_eq.sort_unstable();
            return Err(PresetError::Validation(format!(
                "Current preset EQ contains unknown fields: {}",
                unknown_eq.join(", ")
            )));
        }
    }

    let empty_obj = JsonObject::new();
    let get_section = |name: &str| -> Result<&JsonObject, PresetError> {
        match obj.get(name) {
            None => Ok(&empty_obj),
            Some(v) => v.as_object().ok_or_else(|| {
                if name == "warmth" {
                    PresetError::Validation("Preset section warmth must be an object".to_string())
                } else {
                    wrap_validation_err(format!("section {name} must be an object"))
                }
            }),
        }
    };

    let gate =
        GateSettings::from_json(get_section("gate")?, strict).map_err(PresetError::Validation)?;
    let eq = match obj.get("eq") {
        None => EQSettings::default(),
        Some(v) => EQSettings::from_json(v).map_err(wrap_validation_err)?,
    };
    let compressor = CompressorSettings::from_json(get_section("compressor")?, strict)
        .map_err(PresetError::Validation)?;
    let warmth = WarmthSettings::from_json(get_section("warmth")?, strict)
        .map_err(PresetError::Validation)?;
    let limiter = LimiterSettings::from_json(get_section("limiter")?, strict)
        .map_err(PresetError::Validation)?;
    let rnnoise = RNNoiseSettings::from_json(get_section("rnnoise")?, strict)
        .map_err(PresetError::Validation)?;
    let deesser = DeEsserSettings::from_json(get_section("deesser")?, strict)
        .map_err(PresetError::Validation)?;

    let bypass = match obj.get("bypass") {
        None => false,
        Some(v) => crate::config::settings::validate_bool(v, "bypass", "preset")
            .map_err(PresetError::Validation)?,
    };

    let mut out = JsonObject::new();
    out.insert("name", JsonValue::String(name));
    out.insert("description", JsonValue::String(description));
    out.insert(
        "version",
        JsonValue::String(PRESET_FORMAT_VERSION.to_string()),
    );
    out.insert("gate", gate.to_json());
    out.insert("eq", eq.to_json());
    out.insert("rnnoise", rnnoise.to_json());
    out.insert("deesser", deesser.to_json());
    out.insert("compressor", compressor.to_json());
    out.insert("warmth", warmth.to_json());
    out.insert("limiter", limiter.to_json());
    out.insert("bypass", JsonValue::Bool(bypass));

    let valid_paths = collect_preset_value_paths(&out);
    if !strict {
        for path in collect_preset_value_paths(obj) {
            provenance
                .entry(path)
                .or_insert_with(|| PROVENANCE_EXPLICIT.to_string());
        }
        for path in &valid_paths {
            provenance
                .entry(path.clone())
                .or_insert_with(|| PROVENANCE_MIGRATION_DEFAULT.to_string());
        }
    } else {
        let has_warmth = obj.contains_key("warmth");
        let has_atten_limit = obj
            .get("rnnoise")
            .and_then(JsonValue::as_object)
            .is_some_and(|r| r.contains_key("attenuation_limit_db"));
        let raw_eq = obj.get("eq").and_then(JsonValue::as_object);
        for path in &valid_paths {
            if provenance.contains_key(path) {
                continue;
            }
            let is_defaulted = (!has_warmth && path.starts_with("warmth."))
                || (!has_atten_limit && path == "rnnoise.attenuation_limit_db")
                || is_omitted_strict_eq_dynamic_path(raw_eq, path);
            let source = if is_defaulted {
                PROVENANCE_MIGRATION_DEFAULT
            } else {
                PROVENANCE_EXPLICIT
            };
            provenance.insert(path.clone(), source.to_string());
        }
    }
    let mut unknown_prov: Vec<&str> = provenance
        .keys()
        .filter(|k| !valid_paths.contains(*k))
        .map(String::as_str)
        .collect();
    if !unknown_prov.is_empty() {
        unknown_prov.sort_unstable();
        return Err(wrap_validation_err(format!(
            "value_provenance contains unknown paths: {}",
            unknown_prov.join(", ")
        )));
    }
    let mut prov_obj = JsonObject::with_capacity(provenance.len());
    for (k, v) in provenance {
        prov_obj.insert_unchecked(k, JsonValue::String(v));
    }
    out.insert("value_provenance", JsonValue::Object(prov_obj));

    Ok(JsonValue::Object(out))
}

/// Parse strict JSON text and validate it as a preset.
pub(crate) fn parse_preset_json(text: &str) -> Result<JsonValue, PresetError> {
    let parsed = parse_json(text).map_err(wrap_validation_err)?;
    validate_preset_value(&parsed)
}

/// Validate a preset and serialize it to pretty ASCII JSON matching Python's `json.dump(..., indent=2)`.
pub(crate) fn serialize_preset_json(data: &JsonValue) -> Result<String, PresetError> {
    let validated = validate_preset_value(data)?;
    serialize_json(&validated, SerializeOptions::PRETTY).map_err(wrap_validation_err)
}

/// Sanitize a preset display name into a safe filename stem (no extension).
///
/// Handles Windows reserved device names (`CON`, `PRN`, `AUX`, `NUL`, `COM1..9`,
/// `LPT1..9`), Unicode characters, and the 100-character stem cap.
pub(crate) fn sanitize_preset_stem(name: &str) -> String {
    let replaced: String = name
        .chars()
        .map(|c| {
            if c.is_alphanumeric() || matches!(c, ' ' | '-' | '_') {
                c
            } else {
                '_'
            }
        })
        .take(MAX_AUTO_STEM_LENGTH)
        .collect();
    let trimmed = replaced.trim().replace(' ', "_");
    let stem = if trimmed.is_empty() {
        "preset".to_string()
    } else {
        trimmed
    };
    if WINDOWS_DEVICE_NAMES.contains(&stem.to_uppercase().as_str()) {
        format!("preset_{stem}")
    } else {
        stem
    }
}

/// Reject oversized preset files before reading or parsing them.
pub(crate) fn validate_preset_file_size(path: &Path) -> Result<(), PresetError> {
    let name = path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default();
    let meta = fs::metadata(path).map_err(|exc| {
        PresetError::Validation(format!(
            "Invalid preset file: '{name}' - cannot read file size: {exc}"
        ))
    })?;
    let size = meta.len();
    if size > MAX_PRESET_FILE_BYTES {
        return Err(PresetError::Validation(format!(
            "Preset file too large: '{name}' is {} bytes; maximum is {} bytes",
            format_with_commas(size),
            format_with_commas(MAX_PRESET_FILE_BYTES)
        )));
    }
    Ok(())
}

fn format_with_commas(n: u64) -> String {
    let s = n.to_string();
    let mut out = String::with_capacity(s.len() + s.len() / 3);
    for (i, ch) in s.chars().enumerate() {
        if i > 0 && (s.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(ch);
    }
    out
}

/// Compare two files byte-for-byte in bounded chunks.
pub(crate) fn files_equal(a: &Path, b: &Path) -> io::Result<bool> {
    let ma = fs::metadata(a)?;
    let mb = fs::metadata(b)?;
    if ma.len() != mb.len() {
        return Ok(false);
    }
    let mut fa = File::open(a)?;
    let mut fb = File::open(b)?;
    let mut ba = [0_u8; 8192];
    let mut bb = [0_u8; 8192];
    loop {
        let na = fa.read(&mut ba)?;
        let nb = fb.read(&mut bb)?;
        if na != nb || ba[..na] != bb[..nb] {
            return Ok(false);
        }
        if na == 0 {
            return Ok(true);
        }
    }
}

/// Abstraction over filesystem operations so both pure Rust callers and PyO3
/// wrappers share the exact retry, exclusive-publish, and atomic-write logic.
pub(crate) enum FsErr {
    PermissionDenied(String),
    AlreadyExists(String),
    NoHardLinks(String),
    Other(String),
}

impl FsErr {
    pub(crate) fn from_io(err: io::Error) -> Self {
        let msg = err.to_string();
        match err.kind() {
            io::ErrorKind::PermissionDenied => Self::PermissionDenied(msg),
            io::ErrorKind::AlreadyExists => Self::AlreadyExists(msg),
            _ => {
                #[cfg(target_os = "linux")]
                {
                    if let Some(code) = err.raw_os_error() {
                        if matches!(code, libc::EPERM | libc::ENOSYS | libc::EOPNOTSUPP) {
                            return Self::NoHardLinks(msg);
                        }
                    }
                }
                Self::Other(msg)
            }
        }
    }
}

pub(crate) trait FsOps {
    fn is_windows(&self) -> bool;
    fn replace(&mut self, src: &Path, dst: &Path) -> Result<(), FsErr>;
    fn rename(&mut self, src: &Path, dst: &Path) -> Result<(), FsErr>;
    fn hard_link(&mut self, src: &Path, dst: &Path) -> Result<(), FsErr>;
    fn is_writable(&self, path: &Path) -> bool;
    fn sleep_secs(&mut self, secs: f64);
    fn unlink_if_exists(&mut self, path: &Path);
    fn create_exclusive_empty(&mut self, path: &Path) -> Result<(), FsErr>;
}

pub(crate) struct NativeFs;

impl FsOps for NativeFs {
    fn is_windows(&self) -> bool {
        cfg!(windows)
    }

    fn replace(&mut self, src: &Path, dst: &Path) -> Result<(), FsErr> {
        #[cfg(windows)]
        {
            if dst.exists() && !self.is_writable(dst) {
                return Err(FsErr::PermissionDenied(
                    "destination is read-only".to_string(),
                ));
            }
        }
        fs::rename(src, dst).map_err(FsErr::from_io)
    }

    fn rename(&mut self, src: &Path, dst: &Path) -> Result<(), FsErr> {
        #[cfg(windows)]
        {
            use std::os::windows::ffi::OsStrExt;

            #[link(name = "kernel32")]
            extern "system" {
                fn MoveFileW(lpExistingFileName: *const u16, lpNewFileName: *const u16) -> i32;
            }
            let src_w: Vec<u16> = src
                .as_os_str()
                .encode_wide()
                .chain(std::iter::once(0))
                .collect();
            let dst_w: Vec<u16> = dst
                .as_os_str()
                .encode_wide()
                .chain(std::iter::once(0))
                .collect();
            // SAFETY: Both pointers reference NUL-terminated UTF-16 buffers that stay
            // live for the duration of the Win32 call. MoveFileW refuses to overwrite an
            // existing destination (unlike std::fs::rename's MOVEFILE_REPLACE_EXISTING).
            // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
            let ok = unsafe { MoveFileW(src_w.as_ptr(), dst_w.as_ptr()) };
            if ok == 0 {
                return Err(FsErr::from_io(io::Error::last_os_error()));
            }
            Ok(())
        }
        #[cfg(not(windows))]
        {
            if dst.exists() {
                return Err(FsErr::AlreadyExists(format!(
                    "File exists: '{}'",
                    dst.display()
                )));
            }
            fs::rename(src, dst).map_err(FsErr::from_io)
        }
    }

    fn hard_link(&mut self, src: &Path, dst: &Path) -> Result<(), FsErr> {
        fs::hard_link(src, dst).map_err(FsErr::from_io)
    }

    fn is_writable(&self, path: &Path) -> bool {
        fs::metadata(path)
            .map(|m| !m.permissions().readonly())
            .unwrap_or(true)
    }

    fn sleep_secs(&mut self, secs: f64) {
        thread::sleep(Duration::from_secs_f64(secs.max(0.0)));
    }

    fn unlink_if_exists(&mut self, path: &Path) {
        let _ = fs::remove_file(path);
    }

    fn create_exclusive_empty(&mut self, path: &Path) -> Result<(), FsErr> {
        let mut opts = OpenOptions::new();
        opts.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        opts.open(path).map(|_| ()).map_err(FsErr::from_io)
    }
}

/// Replace `destination` with `source`, retrying briefly on transient permission errors.
pub(crate) fn replace_file_with<O: FsOps>(
    ops: &mut O,
    source: &Path,
    destination: &Path,
) -> Result<(), FsErr> {
    let attempts = 4;
    for attempt in 1..=attempts {
        match ops.replace(source, destination) {
            Ok(()) => return Ok(()),
            Err(FsErr::PermissionDenied(msg)) => {
                if attempt == attempts || (destination.exists() && !ops.is_writable(destination)) {
                    return Err(FsErr::PermissionDenied(msg));
                }
                ops.sleep_secs(0.05 * attempt as f64);
            }
            Err(other) => return Err(other),
        }
    }
    Ok(())
}

/// Atomically publish `temporary_path` to `destination` without replacing an existing file.
pub(crate) fn publish_exclusive_with<O: FsOps>(
    ops: &mut O,
    temporary_path: &Path,
    destination: &Path,
) -> Result<(), FsErr> {
    if ops.is_windows() {
        return ops.rename(temporary_path, destination);
    }
    match ops.hard_link(temporary_path, destination) {
        Ok(()) => {
            ops.unlink_if_exists(temporary_path);
            Ok(())
        }
        Err(FsErr::NoHardLinks(_)) => {
            ops.create_exclusive_empty(destination)?;
            if let Err(err) = ops.replace(temporary_path, destination) {
                ops.unlink_if_exists(destination);
                return Err(err);
            }
            Ok(())
        }
        Err(other) => Err(other),
    }
}

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Create a unique temporary file beside `destination`.
pub(crate) fn create_temp_beside(destination: &Path) -> io::Result<(File, PathBuf)> {
    let parent = destination.parent().unwrap_or_else(|| Path::new("."));
    fs::create_dir_all(parent)?;
    let name = destination
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| "file".to_string());
    let pid = std::process::id();
    for _ in 0..64 {
        let seq = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .subsec_nanos();
        let candidate = parent.join(format!(".{name}.{pid}-{nanos}-{seq}.tmp"));
        let mut opts = OpenOptions::new();
        opts.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        match opts.open(&candidate) {
            Ok(file) => return Ok((file, candidate)),
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e),
        }
    }
    Err(io::Error::new(
        io::ErrorKind::AlreadyExists,
        "could not allocate temporary file",
    ))
}

/// Write `payload` atomically beside `destination`, fsync, then replace or publish exclusively.
pub(crate) fn write_file_atomic_native(
    destination: &Path,
    payload: &[u8],
    overwrite: bool,
) -> io::Result<()> {
    let (mut file, temp_path) = create_temp_beside(destination)?;
    let result = (|| -> io::Result<()> {
        file.write_all(payload)?;
        file.flush()?;
        file.sync_all()?;
        drop(file);
        let mut ops = NativeFs;
        let pub_res = if overwrite {
            replace_file_with(&mut ops, &temp_path, destination)
        } else {
            publish_exclusive_with(&mut ops, &temp_path, destination)
        };
        pub_res.map_err(|e| match e {
            FsErr::PermissionDenied(m) => io::Error::new(io::ErrorKind::PermissionDenied, m),
            FsErr::AlreadyExists(m) => io::Error::new(io::ErrorKind::AlreadyExists, m),
            FsErr::NoHardLinks(m) | FsErr::Other(m) => io::Error::other(m),
        })
    })();
    if result.is_err() {
        let _ = fs::remove_file(&temp_path);
    }
    result
}

/// Resolve and verify that a preset file is a `.json` file within `allowed_roots`.
pub(crate) fn resolve_preset_path(
    requested: &Path,
    allowed_roots: Option<&[PathBuf]>,
) -> Result<PathBuf, PresetError> {
    let name = requested
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default();
    let is_json = requested
        .extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("json"));
    if !is_json {
        return Err(PresetError::Validation(format!(
            "Invalid preset file: '{name}' - must be a .json file"
        )));
    }
    if !requested.exists() {
        return Err(PresetError::Validation(format!(
            "Preset file not found: '{name}'"
        )));
    }
    let resolved = fs::canonicalize(requested)
        .map_err(|exc| PresetError::Validation(format!("Invalid preset path: '{name}' - {exc}")))?;
    if !resolved.is_file() {
        return Err(PresetError::Validation(format!(
            "Invalid preset path: '{name}' - not a file"
        )));
    }
    if let Some(roots) = allowed_roots {
        let within = roots.iter().any(|root| {
            let canon_root = fs::canonicalize(root).unwrap_or_else(|_| root.clone());
            resolved == canon_root || resolved.starts_with(&canon_root)
        });
        if !within {
            let display = roots
                .iter()
                .map(|r| r.to_string_lossy().into_owned())
                .collect::<Vec<_>>()
                .join(", ");
            return Err(PresetError::Validation(format!(
                "Invalid preset path: '{name}' - path must be inside allowed preset roots: {display}"
            )));
        }
    }
    let resolved_str = resolved.to_string_lossy();
    let stripped = if cfg!(windows) {
        resolved_str
            .strip_prefix(r"\\?\")
            .map(PathBuf::from)
            .unwrap_or(resolved)
    } else {
        resolved
    };
    Ok(stripped)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn default_preset_json(name: &str) -> JsonValue {
        let mut obj = JsonObject::new();
        obj.insert("name", JsonValue::String(name.to_string()));
        obj.insert("description", JsonValue::String(String::new()));
        obj.insert(
            "version",
            JsonValue::String(PRESET_FORMAT_VERSION.to_string()),
        );
        obj.insert("gate", GateSettings::default().to_json());
        obj.insert("eq", EQSettings::default().to_json());
        obj.insert("rnnoise", RNNoiseSettings::default().to_json());
        obj.insert("deesser", DeEsserSettings::default().to_json());
        obj.insert("compressor", CompressorSettings::default().to_json());
        obj.insert("warmth", WarmthSettings::default().to_json());
        obj.insert("limiter", LimiterSettings::default().to_json());
        obj.insert("bypass", JsonValue::Bool(false));
        JsonValue::Object(obj)
    }

    #[test]
    fn sanitize_handles_reserved_names_symbols_and_unicode() {
        assert_eq!(sanitize_preset_stem("CON"), "preset_CON");
        assert_eq!(sanitize_preset_stem("nul"), "preset_nul");
        assert_eq!(sanitize_preset_stem("Aux"), "preset_Aux");
        assert_eq!(sanitize_preset_stem("COM1"), "preset_COM1");
        assert_eq!(sanitize_preset_stem("lpt9"), "preset_lpt9");
        assert_eq!(sanitize_preset_stem("***"), "___");
        assert_eq!(sanitize_preset_stem("   "), "preset");
        assert_eq!(sanitize_preset_stem(&"é".repeat(300)).chars().count(), 100);
        assert_eq!(sanitize_preset_stem("Ünïcode ✓ 声"), "Ünïcode___声");
    }

    #[test]
    fn rejects_too_old_and_newer_presets_with_distinct_errors() {
        let mut old = default_preset_json("Old");
        if let JsonValue::Object(ref mut obj) = old {
            obj.insert("version", JsonValue::String("1.11.0".to_string()));
        }
        assert!(matches!(
            validate_preset_value(&old),
            Err(PresetError::TooOld(_))
        ));

        let mut future = default_preset_json("Future");
        if let JsonValue::Object(ref mut obj) = future {
            obj.insert("version", JsonValue::String("99.0.0".to_string()));
        }
        assert!(matches!(
            validate_preset_value(&future),
            Err(PresetError::Validation(_))
        ));

        let mut bad_version = default_preset_json("BadVersion");
        if let JsonValue::Object(ref mut obj) = bad_version {
            obj.insert("version", JsonValue::Int(123));
        }
        assert!(matches!(
            validate_preset_value(&bad_version),
            Err(PresetError::Validation(_))
        ));
    }

    #[test]
    fn atomic_write_and_exclusive_publish_work_natively() {
        let dir = std::env::temp_dir().join(format!("af-preset-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let target = dir.join("voice.json");

        write_file_atomic_native(&target, b"first", false).unwrap();
        assert_eq!(fs::read_to_string(&target).unwrap(), "first");

        let err = write_file_atomic_native(&target, b"second", false).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::AlreadyExists);
        assert_eq!(fs::read_to_string(&target).unwrap(), "first");

        write_file_atomic_native(&target, b"updated", true).unwrap();
        assert_eq!(fs::read_to_string(&target).unwrap(), "updated");

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn replace_file_retries_transient_permission_errors() {
        struct FlakyFs {
            calls: usize,
            fail_count: usize,
            sleeps: Vec<f64>,
            readonly: bool,
        }
        impl FsOps for FlakyFs {
            fn is_windows(&self) -> bool {
                true
            }
            fn replace(&mut self, _src: &Path, _dst: &Path) -> Result<(), FsErr> {
                self.calls += 1;
                if self.calls <= self.fail_count {
                    Err(FsErr::PermissionDenied("busy".to_string()))
                } else {
                    Ok(())
                }
            }
            fn rename(&mut self, _src: &Path, _dst: &Path) -> Result<(), FsErr> {
                Ok(())
            }
            fn hard_link(&mut self, _src: &Path, _dst: &Path) -> Result<(), FsErr> {
                Ok(())
            }
            fn is_writable(&self, _path: &Path) -> bool {
                !self.readonly
            }
            fn sleep_secs(&mut self, secs: f64) {
                self.sleeps.push(secs);
            }
            fn unlink_if_exists(&mut self, _path: &Path) {}
            fn create_exclusive_empty(&mut self, _path: &Path) -> Result<(), FsErr> {
                Ok(())
            }
        }

        let mut ops = FlakyFs {
            calls: 0,
            fail_count: 2,
            sleeps: Vec::new(),
            readonly: false,
        };
        assert!(replace_file_with(&mut ops, Path::new("a"), Path::new("b")).is_ok());
        assert_eq!(ops.calls, 3);
        assert_eq!(ops.sleeps.len(), 2);
    }

    #[test]
    fn version_tuple_matches_python() {
        assert_eq!(version_tuple("1.27.0"), (1, 27, 0));
        assert_eq!(version_tuple("1.12"), (1, 12, 0));
        assert_eq!(version_tuple("not a version"), (0, 0, 0));
        assert_eq!(version_tuple(""), (0, 0, 0));
    }
}
