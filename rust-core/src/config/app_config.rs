//! Application configuration (`config.json`) schema, device identity keys, and recovery.

use std::fs::{self, File, OpenOptions};
use std::io::{self, Write};
use std::path::Path;

use crate::config::calibration::{parse_calibration_results, CalibrationResult};
use crate::config::json::{parse_json, serialize_json, JsonObject, JsonValue, SerializeOptions};
use crate::config::presets::{files_equal, LAST_CONVERTING_VERSION};
use crate::config::settings::LatencyCalibrationProfile;

pub(crate) const CONFIG_SCHEMA_VERSION: i64 = 4;
pub(crate) const MIN_CONFIG_SCHEMA_VERSION: i64 = 2;
pub(crate) const MAX_WINDOW_COORDINATE: f64 = 100_000.0;
pub(crate) const MAX_RECOVERY_COPIES: usize = 1000;

pub(crate) const INPUT_CHANNEL_MODES: [&str; 5] =
    ["average", "left", "right", "max_rms", "phase_safe_mono"];
pub(crate) const INPUT_CLEANUP_MODES: [&str; 3] = ["off", "gentle", "strong"];
pub(crate) const DYNAMICS_INTENSITIES: [&str; 4] = ["gentle", "balanced", "dense", "custom"];
pub(crate) const DEVICE_PRESET_PROVENANCE: [&str; 2] = ["explicit_user", "legacy_migration"];
pub(crate) const INPUT_PREFERENCE_PROVENANCE: [&str; 2] = ["explicit_user", "legacy_migration"];
pub(crate) const FIRST_RUN_SETUP_STATES: [&str; 4] = [
    "not_started",
    "in_progress",
    "completed",
    "completed_with_skips",
];
pub(crate) const FIRST_RUN_SETUP_STEPS: [&str; 4] = ["devices", "route", "latency", "voice"];
pub(crate) const FIRST_RUN_STEP_STATES: [&str; 3] = ["pending", "completed", "skipped"];
pub(crate) const MUTE_HOTKEY_MODES: [&str; 2] = ["toggle", "hold"];

fn normalize_ws_lower(s: &str) -> String {
    s.to_lowercase()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

fn optional_non_negative_int(value: Option<&JsonValue>, maximum: i64) -> Option<i64> {
    let v = value?;
    let numeric = match v {
        JsonValue::Int(n) => *n as f64,
        JsonValue::Float(f) => *f,
        JsonValue::String(s) => s.trim().parse::<f64>().ok()?,
        _ => return None,
    };
    if !numeric.is_finite() || numeric.fract() != 0.0 {
        return None;
    }
    let parsed = numeric as i64;
    (0..=maximum).contains(&parsed).then_some(parsed)
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct DeviceIdentity {
    pub(crate) name: String,
    pub(crate) is_default: bool,
    pub(crate) endpoint_id: String,
    pub(crate) host_api: String,
    pub(crate) direction: String,
    pub(crate) sample_rate: Option<i64>,
    pub(crate) channels: Option<i64>,
    pub(crate) name_ordinal: Option<i64>,
}

impl DeviceIdentity {
    pub(crate) fn to_json(&self) -> JsonValue {
        let mut obj = JsonObject::new();
        obj.insert("name", JsonValue::String(self.name.clone()));
        obj.insert("is_default", JsonValue::Bool(self.is_default));
        obj.insert("endpoint_id", JsonValue::String(self.endpoint_id.clone()));
        obj.insert("host_api", JsonValue::String(self.host_api.clone()));
        obj.insert("direction", JsonValue::String(self.direction.clone()));
        obj.insert(
            "sample_rate",
            self.sample_rate.map_or(JsonValue::Null, JsonValue::Int),
        );
        obj.insert(
            "channels",
            self.channels.map_or(JsonValue::Null, JsonValue::Int),
        );
        obj.insert(
            "name_ordinal",
            self.name_ordinal.map_or(JsonValue::Null, JsonValue::Int),
        );
        JsonValue::Object(obj)
    }

    pub(crate) fn stable_json(&self) -> JsonValue {
        let mut obj = JsonObject::new();
        if !self.endpoint_id.is_empty() {
            obj.insert("endpoint_id", JsonValue::String(self.endpoint_id.clone()));
            obj.insert("host_api", JsonValue::String(self.host_api.to_lowercase()));
            obj.insert(
                "direction",
                JsonValue::String(self.direction.to_lowercase()),
            );
        } else {
            obj.insert("name", JsonValue::String(normalize_ws_lower(&self.name)));
            if !self.host_api.is_empty() {
                obj.insert("host_api", JsonValue::String(self.host_api.to_lowercase()));
            }
            if !self.direction.is_empty() {
                obj.insert(
                    "direction",
                    JsonValue::String(self.direction.to_lowercase()),
                );
            }
            if let Some(ord) = self.name_ordinal {
                obj.insert("name_ordinal", JsonValue::Int(ord));
            }
        }
        JsonValue::Object(obj)
    }

    pub(crate) fn from_json(value: &JsonValue) -> Option<Self> {
        match value {
            JsonValue::String(s) => {
                let name = s.trim();
                (!name.is_empty()).then(|| Self {
                    name: name.to_string(),
                    is_default: false,
                    endpoint_id: String::new(),
                    host_api: String::new(),
                    direction: String::new(),
                    sample_rate: None,
                    channels: None,
                    name_ordinal: None,
                })
            }
            JsonValue::Object(obj) => {
                let name = obj.get("name")?.as_str()?.trim();
                if name.is_empty() {
                    return None;
                }
                let raw_dir = obj
                    .get("direction")
                    .and_then(JsonValue::as_str)
                    .map(|s| s.trim().to_lowercase())
                    .unwrap_or_default();
                let direction = match raw_dir.as_str() {
                    "input" | "output" => raw_dir,
                    _ => String::new(),
                };
                let endpoint_id = obj
                    .get("endpoint_id")
                    .and_then(JsonValue::as_str)
                    .map(|s| s.trim().to_string())
                    .unwrap_or_default();
                let host_api = obj
                    .get("host_api")
                    .and_then(JsonValue::as_str)
                    .map(|s| s.trim().to_string())
                    .unwrap_or_default();
                let is_default = obj
                    .get("is_default")
                    .and_then(JsonValue::as_bool)
                    .unwrap_or(false);
                Some(Self {
                    name: name.to_string(),
                    is_default,
                    endpoint_id,
                    host_api,
                    direction,
                    sample_rate: optional_non_negative_int(obj.get("sample_rate"), 0xFFFF_FFFF),
                    channels: optional_non_negative_int(obj.get("channels"), 0xFFFF),
                    name_ordinal: optional_non_negative_int(obj.get("name_ordinal"), 0xFFFF_FFFF),
                })
            }
            _ => None,
        }
    }
}

pub(crate) fn build_device_route_key(
    input_device: Option<&DeviceIdentity>,
    output_device: Option<&DeviceIdentity>,
) -> String {
    let mut payload = JsonObject::new();
    payload.insert(
        "input",
        input_device.map_or(JsonValue::Null, DeviceIdentity::stable_json),
    );
    payload.insert(
        "output",
        output_device.map_or(JsonValue::Null, DeviceIdentity::stable_json),
    );
    serialize_json(
        &JsonValue::Object(payload),
        SerializeOptions::COMPACT_SORTED,
    )
    .unwrap_or_else(|_| r#"{"input":null,"output":null}"#.to_string())
}

pub(crate) fn build_input_device_preference_key(identity: &DeviceIdentity) -> String {
    serialize_json(&identity.stable_json(), SerializeOptions::COMPACT_SORTED)
        .unwrap_or_else(|_| "{}".to_string())
}

fn parse_route_identity(value: &JsonValue) -> Option<DeviceIdentity> {
    if let Some(obj) = value.as_object() {
        let endpoint_id = obj
            .get("endpoint_id")
            .and_then(JsonValue::as_str)
            .unwrap_or("");
        let has_name = obj
            .get("name")
            .and_then(JsonValue::as_str)
            .is_some_and(|s| !s.is_empty());
        if !endpoint_id.is_empty() && !has_name {
            let mut candidate = obj.clone();
            candidate.insert("name", JsonValue::String(format!("endpoint:{endpoint_id}")));
            return DeviceIdentity::from_json(&JsonValue::Object(candidate));
        }
    }
    DeviceIdentity::from_json(value)
}

pub(crate) fn parse_latency_profile_key(key: &str) -> Option<(DeviceIdentity, DeviceIdentity)> {
    if let Ok(JsonValue::Object(obj)) = parse_json(key) {
        if obj.len() == 2 && obj.contains_key("input") && obj.contains_key("output") {
            let input = obj.get("input")?;
            let output = obj.get("output")?;
            if input.is_null() || output.is_null() {
                return None;
            }
            return Some((parse_route_identity(input)?, parse_route_identity(output)?));
        }
    }
    let (input_name, output_name) = key.split_once("||")?;
    let input = DeviceIdentity::from_json(&JsonValue::String(input_name.to_string()))?;
    let output = DeviceIdentity::from_json(&JsonValue::String(output_name.to_string()))?;
    Some((input, output))
}

pub(crate) fn canonical_input_preference_key(key: &str) -> Option<String> {
    let text = key.trim();
    if text.is_empty() {
        return None;
    }
    let parsed = parse_json(text).ok()?;
    let obj = parsed.as_object()?;
    let identity = parse_route_identity(&JsonValue::Object(obj.clone()))?;
    Some(build_input_device_preference_key(&identity))
}

pub(crate) fn coerce_config_bool(value: Option<&JsonValue>, default: bool) -> bool {
    match value {
        Some(JsonValue::Bool(b)) => *b,
        _ => default,
    }
}

pub(crate) fn coerce_window_geometry(value: Option<&JsonValue>) -> Option<JsonValue> {
    let obj = value?.as_object()?;
    let mut coerced = JsonObject::new();
    for key in ["x", "y", "width", "height"] {
        let raw = obj.get(key)?;
        let numeric = match raw {
            JsonValue::Int(n) => *n as f64,
            JsonValue::Float(f) => *f,
            _ => return None,
        };
        if !numeric.is_finite() || numeric.abs() > MAX_WINDOW_COORDINATE {
            return None;
        }
        // Match Python's round() (round-half-to-even).
        let rounded = numeric.round_ties_even() as i64;
        coerced.insert(key, JsonValue::Int(rounded));
    }
    let width = coerced
        .get("width")
        .and_then(JsonValue::as_i64)
        .unwrap_or(640)
        .max(640);
    let height = coerced
        .get("height")
        .and_then(JsonValue::as_i64)
        .unwrap_or(480)
        .max(480);
    coerced.insert("width", JsonValue::Int(width));
    coerced.insert("height", JsonValue::Int(height));
    if obj.get("maximized").and_then(JsonValue::as_bool) == Some(true) {
        coerced.insert("maximized", JsonValue::Bool(true));
    }
    Some(JsonValue::Object(coerced))
}

fn coerce_float(value: Option<&JsonValue>, default: f64, low: f64, high: f64) -> f64 {
    let Some(v) = value else {
        return default;
    };
    let parsed = match v {
        JsonValue::Int(n) => *n as f64,
        JsonValue::Float(f) => *f,
        JsonValue::String(s) => match s.trim().parse::<f64>() {
            Ok(f) => f,
            Err(_) => return default,
        },
        _ => return default,
    };
    if !parsed.is_finite() {
        return default;
    }
    parsed.clamp(low, high)
}

fn coerce_device_name(value: Option<&JsonValue>, identity: Option<&DeviceIdentity>) -> String {
    if let Some(s) = value.and_then(JsonValue::as_str) {
        let name = s.trim();
        if !name.is_empty() && name.len() <= 4096 && !name.contains('\0') {
            return name.to_string();
        }
    }
    identity.map_or_else(String::new, |id| id.name.clone())
}

fn coerce_string_enum<'a>(
    value: Option<&JsonValue>,
    allowed: &[&'a str],
    default: &'a str,
) -> String {
    value
        .and_then(JsonValue::as_str)
        .filter(|s| allowed.contains(s))
        .unwrap_or(default)
        .to_string()
}

fn parse_device_preset_binding(value: &JsonValue) -> Option<JsonValue> {
    let obj = value.as_object()?;
    let preset_id = obj
        .get("preset_id")
        .map(|v| match v {
            JsonValue::String(s) => s.trim().to_string(),
            other => other.py_repr(),
        })
        .unwrap_or_default();
    if !preset_id.starts_with("builtin:")
        && !preset_id.starts_with("custom:")
        && !preset_id.starts_with("custom-file:")
    {
        return None;
    }
    let raw_prov = obj
        .get("provenance")
        .and_then(JsonValue::as_str)
        .map(str::trim)
        .unwrap_or("explicit_user");
    let provenance = if DEVICE_PRESET_PROVENANCE.contains(&raw_prov) {
        raw_prov
    } else {
        "legacy_migration"
    };
    let mut out = JsonObject::new();
    out.insert("preset_id", JsonValue::String(preset_id));
    out.insert("provenance", JsonValue::String(provenance.to_string()));
    Some(JsonValue::Object(out))
}

fn parse_input_device_preference(value: &JsonValue) -> Option<JsonValue> {
    let obj = value.as_object()?;
    let channel_mode = obj
        .get("channel_mode")
        .or_else(|| obj.get("input_channel_mode"))
        .and_then(JsonValue::as_str)?;
    let cleanup_mode = obj
        .get("cleanup_mode")
        .or_else(|| obj.get("input_cleanup_mode"))
        .and_then(JsonValue::as_str)?;
    if !INPUT_CHANNEL_MODES.contains(&channel_mode) || !INPUT_CLEANUP_MODES.contains(&cleanup_mode)
    {
        return None;
    }
    let raw_prov = obj
        .get("provenance")
        .and_then(JsonValue::as_str)
        .map(str::trim)
        .unwrap_or("explicit_user");
    let provenance = if INPUT_PREFERENCE_PROVENANCE.contains(&raw_prov) {
        raw_prov
    } else {
        "legacy_migration"
    };
    let mut out = JsonObject::new();
    out.insert("channel_mode", JsonValue::String(channel_mode.to_string()));
    out.insert("cleanup_mode", JsonValue::String(cleanup_mode.to_string()));
    out.insert("provenance", JsonValue::String(provenance.to_string()));
    Some(JsonValue::Object(out))
}

pub(crate) fn older_schema_error() -> String {
    format!(
        "Configuration was saved before settings schema {MIN_CONFIG_SCHEMA_VERSION}, which this version no longer converts. Run AudioForge {LAST_CONVERTING_VERSION} once to convert it."
    )
}

pub(crate) fn check_config_version(data: &JsonObject) -> Result<i64, String> {
    let raw = match data.get("schema_version") {
        None => return Ok(CONFIG_SCHEMA_VERSION),
        Some(v) => v,
    };
    let version = raw
        .as_i64()
        .ok_or_else(|| "Configuration schema_version must be an integer".to_string())?;
    if version < 0 {
        return Err("Configuration schema_version cannot be negative".to_string());
    }
    if version > CONFIG_SCHEMA_VERSION {
        return Err("Configuration was written by a newer AudioForge build".to_string());
    }
    if version < MIN_CONFIG_SCHEMA_VERSION {
        return Err(older_schema_error());
    }
    Ok(version)
}

pub(crate) fn default_config_json() -> JsonValue {
    normalize_app_config(&JsonValue::Object(JsonObject::new())).unwrap()
}

/// Normalize and migrate a parsed `config.json` payload to [`CONFIG_SCHEMA_VERSION`].
pub(crate) fn normalize_app_config(data: &JsonValue) -> Result<JsonValue, String> {
    let obj = match data.as_object() {
        Some(o) => o,
        None => return Ok(default_config_json()),
    };
    let schema_version = check_config_version(obj)?;

    let input_identity = obj
        .get("last_input_device_identity")
        .and_then(DeviceIdentity::from_json)
        .or_else(|| {
            obj.get("last_input_device")
                .and_then(DeviceIdentity::from_json)
        });
    let output_identity = obj
        .get("last_output_device_identity")
        .and_then(DeviceIdentity::from_json)
        .or_else(|| {
            obj.get("last_output_device")
                .and_then(DeviceIdentity::from_json)
        });
    let monitor_identity = obj
        .get("monitor_device_identity")
        .and_then(DeviceIdentity::from_json);

    let start_audio_on_open = match obj.get("start_audio_on_open") {
        None => schema_version >= 3,
        Some(JsonValue::Bool(b)) => *b,
        Some(_) => false,
    };

    let mut parsed_profiles = JsonObject::new();
    if let Some(raw_profiles) = obj
        .get("latency_calibration_profiles")
        .and_then(JsonValue::as_object)
    {
        for (key, value) in raw_profiles.iter() {
            if !matches!(value, JsonValue::Object(_)) {
                continue;
            }
            let Ok(profile) = LatencyCalibrationProfile::from_json(value) else {
                continue;
            };
            let Some((inp, out)) = parse_latency_profile_key(key) else {
                continue;
            };
            let canonical_key = build_device_route_key(Some(&inp), Some(&out));
            parsed_profiles.insert(canonical_key, profile.to_json());
        }
    }

    let mut parsed_bindings = JsonObject::new();
    if let Some(raw_bindings) = obj
        .get("device_preset_bindings")
        .and_then(JsonValue::as_object)
    {
        for (key, value) in raw_bindings.iter() {
            let Some(binding) = parse_device_preset_binding(value) else {
                continue;
            };
            let Some((inp, out)) = parse_latency_profile_key(key) else {
                continue;
            };
            let canonical_key = build_device_route_key(Some(&inp), Some(&out));
            parsed_bindings.insert(canonical_key, binding);
        }
    }

    let mut parsed_device_prefs = JsonObject::new();
    if let Some(raw_prefs) = obj
        .get("input_device_preferences")
        .and_then(JsonValue::as_object)
    {
        for (key, value) in raw_prefs.iter() {
            let Some(pref) = parse_input_device_preference(value) else {
                continue;
            };
            let Some(canonical_key) = canonical_input_preference_key(key) else {
                continue;
            };
            parsed_device_prefs.insert(canonical_key, pref);
        }
    }

    let mut parsed_route_prefs = JsonObject::new();
    if let Some(raw_prefs) = obj
        .get("route_input_preferences")
        .and_then(JsonValue::as_object)
    {
        for (key, value) in raw_prefs.iter() {
            let Some(pref) = parse_input_device_preference(value) else {
                continue;
            };
            let Some((inp, out)) = parse_latency_profile_key(key) else {
                continue;
            };
            let canonical_key = build_device_route_key(Some(&inp), Some(&out));
            parsed_route_prefs.insert(canonical_key, pref);
        }
    }

    if parsed_device_prefs.is_empty() {
        if let Some(ref id) = input_identity {
            if !id.endpoint_id.is_empty()
                && (obj.contains_key("input_channel_mode")
                    || obj.contains_key("input_cleanup_mode"))
            {
                let mut pref = JsonObject::new();
                pref.insert(
                    "channel_mode",
                    JsonValue::String(coerce_string_enum(
                        obj.get("input_channel_mode"),
                        &INPUT_CHANNEL_MODES,
                        "phase_safe_mono",
                    )),
                );
                pref.insert(
                    "cleanup_mode",
                    JsonValue::String(coerce_string_enum(
                        obj.get("input_cleanup_mode"),
                        &INPUT_CLEANUP_MODES,
                        "off",
                    )),
                );
                pref.insert(
                    "provenance",
                    JsonValue::String("legacy_migration".to_string()),
                );
                parsed_device_prefs.insert(
                    build_input_device_preference_key(id),
                    JsonValue::Object(pref),
                );
            }
        }
    }

    let mut first_run_steps = JsonObject::new();
    let raw_steps = obj
        .get("first_run_setup_steps")
        .and_then(JsonValue::as_object);
    for step in FIRST_RUN_SETUP_STEPS {
        let state = raw_steps
            .and_then(|s| s.get(step))
            .and_then(JsonValue::as_str)
            .filter(|s| FIRST_RUN_STEP_STATES.contains(s))
            .unwrap_or("pending");
        first_run_steps.insert(step, JsonValue::String(state.to_string()));
    }

    let preview_device_id = obj
        .get("preview_playback_device_id")
        .and_then(JsonValue::as_str)
        .filter(|s| s.len() <= 4096 && !s.contains('\0'))
        .unwrap_or("")
        .to_string();

    let mute_hotkey = obj
        .get("mute_hotkey")
        .and_then(JsonValue::as_str)
        .filter(|s| s.len() <= 80)
        .unwrap_or("")
        .to_string();

    let last_update_check_utc: String = obj
        .get("last_update_check_utc")
        .and_then(|v| match v {
            JsonValue::Null => None,
            JsonValue::String(s) => Some(s.clone()),
            other => Some(other.py_repr()),
        })
        .unwrap_or_default()
        .chars()
        .take(40)
        .collect();

    let calibration_results: Vec<JsonValue> = obj
        .get("calibration_results")
        .map(parse_calibration_results)
        .unwrap_or_default()
        .iter()
        .map(CalibrationResult::to_json)
        .collect();

    let mut out = JsonObject::new();
    out.insert("schema_version", JsonValue::Int(CONFIG_SCHEMA_VERSION));
    out.insert(
        "last_input_device",
        JsonValue::String(coerce_device_name(
            obj.get("last_input_device"),
            input_identity.as_ref(),
        )),
    );
    out.insert(
        "last_output_device",
        JsonValue::String(coerce_device_name(
            obj.get("last_output_device"),
            output_identity.as_ref(),
        )),
    );
    out.insert(
        "last_input_device_identity",
        input_identity.map_or(JsonValue::Null, |id| id.to_json()),
    );
    out.insert(
        "last_output_device_identity",
        output_identity.map_or(JsonValue::Null, |id| id.to_json()),
    );
    out.insert(
        "preview_playback_device_id",
        JsonValue::String(preview_device_id),
    );
    out.insert(
        "input_channel_mode",
        JsonValue::String(coerce_string_enum(
            obj.get("input_channel_mode"),
            &INPUT_CHANNEL_MODES,
            "phase_safe_mono",
        )),
    );
    out.insert(
        "input_cleanup_mode",
        JsonValue::String(coerce_string_enum(
            obj.get("input_cleanup_mode"),
            &INPUT_CLEANUP_MODES,
            "off",
        )),
    );
    out.insert(
        "input_exclusive_mode",
        JsonValue::Bool(coerce_config_bool(obj.get("input_exclusive_mode"), false)),
    );
    out.insert(
        "last_preset",
        JsonValue::String(
            obj.get("last_preset")
                .and_then(JsonValue::as_str)
                .unwrap_or("")
                .to_string(),
        ),
    );
    out.insert(
        "startup_preset",
        JsonValue::String(
            obj.get("startup_preset")
                .and_then(JsonValue::as_str)
                .unwrap_or("")
                .to_string(),
        ),
    );
    out.insert(
        "window_geometry",
        coerce_window_geometry(obj.get("window_geometry")).unwrap_or(JsonValue::Null),
    );
    out.insert(
        "use_measured_latency",
        JsonValue::Bool(coerce_config_bool(obj.get("use_measured_latency"), true)),
    );
    out.insert(
        "voice_setup_dynamics_intensity",
        JsonValue::String(coerce_string_enum(
            obj.get("voice_setup_dynamics_intensity"),
            &DYNAMICS_INTENSITIES,
            "balanced",
        )),
    );
    out.insert(
        "voice_setup_custom_p95_db",
        JsonValue::Float(coerce_float(
            obj.get("voice_setup_custom_p95_db"),
            3.5,
            1.0,
            8.0,
        )),
    );
    out.insert(
        "voice_setup_custom_peak_cap_db",
        JsonValue::Float(coerce_float(
            obj.get("voice_setup_custom_peak_cap_db"),
            8.0,
            1.5,
            12.0,
        )),
    );
    out.insert(
        "latency_calibration_profiles",
        JsonValue::Object(parsed_profiles),
    );
    out.insert(
        "auto_apply_device_presets",
        JsonValue::Bool(coerce_config_bool(
            obj.get("auto_apply_device_presets"),
            true,
        )),
    );
    out.insert("device_preset_bindings", JsonValue::Object(parsed_bindings));
    out.insert(
        "input_device_preferences",
        JsonValue::Object(parsed_device_prefs),
    );
    out.insert(
        "route_input_preferences",
        JsonValue::Object(parsed_route_prefs),
    );
    out.insert(
        "user_muted",
        JsonValue::Bool(coerce_config_bool(obj.get("user_muted"), false)),
    );
    out.insert(
        "close_to_tray",
        JsonValue::Bool(coerce_config_bool(obj.get("close_to_tray"), false)),
    );
    out.insert(
        "confirm_quit_when_live",
        JsonValue::Bool(coerce_config_bool(obj.get("confirm_quit_when_live"), true)),
    );
    out.insert("mute_hotkey", JsonValue::String(mute_hotkey));
    out.insert(
        "mute_hotkey_mode",
        JsonValue::String(coerce_string_enum(
            obj.get("mute_hotkey_mode"),
            &MUTE_HOTKEY_MODES,
            "toggle",
        )),
    );
    out.insert("start_audio_on_open", JsonValue::Bool(start_audio_on_open));
    out.insert(
        "monitor_device_identity",
        monitor_identity.map_or(JsonValue::Null, |id| id.to_json()),
    );
    out.insert(
        "monitor_volume",
        JsonValue::Float(coerce_float(obj.get("monitor_volume"), 0.8, 0.0, 1.0)),
    );
    out.insert(
        "check_for_updates_enabled",
        JsonValue::Bool(coerce_config_bool(
            obj.get("check_for_updates_enabled"),
            true,
        )),
    );
    out.insert(
        "last_update_check_utc",
        JsonValue::String(last_update_check_utc),
    );
    out.insert("calibration_results", JsonValue::Array(calibration_results));
    out.insert(
        "first_run_setup_state",
        JsonValue::String(coerce_string_enum(
            obj.get("first_run_setup_state"),
            &FIRST_RUN_SETUP_STATES,
            "not_started",
        )),
    );
    out.insert(
        "first_run_setup_step",
        JsonValue::String(coerce_string_enum(
            obj.get("first_run_setup_step"),
            &FIRST_RUN_SETUP_STEPS,
            "devices",
        )),
    );
    out.insert("first_run_setup_steps", JsonValue::Object(first_run_steps));
    Ok(JsonValue::Object(out))
}

/// Preserve a corrupt or newer config.json in a capped slot (`.corrupt` .. `.corrupt.999`),
/// deduplicating identical existing recovery copies.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn preserve_invalid_config_native(filepath: &Path) -> bool {
    let parent = filepath.parent().unwrap_or_else(|| Path::new("."));
    let base_name = filepath
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| "config.json".to_string());
    for index in 0..MAX_RECOVERY_COPIES {
        let suffix = if index == 0 {
            ".corrupt".to_string()
        } else {
            format!(".corrupt.{index}")
        };
        let backup = parent.join(format!("{base_name}{suffix}"));
        let mut opts = OpenOptions::new();
        opts.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        match opts.open(&backup) {
            Ok(mut dst) => {
                let copy_res = (|| -> io::Result<()> {
                    let mut src = File::open(filepath)?;
                    io::copy(&mut src, &mut dst)?;
                    dst.flush()?;
                    dst.sync_all()?;
                    Ok(())
                })();
                if copy_res.is_ok() {
                    return true;
                }
                drop(dst);
                let _ = fs::remove_file(&backup);
                return false;
            }
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {
                if files_equal(filepath, &backup).unwrap_or(false) {
                    return true;
                }
                continue;
            }
            Err(_) => return false,
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn window_geometry_bounds_and_clamping() {
        let bad = parse_json(r#"{"x":3000000000,"y":0,"width":800,"height":600}"#).unwrap();
        assert!(coerce_window_geometry(Some(&bad)).is_none());

        let small =
            parse_json(r#"{"x":10.2,"y":20.7,"width":300,"height":200,"maximized":true}"#).unwrap();
        let coerced = coerce_window_geometry(Some(&small)).unwrap();
        let obj = coerced.as_object().unwrap();
        assert_eq!(obj.get("x").unwrap().as_i64(), Some(10));
        assert_eq!(obj.get("y").unwrap().as_i64(), Some(21));
        assert_eq!(obj.get("width").unwrap().as_i64(), Some(640));
        assert_eq!(obj.get("height").unwrap().as_i64(), Some(480));
        assert_eq!(obj.get("maximized").unwrap().as_bool(), Some(true));
    }

    #[test]
    fn deep_route_keys_are_rejected_without_panic() {
        let deep = "[".repeat(200_000);
        assert!(parse_latency_profile_key(&deep).is_none());
        assert!(canonical_input_preference_key(&deep).is_none());
    }

    #[test]
    fn recovery_copy_deduplicates_identical_files() {
        let dir = std::env::temp_dir().join(format!("af-cfg-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let cfg = dir.join("config.json");
        fs::write(&cfg, b"{\"broken\":").unwrap();

        assert!(preserve_invalid_config_native(&cfg));
        assert!(preserve_invalid_config_native(&cfg));
        let corrupts: Vec<_> = fs::read_dir(&dir)
            .unwrap()
            .filter_map(Result::ok)
            .filter(|e| e.file_name().to_string_lossy().contains(".corrupt"))
            .collect();
        assert_eq!(corrupts.len(), 1);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn schema_version_guards() {
        let mut obj = JsonObject::new();
        obj.insert("schema_version", JsonValue::Int(CONFIG_SCHEMA_VERSION + 1));
        assert!(check_config_version(&obj).is_err());

        obj.insert("schema_version", JsonValue::Int(-1));
        assert!(check_config_version(&obj).is_err());

        obj.insert("schema_version", JsonValue::Int(1));
        assert!(check_config_version(&obj).is_err());

        obj.insert("schema_version", JsonValue::Int(2));
        assert_eq!(check_config_version(&obj).unwrap(), 2);
    }
}
