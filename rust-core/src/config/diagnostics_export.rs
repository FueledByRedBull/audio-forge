//! Privacy-safe support diagnostics snapshot builder, RuntimeSnapshot normalizer,
//! and HMAC-SHA256 device pseudonymization (reusing [`crate::dsp::sha256::Sha256`]).

use std::collections::BTreeSet;

use crate::analysis::qpc_latency::{
    RAW_MODE_ACCEPTED, RAW_MODE_FAILED, RAW_MODE_INTERFACE_UNAVAILABLE, RAW_MODE_NOT_REQUESTED,
    RAW_MODE_REJECTED_FALLBACK,
};
use crate::config::calibration::{now_utc_iso, parse_iso_timestamp_to_utc_z};
use crate::config::json::{serialize_json, JsonObject, JsonValue, SerializeOptions};
use crate::dsp::noise_suppressor::NOISE_MODEL_IDS;
use crate::dsp::sha256::hmac_sha256_hex;

pub(crate) const SCHEMA_NAME: &str = "audioforge-support-snapshot";
pub(crate) const SCHEMA_VERSION: i64 = 3;
pub(crate) const MAX_SERIALIZED_BYTES: usize = 128 * 1024;
pub(crate) const MIN_PSEUDONYM_KEY_BYTES: usize = 16;

const MAX_SETUP_CODES: usize = 16;
const MAX_SETUP_MESSAGES: usize = 8;
const MAX_SETUP_NUMBERS: usize = 32;
const MAX_SETUP_TEXT: usize = 240;
const MAX_SETUP_INTEGER: i64 = 1_i64 << 53;

pub(crate) const SETUP_KINDS: &[&str] = &["voice_setup", "auto_eq"];
pub(crate) const SETUP_OUTCOMES: &[&str] = &[
    "applied",
    "verified",
    "rolled_back",
    "refused",
    "advisory",
    "cancelled",
    "failed",
];
pub(crate) const SETUP_EXPORT_FIELDS: &[&str] = &[
    "kind",
    "outcome",
    "reason_codes",
    "numbers",
    "message_count",
    "recorded_at",
];
pub(crate) const SETUP_NUMBER_STRINGS: &[&str] =
    &["good", "too_hot", "too_quiet", "silent", "unreadable"];

pub(crate) const CHANNEL_MODES: &[&str] =
    &["average", "left", "right", "max_rms", "phase_safe_mono"];
pub(crate) const CLEANUP_MODES: &[&str] = &["off", "gentle", "strong"];
pub(crate) const DYNAMICS_INTENSITIES: &[&str] = &["gentle", "balanced", "dense", "custom"];
pub(crate) const FIRST_RUN_STATES: &[&str] = &[
    "not_started",
    "in_progress",
    "completed",
    "completed_with_skips",
];
pub(crate) const FIRST_RUN_STEPS: &[&str] = &["devices", "route", "latency", "voice"];
pub(crate) const PHASE_RESCUE_STRATEGIES: &[&str] =
    &["none", "delay_left", "delay_right", "polarity_flip"];
pub(crate) const RAW_MODE_STATUSES: &[&str] = &[
    RAW_MODE_ACCEPTED,
    RAW_MODE_REJECTED_FALLBACK,
    RAW_MODE_INTERFACE_UNAVAILABLE,
    RAW_MODE_NOT_REQUESTED,
    RAW_MODE_FAILED,
];
pub(crate) const RT_ERROR_NAMES: &[&str] = &[
    "none",
    "input stream error",
    "output stream error",
    "output queue overflow",
    "input backlog dropped",
    "suppressor backend failed",
    "suppressor produced non-finite output",
    "fixed real-time buffer overflow",
    "input resampler failed",
];

pub(crate) const CONFIG_ENUMS: &[(&str, &[&str])] = &[
    ("input_channel_mode", CHANNEL_MODES),
    ("input_cleanup_mode", CLEANUP_MODES),
    ("voice_setup_dynamics_intensity", DYNAMICS_INTENSITIES),
    ("first_run_setup_state", FIRST_RUN_STATES),
    ("first_run_setup_step", FIRST_RUN_STEPS),
];
pub(crate) const CONFIG_NUMBERS: &[&str] = &[
    "voice_setup_custom_p95_db",
    "voice_setup_custom_peak_cap_db",
];
pub(crate) const CONFIG_BOOLS: &[&str] = &[
    "use_measured_latency",
    "auto_apply_device_presets",
    "input_exclusive_mode",
];

pub(crate) const PROCESSING_GATE_FIELDS: &[&str] = &[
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
pub(crate) const PROCESSING_EQ_FIELDS: &[&str] = &["schema_version", "enabled", "bands", "layers"];
pub(crate) const PROCESSING_RNNOISE_FIELDS: &[&str] =
    &["enabled", "strength", "model", "attenuation_limit_db"];
pub(crate) const PROCESSING_DEESSER_FIELDS: &[&str] = &[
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
pub(crate) const PROCESSING_COMPRESSOR_FIELDS: &[&str] = &[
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
pub(crate) const PROCESSING_WARMTH_FIELDS: &[&str] = &["enabled", "drive_db", "character", "mix"];
pub(crate) const PROCESSING_LIMITER_FIELDS: &[&str] = &[
    "enabled",
    "ceiling_db",
    "release_ms",
    "careful_output_enabled",
];

pub(crate) const PROCESSING_SECTIONS: &[(&str, &[&str])] = &[
    ("gate", PROCESSING_GATE_FIELDS),
    ("eq", PROCESSING_EQ_FIELDS),
    ("rnnoise", PROCESSING_RNNOISE_FIELDS),
    ("deesser", PROCESSING_DEESSER_FIELDS),
    ("compressor", PROCESSING_COMPRESSOR_FIELDS),
    ("warmth", PROCESSING_WARMTH_FIELDS),
    ("limiter", PROCESSING_LIMITER_FIELDS),
];

pub(crate) const EQ_BAND_FIELDS: &[&str] = &[
    "filter_type",
    "frequency_hz",
    "gain_db",
    "q",
    "bandwidth_mode",
    "bandwidth_octaves",
    "slope_db_per_octave",
    "stage",
    "enabled",
];
pub(crate) const EQ_BAND_OPTIONAL_FIELDS: &[&str] = &[
    "dynamic_enabled",
    "dynamic_threshold_db",
    "dynamic_range_db",
    "dynamic_attack_ms",
    "dynamic_release_ms",
];
pub(crate) const EQ_BAND_FILTER_TYPES: &[&str] = &[
    "bell",
    "notch",
    "low_shelf",
    "high_shelf",
    "high_pass",
    "low_pass",
];
pub(crate) const EQ_BAND_BANDWIDTH_MODES: &[&str] = &["q", "octaves"];
pub(crate) const EQ_BAND_STAGES: &[&str] = &["combined", "correction", "tone"];

pub(crate) const RUNTIME_NUMBERS: &[&str] = &[
    "deesser_detector_confidence",
    "downstream_non_finite_count",
    "engine_latency_ms",
    "gate_chatter_event_count",
    "gate_fused_score",
    "input_backlog_dropped_samples",
    "input_backlog_recovery_count",
    "input_callback_error_count",
    "input_device_buffer_frames",
    "input_device_latency_ms",
    "input_device_period_frames",
    "input_dropped_samples",
    "input_exclusive_mode_failure_code",
    "input_fixed_buffer_frames",
    "input_low_period_frames",
    "input_peak_db",
    "input_phase_estimated_delay_samples",
    "input_phase_warning_count",
    "input_raw_mode_hresult",
    "input_rms_db",
    "input_spectrum_dropped_blocks",
    "input_stereo_correlation",
    "jitter_dropped_samples",
    "latency_compensation_ms",
    "limiter_gain_reduction_db",
    "limiter_peak_gain_reduction_db",
    "lock_contention_count",
    "monitor_callback_error_count",
    "monitor_dropped_samples",
    "noise_attenuation_limit_db",
    "noise_post_filter_beta",
    "noise_selection_dropped_count",
    "output_callback_error_count",
    "output_clip_event_count",
    "output_clip_peak_db",
    "output_device_buffer_failure_code",
    "output_device_buffer_frames",
    "output_device_latency_ms",
    "output_device_period_frames",
    "output_device_stream_latency_ms",
    "output_fixed_buffer_frames",
    "output_largest_callback_frames",
    "output_low_period_failure_code",
    "output_low_period_frames",
    "output_priming_underrun_total",
    "output_raw_mode_hresult",
    "output_recovery_count",
    "output_recovery_event_count",
    "output_resampler_delay_samples",
    "output_resampler_error_count",
    "output_retime_adjustment_count",
    "output_sample_rate",
    "output_short_term_lufs",
    "output_short_write_dropped_samples",
    "output_sustained_callback_frames",
    "output_true_peak_db",
    "output_true_peak_event_count",
    "output_true_peak_gain_reduction_db",
    "output_true_peak_headroom_db",
    "output_underrun_streak",
    "output_underrun_total",
    "own_microphone_refusal_count",
    "rejected_control_value_count",
    "route_latency_ms",
    "rt_buffer_overflow_count",
    "stream_restart_count",
    "suppressor_non_finite_count",
    "total_latency_ms",
];

pub(crate) const RUNTIME_BOOLS: &[&str] = &[
    "default_source_watch_failed",
    "dsp_scheduling_degraded",
    "dsp_timer_period_active",
    "gate_auto_relax_active",
    "input_cleanup_hum_detected",
    "input_cleanup_rumble_detected",
    "input_exclusive_mode_active",
    "input_exclusive_mode_requested",
    "input_phase_polarity_flipped",
    "input_resampler_active",
    "input_spectrum_worker_failed",
    "limiter_careful_output_enabled",
    "noise_backend_available",
    "noise_backend_failed",
    "output_device_buffer_known",
    "output_resampler_active",
    "raw_monitor_enabled",
    "recovery_suppressed",
];

pub(crate) const RUNTIME_ENUMS: &[(&str, &[&str])] = &[
    ("input_channel_mode", CHANNEL_MODES),
    ("input_cleanup_mode", CLEANUP_MODES),
    ("input_phase_rescue_strategy", PHASE_RESCUE_STRATEGIES),
    ("input_raw_mode_status", RAW_MODE_STATUSES),
    ("noise_model", &NOISE_MODEL_IDS),
    ("output_raw_mode_status", RAW_MODE_STATUSES),
    ("rt_error_name", RT_ERROR_NAMES),
];

/// Windows-only runtime fields omitted from export when `None` or invalid.
const RUNTIME_OPTIONAL_NUMBERS: &[&str] = &["input_raw_mode_hresult", "output_raw_mode_hresult"];
const RUNTIME_OPTIONAL_ENUMS: &[&str] = &["input_raw_mode_status", "output_raw_mode_status"];

pub(crate) const INTERFACE_ENUMS: &[(&str, &[&str])] = &[
    ("view", &["quick", "error"]),
    (
        "classic_reason",
        &[
            "none",
            "bridge_failed",
            "qml_not_ready",
            "scene_graph_error",
            "no_renderer",
        ],
    ),
    (
        "graphics_api",
        &[
            "software",
            "software_after_failure",
            "opengl",
            "direct3d11",
            "vulkan",
            "null",
            "unknown",
            "not_applicable",
        ],
    ),
];

pub(crate) const SYSTEM_FIELDS: &[&str] = &[
    "operating_system",
    "os_release",
    "os_version",
    "architecture",
    "python_version",
    "python_implementation",
];

pub(crate) const ROOT_FIELDS: &[&str] = &[
    "schema",
    "generated_at_utc",
    "application",
    "system",
    "audio_engine",
    "configuration",
    "processing",
    "runtime",
    "setup_result",
    "interface",
    "privacy",
];

pub(crate) const PRIVACY_FIELDS: &[&str] = &[
    "raw_audio_included",
    "environment_variables_included",
    "arbitrary_paths_included",
    "raw_device_names_included",
    "secrets_included",
    "pseudonyms_are_report_local",
    "setup_message_text_included",
];

/// Complete `RuntimeSnapshot` field table for single-pass diagnostics normalization.
pub(crate) const RUNTIME_SNAPSHOT_FIELDS: &[(&str, &str)] = &[
    ("noise_model", "text"),
    ("noise_attenuation_limit_db", "number"),
    ("noise_post_filter_beta", "number"),
    ("noise_backend_available", "bool"),
    ("noise_backend_failed", "bool"),
    ("noise_backend_error", "text"),
    ("noise_selection_dropped_count", "number"),
    ("input_spectrum_dropped_blocks", "number"),
    ("input_spectrum_worker_failed", "bool"),
    ("suppressor_non_finite_count", "number"),
    ("downstream_non_finite_count", "number"),
    ("input_dropped_samples", "number"),
    ("input_backlog_recovery_count", "number"),
    ("input_backlog_dropped_samples", "number"),
    ("lock_contention_count", "number"),
    ("output_underrun_total", "number"),
    ("output_priming_underrun_total", "number"),
    ("output_underrun_streak", "number"),
    ("jitter_dropped_samples", "number"),
    ("output_retime_adjustment_count", "number"),
    ("output_resampler_error_count", "number"),
    ("output_recovery_event_count", "number"),
    ("output_recovery_count", "number"),
    ("output_short_write_dropped_samples", "number"),
    ("stream_restart_count", "number"),
    ("input_callback_error_count", "number"),
    ("output_callback_error_count", "number"),
    ("input_stream_error_count", "number"),
    ("output_stream_error_count", "number"),
    ("rt_buffer_overflow_count", "number"),
    ("rt_error_name", "text"),
    ("rejected_control_value_count", "number"),
    ("dsp_scheduling_degraded", "bool"),
    ("dsp_timer_period_active", "bool"),
    ("monitor_callback_error_count", "number"),
    ("monitor_dropped_samples", "number"),
    ("recovery_suppressed", "bool"),
    ("last_restart_reason", "text"),
    ("last_stream_error", "text"),
    ("auto_makeup_error", "text"),
    ("vad_worker_error", "text"),
    ("input_channel_mode", "text"),
    ("input_cleanup_mode", "text"),
    ("input_cleanup_hum_detected", "bool"),
    ("input_cleanup_rumble_detected", "bool"),
    ("input_cleanup_high_pass_hz", "number"),
    ("input_crest_factor_db", "number"),
    ("input_stereo_correlation", "number"),
    ("input_phase_warning_count", "number"),
    ("input_phase_rescue_strategy", "text"),
    ("input_phase_estimated_delay_samples", "number"),
    ("input_phase_polarity_flipped", "bool"),
    ("clip_event_count", "number"),
    ("clip_peak_db", "number"),
    ("output_crest_factor_db", "number"),
    ("output_short_term_lufs", "number"),
    ("output_clip_event_count", "number"),
    ("output_clip_peak_db", "number"),
    ("output_true_peak_event_count", "number"),
    ("output_true_peak_db", "number"),
    ("output_true_peak_gain_reduction_db", "number"),
    ("output_true_peak_gain_reduction_history_db", "number"),
    ("output_true_peak_headroom_db", "number"),
    ("limiter_gain_reduction_db", "number"),
    ("limiter_peak_gain_reduction_db", "number"),
    ("limiter_gain_reduction_history_db", "number"),
    ("limiter_careful_output_enabled", "bool"),
    ("limiter_effective_ceiling_db", "number"),
    ("raw_monitor_enabled", "bool"),
    ("gate_chatter_event_count", "number"),
    ("gate_auto_relax_active", "bool"),
    ("gate_fused_score", "number"),
    ("gate_gain_db", "number"),
    ("gate_detector_db", "number"),
    ("deesser_detector_confidence", "number"),
    ("input_resampler_active", "bool"),
    ("output_resampler_active", "bool"),
    ("input_sample_rate", "number"),
    ("output_sample_rate", "number"),
    ("input_fixed_buffer_frames", "number"),
    ("input_low_period_frames", "number"),
    ("input_device_period_frames", "number"),
    ("input_device_buffer_frames", "number"),
    ("input_device_latency_ms", "number"),
    ("input_exclusive_mode_requested", "bool"),
    ("input_exclusive_mode_active", "bool"),
    ("input_exclusive_mode_failure_code", "number"),
    ("input_raw_mode_status", "text"),
    ("input_raw_mode_hresult", "number"),
    ("output_fixed_buffer_frames", "number"),
    ("output_low_period_frames", "number"),
    ("output_low_period_failure_code", "number"),
    ("output_raw_mode_status", "text"),
    ("output_raw_mode_hresult", "number"),
    ("output_largest_callback_frames", "number"),
    ("output_sustained_callback_frames", "number"),
    ("output_resampler_delay_samples", "number"),
    ("engine_latency_ms", "number"),
    ("total_latency_ms", "number"),
    ("route_latency_ms", "number"),
    ("output_device_latency_ms", "number"),
    ("output_device_stream_latency_ms", "number"),
    ("output_device_buffer_frames", "number"),
    ("output_device_period_frames", "number"),
    ("output_device_buffer_known", "bool"),
    ("output_device_buffer_failure_code", "number"),
    ("latency_compensation_ms", "number"),
    ("input_rms_db", "number"),
    ("input_peak_db", "number"),
    ("own_microphone_refusal_count", "number"),
    ("default_source_watch_failed", "bool"),
];

fn safe_enum(value: Option<&JsonValue>, allowed: &[&str]) -> String {
    match value.and_then(JsonValue::as_str) {
        Some(s) if allowed.contains(&s) => s.to_string(),
        _ => "other".to_string(),
    }
}

fn finite_number(value: Option<&JsonValue>) -> Option<JsonValue> {
    match value? {
        JsonValue::Int(n) => Some(JsonValue::Int(*n)),
        JsonValue::BigInt(s) => Some(JsonValue::BigInt(s.clone())),
        JsonValue::Float(f) if f.is_finite() => Some(JsonValue::Float(*f)),
        _ => None,
    }
}

fn safe_system_text(value: &str) -> String {
    let text: String = value.chars().take(256).collect();
    let lowered = text.to_lowercase();
    if text.contains(":\\")
        || text.contains(":/")
        || text.contains("\\\\")
        || lowered.contains("/home/")
        || lowered.contains("/users/")
        || text.contains('\n')
        || text.contains('\r')
    {
        "redacted".to_string()
    } else {
        text
    }
}

fn is_code(s: &str, limit: usize) -> bool {
    !s.is_empty()
        && s.len() <= limit
        && s.is_ascii()
        && s.bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_')
}

fn sanitize_setup_number(value: &JsonValue) -> Option<JsonValue> {
    match value {
        JsonValue::Bool(b) => Some(JsonValue::Bool(*b)),
        JsonValue::Int(n) => {
            (n.unsigned_abs() <= MAX_SETUP_INTEGER as u64).then_some(JsonValue::Int(*n))
        }
        JsonValue::BigInt(_) => None,
        JsonValue::Float(f) => f.is_finite().then_some(JsonValue::Float(*f)),
        JsonValue::String(s) => {
            if let Ok(parsed) = s.trim().parse::<f64>() {
                return parsed.is_finite().then_some(JsonValue::Float(parsed));
            }
            let filtered: String = s.chars().take(32).filter(|c| !c.is_control()).collect();
            Some(JsonValue::String(filtered))
        }
        _ => None,
    }
}

/// Validate and bound a setup result; non-object inputs return `None`.
pub(crate) fn sanitize_setup_result(result: &JsonValue) -> Option<JsonValue> {
    let obj = result.as_object()?;
    let mut clean_numbers = JsonObject::new();
    if let Some(numbers) = obj.get("numbers").and_then(JsonValue::as_object) {
        for (name, val) in numbers.iter() {
            if clean_numbers.len() >= MAX_SETUP_NUMBERS {
                break;
            }
            if is_code(name, 48) {
                if let Some(clean_val) = sanitize_setup_number(val) {
                    clean_numbers.insert(name, clean_val);
                }
            }
        }
    }

    let reason_codes: Vec<JsonValue> = obj
        .get("reason_codes")
        .and_then(JsonValue::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(JsonValue::as_str)
                .filter(|code| is_code(code, 64))
                .take(MAX_SETUP_CODES)
                .map(|c| JsonValue::String(c.to_string()))
                .collect()
        })
        .unwrap_or_default();

    let messages: Vec<JsonValue> = obj
        .get("messages")
        .and_then(JsonValue::as_array)
        .map(|arr| {
            arr.iter()
                .take(MAX_SETUP_MESSAGES)
                .map(|msg| {
                    let raw = match msg {
                        JsonValue::String(s) => s.clone(),
                        other => other.py_repr(),
                    };
                    let collapsed = raw.split_whitespace().collect::<Vec<_>>().join(" ");
                    let truncated: String = collapsed.chars().take(MAX_SETUP_TEXT).collect();
                    JsonValue::String(truncated)
                })
                .collect()
        })
        .unwrap_or_default();

    let recorded_at = obj
        .get("recorded_at")
        .and_then(JsonValue::as_str)
        .and_then(parse_iso_timestamp_to_utc_z)
        .unwrap_or_else(|| now_utc_iso(true));

    let mut out = JsonObject::new();
    out.insert(
        "kind",
        JsonValue::String(safe_enum(obj.get("kind"), SETUP_KINDS)),
    );
    out.insert(
        "outcome",
        JsonValue::String(safe_enum(obj.get("outcome"), SETUP_OUTCOMES)),
    );
    out.insert("reason_codes", JsonValue::Array(reason_codes));
    out.insert("messages", JsonValue::Array(messages));
    out.insert("numbers", JsonValue::Object(clean_numbers));
    out.insert("recorded_at", JsonValue::String(recorded_at));
    Some(JsonValue::Object(out))
}

fn exported_setup_result(result: Option<&JsonValue>) -> JsonValue {
    let Some(val) = result else {
        return JsonValue::Null;
    };
    let Some(JsonValue::Object(clean)) = sanitize_setup_result(val) else {
        return JsonValue::Null;
    };
    let mut exported_numbers = JsonObject::new();
    if let Some(numbers) = clean.get("numbers").and_then(JsonValue::as_object) {
        for (name, v) in numbers.iter() {
            if let Some(s) = v.as_str() {
                if !SETUP_NUMBER_STRINGS.contains(&s) {
                    continue;
                }
            }
            exported_numbers.insert(name, v.clone());
        }
    }
    let message_count = clean
        .get("messages")
        .and_then(JsonValue::as_array)
        .map_or(0, |a| a.len() as i64);

    let mut out = JsonObject::new();
    out.insert("kind", clean.get("kind").unwrap().clone());
    out.insert("outcome", clean.get("outcome").unwrap().clone());
    out.insert("reason_codes", clean.get("reason_codes").unwrap().clone());
    out.insert("numbers", JsonValue::Object(exported_numbers));
    out.insert("message_count", JsonValue::Int(message_count));
    out.insert("recorded_at", clean.get("recorded_at").unwrap().clone());
    JsonValue::Object(out)
}

/// Pseudonymize a device identity with report-local HMAC-SHA256.
pub(crate) fn pseudonymized_device(device: Option<&JsonValue>, key: &[u8]) -> JsonValue {
    let Some(val) = device else {
        return JsonValue::Null;
    };
    let (identity, is_default) = match val {
        JsonValue::Null => return JsonValue::Null,
        JsonValue::String(s) => {
            let name = s.trim();
            if name.is_empty() {
                return JsonValue::Null;
            }
            (format!("name:{}", name.to_lowercase()), false)
        }
        JsonValue::Object(obj) => {
            let name = obj
                .get("name")
                .map(|v| match v {
                    JsonValue::String(s) => s.trim().to_string(),
                    JsonValue::Null => "None".to_string(),
                    other => other.py_repr(),
                })
                .unwrap_or_default();
            if name.is_empty() {
                return JsonValue::Null;
            }
            let is_default = obj
                .get("is_default")
                .and_then(JsonValue::as_bool)
                .unwrap_or(false);
            let endpoint_id = obj
                .get("endpoint_id")
                .and_then(JsonValue::as_str)
                .map(str::trim)
                .unwrap_or("");
            let host_api = obj
                .get("host_api")
                .and_then(JsonValue::as_str)
                .map(|s| s.trim().to_lowercase())
                .unwrap_or_default();
            let direction = obj
                .get("direction")
                .and_then(JsonValue::as_str)
                .map(|s| s.trim().to_lowercase())
                .unwrap_or_default();
            let identity = if !endpoint_id.is_empty() {
                format!("endpoint:{host_api}:{direction}:{endpoint_id}")
            } else {
                let ord = obj
                    .get("name_ordinal")
                    .map_or_else(|| "None".to_string(), JsonValue::py_repr);
                let sr = obj
                    .get("sample_rate")
                    .map_or_else(|| "None".to_string(), JsonValue::py_repr);
                let ch = obj
                    .get("channels")
                    .map_or_else(|| "None".to_string(), JsonValue::py_repr);
                format!(
                    "fallback:{host_api}:{direction}:{}:{ord}:{sr}:{ch}",
                    name.to_lowercase()
                )
            };
            (identity, is_default)
        }
        _ => return JsonValue::Null,
    };
    let digest = hmac_sha256_hex(key, identity.as_bytes());
    let mut out = JsonObject::new();
    out.insert(
        "pseudonym",
        JsonValue::String(format!("device-{}", &digest[..16])),
    );
    out.insert("is_default", JsonValue::Bool(is_default));
    JsonValue::Object(out)
}

fn sanitized_config(config: &JsonObject) -> JsonValue {
    let mut out = JsonObject::new();
    for &(key, allowed) in CONFIG_ENUMS {
        out.insert(key, JsonValue::String(safe_enum(config.get(key), allowed)));
    }
    for &key in CONFIG_BOOLS {
        if let Some(JsonValue::Bool(b)) = config.get(key) {
            out.insert(key, JsonValue::Bool(*b));
        }
    }
    for &key in CONFIG_NUMBERS {
        if let Some(num) = finite_number(config.get(key)) {
            out.insert(key, num);
        }
    }
    let profile_count = config
        .get("latency_calibration_profiles")
        .and_then(JsonValue::as_object)
        .map_or(0, |o| o.len() as i64);
    let binding_count = config
        .get("device_preset_bindings")
        .and_then(JsonValue::as_object)
        .map_or(0, |o| o.len() as i64);
    out.insert("saved_latency_profile_count", JsonValue::Int(profile_count));
    out.insert("device_preset_binding_count", JsonValue::Int(binding_count));
    JsonValue::Object(out)
}

fn sanitized_eq_bands(value: Option<&JsonValue>) -> Option<Vec<JsonValue>> {
    let arr = value?.as_array()?;
    if arr.len() > 32 {
        return None;
    }
    let mut bands = Vec::with_capacity(arr.len());
    for raw in arr {
        let Some(raw_obj) = raw.as_object() else {
            continue;
        };
        let mut band = JsonObject::new();
        let mut sorted_req = EQ_BAND_FIELDS.to_vec();
        sorted_req.sort_unstable();
        for key in sorted_req {
            let band_val = raw_obj.get(key);
            match key {
                "filter_type" => {
                    band.insert(
                        key,
                        JsonValue::String(safe_enum(band_val, EQ_BAND_FILTER_TYPES)),
                    );
                }
                "bandwidth_mode" => {
                    band.insert(
                        key,
                        JsonValue::String(safe_enum(band_val, EQ_BAND_BANDWIDTH_MODES)),
                    );
                }
                "stage" => {
                    band.insert(key, JsonValue::String(safe_enum(band_val, EQ_BAND_STAGES)));
                }
                _ => match band_val {
                    Some(JsonValue::Bool(b)) => band.insert(key, JsonValue::Bool(*b)),
                    Some(JsonValue::Null) | None => band.insert(key, JsonValue::Null),
                    Some(v) => {
                        if let Some(num) = finite_number(Some(v)) {
                            band.insert(key, num);
                        }
                    }
                },
            }
        }
        let mut sorted_opt = EQ_BAND_OPTIONAL_FIELDS.to_vec();
        sorted_opt.sort_unstable();
        for key in sorted_opt {
            if let Some(v) = raw_obj.get(key) {
                match v {
                    JsonValue::Bool(b) => band.insert(key, JsonValue::Bool(*b)),
                    other => {
                        if let Some(num) = finite_number(Some(other)) {
                            band.insert(key, num);
                        }
                    }
                }
            }
        }
        bands.push(JsonValue::Object(band));
    }
    Some(bands)
}

fn sanitized_processing(processing: &JsonObject) -> JsonValue {
    let mut out = JsonObject::new();
    for &(section, allowed_fields) in PROCESSING_SECTIONS {
        let Some(raw_sec) = processing.get(section).and_then(JsonValue::as_object) else {
            continue;
        };
        let mut clean_sec = JsonObject::new();
        let mut sorted_fields = allowed_fields.to_vec();
        sorted_fields.sort_unstable();
        for key in sorted_fields {
            let val = raw_sec.get(key);
            if section == "rnnoise" && key == "model" {
                clean_sec.insert(key, JsonValue::String(safe_enum(val, &NOISE_MODEL_IDS)));
            } else if section == "eq" && key == "bands" {
                if let Some(bands) = sanitized_eq_bands(val) {
                    clean_sec.insert(key, JsonValue::Array(bands));
                }
            } else if section == "eq" && key == "layers" {
                if let Some(layers_obj) = val.and_then(JsonValue::as_object) {
                    let mut clean_layers = JsonObject::new();
                    for layer_name in ["correction", "tone"] {
                        if let Some(bands) = sanitized_eq_bands(layers_obj.get(layer_name)) {
                            clean_layers.insert(layer_name, JsonValue::Array(bands));
                        }
                    }
                    clean_sec.insert(key, JsonValue::Object(clean_layers));
                }
            } else if let Some(JsonValue::Bool(b)) = val {
                clean_sec.insert(key, JsonValue::Bool(*b));
            } else if let Some(arr) = val.and_then(JsonValue::as_array) {
                let mut nums = Vec::new();
                let mut all_ok = true;
                for item in arr.iter().take(32) {
                    if let Some(n) = finite_number(Some(item)) {
                        nums.push(n);
                    } else {
                        all_ok = false;
                        break;
                    }
                }
                if all_ok {
                    clean_sec.insert(key, JsonValue::Array(nums));
                }
            } else if let Some(num) = finite_number(val) {
                clean_sec.insert(key, num);
            }
        }
        out.insert(section, JsonValue::Object(clean_sec));
    }
    if let Some(JsonValue::Bool(b)) = processing.get("bypass") {
        out.insert("bypass", JsonValue::Bool(*b));
    }
    JsonValue::Object(out)
}

fn sanitized_runtime(
    values: &JsonObject,
    present: &BTreeSet<String>,
    valid: &BTreeSet<String>,
) -> JsonValue {
    let mut out = JsonObject::new();
    for &key in RUNTIME_NUMBERS {
        if RUNTIME_OPTIONAL_NUMBERS.contains(&key) {
            if valid.contains(key) {
                if let Some(val) = finite_number(values.get(key)) {
                    out.insert(key, val);
                }
            }
        } else if present.contains(key) {
            let val = if valid.contains(key) {
                finite_number(values.get(key)).unwrap_or(JsonValue::Null)
            } else {
                JsonValue::Null
            };
            out.insert(key, val);
        }
    }
    for &key in RUNTIME_BOOLS {
        if valid.contains(key) {
            if let Some(JsonValue::Bool(b)) = values.get(key) {
                out.insert(key, JsonValue::Bool(*b));
            }
        }
    }
    for &(key, allowed) in RUNTIME_ENUMS {
        if RUNTIME_OPTIONAL_ENUMS.contains(&key) {
            if valid.contains(key) {
                out.insert(key, JsonValue::String(safe_enum(values.get(key), allowed)));
            }
        } else if present.contains(key) {
            let reported = if valid.contains(key) {
                values.get(key)
            } else {
                None
            };
            out.insert(key, JsonValue::String(safe_enum(reported, allowed)));
        }
    }
    let has_text = |key: &str| {
        valid.contains(key)
            && values
                .get(key)
                .and_then(JsonValue::as_str)
                .is_some_and(|s| !s.is_empty())
    };
    out.insert(
        "backend_error_present",
        JsonValue::Bool(has_text("noise_backend_error")),
    );
    out.insert(
        "auto_makeup_error_present",
        JsonValue::Bool(has_text("auto_makeup_error")),
    );
    out.insert(
        "vad_worker_error_present",
        JsonValue::Bool(has_text("vad_worker_error")),
    );
    out.insert(
        "stream_error_present",
        JsonValue::Bool(has_text("last_stream_error")),
    );
    out.insert(
        "restart_reason_present",
        JsonValue::Bool(has_text("last_restart_reason")),
    );
    JsonValue::Object(out)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn build_diagnostics_snapshot(
    app_version: &str,
    runtime_values: &JsonObject,
    runtime_present: &BTreeSet<String>,
    runtime_valid: &BTreeSet<String>,
    config: &JsonObject,
    processing_settings: &JsonObject,
    input_device: Option<&JsonValue>,
    output_device: Option<&JsonValue>,
    processing_sample_rate_hz: JsonValue,
    output_sample_rate_hz: JsonValue,
    running: bool,
    setup_result: Option<&JsonValue>,
    interface: Option<&JsonObject>,
    generated_at_utc: &str,
    pseudonym_key: &[u8],
    system_info: &JsonObject,
) -> Result<JsonValue, String> {
    if pseudonym_key.len() < MIN_PSEUDONYM_KEY_BYTES {
        return Err("diagnostics pseudonym key is too short".to_string());
    }
    let proc_rate = finite_number(Some(&processing_sample_rate_hz))
        .ok_or_else(|| "diagnostics sample rates must be finite integers".to_string())?;
    let out_rate = finite_number(Some(&output_sample_rate_hz))
        .ok_or_else(|| "diagnostics sample rates must be finite integers".to_string())?;

    let mut safe_system = JsonObject::new();
    for (k, v) in system_info.iter() {
        if SYSTEM_FIELDS.contains(&k) {
            let text = match v {
                JsonValue::String(s) => s.clone(),
                JsonValue::Null => "None".to_string(),
                other => other.py_repr(),
            };
            safe_system.insert(k, JsonValue::String(safe_system_text(&text)));
        }
    }

    let mut schema = JsonObject::new();
    schema.insert("name", JsonValue::String(SCHEMA_NAME.to_string()));
    schema.insert("version", JsonValue::Int(SCHEMA_VERSION));

    let mut application = JsonObject::new();
    application.insert("name", JsonValue::String("AudioForge".to_string()));
    application.insert("version", JsonValue::String(app_version.to_string()));

    let mut audio_engine = JsonObject::new();
    audio_engine.insert("running", JsonValue::Bool(running));
    audio_engine.insert("processing_sample_rate_hz", proc_rate);
    audio_engine.insert("output_sample_rate_hz", out_rate);
    audio_engine.insert(
        "input_device",
        pseudonymized_device(input_device, pseudonym_key),
    );
    audio_engine.insert(
        "output_device",
        pseudonymized_device(output_device, pseudonym_key),
    );

    let mut iface = JsonObject::new();
    for &(key, allowed) in INTERFACE_ENUMS {
        let val = interface.and_then(|o| o.get(key));
        iface.insert(key, JsonValue::String(safe_enum(val, allowed)));
    }

    let mut privacy = JsonObject::new();
    privacy.insert("raw_audio_included", JsonValue::Bool(false));
    privacy.insert("environment_variables_included", JsonValue::Bool(false));
    privacy.insert("arbitrary_paths_included", JsonValue::Bool(false));
    privacy.insert("raw_device_names_included", JsonValue::Bool(false));
    privacy.insert("secrets_included", JsonValue::Bool(false));
    privacy.insert("pseudonyms_are_report_local", JsonValue::Bool(true));
    privacy.insert("setup_message_text_included", JsonValue::Bool(false));

    let mut root = JsonObject::new();
    root.insert("schema", JsonValue::Object(schema));
    root.insert(
        "generated_at_utc",
        JsonValue::String(generated_at_utc.to_string()),
    );
    root.insert("application", JsonValue::Object(application));
    root.insert("system", JsonValue::Object(safe_system));
    root.insert("audio_engine", JsonValue::Object(audio_engine));
    root.insert("configuration", sanitized_config(config));
    root.insert("processing", sanitized_processing(processing_settings));
    root.insert(
        "runtime",
        sanitized_runtime(runtime_values, runtime_present, runtime_valid),
    );
    root.insert("setup_result", exported_setup_result(setup_result));
    root.insert("interface", JsonValue::Object(iface));
    root.insert("privacy", JsonValue::Object(privacy));

    let snapshot = JsonValue::Object(root);
    let _ = serialize_diagnostics_snapshot(&snapshot)?;
    Ok(snapshot)
}

fn check_subset(obj: &JsonObject, allowed: &[&str], section: &str) -> Result<(), String> {
    if obj.keys().all(|k| allowed.contains(&k)) {
        Ok(())
    } else {
        Err(format!(
            "diagnostics snapshot contains unexpected {section} fields"
        ))
    }
}

/// Validate a diagnostics snapshot against every allowlist and serialize to UTF-8 JSON bytes.
pub(crate) fn serialize_diagnostics_snapshot(snapshot: &JsonValue) -> Result<Vec<u8>, String> {
    let root = snapshot
        .as_object()
        .ok_or_else(|| "diagnostics snapshot must be an object".to_string())?;
    if root.len() != ROOT_FIELDS.len() || !ROOT_FIELDS.iter().all(|k| root.contains_key(k)) {
        return Err("diagnostics snapshot contains unexpected root fields".to_string());
    }
    let schema = root
        .get("schema")
        .and_then(JsonValue::as_object)
        .ok_or_else(|| "diagnostics snapshot is missing its schema".to_string())?;
    if schema.get("name").and_then(JsonValue::as_str) != Some(SCHEMA_NAME)
        || schema.get("version").and_then(JsonValue::as_i64) != Some(SCHEMA_VERSION)
    {
        return Err("unsupported diagnostics snapshot schema".to_string());
    }

    let app = root
        .get("application")
        .and_then(JsonValue::as_object)
        .ok_or_else(|| "diagnostics snapshot contains unexpected application fields".to_string())?;
    check_subset(app, &["name", "version"], "application")?;

    let sys = root
        .get("system")
        .and_then(JsonValue::as_object)
        .ok_or_else(|| "diagnostics snapshot contains unexpected system fields".to_string())?;
    check_subset(sys, SYSTEM_FIELDS, "system")?;

    let engine = root
        .get("audio_engine")
        .and_then(JsonValue::as_object)
        .ok_or_else(|| {
            "diagnostics snapshot contains unexpected audio_engine fields".to_string()
        })?;
    check_subset(
        engine,
        &[
            "running",
            "processing_sample_rate_hz",
            "output_sample_rate_hz",
            "input_device",
            "output_device",
        ],
        "audio_engine",
    )?;

    let cfg = root
        .get("configuration")
        .and_then(JsonValue::as_object)
        .ok_or_else(|| {
            "diagnostics snapshot contains unexpected configuration fields".to_string()
        })?;
    let cfg_allowed = |k: &str| {
        CONFIG_ENUMS.iter().any(|(ek, _)| *ek == k)
            || CONFIG_NUMBERS.contains(&k)
            || CONFIG_BOOLS.contains(&k)
            || k == "saved_latency_profile_count"
            || k == "device_preset_binding_count"
    };
    if !cfg.keys().all(cfg_allowed) {
        return Err("diagnostics snapshot contains unexpected configuration fields".to_string());
    }

    let proc_obj = root
        .get("processing")
        .and_then(JsonValue::as_object)
        .ok_or_else(|| "diagnostics snapshot contains unexpected processing fields".to_string())?;
    if !proc_obj
        .keys()
        .all(|k| k == "bypass" || PROCESSING_SECTIONS.iter().any(|(sk, _)| *sk == k))
    {
        return Err("diagnostics snapshot contains unexpected processing fields".to_string());
    }
    for &(sec_name, allowed) in PROCESSING_SECTIONS {
        if let Some(sec_val) = proc_obj.get(sec_name) {
            if !sec_val.is_null() {
                let sec_obj = sec_val.as_object().ok_or_else(|| {
                    "diagnostics snapshot contains unexpected processing fields".to_string()
                })?;
                if !sec_obj.keys().all(|k| allowed.contains(&k)) {
                    return Err(
                        "diagnostics snapshot contains unexpected processing fields".to_string()
                    );
                }
            }
        }
    }
    if let Some(eq_obj) = proc_obj.get("eq").and_then(JsonValue::as_object) {
        let mut band_arrays: Vec<Option<&JsonValue>> = vec![eq_obj.get("bands")];
        if let Some(layers_val) = eq_obj.get("layers") {
            if !layers_val.is_null() {
                let layers_obj = layers_val.as_object().ok_or_else(|| {
                    "diagnostics snapshot contains unexpected EQ layers".to_string()
                })?;
                if !layers_obj.keys().all(|k| k == "correction" || k == "tone") {
                    return Err("diagnostics snapshot contains unexpected EQ layers".to_string());
                }
                for (_, v) in layers_obj.iter() {
                    band_arrays.push(Some(v));
                }
            }
        }
        for bands_val in band_arrays.into_iter().flatten() {
            if !bands_val.is_null() {
                let arr = bands_val.as_array().ok_or_else(|| {
                    "diagnostics snapshot contains unexpected EQ band fields".to_string()
                })?;
                if arr.len() > 32 {
                    return Err(
                        "diagnostics snapshot contains unexpected EQ band fields".to_string()
                    );
                }
                for band in arr {
                    let band_obj = band.as_object().ok_or_else(|| {
                        "diagnostics snapshot contains unexpected EQ band fields".to_string()
                    })?;
                    if !band_obj.keys().all(|k| {
                        EQ_BAND_FIELDS.contains(&k) || EQ_BAND_OPTIONAL_FIELDS.contains(&k)
                    }) {
                        return Err(
                            "diagnostics snapshot contains unexpected EQ band fields".to_string()
                        );
                    }
                }
            }
        }
    }

    let runtime = root
        .get("runtime")
        .and_then(JsonValue::as_object)
        .ok_or_else(|| "diagnostics snapshot contains unexpected runtime fields".to_string())?;
    let rt_allowed = |k: &str| {
        RUNTIME_NUMBERS.contains(&k)
            || RUNTIME_BOOLS.contains(&k)
            || RUNTIME_ENUMS.iter().any(|(ek, _)| *ek == k)
            || matches!(
                k,
                "backend_error_present"
                    | "auto_makeup_error_present"
                    | "vad_worker_error_present"
                    | "stream_error_present"
                    | "restart_reason_present"
            )
    };
    if !runtime.keys().all(rt_allowed) {
        return Err("diagnostics snapshot contains unexpected runtime fields".to_string());
    }

    if let Some(sr) = root.get("setup_result") {
        if !sr.is_null() {
            let sr_obj = sr.as_object().ok_or_else(|| {
                "diagnostics snapshot contains unexpected setup_result fields".to_string()
            })?;
            check_subset(sr_obj, SETUP_EXPORT_FIELDS, "setup_result")?;
        }
    }

    let iface = root
        .get("interface")
        .and_then(JsonValue::as_object)
        .ok_or_else(|| "diagnostics snapshot contains unexpected interface fields".to_string())?;
    if !iface
        .keys()
        .all(|k| INTERFACE_ENUMS.iter().any(|(ek, _)| *ek == k))
    {
        return Err("diagnostics snapshot contains unexpected interface fields".to_string());
    }

    let privacy = root
        .get("privacy")
        .and_then(JsonValue::as_object)
        .ok_or_else(|| "diagnostics snapshot contains unexpected privacy fields".to_string())?;
    check_subset(privacy, PRIVACY_FIELDS, "privacy")?;

    let mut encoded = serialize_json(snapshot, SerializeOptions::PRETTY_SORTED)
        .map_err(|e| format!("diagnostics snapshot is not finite JSON: {e}"))?;
    encoded.push('\n');
    let bytes = encoded.into_bytes();
    if bytes.len() > MAX_SERIALIZED_BYTES {
        return Err("diagnostics snapshot exceeds the size limit".to_string());
    }
    Ok(bytes)
}

pub(crate) fn format_diagnostics_filename(
    app_version: &str,
    stamp_yyyymmdd_hhmmss: &str,
) -> String {
    let safe_version: String = app_version
        .chars()
        .filter(|c| c.is_ascii() && (c.is_alphanumeric() || matches!(c, '.' | '-' | '_')))
        .collect();
    let version = if safe_version.is_empty() {
        "unknown"
    } else {
        safe_version.as_str()
    };
    format!("AudioForge-diagnostics-v{version}-{stamp_yyyymmdd_hhmmss}.json")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audio::rt::RtErrorCode;
    use crate::config::presets::PRESET_FORMAT_VERSION;
    use crate::config::settings::{
        CompressorSettings, DeEsserSettings, EQSettings, GateSettings, LimiterSettings,
        RNNoiseSettings, WarmthSettings,
    };

    #[test]
    fn rt_error_names_match_enum_variants() {
        for code in 0..=8_u32 {
            let name = RtErrorCode::from_u32(code).as_str();
            assert!(
                RT_ERROR_NAMES.contains(&name),
                "missing RtErrorCode name: {name}"
            );
        }
    }

    #[test]
    fn golden_fixture_matches_byte_for_byte() {
        let golden_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("python")
            .join("tests")
            .join("fixtures")
            .join("golden")
            .join("diagnostics_export.json");
        let expected = std::fs::read(&golden_path).expect("read golden fixture");

        let mut config = JsonObject::new();
        config.insert(
            "input_channel_mode",
            JsonValue::String("average".to_string()),
        );
        config.insert(
            "input_cleanup_mode",
            JsonValue::String("gentle".to_string()),
        );
        config.insert("use_measured_latency", JsonValue::Bool(true));
        config.insert(
            "voice_setup_dynamics_intensity",
            JsonValue::String("balanced".to_string()),
        );
        config.insert("voice_setup_custom_p95_db", JsonValue::Float(3.5));
        config.insert("voice_setup_custom_peak_cap_db", JsonValue::Float(8.0));
        let mut profiles = JsonObject::new();
        profiles.insert(
            "C:\\Users\\private\\device-route",
            JsonValue::Object(JsonObject::new()),
        );
        config.insert("latency_calibration_profiles", JsonValue::Object(profiles));

        let mut processing = JsonObject::new();
        processing.insert("name", JsonValue::String("Default".to_string()));
        processing.insert(
            "version",
            JsonValue::String(PRESET_FORMAT_VERSION.to_string()),
        );
        processing.insert("gate", GateSettings::default().to_json());
        processing.insert("eq", EQSettings::default().to_json());
        processing.insert("rnnoise", RNNoiseSettings::default().to_json());
        processing.insert("deesser", DeEsserSettings::default().to_json());
        processing.insert("compressor", CompressorSettings::default().to_json());
        processing.insert("warmth", WarmthSettings::default().to_json());
        processing.insert("limiter", LimiterSettings::default().to_json());
        processing.insert("bypass", JsonValue::Bool(false));

        let mut sys = JsonObject::new();
        sys.insert("operating_system", JsonValue::String("Windows".to_string()));
        sys.insert("os_release", JsonValue::String("11".to_string()));
        sys.insert("os_version", JsonValue::String("10.0.26100".to_string()));
        sys.insert("architecture", JsonValue::String("AMD64".to_string()));
        sys.insert("python_version", JsonValue::String("3.12.10".to_string()));
        sys.insert(
            "python_implementation",
            JsonValue::String("CPython".to_string()),
        );

        let mut inp = JsonObject::new();
        inp.insert(
            "name",
            JsonValue::String("Private USB Microphone".to_string()),
        );
        inp.insert("is_default", JsonValue::Bool(true));
        let mut out = JsonObject::new();
        out.insert(
            "name",
            JsonValue::String("Private Virtual Cable".to_string()),
        );
        out.insert("is_default", JsonValue::Bool(false));

        let parsed_golden =
            crate::config::json::parse_json(std::str::from_utf8(&expected).expect("utf-8 golden"))
                .unwrap();
        let rt_golden = parsed_golden
            .as_object()
            .unwrap()
            .get("runtime")
            .unwrap()
            .as_object()
            .unwrap();
        let mut rt_vals = JsonObject::new();
        let mut rt_present = BTreeSet::new();
        let mut rt_valid = BTreeSet::new();
        for (k, v) in rt_golden.iter() {
            if matches!(
                k,
                "backend_error_present"
                    | "auto_makeup_error_present"
                    | "vad_worker_error_present"
                    | "stream_error_present"
                    | "restart_reason_present"
            ) {
                continue;
            }
            rt_present.insert(k.to_string());
            if !v.is_null() {
                rt_vals.insert(k, v.clone());
                rt_valid.insert(k.to_string());
            }
        }
        rt_vals.insert("noise_backend_error", JsonValue::String("err".to_string()));
        rt_valid.insert("noise_backend_error".to_string());
        rt_vals.insert("vad_worker_error", JsonValue::String("err".to_string()));
        rt_valid.insert("vad_worker_error".to_string());
        rt_vals.insert("last_stream_error", JsonValue::String("err".to_string()));
        rt_valid.insert("last_stream_error".to_string());
        rt_vals.insert("last_restart_reason", JsonValue::String("err".to_string()));
        rt_valid.insert("last_restart_reason".to_string());

        let snapshot = build_diagnostics_snapshot(
            "1.22.0",
            &rt_vals,
            &rt_present,
            &rt_valid,
            &config,
            &processing,
            Some(&JsonValue::Object(inp)),
            Some(&JsonValue::Object(out)),
            JsonValue::Int(48_000),
            JsonValue::Int(48_000),
            true,
            None,
            None,
            "2026-07-31T12:34:56Z",
            &[b'K'; 32],
            &sys,
        )
        .expect("build snapshot");

        let actual = serialize_diagnostics_snapshot(&snapshot).expect("serialize snapshot");
        assert_eq!(actual, expected);
    }

    #[test]
    fn redacts_paths_and_short_keys() {
        assert_eq!(safe_system_text("C:\\Users\\alice\\foo"), "redacted");
        assert_eq!(safe_system_text("/home/alice/bar"), "redacted");
        assert_eq!(safe_system_text("Windows 11"), "Windows 11");
    }

    #[test]
    fn dynamic_eq_band_fields_serialize_in_diagnostics_snapshot() {
        let mut band = JsonObject::new();
        band.insert("frequency", JsonValue::Float(250.0));
        band.insert("gain_db", JsonValue::Float(-2.5));
        band.insert("q", JsonValue::Float(1.4));
        band.insert("filter_type", JsonValue::String("peaking".to_string()));
        band.insert("enabled", JsonValue::Bool(true));
        band.insert("dynamic_enabled", JsonValue::Bool(true));
        band.insert("dynamic_threshold_db", JsonValue::Float(-24.0));
        band.insert("dynamic_range_db", JsonValue::Float(-4.0));
        band.insert("dynamic_attack_ms", JsonValue::Float(10.0));
        band.insert("dynamic_release_ms", JsonValue::Float(120.0));

        let mut eq = JsonObject::new();
        eq.insert("enabled", JsonValue::Bool(true));
        eq.insert("bands", JsonValue::Array(vec![JsonValue::Object(band)]));

        let mut processing = JsonObject::new();
        processing.insert("eq", JsonValue::Object(eq));

        let config = JsonObject::new();
        let sys = JsonObject::new();
        let rt_vals = JsonObject::new();
        let rt_present = BTreeSet::new();
        let rt_valid = BTreeSet::new();

        let snapshot = build_diagnostics_snapshot(
            "1.27.0",
            &rt_vals,
            &rt_present,
            &rt_valid,
            &config,
            &processing,
            None,
            None,
            JsonValue::Int(48_000),
            JsonValue::Int(48_000),
            false,
            None,
            None,
            "2026-12-25T00:00:00Z",
            &[b'K'; 32],
            &sys,
        )
        .expect("build snapshot with dynamic EQ band");
        let serialized =
            serialize_diagnostics_snapshot(&snapshot).expect("serialize dynamic EQ band snapshot");
        let text = std::str::from_utf8(&serialized).expect("utf-8 json");
        assert!(text.contains("\"dynamic_enabled\": true"));
    }

    #[test]
    fn raw_mode_diagnostics_export_validates_sanitizes_and_omits_non_windows() {
        let config = JsonObject::new();
        let processing = JsonObject::new();
        let sys = JsonObject::new();

        // Active + rejected fallback with signed negative HRESULT + interface unavailable.
        let mut rt_vals = JsonObject::new();
        let mut rt_present = BTreeSet::new();
        let mut rt_valid = BTreeSet::new();
        for (k, v) in [
            (
                "input_raw_mode_status",
                JsonValue::String(RAW_MODE_REJECTED_FALLBACK.to_string()),
            ),
            ("input_raw_mode_hresult", JsonValue::Int(-2_004_287_474)),
            (
                "output_raw_mode_status",
                JsonValue::String(RAW_MODE_ACCEPTED.to_string()),
            ),
            ("output_raw_mode_hresult", JsonValue::Int(0)),
        ] {
            rt_present.insert(k.to_string());
            rt_valid.insert(k.to_string());
            rt_vals.insert(k, v);
        }
        let snapshot = build_diagnostics_snapshot(
            "1.27.0",
            &rt_vals,
            &rt_present,
            &rt_valid,
            &config,
            &processing,
            None,
            None,
            JsonValue::Int(48_000),
            JsonValue::Int(48_000),
            true,
            None,
            None,
            "2026-12-25T00:00:00Z",
            &[b'K'; 32],
            &sys,
        )
        .expect("build snapshot with raw mode fields");
        let rt = snapshot
            .as_object()
            .unwrap()
            .get("runtime")
            .unwrap()
            .as_object()
            .unwrap();
        assert_eq!(
            rt.get("input_raw_mode_status").and_then(JsonValue::as_str),
            Some(RAW_MODE_REJECTED_FALLBACK)
        );
        assert_eq!(
            rt.get("input_raw_mode_hresult").and_then(JsonValue::as_i64),
            Some(-2_004_287_474)
        );
        assert_eq!(
            rt.get("output_raw_mode_status").and_then(JsonValue::as_str),
            Some(RAW_MODE_ACCEPTED)
        );
        assert_eq!(
            rt.get("output_raw_mode_hresult")
                .and_then(JsonValue::as_i64),
            Some(0)
        );

        // Non-Windows (`present`, not `valid`) omits all four fields cleanly.
        let mut absent_present = BTreeSet::new();
        for k in [
            "input_raw_mode_status",
            "input_raw_mode_hresult",
            "output_raw_mode_status",
            "output_raw_mode_hresult",
        ] {
            absent_present.insert(k.to_string());
        }
        let omitted = build_diagnostics_snapshot(
            "1.27.0",
            &JsonObject::new(),
            &absent_present,
            &BTreeSet::new(),
            &config,
            &processing,
            None,
            None,
            JsonValue::Int(48_000),
            JsonValue::Int(48_000),
            true,
            None,
            None,
            "2026-12-25T00:00:00Z",
            &[b'K'; 32],
            &sys,
        )
        .expect("build snapshot omitting non-Windows raw mode fields");
        let omitted_rt = omitted
            .as_object()
            .unwrap()
            .get("runtime")
            .unwrap()
            .as_object()
            .unwrap();
        for k in [
            "input_raw_mode_status",
            "input_raw_mode_hresult",
            "output_raw_mode_status",
            "output_raw_mode_hresult",
        ] {
            assert!(!omitted_rt.contains_key(k), "expected {k} to be omitted");
        }

        // Unknown status string is sanitized to "other".
        let mut bad_vals = JsonObject::new();
        let mut bad_present = BTreeSet::new();
        let mut bad_valid = BTreeSet::new();
        bad_vals.insert(
            "output_raw_mode_status",
            JsonValue::String("C:\\Users\\secret".to_string()),
        );
        bad_present.insert("output_raw_mode_status".to_string());
        bad_valid.insert("output_raw_mode_status".to_string());
        let bad_snap = build_diagnostics_snapshot(
            "1.27.0",
            &bad_vals,
            &bad_present,
            &bad_valid,
            &config,
            &processing,
            None,
            None,
            JsonValue::Int(48_000),
            JsonValue::Int(48_000),
            true,
            None,
            None,
            "2026-12-25T00:00:00Z",
            &[b'K'; 32],
            &sys,
        )
        .expect("build snapshot sanitizing bad raw mode status");
        assert_eq!(
            bad_snap
                .as_object()
                .unwrap()
                .get("runtime")
                .unwrap()
                .as_object()
                .unwrap()
                .get("output_raw_mode_status")
                .and_then(JsonValue::as_str),
            Some("other")
        );
    }
}
