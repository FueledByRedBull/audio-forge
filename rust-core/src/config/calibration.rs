//! Bounded, audio-free calibration evidence validation and SHA-256 fingerprinting.

use crate::config::json::{serialize_json, JsonObject, JsonValue, SerializeOptions};
use crate::dsp::sha256::sha256_hex;

pub(crate) const CALIBRATION_SCHEMA_VERSION: i64 = 2;
pub(crate) const CALIBRATION_COMPATIBILITY: &str = "capture-eq-v1";
pub(crate) const MAX_CALIBRATION_RESULTS: usize = 16;

const VALID_SCOPES: [&str; 2] = ["eq_only", "full_voice_setup"];
const VALID_STAGES: [&str; 7] = [
    "input_cleanup",
    "eq",
    "gate",
    "suppression",
    "deesser",
    "compressor",
    "limiter",
];

pub(crate) fn calibration_fingerprint(value: &JsonValue) -> Result<String, String> {
    let encoded = serialize_json(value, SerializeOptions::COMPACT_SORTED)
        .map_err(|e| format!("calibration value is not valid finite JSON: {e}"))?;
    Ok(sha256_hex(encoded.as_bytes()))
}

pub(crate) fn is_sha256_digest(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

/// Minimal RFC 3339 / ISO 8601 timestamp check requiring an explicit timezone offset.
pub(crate) fn is_tz_aware_iso_timestamp(s: &str) -> bool {
    let bytes = s.as_bytes();
    if bytes.len() < 20 {
        return false;
    }
    let digits = |start: usize, end: usize| {
        bytes
            .get(start..end)
            .is_some_and(|slice| slice.iter().all(u8::is_ascii_digit))
    };
    let parse_u32 = |start: usize, end: usize| s[start..end].parse::<u32>().ok();
    if !digits(0, 4) || bytes[4] != b'-' || !digits(5, 7) || bytes[7] != b'-' || !digits(8, 10) {
        return false;
    }
    if !matches!(bytes[10], b'T' | b't' | b' ') {
        return false;
    }
    if !digits(11, 13)
        || bytes[13] != b':'
        || !digits(14, 16)
        || bytes[16] != b':'
        || !digits(17, 19)
    {
        return false;
    }
    let (Some(year), Some(month), Some(day), Some(hour), Some(minute), Some(second)) = (
        parse_u32(0, 4),
        parse_u32(5, 7),
        parse_u32(8, 10),
        parse_u32(11, 13),
        parse_u32(14, 16),
        parse_u32(17, 19),
    ) else {
        return false;
    };
    if year == 0 || !(1..=12).contains(&month) || !(1..=31).contains(&day) {
        return false;
    }
    if hour > 23 || minute > 59 || second > 59 {
        return false;
    }
    let mut pos = 19;
    if bytes.get(pos) == Some(&b'.') {
        pos += 1;
        let frac_start = pos;
        while bytes.get(pos).is_some_and(u8::is_ascii_digit) {
            pos += 1;
        }
        if pos == frac_start {
            return false;
        }
    }
    match bytes.get(pos) {
        Some(b'Z' | b'z') => pos + 1 == bytes.len(),
        Some(b'+' | b'-') => {
            let rem = &bytes[pos + 1..];
            if rem.len() == 5
                && rem[0].is_ascii_digit()
                && rem[1].is_ascii_digit()
                && rem[2] == b':'
                && rem[3].is_ascii_digit()
                && rem[4].is_ascii_digit()
            {
                let off_h = s[pos + 1..pos + 3].parse::<u32>().unwrap_or(99);
                let off_m = s[pos + 4..pos + 6].parse::<u32>().unwrap_or(99);
                off_h <= 23 && off_m <= 59
            } else {
                false
            }
        }
        _ => false,
    }
}

/// Parse a timezone-aware ISO 8601 / RFC 3339 timestamp and normalize it to UTC `...Z`.
pub(crate) fn parse_iso_timestamp_to_utc_z(s: &str) -> Option<String> {
    if !is_tz_aware_iso_timestamp(s) {
        return None;
    }
    let bytes = s.as_bytes();
    let year = s[0..4].parse::<i64>().ok()?;
    let month = s[5..7].parse::<u32>().ok()?;
    let day = s[8..10].parse::<u32>().ok()?;
    let hour = s[11..13].parse::<i64>().ok()?;
    let minute = s[14..16].parse::<i64>().ok()?;
    let second = s[17..19].parse::<i64>().ok()?;

    let mut pos = 19;
    let mut micros: u32 = 0;
    if bytes.get(pos) == Some(&b'.') {
        pos += 1;
        let frac_start = pos;
        while bytes.get(pos).is_some_and(u8::is_ascii_digit) {
            pos += 1;
        }
        let frac_str = &s[frac_start..pos];
        let mut padded = String::with_capacity(6);
        for ch in frac_str.chars().take(6) {
            padded.push(ch);
        }
        while padded.len() < 6 {
            padded.push('0');
        }
        micros = padded.parse::<u32>().ok()?;
    }

    let offset_secs: i64 = match bytes.get(pos) {
        Some(b'Z' | b'z') => 0,
        Some(b'+') => {
            let oh = s[pos + 1..pos + 3].parse::<i64>().ok()?;
            let om = s[pos + 4..pos + 6].parse::<i64>().ok()?;
            oh * 3600 + om * 60
        }
        Some(b'-') => {
            let oh = s[pos + 1..pos + 3].parse::<i64>().ok()?;
            let om = s[pos + 4..pos + 6].parse::<i64>().ok()?;
            -(oh * 3600 + om * 60)
        }
        _ => return None,
    };

    // Howard Hinnant's days_from_civil algorithm.
    let y = year - i64::from(month <= 2);
    let era = y.div_euclid(400);
    let yoe = y.rem_euclid(400);
    let m = i64::from(month);
    let mp = if m > 2 { m - 3 } else { m + 9 };
    let doy = (153 * mp + 2) / 5 + i64::from(day) - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    let days = era * 146_097 + doe - 719_468;

    let utc_secs = days * 86_400 + hour * 3_600 + minute * 60 + second - offset_secs;
    if utc_secs < 0 {
        return None;
    }
    Some(format_utc_rfc3339(utc_secs as u64, micros, true))
}

/// Format a UNIX epoch timestamp (seconds, microseconds) as UTC ISO-8601.
pub(crate) fn format_utc_rfc3339(secs: u64, micros: u32, use_z: bool) -> String {
    let days = (secs / 86_400) as i64;
    let rem = secs % 86_400;
    let hour = rem / 3_600;
    let minute = (rem % 3_600) / 60;
    let second = rem % 60;

    // Howard Hinnant's civil_from_days algorithm.
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = if month <= 2 { y + 1 } else { y };

    let suffix = if use_z { "Z" } else { "+00:00" };
    if micros > 0 {
        format!(
            "{year:04}-{month:02}-{day:02}T{hour:02}:{minute:02}:{second:02}.{micros:06}{suffix}"
        )
    } else {
        format!("{year:04}-{month:02}-{day:02}T{hour:02}:{minute:02}:{second:02}{suffix}")
    }
}

pub(crate) fn now_utc_iso(use_z: bool) -> String {
    let dur = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default();
    format_utc_rfc3339(dur.as_secs(), dur.subsec_micros(), use_z)
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct CalibrationResult {
    pub(crate) scope: String,
    pub(crate) context_hash: String,
    pub(crate) settings_hash: String,
    pub(crate) created_at: String,
    pub(crate) target_curve: String,
    pub(crate) verified_stages: Vec<String>,
    pub(crate) noise_reference_reliability: f64,
    pub(crate) version: i64,
    pub(crate) app_version: String,
    pub(crate) correction_hash: String,
    pub(crate) verification_hash: String,
    pub(crate) compatibility: String,
}

impl CalibrationResult {
    pub(crate) fn to_json(&self) -> JsonValue {
        let mut obj = JsonObject::new();
        obj.insert("scope", JsonValue::String(self.scope.clone()));
        obj.insert("context_hash", JsonValue::String(self.context_hash.clone()));
        obj.insert(
            "settings_hash",
            JsonValue::String(self.settings_hash.clone()),
        );
        obj.insert("created_at", JsonValue::String(self.created_at.clone()));
        obj.insert("target_curve", JsonValue::String(self.target_curve.clone()));
        obj.insert(
            "verified_stages",
            JsonValue::Array(
                self.verified_stages
                    .iter()
                    .map(|s| JsonValue::String(s.clone()))
                    .collect(),
            ),
        );
        obj.insert(
            "noise_reference_reliability",
            JsonValue::Float(self.noise_reference_reliability),
        );
        obj.insert("version", JsonValue::Int(self.version));
        obj.insert("app_version", JsonValue::String(self.app_version.clone()));
        obj.insert(
            "correction_hash",
            JsonValue::String(self.correction_hash.clone()),
        );
        obj.insert(
            "verification_hash",
            JsonValue::String(self.verification_hash.clone()),
        );
        obj.insert(
            "compatibility",
            JsonValue::String(self.compatibility.clone()),
        );
        JsonValue::Object(obj)
    }

    pub(crate) fn from_json(value: &JsonValue) -> Option<Self> {
        let obj = value.as_object()?;
        if obj.get("version").and_then(JsonValue::as_i64) != Some(CALIBRATION_SCHEMA_VERSION) {
            return None;
        }
        let scope = obj.get("scope").and_then(JsonValue::as_str)?;
        if !VALID_SCOPES.contains(&scope) {
            return None;
        }
        let context_hash = obj.get("context_hash").and_then(JsonValue::as_str)?;
        let settings_hash = obj.get("settings_hash").and_then(JsonValue::as_str)?;
        let correction_hash = obj.get("correction_hash").and_then(JsonValue::as_str)?;
        let verification_hash = obj.get("verification_hash").and_then(JsonValue::as_str)?;
        if !is_sha256_digest(context_hash)
            || !is_sha256_digest(settings_hash)
            || !is_sha256_digest(correction_hash)
            || !is_sha256_digest(verification_hash)
        {
            return None;
        }
        let compatibility = obj.get("compatibility").and_then(JsonValue::as_str)?;
        if compatibility.is_empty() || compatibility.len() > 80 {
            return None;
        }
        let stages_arr = obj.get("verified_stages").and_then(JsonValue::as_array)?;
        if stages_arr.len() > 7 || (stages_arr.is_empty() && scope != "full_voice_setup") {
            return None;
        }
        let mut verified_stages = Vec::with_capacity(stages_arr.len());
        for item in stages_arr {
            let stage = item.as_str()?;
            if !VALID_STAGES.contains(&stage) {
                return None;
            }
            verified_stages.push(stage.to_string());
        }
        let target_curve = obj.get("target_curve").and_then(JsonValue::as_str)?;
        if target_curve.is_empty() || target_curve.len() > 80 {
            return None;
        }
        let app_version = obj.get("app_version").and_then(JsonValue::as_str)?;
        if app_version.is_empty() || app_version.len() > 40 {
            return None;
        }
        let created_at = obj.get("created_at").and_then(JsonValue::as_str)?;
        if created_at.len() > 40 || !is_tz_aware_iso_timestamp(created_at) {
            return None;
        }
        let reliability = match obj.get("noise_reference_reliability") {
            None => 0.0,
            Some(v) => v.as_f64()?,
        };
        if !reliability.is_finite() || !(0.0..=1.0).contains(&reliability) {
            return None;
        }
        Some(Self {
            scope: scope.to_string(),
            context_hash: context_hash.to_string(),
            settings_hash: settings_hash.to_string(),
            created_at: created_at.to_string(),
            target_curve: target_curve.to_string(),
            verified_stages,
            noise_reference_reliability: reliability,
            version: CALIBRATION_SCHEMA_VERSION,
            app_version: app_version.to_string(),
            correction_hash: correction_hash.to_string(),
            verification_hash: verification_hash.to_string(),
            compatibility: compatibility.to_string(),
        })
    }
}

pub(crate) fn parse_calibration_results(value: &JsonValue) -> Vec<CalibrationResult> {
    let Some(arr) = value.as_array() else {
        return Vec::new();
    };
    let start = arr.len().saturating_sub(MAX_CALIBRATION_RESULTS);
    arr[start..]
        .iter()
        .filter_map(CalibrationResult::from_json)
        .collect()
}

pub(crate) fn calibration_settings_parts(
    settings: &JsonValue,
) -> Result<(JsonValue, JsonValue), String> {
    let obj = settings
        .as_object()
        .ok_or_else(|| "calibration settings must be an object".to_string())?;
    let eq = obj
        .get("eq")
        .and_then(JsonValue::as_object)
        .ok_or_else(|| "calibration settings must contain an EQ object".to_string())?;
    if let Some(layers) = eq.get("layers").and_then(JsonValue::as_object) {
        if layers.len() == 2 && layers.contains_key("correction") && layers.contains_key("tone") {
            let mut correction_eq = JsonObject::new();
            correction_eq.insert(
                "schema_version",
                eq.get("schema_version").cloned().unwrap_or(JsonValue::Null),
            );
            correction_eq.insert(
                "enabled",
                eq.get("enabled").cloned().unwrap_or(JsonValue::Null),
            );
            correction_eq.insert("bands", layers.get("correction").unwrap().clone());

            let mut downstream_eq = JsonObject::new();
            downstream_eq.insert(
                "schema_version",
                eq.get("schema_version").cloned().unwrap_or(JsonValue::Null),
            );
            downstream_eq.insert(
                "enabled",
                eq.get("enabled").cloned().unwrap_or(JsonValue::Null),
            );
            downstream_eq.insert("bands", layers.get("tone").unwrap().clone());

            let mut correction = JsonObject::new();
            correction.insert("eq", JsonValue::Object(correction_eq));

            let mut verification = obj.clone();
            verification.insert("eq", JsonValue::Object(downstream_eq));
            return Ok((
                JsonValue::Object(correction),
                JsonValue::Object(verification),
            ));
        }
    }
    let mut correction = JsonObject::new();
    correction.insert("eq", JsonValue::Object(eq.clone()));
    Ok((
        JsonValue::Object(correction),
        JsonValue::Object(obj.clone()),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fingerprint_is_canonical_sha256() {
        let a = crate::config::json::parse_json(r#"{"b":1,"a":2}"#).unwrap();
        let b = crate::config::json::parse_json(r#"{"a":2,"b":1}"#).unwrap();
        assert_eq!(
            calibration_fingerprint(&a).unwrap(),
            calibration_fingerprint(&b).unwrap()
        );
        assert!(is_sha256_digest(&calibration_fingerprint(&a).unwrap()));
    }

    #[test]
    fn timestamp_check_requires_timezone() {
        assert!(is_tz_aware_iso_timestamp("2026-07-31T12:34:56Z"));
        assert!(is_tz_aware_iso_timestamp("2026-10-14T09:30:00+02:00"));
        assert!(is_tz_aware_iso_timestamp(
            "2026-10-14T09:30:00.123456+00:00"
        ));
        assert!(!is_tz_aware_iso_timestamp("2026-09-12"));
        assert!(!is_tz_aware_iso_timestamp("2026-09-12T12:34:56"));
    }

    #[test]
    fn utc_formatting_known_epoch() {
        assert_eq!(format_utc_rfc3339(0, 0, true), "1970-01-01T00:00:00Z");
        assert_eq!(
            format_utc_rfc3339(1_785_501_296, 0, true),
            "2026-07-31T12:34:56Z"
        );
    }
}
