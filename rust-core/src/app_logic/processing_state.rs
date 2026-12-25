//! Input preferences, processing mode transitions, and pure processing-configuration helpers.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyModule;

use crate::catch_panic;

pub const VALID_INPUT_CHANNEL_MODES: [&str; 5] =
    ["average", "left", "right", "max_rms", "phase_safe_mono"];
pub const VALID_INPUT_CLEANUP_MODES: [&str; 3] = ["off", "gentle", "strong"];
pub const VALID_PROCESSING_MODES: [&str; 3] = ["normal", "bypass", "raw"];
pub const COMPRESSOR_METADATA_KEYS: [&str; 3] = [
    "dynamics_intensity",
    "dynamics_profile",
    "dynamics_customized",
];
pub const LAST_USED_BUILTIN_PREFIX: &str = "builtin:";

// Input preferences

pub fn is_valid_channel_mode_core(mode: &str) -> bool {
    VALID_INPUT_CHANNEL_MODES.contains(&mode)
}

pub fn is_valid_cleanup_mode_core(mode: &str) -> bool {
    VALID_INPUT_CLEANUP_MODES.contains(&mode)
}

#[pyfunction]
pub fn is_valid_input_channel_mode(mode: &Bound<'_, PyAny>) -> PyResult<bool> {
    catch_panic(|| {
        Ok(mode
            .extract::<String>()
            .is_ok_and(|s| is_valid_channel_mode_core(&s)))
    })
}

#[pyfunction]
pub fn is_valid_input_cleanup_mode(mode: &Bound<'_, PyAny>) -> PyResult<bool> {
    catch_panic(|| {
        Ok(mode
            .extract::<String>()
            .is_ok_and(|s| is_valid_cleanup_mode_core(&s)))
    })
}

/// Decide where `InputPreferences.lookup` reads from: `("route", key)`, `("device", key)`, or `None`.
#[pyfunction]
#[pyo3(signature = (route_key, device_key, route_keys, device_keys))]
pub fn resolve_input_preference_source(
    route_key: Option<&str>,
    device_key: Option<&str>,
    route_keys: Vec<String>,
    device_keys: Vec<String>,
) -> PyResult<Option<(String, String)>> {
    catch_panic(|| {
        if let Some(rk) = route_key {
            if route_keys.iter().any(|k| k == rk) {
                return Ok(Some(("route".to_string(), rk.to_string())));
            }
        }
        if let Some(dk) = device_key {
            if device_keys.iter().any(|k| k == dk) {
                return Ok(Some(("device".to_string(), dk.to_string())));
            }
        }
        Ok(None)
    })
}

/// Decide where `InputPreferences.store` writes: `("route", key)`, `("device", key)`, or `None`.
#[pyfunction]
#[pyo3(signature = (route_key, device_key, route_keys))]
pub fn store_input_preference_target(
    route_key: Option<&str>,
    device_key: Option<&str>,
    route_keys: Vec<String>,
) -> PyResult<Option<(String, String)>> {
    catch_panic(|| {
        if let Some(rk) = route_key {
            if route_keys.iter().any(|k| k == rk) {
                return Ok(Some(("route".to_string(), rk.to_string())));
            }
        }
        if let Some(dk) = device_key {
            return Ok(Some(("device".to_string(), dk.to_string())));
        }
        Ok(None)
    })
}

#[pyfunction]
#[pyo3(signature = (route_key, channel_mode, cleanup_mode))]
pub fn can_set_route_input_preference(
    route_key: Option<&str>,
    channel_mode: &Bound<'_, PyAny>,
    cleanup_mode: &Bound<'_, PyAny>,
) -> PyResult<bool> {
    catch_panic(|| {
        if route_key.is_none() {
            return Ok(false);
        }
        let ch_ok = channel_mode
            .extract::<String>()
            .is_ok_and(|s| is_valid_channel_mode_core(&s));
        let cl_ok = cleanup_mode
            .extract::<String>()
            .is_ok_and(|s| is_valid_cleanup_mode_core(&s));
        Ok(ch_ok && cl_ok)
    })
}

// Processing mode state

fn mode_status_text(mode: &str) -> &'static str {
    match mode {
        "bypass" => {
            "Voice effects bypassed; input conditioning and configured output protection remain"
        }
        "raw" => "Raw monitor enabled for this session; it is not stored in presets",
        _ => "Processing active",
    }
}

#[pyfunction]
pub fn processing_mode_status_text(mode: &str) -> PyResult<String> {
    catch_panic(|| Ok(mode_status_text(mode).to_string()))
}

#[pyfunction]
pub fn normalize_processing_mode(mode: &Bound<'_, PyAny>, fallback: &str) -> PyResult<String> {
    catch_panic(|| {
        if let Ok(s) = mode.extract::<String>() {
            if VALID_PROCESSING_MODES.contains(&s.as_str()) {
                return Ok(s);
            }
        }
        Ok(fallback.to_string())
    })
}

/// Return `(target_mode, raw_monitor_enabled, bypass_enabled, status_text)`.
#[pyfunction]
pub fn processing_mode_transition(mode: &str) -> PyResult<(String, bool, bool, String)> {
    catch_panic(|| {
        let target = if VALID_PROCESSING_MODES.contains(&mode) {
            mode
        } else {
            "normal"
        };
        Ok((
            target.to_string(),
            target == "raw",
            target == "bypass",
            mode_status_text(target).to_string(),
        ))
    })
}

#[pyfunction]
pub fn processing_mode_error_message(error: &str, outcome: &str) -> PyResult<(String, i64)> {
    catch_panic(|| {
        Ok(match outcome {
            "restored" => (format!("{error}; previous mode restored"), 6000),
            "mute_failed" => (
                format!("{error}; output muted because restoration failed"),
                0,
            ),
            _ => (format!("Processing mode could not be applied: {error}"), 0),
        })
    })
}

// Processing configuration pure helpers

#[pyfunction]
#[pyo3(signature = (processing_mode=None, metadata_keys=None))]
pub fn validate_processing_apply_args(
    processing_mode: Option<&str>,
    metadata_keys: Option<Vec<String>>,
) -> PyResult<()> {
    catch_panic(|| {
        if let Some(mode) = processing_mode {
            if !VALID_PROCESSING_MODES.contains(&mode) {
                return Err(PyValueError::new_err(format!(
                    "Unknown processing mode: {mode:?}"
                )));
            }
        }
        if let Some(keys) = metadata_keys {
            if keys
                .iter()
                .any(|k| !COMPRESSOR_METADATA_KEYS.contains(&k.as_str()))
            {
                return Err(PyValueError::new_err(
                    "Unknown compressor calibration metadata",
                ));
            }
        }
        Ok(())
    })
}

#[pyfunction]
#[pyo3(signature = (key=None))]
pub fn preset_origin_builtin_id(key: Option<&str>) -> PyResult<Option<String>> {
    catch_panic(|| {
        Ok(key
            .filter(|k| !k.is_empty())
            .map(|k| format!("{LAST_USED_BUILTIN_PREFIX}{k}")))
    })
}

#[pyfunction]
pub fn classify_preset_load_error(
    is_os_error: bool,
    is_too_old: bool,
    has_os_cause: bool,
    is_malformed: bool,
) -> PyResult<String> {
    catch_panic(|| {
        let unreadable = is_os_error || is_too_old || has_os_cause;
        let status = if is_malformed && !unreadable {
            "invalid"
        } else {
            "not_applied"
        };
        Ok(status.to_string())
    })
}

#[pyfunction]
pub fn changes_since_saved_count(steps: Option<usize>, cursor: isize) -> PyResult<usize> {
    catch_panic(|| {
        Ok(match steps {
            Some(s) => s,
            None => cursor.max(1) as usize,
        })
    })
}

#[pyfunction]
#[pyo3(signature = (current_payload, saved_payload, current_mode, saved_mode))]
pub fn is_configuration_modified(
    current_payload: &str,
    saved_payload: Option<&str>,
    current_mode: &str,
    saved_mode: &str,
) -> PyResult<bool> {
    catch_panic(|| {
        let Some(saved) = saved_payload else {
            return Ok(false);
        };
        Ok(current_payload != saved || current_mode != saved_mode)
    })
}

/// Return `(clear_last_preset, mark_config_changed)` for a `restore_saved_preset` last-used outcome.
#[pyfunction]
pub fn restore_last_preset_action(status: &str) -> PyResult<(bool, bool)> {
    catch_panic(|| {
        let clear = status == "missing" || status == "invalid";
        let changed = status == "missing";
        Ok((clear, changed))
    })
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(is_valid_input_channel_mode, m)?)?;
    m.add_function(wrap_pyfunction!(is_valid_input_cleanup_mode, m)?)?;
    m.add_function(wrap_pyfunction!(resolve_input_preference_source, m)?)?;
    m.add_function(wrap_pyfunction!(store_input_preference_target, m)?)?;
    m.add_function(wrap_pyfunction!(can_set_route_input_preference, m)?)?;
    m.add_function(wrap_pyfunction!(processing_mode_status_text, m)?)?;
    m.add_function(wrap_pyfunction!(normalize_processing_mode, m)?)?;
    m.add_function(wrap_pyfunction!(processing_mode_transition, m)?)?;
    m.add_function(wrap_pyfunction!(processing_mode_error_message, m)?)?;
    m.add_function(wrap_pyfunction!(validate_processing_apply_args, m)?)?;
    m.add_function(wrap_pyfunction!(preset_origin_builtin_id, m)?)?;
    m.add_function(wrap_pyfunction!(classify_preset_load_error, m)?)?;
    m.add_function(wrap_pyfunction!(changes_since_saved_count, m)?)?;
    m.add_function(wrap_pyfunction!(is_configuration_modified, m)?)?;
    m.add_function(wrap_pyfunction!(restore_last_preset_action, m)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mode_and_preference_rules_work() {
        assert!(is_valid_channel_mode_core("phase_safe_mono"));
        assert!(!is_valid_channel_mode_core("sideways"));
        assert!(is_valid_cleanup_mode_core("gentle"));
        assert!(!is_valid_cleanup_mode_core("loud"));
        assert_eq!(
            mode_status_text("raw"),
            "Raw monitor enabled for this session; it is not stored in presets"
        );
    }
}
