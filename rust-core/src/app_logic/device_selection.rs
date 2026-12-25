//! Pure device-selection policy, own-microphone loop guard, and startup preset ID helpers.

use std::sync::atomic::{AtomicU64, Ordering};

use pyo3::prelude::*;
use pyo3::types::{PyModule, PyTuple};

use crate::catch_panic;

pub const VIRTUAL_OUTPUT_MARKERS: [&str; 3] = ["cable", "vb-audio", "virtual"];
pub const AUDIOFORGE_MIC_ENDPOINT: &str = "pipewire:audioforge_mic_input";
pub const FOLLOW_DEFAULT_INPUT_ENDPOINT: &str = "pipewire:input_default";
pub const OWN_MICROPHONE_MESSAGE: &str =
    "No microphone is available: the system's default input is AudioForge Mic, which carries \
AudioForge's own output, so recording from it would feed AudioForge back into itself. \
Connect a microphone or choose one in the Input list, then press Start.";

pub const STARTUP_BUILTIN_PREFIX: &str = "builtin:";
pub const STARTUP_CUSTOM_PREFIX: &str = "custom:";
pub const STARTUP_CUSTOM_FILE_PREFIX: &str = "custom-file:";

static OWN_MIC_REFUSALS: AtomicU64 = AtomicU64::new(0);

#[derive(Debug, Clone)]
pub struct IdentityRecord {
    pub name: String,
    pub endpoint_id: Option<String>,
    pub direction: Option<String>,
    pub is_default: bool,
    pub name_ordinal: Option<i64>,
}

fn normalize_name(name: &str) -> String {
    name.chars()
        .flat_map(char::to_lowercase)
        .collect::<String>()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

fn extract_identity_tuple(item: &Bound<'_, PyAny>) -> PyResult<Option<IdentityRecord>> {
    if item.is_none() {
        return Ok(None);
    }
    let name: String = item.getattr("name")?.extract()?;
    let endpoint_id: Option<String> = {
        let v = item.getattr("endpoint_id")?;
        if v.is_none() {
            None
        } else {
            let s: String = v.extract()?;
            if s.is_empty() {
                None
            } else {
                Some(s)
            }
        }
    };
    let direction: Option<String> = {
        let v = item.getattr("direction")?;
        if v.is_none() {
            None
        } else {
            let s: String = v.extract()?;
            if s.is_empty() {
                None
            } else {
                Some(s)
            }
        }
    };
    let is_default: bool = item.getattr("is_default")?.is_truthy()?;
    let name_ordinal: Option<i64> = {
        let v = item.getattr("name_ordinal")?;
        if v.is_none() {
            None
        } else {
            v.extract().ok()
        }
    };
    Ok(Some(IdentityRecord {
        name,
        endpoint_id,
        direction,
        is_default,
        name_ordinal,
    }))
}

pub fn find_identity_index_core(
    identities: &[Option<IdentityRecord>],
    identity: Option<&IdentityRecord>,
    allow_name_fallback: bool,
) -> isize {
    let Some(target) = identity else {
        return -1;
    };
    if let Some(ref target_ep) = target.endpoint_id {
        let matches: Vec<usize> = identities
            .iter()
            .enumerate()
            .filter_map(|(i, item)| {
                let rec = item.as_ref()?;
                if rec.endpoint_id.as_deref() != Some(target_ep.as_str()) {
                    return None;
                }
                let dir_ok = match (target.direction.as_deref(), rec.direction.as_deref()) {
                    (Some(td), Some(rd)) => td == rd,
                    _ => true,
                };
                dir_ok.then_some(i)
            })
            .collect();
        if matches.len() == 1 {
            return matches[0] as isize;
        }
        if !allow_name_fallback || target.name.trim().is_empty() {
            return -1;
        }
    }

    let norm = normalize_name(&target.name);
    let name_matches: Vec<usize> = identities
        .iter()
        .enumerate()
        .filter_map(|(i, item)| {
            let rec = item.as_ref()?;
            (normalize_name(&rec.name) == norm).then_some(i)
        })
        .collect();
    if name_matches.len() == 1 {
        name_matches[0] as isize
    } else {
        -1
    }
}

pub fn identity_is_persistable_core(
    identities: &[Option<IdentityRecord>],
    identity: Option<&IdentityRecord>,
) -> bool {
    let Some(target) = identity else {
        return false;
    };
    if let Some(ref ep) = target.endpoint_id {
        return identities
            .iter()
            .filter(|item| {
                item.as_ref().and_then(|r| r.endpoint_id.as_deref()) == Some(ep.as_str())
            })
            .count()
            == 1;
    }
    let norm = normalize_name(&target.name);
    identities
        .iter()
        .filter(|item| {
            item.as_ref()
                .is_some_and(|r| normalize_name(&r.name) == norm)
        })
        .count()
        == 1
}

pub fn default_device_index_core(identities: &[Option<IdentityRecord>]) -> isize {
    for (i, item) in identities.iter().enumerate() {
        if item.as_ref().is_some_and(|r| r.is_default) {
            return i as isize;
        }
    }
    if identities.is_empty() {
        -1
    } else {
        0
    }
}

pub fn is_virtual_cable_name_core(name: &str) -> bool {
    let lower = name.to_lowercase();
    VIRTUAL_OUTPUT_MARKERS.iter().any(|m| lower.contains(m))
}

pub fn preferred_output_index_core(identities: &[Option<IdentityRecord>]) -> isize {
    for (i, item) in identities.iter().enumerate() {
        if item.as_ref().and_then(|r| r.endpoint_id.as_deref()) == Some(AUDIOFORGE_MIC_ENDPOINT) {
            return i as isize;
        }
    }
    for (i, item) in identities.iter().enumerate() {
        if item
            .as_ref()
            .is_some_and(|r| is_virtual_cable_name_core(&r.name))
        {
            return i as isize;
        }
    }
    default_device_index_core(identities)
}

#[pyfunction]
#[pyo3(signature = (identities, identity, allow_name_fallback=false))]
pub fn find_identity_index(
    identities: Vec<Bound<'_, PyAny>>,
    identity: &Bound<'_, PyAny>,
    allow_name_fallback: bool,
) -> PyResult<isize> {
    catch_panic(|| {
        let list: Vec<Option<IdentityRecord>> = identities
            .iter()
            .map(extract_identity_tuple)
            .collect::<PyResult<_>>()?;
        let target = extract_identity_tuple(identity)?;
        Ok(find_identity_index_core(
            &list,
            target.as_ref(),
            allow_name_fallback,
        ))
    })
}

#[pyfunction]
pub fn identity_is_persistable(
    identities: Vec<Bound<'_, PyAny>>,
    identity: &Bound<'_, PyAny>,
) -> PyResult<bool> {
    catch_panic(|| {
        let list: Vec<Option<IdentityRecord>> = identities
            .iter()
            .map(extract_identity_tuple)
            .collect::<PyResult<_>>()?;
        let target = extract_identity_tuple(identity)?;
        Ok(identity_is_persistable_core(&list, target.as_ref()))
    })
}

#[pyfunction]
pub fn device_name_ordinal(identity: &Bound<'_, PyAny>) -> PyResult<i64> {
    catch_panic(|| {
        Ok(extract_identity_tuple(identity)?
            .and_then(|r| r.name_ordinal)
            .unwrap_or(0))
    })
}

#[pyfunction]
pub fn default_device_index(identities: Vec<Bound<'_, PyAny>>) -> PyResult<isize> {
    catch_panic(|| {
        let list: Vec<Option<IdentityRecord>> = identities
            .iter()
            .map(extract_identity_tuple)
            .collect::<PyResult<_>>()?;
        Ok(default_device_index_core(&list))
    })
}

#[pyfunction]
pub fn is_virtual_cable_name(name: &str) -> PyResult<bool> {
    catch_panic(|| Ok(is_virtual_cable_name_core(name)))
}

#[pyfunction]
pub fn preferred_output_index(identities: Vec<Bound<'_, PyAny>>) -> PyResult<isize> {
    catch_panic(|| {
        let list: Vec<Option<IdentityRecord>> = identities
            .iter()
            .map(extract_identity_tuple)
            .collect::<PyResult<_>>()?;
        Ok(preferred_output_index_core(&list))
    })
}

#[pyfunction]
#[pyo3(signature = (is_linux, endpoint_id=None))]
pub fn should_check_own_microphone(is_linux: bool, endpoint_id: Option<&str>) -> PyResult<bool> {
    catch_panic(|| {
        if !is_linux {
            return Ok(false);
        }
        Ok(match endpoint_id {
            None => true,
            Some(ep) => ep == FOLLOW_DEFAULT_INPUT_ENDPOINT,
        })
    })
}

#[pyfunction]
pub fn note_own_microphone_refusal() -> PyResult<u64> {
    catch_panic(|| Ok(OWN_MIC_REFUSALS.fetch_add(1, Ordering::Relaxed) + 1))
}

#[pyfunction]
pub fn own_microphone_refusal_count() -> PyResult<u64> {
    catch_panic(|| Ok(OWN_MIC_REFUSALS.load(Ordering::Relaxed)))
}

#[pyfunction]
pub fn set_own_microphone_refusal_count(count: u64) -> PyResult<()> {
    catch_panic(|| {
        OWN_MIC_REFUSALS.store(count, Ordering::Relaxed);
        Ok(())
    })
}

// Startup preset ID helpers (from ui/startup_presets.py)

#[pyfunction]
pub fn startup_builtin_id(preset_key: &str) -> PyResult<String> {
    catch_panic(|| Ok(format!("{STARTUP_BUILTIN_PREFIX}{preset_key}")))
}

#[pyfunction]
pub fn startup_custom_id(preset_name: &str) -> PyResult<String> {
    catch_panic(|| Ok(format!("{STARTUP_CUSTOM_PREFIX}{preset_name}")))
}

#[pyfunction]
pub fn startup_custom_file_id(filename: &str) -> PyResult<String> {
    catch_panic(|| Ok(format!("{STARTUP_CUSTOM_FILE_PREFIX}{filename}")))
}

pub fn normalize_startup_preset_id_core(
    value: &str,
    builtins: &[(String, String)],
    custom_names: &[String],
) -> String {
    if value.is_empty() {
        return String::new();
    }
    if value.starts_with(STARTUP_BUILTIN_PREFIX)
        || value.starts_with(STARTUP_CUSTOM_PREFIX)
        || value.starts_with(STARTUP_CUSTOM_FILE_PREFIX)
    {
        return value.to_string();
    }
    if builtins.iter().any(|(key, _)| key == value) {
        return format!("{STARTUP_BUILTIN_PREFIX}{value}");
    }
    if let Some((key, _)) = builtins.iter().find(|(_, name)| name == value) {
        return format!("{STARTUP_BUILTIN_PREFIX}{key}");
    }
    if custom_names.iter().any(|n| n == value) {
        return format!("{STARTUP_CUSTOM_PREFIX}{value}");
    }
    value.to_string()
}

#[pyfunction]
#[pyo3(signature = (value, builtins, custom_names=vec![]))]
pub fn normalize_startup_preset_id(
    value: &str,
    builtins: Vec<(String, String)>,
    custom_names: Vec<String>,
) -> PyResult<String> {
    catch_panic(|| {
        Ok(normalize_startup_preset_id_core(
            value,
            &builtins,
            &custom_names,
        ))
    })
}

#[pyfunction]
pub fn startup_preset_display_name(
    preset_id: &str,
    builtins: Vec<(String, String)>,
) -> PyResult<String> {
    catch_panic(|| {
        if let Some(key) = preset_id.strip_prefix(STARTUP_BUILTIN_PREFIX) {
            if let Some((_, name)) = builtins.iter().find(|(k, _)| k == key) {
                return Ok(name.clone());
            }
        }
        if let Some(name) = preset_id.strip_prefix(STARTUP_CUSTOM_PREFIX) {
            return Ok(name.to_string());
        }
        if let Some(filename) = preset_id.strip_prefix(STARTUP_CUSTOM_FILE_PREFIX) {
            return Ok(filename.to_string());
        }
        Ok(preset_id.to_string())
    })
}

/// Resolve a startup preset ID against `(name, filename)` custom entries.
/// Returns `(normalized_id, matched_index_or_none)`.
#[pyfunction]
pub fn startup_preset_selection_index(
    preset_id: &str,
    builtins: Vec<(String, String)>,
    custom_entries: Vec<(String, String)>,
) -> PyResult<(String, Option<usize>)> {
    catch_panic(|| {
        let custom_names: Vec<String> = custom_entries.iter().map(|(n, _)| n.clone()).collect();
        let normalized = normalize_startup_preset_id_core(preset_id, &builtins, &custom_names);
        if let Some(identity) = normalized.strip_prefix(STARTUP_CUSTOM_FILE_PREFIX) {
            let matches: Vec<usize> = custom_entries
                .iter()
                .enumerate()
                .filter_map(|(i, (_, filename))| (filename == identity).then_some(i))
                .collect();
            let chosen = if matches.len() == 1 {
                Some(matches[0])
            } else {
                None
            };
            return Ok((normalized, chosen));
        }
        if let Some(identity) = normalized.strip_prefix(STARTUP_CUSTOM_PREFIX) {
            let matches: Vec<usize> = custom_entries
                .iter()
                .enumerate()
                .filter_map(|(i, (name, _))| (name == identity).then_some(i))
                .collect();
            if matches.len() != 1 {
                return Ok((normalized, None));
            }
            let idx = matches[0];
            let file_id = format!("{STARTUP_CUSTOM_FILE_PREFIX}{}", custom_entries[idx].1);
            return Ok((file_id, Some(idx)));
        }
        Ok((normalized, None))
    })
}

/// Resolve a route preset ID against `(name, filename)` custom entries.
/// Returns `(custom_file_id, matched_index)` or `None`.
#[pyfunction]
pub fn route_preset_selection_index(
    preset_id: &str,
    custom_entries: Vec<(String, String)>,
) -> PyResult<Option<(String, usize)>> {
    catch_panic(|| {
        let matches: Vec<usize> =
            if let Some(identity) = preset_id.strip_prefix(STARTUP_CUSTOM_FILE_PREFIX) {
                custom_entries
                    .iter()
                    .enumerate()
                    .filter_map(|(i, (_, filename))| (filename == identity).then_some(i))
                    .collect()
            } else if let Some(identity) = preset_id.strip_prefix(STARTUP_CUSTOM_PREFIX) {
                custom_entries
                    .iter()
                    .enumerate()
                    .filter_map(|(i, (name, filename))| {
                        (name == identity || filename == identity).then_some(i)
                    })
                    .collect()
            } else {
                return Ok(None);
            };
        if matches.len() != 1 {
            return Ok(None);
        }
        let idx = matches[0];
        Ok(Some((
            format!("{STARTUP_CUSTOM_FILE_PREFIX}{}", custom_entries[idx].1),
            idx,
        )))
    })
}

/// Find the refusal reason for a preset ID among `(name, filename, reason, imported)` entries.
#[pyfunction]
pub fn refusal_reason_for_preset_id(
    preset_id: &str,
    refused: Vec<(String, String, String, bool)>,
) -> PyResult<Option<String>> {
    catch_panic(|| {
        let local: Vec<&(String, String, String, bool)> =
            refused.iter().filter(|entry| !entry.3).collect();
        let matches: Vec<&str> = if let Some(identity) =
            preset_id.strip_prefix(STARTUP_CUSTOM_FILE_PREFIX)
        {
            local
                .iter()
                .filter_map(|(_, filename, reason, _)| {
                    (filename == identity).then_some(reason.as_str())
                })
                .collect()
        } else if let Some(identity) = preset_id.strip_prefix(STARTUP_CUSTOM_PREFIX) {
            local
                .iter()
                .filter_map(|(name, filename, reason, _)| {
                    (name == identity || filename == identity).then_some(reason.as_str())
                })
                .collect()
        } else {
            local
                .iter()
                .filter_map(|(name, _, reason, _)| (name == preset_id).then_some(reason.as_str()))
                .collect()
        };
        Ok(if matches.len() == 1 {
            Some(matches[0].to_string())
        } else {
            None
        })
    })
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add(
        "VIRTUAL_OUTPUT_MARKERS",
        PyTuple::new(m.py(), VIRTUAL_OUTPUT_MARKERS)?,
    )?;
    m.add("AUDIOFORGE_MIC_ENDPOINT", AUDIOFORGE_MIC_ENDPOINT)?;
    m.add(
        "FOLLOW_DEFAULT_INPUT_ENDPOINT",
        FOLLOW_DEFAULT_INPUT_ENDPOINT,
    )?;
    m.add("OWN_MICROPHONE_MESSAGE", OWN_MICROPHONE_MESSAGE)?;
    m.add("STARTUP_BUILTIN_PREFIX", STARTUP_BUILTIN_PREFIX)?;
    m.add("STARTUP_CUSTOM_PREFIX", STARTUP_CUSTOM_PREFIX)?;
    m.add("STARTUP_CUSTOM_FILE_PREFIX", STARTUP_CUSTOM_FILE_PREFIX)?;
    m.add_function(wrap_pyfunction!(find_identity_index, m)?)?;
    m.add_function(wrap_pyfunction!(identity_is_persistable, m)?)?;
    m.add_function(wrap_pyfunction!(device_name_ordinal, m)?)?;
    m.add_function(wrap_pyfunction!(default_device_index, m)?)?;
    m.add_function(wrap_pyfunction!(is_virtual_cable_name, m)?)?;
    m.add_function(wrap_pyfunction!(preferred_output_index, m)?)?;
    m.add_function(wrap_pyfunction!(should_check_own_microphone, m)?)?;
    m.add_function(wrap_pyfunction!(note_own_microphone_refusal, m)?)?;
    m.add_function(wrap_pyfunction!(own_microphone_refusal_count, m)?)?;
    m.add_function(wrap_pyfunction!(set_own_microphone_refusal_count, m)?)?;
    m.add_function(wrap_pyfunction!(startup_builtin_id, m)?)?;
    m.add_function(wrap_pyfunction!(startup_custom_id, m)?)?;
    m.add_function(wrap_pyfunction!(startup_custom_file_id, m)?)?;
    m.add_function(wrap_pyfunction!(normalize_startup_preset_id, m)?)?;
    m.add_function(wrap_pyfunction!(startup_preset_display_name, m)?)?;
    m.add_function(wrap_pyfunction!(startup_preset_selection_index, m)?)?;
    m.add_function(wrap_pyfunction!(route_preset_selection_index, m)?)?;
    m.add_function(wrap_pyfunction!(refusal_reason_for_preset_id, m)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn id(name: &str, ep: Option<&str>, is_default: bool) -> Option<IdentityRecord> {
        Some(IdentityRecord {
            name: name.to_string(),
            endpoint_id: ep.map(ToOwned::to_owned),
            direction: Some("output".to_string()),
            is_default,
            name_ordinal: None,
        })
    }

    #[test]
    fn preferred_output_prefers_virtual_mic_then_cable_then_default() {
        let list = vec![
            id("Speakers", Some("spk"), true),
            id("VB-Audio Cable", Some("vb"), false),
            id("AudioForge Mic", Some(AUDIOFORGE_MIC_ENDPOINT), false),
        ];
        assert_eq!(preferred_output_index_core(&list), 2);
        assert_eq!(preferred_output_index_core(&list[..2]), 1);
        assert_eq!(preferred_output_index_core(&list[..1]), 0);
    }

    #[test]
    fn duplicate_names_without_endpoint_fail_closed() {
        let list = vec![id("USB Mic", None, false), id("usb  mic", None, false)];
        let query = id("USB Mic", None, false).unwrap();
        assert_eq!(find_identity_index_core(&list, Some(&query), false), -1);
        assert!(!identity_is_persistable_core(&list, Some(&query)));
    }
}
