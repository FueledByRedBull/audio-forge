//! Bounded transactional configuration history and diff/provenance helpers.

use std::collections::{BTreeSet, HashMap, HashSet};

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyFrozenSet, PyList, PyModule, PySet};

use crate::catch_panic;

pub const DEFAULT_HISTORY_LIMIT: usize = 50;

const CONFIGURATION_ROOTS: [&str; 8] = [
    "bypass",
    "compressor",
    "deesser",
    "eq",
    "gate",
    "limiter",
    "rnnoise",
    "warmth",
];

const SOUND_EXCLUDED_KEYS: [&str; 4] = ["name", "description", "version", "value_provenance"];

fn valid_processing_mode(mode: Option<&str>) -> bool {
    matches!(mode, None | Some("normal") | Some("bypass") | Some("raw"))
}

/// Produce canonical sorted ASCII JSON matching Python `json.dumps(..., allow_nan=False,
/// ensure_ascii=True, separators=(",", ":"), sort_keys=True)`.
pub(crate) fn canonical_json_via_python<'py>(
    py: Python<'py>,
    obj: &Bound<'py, PyAny>,
) -> PyResult<String> {
    let json_mod = py.import("json")?;
    let kwargs = PyDict::new(py);
    kwargs.set_item("allow_nan", false)?;
    kwargs.set_item("ensure_ascii", true)?;
    kwargs.set_item("separators", (",", ":"))?;
    kwargs.set_item("sort_keys", true)?;
    let dumped = json_mod.call_method("dumps", (obj,), Some(&kwargs))?;
    dumped.extract::<String>()
}

/// Return canonical JSON for a preset payload dict excluding metadata/provenance keys.
#[pyfunction]
pub fn canonical_sound_json(py: Python<'_>, payload: &Bound<'_, PyDict>) -> PyResult<String> {
    catch_panic(|| {
        let copy = payload.copy()?;
        for key in SOUND_EXCLUDED_KEYS {
            if copy.contains(key)? {
                copy.del_item(key)?;
            }
        }
        canonical_json_via_python(py, copy.as_any())
    })
}

fn is_mapping(py: Python<'_>, value: &Bound<'_, PyAny>) -> PyResult<bool> {
    if value.is_instance_of::<PyDict>() {
        return Ok(true);
    }
    let mapping = py.import("collections.abc")?.getattr("Mapping")?;
    value.is_instance(&mapping)
}

fn mapping_keys(value: &Bound<'_, PyAny>) -> PyResult<Vec<String>> {
    let iter = value.try_iter()?;
    let mut keys = Vec::new();
    for item in iter {
        let key = item?;
        keys.push(key.str()?.extract::<String>()?);
    }
    Ok(keys)
}

fn mapping_get<'py>(
    py: Python<'py>,
    mapping: &Bound<'py, PyAny>,
    key: &str,
) -> PyResult<Bound<'py, PyAny>> {
    if mapping.is_instance_of::<PyDict>() {
        let dict = mapping.cast::<PyDict>()?;
        return Ok(dict
            .get_item(key)?
            .unwrap_or_else(|| py.None().into_bound(py)));
    }
    mapping.call_method1("get", (key,))
}

fn visit_diff<'py>(
    py: Python<'py>,
    before: &Bound<'py, PyAny>,
    after: &Bound<'py, PyAny>,
    path: &str,
    changed: &mut BTreeSet<String>,
) -> PyResult<()> {
    let empty_dict = PyDict::new(py).into_any();
    let empty_list = PyList::empty(py).into_any();

    let after_is_map = is_mapping(py, after)?;
    let before_is_map = is_mapping(py, before)?;
    let after_is_list = after.is_instance_of::<PyList>();
    let before_is_list = before.is_instance_of::<PyList>();

    let eff_before = if before.is_none() && after_is_map {
        &empty_dict
    } else if before.is_none() && after_is_list {
        &empty_list
    } else {
        before
    };
    let eff_after = if after.is_none() && before_is_map {
        &empty_dict
    } else if after.is_none() && before_is_list {
        &empty_list
    } else {
        after
    };

    if is_mapping(py, eff_before)? && is_mapping(py, eff_after)? {
        let mut all_keys: BTreeSet<String> = BTreeSet::new();
        for k in mapping_keys(eff_before)? {
            all_keys.insert(k);
        }
        for k in mapping_keys(eff_after)? {
            all_keys.insert(k);
        }
        for key in all_keys {
            let child = if path.is_empty() {
                key.clone()
            } else {
                format!("{path}.{key}")
            };
            let b_val = mapping_get(py, eff_before, &key)?;
            let a_val = mapping_get(py, eff_after, &key)?;
            visit_diff(py, &b_val, &a_val, &child, changed)?;
        }
        return Ok(());
    }

    if eff_before.is_instance_of::<PyList>() && eff_after.is_instance_of::<PyList>() {
        let b_list = eff_before.cast::<PyList>()?;
        let a_list = eff_after.cast::<PyList>()?;
        let max_len = b_list.len().max(a_list.len());
        let none = py.None().into_bound(py);
        for index in 0..max_len {
            let child = format!("{path}.{index}");
            let b_item = if index < b_list.len() {
                b_list.get_item(index)?
            } else {
                none.clone()
            };
            let a_item = if index < a_list.len() {
                a_list.get_item(index)?
            } else {
                none.clone()
            };
            visit_diff(py, &b_item, &a_item, &child, changed)?;
        }
        return Ok(());
    }

    if eff_before.ne(eff_after)? {
        changed.insert(path.to_string());
    }
    Ok(())
}

/// Return changed preset value paths, excluding metadata and provenance.
#[pyfunction]
pub fn changed_configuration_paths(
    py: Python<'_>,
    previous: &Bound<'_, PyAny>,
    current: &Bound<'_, PyAny>,
) -> PyResult<Py<PySet>> {
    catch_panic(|| {
        let mut changed = BTreeSet::new();
        for root in CONFIGURATION_ROOTS {
            let b_val = mapping_get(py, previous, root)?;
            let a_val = mapping_get(py, current, root)?;
            visit_diff(py, &b_val, &a_val, root, &mut changed)?;
        }
        let result = PySet::empty(py)?;
        for path in changed {
            result.add(path)?;
        }
        Ok(result.unbind())
    })
}

/// Preserve prior provenance on valid paths and mark only changed paths as `"explicit"`.
#[pyfunction]
pub fn explicit_provenance_after_edit(
    py: Python<'_>,
    previous_payload: &Bound<'_, PyDict>,
    current_payload: &Bound<'_, PyDict>,
    valid_paths: &Bound<'_, PyAny>,
) -> PyResult<HashMap<String, String>> {
    catch_panic(|| {
        let mut valid_set = HashSet::new();
        if let Ok(fs) = valid_paths.cast::<PyFrozenSet>() {
            for item in fs.iter() {
                valid_set.insert(item.str()?.extract::<String>()?);
            }
        } else {
            for item in valid_paths.try_iter()? {
                valid_set.insert(item?.str()?.extract::<String>()?);
            }
        }

        let prov_obj = previous_payload.get_item("value_provenance")?;
        let mut provenance = HashMap::new();
        if let Some(obj) = prov_obj {
            let dict = obj.cast::<PyDict>().map_err(|_| {
                PyValueError::new_err("snapshot value_provenance must be an object")
            })?;
            for (k, v) in dict.iter() {
                let key = k.extract::<String>()?;
                if valid_set.contains(&key) {
                    provenance.insert(key, v.str()?.extract::<String>()?);
                }
            }
        }

        let mut changed = BTreeSet::new();
        for root in CONFIGURATION_ROOTS {
            let b_val = mapping_get(py, previous_payload.as_any(), root)?;
            let a_val = mapping_get(py, current_payload.as_any(), root)?;
            visit_diff(py, &b_val, &a_val, root, &mut changed)?;
        }
        for path in changed {
            if valid_set.contains(&path) {
                provenance.insert(path, "explicit".to_string());
            }
        }
        Ok(provenance)
    })
}

#[derive(Debug)]
struct HistoryEntry {
    payload_json: String,
    processing_mode: Option<String>,
    calibration_context_key: Option<String>,
    noise_reference_reliability: f64,
    label: String,
    preset_record: Option<Py<PyAny>>,
    snapshot: Py<PyAny>,
}

/// Pure Rust state machine backing `BoundedConfigurationHistory`.
#[pyclass(name = "ConfigurationHistoryCore")]
pub struct ConfigurationHistoryCore {
    limit: usize,
    entries: Vec<HistoryEntry>,
    cursor: isize,
    revision: u64,
    observed_key: Option<String>,
    observed_reliability: f64,
}

impl ConfigurationHistoryCore {
    fn can_undo_core(&self) -> bool {
        self.cursor > 0
    }

    fn can_redo_core(&self) -> bool {
        self.cursor >= 0 && (self.cursor as usize) + 1 < self.entries.len()
    }

    fn observe(&mut self, key: Option<String>, reliability: f64) {
        self.observed_key = key;
        self.observed_reliability = reliability;
    }

    fn observe_restored(&mut self, target_key: Option<&str>, target_reliability: f64) {
        let trusted = match (self.observed_key.as_deref(), target_key) {
            (Some(obs), Some(tgt)) => obs == tgt,
            _ => false,
        };
        self.observed_reliability = if trusted { target_reliability } else { 0.0 };
    }
}

#[pymethods]
impl ConfigurationHistoryCore {
    #[new]
    #[pyo3(signature = (limit=None))]
    fn new(limit: Option<&Bound<'_, PyAny>>) -> PyResult<Self> {
        catch_panic(|| {
            let lim: isize = match limit {
                None => DEFAULT_HISTORY_LIMIT as isize,
                Some(val) => {
                    if val.is_instance_of::<pyo3::types::PyBool>() {
                        return Err(PyValueError::new_err(
                            "history limit must be an integer of at least two",
                        ));
                    }
                    val.extract().map_err(|_| {
                        PyValueError::new_err("history limit must be an integer of at least two")
                    })?
                }
            };
            if lim < 2 {
                return Err(PyValueError::new_err(
                    "history limit must be an integer of at least two",
                ));
            }
            Ok(Self {
                limit: lim as usize,
                entries: Vec::new(),
                cursor: -1,
                revision: 0,
                observed_key: None,
                observed_reliability: 0.0,
            })
        })
    }

    #[getter]
    fn limit(&self) -> PyResult<usize> {
        catch_panic(|| Ok(self.limit))
    }

    #[getter]
    fn size(&self) -> PyResult<usize> {
        catch_panic(|| Ok(self.entries.len()))
    }

    #[getter]
    fn cursor(&self) -> PyResult<isize> {
        catch_panic(|| Ok(self.cursor))
    }

    #[getter]
    fn revision(&self) -> PyResult<u64> {
        catch_panic(|| Ok(self.revision))
    }

    #[getter]
    fn can_undo(&self) -> PyResult<bool> {
        catch_panic(|| Ok(self.can_undo_core()))
    }

    #[getter]
    fn can_redo(&self) -> PyResult<bool> {
        catch_panic(|| Ok(self.can_redo_core()))
    }

    #[getter]
    fn current(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        catch_panic(|| {
            if self.cursor >= 0 && (self.cursor as usize) < self.entries.len() {
                Ok(self.entries[self.cursor as usize].snapshot.clone_ref(py))
            } else {
                Ok(py.None())
            }
        })
    }

    #[getter]
    fn previous(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        catch_panic(|| {
            if self.can_undo_core() {
                Ok(self.entries[(self.cursor - 1) as usize]
                    .snapshot
                    .clone_ref(py))
            } else {
                Ok(py.None())
            }
        })
    }

    #[getter]
    fn undo_label(&self) -> PyResult<Option<String>> {
        catch_panic(|| {
            if self.can_undo_core() && (self.cursor as usize) < self.entries.len() {
                Ok(Some(self.entries[self.cursor as usize].label.clone()))
            } else {
                Ok(None)
            }
        })
    }

    #[getter]
    fn redo_label(&self) -> PyResult<Option<String>> {
        catch_panic(|| {
            if self.can_redo_core() {
                Ok(Some(self.entries[(self.cursor + 1) as usize].label.clone()))
            } else {
                Ok(None)
            }
        })
    }

    fn steps_to(&self, py: Python<'_>, matches: &Bound<'_, PyAny>) -> PyResult<Option<usize>> {
        catch_panic(|| {
            let len = self.entries.len();
            for distance in 0..len {
                let candidates = [
                    self.cursor - distance as isize,
                    self.cursor + distance as isize,
                ];
                for index in candidates {
                    if index >= 0 && (index as usize) < len {
                        let snap = self.entries[index as usize].snapshot.bind(py);
                        if matches.call1((snap,))?.is_truthy()? {
                            return Ok(Some(distance));
                        }
                    }
                }
            }
            Ok(None)
        })
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (snapshot, payload_json, label, processing_mode=None, calibration_context_key=None, noise_reference_reliability=0.0, preset_record=None))]
    fn initialize(
        &mut self,
        py: Python<'_>,
        snapshot: Py<PyAny>,
        payload_json: String,
        label: String,
        processing_mode: Option<String>,
        calibration_context_key: Option<String>,
        noise_reference_reliability: f64,
        preset_record: Option<Py<PyAny>>,
    ) -> PyResult<()> {
        catch_panic(|| {
            if !valid_processing_mode(processing_mode.as_deref()) {
                return Err(PyValueError::new_err(
                    "processing mode must be normal, bypass, or raw",
                ));
            }
            let _ = py;
            let entry = HistoryEntry {
                payload_json,
                processing_mode,
                calibration_context_key: calibration_context_key.clone(),
                noise_reference_reliability,
                label,
                preset_record,
                snapshot,
            };
            self.entries = vec![entry];
            self.cursor = 0;
            self.revision = self.revision.saturating_add(1);
            self.observe(calibration_context_key, noise_reference_reliability);
            Ok(())
        })
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (snapshot, payload_json, label, processing_mode=None, calibration_context_key=None, noise_reference_reliability=0.0, preset_record=None))]
    fn record(
        &mut self,
        py: Python<'_>,
        snapshot: Py<PyAny>,
        payload_json: String,
        label: String,
        processing_mode: Option<String>,
        calibration_context_key: Option<String>,
        noise_reference_reliability: f64,
        preset_record: Option<Py<PyAny>>,
    ) -> PyResult<bool> {
        catch_panic(|| {
            if !valid_processing_mode(processing_mode.as_deref()) {
                return Err(PyValueError::new_err(
                    "processing mode must be normal, bypass, or raw",
                ));
            }
            if self.cursor >= 0 && (self.cursor as usize) < self.entries.len() {
                let current = &self.entries[self.cursor as usize];
                let same_record = match (&current.preset_record, &preset_record) {
                    (None, None) => true,
                    (Some(a), Some(b)) => a.bind(py).is(b.bind(py)),
                    _ => false,
                };
                if current.payload_json == payload_json
                    && current.processing_mode == processing_mode
                    && same_record
                {
                    if calibration_context_key != self.observed_key {
                        self.observe(calibration_context_key, noise_reference_reliability);
                        return Ok(false);
                    }
                    if noise_reference_reliability == self.observed_reliability {
                        self.observe(calibration_context_key, noise_reference_reliability);
                        return Ok(false);
                    }
                }
            }

            if self.cursor >= 0 && (self.cursor as usize) + 1 < self.entries.len() {
                self.entries.truncate((self.cursor as usize) + 1);
            }
            self.entries.push(HistoryEntry {
                payload_json,
                processing_mode,
                calibration_context_key: calibration_context_key.clone(),
                noise_reference_reliability,
                label,
                preset_record,
                snapshot,
            });
            self.cursor = (self.entries.len() - 1) as isize;
            self.revision = self.revision.saturating_add(1);
            self.observe(calibration_context_key, noise_reference_reliability);
            if self.entries.len() > self.limit {
                let overflow = self.entries.len() - self.limit;
                self.entries.drain(0..overflow);
                self.cursor -= overflow as isize;
            }
            Ok(true)
        })
    }

    fn undo(
        slf: Bound<'_, Self>,
        py: Python<'_>,
        restore: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        catch_panic(|| {
            let (target_index, target_snap) = {
                let inner = slf.borrow();
                if !inner.can_undo_core() {
                    return Ok(py.None());
                }
                let idx = (inner.cursor - 1) as usize;
                (idx, inner.entries[idx].snapshot.clone_ref(py))
            };
            target_snap.bind(py).call_method0("to_preset")?;
            restore.call1((target_snap.bind(py),))?;
            let mut inner = slf.borrow_mut();
            if target_index >= inner.entries.len() {
                return Err(PyValueError::new_err("history changed during undo restore"));
            }
            inner.cursor = target_index as isize;
            inner.revision = inner.revision.saturating_add(1);
            let key = inner.entries[target_index].calibration_context_key.clone();
            let rel = inner.entries[target_index].noise_reference_reliability;
            inner.observe_restored(key.as_deref(), rel);
            Ok(target_snap)
        })
    }

    fn redo(
        slf: Bound<'_, Self>,
        py: Python<'_>,
        restore: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        catch_panic(|| {
            let (target_index, target_snap) = {
                let inner = slf.borrow();
                if !inner.can_redo_core() {
                    return Ok(py.None());
                }
                let idx = (inner.cursor + 1) as usize;
                (idx, inner.entries[idx].snapshot.clone_ref(py))
            };
            target_snap.bind(py).call_method0("to_preset")?;
            restore.call1((target_snap.bind(py),))?;
            let mut inner = slf.borrow_mut();
            if target_index >= inner.entries.len() {
                return Err(PyValueError::new_err("history changed during redo restore"));
            }
            inner.cursor = target_index as isize;
            inner.revision = inner.revision.saturating_add(1);
            let key = inner.entries[target_index].calibration_context_key.clone();
            let rel = inner.entries[target_index].noise_reference_reliability;
            inner.observe_restored(key.as_deref(), rel);
            Ok(target_snap)
        })
    }

    fn __repr__(&self) -> PyResult<String> {
        catch_panic(|| {
            Ok(format!(
                "ConfigurationHistoryCore(limit={}, size={}, cursor={}, revision={})",
                self.limit,
                self.entries.len(),
                self.cursor,
                self.revision
            ))
        })
    }
}

/// Validate a processing mode string for `ConfigurationSnapshot`.
#[pyfunction]
#[pyo3(signature = (processing_mode=None))]
pub fn validate_snapshot_processing_mode(processing_mode: Option<&str>) -> PyResult<()> {
    catch_panic(|| {
        if !valid_processing_mode(processing_mode) {
            return Err(PyValueError::new_err(
                "processing mode must be normal, bypass, or raw",
            ));
        }
        Ok(())
    })
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("DEFAULT_HISTORY_LIMIT", DEFAULT_HISTORY_LIMIT)?;
    m.add_class::<ConfigurationHistoryCore>()?;
    m.add_function(wrap_pyfunction!(canonical_sound_json, m)?)?;
    m.add_function(wrap_pyfunction!(changed_configuration_paths, m)?)?;
    m.add_function(wrap_pyfunction!(explicit_provenance_after_edit, m)?)?;
    m.add_function(wrap_pyfunction!(validate_snapshot_processing_mode, m)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn route_observation_and_restoration_rules() {
        let mut core = ConfigurationHistoryCore {
            limit: 8,
            entries: Vec::new(),
            cursor: -1,
            revision: 0,
            observed_key: Some("K1".to_string()),
            observed_reliability: 0.7,
        };
        assert!(!core.can_undo_core());
        assert!(!core.can_redo_core());
        core.observe_restored(Some("K2"), 0.5);
        assert_eq!(core.observed_reliability, 0.0);
        core.observe_restored(Some("K1"), 0.7);
        assert_eq!(core.observed_reliability, 0.7);
        core.observe(None, 0.0);
        core.observe_restored(Some("K1"), 0.7);
        assert_eq!(core.observed_reliability, 0.0);
    }
}
