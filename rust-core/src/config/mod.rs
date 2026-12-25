//! Config, preset schema/persistence, RuntimeSnapshot normalization, and
//! privacy-safe diagnostics export.

pub(crate) mod app_config;
pub(crate) mod calibration;
pub(crate) mod diagnostics_export;
pub(crate) mod json;
pub(crate) mod presets;
pub(crate) mod settings;

use std::collections::BTreeSet;
use std::path::Path;

use pyo3::exceptions::{PyOSError, PyPermissionError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyFrozenSet, PyList, PyString, PyTuple};

use crate::catch_panic;
use json::{
    json_to_py, parse_json, py_to_json, serialize_json, JsonObject, JsonValue, SerializeOptions,
};
use presets::{FsErr, FsOps, PresetError};

/// Raise the exact Python `PresetTooOldError` or `PresetValidationError` class.
fn preset_err_to_py(py: Python<'_>, err: PresetError) -> PyErr {
    if let Ok(shared) = py.import("mic_eq.config_parts.shared") {
        let (cls_name, msg) = match err {
            PresetError::TooOld(m) => ("PresetTooOldError", m),
            PresetError::Validation(m) => ("PresetValidationError", m),
        };
        if let Ok(exc_cls) = shared.getattr(cls_name) {
            if let Ok(exc_inst) = exc_cls.call1((msg.as_str(),)) {
                return PyErr::from_value(exc_inst);
            }
        }
        return PyValueError::new_err(msg);
    }
    PyValueError::new_err(err.to_string())
}

fn fs_err_to_py(err: FsErr) -> PyErr {
    match err {
        FsErr::PermissionDenied(m) => PyPermissionError::new_err(m),
        FsErr::AlreadyExists(m) => pyo3::exceptions::PyFileExistsError::new_err(m),
        FsErr::NoHardLinks(m) | FsErr::Other(m) => PyOSError::new_err(m),
    }
}

/// `FsOps` adapter that invokes Python's `os`, `sys`, and `time` attributes so
/// existing fault-injection tests monkeypatching those modules continue to work
/// while all retry, fallback, and atomic-publish logic lives solely in Rust.
struct PyFs<'py> {
    py: Python<'py>,
    os_mod: Bound<'py, PyModule>,
    sys_mod: Bound<'py, PyModule>,
    time_mod: Bound<'py, PyModule>,
}

impl<'py> PyFs<'py> {
    fn new(py: Python<'py>) -> PyResult<Self> {
        Ok(Self {
            py,
            os_mod: py.import("os")?,
            sys_mod: py.import("sys")?,
            time_mod: py.import("time")?,
        })
    }

    fn classify_py_err(&self, err: PyErr) -> (Option<PyErr>, FsErr) {
        if err.is_instance_of::<pyo3::exceptions::PyFileExistsError>(self.py) {
            let msg = err.to_string();
            return (Some(err), FsErr::AlreadyExists(msg));
        }
        if err.is_instance_of::<PyOSError>(self.py) {
            // Check errno BEFORE PermissionError because OSError(EPERM) is a
            // PermissionError subclass in Python.
            let errno_val = err
                .value(self.py)
                .getattr("errno")
                .ok()
                .and_then(|v| v.extract::<i32>().ok());
            if let Some(code) = errno_val {
                let no_links = ["EPERM", "ENOSYS", "EOPNOTSUPP"]
                    .iter()
                    .filter_map(|name| {
                        self.py
                            .import("errno")
                            .ok()
                            .and_then(|m| m.getattr(*name).ok())
                            .and_then(|v| v.extract::<i32>().ok())
                    })
                    .any(|c| c == code);
                if no_links {
                    let msg = err.to_string();
                    return (Some(err), FsErr::NoHardLinks(msg));
                }
            }
        }
        if err.is_instance_of::<PyPermissionError>(self.py) {
            let msg = err.to_string();
            return (Some(err), FsErr::PermissionDenied(msg));
        }
        let msg = err.to_string();
        (Some(err), FsErr::Other(msg))
    }
}

struct PyFsErr {
    original: Option<PyErr>,
    kind: FsErr,
}

impl PyFsErr {
    fn into_py(self) -> PyErr {
        self.original.unwrap_or_else(|| fs_err_to_py(self.kind))
    }
}

fn replace_file_py(py: Python<'_>, source: &str, destination: &str) -> PyResult<()> {
    let fs = PyFs::new(py)?;
    let attempts = 4;
    for attempt in 1..=attempts {
        match fs.os_mod.call_method1("replace", (source, destination)) {
            Ok(_) => return Ok(()),
            Err(err) => {
                let (orig, kind) = fs.classify_py_err(err);
                if matches!(kind, FsErr::PermissionDenied(_)) {
                    let dst_exists = Path::new(destination).exists();
                    let writable = if dst_exists {
                        let w_ok = fs.os_mod.getattr("W_OK")?;
                        fs.os_mod
                            .call_method1("access", (destination, w_ok))?
                            .extract::<bool>()
                            .unwrap_or(true)
                    } else {
                        true
                    };
                    if attempt == attempts || (dst_exists && !writable) {
                        return Err(PyFsErr {
                            original: orig,
                            kind,
                        }
                        .into_py());
                    }
                    let _ = fs.time_mod.call_method1("sleep", (0.05 * attempt as f64,));
                    continue;
                }
                return Err(PyFsErr {
                    original: orig,
                    kind,
                }
                .into_py());
            }
        }
    }
    Ok(())
}

fn publish_exclusive_py(py: Python<'_>, temporary_path: &str, destination: &str) -> PyResult<()> {
    let fs = PyFs::new(py)?;
    let is_win = fs
        .sys_mod
        .getattr("platform")?
        .extract::<String>()
        .map(|s| s == "win32")
        .unwrap_or(cfg!(windows));
    if is_win {
        fs.os_mod
            .call_method1("rename", (temporary_path, destination))?;
        return Ok(());
    }
    match fs
        .os_mod
        .call_method1("link", (temporary_path, destination))
    {
        Ok(_) => {
            let _ = std::fs::remove_file(temporary_path);
            Ok(())
        }
        Err(err) => {
            let (orig, kind) = fs.classify_py_err(err);
            if !matches!(kind, FsErr::NoHardLinks(_)) {
                return Err(PyFsErr {
                    original: orig,
                    kind,
                }
                .into_py());
            }
            // Fallback for volumes without hard links (FAT/exFAT/FUSE).
            let o_creat = fs.os_mod.getattr("O_CREAT")?.extract::<i32>()?;
            let o_excl = fs.os_mod.getattr("O_EXCL")?.extract::<i32>()?;
            let o_wronly = fs.os_mod.getattr("O_WRONLY")?.extract::<i32>()?;
            let fd = fs.os_mod.call_method1(
                "open",
                (destination, o_creat | o_excl | o_wronly, 0o600_i32),
            )?;
            fs.os_mod.call_method1("close", (fd,))?;
            if let Err(replace_err) = fs
                .os_mod
                .call_method1("replace", (temporary_path, destination))
            {
                let _ = std::fs::remove_file(destination);
                return Err(replace_err);
            }
            Ok(())
        }
    }
}

impl FsOps for PyFs<'_> {
    fn is_windows(&self) -> bool {
        self.sys_mod
            .getattr("platform")
            .and_then(|v| v.extract::<String>())
            .map(|s| s == "win32")
            .unwrap_or(cfg!(windows))
    }

    fn replace(&mut self, src: &Path, dst: &Path) -> Result<(), FsErr> {
        self.os_mod
            .call_method1("replace", (src.to_string_lossy(), dst.to_string_lossy()))
            .map(|_| ())
            .map_err(|e| self.classify_py_err(e).1)
    }

    fn rename(&mut self, src: &Path, dst: &Path) -> Result<(), FsErr> {
        self.os_mod
            .call_method1("rename", (src.to_string_lossy(), dst.to_string_lossy()))
            .map(|_| ())
            .map_err(|e| self.classify_py_err(e).1)
    }

    fn hard_link(&mut self, src: &Path, dst: &Path) -> Result<(), FsErr> {
        self.os_mod
            .call_method1("link", (src.to_string_lossy(), dst.to_string_lossy()))
            .map(|_| ())
            .map_err(|e| self.classify_py_err(e).1)
    }

    fn is_writable(&self, path: &Path) -> bool {
        let Ok(w_ok) = self.os_mod.getattr("W_OK") else {
            return true;
        };
        self.os_mod
            .call_method1("access", (path.to_string_lossy(), w_ok))
            .and_then(|v| v.extract::<bool>())
            .unwrap_or(true)
    }

    fn sleep_secs(&mut self, secs: f64) {
        let _ = self.time_mod.call_method1("sleep", (secs,));
    }

    fn unlink_if_exists(&mut self, path: &Path) {
        let _ = std::fs::remove_file(path);
    }

    fn create_exclusive_empty(&mut self, path: &Path) -> Result<(), FsErr> {
        let mut native = presets::NativeFs;
        native.create_exclusive_empty(path)
    }
}

// --- JSON ---

#[pyfunction]
fn config_json_loads<'py>(py: Python<'py>, text: &str) -> PyResult<Bound<'py, PyAny>> {
    catch_panic(|| {
        let parsed = parse_json(text).map_err(|e| PyValueError::new_err(e.to_string()))?;
        json_to_py(py, &parsed)
    })
}

#[pyfunction]
#[pyo3(signature = (value, indent=None, sort_keys=false, ensure_ascii=true))]
fn config_json_dumps(
    value: &Bound<'_, PyAny>,
    indent: Option<usize>,
    sort_keys: bool,
    ensure_ascii: bool,
) -> PyResult<String> {
    catch_panic(|| {
        let json_val = py_to_json(value)?;
        serialize_json(
            &json_val,
            SerializeOptions {
                indent,
                sort_keys,
                ensure_ascii,
            },
        )
        .map_err(|e| PyValueError::new_err(e.to_string()))
    })
}

// --- Shared / Versioning / Device Keys / Atomic IO ---

#[pyfunction]
fn config_version_tuple(version: &str) -> PyResult<(i64, i64, i64)> {
    catch_panic(|| Ok(presets::version_tuple(version)))
}

#[pyfunction]
fn config_replace_file(py: Python<'_>, source: &str, destination: &str) -> PyResult<()> {
    catch_panic(|| replace_file_py(py, source, destination))
}

#[pyfunction]
fn config_publish_exclusive(
    py: Python<'_>,
    temporary_path: &str,
    destination: &str,
) -> PyResult<()> {
    catch_panic(|| publish_exclusive_py(py, temporary_path, destination))
}

#[pyfunction]
#[pyo3(signature = (destination, payload, overwrite=true))]
fn config_write_atomic(
    py: Python<'_>,
    destination: &str,
    payload: &[u8],
    overwrite: bool,
) -> PyResult<()> {
    catch_panic(|| {
        let dst = Path::new(destination);
        let (mut file, temp_path) =
            presets::create_temp_beside(dst).map_err(|e| PyOSError::new_err(e.to_string()))?;
        let os_mod = py.import("os")?;
        let write_res: PyResult<()> = (|| {
            use std::io::Write;
            file.write_all(payload)
                .map_err(|e| PyOSError::new_err(e.to_string()))?;
            file.flush()
                .map_err(|e| PyOSError::new_err(e.to_string()))?;
            #[cfg(unix)]
            let fd = {
                use std::os::unix::io::AsRawFd;
                file.as_raw_fd()
            };
            #[cfg(windows)]
            let fd = {
                use std::os::windows::io::AsRawHandle;
                let _ = file.as_raw_handle();
                -1_i32
            };
            if cfg!(unix) {
                os_mod.call_method1("fsync", (fd,))?;
            } else {
                // On Windows pass the real CRT fd via Python's msvcrt/os.fsync or
                // invoke os.fsync only when a Python test monkeypatches it.
                file.sync_all()
                    .map_err(|e| PyOSError::new_err(e.to_string()))?;
                let fsync_attr = os_mod.getattr("fsync")?;
                let is_builtin = fsync_attr
                    .get_type()
                    .name()
                    .is_ok_and(|n| n == "builtin_function_or_method");
                if !is_builtin {
                    let _ = fsync_attr.call1((fd,))?;
                }
            }
            drop(file);
            let tmp_str = temp_path.to_string_lossy();
            if overwrite {
                replace_file_py(py, &tmp_str, destination)
            } else {
                publish_exclusive_py(py, &tmp_str, destination)
            }
        })();
        if write_res.is_err() {
            let _ = std::fs::remove_file(&temp_path);
        }
        write_res
    })
}

#[pyfunction]
fn config_preserve_invalid_config(py: Python<'_>, filepath: &str) -> PyResult<bool> {
    catch_panic(|| {
        let path = Path::new(filepath);
        let parent = path.parent().unwrap_or_else(|| Path::new("."));
        let base_name = path
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_else(|| "config.json".to_string());
        let os_mod = py.import("os")?;
        let shutil_mod = py.import("shutil")?;
        let builtins = py.import("builtins")?;
        for index in 0..app_config::MAX_RECOVERY_COPIES {
            let suffix = if index == 0 {
                ".corrupt".to_string()
            } else {
                format!(".corrupt.{index}")
            };
            let backup = parent.join(format!("{base_name}{suffix}"));
            let backup_str = backup.to_string_lossy().into_owned();
            let o_wronly = os_mod.getattr("O_WRONLY")?.extract::<i32>()?;
            let o_creat = os_mod.getattr("O_CREAT")?.extract::<i32>()?;
            let o_excl = os_mod.getattr("O_EXCL")?.extract::<i32>()?;
            let fd = match os_mod.call_method1(
                "open",
                (backup_str.as_str(), o_wronly | o_creat | o_excl, 0o600_i32),
            ) {
                Ok(fd) => fd,
                Err(err) if err.is_instance_of::<pyo3::exceptions::PyFileExistsError>(py) => {
                    if presets::files_equal(path, &backup).unwrap_or(false) {
                        return Ok(true);
                    }
                    continue;
                }
                Err(_) => return Ok(false),
            };
            let copy_res: PyResult<()> = (|| {
                let dst = match os_mod.call_method1("fdopen", (&fd, "wb")) {
                    Ok(dst) => dst,
                    Err(err) => {
                        let _ = os_mod.call_method1("close", (&fd,));
                        return Err(err);
                    }
                };
                let inner = (|| -> PyResult<()> {
                    let src = builtins.call_method1("open", (filepath, "rb"))?;
                    let res = (|| -> PyResult<()> {
                        shutil_mod.call_method1("copyfileobj", (&src, &dst))?;
                        dst.call_method0("flush")?;
                        let fileno = dst.call_method0("fileno")?;
                        os_mod.call_method1("fsync", (fileno,))?;
                        Ok(())
                    })();
                    let _ = src.call_method0("close");
                    res
                })();
                let _ = dst.call_method0("close");
                inner
            })();
            if copy_res.is_ok() {
                return Ok(true);
            }
            let _ = std::fs::remove_file(&backup);
            return Ok(false);
        }
        Ok(false)
    })
}

#[pyfunction]
fn config_normalize_device_identity<'py>(
    py: Python<'py>,
    data: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    catch_panic(|| {
        let json_val = py_to_json_lenient(data).unwrap_or(JsonValue::Null);
        match app_config::DeviceIdentity::from_json(&json_val) {
            Some(id) => json_to_py(py, &id.to_json()),
            None => Ok(py.None().into_bound(py)),
        }
    })
}

#[pyfunction]
fn config_device_identity_stable_dict<'py>(
    py: Python<'py>,
    data: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    catch_panic(|| {
        let json_val = py_to_json(data)?;
        let id = app_config::DeviceIdentity::from_json(&json_val)
            .ok_or_else(|| PyValueError::new_err("invalid device identity"))?;
        json_to_py(py, &id.stable_json())
    })
}

#[pyfunction]
fn config_build_device_route_key(
    input_device: &Bound<'_, PyAny>,
    output_device: &Bound<'_, PyAny>,
) -> PyResult<String> {
    catch_panic(|| {
        let inp = if input_device.is_none() {
            None
        } else {
            app_config::DeviceIdentity::from_json(&py_to_json(input_device)?)
        };
        let out = if output_device.is_none() {
            None
        } else {
            app_config::DeviceIdentity::from_json(&py_to_json(output_device)?)
        };
        Ok(app_config::build_device_route_key(
            inp.as_ref(),
            out.as_ref(),
        ))
    })
}

#[pyfunction]
fn config_build_input_preference_key(identity: &Bound<'_, PyAny>) -> PyResult<String> {
    catch_panic(|| {
        let id = app_config::DeviceIdentity::from_json(&py_to_json(identity)?)
            .ok_or_else(|| PyValueError::new_err("invalid device identity"))?;
        Ok(app_config::build_input_device_preference_key(&id))
    })
}

#[pyfunction]
fn config_parse_latency_profile_key<'py>(
    py: Python<'py>,
    key: &str,
) -> PyResult<Bound<'py, PyAny>> {
    catch_panic(|| match app_config::parse_latency_profile_key(key) {
        Some((inp, out)) => {
            let pair = PyTuple::new(
                py,
                [
                    json_to_py(py, &inp.to_json())?,
                    json_to_py(py, &out.to_json())?,
                ],
            )?;
            Ok(pair.into_any())
        }
        None => Ok(py.None().into_bound(py)),
    })
}

#[pyfunction]
fn config_canonical_input_preference_key(key: &str) -> PyResult<Option<String>> {
    catch_panic(|| Ok(app_config::canonical_input_preference_key(key)))
}

// --- Settings / Validation ---

#[pyfunction]
fn config_q_from_bandwidth_octaves(
    frequency_hz: f64,
    bandwidth_octaves: f64,
    sample_rate: f64,
) -> PyResult<f64> {
    catch_panic(|| {
        settings::q_from_bandwidth_octaves(frequency_hz, bandwidth_octaves, sample_rate)
            .map_err(PyValueError::new_err)
    })
}

#[pyfunction]
fn config_validate_bool(
    py: Python<'_>,
    value: &Bound<'_, PyAny>,
    param_name: &str,
    section: &str,
) -> PyResult<bool> {
    catch_panic(|| {
        let json_val = py_to_json(value).unwrap_or_else(|_| {
            JsonValue::String(value.repr().map(|r| r.to_string()).unwrap_or_default())
        });
        settings::validate_bool(&json_val, param_name, section)
            .map_err(|m| preset_err_to_py(py, PresetError::Validation(m)))
    })
}

#[pyfunction]
#[pyo3(signature = (value, min_val, max_val, param_name, section, strict=false))]
fn config_validate_range(
    py: Python<'_>,
    value: &Bound<'_, PyAny>,
    min_val: f64,
    max_val: f64,
    param_name: &str,
    section: &str,
    strict: bool,
) -> PyResult<f64> {
    catch_panic(|| {
        let json_val = py_to_json_lenient(value)?;
        settings::validate_range(&json_val, min_val, max_val, param_name, section, strict)
            .map_err(|m| preset_err_to_py(py, PresetError::Validation(m)))
    })
}

#[pyfunction]
fn config_coerce_window_geometry<'py>(
    py: Python<'py>,
    value: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    catch_panic(|| {
        let json_val = py_to_json_lenient(value)?;
        match app_config::coerce_window_geometry(Some(&json_val)) {
            Some(geom) => json_to_py(py, &geom),
            None => Ok(py.None().into_bound(py)),
        }
    })
}

#[pyfunction]
fn config_validate_eq_band<'py>(
    py: Python<'py>,
    data: &Bound<'py, PyAny>,
    index: usize,
) -> PyResult<Bound<'py, PyAny>> {
    catch_panic(|| {
        let json_val = py_to_json_lenient(data)?;
        let band =
            settings::EQBandSettings::from_json(&json_val, index).map_err(PyValueError::new_err)?;
        json_to_py(py, &band.to_json())
    })
}

#[pyfunction]
fn config_validate_eq_settings<'py>(
    py: Python<'py>,
    data: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    catch_panic(|| {
        let json_val = py_to_json_lenient(data)?;
        let eq = settings::EQSettings::from_json(&json_val).map_err(PyValueError::new_err)?;
        json_to_py(py, &eq.to_json())
    })
}

#[pyfunction]
fn config_validate_latency_profile<'py>(
    py: Python<'py>,
    data: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    catch_panic(|| {
        let json_val = py_to_json_lenient(data)?;
        let profile = settings::LatencyCalibrationProfile::from_json(&json_val)
            .map_err(PyValueError::new_err)?;
        json_to_py(py, &profile.to_json())
    })
}

// --- Presets ---

#[pyfunction]
fn config_validate_preset_file_size(py: Python<'_>, filepath: &str) -> PyResult<()> {
    catch_panic(|| {
        presets::validate_preset_file_size(Path::new(filepath)).map_err(|e| preset_err_to_py(py, e))
    })
}

#[pyfunction]
fn config_sanitize_preset_stem(name: &str) -> PyResult<String> {
    catch_panic(|| Ok(presets::sanitize_preset_stem(name)))
}

#[pyfunction]
fn config_validate_preset<'py>(
    py: Python<'py>,
    data: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    catch_panic(|| {
        let json_val = py_to_json_lenient(data).map_err(|e| {
            preset_err_to_py(
                py,
                PresetError::Validation(format!("Preset data is invalid or corrupted: {e}")),
            )
        })?;
        let validated =
            presets::validate_preset_value(&json_val).map_err(|e| preset_err_to_py(py, e))?;
        json_to_py(py, &validated)
    })
}

#[pyfunction]
fn config_parse_preset_json<'py>(py: Python<'py>, text: &str) -> PyResult<Bound<'py, PyAny>> {
    catch_panic(|| {
        let validated = presets::parse_preset_json(text).map_err(|e| preset_err_to_py(py, e))?;
        json_to_py(py, &validated)
    })
}

#[pyfunction]
fn config_serialize_preset_json(py: Python<'_>, data: &Bound<'_, PyAny>) -> PyResult<String> {
    catch_panic(|| {
        let json_val = py_to_json_lenient(data).map_err(|e| {
            preset_err_to_py(
                py,
                PresetError::Validation(format!("Preset data is invalid or corrupted: {e}")),
            )
        })?;
        presets::serialize_preset_json(&json_val).map_err(|e| preset_err_to_py(py, e))
    })
}

#[pyfunction]
fn config_resolve_preset_path(
    py: Python<'_>,
    requested_path: &str,
    allowed_roots: Option<Vec<String>>,
) -> PyResult<String> {
    catch_panic(|| {
        let roots_buf: Option<Vec<std::path::PathBuf>> =
            allowed_roots.map(|v| v.into_iter().map(std::path::PathBuf::from).collect());
        let resolved =
            presets::resolve_preset_path(Path::new(requested_path), roots_buf.as_deref())
                .map_err(|e| preset_err_to_py(py, e))?;
        Ok(resolved.to_string_lossy().into_owned())
    })
}

// --- AppConfig ---

#[pyfunction]
fn config_normalize_app_config<'py>(
    py: Python<'py>,
    data: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    catch_panic(|| {
        // Use a lenient conversion when a single optional field holds a non-finite float.
        let json_val = py_to_json_lenient(data)?;
        let normalized = app_config::normalize_app_config(&json_val)
            .map_err(|m| preset_err_to_py(py, PresetError::Validation(m)))?;
        json_to_py(py, &normalized)
    })
}

/// Lenient Python->JSON converter for `AppConfig.from_dict` and `RuntimeSnapshot.parse`
/// where non-finite floats (e.g. `nan`/`inf`) are valid inputs that the reader handles.
fn py_to_json_lenient(obj: &Bound<'_, PyAny>) -> PyResult<JsonValue> {
    py_to_json_lenient_depth(obj, 0)
}

fn py_to_json_lenient_depth(obj: &Bound<'_, PyAny>, depth: usize) -> PyResult<JsonValue> {
    if depth > json::MAX_JSON_DEPTH {
        return Ok(JsonValue::Null);
    }
    if obj.is_none() {
        return Ok(JsonValue::Null);
    }
    if obj.is_instance_of::<pyo3::types::PyBool>() {
        return Ok(JsonValue::Bool(obj.extract::<bool>()?));
    }
    if obj.is_instance_of::<pyo3::types::PyInt>() {
        if let Ok(n) = obj.extract::<i64>() {
            return Ok(JsonValue::Int(n));
        }
        return Ok(match obj.str() {
            Ok(s) => JsonValue::BigInt(s.to_string()),
            Err(_) => JsonValue::BigInt("overflow".to_string()),
        });
    }
    if obj.is_instance_of::<pyo3::types::PyFloat>() {
        return Ok(JsonValue::Float(obj.extract::<f64>()?));
    }
    if obj.is_instance_of::<PyString>() {
        return Ok(JsonValue::String(obj.extract::<String>()?));
    }
    if obj.is_instance_of::<PyList>() || obj.is_instance_of::<PyTuple>() {
        let mut items = Vec::new();
        for item in obj.try_iter()? {
            items.push(py_to_json_lenient_depth(&item?, depth + 1)?);
        }
        return Ok(JsonValue::Array(items));
    }
    if let Ok(dict) = obj.cast::<PyDict>() {
        let mut out = JsonObject::new();
        for (k, v) in dict.iter() {
            let key = if k.is_instance_of::<PyString>() {
                k.extract::<String>()?
            } else {
                k.str()?.to_string()
            };
            out.insert(key, py_to_json_lenient_depth(&v, depth + 1)?);
        }
        return Ok(JsonValue::Object(out));
    }
    let mapping_abc = obj.py().import("collections.abc")?.getattr("Mapping")?;
    if obj.is_instance(&mapping_abc)? {
        let mut out = JsonObject::new();
        for item in obj.call_method0("items")?.try_iter()? {
            let pair = item?;
            let k = pair.get_item(0)?;
            let v = pair.get_item(1)?;
            let key = if k.is_instance_of::<PyString>() {
                k.extract::<String>()?
            } else {
                k.str()?.to_string()
            };
            out.insert(key, py_to_json_lenient_depth(&v, depth + 1)?);
        }
        return Ok(JsonValue::Object(out));
    }
    // Non-JSON placeholder objects (e.g. `object()` in config tests) map to a string.
    Ok(JsonValue::String(
        obj.repr().map(|r| r.to_string()).unwrap_or_default(),
    ))
}

#[pyfunction]
fn config_check_version(py: Python<'_>, data: &Bound<'_, PyAny>) -> PyResult<i64> {
    catch_panic(|| {
        let json_val = py_to_json_lenient(data)?;
        let obj = json_val.as_object().ok_or_else(|| {
            preset_err_to_py(
                py,
                PresetError::Validation("Configuration root must be an object".to_string()),
            )
        })?;
        app_config::check_config_version(obj)
            .map_err(|m| preset_err_to_py(py, PresetError::Validation(m)))
    })
}

// --- Calibration ---

#[pyfunction]
fn calibration_fingerprint(value: &Bound<'_, PyAny>) -> PyResult<String> {
    catch_panic(|| {
        let json_val = py_to_json(value)?;
        calibration::calibration_fingerprint(&json_val).map_err(PyValueError::new_err)
    })
}

#[pyfunction]
fn calibration_validate_result<'py>(
    py: Python<'py>,
    value: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    catch_panic(|| {
        let json_val = match py_to_json_lenient(value) {
            Ok(v) => v,
            Err(_) => return Ok(py.None().into_bound(py)),
        };
        match calibration::CalibrationResult::from_json(&json_val) {
            Some(res) => json_to_py(py, &res.to_json()),
            None => Ok(py.None().into_bound(py)),
        }
    })
}

#[pyfunction]
fn calibration_parse_results<'py>(
    py: Python<'py>,
    value: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyList>> {
    catch_panic(|| {
        let json_val = py_to_json_lenient(value).unwrap_or(JsonValue::Null);
        let parsed = calibration::parse_calibration_results(&json_val);
        let list = PyList::empty(py);
        for item in parsed {
            list.append(json_to_py(py, &item.to_json())?)?;
        }
        Ok(list)
    })
}

#[pyfunction]
fn calibration_settings_parts<'py>(
    py: Python<'py>,
    settings: &Bound<'py, PyAny>,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    catch_panic(|| {
        let json_val = py_to_json_lenient(settings)?;
        if !matches!(json_val, JsonValue::Object(_)) {
            return Err(pyo3::exceptions::PyTypeError::new_err(
                "calibration settings must be an object",
            ));
        }
        let (corr, ver) =
            calibration::calibration_settings_parts(&json_val).map_err(PyValueError::new_err)?;
        Ok((json_to_py(py, &corr)?, json_to_py(py, &ver)?))
    })
}

// --- RuntimeSnapshot ---

#[pyfunction]
fn parse_runtime_snapshot<'py>(
    py: Python<'py>,
    diagnostics: &Bound<'py, PyAny>,
) -> PyResult<(
    Bound<'py, PyDict>,
    Bound<'py, PyFrozenSet>,
    Bound<'py, PyFrozenSet>,
)> {
    catch_panic(|| {
        let values = PyDict::new(py);
        let present = PyList::empty(py);
        let valid = PyList::empty(py);
        let bool_type = py.get_type::<pyo3::types::PyBool>();
        let int_type = py.get_type::<pyo3::types::PyInt>();
        let float_type = py.get_type::<pyo3::types::PyFloat>();
        let str_type = py.get_type::<PyString>();

        for &(name, kind) in diagnostics_export::RUNTIME_SNAPSHOT_FIELDS {
            if !diagnostics.contains(name)? {
                continue;
            }
            present.append(name)?;
            let val = diagnostics.get_item(name)?;
            let ok = match kind {
                "bool" => val.is_instance(&bool_type)?,
                "text" => val.is_instance(&str_type)?,
                "number" => {
                    !val.is_instance(&bool_type)?
                        && (val.is_instance(&int_type)? || val.is_instance(&float_type)?)
                }
                _ => false,
            };
            if ok {
                values.set_item(name, val)?;
                valid.append(name)?;
            }
        }
        Ok((
            values,
            PyFrozenSet::new(py, present.iter())?,
            PyFrozenSet::new(py, valid.iter())?,
        ))
    })
}

// --- Diagnostics Export ---

#[pyfunction]
fn hmac_sha256_hex(key: &[u8], message: &[u8]) -> PyResult<String> {
    catch_panic(|| Ok(crate::dsp::sha256::hmac_sha256_hex(key, message)))
}

#[pyfunction]
fn diagnostics_sanitize_setup_result<'py>(
    py: Python<'py>,
    result: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    catch_panic(|| {
        let json_val = match py_to_json_lenient(result) {
            Ok(v) => v,
            Err(_) => return Ok(py.None().into_bound(py)),
        };
        match diagnostics_export::sanitize_setup_result(&json_val) {
            Some(clean) => json_to_py(py, &clean),
            None => Ok(py.None().into_bound(py)),
        }
    })
}

#[pyfunction]
fn diagnostics_filename(app_version: &str, stamp_yyyymmdd_hhmmss: &str) -> PyResult<String> {
    catch_panic(|| {
        Ok(diagnostics_export::format_diagnostics_filename(
            app_version,
            stamp_yyyymmdd_hhmmss,
        ))
    })
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn diagnostics_build_snapshot<'py>(
    py: Python<'py>,
    app_version: &str,
    runtime_values: &Bound<'py, PyAny>,
    runtime_present: Vec<String>,
    runtime_valid: Vec<String>,
    config: &Bound<'py, PyAny>,
    processing_settings: &Bound<'py, PyAny>,
    input_device: &Bound<'py, PyAny>,
    output_device: &Bound<'py, PyAny>,
    processing_sample_rate_hz: &Bound<'py, PyAny>,
    output_sample_rate_hz: &Bound<'py, PyAny>,
    running: bool,
    setup_result: &Bound<'py, PyAny>,
    interface: &Bound<'py, PyAny>,
    generated_at_utc: &str,
    pseudonym_key: &[u8],
    system_info: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    catch_panic(|| {
        let rt_vals = py_to_json_lenient(runtime_values)?;
        let rt_obj = rt_vals.as_object().cloned().unwrap_or_else(JsonObject::new);
        let present: BTreeSet<String> = runtime_present.into_iter().collect();
        let valid: BTreeSet<String> = runtime_valid.into_iter().collect();

        let cfg_val = py_to_json_lenient(config)?;
        let cfg_obj = cfg_val.as_object().cloned().unwrap_or_else(JsonObject::new);

        let proc_val = py_to_json_lenient(processing_settings)?;
        let proc_obj = proc_val
            .as_object()
            .cloned()
            .unwrap_or_else(JsonObject::new);

        let inp_val = if input_device.is_none() {
            None
        } else {
            Some(py_to_json_lenient(input_device)?)
        };
        let out_val = if output_device.is_none() {
            None
        } else {
            Some(py_to_json_lenient(output_device)?)
        };
        let proc_rate = py_to_json_lenient(processing_sample_rate_hz)?;
        let out_rate = py_to_json_lenient(output_sample_rate_hz)?;

        let sr_val = if setup_result.is_none() {
            None
        } else {
            Some(py_to_json_lenient(setup_result)?)
        };
        let iface_val = if interface.is_none() {
            None
        } else {
            Some(py_to_json_lenient(interface)?)
        };
        let iface_obj = iface_val.as_ref().and_then(JsonValue::as_object);

        let sys_val = py_to_json_lenient(system_info)?;
        let sys_obj = sys_val.as_object().cloned().unwrap_or_else(JsonObject::new);

        let snapshot = diagnostics_export::build_diagnostics_snapshot(
            app_version,
            &rt_obj,
            &present,
            &valid,
            &cfg_obj,
            &proc_obj,
            inp_val.as_ref(),
            out_val.as_ref(),
            proc_rate,
            out_rate,
            running,
            sr_val.as_ref(),
            iface_obj,
            generated_at_utc,
            pseudonym_key,
            &sys_obj,
        )
        .map_err(PyValueError::new_err)?;

        json_to_py(py, &snapshot)
    })
}

#[pyfunction]
fn diagnostics_serialize_snapshot<'py>(
    py: Python<'py>,
    snapshot: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyBytes>> {
    catch_panic(|| {
        let json_val = py_to_json(snapshot)
            .map_err(|_| PyValueError::new_err("diagnostics snapshot is not finite JSON"))?;
        let bytes = diagnostics_export::serialize_diagnostics_snapshot(&json_val)
            .map_err(PyValueError::new_err)?;
        Ok(PyBytes::new(py, &bytes))
    })
}

#[pyfunction]
fn diagnostics_write_snapshot(
    _py: Python<'_>,
    path: &str,
    snapshot: &Bound<'_, PyAny>,
) -> PyResult<()> {
    catch_panic(|| {
        let json_val = py_to_json(snapshot)
            .map_err(|_| PyValueError::new_err("diagnostics snapshot is not finite JSON"))?;
        let bytes = diagnostics_export::serialize_diagnostics_snapshot(&json_val)
            .map_err(PyValueError::new_err)?;
        presets::write_file_atomic_native(Path::new(path), &bytes, true)
            .map_err(|e| PyOSError::new_err(e.to_string()))
    })
}

#[pyfunction]
fn diagnostics_allowlists<'py>(py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
    catch_panic(|| {
        let out = PyDict::new(py);
        let processing_fields = PyDict::new(py);
        for &(sec, fields) in diagnostics_export::PROCESSING_SECTIONS {
            processing_fields.set_item(sec, PyFrozenSet::new(py, fields.iter().copied())?)?;
        }
        out.set_item("processing_fields", processing_fields)?;

        let processing_enums = PyDict::new(py);
        processing_enums.set_item(
            ("rnnoise", "model"),
            PyFrozenSet::new(
                py,
                crate::dsp::noise_suppressor::NOISE_MODEL_IDS
                    .iter()
                    .copied(),
            )?,
        )?;
        out.set_item("processing_enums", processing_enums)?;

        out.set_item(
            "eq_band_fields",
            PyFrozenSet::new(py, diagnostics_export::EQ_BAND_FIELDS.iter().copied())?,
        )?;

        let runtime_enums = PyDict::new(py);
        for &(key, vals) in diagnostics_export::RUNTIME_ENUMS {
            runtime_enums.set_item(key, PyFrozenSet::new(py, vals.iter().copied())?)?;
        }
        out.set_item("runtime_enums", runtime_enums)?;
        Ok(out)
    })
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("PRESET_FORMAT_VERSION", presets::PRESET_FORMAT_VERSION)?;
    m.add("OLDEST_OPENED_VERSION", presets::OLDEST_OPENED_VERSION)?;
    m.add("LAST_CONVERTING_VERSION", presets::LAST_CONVERTING_VERSION)?;
    m.add("MAX_PRESET_FILE_BYTES", presets::MAX_PRESET_FILE_BYTES)?;
    m.add("CONFIG_SCHEMA_VERSION", app_config::CONFIG_SCHEMA_VERSION)?;
    m.add(
        "MIN_CONFIG_SCHEMA_VERSION",
        app_config::MIN_CONFIG_SCHEMA_VERSION,
    )?;
    m.add(
        "CALIBRATION_SCHEMA_VERSION",
        calibration::CALIBRATION_SCHEMA_VERSION,
    )?;
    m.add(
        "CALIBRATION_COMPATIBILITY",
        calibration::CALIBRATION_COMPATIBILITY,
    )?;
    m.add("DIAGNOSTICS_SCHEMA_NAME", diagnostics_export::SCHEMA_NAME)?;
    m.add(
        "DIAGNOSTICS_SCHEMA_VERSION",
        diagnostics_export::SCHEMA_VERSION,
    )?;
    m.add(
        "DIAGNOSTICS_MAX_SERIALIZED_BYTES",
        diagnostics_export::MAX_SERIALIZED_BYTES,
    )?;
    m.add(
        "DIAGNOSTICS_MIN_PSEUDONYM_KEY_BYTES",
        diagnostics_export::MIN_PSEUDONYM_KEY_BYTES,
    )?;

    m.add_function(wrap_pyfunction!(config_json_loads, m)?)?;
    m.add_function(wrap_pyfunction!(config_json_dumps, m)?)?;
    m.add_function(wrap_pyfunction!(config_version_tuple, m)?)?;
    m.add_function(wrap_pyfunction!(config_replace_file, m)?)?;
    m.add_function(wrap_pyfunction!(config_publish_exclusive, m)?)?;
    m.add_function(wrap_pyfunction!(config_write_atomic, m)?)?;
    m.add_function(wrap_pyfunction!(config_preserve_invalid_config, m)?)?;
    m.add_function(wrap_pyfunction!(config_normalize_device_identity, m)?)?;
    m.add_function(wrap_pyfunction!(config_device_identity_stable_dict, m)?)?;
    m.add_function(wrap_pyfunction!(config_build_device_route_key, m)?)?;
    m.add_function(wrap_pyfunction!(config_build_input_preference_key, m)?)?;
    m.add_function(wrap_pyfunction!(config_parse_latency_profile_key, m)?)?;
    m.add_function(wrap_pyfunction!(config_canonical_input_preference_key, m)?)?;
    m.add_function(wrap_pyfunction!(config_q_from_bandwidth_octaves, m)?)?;
    m.add_function(wrap_pyfunction!(config_validate_bool, m)?)?;
    m.add_function(wrap_pyfunction!(config_validate_range, m)?)?;
    m.add_function(wrap_pyfunction!(config_coerce_window_geometry, m)?)?;
    m.add_function(wrap_pyfunction!(config_validate_eq_band, m)?)?;
    m.add_function(wrap_pyfunction!(config_validate_eq_settings, m)?)?;
    m.add_function(wrap_pyfunction!(config_validate_latency_profile, m)?)?;
    m.add_function(wrap_pyfunction!(config_validate_preset_file_size, m)?)?;
    m.add_function(wrap_pyfunction!(config_sanitize_preset_stem, m)?)?;
    m.add_function(wrap_pyfunction!(config_validate_preset, m)?)?;
    m.add_function(wrap_pyfunction!(config_parse_preset_json, m)?)?;
    m.add_function(wrap_pyfunction!(config_serialize_preset_json, m)?)?;
    m.add_function(wrap_pyfunction!(config_resolve_preset_path, m)?)?;
    m.add_function(wrap_pyfunction!(config_normalize_app_config, m)?)?;
    m.add_function(wrap_pyfunction!(config_check_version, m)?)?;
    m.add_function(wrap_pyfunction!(calibration_fingerprint, m)?)?;
    m.add_function(wrap_pyfunction!(calibration_validate_result, m)?)?;
    m.add_function(wrap_pyfunction!(calibration_parse_results, m)?)?;
    m.add_function(wrap_pyfunction!(calibration_settings_parts, m)?)?;
    m.add_function(wrap_pyfunction!(parse_runtime_snapshot, m)?)?;
    m.add_function(wrap_pyfunction!(hmac_sha256_hex, m)?)?;
    m.add_function(wrap_pyfunction!(diagnostics_sanitize_setup_result, m)?)?;
    m.add_function(wrap_pyfunction!(diagnostics_filename, m)?)?;
    m.add_function(wrap_pyfunction!(diagnostics_build_snapshot, m)?)?;
    m.add_function(wrap_pyfunction!(diagnostics_serialize_snapshot, m)?)?;
    m.add_function(wrap_pyfunction!(diagnostics_write_snapshot, m)?)?;
    m.add_function(wrap_pyfunction!(diagnostics_allowlists, m)?)?;
    Ok(())
}
