//! Zero-NumPy Python array interop built on Python's PEP 3118 C buffer protocol
//! (`pyo3::buffer`) and stdlib `array.array`.
//!
//! Inputs accept any buffer-protocol object (`array.array`, `memoryview`, and
//! `numpy.ndarray` in dev/test environments, including strided/multi-dimensional
//! views) as well as plain Python sequences (`list`, `tuple`) and nested
//! sequences (such as `list[array.array('d')]` for 2D matrices).
//!
//! Outputs return stdlib `array.array('f')` / `array.array('d')` / `array.array('q')`
//! populated in one C `memcpy` via `frombytes`, `list[bool]` for boolean masks,
//! and `list[array.array('d')]` for 2D float64 matrices.

use pyo3::buffer::{ElementType, PyBuffer, PyUntypedBuffer};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{PyAny, PyBool, PyByteArray, PyBytes, PyDict, PyList, PyString, PyType};

const MAX_NESTING_DEPTH: usize = 32;

static ARRAY_TYPE: PyOnceLock<Py<PyType>> = PyOnceLock::new();

fn array_type<'py>(py: Python<'py>) -> PyResult<&'py Bound<'py, PyType>> {
    let ty = ARRAY_TYPE.get_or_try_init(py, || -> PyResult<Py<PyType>> {
        let module = py.import("array")?;
        let cls = module.getattr("array")?.cast_into::<PyType>()?;
        Ok(cls.unbind())
    })?;
    Ok(ty.bind(py))
}

fn new_typed_array<'py>(
    py: Python<'py>,
    typecode: &str,
    bytes: &[u8],
) -> PyResult<Bound<'py, PyAny>> {
    let cls = array_type(py)?;
    let arr = cls.call1((typecode,))?;
    if !bytes.is_empty() {
        // SAFETY: `bytes` is a valid immutable slice that outlives the temporary
        // `memoryview`; `array.frombytes` reads synchronously, and we release the
        // view before returning so no dangling pointer can escape.
        let mv_ptr = unsafe {
            pyo3::ffi::PyMemoryView_FromMemory(
                bytes.as_ptr() as *mut std::ffi::c_char,
                bytes.len() as pyo3::ffi::Py_ssize_t,
                pyo3::ffi::PyBUF_READ,
            )
        };
        if mv_ptr.is_null() {
            return Err(PyErr::fetch(py));
        }
        let mv = unsafe { Bound::from_owned_ptr(py, mv_ptr) };
        let res = arr.call_method1(pyo3::intern!(py, "frombytes"), (&mv,));
        let _ = mv.call_method0(pyo3::intern!(py, "release"));
        res?;
    }
    Ok(arr)
}

/// Convert a Rust `&[f32]` slice to Python `array.array('f')` in a single C `memcpy`.
pub(crate) fn to_py_f32_array<'py>(py: Python<'py>, data: &[f32]) -> PyResult<Bound<'py, PyAny>> {
    let byte_len = std::mem::size_of_val(data);
    let bytes = if byte_len == 0 {
        &[][..]
    } else {
        // SAFETY: `f32` has no uninitialized padding bytes and `data` is valid for `byte_len` bytes.
        unsafe { std::slice::from_raw_parts(data.as_ptr().cast::<u8>(), byte_len) }
    };
    new_typed_array(py, "f", bytes)
}

/// Convert a Rust `&[f64]` slice to Python `array.array('d')` in a single C `memcpy`.
pub(crate) fn to_py_f64_array<'py>(py: Python<'py>, data: &[f64]) -> PyResult<Bound<'py, PyAny>> {
    let byte_len = std::mem::size_of_val(data);
    let bytes = if byte_len == 0 {
        &[][..]
    } else {
        // SAFETY: `f64` has no uninitialized padding bytes and `data` is valid for `byte_len` bytes.
        unsafe { std::slice::from_raw_parts(data.as_ptr().cast::<u8>(), byte_len) }
    };
    new_typed_array(py, "d", bytes)
}

/// Convert a Rust `&[i64]` slice to Python `array.array('q')` (8-byte signed integer on
/// both Windows x64 and Linux x86_64) in a single C `memcpy`.
pub(crate) fn to_py_i64_array<'py>(py: Python<'py>, data: &[i64]) -> PyResult<Bound<'py, PyAny>> {
    let byte_len = std::mem::size_of_val(data);
    let bytes = if byte_len == 0 {
        &[][..]
    } else {
        // SAFETY: `i64` has no uninitialized padding bytes and `data` is valid for `byte_len` bytes.
        unsafe { std::slice::from_raw_parts(data.as_ptr().cast::<u8>(), byte_len) }
    };
    new_typed_array(py, "q", bytes)
}

/// Convert a Rust `&[isize]` slice to Python `array.array('q')` (signed 64-bit indices).
pub(crate) fn to_py_isize_array<'py>(
    py: Python<'py>,
    data: &[isize],
) -> PyResult<Bound<'py, PyAny>> {
    #[cfg(target_pointer_width = "64")]
    {
        let byte_len = std::mem::size_of_val(data);
        let bytes = if byte_len == 0 {
            &[][..]
        } else {
            // SAFETY: On 64-bit targets `isize` has identical size/layout to `i64`
            // with no padding bytes.
            unsafe { std::slice::from_raw_parts(data.as_ptr().cast::<u8>(), byte_len) }
        };
        new_typed_array(py, "q", bytes)
    }
    #[cfg(not(target_pointer_width = "64"))]
    {
        let wide: Vec<i64> = data.iter().map(|&v| v as i64).collect();
        to_py_i64_array(py, &wide)
    }
}

/// Convert a Rust `&[bool]` slice to Python `list[bool]`.
pub(crate) fn to_py_bool_list<'py>(py: Python<'py>, data: &[bool]) -> PyResult<Bound<'py, PyAny>> {
    Ok(PyList::new(py, data)?.into_any())
}

/// Convert row-major 2D `f64` data `(rows, cols)` to Python `list[array.array('d')]`.
pub(crate) fn to_py_f64_matrix<'py>(
    py: Python<'py>,
    rows: usize,
    cols: usize,
    data: &[f64],
) -> PyResult<Bound<'py, PyAny>> {
    let expected = rows
        .checked_mul(cols)
        .ok_or_else(|| PyValueError::new_err("matrix dimensions overflow"))?;
    if data.len() != expected {
        return Err(PyValueError::new_err(format!(
            "matrix data length {} does not match shape ({rows}, {cols})",
            data.len()
        )));
    }
    let py_rows = PyList::empty(py);
    for r in 0..rows {
        let row_slice = &data[r * cols..(r + 1) * cols];
        py_rows.append(to_py_f64_array(py, row_slice)?)?;
    }
    Ok(py_rows.into_any())
}

/// Read raw bytes of a 1-byte-per-element buffer (such as NumPy `bool_` format `"?"`)
/// in C-contiguous order via CPython's built-in `memoryview(value).tobytes('C')`.
fn copy_bool_buffer_bytes(py: Python<'_>, value: &Bound<'_, PyAny>) -> PyResult<Vec<u8>> {
    let mv = py
        .import("builtins")?
        .call_method1("memoryview", (value,))?;
    let bytes_obj = mv.call_method1("tobytes", ("C",))?;
    Ok(bytes_obj.cast::<PyBytes>()?.as_bytes().to_vec())
}

pub(crate) fn is_native_endian_format(fmt_bytes: &[u8]) -> bool {
    match fmt_bytes {
        [] => false,
        [b'<', ..] => cfg!(target_endian = "little"),
        [b'>' | b'!', ..] => cfg!(target_endian = "big"),
        _ => true,
    }
}

fn validate_numeric_buffer_format(
    fmt_bytes: &[u8],
    elem_type: ElementType,
    item_size: usize,
    ctx: &str,
) -> PyResult<()> {
    let supported = matches!(
        (elem_type, item_size),
        (ElementType::Float { bytes: 8 }, 8)
            | (ElementType::Float { bytes: 4 }, 4)
            | (ElementType::SignedInteger { bytes: 8 }, 8)
            | (ElementType::SignedInteger { bytes: 4 }, 4)
            | (ElementType::SignedInteger { bytes: 2 }, 2)
            | (ElementType::SignedInteger { bytes: 1 }, 1)
            | (ElementType::UnsignedInteger { bytes: 8 }, 8)
            | (ElementType::UnsignedInteger { bytes: 4 }, 4)
            | (ElementType::UnsignedInteger { bytes: 2 }, 2)
            | (ElementType::UnsignedInteger { bytes: 1 }, 1)
            | (ElementType::Bool, 1)
    );
    if !is_native_endian_format(fmt_bytes) || !supported {
        return Err(PyTypeError::new_err(format!(
            "unsupported buffer format {:?} (itemsize={item_size}){ctx}",
            String::from_utf8_lossy(fmt_bytes)
        )));
    }
    Ok(())
}

fn read_typed_buf_map<Src, Dst>(
    py: Python<'_>,
    untyped: PyUntypedBuffer,
    convert: impl Fn(Src) -> Dst,
) -> PyResult<Vec<Dst>>
where
    Src: pyo3::buffer::Element + Copy,
{
    let typed: PyBuffer<Src> = untyped.into_typed()?;
    Ok(typed.to_vec(py)?.into_iter().map(convert).collect())
}

fn try_read_buffer_as_f64(value: &Bound<'_, PyAny>) -> PyResult<Option<(Vec<usize>, Vec<f64>)>> {
    if value.is_instance_of::<PyBytes>() || value.is_instance_of::<PyByteArray>() {
        return Err(PyTypeError::new_err(
            "bytes/bytearray cannot be converted directly to a numeric array",
        ));
    }
    let Ok(untyped) = PyUntypedBuffer::get(value) else {
        return Ok(None);
    };
    let py = value.py();
    let shape = untyped.shape().to_vec();
    let fmt = untyped.format();
    let fmt_bytes = fmt.to_bytes();
    let elem_type = ElementType::from_format(fmt);
    let item_size = untyped.item_size();
    validate_numeric_buffer_format(fmt_bytes, elem_type, item_size, "")?;
    if untyped.item_count() == 0 {
        return Ok(Some((shape, Vec::new())));
    }

    let out = match (elem_type, item_size) {
        (ElementType::Float { bytes: 8 }, 8) => {
            let typed: PyBuffer<f64> = untyped.into_typed()?;
            typed.to_vec(py)?
        }
        (ElementType::Float { bytes: 4 }, 4) => {
            read_typed_buf_map::<f32, f64>(py, untyped, f64::from)?
        }
        (ElementType::SignedInteger { bytes: 8 }, 8) => {
            read_typed_buf_map(py, untyped, |v: i64| v as f64)?
        }
        (ElementType::SignedInteger { bytes: 4 }, 4) => {
            read_typed_buf_map::<i32, f64>(py, untyped, f64::from)?
        }
        (ElementType::SignedInteger { bytes: 2 }, 2) => {
            read_typed_buf_map::<i16, f64>(py, untyped, f64::from)?
        }
        (ElementType::SignedInteger { bytes: 1 }, 1) => {
            read_typed_buf_map::<i8, f64>(py, untyped, f64::from)?
        }
        (ElementType::UnsignedInteger { bytes: 8 }, 8) => {
            read_typed_buf_map(py, untyped, |v: u64| v as f64)?
        }
        (ElementType::UnsignedInteger { bytes: 4 }, 4) => {
            read_typed_buf_map::<u32, f64>(py, untyped, f64::from)?
        }
        (ElementType::UnsignedInteger { bytes: 2 }, 2) => {
            read_typed_buf_map::<u16, f64>(py, untyped, f64::from)?
        }
        (ElementType::UnsignedInteger { bytes: 1 }, 1) => {
            read_typed_buf_map::<u8, f64>(py, untyped, f64::from)?
        }
        (ElementType::Bool, 1) => {
            drop(untyped);
            let bytes = copy_bool_buffer_bytes(py, value)?;
            bytes
                .into_iter()
                .map(|b| if b != 0 { 1.0 } else { 0.0 })
                .collect()
        }
        _ => {
            return Err(PyTypeError::new_err(format!(
                "unsupported buffer format {:?} (itemsize={item_size})",
                String::from_utf8_lossy(fmt_bytes)
            )));
        }
    };
    Ok(Some((shape, out)))
}

fn try_read_buffer_as_f32(value: &Bound<'_, PyAny>) -> PyResult<Option<(Vec<usize>, Vec<f32>)>> {
    if value.is_instance_of::<PyBytes>() || value.is_instance_of::<PyByteArray>() {
        return Err(PyTypeError::new_err(
            "bytes/bytearray cannot be converted directly to a numeric array",
        ));
    }
    let Ok(untyped) = PyUntypedBuffer::get(value) else {
        return Ok(None);
    };
    let py = value.py();
    let shape = untyped.shape().to_vec();
    let fmt = untyped.format();
    let fmt_bytes = fmt.to_bytes();
    let elem_type = ElementType::from_format(fmt);
    let item_size = untyped.item_size();
    validate_numeric_buffer_format(fmt_bytes, elem_type, item_size, "")?;
    if untyped.item_count() == 0 {
        return Ok(Some((shape, Vec::new())));
    }

    let out = match (elem_type, item_size) {
        (ElementType::Float { bytes: 4 }, 4) => {
            let typed: PyBuffer<f32> = untyped.into_typed()?;
            typed.to_vec(py)?
        }
        (ElementType::Float { bytes: 8 }, 8) => read_typed_buf_map(py, untyped, |v: f64| v as f32)?,
        (ElementType::SignedInteger { bytes: 8 }, 8) => {
            read_typed_buf_map(py, untyped, |v: i64| v as f32)?
        }
        (ElementType::SignedInteger { bytes: 4 }, 4) => {
            read_typed_buf_map(py, untyped, |v: i32| v as f32)?
        }
        (ElementType::SignedInteger { bytes: 2 }, 2) => {
            read_typed_buf_map::<i16, f32>(py, untyped, f32::from)?
        }
        (ElementType::SignedInteger { bytes: 1 }, 1) => {
            read_typed_buf_map::<i8, f32>(py, untyped, f32::from)?
        }
        (ElementType::UnsignedInteger { bytes: 8 }, 8) => {
            read_typed_buf_map(py, untyped, |v: u64| v as f32)?
        }
        (ElementType::UnsignedInteger { bytes: 4 }, 4) => {
            read_typed_buf_map(py, untyped, |v: u32| v as f32)?
        }
        (ElementType::UnsignedInteger { bytes: 2 }, 2) => {
            read_typed_buf_map::<u16, f32>(py, untyped, f32::from)?
        }
        (ElementType::UnsignedInteger { bytes: 1 }, 1) => {
            read_typed_buf_map::<u8, f32>(py, untyped, f32::from)?
        }
        (ElementType::Bool, 1) => {
            drop(untyped);
            let bytes = copy_bool_buffer_bytes(py, value)?;
            bytes
                .into_iter()
                .map(|b| if b != 0 { 1.0 } else { 0.0 })
                .collect()
        }
        _ => {
            return Err(PyTypeError::new_err(format!(
                "unsupported buffer format {:?} (itemsize={item_size})",
                String::from_utf8_lossy(fmt_bytes)
            )));
        }
    };
    Ok(Some((shape, out)))
}

fn try_read_buffer_as_i64(value: &Bound<'_, PyAny>) -> PyResult<Option<(Vec<usize>, Vec<i64>)>> {
    if value.is_instance_of::<PyBytes>() || value.is_instance_of::<PyByteArray>() {
        return Err(PyTypeError::new_err(
            "bytes/bytearray cannot be converted directly to an integer array",
        ));
    }
    let Ok(untyped) = PyUntypedBuffer::get(value) else {
        return Ok(None);
    };
    let py = value.py();
    let shape = untyped.shape().to_vec();
    let fmt = untyped.format();
    let fmt_bytes = fmt.to_bytes();
    let elem_type = ElementType::from_format(fmt);
    let item_size = untyped.item_size();
    validate_numeric_buffer_format(fmt_bytes, elem_type, item_size, " for i64 extraction")?;
    if untyped.item_count() == 0 {
        return Ok(Some((shape, Vec::new())));
    }

    let out = match (elem_type, item_size) {
        (ElementType::SignedInteger { bytes: 8 }, 8) => {
            let typed: PyBuffer<i64> = untyped.into_typed()?;
            typed.to_vec(py)?
        }
        (ElementType::SignedInteger { bytes: 4 }, 4) => {
            let typed: PyBuffer<i32> = untyped.into_typed()?;
            typed.to_vec(py)?.into_iter().map(i64::from).collect()
        }
        (ElementType::SignedInteger { bytes: 2 }, 2) => {
            let typed: PyBuffer<i16> = untyped.into_typed()?;
            typed.to_vec(py)?.into_iter().map(i64::from).collect()
        }
        (ElementType::SignedInteger { bytes: 1 }, 1) => {
            let typed: PyBuffer<i8> = untyped.into_typed()?;
            typed.to_vec(py)?.into_iter().map(i64::from).collect()
        }
        (ElementType::UnsignedInteger { bytes: 8 }, 8) => {
            let typed: PyBuffer<u64> = untyped.into_typed()?;
            typed.to_vec(py)?.into_iter().map(|v| v as i64).collect()
        }
        (ElementType::UnsignedInteger { bytes: 4 }, 4) => {
            let typed: PyBuffer<u32> = untyped.into_typed()?;
            typed.to_vec(py)?.into_iter().map(i64::from).collect()
        }
        (ElementType::UnsignedInteger { bytes: 2 }, 2) => {
            let typed: PyBuffer<u16> = untyped.into_typed()?;
            typed.to_vec(py)?.into_iter().map(i64::from).collect()
        }
        (ElementType::UnsignedInteger { bytes: 1 }, 1) => {
            let typed: PyBuffer<u8> = untyped.into_typed()?;
            typed.to_vec(py)?.into_iter().map(i64::from).collect()
        }
        (ElementType::Bool, 1) => {
            drop(untyped);
            let bytes = copy_bool_buffer_bytes(py, value)?;
            bytes
                .into_iter()
                .map(|b| if b != 0 { 1 } else { 0 })
                .collect()
        }
        (ElementType::Float { bytes: 8 }, 8) => {
            let typed: PyBuffer<f64> = untyped.into_typed()?;
            typed.to_vec(py)?.into_iter().map(|v| v as i64).collect()
        }
        (ElementType::Float { bytes: 4 }, 4) => {
            let typed: PyBuffer<f32> = untyped.into_typed()?;
            typed.to_vec(py)?.into_iter().map(|v| v as i64).collect()
        }
        _ => {
            return Err(PyTypeError::new_err(format!(
                "unsupported buffer format {:?} for i64 extraction",
                String::from_utf8_lossy(fmt.to_bytes())
            )));
        }
    };
    Ok(Some((shape, out)))
}

fn try_read_buffer_as_bool(value: &Bound<'_, PyAny>) -> PyResult<Option<(Vec<usize>, Vec<bool>)>> {
    if value.is_instance_of::<PyBytes>() || value.is_instance_of::<PyByteArray>() {
        return Err(PyTypeError::new_err(
            "bytes/bytearray cannot be converted directly to a boolean array",
        ));
    }
    let Ok(untyped) = PyUntypedBuffer::get(value) else {
        return Ok(None);
    };
    let py = value.py();
    let shape = untyped.shape().to_vec();
    let fmt = untyped.format();
    let fmt_bytes = fmt.to_bytes();
    let elem_type = ElementType::from_format(fmt);
    let item_size = untyped.item_size();
    validate_numeric_buffer_format(fmt_bytes, elem_type, item_size, " for bool extraction")?;
    if untyped.item_count() == 0 {
        return Ok(Some((shape, Vec::new())));
    }

    if elem_type == ElementType::Bool && item_size == 1 {
        drop(untyped);
        let bytes = copy_bool_buffer_bytes(py, value)?;
        return Ok(Some((shape, bytes.into_iter().map(|b| b != 0).collect())));
    }
    drop(untyped);
    let Some((shape, vals)) = try_read_buffer_as_f64(value)? else {
        return Ok(None);
    };
    Ok(Some((shape, vals.into_iter().map(|v| v != 0.0).collect())))
}

fn reject_non_array_object(value: &Bound<'_, PyAny>) -> PyResult<()> {
    if value.is_instance_of::<PyString>()
        || value.is_instance_of::<PyBytes>()
        || value.is_instance_of::<PyByteArray>()
        || value.is_instance_of::<PyDict>()
    {
        return Err(PyTypeError::new_err(format!(
            "cannot interpret {} as a numeric array",
            value.get_type().name()?
        )));
    }
    Ok(())
}

fn extract_scalar_f64(value: &Bound<'_, PyAny>) -> Option<f64> {
    if value.is_instance_of::<PyBool>() {
        return value
            .extract::<bool>()
            .ok()
            .map(|b| if b { 1.0 } else { 0.0 });
    }
    value.extract::<f64>().ok()
}

fn extract_scalar_i64(value: &Bound<'_, PyAny>) -> Option<i64> {
    if value.is_instance_of::<PyBool>() {
        return value.extract::<bool>().ok().map(|b| if b { 1 } else { 0 });
    }
    if let Ok(v) = value.extract::<i64>() {
        return Some(v);
    }
    value.extract::<f64>().ok().map(|v| v as i64)
}

/// Extract any buffer, nested sequence, or scalar as `(shape, flat_f64_values)` in C order.
pub(crate) fn flattened_f64(value: &Bound<'_, PyAny>) -> PyResult<(Vec<usize>, Vec<f64>)> {
    flattened_f64_depth(value, 0)
}

fn flattened_f64_depth(value: &Bound<'_, PyAny>, depth: usize) -> PyResult<(Vec<usize>, Vec<f64>)> {
    if depth > MAX_NESTING_DEPTH {
        return Err(PyValueError::new_err(
            "sequence nesting depth exceeds limit",
        ));
    }
    reject_non_array_object(value)?;
    if let Some(pair) = try_read_buffer_as_f64(value)? {
        return Ok(pair);
    }
    if let Some(scalar) = extract_scalar_f64(value) {
        return Ok((Vec::new(), vec![scalar]));
    }
    let iter = value.try_iter()?;
    let mut items = Vec::new();
    for elem in iter {
        items.push(elem?);
    }
    if items.is_empty() {
        return Ok((vec![0], Vec::new()));
    }
    let mut child_shape: Option<Vec<usize>> = None;
    let mut flat = Vec::new();
    for item in &items {
        let (sub_shape, sub_vals) = flattened_f64_depth(item, depth + 1)?;
        match &child_shape {
            None => {
                flat.reserve(items.len().saturating_mul(sub_vals.len()));
                child_shape = Some(sub_shape);
            }
            Some(expected) if expected != &sub_shape => {
                return Err(PyValueError::new_err(
                    "setting an array element with a sequence: inhomogeneous shape",
                ));
            }
            Some(_) => {}
        }
        flat.extend(sub_vals);
    }
    let mut shape = Vec::with_capacity(1 + child_shape.as_ref().map_or(0, Vec::len));
    shape.push(items.len());
    if let Some(cs) = child_shape {
        shape.extend(cs);
    }
    Ok((shape, flat))
}

/// Extract any buffer, nested sequence, or scalar as `(shape, flat_f32_values)` in C order.
pub(crate) fn flattened_f32(value: &Bound<'_, PyAny>) -> PyResult<(Vec<usize>, Vec<f32>)> {
    reject_non_array_object(value)?;
    if let Some(pair) = try_read_buffer_as_f32(value)? {
        return Ok(pair);
    }
    let (shape, vals) = flattened_f64_depth(value, 0)?;
    Ok((shape, vals.into_iter().map(|v| v as f32).collect()))
}

/// Extract any buffer, nested sequence, or scalar as `(shape, flat_i64_values)` in C order.
pub(crate) fn flattened_i64(value: &Bound<'_, PyAny>) -> PyResult<(Vec<usize>, Vec<i64>)> {
    flattened_i64_depth(value, 0)
}

fn flattened_i64_depth(value: &Bound<'_, PyAny>, depth: usize) -> PyResult<(Vec<usize>, Vec<i64>)> {
    if depth > MAX_NESTING_DEPTH {
        return Err(PyValueError::new_err(
            "sequence nesting depth exceeds limit",
        ));
    }
    reject_non_array_object(value)?;
    if let Some(pair) = try_read_buffer_as_i64(value)? {
        return Ok(pair);
    }
    if let Some(scalar) = extract_scalar_i64(value) {
        return Ok((Vec::new(), vec![scalar]));
    }
    let iter = value.try_iter()?;
    let mut items = Vec::new();
    for elem in iter {
        items.push(elem?);
    }
    if items.is_empty() {
        return Ok((vec![0], Vec::new()));
    }
    let mut child_shape: Option<Vec<usize>> = None;
    let mut flat = Vec::new();
    for item in &items {
        let (sub_shape, sub_vals) = flattened_i64_depth(item, depth + 1)?;
        match &child_shape {
            None => {
                flat.reserve(items.len().saturating_mul(sub_vals.len()));
                child_shape = Some(sub_shape);
            }
            Some(expected) if expected != &sub_shape => {
                return Err(PyValueError::new_err(
                    "setting an array element with a sequence: inhomogeneous shape",
                ));
            }
            Some(_) => {}
        }
        flat.extend(sub_vals);
    }
    let mut shape = Vec::with_capacity(1 + child_shape.as_ref().map_or(0, Vec::len));
    shape.push(items.len());
    if let Some(cs) = child_shape {
        shape.extend(cs);
    }
    Ok((shape, flat))
}

/// Extract any buffer, nested sequence, or scalar as `(shape, flat_bool_values)` in C order.
pub(crate) fn flattened_bool(value: &Bound<'_, PyAny>) -> PyResult<(Vec<usize>, Vec<bool>)> {
    flattened_bool_depth(value, 0)
}

fn flattened_bool_depth(
    value: &Bound<'_, PyAny>,
    depth: usize,
) -> PyResult<(Vec<usize>, Vec<bool>)> {
    if depth > MAX_NESTING_DEPTH {
        return Err(PyValueError::new_err(
            "sequence nesting depth exceeds limit",
        ));
    }
    reject_non_array_object(value)?;
    if let Some(pair) = try_read_buffer_as_bool(value)? {
        return Ok(pair);
    }
    if value.is_instance_of::<PyBool>() {
        return Ok((Vec::new(), vec![value.extract::<bool>()?]));
    }
    if let Ok(v) = value.extract::<f64>() {
        return Ok((Vec::new(), vec![v != 0.0]));
    }
    let iter = value.try_iter()?;
    let mut items = Vec::new();
    for elem in iter {
        items.push(elem?);
    }
    if items.is_empty() {
        return Ok((vec![0], Vec::new()));
    }
    let mut child_shape: Option<Vec<usize>> = None;
    let mut flat = Vec::new();
    for item in &items {
        let (sub_shape, sub_vals) = flattened_bool_depth(item, depth + 1)?;
        match &child_shape {
            None => {
                flat.reserve(items.len().saturating_mul(sub_vals.len()));
                child_shape = Some(sub_shape);
            }
            Some(expected) if expected != &sub_shape => {
                return Err(PyValueError::new_err(
                    "setting an array element with a sequence: inhomogeneous shape",
                ));
            }
            Some(_) => {}
        }
        flat.extend(sub_vals);
    }
    let mut shape = Vec::with_capacity(1 + child_shape.as_ref().map_or(0, Vec::len));
    shape.push(items.len());
    if let Some(cs) = child_shape {
        shape.extend(cs);
    }
    Ok((shape, flat))
}

/// Strictly require a 1D `f64` array or sequence.
pub(crate) fn vec_f64_1d(value: &Bound<'_, PyAny>, what: &str) -> PyResult<Vec<f64>> {
    let (shape, values) = flattened_f64(value)?;
    if shape.len() != 1 {
        return Err(PyValueError::new_err(format!(
            "{what} must be one-dimensional"
        )));
    }
    Ok(values)
}

/// Strictly require a 1D `f32` array or sequence.
pub(crate) fn vec_f32_1d(value: &Bound<'_, PyAny>, what: &str) -> PyResult<Vec<f32>> {
    let (shape, values) = flattened_f32(value)?;
    if shape.len() != 1 {
        return Err(PyValueError::new_err(format!(
            "{what} must be one-dimensional"
        )));
    }
    Ok(values)
}

/// Strictly require a 1D `i64` array or sequence.
pub(crate) fn vec_i64_1d(value: &Bound<'_, PyAny>, what: &str) -> PyResult<Vec<i64>> {
    let (shape, values) = flattened_i64(value)?;
    if shape.len() != 1 {
        return Err(PyValueError::new_err(format!(
            "{what} must be one-dimensional"
        )));
    }
    Ok(values)
}

/// Strictly require a 1D `bool` array or sequence.
#[cfg(test)]
pub(crate) fn vec_bool_1d(value: &Bound<'_, PyAny>, what: &str) -> PyResult<Vec<bool>> {
    let (shape, values) = flattened_bool(value)?;
    if shape.len() != 1 {
        return Err(PyValueError::new_err(format!(
            "{what} must be one-dimensional"
        )));
    }
    Ok(values)
}

/// Extract any buffer, sequence, or scalar as flat `Vec<f32>` (like `np.asarray(..., dtype=np.float32).ravel()`).
pub(crate) fn extract_f32_flat(value: &Bound<'_, PyAny>) -> PyResult<Vec<f32>> {
    let (_, values) = flattened_f32(value)?;
    Ok(values)
}

/// Extract any buffer, sequence, or scalar as flat `Vec<f64>` (like `np.asarray(..., dtype=np.float64).ravel()`).
pub(crate) fn extract_f64_flat(value: &Bound<'_, PyAny>) -> PyResult<Vec<f64>> {
    let (_, values) = flattened_f64(value)?;
    Ok(values)
}

/// Extract any buffer, sequence, or scalar as flat `Vec<i64>`.
pub(crate) fn extract_i64_flat(value: &Bound<'_, PyAny>) -> PyResult<Vec<i64>> {
    let (_, values) = flattened_i64(value)?;
    Ok(values)
}

/// Extract any buffer, sequence, or scalar as flat `Vec<bool>`.
pub(crate) fn extract_bool_flat(value: &Bound<'_, PyAny>) -> PyResult<Vec<bool>> {
    let (_, values) = flattened_bool(value)?;
    Ok(values)
}

/// Extract a 2D `f64` matrix `(rows, cols, row_major_data)` from a 2D buffer
/// (e.g. NumPy 2D ndarray) or a sequence of 1D sequences/arrays (e.g. `list[array.array('d')]`).
/// An empty outer sequence `[]` returns `(0, 0, Vec::new())`.
pub(crate) fn extract_f64_2d(
    value: &Bound<'_, PyAny>,
    what: &str,
) -> PyResult<(usize, usize, Vec<f64>)> {
    let (shape, values) = flattened_f64(value)?;
    match shape.as_slice() {
        [rows, cols] => Ok((*rows, *cols, values)),
        [0] => Ok((0, 0, Vec::new())),
        _ => Err(PyValueError::new_err(format!(
            "{what} must be two-dimensional"
        ))),
    }
}

/// Extract a 1D `f32` audio array, accepting 1D buffers or sequences and rejecting
/// 0D/multi-dimensional inputs unless empty.
pub(crate) fn extract_audio_f32(value: &Bound<'_, PyAny>, what: &str) -> PyResult<Vec<f32>> {
    vec_f32_1d(value, what)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_f32_f64_i64_bool_and_2d_matrix() {
        Python::initialize();
        Python::attach(|py| {
            let f32_in = [1.25_f32, -0.5, 0.0, 42.0];
            let py_f32 = to_py_f32_array(py, &f32_in).unwrap();
            assert_eq!(vec_f32_1d(&py_f32, "f32").unwrap(), f32_in);
            assert_eq!(
                vec_f64_1d(&py_f32, "f32_as_f64").unwrap(),
                vec![1.25_f64, -0.5, 0.0, 42.0]
            );

            let f64_in = [0.1_f64, -2.5, 1e-9];
            let py_f64 = to_py_f64_array(py, &f64_in).unwrap();
            assert_eq!(vec_f64_1d(&py_f64, "f64").unwrap(), f64_in);

            let i64_in = [-10_i64, 0, 48_000, 1_000_000_000_000];
            let py_i64 = to_py_i64_array(py, &i64_in).unwrap();
            assert_eq!(vec_i64_1d(&py_i64, "i64").unwrap(), i64_in);

            let bool_in = [true, false, true, true];
            let py_bool = to_py_bool_list(py, &bool_in).unwrap();
            assert_eq!(vec_bool_1d(&py_bool, "bool").unwrap(), bool_in);

            let mat_data = [1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0];
            let py_mat = to_py_f64_matrix(py, 2, 3, &mat_data).unwrap();
            let (rows, cols, out) = extract_f64_2d(&py_mat, "mat").unwrap();
            assert_eq!((rows, cols), (2, 3));
            assert_eq!(out, mat_data);

            // Empty arrays
            let py_empty = to_py_f32_array(py, &[]).unwrap();
            assert!(vec_f32_1d(&py_empty, "empty").unwrap().is_empty());
            let py_empty_mat = to_py_f64_matrix(py, 0, 3, &[]).unwrap();
            assert_eq!(
                extract_f64_2d(&py_empty_mat, "empty_mat").unwrap(),
                (0, 0, vec![])
            );

            // Plain Python lists
            let list = PyList::new(py, [1.0_f64, 2.5, -3.0]).unwrap();
            assert_eq!(
                vec_f64_1d(list.as_any(), "list").unwrap(),
                vec![1.0, 2.5, -3.0]
            );
            assert_eq!(
                vec_f32_1d(list.as_any(), "list").unwrap(),
                vec![1.0_f32, 2.5, -3.0]
            );

            // Strings and bytes rejected
            let s = PyString::new(py, "hello");
            assert!(flattened_f64(s.as_any()).is_err());
            let b = PyBytes::new(py, b"abc");
            assert!(flattened_f64(b.as_any()).is_err());
        });
    }

    #[test]
    fn empty_unsupported_and_non_native_buffers_raise_type_error() {
        Python::initialize();
        Python::attach(|py| {
            // `array.array('w')` exports unsupported wide-char format `'w'` even when empty.
            let array_mod = py.import("array").unwrap();
            let empty_wchar = array_mod.call_method1("array", ("w",)).unwrap();
            for result in [
                flattened_f64(&empty_wchar).map(|_| ()),
                flattened_f32(&empty_wchar).map(|_| ()),
                flattened_i64(&empty_wchar).map(|_| ()),
                flattened_bool(&empty_wchar).map(|_| ()),
            ] {
                let err = result.expect_err("empty unsupported buffer must be rejected");
                assert!(err.is_instance_of::<PyTypeError>(py), "got {err}");
            }

            // Test non-native endian and unsupported object/struct/float16 empty buffers via
            // stdlib `ctypes` wrapped in `memoryview` (so `strides` is populated for PEP 3118).
            let builtins = py.import("builtins").unwrap();
            let ctypes_mod = py.import("ctypes").unwrap();
            let c_float = ctypes_mod.getattr("c_float").unwrap();
            let c_py_object = ctypes_mod.getattr("py_object").unwrap();
            let empty_object = c_py_object
                .call_method1("__mul__", (0,))
                .unwrap()
                .call0()
                .unwrap();
            let empty_object_mv = builtins
                .call_method1("memoryview", (empty_object,))
                .unwrap();
            let empty_f32_ctypes = c_float
                .call_method1("__mul__", (0,))
                .unwrap()
                .call0()
                .unwrap();
            let empty_f32_mv = builtins
                .call_method1("memoryview", (empty_f32_ctypes,))
                .unwrap();
            // Confirm `object` buffer (`format='<O'`) is rejected even when empty.
            for result in [
                flattened_f64(&empty_object_mv).map(|_| ()),
                flattened_f32(&empty_object_mv).map(|_| ()),
                flattened_i64(&empty_object_mv).map(|_| ()),
                flattened_bool(&empty_object_mv).map(|_| ()),
            ] {
                let err = result.expect_err("empty object buffer must be rejected");
                assert!(err.is_instance_of::<PyTypeError>(py), "got {err}");
            }
            // Confirm native empty float32 ctypes buffer succeeds with shape [0].
            assert_eq!(flattened_f32(&empty_f32_mv).unwrap(), (vec![0], vec![]));

            // Verify big-endian and complex format prefixes are rejected by our validator.
            for fmt in [
                b">c8".as_slice(),
                b">f".as_slice(),
                b">d".as_slice(),
                b"!f".as_slice(),
            ] {
                if cfg!(target_endian = "little") {
                    assert!(
                        !is_native_endian_format(fmt),
                        "expected non-native format {fmt:?} to be rejected"
                    );
                }
            }
            assert!(validate_numeric_buffer_format(b"O", ElementType::Unknown, 8, "").is_err());
            assert!(validate_numeric_buffer_format(b">c8", ElementType::Unknown, 8, "").is_err());
            assert!(
                validate_numeric_buffer_format(b"e", ElementType::Float { bytes: 2 }, 2, "")
                    .is_err()
            );
            assert!(
                validate_numeric_buffer_format(b"f", ElementType::Float { bytes: 4 }, 4, "")
                    .is_ok()
            );
        });
    }

    #[test]
    fn cyclic_lists_are_rejected_with_value_error() {
        Python::initialize();
        Python::attach(|py| {
            let cyclic = PyList::empty(py);
            cyclic.append(&cyclic).unwrap();
            for result in [
                flattened_f64(cyclic.as_any()).map(|_| ()),
                flattened_f32(cyclic.as_any()).map(|_| ()),
                flattened_i64(cyclic.as_any()).map(|_| ()),
                flattened_bool(cyclic.as_any()).map(|_| ()),
            ] {
                let err = result.expect_err("cyclic list must be rejected");
                assert!(err.is_instance_of::<PyValueError>(py), "got {err}");
            }
        });
    }
}
