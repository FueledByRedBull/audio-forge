//! Strict, zero-dependency RFC 8259 JSON parser and serializer.
//!
//! - Depth-bounded against deeply nested recursion DoS (e.g. PC-013).
//! - Strictly rejects non-standard constants (`NaN`, `Infinity`, `-Infinity`).
//! - Preserves unknown JSON object keys and insertion order for round-tripping.
//! - Matches Python's `json.dumps` formatting (including `.0` on floats and
//!   optional `sort_keys` / `indent` / `ensure_ascii`) so golden fixtures and
//!   hash fingerprints remain byte-for-byte identical.

use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{PyBool, PyDict, PyFloat, PyInt, PyList, PyString, PyTuple};

pub(crate) const MAX_JSON_DEPTH: usize = 128;

static MAPPING_ABC: PyOnceLock<Py<PyAny>> = PyOnceLock::new();

pub(crate) fn is_py_mapping(obj: &Bound<'_, PyAny>) -> PyResult<bool> {
    let py = obj.py();
    let abc = MAPPING_ABC.get_or_try_init(py, || -> PyResult<Py<PyAny>> {
        let cls = py.import("collections.abc")?.getattr("Mapping")?;
        Ok(cls.unbind())
    })?;
    obj.is_instance(abc.bind(py))
}

fn py_dict_key(k: &Bound<'_, PyAny>) -> PyResult<String> {
    if let Ok(s) = k.cast::<PyString>() {
        return s.extract::<String>();
    }
    if k.is_none() {
        return Ok("null".to_string());
    }
    if k.is_instance_of::<PyBool>() {
        return Ok(if k.extract::<bool>()? {
            "true"
        } else {
            "false"
        }
        .to_string());
    }
    if k.is_instance_of::<PyInt>() {
        return Ok(k.str()?.to_string());
    }
    if k.is_instance_of::<PyFloat>() {
        let f = k.extract::<f64>()?;
        return format_python_float(f)
            .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()));
    }
    Err(pyo3::exceptions::PyTypeError::new_err(format!(
        "keys must be str, int, float, bool or None, not {}",
        k.get_type().name()?
    )))
}

/// Insertion-ordered JSON object preserving unknown keys.
#[derive(Debug, Clone, PartialEq, Default)]
pub(crate) struct JsonObject {
    entries: Vec<(String, JsonValue)>,
}

impl JsonObject {
    pub(crate) fn new() -> Self {
        Self {
            entries: Vec::new(),
        }
    }

    pub(crate) fn with_capacity(capacity: usize) -> Self {
        Self {
            entries: Vec::with_capacity(capacity),
        }
    }

    pub(crate) fn len(&self) -> usize {
        self.entries.len()
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub(crate) fn contains_key(&self, key: &str) -> bool {
        self.entries.iter().any(|(k, _)| k == key)
    }

    pub(crate) fn get(&self, key: &str) -> Option<&JsonValue> {
        self.entries.iter().find(|(k, _)| k == key).map(|(_, v)| v)
    }

    pub(crate) fn insert(&mut self, key: impl Into<String>, value: JsonValue) {
        let key = key.into();
        if let Some((_, existing)) = self.entries.iter_mut().find(|(k, _)| k == &key) {
            *existing = value;
        } else {
            self.entries.push((key, value));
        }
    }

    /// Append a key/value pair when the caller guarantees `key` is not already present.
    pub(crate) fn insert_unchecked(&mut self, key: impl Into<String>, value: JsonValue) {
        self.entries.push((key.into(), value));
    }

    pub(crate) fn iter(&self) -> impl Iterator<Item = (&str, &JsonValue)> {
        self.entries.iter().map(|(k, v)| (k.as_str(), v))
    }

    pub(crate) fn keys(&self) -> impl Iterator<Item = &str> {
        self.entries.iter().map(|(k, _)| k.as_str())
    }
}

/// Strict RFC 8259 JSON value.
///
/// `BigInt` stores valid decimal integer literals that do not fit in `i64`
/// (e.g. `10**400`) so parsers do not lose the rest of a config file when one
/// field holds an oversized integer.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum JsonValue {
    Null,
    Bool(bool),
    Int(i64),
    BigInt(String),
    Float(f64),
    String(String),
    Array(Vec<JsonValue>),
    Object(JsonObject),
}

impl JsonValue {
    pub(crate) fn as_object(&self) -> Option<&JsonObject> {
        match self {
            Self::Object(obj) => Some(obj),
            _ => None,
        }
    }

    pub(crate) fn as_array(&self) -> Option<&[JsonValue]> {
        match self {
            Self::Array(arr) => Some(arr),
            _ => None,
        }
    }

    pub(crate) fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s.as_str()),
            _ => None,
        }
    }

    pub(crate) fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(b) => Some(*b),
            _ => None,
        }
    }

    pub(crate) fn as_i64(&self) -> Option<i64> {
        match self {
            Self::Int(n) => Some(*n),
            _ => None,
        }
    }

    pub(crate) fn as_f64(&self) -> Option<f64> {
        match self {
            Self::Int(n) => Some(*n as f64),
            Self::Float(f) if f.is_finite() => Some(*f),
            _ => None,
        }
    }

    pub(crate) fn is_null(&self) -> bool {
        matches!(self, Self::Null)
    }

    /// Format a Python-style `repr` for error messages.
    pub(crate) fn py_repr(&self) -> String {
        match self {
            Self::Null => "None".to_string(),
            Self::Bool(true) => "True".to_string(),
            Self::Bool(false) => "False".to_string(),
            Self::Int(n) => n.to_string(),
            Self::BigInt(s) => s.clone(),
            Self::Float(f) => format_python_float(*f).unwrap_or_else(|_| f.to_string()),
            Self::String(s) => {
                if s.contains('\'') && !s.contains('"') {
                    format!("\"{s}\"")
                } else {
                    let escaped = s.replace('\\', "\\\\").replace('\'', "\\'");
                    format!("'{escaped}'")
                }
            }
            Self::Array(arr) => {
                let inner: Vec<String> = arr.iter().map(Self::py_repr).collect();
                format!("[{}]", inner.join(", "))
            }
            Self::Object(obj) => {
                let inner: Vec<String> = obj
                    .iter()
                    .map(|(k, v)| {
                        format!("{}: {}", Self::String(k.to_string()).py_repr(), v.py_repr())
                    })
                    .collect();
                format!("{{{}}}", inner.join(", "))
            }
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct JsonError {
    pub(crate) message: String,
    pub(crate) pos: usize,
}

impl std::fmt::Display for JsonError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} (at byte {})", self.message, self.pos)
    }
}

impl std::error::Error for JsonError {}

/// Parse strict RFC 8259 JSON with a default depth limit of [`MAX_JSON_DEPTH`].
pub(crate) fn parse_json(input: &str) -> Result<JsonValue, JsonError> {
    parse_json_with_max_depth(input, MAX_JSON_DEPTH)
}

pub(crate) fn parse_json_with_max_depth(
    input: &str,
    max_depth: usize,
) -> Result<JsonValue, JsonError> {
    let mut parser = Parser {
        bytes: input.as_bytes(),
        input,
        pos: 0,
        max_depth,
    };
    parser.skip_ws();
    let value = parser.parse_value(0)?;
    parser.skip_ws();
    if parser.pos < parser.bytes.len() {
        return Err(parser.err("Extra data after JSON value"));
    }
    Ok(value)
}

struct Parser<'a> {
    bytes: &'a [u8],
    input: &'a str,
    pos: usize,
    max_depth: usize,
}

impl<'a> Parser<'a> {
    fn err(&self, message: impl Into<String>) -> JsonError {
        JsonError {
            message: message.into(),
            pos: self.pos,
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn skip_ws(&mut self) {
        while let Some(b) = self.peek() {
            if matches!(b, b' ' | b'\t' | b'\r' | b'\n') {
                self.pos += 1;
            } else {
                break;
            }
        }
    }

    fn expect_literal(&mut self, lit: &[u8]) -> Result<(), JsonError> {
        if self.bytes[self.pos..].starts_with(lit) {
            self.pos += lit.len();
            Ok(())
        } else {
            Err(self.err(format!(
                "Invalid JSON token starting at '{}'",
                self.input[self.pos..].chars().take(12).collect::<String>()
            )))
        }
    }

    fn parse_value(&mut self, depth: usize) -> Result<JsonValue, JsonError> {
        if depth > self.max_depth {
            return Err(self.err(format!(
                "JSON nesting depth exceeds maximum of {}",
                self.max_depth
            )));
        }
        let Some(b) = self.peek() else {
            return Err(self.err("Unexpected end of JSON input"));
        };
        match b {
            b'{' => self.parse_object(depth + 1),
            b'[' => self.parse_array(depth + 1),
            b'"' => self.parse_string().map(JsonValue::String),
            b't' => {
                self.expect_literal(b"true")?;
                Ok(JsonValue::Bool(true))
            }
            b'f' => {
                self.expect_literal(b"false")?;
                Ok(JsonValue::Bool(false))
            }
            b'n' => {
                self.expect_literal(b"null")?;
                Ok(JsonValue::Null)
            }
            b'-' | b'0'..=b'9' => {
                if self.bytes[self.pos..].starts_with(b"-Infinity") {
                    return Err(self.err("Invalid JSON constant: -Infinity"));
                }
                if self.bytes[self.pos..].starts_with(b"-NaN") {
                    return Err(self.err("Invalid JSON constant: -NaN"));
                }
                self.parse_number()
            }
            b'N' if self.bytes[self.pos..].starts_with(b"NaN") => {
                Err(self.err("Invalid JSON constant: NaN"))
            }
            b'I' if self.bytes[self.pos..].starts_with(b"Infinity") => {
                Err(self.err("Invalid JSON constant: Infinity"))
            }
            _ => Err(self.err(format!("Unexpected character '{}'", b as char))),
        }
    }

    fn parse_object(&mut self, depth: usize) -> Result<JsonValue, JsonError> {
        if depth > self.max_depth {
            return Err(self.err(format!(
                "JSON nesting depth exceeds maximum of {}",
                self.max_depth
            )));
        }
        self.pos += 1; // '{'
        self.skip_ws();
        let mut obj = JsonObject::new();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(JsonValue::Object(obj));
        }
        loop {
            self.skip_ws();
            if self.peek() != Some(b'"') {
                return Err(self.err("Expected string key in JSON object"));
            }
            let key = self.parse_string()?;
            self.skip_ws();
            if self.peek() != Some(b':') {
                return Err(self.err("Expected ':' after JSON object key"));
            }
            self.pos += 1;
            self.skip_ws();
            let value = self.parse_value(depth)?;
            obj.insert(key, value);
            self.skip_ws();
            match self.peek() {
                Some(b',') => {
                    self.pos += 1;
                }
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(JsonValue::Object(obj));
                }
                _ => return Err(self.err("Expected ',' or '}' in JSON object")),
            }
        }
    }

    fn parse_array(&mut self, depth: usize) -> Result<JsonValue, JsonError> {
        if depth > self.max_depth {
            return Err(self.err(format!(
                "JSON nesting depth exceeds maximum of {}",
                self.max_depth
            )));
        }
        self.pos += 1; // '['
        self.skip_ws();
        let mut arr = Vec::new();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(JsonValue::Array(arr));
        }
        loop {
            self.skip_ws();
            let value = self.parse_value(depth)?;
            arr.push(value);
            self.skip_ws();
            match self.peek() {
                Some(b',') => {
                    self.pos += 1;
                }
                Some(b']') => {
                    self.pos += 1;
                    return Ok(JsonValue::Array(arr));
                }
                _ => return Err(self.err("Expected ',' or ']' in JSON array")),
            }
        }
    }

    fn parse_hex4(&mut self) -> Result<u16, JsonError> {
        if self.pos + 4 > self.bytes.len() {
            return Err(self.err("Incomplete \\uXXXX escape sequence"));
        }
        let hex = &self.bytes[self.pos..self.pos + 4];
        let mut val: u16 = 0;
        for &b in hex {
            let digit = match b {
                b'0'..=b'9' => (b - b'0') as u16,
                b'a'..=b'f' => (b - b'a' + 10) as u16,
                b'A'..=b'F' => (b - b'A' + 10) as u16,
                _ => return Err(self.err("Invalid hex digit in \\uXXXX escape")),
            };
            val = (val << 4) | digit;
        }
        self.pos += 4;
        Ok(val)
    }

    fn parse_string(&mut self) -> Result<String, JsonError> {
        self.pos += 1; // opening '"'
        let mut out = String::new();
        let mut chunk_start = self.pos;
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b == b'"' {
                out.push_str(&self.input[chunk_start..self.pos]);
                self.pos += 1;
                return Ok(out);
            }
            if b < 0x20 {
                return Err(self.err("Unescaped control character in JSON string"));
            }
            if b == b'\\' {
                out.push_str(&self.input[chunk_start..self.pos]);
                self.pos += 1;
                let Some(esc) = self.peek() else {
                    return Err(self.err("Unterminated escape sequence in JSON string"));
                };
                self.pos += 1;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'b' => out.push('\u{0008}'),
                    b'f' => out.push('\u{000C}'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'u' => {
                        let code = self.parse_hex4()?;
                        if (0xD800..=0xDBFF).contains(&code) {
                            if !self.bytes[self.pos..].starts_with(b"\\u") {
                                return Err(self.err("Unpaired high surrogate in JSON string"));
                            }
                            self.pos += 2;
                            let low = self.parse_hex4()?;
                            if !(0xDC00..=0xDFFF).contains(&low) {
                                return Err(self.err("Invalid low surrogate in JSON string"));
                            }
                            let scalar = 0x10000
                                + (((u32::from(code) - 0xD800) << 10) | (u32::from(low) - 0xDC00));
                            let ch = char::from_u32(scalar)
                                .ok_or_else(|| self.err("Invalid Unicode scalar value"))?;
                            out.push(ch);
                        } else if (0xDC00..=0xDFFF).contains(&code) {
                            return Err(self.err("Unpaired low surrogate in JSON string"));
                        } else {
                            let ch = char::from_u32(u32::from(code))
                                .ok_or_else(|| self.err("Invalid Unicode escape"))?;
                            out.push(ch);
                        }
                    }
                    _ => {
                        return Err(
                            self.err(format!("Invalid escape character '\\{}'", esc as char))
                        )
                    }
                }
                chunk_start = self.pos;
            } else {
                self.pos += 1;
            }
        }
        Err(self.err("Unterminated JSON string"))
    }

    fn parse_number(&mut self) -> Result<JsonValue, JsonError> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        match self.peek() {
            Some(b'0') => {
                self.pos += 1;
                if matches!(self.peek(), Some(b'0'..=b'9')) {
                    return Err(self.err("Leading zeros are not allowed in JSON numbers"));
                }
            }
            Some(b'1'..=b'9') => {
                self.pos += 1;
                while matches!(self.peek(), Some(b'0'..=b'9')) {
                    self.pos += 1;
                }
            }
            _ => return Err(self.err("Expected digit in JSON number")),
        }
        let mut is_float = false;
        if self.peek() == Some(b'.') {
            is_float = true;
            self.pos += 1;
            let frac_start = self.pos;
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
            if self.pos == frac_start {
                return Err(self.err("Expected digit after decimal point in JSON number"));
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            is_float = true;
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            let exp_start = self.pos;
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
            if self.pos == exp_start {
                return Err(self.err("Expected digit in JSON number exponent"));
            }
        }
        let token = &self.input[start..self.pos];
        if is_float {
            let parsed: f64 = token
                .parse()
                .map_err(|_| self.err(format!("Invalid floating-point number: {token}")))?;
            if !parsed.is_finite() {
                return Err(self.err(format!("Non-finite JSON number: {token}")));
            }
            Ok(JsonValue::Float(parsed))
        } else if let Ok(n) = token.parse::<i64>() {
            Ok(JsonValue::Int(n))
        } else {
            Ok(JsonValue::BigInt(token.to_string()))
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct SerializeOptions {
    pub(crate) indent: Option<usize>,
    pub(crate) sort_keys: bool,
    pub(crate) ensure_ascii: bool,
}

impl SerializeOptions {
    pub(crate) const PRETTY: Self = Self {
        indent: Some(2),
        sort_keys: false,
        ensure_ascii: true,
    };

    pub(crate) const PRETTY_SORTED: Self = Self {
        indent: Some(2),
        sort_keys: true,
        ensure_ascii: true,
    };

    pub(crate) const COMPACT_SORTED: Self = Self {
        indent: None,
        sort_keys: true,
        ensure_ascii: true,
    };
}

/// Serialize a [`JsonValue`] to strict RFC 8259 JSON, rejecting non-finite floats.
pub(crate) fn serialize_json(
    value: &JsonValue,
    options: SerializeOptions,
) -> Result<String, JsonError> {
    let mut out = String::with_capacity(256);
    write_value(value, options, 0, &mut out)?;
    Ok(out)
}

pub(crate) fn format_python_float(value: f64) -> Result<String, JsonError> {
    if !value.is_finite() {
        return Err(JsonError {
            message: format!("Out of range float values are not JSON compliant: {value}"),
            pos: 0,
        });
    }
    if value == 0.0 {
        return Ok(if value.is_sign_negative() {
            "-0.0".to_string()
        } else {
            "0.0".to_string()
        });
    }
    let abs = value.abs();
    // Python switches to scientific notation outside [1e-4, 1e16).
    if !(1e-4..1e16).contains(&abs) {
        let mut s = format!("{value:e}");
        // Rust produces `1e-5` / `1e300`; Python produces `1e-05` / `1e+300`.
        if let Some(idx) = s.find('e') {
            let (mantissa, exp_part) = s.split_at(idx);
            let exp_str = &exp_part[1..];
            let (sign, digits) = if let Some(rest) = exp_str.strip_prefix('-') {
                ('-', rest)
            } else if let Some(rest) = exp_str.strip_prefix('+') {
                ('+', rest)
            } else {
                ('+', exp_str)
            };
            let padded = if digits.len() == 1 {
                format!("0{digits}")
            } else {
                digits.to_string()
            };
            s = format!("{mantissa}e{sign}{padded}");
        }
        return Ok(s);
    }
    let mut s = format!("{value}");
    if !s.contains('.') && !s.contains('e') && !s.contains('E') {
        s.push_str(".0");
    }
    Ok(s)
}

fn write_escaped_string(s: &str, ensure_ascii: bool, out: &mut String) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{0008}' => out.push_str("\\b"),
            '\u{000C}' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                out.push_str(&format!("\\u{:04x}", c as u32));
            }
            c if ensure_ascii && (!c.is_ascii() || c == '\u{007f}') => {
                let mut buf = [0_u16; 2];
                let units = c.encode_utf16(&mut buf);
                for unit in units {
                    out.push_str(&format!("\\u{unit:04x}"));
                }
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

fn write_indent(depth: usize, indent: usize, out: &mut String) {
    for _ in 0..(depth * indent) {
        out.push(' ');
    }
}

fn write_value(
    value: &JsonValue,
    options: SerializeOptions,
    depth: usize,
    out: &mut String,
) -> Result<(), JsonError> {
    if depth > MAX_JSON_DEPTH {
        return Err(JsonError {
            message: format!("JSON serialization depth exceeds maximum of {MAX_JSON_DEPTH}"),
            pos: 0,
        });
    }
    match value {
        JsonValue::Null => out.push_str("null"),
        JsonValue::Bool(true) => out.push_str("true"),
        JsonValue::Bool(false) => out.push_str("false"),
        JsonValue::Int(n) => out.push_str(&n.to_string()),
        JsonValue::BigInt(s) => out.push_str(s),
        JsonValue::Float(f) => out.push_str(&format_python_float(*f)?),
        JsonValue::String(s) => write_escaped_string(s, options.ensure_ascii, out),
        JsonValue::Array(arr) => {
            if arr.is_empty() {
                out.push_str("[]");
                return Ok(());
            }
            out.push('[');
            if let Some(indent) = options.indent {
                for (i, item) in arr.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    out.push('\n');
                    write_indent(depth + 1, indent, out);
                    write_value(item, options, depth + 1, out)?;
                }
                out.push('\n');
                write_indent(depth, indent, out);
            } else {
                for (i, item) in arr.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    write_value(item, options, depth + 1, out)?;
                }
            }
            out.push(']');
        }
        JsonValue::Object(obj) => {
            if obj.is_empty() {
                out.push_str("{}");
                return Ok(());
            }
            out.push('{');
            let mut entries: Vec<(&str, &JsonValue)> = obj.iter().collect();
            if options.sort_keys {
                entries.sort_by_key(|(k, _)| *k);
            }
            if let Some(indent) = options.indent {
                for (i, (key, val)) in entries.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    out.push('\n');
                    write_indent(depth + 1, indent, out);
                    write_escaped_string(key, options.ensure_ascii, out);
                    out.push_str(": ");
                    write_value(val, options, depth + 1, out)?;
                }
                out.push('\n');
                write_indent(depth, indent, out);
            } else {
                for (i, (key, val)) in entries.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    write_escaped_string(key, options.ensure_ascii, out);
                    out.push(':');
                    write_value(val, options, depth + 1, out)?;
                }
            }
            out.push('}');
        }
    }
    Ok(())
}

/// Convert a Python object into a [`JsonValue`] with strict cycle/depth guards.
pub(crate) fn py_to_json(obj: &Bound<'_, PyAny>) -> PyResult<JsonValue> {
    py_to_json_depth(obj, 0)
}

fn py_to_json_depth(obj: &Bound<'_, PyAny>, depth: usize) -> PyResult<JsonValue> {
    if depth > MAX_JSON_DEPTH {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "JSON nesting depth exceeds maximum of {MAX_JSON_DEPTH}"
        )));
    }
    if obj.is_none() {
        return Ok(JsonValue::Null);
    }
    if obj.is_instance_of::<PyBool>() {
        return Ok(JsonValue::Bool(obj.extract::<bool>()?));
    }
    if obj.is_instance_of::<PyInt>() {
        if let Ok(n) = obj.extract::<i64>() {
            return Ok(JsonValue::Int(n));
        }
        let text = obj.str()?.to_string();
        return Ok(JsonValue::BigInt(text));
    }
    if obj.is_instance_of::<PyFloat>() {
        let f = obj.extract::<f64>()?;
        if !f.is_finite() {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "Out of range float values are not JSON compliant: {f}"
            )));
        }
        return Ok(JsonValue::Float(f));
    }
    if obj.is_instance_of::<PyString>() {
        return Ok(JsonValue::String(obj.extract::<String>()?));
    }
    if obj.is_instance_of::<PyList>() || obj.is_instance_of::<PyTuple>() {
        let mut items = Vec::new();
        for item in obj.try_iter()? {
            items.push(py_to_json_depth(&item?, depth + 1)?);
        }
        return Ok(JsonValue::Array(items));
    }
    if let Ok(dict) = obj.cast::<PyDict>() {
        let mut out = JsonObject::with_capacity(dict.len());
        for (k, v) in dict.iter() {
            let key = py_dict_key(&k)?;
            out.insert(key, py_to_json_depth(&v, depth + 1)?);
        }
        return Ok(JsonValue::Object(out));
    }
    if is_py_mapping(obj)? {
        let mut out = JsonObject::new();
        for item in obj.call_method0("items")?.try_iter()? {
            let pair = item?;
            let k = pair.get_item(0)?;
            let v = pair.get_item(1)?;
            let key = py_dict_key(&k)?;
            out.insert(key, py_to_json_depth(&v, depth + 1)?);
        }
        return Ok(JsonValue::Object(out));
    }
    Err(pyo3::exceptions::PyTypeError::new_err(format!(
        "Object of type {} is not JSON serializable",
        obj.get_type().name()?
    )))
}

/// Convert a [`JsonValue`] back into native Python objects.
pub(crate) fn json_to_py<'py>(py: Python<'py>, value: &JsonValue) -> PyResult<Bound<'py, PyAny>> {
    match value {
        JsonValue::Null => Ok(py.None().into_bound(py)),
        JsonValue::Bool(b) => Ok((*b).into_pyobject(py)?.to_owned().into_any()),
        JsonValue::Int(n) => Ok((*n).into_pyobject(py)?.into_any()),
        JsonValue::BigInt(s) => Ok(py.get_type::<PyInt>().call1((s.as_str(),))?),
        JsonValue::Float(f) => Ok((*f).into_pyobject(py)?.into_any()),
        JsonValue::String(s) => Ok(PyString::new(py, s).into_any()),
        JsonValue::Array(arr) => {
            let list = PyList::empty(py);
            for item in arr {
                list.append(json_to_py(py, item)?)?;
            }
            Ok(list.into_any())
        }
        JsonValue::Object(obj) => {
            let dict = PyDict::new(py);
            for (k, v) in obj.iter() {
                dict.set_item(k, json_to_py(py, v)?)?;
            }
            Ok(dict.into_any())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_and_serializes_round_trip_preserving_unknown_keys() {
        let input = r#"{"b": 1, "future_key": {"nested": [true, null, "hi"]}, "a": 2.0}"#;
        let parsed = parse_json(input).expect("valid json");
        assert!(parsed.as_object().unwrap().contains_key("future_key"));
        let compact = serialize_json(&parsed, SerializeOptions::COMPACT_SORTED).unwrap();
        assert_eq!(
            compact,
            r#"{"a":2.0,"b":1,"future_key":{"nested":[true,null,"hi"]}}"#
        );
        let preserved = serialize_json(
            &parsed,
            SerializeOptions {
                indent: None,
                sort_keys: false,
                ensure_ascii: true,
            },
        )
        .unwrap();
        assert_eq!(
            preserved,
            r#"{"b":1,"future_key":{"nested":[true,null,"hi"]},"a":2.0}"#
        );
    }

    #[test]
    fn rejects_non_standard_constants_and_deep_nesting() {
        for bad in [
            "NaN",
            "Infinity",
            "-Infinity",
            r#"{"a": NaN}"#,
            r#"[1, 2,]"#,
            "01",
            r#"{"a": "\uD800"}"#,
        ] {
            assert!(parse_json(bad).is_err(), "expected error for {bad}");
        }
        let deep = "[".repeat(MAX_JSON_DEPTH + 2) + &"]".repeat(MAX_JSON_DEPTH + 2);
        assert!(parse_json(&deep).is_err());
        let extreme = "[".repeat(200_000);
        assert!(parse_json(&extreme).is_err());
    }

    #[test]
    fn handles_surrogate_pairs_and_bigint() {
        let val = parse_json(r#"{"emoji":"\uD83D\uDE00","huge":123456789012345678901234567890}"#)
            .expect("valid surrogate pair and bigint");
        let obj = val.as_object().unwrap();
        assert_eq!(obj.get("emoji").unwrap().as_str(), Some("😀"));
        assert!(matches!(obj.get("huge").unwrap(), JsonValue::BigInt(_)));
        let serialized = serialize_json(&val, SerializeOptions::COMPACT_SORTED).unwrap();
        assert_eq!(
            serialized,
            r#"{"emoji":"\ud83d\ude00","huge":123456789012345678901234567890}"#
        );
    }

    #[test]
    fn rejects_non_finite_floats_on_serialize() {
        assert!(serialize_json(&JsonValue::Float(f64::NAN), SerializeOptions::PRETTY).is_err());
        assert!(
            serialize_json(&JsonValue::Float(f64::INFINITY), SerializeOptions::PRETTY).is_err()
        );
        assert!(serialize_json(
            &JsonValue::Float(f64::NEG_INFINITY),
            SerializeOptions::PRETTY
        )
        .is_err());
    }

    #[test]
    fn float_formatting_matches_python() {
        assert_eq!(format_python_float(0.0).unwrap(), "0.0");
        assert_eq!(format_python_float(-0.0).unwrap(), "-0.0");
        assert_eq!(format_python_float(8.0).unwrap(), "8.0");
        assert_eq!(format_python_float(1.41).unwrap(), "1.41");
        assert_eq!(format_python_float(1e-5).unwrap(), "1e-05");
        assert_eq!(format_python_float(1e300).unwrap(), "1e+300");
    }
}
