//! Qt-free UI domain logic and state machines ported from Python.

use pyo3::prelude::*;
use pyo3::types::{PyBool, PyFloat, PyInt, PyModule};

pub mod app_preset_rules;
pub mod auto_eq_explanation;
pub mod circuit_breaker;
pub mod config_history;
pub mod debug_trace;
pub mod device_selection;
pub mod health;
pub mod level_check;
pub mod processing_state;
pub mod rate_limiter;
pub mod setup_messages;

pub(crate) fn default_sound_settings() -> &'static str {
    if cfg!(target_os = "windows") {
        "Windows"
    } else {
        "your sound settings"
    }
}

/// Format a finite float to `digits` decimals; a value rounding to zero has no minus sign.
pub(crate) fn fmt_num_no_neg_zero(value: f64, digits: usize) -> String {
    let text = format!("{value:.digits$}");
    if let Some(stripped) = text.strip_prefix('-') {
        if stripped.parse::<f64>() == Ok(0.0) {
            return stripped.to_string();
        }
    }
    text
}

/// Return "1 restart" or "2 restarts" (matching Python `f"{count:.0f} ..."`).
pub(crate) fn plural(count: f64, singular: &str, plural_form: Option<&str>) -> String {
    let noun = if count.round_ties_even() == 1.0 {
        singular.to_string()
    } else {
        plural_form
            .map(ToOwned::to_owned)
            .unwrap_or_else(|| format!("{singular}s"))
    };
    format!("{count:.0} {noun}")
}

/// Extract a finite `f64` from a Python object, returning `None` for non-numeric or non-finite values.
pub(crate) fn float_or_none(value: &Bound<'_, PyAny>) -> Option<f64> {
    if value.is_none() || value.is_instance_of::<PyBool>() {
        return None;
    }
    if let Ok(parsed) = value.extract::<f64>() {
        return parsed.is_finite().then_some(parsed);
    }
    let py = value.py();
    if let Ok(parsed) = py.get_type::<PyFloat>().call1((value,)) {
        if let Ok(val) = parsed.extract::<f64>() {
            return val.is_finite().then_some(val);
        }
    }
    None
}

/// Extract a finite `f64` only from Python `int`/`float` (excluding `bool`), matching `_number`.
pub(crate) fn strict_number_or_none(value: &Bound<'_, PyAny>) -> Option<f64> {
    if value.is_none() || value.is_instance_of::<PyBool>() {
        return None;
    }
    if value.is_instance_of::<PyInt>() || value.is_instance_of::<PyFloat>() {
        if let Ok(parsed) = value.extract::<f64>() {
            return parsed.is_finite().then_some(parsed);
        }
    }
    None
}

/// Truncate `value * 10^exp10` toward -infinity to `places` decimal digits,
/// matching Python's `_floor(Decimal(repr(value)).scaleb(exp10), places)` without
/// introducing binary floating-point scaling artifacts (e.g. `0.29 * 100 = 28.999999999999996`).
pub(crate) fn floor_decimal_scaleb(value: f64, exp10: i32, places: u32) -> String {
    if !value.is_finite() {
        return value.to_string();
    }
    let repr = format!("{value}");
    let (neg, rest) = match repr.strip_prefix('-') {
        Some(r) => (true, r),
        None => (false, repr.as_str()),
    };
    let (mantissa, sci_exp) = match rest.find(['e', 'E']) {
        Some(idx) => {
            let parsed_exp = rest[idx + 1..].parse::<i32>().unwrap_or(0);
            (&rest[..idx], parsed_exp)
        }
        None => (rest, 0),
    };
    let (int_part, frac_part) = match mantissa.find('.') {
        Some(idx) => (&mantissa[..idx], &mantissa[idx + 1..]),
        None => (mantissa, ""),
    };
    let mut digits = String::with_capacity(int_part.len() + frac_part.len());
    digits.push_str(int_part);
    digits.push_str(frac_part);
    let total_shift = sci_exp + exp10 + places as i32 - frac_part.len() as i32;

    let (mut kept, has_nonzero_discarded) = if total_shift >= 0 {
        digits.extend(std::iter::repeat_n('0', total_shift as usize));
        (digits, false)
    } else {
        let cut = (-total_shift) as usize;
        if cut >= digits.len() {
            let discarded_nz = digits.bytes().any(|b| b != b'0');
            (String::from("0"), discarded_nz)
        } else {
            let split = digits.len() - cut;
            let discarded_nz = digits[split..].bytes().any(|b| b != b'0');
            (digits[..split].to_string(), discarded_nz)
        }
    };

    if neg && has_nonzero_discarded {
        let mut bytes = kept.into_bytes();
        let mut carry = true;
        for b in bytes.iter_mut().rev() {
            if carry {
                if *b == b'9' {
                    *b = b'0';
                } else {
                    *b += 1;
                    carry = false;
                }
            }
        }
        if carry {
            bytes.insert(0, b'1');
        }
        kept = String::from_utf8(bytes).unwrap_or_else(|_| "0".to_string());
    }

    let trimmed = kept.trim_start_matches('0');
    let p = places as usize;
    let is_zero = trimmed.is_empty();
    let sign = if neg && !is_zero { "-" } else { "" };
    if p == 0 {
        if is_zero {
            return "0".to_string();
        }
        return format!("{sign}{trimmed}");
    }
    let mut padded = if is_zero {
        String::new()
    } else {
        trimmed.to_string()
    };
    if padded.len() <= p {
        let zeros = p + 1 - padded.len();
        let mut out = String::with_capacity(zeros + padded.len());
        out.extend(std::iter::repeat_n('0', zeros));
        out.push_str(&padded);
        padded = out;
    }
    let split = padded.len() - p;
    format!("{sign}{}.{}", &padded[..split], &padded[split..])
}

/// Truncate a finite float toward -infinity to `places` decimal digits (matching Decimal ROUND_FLOOR).
pub(crate) fn floor_decimal(value: f64, places: u32) -> String {
    floor_decimal_scaleb(value, 0, places)
}

/// Register all `app_logic` classes, constants, and functions on `mic_eq_core`.
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    health::register(m)?;
    config_history::register(m)?;
    level_check::register(m)?;
    device_selection::register(m)?;
    setup_messages::register(m)?;
    auto_eq_explanation::register(m)?;
    rate_limiter::register(m)?;
    processing_state::register(m)?;
    circuit_breaker::register(m)?;
    debug_trace::register(m)?;
    app_preset_rules::register(m)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn floor_decimal_scaleb_matches_python_decimal_floor() {
        assert_eq!(floor_decimal_scaleb(0.29, 2, 0), "29");
        assert_eq!(floor_decimal_scaleb(0.4999, 2, 0), "49");
        assert_eq!(floor_decimal_scaleb(0.1, 2, 0), "10");
        assert_eq!(floor_decimal_scaleb(0.005, 2, 0), "0");
        assert_eq!(floor_decimal_scaleb(-0.005, 2, 0), "-1");
        assert_eq!(floor_decimal(5.99, 1), "5.9");
        assert_eq!(floor_decimal(6.0, 1), "6.0");
        assert_eq!(floor_decimal(-0.0, 1), "0.0");
        assert_eq!(floor_decimal(-1.01, 1), "-1.1");
    }

    #[test]
    fn every_app_logic_pyfunction_and_method_runs_under_catch_panic() {
        let sources: [(&str, &str); 11] = [
            ("health.rs", include_str!("health.rs")),
            ("config_history.rs", include_str!("config_history.rs")),
            ("level_check.rs", include_str!("level_check.rs")),
            ("device_selection.rs", include_str!("device_selection.rs")),
            ("setup_messages.rs", include_str!("setup_messages.rs")),
            (
                "auto_eq_explanation.rs",
                include_str!("auto_eq_explanation.rs"),
            ),
            ("rate_limiter.rs", include_str!("rate_limiter.rs")),
            ("processing_state.rs", include_str!("processing_state.rs")),
            ("circuit_breaker.rs", include_str!("circuit_breaker.rs")),
            ("debug_trace.rs", include_str!("debug_trace.rs")),
            ("app_preset_rules.rs", include_str!("app_preset_rules.rs")),
        ];
        let mut checked = 0usize;
        for (name, src) in sources {
            let prod = src.split("#[cfg(test)]").next().unwrap_or(src);
            for chunk in prod.split("#[pyfunction").skip(1) {
                let body = chunk.split("\n}\n").next().unwrap_or(chunk);
                let fn_name = body
                    .split("fn ")
                    .nth(1)
                    .and_then(|s| s.split(['(', '<']).next())
                    .unwrap_or("<unknown>");
                assert!(
                    body.contains("catch_panic"),
                    "{name}::{fn_name} is not wrapped in catch_panic"
                );
                checked += 1;
            }
            for impl_block in prod.split("#[pymethods]").skip(1) {
                let block = impl_block.split("\n}\n").next().unwrap_or(impl_block);
                for method in block.split("\n    fn ").skip(1) {
                    let method_name = method.split(['(', '<']).next().unwrap_or("<unknown>");
                    let end = method.find("\n    }\n").unwrap_or(method.len());
                    let body = &method[..end];
                    assert!(
                        body.contains("catch_panic"),
                        "{name} method {method_name} is not wrapped in catch_panic"
                    );
                    checked += 1;
                }
            }
        }
        assert!(
            checked >= 40,
            "expected >=40 app_logic bindings, got {checked}"
        );
    }

    #[test]
    fn fmt_num_and_floor_decimal_match_python() {
        assert_eq!(fmt_num_no_neg_zero(-0.04, 1), "0.0");
        assert_eq!(fmt_num_no_neg_zero(-0.3, 0), "0");
        assert_eq!(fmt_num_no_neg_zero(-24.0, 0), "-24");
        assert_eq!(fmt_num_no_neg_zero(-8.04, 1), "-8.0");
        assert_eq!(floor_decimal(4.2, 1), "4.2");
        assert_eq!(floor_decimal(1.59, 1), "1.5");
        assert_eq!(floor_decimal(30.0, 0), "30");
        assert_eq!(floor_decimal(-1.1, 0), "-2");
        assert_eq!(floor_decimal(-1.1, 1), "-1.1");
        assert_eq!(floor_decimal(-1.12, 1), "-1.2");
    }
}
