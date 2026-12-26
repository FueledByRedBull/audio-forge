//! Runtime health decision engine, event-window tracker, and advice generator.

use std::collections::{HashMap, HashSet};

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PyFloat, PyFrozenSet, PyInt, PyModule, PyString, PyTuple};

use crate::app_logic::{default_sound_settings, float_or_none, fmt_num_no_neg_zero, plural};
use crate::catch_panic;

pub const HEALTH_PEAK_WINDOW_SECONDS: f64 = 8.0;
pub const DEVICE_ACTIVITY_WARN_MS: i64 = 250;
pub const DEVICE_ACTIVITY_BAD_MS: i64 = 1000;
pub const NO_CALLBACK_YET: u64 = u64::MAX;
pub const DEVICE_STARTUP_GRACE_SECONDS: f64 = 5.0;
pub const INPUT_PHASE_WARNING_CORRELATION: f64 = -0.75;
pub const NOISE_SELECTION_DROPPED_WARNING: &str =
    "The noise suppression model you chose could not be applied, and the previous one is still \
running. Choose it again. If it keeps failing, check the model files or use Help > Export diagnostics.";
const BACKEND_STOPPED_WARNING: &str =
    "Noise suppression stopped working, so your voice is passing through unprocessed. \
Choose another model in the Noise Suppression panel.";
pub const INPUT_PEAK_WARN_DB: f64 = -3.0;
pub const INPUT_PEAK_TARGET_DB: f64 = -6.0;
pub const OUTPUT_PEAK_TARGET_DB: f64 = -1.0;
pub const DEFAULT_GATE_RANGE_DB: f64 = 36.0;
pub const DEFAULT_SAMPLE_RATE: i64 = 48_000;
pub const GATE_HOLD_LOUD_DB: f64 = -40.0;
pub const GATE_HOLD_SECONDS: f64 = 3.0;
pub const GATE_HOLD_GRACE_SECONDS: f64 = 2.0;

const WHERE_MAKEUP: &str = " Makeup gain is under Advanced in the Compressor panel.";
const STREAM_WINDOW_SECONDS: f64 = 5.0;

pub const STREAM_EVENT_COUNTERS: [&str; 16] = [
    "input_callback_error_count",
    "output_callback_error_count",
    "input_stream_error_count",
    "output_stream_error_count",
    "stream_restart_count",
    "input_dropped_samples",
    "input_backlog_dropped_samples",
    "output_short_write_dropped_samples",
    "output_underrun_total",
    "rt_buffer_overflow_count",
    "input_backlog_recovery_count",
    "output_recovery_count",
    "output_recovery_event_count",
    "gate_chatter_event_count",
    "lock_contention_count",
    "suppressor_non_finite_count",
];

const RECOVERY_EVENTS: [&str; 4] = [
    "stream_restart_count",
    "output_recovery_count",
    "output_recovery_event_count",
    "input_backlog_recovery_count",
];

const INPUT_TOKENS: [(&str, &str); 7] = [
    ("input_cleanup_mode", "CLN"),
    ("input_cleanup_hum_detected", "HUM"),
    ("input_cleanup_rumble_detected", "RMB"),
    ("input_cleanup_high_pass_hz", "HPF"),
    ("input_phase_rescue_strategy", "PRS"),
    ("input_phase_estimated_delay_samples", "PDL"),
    ("input_phase_polarity_flipped", "PFL"),
];

const ENGINE_TOKENS: [(&str, &str); 24] = [
    ("input_backlog_recovery_count", "IBR"),
    ("input_backlog_dropped_samples", "IBD"),
    ("output_short_write_dropped_samples", "OSW"),
    ("rt_buffer_overflow_count", "RTO"),
    ("input_callback_error_count", "ICE"),
    ("output_callback_error_count", "OCE"),
    ("clip_event_count", "CL"),
    ("clip_peak_db", "PK"),
    ("input_crest_factor_db", "ICF"),
    ("output_clip_event_count", "OCL"),
    ("output_clip_peak_db", "OPK"),
    ("output_crest_factor_db", "OCF"),
    ("output_short_term_lufs", "LU"),
    ("output_true_peak_event_count", "OTP"),
    ("output_true_peak_db", "TPK"),
    ("output_true_peak_headroom_db", "TPH"),
    ("limiter_gain_reduction_history_db", "LGR"),
    ("output_true_peak_gain_reduction_history_db", "TPGR"),
    ("limiter_effective_ceiling_db", "LIM"),
    ("gate_chatter_event_count", "GCH"),
    ("gate_auto_relax_active", "GAR"),
    ("deesser_detector_confidence", "DSC"),
    ("noise_selection_dropped_count", "NSD"),
    ("input_spectrum_dropped_blocks", "ISD"),
];

fn phase_fix_label(strategy: &str) -> String {
    match strategy {
        "delay_left" => "delaying the left channel".to_string(),
        "delay_right" => "delaying the right channel".to_string(),
        "polarity_flip" => "flipping one channel's polarity".to_string(),
        other => other.replace('_', " "),
    }
}

/// Round to `digits` decimals using IEEE round-half-to-even (matching Python `round(x, digits)`).
fn round_dp(value: f64, digits: i32) -> f64 {
    let scale = 10_f64.powi(digits);
    (value * scale).round_ties_even() / scale
}

/// Attic helper matching Python's `math.ceil(round(value, 6))`.
fn ceil_rounded_6(value: f64) -> i64 {
    round_dp(value, 6).ceil() as i64
}

fn validate_counter(name: &str, value: &Bound<'_, PyAny>) -> PyResult<i64> {
    if value.is_instance_of::<PyBool>() {
        return Err(PyValueError::new_err(format!(
            "Invalid stream event counter: {name}"
        )));
    }
    if value.is_instance_of::<PyInt>() {
        let parsed: i64 = value
            .extract()
            .map_err(|_| PyValueError::new_err(format!("Invalid stream event counter: {name}")))?;
        if parsed < 0 {
            return Err(PyValueError::new_err(format!(
                "Invalid stream event counter: {name}"
            )));
        }
        return Ok(parsed);
    }
    if value.is_instance_of::<PyFloat>() {
        let parsed: f64 = value
            .extract()
            .map_err(|_| PyValueError::new_err(format!("Invalid stream event counter: {name}")))?;
        if !parsed.is_finite() || parsed < 0.0 || parsed.fract() != 0.0 {
            return Err(PyValueError::new_err(format!(
                "Invalid stream event counter: {name}"
            )));
        }
        return Ok(parsed as i64);
    }
    Err(PyValueError::new_err(format!(
        "Invalid stream event counter: {name}"
    )))
}

/// Five-second sliding window tracking which stream event counters recently increased.
#[pyclass(name = "RecentStreamHealth")]
#[derive(Debug, Default, Clone)]
pub struct RecentStreamHealth {
    counts: HashMap<String, i64>,
    last_events: HashMap<String, f64>,
    recent_events: HashSet<String>,
}

impl RecentStreamHealth {
    pub fn observe_map(&mut self, incoming: &HashMap<String, i64>, now: f64) -> HashSet<String> {
        let mut counts = HashMap::with_capacity(STREAM_EVENT_COUNTERS.len());
        for &name in &STREAM_EVENT_COUNTERS {
            let value = incoming
                .get(name)
                .copied()
                .unwrap_or_else(|| self.counts.get(name).copied().unwrap_or(0));
            counts.insert(name.to_string(), value);
        }
        for (name, &count) in &counts {
            let mut previous = self.counts.get(name).copied().unwrap_or(0);
            if count < previous {
                self.last_events.remove(name);
                previous = 0;
            }
            if count > previous {
                self.last_events.insert(name.clone(), now);
            }
        }
        self.counts = counts;
        self.last_events
            .retain(|_, timestamp| now - *timestamp < STREAM_WINDOW_SECONDS);
        self.recent_events = self.last_events.keys().cloned().collect();
        self.recent_events.clone()
    }
}

#[pymethods]
impl RecentStreamHealth {
    #[new]
    fn new() -> PyResult<Self> {
        catch_panic(|| Ok(Self::default()))
    }

    #[getter]
    fn recent_events(&self, py: Python<'_>) -> PyResult<Py<PyFrozenSet>> {
        catch_panic(|| {
            let set = PyFrozenSet::new(py, self.recent_events.iter().map(String::as_str))?;
            Ok(set.unbind())
        })
    }

    #[getter]
    fn _counts(&self, py: Python<'_>) -> PyResult<Py<PyDict>> {
        catch_panic(|| {
            let dict = PyDict::new(py);
            for (k, v) in &self.counts {
                dict.set_item(k, *v)?;
            }
            Ok(dict.unbind())
        })
    }

    #[getter]
    fn _last_events(&self, py: Python<'_>) -> PyResult<Py<PyDict>> {
        catch_panic(|| {
            let dict = PyDict::new(py);
            for (k, v) in &self.last_events {
                dict.set_item(k, *v)?;
            }
            Ok(dict.unbind())
        })
    }

    /// Observe a `RuntimeSnapshot` (or mapping with `present` and `reported(name)`) at `now`.
    fn observe_snapshot(
        &mut self,
        py: Python<'_>,
        snapshot: &Bound<'_, PyAny>,
        now: f64,
    ) -> PyResult<Py<PyFrozenSet>> {
        catch_panic(|| {
            let present = snapshot.getattr("present")?;
            let mut incoming = HashMap::new();
            for &name in &STREAM_EVENT_COUNTERS {
                if present.contains(name)? {
                    let value = snapshot.call_method1("reported", (name,))?;
                    incoming.insert(name.to_string(), validate_counter(name, &value)?);
                }
            }
            let recent = self.observe_map(&incoming, now);
            let set = PyFrozenSet::new(py, recent.iter().map(String::as_str))?;
            Ok(set.unbind())
        })
    }
}

fn buffer_chip_core(pipeline_buf: i64, sample_rate: i64) -> (String, &'static str) {
    let rate = if sample_rate > 0 {
        sample_rate as f64
    } else {
        DEFAULT_SAMPLE_RATE as f64
    };
    let buf_ms = pipeline_buf as f64 * 1000.0 / rate;
    let (buf_status, buf_state) = if buf_ms < 20.0 {
        ("OK", "ok")
    } else if buf_ms < 40.0 {
        ("FILLING UP", "warn")
    } else {
        ("BACKED UP", "bad")
    };
    (
        format!(
            "Buffer: {buf_status} ({})",
            plural(pipeline_buf as f64, "sample", None)
        ),
        buf_state,
    )
}

#[pyfunction]
#[pyo3(signature = (pipeline_buf, sample_rate=DEFAULT_SAMPLE_RATE))]
pub fn health_buffer_chip(pipeline_buf: i64, sample_rate: i64) -> PyResult<(String, String)> {
    catch_panic(|| {
        let (text, state) = buffer_chip_core(pipeline_buf, sample_rate);
        Ok((text, state.to_string()))
    })
}

#[pyfunction]
#[pyo3(signature = (gate_range_db=DEFAULT_GATE_RANGE_DB))]
pub fn gate_hold_attenuation_db(gate_range_db: f64) -> PyResult<f64> {
    catch_panic(|| Ok(4.0_f64.max(0.85 * gate_range_db)))
}

#[pyfunction]
#[pyo3(name = "health_plural", signature = (count, singular, plural_form=None))]
pub fn py_plural(count: f64, singular: &str, plural_form: Option<&str>) -> PyResult<String> {
    catch_panic(|| Ok(plural(count, singular, plural_form)))
}

#[allow(clippy::too_many_arguments)]
pub fn input_health_state_core(
    rms_db: Option<f64>,
    peak_db: Option<f64>,
    full_scale_samples: i64,
    phase_rescue_active: bool,
    cleanup_rumble_detected: bool,
    cleanup_hum_detected: bool,
    cleanup_mode: &str,
    crest_factor_db: Option<f64>,
) -> (String, String) {
    if full_scale_samples != 0 {
        let peak = format!("peak {:.1} dB", peak_db.unwrap_or(0.0).max(0.0));
        return (
            format!(
                "Input: CLIPPED ({peak}, full scale {})",
                plural(full_scale_samples as f64, "time", None)
            ),
            "bad".to_string(),
        );
    }
    if let Some(peak) = peak_db {
        if round_dp(peak, 1) > INPUT_PEAK_WARN_DB {
            return (
                format!(
                    "Input: PEAKS TOO HIGH ({} dB)",
                    fmt_num_no_neg_zero(peak, 1)
                ),
                "warn".to_string(),
            );
        }
    }
    if phase_rescue_active {
        return ("Input: PHASE".to_string(), "warn".to_string());
    }
    if cleanup_rumble_detected {
        let state = if cleanup_mode == "strong" {
            "warn"
        } else {
            "info"
        };
        return ("Input: LOW RUMBLE".to_string(), state.to_string());
    }
    if cleanup_hum_detected {
        return ("Input: HUM DETECTED".to_string(), "info".to_string());
    }
    let Some(rms) = rms_db else {
        return ("Input: --".to_string(), "idle".to_string());
    };
    if rms.round_ties_even() < -65.0 {
        return (
            format!("Input: LOW ({} dB)", fmt_num_no_neg_zero(rms, 0)),
            "warn".to_string(),
        );
    }
    if let Some(crest) = crest_factor_db {
        if rms > -45.0 && round_dp(crest, 1) < 3.0 {
            return (
                format!(
                    "Input: ALREADY COMPRESSED ({} dB)",
                    fmt_num_no_neg_zero(crest, 1)
                ),
                "warn".to_string(),
            );
        }
    }
    let peaks = peak_db
        .map(|p| format!(", peaks {} dB", fmt_num_no_neg_zero(p, 1)))
        .unwrap_or_default();
    (
        format!(
            "Input: OK ({} dB average{peaks})",
            fmt_num_no_neg_zero(rms, 0)
        ),
        "ok".to_string(),
    )
}

#[pyfunction]
#[pyo3(signature = (
    rms_db=None,
    peak_db=None,
    full_scale_samples=0,
    phase_rescue_active=false,
    cleanup_rumble_detected=false,
    cleanup_hum_detected=false,
    cleanup_mode="off",
    crest_factor_db=None,
))]
#[allow(clippy::too_many_arguments)]
pub fn input_health_state(
    rms_db: Option<&Bound<'_, PyAny>>,
    peak_db: Option<&Bound<'_, PyAny>>,
    full_scale_samples: i64,
    phase_rescue_active: bool,
    cleanup_rumble_detected: bool,
    cleanup_hum_detected: bool,
    cleanup_mode: &str,
    crest_factor_db: Option<&Bound<'_, PyAny>>,
) -> PyResult<(String, String)> {
    catch_panic(|| {
        Ok(input_health_state_core(
            rms_db.and_then(float_or_none),
            peak_db.and_then(float_or_none),
            full_scale_samples,
            phase_rescue_active,
            cleanup_rumble_detected,
            cleanup_hum_detected,
            cleanup_mode,
            crest_factor_db.and_then(float_or_none),
        ))
    })
}

#[allow(clippy::too_many_arguments)]
pub fn output_health_state_core(
    rms_db: Option<f64>,
    at_full_scale: bool,
    limiter_enabled: bool,
    peak_db: Option<f64>,
    true_peak_delta: bool,
    true_peak_db: Option<f64>,
    true_peak_headroom_db: Option<f64>,
    short_term_lufs: Option<f64>,
    limiter_history_db: Option<f64>,
    true_peak_limiter_history_db: Option<f64>,
    muted: bool,
) -> (String, String) {
    if muted {
        let Some(rms) = rms_db else {
            return ("Output: Muted".to_string(), "info".to_string());
        };
        let peaks = true_peak_db
            .map(|tp| format!(", peaks {} dB", fmt_num_no_neg_zero(tp, 1)))
            .unwrap_or_default();
        return (
            format!(
                "Output: Muted (before mute: {} dB average{peaks})",
                fmt_num_no_neg_zero(rms, 0)
            ),
            "info".to_string(),
        );
    }
    if at_full_scale && !limiter_enabled {
        let number = peak_db
            .map(|p| format!(" (peak {} dB)", fmt_num_no_neg_zero(p.max(0.0), 1)))
            .unwrap_or_default();
        return (format!("Output: AT FULL SCALE{number}"), "bad".to_string());
    }
    let (Some(lim_hist), Some(tp_lim_hist)) = (limiter_history_db, true_peak_limiter_history_db)
    else {
        return ("Output: --".to_string(), "idle".to_string());
    };
    if lim_hist >= 6.0 || tp_lim_hist >= 3.0 {
        let worst = lim_hist.max(tp_lim_hist);
        return (
            format!(
                "Output: LIMITER WORKING HARD ({} dB)",
                fmt_num_no_neg_zero(worst, 1)
            ),
            "warn".to_string(),
        );
    }
    if true_peak_delta {
        let number = true_peak_db
            .map(|tp| format!(" (peak {} dB)", fmt_num_no_neg_zero(tp, 1)))
            .unwrap_or_default();
        return (
            format!("Output: PEAK ABOVE CEILING{number}"),
            "warn".to_string(),
        );
    }
    if let Some(headroom) = true_peak_headroom_db {
        if headroom < 0.75 {
            return (
                format!(
                    "Output: LITTLE HEADROOM ({} dB)",
                    fmt_num_no_neg_zero(headroom, 1)
                ),
                "warn".to_string(),
            );
        }
    }
    let Some(rms) = rms_db else {
        return ("Output: --".to_string(), "idle".to_string());
    };
    if rms.round_ties_even() > -1.0 {
        return (
            format!("Output: VERY LOUD ({} dB)", fmt_num_no_neg_zero(rms, 0)),
            "warn".to_string(),
        );
    }
    let peak_part = true_peak_db
        .map(|tp| format!(", peaks {} dB", fmt_num_no_neg_zero(tp, 1)))
        .unwrap_or_default();
    let lufs_part = short_term_lufs
        .filter(|lufs| *lufs > -119.0)
        .map(|lufs| format!(", {} LUFS", fmt_num_no_neg_zero(lufs, 0)))
        .unwrap_or_default();
    (
        format!(
            "Output: OK ({} dB average{peak_part}{lufs_part})",
            fmt_num_no_neg_zero(rms, 0)
        ),
        "ok".to_string(),
    )
}

#[pyfunction]
#[pyo3(signature = (
    rms_db=None,
    at_full_scale=false,
    limiter_enabled=true,
    peak_db=None,
    true_peak_delta=false,
    true_peak_db=None,
    true_peak_headroom_db=None,
    short_term_lufs=None,
    limiter_history_db=None,
    true_peak_limiter_history_db=None,
    muted=false,
))]
#[allow(clippy::too_many_arguments)]
pub fn output_health_state(
    rms_db: Option<&Bound<'_, PyAny>>,
    at_full_scale: bool,
    limiter_enabled: bool,
    peak_db: Option<&Bound<'_, PyAny>>,
    true_peak_delta: bool,
    true_peak_db: Option<&Bound<'_, PyAny>>,
    true_peak_headroom_db: Option<&Bound<'_, PyAny>>,
    short_term_lufs: Option<&Bound<'_, PyAny>>,
    limiter_history_db: Option<&Bound<'_, PyAny>>,
    true_peak_limiter_history_db: Option<&Bound<'_, PyAny>>,
    muted: bool,
) -> PyResult<(String, String)> {
    catch_panic(|| {
        let lim_hist = match limiter_history_db {
            Some(v) => float_or_none(v),
            None => Some(0.0),
        };
        let tp_lim_hist = match true_peak_limiter_history_db {
            Some(v) => float_or_none(v),
            None => Some(0.0),
        };
        Ok(output_health_state_core(
            rms_db.and_then(float_or_none),
            at_full_scale,
            limiter_enabled,
            peak_db.and_then(float_or_none),
            true_peak_delta,
            true_peak_db.and_then(float_or_none),
            true_peak_headroom_db.and_then(float_or_none),
            short_term_lufs.and_then(float_or_none),
            lim_hist,
            tp_lim_hist,
            muted,
        ))
    })
}

/// Extract `-?\d+(?:\.\d+)?` matches from `text`.
fn extract_numbers(text: &str) -> Vec<f64> {
    let bytes = text.as_bytes();
    let mut out = Vec::new();
    let mut i = 0;
    while i < bytes.len() {
        let start = i;
        if bytes[i] == b'-' {
            i += 1;
            if i >= bytes.len() || !bytes[i].is_ascii_digit() {
                continue;
            }
        }
        if !bytes[i].is_ascii_digit() {
            i += 1;
            continue;
        }
        while i < bytes.len() && bytes[i].is_ascii_digit() {
            i += 1;
        }
        if i + 1 < bytes.len() && bytes[i] == b'.' && bytes[i + 1].is_ascii_digit() {
            i += 1;
            while i < bytes.len() && bytes[i].is_ascii_digit() {
                i += 1;
            }
        }
        if let Ok(val) = text[start..i].parse::<f64>() {
            out.push(val);
        }
    }
    out
}

fn input_peak_advice(peak: f64, opening: String, sound_settings: &str) -> String {
    let drop_db = ceil_rounded_6(peak - INPUT_PEAK_TARGET_DB);
    format!(
        "{opening} so loud sounds can be cut off and sound distorted. \
Lower the microphone level by about {drop_db} dB in {sound_settings} or on the interface."
    )
}

pub fn advice_for_core(chip_text: &str, sound_settings: &str) -> String {
    let match_rest = |token: &str| chip_text.strip_prefix(token).map(extract_numbers);

    if let Some(n) = match_rest("Input: CLIPPED") {
        if n.len() >= 2 {
            let opening = format!(
                "The microphone clipped: it reached full scale {} in the last few seconds (peak {:.1} dB),",
                plural(n[1], "time", None),
                n[0]
            );
            return input_peak_advice(n[0], opening, sound_settings);
        }
        return String::new();
    }
    if let Some(n) = match_rest("Input: PEAKS TOO HIGH") {
        if let Some(&peak) = n.first() {
            let opening =
                format!("Input peaks at {peak:.1} dB, close to the top of the microphone's range,");
            return input_peak_advice(peak, opening, sound_settings);
        }
        return String::new();
    }
    if chip_text.starts_with("Input: PHASE") {
        return "The left and right microphone channels partly cancel each other, which makes your voice thin \
or quiet, and AudioForge is compensating. If it still sounds thin, pick Left, Right or \
Phase-safe mono under Settings."
            .to_string();
    }
    if chip_text.starts_with("Input: LOW RUMBLE") {
        return "Low rumble is reaching the microphone, which muddies your voice and wastes headroom. \
Check for desk bumps or a fan, or keep input cleanup on."
            .to_string();
    }
    if chip_text.starts_with("Input: HUM DETECTED") {
        return "A steady hum, usually electrical interference, is reaching the microphone. \
Move the microphone cable away from power cables, or keep input cleanup on."
            .to_string();
    }
    if let Some(n) = match_rest("Input: LOW") {
        if let Some(&avg) = n.first() {
            return format!(
                "The microphone is very quiet (about {avg:.0} dB on average), so noise will be loud next to \
your voice. Raise the microphone level in {sound_settings} or move closer."
            );
        }
        return String::new();
    }
    if let Some(n) = match_rest("Input: ALREADY COMPRESSED") {
        if let Some(&crest) = n.first() {
            return format!(
                "The microphone signal is already heavily compressed (its loud and quiet parts differ by only \
{crest:.1} dB), so more compression adds distortion. Turn off processing in the microphone \
driver or headset software."
            );
        }
        return String::new();
    }
    if let Some(n) = match_rest("Output: AT FULL SCALE") {
        let action = "Turn the limiter on or lower the makeup gain";
        return match n.first() {
            None => format!(
                "The output reaches full scale and the limiter is off, so loud sounds are cut off \
and sound distorted. {action}.{WHERE_MAKEUP}"
            ),
            Some(&peak) => {
                let drop_db = ceil_rounded_6(peak - OUTPUT_PEAK_TARGET_DB);
                format!(
                    "The output reaches full scale (peak {peak:.1} dB) and the limiter is off, so loud sounds \
are cut off and sound distorted. {action}; the makeup gain would need to come down by about {drop_db} dB.{WHERE_MAKEUP}"
                )
            }
        };
    }
    if let Some(n) = match_rest("Output: LIMITER WORKING HARD") {
        if let Some(&gr) = n.first() {
            let drop_db = gr.ceil() as i64;
            return format!(
                "The limiter is turning the output down by up to {gr:.1} dB, which can make loud words sound \
squashed. Lower the compressor makeup gain or the microphone level by about {drop_db} dB.{WHERE_MAKEUP}"
            );
        }
        return String::new();
    }
    if chip_text.starts_with("Output: PEAK ABOVE CEILING") {
        return format!(
            "The output went above the limiter ceiling for a moment, which can distort on some players. \
Turn on careful output mode or lower the makeup gain. Careful output mode is under Advanced \
in the Limiter panel.{WHERE_MAKEUP}"
        );
    }
    if let Some(n) = match_rest("Output: LITTLE HEADROOM") {
        if let Some(&headroom) = n.first() {
            let gap = 1_i64.max(ceil_rounded_6(0.75 - headroom));
            let side = if headroom >= 0.0 {
                format!("only {headroom:.1} dB below")
            } else {
                format!("{:.1} dB above", -headroom)
            };
            return format!(
                "The latest output peak is {side} the ceiling, so peaks can distort on some players. \
Lower the makeup gain by about {gap} dB.{WHERE_MAKEUP}"
            );
        }
        return String::new();
    }
    if let Some(n) = match_rest("Output: VERY LOUD") {
        if let Some(&avg) = n.first() {
            return format!(
                "The average output level is {avg:.0} dB, which is extremely loud for speech and can overload \
whatever receives it. Lower the makeup gain.{WHERE_MAKEUP}"
            );
        }
        return String::new();
    }
    if let Some(n) = match_rest("Gate: NO SPEECH HEARD") {
        if n.len() >= 2 {
            return format!(
                "Voice detection hears no speech in the input, so the noise gate has held your microphone \
{:.0} dB down for {} although it is loud. For a fan, TV or music \
that is the gate working. If you are talking, set Gate mode to Threshold Only or lower the \
Voice threshold. Both are under Advanced in the Noise Gate panel.",
                n[0],
                plural(n[1], "second", None)
            );
        }
        return String::new();
    }
    if let Some(n) = match_rest("Gate: CHATTERING") {
        if let Some(&count) = n.first() {
            return format!(
                "The gate opened and closed rapidly {}, which makes your voice stutter. \
Raise the hold time or lower the threshold. Hold time is under Advanced in the Noise Gate panel.",
                plural(count, "time", None)
            );
        }
        return String::new();
    }
    if let Some(n) = match_rest("Gate: EASED") {
        if let Some(&count) = n.first() {
            return format!(
                "The gate eased its threshold by itself to stop chattering ({} so far). \
Consider lowering the threshold yourself so it does not need to.",
                plural(count, "time", None)
            );
        }
        return String::new();
    }
    if chip_text.starts_with("Backend:") {
        return "Noise suppression is not running as selected, so your voice may be passing through unprocessed. \
Check the Backend setting in the Noise Suppression panel."
            .to_string();
    }
    if let Some(n) = match_rest("Device activity:") {
        let slowest = n.into_iter().fold(0.0_f64, f64::max);
        if slowest > DEVICE_ACTIVITY_WARN_MS as f64 {
            return format!(
                "An audio device has not sent or asked for sound for {slowest:.0} ms, so audio may be frozen. \
Check that the device is connected, then stop and start processing."
            );
        }
        return "An audio device has not started sending or asking for sound, so no audio is flowing. \
Check that the device is connected and not in use by another application, then stop and start processing."
            .to_string();
    }
    if let Some(n) = match_rest("Dropouts:") {
        if let Some(&count) = n.first() {
            return format!(
                "Audio dropped out {} because the output could not keep up, which sounds like gaps \
or crackles. Close heavy applications or choose a different output device.",
                plural(count, "time", None)
            );
        }
        return String::new();
    }
    if let Some(n) = match_rest("Buffer:") {
        if let Some(&samples) = n.first() {
            return format!(
                "Audio is backing up ({} waiting), which adds delay and can end in dropouts. \
Close heavy applications or pick a lighter noise-suppression model.",
                plural(samples, "sample", None)
            );
        }
        return String::new();
    }
    if let Some(n) = match_rest("Drops:") {
        if let Some(&dropped) = n.first() {
            if dropped < 0.5 {
                return String::new();
            }
            return format!(
                "Some audio was dropped ({} so far), which sounds like clicks or gaps. \
If it keeps happening, restart processing.",
                plural(dropped, "sample", None)
            );
        }
        return String::new();
    }
    if let Some(n) = match_rest("Recovery:") {
        if n.len() >= 2 {
            let (restarts, output_recoveries) = (n[0], n[1]);
            let what = if restarts != 0.0 {
                format!(
                    "The audio stream restarted ({} so far)",
                    plural(restarts, "time", None)
                )
            } else if output_recoveries != 0.0 {
                format!(
                    "The audio output was restarted ({} so far)",
                    plural(output_recoveries, "time", None)
                )
            } else {
                "The audio stream is recovering".to_string()
            };
            return format!(
                "{what}, which causes a short gap in sound. If this repeats, check the device connection."
            );
        }
        return String::new();
    }
    String::new()
}

#[pyfunction]
#[pyo3(signature = (chip_text, sound_settings=None))]
pub fn advice_for(chip_text: &str, sound_settings: Option<&str>) -> PyResult<String> {
    catch_panic(|| {
        let settings = sound_settings.unwrap_or(default_sound_settings());
        Ok(advice_for_core(chip_text, settings))
    })
}

fn format_diagnostic_value(value: &Bound<'_, PyAny>) -> PyResult<Option<String>> {
    if value.is_none() {
        return Ok(None);
    }
    if value.is_instance_of::<PyBool>() {
        let flag: bool = value.extract()?;
        return Ok(Some(if flag { "Y" } else { "N" }.to_string()));
    }
    if value.is_instance_of::<PyFloat>() {
        let val: f64 = value.extract()?;
        return Ok(Some(format!("{val:.1}")));
    }
    Ok(Some(value.str()?.extract::<String>()?))
}

#[pyfunction]
pub fn diagnostic_tokens(
    snapshot: &Bound<'_, PyAny>,
    keys: Vec<(String, String)>,
) -> PyResult<Vec<String>> {
    catch_panic(|| {
        let mut tokens = Vec::new();
        for (key, label) in keys {
            let value = snapshot.call_method1("reported", (key,))?;
            if let Some(formatted) = format_diagnostic_value(&value)? {
                tokens.push(format!("{label}:{formatted}"));
            }
        }
        Ok(tokens)
    })
}

fn ago_text(age_ms: Option<u64>, output: bool) -> String {
    match age_ms {
        None => "--".to_string(),
        Some(NO_CALLBACK_YET) => {
            if output {
                "has not started playing sound yet".to_string()
            } else {
                "has not started sending sound yet".to_string()
            }
        }
        Some(age) => format!("{age} ms ago"),
    }
}

fn snap_reported<'py>(snapshot: &Bound<'py, PyAny>, key: &str) -> PyResult<Bound<'py, PyAny>> {
    snapshot.call_method1("reported", (key,))
}

fn snap_f64(snapshot: &Bound<'_, PyAny>, key: &str, default: f64) -> PyResult<f64> {
    let val = snapshot.getattr(key)?;
    if val.is_none() {
        Ok(default)
    } else {
        Ok(val.extract::<f64>().unwrap_or(default))
    }
}

fn snap_opt_f64(snapshot: &Bound<'_, PyAny>, key: &str) -> PyResult<Option<f64>> {
    let val = snapshot.getattr(key)?;
    if val.is_none() {
        Ok(None)
    } else {
        Ok(val.extract::<f64>().ok())
    }
}

fn snap_i64(snapshot: &Bound<'_, PyAny>, key: &str, default: i64) -> PyResult<i64> {
    let val = snapshot.getattr(key)?;
    if val.is_none() {
        Ok(default)
    } else if let Ok(i) = val.extract::<i64>() {
        Ok(i)
    } else if let Ok(f) = val.extract::<f64>() {
        Ok(f as i64)
    } else {
        Ok(default)
    }
}

fn snap_bool(snapshot: &Bound<'_, PyAny>, key: &str) -> PyResult<bool> {
    snapshot.getattr(key)?.is_truthy()
}

fn snap_opt_str(snapshot: &Bound<'_, PyAny>, key: &str) -> PyResult<Option<String>> {
    let val = snapshot.getattr(key)?;
    if val.is_none() {
        Ok(None)
    } else {
        Ok(Some(val.str()?.extract::<String>()?))
    }
}

fn snap_opt_hresult(snapshot: &Bound<'_, PyAny>, key: &str) -> PyResult<Option<u32>> {
    let val = snapshot.getattr(key)?;
    if val.is_none() || val.is_instance_of::<PyBool>() {
        return Ok(None);
    }
    if let Ok(signed) = val.extract::<i64>() {
        return Ok(Some(signed as u32));
    }
    if let Ok(f) = val.extract::<f64>() {
        if f.is_finite() && f.fract() == 0.0 {
            return Ok(Some(f as i64 as u32));
        }
    }
    Ok(None)
}

const RESAMPLER_LATENCY_TIP: &str =
    "\nTip: setting audio devices to 48 kHz avoids ~3 ms of resampling delay per side.";

fn append_latency_details(
    latency_tip: &mut String,
    lat_comp: f64,
    in_dev_lat: Option<f64>,
    input_resampler_active: bool,
    output_resampler_active: bool,
) {
    if let Some(in_dev_lat) = in_dev_lat {
        if in_dev_lat.is_finite() {
            if lat_comp > 0.0 {
                latency_tip.push_str(&format!(
                    "\n\nInput device latency: {in_dev_lat:.1} ms (included in calibrated route)."
                ));
            } else {
                latency_tip.push_str(&format!("\n\nInput device latency: {in_dev_lat:.1} ms."));
            }
        }
    }
    if input_resampler_active || output_resampler_active {
        latency_tip.push_str(RESAMPLER_LATENCY_TIP);
    }
}

fn format_raw_mode_note(label: &str, status: &str, hresult: Option<u32>) -> Option<String> {
    let hr_suffix = hresult
        .map(|code| format!(" (HRESULT 0x{code:08X})"))
        .unwrap_or_default();
    match status {
        "raw_accepted" => Some(format!("{label} RAW mode: active{hr_suffix}.")),
        "raw_rejected_fallback" => Some(format!(
            "{label} RAW mode: rejected, using default shared mode{hr_suffix}."
        )),
        "raw_interface_unavailable" => Some(format!(
            "{label} RAW mode: interface unavailable{hr_suffix}."
        )),
        "failed" => Some(format!("{label} RAW mode: failed{hr_suffix}.")),
        "not_requested" | "" => None,
        other => Some(format!("{label} RAW mode: {other}{hr_suffix}.")),
    }
}

fn snap_counter_str(snapshot: &Bound<'_, PyAny>, key: &str) -> PyResult<String> {
    let val = snapshot.getattr(key)?;
    val.str()?.extract::<String>()
}

fn py_opt_u64(val: &Bound<'_, PyAny>) -> Option<u64> {
    if val.is_none() {
        None
    } else {
        val.extract::<i128>()
            .ok()
            .and_then(|v| if v >= 0 { u64::try_from(v).ok() } else { None })
    }
}

fn make_chip<'py>(
    py: Python<'py>,
    text: String,
    state: &str,
    tip: Option<String>,
) -> PyResult<Bound<'py, PyTuple>> {
    let py_tip = match tip {
        Some(t) => PyString::new(py, &t).into_any(),
        None => py.None().into_bound(py),
    };
    PyTuple::new(
        py,
        [
            PyString::new(py, &text).into_any(),
            PyString::new(py, state).into_any(),
            py_tip,
        ],
    )
}

#[allow(clippy::too_many_arguments)]
#[pyfunction]
#[pyo3(signature = (
    snapshot,
    readings,
    recent_events,
    memory,
    now,
    gate_range_db=None,
    sample_rate=None,
    latency_tip_base="",
    latency_lower_bound_note="",
    latency_lower_bound_note_no_buffer="",
    dropped_tooltip_base="",
))]
pub fn runtime_health<'py>(
    py: Python<'py>,
    snapshot: &Bound<'py, PyAny>,
    readings: &Bound<'py, PyAny>,
    recent_events: &Bound<'py, PyAny>,
    memory: &Bound<'py, PyAny>,
    now: f64,
    gate_range_db: Option<f64>,
    sample_rate: Option<i64>,
    latency_tip_base: &str,
    latency_lower_bound_note: &str,
    latency_lower_bound_note_no_buffer: &str,
    dropped_tooltip_base: &str,
) -> PyResult<Py<PyDict>> {
    catch_panic(|| {
        let mut recent: HashSet<String> = HashSet::new();
        for item in recent_events.try_iter()? {
            recent.insert(item?.extract::<String>()?);
        }

        let r_latency_ms: f64 = readings.getattr("latency_ms")?.extract()?;
        let r_dsp_time_ms: f64 = readings.getattr("dsp_time_ms")?.extract()?;
        let r_input_buf: i64 = readings.getattr("input_buf")?.extract()?;
        let r_rnnoise_buf: i64 = readings.getattr("rnnoise_buf")?.extract()?;
        let r_input_rms_db = float_or_none(&readings.getattr("input_rms_db")?);
        let r_output_rms_db = float_or_none(&readings.getattr("output_rms_db")?);
        let r_in_age = py_opt_u64(&readings.getattr("input_callback_age_ms")?);
        let r_out_age = py_opt_u64(&readings.getattr("output_callback_age_ms")?);
        let r_input_peak_db = float_or_none(&readings.getattr("input_peak_db")?);
        let r_input_fs: i64 = readings.getattr("input_full_scale_samples")?.extract()?;
        let r_output_peak_db = float_or_none(&readings.getattr("output_peak_db")?);
        let r_output_fs: bool = readings.getattr("output_at_full_scale")?.is_truthy()?;
        let r_limiter_enabled: bool = readings.getattr("limiter_enabled")?.is_truthy()?;
        let r_output_muted: bool = readings.getattr("output_muted")?.is_truthy()?;
        let r_recovery_pending: bool = readings.getattr("recovery_pending")?.is_truthy()?;
        let r_processing: bool = readings.getattr("processing")?.is_truthy()?;
        let r_sample_rate: i64 = readings
            .getattr("sample_rate")?
            .extract()
            .unwrap_or(DEFAULT_SAMPLE_RATE);
        let r_gate_range_db: f64 = readings
            .getattr("gate_range_db")?
            .extract()
            .unwrap_or(DEFAULT_GATE_RANGE_DB);

        let active_gate_range_db = gate_range_db.unwrap_or(r_gate_range_db);
        let active_sample_rate = sample_rate.unwrap_or(r_sample_rate);

        let m_underrun_total: i64 = memory.getattr("output_underrun_total")?.extract()?;
        let m_phase_warn: i64 = memory.getattr("input_phase_warning_count")?.extract()?;
        let m_tp_count: i64 = memory.getattr("output_true_peak_event_count")?.extract()?;
        let m_wait_since = float_or_none(&memory.getattr("device_wait_since")?);
        let m_noise_drops: i64 = memory.getattr("noise_drops_seen")?.extract()?;
        let m_backend_warning: Option<String> = {
            let v = memory.getattr("backend_warning")?;
            if v.is_none() {
                None
            } else {
                Some(v.extract()?)
            }
        };
        let m_gate_hold_since = float_or_none(&memory.getattr("gate_hold_since")?);
        let m_gate_hold_loud_at = float_or_none(&memory.getattr("gate_hold_loud_at")?);

        let chips = PyDict::new(py);

        // Latency chip & toolbar readout
        let mut latency_tip = latency_tip_base.to_string();
        let lat_comp = snap_f64(snapshot, "latency_compensation_ms", 0.0)?;
        let (bound, mark) = if lat_comp > 0.0 {
            ("about", "~")
        } else {
            latency_tip.push_str(if snap_bool(snapshot, "output_device_buffer_known")? {
                latency_lower_bound_note
            } else {
                latency_lower_bound_note_no_buffer
            });
            ("at least", "\u{2265} ")
        };
        let input_resampler_active = snap_bool(snapshot, "input_resampler_active")?;
        let output_resampler_active = snap_bool(snapshot, "output_resampler_active")?;
        let in_dev_lat = snap_opt_f64(snapshot, "input_device_latency_ms")?;
        append_latency_details(
            &mut latency_tip,
            lat_comp,
            in_dev_lat,
            input_resampler_active,
            output_resampler_active,
        );
        let ex_active = snap_bool(snapshot, "input_exclusive_mode_active")?;
        if ex_active {
            latency_tip.push_str("\nExclusive capture active.");
        } else if snap_bool(snapshot, "input_exclusive_mode_requested")? {
            if let Some(code) = snap_opt_f64(snapshot, "input_exclusive_mode_failure_code")? {
                if code != 0.0 {
                    latency_tip.push_str(
                        "\nExclusive capture was unavailable or disallowed; running in shared mode.",
                    );
                }
            }
        }
        let in_raw_status = snap_opt_str(snapshot, "input_raw_mode_status")?;
        let in_raw_hr = snap_opt_hresult(snapshot, "input_raw_mode_hresult")?;
        if let Some(ref status) = in_raw_status {
            if let Some(note) = format_raw_mode_note("Input", status, in_raw_hr) {
                latency_tip.push('\n');
                latency_tip.push_str(&note);
            }
        }
        let out_raw_status = snap_opt_str(snapshot, "output_raw_mode_status")?;
        let out_raw_hr = snap_opt_hresult(snapshot, "output_raw_mode_hresult")?;
        if let Some(ref status) = out_raw_status {
            if let Some(note) = format_raw_mode_note("Output", status, out_raw_hr) {
                latency_tip.push('\n');
                latency_tip.push_str(&note);
            }
        }
        chips.set_item(
            "latency_label",
            make_chip(
                py,
                format!("Latency: {bound} {r_latency_ms:.0} ms (processing {r_dsp_time_ms:.1} ms)"),
                "info",
                Some(latency_tip.clone()),
            )?,
        )?;
        chips.set_item(
            "latency_readout_label",
            make_chip(
                py,
                format!("{mark}{r_latency_ms:.0} ms"),
                "info",
                Some(latency_tip),
            )?,
        )?;

        // Buffer chip
        let (buf_text, buf_state) =
            buffer_chip_core(r_input_buf + r_rnnoise_buf, active_sample_rate);
        chips.set_item("buffer_label", make_chip(py, buf_text, buf_state, None)?)?;

        let underruns = snap_i64(snapshot, "output_underrun_total", 0)?;
        let underrun_streak = snap_i64(snapshot, "output_underrun_streak", 0)?;
        let new_underruns_observed = underruns > m_underrun_total;
        let phase_warning_count = snap_i64(snapshot, "input_phase_warning_count", 0)?;
        let new_phase_warning_observed = phase_warning_count > m_phase_warn;
        let true_peak_count = snap_i64(snapshot, "output_true_peak_event_count", 0)?;
        let new_output_true_peak_observed = true_peak_count > m_tp_count;
        let correlation = snap_opt_f64(snapshot, "input_stereo_correlation")?;
        let current_phase_warning =
            correlation.is_some_and(|c| c < INPUT_PHASE_WARNING_CORRELATION);
        let phase_rescue_strategy = snap_opt_str(snapshot, "input_phase_rescue_strategy")?
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "none".to_string());
        let phase_rescue_active = phase_rescue_strategy != "none";
        let present = snapshot.getattr("present")?;
        let output_recovery_events = if present.contains("output_recovery_event_count")? {
            snap_i64(snapshot, "output_recovery_event_count", 0)?
        } else {
            snap_i64(snapshot, "output_recovery_count", 0)?
        };
        let gate_chatter_count = snap_i64(snapshot, "gate_chatter_event_count", 0)?;
        let new_gate_chatter_observed = recent.contains("gate_chatter_event_count");
        let rt_error_name = snap_opt_str(snapshot, "rt_error_name")?;
        let rt_error_active = rt_error_name
            .as_deref()
            .is_some_and(|name| !name.is_empty() && name != "none");
        let limiter_history_db = snap_f64(snapshot, "limiter_gain_reduction_history_db", 0.0)?;
        let true_peak_limiter_history_db =
            snap_f64(snapshot, "output_true_peak_gain_reduction_history_db", 0.0)?;
        let headroom = snap_opt_f64(snapshot, "output_true_peak_headroom_db")?;
        let rumble = snap_bool(snapshot, "input_cleanup_rumble_detected")?;
        let hum = snap_bool(snapshot, "input_cleanup_hum_detected")?;
        let cleanup_mode = snap_opt_str(snapshot, "input_cleanup_mode")?
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "off".to_string());
        let input_crest = float_or_none(&snapshot.getattr("input_crest_factor_db")?);

        let (mut input_text, input_state) = input_health_state_core(
            r_input_rms_db,
            r_input_peak_db,
            r_input_fs,
            phase_rescue_active,
            rumble,
            hum,
            &cleanup_mode,
            input_crest,
        );
        if phase_rescue_active {
            let fix = phase_fix_label(&phase_rescue_strategy);
            input_text = format!("Input: PHASE FIX ACTIVE ({fix})");
        }
        chips.set_item(
            "input_health_label",
            make_chip(py, input_text, &input_state, None)?,
        )?;

        let out_tp = float_or_none(&snapshot.getattr("output_true_peak_db")?);
        let out_lufs = float_or_none(&snapshot.getattr("output_short_term_lufs")?);
        let out_hr = headroom.filter(|v| v.is_finite());
        let out_lim_h = limiter_history_db.is_finite().then_some(limiter_history_db);
        let out_tp_lim_h = true_peak_limiter_history_db
            .is_finite()
            .then_some(true_peak_limiter_history_db);
        let (output_text, output_state) = output_health_state_core(
            r_output_rms_db,
            r_output_fs,
            r_limiter_enabled,
            r_output_peak_db,
            new_output_true_peak_observed,
            out_tp,
            out_hr,
            out_lufs,
            out_lim_h,
            out_tp_lim_h,
            r_output_muted,
        );
        chips.set_item(
            "output_health_label",
            make_chip(py, output_text, &output_state, None)?,
        )?;

        // Gate hold detector
        let gate_gain_db = float_or_none(&snapshot.getattr("gate_gain_db")?);
        let gate_detector_db = float_or_none(&snapshot.getattr("gate_detector_db")?);
        let gate_threshold = 4.0_f64.max(0.85 * active_gate_range_db);
        let (gate_hold_since, gate_hold_loud_at, gate_hold_db) =
            match (gate_gain_db, gate_detector_db) {
                (Some(g), Some(det)) if -g >= gate_threshold => {
                    let (mut since, mut loud_at) = (m_gate_hold_since, m_gate_hold_loud_at);
                    if let Some(last) = loud_at {
                        if now - last > GATE_HOLD_GRACE_SECONDS {
                            since = None;
                            loud_at = None;
                        }
                    }
                    if det >= GATE_HOLD_LOUD_DB {
                        if since.is_none() {
                            since = Some(now);
                        }
                        loud_at = Some(now);
                    }
                    let held = match (since, loud_at) {
                        (Some(s), Some(l)) if l - s >= GATE_HOLD_SECONDS => Some(-g),
                        _ => None,
                    };
                    (since, loud_at, held)
                }
                _ => (None, None, None),
            };
        let gate_auto_relax = snap_bool(snapshot, "gate_auto_relax_active")?;
        let gate_chip = if gate_auto_relax {
            make_chip(
                py,
                format!(
                    "Gate: EASED ({})",
                    plural(gate_chatter_count as f64, "time", None)
                ),
                "warn",
                None,
            )?
        } else if new_gate_chatter_observed {
            make_chip(
                py,
                format!(
                    "Gate: CHATTERING ({})",
                    plural(gate_chatter_count as f64, "time", None)
                ),
                "warn",
                None,
            )?
        } else if let (Some(held_db), Some(since)) = (gate_hold_db, gate_hold_since) {
            make_chip(
                py,
                format!(
                    "Gate: NO SPEECH HEARD ({held_db:.0} dB down for {:.0} s)",
                    now - since
                ),
                "info",
                None,
            )?
        } else {
            make_chip(py, "Gate: OK".to_string(), "ok", None)?
        };
        chips.set_item("gate_health_label", gate_chip)?;

        // Device activity
        let ages = [r_in_age, r_out_age];
        let callback_ages: Vec<u64> = ages
            .into_iter()
            .flatten()
            .filter(|&a| a < NO_CALLBACK_YET)
            .collect();
        let not_started = ages.contains(&Some(NO_CALLBACK_YET));
        let (device_wait_since, start_overdue) = if not_started && r_processing {
            let ws = m_wait_since.unwrap_or(now);
            (Some(ws), now - ws >= DEVICE_STARTUP_GRACE_SECONDS)
        } else {
            (None, false)
        };
        let callback_chip = if callback_ages.is_empty() && !not_started {
            make_chip(py, "Device activity: --".to_string(), "idle", None)?
        } else {
            let slowest = callback_ages.iter().copied().max().unwrap_or(0);
            let state = if slowest > DEVICE_ACTIVITY_BAD_MS as u64 {
                "bad"
            } else if slowest > DEVICE_ACTIVITY_WARN_MS as u64 || start_overdue {
                "warn"
            } else if !callback_ages.is_empty() {
                "ok"
            } else {
                "idle"
            };
            let text = format!(
                "Device activity: input {}, output {}",
                ago_text(r_in_age, false),
                ago_text(r_out_age, true)
            );
            make_chip(py, text, state, None)?
        };
        chips.set_item("callback_health_label", callback_chip)?;

        // Dropouts
        let mut underrun_text = format!("Dropouts: {underruns}");
        if underrun_streak != 0 {
            underrun_text.push_str(&format!(" ({underrun_streak} in a row)"));
        }
        chips.set_item(
            "underrun_health_label",
            make_chip(
                py,
                underrun_text,
                if underrun_streak != 0 || new_underruns_observed {
                    "warn"
                } else {
                    "ok"
                },
                None,
            )?,
        )?;

        // Drops summary & technical tooltip
        let dropped = snap_i64(snapshot, "input_dropped_samples", 0)?;
        let restart_count = snap_i64(snapshot, "stream_restart_count", 0)?;
        let mut dropped_bits = vec![
            format!(
                "Drops: {}",
                snap_counter_str(snapshot, "input_dropped_samples")?
            ),
            format!("U:{}", snap_counter_str(snapshot, "output_underrun_total")?),
            format!("L:{}", snap_counter_str(snapshot, "lock_contention_count")?),
            format!(
                "NF:{}",
                snap_counter_str(snapshot, "suppressor_non_finite_count")?
            ),
            format!("RS:{}", snap_counter_str(snapshot, "stream_restart_count")?),
        ];
        if underrun_streak != 0 {
            dropped_bits.push(format!("US:{underrun_streak}"));
        }
        if phase_warning_count != 0 {
            dropped_bits.push(format!("PH:{phase_warning_count}"));
        }
        if let Some(corr) = correlation {
            dropped_bits.push(format!("COR:{corr:.2}"));
        }
        for (key, label) in INPUT_TOKENS.iter().chain(ENGINE_TOKENS.iter()) {
            let value = snap_reported(snapshot, key)?;
            if let Some(formatted) = format_diagnostic_value(&value)? {
                dropped_bits.push(format!("{label}:{formatted}"));
            }
        }
        if let Some(ref status) = in_raw_status {
            dropped_bits.push(format!("IRM:{status}"));
        }
        if let Some(code) = in_raw_hr {
            dropped_bits.push(format!("IRMH:0x{code:08X}"));
        }
        if let Some(ref status) = out_raw_status {
            dropped_bits.push(format!("ORM:{status}"));
        }
        if let Some(code) = out_raw_hr {
            dropped_bits.push(format!("ORMH:0x{code:08X}"));
        }
        if rt_error_active {
            if let Some(ref name) = rt_error_name {
                dropped_bits.push(format!("RT:{name}"));
            }
        }

        let non_gate_recent = recent.iter().any(|e| e != "gate_chatter_event_count");
        let attention = [
            (non_gate_recent, "the audio engine reported a fault"),
            (r_recovery_pending, "a restart is pending"),
            (
                underrun_streak > 0 || new_underruns_observed,
                "the output ran out of audio",
            ),
            (rt_error_active, "the audio engine reported an error"),
            (
                new_output_true_peak_observed,
                "the output went above its ceiling",
            ),
            (
                new_gate_chatter_observed || gate_auto_relax,
                "the gate is chattering",
            ),
            (
                phase_rescue_active || current_phase_warning || new_phase_warning_observed,
                "the microphone channels cancel each other",
            ),
            (rumble, "low rumble was detected"),
            (
                limiter_history_db >= 6.0 || true_peak_limiter_history_db >= 3.0,
                "the limiter is working hard",
            ),
            (
                headroom.is_some_and(|h| h < 0.75),
                "the output has little headroom",
            ),
        ];
        let first_cause = attention
            .iter()
            .find_map(|(active, cause)| active.then_some(*cause));
        let dropped_summary = if let Some(cause) = first_cause {
            if dropped == 0 && underruns == 0 && restart_count == 0 {
                format!("Drops: nothing dropped, but {cause}")
            } else {
                format!(
                    "Drops: {} dropped, {}, {} (needs attention: {cause})",
                    plural(dropped as f64, "sample", None),
                    plural(underruns as f64, "dropout", None),
                    plural(restart_count as f64, "restart", None),
                )
            }
        } else {
            format!(
                "Drops: {} dropped, {}, {}",
                plural(dropped as f64, "sample", None),
                plural(underruns as f64, "dropout", None),
                plural(restart_count as f64, "restart", None),
            )
        };
        let dropped_tip = format!(
            "{dropped_tooltip_base}\n\nTechnical counters (for support reports):\n{}",
            dropped_bits.join(" | ")
        );
        chips.set_item(
            "dropped_label",
            make_chip(
                py,
                dropped_summary,
                if first_cause.is_some() { "warn" } else { "ok" },
                Some(dropped_tip),
            )?,
        )?;

        // Messages & backend chip
        let mut messages: Vec<(String, i64)> = Vec::new();
        let noise_drops = snap_i64(snapshot, "noise_selection_dropped_count", 0)?;
        if noise_drops > m_noise_drops {
            messages.push((NOISE_SELECTION_DROPPED_WARNING.to_string(), 8000));
        }
        let noise_model =
            snap_opt_str(snapshot, "noise_model")?.unwrap_or_else(|| "rnnoise".to_string());
        let noise_available = snap_bool(snapshot, "noise_backend_available")?;
        let noise_failed = snap_bool(snapshot, "noise_backend_failed")?;
        let noise_error = snap_opt_str(snapshot, "noise_backend_error")?;
        let mut backend_warning = m_backend_warning;
        if noise_model != "rnnoise" && (noise_failed || !noise_available) {
            let mut warning = BACKEND_STOPPED_WARNING.to_string();
            if let Some(ref err) = noise_error {
                if !err.is_empty() {
                    warning.push_str(&format!(" Details: {err}"));
                }
            }
            if backend_warning.as_deref() != Some(&warning) {
                messages.push((warning.clone(), 6000));
                backend_warning = Some(warning);
            }
        } else if noise_available {
            backend_warning = None;
        }

        let mut backend_bits = vec![
            noise_model,
            if noise_available {
                "working"
            } else if noise_failed {
                "failed"
            } else {
                "not available"
            }
            .to_string(),
        ];
        let nf_count = snap_i64(snapshot, "suppressor_non_finite_count", 0)?;
        if nf_count != 0 {
            backend_bits.push(format!(
                "{} replaced",
                plural(nf_count as f64, "invalid sample", None)
            ));
        }
        if noise_error.as_deref().is_some_and(|e| !e.is_empty()) {
            backend_bits.push("reported an error".to_string());
        }
        if input_resampler_active {
            backend_bits.push("resampling input".to_string());
        }
        if output_resampler_active {
            backend_bits.push("resampling output".to_string());
        }
        chips.set_item(
            "backend_diag_label",
            make_chip(
                py,
                format!("Backend: {}", backend_bits.join(", ")),
                if noise_available { "ok" } else { "warn" },
                None,
            )?,
        )?;

        // Recovery chip
        let recovery_suppressed = snap_bool(snapshot, "recovery_suppressed")?;
        let mut recovery_bits = vec![
            plural(restart_count as f64, "restart", None),
            plural(
                output_recovery_events as f64,
                "output recovery",
                Some("output recoveries"),
            ),
        ];
        if recovery_suppressed {
            recovery_bits.push("paused during setup".to_string());
        }
        let recent_recovery = RECOVERY_EVENTS.iter().any(|e| recent.contains(*e));
        if r_recovery_pending {
            recovery_bits.push("restart pending".to_string());
        } else if recent_recovery {
            recovery_bits.push("restarted just now".to_string());
        }
        let last_reason = snap_opt_str(snapshot, "last_restart_reason")?;
        let recovery_tip = match last_reason.as_deref().filter(|s| !s.is_empty()) {
            Some(reason) => format!("Last recovery: {reason}"),
            None => "No recovery recorded.".to_string(),
        };
        let recovery_state = if r_recovery_pending || recent_recovery {
            "warn"
        } else if recovery_suppressed {
            "info"
        } else {
            "ok"
        };
        chips.set_item(
            "recovery_diag_label",
            make_chip(
                py,
                format!("Recovery: {}", recovery_bits.join(", ")),
                recovery_state,
                Some(recovery_tip),
            )?,
        )?;

        let out_memory = PyDict::new(py);
        out_memory.set_item("output_underrun_total", underruns)?;
        out_memory.set_item("input_phase_warning_count", phase_warning_count)?;
        out_memory.set_item("output_true_peak_event_count", true_peak_count)?;
        out_memory.set_item("device_wait_since", device_wait_since)?;
        out_memory.set_item("noise_drops_seen", noise_drops)?;
        out_memory.set_item("backend_warning", backend_warning)?;
        out_memory.set_item("gate_hold_since", gate_hold_since)?;
        out_memory.set_item("gate_hold_loud_at", gate_hold_loud_at)?;

        let result = PyDict::new(py);
        result.set_item("chips", chips)?;
        result.set_item("messages", messages)?;
        result.set_item("memory", out_memory)?;
        Ok(result.unbind())
    })
}

#[pyfunction]
#[pyo3(signature = (rows, mute_error=false, idle_advice="Start processing to see audio health.", sound_settings=None))]
pub fn health_summary(
    rows: Vec<(String, String)>,
    mute_error: bool,
    idle_advice: &str,
    sound_settings: Option<&str>,
) -> PyResult<(String, String, String)> {
    catch_panic(|| {
        let mut has_bad = false;
        let mut has_warn = false;
        let mut has_ok = false;
        let mut bad_issue: Option<&str> = None;
        let mut warn_issue: Option<&str> = None;
        for (text, state) in &rows {
            match state.as_str() {
                "bad" => {
                    has_bad = true;
                    if bad_issue.is_none() {
                        bad_issue = Some(text.as_str());
                    }
                }
                "warn" => {
                    has_warn = true;
                    if warn_issue.is_none() {
                        warn_issue = Some(text.as_str());
                    }
                }
                "ok" => has_ok = true,
                _ => {}
            }
        }
        let mut state = if has_bad {
            "bad"
        } else if has_warn {
            "warn"
        } else if has_ok {
            "ok"
        } else {
            "idle"
        };
        if mute_error && (state == "ok" || state == "idle") {
            state = "warn";
        }
        let issue = bad_issue.or(warn_issue);
        let settings = sound_settings.unwrap_or(default_sound_settings());
        let mut advice = issue
            .map(|i| advice_for_core(i, settings))
            .unwrap_or_default();
        if advice.is_empty() {
            advice = match state {
                "ok" => "Everything looks fine.".to_string(),
                "idle" => idle_advice.to_string(),
                _ => "Check the items marked below.".to_string(),
            };
        }
        let summary_text = match issue {
            Some(text) => text.to_string(),
            None => format!("Health: {}", state.to_uppercase()),
        };
        Ok((summary_text, state.to_string(), advice))
    })
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("HEALTH_PEAK_WINDOW_SECONDS", HEALTH_PEAK_WINDOW_SECONDS)?;
    m.add("DEVICE_ACTIVITY_WARN_MS", DEVICE_ACTIVITY_WARN_MS)?;
    m.add("DEVICE_ACTIVITY_BAD_MS", DEVICE_ACTIVITY_BAD_MS)?;
    m.add("NO_CALLBACK_YET", NO_CALLBACK_YET)?;
    m.add("DEVICE_STARTUP_GRACE_SECONDS", DEVICE_STARTUP_GRACE_SECONDS)?;
    m.add(
        "INPUT_PHASE_WARNING_CORRELATION",
        INPUT_PHASE_WARNING_CORRELATION,
    )?;
    m.add(
        "NOISE_SELECTION_DROPPED_WARNING",
        NOISE_SELECTION_DROPPED_WARNING,
    )?;
    m.add("INPUT_PEAK_WARN_DB", INPUT_PEAK_WARN_DB)?;
    m.add("INPUT_PEAK_TARGET_DB", INPUT_PEAK_TARGET_DB)?;
    m.add("OUTPUT_PEAK_TARGET_DB", OUTPUT_PEAK_TARGET_DB)?;
    m.add("DEFAULT_GATE_RANGE_DB", DEFAULT_GATE_RANGE_DB)?;
    m.add("DEFAULT_SAMPLE_RATE", DEFAULT_SAMPLE_RATE)?;
    m.add("GATE_HOLD_LOUD_DB", GATE_HOLD_LOUD_DB)?;
    m.add("GATE_HOLD_SECONDS", GATE_HOLD_SECONDS)?;
    m.add("GATE_HOLD_GRACE_SECONDS", GATE_HOLD_GRACE_SECONDS)?;
    m.add_class::<RecentStreamHealth>()?;
    m.add_function(wrap_pyfunction!(gate_hold_attenuation_db, m)?)?;
    m.add_function(wrap_pyfunction!(health_buffer_chip, m)?)?;
    m.add_function(wrap_pyfunction!(py_plural, m)?)?;
    m.add_function(wrap_pyfunction!(input_health_state, m)?)?;
    m.add_function(wrap_pyfunction!(output_health_state, m)?)?;
    m.add_function(wrap_pyfunction!(advice_for, m)?)?;
    m.add_function(wrap_pyfunction!(diagnostic_tokens, m)?)?;
    m.add_function(wrap_pyfunction!(runtime_health, m)?)?;
    m.add_function(wrap_pyfunction!(health_summary, m)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn input_and_output_health_states_and_advice_match_spec() {
        assert_eq!(
            input_health_state_core(
                Some(-20.0),
                Some(-2.96),
                0,
                false,
                false,
                false,
                "off",
                None
            ),
            (
                "Input: OK (-20 dB average, peaks -3.0 dB)".to_string(),
                "ok".to_string()
            )
        );
        assert_eq!(
            input_health_state_core(
                Some(-20.0),
                Some(-2.94),
                0,
                false,
                false,
                false,
                "off",
                None
            ),
            (
                "Input: PEAKS TOO HIGH (-2.9 dB)".to_string(),
                "warn".to_string()
            )
        );
        assert_eq!(
            output_health_state_core(
                Some(-0.4),
                false,
                true,
                None,
                false,
                None,
                None,
                None,
                Some(0.0),
                Some(0.0),
                false
            ),
            ("Output: VERY LOUD (0 dB)".to_string(), "warn".to_string())
        );
        let advice = advice_for_core("Input: PEAKS TOO HIGH (-0.3 dB)", "Windows");
        assert!(advice.contains("Input peaks at -0.3 dB"));
        assert!(advice.contains("about 6 dB in Windows"));
        assert_eq!(
            advice_for_core(
                "Drops: 0 samples dropped, 0 dropouts, 0 restarts",
                "Windows"
            ),
            ""
        );
    }

    #[test]
    fn stream_health_resets_counter_and_expires_after_5s() {
        let mut h = RecentStreamHealth::default();
        let mut m = HashMap::new();
        m.insert("gate_chatter_event_count".to_string(), 12);
        assert!(h.observe_map(&m, 0.0).contains("gate_chatter_event_count"));
        assert!(h.observe_map(&m, 4.9).contains("gate_chatter_event_count"));
        assert!(!h.observe_map(&m, 5.0).contains("gate_chatter_event_count"));
        m.insert("gate_chatter_event_count".to_string(), 15);
        assert!(h.observe_map(&m, 6.0).contains("gate_chatter_event_count"));
        m.insert("gate_chatter_event_count".to_string(), 0);
        assert!(!h.observe_map(&m, 6.5).contains("gate_chatter_event_count"));
    }

    #[test]
    fn raw_mode_note_formats_hex_hresults_and_hides_not_requested() {
        assert_eq!(format_raw_mode_note("Input", "not_requested", None), None);
        assert_eq!(format_raw_mode_note("Output", "", None), None);
        assert_eq!(
            format_raw_mode_note("Output", "raw_accepted", Some(0)),
            Some("Output RAW mode: active (HRESULT 0x00000000).".to_string())
        );
        assert_eq!(
            format_raw_mode_note(
                "Input",
                "raw_rejected_fallback",
                Some((-2_004_287_474_i32) as u32)
            ),
            Some(
                "Input RAW mode: rejected, using default shared mode (HRESULT 0x8889000E)."
                    .to_string()
            )
        );
        assert_eq!(
            format_raw_mode_note(
                "Output",
                "raw_interface_unavailable",
                Some((-2_147_467_262_i32) as u32)
            ),
            Some("Output RAW mode: interface unavailable (HRESULT 0x80004002).".to_string())
        );
    }

    #[test]
    fn latency_details_clarify_calibrated_input_and_resampling_tip() {
        let mut uncalibrated = String::from("Base");
        append_latency_details(&mut uncalibrated, 0.0, Some(9.4), false, false);
        assert_eq!(uncalibrated, "Base\n\nInput device latency: 9.4 ms.");

        let mut calibrated = String::from("Base");
        append_latency_details(&mut calibrated, 24.0, Some(9.4), false, false);
        assert_eq!(
            calibrated,
            "Base\n\nInput device latency: 9.4 ms (included in calibrated route)."
        );

        let mut resampled_in = String::from("Base");
        append_latency_details(&mut resampled_in, 0.0, None, true, false);
        assert_eq!(resampled_in, format!("Base{RESAMPLER_LATENCY_TIP}"));

        let mut resampled_out = String::from("Base");
        append_latency_details(&mut resampled_out, 24.0, Some(8.0), false, true);
        assert_eq!(
            resampled_out,
            format!(
                "Base\n\nInput device latency: 8.0 ms (included in calibrated route).{RESAMPLER_LATENCY_TIP}"
            )
        );
    }
}
