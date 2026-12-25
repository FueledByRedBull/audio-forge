//! User-facing explanations for Auto-EQ diagnostic decisions.

use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PyList, PyModule, PyTuple};

use crate::app_logic::{default_sound_settings, strict_number_or_none};
use crate::catch_panic;

const REMOVED_REASON: &str = "headroom validation removed the usable correction";
const REDUCED_REASON: &str = "headroom validation reduced the fitted correction";
const DECLINED_REASON: &str = "no safe candidate remained after full-chain headroom validation";
const KEPT_REDUCED_MESSAGE: &str =
    "The correction was made gentler so it leaves no less room than your current EQ.";

const REASON_MESSAGES: [(&str, (&str, &str)); 16] = [
    (
        "insufficient repeatable voiced windows",
        (
            "insufficient_coverage",
            "Not enough repeatable speech was captured to support correction. \
Record again and read the whole passage at a steady volume.",
        ),
    ),
    (
        "capture quality score is too low",
        (
            "unusable_capture",
            "The recording was too inconsistent or unclear to base a correction on. \
Record again in a quieter room, closer to the microphone.",
        ),
    ),
    (
        "noise-referenced SNR is too low",
        (
            "unusable_capture",
            "Your voice was too close to the background noise in the recording. \
Move closer to the microphone or record in a quieter room.",
        ),
    ),
    (
        "room-noise reference is invalid",
        (
            "invalid_noise_reference",
            "The room-noise reference did not match a usable quiet capture. \
Record again while the room is quiet.",
        ),
    ),
    (
        "overall confidence is below full-strength threshold",
        (
            "conservative_success",
            "The recording was only fair, so a gentler correction was kept.",
        ),
    ),
    (
        "validation reduced the fitted correction",
        (
            "conservative_success",
            "The full correction was not safe or did not help enough, so a gentler one is offered.",
        ),
    ),
    (
        "room-noise reference is questionable",
        (
            "invalid_noise_reference",
            "The room-noise reference was usable only with conservative limits.",
        ),
    ),
    (
        REDUCED_REASON,
        (
            "conservative_success",
            "The correction was made gentler to leave enough headroom.",
        ),
    ),
    (
        REMOVED_REASON,
        (
            "headroom_limited",
            "Not enough headroom was left for a useful correction.",
        ),
    ),
    (
        DECLINED_REASON,
        (
            "headroom_limited",
            "The correction would leave less room than your current EQ does.",
        ),
    ),
    (
        "no validated correction improved the target safely",
        (
            "no_safe_improvement",
            "No correction that passes the safety checks brings your voice closer to the tone preset.",
        ),
    ),
    (
        "constrained gain solve produced no safe correction",
        (
            "fit_failed",
            "The tone fit could not settle on a correction that stays within the safety limits.",
        ),
    ),
    (
        "nonlinear EQ solve used its bounded best estimate",
        (
            "conservative_success",
            "The tone fit settled on its closest safe result, so the correction is gentler than the preset asks for.",
        ),
    ),
    (
        "constrained gain solve used its feasible projection",
        (
            "conservative_success",
            "The tone fit had to stay inside the safety limits, so the correction is gentler than the preset asks for.",
        ),
    ),
    (
        "incumbent EQ is unavailable for full-chain validation",
        (
            "headroom_unverified",
            "AudioForge could not read your current EQ, so it could not confirm the correction is safe. \
Close and reopen the window, then record again.",
        ),
    ),
    (
        "complete-chain settings are unavailable",
        (
            "headroom_unverified",
            "AudioForge could not read your current output settings, so it could not confirm the \
correction is safe. Close and reopen the window, then record again.",
        ),
    ),
];

const HEADROOM_FAILURE_PREFIXES: [&str; 2] = [
    "Full-chain headroom validation failed",
    "native full-chain headroom validation failed",
];

const HEADROOM_FAILURE_MESSAGE: (&str, &str) = (
    "headroom_unverified",
    "AudioForge could not confirm the correction is safe for the output level. \
Restart processing and record again.",
);

pub fn reason_message_core(reason: &str) -> Option<(&'static str, &'static str)> {
    for &(key, mapped) in &REASON_MESSAGES {
        if key == reason {
            return Some(mapped);
        }
    }
    if HEADROOM_FAILURE_PREFIXES
        .iter()
        .any(|prefix| reason.starts_with(prefix))
    {
        return Some(HEADROOM_FAILURE_MESSAGE);
    }
    None
}

#[pyfunction]
pub fn auto_eq_reason_message(reason: &str) -> PyResult<Option<(String, String)>> {
    catch_panic(|| Ok(reason_message_core(reason).map(|(c, m)| (c.to_string(), m.to_string()))))
}

#[pyfunction]
#[pyo3(signature = (profile=None))]
pub fn auto_eq_target_profile_text(profile: Option<&Bound<'_, PyAny>>) -> PyResult<String> {
    catch_panic(|| {
        let Some(obj) = profile else {
            return Ok("--".to_string());
        };
        let Ok(text) = obj.extract::<String>() else {
            return Ok("--".to_string());
        };
        let (preset, rest) = match text.split_once(':') {
            Some((p, r)) => (p, r),
            None => (text.as_str(), ""),
        };
        let mode = rest.split_once(':').map(|(m, _)| m).unwrap_or(rest);
        let label = match mode {
            "adaptive" => Some("Subtle"),
            "static" => Some("Full strength"),
            _ => None,
        };
        Ok(match label {
            Some(l) => format!("{preset}, {l}"),
            None => text,
        })
    })
}

fn string_list_from_obj(value: Option<Bound<'_, PyAny>>) -> Vec<String> {
    let Some(obj) = value else {
        return Vec::new();
    };
    if !(obj.is_instance_of::<PyList>() || obj.is_instance_of::<PyTuple>()) {
        return Vec::new();
    }
    let Ok(iter) = obj.try_iter() else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for item in iter.flatten() {
        if let Ok(s) = item.extract::<String>() {
            out.push(s);
        }
    }
    out
}

fn is_mapping(py: Python<'_>, value: &Bound<'_, PyAny>) -> bool {
    if value.is_instance_of::<PyDict>() {
        return true;
    }
    py.import("collections.abc")
        .and_then(|m| m.getattr("Mapping"))
        .and_then(|cls| value.is_instance(&cls))
        .unwrap_or(false)
}

#[pyfunction]
#[pyo3(signature = (diagnostics=None))]
pub fn auto_eq_explain(
    py: Python<'_>,
    diagnostics: Option<&Bound<'_, PyAny>>,
) -> PyResult<(String, String, Vec<String>, String)> {
    catch_panic(|| {
        let Some(diag) = diagnostics else {
            return Ok((
                "not_run".to_string(),
                "No calibration result".to_string(),
                Vec::new(),
                "idle".to_string(),
            ));
        };
        if !diag.is_truthy()? {
            return Ok((
                "not_run".to_string(),
                "No calibration result".to_string(),
                Vec::new(),
                "idle".to_string(),
            ));
        }

        let get_opt = |key: &str| -> PyResult<Option<Bound<'_, PyAny>>> {
            let val = diag.call_method1("get", (key,))?;
            Ok(if val.is_none() { None } else { Some(val) })
        };

        let status = get_opt("recommendation_status")?.and_then(|v| v.extract::<String>().ok());
        let mut raw_reasons = string_list_from_obj(get_opt("abstention_reasons")?);
        raw_reasons.extend(string_list_from_obj(get_opt("recommendation_reasons")?));

        let headroom = get_opt("headroom_validation")?;
        let kept_over_rule = match headroom {
            Some(ref hr) if is_mapping(py, hr) => {
                hr.call_method1("get", ("status",))?
                    .extract::<String>()
                    .ok()
                    .as_deref()
                    == Some("risk_not_worsened")
            }
            _ => false,
        };
        if raw_reasons.iter().any(|r| r == DECLINED_REASON) {
            raw_reasons.retain(|r| r != REMOVED_REASON);
        }

        let mut mapped_codes: Vec<String> = Vec::new();
        let mut details: Vec<String> = Vec::new();
        for reason in &raw_reasons {
            let mut mapped = reason_message_core(reason);
            if reason == REDUCED_REASON && kept_over_rule {
                mapped = Some(("conservative_success", KEPT_REDUCED_MESSAGE));
            }
            match mapped {
                Some((code, msg)) => {
                    if !mapped_codes.iter().any(|c| c == code) {
                        mapped_codes.push(code.to_string());
                    }
                    if !details.iter().any(|d| d == msg) {
                        details.push(msg.to_string());
                    }
                }
                None => {
                    if !details.iter().any(|d| d == reason) {
                        details.push(reason.clone());
                    }
                }
            }
        }

        let low_band_count = match get_opt("low_confidence_active_bands")? {
            Some(v) if !v.is_instance_of::<pyo3::types::PyBool>() => {
                v.extract::<i64>().unwrap_or(0)
            }
            _ => 0,
        };
        if low_band_count > 0 {
            mapped_codes.push("low_band_reliability".to_string());
            details.push(format!(
                "{low_band_count} unsupported frequency {} left unchanged.",
                if low_band_count == 1 {
                    "band was"
                } else {
                    "bands were"
                }
            ));
        }

        let mut mud_detail: Option<String> = None;
        if let Some(mud) = get_opt("dynamic_mud_proposal")? {
            if is_mapping(py, &mud) {
                let enabled = mud.call_method1("get", ("enabled",))?;
                if enabled.is_instance_of::<PyBool>() && enabled.is_truthy()? {
                    let range_db = strict_number_or_none(&mud.call_method1("get", ("range_db",))?);
                    let freq_hz =
                        strict_number_or_none(&mud.call_method1("get", ("frequency_hz",))?);
                    if let (Some(r), Some(f)) = (range_db, freq_hz) {
                        mud_detail = Some(format!(
                            "Dynamic mud control: up to {r:.1} dB around {f:.0} Hz when low-mid boom builds up."
                        ));
                    }
                }
            }
        }

        match status.as_deref() {
            Some("abstain") => {
                let primary = mapped_codes
                    .first()
                    .cloned()
                    .unwrap_or_else(|| "unusable_capture".to_string());
                let out_details = if details.is_empty() {
                    vec!["The capture did not support a safe correction.".to_string()]
                } else {
                    details
                };
                Ok((
                    primary,
                    "No correction applied".to_string(),
                    out_details,
                    "bad".to_string(),
                ))
            }
            Some("reduced") => {
                let mut out_details = if details.is_empty() {
                    vec!["AudioForge made the correction gentler to keep it safe.".to_string()]
                } else {
                    details
                };
                if let Some(mud) = mud_detail {
                    out_details.push(mud);
                }
                let primary = mapped_codes
                    .first()
                    .cloned()
                    .unwrap_or_else(|| "conservative_success".to_string());
                Ok((
                    primary,
                    "Conservative correction ready".to_string(),
                    out_details,
                    "warn".to_string(),
                ))
            }
            Some("apply") => {
                if low_band_count > 0 {
                    if let Some(mud) = mud_detail {
                        details.push(mud);
                    }
                    Ok((
                        "low_band_reliability".to_string(),
                        "Correction ready with unsupported bands skipped".to_string(),
                        details,
                        "ok".to_string(),
                    ))
                } else {
                    let mut out_details = vec![
                        "Every band that changed is well supported by your recording.".to_string(),
                    ];
                    if let Some(mud) = mud_detail {
                        out_details.push(mud);
                    }
                    Ok((
                        "correction_ready".to_string(),
                        "Correction ready".to_string(),
                        out_details,
                        "ok".to_string(),
                    ))
                }
            }
            _ => Ok((
                "unknown".to_string(),
                "Calibration result unavailable".to_string(),
                vec!["The result did not say whether a correction is safe.".to_string()],
                "idle".to_string(),
            )),
        }
    })
}

#[allow(clippy::too_many_arguments)]
#[pyfunction]
#[pyo3(signature = (
    headroom,
    chain,
    proposed,
    shortfall_db=None,
    excess_split_db=None,
    sound_settings=None,
))]
pub fn auto_eq_headroom_advice(
    py: Python<'_>,
    headroom: Option<&Bound<'_, PyAny>>,
    chain: Option<&Bound<'_, PyAny>>,
    proposed: bool,
    shortfall_db: Option<i64>,
    excess_split_db: Option<(f64, f64)>,
    sound_settings: Option<&str>,
) -> PyResult<String> {
    catch_panic(|| {
        let Some(hr) = headroom else {
            return Ok(String::new());
        };
        if !is_mapping(py, hr) {
            return Ok(String::new());
        }
        let auth = hr.call_method1("get", ("authoritative",))?;
        if !(auth.is_instance_of::<PyBool>() && auth.is_truthy()?) {
            return Ok(String::new());
        }
        let scale = hr
            .call_method1("get", ("gain_scale",))
            .ok()
            .and_then(|v| {
                if v.is_instance_of::<pyo3::types::PyBool>() {
                    None
                } else {
                    v.extract::<f64>().ok()
                }
            })
            .unwrap_or(0.0);
        let status = hr
            .call_method1("get", ("status",))?
            .extract::<String>()
            .ok();
        let active = matches!(
            status.as_deref(),
            Some("risk_not_worsened") | Some("risk_worse")
        ) || (status.as_deref() == Some("safe") && scale < 0.70);
        if !active {
            return Ok(String::new());
        }

        let settings = sound_settings.unwrap_or(default_sound_settings());
        let mut parts: Vec<String> = Vec::new();
        let incumbent = hr
            .call_method1("get", ("incumbent_excess_db",))
            .ok()
            .and_then(|v| {
                if v.is_instance_of::<pyo3::types::PyBool>() {
                    None
                } else {
                    v.extract::<f64>().ok()
                }
            });
        let over_rule = incumbent.is_some_and(|v| v > 0.0);
        if over_rule {
            let peak = hr
                .call_method1("get", ("incumbent_output_true_peak_db",))
                .ok()
                .and_then(|v| {
                    if v.is_instance_of::<pyo3::types::PyBool>() {
                        None
                    } else {
                        v.extract::<f64>().ok()
                    }
                });
            parts.push(
                if peak.is_some_and(|p| p > 0.0) {
                    "Your output already clips on loud peaks."
                } else {
                    "Your current settings already leave too little room for loud peaks."
                }
                .to_string(),
            );
        }
        if proposed && status.as_deref() == Some("risk_not_worsened") && scale >= 0.70 {
            parts.push("This EQ is no worse than your current one.".to_string());
        }

        let (comp_enabled, makeup, limiter_off) = if let Some(ch) = chain {
            if is_mapping(py, ch) {
                let comp = ch.call_method1("get", ("compressor",))?;
                let (c_en, c_mk) = if !comp.is_none() && comp.is_truthy()? && is_mapping(py, &comp)
                {
                    let en = comp.call_method1("get", ("enabled",))?;
                    let am = comp.call_method1("get", ("auto_makeup_enabled",))?;
                    (Some(en.clone()), en.is_truthy()? && am.is_truthy()?)
                } else {
                    (None, false)
                };
                let lim = ch.call_method1("get", ("limiter",))?;
                let lim_off = if !lim.is_none() && lim.is_truthy()? && is_mapping(py, &lim) {
                    let en = lim.call_method1("get", ("enabled",))?;
                    en.is_instance_of::<PyBool>() && !en.is_truthy()?
                } else {
                    false
                };
                (c_en, c_mk, lim_off)
            } else {
                (None, false, false)
            }
        } else {
            (None, false, false)
        };

        let mut shortfall = if comp_enabled
            .as_ref()
            .is_some_and(|v| v.is_instance_of::<PyBool>() && !v.is_truthy().unwrap_or(true))
        {
            shortfall_db
        } else {
            None
        };
        let (recording, boost) = if over_rule {
            (0.0, 0.0)
        } else {
            excess_split_db.unwrap_or((0.0, 0.0))
        };
        let boost_leads = boost > recording;
        if boost_leads {
            parts.push(format!(
                "Most of the shortfall comes from the correction's own boost \
({boost:.1} of {:.1} dB), not from your recording.",
                recording + boost
            ));
            if recording <= 0.0 {
                parts.push("Your microphone level is fine.".to_string());
                return Ok(parts.join(" "));
            }
            shortfall = shortfall.map(|_| recording.ceil() as i64);
        }

        let purpose = if proposed {
            if boost_leads {
                " to give your own peaks enough room"
            } else if scale < 1.0 {
                " to allow the full correction"
            } else {
                " to leave enough room"
            }
        } else {
            ", then record again"
        };
        let amount = shortfall
            .map(|s| format!(" by about {s} dB"))
            .unwrap_or_default();
        if makeup {
            parts.push(format!(
                "Lower the compressor's target loudness{amount}{purpose}. \
Automatic makeup would undo a lower microphone gain."
            ));
        } else {
            parts.push(format!(
                "Lower the microphone gain{amount} (in {settings} or on the microphone){purpose}."
            ));
        }
        if over_rule && limiter_off {
            parts.push(
                "Turning the limiter on would catch the peaks, \
but it would not make this check pass."
                    .to_string(),
            );
        }
        Ok(parts.join(" "))
    })
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(auto_eq_reason_message, m)?)?;
    m.add_function(wrap_pyfunction!(auto_eq_target_profile_text, m)?)?;
    m.add_function(wrap_pyfunction!(auto_eq_explain, m)?)?;
    m.add_function(wrap_pyfunction!(auto_eq_headroom_advice, m)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reason_messages_map_exact_and_prefixes() {
        assert_eq!(
            reason_message_core("room-noise reference is invalid").map(|(c, _)| c),
            Some("invalid_noise_reference")
        );
        assert_eq!(
            reason_message_core("Full-chain headroom validation failed: boom").map(|(c, _)| c),
            Some("headroom_unverified")
        );
        assert_eq!(reason_message_core("unknown"), None);
    }
}
