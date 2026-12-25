//! Microphone level-check classifier and timed level window.

use std::collections::VecDeque;

use pyo3::prelude::*;
use pyo3::types::{PyAny, PyModule};

use crate::app_logic::{default_sound_settings, fmt_num_no_neg_zero};
use crate::catch_panic;

pub const LEVEL_CHECK_SECONDS: f64 = 3.0;
pub const LEVEL_HOLD_SECONDS: f64 = 1.5;
pub const TARGET_PEAK_DB: f64 = -6.0;
pub const TARGET_SPEECH_DB: f64 = -25.0;
pub const ROOM_LOUD_DB: f64 = -35.0;
const SPEECH_FRAME_RANK: usize = 3;
const FRAME_SECONDS: f64 = 0.1;
const IGNORED_PEAK_SAMPLES: usize = 2;
const MAX_RAISE_DB: i32 = 30;
const MAX_PEAK_ABOVE_SPEECH_DB: f64 = 40.0;

/// Monotonic timestamped deque of level readings pruned to `hold_seconds`.
#[pyclass(name = "TimedLevelWindow", skip_from_py_object)]
#[derive(Debug, Clone)]
pub struct TimedLevelWindow {
    hold_seconds: f64,
    entries: VecDeque<(f64, f64)>,
    started_at: Option<f64>,
}

impl TimedLevelWindow {
    pub fn new_core(hold_seconds: f64) -> Self {
        Self {
            hold_seconds,
            entries: VecDeque::new(),
            started_at: None,
        }
    }

    pub fn prune_core(&mut self, now: f64) {
        let cutoff = now - self.hold_seconds;
        while let Some(&(ts, _)) = self.entries.front() {
            if ts < cutoff {
                self.entries.pop_front();
            } else {
                break;
            }
        }
    }

    pub fn append_core(&mut self, value: f64, now: f64) {
        if self.started_at.is_none() {
            self.started_at = Some(now);
        }
        self.entries.push_back((now, value));
        self.prune_core(now);
    }

    pub fn is_full_core(&mut self, now: f64) -> bool {
        let Some(started) = self.started_at else {
            return false;
        };
        if self.entries.is_empty() {
            return false;
        }
        self.prune_core(now);
        (now - started) >= self.hold_seconds && !self.entries.is_empty()
    }

    pub fn values_core(&mut self, now: Option<f64>) -> Vec<f64> {
        if let Some(ts) = now {
            self.prune_core(ts);
        }
        self.entries.iter().map(|&(_, v)| v).collect()
    }
}

#[pymethods]
impl TimedLevelWindow {
    #[new]
    #[pyo3(signature = (hold_seconds=LEVEL_HOLD_SECONDS))]
    fn new(hold_seconds: f64) -> PyResult<Self> {
        catch_panic(|| Ok(Self::new_core(hold_seconds)))
    }

    #[getter]
    fn hold_seconds(&self) -> PyResult<f64> {
        catch_panic(|| Ok(self.hold_seconds))
    }

    #[setter]
    fn set_hold_seconds(&mut self, value: f64) -> PyResult<()> {
        catch_panic(|| {
            self.hold_seconds = value;
            Ok(())
        })
    }

    fn append(&mut self, value: f64, now: f64) -> PyResult<()> {
        catch_panic(|| {
            self.append_core(value, now);
            Ok(())
        })
    }

    fn extend(&mut self, values: Vec<f64>, now: f64) -> PyResult<()> {
        catch_panic(|| {
            for v in values {
                self.append_core(v, now);
            }
            Ok(())
        })
    }

    fn prune(&mut self, now: f64) -> PyResult<()> {
        catch_panic(|| {
            self.prune_core(now);
            Ok(())
        })
    }

    fn clear(&mut self) -> PyResult<()> {
        catch_panic(|| {
            self.entries.clear();
            self.started_at = None;
            Ok(())
        })
    }

    fn is_full(&mut self, now: f64) -> PyResult<bool> {
        catch_panic(|| Ok(self.is_full_core(now)))
    }

    #[pyo3(signature = (now=None))]
    fn values(&mut self, now: Option<f64>) -> PyResult<Vec<f64>> {
        catch_panic(|| Ok(self.values_core(now)))
    }

    fn __len__(&self) -> PyResult<usize> {
        catch_panic(|| Ok(self.entries.len()))
    }

    fn __bool__(&self) -> PyResult<bool> {
        catch_panic(|| Ok(!self.entries.is_empty()))
    }
}

pub type VerdictTuple = (String, String, String, Option<f64>, Option<f64>, i32);

fn silent_message(again: &str) -> String {
    format!(
        "No sound came from the microphone. Check that it is not muted and \
that the right input is selected, then {again}."
    )
}

pub fn verdict_from_levels_core(
    peak_db: f64,
    speech_db: f64,
    too_quiet_db: f64,
    too_loud_db: f64,
    again: &str,
    clipped: bool,
    sound_settings: &str,
) -> VerdictTuple {
    if peak_db > too_loud_db {
        let lower = 1_i32.max((peak_db - TARGET_PEAK_DB - 0.05).ceil() as i32);
        let what = if clipped {
            format!(
                "Your voice is clipping (peaks reach {} dB)",
                fmt_num_no_neg_zero(peak_db, 1)
            )
        } else {
            format!(
                "Your voice peaks at {} dB, close to the limit",
                fmt_num_no_neg_zero(peak_db, 1)
            )
        };
        return (
            "too_hot".to_string(),
            format!(
                "{what}: lower the microphone level by about {lower} dB \
(in {sound_settings} or on the microphone), then {again}."
            ),
            "bad".to_string(),
            Some(peak_db),
            Some(speech_db),
            -lower,
        );
    }
    if speech_db < too_quiet_db {
        let heard = speech_db.floor() as i64;
        if peak_db - speech_db > MAX_PEAK_ABOVE_SPEECH_DB {
            return (
                "too_quiet".to_string(),
                format!(
                    "Little or no speech was heard: the loudest words were {heard} dB, and setup \
needs {too_quiet_db:.0} dB or louder to hear them above the room. \
Speak for the whole check, then {again}."
                ),
                "warn".to_string(),
                Some(peak_db),
                Some(speech_db),
                0,
            );
        }
        let least = (too_quiet_db - speech_db).ceil() as i32;
        if peak_db + least as f64 > too_loud_db {
            return (
                "too_quiet".to_string(),
                format!(
                    "Your voice is quiet: {heard} dB when you speak, and setup needs \
{too_quiet_db:.0} dB or louder to hear it above the room, but your loudest \
moments are already close to the limit, so a higher level would push them past it. \
Move closer to the microphone or speak more evenly, then {again}."
                ),
                "warn".to_string(),
                Some(peak_db),
                Some(speech_db),
                0,
            );
        }
        let needed = least.max(
            (TARGET_SPEECH_DB - speech_db)
                .min(TARGET_PEAK_DB - peak_db)
                .floor() as i32,
        );
        let raise_by = needed.min(MAX_RAISE_DB);
        let fix = if needed <= MAX_RAISE_DB {
            format!(
                "Raise the microphone level by about {raise_by} dB (in {sound_settings} or on the \
microphone) or move closer"
            )
        } else {
            format!(
                "Raise the microphone level as far as it goes (in {sound_settings} or on the \
microphone) and move closer"
            )
        };
        return (
            "too_quiet".to_string(),
            format!(
                "Your voice is quiet: {heard} dB when you speak, and setup needs \
{too_quiet_db:.0} dB or louder to hear it above the room. {fix}, then {again}."
            ),
            "warn".to_string(),
            Some(peak_db),
            Some(speech_db),
            raise_by,
        );
    }
    (
        "good".to_string(),
        format!(
            "The level is good: your voice peaks at {} dB.",
            fmt_num_no_neg_zero(peak_db, 1)
        ),
        "ok".to_string(),
        Some(peak_db),
        Some(speech_db),
        0,
    )
}

#[pyfunction]
#[pyo3(signature = (peak_db, speech_db, too_quiet_db=-40.0, too_loud_db=-3.0, again="check again", clipped=false, sound_settings=None))]
pub fn level_verdict_from_levels(
    peak_db: f64,
    speech_db: f64,
    too_quiet_db: f64,
    too_loud_db: f64,
    again: &str,
    clipped: bool,
    sound_settings: Option<&str>,
) -> PyResult<VerdictTuple> {
    catch_panic(|| {
        let settings = sound_settings.unwrap_or(default_sound_settings());
        Ok(verdict_from_levels_core(
            peak_db,
            speech_db,
            too_quiet_db,
            too_loud_db,
            again,
            clipped,
            settings,
        ))
    })
}

#[allow(clippy::too_many_arguments)]
pub fn verdict_from_samples_core(
    samples: &[f32],
    sample_rate: i64,
    clip_level: f64,
    silent: bool,
    clipped: bool,
    too_quiet_db: f64,
    too_loud_db: f64,
    again: &str,
    sound_settings: &str,
) -> VerdictTuple {
    if samples.is_empty() || samples.iter().any(|s| !s.is_finite()) {
        return (
            "unreadable".to_string(),
            "The recording could not be read. Check the level again.".to_string(),
            "bad".to_string(),
            None,
            None,
            0,
        );
    }
    if silent {
        return (
            "silent".to_string(),
            silent_message(again),
            "bad".to_string(),
            None,
            None,
            0,
        );
    }
    let mut magnitudes: Vec<f32> = if !clipped {
        let clip_f32 = clip_level as f32;
        let below: Vec<f32> = samples
            .iter()
            .map(|s| s.abs())
            .filter(|&m| m < clip_f32)
            .collect();
        if below.is_empty() {
            samples.iter().map(|s| s.abs()).collect()
        } else {
            below
        }
    } else {
        samples.iter().map(|s| s.abs()).collect()
    };
    let ignored = if clipped {
        0
    } else {
        IGNORED_PEAK_SAMPLES.min(magnitudes.len().saturating_sub(1))
    };
    let idx = magnitudes.len() - 1 - ignored;
    let (_, peak_ref, _) = magnitudes.select_nth_unstable_by(idx, f32::total_cmp);
    let peak = f64::from(*peak_ref);

    let frame = 1_usize.max((FRAME_SECONDS * sample_rate as f64).round_ties_even() as usize);
    let usable = (samples.len() / frame) * frame;
    let speech = if usable > 0 {
        let mut frame_db: Vec<f64> = samples[..usable]
            .chunks_exact(frame)
            .map(|chunk| {
                let sum_sq: f64 = chunk.iter().map(|&x| f64::from(x) * f64::from(x)).sum();
                let rms = (sum_sq / frame as f64).sqrt();
                20.0 * (rms + 1e-9).log10()
            })
            .collect();
        frame_db.sort_by(f64::total_cmp);
        frame_db[frame_db.len().saturating_sub(SPEECH_FRAME_RANK)]
    } else {
        let sum_sq: f64 = samples.iter().map(|&x| f64::from(x) * f64::from(x)).sum();
        let rms = (sum_sq / samples.len() as f64).sqrt();
        20.0 * (rms + 1e-9).log10()
    };

    verdict_from_levels_core(
        20.0 * (peak + 1e-9).log10(),
        speech,
        too_quiet_db,
        too_loud_db,
        again,
        clipped,
        sound_settings,
    )
}

#[allow(clippy::too_many_arguments)]
#[pyfunction]
#[pyo3(signature = (
    samples,
    sample_rate=48_000,
    clip_level=0.999,
    silent=false,
    clipped=false,
    too_quiet_db=-40.0,
    too_loud_db=-3.0,
    again="check again",
    sound_settings=None,
))]
pub fn level_verdict_from_samples(
    samples: &Bound<'_, PyAny>,
    sample_rate: i64,
    clip_level: f64,
    silent: bool,
    clipped: bool,
    too_quiet_db: f64,
    too_loud_db: f64,
    again: &str,
    sound_settings: Option<&str>,
) -> PyResult<VerdictTuple> {
    catch_panic(|| {
        let samples = crate::py_buffer::vec_f32_1d(samples, "samples")?;
        let settings = sound_settings.unwrap_or(default_sound_settings());
        Ok(verdict_from_samples_core(
            &samples,
            sample_rate,
            clip_level,
            silent,
            clipped,
            too_quiet_db,
            too_loud_db,
            again,
            settings,
        ))
    })
}

pub fn live_verdict_core(
    rms_values: &[f64],
    peak_values: &[f64],
    window_full: bool,
    too_quiet_db: f64,
    too_loud_db: f64,
    again: &str,
    sound_settings: &str,
) -> Option<VerdictTuple> {
    let loudest = rms_values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let loudest = if rms_values.is_empty() {
        -120.0
    } else {
        loudest
    };
    let peak_db = peak_values
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    let peak_db = if peak_values.is_empty() {
        -120.0
    } else {
        peak_db
    };
    if window_full && loudest < too_quiet_db {
        return Some(verdict_from_levels_core(
            peak_db.min(too_loud_db),
            loudest,
            too_quiet_db,
            too_loud_db,
            again,
            false,
            sound_settings,
        ));
    }
    if peak_db > too_loud_db || window_full {
        return Some(verdict_from_levels_core(
            peak_db,
            loudest,
            too_quiet_db,
            too_loud_db,
            again,
            false,
            sound_settings,
        ));
    }
    None
}

#[pyfunction]
#[pyo3(signature = (
    rms_values,
    peak_values,
    window_full=false,
    too_quiet_db=-40.0,
    too_loud_db=-3.0,
    again="record again",
    sound_settings=None,
))]
pub fn live_level_verdict(
    rms_values: Vec<f64>,
    peak_values: Vec<f64>,
    window_full: bool,
    too_quiet_db: f64,
    too_loud_db: f64,
    again: &str,
    sound_settings: Option<&str>,
) -> PyResult<Option<VerdictTuple>> {
    catch_panic(|| {
        let settings = sound_settings.unwrap_or(default_sound_settings());
        Ok(live_verdict_core(
            &rms_values,
            &peak_values,
            window_full,
            too_quiet_db,
            too_loud_db,
            again,
            settings,
        ))
    })
}

fn fmt_general(value: f64) -> String {
    // Match Python `:g` for common speech durations (e.g. 3.0 -> "3", 5.0 -> "5", 2.5 -> "2.5").
    if value.is_finite() && value.fract() == 0.0 && value.abs() < 1e6 {
        format!("{value:.0}")
    } else {
        format!("{value}")
    }
}

#[allow(clippy::too_many_arguments)]
#[pyfunction]
#[pyo3(signature = (
    rms_values,
    peak_values,
    recorded_s,
    window_full=false,
    full_scale_db=-0.00869023309901841,
    speech_min_duration_s=3.0,
    too_quiet_db=-40.0,
    too_loud_db=-3.0,
    sound_settings=None,
))]
pub fn classify_take_rules(
    rms_values: Vec<f64>,
    peak_values: Vec<f64>,
    recorded_s: f64,
    window_full: bool,
    full_scale_db: f64,
    speech_min_duration_s: f64,
    too_quiet_db: f64,
    too_loud_db: f64,
    sound_settings: Option<&str>,
) -> PyResult<Vec<(String, String, String, String)>> {
    catch_panic(|| {
        let settings = sound_settings.unwrap_or(default_sound_settings());
        let verdict = live_verdict_core(
            &rms_values,
            &peak_values,
            window_full,
            too_quiet_db,
            too_loud_db,
            "record again",
            settings,
        );
        let (quiet_word, quiet_state) = if verdict.as_ref().is_some_and(|v| v.0 == "too_quiet") {
            ("Too quiet now", "warn")
        } else if !window_full {
            ("Keep reading", "watch")
        } else {
            ("Fine so far", "fine")
        };
        let max_peak = if peak_values.is_empty() {
            -120.0
        } else {
            peak_values
                .iter()
                .copied()
                .fold(f64::NEG_INFINITY, f64::max)
        };
        let (clip_word, clip_state) = if max_peak >= full_scale_db {
            ("Peaks at full scale", "warn")
        } else {
            ("Fine so far", "fine")
        };
        let (short_word, short_state) = if recorded_s < speech_min_duration_s {
            ("Keep reading", "watch")
        } else {
            ("Fine so far", "fine")
        };
        Ok(vec![
            (
                "Too quiet".to_string(),
                quiet_word.to_string(),
                format!("Your words under {too_quiet_db:.0} dB"),
                quiet_state.to_string(),
            ),
            (
                "Clipped".to_string(),
                clip_word.to_string(),
                "Peaks cut flat at full scale".to_string(),
                clip_state.to_string(),
            ),
            (
                "Too short".to_string(),
                short_word.to_string(),
                format!(
                    "Under {} seconds recorded",
                    fmt_general(speech_min_duration_s)
                ),
                short_state.to_string(),
            ),
        ])
    })
}

#[pyfunction]
#[pyo3(signature = (rms_db, peak_db, dot="\u{00b7}"))]
pub fn level_check_text(rms_db: f64, peak_db: f64, dot: &str) -> PyResult<String> {
    catch_panic(|| {
        Ok(format!(
            "Input level {} dB {dot} peak {} dB",
            fmt_num_no_neg_zero(rms_db, 0),
            fmt_num_no_neg_zero(peak_db, 1)
        ))
    })
}

#[pyfunction]
pub fn level_room_noise_message(rms_values: Vec<f64>) -> PyResult<(String, String)> {
    catch_panic(|| {
        let loudest = if rms_values.is_empty() {
            -120.0
        } else {
            rms_values.iter().copied().fold(f64::NEG_INFINITY, f64::max)
        };
        if loudest > ROOM_LOUD_DB {
            return Ok((
                format!(
                    "The room is loud ({} dB). Setup will play safe; a quieter \
room gives better results.",
                    fmt_num_no_neg_zero(loudest, 0)
                ),
                "warn".to_string(),
            ));
        }
        Ok(("The room is quiet enough.".to_string(), "ok".to_string()))
    })
}

#[pyfunction]
#[pyo3(signature = (change_db, sound_settings=None))]
pub fn level_clipped_message(change_db: i32, sound_settings: Option<&str>) -> PyResult<String> {
    catch_panic(|| {
        let settings = sound_settings.unwrap_or(default_sound_settings());
        let lower = if change_db < 0 {
            -change_db
        } else {
            (-TARGET_PEAK_DB).round_ties_even() as i32
        };
        Ok(format!(
            "The recording clipped: its peaks were held at full scale. Lower the microphone \
level by about {lower} dB (in {settings} or on the microphone) or move back a \
little, then record again."
        ))
    })
}

#[pyfunction]
pub fn level_choices(code: &str, proceed: &str) -> PyResult<(String, Option<String>, String)> {
    catch_panic(|| {
        Ok(match code {
            "good" => (proceed.to_string(), None, String::new()),
            "too_quiet" => (
                "Check Level Again".to_string(),
                Some("Continue Anyway".to_string()),
                "You can continue anyway, but a quiet voice makes the settings less reliable."
                    .to_string(),
            ),
            "too_hot" => (
                "Check Level Again".to_string(),
                Some("Continue Despite Clipping Risk".to_string()),
                "If you continue anyway, loud passages may clip and the recording may be refused."
                    .to_string(),
            ),
            _ => ("Check Level Again".to_string(), None, String::new()),
        })
    })
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("LEVEL_CHECK_SECONDS", LEVEL_CHECK_SECONDS)?;
    m.add("LEVEL_HOLD_SECONDS", LEVEL_HOLD_SECONDS)?;
    m.add("TARGET_PEAK_DB", TARGET_PEAK_DB)?;
    m.add("TARGET_SPEECH_DB", TARGET_SPEECH_DB)?;
    m.add("ROOM_LOUD_DB", ROOM_LOUD_DB)?;
    m.add_class::<TimedLevelWindow>()?;
    m.add_function(wrap_pyfunction!(level_verdict_from_levels, m)?)?;
    m.add_function(wrap_pyfunction!(level_verdict_from_samples, m)?)?;
    m.add_function(wrap_pyfunction!(live_level_verdict, m)?)?;
    m.add_function(wrap_pyfunction!(classify_take_rules, m)?)?;
    m.add_function(wrap_pyfunction!(level_check_text, m)?)?;
    m.add_function(wrap_pyfunction!(level_room_noise_message, m)?)?;
    m.add_function(wrap_pyfunction!(level_clipped_message, m)?)?;
    m.add_function(wrap_pyfunction!(level_choices, m)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn level_verdicts_and_window_behave_accurately() {
        let hot =
            verdict_from_levels_core(-0.04, -10.0, -40.0, -3.0, "check again", false, "Windows");
        assert_eq!(hot.0, "too_hot");
        assert!(hot.1.contains("peaks at 0.0 dB"));
        assert!(!hot.1.contains("-0.0"));

        let quiet =
            verdict_from_levels_core(-60.0, -90.0, -40.0, -3.0, "check again", false, "Windows");
        assert_eq!(quiet.0, "too_quiet");
        assert_eq!(quiet.5, 30);
        assert!(quiet.1.contains("as far as it goes"));

        let mut win = TimedLevelWindow::new_core(1.5);
        win.append_core(-50.0, 0.0);
        assert!(!win.is_full_core(1.4));
        win.append_core(-45.0, 1.5);
        assert!(win.is_full_core(1.5));
        assert_eq!(win.values_core(Some(2.0)), vec![-45.0]);
    }
}
