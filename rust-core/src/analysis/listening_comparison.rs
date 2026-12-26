//! Offline listening comparison math: capture validation, active-speech
//! RMS/peak measurement, bounded level matching, common safety gain, and
//! playback-safe normalization.
#![allow(clippy::useless_conversion)] // PyO3 proc-macro wrappers trigger false positives.

use pyo3::buffer::PyUntypedBuffer;
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyAny, PyDict};

use crate::catch_panic;
use crate::py_buffer;

pub(crate) const MAX_COMPARISON_SECONDS: f64 = 60.0;
pub(crate) const MAX_LEVEL_MATCH_DB: f64 = 12.0;
pub(crate) const PLAYBACK_PEAK_DB: f64 = -1.0;
pub(crate) const MIN_DB: f64 = -120.0;
pub(crate) const VAD_THRESHOLD: f64 = 0.48;
pub(crate) const VAD_FRAME_SECONDS: f64 = 512.0 / 16_000.0;
const MIN_SAMPLE_RATE: i64 = 8_000;
const MAX_SAMPLE_RATE: i64 = 768_000;
const EPSILON: f64 = 1.0e-12;

#[inline]
pub(crate) fn linear_from_db(value_db: f64) -> f64 {
    10.0_f64.powf(value_db / 20.0)
}

pub(crate) fn db_from_rms(samples: &[f32]) -> f64 {
    if samples.is_empty() {
        return MIN_DB;
    }
    let square_sum: f64 = samples
        .iter()
        .map(|&sample| {
            let v = f64::from(sample);
            v * v
        })
        .sum();
    let rms = (square_sum / samples.len() as f64).sqrt();
    if !rms.is_finite() || rms <= EPSILON {
        return MIN_DB;
    }
    20.0 * rms.log10()
}

pub(crate) fn db_from_peak(samples: &[f32]) -> f64 {
    if samples.is_empty() {
        return MIN_DB;
    }
    let peak = samples
        .iter()
        .fold(0.0_f32, |acc, &sample| acc.max(sample.abs()));
    let peak_f64 = f64::from(peak);
    if !peak_f64.is_finite() || peak_f64 <= EPSILON {
        return MIN_DB;
    }
    20.0 * peak_f64.log10()
}

pub(crate) fn common_safety_gain_db(clips: &[&[f32]], playback_peak_db: f64) -> f64 {
    let safe_peak = linear_from_db(playback_peak_db);
    let mut peak = 0.0_f64;
    for clip in clips {
        if clip.is_empty() {
            continue;
        }
        let clip_peak = clip
            .iter()
            .fold(0.0_f32, |acc, &sample| acc.max(sample.abs()));
        let clip_peak_f64 = f64::from(clip_peak);
        if clip_peak_f64.is_nan() {
            return 0.0;
        }
        if clip_peak_f64 > peak {
            peak = clip_peak_f64;
        }
    }
    if peak.is_finite() && peak > safe_peak {
        20.0 * (safe_peak / peak).log10()
    } else {
        0.0
    }
}

pub(crate) fn level_match_gain_db(delta_db: f64, max_level_match_db: f64) -> f64 {
    if !delta_db.is_finite() || !max_level_match_db.is_finite() {
        return 0.0;
    }
    let limit = max_level_match_db.abs();
    (-delta_db).clamp(-limit, limit)
}

pub(crate) fn validate_capture(
    samples: &[f32],
    sample_rate: i64,
    max_seconds: f64,
) -> Result<(), String> {
    if !(MIN_SAMPLE_RATE..=MAX_SAMPLE_RATE).contains(&sample_rate) {
        return Err(format!(
            "sample_rate must be between {MIN_SAMPLE_RATE} and {MAX_SAMPLE_RATE} Hz"
        ));
    }
    if samples.is_empty() {
        return Err("comparison capture is empty".to_string());
    }
    if !max_seconds.is_finite() || max_seconds <= 0.0 {
        return Err("max_seconds must be finite and positive".to_string());
    }
    let max_samples_f64 = (sample_rate as f64) * max_seconds;
    if !max_samples_f64.is_finite() || max_samples_f64 < 0.0 {
        return Err("max_seconds is out of range".to_string());
    }
    let max_samples = if max_samples_f64 >= usize::MAX as f64 {
        usize::MAX
    } else {
        max_samples_f64 as usize
    };
    if samples.len() > max_samples {
        return Err(format!(
            "comparison capture is longer than {max_seconds:.0} seconds"
        ));
    }
    if samples.iter().any(|sample| !sample.is_finite()) {
        return Err("comparison capture contains non-finite samples".to_string());
    }
    Ok(())
}

/// NumPy linear percentile on `f32` magnitudes (O(N) selection, matching
/// `np.percentile(values, 35.0)`).
fn percentile_linear_f32(values: &mut [f32], percentile: f64) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    if values.len() == 1 {
        return f64::from(values[0]);
    }
    let rank = (percentile / 100.0) * ((values.len() - 1) as f64);
    let lower = rank.floor() as usize;
    let upper = rank.ceil() as usize;
    let (_, &mut lo_val, right) = values.select_nth_unstable_by(lower, f32::total_cmp);
    if lower == upper {
        f64::from(lo_val)
    } else {
        let hi_val = right.iter().copied().fold(f32::INFINITY, |acc, v| {
            if v.total_cmp(&acc).is_lt() {
                v
            } else {
                acc
            }
        });
        let lo = f64::from(lo_val);
        let hi = f64::from(hi_val);
        let weight = rank - lower as f64;
        lo + weight * (hi - lo)
    }
}

pub(crate) fn fallback_speech_mask(audio: &[f32]) -> Vec<bool> {
    if audio.is_empty() {
        return Vec::new();
    }
    let mut magnitudes: Vec<f32> = audio.iter().map(|&sample| sample.abs()).collect();
    let threshold = percentile_linear_f32(&mut magnitudes, 35.0).max(1.0e-4);
    let mask: Vec<bool> = audio
        .iter()
        .map(|&sample| f64::from(sample.abs()) >= threshold)
        .collect();
    if mask.iter().any(|&active| active) {
        mask
    } else {
        vec![true; audio.len()]
    }
}

pub(crate) fn vad_speech_mask(
    probabilities: &[f32],
    sample_rate: i64,
    sample_count: usize,
    threshold: f64,
) -> Option<Vec<bool>> {
    if probabilities.is_empty() || sample_rate <= 0 || sample_count == 0 {
        return None;
    }
    let frame = ((sample_rate as f64) * VAD_FRAME_SECONDS).round().max(1.0) as usize;
    let mut mask = vec![false; sample_count];
    let mut any_active = false;
    for (frame_idx, &prob) in probabilities.iter().enumerate() {
        if f64::from(prob) >= threshold {
            let start = frame_idx.saturating_mul(frame);
            if start >= sample_count {
                break;
            }
            let end = start.saturating_add(frame).min(sample_count);
            mask[start..end].fill(true);
            any_active = true;
        }
    }
    any_active.then_some(mask)
}

pub(crate) fn speech_level_db(samples: &[f32], mask: &[bool]) -> f64 {
    if samples.is_empty() {
        return MIN_DB;
    }
    if mask.len() == samples.len() {
        let mut count = 0usize;
        let mut square_sum = 0.0_f64;
        for (&sample, &active) in samples.iter().zip(mask.iter()) {
            if active {
                let v = f64::from(sample);
                square_sum += v * v;
                count += 1;
            }
        }
        if count > 0 {
            let rms = (square_sum / count as f64).sqrt();
            if !rms.is_finite() || rms <= EPSILON {
                return MIN_DB;
            }
            return 20.0 * rms.log10();
        }
    }
    db_from_rms(samples)
}

pub(crate) fn playback_safe(
    samples: &[f32],
    level_match_gain_db: f64,
    safety_gain_db: Option<f64>,
    playback_peak_db: f64,
) -> (Vec<f32>, f64) {
    let mut matched = samples.to_vec();
    if level_match_gain_db != 0.0 {
        let gain = linear_from_db(level_match_gain_db) as f32;
        for sample in &mut matched {
            *sample *= gain;
        }
    }
    let applied_safety_db = match safety_gain_db {
        Some(db) => db,
        None => {
            let peak = matched
                .iter()
                .fold(0.0_f32, |acc, &sample| acc.max(sample.abs()));
            let peak_f64 = f64::from(peak);
            let safe_peak = linear_from_db(playback_peak_db);
            if peak_f64.is_finite() && peak_f64 > safe_peak {
                20.0 * (safe_peak / peak_f64).log10()
            } else {
                0.0
            }
        }
    };
    if applied_safety_db != 0.0 {
        let gain = linear_from_db(applied_safety_db) as f32;
        for sample in &mut matched {
            *sample *= gain;
        }
    }
    (matched, applied_safety_db)
}

pub(crate) struct PreparedClip {
    pub(crate) label: &'static str,
    pub(crate) samples: Vec<f32>,
    pub(crate) actual_level_db: f64,
    pub(crate) actual_level_delta_db: f64,
    pub(crate) playback_level_db: f64,
    pub(crate) peak_db: f64,
    pub(crate) level_match_gain_db: f64,
    pub(crate) safety_gain_db: f64,
}

pub(crate) struct PreparedComparison {
    pub(crate) original: PreparedClip,
    pub(crate) current: PreparedClip,
    pub(crate) proposed: PreparedClip,
    pub(crate) reference_level_db: f64,
}

pub(crate) fn prepare_clips(
    original: &[f32],
    current: &[f32],
    proposed: &[f32],
    mask: &[bool],
    level_match: bool,
    max_level_match_db: f64,
    playback_peak_db: f64,
) -> PreparedComparison {
    let reference_level_db = speech_level_db(original, mask);
    let current_level_db = speech_level_db(current, mask);
    let proposed_level_db = speech_level_db(proposed, mask);

    let build = |label: &'static str, audio: &[f32], actual_level_db: f64| -> PreparedClip {
        let delta = actual_level_db - reference_level_db;
        let match_gain = if level_match && label != "original" {
            level_match_gain_db(delta, max_level_match_db)
        } else {
            0.0
        };
        let (playback, _) = playback_safe(audio, match_gain, Some(0.0), playback_peak_db);
        let playback_level_db = speech_level_db(&playback, mask);
        let peak_db = db_from_peak(&playback);
        PreparedClip {
            label,
            samples: playback,
            actual_level_db,
            actual_level_delta_db: delta,
            playback_level_db,
            peak_db,
            level_match_gain_db: match_gain,
            safety_gain_db: 0.0,
        }
    };

    let mut original_clip = build("original", original, reference_level_db);
    let mut current_clip = build("current", current, current_level_db);
    let mut proposed_clip = build("proposed", proposed, proposed_level_db);

    let safety_db = common_safety_gain_db(
        &[
            &original_clip.samples,
            &current_clip.samples,
            &proposed_clip.samples,
        ],
        playback_peak_db,
    );
    if safety_db != 0.0 {
        let safety_gain = linear_from_db(safety_db) as f32;
        for clip in [&mut original_clip, &mut current_clip, &mut proposed_clip] {
            for sample in &mut clip.samples {
                *sample *= safety_gain;
            }
            clip.playback_level_db = speech_level_db(&clip.samples, mask);
            clip.peak_db = db_from_peak(&clip.samples);
            clip.safety_gain_db = safety_db;
        }
    }

    PreparedComparison {
        original: original_clip,
        current: current_clip,
        proposed: proposed_clip,
        reference_level_db,
    }
}

fn read_f32_1d(value: &Bound<'_, PyAny>, error_msg: &str) -> PyResult<Vec<f32>> {
    if let Ok(untyped) = PyUntypedBuffer::get(value) {
        let ndim = untyped.shape().len();
        drop(untyped);
        if ndim != 1 {
            return Err(PyValueError::new_err(error_msg.to_string()));
        }
    }
    let (shape, values) = py_buffer::flattened_f32(value)?;
    if shape.len() != 1 {
        return Err(PyValueError::new_err(error_msg.to_string()));
    }
    Ok(values)
}

fn read_bool_1d(value: &Bound<'_, PyAny>, error_msg: &str) -> PyResult<Vec<bool>> {
    if let Ok(untyped) = PyUntypedBuffer::get(value) {
        let ndim = untyped.shape().len();
        drop(untyped);
        if ndim != 1 {
            return Err(PyValueError::new_err(error_msg.to_string()));
        }
    }
    let (shape, values) = py_buffer::flattened_bool(value)?;
    if shape.len() != 1 {
        return Err(PyValueError::new_err(error_msg.to_string()));
    }
    Ok(values)
}

fn clip_to_py_dict<'py>(py: Python<'py>, clip: PreparedClip) -> PyResult<Bound<'py, PyDict>> {
    let dict = PyDict::new(py);
    dict.set_item("label", clip.label)?;
    dict.set_item("samples", py_buffer::to_py_f32_array(py, &clip.samples)?)?;
    dict.set_item("actual_level_db", clip.actual_level_db)?;
    dict.set_item("actual_level_delta_db", clip.actual_level_delta_db)?;
    dict.set_item("playback_level_db", clip.playback_level_db)?;
    dict.set_item("peak_db", clip.peak_db)?;
    dict.set_item("level_match_gain_db", clip.level_match_gain_db)?;
    dict.set_item("safety_gain_db", clip.safety_gain_db)?;
    Ok(dict)
}

#[pyfunction]
#[pyo3(signature = (audio_data, sample_rate, max_seconds=MAX_COMPARISON_SECONDS))]
pub(crate) fn validate_comparison_capture<'py>(
    py: Python<'py>,
    audio_data: &Bound<'py, PyAny>,
    sample_rate: &Bound<'py, PyAny>,
    max_seconds: f64,
) -> PyResult<Bound<'py, PyAny>> {
    catch_panic(|| {
        let rate: i64 = py
            .get_type::<pyo3::types::PyInt>()
            .call1((sample_rate,))
            .map_err(|_| PyValueError::new_err("sample_rate must be an integer"))?
            .extract()
            .map_err(|_| PyValueError::new_err("sample_rate must be an integer"))?;
        if !(MIN_SAMPLE_RATE..=MAX_SAMPLE_RATE).contains(&rate) {
            return Err(PyValueError::new_err(format!(
                "sample_rate must be between {MIN_SAMPLE_RATE} and {MAX_SAMPLE_RATE} Hz"
            )));
        }
        let samples = read_f32_1d(
            audio_data,
            "comparison capture must be a mono one-dimensional array",
        )?;
        validate_capture(&samples, rate, max_seconds).map_err(PyValueError::new_err)?;
        py_buffer::to_py_f32_array(py, &samples)
    })
}

#[pyfunction]
pub(crate) fn comparison_db_from_rms(samples: &Bound<'_, PyAny>) -> PyResult<f64> {
    catch_panic(|| {
        let data = read_f32_1d(samples, "samples must be one-dimensional")?;
        Ok(db_from_rms(&data))
    })
}

#[pyfunction]
pub(crate) fn comparison_db_from_peak(samples: &Bound<'_, PyAny>) -> PyResult<f64> {
    catch_panic(|| {
        let data = read_f32_1d(samples, "samples must be one-dimensional")?;
        Ok(db_from_peak(&data))
    })
}

#[pyfunction]
pub(crate) fn comparison_linear_from_db(value_db: f64) -> PyResult<f64> {
    catch_panic(|| Ok(linear_from_db(value_db)))
}

#[pyfunction]
#[pyo3(signature = (clips, playback_peak_db=PLAYBACK_PEAK_DB))]
pub(crate) fn comparison_common_safety_gain_db(
    clips: &Bound<'_, PyAny>,
    playback_peak_db: f64,
) -> PyResult<f64> {
    catch_panic(|| {
        let safe_peak = linear_from_db(playback_peak_db);
        let mut peak = 0.0_f64;
        let mut saw_nan = false;
        for item in clips.try_iter()? {
            let clip = read_f32_1d(&item?, "clip must be one-dimensional")?;
            if saw_nan || clip.is_empty() {
                continue;
            }
            let clip_peak = clip
                .iter()
                .fold(0.0_f32, |acc, &sample| acc.max(sample.abs()));
            let clip_peak_f64 = f64::from(clip_peak);
            if clip_peak_f64.is_nan() {
                saw_nan = true;
            } else if clip_peak_f64 > peak {
                peak = clip_peak_f64;
            }
        }
        if saw_nan {
            return Ok(0.0);
        }
        if peak.is_finite() && peak > safe_peak {
            Ok(20.0 * (safe_peak / peak).log10())
        } else {
            Ok(0.0)
        }
    })
}

#[pyfunction]
#[pyo3(signature = (delta_db, max_level_match_db=MAX_LEVEL_MATCH_DB))]
pub(crate) fn comparison_level_match_gain_db(
    delta_db: f64,
    max_level_match_db: f64,
) -> PyResult<f64> {
    catch_panic(|| Ok(level_match_gain_db(delta_db, max_level_match_db)))
}

#[pyfunction]
pub(crate) fn comparison_fallback_speech_mask<'py>(
    py: Python<'py>,
    audio: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    catch_panic(|| {
        let data = read_f32_1d(audio, "audio must be one-dimensional")?;
        let mask = py.detach(move || fallback_speech_mask(&data));
        py_buffer::to_py_bool_list(py, &mask)
    })
}

#[pyfunction]
#[pyo3(signature = (probabilities, sample_rate, sample_count, threshold=VAD_THRESHOLD))]
pub(crate) fn comparison_vad_speech_mask<'py>(
    py: Python<'py>,
    probabilities: &Bound<'py, PyAny>,
    sample_rate: i64,
    sample_count: usize,
    threshold: f64,
) -> PyResult<Option<Bound<'py, PyAny>>> {
    catch_panic(|| {
        let probs = read_f32_1d(probabilities, "probabilities must be one-dimensional")?;
        let mask = vad_speech_mask(&probs, sample_rate, sample_count, threshold);
        mask.map(|m| py_buffer::to_py_bool_list(py, &m)).transpose()
    })
}

#[pyfunction]
pub(crate) fn comparison_speech_level_db(
    samples: &Bound<'_, PyAny>,
    mask: &Bound<'_, PyAny>,
) -> PyResult<f64> {
    catch_panic(|| {
        let data = read_f32_1d(samples, "samples must be one-dimensional")?;
        let mask_data = read_bool_1d(mask, "mask must be one-dimensional")?;
        Ok(speech_level_db(&data, &mask_data))
    })
}

#[pyfunction]
#[pyo3(signature = (samples, level_match_gain_db=0.0, safety_gain_db=None, playback_peak_db=PLAYBACK_PEAK_DB))]
pub(crate) fn comparison_playback_safe<'py>(
    py: Python<'py>,
    samples: &Bound<'py, PyAny>,
    level_match_gain_db: f64,
    safety_gain_db: Option<f64>,
    playback_peak_db: f64,
) -> PyResult<(Bound<'py, PyAny>, f64)> {
    catch_panic(|| {
        let data = read_f32_1d(samples, "samples must be one-dimensional")?;
        let (out, applied_safety) = py.detach(move || {
            playback_safe(&data, level_match_gain_db, safety_gain_db, playback_peak_db)
        });
        Ok((py_buffer::to_py_f32_array(py, &out)?, applied_safety))
    })
}

#[pyfunction]
#[pyo3(signature = (
    original,
    current,
    proposed,
    speech_mask,
    *,
    level_match=false,
    max_level_match_db=MAX_LEVEL_MATCH_DB,
    playback_peak_db=PLAYBACK_PEAK_DB,
))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn comparison_prepare_clips<'py>(
    py: Python<'py>,
    original: &Bound<'py, PyAny>,
    current: &Bound<'py, PyAny>,
    proposed: &Bound<'py, PyAny>,
    speech_mask: &Bound<'py, PyAny>,
    level_match: bool,
    max_level_match_db: f64,
    playback_peak_db: f64,
) -> PyResult<Bound<'py, PyDict>> {
    catch_panic(|| {
        let orig = read_f32_1d(original, "original must be one-dimensional")?;
        let curr = read_f32_1d(current, "current must be one-dimensional")?;
        let prop = read_f32_1d(proposed, "proposed must be one-dimensional")?;
        if curr.len() != orig.len() || prop.len() != orig.len() {
            return Err(PyRuntimeError::new_err(
                "offline simulator returned audio with the wrong length",
            ));
        }
        if curr.iter().any(|s| !s.is_finite()) || prop.iter().any(|s| !s.is_finite()) {
            return Err(PyRuntimeError::new_err(
                "offline simulator returned non-finite audio",
            ));
        }
        let mask = read_bool_1d(speech_mask, "speech_mask must be one-dimensional")?;
        let prepared = py.detach(move || {
            prepare_clips(
                &orig,
                &curr,
                &prop,
                &mask,
                level_match,
                max_level_match_db,
                playback_peak_db,
            )
        });
        let dict = PyDict::new(py);
        dict.set_item("original", clip_to_py_dict(py, prepared.original)?)?;
        dict.set_item("current", clip_to_py_dict(py, prepared.current)?)?;
        dict.set_item("proposed", clip_to_py_dict(py, prepared.proposed)?)?;
        dict.set_item("reference_level_db", prepared.reference_level_db)?;
        Ok(dict)
    })
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(validate_comparison_capture, m)?)?;
    m.add_function(wrap_pyfunction!(comparison_db_from_rms, m)?)?;
    m.add_function(wrap_pyfunction!(comparison_db_from_peak, m)?)?;
    m.add_function(wrap_pyfunction!(comparison_linear_from_db, m)?)?;
    m.add_function(wrap_pyfunction!(comparison_common_safety_gain_db, m)?)?;
    m.add_function(wrap_pyfunction!(comparison_level_match_gain_db, m)?)?;
    m.add_function(wrap_pyfunction!(comparison_fallback_speech_mask, m)?)?;
    m.add_function(wrap_pyfunction!(comparison_vad_speech_mask, m)?)?;
    m.add_function(wrap_pyfunction!(comparison_speech_level_db, m)?)?;
    m.add_function(wrap_pyfunction!(comparison_playback_safe, m)?)?;
    m.add_function(wrap_pyfunction!(comparison_prepare_clips, m)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validate_capture_enforces_bounds_and_finiteness() {
        assert!(validate_capture(&[0.1; 16], 48_000, 60.0).is_ok());
        assert!(validate_capture(&[], 48_000, 60.0).is_err());
        assert!(validate_capture(&[0.1; 16], 7_999, 60.0).is_err());
        assert!(validate_capture(&[0.1; 16], 768_001, 60.0).is_err());
        assert!(validate_capture(&[0.1; 9], 8_000, 0.001).is_err());
        assert!(validate_capture(&[0.0, f32::NAN], 48_000, 60.0).is_err());
        assert!(validate_capture(&[0.0, f32::INFINITY], 48_000, 60.0).is_err());
    }

    #[test]
    fn db_helpers_match_reference_values() {
        assert_eq!(db_from_rms(&[]), MIN_DB);
        assert_eq!(db_from_peak(&[]), MIN_DB);
        assert_eq!(db_from_rms(&[0.0; 64]), MIN_DB);
        assert!((db_from_rms(&[0.1; 1024]) - (-20.0)).abs() < 1e-4);
        assert!((db_from_peak(&[0.5, -0.25]) - (-6.0206)).abs() < 1e-3);
        assert!((linear_from_db(-6.0206) - 0.5).abs() < 1e-4);
    }

    #[test]
    fn level_match_and_common_safety_gain_apply_equally_across_clips() {
        let orig = vec![0.1_f32; 1024];
        let curr = vec![0.1_f32; 1024];
        let prop = vec![0.2_f32; 1024]; // +6 dB
        let mask = vec![true; 1024];

        let prepared = prepare_clips(
            &orig,
            &curr,
            &prop,
            &mask,
            true,
            MAX_LEVEL_MATCH_DB,
            PLAYBACK_PEAK_DB,
        );
        assert!((prepared.proposed.actual_level_delta_db - 6.0206).abs() < 0.01);
        assert!((prepared.proposed.level_match_gain_db - (-6.0206)).abs() < 0.01);
        assert!(
            (prepared.proposed.playback_level_db - prepared.original.playback_level_db).abs()
                < 0.01
        );
        assert_eq!(prepared.original.safety_gain_db, 0.0);

        // Hot clip triggers one shared attenuation across all three clips.
        let hot = vec![0.95_f32; 1024];
        let hot_prepared = prepare_clips(
            &hot,
            &hot,
            &hot,
            &mask,
            true,
            MAX_LEVEL_MATCH_DB,
            PLAYBACK_PEAK_DB,
        );
        assert!(hot_prepared.original.safety_gain_db < 0.0);
        assert_eq!(
            hot_prepared.original.safety_gain_db,
            hot_prepared.current.safety_gain_db
        );
        assert_eq!(
            hot_prepared.original.safety_gain_db,
            hot_prepared.proposed.safety_gain_db
        );
        assert!(hot_prepared.original.peak_db <= PLAYBACK_PEAK_DB + 1e-4);
    }

    #[test]
    fn level_match_gain_clamps_and_handles_non_finite() {
        assert_eq!(level_match_gain_db(20.0, 12.0), -12.0);
        assert_eq!(level_match_gain_db(-20.0, 12.0), 12.0);
        assert_eq!(level_match_gain_db(f64::NAN, 12.0), 0.0);
        assert_eq!(level_match_gain_db(f64::INFINITY, 12.0), 0.0);
    }

    #[test]
    fn fallback_and_vad_speech_masks_behave_consistently() {
        let silent = vec![0.0_f32; 64];
        let silent_mask = fallback_speech_mask(&silent);
        assert!(silent_mask.iter().all(|&active| active));

        let probs = vec![0.1_f32, 0.9, 0.2];
        let mask = vad_speech_mask(&probs, 16_000, 1_536, VAD_THRESHOLD).unwrap();
        assert!(!mask[0]);
        assert!(mask[512]);
        assert!(mask[1023]);
        assert!(!mask[1024]);

        assert!(vad_speech_mask(&[0.1, 0.2], 16_000, 1_024, VAD_THRESHOLD).is_none());
    }
}
