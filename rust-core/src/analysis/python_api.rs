//! PyO3 bindings for the offline analysis primitives.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

use pyo3::buffer::{ElementType, PyUntypedBuffer};
use pyo3::exceptions::{
    PyIndexError, PyOverflowError, PyRuntimeWarning, PyTypeError, PyValueError,
};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyInt};

use super::latency::LatencyError;
use crate::catch_panic;
use crate::py_buffer;

/// Flatten any buffer, nested sequence, or scalar in C order as `f64`, with its original shape.
pub(crate) fn flattened_f64(value: &Bound<'_, PyAny>) -> PyResult<(Vec<usize>, Vec<f64>)> {
    py_buffer::flattened_f64(value)
}

/// Strictly require a 1D `f64` array or sequence.
pub(crate) fn vec_f64_1d(value: &Bound<'_, PyAny>, what: &str) -> PyResult<Vec<f64>> {
    py_buffer::vec_f64_1d(value, what)
}

#[pyfunction]
pub(crate) fn clamp(value: f64, low: f64, high: f64) -> f64 {
    super::clamp(value, low, high)
}

#[pyfunction]
pub(crate) fn band_mean(
    freqs: &Bound<'_, PyAny>,
    values: &Bound<'_, PyAny>,
    low: f64,
    high: f64,
) -> PyResult<f64> {
    catch_panic(|| {
        // The removed Python's mask paired equal shapes elementwise; other
        // shapes raised IndexError there whenever a bin fell in the band.
        let (freqs_shape, freqs) = flattened_f64(freqs)?;
        let (values_shape, values) = flattened_f64(values)?;
        if freqs_shape != values_shape {
            return Err(PyIndexError::new_err(
                "freqs and values must have the same shape",
            ));
        }
        super::band_mean(&freqs, &values, low, high).map_err(PyValueError::new_err)
    })
}

/// Modified Bessel function of the first kind, order 0:
/// `I0(x) = sum_{k>=0} ((x / 2)^k / k!)^2`.
///
/// Converges to `< 1e-15` relative error in under 25 iterations for `|x| <= 5.0`.
fn bessel_i0(x: f64) -> f64 {
    let half_x = 0.5 * x;
    let half_x_sq = half_x * half_x;
    let mut term = 1.0_f64;
    let mut sum = 1.0_f64;
    for k in 1..64 {
        let kf = k as f64;
        term *= half_x_sq / (kf * kf);
        sum += term;
        if term <= sum * 1e-17 {
            break;
        }
    }
    sum
}

const MAX_POLY_TAPS: usize = 65_536;
const MAX_KAISER_CACHE_ENTRIES: usize = 32;

/// Pure-Rust SciPy `resample_poly` default Kaiser-windowed sinc FIR taps
/// (`beta = 5.0`, `half_length = 10 * max(up, down)`, normalized and scaled by `up`).
fn kaiser_resample_taps(up: usize, down: usize) -> Vec<f64> {
    let max_rate = up.max(down);
    let half_length = 10 * max_rate;
    let count = 2 * half_length + 1;
    let cutoff = 1.0 / max_rate as f64;
    let alpha = half_length as f64;
    let denom = bessel_i0(5.0);
    let mut taps = Vec::with_capacity(count);
    for i in 0..count {
        let pos = i as f64 - alpha;
        let x = pos * cutoff;
        let sinc = if x == 0.0 {
            1.0
        } else {
            let px = std::f64::consts::PI * x;
            px.sin() / px
        };
        let ratio = pos / alpha;
        let window = bessel_i0(5.0 * (1.0 - ratio * ratio).max(0.0).sqrt()) / denom;
        taps.push(sinc * cutoff * window);
    }
    let total = super::numpy_sum(&taps);
    let up_f = up as f64;
    for tap in &mut taps {
        *tap = (*tap / total) * up_f;
    }
    taps
}

/// Guard and cache Kaiser resampling taps for reduced rates `(up, down)`.
fn cached_kaiser_resample_taps(up: usize, down: usize) -> PyResult<Arc<Vec<f64>>> {
    let count = super::resample_tap_count_checked(up, down)
        .ok_or_else(|| PyValueError::new_err("resampling filter length overflows platform size"))?;
    if count > MAX_POLY_TAPS {
        return Err(PyValueError::new_err(format!(
            "resampling ratio ({up}/{down}) requires {count} taps, exceeding limit {MAX_POLY_TAPS}"
        )));
    }
    type TapCacheMap = HashMap<(usize, usize), Arc<Vec<f64>>>;
    static CACHE: OnceLock<Mutex<TapCacheMap>> = OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Some(hit) = cache
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(&(up, down))
        .cloned()
    {
        return Ok(hit);
    }
    let built = Arc::new(kaiser_resample_taps(up, down));
    let mut guard = cache.lock().unwrap_or_else(|e| e.into_inner());
    let is_common = matches!(
        (up, down),
        (1, 3) | (3, 1) | (160, 147) | (147, 160) | (1, 2) | (2, 1) | (3, 2) | (2, 3)
    );
    if is_common || guard.len() < MAX_KAISER_CACHE_ENTRIES {
        guard.insert((up, down), Arc::clone(&built));
    }
    Ok(built)
}

/// `operator.index(rate)` as a positive integer; the removed Python raised
/// ValueError for anything else.
fn resample_rate(rate: &Bound<'_, PyAny>) -> PyResult<usize> {
    let invalid = || PyValueError::new_err("up and down must be positive integers");
    let index = rate
        .py()
        .import("operator")?
        .call_method1("index", (rate,))
        .map_err(|error| {
            if error.is_instance_of::<PyTypeError>(rate.py()) {
                invalid()
            } else {
                error
            }
        })?;
    if index.lt(1)? {
        return Err(invalid());
    }
    index.extract()
}

fn is_f32_buffer(value: &Bound<'_, PyAny>) -> bool {
    let Ok(untyped) = PyUntypedBuffer::get(value) else {
        return false;
    };
    ElementType::from_format(untyped.format()) == (ElementType::Float { bytes: 4 })
        && untyped.item_size() == 4
}

/// Resamples 1D real audio via pure-Rust Kaiser-windowed polyphase FIR filtering.
///
/// Accepts `array('f')` / native `float32` buffers (returning `array.array('f')`)
/// and `array('d')`, integer buffers, or Python numeric sequences (returning
/// `array.array('d')`). Strings, bytes, objects, complex, and non-native dtypes
/// raise `TypeError`. Identity ratios return a fresh copy; empty audio returns
/// an empty array preserving `f32` vs `f64`.
#[pyfunction]
pub(crate) fn resample_poly<'py>(
    py: Python<'py>,
    samples: &Bound<'py, PyAny>,
    up: &Bound<'py, PyAny>,
    down: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    catch_panic(|| {
        if is_f32_buffer(samples) {
            let values = py_buffer::vec_f32_1d(samples, "audio to resample")?;
            let up = resample_rate(up)?;
            let down = resample_rate(down)?;
            let (up, down) = super::reduced_rates(up, down).map_err(PyValueError::new_err)?;
            if up == 1 && down == 1 {
                return py_buffer::to_py_f32_array(py, &values);
            }
            if values.is_empty() {
                return py_buffer::to_py_f32_array(py, &[]);
            }
            let taps = cached_kaiser_resample_taps(up, down)?;
            let output = py
                .detach(|| super::resample_poly(&values, up, down, &taps))
                .map_err(PyValueError::new_err)?;
            py_buffer::to_py_f32_array(py, &output)
        } else {
            let values = vec_f64_1d(samples, "audio to resample")?;
            let up = resample_rate(up)?;
            let down = resample_rate(down)?;
            let (up, down) = super::reduced_rates(up, down).map_err(PyValueError::new_err)?;
            if up == 1 && down == 1 {
                return py_buffer::to_py_f64_array(py, &values);
            }
            if values.is_empty() {
                return py_buffer::to_py_f64_array(py, &[]);
            }
            let taps = cached_kaiser_resample_taps(up, down)?;
            let output = py
                .detach(|| super::resample_poly(&values, up, down, &taps))
                .map_err(PyValueError::new_err)?;
            py_buffer::to_py_f64_array(py, &output)
        }
    })
}

#[pyfunction]
#[pyo3(signature = (samples, *, distance, prominence))]
pub(crate) fn find_peaks_distance_prominence<'py>(
    py: Python<'py>,
    samples: &Bound<'py, PyAny>,
    distance: f64,
    prominence: f64,
) -> PyResult<Bound<'py, PyAny>> {
    catch_panic(|| {
        let values = vec_f64_1d(samples, "peak detection input")?;
        let candidates = super::peak_candidates(&values);
        let mut order: Vec<usize> = (0..candidates.len()).collect();
        order.sort_by(|&a, &b| values[candidates[a]].total_cmp(&values[candidates[b]]));
        let peaks = super::select_peaks(&values, &candidates, &order, distance, prominence)
            .map_err(PyValueError::new_err)?;
        let peak_indices: Vec<isize> = peaks.into_iter().map(|peak| peak as isize).collect();
        py_buffer::to_py_isize_array(py, &peak_indices)
    })
}

/// The removed Python's `int(sample_rate)` for a positive rate, refused
/// where NumPy's int64 arithmetic with it overflowed.
fn whole_vad_rate(sample_rate: &Bound<'_, PyAny>) -> PyResult<i64> {
    let rate: i64 = sample_rate
        .py()
        .get_type::<PyInt>()
        .call1((sample_rate,))?
        .extract()?;
    if rate.checked_mul(super::SILERO_WINDOW_SAMPLES).is_none() {
        return Err(PyOverflowError::new_err(format!(
            "Python integer {} out of bounds for int64",
            i128::from(rate) * i128::from(super::SILERO_WINDOW_SAMPLES)
        )));
    }
    Ok(rate)
}

#[pyfunction]
pub(crate) fn map_causal_vad_probabilities<'py>(
    py: Python<'py>,
    probabilities: Option<&Bound<'py, PyAny>>,
    positions: &Bound<'py, PyAny>,
    sample_rate: &Bound<'py, PyAny>,
) -> PyResult<Option<Bound<'py, PyAny>>> {
    catch_panic(|| {
        let Some(probabilities) = probabilities else {
            return Ok(None);
        };
        if sample_rate.le(0)? {
            return Ok(None);
        }
        let (_, probabilities) = flattened_f64(probabilities)?;
        let (_, positions) = py_buffer::flattened_i64(positions)?;
        let mut whole_rate = None;
        let mapped = super::map_causal_vad_probabilities(&probabilities, &positions, || {
            let rate = whole_vad_rate(sample_rate)?;
            whole_rate = Some(rate);
            Ok::<_, PyErr>(rate)
        })?;
        if whole_rate == Some(0) {
            // NumPy warned for its integer division by zero.
            PyErr::warn(
                py,
                &py.get_type::<PyRuntimeWarning>(),
                c"divide by zero encountered in floor_divide",
                1,
            )?;
        }
        mapped
            .map(|mapped| py_buffer::to_py_f32_array(py, &mapped))
            .transpose()
    })
}

/// A keyword argument the removed Python passed through `float()`.
#[cfg(feature = "vad")]
pub(crate) enum FloatArgument<'py> {
    Default(f64),
    Given(Bound<'py, PyAny>),
}

#[cfg(feature = "vad")]
fn float_argument<'py>(value: &Bound<'py, PyAny>) -> PyResult<FloatArgument<'py>> {
    Ok(FloatArgument::Given(value.clone()))
}

#[cfg(feature = "vad")]
impl FloatArgument<'_> {
    /// `float(value)`, or `None` where that raises `TypeError` or `ValueError`.
    fn to_float(&self) -> PyResult<Option<f64>> {
        let value = match self {
            Self::Default(value) => return Ok(Some(*value)),
            Self::Given(value) => value,
        };
        let py = value.py();
        match py.get_type::<pyo3::types::PyFloat>().call1((value,)) {
            Ok(number) => number.extract().map(Some),
            Err(error)
                if error.is_instance_of::<PyTypeError>(py)
                    || error.is_instance_of::<PyValueError>(py) =>
            {
                Ok(None)
            }
            Err(error) => Err(error),
        }
    }
}

/// Native Silero posteriors as float64 and `"silero"`, or `(None,
/// "energy_fallback")` when the capture, gain, threshold or model rules
/// inference out; callers then keep their energy analysis.
///
/// Arguments are checked in the removed Python's order, so a gain `float()`
/// rejects falls back before the audio is converted.
#[cfg(feature = "vad")]
#[pyfunction]
#[pyo3(signature = (
    audio,
    sample_rate,
    *,
    threshold = FloatArgument::Default(0.48),
    pre_gain = FloatArgument::Default(1.0),
))]
pub(crate) fn analyze_offline_vad<'py>(
    py: Python<'py>,
    audio: &Bound<'py, PyAny>,
    sample_rate: &Bound<'py, PyAny>,
    #[pyo3(from_py_with = float_argument)] threshold: FloatArgument<'py>,
    #[pyo3(from_py_with = float_argument)] pre_gain: FloatArgument<'py>,
) -> PyResult<(Option<Bound<'py, PyAny>>, &'static str)> {
    const FALLBACK: &str = "energy_fallback";
    catch_panic(|| {
        let Some(pre_gain) = pre_gain
            .to_float()?
            .filter(|gain| gain.is_finite() && *gain > 0.0)
        else {
            return Ok((None, FALLBACK));
        };
        let (_, samples) = py_buffer::flattened_f32(audio)?;
        if samples.is_empty() || sample_rate.le(0)? {
            return Ok((None, FALLBACK));
        }
        let sample_rate: i64 = py
            .get_type::<pyo3::types::PyInt>()
            .call1((sample_rate,))?
            .extract()?;
        let Some(threshold) = threshold.to_float()? else {
            return Ok((None, FALLBACK));
        };
        let threshold = threshold as f32;
        let probabilities = py
            .detach(move || {
                super::offline_vad_probabilities(
                    &samples,
                    sample_rate,
                    pre_gain,
                    |up, down| cached_kaiser_resample_taps(up, down).map(|t| (*t).clone()),
                    |prepared, rate| {
                        std::panic::catch_unwind(|| {
                            crate::audio::processor::silero_offline_probabilities(
                                prepared, rate, threshold,
                            )
                        })
                        .map_err(drop)?
                        .map_err(drop)
                    },
                )
            })
            .map_err(|error| match error {
                super::VadResampleError::Design(error) => error,
                super::VadResampleError::Filter(message) => PyValueError::new_err(message),
            })?;
        Ok(match probabilities {
            Some(probabilities) => (
                Some(py_buffer::to_py_f64_array(py, &probabilities)?),
                "silero",
            ),
            None => (None, FALLBACK),
        })
    })
}

fn latency_error(error: LatencyError) -> PyErr {
    match error {
        LatencyError::Value(message) => PyValueError::new_err(message),
        LatencyError::Overflow(message) => PyOverflowError::new_err(message),
        LatencyError::Index(message) => PyIndexError::new_err(message),
        LatencyError::Caller(error) => match error.downcast::<PyErr>() {
            Ok(error) => *error,
            Err(error) => PyValueError::new_err(error.to_string()),
        },
    }
}

/// Symmetric Hann window for the latency probe.
fn rust_hanning(size: usize) -> Result<Vec<f64>, LatencyError> {
    Ok(super::spectral_ops::hanning_window(size))
}

/// A latency sample rate: the 48 kHz default or what the caller passed.
pub(crate) enum LatencyRate<'py> {
    Default,
    Given(Bound<'py, PyAny>),
}

fn latency_rate_argument<'py>(value: &Bound<'py, PyAny>) -> PyResult<LatencyRate<'py>> {
    Ok(LatencyRate::Given(value.clone()))
}

impl LatencyRate<'_> {
    /// The rate as the removed Python's float arithmetic used it.
    fn to_float(&self) -> PyResult<f64> {
        match self {
            Self::Default => Ok(48_000.0),
            Self::Given(rate) => rate.extract(),
        }
    }
}

#[pyfunction]
#[pyo3(signature = (sample_rate = LatencyRate::Default, duration_ms = 80.0, amplitude = 0.8))]
pub(crate) fn generate_probe_signal<'py>(
    py: Python<'py>,
    #[pyo3(from_py_with = latency_rate_argument)] sample_rate: LatencyRate<'py>,
    duration_ms: f64,
    amplitude: f64,
) -> PyResult<Bound<'py, PyAny>> {
    catch_panic(|| {
        let probe = super::latency::generate_probe_signal(
            sample_rate.to_float()?,
            duration_ms,
            amplitude,
            &mut rust_hanning,
        )
        .map_err(latency_error)?;
        py_buffer::to_py_f32_array(py, &probe)
    })
}

/// The fields of `LatencyCalibrationResult` as a dict.
///
/// The route and missing-input refusals come before the audio is converted,
/// and the rate is converted where it is first used, both as in the removed
/// Python.
#[pyfunction]
#[pyo3(signature = (
    reference_probe,
    recorded_signal,
    sample_rate = LatencyRate::Default,
    min_search_ms = 5.0,
    max_search_ms = 500.0,
    expected_playback_start_ms = None,
    expected_playback_jitter_ms = None,
    expected_latency_min_ms = None,
    expected_latency_max_ms = None,
    route_kind = None,
))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn analyze_latency<'py>(
    py: Python<'py>,
    reference_probe: Option<&Bound<'py, PyAny>>,
    recorded_signal: Option<&Bound<'py, PyAny>>,
    #[pyo3(from_py_with = latency_rate_argument)] sample_rate: LatencyRate<'py>,
    min_search_ms: f64,
    max_search_ms: f64,
    expected_playback_start_ms: Option<f64>,
    expected_playback_jitter_ms: Option<f64>,
    expected_latency_min_ms: Option<f64>,
    expected_latency_max_ms: Option<f64>,
    route_kind: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    catch_panic(|| {
        // str(route_kind or "output_to_input").strip().lower()
        let route_kind = match route_kind {
            Some(kind) if kind.is_truthy()? => kind
                .str()?
                .call_method0("strip")?
                .call_method0("lower")?
                .extract::<String>()?,
            _ => super::latency::DEFAULT_ROUTE_KIND.to_string(),
        };
        let analyzed = route_kind == super::latency::DEFAULT_ROUTE_KIND
            && reference_probe.is_some()
            && recorded_signal.is_some();
        let audio = |signal: Option<&Bound<'py, PyAny>>| {
            signal
                .filter(|_| analyzed)
                .map(|signal| flattened_f64(signal).map(|(_, values)| values))
                .transpose()
        };
        let reference = audio(reference_probe)?;
        let recording = audio(recorded_signal)?;
        let sample_rate = sample_rate.to_float();
        let window = super::latency::SearchWindow {
            min_search_ms,
            max_search_ms,
            expected_playback_start_ms,
            expected_playback_jitter_ms,
            expected_latency_min_ms,
            expected_latency_max_ms,
        };
        let analysis = py
            .detach(|| {
                super::latency::analyze_latency(
                    reference.as_deref(),
                    recording.as_deref(),
                    || sample_rate.map_err(|error| LatencyError::Caller(Box::new(error))),
                    window,
                    &route_kind,
                    &mut rust_hanning,
                )
            })
            .map_err(latency_error)?;

        let result = PyDict::new(py);
        result.set_item("success", analysis.success)?;
        result.set_item("measured_round_trip_ms", analysis.measured_round_trip_ms)?;
        result.set_item("estimated_one_way_ms", 0.0)?;
        result.set_item("applied_compensation_ms", analysis.route_latency_ms)?;
        result.set_item("confidence", analysis.confidence)?;
        result.set_item("peak_sample_offset", analysis.peak_sample_offset)?;
        result.set_item("message", analysis.message)?;
        result.set_item("repetition_count", analysis.repetition_count)?;
        result.set_item("agreement_ms", analysis.agreement_ms)?;
        result.set_item("ambiguity_score", analysis.ambiguity_score)?;
        result.set_item("sub_sample_offset", analysis.sub_sample_offset)?;
        result.set_item("route_latency_ms", analysis.route_latency_ms)?;
        result.set_item("directional_latency_ms", py.None())?;
        result.set_item("route_kind", analysis.route_kind)?;
        result.set_item("compensation_basis", super::latency::COMPENSATION_BASIS)?;
        Ok(result)
    })
}
