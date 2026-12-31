#![cfg_attr(test, allow(clippy::float_cmp))]

//! AudioForge core - high-performance DSP for real-time audio processing
//!
//! Processing chain: input cleanup -> noise gate -> noise suppression ->
//! de-esser -> 10-band EQ -> compressor -> warmth -> sample/true-peak limiter -> output.

use pyo3::prelude::*;
use pyo3::types::PyModule;
use std::time::Instant;

pub mod analysis;
pub mod app_logic;
pub mod audio;
pub mod config;
pub(crate) mod config_ranges;
pub mod dsp;
pub mod platform;
pub(crate) mod py_buffer;

#[cfg(test)]
pub(crate) mod test_alloc {
    // This counts Rust global allocations and frees on the calling thread, so
    // dropping a buffer on the RT path is caught like allocating one. Calls
    // made inside foreign libraries are outside this instrumentation.
    use std::alloc::{GlobalAlloc, Layout, System};
    use std::cell::Cell;
    use std::sync::Barrier;
    use std::thread;

    pub struct CountingAllocator;

    thread_local! {
        static COUNTING_ALLOCATIONS: Cell<bool> = const { Cell::new(false) };
        static ALLOCATION_COUNT: Cell<usize> = const { Cell::new(0) };
    }

    unsafe impl GlobalAlloc for CountingAllocator {
        unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
            count_allocation();
            System.alloc(layout)
        }

        unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
            count_allocation();
            System.alloc_zeroed(layout)
        }

        unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
            count_allocation();
            System.realloc(ptr, layout, new_size)
        }

        unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
            count_allocation();
            System.dealloc(ptr, layout);
        }
    }

    #[global_allocator]
    static GLOBAL_ALLOCATOR: CountingAllocator = CountingAllocator;

    fn count_allocation() {
        COUNTING_ALLOCATIONS.with(|enabled| {
            if enabled.get() {
                ALLOCATION_COUNT.with(|count| count.set(count.get().saturating_add(1)));
            }
        });
    }

    struct AllocationScope {
        previous: bool,
        previous_count: usize,
    }

    impl AllocationScope {
        fn enter() -> Self {
            let previous = COUNTING_ALLOCATIONS.with(|enabled| {
                let previous = enabled.get();
                enabled.set(true);
                previous
            });
            let previous_count = ALLOCATION_COUNT.with(|count| {
                let previous_count = count.get();
                count.set(0);
                previous_count
            });
            Self {
                previous,
                previous_count,
            }
        }
    }

    impl Drop for AllocationScope {
        fn drop(&mut self) {
            let nested_count = ALLOCATION_COUNT.with(Cell::get);
            COUNTING_ALLOCATIONS.with(|enabled| enabled.set(self.previous));
            ALLOCATION_COUNT.with(|count| {
                count.set(self.previous_count.saturating_add(nested_count));
            });
        }
    }

    pub fn allocation_count_during(function: impl FnOnce()) -> usize {
        let _scope = AllocationScope::enter();
        function();
        ALLOCATION_COUNT.with(Cell::get)
    }

    pub fn assert_no_allocations(label: &str, function: impl FnOnce()) {
        let allocations = allocation_count_during(function);
        assert_eq!(allocations, 0, "{label} allocated {allocations} time(s)");
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn concurrent_scope_cannot_reset_another_thread() {
            let allocated = std::sync::Arc::new(Barrier::new(2));
            let release = std::sync::Arc::new(Barrier::new(2));
            let thread_allocated = allocated.clone();
            let thread_release = release.clone();
            let handle = thread::spawn(move || {
                let _scope = AllocationScope::enter();
                std::hint::black_box(vec![0_u8; 17]);
                thread_allocated.wait();
                thread_release.wait();
                ALLOCATION_COUNT.with(Cell::get)
            });

            allocated.wait();
            let _other_scope = AllocationScope::enter();
            release.wait();
            assert!(handle.join().unwrap() > 0);
        }

        #[test]
        fn nonallocating_scope_ignores_concurrent_thread_allocations() {
            let start = std::sync::Arc::new(Barrier::new(2));
            let finished = std::sync::Arc::new(Barrier::new(2));
            let thread_start = start.clone();
            let thread_finished = finished.clone();
            let handle = thread::spawn(move || {
                thread_start.wait();
                let count = allocation_count_during(|| {
                    std::hint::black_box(vec![0_u8; 23]);
                });
                thread_finished.wait();
                count
            });

            let main_count = allocation_count_during(|| {
                start.wait();
                finished.wait();
            });

            assert_eq!(main_count, 0);
            assert!(handle.join().unwrap() > 0);
        }

        #[test]
        fn freeing_a_buffer_counts() {
            let buffer = std::hint::black_box(vec![0_u8; 19]);
            let count = allocation_count_during(move || drop(buffer));
            assert!(count > 0);
        }

        #[test]
        fn nested_scope_count_isolated_and_included_by_outer_scope() {
            let outer = allocation_count_during(|| {
                let inner = allocation_count_during(|| {
                    std::hint::black_box(vec![0_u8; 11]);
                });
                assert!(inner > 0);
                std::hint::black_box(vec![0_u8; 13]);
            });

            assert!(outer >= 2);
        }
    }
}

/// Click measurement for transition tests on tone inputs.
#[cfg(test)]
pub(crate) mod test_signal {
    /// What is left of `signal` after the FIR `1 - 2cos(w)z^-1 + z^-2` for each
    /// tone, which cancels a steady sinusoid exactly. A slowly moving gain
    /// leaves a small residual; a step or a restart leaves a large one.
    pub(crate) fn tone_residual(signal: &[f32], tones_hz: &[f64], sample_rate: f64) -> Vec<f64> {
        let mut residual: Vec<f64> = signal.iter().map(|&sample| f64::from(sample)).collect();
        for &tone_hz in tones_hz {
            let c = 2.0 * (std::f64::consts::TAU * tone_hz / sample_rate).cos();
            residual = (2..residual.len())
                .map(|n| residual[n] - c * residual[n - 1] + residual[n - 2])
                .collect();
        }
        residual
    }

    /// Largest residual magnitude among signal samples `start..end`.
    pub(crate) fn max_residual(
        signal: &[f32],
        tones_hz: &[f64],
        sample_rate: f64,
        start: usize,
        end: usize,
    ) -> f64 {
        let offset = 2 * tones_hz.len();
        tone_residual(signal, tones_hz, sample_rate)[start.saturating_sub(offset)..end - offset]
            .iter()
            .fold(0.0, |peak, value| peak.max(value.abs()))
    }

    pub(crate) fn sine(frequency_hz: f64, amplitude: f64, sample_rate: f64, n: usize) -> f32 {
        (amplitude * (std::f64::consts::TAU * frequency_hz * n as f64 / sample_rate).sin()) as f32
    }
}

#[cfg(test)]
pub(crate) mod rt_scan;

// Re-export main types
pub use audio::{AudioProcessor, PyAudioProcessor};
pub use dsp::{Biquad, Compressor, DeEsser, Limiter, NoiseGate, ParametricEQ, RNNoiseProcessor};

/// Run a pyfunction body so a Rust panic becomes a `RuntimeError`. PyO3's own
/// `PanicException` derives from `BaseException`, which the app's
/// `except Exception` handlers do not catch.
pub(crate) fn catch_panic<T>(body: impl FnOnce() -> PyResult<T>) -> PyResult<T> {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(body)).unwrap_or_else(|payload| {
        Err(pyo3::exceptions::PyRuntimeError::new_err(format!(
            "internal error: the native audio core panicked: {}",
            panic_message(payload.as_ref())
        )))
    })
}

/// The text a panic carried (`panic!` with a literal or a formatted message).
pub(crate) fn panic_message(payload: &(dyn std::any::Any + Send)) -> String {
    payload
        .downcast_ref::<&str>()
        .map(|message| (*message).to_string())
        .or_else(|| payload.downcast_ref::<String>().cloned())
        .unwrap_or_else(|| "non-string panic payload".to_string())
}

const MIN_SAMPLE_RATE: f64 = 8_000.0;
const MAX_SAMPLE_RATE: f64 = 768_000.0;

/// The sample-rate range the offline entry points accept (EQ responses,
/// simulators, the resampler).
pub(crate) fn validate_sample_rate(sample_rate: f64) -> PyResult<()> {
    if !sample_rate.is_finite() || !(MIN_SAMPLE_RATE..=MAX_SAMPLE_RATE).contains(&sample_rate) {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "sample_rate must be finite and between {MIN_SAMPLE_RATE:.0} and {MAX_SAMPLE_RATE:.0} Hz"
        )));
    }
    Ok(())
}

pub(crate) type PyEqBandV2 = (String, f64, f64, f64, u8, bool);
pub(crate) type PyEqBandDynamic = (bool, f64, f64, f64, f64);

pub(crate) fn parse_eq_v2_bands(
    bands: &[PyEqBandV2],
    sample_rate: f64,
) -> PyResult<Vec<dsp::EqBandConfig>> {
    validate_sample_rate(sample_rate)?;
    if bands.len() != dsp::eq::NUM_BANDS {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "expected {} EQ bands, got {}",
            dsp::eq::NUM_BANDS,
            bands.len()
        )));
    }
    let mut configs = Vec::with_capacity(dsp::eq::NUM_BANDS);
    for (index, (filter_type, frequency_hz, gain_db, q, slope, enabled)) in bands.iter().enumerate()
    {
        let filter_type = dsp::EqFilterType::from_name(filter_type).ok_or_else(|| {
            pyo3::exceptions::PyValueError::new_err(format!(
                "band {index} has unsupported EQ filter type: {filter_type}"
            ))
        })?;
        let config = dsp::EqBandConfig {
            filter_type,
            frequency_hz: *frequency_hz,
            gain_db: *gain_db,
            q: *q,
            slope_db_per_octave: *slope,
            enabled: *enabled,
            dynamic_enabled: config_ranges::EQ_DYNAMIC_ENABLED_DEFAULT,
            dynamic_threshold_db: config_ranges::EQ_DYNAMIC_THRESHOLD_DEFAULT_DB,
            dynamic_range_db: config_ranges::EQ_DYNAMIC_RANGE_DEFAULT_DB,
            dynamic_attack_ms: config_ranges::EQ_DYNAMIC_ATTACK_DEFAULT_MS,
            dynamic_release_ms: config_ranges::EQ_DYNAMIC_RELEASE_DEFAULT_MS,
        };
        config
            .validate(index, sample_rate)
            .map_err(pyo3::exceptions::PyValueError::new_err)?;
        configs.push(config);
    }
    Ok(configs)
}

fn apply_eq_dynamic_bands(
    configs: &mut [dsp::EqBandConfig],
    dynamic_bands: &[PyEqBandDynamic],
    sample_rate: f64,
) -> PyResult<()> {
    if dynamic_bands.len() != dsp::eq::NUM_BANDS {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "expected {} dynamic EQ bands, got {}",
            dsp::eq::NUM_BANDS,
            dynamic_bands.len()
        )));
    }
    for (index, &(enabled, threshold_db, range_db, attack_ms, release_ms)) in
        dynamic_bands.iter().enumerate()
    {
        configs[index].dynamic_enabled = enabled;
        configs[index].dynamic_threshold_db = threshold_db;
        configs[index].dynamic_range_db = range_db;
        configs[index].dynamic_attack_ms = attack_ms;
        configs[index].dynamic_release_ms = release_ms;
        configs[index]
            .validate(index, sample_rate)
            .map_err(pyo3::exceptions::PyValueError::new_err)?;
    }
    Ok(())
}

#[pyfunction]
fn eq_magnitude_response_v2(
    frequencies_hz: Vec<f64>,
    bands: Vec<PyEqBandV2>,
    sample_rate: f64,
) -> PyResult<Vec<f64>> {
    catch_panic(|| {
        let configs = parse_eq_v2_bands(&bands, sample_rate)?;
        let nyquist = sample_rate / 2.0;
        if frequencies_hz.iter().any(|frequency_hz| {
            !frequency_hz.is_finite() || *frequency_hz < 0.0 || *frequency_hz > nyquist
        }) {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "response frequencies must be finite and between 0 Hz and Nyquist",
            ));
        }

        let mut eq = ParametricEQ::new(sample_rate);
        for (index, config) in configs.into_iter().enumerate() {
            eq.set_band_config(index, config);
        }
        Ok(eq.magnitude_response_db(&frequencies_hz))
    })
}

#[pyfunction]
#[pyo3(signature = (audio, sample_rate, bands, return_output_audio=false, dynamic_bands=None))]
fn simulate_eq_v2(
    py: Python<'_>,
    audio: &Bound<'_, PyAny>,
    sample_rate: f64,
    bands: Vec<PyEqBandV2>,
    return_output_audio: bool,
    dynamic_bands: Option<Vec<PyEqBandDynamic>>,
) -> PyResult<Py<PyAny>> {
    crate::catch_panic(|| {
        let mut configs = parse_eq_v2_bands(&bands, sample_rate)?;
        if let Some(ref dyn_bands) = dynamic_bands {
            apply_eq_dynamic_bands(&mut configs, dyn_bands, sample_rate)?;
        }
        let input = crate::py_buffer::vec_f32_1d(audio, "audio")?;
        if input.iter().any(|sample| !sample.is_finite()) {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "audio must contain only finite samples",
            ));
        }
        let sample_count = input.len();

        let (
            output,
            input_peak,
            output_peak,
            input_true_peak,
            output_true_peak,
            input_rms,
            output_rms,
            max_response_db,
            runtime_ms,
            non_finite_output,
        ) = py.detach(move || {
            let mut eq = ParametricEQ::new(sample_rate);
            for (index, config) in configs.into_iter().enumerate() {
                eq.set_band_config(index, config);
            }
            eq.reset();

            let mut output = input.clone();
            let started = Instant::now();
            eq.process_block_inplace(&mut output);
            let runtime_ms = started.elapsed().as_secs_f64() * 1000.0;

            let input_square_sum = input
                .iter()
                .map(|sample| f64::from(*sample) * f64::from(*sample))
                .sum::<f64>();
            let output_square_sum = output
                .iter()
                .map(|sample| f64::from(*sample) * f64::from(*sample))
                .sum::<f64>();
            let divisor = input.len().max(1) as f64;
            let input_peak = input
                .iter()
                .fold(0.0_f32, |peak, sample| peak.max(sample.abs()));
            let output_peak = output
                .iter()
                .fold(0.0_f32, |peak, sample| peak.max(sample.abs()));
            let mut input_true_peak_detector = dsp::TruePeakDetector::new();
            let mut output_true_peak_detector = dsp::TruePeakDetector::new();
            let input_true_peak = input_true_peak_detector.process_block(&input);
            let output_true_peak = output_true_peak_detector.process_block(&output);
            let response_frequencies = (0..512)
                .map(|index| 20.0 * (20_000.0_f64 / 20.0).powf(index as f64 / 511.0))
                .collect::<Vec<_>>();
            let max_response_db = eq
                .magnitude_response_db(&response_frequencies)
                .into_iter()
                .fold(f64::NEG_INFINITY, f64::max);
            let input_rms = (input_square_sum / divisor).sqrt();
            let output_rms = (output_square_sum / divisor).sqrt();
            let non_finite_output = output.iter().any(|sample| !sample.is_finite());

            (
                output,
                input_peak,
                output_peak,
                input_true_peak,
                output_true_peak,
                input_rms,
                output_rms,
                max_response_db,
                runtime_ms,
                non_finite_output,
            )
        });

        let diagnostics = pyo3::types::PyDict::new(py);
        diagnostics.set_item("input_sample_peak", input_peak)?;
        diagnostics.set_item("output_sample_peak", output_peak)?;
        diagnostics.set_item("input_true_peak", input_true_peak)?;
        diagnostics.set_item("output_true_peak", output_true_peak)?;
        diagnostics.set_item("input_rms", input_rms)?;
        diagnostics.set_item("output_rms", output_rms)?;
        diagnostics.set_item("max_response_db", max_response_db)?;
        diagnostics.set_item("runtime_ms", runtime_ms)?;
        diagnostics.set_item("sample_count", sample_count)?;
        diagnostics.set_item("algorithmic_latency_samples", 0)?;
        diagnostics.set_item("non_finite_output", non_finite_output)?;
        if return_output_audio {
            diagnostics.set_item(
                "output_audio",
                crate::py_buffer::to_py_f32_array(py, &output)?,
            )?;
        }
        Ok(diagnostics.into_any().unbind())
    })
}

#[pyfunction]
fn _k_weighted_48k<'py>(py: Python<'py>, audio: &Bound<'_, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    catch_panic(|| {
        let mut samples = crate::py_buffer::vec_f64_1d(audio, "audio")?;
        let output = py.detach(move || {
            dsp::loudness::k_weighted_48k_inplace(&mut samples);
            samples
        });
        crate::py_buffer::to_py_f64_array(py, &output)
    })
}

/// Python module initialization
#[pymodule]
fn mic_eq_core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    // Main audio processor
    m.add_class::<audio::PyAudioProcessor>()?;
    m.add_class::<audio::processor::LiveTelemetrySnapshot>()?;
    m.add_class::<audio::processor::LevelMeterTracker>()?;
    m.add_class::<audio::processor::EqGraphCurves>()?;

    // VAD Gate Mode enum (VAD feature only)
    #[cfg(feature = "vad")]
    m.add_class::<audio::PyGateMode>()?;

    // Device enumeration & preview playback
    m.add_class::<audio::DeviceInfo>()?;
    m.add_class::<audio::PreviewPlayer>()?;
    audio::apo_bridge::register(m)?;
    m.add_function(wrap_pyfunction!(audio::list_input_devices, m)?)?;
    m.add_function(wrap_pyfunction!(audio::list_output_devices, m)?)?;
    m.add_function(wrap_pyfunction!(
        audio::processor::simulate_auto_eq_chain,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        audio::processor::simulate_auto_makeup_control,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        audio::processor::simulate_product_resampler_py,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        audio::processor::product_resampler_configuration,
        m
    )?)?;
    #[cfg(feature = "vad")]
    m.add_function(wrap_pyfunction!(
        audio::processor::simulate_gate_suppressor_order,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(eq_magnitude_response_v2, m)?)?;
    m.add_function(wrap_pyfunction!(
        audio::processor::compute_eq_graph_curves,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        audio::processor::input_prefilter_response_db,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(simulate_eq_v2, m)?)?;
    m.add_function(wrap_pyfunction!(_k_weighted_48k, m)?)?;
    m.add_function(wrap_pyfunction!(analysis::python_api::clamp, m)?)?;
    m.add_function(wrap_pyfunction!(analysis::python_api::band_mean, m)?)?;
    m.add_function(wrap_pyfunction!(analysis::python_api::resample_poly, m)?)?;
    m.add_function(wrap_pyfunction!(
        analysis::python_api::generate_probe_signal,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(analysis::python_api::analyze_latency, m)?)?;
    m.add_function(wrap_pyfunction!(
        analysis::python_api::find_peaks_distance_prominence,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        analysis::python_api::map_causal_vad_probabilities,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(config_ranges::processing_ranges, m)?)?;
    m.add_function(wrap_pyfunction!(config_ranges::processing_defaults, m)?)?;
    m.add_function(wrap_pyfunction!(config_ranges::processing_constants, m)?)?;
    m.add_function(wrap_pyfunction!(config_ranges::noise_model_ids, m)?)?;

    analysis::cancel::register(m)?;
    analysis::headroom::register(m)?;
    analysis::qpc_latency::register(m)?;
    analysis::eq_response::register(m)?;
    analysis::dynamic_mud::register(m)?;
    analysis::spectral_ops::register(m)?;
    analysis::spectrum::register(m)?;
    analysis::noise_reference::register(m)?;
    analysis::listening_comparison::register(m)?;
    analysis::eq_fit::register(m)?;
    analysis::target::register(m)?;
    analysis::dynamic_bands::register(m)?;
    analysis::eq_quality::register(m)?;
    analysis::failure_detection::register(m)?;
    analysis::deesser_fusion::register(m)?;
    analysis::compressor_cal::register(m)?;
    analysis::joint_tuning::register(m)?;
    analysis::optimizer::register(m)?;
    analysis::pipeline::register(m)?;
    analysis::voice_setup_features::register(m)?;
    analysis::voice_setup_verify::register(m)?;
    analysis::voice_setup::register(m)?;
    platform::register(m)?;
    config::register(m)?;
    app_logic::register(m)?;

    #[cfg(feature = "vad")]
    m.add_function(wrap_pyfunction!(
        audio::processor::analyze_vad_probabilities,
        m
    )?)?;
    #[cfg(feature = "vad")]
    m.add_function(wrap_pyfunction!(
        analysis::python_api::analyze_offline_vad,
        m
    )?)?;

    #[cfg(feature = "deepfilter")]
    {
        #[cfg(target_os = "linux")]
        audioforge_dsp::deepfilter_ffi::set_worker_thread_hooks(
            audioforge_dsp::deepfilter_ffi::WorkerThreadHooks {
                promote: |sample_rate, timeout, answered| {
                    let _ = audio::realtime::promote_current_thread(sample_rate, timeout, answered);
                    None
                },
                busy_limit: || Some(audio::realtime::realtime_busy_limit()),
            },
        );
        m.add_function(wrap_pyfunction!(configure_deepfilter_runtime_paths, m)?)?;
    }

    #[cfg(target_os = "linux")]
    {
        m.add_function(wrap_pyfunction!(
            audio::virtual_mic::create_virtual_microphone,
            m
        )?)?;
        m.add_function(wrap_pyfunction!(
            audio::virtual_mic::virtual_microphone_running,
            m
        )?)?;
        m.add_function(wrap_pyfunction!(
            audio::virtual_mic::default_source_is_virtual_microphone,
            m
        )?)?;
        m.add_function(wrap_pyfunction!(
            audio::virtual_mic::default_source_watch_failed,
            m
        )?)?;
    }

    Ok(())
}

#[cfg(feature = "deepfilter")]
#[pyfunction]
#[pyo3(signature = (library_path=None, model_path=None))]
fn configure_deepfilter_runtime_paths(
    library_path: Option<&str>,
    model_path: Option<&str>,
) -> PyResult<()> {
    catch_panic(|| {
        dsp::deepfilter_ffi::configure_app_owned_paths(library_path, model_path)
            .map_err(pyo3::exceptions::PyValueError::new_err)
    })
}

#[cfg(test)]
mod boundary_tests {
    use super::*;

    fn default_bands() -> Vec<PyEqBandV2> {
        (0..dsp::eq::NUM_BANDS)
            .map(|index| {
                (
                    "bell".to_string(),
                    100.0 * (index + 1) as f64,
                    0.0,
                    1.0,
                    12,
                    true,
                )
            })
            .collect()
    }

    fn eq_response_error(bands: Vec<PyEqBandV2>, sample_rate: f64) -> String {
        eq_magnitude_response_v2(vec![1000.0], bands, sample_rate)
            .expect_err("out-of-range input must be rejected")
            .to_string()
    }

    #[test]
    fn eq_response_v2_rejects_values_outside_the_live_eq_ranges() {
        assert!(eq_magnitude_response_v2(vec![1000.0], default_bands(), 48_000.0).is_ok());

        let mut bands = default_bands();
        bands[3].2 = 1e300;
        assert!(eq_response_error(bands, 48_000.0).contains("Band 3"));

        let mut bands = default_bands();
        bands[4].3 = 1e300;
        assert!(eq_response_error(bands, 48_000.0).contains("Band 4"));

        let mut bands = default_bands();
        bands[5].1 = 1e-3;
        assert!(eq_response_error(bands, 48_000.0).contains("Band 5"));

        assert!(eq_response_error(default_bands(), 1e300).contains("sample_rate"));
    }

    #[test]
    fn eq_response_v2_bounds_sample_rate_like_simulate_eq_v2() {
        let bands = default_bands();
        for sample_rate in [1e9, 1_000.0] {
            let error = eq_magnitude_response_v2(vec![1000.0], bands.clone(), sample_rate)
                .expect_err("sample rate outside 8-768 kHz must be rejected");
            assert!(error.to_string().contains("sample_rate"));
        }
    }

    #[pyfunction]
    fn guarded_panic() -> PyResult<()> {
        catch_panic(|| panic!("test panic"))
    }

    /// Every module-level `#[pyfunction]` must run its body under `catch_panic`,
    /// or a Rust panic reaches Python as a `BaseException` the app does not catch.
    #[test]
    fn every_pyfunction_runs_under_catch_panic() {
        let lib = include_str!("lib.rs");
        let production = &lib[..lib
            .find(
                "#[cfg(test)]
mod boundary_tests",
            )
            .unwrap()];
        let api = include_str!("audio/processor/python_api.rs");
        let device = include_str!("audio/device.rs");
        let resampling = include_str!("audio/processor/resampling.rs");
        let telemetry = include_str!("audio/processor/telemetry.rs");
        let qpc_latency = include_str!("analysis/qpc_latency.rs");
        let eq_response = include_str!("analysis/eq_response.rs");
        let dynamic_mud = include_str!("analysis/dynamic_mud.rs");
        let spectral_ops = include_str!("analysis/spectral_ops.rs");
        let spectrum = include_str!("analysis/spectrum.rs");
        let noise_reference = include_str!("analysis/noise_reference.rs");
        let listening_comparison = include_str!("analysis/listening_comparison.rs");
        let eq_fit = include_str!("analysis/eq_fit.rs");
        let target = include_str!("analysis/target.rs");
        let dynamic_bands = include_str!("analysis/dynamic_bands.rs");
        let eq_quality = include_str!("analysis/eq_quality.rs");
        let failure_detection = include_str!("analysis/failure_detection.rs");
        let deesser_fusion = include_str!("analysis/deesser_fusion.rs");
        let compressor_cal = include_str!("analysis/compressor_cal.rs");
        let joint_tuning = include_str!("analysis/joint_tuning.rs");
        let headroom = include_str!("analysis/headroom.rs");
        let optimizer = include_str!("analysis/optimizer.rs");
        let pipeline = include_str!("analysis/pipeline.rs");
        let voice_setup_features = include_str!("analysis/voice_setup_features.rs");
        let voice_setup_verify = include_str!("analysis/voice_setup_verify.rs");
        let voice_setup = include_str!("analysis/voice_setup.rs");
        let platform = include_str!("platform/mod.rs");
        let volume_lock = include_str!("platform/win32_volume_lock.rs");
        let config_mod = include_str!("config/mod.rs");
        let mut checked = 0;
        for source in [
            production,
            api,
            device,
            resampling,
            telemetry,
            qpc_latency,
            eq_response,
            dynamic_mud,
            spectral_ops,
            spectrum,
            noise_reference,
            listening_comparison,
            eq_fit,
            target,
            dynamic_bands,
            eq_quality,
            failure_detection,
            deesser_fusion,
            compressor_cal,
            joint_tuning,
            headroom,
            optimizer,
            pipeline,
            voice_setup_features,
            voice_setup_verify,
            voice_setup,
            platform,
            volume_lock,
            config_mod,
        ] {
            // Also `#[pyfunction(name = ...)]` (only real attribute lines, not doc comments).
            let normalized = source.replace("\r\n", "\n");
            for chunk in normalized.split("\n#[pyfunction").skip(1) {
                let body = match chunk.find("\n}\n") {
                    Some(end) => &chunk[..end],
                    None => chunk
                        .strip_suffix("\n}")
                        .expect("pyfunction missing closing brace"),
                };
                let name = body.split("fn ").nth(1).unwrap().split('(').next().unwrap();
                assert!(
                    body.contains("catch_panic"),
                    "{name} is not under catch_panic"
                );
                checked += 1;
            }
        }
        assert!(checked >= 13, "only {checked} pyfunctions found");
    }

    #[test]
    fn pyfunction_panic_becomes_a_runtime_error() {
        Python::initialize();
        Python::attach(|py| {
            let guarded = wrap_pyfunction!(guarded_panic, py).unwrap();
            let error = guarded.call0().unwrap_err();
            assert!(error.is_instance_of::<pyo3::exceptions::PyRuntimeError>(py));
            assert!(error.is_instance_of::<pyo3::exceptions::PyException>(py));
            assert!(
                error.to_string().contains("test panic"),
                "the panic message is lost: {error}"
            );
        });
    }
}
