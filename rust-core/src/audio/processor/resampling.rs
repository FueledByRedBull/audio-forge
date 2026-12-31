use super::{
    PIPEWIRE_STREAM_DELAY_CYCLES, PROCESS_IDLE_MAX_SLEEP_US, PROCESS_IDLE_RECENT_INPUT_WINDOW_US,
    PROCESS_IDLE_SLEEP_US, PRODUCT_RESAMPLER_SINC_LEN, PRODUCT_RESAMPLER_WINDOW_NAME,
    RESAMPLER_CHUNK_SIZE,
};
use crate::audio::rt::{store_rt_error, FixedAudioBuffer, RtErrorCode};
use pyo3::prelude::*;
use rubato::audioadapter_buffers::direct::SequentialSlice;
use rubato::{
    calculate_cutoff, Async, FixedAsync, Indexing, Resampler, SincInterpolationParameters,
    SincInterpolationType, WindowFunction,
};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::time::Instant;

pub(super) fn duration_samples(sample_rate: u32, duration_ms: u32) -> usize {
    (((sample_rate as u64) * duration_ms as u64 + 500) / 1000).max(1) as usize
}

pub(super) fn samples_to_micros(samples: u64, sample_rate: u32) -> u64 {
    if sample_rate == 0 {
        0
    } else {
        samples.saturating_mul(1_000_000) / sample_rate as u64
    }
}

pub(super) fn smoothing_coeff_for_time_constant(sample_rate_hz: f32, time_constant_ms: f32) -> f32 {
    if !sample_rate_hz.is_finite()
        || sample_rate_hz <= 0.0
        || !time_constant_ms.is_finite()
        || time_constant_ms <= 0.0
    {
        0.0
    } else {
        (-1.0 / (sample_rate_hz * (time_constant_ms / 1000.0))).exp()
    }
}

pub(super) fn smoothing_coeff_for_block(
    sample_rate_hz: f32,
    time_constant_ms: f32,
    block_samples: usize,
) -> f32 {
    if block_samples == 0 {
        return 1.0;
    }
    if !sample_rate_hz.is_finite()
        || sample_rate_hz <= 0.0
        || !time_constant_ms.is_finite()
        || time_constant_ms <= 0.0
    {
        return 0.0;
    }

    (-(block_samples as f32) / (sample_rate_hz * (time_constant_ms / 1000.0))).exp()
}

pub(super) fn clear_resampler_output_samples(output: &mut [f64]) {
    output.fill(0.0);
}

pub(super) fn signal_input_resampler_failure(
    rt_error_code: &AtomicU32,
    restart_requested: &AtomicBool,
) {
    store_rt_error(rt_error_code, RtErrorCode::InputResamplerFailed);
    restart_requested.store(true, Ordering::Release);
}

pub(super) fn next_process_idle_sleep_us_with_pending(
    consecutive_idle_wakeups: u32,
    input_callback_age_us: u64,
    has_pending_work: bool,
) -> u64 {
    if has_pending_work || input_callback_age_us <= PROCESS_IDLE_RECENT_INPUT_WINDOW_US {
        return PROCESS_IDLE_SLEEP_US;
    }

    let backoff_shift = consecutive_idle_wakeups.min(4);
    PROCESS_IDLE_SLEEP_US
        .saturating_mul(1_u64 << backoff_shift)
        .min(PROCESS_IDLE_MAX_SLEEP_US)
}

/// Predictive idle sleep: when the measured input callback period indicates
/// the next packet is due within 1.5 ms, clamp sleep to 250-500 us instead of
/// backing off across the incoming packet.
pub(super) fn next_process_idle_sleep_us_with_prediction(
    consecutive_idle_wakeups: u32,
    input_callback_age_us: u64,
    has_pending_work: bool,
    measured_period_us: u64,
) -> u64 {
    let base = next_process_idle_sleep_us_with_pending(
        consecutive_idle_wakeups,
        input_callback_age_us,
        has_pending_work,
    );
    if measured_period_us > 0
        && input_callback_age_us >= measured_period_us.saturating_sub(1_500)
        && input_callback_age_us <= measured_period_us.saturating_add(5_000)
    {
        let predictive_cap = if has_pending_work { 250 } else { 500 };
        return base.min(predictive_cap);
    }
    base
}

#[derive(Clone, Copy)]
pub(super) struct LatencyComponents {
    pub(super) input_resampler_delay_samples: u64,
    pub(super) output_buffer_samples: u64,
    pub(super) stream_delay_samples: u64,
    pub(super) output_sample_rate: u32,
    pub(super) output_resampler_delay_samples: u64,
    pub(super) suppressor_latency_samples: u64,
    pub(super) limiter_lookahead_samples: u64,
    pub(super) true_peak_lookahead_samples: u64,
    pub(super) processing_sample_rate: u32,
}

/// The delay of the audio streams themselves, for the output's callback size
/// when running on PipeWire (which buffers two graph cycles).
pub(super) fn stream_delay_samples(callback_frames: u32, is_pipewire: bool) -> u64 {
    if is_pipewire {
        PIPEWIRE_STREAM_DELAY_CYCLES * callback_frames as u64
    } else {
        0
    }
}

pub(super) fn total_reported_latency_us(components: LatencyComponents) -> u64 {
    let input_resampler_latency_us = samples_to_micros(
        components.input_resampler_delay_samples,
        components.processing_sample_rate,
    );
    let output_latency_us = samples_to_micros(
        components.output_buffer_samples,
        components.output_sample_rate,
    );
    let stream_latency_us = samples_to_micros(
        components.stream_delay_samples,
        components.output_sample_rate,
    );
    let output_resampler_latency_us = samples_to_micros(
        components.output_resampler_delay_samples,
        components.output_sample_rate,
    );
    let suppressor_latency_us = samples_to_micros(
        components.suppressor_latency_samples,
        components.processing_sample_rate,
    );
    // Both limiter delays stay in the path while limiting is disabled.
    let limiter_latency_us = samples_to_micros(
        components.limiter_lookahead_samples,
        components.processing_sample_rate,
    )
    .saturating_add(samples_to_micros(
        components.true_peak_lookahead_samples,
        components.output_sample_rate,
    ));

    output_latency_us
        .saturating_add(stream_latency_us)
        .saturating_add(input_resampler_latency_us)
        .saturating_add(output_resampler_latency_us)
        .saturating_add(suppressor_latency_us)
        .saturating_add(limiter_latency_us)
}

/// What the output device holds after the queue: its whole buffer, which the
/// renderer keeps full, plus half a callback period for where the callback
/// falls in it. Zero when the buffer is unknown.
pub(super) fn output_device_latency_us(
    buffer_frames: u32,
    period_frames: u32,
    sample_rate: u32,
) -> u64 {
    if buffer_frames == 0 {
        return 0;
    }
    samples_to_micros(u64::from(buffer_frames), sample_rate)
        .saturating_add(samples_to_micros(u64::from(period_frames), sample_rate) / 2)
}

/// The latency to show: the engine plus exactly one of the measured route or
/// the output device's buffering. A measured route already holds the device's
/// buffering, so the device terms are added only when no route is set.
pub(super) fn displayed_latency_us(engine_us: u64, compensation_us: u64, device_us: u64) -> u64 {
    engine_us.saturating_add(if compensation_us > 0 {
        compensation_us
    } else {
        device_us
    })
}

/// 4-point cubic Hermite (Catmull-Rom) interpolation between `y1` (t=0) and `y2` (t=1).
#[inline]
fn cubic_hermite(y0: f32, y1: f32, y2: f32, y3: f32, t: f32) -> f32 {
    let c0 = y1;
    let c1 = 0.5 * (y2 - y0);
    let c2 = y0 - 2.5 * y1 + 2.0 * y2 - 0.5 * y3;
    let c3 = 0.5 * (y3 - y0) + 1.5 * (y1 - y2);
    ((c3 * t + c2) * t + c1) * t + c0
}

#[derive(Clone, Copy)]
pub(super) struct DriftRetimer {
    next_source_position: f64,
    /// Three prior input samples `[x[-3], x[-2], x[-1]]` for chunk-invariant cubic Hermite.
    prev_samples: [f32; 3],
    has_history: bool,
    /// Critically damped PI integrator state (fractional rate ratio).
    pub(super) integral_ratio: f64,
    /// Output sample rate used by the PI controller time step.
    pub(super) sample_rate_hz: f32,
    pub(super) raw_trim_active: bool,
}

impl Default for DriftRetimer {
    fn default() -> Self {
        Self {
            next_source_position: 0.0,
            prev_samples: [0.0; 3],
            has_history: false,
            integral_ratio: 0.0,
            sample_rate_hz: 48_000.0,
            raw_trim_active: false,
        }
    }
}

impl DriftRetimer {
    pub(super) fn with_sample_rate(sample_rate_hz: f32) -> Self {
        Self {
            sample_rate_hz: sample_rate_hz.max(1.0),
            ..Self::default()
        }
    }

    pub(super) fn reset(&mut self) {
        let sample_rate_hz = self.sample_rate_hz;
        *self = Self {
            sample_rate_hz,
            ..Self::default()
        };
    }
}

#[inline]
fn drift_sample_at(input: &[f32], prev: &[f32; 3], idx: isize) -> f32 {
    if idx >= 0 {
        input[idx as usize]
    } else if idx == -1 {
        prev[2]
    } else if idx == -2 {
        prev[1]
    } else {
        prev[0]
    }
}

pub(super) fn retime_audio_block<'a, const N: usize>(
    input: &[f32],
    speed_ratio: f32,
    max_output_len: usize,
    output: &'a mut FixedAudioBuffer<f32, N>,
    state: &mut DriftRetimer,
) -> &'a [f32] {
    if input.is_empty() || max_output_len == 0 {
        output.clear();
        return output.as_slice();
    }

    if !state.has_history {
        state.prev_samples = [input[0]; 3];
        state.has_history = true;
    }

    let speed_ratio = speed_ratio.max(0.5) as f64;
    let output_limit = max_output_len.min(output.capacity());
    let input_len = input.len() as isize;
    output.clear();
    loop {
        let source_position = state.next_source_position;
        let idx = source_position.floor() as isize;
        // Require `idx + 2 < input.len()` so 4-point cubic Hermite is strictly
        // chunk-invariant across arbitrary block splits (1-2 samples lookahead).
        if idx + 2 >= input_len {
            break;
        }
        let fraction = (source_position - idx as f64) as f32;
        let sample = if fraction <= f32::EPSILON {
            drift_sample_at(input, &state.prev_samples, idx)
        } else {
            cubic_hermite(
                drift_sample_at(input, &state.prev_samples, idx - 1),
                drift_sample_at(input, &state.prev_samples, idx),
                drift_sample_at(input, &state.prev_samples, idx + 1),
                drift_sample_at(input, &state.prev_samples, idx + 2),
                fraction,
            )
        };

        if output.len() < output_limit {
            let _ = output.push(sample);
        }
        state.next_source_position += speed_ratio;
    }

    state.next_source_position -= input.len() as f64;
    if input.len() >= 3 {
        let tail = &input[input.len() - 3..];
        state.prev_samples = [tail[0], tail[1], tail[2]];
    } else {
        for &s in input {
            state.prev_samples[0] = state.prev_samples[1];
            state.prev_samples[1] = state.prev_samples[2];
            state.prev_samples[2] = s;
        }
    }

    output.as_slice()
}

pub(super) fn build_sinc_resampler(
    input_rate: u32,
    output_rate: u32,
    chunk_size: usize,
) -> Result<Async<f64>, String> {
    build_sinc_resampler_with_quality(
        input_rate,
        output_rate,
        chunk_size,
        PRODUCT_RESAMPLER_SINC_LEN,
        product_resampler_window(),
    )
}

fn product_resampler_window() -> WindowFunction {
    WindowFunction::Blackman
}

fn build_sinc_resampler_with_quality(
    input_rate: u32,
    output_rate: u32,
    chunk_size: usize,
    sinc_len: usize,
    window: WindowFunction,
) -> Result<Async<f64>, String> {
    let ratio = output_rate as f64 / input_rate as f64;
    let params = SincInterpolationParameters {
        sinc_len,
        f_cutoff: Some(calculate_cutoff(sinc_len, window)),
        interpolation: SincInterpolationType::Cubic,
        oversampling_factor: 256,
        window,
    };
    Async::<f64>::new_sinc(ratio, 1.2, &params, chunk_size, 1, FixedAsync::Input)
        .map_err(|e| e.to_string())
}

fn resampler_window_from_name(name: &str) -> Option<WindowFunction> {
    match name {
        "blackman_harris" => Some(WindowFunction::BlackmanHarris),
        "blackman_harris_squared" => Some(WindowFunction::BlackmanHarris2),
        "blackman" => Some(WindowFunction::Blackman),
        "blackman_squared" => Some(WindowFunction::Blackman2),
        "hann" => Some(WindowFunction::Hann),
        "hann_squared" => Some(WindowFunction::Hann2),
        _ => None,
    }
}

pub(super) const MAX_SIMULATED_RESAMPLER_CHUNK_SIZE: usize = 1024;

pub fn simulate_product_resampler(
    samples: Vec<f64>,
    input_rate: u32,
    output_rate: u32,
    chunk_size: usize,
    sinc_len: Option<usize>,
    window: Option<&str>,
) -> PyResult<(Vec<f64>, usize, usize, Vec<u64>)> {
    // Bounds the rate ratio (at most 96x), which sizes the output buffers.
    crate::validate_sample_rate(f64::from(input_rate))?;
    crate::validate_sample_rate(f64::from(output_rate))?;
    if !(1..=MAX_SIMULATED_RESAMPLER_CHUNK_SIZE).contains(&chunk_size) {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "chunk_size must be between 1 and {MAX_SIMULATED_RESAMPLER_CHUNK_SIZE}"
        )));
    }
    let sinc_len = sinc_len.unwrap_or(PRODUCT_RESAMPLER_SINC_LEN);
    if !(32..=2048).contains(&sinc_len) || !sinc_len.is_power_of_two() {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "sinc_len must be a power of two between 32 and 2048",
        ));
    }
    let window = match window {
        Some(name) => resampler_window_from_name(name).ok_or_else(|| {
            pyo3::exceptions::PyValueError::new_err(format!(
                "unsupported resampler window {name:?}"
            ))
        })?,
        None => product_resampler_window(),
    };
    if samples.iter().any(|sample| !sample.is_finite()) {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "samples must be finite",
        ));
    }

    let mut resampler =
        build_sinc_resampler_with_quality(input_rate, output_rate, chunk_size, sinc_len, window)
            .map_err(pyo3::exceptions::PyRuntimeError::new_err)?;
    let delay = resampler.output_delay();
    let expected_frames =
        ((samples.len() as f64 * output_rate as f64) / input_rate as f64).round() as usize;
    let out_cap = resampler.output_frames_max().max(1);
    let mut output_buffer = vec![0.0_f64; out_cap];
    let mut output = Vec::with_capacity(expected_frames.saturating_add(delay));
    let mut block_times_ns = Vec::new();
    let mut remaining = samples.as_slice();

    while remaining.len() >= resampler.input_frames_next() {
        let needed = resampler.input_frames_next();
        let in_adapter = SequentialSlice::new(&remaining[..needed], 1, needed)
            .map_err(|error| pyo3::exceptions::PyRuntimeError::new_err(error.to_string()))?;
        let mut out_adapter = SequentialSlice::new_mut(&mut output_buffer[..], 1, out_cap)
            .map_err(|error| pyo3::exceptions::PyRuntimeError::new_err(error.to_string()))?;
        let started = Instant::now();
        let (consumed, produced) = resampler
            .process_into_buffer(&in_adapter, &mut out_adapter, None)
            .map_err(|error| pyo3::exceptions::PyRuntimeError::new_err(error.to_string()))?;
        block_times_ns.push(started.elapsed().as_nanos().min(u64::MAX as u128) as u64);
        output.extend_from_slice(&output_buffer[..produced]);
        remaining = &remaining[consumed..];
    }
    if !remaining.is_empty() {
        let in_adapter = SequentialSlice::new(remaining, 1, remaining.len())
            .map_err(|error| pyo3::exceptions::PyRuntimeError::new_err(error.to_string()))?;
        let mut out_adapter = SequentialSlice::new_mut(&mut output_buffer[..], 1, out_cap)
            .map_err(|error| pyo3::exceptions::PyRuntimeError::new_err(error.to_string()))?;
        let indexing = Indexing::new().partial_len(remaining.len());
        let started = Instant::now();
        let (_consumed, produced) = resampler
            .process_into_buffer(&in_adapter, &mut out_adapter, Some(&indexing))
            .map_err(|error| pyo3::exceptions::PyRuntimeError::new_err(error.to_string()))?;
        block_times_ns.push(started.elapsed().as_nanos().min(u64::MAX as u128) as u64);
        output.extend_from_slice(&output_buffer[..produced]);
    }
    let flush_target = expected_frames.saturating_add(delay);
    let empty_input: [f64; 0] = [];
    let flush_indexing = Indexing::new().partial_len(0);
    while output.len() < flush_target {
        let in_adapter = SequentialSlice::new(&empty_input[..], 1, 0)
            .map_err(|error| pyo3::exceptions::PyRuntimeError::new_err(error.to_string()))?;
        let mut out_adapter = SequentialSlice::new_mut(&mut output_buffer[..], 1, out_cap)
            .map_err(|error| pyo3::exceptions::PyRuntimeError::new_err(error.to_string()))?;
        let started = Instant::now();
        let (_consumed, produced) = resampler
            .process_into_buffer(&in_adapter, &mut out_adapter, Some(&flush_indexing))
            .map_err(|error| pyo3::exceptions::PyRuntimeError::new_err(error.to_string()))?;
        block_times_ns.push(started.elapsed().as_nanos().min(u64::MAX as u128) as u64);
        if produced == 0 {
            return Err(pyo3::exceptions::PyRuntimeError::new_err(
                "resampler flush produced no frames before reaching the expected length",
            ));
        }
        output.extend_from_slice(&output_buffer[..produced]);
    }

    Ok((output, delay, expected_frames, block_times_ns))
}

#[pyfunction(name = "simulate_product_resampler")]
#[pyo3(signature = (
    samples,
    input_rate,
    output_rate,
    chunk_size=RESAMPLER_CHUNK_SIZE,
    sinc_len=None,
    window=None
))]
pub fn simulate_product_resampler_py(
    py: Python<'_>,
    samples: Vec<f64>,
    input_rate: u32,
    output_rate: u32,
    chunk_size: usize,
    sinc_len: Option<usize>,
    window: Option<&str>,
) -> PyResult<(Vec<f64>, usize, usize, Vec<u64>)> {
    let window = window.map(str::to_owned);
    crate::catch_panic(|| {
        py.detach(move || {
            simulate_product_resampler(
                samples,
                input_rate,
                output_rate,
                chunk_size,
                sinc_len,
                window.as_deref(),
            )
        })
    })
}

#[pyfunction]
pub fn product_resampler_configuration() -> PyResult<(usize, String, String, usize, usize)> {
    crate::catch_panic(|| {
        Ok((
            PRODUCT_RESAMPLER_SINC_LEN,
            PRODUCT_RESAMPLER_WINDOW_NAME.to_string(),
            "cubic".to_string(),
            256,
            RESAMPLER_CHUNK_SIZE,
        ))
    })
}

#[inline]
pub(super) fn has_resampler_output_capacity<const N: usize>(
    scratch: &FixedAudioBuffer<f32, N>,
    outbuf: &[f64],
) -> bool {
    !outbuf.is_empty() && scratch.remaining() >= outbuf.len()
}

#[cfg(test)]
mod product_window_tests {
    use super::*;

    /// The rejected `blackman_harris_squared` window was 10.3 dB off at 20 kHz
    /// when resampling 44.1 to 48 kHz (`evaluation/resampler-quality-report.json`);
    /// the product window holds the report's 0.25 dB passband gate.
    #[test]
    fn product_resampler_passband_is_flat_at_20_khz() {
        let (input_rate, output_rate, tone_hz) = (44_100_u32, 48_000_u32, 20_000.0_f64);
        let input: Vec<f64> = (0..input_rate as usize)
            .map(|n| {
                0.5 * (2.0 * std::f64::consts::PI * tone_hz * n as f64 / input_rate as f64).sin()
            })
            .collect();
        let (output, _delay, expected, _timings) = simulate_product_resampler(
            input,
            input_rate,
            output_rate,
            RESAMPLER_CHUNK_SIZE,
            None,
            None,
        )
        .unwrap();

        let margin = output_rate as usize / 4;
        let steady = &output[margin..expected - margin];
        let rms = (steady.iter().map(|s| s * s).sum::<f64>() / steady.len() as f64).sqrt();
        let gain_db = 20.0 * (rms / (0.5 / 2.0_f64.sqrt())).log10();

        assert!(gain_db.abs() < 0.25, "20 kHz gain {gain_db:.3} dB");
    }

    #[test]
    fn drift_retimer_reset_clears_all_state_and_preserves_sample_rate() {
        let mut retimer = DriftRetimer::with_sample_rate(44_100.0);
        let mut scratch = FixedAudioBuffer::<f32, 512>::new();
        let block: Vec<f32> = (0..256)
            .map(|i| (2.0 * std::f32::consts::PI * 440.0 * i as f32 / 44_100.0).sin() * 0.5)
            .collect();

        for _ in 0..5 {
            let _ = retime_audio_block(&block, 1.0017, 512, &mut scratch, &mut retimer);
        }
        retimer.integral_ratio = 320.0e-6;
        retimer.raw_trim_active = true;
        assert!(retimer.has_history);

        retimer.reset();
        assert_eq!(retimer.sample_rate_hz, 44_100.0);
        assert_eq!(retimer.integral_ratio, 0.0);
        assert!(!retimer.raw_trim_active);
        assert!(!retimer.has_history);
        assert_eq!(retimer.next_source_position, 0.0);
        assert_eq!(retimer.prev_samples, [0.0; 3]);

        // Output after reset must be bit-identical to a fresh DriftRetimer.
        let mut fresh = DriftRetimer::with_sample_rate(44_100.0);
        let mut fresh_scratch = FixedAudioBuffer::<f32, 512>::new();
        let after_reset = retime_audio_block(&block, 1.0005, 512, &mut scratch, &mut retimer);
        let from_fresh = retime_audio_block(&block, 1.0005, 512, &mut fresh_scratch, &mut fresh);
        assert_eq!(after_reset.len(), from_fresh.len());
        for (&a, &b) in after_reset.iter().zip(from_fresh.iter()) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
    }

    #[test]
    fn drift_retimer_long_running_stream_has_no_runaway_phase_accumulation() {
        const BLOCK_LEN: usize = 480;
        const NUM_BLOCKS: usize = 5_000; // 50 s at 48 kHz (2.4M samples)

        for &speed_ratio in &[0.999_f32, 0.9998, 1.0, 1.0002, 1.001] {
            let mut state = DriftRetimer::with_sample_rate(48_000.0);
            let mut scratch = FixedAudioBuffer::<f32, 1024>::new();
            let mut input = [0.0_f32; BLOCK_LEN];
            let mut total_output = 0_usize;

            for block_idx in 0..NUM_BLOCKS {
                let base = block_idx * BLOCK_LEN;
                for (i, sample) in input.iter_mut().enumerate() {
                    let phase = 2.0 * std::f64::consts::PI * 440.0 * (base + i) as f64 / 48_000.0;
                    *sample = (0.5 * phase.sin()) as f32;
                }
                let out = retime_audio_block(&input, speed_ratio, 1024, &mut scratch, &mut state);
                assert!(
                    state.next_source_position.is_finite()
                        && (-2.5..=2.5).contains(&state.next_source_position),
                    "phase accumulated out of bounds for ratio={speed_ratio} at block={block_idx}: pos={}",
                    state.next_source_position
                );
                for &s in out {
                    assert!(s.is_finite(), "non-finite sample for ratio={speed_ratio}");
                    assert!(
                        s.abs() <= 0.6,
                        "amplitude blowup for ratio={speed_ratio}: {s}"
                    );
                }
                total_output += out.len();
            }

            let expected = (NUM_BLOCKS * BLOCK_LEN) as f64 / f64::from(speed_ratio);
            assert!(
                (total_output as f64 - expected).abs() <= 4.0,
                "long-run output count drifted for ratio={speed_ratio}: got {total_output}, expected ~{expected:.1}"
            );
        }
    }
}
