//! Conservative low-mid dynamic mud detector and proposer for Auto-EQ.
//!
//! Replaces the Python/NumPy FFT-overlap-add IIR convolution workaround with a
//! direct time-domain second-order Direct Form II Transposed filter in `f64`,
//! reusing [`crate::dsp::biquad::rbj_biquad_coeffs_raw`] and
//! [`crate::dsp::eq::power_envelope_time_constant_to_coeff`] so the offline
//! detector stays locked to the live dynamic EQ sidechain.

use std::f64::consts::PI;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PyFloat, PyInt};
use realfft::RealFftPlanner;

use super::map_causal_vad_probabilities;
pub use super::spectral_ops::log_freq_quadrature_weights;
use crate::catch_panic;
use crate::config_ranges::{
    EQ_DYNAMIC_ATTACK_MAX_MS, EQ_DYNAMIC_ATTACK_MIN_MS, EQ_DYNAMIC_RANGE_MAX_DB,
    EQ_DYNAMIC_RANGE_MIN_DB, EQ_DYNAMIC_RELEASE_MAX_MS, EQ_DYNAMIC_RELEASE_MIN_MS,
    EQ_DYNAMIC_THRESHOLD_MAX_DB, EQ_DYNAMIC_THRESHOLD_MIN_DB,
};
use crate::dsp::biquad::{rbj_biquad_coeffs_raw, BiquadType};
use crate::dsp::eq::power_envelope_time_constant_to_coeff;
use crate::py_buffer;

pub const MUD_MIN_HZ: f64 = 125.0;
pub const MUD_MAX_HZ: f64 = 280.0;
pub const MID_MIN_HZ: f64 = 500.0;
pub const MID_MAX_HZ: f64 = 2000.0;
pub const MIN_CAPTURE_CONFIDENCE: f64 = 0.55;
pub const MIN_GLOBAL_SNR_DB: f64 = 10.0;
pub const MIN_ACTIVE_FRAMES: usize = 12;
pub const FRAME_DURATION_S: f64 = 0.040;
pub const HOP_DURATION_S: f64 = 0.020;
pub const MUD_BAND_INDEX: usize = 1;
pub const MUD_DEFAULT_FREQ_HZ: f64 = 160.0;
pub const MUD_FREQ_MIN_HZ: f64 = 130.0;
pub const MUD_FREQ_MAX_HZ: f64 = 260.0;
pub const MUD_THRESHOLD_MIN_DB: f64 = -34.0;
pub const MUD_THRESHOLD_MAX_DB: f64 = -14.0;
pub const MUD_RANGE_MIN_MAG_DB: f64 = 1.5;
pub const MUD_RANGE_MAX_MAG_DB: f64 = 3.5;
pub const MUD_ATTACK_MS: f64 = 18.0;
pub const MUD_RELEASE_MS: f64 = 130.0;
pub const DETECTOR_BLOCK_DURATION_S: f64 = 0.002;
pub const DETECTOR_ENV_FLOOR_SQ: f64 = 1e-30;
pub const DETECTOR_LEVEL_FLOOR_SQ: f64 = 1e-12;
pub const MIN_BIQUAD_FREQUENCY_HZ: f64 = 1e-3;
pub const NYQUIST_FRACTION_MAX: f64 = 0.5 * (1.0 - 1e-9);
pub const F0_MIN_HZ: f64 = 70.0;
pub const F0_MAX_HZ: f64 = 320.0;
pub const F0_VOICED_CORR_MIN: f64 = 0.55;
pub const F0_MAX_ANALYSIS_FRAMES: usize = 200;
pub const F0_GUARD_OCTAVES: f64 = 0.25;
pub const MUD_REASON: &str = "low-mid proximity boom detected";

/// Scalar metadata extracted from Auto-EQ settings for dynamic mud detection.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DynamicMudInputs {
    pub apply_recommended: bool,
    pub capture_confidence: Option<f64>,
    pub global_snr_db: Option<f64>,
}

/// Conservative dynamic cut proposal targeting tone band 1.
#[derive(Clone, Debug, PartialEq)]
pub struct DynamicMudProposal {
    pub enabled: bool,
    pub band_index: usize,
    pub frequency_hz: f64,
    pub q: f64,
    pub threshold_db: f64,
    pub range_db: f64,
    pub attack_ms: f64,
    pub release_ms: f64,
    pub peak_excess_db: f64,
    pub mud_burst_db: f64,
    pub reason: &'static str,
    pub estimated_f0_hz: Option<f64>,
}

/// Return constant-0-dB-peak RBJ BandPass coefficients matching `eq.rs`/`biquad.rs`.
pub fn rbj_bandpass_coeffs(frequency_hz: f64, q: f64, sample_rate: f64) -> ([f64; 3], [f64; 3]) {
    let max_freq = (sample_rate * NYQUIST_FRACTION_MAX).max(MIN_BIQUAD_FREQUENCY_HZ);
    let freq = frequency_hz.clamp(MIN_BIQUAD_FREQUENCY_HZ, max_freq);
    let q_det = q.clamp(0.5, 6.0);
    let (b0, b1, b2, a0, a1, a2) =
        rbj_biquad_coeffs_raw(BiquadType::BandPass, freq, 0.0, q_det, sample_rate);
    ([b0 / a0, b1 / a0, b2 / a0], [1.0, a1 / a0, a2 / a0])
}

/// Real time-domain second-order IIR filter (Direct Form II Transposed) in `f64`.
///
/// Exact match to `scipy.signal.lfilter(b, a, audio)` without FFT truncation error.
pub fn filter_biquad(audio: &[f64], b: [f64; 3], a: [f64; 3]) -> Result<Vec<f64>, String> {
    if audio.is_empty() {
        return Ok(Vec::new());
    }
    let a0 = a[0];
    if !a0.is_finite() || a0 == 0.0 {
        return Err("biquad denominator a[0] must be finite and non-zero".to_string());
    }
    let b0 = b[0] / a0;
    let b1 = b[1] / a0;
    let b2 = b[2] / a0;
    let a1 = a[1] / a0;
    let a2 = a[2] / a0;

    let mut out = Vec::with_capacity(audio.len());
    let mut z1 = 0.0_f64;
    let mut z2 = 0.0_f64;
    for &x in audio {
        let y = b0 * x + z1;
        z1 = b1 * x - a1 * y + z2;
        z2 = b2 * x - a2 * y;
        out.push(y);
    }
    Ok(out)
}

/// Estimate the `eq.rs` dynamic sidechain envelope level (dBFS) per frame.
///
/// Fuses the Direct Form II Transposed biquad filter directly into the block
/// mean-square and envelope recursion so no sample-rate scratch buffer is
/// allocated.
#[allow(clippy::too_many_arguments)]
pub fn detector_envelope_db(
    audio: &[f64],
    sample_rate: f64,
    frequency_hz: f64,
    q: f64,
    attack_ms: f64,
    release_ms: f64,
    frame_ends: &[i64],
    frame_size: Option<usize>,
) -> Vec<f64> {
    if audio.is_empty() || frame_ends.is_empty() {
        return Vec::new();
    }
    let (b, a) = rbj_bandpass_coeffs(frequency_hz, q, sample_rate);
    let a0 = a[0];
    if !a0.is_finite() || a0 == 0.0 {
        return Vec::new();
    }
    let b0 = b[0] / a0;
    let b1 = b[1] / a0;
    let b2 = b[2] / a0;
    let a1 = a[1] / a0;
    let a2 = a[2] / a0;

    let block_len =
        ((sample_rate * DETECTOR_BLOCK_DURATION_S).round_ties_even() as isize).max(1) as usize;
    let rem = audio.len() % block_len;
    let num_blocks = audio.len() / block_len + usize::from(rem > 0);

    // Reuse `eq.rs`'s `power_envelope_time_constant_to_coeff` at the block rate
    // (`sr / block_len`) so power tracks `E(t)^2` at exact -8.6859 dB per tau.
    let block_rate = sample_rate / block_len as f64;
    let atk = power_envelope_time_constant_to_coeff(attack_ms, block_rate);
    let rel = power_envelope_time_constant_to_coeff(release_ms, block_rate);
    let tail_rate = if rem > 0 {
        sample_rate / rem as f64
    } else {
        block_rate
    };
    let atk_tail = power_envelope_time_constant_to_coeff(attack_ms, tail_rate);
    let rel_tail = power_envelope_time_constant_to_coeff(release_ms, tail_rate);

    let mut env_blocks = Vec::with_capacity(num_blocks);
    let mut z1 = 0.0_f64;
    let mut z2 = 0.0_f64;
    let mut env_sq = 0.0_f64;
    let mut sum_sq = 0.0_f64;
    let mut count = 0usize;

    for &x in audio {
        let y = b0 * x + z1;
        z1 = b1 * x - a1 * y + z2;
        z2 = b2 * x - a2 * y;
        sum_sq += y * y;
        count += 1;
        if count == block_len {
            let val = sum_sq / block_len as f64;
            let coeff = if val > env_sq { atk } else { rel };
            env_sq = coeff * env_sq + (1.0 - coeff) * val;
            if env_sq < DETECTOR_ENV_FLOOR_SQ || !env_sq.is_finite() {
                env_sq = 0.0;
            }
            env_blocks.push(env_sq);
            sum_sq = 0.0;
            count = 0;
        }
    }
    if count > 0 {
        let val = sum_sq / count as f64;
        let coeff = if val > env_sq { atk_tail } else { rel_tail };
        env_sq = coeff * env_sq + (1.0 - coeff) * val;
        if env_sq < DETECTOR_ENV_FLOOR_SQ || !env_sq.is_finite() {
            env_sq = 0.0;
        }
        env_blocks.push(env_sq);
    }

    let eff_frame_size = frame_size.unwrap_or_else(|| {
        ((sample_rate * FRAME_DURATION_S).round_ties_even() as isize).max(256) as usize
    }) as i64;
    let half_frame = eff_frame_size.div_euclid(2);
    let max_idx = (env_blocks.len() - 1) as i64;
    let block_len_i64 = block_len as i64;
    frame_ends
        .iter()
        .map(|&end| {
            let center = end - half_frame;
            let block_idx = center.div_euclid(block_len_i64).clamp(0, max_idx) as usize;
            10.0 * env_blocks[block_idx].max(DETECTOR_LEVEL_FLOOR_SQ).log10()
        })
        .collect()
}

/// NumPy-compatible linear-interpolated percentile in `[0, 100]`.
fn percentile(values: &[f64], q_pct: f64) -> f64 {
    if values.is_empty() || values.iter().any(|v| v.is_nan()) {
        return f64::NAN;
    }
    if values.len() == 1 {
        return values[0];
    }
    let mut buf = values.to_vec();
    let virtual_idx = (buf.len() - 1) as f64 * (q_pct / 100.0);
    let lo = virtual_idx.floor() as usize;
    let hi = (lo + 1).min(buf.len() - 1);
    let gamma = virtual_idx - lo as f64;
    let (_, &mut below, right) = buf.select_nth_unstable_by(lo, f64::total_cmp);
    let above = if hi == lo {
        below
    } else {
        right
            .iter()
            .copied()
            .min_by(f64::total_cmp)
            .unwrap_or(below)
    };
    let diff = above - below;
    if gamma >= 0.5 {
        above - diff * (1.0 - gamma)
    } else {
        below + diff * gamma
    }
}

fn median(values: &[f64]) -> f64 {
    percentile(values, 50.0)
}

fn estimate_voiced_f0_from_slices<'a>(
    num_frames: usize,
    frame_size: usize,
    sample_rate: f64,
    get_frame: impl Fn(usize) -> &'a [f64],
) -> Option<f64> {
    if num_frames == 0 || frame_size < 16 || sample_rate <= 0.0 || !sample_rate.is_finite() {
        return None;
    }

    let lag_min = ((sample_rate / F0_MAX_HZ) as usize).max(1);
    let lag_max = (frame_size / 2).min((sample_rate / F0_MIN_HZ) as usize);
    if lag_min >= lag_max {
        return None;
    }

    let sampled_indices: Vec<usize> = if num_frames > F0_MAX_ANALYSIS_FRAMES {
        let last = (num_frames - 1) as f64;
        let denom = (F0_MAX_ANALYSIS_FRAMES - 1) as f64;
        (0..F0_MAX_ANALYSIS_FRAMES)
            .map(|i| ((i as f64 * last) / denom).floor() as usize)
            .collect()
    } else {
        (0..num_frames).collect()
    };

    let n_fft = (2 * frame_size - 1).next_power_of_two();
    let mut planner = RealFftPlanner::<f64>::new();
    let r2c = planner.plan_fft_forward(n_fft);
    let c2r = planner.plan_fft_inverse(n_fft);
    let mut time_buf = r2c.make_input_vec();
    let mut spec_buf = r2c.make_output_vec();
    let mut fwd_scratch = r2c.make_scratch_vec();
    let mut inv_scratch = c2r.make_scratch_vec();
    let mut autocorr = c2r.make_output_vec();
    let inv_scale = 1.0 / n_fft as f64;

    let mut f0_estimates = Vec::new();
    for &frame_idx in &sampled_indices {
        let frame = get_frame(frame_idx);
        let mean: f64 = frame.iter().sum::<f64>() / frame_size as f64;
        for (dst, &src) in time_buf[..frame_size].iter_mut().zip(frame.iter()) {
            *dst = src - mean;
        }
        time_buf[frame_size..].fill(0.0);

        if r2c
            .process_with_scratch(&mut time_buf, &mut spec_buf, &mut fwd_scratch)
            .is_err()
        {
            continue;
        }
        for bin in &mut spec_buf {
            let power = bin.re * bin.re + bin.im * bin.im;
            bin.re = power;
            bin.im = 0.0;
        }
        // RealFFT requires DC and Nyquist imaginary parts to be zero (already set).
        if c2r
            .process_with_scratch(&mut spec_buf, &mut autocorr, &mut inv_scratch)
            .is_err()
        {
            continue;
        }
        let r0 = autocorr[0] * inv_scale;
        if !r0.is_finite() || r0 <= 1e-12 {
            continue;
        }
        let inv_r0 = inv_scale / r0;

        let mut best_idx = lag_min;
        let mut best_peak = autocorr[lag_min] * inv_r0;
        for (lag_idx, &corr) in autocorr
            .iter()
            .enumerate()
            .take(lag_max + 1)
            .skip(lag_min + 1)
        {
            let val = corr * inv_r0;
            if val > best_peak {
                best_peak = val;
                best_idx = lag_idx;
            }
        }
        if !best_peak.is_finite() || best_peak < F0_VOICED_CORR_MIN {
            continue;
        }

        let mut lag = best_idx as f64;
        if best_idx > lag_min && best_idx < lag_max {
            let left = autocorr[best_idx - 1] * inv_r0;
            let center = best_peak;
            let right = autocorr[best_idx + 1] * inv_r0;
            let denom = left - 2.0 * center + right;
            if denom.is_finite() && denom.abs() > 1e-12 {
                let delta = 0.5 * (left - right) / denom;
                if (-0.5..=0.5).contains(&delta) {
                    lag = best_idx as f64 + delta;
                }
            }
        }
        if lag > 0.0 {
            let f0_hz = (sample_rate / lag).clamp(F0_MIN_HZ, F0_MAX_HZ);
            f0_estimates.push(f0_hz);
        }
    }

    let min_voiced = 3.max(6.min(3.max(sampled_indices.len() / 4)));
    if f0_estimates.len() < min_voiced {
        return None;
    }
    Some(median(&f0_estimates))
}

/// Estimate median voiced fundamental frequency (Hz) via `realfft` autocorrelation.
pub fn estimate_voiced_f0_hz(
    active_frames: &[f64],
    num_frames: usize,
    frame_size: usize,
    sample_rate: f64,
) -> Option<f64> {
    if active_frames.len() != num_frames.checked_mul(frame_size)? {
        return None;
    }
    estimate_voiced_f0_from_slices(num_frames, frame_size, sample_rate, |idx| {
        &active_frames[idx * frame_size..(idx + 1) * frame_size]
    })
}

fn within_dynamic_bounds(
    threshold_db: f64,
    range_db: f64,
    attack_ms: f64,
    release_ms: f64,
) -> bool {
    let checks = [
        (
            threshold_db,
            EQ_DYNAMIC_THRESHOLD_MIN_DB,
            EQ_DYNAMIC_THRESHOLD_MAX_DB,
        ),
        (range_db, EQ_DYNAMIC_RANGE_MIN_DB, EQ_DYNAMIC_RANGE_MAX_DB),
        (
            attack_ms,
            EQ_DYNAMIC_ATTACK_MIN_MS,
            EQ_DYNAMIC_ATTACK_MAX_MS,
        ),
        (
            release_ms,
            EQ_DYNAMIC_RELEASE_MIN_MS,
            EQ_DYNAMIC_RELEASE_MAX_MS,
        ),
    ];
    checks
        .iter()
        .all(|&(val, lo, hi)| val.is_finite() && lo <= val && val <= hi)
}

fn round_to_2_decimals(value: f64) -> f64 {
    (value * 100.0).round_ties_even() / 100.0
}

fn round_to_1_decimal(value: f64) -> f64 {
    (value * 10.0).round_ties_even() / 10.0
}

fn peak_index(values: &[f64]) -> (usize, f64) {
    let mut best_idx = 0;
    let mut best_val = values[0];
    for (idx, &val) in values.iter().enumerate().skip(1) {
        if val > best_val {
            best_val = val;
            best_idx = idx;
        }
    }
    (best_idx, best_val)
}

fn quantize_mud_freq(raw_peak_freq: f64) -> f64 {
    if raw_peak_freq.is_finite() && raw_peak_freq > 0.0 {
        ((raw_peak_freq / 5.0).round_ties_even() * 5.0).clamp(MUD_FREQ_MIN_HZ, MUD_FREQ_MAX_HZ)
    } else {
        MUD_DEFAULT_FREQ_HZ
    }
}

fn hanning_window(size: usize) -> Vec<f64> {
    if size == 0 {
        return Vec::new();
    }
    if size == 1 {
        return vec![1.0];
    }
    let denom = (size - 1) as f64;
    (0..size)
        .map(|i| 0.5 - 0.5 * (2.0 * PI * i as f64 / denom).cos())
        .collect()
}

/// Propose a conservative dynamic cut for bursty low-mid proximity boom/mud.
///
/// Returns `None` when static Auto-EQ abstains, capture confidence/SNR is
/// insufficient, or the recording lacks clear low-mid excess plus bursty surges.
pub fn propose_dynamic_mud_band(
    audio_data: &[f64],
    sample_rate: f64,
    freqs: &[f64],
    measured_db: &[f64],
    target_db: &[f64],
    inputs: &DynamicMudInputs,
    vad_probabilities: Option<&[f64]>,
) -> Option<DynamicMudProposal> {
    if !inputs.apply_recommended {
        return None;
    }
    let confidence = inputs.capture_confidence?;
    if !confidence.is_finite() || confidence < MIN_CAPTURE_CONFIDENCE {
        return None;
    }
    if let Some(snr_db) = inputs.global_snr_db {
        if snr_db.is_finite() && snr_db < MIN_GLOBAL_SNR_DB {
            return None;
        }
    }
    if !sample_rate.is_finite() || sample_rate < 8_000.0 {
        return None;
    }
    if audio_data.is_empty()
        || !audio_data.iter().all(|v| v.is_finite())
        || freqs.is_empty()
        || freqs.len() != measured_db.len()
        || freqs.len() != target_db.len()
    {
        return None;
    }

    let mut mud_freqs = Vec::new();
    let mut excess_db = Vec::new();
    for i in 0..freqs.len() {
        let f = freqs[i];
        let m = measured_db[i];
        let t = target_db[i];
        if f.is_finite() && (MUD_MIN_HZ..=MUD_MAX_HZ).contains(&f) && m.is_finite() && t.is_finite()
        {
            mud_freqs.push(f);
            excess_db.push(m - t);
        }
    }
    if mud_freqs.is_empty() {
        return None;
    }

    let (mut peak_idx, mut peak_excess_db) = peak_index(&excess_db);
    if !peak_excess_db.is_finite() || peak_excess_db < 1.5 {
        return None;
    }
    let mud_weights = log_freq_quadrature_weights(&mud_freqs);
    let mut weighted_excess_db: f64 = mud_weights
        .iter()
        .zip(excess_db.iter())
        .map(|(&w, &e)| w * e)
        .sum();
    let mut raw_peak_freq = mud_freqs[peak_idx];
    let mut frequency_hz = quantize_mud_freq(raw_peak_freq);

    let frame_size =
        ((sample_rate * FRAME_DURATION_S).round_ties_even() as isize).max(256) as usize;
    let hop_size = ((sample_rate * HOP_DURATION_S).round_ties_even() as isize).max(128) as usize;
    if audio_data.len() < frame_size {
        return None;
    }

    let num_frames = (audio_data.len() - frame_size) / hop_size + 1;
    if num_frames < MIN_ACTIVE_FRAMES {
        return None;
    }

    let mut frame_db = Vec::with_capacity(num_frames);
    let mut frame_ends = Vec::with_capacity(num_frames);
    for frame_idx in 0..num_frames {
        let start = frame_idx * hop_size;
        let frame = &audio_data[start..start + frame_size];
        let power: f64 = frame.iter().map(|&s| s * s).sum::<f64>() / frame_size as f64;
        frame_db.push(10.0 * power.max(DETECTOR_LEVEL_FLOOR_SQ).log10());
        frame_ends.push((start + frame_size) as i64);
    }

    let sr_int = sample_rate.round_ties_even() as i64;
    let frame_vad = vad_probabilities.and_then(|probs| {
        map_causal_vad_probabilities(probs, &frame_ends, || {
            Ok::<_, std::convert::Infallible>(sr_int)
        })
        .ok()
        .flatten()
    });
    let active_mask: Vec<bool> = match frame_vad {
        Some(ref vad) if vad.iter().filter(|&&p| p >= 0.5).count() >= MIN_ACTIVE_FRAMES => {
            vad.iter().map(|&p| p >= 0.5).collect()
        }
        _ => {
            let p10 = percentile(&frame_db, 10.0);
            let p90 = percentile(&frame_db, 90.0);
            let energy_threshold_db = (-60.0_f64).max((p10 + 6.0).min(p90 - 12.0));
            frame_db
                .iter()
                .map(|&db| db >= energy_threshold_db)
                .collect()
        }
    };
    let active_count = active_mask.iter().filter(|&&a| a).count();
    if active_count < MIN_ACTIVE_FRAMES {
        return None;
    }

    let num_bins = frame_size / 2 + 1;
    let bin_df = sample_rate / frame_size as f64;
    let fft_mud_bins: Vec<usize> = (0..num_bins)
        .filter(|&k| {
            let f = k as f64 * bin_df;
            (MUD_MIN_HZ..=MUD_MAX_HZ).contains(&f)
        })
        .collect();
    let fft_mid_bins: Vec<usize> = (0..num_bins)
        .filter(|&k| {
            let f = k as f64 * bin_df;
            (MID_MIN_HZ..=MID_MAX_HZ).contains(&f)
        })
        .collect();
    if fft_mud_bins.is_empty() || fft_mid_bins.is_empty() {
        return None;
    }

    // Index active frames directly inside `audio_data` without materializing a copy.
    let active_indices: Vec<usize> = active_mask
        .iter()
        .enumerate()
        .filter_map(|(frame_idx, &is_active)| is_active.then_some(frame_idx))
        .collect();

    let f0_hz = estimate_voiced_f0_from_slices(active_count, frame_size, sample_rate, |idx| {
        let start = active_indices[idx] * hop_size;
        &audio_data[start..start + frame_size]
    });
    if let Some(f0) = f0_hz {
        if raw_peak_freq.is_finite()
            && raw_peak_freq > 0.0
            && (raw_peak_freq / f0).log2().abs() < F0_GUARD_OCTAVES
        {
            let mut guarded_freqs = Vec::new();
            let mut guarded_excess = Vec::new();
            for (&f, &e) in mud_freqs.iter().zip(excess_db.iter()) {
                if (f.max(1e-9) / f0).log2().abs() >= F0_GUARD_OCTAVES {
                    guarded_freqs.push(f);
                    guarded_excess.push(e);
                }
            }
            if guarded_freqs.is_empty() {
                return None;
            }
            mud_freqs = guarded_freqs;
            excess_db = guarded_excess;
            let (new_peak_idx, new_peak_excess_db) = peak_index(&excess_db);
            peak_idx = new_peak_idx;
            peak_excess_db = new_peak_excess_db;
            if !peak_excess_db.is_finite() || peak_excess_db < 1.5 {
                return None;
            }
            let guarded_weights = log_freq_quadrature_weights(&mud_freqs);
            weighted_excess_db = guarded_weights
                .iter()
                .zip(excess_db.iter())
                .map(|(&w, &e)| w * e)
                .sum();
            raw_peak_freq = mud_freqs[peak_idx];
            frequency_hz = quantize_mud_freq(raw_peak_freq);
        }
    }

    let window = hanning_window(frame_size);
    let window_energy: f64 = window.iter().map(|&w| w * w).sum();
    if window_energy <= 0.0 {
        return None;
    }

    let norm = frame_size as f64 * window_energy;
    let is_even = frame_size.is_multiple_of(2);
    let one_sided_scale = |bin: usize| -> f64 {
        if bin == 0 || (is_even && bin == num_bins - 1) {
            1.0
        } else {
            2.0
        }
    };

    let mut planner = RealFftPlanner::<f64>::new();
    let r2c = planner.plan_fft_forward(frame_size);
    let mut time_buf = r2c.make_input_vec();
    let mut spec_buf = r2c.make_output_vec();
    let mut scratch = r2c.make_scratch_vec();

    let mut mud_to_mid_db = Vec::with_capacity(active_count);
    for &frame_idx in &active_indices {
        let start = frame_idx * hop_size;
        let frame = &audio_data[start..start + frame_size];
        let mean: f64 = frame.iter().sum::<f64>() / frame_size as f64;
        for ((dst, &src), &w) in time_buf.iter_mut().zip(frame.iter()).zip(window.iter()) {
            *dst = (src - mean) * w;
        }
        r2c.process_with_scratch(&mut time_buf, &mut spec_buf, &mut scratch)
            .ok()?;

        let mud_ms: f64 = fft_mud_bins
            .iter()
            .map(|&k| {
                let c = spec_buf[k];
                (c.re * c.re + c.im * c.im) * one_sided_scale(k) / norm
            })
            .sum();
        let mid_ms: f64 = fft_mid_bins
            .iter()
            .map(|&k| {
                let c = spec_buf[k];
                (c.re * c.re + c.im * c.im) * one_sided_scale(k) / norm
            })
            .sum();
        let mud_db = 10.0 * mud_ms.max(DETECTOR_LEVEL_FLOOR_SQ).log10();
        let mid_db = 10.0 * mid_ms.max(DETECTOR_LEVEL_FLOOR_SQ).log10();
        mud_to_mid_db.push(mud_db - mid_db);
    }

    let mud_burst_db = percentile(&mud_to_mid_db, 90.0) - percentile(&mud_to_mid_db, 50.0);
    if !mud_burst_db.is_finite() {
        return None;
    }

    let triggered = (mud_burst_db >= 4.5 && peak_excess_db >= 1.5)
        || (peak_excess_db >= 3.5 && mud_burst_db >= 3.0);
    if !triggered {
        return None;
    }

    let excess_prominence = (peak_excess_db - weighted_excess_db).max(0.0);
    let q = round_to_2_decimals((1.6 + 0.2 * excess_prominence).clamp(1.3, 2.0));
    let attack_ms = MUD_ATTACK_MS;
    let release_ms = MUD_RELEASE_MS;

    let det_env_db = detector_envelope_db(
        audio_data,
        sample_rate,
        frequency_hz,
        q,
        attack_ms,
        release_ms,
        &frame_ends,
        Some(frame_size),
    );
    if det_env_db.len() != active_mask.len() {
        return None;
    }
    let active_det_db: Vec<f64> = det_env_db
        .iter()
        .zip(active_mask.iter())
        .filter_map(|(&db, &is_active)| is_active.then_some(db))
        .collect();
    let mud_sidechain_p75_db = percentile(&active_det_db, 75.0);
    if !mud_sidechain_p75_db.is_finite() {
        return None;
    }

    let threshold_db = ((mud_sidechain_p75_db * 2.0).round_ties_even() / 2.0)
        .clamp(MUD_THRESHOLD_MIN_DB, MUD_THRESHOLD_MAX_DB);
    let raw_range_mag =
        1.2 + 0.35 * (peak_excess_db - 1.5).max(0.0) + 0.25 * (mud_burst_db - 3.0).max(0.0);
    let range_db = -(raw_range_mag.clamp(MUD_RANGE_MIN_MAG_DB, MUD_RANGE_MAX_MAG_DB) * 2.0)
        .round_ties_even()
        / 2.0;

    if !within_dynamic_bounds(threshold_db, range_db, attack_ms, release_ms) {
        return None;
    }

    Some(DynamicMudProposal {
        enabled: true,
        band_index: MUD_BAND_INDEX,
        frequency_hz,
        q,
        threshold_db,
        range_db,
        attack_ms,
        release_ms,
        peak_excess_db: round_to_2_decimals(peak_excess_db),
        mud_burst_db: round_to_2_decimals(mud_burst_db),
        reason: MUD_REASON,
        estimated_f0_hz: f0_hz.map(round_to_1_decimal),
    })
}

fn is_numpy_bool(value: &Bound<'_, PyAny>) -> bool {
    let ty = value.get_type();
    if let Ok(module) = ty.getattr("__module__") {
        if matches!(module.extract::<String>().as_deref(), Ok("numpy")) {
            if let Ok(name) = ty.name() {
                let s = name.to_string();
                return s == "bool_" || s == "bool";
            }
        }
    }
    false
}

fn flatten_f64(value: &Bound<'_, PyAny>) -> PyResult<Vec<f64>> {
    py_buffer::extract_f64_flat(value)
}

fn flatten_i64(value: &Bound<'_, PyAny>) -> PyResult<Vec<i64>> {
    py_buffer::extract_i64_flat(value)
}

fn finite_float_from_py(value: &Bound<'_, PyAny>) -> PyResult<Option<f64>> {
    if value.is_instance_of::<PyBool>() || is_numpy_bool(value) {
        return Ok(None);
    }
    let py = value.py();
    let is_num = value.is_instance_of::<PyInt>()
        || value.is_instance_of::<PyFloat>()
        || value.is_instance(&py.import("numbers")?.getattr("Real")?)?;
    if !is_num {
        return Ok(None);
    }
    let parsed: f64 = py.get_type::<PyFloat>().call1((value,))?.extract()?;
    Ok(parsed.is_finite().then_some(parsed))
}

fn extract_dynamic_mud_inputs(eq_settings: &Bound<'_, PyAny>) -> PyResult<DynamicMudInputs> {
    let apply_raw = eq_settings.call_method1("get", ("apply_recommended", false))?;
    let apply_recommended = apply_raw.is_truthy()?;
    let conf_raw = eq_settings.call_method1("get", ("capture_confidence",))?;
    let capture_confidence = finite_float_from_py(&conf_raw)?;
    let mut global_snr_db = None;
    for key in [
        "noise_referenced_snr_db",
        "spectrum_snr_db",
        "global_snr_db",
    ] {
        let snr_raw = eq_settings.call_method1("get", (key,))?;
        if let Some(parsed) = finite_float_from_py(&snr_raw)? {
            global_snr_db = Some(parsed);
            break;
        }
    }
    Ok(DynamicMudInputs {
        apply_recommended,
        capture_confidence,
        global_snr_db,
    })
}

fn proposal_to_pydict<'py>(
    py: Python<'py>,
    proposal: &DynamicMudProposal,
) -> PyResult<Bound<'py, PyDict>> {
    let dict = PyDict::new(py);
    dict.set_item("enabled", proposal.enabled)?;
    dict.set_item("band_index", proposal.band_index)?;
    dict.set_item("frequency_hz", proposal.frequency_hz)?;
    dict.set_item("q", proposal.q)?;
    dict.set_item("threshold_db", proposal.threshold_db)?;
    dict.set_item("range_db", proposal.range_db)?;
    dict.set_item("attack_ms", proposal.attack_ms)?;
    dict.set_item("release_ms", proposal.release_ms)?;
    dict.set_item("peak_excess_db", proposal.peak_excess_db)?;
    dict.set_item("mud_burst_db", proposal.mud_burst_db)?;
    dict.set_item("reason", proposal.reason)?;
    if let Some(f0) = proposal.estimated_f0_hz {
        dict.set_item("estimated_f0_hz", f0)?;
    }
    Ok(dict)
}

type PyBiquadCoeffsPair<'py> = (Bound<'py, PyAny>, Bound<'py, PyAny>);

#[pyfunction(name = "rbj_bandpass_coeffs")]
pub(crate) fn py_rbj_bandpass_coeffs<'py>(
    py: Python<'py>,
    frequency_hz: f64,
    q: f64,
    sample_rate: f64,
) -> PyResult<PyBiquadCoeffsPair<'py>> {
    catch_panic(|| {
        let (b, a) = rbj_bandpass_coeffs(frequency_hz, q, sample_rate);
        Ok((
            py_buffer::to_py_f64_array(py, &b)?,
            py_buffer::to_py_f64_array(py, &a)?,
        ))
    })
}

#[pyfunction(name = "filter_biquad")]
pub(crate) fn py_filter_biquad<'py>(
    py: Python<'py>,
    audio: &Bound<'py, PyAny>,
    b: &Bound<'py, PyAny>,
    a: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    catch_panic(|| {
        let x = flatten_f64(audio)?;
        let b_vec = flatten_f64(b)?;
        let a_vec = flatten_f64(a)?;
        if b_vec.len() != 3 || a_vec.len() != 3 {
            return Err(PyValueError::new_err(
                "biquad coefficient arrays b and a must each have length 3",
            ));
        }
        let filtered = py
            .detach(move || {
                filter_biquad(
                    &x,
                    [b_vec[0], b_vec[1], b_vec[2]],
                    [a_vec[0], a_vec[1], a_vec[2]],
                )
            })
            .map_err(PyValueError::new_err)?;
        py_buffer::to_py_f64_array(py, &filtered)
    })
}

#[pyfunction(name = "detector_envelope_db")]
#[pyo3(signature = (audio, sample_rate, frequency_hz, q, attack_ms, release_ms, frame_ends, frame_size = None))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn py_detector_envelope_db<'py>(
    py: Python<'py>,
    audio: &Bound<'py, PyAny>,
    sample_rate: f64,
    frequency_hz: f64,
    q: f64,
    attack_ms: f64,
    release_ms: f64,
    frame_ends: &Bound<'py, PyAny>,
    frame_size: Option<usize>,
) -> PyResult<Bound<'py, PyAny>> {
    catch_panic(|| {
        let x = flatten_f64(audio)?;
        let ends = flatten_i64(frame_ends)?;
        let env = py.detach(move || {
            detector_envelope_db(
                &x,
                sample_rate,
                frequency_hz,
                q,
                attack_ms,
                release_ms,
                &ends,
                frame_size,
            )
        });
        py_buffer::to_py_f64_array(py, &env)
    })
}

#[pyfunction(name = "estimate_voiced_f0_hz")]
pub(crate) fn py_estimate_voiced_f0_hz(
    py: Python<'_>,
    active_frames: &Bound<'_, PyAny>,
    sample_rate: f64,
) -> PyResult<Option<f64>> {
    catch_panic(|| {
        let (shape, flat) = py_buffer::flattened_f64(active_frames)?;
        if shape.len() != 2 {
            return Ok(None);
        }
        let rows = shape[0];
        let cols = shape[1];
        Ok(py.detach(move || estimate_voiced_f0_hz(&flat, rows, cols, sample_rate)))
    })
}

#[pyfunction(name = "propose_dynamic_mud_band")]
#[pyo3(signature = (audio_data, sample_rate, freqs, measured_db, target_db, eq_settings, vad_probabilities = None))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn py_propose_dynamic_mud_band<'py>(
    py: Python<'py>,
    audio_data: &Bound<'py, PyAny>,
    sample_rate: &Bound<'py, PyAny>,
    freqs: &Bound<'py, PyAny>,
    measured_db: &Bound<'py, PyAny>,
    target_db: &Bound<'py, PyAny>,
    eq_settings: &Bound<'py, PyAny>,
    vad_probabilities: Option<&Bound<'py, PyAny>>,
) -> PyResult<Option<Bound<'py, PyDict>>> {
    catch_panic(|| {
        let inputs = extract_dynamic_mud_inputs(eq_settings)?;
        if !inputs.apply_recommended {
            return Ok(None);
        }
        let Some(sr) = finite_float_from_py(sample_rate)? else {
            return Ok(None);
        };
        if sr < 8_000.0 {
            return Ok(None);
        }
        let audio = flatten_f64(audio_data)?;
        let freqs_vec = flatten_f64(freqs)?;
        let measured_vec = flatten_f64(measured_db)?;
        let target_vec = flatten_f64(target_db)?;
        let vad_vec = vad_probabilities.map(flatten_f64).transpose()?;

        let proposal = py.detach(move || {
            propose_dynamic_mud_band(
                &audio,
                sr,
                &freqs_vec,
                &measured_vec,
                &target_vec,
                &inputs,
                vad_vec.as_deref(),
            )
        });
        proposal
            .as_ref()
            .map(|p| proposal_to_pydict(py, p))
            .transpose()
    })
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(py_rbj_bandpass_coeffs, m)?)?;
    m.add_function(wrap_pyfunction!(py_filter_biquad, m)?)?;
    m.add_function(wrap_pyfunction!(py_detector_envelope_db, m)?)?;
    m.add_function(wrap_pyfunction!(py_estimate_voiced_f0_hz, m)?)?;
    m.add_function(wrap_pyfunction!(py_propose_dynamic_mud_band, m)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dsp::biquad::Biquad;

    fn make_voiced_signal(
        f0_hz: f64,
        duration_s: f64,
        sample_rate: f64,
        mud_freq_hz: f64,
        mud_amp: f64,
        mud_burst_amp: f64,
        voice_amp: f64,
    ) -> Vec<f64> {
        let len = (duration_s * sample_rate) as usize;
        (0..len)
            .map(|i| {
                let t = i as f64 / sample_rate;
                let body_env = 0.55 + 0.45 * (2.0 * PI * 2.5 * t).sin().clamp(-0.2, 1.0);
                let mut voice = 0.0;
                let mut h = 1;
                while (h as f64) * f0_hz <= 4000.0 && h < 18 {
                    let freq = h as f64 * f0_hz;
                    voice +=
                        (1.0 / (h as f64).powf(0.7)) * (2.0 * PI * freq * t + 0.3 * h as f64).sin();
                    h += 1;
                }
                let burst_gate = if (t % 1.0) < 0.25 { 1.0 } else { 0.0 };
                let mud =
                    (mud_amp + mud_burst_amp * burst_gate) * (2.0 * PI * mud_freq_hz * t).sin();
                voice_amp * body_env * voice + mud
            })
            .collect()
    }

    fn flat_and_muddy_spectrum(
        peak_hz: f64,
        excess_db: f64,
        sigma_oct: f64,
    ) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        let n = 1024;
        let freqs: Vec<f64> = (0..n)
            .map(|i| 20.0 + (20_000.0 - 20.0) * i as f64 / (n - 1) as f64)
            .collect();
        let target_db = vec![-24.0; n];
        let measured_db: Vec<f64> = freqs
            .iter()
            .map(|&f| {
                let oct = (f.max(1.0) / peak_hz).log2();
                -24.0 + excess_db * (-0.5 * (oct / sigma_oct).powi(2)).exp()
            })
            .collect();
        (freqs, measured_db, target_db)
    }

    #[test]
    fn rbj_bandpass_matches_biquad_struct_and_clamps_q() {
        let sr = 48_000.0;
        let (b, a) = rbj_bandpass_coeffs(170.0, 1.6, sr);
        let bq = Biquad::new(BiquadType::BandPass, 170.0, 0.0, 1.6, sr);
        let (b0, b1, b2, a1, a2) = bq.normalized_coefficients();
        assert!((b[0] - b0).abs() < 1e-15);
        assert!((b[1] - b1).abs() < 1e-15);
        assert!((b[2] - b2).abs() < 1e-15);
        assert_eq!(a[0], 1.0);
        assert!((a[1] - a1).abs() < 1e-15);
        assert!((a[2] - a2).abs() < 1e-15);

        assert_eq!(
            rbj_bandpass_coeffs(170.0, 0.1, sr),
            rbj_bandpass_coeffs(170.0, 0.5, sr)
        );
        assert_eq!(
            rbj_bandpass_coeffs(170.0, 12.0, sr),
            rbj_bandpass_coeffs(170.0, 6.0, sr)
        );
    }

    #[test]
    fn filter_biquad_matches_df2t_and_rejects_bad_a0() {
        let sr = 48_000.0;
        let (b, a) = rbj_bandpass_coeffs(170.0, 1.6, sr);
        let input: Vec<f64> = (0..4096)
            .map(|i| 0.5 * (2.0 * PI * 170.0 * i as f64 / sr).sin())
            .collect();
        let out = filter_biquad(&input, b, a).unwrap();
        assert_eq!(out.len(), input.len());
        // Steady-state 0 dB gain at center frequency.
        let peak = out[2048..].iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
        assert!((peak - 0.5).abs() < 0.01, "expected peak ~0.5, got {peak}");

        assert!(filter_biquad(&input, b, [0.0, 0.0, 0.0]).is_err());
        assert!(filter_biquad(&[], b, a).unwrap().is_empty());
    }

    #[test]
    fn detector_envelope_tracks_q_and_power_decay() {
        let sr = 48_000.0;
        let len = (3.0 * sr) as usize;
        let off_center: Vec<f64> = (0..len)
            .map(|i| {
                let t = i as f64 / sr;
                0.12 * (2.0 * PI * 260.0 * t).sin() + 0.02 * (2.0 * PI * 170.0 * t).sin()
            })
            .collect();
        let frame_size = (sr * FRAME_DURATION_S).round_ties_even() as usize;
        let hop_size = (sr * HOP_DURATION_S).round_ties_even() as usize;
        let num_frames = (len - frame_size) / hop_size + 1;
        let frame_ends: Vec<i64> = (0..num_frames)
            .map(|i| (i * hop_size + frame_size) as i64)
            .collect();

        let wide = detector_envelope_db(
            &off_center,
            sr,
            170.0,
            0.5,
            18.0,
            130.0,
            &frame_ends,
            Some(frame_size),
        );
        let narrow = detector_envelope_db(
            &off_center,
            sr,
            170.0,
            6.0,
            18.0,
            130.0,
            &frame_ends,
            Some(frame_size),
        );
        assert!(percentile(&wide, 75.0) - percentile(&narrow, 75.0) > 6.0);
    }

    #[test]
    fn propose_dynamic_mud_detects_burst_and_guards_f0() {
        let sr = 48_000.0;
        let inputs = DynamicMudInputs {
            apply_recommended: true,
            capture_confidence: Some(0.82),
            global_snr_db: Some(24.0),
        };

        // Bursty mud above low F0 (105 Hz) -> proposal emitted.
        let audio = make_voiced_signal(105.0, 3.0, sr, 170.0, 0.02, 0.10, 0.04);
        let (freqs, measured, target) = flat_and_muddy_spectrum(170.0, 4.0, 0.35);
        let prop = propose_dynamic_mud_band(&audio, sr, &freqs, &measured, &target, &inputs, None)
            .expect("expected dynamic mud proposal");
        assert!(prop.enabled);
        assert_eq!(prop.band_index, MUD_BAND_INDEX);
        assert!((MUD_FREQ_MIN_HZ..=MUD_FREQ_MAX_HZ).contains(&prop.frequency_hz));
        assert!((1.3..=2.0).contains(&prop.q));
        assert!((-34.0..=-14.0).contains(&prop.threshold_db));
        assert!((-3.5..=-1.5).contains(&prop.range_db));
        assert_eq!(prop.attack_ms, MUD_ATTACK_MS);
        assert_eq!(prop.release_ms, MUD_RELEASE_MS);
        let f0 = prop.estimated_f0_hz.expect("expected estimated f0");
        assert!((f0 - 105.0).abs() <= 5.0, "got f0={f0}");

        // High F0 fundamental (210 Hz) -> abstains due to F0 guard.
        let high_f0 = make_voiced_signal(210.0, 3.0, sr, 210.0, 0.02, 0.10, 0.04);
        let (freqs_h, measured_h, target_h) = flat_and_muddy_spectrum(210.0, 4.0, 0.12);
        assert!(propose_dynamic_mud_band(
            &high_f0,
            sr,
            &freqs_h,
            &measured_h,
            &target_h,
            &inputs,
            None
        )
        .is_none());

        // Low SNR -> abstains.
        let low_snr = DynamicMudInputs {
            global_snr_db: Some(7.5),
            ..inputs
        };
        assert!(
            propose_dynamic_mud_band(&audio, sr, &freqs, &measured, &target, &low_snr, None)
                .is_none()
        );
    }
}
