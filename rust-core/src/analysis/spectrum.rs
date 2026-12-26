//! Voice spectrum analysis, perceptual/octave smoothing, and octave-spaced
//! peak detection.
//!
//! Replaces the NumPy/Python math in `mic_eq.analysis.spectrum`. Exposes pure
//! Rust structs and functions so downstream Rust modules (Wave 2's
//! `voice_setup` / `optimizer`) can call them directly without PyO3, plus
//! `#[pyfunction]` bindings registered via [`register`].

use std::f64::consts::PI;

use pyo3::exceptions::{PyIndexError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyTuple};

use super::spectral_ops::{
    cached_r2c_plan, column_medians, hamming_window, interpolate_vad_probabilities,
    log_freq_quadrature_weights, np_clip_nan, np_interp, np_median, np_percentile,
    rfft_mag_sq_frames, rfftfreq, snr_reliability_weight_scalar, welch_hamming_density,
    VAD_SPEECH_EVIDENCE_THRESHOLD, VAD_STRONG_SPEECH_THRESHOLD,
};
use super::{numpy_mean, numpy_sum, pairwise_sum, pairwise_sum_sq};
use crate::catch_panic;
use crate::py_buffer;

pub const VOICE_FRAME_RMS_GATE_DB: f64 = -48.0;
pub const VOICE_FRAME_FLOOR_PERCENTILE: f64 = 20.0;
pub const VOICE_FRAME_PEAK_PERCENTILE: f64 = 95.0;
pub const VOICE_FRAME_GATE_FRACTION: f64 = 0.60;
pub const VOICE_FRAME_MIN_SPREAD_DB: f64 = 6.0;
pub const MIN_VOICED_FRAME_RATIO: f64 = 0.15;
pub const MIN_VOICED_FRAMES: usize = 3;
pub const UNCERTAINTY_BLOCK_FRAMES: usize = 3;
pub const UNCERTAINTY_SCALE_DB: f64 = 2.5;
pub const PHONETIC_COVERAGE_TARGET_BLOCKS: usize = 12;

/// Perceptual smoothing mode matching `smooth_spectrum_perceptual`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SmoothingStrength {
    Off,
    Balanced,
    Conservative,
    Broad,
}

impl SmoothingStrength {
    pub fn parse(raw: &str) -> Result<Self, String> {
        let lower = raw.to_ascii_lowercase();
        match lower.as_str() {
            "off" => Ok(Self::Off),
            "balanced" => Ok(Self::Balanced),
            "conservative" => Ok(Self::Conservative),
            "broad" => Ok(Self::Broad),
            _ => Err(format!("Unknown spectrum smoothing strength: {lower}")),
        }
    }
}

/// Fractional-octave center and band-edge frequencies (IEC 61260-1 spacing).
#[derive(Debug, Clone, PartialEq)]
pub struct OctaveBands {
    pub centers: Vec<f64>,
    pub lowers: Vec<f64>,
    pub uppers: Vec<f64>,
}

/// Output of [`measurement_reliability`].
#[derive(Debug, Clone, PartialEq)]
pub struct MeasurementReliability {
    pub repeatability: Vec<f64>,
    pub smoothed_spectra: Vec<f64>,
    pub rows: usize,
    pub cols: usize,
    pub uncertainty_db: Vec<f64>,
    pub phonetic_coverage: f64,
    pub effective_blocks: f64,
}

/// Rich spectrum analysis result used by Auto-EQ and Voice Setup.
#[derive(Debug, Clone, PartialEq)]
pub struct VoiceSpectrumResult {
    pub freqs: Vec<f64>,
    pub median_spectrum_db: Vec<f64>,
    pub window_spectra_db: Vec<f64>,
    pub window_spectra_rows: usize,
    pub window_spectra_cols: usize,
    pub voiced_window_ratio: f64,
    pub snr_db: f64,
    pub spectral_repeatability: Vec<f64>,
    pub spectral_tilt_db_per_octave: f64,
    pub residual_confidence: f64,
    pub used_single_spectrum_fallback: bool,
    pub measurement_coverage: f64,
    pub outlier_rejection_ratio: f64,
    pub vad_probability_used: bool,
    pub vad_active_window_ratio: f64,
    pub spectral_snr_db: Option<Vec<f64>>,
    pub noise_spectrum_db: Option<Vec<f64>>,
    pub noise_reference_source: String,
    pub measurement_uncertainty_db: Vec<f64>,
    pub phonetic_coverage: f64,
    pub effective_measurement_blocks: f64,
}

/// Power-of-two FFT length targeting ~85.3 ms (4096 at 48 kHz, 8192 at 96 kHz).
pub fn default_nperseg(sample_rate: f64) -> usize {
    let clamped_sr = if sample_rate > 1.0 { sample_rate } else { 1.0 };
    // Python's round() uses round-half-to-even.
    let exp = (0.0853 * clamped_sr).log2().round_ties_even() as i32;
    let size = if exp <= 0 {
        1usize
    } else {
        1usize << exp.min(62)
    };
    size.max(512)
}

/// Extract frames passing the adaptive RMS voice gate, or return `audio` unchanged.
pub fn select_voiced_samples(audio: &[f64], frame_size: usize, hop_size: usize) -> Vec<f64> {
    if audio.len() < frame_size || frame_size == 0 || hop_size == 0 {
        return audio.to_vec();
    }
    let starts: Vec<usize> = (0..=audio.len() - frame_size).step_by(hop_size).collect();
    if starts.is_empty() {
        return audio.to_vec();
    }

    let mut frame_rms = Vec::with_capacity(starts.len());
    for &start in &starts {
        let frame = &audio[start..start + frame_size];
        let power = (0.0 + pairwise_sum_sq(frame)) / frame_size as f64;
        frame_rms.push(10.0 * (power + 1e-12).log10());
    }

    let floor_db = np_percentile(&frame_rms, VOICE_FRAME_FLOOR_PERCENTILE);
    let peak_db = np_percentile(&frame_rms, VOICE_FRAME_PEAK_PERCENTILE);
    let spread_db = peak_db - floor_db;
    if spread_db < VOICE_FRAME_MIN_SPREAD_DB {
        return audio.to_vec();
    }

    let gate_db = VOICE_FRAME_RMS_GATE_DB.max(floor_db + VOICE_FRAME_GATE_FRACTION * spread_db);
    let voiced_mask: Vec<bool> = frame_rms.iter().map(|&rms| rms >= gate_db).collect();
    let voiced_count = voiced_mask.iter().filter(|&&k| k).count();
    if voiced_count < MIN_VOICED_FRAMES {
        return audio.to_vec();
    }
    if (voiced_count as f64 / starts.len() as f64) < MIN_VOICED_FRAME_RATIO {
        return audio.to_vec();
    }

    let mut sample_mask = vec![false; audio.len()];
    for (&start, &keep) in starts.iter().zip(&voiced_mask) {
        if keep {
            for slot in &mut sample_mask[start..start + frame_size] {
                *slot = true;
            }
        }
    }

    let voiced: Vec<f64> = audio
        .iter()
        .zip(&sample_mask)
        .filter_map(|(&s, &keep)| keep.then_some(s))
        .collect();
    if voiced.len() < frame_size {
        return audio.to_vec();
    }
    voiced
}

/// Compute voice spectrum with optimal Hamming windowing (Welch's method).
pub fn compute_voice_spectrum(
    audio: &[f64],
    fs: f64,
    nperseg: Option<usize>,
) -> Result<(Vec<f64>, Vec<f64>), String> {
    let nperseg = nperseg.unwrap_or_else(|| default_nperseg(fs));
    if audio.len() < nperseg {
        return Err(format!(
            "Audio too short for FFT: need {nperseg} samples, got {} ({:.2} seconds)",
            audio.len(),
            audio.len() as f64 / fs
        ));
    }
    let hop = (nperseg / 2).max(1);
    let voiced_audio = select_voiced_samples(audio, nperseg, hop);
    let audio_for_fft = if voiced_audio.len() >= nperseg {
        voiced_audio.as_slice()
    } else {
        audio
    };
    let (freqs, psd) =
        welch_hamming_density(audio_for_fft, fs, nperseg, nperseg / 2).map_err(str::to_string)?;
    let spectrum_db = psd
        .into_iter()
        .map(|p| 10.0 * (p + 1e-12).log10())
        .collect();
    Ok((freqs, spectrum_db))
}

/// Per-frame RMS in dB for a row-major `n_frames x frame_size` buffer.
pub fn frame_rms_db(frames: &[f64], n_frames: usize, frame_size: usize) -> Vec<f64> {
    let mut out = Vec::with_capacity(n_frames);
    for f in 0..n_frames {
        let row = &frames[f * frame_size..(f + 1) * frame_size];
        let power = (0.0 + pairwise_sum_sq(row)) / frame_size as f64;
        out.push(10.0 * (power + 1e-12).log10());
    }
    out
}

/// Fuse energy gate and optional Silero VAD posteriors into a voiced frame mask.
pub fn voiced_frame_mask(
    frame_rms_db: &[f64],
    vad_probabilities: Option<&[f64]>,
    frame_starts: Option<&[i64]>,
    frame_size: Option<i64>,
    sample_rate: i64,
) -> Vec<bool> {
    let floor_db = np_percentile(frame_rms_db, VOICE_FRAME_FLOOR_PERCENTILE);
    let peak_db = np_percentile(frame_rms_db, VOICE_FRAME_PEAK_PERCENTILE);
    let spread_db = peak_db - floor_db;
    let effective_spread = if spread_db > VOICE_FRAME_MIN_SPREAD_DB {
        spread_db
    } else {
        VOICE_FRAME_MIN_SPREAD_DB
    };
    let gate_db =
        VOICE_FRAME_RMS_GATE_DB.max(floor_db + VOICE_FRAME_GATE_FRACTION * effective_spread);
    let energy_mask: Vec<bool> = if spread_db < VOICE_FRAME_MIN_SPREAD_DB {
        vec![true; frame_rms_db.len()]
    } else {
        frame_rms_db.iter().map(|&rms| rms >= gate_db).collect()
    };

    let (Some(vad), Some(starts), Some(size)) = (vad_probabilities, frame_starts, frame_size)
    else {
        return energy_mask;
    };
    let Some(posterior) = interpolate_vad_probabilities(Some(vad), starts, size, sample_rate)
    else {
        return energy_mask;
    };
    if posterior.len() != frame_rms_db.len() {
        return energy_mask;
    }

    let supported_floor = VOICE_FRAME_RMS_GATE_DB.max(floor_db + 0.25 * effective_spread);
    let combined: Vec<bool> = frame_rms_db
        .iter()
        .zip(&posterior)
        .map(|(&rms, &p)| {
            (p >= VAD_SPEECH_EVIDENCE_THRESHOLD && rms >= supported_floor)
                || p >= VAD_STRONG_SPEECH_THRESHOLD
        })
        .collect();
    if combined.iter().filter(|&&b| b).count() >= MIN_VOICED_FRAMES {
        combined
    } else {
        energy_mask
    }
}

/// Aggregate window spectra after rejecting shape outliers via robust MAD.
pub fn robust_median_spectrum(
    freqs: &[f64],
    spectra_db: &[f64],
    rows: usize,
    cols: usize,
) -> (Vec<f64>, f64) {
    if rows < 3 {
        return (column_medians(spectra_db, rows, cols), 1.0);
    }

    let mut voice_indices: Vec<usize> = freqs
        .iter()
        .enumerate()
        .filter_map(|(i, &f)| (100.0..=8000.0).contains(&f).then_some(i))
        .collect();
    if voice_indices.is_empty() {
        voice_indices = (0..cols).collect();
    }
    let voice_freqs: Vec<f64> = voice_indices.iter().map(|&i| freqs[i]).collect();

    let mut levels = Vec::with_capacity(rows);
    let mut normalized = vec![0.0; rows * cols];
    let mut row_buf = Vec::with_capacity(voice_indices.len());
    for r in 0..rows {
        let src = &spectra_db[r * cols..(r + 1) * cols];
        row_buf.clear();
        for &vi in &voice_indices {
            row_buf.push(src[vi]);
        }
        let level = np_median(&row_buf);
        levels.push(level);
        let dst = &mut normalized[r * cols..(r + 1) * cols];
        for (d, &s) in dst.iter_mut().zip(src.iter()) {
            *d = s - level;
        }
    }

    let centre = column_medians(&normalized, rows, cols);
    let quad_weights = log_freq_quadrature_weights(&voice_freqs);

    let mut distances = Vec::with_capacity(rows);
    let mut term_buf = Vec::with_capacity(voice_indices.len());
    for r in 0..rows {
        let row = &normalized[r * cols..(r + 1) * cols];
        term_buf.clear();
        for (&vi, &w) in voice_indices.iter().zip(&quad_weights) {
            let diff = row[vi] - centre[vi];
            term_buf.push(w * diff * diff);
        }
        distances.push(numpy_sum(&term_buf).sqrt());
    }

    let median_distance = np_median(&distances);
    let abs_dev: Vec<f64> = distances
        .iter()
        .map(|&d| (d - median_distance).abs())
        .collect();
    let mad = np_median(&abs_dev);
    let sigma = 1.4826 * mad;
    let cutoff = median_distance + 4.0 * sigma.max(0.25);
    let mut inliers: Vec<bool> = distances.iter().map(|&d| d <= cutoff).collect();

    let minimum_inliers = 3.max((rows as f64 * 0.50).ceil() as usize);
    let inlier_count = inliers.iter().filter(|&&b| b).count();
    if inlier_count < minimum_inliers {
        let mut order: Vec<usize> = (0..rows).collect();
        order.sort_by(|&a, &b| distances[a].total_cmp(&distances[b]));
        inliers.fill(false);
        for &idx in order.iter().take(minimum_inliers.min(rows)) {
            inliers[idx] = true;
        }
    }

    let kept_indices: Vec<usize> = inliers
        .iter()
        .enumerate()
        .filter_map(|(i, &keep)| keep.then_some(i))
        .collect();
    let mut kept_norm = Vec::with_capacity(kept_indices.len() * cols);
    let mut kept_levels = Vec::with_capacity(kept_indices.len());
    for &r in &kept_indices {
        kept_norm.extend_from_slice(&normalized[r * cols..(r + 1) * cols]);
        kept_levels.push(levels[r]);
    }

    let mut robust_shape = column_medians(&kept_norm, kept_indices.len(), cols);
    let robust_level = np_median(&kept_levels);
    for v in &mut robust_shape {
        *v += robust_level;
    }
    let coverage = kept_indices.len() as f64 / rows.max(1) as f64;
    (robust_shape, coverage)
}

/// Mean-removed symmetric-Hamming dB spectrum for one frame.
pub fn window_spectrum_db(frame: &[f64], fs: f64) -> (Vec<f64>, Vec<f64>) {
    let n = frame.len();
    let mean = numpy_mean(frame);
    let centered: Vec<f64> = frame.iter().map(|&x| x - mean).collect();
    let window = hamming_window(n);
    let window_energy = (0.0 + pairwise_sum_sq(&window)).max(1e-12);
    let mag_sq = rfft_mag_sq_frames(&centered, 1, n, &window);
    let freqs = rfftfreq(n, 1.0 / fs);
    let spectrum_db = mag_sq
        .into_iter()
        .map(|m| 10.0 * (m / window_energy + 1e-12).log10())
        .collect();
    (freqs, spectrum_db)
}

/// Symmetric-Hamming dB spectra for a row-major `n_frames x frame_size` buffer.
pub fn frame_spectra_db(
    frames: &[f64],
    n_frames: usize,
    frame_size: usize,
    fs: f64,
) -> Option<(Vec<f64>, Vec<f64>)> {
    if n_frames == 0 || frame_size == 0 {
        return None;
    }
    let window = hamming_window(frame_size);
    let window_energy = (0.0 + pairwise_sum_sq(&window)).max(1e-12);
    let n_bins = frame_size / 2 + 1;
    let mut spectra_db = vec![0.0; n_frames * n_bins];
    if frame_size == 1 {
        let w = window[0];
        for f in 0..n_frames {
            let src = &frames[f..f + 1];
            let mean = numpy_mean(src);
            let x = (src[0] - mean) * w;
            spectra_db[f] = 10.0 * (x * x / window_energy + 1e-12).log10();
        }
    } else {
        let plan = cached_r2c_plan(frame_size);
        let mut input = plan.make_input_vec();
        let mut spectrum = plan.make_output_vec();
        let mut scratch = plan.make_scratch_vec();
        for f in 0..n_frames {
            let src = &frames[f * frame_size..(f + 1) * frame_size];
            let mean = numpy_mean(src);
            for ((dst, &s), &w) in input.iter_mut().zip(src.iter()).zip(window.iter()) {
                *dst = (s - mean) * w;
            }
            plan.process_with_scratch(&mut input, &mut spectrum, &mut scratch)
                .expect("realfft buffers come from plan");
            let dst = &mut spectra_db[f * n_bins..(f + 1) * n_bins];
            for (d, c) in dst.iter_mut().zip(spectrum.iter()) {
                let m = c.re * c.re + c.im * c.im;
                *d = 10.0 * (m / window_energy + 1e-12).log10();
            }
        }
    }
    let freqs = rfftfreq(frame_size, 1.0 / fs);
    Some((freqs, spectra_db))
}

/// Median symmetric-Hamming dB spectrum over `n_frames` frames.
pub fn median_frame_spectrum_db(
    frames: &[f64],
    n_frames: usize,
    frame_size: usize,
    fs: f64,
) -> Option<(Vec<f64>, Vec<f64>)> {
    let (freqs, spectra) = frame_spectra_db(frames, n_frames, frame_size, fs)?;
    let cols = freqs.len();
    Some((freqs, column_medians(&spectra, n_frames, cols)))
}

/// Median spectrum of 50%-overlapping `nperseg` frames from a 1-D audio capture.
pub fn audio_reference_spectrum_db(
    audio: &[f64],
    fs: f64,
    nperseg: usize,
) -> Option<(Vec<f64>, Vec<f64>)> {
    if nperseg == 0 || audio.len() < nperseg {
        return None;
    }
    let hop = (nperseg / 2).max(1);
    let n_frames = (audio.len() - nperseg) / hop + 1;
    let window = hamming_window(nperseg);
    let window_energy = (0.0 + pairwise_sum_sq(&window)).max(1e-12);
    let n_bins = nperseg / 2 + 1;
    let mut spectra_db = vec![0.0; n_frames * n_bins];
    if nperseg == 1 {
        let w = window[0];
        for f in 0..n_frames {
            let src = &audio[f * hop..f * hop + 1];
            let mean = numpy_mean(src);
            let x = (src[0] - mean) * w;
            spectra_db[f] = 10.0 * (x * x / window_energy + 1e-12).log10();
        }
    } else {
        let plan = cached_r2c_plan(nperseg);
        let mut input = plan.make_input_vec();
        let mut spectrum = plan.make_output_vec();
        let mut scratch = plan.make_scratch_vec();
        for f in 0..n_frames {
            let start = f * hop;
            let src = &audio[start..start + nperseg];
            let mean = numpy_mean(src);
            for ((dst, &s), &w) in input.iter_mut().zip(src.iter()).zip(window.iter()) {
                *dst = (s - mean) * w;
            }
            plan.process_with_scratch(&mut input, &mut spectrum, &mut scratch)
                .expect("realfft buffers come from plan");
            let dst = &mut spectra_db[f * n_bins..(f + 1) * n_bins];
            for (d, c) in dst.iter_mut().zip(spectrum.iter()) {
                let m = c.re * c.re + c.im * c.im;
                *d = 10.0 * (m / window_energy + 1e-12).log10();
            }
        }
    }
    let freqs = rfftfreq(nperseg, 1.0 / fs);
    Some((freqs, column_medians(&spectra_db, n_frames, n_bins)))
}

/// Per-bin SNR in dB from matched total speech and noise dB spectra.
pub fn spectral_snr_db(speech_spectrum_db: &[f64], noise_spectrum_db: &[f64]) -> Vec<f64> {
    speech_spectrum_db
        .iter()
        .zip(noise_spectrum_db.iter())
        .map(|(&speech, &noise)| {
            let total_power = 10.0_f64.powf(speech / 10.0);
            let noise_power = 10.0_f64.powf(noise / 10.0).max(1e-18);
            let signal_power = (total_power - noise_power).max(noise_power * 1e-6);
            10.0 * (signal_power / noise_power).log10()
        })
        .collect()
}

/// Integrated voice-band (80-8000 Hz) SNR when a matched noise reference exists.
pub fn estimate_snr_from_spectrum(
    freqs: &[f64],
    spectrum_db: &[f64],
    noise_spectrum_db: Option<&[f64]>,
) -> f64 {
    let Some(noise_db) = noise_spectrum_db else {
        return 0.0;
    };
    let mut indices: Vec<usize> = freqs
        .iter()
        .enumerate()
        .filter_map(|(i, &f)| (80.0..=8000.0).contains(&f).then_some(i))
        .collect();
    if indices.is_empty() {
        indices = (0..freqs.len()).collect();
    }
    if indices.is_empty() {
        return 0.0;
    }
    let mut noise_powers = Vec::with_capacity(indices.len());
    let mut diff_powers = Vec::with_capacity(indices.len());
    for &i in &indices {
        let total = 10.0_f64.powf(spectrum_db[i] / 10.0);
        let noise = 10.0_f64.powf(noise_db[i] / 10.0);
        noise_powers.push(noise);
        diff_powers.push(total - noise);
    }
    let noise_sum = numpy_sum(&noise_powers).max(1e-18);
    let signal_sum = numpy_sum(&diff_powers).max(noise_sum * 1e-6);
    10.0 * (signal_sum / noise_sum).log10()
}

/// Linear regression slope of spectrum dB against `log2(freq)` over 100-8000 Hz.
pub fn estimate_tilt_db_per_octave(freqs: &[f64], spectrum_db: &[f64]) -> f64 {
    let mut xs = Vec::new();
    let mut ys = Vec::new();
    for (&f, &y) in freqs.iter().zip(spectrum_db.iter()) {
        if (100.0..=8000.0).contains(&f) {
            xs.push(f.log2());
            ys.push(y);
        }
    }
    if xs.len() < 2 {
        return 0.0;
    }
    let x_mean = numpy_mean(&xs);
    let y_mean = numpy_mean(&ys);
    let x_center: Vec<f64> = xs.iter().map(|&x| x - x_mean).collect();
    let denom_terms: Vec<f64> = x_center.iter().map(|&xc| xc * xc).collect();
    let denom = numpy_sum(&denom_terms);
    if denom <= 0.0 {
        return 0.0;
    }
    let num: f64 = x_center
        .iter()
        .zip(ys.iter())
        .map(|(&xc, &y)| xc * (y - y_mean))
        .sum();
    num / denom
}

fn coarse_phonetic_coverage(
    freqs: &[f64],
    normalized_spectra_db: &[f64],
    rows: usize,
    cols: usize,
) -> f64 {
    const BANDS: [(f64, f64, f64); 5] = [
        (100.0, 350.0, 3.0),
        (350.0, 1000.0, 4.0),
        (1000.0, 2500.0, 5.0),
        (2500.0, 4500.0, 6.0),
        (4500.0, 8000.0, 7.0),
    ];
    let mut scores = Vec::with_capacity(BANDS.len());
    let mut row_buf = Vec::new();
    let mut band_levels = Vec::with_capacity(rows);
    for &(low_hz, high_hz, target_spread_db) in &BANDS {
        let mask_indices: Vec<usize> = freqs
            .iter()
            .enumerate()
            .filter_map(|(i, &f)| (f >= low_hz && f < high_hz).then_some(i))
            .collect();
        if mask_indices.is_empty() {
            continue;
        }
        band_levels.clear();
        for r in 0..rows {
            row_buf.clear();
            let row = &normalized_spectra_db[r * cols..(r + 1) * cols];
            for &mi in &mask_indices {
                row_buf.push(row[mi]);
            }
            band_levels.push(np_median(&row_buf));
        }
        let spread_db = np_percentile(&band_levels, 90.0) - np_percentile(&band_levels, 10.0);
        scores.push(np_clip_nan(spread_db / target_spread_db, 0.0, 1.0));
    }
    if scores.is_empty() {
        0.0
    } else {
        numpy_mean(&scores)
    }
}

fn effective_block_count(blocks: &[f64], block_count: usize, cols: usize) -> f64 {
    if block_count <= 1 {
        return block_count as f64;
    }
    let medians = column_medians(blocks, block_count, cols);
    let mut centered = vec![0.0; block_count * cols];
    for r in 0..block_count {
        let src = &blocks[r * cols..(r + 1) * cols];
        let dst = &mut centered[r * cols..(r + 1) * cols];
        for ((d, &s), &m) in dst.iter_mut().zip(src.iter()).zip(medians.iter()) {
            *d = s - m;
        }
    }
    let pair_len = (block_count - 1) * cols;
    let left = &centered[..pair_len];
    let right = &centered[cols..];
    let left_norm = left.iter().map(|&x| x * x).sum::<f64>().sqrt();
    let right_norm = right.iter().map(|&x| x * x).sum::<f64>().sqrt();
    let denominator = left_norm * right_norm;
    let lag_one = if denominator <= 1e-12 {
        0.95
    } else {
        let dot: f64 = left.iter().zip(right.iter()).map(|(&l, &r)| l * r).sum();
        np_clip_nan(dot / denominator, 0.0, 0.95)
    };
    let effective = (block_count as f64) * (1.0 - lag_one) / (1.0 + lag_one);
    np_clip_nan(effective, 1.0, block_count as f64)
}

/// Uncertainty-derived per-bin reliability without treating phonetics as noise.
pub fn measurement_reliability(
    freqs: &[f64],
    spectra_db: &[f64],
    rows: usize,
    cols: usize,
    frame_starts: &[i64],
    frame_size: usize,
) -> MeasurementReliability {
    let smoothed = smooth_perceptual_rows(freqs, spectra_db, rows, SmoothingStrength::Balanced);
    let voice_indices: Vec<usize> = freqs
        .iter()
        .enumerate()
        .filter_map(|(i, &f)| (100.0..=8000.0).contains(&f).then_some(i))
        .collect();

    let mut normalized = vec![0.0; rows * cols];
    let mut level_buf = Vec::with_capacity(cols);
    for r in 0..rows {
        let src = &smoothed[r * cols..(r + 1) * cols];
        let level = if !voice_indices.is_empty() {
            level_buf.clear();
            for &vi in &voice_indices {
                level_buf.push(src[vi]);
            }
            numpy_mean(&level_buf)
        } else {
            numpy_mean(src)
        };
        let dst = &mut normalized[r * cols..(r + 1) * cols];
        for (d, &s) in dst.iter_mut().zip(src.iter()) {
            *d = s - level;
        }
    }

    // Greedily retain non-overlapping analysis windows.
    let mut independent_indices = Vec::new();
    let mut next_start: i64 = -1;
    for (index, &start) in frame_starts.iter().enumerate() {
        if start >= next_start {
            independent_indices.push(index);
            next_start = start + frame_size as i64;
        }
    }
    let ind_count = independent_indices.len();
    let mut independent = Vec::with_capacity(ind_count * cols);
    for &idx in &independent_indices {
        independent.extend_from_slice(&normalized[idx * cols..(idx + 1) * cols]);
    }

    let mut block_rows = Vec::new();
    let mut block_count = 0usize;
    let mut start = 0usize;
    while start < ind_count {
        let end = (start + UNCERTAINTY_BLOCK_FRAMES).min(ind_count);
        if end - start == UNCERTAINTY_BLOCK_FRAMES {
            let slice = &independent[start * cols..end * cols];
            block_rows.extend_from_slice(&column_medians(slice, UNCERTAINTY_BLOCK_FRAMES, cols));
            block_count += 1;
        }
        start += UNCERTAINTY_BLOCK_FRAMES;
    }
    if block_count == 0 && ind_count > 0 {
        block_rows.extend_from_slice(&column_medians(&independent, ind_count, cols));
        block_count = 1;
    }

    let effective_blocks = effective_block_count(&block_rows, block_count, cols);
    let (uncertainty_db, reliability) = if block_count < 2 {
        (vec![f64::INFINITY; cols], vec![0.0; cols])
    } else {
        let centre = column_medians(&block_rows, block_count, cols);
        let mut abs_dev = vec![0.0; block_count * cols];
        for r in 0..block_count {
            let src = &block_rows[r * cols..(r + 1) * cols];
            let dst = &mut abs_dev[r * cols..(r + 1) * cols];
            for ((d, &s), &c) in dst.iter_mut().zip(src.iter()).zip(centre.iter()) {
                *d = (s - c).abs();
            }
        }
        let mad = column_medians(&abs_dev, block_count, cols);
        let sqrt_eff = effective_blocks.max(1.0).sqrt();
        let mut unc = Vec::with_capacity(cols);
        let mut rel = Vec::with_capacity(cols);
        for &m in &mad {
            let robust_sigma = 1.4826 * m;
            let u = (1.253 * robust_sigma + 0.35) / sqrt_eff;
            let ratio = u / UNCERTAINTY_SCALE_DB;
            let r = (-(ratio * ratio)).exp();
            unc.push(u);
            rel.push(np_clip_nan(r, 0.0, 1.0));
        }
        (unc, rel)
    };

    let phonetic_diversity = coarse_phonetic_coverage(freqs, &independent, ind_count, cols);
    let duration_coverage = np_clip_nan(
        effective_blocks / PHONETIC_COVERAGE_TARGET_BLOCKS as f64,
        0.0,
        1.0,
    );
    let phonetic_coverage = (phonetic_diversity * duration_coverage).sqrt();
    MeasurementReliability {
        repeatability: reliability,
        smoothed_spectra: smoothed,
        rows,
        cols,
        uncertainty_db,
        phonetic_coverage,
        effective_blocks,
    }
}

/// Analyze speech windows and return a robust repeatability-aware spectrum.
#[allow(clippy::too_many_arguments)]
pub fn analyze_voice_spectrum(
    audio: &[f64],
    fs: f64,
    nperseg: Option<usize>,
    vad_probabilities: Option<&[f64]>,
    noise_audio: Option<&[f64]>,
    noise_spectrum_override: Option<(&[f64], &[f64])>,
    noise_reference_source_override: Option<&str>,
) -> Result<VoiceSpectrumResult, String> {
    let nperseg = nperseg.unwrap_or_else(|| default_nperseg(fs));
    if audio.len() < nperseg {
        return Err(format!(
            "Audio too short for FFT: need {nperseg} samples, got {} ({:.2} seconds)",
            audio.len(),
            audio.len() as f64 / fs
        ));
    }

    let hop = (nperseg / 2).max(1);
    let n_frames = (audio.len() - nperseg) / hop + 1;
    let mut frame_starts = Vec::with_capacity(n_frames);
    let mut frame_rms = Vec::with_capacity(n_frames);
    for f in 0..n_frames {
        let start = f * hop;
        frame_starts.push(start as i64);
        let power = (0.0 + pairwise_sum_sq(&audio[start..start + nperseg])) / nperseg as f64;
        frame_rms.push(10.0 * (power + 1e-12).log10());
    }
    let fs_i64 = fs as i64;
    let frame_vad_probabilities =
        interpolate_vad_probabilities(vad_probabilities, &frame_starts, nperseg as i64, fs_i64);
    let voiced_mask = voiced_frame_mask(
        &frame_rms,
        vad_probabilities,
        Some(&frame_starts),
        Some(nperseg as i64),
        fs_i64,
    );
    let voiced_count = voiced_mask.iter().filter(|&&b| b).count();
    let voiced_ratio = if !voiced_mask.is_empty() {
        voiced_count as f64 / voiced_mask.len() as f64
    } else {
        0.0
    };
    let mut voiced_frames = Vec::with_capacity(voiced_count * nperseg);
    let mut voiced_starts = Vec::with_capacity(voiced_count);
    let mut voiced_rms = Vec::with_capacity(voiced_count);
    let mut unvoiced_frames = Vec::with_capacity((n_frames - voiced_count) * nperseg);
    let mut unvoiced_rms = Vec::with_capacity(n_frames - voiced_count);
    for f in 0..n_frames {
        let start = f * hop;
        let row = &audio[start..start + nperseg];
        if voiced_mask[f] {
            voiced_frames.extend_from_slice(row);
            voiced_starts.push(frame_starts[f]);
            voiced_rms.push(frame_rms[f]);
        } else {
            unvoiced_frames.extend_from_slice(row);
            unvoiced_rms.push(frame_rms[f]);
        }
    }
    let unvoiced_count = n_frames - voiced_count;

    let (vad_used, vad_active_ratio) = match &frame_vad_probabilities {
        Some(probs) => {
            let active = probs
                .iter()
                .filter(|&&p| p >= VAD_SPEECH_EVIDENCE_THRESHOLD)
                .count();
            (
                true,
                if probs.is_empty() {
                    0.0
                } else {
                    active as f64 / probs.len() as f64
                },
            )
        }
        None => (false, 0.0),
    };

    let voiced_spectra = frame_spectra_db(&voiced_frames, voiced_count, nperseg, fs);
    let speech_reference = voiced_spectra.as_ref().map(|(freqs, spec)| {
        let med = column_medians(spec, voiced_count, freqs.len());
        (freqs.clone(), med)
    });

    let mut noise_reference: Option<(Vec<f64>, Vec<f64>)> = None;
    let mut noise_reference_source = "unavailable".to_string();
    if let Some((ov_freqs, ov_spec)) = noise_spectrum_override {
        if ov_freqs.len() == ov_spec.len()
            && ov_freqs.len() >= 2
            && ov_freqs.iter().all(|v| v.is_finite())
            && ov_spec.iter().all(|v| v.is_finite())
        {
            noise_reference = Some((ov_freqs.to_vec(), ov_spec.to_vec()));
            noise_reference_source = match noise_reference_source_override {
                Some(s) if !s.is_empty() => s.to_string(),
                _ => "validated_conservative".to_string(),
            };
        }
    }
    if noise_reference.is_none() {
        if let Some(na) = noise_audio {
            if let Some(nr) = audio_reference_spectrum_db(na, fs, nperseg) {
                noise_reference = Some(nr);
                noise_reference_source = "explicit_capture".to_string();
            }
        }
    }
    if noise_reference.is_none() && unvoiced_count >= MIN_VOICED_FRAMES && voiced_count > 0 {
        let voiced_level = np_median(&voiced_rms);
        let unvoiced_level = np_median(&unvoiced_rms);
        if voiced_level - unvoiced_level >= 3.0 {
            if let Some(nr) =
                median_frame_spectrum_db(&unvoiced_frames, unvoiced_count, nperseg, fs)
            {
                noise_reference = Some(nr);
                noise_reference_source = "in_capture_non_speech".to_string();
            }
        }
    }

    let mut noise_spectrum_db: Option<Vec<f64>> = None;
    let mut spectral_snr_out: Option<Vec<f64>> = None;
    let reference_freqs = speech_reference.as_ref().map(|(f, _)| f.as_slice());
    let reference_speech_db = speech_reference.as_ref().map(|(_, s)| s.as_slice());
    if let (Some((nf, raw_ns)), Some(rf), Some(rs)) =
        (&noise_reference, reference_freqs, reference_speech_db)
    {
        let aligned_ns = np_interp(rf, nf, raw_ns, raw_ns[0], raw_ns[raw_ns.len() - 1]);
        spectral_snr_out = Some(spectral_snr_db(rs, &aligned_ns));
        noise_spectrum_db = Some(aligned_ns);
    }

    if voiced_count < MIN_VOICED_FRAMES || voiced_ratio < MIN_VOICED_FRAME_RATIO {
        let (freqs, spectrum_db) = compute_voice_spectrum(audio, fs, Some(nperseg))?;
        let mut aligned_noise: Option<Vec<f64>> = None;
        let mut aligned_speech: Option<Vec<f64>> = None;
        let mut aligned_snr: Option<Vec<f64>> = None;
        if let (Some(rf), Some(rs), Some(ref ns)) =
            (reference_freqs, reference_speech_db, &noise_spectrum_db)
        {
            let an = np_interp(&freqs, rf, ns, ns[0], ns[ns.len() - 1]);
            let asp = np_interp(&freqs, rf, rs, rs[0], rs[rs.len() - 1]);
            aligned_snr = Some(spectral_snr_db(&asp, &an));
            aligned_noise = Some(an);
            aligned_speech = Some(asp);
        }
        let n_bins = freqs.len();
        let snr_db = estimate_snr_from_spectrum(
            &freqs,
            aligned_speech.as_deref().unwrap_or(&spectrum_db),
            aligned_noise.as_deref(),
        );
        let tilt = estimate_tilt_db_per_octave(&freqs, &spectrum_db);
        return Ok(VoiceSpectrumResult {
            freqs,
            median_spectrum_db: spectrum_db.clone(),
            window_spectra_db: spectrum_db,
            window_spectra_rows: 1,
            window_spectra_cols: n_bins,
            voiced_window_ratio: voiced_ratio.max(1.0 / n_frames.max(1) as f64),
            snr_db,
            spectral_repeatability: vec![0.0; n_bins],
            spectral_tilt_db_per_octave: tilt,
            residual_confidence: 0.0,
            used_single_spectrum_fallback: true,
            measurement_coverage: 0.45,
            outlier_rejection_ratio: 0.0,
            vad_probability_used: vad_used,
            vad_active_window_ratio: vad_active_ratio,
            spectral_snr_db: aligned_snr,
            noise_spectrum_db: aligned_noise,
            noise_reference_source,
            measurement_uncertainty_db: vec![f64::INFINITY; n_bins],
            phonetic_coverage: 0.0,
            effective_measurement_blocks: 0.0,
        });
    }

    let (freqs, spectra_arr) = voiced_spectra.expect("voiced_count >= MIN_VOICED_FRAMES");
    let cols = freqs.len();
    let rel = measurement_reliability(
        &freqs,
        &spectra_arr,
        voiced_count,
        cols,
        &voiced_starts,
        nperseg,
    );
    let (median_spectrum, inlier_ratio) =
        robust_median_spectrum(&freqs, &rel.smoothed_spectra, voiced_count, cols);
    let mut snr_speech_spectrum = median_spectrum.as_slice();
    let aligned_speech_storage: Vec<f64>;
    if let (Some(ref ns), Some(rf), Some(rs)) =
        (&noise_spectrum_db, reference_freqs, reference_speech_db)
    {
        let interp_ns = np_interp(&freqs, rf, ns, ns[0], ns[ns.len() - 1]);
        aligned_speech_storage = np_interp(&freqs, rf, rs, rs[0], rs[rs.len() - 1]);
        snr_speech_spectrum = &aligned_speech_storage;
        spectral_snr_out = Some(spectral_snr_db(&aligned_speech_storage, &interp_ns));
        noise_spectrum_db = Some(interp_ns);
    }

    let snr_db =
        estimate_snr_from_spectrum(&freqs, snr_speech_spectrum, noise_spectrum_db.as_deref());
    let snr_confidence = noise_spectrum_db
        .as_ref()
        .map(|_| snr_reliability_weight_scalar(snr_db));

    let voice_rep: Vec<f64> = freqs
        .iter()
        .zip(&rel.repeatability)
        .filter_map(|(&f, &r)| (100.0..=8000.0).contains(&f).then_some(r))
        .collect();
    let repeatability_score = if !voice_rep.is_empty() {
        np_median(&voice_rep)
    } else {
        np_median(&rel.repeatability)
    };
    let duration_coverage = np_clip_nan(
        rel.effective_blocks / PHONETIC_COVERAGE_TARGET_BLOCKS as f64,
        0.0,
        1.0,
    );
    let measurement_coverage = np_clip_nan(
        0.45 * inlier_ratio + 0.35 * rel.phonetic_coverage + 0.20 * duration_coverage,
        0.0,
        1.0,
    );
    let mut residual_confidence = match snr_confidence {
        None => np_clip_nan(
            0.5625 * repeatability_score + 0.4375 * rel.phonetic_coverage,
            0.0,
            0.70,
        ),
        Some(sc) => np_clip_nan(
            0.45 * repeatability_score + 0.35 * rel.phonetic_coverage + 0.20 * sc,
            0.0,
            1.0,
        ),
    };
    residual_confidence = np_clip_nan(
        residual_confidence * (0.75 + 0.25 * measurement_coverage),
        0.0,
        1.0,
    );
    let tilt = estimate_tilt_db_per_octave(&freqs, &median_spectrum);

    Ok(VoiceSpectrumResult {
        freqs,
        median_spectrum_db: median_spectrum,
        window_spectra_db: spectra_arr,
        window_spectra_rows: voiced_count,
        window_spectra_cols: cols,
        voiced_window_ratio: voiced_ratio,
        snr_db,
        spectral_repeatability: rel.repeatability,
        spectral_tilt_db_per_octave: tilt,
        residual_confidence,
        used_single_spectrum_fallback: false,
        measurement_coverage,
        outlier_rejection_ratio: 1.0 - inlier_ratio,
        vad_probability_used: vad_used,
        vad_active_window_ratio: vad_active_ratio,
        spectral_snr_db: spectral_snr_out,
        noise_spectrum_db,
        noise_reference_source,
        measurement_uncertainty_db: rel.uncertainty_db,
        phonetic_coverage: rel.phonetic_coverage,
        effective_measurement_blocks: rel.effective_blocks,
    })
}

/// Calculate fractional-octave centers and band edges (IEC 61260-1 equations).
pub fn get_octave_frequencies(fraction: i64, limits: (f64, f64), ref_freq: f64) -> OctaveBands {
    let g: f64 = 10.0_f64.powf(0.3);
    let b = fraction as f64;
    let log_g = g.log10();
    let x_min = (b * (limits.0 / ref_freq).log10() / log_g).floor() as i64;
    let x_max = (b * (limits.1 / ref_freq).log10() / log_g).ceil() as i64;
    let edge_ratio = g.powf(1.0 / (2.0 * b));

    let mut centers = Vec::new();
    let mut lowers = Vec::new();
    let mut uppers = Vec::new();
    for x in x_min..=x_max {
        let fm = if fraction.rem_euclid(2) == 1 {
            ref_freq * g.powf(x as f64 / b)
        } else {
            ref_freq * g.powf((2 * x + 1) as f64 / (2.0 * b))
        };
        if fm >= limits.0 && fm <= limits.1 {
            centers.push(fm);
            lowers.push(fm / edge_ratio);
            uppers.push(fm * edge_ratio);
        }
    }
    OctaveBands {
        centers,
        lowers,
        uppers,
    }
}

enum BandSelector {
    Contiguous(usize, usize),
    Indices(Vec<usize>),
}

struct OctavePlan {
    log_centers: Vec<f64>,
    selectors: Vec<BandSelector>,
    counts: Vec<usize>,
    positive_indices: Vec<usize>,
    log_positive_freqs: Vec<f64>,
}

impl OctavePlan {
    fn build(freqs: &[f64], bands: &OctaveBands) -> Self {
        let mut log_centers = Vec::new();
        let mut selectors = Vec::new();
        let mut counts = Vec::new();
        for ((&center, &lower), &upper) in
            bands.centers.iter().zip(&bands.lowers).zip(&bands.uppers)
        {
            let members: Vec<usize> = freqs
                .iter()
                .enumerate()
                .filter_map(|(i, &f)| (f >= lower && f <= upper).then_some(i))
                .collect();
            if !members.is_empty() {
                log_centers.push(center.ln());
                counts.push(members.len());
                let contiguous = members[members.len() - 1] - members[0] + 1 == members.len();
                if contiguous {
                    selectors.push(BandSelector::Contiguous(
                        members[0],
                        members[members.len() - 1] + 1,
                    ));
                } else {
                    selectors.push(BandSelector::Indices(members));
                }
            }
        }
        let mut positive_indices = Vec::new();
        let mut log_positive_freqs = Vec::new();
        for (i, &f) in freqs.iter().enumerate() {
            if f > 0.0 {
                positive_indices.push(i);
                log_positive_freqs.push(f.ln());
            }
        }
        Self {
            log_centers,
            selectors,
            counts,
            positive_indices,
            log_positive_freqs,
        }
    }

    fn apply_rows(&self, spectra_db: &[f64], power: &[f64], rows: usize, cols: usize) -> Vec<f64> {
        let n_bands = self.selectors.len();
        let mut out = vec![0.0; rows * cols];
        let mut gather_buf = Vec::new();
        let mut valid_log_c = Vec::with_capacity(n_bands);
        let mut valid_vals = Vec::with_capacity(n_bands);

        for r in 0..rows {
            let power_row = &power[r * cols..(r + 1) * cols];
            valid_log_c.clear();
            valid_vals.clear();
            for ((selector, &count), &log_c) in self
                .selectors
                .iter()
                .zip(&self.counts)
                .zip(&self.log_centers)
            {
                let sum = match selector {
                    BandSelector::Contiguous(start, end) => pairwise_sum(&power_row[*start..*end]),
                    BandSelector::Indices(indices) => {
                        gather_buf.clear();
                        for &idx in indices {
                            gather_buf.push(power_row[idx]);
                        }
                        pairwise_sum(&gather_buf)
                    }
                };
                let band_db = 10.0 * (sum / count as f64).log10();
                if !band_db.is_nan() {
                    valid_log_c.push(log_c);
                    valid_vals.push(band_db);
                }
            }

            let dst = &mut out[r * cols..(r + 1) * cols];
            if valid_vals.len() > 1 {
                dst.fill(valid_vals[0]);
                let left = valid_vals[0];
                let right = valid_vals[valid_vals.len() - 1];
                let interp = np_interp(
                    &self.log_positive_freqs,
                    &valid_log_c,
                    &valid_vals,
                    left,
                    right,
                );
                for (&pos, &val) in self.positive_indices.iter().zip(&interp) {
                    dst[pos] = val;
                }
            } else {
                dst.copy_from_slice(&spectra_db[r * cols..(r + 1) * cols]);
            }
        }
        out
    }
}

/// Apply fractional-octave energy smoothing using default IEC 61260-1 bands.
pub fn smooth_spectrum_octave(freqs: &[f64], spectrum_db: &[f64], fraction: i64) -> Vec<f64> {
    let bands = get_octave_frequencies(fraction, (20.0, 20_000.0), 1000.0);
    smooth_spectrum_octave_with_bands(freqs, spectrum_db, &bands)
}

/// Apply fractional-octave energy smoothing with caller-supplied bands.
pub fn smooth_spectrum_octave_with_bands(
    freqs: &[f64],
    spectrum_db: &[f64],
    bands: &OctaveBands,
) -> Vec<f64> {
    let cols = freqs.len();
    let power: Vec<f64> = spectrum_db
        .iter()
        .map(|&v| 10.0_f64.powf(v / 10.0))
        .collect();
    let plan = OctavePlan::build(freqs, bands);
    plan.apply_rows(spectrum_db, &power, 1, cols)
}

/// Smooth 0 -> 1 raised-cosine crossfade spanning `center_hz * 2^(±half_width_oct)`.
pub fn raised_cosine_blend(freqs: &[f64], center_hz: f64, half_width_oct: f64) -> Vec<f64> {
    freqs
        .iter()
        .map(|&f| {
            let safe_f = if f.is_nan() {
                f64::NAN
            } else if f > 1e-6 {
                f
            } else {
                1e-6
            };
            let t = np_clip_nan(
                ((safe_f / center_hz).log2() + half_width_oct) / (2.0 * half_width_oct),
                0.0,
                1.0,
            );
            0.5 * (1.0 - (PI * t).cos())
        })
        .collect()
}

/// Apply perceptual multi-resolution smoothing to each row of a `rows x cols` slice.
///
/// `strength` must not be `SmoothingStrength::Off` (callers handle `"off"` by copying).
pub fn smooth_perceptual_rows(
    freqs: &[f64],
    spectra_db: &[f64],
    rows: usize,
    strength: SmoothingStrength,
) -> Vec<f64> {
    let bands_3 = get_octave_frequencies(3, (20.0, 20_000.0), 1000.0);
    let bands_6 = get_octave_frequencies(6, (20.0, 20_000.0), 1000.0);
    let bands_12 = get_octave_frequencies(12, (20.0, 20_000.0), 1000.0);
    let bands_2 = get_octave_frequencies(2, (20.0, 20_000.0), 1000.0);
    smooth_perceptual_rows_with_bands(
        freqs, spectra_db, rows, strength, &bands_3, &bands_6, &bands_12, &bands_2,
    )
}

/// Same as [`smooth_perceptual_rows`] with caller-supplied octave bands.
#[allow(clippy::too_many_arguments)]
pub fn smooth_perceptual_rows_with_bands(
    freqs: &[f64],
    spectra_db: &[f64],
    rows: usize,
    strength: SmoothingStrength,
    bands_3: &OctaveBands,
    bands_6: &OctaveBands,
    bands_12: &OctaveBands,
    bands_2: &OctaveBands,
) -> Vec<f64> {
    if strength == SmoothingStrength::Off {
        return spectra_db.to_vec();
    }
    let cols = freqs.len();
    let power: Vec<f64> = spectra_db
        .iter()
        .map(|&v| 10.0_f64.powf(v / 10.0))
        .collect();
    let wide = OctavePlan::build(freqs, bands_3).apply_rows(spectra_db, &power, rows, cols);
    let medium = OctavePlan::build(freqs, bands_6).apply_rows(spectra_db, &power, rows, cols);
    let fine = OctavePlan::build(freqs, bands_12).apply_rows(spectra_db, &power, rows, cols);
    let very_wide = OctavePlan::build(freqs, bands_2).apply_rows(spectra_db, &power, rows, cols);

    let b_low_mid = raised_cosine_blend(freqs, 180.0, 0.25);
    let b_mid_sib = raised_cosine_blend(freqs, 3500.0, 0.25);
    let b_sib_high = raised_cosine_blend(freqs, 9000.0, 0.25);
    let mut w_mid = Vec::with_capacity(cols);
    let mut w_sib = Vec::with_capacity(cols);
    let mut w_wide = Vec::with_capacity(cols);
    for c in 0..cols {
        let wm = b_low_mid[c] * (1.0 - b_mid_sib[c]);
        let ws = b_mid_sib[c] * (1.0 - b_sib_high[c]);
        let raw_ww = 1.0 - wm - ws;
        let ww = if raw_ww.is_nan() {
            f64::NAN
        } else if raw_ww > 0.0 {
            raw_ww
        } else {
            0.0
        };
        w_mid.push(wm);
        w_sib.push(ws);
        w_wide.push(ww);
    }

    let mut out = vec![0.0; rows * cols];
    for r in 0..rows {
        let off = r * cols;
        for c in 0..cols {
            let idx = off + c;
            let w = wide[idx];
            let m = medium[idx];
            let f = fine[idx];
            let vw = very_wide[idx];
            let ww = w_wide[c];
            let wm = w_mid[c];
            let ws = w_sib[c];
            out[idx] = match strength {
                SmoothingStrength::Conservative => {
                    let mid_layer = 0.65 * m + 0.35 * w;
                    let sib_layer = 0.60 * f + 0.40 * m;
                    let s = ww * w + wm * mid_layer + ws * sib_layer;
                    0.85 * s + 0.15 * vw
                }
                SmoothingStrength::Broad => {
                    let s = ww * w + wm * m + ws * f;
                    0.50 * s + 0.50 * vw
                }
                SmoothingStrength::Balanced => ww * w + wm * m + ws * f,
                SmoothingStrength::Off => spectra_db[idx],
            };
        }
    }
    out
}

/// Apply voice-aware smoothing to a 1-D spectrum.
pub fn smooth_spectrum_perceptual(
    freqs: &[f64],
    spectrum_db: &[f64],
    strength: SmoothingStrength,
) -> Result<Vec<f64>, String> {
    if strength == SmoothingStrength::Off {
        return Ok(spectrum_db.to_vec());
    }
    if freqs.len() != spectrum_db.len() {
        return Err(
            "freqs and spectrum_db must be one-dimensional and the same length".to_string(),
        );
    }
    Ok(smooth_perceptual_rows(freqs, spectrum_db, 1, strength))
}

/// Compute resampled log-frequency spectrum for octave-spaced peak detection.
///
/// Returns `None` if fewer than 2 positive bins or degenerate span.
fn prepare_log_freq_grid(
    spectrum_db: &[f64],
    freqs: &[f64],
    octave_fraction: f64,
) -> Option<(Vec<f64>, Vec<f64>, f64)> {
    let mut log_freqs = Vec::new();
    let mut spec_valid = Vec::new();
    for (&f, &s) in freqs.iter().zip(spectrum_db.iter()) {
        if f > 0.0 {
            log_freqs.push(f.log2());
            spec_valid.push(s);
        }
    }
    if log_freqs.len() < 2 {
        return None;
    }
    let min_lf = log_freqs.iter().copied().fold(f64::INFINITY, f64::min);
    let max_lf = log_freqs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let total_octaves = max_lf - min_lf;
    if !total_octaves.is_finite() || total_octaves <= 0.0 {
        return None;
    }
    let n = log_freqs.len();
    let step = (max_lf - min_lf) / (n - 1) as f64;
    let uniform: Vec<f64> = (0..n)
        .map(|i| {
            if i + 1 == n {
                max_lf
            } else {
                min_lf + i as f64 * step
            }
        })
        .collect();
    let resampled = np_interp(
        &uniform,
        &log_freqs,
        &spec_valid,
        spec_valid[0],
        spec_valid[spec_valid.len() - 1],
    );
    let bins_per_octave = n as f64 / total_octaves;
    let min_distance = (bins_per_octave / octave_fraction).max(1.0).floor() as usize;
    let min_distance = min_distance.max(1) as f64;
    Some((uniform, resampled, min_distance))
}

/// Pure-Rust octave-spaced peak detection (80 Hz - 16 kHz, 3 dB prominence).
pub fn find_octave_spaced_peaks(
    spectrum_db: &[f64],
    freqs: &[f64],
    octave_fraction: f64,
) -> Result<(Vec<f64>, Vec<f64>), &'static str> {
    if spectrum_db.len() != freqs.len() {
        return Err("spectrum_db and freqs must have the same length");
    }
    let Some((uniform, resampled, min_distance)) =
        prepare_log_freq_grid(spectrum_db, freqs, octave_fraction)
    else {
        return Ok((Vec::new(), Vec::new()));
    };
    let candidates = super::peak_candidates(&resampled);
    let mut order: Vec<usize> = (0..candidates.len()).collect();
    order.sort_by(|&a, &b| resampled[candidates[a]].total_cmp(&resampled[candidates[b]]));
    let peaks = super::select_peaks(&resampled, &candidates, &order, min_distance, 3.0)?;
    let mut peak_freqs = Vec::new();
    let mut peak_values = Vec::new();
    for p in peaks {
        let freq = uniform[p].exp2();
        if (80.0..=16_000.0).contains(&freq) {
            peak_freqs.push(freq);
            peak_values.push(resampled[p]);
        }
    }
    Ok((peak_freqs, peak_values))
}

// ---------------------------------------------------------------------------
// PyO3 bindings
// ---------------------------------------------------------------------------

fn to_nested_f64_py<'py>(
    py: Python<'py>,
    shape: &[usize],
    values: &[f64],
) -> PyResult<Bound<'py, PyAny>> {
    match shape {
        [] => Ok(values
            .first()
            .copied()
            .unwrap_or(0.0)
            .into_pyobject(py)?
            .into_any()),
        [_] => py_buffer::to_py_f64_array(py, values),
        [rows, cols] => py_buffer::to_py_f64_matrix(py, *rows, *cols, values),
        [head, tail @ ..] => {
            let chunk = tail.iter().product::<usize>();
            let list = PyList::empty(py);
            for i in 0..*head {
                let start = i * chunk;
                list.append(to_nested_f64_py(py, tail, &values[start..start + chunk])?)?;
            }
            Ok(list.into_any())
        }
    }
}

fn parse_octave_bands_tuple(obj: &Bound<'_, PyAny>) -> PyResult<OctaveBands> {
    let tup = obj.cast::<PyTuple>()?;
    if tup.len() != 3 {
        return Err(PyValueError::new_err(
            "octave bands tuple must be (centers, lowers, uppers)",
        ));
    }
    let centers = py_buffer::vec_f64_1d(&tup.get_item(0)?, "octave centers")?;
    let lowers = py_buffer::vec_f64_1d(&tup.get_item(1)?, "octave lowers")?;
    let uppers = py_buffer::vec_f64_1d(&tup.get_item(2)?, "octave uppers")?;
    if centers.len() != lowers.len() || centers.len() != uppers.len() {
        return Err(PyValueError::new_err(
            "octave centers, lowers, and uppers must have the same length",
        ));
    }
    Ok(OctaveBands {
        centers,
        lowers,
        uppers,
    })
}

#[pyfunction]
#[pyo3(name = "default_nperseg")]
pub(crate) fn py_default_nperseg(sample_rate: f64) -> PyResult<usize> {
    catch_panic(|| Ok(default_nperseg(sample_rate)))
}

#[pyfunction]
#[pyo3(name = "select_voiced_samples")]
pub(crate) fn py_select_voiced_samples<'py>(
    py: Python<'py>,
    audio: &Bound<'py, PyAny>,
    frame_size: usize,
    hop_size: usize,
) -> PyResult<Bound<'py, PyAny>> {
    catch_panic(|| {
        let samples = py_buffer::vec_f64_1d(audio, "audio")?;
        let voiced = py.detach(|| select_voiced_samples(&samples, frame_size, hop_size));
        py_buffer::to_py_f64_array(py, &voiced)
    })
}

type PyF64Pair<'py> = (Bound<'py, PyAny>, Bound<'py, PyAny>);
type PyF64Triple<'py> = (Bound<'py, PyAny>, Bound<'py, PyAny>, Bound<'py, PyAny>);
type PyReliabilityTuple<'py> = (
    Bound<'py, PyAny>,
    Bound<'py, PyAny>,
    Bound<'py, PyAny>,
    f64,
    f64,
);

#[pyfunction]
#[pyo3(name = "compute_voice_spectrum", signature = (audio, fs=48000.0, nperseg=None))]
pub(crate) fn py_compute_voice_spectrum<'py>(
    py: Python<'py>,
    audio: &Bound<'py, PyAny>,
    fs: f64,
    nperseg: Option<usize>,
) -> PyResult<PyF64Pair<'py>> {
    catch_panic(|| {
        let samples = py_buffer::vec_f64_1d(audio, "audio")?;
        let (freqs, spec) = py
            .detach(|| compute_voice_spectrum(&samples, fs, nperseg))
            .map_err(PyValueError::new_err)?;
        Ok((
            py_buffer::to_py_f64_array(py, &freqs)?,
            py_buffer::to_py_f64_array(py, &spec)?,
        ))
    })
}

#[pyfunction]
#[pyo3(name = "frame_rms_db")]
pub(crate) fn py_frame_rms_db<'py>(
    py: Python<'py>,
    frames: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    catch_panic(|| {
        let (rows, cols, values) = py_buffer::extract_f64_2d(frames, "frames")?;
        let out = py.detach(|| frame_rms_db(&values, rows, cols));
        py_buffer::to_py_f64_array(py, &out)
    })
}

#[pyfunction]
#[pyo3(name = "interpolate_vad_probabilities")]
pub(crate) fn py_interpolate_vad_probabilities<'py>(
    py: Python<'py>,
    vad_probabilities: Option<&Bound<'py, PyAny>>,
    frame_starts: &Bound<'py, PyAny>,
    frame_size: i64,
    sample_rate: i64,
) -> PyResult<Option<Bound<'py, PyAny>>> {
    catch_panic(|| {
        let Some(probs_obj) = vad_probabilities else {
            return Ok(None);
        };
        let (_ps, probs) = py_buffer::flattened_f64(probs_obj)?;
        let (_fs, starts) = py_buffer::flattened_i64(frame_starts)?;
        let mapped = py.detach(|| {
            interpolate_vad_probabilities(Some(&probs), &starts, frame_size, sample_rate)
        });
        mapped
            .map(|v| py_buffer::to_py_f64_array(py, &v))
            .transpose()
    })
}

#[pyfunction]
#[pyo3(
    name = "voiced_frame_mask",
    signature = (frame_rms_db, *, vad_probabilities=None, frame_starts=None, frame_size=None, sample_rate=48000)
)]
pub(crate) fn py_voiced_frame_mask<'py>(
    py: Python<'py>,
    frame_rms_db: &Bound<'py, PyAny>,
    vad_probabilities: Option<&Bound<'py, PyAny>>,
    frame_starts: Option<&Bound<'py, PyAny>>,
    frame_size: Option<i64>,
    sample_rate: i64,
) -> PyResult<Bound<'py, PyAny>> {
    catch_panic(|| {
        let rms = py_buffer::vec_f64_1d(frame_rms_db, "frame_rms_db")?;
        let vad = match vad_probabilities {
            Some(obj) => Some(py_buffer::flattened_f64(obj)?.1),
            None => None,
        };
        let starts = match frame_starts {
            Some(obj) => Some(py_buffer::flattened_i64(obj)?.1),
            None => None,
        };
        let mask = py.detach(|| {
            voiced_frame_mask(
                &rms,
                vad.as_deref(),
                starts.as_deref(),
                frame_size,
                sample_rate,
            )
        });
        py_buffer::to_py_bool_list(py, &mask)
    })
}

#[pyfunction]
#[pyo3(name = "robust_median_spectrum")]
pub(crate) fn py_robust_median_spectrum<'py>(
    py: Python<'py>,
    freqs: &Bound<'py, PyAny>,
    spectra_db: &Bound<'py, PyAny>,
) -> PyResult<(Bound<'py, PyAny>, f64)> {
    catch_panic(|| {
        let f = py_buffer::vec_f64_1d(freqs, "freqs")?;
        let (rows, cols, values) = py_buffer::extract_f64_2d(spectra_db, "spectra_db")?;
        let cols = if rows == 0 && cols == 0 {
            f.len()
        } else {
            cols
        };
        if cols != f.len() {
            return Err(PyValueError::new_err(
                "spectra_db must be 2-D matching freqs length",
            ));
        }
        let (med, coverage) = py.detach(|| robust_median_spectrum(&f, &values, rows, cols));
        Ok((py_buffer::to_py_f64_array(py, &med)?, coverage))
    })
}

#[pyfunction]
#[pyo3(name = "window_spectrum_db")]
pub(crate) fn py_window_spectrum_db<'py>(
    py: Python<'py>,
    frame: &Bound<'py, PyAny>,
    fs: f64,
) -> PyResult<PyF64Pair<'py>> {
    catch_panic(|| {
        let samples = py_buffer::vec_f64_1d(frame, "frame")?;
        let (freqs, spec) = py.detach(|| window_spectrum_db(&samples, fs));
        Ok((
            py_buffer::to_py_f64_array(py, &freqs)?,
            py_buffer::to_py_f64_array(py, &spec)?,
        ))
    })
}

type PyFrameSpectraPair<'py> = (Bound<'py, PyAny>, Bound<'py, PyAny>);

#[pyfunction]
#[pyo3(name = "frame_spectra_db")]
pub(crate) fn py_frame_spectra_db<'py>(
    py: Python<'py>,
    frames: &Bound<'py, PyAny>,
    fs: f64,
) -> PyResult<Option<PyFrameSpectraPair<'py>>> {
    catch_panic(|| {
        let (n_frames, frame_size, values) = py_buffer::extract_f64_2d(frames, "frames")?;
        if n_frames == 0 {
            return Ok(None);
        }
        let Some((freqs, spectra)) =
            py.detach(|| frame_spectra_db(&values, n_frames, frame_size, fs))
        else {
            return Ok(None);
        };
        let n_bins = freqs.len();
        let spectra_2d = py_buffer::to_py_f64_matrix(py, n_frames, n_bins, &spectra)?;
        Ok(Some((py_buffer::to_py_f64_array(py, &freqs)?, spectra_2d)))
    })
}

#[pyfunction]
#[pyo3(name = "measurement_reliability")]
pub(crate) fn py_measurement_reliability<'py>(
    py: Python<'py>,
    freqs: &Bound<'py, PyAny>,
    spectra_db: &Bound<'py, PyAny>,
    frame_starts: &Bound<'py, PyAny>,
    frame_size: usize,
) -> PyResult<PyReliabilityTuple<'py>> {
    catch_panic(|| {
        let f = py_buffer::vec_f64_1d(freqs, "freqs")?;
        let (rows, cols, values) = py_buffer::extract_f64_2d(spectra_db, "spectra_db")?;
        let cols = if rows == 0 && cols == 0 {
            f.len()
        } else {
            cols
        };
        if cols != f.len() {
            return Err(PyValueError::new_err(
                "spectra_db must be 2-D matching freqs length",
            ));
        }
        let starts = py_buffer::vec_i64_1d(frame_starts, "frame_starts")?;
        let rel =
            py.detach(|| measurement_reliability(&f, &values, rows, cols, &starts, frame_size));
        let smoothed_2d =
            py_buffer::to_py_f64_matrix(py, rel.rows, rel.cols, &rel.smoothed_spectra)?;
        Ok((
            py_buffer::to_py_f64_array(py, &rel.repeatability)?,
            smoothed_2d,
            py_buffer::to_py_f64_array(py, &rel.uncertainty_db)?,
            rel.phonetic_coverage,
            rel.effective_blocks,
        ))
    })
}

#[pyfunction]
#[pyo3(
    name = "analyze_voice_spectrum",
    signature = (
        audio,
        fs=48000.0,
        nperseg=None,
        *,
        vad_probabilities=None,
        noise_audio=None,
        noise_spectrum_override=None,
        noise_reference_source_override=None,
    )
)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn py_analyze_voice_spectrum<'py>(
    py: Python<'py>,
    audio: &Bound<'py, PyAny>,
    fs: f64,
    nperseg: Option<usize>,
    vad_probabilities: Option<&Bound<'py, PyAny>>,
    noise_audio: Option<&Bound<'py, PyAny>>,
    noise_spectrum_override: Option<&Bound<'py, PyTuple>>,
    noise_reference_source_override: Option<&str>,
) -> PyResult<Bound<'py, PyDict>> {
    catch_panic(|| {
        let audio_vec = py_buffer::vec_f64_1d(audio, "audio")?;
        let vad_vec = match vad_probabilities {
            Some(obj) => Some(py_buffer::flattened_f64(obj)?.1),
            None => None,
        };
        let noise_vec = match noise_audio {
            Some(obj) => Some(py_buffer::flattened_f64(obj)?.1),
            None => None,
        };
        let override_vecs = match noise_spectrum_override {
            Some(tup) if tup.len() == 2 => {
                let fo = tup.get_item(0)?;
                let so = tup.get_item(1)?;
                let (fs_shape, fv) = py_buffer::flattened_f64(&fo)?;
                let (ss_shape, sv) = py_buffer::flattened_f64(&so)?;
                if fs_shape.len() == 1 && ss_shape == fs_shape {
                    Some((fv, sv))
                } else {
                    None
                }
            }
            _ => None,
        };
        let res = py
            .detach(|| {
                analyze_voice_spectrum(
                    &audio_vec,
                    fs,
                    nperseg,
                    vad_vec.as_deref(),
                    noise_vec.as_deref(),
                    override_vecs
                        .as_ref()
                        .map(|(f, s)| (f.as_slice(), s.as_slice())),
                    noise_reference_source_override,
                )
            })
            .map_err(PyValueError::new_err)?;

        let out = PyDict::new(py);
        out.set_item("freqs", py_buffer::to_py_f64_array(py, &res.freqs)?)?;
        out.set_item(
            "median_spectrum_db",
            py_buffer::to_py_f64_array(py, &res.median_spectrum_db)?,
        )?;
        let win_2d = py_buffer::to_py_f64_matrix(
            py,
            res.window_spectra_rows,
            res.window_spectra_cols,
            &res.window_spectra_db,
        )?;
        out.set_item("window_spectra_db", win_2d)?;
        out.set_item("voiced_window_ratio", res.voiced_window_ratio)?;
        out.set_item("snr_db", res.snr_db)?;
        out.set_item(
            "spectral_repeatability",
            py_buffer::to_py_f64_array(py, &res.spectral_repeatability)?,
        )?;
        out.set_item(
            "spectral_tilt_db_per_octave",
            res.spectral_tilt_db_per_octave,
        )?;
        out.set_item("residual_confidence", res.residual_confidence)?;
        out.set_item(
            "used_single_spectrum_fallback",
            res.used_single_spectrum_fallback,
        )?;
        out.set_item("measurement_coverage", res.measurement_coverage)?;
        out.set_item("outlier_rejection_ratio", res.outlier_rejection_ratio)?;
        out.set_item("vad_probability_used", res.vad_probability_used)?;
        out.set_item("vad_active_window_ratio", res.vad_active_window_ratio)?;
        out.set_item(
            "spectral_snr_db",
            res.spectral_snr_db
                .map(|v| py_buffer::to_py_f64_array(py, &v))
                .transpose()?,
        )?;
        out.set_item(
            "noise_spectrum_db",
            res.noise_spectrum_db
                .map(|v| py_buffer::to_py_f64_array(py, &v))
                .transpose()?,
        )?;
        out.set_item("noise_reference_source", res.noise_reference_source)?;
        out.set_item(
            "measurement_uncertainty_db",
            py_buffer::to_py_f64_array(py, &res.measurement_uncertainty_db)?,
        )?;
        out.set_item("phonetic_coverage", res.phonetic_coverage)?;
        out.set_item(
            "effective_measurement_blocks",
            res.effective_measurement_blocks,
        )?;
        Ok(out)
    })
}

#[pyfunction]
#[pyo3(
    name = "get_octave_frequencies",
    signature = (fraction=6, limits=(20.0, 20000.0), ref_freq=1000.0)
)]
pub(crate) fn py_get_octave_frequencies<'py>(
    py: Python<'py>,
    fraction: i64,
    limits: (f64, f64),
    ref_freq: f64,
) -> PyResult<PyF64Triple<'py>> {
    catch_panic(|| {
        let bands = get_octave_frequencies(fraction, limits, ref_freq);
        Ok((
            py_buffer::to_py_f64_array(py, &bands.centers)?,
            py_buffer::to_py_f64_array(py, &bands.lowers)?,
            py_buffer::to_py_f64_array(py, &bands.uppers)?,
        ))
    })
}

#[pyfunction]
#[pyo3(name = "smooth_spectrum_octave", signature = (freqs, spectrum_db, fraction=6))]
pub(crate) fn py_smooth_spectrum_octave<'py>(
    py: Python<'py>,
    freqs: &Bound<'py, PyAny>,
    spectrum_db: &Bound<'py, PyAny>,
    fraction: i64,
) -> PyResult<Bound<'py, PyAny>> {
    catch_panic(|| {
        let f = py_buffer::vec_f64_1d(freqs, "freqs")?;
        let s = py_buffer::vec_f64_1d(spectrum_db, "spectrum_db")?;
        if f.len() != s.len() {
            return Err(PyIndexError::new_err(
                "freqs and spectrum_db must be one-dimensional and the same length",
            ));
        }
        let smoothed = py.detach(|| smooth_spectrum_octave(&f, &s, fraction));
        py_buffer::to_py_f64_array(py, &smoothed)
    })
}

#[pyfunction]
#[pyo3(name = "raised_cosine_blend", signature = (freqs, center_hz, half_width_oct=0.25))]
pub(crate) fn py_raised_cosine_blend<'py>(
    py: Python<'py>,
    freqs: &Bound<'py, PyAny>,
    center_hz: f64,
    half_width_oct: f64,
) -> PyResult<Py<PyAny>> {
    catch_panic(|| {
        let (shape, f) = py_buffer::flattened_f64(freqs)?;
        let out = py.detach(|| raised_cosine_blend(&f, center_hz, half_width_oct));
        Ok(to_nested_f64_py(py, &shape, &out)?.unbind())
    })
}

#[pyfunction]
#[pyo3(
    name = "smooth_perceptual_rows",
    signature = (freqs, spectra_db, strength="balanced", octave_bands=None)
)]
pub(crate) fn py_smooth_perceptual_rows<'py>(
    py: Python<'py>,
    freqs: &Bound<'py, PyAny>,
    spectra_db: &Bound<'py, PyAny>,
    strength: &str,
    octave_bands: Option<&Bound<'py, PyTuple>>,
) -> PyResult<Bound<'py, PyAny>> {
    catch_panic(|| {
        let mode = SmoothingStrength::parse(strength).map_err(PyValueError::new_err)?;
        let (f_shape, f) = py_buffer::flattened_f64(freqs)?;
        let (s_shape, s) = py_buffer::flattened_f64(spectra_db)?;
        let (rows, cols) = match s_shape.as_slice() {
            [r, c] => (*r, *c),
            [0] => (0, f.len()),
            _ => {
                return Err(PyIndexError::new_err(
                    "freqs and spectrum_db must be one-dimensional and the same length",
                ));
            }
        };
        if f_shape.len() != 1 || cols != f_shape[0] {
            return Err(PyIndexError::new_err(
                "freqs and spectrum_db must be one-dimensional and the same length",
            ));
        }
        let smoothed = if let Some(bands_tuple) = octave_bands {
            if bands_tuple.len() != 4 {
                return Err(PyValueError::new_err(
                    "octave_bands must contain 4 band tuples for fractions (3, 6, 12, 2)",
                ));
            }
            let b3 = parse_octave_bands_tuple(&bands_tuple.get_item(0)?)?;
            let b6 = parse_octave_bands_tuple(&bands_tuple.get_item(1)?)?;
            let b12 = parse_octave_bands_tuple(&bands_tuple.get_item(2)?)?;
            let b2 = parse_octave_bands_tuple(&bands_tuple.get_item(3)?)?;
            py.detach(|| smooth_perceptual_rows_with_bands(&f, &s, rows, mode, &b3, &b6, &b12, &b2))
        } else {
            py.detach(|| smooth_perceptual_rows(&f, &s, rows, mode))
        };
        py_buffer::to_py_f64_matrix(py, rows, cols, &smoothed)
    })
}

#[pyfunction]
#[pyo3(
    name = "smooth_spectrum_perceptual",
    signature = (freqs, spectrum_db, strength="balanced", octave_bands=None)
)]
pub(crate) fn py_smooth_spectrum_perceptual<'py>(
    py: Python<'py>,
    freqs: &Bound<'py, PyAny>,
    spectrum_db: &Bound<'py, PyAny>,
    strength: Option<&str>,
    octave_bands: Option<&Bound<'py, PyTuple>>,
) -> PyResult<Bound<'py, PyAny>> {
    catch_panic(|| {
        let strength_str = match strength {
            Some(s) if !s.is_empty() => s,
            _ => "balanced",
        };
        let mode = SmoothingStrength::parse(strength_str).map_err(PyValueError::new_err)?;
        let (f_shape, f) = py_buffer::flattened_f64(freqs)?;
        let (s_shape, s) = py_buffer::flattened_f64(spectrum_db)?;
        if f_shape.len() != 1 || s_shape != f_shape {
            return Err(PyIndexError::new_err(
                "freqs and spectrum_db must be one-dimensional and the same length",
            ));
        }
        if mode == SmoothingStrength::Off {
            return py_buffer::to_py_f64_array(py, &s);
        }
        let smoothed = if let Some(bands_tuple) = octave_bands {
            if bands_tuple.len() != 4 {
                return Err(PyValueError::new_err(
                    "octave_bands must contain 4 band tuples for fractions (3, 6, 12, 2)",
                ));
            }
            let b3 = parse_octave_bands_tuple(&bands_tuple.get_item(0)?)?;
            let b6 = parse_octave_bands_tuple(&bands_tuple.get_item(1)?)?;
            let b12 = parse_octave_bands_tuple(&bands_tuple.get_item(2)?)?;
            let b2 = parse_octave_bands_tuple(&bands_tuple.get_item(3)?)?;
            py.detach(|| smooth_perceptual_rows_with_bands(&f, &s, 1, mode, &b3, &b6, &b12, &b2))
        } else {
            py.detach(|| smooth_perceptual_rows(&f, &s, 1, mode))
        };
        py_buffer::to_py_f64_array(py, &smoothed)
    })
}

#[pyfunction]
#[pyo3(
    name = "find_octave_spaced_peaks",
    signature = (spectrum_db, freqs, octave_fraction=3.0)
)]
pub(crate) fn py_find_octave_spaced_peaks<'py>(
    py: Python<'py>,
    spectrum_db: &Bound<'py, PyAny>,
    freqs: &Bound<'py, PyAny>,
    octave_fraction: f64,
) -> PyResult<PyF64Pair<'py>> {
    catch_panic(|| {
        let (_s_shape, spec) = py_buffer::flattened_f64(spectrum_db)?;
        let (_f_shape, f) = py_buffer::flattened_f64(freqs)?;
        let (peak_freqs, peak_values) = py
            .detach(|| find_octave_spaced_peaks(&spec, &f, octave_fraction))
            .map_err(PyValueError::new_err)?;
        Ok((
            py_buffer::to_py_f64_array(py, &peak_freqs)?,
            py_buffer::to_py_f64_array(py, &peak_values)?,
        ))
    })
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(py_default_nperseg, m)?)?;
    m.add_function(wrap_pyfunction!(py_select_voiced_samples, m)?)?;
    m.add_function(wrap_pyfunction!(py_compute_voice_spectrum, m)?)?;
    m.add_function(wrap_pyfunction!(py_frame_rms_db, m)?)?;
    m.add_function(wrap_pyfunction!(py_interpolate_vad_probabilities, m)?)?;
    m.add_function(wrap_pyfunction!(py_voiced_frame_mask, m)?)?;
    m.add_function(wrap_pyfunction!(py_robust_median_spectrum, m)?)?;
    m.add_function(wrap_pyfunction!(py_window_spectrum_db, m)?)?;
    m.add_function(wrap_pyfunction!(py_frame_spectra_db, m)?)?;
    m.add_function(wrap_pyfunction!(py_measurement_reliability, m)?)?;
    m.add_function(wrap_pyfunction!(py_analyze_voice_spectrum, m)?)?;
    m.add_function(wrap_pyfunction!(py_get_octave_frequencies, m)?)?;
    m.add_function(wrap_pyfunction!(py_smooth_spectrum_octave, m)?)?;
    m.add_function(wrap_pyfunction!(py_raised_cosine_blend, m)?)?;
    m.add_function(wrap_pyfunction!(py_smooth_perceptual_rows, m)?)?;
    m.add_function(wrap_pyfunction!(py_smooth_spectrum_perceptual, m)?)?;
    m.add_function(wrap_pyfunction!(py_find_octave_spaced_peaks, m)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_nperseg_matches_expected_rates() {
        assert_eq!(default_nperseg(48_000.0), 4096);
        assert_eq!(default_nperseg(96_000.0), 8192);
        assert_eq!(default_nperseg(44_100.0), 4096);
        assert_eq!(default_nperseg(16_000.0), 1024);
        assert_eq!(default_nperseg(0.0), 512);
    }

    #[test]
    fn window_spectrum_is_dc_invariant() {
        let fs = 48_000.0;
        let n = 4096;
        let tone: Vec<f64> = (0..n)
            .map(|i| 0.1 * (2.0 * PI * 750.0 * i as f64 / fs).sin())
            .collect();
        let offset: Vec<f64> = tone.iter().map(|&x| x + 0.35).collect();
        let (f1, s1) = window_spectrum_db(&tone, fs);
        let (f2, s2) = window_spectrum_db(&offset, fs);
        assert_eq!(f1, f2);
        for (a, b) in s1.iter().zip(&s2) {
            assert!((a - b).abs() < 1e-8, "diff too large: {a} vs {b}");
        }
    }

    #[test]
    fn perceptual_smoothing_handles_off_and_errors() {
        let freqs = vec![100.0, 200.0, 400.0];
        let vals = vec![0.0, 12.0, -3.0];
        assert_eq!(
            smooth_spectrum_perceptual(&freqs, &vals, SmoothingStrength::Off).unwrap(),
            vals
        );
        assert!(SmoothingStrength::parse("typo").is_err());
        assert!(
            smooth_spectrum_perceptual(&freqs, &[0.0, 1.0], SmoothingStrength::Balanced).is_err()
        );
    }

    #[test]
    fn analyze_voice_spectrum_short_audio_errors() {
        let err = analyze_voice_spectrum(&[0.0; 100], 48_000.0, Some(1024), None, None, None, None)
            .unwrap_err();
        assert!(err.contains("Audio too short for FFT: need 1024 samples, got 100"));
    }

    #[test]
    fn analyze_voice_spectrum_missing_noise_reports_unavailable() {
        let fs = 48_000.0;
        let audio: Vec<f64> = (0..(fs as usize * 3))
            .map(|i| 0.05 * (2.0 * PI * 180.0 * i as f64 / fs).sin())
            .collect();
        let res = analyze_voice_spectrum(&audio, fs, None, None, None, None, None).unwrap();
        assert_eq!(res.noise_reference_source, "unavailable");
        assert!(res.spectral_snr_db.is_none());
        assert!(res.noise_spectrum_db.is_none());
        assert!(res.residual_confidence <= 0.70);
    }

    #[test]
    fn find_octave_spaced_peaks_degenerate_grids() {
        for freqs in [vec![0.0], vec![100.0], vec![100.0, 100.0]] {
            let vals = vec![0.0; freqs.len()];
            let (pf, pv) = find_octave_spaced_peaks(&vals, &freqs, 3.0).unwrap();
            assert!(pf.is_empty());
            assert!(pv.is_empty());
        }
    }
}
