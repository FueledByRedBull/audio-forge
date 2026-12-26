//! Room-noise reference quality and cross-capture consistency analysis.
//!
//! Replaces the NumPy/Python math in `mic_eq.analysis.noise_reference`. Exposes
//! pure Rust structs and functions so Wave 2 can call them directly without
//! PyO3, plus `#[pyfunction]` bindings registered via [`register`].

use std::collections::HashSet;

use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyMapping, PyTuple};

use super::spectral_ops::{
    cached_r2c_plan, column_medians, hamming_window as sym_hamming_window, hanning_window,
    interpolate_vad_probabilities, log_freq_quadrature_weights, np_clip_nan, np_interp, np_median,
    np_percentile, rfftfreq, weighted_quantile, VAD_NOISE_CONTAMINATION_THRESHOLD,
};
use super::{numpy_mean, numpy_sum, pairwise_sum_centered_sq, pairwise_sum_sq};
use crate::catch_panic;
use crate::py_buffer;

pub const MIN_NOISE_DURATION_S: f64 = 1.5;
pub const QUESTIONABLE_CAPTURE_AGE_S: f64 = 120.0;
pub const INVALID_CAPTURE_AGE_S: f64 = 600.0;
pub const OCTAVE_CENTERS_HZ: [f64; 7] = [125.0, 250.0, 500.0, 1000.0, 2000.0, 4000.0, 8000.0];
pub const REFERENCE_SPECTRUM_FRAME_SIZE: usize = 4096;
pub const SILENT_REFERENCE_REASON: &str = "room-noise capture is silent";
pub const SILENT_REFERENCE_GUIDANCE: &str =
    "No background noise came through. That is normal when a headset or its \
     software mutes the microphone between words; otherwise check the microphone.";

/// Identity and timing attached to one calibration capture.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct CaptureMetadata {
    pub captured_at_unix_s: Option<f64>,
    pub input_device: Option<String>,
    pub sample_rate: Option<i64>,
    pub channel_mode: Option<String>,
    pub channel_count: Option<i64>,
}

/// Frame-by-frame spectral and octave-band stability statistics.
#[derive(Debug, Clone, PartialEq)]
pub struct FrameAnalysis {
    pub frequencies: Vec<f64>,
    pub spectra_db: Vec<f64>,
    pub spectra_rows: usize,
    pub spectra_cols: usize,
    pub median_spectrum_db: Vec<f64>,
    pub frame_rms_db: Vec<f64>,
    pub band_levels_db: Vec<f64>,
    pub band_cols: usize,
    pub rms_spread_db: f64,
    pub octave_stability_db: f64,
    pub spectral_flux_db: f64,
    pub frame_starts: Vec<i64>,
    pub frame_size: usize,
}

/// Diagnostics metrics emitted by [`analyze_noise_reference`].
#[derive(Debug, Clone, PartialEq)]
pub struct NoiseReferenceMetrics {
    pub duration_s: f64,
    pub finite_fraction: f64,
    pub noise_rms_db: f64,
    pub conservative_noise_rms_db: f64,
    pub noise_peak_db: f64,
    pub crest_factor_db: f64,
    pub clipped_fraction: f64,
    pub zero_fraction: f64,
    pub rms_spread_db: f64,
    pub octave_stability_db: f64,
    pub spectral_flux_db: f64,
    pub vad_contamination_ratio: f64,
    pub vad_contamination_p90: f64,
    pub capture_age_s: Option<f64>,
    pub identity_metadata_available: bool,
    pub in_capture_noise_frame_count: usize,
    pub in_capture_level_delta_db: Option<f64>,
    pub spectral_shape_distance_db: Option<f64>,
}

/// Quality decision plus spectra used by downstream reliability logic.
#[derive(Debug, Clone, PartialEq)]
pub struct NoiseReferenceAnalysis {
    pub status: String,
    pub quality_score: f64,
    pub usable: bool,
    pub conservative: bool,
    pub reasons: Vec<String>,
    pub guidance: Vec<String>,
    pub metrics: NoiseReferenceMetrics,
    pub frequencies: Vec<f64>,
    pub explicit_spectrum_db: Vec<f64>,
    pub conservative_spectrum_db: Vec<f64>,
    pub in_capture_spectrum_db: Option<Vec<f64>>,
    pub conservative_noise_rms_db: f64,
    pub must_recapture: bool,
    /// The 8 `(score, weight)` inputs fed into [`quality_mean`].
    pub quality_components: Vec<(f64, f64)>,
}

fn clean_optional_text(raw: Option<&str>) -> Option<String> {
    let text = raw?.trim();
    if text.is_empty() {
        None
    } else {
        Some(text.to_string())
    }
}

fn dedup_preserve_order(items: Vec<String>) -> Vec<String> {
    let mut seen = HashSet::with_capacity(items.len());
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        if seen.insert(item.clone()) {
            out.push(item);
        }
    }
    out
}

/// RMS level in dBFS with `-180 dB` floor (`1e-18` power).
pub fn db_rms(audio: &[f64]) -> f64 {
    let power = if audio.is_empty() {
        0.0
    } else {
        (0.0 + pairwise_sum_sq(audio)) / audio.len() as f64
    };
    10.0 * power.max(1e-18).log10()
}

/// Peak level in dBFS with `-180 dB` floor (`1e-9` amplitude).
pub fn db_peak(audio: &[f64]) -> f64 {
    let peak = audio.iter().fold(0.0_f64, |acc, &x| {
        let a = x.abs();
        if a > acc {
            a
        } else {
            acc
        }
    });
    20.0 * peak.max(1e-9).log10()
}

/// Whether a capture holds no measurable signal (e.g. muted or self-gating input).
pub fn capture_is_silent(audio: &[f64]) -> bool {
    let samples: Vec<f64> = audio
        .iter()
        .map(|&s| if s.is_finite() { s } else { 0.0 })
        .collect();
    if db_rms(&samples) <= -95.0 {
        return true;
    }
    let zero_fraction = if samples.is_empty() {
        f64::NAN
    } else {
        let zeros = samples.iter().filter(|&&s| s.abs() <= 1e-12).count();
        zeros as f64 / samples.len() as f64
    };
    zero_fraction >= 0.995 && db_peak(&samples) <= -90.0
}

/// Analyze overlapping frames for RMS spread, octave stability, and spectral flux.
pub fn frame_analysis(
    audio: &[f64],
    sample_rate: i64,
    frame_size: Option<usize>,
    hamming: bool,
) -> Option<FrameAnalysis> {
    let fs = sample_rate as f64;
    let frame_size =
        frame_size.unwrap_or_else(|| ((fs * 0.20).round_ties_even() as isize).max(512) as usize);
    if frame_size == 0 || audio.len() < frame_size {
        return None;
    }
    let hop_size = (frame_size / 2).max(1);
    let n_frames = (audio.len() - frame_size) / hop_size + 1;
    if n_frames == 0 {
        return None;
    }
    let frame_starts: Vec<i64> = (0..n_frames).map(|i| (i * hop_size) as i64).collect();

    let window = if hamming {
        sym_hamming_window(frame_size)
    } else {
        hanning_window(frame_size)
    };
    let normalization = (0.0 + pairwise_sum_sq(&window)).max(1e-18);
    let frequencies = rfftfreq(frame_size, 1.0 / fs);
    let n_bins = frequencies.len();

    let mut frame_rms_db = Vec::with_capacity(n_frames);
    let mut spectra_power = vec![0.0; n_frames * n_bins];
    if frame_size == 1 {
        let w = window[0];
        for (f, slot) in spectra_power.iter_mut().enumerate().take(n_frames) {
            let start = f * hop_size;
            let src = &audio[start..start + 1];
            let mean = numpy_mean(src);
            let c = src[0] - mean;
            frame_rms_db.push(10.0 * (c * c).max(1e-18).log10());
            let x = c * w;
            *slot = (x * x) / normalization;
        }
    } else {
        let plan = cached_r2c_plan(frame_size);
        let mut input = plan.make_input_vec();
        let mut spectrum = plan.make_output_vec();
        let mut scratch = plan.make_scratch_vec();
        for f in 0..n_frames {
            let start = f * hop_size;
            let src = &audio[start..start + frame_size];
            let mean = numpy_mean(src);
            let power = (0.0 + pairwise_sum_centered_sq(src, mean)) / frame_size as f64;
            frame_rms_db.push(10.0 * power.max(1e-18).log10());
            for ((dst, &s), &w) in input.iter_mut().zip(src.iter()).zip(window.iter()) {
                *dst = (s - mean) * w;
            }
            plan.process_with_scratch(&mut input, &mut spectrum, &mut scratch)
                .expect("realfft buffers come from plan");
            let dst = &mut spectra_power[f * n_bins..(f + 1) * n_bins];
            for (d, c) in dst.iter_mut().zip(spectrum.iter()) {
                *d = (c.re * c.re + c.im * c.im) / normalization;
            }
        }
    }
    let spectra_db: Vec<f64> = spectra_power
        .iter()
        .map(|&p| 10.0 * p.max(1e-18).log10())
        .collect();

    let sqrt2 = 2.0_f64.sqrt();
    let mut band_masks: Vec<Vec<usize>> = Vec::new();
    for &center in &OCTAVE_CENTERS_HZ {
        let low = center / sqrt2;
        let high = (center * sqrt2).min(fs * 0.49);
        let indices: Vec<usize> = frequencies
            .iter()
            .enumerate()
            .filter_map(|(i, &f)| (f >= low && f < high).then_some(i))
            .collect();
        if !indices.is_empty() {
            band_masks.push(indices);
        }
    }

    let band_cols = band_masks.len();
    let mut band_levels_db = vec![0.0; n_frames * band_cols];
    let mut band_buf = Vec::new();
    for f in 0..n_frames {
        let power_row = &spectra_power[f * n_bins..(f + 1) * n_bins];
        for (b, indices) in band_masks.iter().enumerate() {
            band_buf.clear();
            for &idx in indices {
                band_buf.push(power_row[idx]);
            }
            let band_power = numpy_sum(&band_buf);
            band_levels_db[f * band_cols + b] = 10.0 * band_power.max(1e-18).log10();
        }
    }

    let rms_spread_db = np_percentile(&frame_rms_db, 90.0) - np_percentile(&frame_rms_db, 10.0);
    let (octave_stability_db, spectral_flux_db) = if band_cols > 0 {
        let mut col_buf = Vec::with_capacity(n_frames);
        let mut spreads = Vec::with_capacity(band_cols);
        for b in 0..band_cols {
            col_buf.clear();
            for f in 0..n_frames {
                col_buf.push(band_levels_db[f * band_cols + b]);
            }
            spreads.push(np_percentile(&col_buf, 90.0) - np_percentile(&col_buf, 10.0));
        }
        let stability = np_median(&spreads);

        let flux = if n_frames >= 2 {
            let mut normalized = vec![0.0; n_frames * band_cols];
            for f in 0..n_frames {
                let row = &band_levels_db[f * band_cols..(f + 1) * band_cols];
                let med = np_median(row);
                let dst = &mut normalized[f * band_cols..(f + 1) * band_cols];
                for (d, &v) in dst.iter_mut().zip(row.iter()) {
                    *d = v - med;
                }
            }
            let mut diff_buf = Vec::with_capacity(band_cols);
            let mut flux_rows = Vec::with_capacity(n_frames - 1);
            for f in 0..n_frames - 1 {
                diff_buf.clear();
                let r0 = &normalized[f * band_cols..(f + 1) * band_cols];
                let r1 = &normalized[(f + 1) * band_cols..(f + 2) * band_cols];
                for (&a, &b) in r0.iter().zip(r1.iter()) {
                    diff_buf.push((b - a).abs());
                }
                flux_rows.push(np_median(&diff_buf));
            }
            np_percentile(&flux_rows, 95.0)
        } else {
            0.0
        };
        (stability, flux)
    } else {
        (0.0, 0.0)
    };

    let median_spectrum_db = column_medians(&spectra_db, n_frames, n_bins);
    Some(FrameAnalysis {
        frequencies,
        spectra_db,
        spectra_rows: n_frames,
        spectra_cols: n_bins,
        median_spectrum_db,
        frame_rms_db,
        band_levels_db,
        band_cols,
        rms_spread_db,
        octave_stability_db,
        spectral_flux_db,
        frame_starts,
        frame_size,
    })
}

/// Map 32 ms Silero posteriors onto analysis-frame centres, requiring `frame_size > 0`.
pub fn interpolate_vad(
    probabilities: Option<&[f64]>,
    frame_starts: &[i64],
    frame_size: i64,
    sample_rate: i64,
) -> Option<Vec<f64>> {
    if frame_size <= 0 {
        return None;
    }
    interpolate_vad_probabilities(probabilities, frame_starts, frame_size, sample_rate)
}

/// Weighted geometric mean of `(score, weight)` pairs clipped to `[0, 1]` with `0.02` floor.
pub fn quality_mean(components: &[(f64, f64)]) -> f64 {
    if components.is_empty() {
        return 0.0;
    }
    let values: Vec<f64> = components
        .iter()
        .map(|&(v, _)| np_clip_nan(v, 0.0, 1.0))
        .collect();
    let weights: Vec<f64> = components
        .iter()
        .map(|&(_, w)| if w > 0.0 { w } else { 0.0 })
        .collect();
    let total_w = numpy_sum(&weights);
    if total_w <= 0.0 {
        return 0.0;
    }
    let terms: Vec<f64> = values
        .iter()
        .zip(&weights)
        .map(|(&v, &w)| {
            let floored = if v.is_nan() {
                f64::NAN
            } else if v > 0.02 {
                v
            } else {
                0.02
            };
            (w / total_w) * floored.ln()
        })
        .collect();
    numpy_sum(&terms).exp()
}

/// Check device/mode/channel/rate consistency and timestamp age between captures.
pub fn metadata_mismatches(
    noise: &CaptureMetadata,
    speech: &CaptureMetadata,
    sample_rate: i64,
) -> (Vec<String>, Option<f64>) {
    let mut reasons = Vec::new();
    if let (Some(ref l), Some(ref r)) = (&noise.input_device, &speech.input_device) {
        if l != r {
            reasons.push("input device changed between noise and voice captures".to_string());
        }
    }
    if let (Some(ref l), Some(ref r)) = (&noise.channel_mode, &speech.channel_mode) {
        if l != r {
            reasons.push("input channel mode changed between noise and voice captures".to_string());
        }
    }
    if let (Some(l), Some(r)) = (noise.channel_count, speech.channel_count) {
        if l != r {
            reasons.push("channel count changed between noise and voice captures".to_string());
        }
    }
    for (label, meta) in [("noise", noise), ("voice", speech)] {
        if let Some(rate) = meta.sample_rate {
            if rate != sample_rate {
                reasons.push(format!(
                    "{label} capture sample rate does not match analysis"
                ));
            }
        }
    }
    if let (Some(nr), Some(sr)) = (noise.sample_rate, speech.sample_rate) {
        if nr != sr {
            reasons.push("sample rate changed between noise and voice captures".to_string());
        }
    }
    let mut age_s = None;
    if let (Some(nt), Some(st)) = (noise.captured_at_unix_s, speech.captured_at_unix_s) {
        let delta = st - nt;
        if delta < 0.0 {
            reasons.push("room-noise capture timestamp is after voice capture".to_string());
        } else {
            age_s = Some(delta);
        }
    }
    (reasons, age_s)
}

/// Select quiet non-speech frames inside the voice capture as an in-capture reference.
pub fn select_in_capture_noise(
    speech_frames: Option<&FrameAnalysis>,
    speech_vad_probabilities: Option<&[f64]>,
    sample_rate: i64,
) -> (Option<Vec<f64>>, Option<f64>, usize) {
    let Some(sf) = speech_frames else {
        return (None, None, 0);
    };
    if sf.spectra_rows < 4 {
        return (None, None, 0);
    }
    let frame_rms = &sf.frame_rms_db;
    let vad = interpolate_vad(
        speech_vad_probabilities,
        &sf.frame_starts,
        sf.frame_size as i64,
        sample_rate,
    );
    let mask: Vec<bool> = match vad {
        Some(ref v) => {
            let threshold = np_percentile(frame_rms, 35.0);
            v.iter()
                .zip(frame_rms.iter())
                .map(|(&p, &r)| p <= 0.25 && r <= threshold)
                .collect()
        }
        None => {
            let spread = np_percentile(frame_rms, 90.0) - np_percentile(frame_rms, 10.0);
            if spread < 6.0 {
                return (None, None, 0);
            }
            let threshold = np_percentile(frame_rms, 15.0);
            frame_rms.iter().map(|&r| r <= threshold).collect()
        }
    };

    let selected_count = mask.iter().filter(|&&m| m).count();
    let minimum = 3.max((frame_rms.len() as f64 * 0.05).ceil() as usize);
    if selected_count < minimum {
        return (None, None, selected_count);
    }

    let cols = sf.spectra_cols;
    let mut selected_spec = Vec::with_capacity(selected_count * cols);
    let mut selected_rms = Vec::with_capacity(selected_count);
    for (i, &keep) in mask.iter().enumerate() {
        if keep {
            selected_spec.extend_from_slice(&sf.spectra_db[i * cols..(i + 1) * cols]);
            selected_rms.push(frame_rms[i]);
        }
    }
    let median_spec = column_medians(&selected_spec, selected_count, cols);
    let median_rms = np_median(&selected_rms);
    (Some(median_spec), Some(median_rms), selected_count)
}

/// Assess a room-noise capture and derive a conservative noise spectrum.
#[allow(clippy::too_many_arguments)]
pub fn analyze_noise_reference(
    noise_audio: &[f64],
    speech_audio: Option<&[f64]>,
    sample_rate: i64,
    noise_metadata: &CaptureMetadata,
    speech_metadata: &CaptureMetadata,
    noise_vad_probabilities: Option<&[f64]>,
    speech_vad_probabilities: Option<&[f64]>,
) -> Result<NoiseReferenceAnalysis, &'static str> {
    if sample_rate <= 0 {
        return Err("sample_rate must be positive");
    }
    let n = noise_audio.len();
    let finite_fraction = if n == 0 {
        0.0
    } else {
        noise_audio.iter().filter(|v| v.is_finite()).count() as f64 / n as f64
    };
    let noise: Vec<f64> = noise_audio
        .iter()
        .map(|&v| if v.is_finite() { v } else { 0.0 })
        .collect();
    let duration_s = n as f64 / sample_rate as f64;
    let centered_noise = if n == 0 {
        Vec::new()
    } else {
        let mean = numpy_mean(&noise);
        noise.iter().map(|&v| v - mean).collect()
    };
    let noise_rms_db = db_rms(&centered_noise);
    let noise_peak_db = db_peak(&centered_noise);
    let crest_factor_db = (noise_peak_db - noise_rms_db).max(0.0);
    let clipped_fraction = if n == 0 {
        0.0
    } else {
        noise.iter().filter(|&&v| v.abs() >= 0.999).count() as f64 / n as f64
    };
    let zero_fraction = if n == 0 {
        1.0
    } else {
        noise.iter().filter(|&&v| v.abs() <= 1e-12).count() as f64 / n as f64
    };

    let noise_frames = frame_analysis(&noise, sample_rate, None, false);
    let noise_snr_frames = frame_analysis(
        &noise,
        sample_rate,
        Some(REFERENCE_SPECTRUM_FRAME_SIZE),
        true,
    );
    let (frequencies, explicit_spectrum) = match &noise_snr_frames {
        None => {
            let freqs = rfftfreq(n.max(2), 1.0 / sample_rate as f64);
            let spec = vec![-120.0; freqs.len()];
            (freqs, spec)
        }
        Some(nf) => (nf.frequencies.clone(), nf.median_spectrum_db.clone()),
    };

    let mut reasons = Vec::new();
    let mut guidance = Vec::new();
    let mut invalid = false;
    let mut questionable = false;
    let mut must_recapture = false;

    if duration_s < MIN_NOISE_DURATION_S {
        invalid = true;
        must_recapture = true;
        reasons.push("room-noise capture is too short".to_string());
        guidance.push(format!(
            "Record at least {MIN_NOISE_DURATION_S:.1} seconds of room tone."
        ));
    }
    if finite_fraction < 1.0 {
        invalid = true;
        must_recapture = true;
        reasons.push("room-noise capture contains non-finite samples".to_string());
        guidance.push("Restart the audio stream and record the room tone again.".to_string());
    }
    let silent = capture_is_silent(&noise);
    if silent && !must_recapture {
        questionable = true;
        reasons.push(SILENT_REFERENCE_REASON.to_string());
        guidance.push(SILENT_REFERENCE_GUIDANCE.to_string());
    }
    if clipped_fraction > 0.001 {
        invalid = true;
        must_recapture = true;
        reasons.push("room-noise capture is clipped".to_string());
        guidance
            .push("Lower input gain or remove the transient source, then recapture.".to_string());
    } else if clipped_fraction > 0.0 {
        questionable = true;
        reasons.push("room-noise capture contains isolated clipped samples".to_string());
        guidance
            .push("Recapture without taps or handling noise for a cleaner reference.".to_string());
    }

    let (rms_spread_db, octave_stability_db, spectral_flux_db) = match &noise_frames {
        None => {
            invalid = true;
            must_recapture = true;
            reasons.push("room-noise capture has too few analysis windows".to_string());
            (120.0, 120.0, 120.0)
        }
        Some(nf) => {
            if nf.rms_spread_db > 12.0 || nf.octave_stability_db > 14.0 {
                invalid = true;
                reasons.push("room-noise capture is dominated by changing events".to_string());
                guidance
                    .push("Wait for the room to settle and record a new reference.".to_string());
            } else if nf.rms_spread_db > 6.0 || nf.octave_stability_db > 8.0 {
                questionable = true;
                reasons.push("room-noise capture is not stationary".to_string());
                guidance.push(
                    "Avoid movement, speech, and intermittent sounds while recapturing."
                        .to_string(),
                );
            }
            if nf.spectral_flux_db > 10.0 {
                invalid = true;
                reasons.push("room-noise capture contains dominant transient events".to_string());
                guidance
                    .push("Recapture without keyboard, handling, or impact sounds.".to_string());
            } else if nf.spectral_flux_db > 6.0 || crest_factor_db > 24.0 {
                questionable = true;
                reasons.push("room-noise capture contains strong transients".to_string());
                guidance
                    .push("Recapture without keyboard, handling, or impact sounds.".to_string());
            }
            (
                nf.rms_spread_db,
                nf.octave_stability_db,
                nf.spectral_flux_db,
            )
        }
    };

    let noise_vad = noise_frames.as_ref().and_then(|nf| {
        interpolate_vad(
            noise_vad_probabilities,
            &nf.frame_starts,
            nf.frame_size as i64,
            sample_rate,
        )
    });
    let (vad_contamination_ratio, vad_contamination_p90) = match &noise_vad {
        Some(v) => {
            let count = v
                .iter()
                .filter(|&&p| p >= VAD_NOISE_CONTAMINATION_THRESHOLD)
                .count();
            let ratio = if v.is_empty() {
                0.0
            } else {
                count as f64 / v.len() as f64
            };
            (ratio, np_percentile(v, 90.0))
        }
        None => (0.0, 0.0),
    };
    if vad_contamination_ratio > 0.30 {
        invalid = true;
        reasons.push("speech is present in the room-noise capture".to_string());
        guidance.push("Remain silent and record the room noise again.".to_string());
    } else if vad_contamination_ratio > 0.08 || vad_contamination_p90 > 0.55 {
        questionable = true;
        reasons.push("possible speech contamination in room-noise capture".to_string());
        guidance.push("Record another room-noise sample without voices.".to_string());
    }

    let (metadata_reasons, capture_age_s) =
        metadata_mismatches(noise_metadata, speech_metadata, sample_rate);
    if !metadata_reasons.is_empty() {
        invalid = true;
        reasons.extend(metadata_reasons);
        guidance.push(
            "Record room noise before voice using the same microphone, channel mode, and sample rate."
                .to_string(),
        );
    }
    if let Some(age_s) = capture_age_s {
        if age_s > INVALID_CAPTURE_AGE_S {
            invalid = true;
            reasons.push("room-noise reference is stale".to_string());
            guidance.push("Record room noise immediately before the voice sample.".to_string());
        } else if age_s > QUESTIONABLE_CAPTURE_AGE_S {
            questionable = true;
            reasons.push("room-noise reference may be stale".to_string());
            guidance.push("Recapture room noise under the current conditions.".to_string());
        }
    }

    let speech: Vec<f64> = match speech_audio {
        Some(sa) => sa
            .iter()
            .map(|&v| if v.is_finite() { v } else { 0.0 })
            .collect(),
        None => Vec::new(),
    };
    let speech_frames = if !speech.is_empty() {
        frame_analysis(
            &speech,
            sample_rate,
            Some(REFERENCE_SPECTRUM_FRAME_SIZE),
            true,
        )
    } else {
        None
    };
    let (mut in_capture_spectrum, in_capture_rms_db, in_capture_frame_count) =
        select_in_capture_noise(
            speech_frames.as_ref(),
            speech_vad_probabilities,
            sample_rate,
        );

    let mut level_delta_db: Option<f64> = None;
    let mut spectral_shape_distance_db: Option<f64> = None;
    let mut conservative_spectrum = explicit_spectrum.clone();
    let mut conservative_rms_db = noise_rms_db;
    let has_in_capture = in_capture_spectrum.is_some();

    if let (Some(raw_in_capture), Some(sf), Some(in_cap_rms)) = (
        in_capture_spectrum.take(),
        &speech_frames,
        in_capture_rms_db,
    ) {
        let aligned = np_interp(
            &frequencies,
            &sf.frequencies,
            &raw_in_capture,
            raw_in_capture[0],
            raw_in_capture[raw_in_capture.len() - 1],
        );
        let delta = in_cap_rms - noise_rms_db;
        let mut voice_indices: Vec<usize> = frequencies
            .iter()
            .enumerate()
            .filter_map(|(i, &f)| (80.0..=8000.0).contains(&f).then_some(i))
            .collect();
        if voice_indices.is_empty() {
            voice_indices = (0..frequencies.len()).collect();
        }
        let voice_freqs: Vec<f64> = voice_indices.iter().map(|&i| frequencies[i]).collect();
        let exp_voice: Vec<f64> = voice_indices
            .iter()
            .map(|&i| explicit_spectrum[i])
            .collect();
        let cap_voice: Vec<f64> = voice_indices.iter().map(|&i| aligned[i]).collect();
        let log_weights = log_freq_quadrature_weights(&voice_freqs);
        let exp_med = weighted_quantile(&exp_voice, &log_weights, 0.5).unwrap_or(0.0);
        let cap_med = weighted_quantile(&cap_voice, &log_weights, 0.5).unwrap_or(0.0);
        let shape_diff: Vec<f64> = exp_voice
            .iter()
            .zip(&cap_voice)
            .map(|(&e, &c)| ((e - exp_med) - (c - cap_med)).abs())
            .collect();
        let dist = weighted_quantile(&shape_diff, &log_weights, 0.5).unwrap_or(0.0);

        for (dst, (&e, &a)) in conservative_spectrum
            .iter_mut()
            .zip(explicit_spectrum.iter().zip(aligned.iter()))
        {
            *dst = if e.is_nan() || a.is_nan() {
                f64::NAN
            } else if e >= a {
                e
            } else {
                a
            };
        }
        conservative_rms_db = if noise_rms_db >= in_cap_rms {
            noise_rms_db
        } else {
            in_cap_rms
        };
        in_capture_spectrum = Some(aligned);

        if silent {
            level_delta_db = None;
            spectral_shape_distance_db = None;
        } else {
            level_delta_db = Some(delta);
            spectral_shape_distance_db = Some(dist);
            if delta > 12.0 || dist > 10.0 {
                invalid = true;
                reasons.push(
                    "room noise does not match conditions during the voice capture".to_string(),
                );
                guidance.push(
                    "Recapture room noise and voice without changing the environment.".to_string(),
                );
            } else if delta > 6.0 || dist > 5.5 {
                questionable = true;
                reasons
                    .push("room-noise reference only partly matches the voice capture".to_string());
                guidance.push("Recapture both samples for a more reliable correction.".to_string());
            } else if delta < -20.0 {
                invalid = true;
                reasons.push(
                    "room-noise level changed substantially before the voice capture".to_string(),
                );
                guidance.push("Record room noise and voice under the same conditions.".to_string());
            } else if delta < -12.0 {
                questionable = true;
                reasons.push(
                    "room-noise reference is much louder than in-capture quiet frames".to_string(),
                );
                guidance
                    .push("Check whether the noise source changed between captures.".to_string());
            }
        }
    }

    let duration_score = np_clip_nan(duration_s / 3.0, 0.0, 1.0);
    let finite_score = np_clip_nan((finite_fraction - 0.995) / 0.005, 0.0, 1.0);
    let stationarity_score = np_clip_nan(1.0 - rms_spread_db / 12.0, 0.0, 1.0);
    let octave_score = np_clip_nan(1.0 - octave_stability_db / 14.0, 0.0, 1.0);
    let transient_score = np_clip_nan(1.0 - (crest_factor_db - 12.0).max(0.0) / 18.0, 0.0, 1.0);
    let contamination_score = np_clip_nan(1.0 - vad_contamination_ratio / 0.30, 0.0, 1.0);
    let mut consistency_score = 1.0;
    if let Some(delta) = level_delta_db {
        consistency_score *= np_clip_nan(1.0 - delta.max(0.0) / 12.0, 0.0, 1.0);
    }
    if let Some(dist) = spectral_shape_distance_db {
        consistency_score *= np_clip_nan(1.0 - dist / 10.0, 0.0, 1.0);
    }
    let age_score = match capture_age_s {
        None => 1.0,
        Some(age) => np_clip_nan(1.0 - age / INVALID_CAPTURE_AGE_S, 0.0, 1.0),
    };

    let quality_components = vec![
        (duration_score, 0.10),
        (finite_score, 0.10),
        (stationarity_score, 0.18),
        (octave_score, 0.15),
        (transient_score, 0.10),
        (contamination_score, 0.15),
        (consistency_score, 0.17),
        (age_score, 0.05),
    ];
    let mut score = quality_mean(&quality_components);
    let status = if invalid {
        score = score.min(0.20);
        "invalid".to_string()
    } else if questionable {
        score = score.min(0.64);
        "questionable".to_string()
    } else {
        "usable".to_string()
    };

    let metrics = NoiseReferenceMetrics {
        duration_s,
        finite_fraction,
        noise_rms_db,
        conservative_noise_rms_db: conservative_rms_db,
        noise_peak_db,
        crest_factor_db,
        clipped_fraction,
        zero_fraction,
        rms_spread_db,
        octave_stability_db,
        spectral_flux_db,
        vad_contamination_ratio,
        vad_contamination_p90,
        capture_age_s,
        identity_metadata_available: noise_metadata.input_device.is_some()
            && speech_metadata.input_device.is_some(),
        in_capture_noise_frame_count: in_capture_frame_count,
        in_capture_level_delta_db: level_delta_db,
        spectral_shape_distance_db,
    };

    Ok(NoiseReferenceAnalysis {
        status,
        quality_score: np_clip_nan(score, 0.0, 1.0),
        usable: !invalid,
        conservative: questionable || invalid || has_in_capture,
        reasons: dedup_preserve_order(reasons),
        guidance: dedup_preserve_order(guidance),
        metrics,
        frequencies,
        explicit_spectrum_db: explicit_spectrum,
        conservative_spectrum_db: conservative_spectrum,
        in_capture_spectrum_db: in_capture_spectrum,
        conservative_noise_rms_db: conservative_rms_db,
        must_recapture,
        quality_components,
    })
}

// ---------------------------------------------------------------------------
// PyO3 bindings
// ---------------------------------------------------------------------------

fn read_opt_f64_field(value: &Bound<'_, PyAny>) -> PyResult<Option<f64>> {
    if value.is_none() {
        return Ok(None);
    }
    let v: f64 = value
        .py()
        .get_type::<pyo3::types::PyFloat>()
        .call1((value,))?
        .extract()?;
    Ok(v.is_finite().then_some(v))
}

fn read_opt_i64_field(value: &Bound<'_, PyAny>) -> PyResult<Option<i64>> {
    if value.is_none() {
        return Ok(None);
    }
    let v: i64 = value
        .py()
        .get_type::<pyo3::types::PyInt>()
        .call1((value,))?
        .extract()?;
    Ok(Some(v))
}

fn read_opt_text_field(value: &Bound<'_, PyAny>) -> PyResult<Option<String>> {
    if value.is_none() {
        return Ok(None);
    }
    let text: String = value.str()?.extract()?;
    Ok(clean_optional_text(Some(&text)))
}

fn parse_capture_metadata(value: Option<&Bound<'_, PyAny>>) -> PyResult<CaptureMetadata> {
    let Some(obj) = value else {
        return Ok(CaptureMetadata::default());
    };
    if obj.is_none() {
        return Ok(CaptureMetadata::default());
    }
    if obj.is_instance_of::<PyMapping>() {
        let get = |key: &str| obj.call_method1("get", (key,));
        return Ok(CaptureMetadata {
            captured_at_unix_s: read_opt_f64_field(&get("captured_at_unix_s")?)?,
            input_device: read_opt_text_field(&get("input_device")?)?,
            sample_rate: read_opt_i64_field(&get("sample_rate")?)?,
            channel_mode: read_opt_text_field(&get("channel_mode")?)?,
            channel_count: read_opt_i64_field(&get("channel_count")?)?,
        });
    }
    // Accept CaptureMetadata dataclass or any object carrying the same attributes.
    if obj.hasattr("captured_at_unix_s")? && obj.hasattr("input_device")? {
        return Ok(CaptureMetadata {
            captured_at_unix_s: read_opt_f64_field(&obj.getattr("captured_at_unix_s")?)?,
            input_device: read_opt_text_field(&obj.getattr("input_device")?)?,
            sample_rate: read_opt_i64_field(&obj.getattr("sample_rate")?)?,
            channel_mode: read_opt_text_field(&obj.getattr("channel_mode")?)?,
            channel_count: read_opt_i64_field(&obj.getattr("channel_count")?)?,
        });
    }
    Err(PyTypeError::new_err(
        "capture metadata must be a mapping or CaptureMetadata",
    ))
}

#[pyfunction]
#[pyo3(name = "capture_is_silent")]
pub(crate) fn py_capture_is_silent(py: Python<'_>, audio: &Bound<'_, PyAny>) -> PyResult<bool> {
    catch_panic(|| {
        let (_shape, samples) = py_buffer::flattened_f64(audio)?;
        Ok(py.detach(|| capture_is_silent(&samples)))
    })
}

#[pyfunction]
#[pyo3(
    name = "noise_frame_analysis",
    signature = (audio, sample_rate, *, frame_size=None, hamming_window=false)
)]
pub(crate) fn py_noise_frame_analysis<'py>(
    py: Python<'py>,
    audio: &Bound<'py, PyAny>,
    sample_rate: i64,
    frame_size: Option<usize>,
    hamming_window: bool,
) -> PyResult<Option<Bound<'py, PyDict>>> {
    catch_panic(|| {
        let (_shape, samples) = py_buffer::flattened_f64(audio)?;
        let Some(fa) =
            py.detach(|| frame_analysis(&samples, sample_rate, frame_size, hamming_window))
        else {
            return Ok(None);
        };
        let out = PyDict::new(py);
        out.set_item(
            "frequencies",
            py_buffer::to_py_f64_array(py, &fa.frequencies)?,
        )?;
        let spec_2d =
            py_buffer::to_py_f64_matrix(py, fa.spectra_rows, fa.spectra_cols, &fa.spectra_db)?;
        out.set_item("spectra_db", spec_2d)?;
        out.set_item(
            "median_spectrum_db",
            py_buffer::to_py_f64_array(py, &fa.median_spectrum_db)?,
        )?;
        out.set_item(
            "frame_rms_db",
            py_buffer::to_py_f64_array(py, &fa.frame_rms_db)?,
        )?;
        let bands_2d =
            py_buffer::to_py_f64_matrix(py, fa.spectra_rows, fa.band_cols, &fa.band_levels_db)?;
        out.set_item("band_levels_db", bands_2d)?;
        out.set_item("rms_spread_db", fa.rms_spread_db)?;
        out.set_item("octave_stability_db", fa.octave_stability_db)?;
        out.set_item("spectral_flux_db", fa.spectral_flux_db)?;
        out.set_item(
            "frame_starts",
            py_buffer::to_py_i64_array(py, &fa.frame_starts)?,
        )?;
        out.set_item("frame_size", fa.frame_size)?;
        Ok(Some(out))
    })
}

#[pyfunction]
#[pyo3(name = "noise_interpolate_vad")]
pub(crate) fn py_noise_interpolate_vad<'py>(
    py: Python<'py>,
    probabilities: Option<&Bound<'py, PyAny>>,
    frame_starts: &Bound<'py, PyAny>,
    frame_size: i64,
    sample_rate: i64,
) -> PyResult<Option<Bound<'py, PyAny>>> {
    catch_panic(|| {
        let Some(probs_obj) = probabilities else {
            return Ok(None);
        };
        let (_ps, probs) = py_buffer::flattened_f64(probs_obj)?;
        let (_fs, starts) = py_buffer::flattened_i64(frame_starts)?;
        let mapped = py.detach(|| interpolate_vad(Some(&probs), &starts, frame_size, sample_rate));
        mapped
            .map(|v| py_buffer::to_py_f64_array(py, &v))
            .transpose()
    })
}

#[pyfunction]
#[pyo3(name = "noise_quality_mean")]
pub(crate) fn py_noise_quality_mean(components: Vec<(f64, f64)>) -> PyResult<f64> {
    catch_panic(|| Ok(quality_mean(&components)))
}

#[pyfunction]
#[pyo3(name = "noise_metadata_mismatches")]
pub(crate) fn py_noise_metadata_mismatches(
    noise: Option<&Bound<'_, PyAny>>,
    speech: Option<&Bound<'_, PyAny>>,
    sample_rate: i64,
) -> PyResult<(Vec<String>, Option<f64>)> {
    catch_panic(|| {
        let nm = parse_capture_metadata(noise)?;
        let sm = parse_capture_metadata(speech)?;
        Ok(metadata_mismatches(&nm, &sm, sample_rate))
    })
}

#[pyfunction]
#[pyo3(name = "noise_db_rms")]
pub(crate) fn py_noise_db_rms(audio: &Bound<'_, PyAny>) -> PyResult<f64> {
    catch_panic(|| {
        let (_shape, samples) = py_buffer::flattened_f64(audio)?;
        Ok(db_rms(&samples))
    })
}

#[pyfunction]
#[pyo3(name = "noise_db_peak")]
pub(crate) fn py_noise_db_peak(audio: &Bound<'_, PyAny>) -> PyResult<f64> {
    catch_panic(|| {
        let (_shape, samples) = py_buffer::flattened_f64(audio)?;
        Ok(db_peak(&samples))
    })
}

#[pyfunction]
#[pyo3(
    name = "analyze_noise_reference",
    signature = (
        noise_audio,
        speech_audio,
        sample_rate,
        *,
        noise_metadata=None,
        speech_metadata=None,
        noise_vad_probabilities=None,
        speech_vad_probabilities=None,
    )
)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn py_analyze_noise_reference<'py>(
    py: Python<'py>,
    noise_audio: &Bound<'py, PyAny>,
    speech_audio: Option<&Bound<'py, PyAny>>,
    sample_rate: i64,
    noise_metadata: Option<&Bound<'py, PyAny>>,
    speech_metadata: Option<&Bound<'py, PyAny>>,
    noise_vad_probabilities: Option<&Bound<'py, PyAny>>,
    speech_vad_probabilities: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    catch_panic(|| {
        if sample_rate <= 0 {
            return Err(PyValueError::new_err("sample_rate must be positive"));
        }
        let (_ns, noise_vec) = py_buffer::flattened_f64(noise_audio)?;
        let speech_vec = match speech_audio {
            Some(obj) if !obj.is_none() => Some(py_buffer::flattened_f64(obj)?.1),
            _ => None,
        };
        let nm = parse_capture_metadata(noise_metadata)?;
        let sm = parse_capture_metadata(speech_metadata)?;
        let n_vad = match noise_vad_probabilities {
            Some(obj) if !obj.is_none() => {
                Some(py_buffer::vec_f64_1d(obj, "noise_vad_probabilities")?)
            }
            _ => None,
        };
        let s_vad = match speech_vad_probabilities {
            Some(obj) if !obj.is_none() => {
                Some(py_buffer::vec_f64_1d(obj, "speech_vad_probabilities")?)
            }
            _ => None,
        };

        let res = py
            .detach(|| {
                analyze_noise_reference(
                    &noise_vec,
                    speech_vec.as_deref(),
                    sample_rate,
                    &nm,
                    &sm,
                    n_vad.as_deref(),
                    s_vad.as_deref(),
                )
            })
            .map_err(PyValueError::new_err)?;

        let metrics = PyDict::new(py);
        metrics.set_item("duration_s", res.metrics.duration_s)?;
        metrics.set_item("finite_fraction", res.metrics.finite_fraction)?;
        metrics.set_item("noise_rms_db", res.metrics.noise_rms_db)?;
        metrics.set_item(
            "conservative_noise_rms_db",
            res.metrics.conservative_noise_rms_db,
        )?;
        metrics.set_item("noise_peak_db", res.metrics.noise_peak_db)?;
        metrics.set_item("crest_factor_db", res.metrics.crest_factor_db)?;
        metrics.set_item("clipped_fraction", res.metrics.clipped_fraction)?;
        metrics.set_item("zero_fraction", res.metrics.zero_fraction)?;
        metrics.set_item("rms_spread_db", res.metrics.rms_spread_db)?;
        metrics.set_item("octave_stability_db", res.metrics.octave_stability_db)?;
        metrics.set_item("spectral_flux_db", res.metrics.spectral_flux_db)?;
        metrics.set_item(
            "vad_contamination_ratio",
            res.metrics.vad_contamination_ratio,
        )?;
        metrics.set_item("vad_contamination_p90", res.metrics.vad_contamination_p90)?;
        metrics.set_item("capture_age_s", res.metrics.capture_age_s)?;
        metrics.set_item(
            "identity_metadata_available",
            res.metrics.identity_metadata_available,
        )?;
        metrics.set_item(
            "in_capture_noise_frame_count",
            res.metrics.in_capture_noise_frame_count,
        )?;
        metrics.set_item(
            "in_capture_level_delta_db",
            res.metrics.in_capture_level_delta_db,
        )?;
        metrics.set_item(
            "spectral_shape_distance_db",
            res.metrics.spectral_shape_distance_db,
        )?;

        let components = PyList::empty(py);
        for &(score, weight) in &res.quality_components {
            components.append(PyTuple::new(py, [score, weight])?)?;
        }

        let out = PyDict::new(py);
        out.set_item("status", res.status)?;
        out.set_item("quality_score", res.quality_score)?;
        out.set_item("usable", res.usable)?;
        out.set_item("conservative", res.conservative)?;
        out.set_item("reasons", res.reasons)?;
        out.set_item("guidance", res.guidance)?;
        out.set_item("metrics", metrics)?;
        out.set_item(
            "frequencies",
            py_buffer::to_py_f64_array(py, &res.frequencies)?,
        )?;
        out.set_item(
            "explicit_spectrum_db",
            py_buffer::to_py_f64_array(py, &res.explicit_spectrum_db)?,
        )?;
        out.set_item(
            "conservative_spectrum_db",
            py_buffer::to_py_f64_array(py, &res.conservative_spectrum_db)?,
        )?;
        out.set_item(
            "in_capture_spectrum_db",
            res.in_capture_spectrum_db
                .map(|v| py_buffer::to_py_f64_array(py, &v))
                .transpose()?,
        )?;
        out.set_item("conservative_noise_rms_db", res.conservative_noise_rms_db)?;
        out.set_item("must_recapture", res.must_recapture)?;
        out.set_item("quality_components", components)?;
        Ok(out)
    })
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(py_capture_is_silent, m)?)?;
    m.add_function(wrap_pyfunction!(py_noise_frame_analysis, m)?)?;
    m.add_function(wrap_pyfunction!(py_noise_interpolate_vad, m)?)?;
    m.add_function(wrap_pyfunction!(py_noise_quality_mean, m)?)?;
    m.add_function(wrap_pyfunction!(py_noise_metadata_mismatches, m)?)?;
    m.add_function(wrap_pyfunction!(py_noise_db_rms, m)?)?;
    m.add_function(wrap_pyfunction!(py_noise_db_peak, m)?)?;
    m.add_function(wrap_pyfunction!(py_analyze_noise_reference, m)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::PI;

    #[test]
    fn capture_is_silent_threshold_and_nonfinite() {
        let silent_val = 10.0_f64.powf(-95.5 / 20.0);
        let audible_val = 10.0_f64.powf(-94.5 / 20.0);
        assert!(capture_is_silent(&vec![silent_val; 1000]));
        assert!(!capture_is_silent(&vec![audible_val; 1000]));
        assert!(capture_is_silent(&[]));
        assert!(capture_is_silent(&vec![f64::NAN; 100]));
        assert!(capture_is_silent(&vec![f64::INFINITY; 100]));
    }

    #[test]
    fn quality_mean_behavior() {
        assert!((quality_mean(&[(0.25, 1.0), (1.0, 1.0)]) - 0.5).abs() < 1e-12);
        assert!((quality_mean(&[(0.0, 1.0)]) - 0.02).abs() < 1e-12);
        assert!((quality_mean(&[(-3.0, 1.0)]) - 0.02).abs() < 1e-12);
        assert_eq!(quality_mean(&[]), 0.0);
        assert_eq!(quality_mean(&[(0.5, -1.0), (0.5, 0.0)]), 0.0);
        assert!((quality_mean(&[(0.5, 1.0), (0.1, -5.0)]) - 0.5).abs() < 1e-12);
    }

    #[test]
    fn short_and_silent_noise_reference_verdicts() {
        let empty = CaptureMetadata::default();
        let short = analyze_noise_reference(&[0.0; 1000], None, 48_000, &empty, &empty, None, None)
            .unwrap();
        assert_eq!(short.status, "invalid");
        assert!(short.must_recapture);
        assert!(!short.reasons.iter().any(|r| r == SILENT_REFERENCE_REASON));

        let zeros = vec![0.0; 48_000 * 3];
        let silent =
            analyze_noise_reference(&zeros, None, 48_000, &empty, &empty, None, None).unwrap();
        assert_eq!(silent.status, "questionable");
        assert!(silent.usable);
        assert!(!silent.must_recapture);
        assert_eq!(silent.reasons, vec![SILENT_REFERENCE_REASON.to_string()]);
    }

    #[test]
    fn metadata_mismatches_flags_device_rate_and_timestamp() {
        let noise = CaptureMetadata {
            captured_at_unix_s: Some(1000.0),
            input_device: Some("Mic A".to_string()),
            sample_rate: Some(44_100),
            channel_mode: Some("left".to_string()),
            channel_count: Some(1),
        };
        let speech = CaptureMetadata {
            captured_at_unix_s: Some(500.0),
            input_device: Some("Mic B".to_string()),
            sample_rate: Some(48_000),
            channel_mode: Some("right".to_string()),
            channel_count: Some(2),
        };
        let (reasons, age) = metadata_mismatches(&noise, &speech, 48_000);
        assert!(age.is_none());
        assert!(reasons.iter().any(|r| r.contains("input device changed")));
        assert!(reasons.iter().any(|r| r.contains("channel mode changed")));
        assert!(reasons.iter().any(|r| r.contains("channel count changed")));
        assert!(reasons
            .iter()
            .any(|r| r.contains("noise capture sample rate")));
        assert!(reasons.iter().any(|r| r.contains("sample rate changed")));
        assert!(reasons.iter().any(|r| r.contains("timestamp is after")));
    }

    #[test]
    fn frame_analysis_single_window_has_zero_flux_and_stability() {
        let fs = 48_000;
        let frame_size = (fs as f64 * 0.2) as usize;
        let signal: Vec<f64> = (0..frame_size)
            .map(|i| 0.01 * (2.0 * PI * 1000.0 * i as f64 / fs as f64).sin())
            .collect();
        let fa = frame_analysis(&signal, fs, Some(frame_size), false).unwrap();
        assert_eq!(fa.spectra_rows, 1);
        assert_eq!(fa.spectral_flux_db, 0.0);
        assert_eq!(fa.octave_stability_db, 0.0);
        assert_eq!(fa.band_cols, OCTAVE_CENTERS_HZ.len());
    }
}
