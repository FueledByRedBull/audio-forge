"""Audio spectrum analysis for Auto-EQ and Voice Setup.

Uses Welch/Hamming spectra for voice measurements and smoothing.
"""
from dataclasses import dataclass
from functools import lru_cache
import math
from typing import NamedTuple

import numpy as np

from .signal_processing import (
    find_peaks_distance_prominence,
    log_freq_quadrature_weights,
    snr_reliability_weight,
    welch_hamming_density,
)
from .vad import VAD_SPEECH_EVIDENCE_THRESHOLD, VAD_STRONG_SPEECH_THRESHOLD

VOICE_FRAME_RMS_GATE_DB = -48.0
VOICE_FRAME_FLOOR_PERCENTILE = 20.0
VOICE_FRAME_PEAK_PERCENTILE = 95.0
VOICE_FRAME_GATE_FRACTION = 0.60
VOICE_FRAME_MIN_SPREAD_DB = 6.0
MIN_VOICED_FRAME_RATIO = 0.15
MIN_VOICED_FRAMES = 3
SILERO_WINDOW_SAMPLES = 512
SILERO_SAMPLE_RATE = 16_000
UNCERTAINTY_BLOCK_FRAMES = 3
UNCERTAINTY_SCALE_DB = 2.5
PHONETIC_COVERAGE_TARGET_BLOCKS = 12


@dataclass(frozen=True, slots=True)
class VoiceSpectrumResult:
    """Rich internal spectrum result used by Auto-EQ solving."""

    freqs: np.ndarray
    median_spectrum_db: np.ndarray
    window_spectra_db: np.ndarray
    voiced_window_ratio: float
    snr_db: float
    spectral_repeatability: np.ndarray
    spectral_tilt_db_per_octave: float
    residual_confidence: float
    used_single_spectrum_fallback: bool
    measurement_coverage: float = 1.0
    outlier_rejection_ratio: float = 0.0
    vad_probability_used: bool = False
    vad_active_window_ratio: float = 0.0
    spectral_snr_db: np.ndarray | None = None
    noise_spectrum_db: np.ndarray | None = None
    noise_reference_source: str = "unavailable"
    measurement_uncertainty_db: np.ndarray | None = None
    phonetic_coverage: float = 0.0
    effective_measurement_blocks: float = 0.0


def _select_voiced_samples(audio: np.ndarray, frame_size: int, hop_size: int) -> np.ndarray:
    if len(audio) < frame_size:
        return audio

    starts = np.arange(0, len(audio) - frame_size + 1, hop_size, dtype=int)
    if starts.size == 0:
        return audio

    frames = np.lib.stride_tricks.sliding_window_view(audio, frame_size)[::hop_size]
    frame_power = np.mean(frames * frames, axis=1)
    frame_rms_db = 10.0 * np.log10(frame_power + 1e-12)

    floor_db = float(np.percentile(frame_rms_db, VOICE_FRAME_FLOOR_PERCENTILE))
    peak_db = float(np.percentile(frame_rms_db, VOICE_FRAME_PEAK_PERCENTILE))
    spread_db = peak_db - floor_db
    if spread_db < VOICE_FRAME_MIN_SPREAD_DB:
        return audio

    gate_db = max(
        VOICE_FRAME_RMS_GATE_DB,
        floor_db + VOICE_FRAME_GATE_FRACTION * spread_db,
    )
    voiced_mask = frame_rms_db >= gate_db
    voiced_count = int(np.sum(voiced_mask))

    if voiced_count < MIN_VOICED_FRAMES:
        return audio
    if voiced_count / starts.size < MIN_VOICED_FRAME_RATIO:
        return audio

    sample_mask = np.zeros(len(audio), dtype=bool)
    for start, keep in zip(starts, voiced_mask):
        if keep:
            sample_mask[start:start + frame_size] = True

    voiced = audio[sample_mask]
    if len(voiced) < frame_size:
        return audio
    return voiced


def default_nperseg(sample_rate: float) -> int:
    """Power-of-two FFT length targeting ~85.3 ms (4096 at 48 kHz, 8192 at 96 kHz)."""
    return max(512, 1 << round(math.log2(0.0853 * max(float(sample_rate), 1.0))))


def compute_voice_spectrum(audio, fs=48000, nperseg=None):
    """
    Compute voice spectrum with optimal Hamming windowing.

    Uses Welch's method with Hamming window for stable spectral estimation.
    Optimized for voice analysis with ~85 ms FFT (4096 at 48kHz, 8192 at 96kHz).

    Args:
        audio: Input audio samples (float32 NumPy array)
        fs: Sample rate in Hz (default: 48000)
        nperseg: FFT segment size (default: scaled from sample rate)

    Returns:
        freqs: Frequency array in Hz (same length as spectrum_db)
        spectrum_db: Power spectrum in dB (relative, full-scale = 0 dB)

    Example:
        >>> audio = np.random.randn(48000)  # 1 second at 48kHz
        >>> freqs, spectrum_db = compute_voice_spectrum(audio)
        >>> print(f"Frequency range: {freqs[0]:.1f} - {freqs[-1]:.1f} Hz")
        >>> print(f"Spectrum range: {spectrum_db.min():.1f} to {spectrum_db.max():.1f} dB")
    """
    if nperseg is None:
        nperseg = default_nperseg(fs)
    # Validate input
    if len(audio) < nperseg:
        raise ValueError(
            f"Audio too short for FFT: need {nperseg} samples, "
            f"got {len(audio)} ({len(audio)/fs:.2f} seconds)"
        )

    audio = np.asarray(audio, dtype=float)
    hop = max(1, nperseg // 2)
    voiced_audio = _select_voiced_samples(audio, nperseg, hop)
    if len(voiced_audio) >= nperseg:
        audio_for_fft = voiced_audio
    else:
        audio_for_fft = audio

    # Hamming window for voice analysis
    # Optimal trade-off between frequency resolution and sidelobe suppression
    # Welch's method for stable spectral estimate
    # Averages multiple FFTs with 50% overlap to reduce variance
    freqs, psd = welch_hamming_density(
        audio_for_fft, fs, nperseg, nperseg // 2
    )

    # Convert power spectral density to dB
    # Add small noise floor to avoid log(0) = -infinity
    spectrum_db = 10 * np.log10(psd + 1e-12)

    return freqs, spectrum_db


def _frame_rms_db(frames: np.ndarray) -> np.ndarray:
    frame_power = np.mean(frames * frames, axis=1)
    return 10.0 * np.log10(frame_power + 1e-12)


def _interpolate_vad_probabilities(
    vad_probabilities: np.ndarray | None,
    frame_starts: np.ndarray,
    frame_size: int,
    sample_rate: int,
) -> np.ndarray | None:
    """Map 32 ms Silero posteriors onto arbitrary analysis-frame centres."""
    if vad_probabilities is None:
        return None
    probabilities = np.asarray(vad_probabilities, dtype=float).reshape(-1)
    if probabilities.size == 0 or frame_starts.size == 0 or sample_rate <= 0:
        return None

    # Not rounded to whole samples: at 44.1 kHz a window is 1411.2 samples.
    vad_window_samples = sample_rate * SILERO_WINDOW_SAMPLES / SILERO_SAMPLE_RATE
    analysis_centres = frame_starts.astype(float) + frame_size * 0.5
    vad_centres = (np.arange(probabilities.size, dtype=float) + 0.5) * vad_window_samples
    return np.interp(
        analysis_centres,
        vad_centres,
        np.clip(probabilities, 0.0, 1.0),
        left=float(np.clip(probabilities[0], 0.0, 1.0)),
        right=float(np.clip(probabilities[-1], 0.0, 1.0)),
    )


def _voiced_frame_mask(
    frame_rms_db: np.ndarray,
    *,
    vad_probabilities: np.ndarray | None = None,
    frame_starts: np.ndarray | None = None,
    frame_size: int | None = None,
    sample_rate: int = 48_000,
) -> np.ndarray:
    floor_db = float(np.percentile(frame_rms_db, VOICE_FRAME_FLOOR_PERCENTILE))
    peak_db = float(np.percentile(frame_rms_db, VOICE_FRAME_PEAK_PERCENTILE))
    spread_db = peak_db - floor_db
    gate_db = max(
        VOICE_FRAME_RMS_GATE_DB,
        floor_db
        + VOICE_FRAME_GATE_FRACTION
        * max(spread_db, VOICE_FRAME_MIN_SPREAD_DB),
    )
    energy_mask = (
        np.ones_like(frame_rms_db, dtype=bool)
        if spread_db < VOICE_FRAME_MIN_SPREAD_DB
        else frame_rms_db >= gate_db
    )
    if vad_probabilities is None or frame_starts is None or frame_size is None:
        return energy_mask

    posterior = _interpolate_vad_probabilities(
        vad_probabilities,
        frame_starts,
        frame_size,
        sample_rate,
    )
    if posterior is None or posterior.shape != frame_rms_db.shape:
        return energy_mask

    # Use the posterior as speech evidence, but retain an energy floor to stop
    # a neural false positive from turning a noise-only window into an EQ
    # measurement. Strong posterior evidence can admit quiet speech below the
    # ordinary energy gate.
    supported_energy = frame_rms_db >= max(
        VOICE_FRAME_RMS_GATE_DB,
        floor_db + 0.25 * max(spread_db, VOICE_FRAME_MIN_SPREAD_DB),
    )
    posterior_mask = (posterior >= VAD_SPEECH_EVIDENCE_THRESHOLD) & supported_energy
    strong_posterior_mask = posterior >= VAD_STRONG_SPEECH_THRESHOLD
    combined = posterior_mask | strong_posterior_mask
    if int(np.count_nonzero(combined)) >= MIN_VOICED_FRAMES:
        return combined
    return energy_mask


def _robust_median_spectrum(
    freqs: np.ndarray,
    spectra_db: np.ndarray,
) -> tuple[np.ndarray, float]:
    """Aggregate window spectra after rejecting shape outliers.

    Level differences between phrases should not make a loud phrase dominate
    the microphone-shape estimate. We therefore normalize each window over
    the voice band, compute a median shape, reject windows whose RMS shape
    error is a robust-MAD outlier, then restore the median
    level of the retained windows.
    """
    if spectra_db.shape[0] < 3:
        return np.median(spectra_db, axis=0), 1.0

    voice_mask = (freqs >= 100.0) & (freqs <= 8000.0)
    if not np.any(voice_mask):
        voice_mask = np.ones(freqs.shape, dtype=bool)
    levels = np.median(spectra_db[:, voice_mask], axis=1)
    normalized = spectra_db - levels[:, np.newaxis]
    centre = np.median(normalized, axis=0)
    shape_error = normalized[:, voice_mask] - centre[voice_mask]
    # A frequency-wise median would hide a narrow but severe resonance because
    # most bins remain unchanged. Log-frequency weighted RMS error preserves that
    # diagnostic signal uniformly per octave while the MAD cutoff remains robust.
    quad_weights = log_freq_quadrature_weights(freqs[voice_mask])
    distances = np.sqrt(np.sum(quad_weights[np.newaxis, :] * np.square(shape_error), axis=1))
    median_distance = float(np.median(distances))
    mad = float(np.median(np.abs(distances - median_distance)))
    sigma = 1.4826 * mad
    cutoff = median_distance + 4.0 * max(sigma, 0.25)
    inliers = distances <= cutoff

    minimum_inliers = max(3, int(np.ceil(spectra_db.shape[0] * 0.50)))
    if int(np.count_nonzero(inliers)) < minimum_inliers:
        closest = np.argsort(distances)[:minimum_inliers]
        inliers = np.zeros(spectra_db.shape[0], dtype=bool)
        inliers[closest] = True

    robust_shape = np.median(normalized[inliers], axis=0)
    robust_level = float(np.median(levels[inliers]))
    coverage = float(np.count_nonzero(inliers) / max(1, spectra_db.shape[0]))
    return robust_shape + robust_level, coverage


@lru_cache(maxsize=8)
def _hamming_window(size: int) -> tuple[np.ndarray, float]:
    window = np.hamming(size)
    window.flags.writeable = False
    return window, max(float(np.sum(window * window)), 1e-12)


def _window_spectrum_db(frame: np.ndarray, fs: int) -> tuple[np.ndarray, np.ndarray]:
    frame = np.asarray(frame, dtype=float)
    frame = frame - float(np.mean(frame))
    window, window_energy = _hamming_window(frame.size)
    windowed = frame * window
    psd = np.square(np.abs(np.fft.rfft(windowed))) / window_energy
    freqs = np.fft.rfftfreq(frame.size, d=1.0 / fs)
    return freqs, 10.0 * np.log10(psd + 1e-12)


def _frame_spectra_db(
    frames: np.ndarray,
    fs: int,
) -> tuple[np.ndarray, np.ndarray] | None:
    if frames.ndim != 2 or frames.shape[0] == 0:
        return None
    spectra: list[np.ndarray] = []
    freqs: np.ndarray | None = None
    for frame in frames:
        local_freqs, spectrum_db = _window_spectrum_db(frame, fs)
        if freqs is None:
            freqs = local_freqs
        spectra.append(spectrum_db)
    assert freqs is not None
    return freqs, np.asarray(spectra, dtype=float)


def _median_frame_spectrum_db(
    frames: np.ndarray,
    fs: int,
) -> tuple[np.ndarray, np.ndarray] | None:
    frame_spectra = _frame_spectra_db(frames, fs)
    if frame_spectra is None:
        return None
    freqs, spectra = frame_spectra
    return freqs, np.median(spectra, axis=0)


def _audio_reference_spectrum_db(
    audio: np.ndarray,
    fs: int,
    nperseg: int,
) -> tuple[np.ndarray, np.ndarray] | None:
    signal_arr = np.asarray(audio, dtype=float).reshape(-1)
    if signal_arr.size < nperseg:
        return None
    hop = max(1, nperseg // 2)
    frames = np.lib.stride_tricks.sliding_window_view(signal_arr, nperseg)[::hop]
    return _median_frame_spectrum_db(frames, fs)


def _spectral_snr_db(
    speech_spectrum_db: np.ndarray,
    noise_spectrum_db: np.ndarray,
) -> np.ndarray:
    """Return per-bin signal-to-noise ratio from matched total/noise spectra."""
    total_power = np.power(10.0, np.asarray(speech_spectrum_db, dtype=float) / 10.0)
    noise_power = np.power(10.0, np.asarray(noise_spectrum_db, dtype=float) / 10.0)
    noise_power = np.maximum(noise_power, 1e-18)
    signal_power = np.maximum(total_power - noise_power, noise_power * 1e-6)
    return 10.0 * np.log10(signal_power / noise_power)


def _estimate_snr_from_spectrum(
    freqs: np.ndarray,
    spectrum_db: np.ndarray,
    noise_spectrum_db: np.ndarray | None = None,
) -> float:
    """Return integrated voice-band SNR when a matched noise reference exists."""
    if noise_spectrum_db is None:
        return 0.0
    voice_mask = (freqs >= 80.0) & (freqs <= 8000.0)
    if not np.any(voice_mask):
        voice_mask = np.ones_like(freqs, dtype=bool)
    if not np.any(voice_mask):
        return 0.0
    total_power = np.power(10.0, np.asarray(spectrum_db, dtype=float)[voice_mask] / 10.0)
    noise_power = np.power(
        10.0,
        np.asarray(noise_spectrum_db, dtype=float)[voice_mask] / 10.0,
    )
    noise_sum = max(float(np.sum(noise_power)), 1e-18)
    signal_sum = max(float(np.sum(total_power - noise_power)), noise_sum * 1e-6)
    return float(10.0 * np.log10(signal_sum / noise_sum))


def _estimate_tilt_db_per_octave(freqs: np.ndarray, spectrum_db: np.ndarray) -> float:
    mask = (freqs >= 100.0) & (freqs <= 8000.0)
    if np.count_nonzero(mask) < 2:
        return 0.0
    x = np.log2(freqs[mask])
    y = spectrum_db[mask]
    x_center = x - float(np.mean(x))
    denom = float(np.sum(x_center * x_center))
    if denom <= 0.0:
        return 0.0
    return float(np.dot(x_center, y - float(np.mean(y))) / denom)


def _coarse_phonetic_coverage(
    freqs: np.ndarray,
    normalized_spectra_db: np.ndarray,
) -> float:
    """Estimate whether the take spans useful broad speech shapes.

    This is intentionally separate from estimator uncertainty. A homogeneous
    utterance can be measured precisely while still being unrepresentative of
    the speaker's broader phonetic distribution.
    """
    bands = (
        (100.0, 350.0, 3.0),
        (350.0, 1000.0, 4.0),
        (1000.0, 2500.0, 5.0),
        (2500.0, 4500.0, 6.0),
        (4500.0, 8000.0, 7.0),
    )
    diversity_scores: list[float] = []
    for low_hz, high_hz, target_spread_db in bands:
        mask = (freqs >= low_hz) & (freqs < high_hz)
        if not np.any(mask):
            continue
        band_level = np.median(normalized_spectra_db[:, mask], axis=1)
        spread_db = float(np.percentile(band_level, 90.0) - np.percentile(band_level, 10.0))
        diversity_scores.append(float(np.clip(spread_db / target_spread_db, 0.0, 1.0)))
    if not diversity_scores:
        return 0.0
    return float(np.mean(diversity_scores))


def _effective_block_count(block_spectra_db: np.ndarray) -> float:
    block_count = int(block_spectra_db.shape[0])
    if block_count <= 1:
        return float(block_count)
    centered = block_spectra_db - np.median(block_spectra_db, axis=0, keepdims=True)
    left = centered[:-1].reshape(-1)
    right = centered[1:].reshape(-1)
    denominator = float(np.linalg.norm(left) * np.linalg.norm(right))
    if denominator <= 1e-12:
        lag_one = 0.95
    else:
        lag_one = float(np.clip(np.dot(left, right) / denominator, 0.0, 0.95))
    effective = block_count * (1.0 - lag_one) / (1.0 + lag_one)
    return float(np.clip(effective, 1.0, float(block_count)))


def _measurement_reliability(
    freqs: np.ndarray,
    spectra_db: np.ndarray,
    frame_starts: np.ndarray,
    frame_size: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    """Return uncertainty-derived reliability without treating phonetics as noise."""
    smoothed = _smooth_perceptual_rows(
        np.asarray(freqs, dtype=float),
        np.asarray(spectra_db, dtype=float),
        "balanced",
    )
    voice_mask = (freqs >= 100.0) & (freqs <= 8000.0)
    if np.any(voice_mask):
        per_window_level = np.mean(smoothed[:, voice_mask], axis=1, keepdims=True)
    else:
        per_window_level = np.mean(smoothed, axis=1, keepdims=True)

    normalized = smoothed - per_window_level

    # Greedily retain non-overlapping analysis windows. The production windows
    # overlap by 50%, so raw window count is not a valid independent N.
    independent_indices: list[int] = []
    next_start = -1
    for index, start in enumerate(np.asarray(frame_starts, dtype=int)):
        if int(start) >= next_start:
            independent_indices.append(index)
            next_start = int(start) + int(frame_size)
    independent = normalized[np.asarray(independent_indices, dtype=int)]

    block_rows: list[np.ndarray] = []
    for start in range(0, independent.shape[0], UNCERTAINTY_BLOCK_FRAMES):
        block = independent[start:start + UNCERTAINTY_BLOCK_FRAMES]
        if block.shape[0] == UNCERTAINTY_BLOCK_FRAMES:
            block_rows.append(np.median(block, axis=0))
    if not block_rows and independent.shape[0] > 0:
        block_rows.append(np.median(independent, axis=0))
    blocks = np.asarray(block_rows, dtype=float)
    effective_blocks = _effective_block_count(blocks)

    if blocks.shape[0] < 2:
        uncertainty_db = np.full(freqs.shape, np.inf, dtype=float)
        reliability = np.zeros(freqs.shape, dtype=float)
    else:
        centre = np.median(blocks, axis=0)
        robust_sigma = 1.4826 * np.median(np.abs(blocks - centre), axis=0)
        # 1.253 is the asymptotic normal-distribution standard-error factor for
        # a sample median. A small resolution floor prevents exact duplicated
        # blocks from manufacturing perfect certainty.
        uncertainty_db = (
            1.253 * robust_sigma + 0.35
        ) / np.sqrt(max(effective_blocks, 1.0))
        reliability = np.exp(-np.square(uncertainty_db / UNCERTAINTY_SCALE_DB))

    phonetic_diversity = _coarse_phonetic_coverage(freqs, independent)
    duration_coverage = float(
        np.clip(
            effective_blocks / PHONETIC_COVERAGE_TARGET_BLOCKS,
            0.0,
            1.0,
        )
    )
    phonetic_coverage = float(np.sqrt(phonetic_diversity * duration_coverage))
    return (
        np.clip(reliability, 0.0, 1.0),
        smoothed,
        uncertainty_db,
        phonetic_coverage,
        effective_blocks,
    )


def analyze_voice_spectrum(
    audio,
    fs=48000,
    nperseg=None,
    *,
    vad_probabilities: np.ndarray | None = None,
    noise_audio: np.ndarray | None = None,
    noise_spectrum_override: tuple[np.ndarray, np.ndarray] | None = None,
    noise_reference_source_override: str | None = None,
) -> VoiceSpectrumResult:
    """Analyze speech windows and return a robust repeatability-aware spectrum.

    ``vad_probabilities`` contains one posterior per Silero model window. When
    supplied, the energy mask and neural posterior are fused at analysis-frame
    centres. ``noise_audio`` is an optional room-noise capture used as the
    authoritative frequency-dependent SNR reference. A prevalidated
    ``noise_spectrum_override`` takes precedence so callers can use a
    conservative fusion of explicit room tone and credible in-capture quiet
    frames. Without either reference, sufficiently quiet non-speech frames
    from this capture are used; otherwise SNR remains explicitly unavailable.
    """
    if nperseg is None:
        nperseg = default_nperseg(fs)
    if len(audio) < nperseg:
        raise ValueError(
            f"Audio too short for FFT: need {nperseg} samples, "
            f"got {len(audio)} ({len(audio)/fs:.2f} seconds)"
        )

    audio_arr = np.asarray(audio, dtype=float)
    hop = max(1, nperseg // 2)
    frames = np.lib.stride_tricks.sliding_window_view(audio_arr, nperseg)[::hop]
    frame_rms = _frame_rms_db(frames)
    frame_starts = np.arange(frames.shape[0], dtype=int) * hop
    frame_vad_probabilities = _interpolate_vad_probabilities(
        vad_probabilities,
        frame_starts,
        nperseg,
        fs,
    )
    voiced_mask = _voiced_frame_mask(
        frame_rms,
        vad_probabilities=vad_probabilities,
        frame_starts=frame_starts,
        frame_size=nperseg,
        sample_rate=fs,
    )
    voiced_ratio = float(np.mean(voiced_mask)) if voiced_mask.size else 0.0
    voiced_frames = frames[voiced_mask]
    vad_active_ratio = (
        float(np.mean(frame_vad_probabilities >= VAD_SPEECH_EVIDENCE_THRESHOLD))
        if frame_vad_probabilities is not None
        else 0.0
    )
    vad_used = frame_vad_probabilities is not None
    voiced_spectra = _frame_spectra_db(voiced_frames, fs)
    speech_reference = (
        None
        if voiced_spectra is None
        else (voiced_spectra[0], np.median(voiced_spectra[1], axis=0))
    )
    noise_reference: tuple[np.ndarray, np.ndarray] | None = None
    noise_reference_source = "unavailable"
    if noise_spectrum_override is not None:
        override_freqs = np.asarray(noise_spectrum_override[0], dtype=float)
        override_spectrum = np.asarray(noise_spectrum_override[1], dtype=float)
        if (
            override_freqs.ndim == 1
            and override_spectrum.shape == override_freqs.shape
            and override_freqs.size >= 2
            and np.all(np.isfinite(override_freqs))
            and np.all(np.isfinite(override_spectrum))
        ):
            noise_reference = (override_freqs, override_spectrum)
            noise_reference_source = (
                str(noise_reference_source_override)
                if noise_reference_source_override
                else "validated_conservative"
            )
    if noise_reference is None and noise_audio is not None:
        noise_reference = _audio_reference_spectrum_db(
            np.asarray(noise_audio, dtype=float),
            fs,
            nperseg,
        )
        if noise_reference is not None:
            noise_reference_source = "explicit_capture"
    if noise_reference is None:
        unvoiced_frames = frames[~voiced_mask]
        if unvoiced_frames.shape[0] >= MIN_VOICED_FRAMES and voiced_frames.shape[0] > 0:
            voiced_level = float(np.median(frame_rms[voiced_mask]))
            unvoiced_level = float(np.median(frame_rms[~voiced_mask]))
            if voiced_level - unvoiced_level >= 3.0:
                noise_reference = _median_frame_spectrum_db(unvoiced_frames, fs)
                if noise_reference is not None:
                    noise_reference_source = "in_capture_non_speech"

    noise_spectrum_db: np.ndarray | None = None
    spectral_snr_db: np.ndarray | None = None
    reference_speech_db: np.ndarray | None = None
    reference_freqs: np.ndarray | None = None
    if speech_reference is not None:
        reference_freqs, reference_speech_db = speech_reference
    if noise_reference is not None and reference_freqs is not None and reference_speech_db is not None:
        noise_freqs, raw_noise_spectrum = noise_reference
        noise_spectrum_db = np.interp(
            reference_freqs,
            noise_freqs,
            raw_noise_spectrum,
            left=float(raw_noise_spectrum[0]),
            right=float(raw_noise_spectrum[-1]),
        )
        spectral_snr_db = _spectral_snr_db(reference_speech_db, noise_spectrum_db)

    if voiced_frames.shape[0] < MIN_VOICED_FRAMES or voiced_ratio < MIN_VOICED_FRAME_RATIO:
        freqs, spectrum_db = compute_voice_spectrum(audio_arr, fs, nperseg)
        aligned_noise_spectrum: np.ndarray | None = None
        aligned_speech_spectrum: np.ndarray | None = None
        aligned_spectral_snr: np.ndarray | None = None
        if (
            reference_freqs is not None
            and reference_speech_db is not None
            and noise_spectrum_db is not None
        ):
            aligned_noise_spectrum = np.interp(freqs, reference_freqs, noise_spectrum_db)
            aligned_speech_spectrum = np.interp(freqs, reference_freqs, reference_speech_db)
            aligned_spectral_snr = _spectral_snr_db(
                aligned_speech_spectrum,
                aligned_noise_spectrum,
            )
        repeatability = np.zeros_like(freqs, dtype=float)
        return VoiceSpectrumResult(
            freqs=freqs,
            median_spectrum_db=spectrum_db,
            window_spectra_db=np.asarray([spectrum_db], dtype=float),
            voiced_window_ratio=max(voiced_ratio, 1.0 / max(1, frames.shape[0])),
            snr_db=_estimate_snr_from_spectrum(
                freqs,
                aligned_speech_spectrum
                if aligned_speech_spectrum is not None
                else spectrum_db,
                aligned_noise_spectrum,
            ),
            spectral_repeatability=repeatability,
            spectral_tilt_db_per_octave=_estimate_tilt_db_per_octave(freqs, spectrum_db),
            residual_confidence=0.0,
            used_single_spectrum_fallback=True,
            measurement_coverage=0.45,
            outlier_rejection_ratio=0.0,
            vad_probability_used=vad_used,
            vad_active_window_ratio=vad_active_ratio,
            spectral_snr_db=aligned_spectral_snr,
            noise_spectrum_db=aligned_noise_spectrum,
            noise_reference_source=noise_reference_source,
            measurement_uncertainty_db=np.full_like(freqs, np.inf, dtype=float),
            phonetic_coverage=0.0,
            effective_measurement_blocks=0.0,
        )

    assert voiced_spectra is not None
    freqs, spectra_arr = voiced_spectra
    (
        repeatability,
        smoothed_spectra,
        uncertainty_db,
        phonetic_coverage,
        effective_blocks,
    ) = _measurement_reliability(
        freqs,
        spectra_arr,
        frame_starts[voiced_mask],
        nperseg,
    )
    median_spectrum, inlier_ratio = _robust_median_spectrum(freqs, smoothed_spectra)
    snr_speech_spectrum = median_spectrum
    if (
        noise_spectrum_db is not None
        and reference_freqs is not None
        and reference_speech_db is not None
    ):
        noise_spectrum_db = np.interp(freqs, reference_freqs, noise_spectrum_db)
        aligned_speech_spectrum = np.interp(
            freqs,
            reference_freqs,
            reference_speech_db,
        )
        snr_speech_spectrum = aligned_speech_spectrum
        spectral_snr_db = _spectral_snr_db(
            aligned_speech_spectrum,
            noise_spectrum_db,
        )
    snr_db = _estimate_snr_from_spectrum(
        freqs,
        snr_speech_spectrum,
        noise_spectrum_db,
    )
    snr_confidence = (
        float(snr_reliability_weight(snr_db))
        if noise_spectrum_db is not None
        else None
    )
    voice_mask = (freqs >= 100.0) & (freqs <= 8000.0)
    repeatability_score = (
        float(np.median(repeatability[voice_mask]))
        if np.any(voice_mask)
        else float(np.median(repeatability))
    )
    duration_coverage = float(
        np.clip(
            effective_blocks / PHONETIC_COVERAGE_TARGET_BLOCKS,
            0.0,
            1.0,
        )
    )
    measurement_coverage = float(
        np.clip(
            0.45 * inlier_ratio
            + 0.35 * phonetic_coverage
            + 0.20 * duration_coverage,
            0.0,
            1.0,
        )
    )
    if snr_confidence is None:
        residual_confidence = float(
            np.clip(
                0.5625 * repeatability_score + 0.4375 * phonetic_coverage,
                0.0,
                0.70,
            )
        )
    else:
        residual_confidence = float(
            np.clip(
                0.45 * repeatability_score
                + 0.35 * phonetic_coverage
                + 0.20 * snr_confidence,
                0.0,
                1.0,
            )
        )
    residual_confidence = float(
        np.clip(residual_confidence * (0.75 + 0.25 * measurement_coverage), 0.0, 1.0)
    )
    return VoiceSpectrumResult(
        freqs=freqs,
        median_spectrum_db=median_spectrum,
        window_spectra_db=spectra_arr,
        voiced_window_ratio=voiced_ratio,
        snr_db=snr_db,
        spectral_repeatability=repeatability,
        spectral_tilt_db_per_octave=_estimate_tilt_db_per_octave(freqs, median_spectrum),
        residual_confidence=residual_confidence,
        used_single_spectrum_fallback=False,
        measurement_coverage=measurement_coverage,
        outlier_rejection_ratio=1.0 - inlier_ratio,
        vad_probability_used=vad_used,
        vad_active_window_ratio=vad_active_ratio,
        spectral_snr_db=spectral_snr_db,
        noise_spectrum_db=noise_spectrum_db,
        noise_reference_source=noise_reference_source,
        measurement_uncertainty_db=uncertainty_db,
        phonetic_coverage=phonetic_coverage,
        effective_measurement_blocks=effective_blocks,
    )


def get_octave_frequencies(fraction=6, limits=(20, 20000), ref_freq=1000.0):
    """
    Calculate fractional-octave centers using IEC 61260-1 spacing equations.

    This helper calculates nominal centers and edges only. It does not implement
    or claim conformance for an IEC filter bank.

    Args:
        fraction: Octave fraction (6 = 1/6 octave, 3 = 1/3 octave)
        limits: (min_freq, max_freq) tuple in Hz
        ref_freq: Reference frequency in Hz (1000 Hz per IEC standard)

    Returns:
        f_center: Center frequencies (NumPy array)
        f_lower: Lower band edges (NumPy array)
        f_upper: Upper band edges (NumPy array)

    Reference:
        IEC 61260-1:2014 - Electroacoustics - Octave-band and
        fractional-octave-band filters
    """
    # IEC standard octave ratio (base-10)
    # G = 10^(0.3) ≈ 1.9953
    G = 10 ** 0.3
    b = fraction

    # Calculate band indices
    # x is the band index that centers on ref_freq when x=0
    x_min = int(np.floor(b * np.log10(limits[0] / ref_freq) / np.log10(G)))
    x_max = int(np.ceil(b * np.log10(limits[1] / ref_freq) / np.log10(G)))

    f_center, f_lower, f_upper = [], [], []

    for x in range(x_min, x_max + 1):
        # Odd vs even fraction handling per IEC standard
        # Formula differs slightly for odd vs even fractions
        if b % 2 == 1:
            # Odd fraction: simple power law
            fm = ref_freq * (G ** (x / b))
        else:
            # Even fraction: offset by half step
            fm = ref_freq * (G ** ((2 * x + 1) / (2 * b)))

        # Check if within limits
        if limits[0] <= fm <= limits[1]:
            f_center.append(fm)
            # Calculate band edges (±1/2 band from center)
            f_lower.append(fm / G ** (1 / (2 * b)))
            f_upper.append(fm * G ** (1 / (2 * b)))

    return np.array(f_center), np.array(f_lower), np.array(f_upper)


def smooth_spectrum_octave(freqs, spectrum_db, fraction=6):
    """
    Apply fractional octave smoothing to spectrum.

    Reduces spectral variance while preserving formant detail by
    averaging energy within fractional-octave bands whose center and edge
    spacing follows the IEC 61260-1 equations. This is offline smoothing, not a
    certified IEC filter-bank implementation.

    Args:
        freqs: Frequency array from FFT (linear spacing, Hz)
        spectrum_db: Spectrum in dB (same length as freqs)
        fraction: Octave fraction (6 = 1/6 octave, 3 = 1/3 octave)

    Returns:
        smoothed_db: Smoothed spectrum at original frequency resolution

    Note:
        Averages ENERGY in linear domain (NOT arithmetic mean in dB).
        This is critical for correct power averaging.
    """
    # Get octave band frequencies
    f_center, f_lower, f_upper = get_octave_frequencies(fraction)

    smoothed_bands = []
    for _, fl, fu in zip(f_center, f_lower, f_upper):
        # Find FFT bins within this band
        mask = (freqs >= fl) & (freqs <= fu)
        if np.any(mask):
            # CRITICAL: Energy averaging in LINEAR domain
            # Convert dB to power (10^(dB/10)), average, convert back
            linear_power = 10 ** (spectrum_db[mask] / 10)
            avg_power = np.mean(linear_power)
            smoothed_bands.append(10 * np.log10(avg_power))
        else:
            # No bins in this band (shouldn't happen with proper limits)
            smoothed_bands.append(np.nan)

    # Interpolate back to original frequency resolution
    # This preserves the FFT frequency grid for downstream processing
    valid = ~np.isnan(smoothed_bands)
    if np.sum(valid) > 1:
        valid_bands = np.asarray(smoothed_bands)[valid]
        valid_centers = f_center[valid]
        smoothed_db = np.full_like(freqs, valid_bands[0], dtype=float)
        positive = freqs > 0.0
        smoothed_db[positive] = np.interp(
            np.log(freqs[positive]),
            np.log(valid_centers),
            valid_bands,
            left=valid_bands[0],
            right=valid_bands[-1],
        )
    else:
        # Fallback: return original spectrum if smoothing failed
        smoothed_db = spectrum_db.copy()

    return smoothed_db


class _OctavePlan(NamedTuple):
    """Everything ``smooth_spectrum_octave`` derives from the grid alone."""

    centres: np.ndarray
    band_positions: np.ndarray
    band_selectors: tuple[slice | np.ndarray, ...]
    band_bin_counts: np.ndarray
    positive: np.ndarray
    log_positive_freqs: np.ndarray


@lru_cache(maxsize=16)
def _octave_plan(grid: bytes, fraction: int) -> _OctavePlan:
    """Band membership and interpolation grid for one frequency grid.

    Keyed on the grid's float64 bytes, so a cached plan can never describe a
    different grid. The plan is internal and never handed to callers.
    """
    freqs = np.frombuffer(grid, dtype=np.float64)
    centres, lowers, uppers = get_octave_frequencies(fraction)
    positions: list[int] = []
    selectors: list[slice | np.ndarray] = []
    counts: list[int] = []
    for index, (lower, upper) in enumerate(zip(lowers, uppers)):
        members = np.flatnonzero((freqs >= lower) & (freqs <= upper))
        if members.size:
            positions.append(index)
            counts.append(members.size)
            contiguous = members[-1] - members[0] + 1 == members.size
            selectors.append(
                slice(int(members[0]), int(members[-1]) + 1) if contiguous else members
            )
    positive = freqs > 0.0
    return _OctavePlan(
        centres=centres,
        band_positions=np.asarray(positions, dtype=np.intp),
        band_selectors=tuple(selectors),
        band_bin_counts=np.asarray(counts, dtype=np.intp),
        positive=positive,
        log_positive_freqs=np.log(freqs[positive]),
    )


def _smooth_octave_rows(
    freqs: np.ndarray,
    spectra_db: np.ndarray,
    power: np.ndarray,
    fraction: int,
) -> np.ndarray:
    """``smooth_spectrum_octave`` for each row of float64 ``spectra_db``.

    ``power`` is ``10 ** (spectra_db / 10)``, shared by every fraction. Each
    band sum is a reduction over the contiguous bins of one row, so it adds in
    the same order as the per-spectrum version.
    """
    plan = _octave_plan(freqs.tobytes(), fraction)
    rows = spectra_db.shape[0]
    band_sums = np.empty((rows, plan.band_positions.size))
    for column, selector in enumerate(plan.band_selectors):
        band = power[:, selector]
        if not isinstance(selector, slice):
            # Fancy indexing lays the result out transposed, which changes the summation order.
            band = np.ascontiguousarray(band)
        band_sums[:, column] = np.add.reduce(band, axis=1)
    bands = np.full((rows, plan.centres.size), np.nan)
    bands[:, plan.band_positions] = 10 * np.log10(band_sums / plan.band_bin_counts)

    smoothed = np.empty_like(spectra_db)
    for row in range(rows):
        valid = ~np.isnan(bands[row])
        if np.sum(valid) > 1:
            valid_bands = bands[row][valid]
            smoothed_db = np.full_like(freqs, valid_bands[0], dtype=float)
            smoothed_db[plan.positive] = np.interp(
                plan.log_positive_freqs,
                np.log(plan.centres[valid]),
                valid_bands,
                left=valid_bands[0],
                right=valid_bands[-1],
            )
        else:
            # Fallback: return original spectrum if smoothing failed
            smoothed_db = spectra_db[row]
        smoothed[row] = smoothed_db
    return smoothed


def _raised_cosine_blend(
    freqs: np.ndarray,
    center_hz: float,
    half_width_oct: float = 0.25,
) -> np.ndarray:
    """Smooth 0 -> 1 raised-cosine crossfade spanning ``center_hz * 2^(±half_width_oct)``."""
    safe_freqs = np.maximum(np.asarray(freqs, dtype=float), 1e-6)
    t = np.clip(
        (np.log2(safe_freqs / float(center_hz)) + half_width_oct) / (2.0 * half_width_oct),
        0.0,
        1.0,
    )
    return 0.5 * (1.0 - np.cos(np.pi * t))


def _smooth_perceptual_rows(
    freqs: np.ndarray,
    spectra_db: np.ndarray,
    strength: str,
) -> np.ndarray:
    """``smooth_spectrum_perceptual`` for each row of ``spectra_db``.

    ``strength`` is already validated and not "off". Uses raised-cosine
    crossfades (±0.25 octave transition bands around 180, 3500, and 9000 Hz)
    to avoid step discontinuities that could create artificial EQ extrema.
    """
    # Reduction order follows memory layout, so rows must be C-contiguous.
    spectra_db = np.ascontiguousarray(spectra_db)
    power = 10 ** (spectra_db / 10)
    wide = _smooth_octave_rows(freqs, spectra_db, power, 3)
    medium = _smooth_octave_rows(freqs, spectra_db, power, 6)
    fine = _smooth_octave_rows(freqs, spectra_db, power, 12)
    very_wide = _smooth_octave_rows(freqs, spectra_db, power, 2)

    b_low_mid = _raised_cosine_blend(freqs, 180.0, 0.25)
    b_mid_sib = _raised_cosine_blend(freqs, 3500.0, 0.25)
    b_sib_high = _raised_cosine_blend(freqs, 9000.0, 0.25)
    w_mid = b_low_mid * (1.0 - b_mid_sib)
    w_sib = b_mid_sib * (1.0 - b_sib_high)
    w_wide = np.maximum(0.0, 1.0 - w_mid - w_sib)

    if strength == "conservative":
        mid_layer = 0.65 * medium + 0.35 * wide
        sib_layer = 0.60 * fine + 0.40 * medium
        smoothed = w_wide * wide + w_mid * mid_layer + w_sib * sib_layer
        smoothed = 0.85 * smoothed + 0.15 * very_wide
    elif strength == "broad":
        smoothed = w_wide * wide + w_mid * medium + w_sib * fine
        smoothed = 0.50 * smoothed + 0.50 * very_wide
    else:
        smoothed = w_wide * wide + w_mid * medium + w_sib * fine
    return smoothed


def smooth_spectrum_perceptual(freqs, spectrum_db, strength="balanced"):
    """Apply voice-aware smoothing that varies by frequency region."""
    freqs = np.asarray(freqs, dtype=float)
    spectrum_db = np.asarray(spectrum_db, dtype=float)
    strength = str(strength or "balanced").lower()
    if strength == "off":
        return spectrum_db.copy()
    if strength not in {"balanced", "conservative", "broad"}:
        raise ValueError(f"Unknown spectrum smoothing strength: {strength}")
    if spectrum_db.shape != freqs.shape or freqs.ndim != 1:
        raise IndexError("freqs and spectrum_db must be one-dimensional and the same length")
    return _smooth_perceptual_rows(freqs, spectrum_db[np.newaxis], strength)[0]


def find_octave_spaced_peaks(spectrum_db, freqs, octave_fraction=3):
    """
    Find peaks with TRUE octave spacing using log-frequency transform.

    CRITICAL: Must transform to log-frequency domain first!
    The naive approach (distance=len(freqs)//15) is mathematically incorrect
    because FFT bins are linearly spaced, not logarithmically.

    This implementation:
    1. Transforms to log2(frequency) domain
    2. Resamples to uniform log-frequency grid
    3. Applies find_peaks with constant distance
    4. Maps back to linear frequency

    Args:
        spectrum_db: Spectrum in dB (from compute_voice_spectrum)
        freqs: Frequency array in Hz (linear spacing)
        octave_fraction: Minimum spacing (3 = 1/3 octave, 6 = 1/6 octave)

    Returns:
        peak_freqs: Frequencies of detected peaks (Hz, linear scale)
        peak_values: dB values at peak frequencies

    Example:
        >>> freqs, spectrum_db = compute_voice_spectrum(audio, 48000)
        >>> peaks_freqs, peaks_db = find_octave_spaced_peaks(spectrum_db, freqs)
        >>> print(f"Found {len(peaks_freqs)} peaks")
    """
    if len(spectrum_db) != len(freqs):
        raise ValueError("spectrum_db and freqs must have the same length")

    # Remove DC bin (can't take log of 0)
    valid = freqs > 0
    if np.count_nonzero(valid) < 2:
        return np.array([]), np.array([])

    log_freqs = np.log2(freqs[valid])
    spectrum_valid = spectrum_db[valid]
    total_octaves = log_freqs.max() - log_freqs.min()
    if not np.isfinite(total_octaves) or total_octaves <= 0:
        return np.array([]), np.array([])

    # Resample to UNIFORM log-frequency grid
    # This is critical: constant distance in log-freq = constant octave fraction
    log_freq_uniform = np.linspace(
        log_freqs.min(),
        log_freqs.max(),
        len(log_freqs)
    )
    spectrum_resampled = np.interp(
        log_freq_uniform,
        log_freqs,
        spectrum_valid
    )

    bins_per_octave = len(log_freq_uniform) / total_octaves

    # Distance for 1/N octave spacing
    # Example: octave_fraction=3 -> minimum 1/3 octave between peaks
    min_distance = max(1, int(bins_per_octave / octave_fraction))

    # Find peaks in log-frequency domain
    peaks = find_peaks_distance_prominence(
        spectrum_resampled,
        distance=min_distance,
        prominence=3.0,  # 3 dB minimum prominence (avoid noise)
    )

    # Map back to linear frequency
    peak_freqs = 2 ** log_freq_uniform[peaks]
    peak_values = spectrum_resampled[peaks]

    # Filter to voice range (80 Hz - 16 kHz)
    voice_mask = (peak_freqs >= 80) & (peak_freqs <= 16000)
    peak_freqs = peak_freqs[voice_mask]
    peak_values = peak_values[voice_mask]

    return peak_freqs, peak_values
