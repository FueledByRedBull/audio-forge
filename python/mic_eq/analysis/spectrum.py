"""Audio spectrum analysis for Auto-EQ and Voice Setup.

Computations run in the native Rust core (``mic_eq_core``); this module
preserves the Python dataclasses and wrapper signatures expected by callers
and tests.
"""

from dataclasses import dataclass
from functools import lru_cache
from typing import Any, NamedTuple

from .. import mic_eq_core as _core
from ..array_utils import FloatBuffer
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

    freqs: FloatBuffer
    median_spectrum_db: FloatBuffer
    window_spectra_db: Any
    voiced_window_ratio: float
    snr_db: float
    spectral_repeatability: FloatBuffer
    spectral_tilt_db_per_octave: float
    residual_confidence: float
    used_single_spectrum_fallback: bool
    measurement_coverage: float = 1.0
    outlier_rejection_ratio: float = 0.0
    vad_probability_used: bool = False
    vad_active_window_ratio: float = 0.0
    spectral_snr_db: FloatBuffer | None = None
    noise_spectrum_db: FloatBuffer | None = None
    noise_reference_source: str = "unavailable"
    measurement_uncertainty_db: FloatBuffer | None = None
    phonetic_coverage: float = 0.0
    effective_measurement_blocks: float = 0.0


def default_nperseg(sample_rate: float) -> int:
    """Power-of-two FFT length targeting ~85.3 ms (4096 at 48 kHz, 8192 at 96 kHz)."""
    return _core.default_nperseg(float(sample_rate))


def compute_voice_spectrum(
    audio,
    fs: float = 48000,
    nperseg: int | None = None,
) -> tuple[FloatBuffer, FloatBuffer]:
    """Compute voice spectrum with optimal Hamming windowing (Welch's method)."""
    return _core.compute_voice_spectrum(audio, float(fs), nperseg)


def _frame_rms_db(frames: Any) -> FloatBuffer:
    return _core.frame_rms_db(frames)


def _interpolate_vad_probabilities(
    vad_probabilities: Any | None,
    frame_starts: Any,
    frame_size: int,
    sample_rate: int,
) -> FloatBuffer | None:
    """Map 32 ms Silero posteriors onto arbitrary analysis-frame centres."""
    return _core.interpolate_vad_probabilities(
        vad_probabilities,
        frame_starts,
        int(frame_size),
        int(sample_rate),
    )


def _voiced_frame_mask(
    frame_rms_db: Any,
    *,
    vad_probabilities: Any | None = None,
    frame_starts: Any | None = None,
    frame_size: int | None = None,
    sample_rate: int = 48_000,
) -> list[bool]:
    return _core.voiced_frame_mask(
        frame_rms_db,
        vad_probabilities=vad_probabilities,
        frame_starts=frame_starts,
        frame_size=int(frame_size) if frame_size is not None else None,
        sample_rate=int(sample_rate),
    )


def _robust_median_spectrum(
    freqs: Any,
    spectra_db: Any,
) -> tuple[FloatBuffer, float]:
    """Aggregate window spectra after rejecting shape outliers."""
    return _core.robust_median_spectrum(freqs, spectra_db)


def _window_spectrum_db(frame: Any, fs: int) -> tuple[FloatBuffer, FloatBuffer]:
    return _core.window_spectrum_db(frame, float(fs))


def _frame_spectra_db(
    frames: Any,
    fs: int,
) -> tuple[FloatBuffer, Any] | None:
    return _core.frame_spectra_db(frames, float(fs))


def _measurement_reliability(
    freqs: Any,
    spectra_db: Any,
    frame_starts: Any,
    frame_size: int,
) -> tuple[FloatBuffer, FloatBuffer, FloatBuffer, float, float]:
    """Return uncertainty-derived reliability without treating phonetics as noise."""
    return _core.measurement_reliability(freqs, spectra_db, frame_starts, int(frame_size))


def analyze_voice_spectrum(
    audio,
    fs: float = 48000,
    nperseg: int | None = None,
    *,
    vad_probabilities: Any | None = None,
    noise_audio: Any | None = None,
    noise_spectrum_override: tuple[Any, Any] | None = None,
    noise_reference_source_override: str | None = None,
) -> VoiceSpectrumResult:
    """Analyze speech windows and return a robust repeatability-aware spectrum."""
    result = _core.analyze_voice_spectrum(
        audio,
        float(fs),
        nperseg,
        vad_probabilities=vad_probabilities,
        noise_audio=noise_audio,
        noise_spectrum_override=noise_spectrum_override,
        noise_reference_source_override=noise_reference_source_override,
    )
    return VoiceSpectrumResult(**result)


def get_octave_frequencies(
    fraction: int = 6,
    limits: tuple[float, float] = (20, 20000),
    ref_freq: float = 1000.0,
) -> tuple[FloatBuffer, FloatBuffer, FloatBuffer]:
    """Calculate fractional-octave centers using IEC 61260-1 spacing equations."""
    return _core.get_octave_frequencies(
        int(fraction),
        (float(limits[0]), float(limits[1])),
        float(ref_freq),
    )


_DEFAULT_GET_OCTAVE_FREQUENCIES = get_octave_frequencies


def smooth_spectrum_octave(
    freqs: Any,
    spectrum_db: Any,
    fraction: int = 6,
) -> FloatBuffer:
    """Apply fractional octave smoothing to spectrum."""
    return _core.smooth_spectrum_octave(freqs, spectrum_db, int(fraction))


class _OctavePlan(NamedTuple):
    """Compatibility placeholder kept for test cache-clearing hooks."""

    fraction: int


@lru_cache(maxsize=16)
def _octave_plan(grid: bytes, fraction: int) -> _OctavePlan:
    del grid
    return _OctavePlan(fraction=fraction)


def _raised_cosine_blend(
    freqs: Any,
    center_hz: float,
    half_width_oct: float = 0.25,
) -> FloatBuffer:
    """Smooth 0 -> 1 raised-cosine crossfade spanning ``center_hz * 2^(±half_width_oct)``."""
    return _core.raised_cosine_blend(freqs, float(center_hz), float(half_width_oct))


def _custom_octave_bands():
    if get_octave_frequencies is _DEFAULT_GET_OCTAVE_FREQUENCIES:
        return None
    return (
        get_octave_frequencies(3),
        get_octave_frequencies(6),
        get_octave_frequencies(12),
        get_octave_frequencies(2),
    )


def _smooth_perceptual_rows(
    freqs: Any,
    spectra_db: Any,
    strength: str,
) -> Any:
    """``smooth_spectrum_perceptual`` for each row of ``spectra_db``."""
    return _core.smooth_perceptual_rows(
        freqs,
        spectra_db,
        strength,
        _custom_octave_bands(),
    )


def smooth_spectrum_perceptual(
    freqs: Any,
    spectrum_db: Any,
    strength: str = "balanced",
) -> FloatBuffer:
    """Apply voice-aware smoothing that varies by frequency region."""
    mode = str(strength or "balanced").lower()
    return _core.smooth_spectrum_perceptual(
        freqs,
        spectrum_db,
        mode,
        _custom_octave_bands(),
    )


def find_octave_spaced_peaks(
    spectrum_db: Any,
    freqs: Any,
    octave_fraction: float = 3,
) -> tuple[FloatBuffer, FloatBuffer]:
    """Find peaks with TRUE octave spacing using log-frequency transform."""
    return _core.find_octave_spaced_peaks(spectrum_db, freqs, float(octave_fraction))


__all__ = [
    "MIN_VOICED_FRAMES",
    "MIN_VOICED_FRAME_RATIO",
    "PHONETIC_COVERAGE_TARGET_BLOCKS",
    "SILERO_SAMPLE_RATE",
    "SILERO_WINDOW_SAMPLES",
    "UNCERTAINTY_BLOCK_FRAMES",
    "UNCERTAINTY_SCALE_DB",
    "VAD_SPEECH_EVIDENCE_THRESHOLD",
    "VAD_STRONG_SPEECH_THRESHOLD",
    "VOICE_FRAME_FLOOR_PERCENTILE",
    "VOICE_FRAME_GATE_FRACTION",
    "VOICE_FRAME_MIN_SPREAD_DB",
    "VOICE_FRAME_PEAK_PERCENTILE",
    "VOICE_FRAME_RMS_GATE_DB",
    "VoiceSpectrumResult",
    "analyze_voice_spectrum",
    "compute_voice_spectrum",
    "default_nperseg",
    "find_octave_spaced_peaks",
    "get_octave_frequencies",
    "smooth_spectrum_octave",
    "smooth_spectrum_perceptual",
]
