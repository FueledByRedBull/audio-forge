"""
Multi-criteria failure detection for auto-EQ analysis.

Combines multiple validation checks to detect invalid recordings that
would produce poor EQ results. Returns generic user-friendly error
messages without technical details.
"""
import numpy as np
from dataclasses import dataclass

from mic_eq.config import (
    ANALYSIS_MIN_PEAK_COUNT,
    ANALYSIS_MIN_DYNAMIC_RANGE,
    ANALYSIS_MIN_SNR,
    ANALYSIS_MAX_SPECTRAL_FLATNESS
)
from .auto_eq_parts.constants import debug_log
from .auto_eq_parts.headroom import headroom_excess_split_db, headroom_shortfall_db
from .signal_processing import log_freq_quadrature_weights, weighted_quantile
from .spectrum import find_octave_spaced_peaks


@dataclass
class ValidationResult:
    """Result of analysis validation."""
    passed: bool           # True if analysis is valid
    reason: str | None     # Error message if failed (generic, user-facing)
    details: dict         # Technical details for debugging (optional)


class AnalysisValidationError(ValueError):
    """Validation failed; ``failures`` lists the criteria that failed."""

    def __init__(self, reason: str, failures: list[str]):
        super().__init__(reason)
        self.failures = failures


def calculate_spectral_flatness(spectrum_db, freqs=None):
    """
    Calculate spectral flatness (Wiener entropy).

    Flatness = geometric_mean / arithmetic_mean
    - 1.0 = white noise (all frequencies equal)
    - 0.0 = pure tone (single frequency)
    - Voice typically 0.3-0.6

    Args:
        spectrum_db: Spectrum in dB
        freqs: Optional frequency array in Hz for log-frequency quadrature weighting

    Returns:
        flatness: Spectral flatness (0.0 to 1.0)
    """
    spectrum_arr = np.asarray(spectrum_db, dtype=float)
    # Convert dB to linear power
    linear = 10 ** (spectrum_arr / 10)

    # Avoid log(0)
    linear = np.maximum(linear, 1e-12)

    if freqs is not None:
        weights = log_freq_quadrature_weights(np.asarray(freqs, dtype=float))
        if weights.shape == linear.shape:
            geometric_mean = np.exp(float(np.sum(weights * np.log(linear))))
            arithmetic_mean = float(np.sum(weights * linear))
        else:
            geometric_mean = np.exp(np.mean(np.log(linear)))
            arithmetic_mean = np.mean(linear)
    else:
        # Geometric mean (exp of mean of log)
        geometric_mean = np.exp(np.mean(np.log(linear)))
        # Arithmetic mean
        arithmetic_mean = np.mean(linear)

    # Flatness ratio
    if arithmetic_mean < 1e-12:
        return 1.0  # Silent

    flatness = geometric_mean / arithmetic_mean
    return float(min(flatness, 1.0))  # Clip to [0, 1]


def calculate_spectral_contrast(freqs, spectrum_db):
    """
    Measure robust spectral contrast in the voice band using log-frequency weighting.

    This is not an SNR estimate because it has no independent noise reference.
    It remains useful for rejecting spectrally featureless captures.

    Args:
        freqs: Frequency array in Hz
        spectrum_db: Spectrum in dB
    Returns:
        contrast_db: 80th-to-20th-percentile spectral contrast in dB
    """
    freqs = np.asarray(freqs, dtype=float)
    spectrum_db = np.asarray(spectrum_db, dtype=float)

    if freqs.shape != spectrum_db.shape or spectrum_db.size == 0:
        return 0.0

    # Focus on speech-relevant range.
    voice_mask = (freqs >= 80.0) & (freqs <= 8000.0)
    if np.any(voice_mask):
        spec = spectrum_db[voice_mask]
        f_voice = freqs[voice_mask]
    else:
        spec = spectrum_db
        f_voice = freqs

    voice_weights = log_freq_quadrature_weights(f_voice)
    # Mid-band (300-3400 Hz) carries most intelligibility.
    mid_mask = (f_voice >= 300.0) & (f_voice <= 3400.0)
    if np.any(mid_mask):
        mid_weights = log_freq_quadrature_weights(f_voice[mid_mask])
        signal_level_db = weighted_quantile(spec[mid_mask], mid_weights, 0.80)
    else:
        signal_level_db = weighted_quantile(spec, voice_weights, 0.80)

    # Floor estimate from lower percentile of whole voice band.
    lower_percentile_db = weighted_quantile(spec, voice_weights, 0.20)

    return signal_level_db - lower_percentile_db


def _headroom_refusal(headroom):
    """Say what to change: no correction fits, so the microphone level is the cause."""
    shortfall = headroom_shortfall_db(headroom) if isinstance(headroom, dict) else None
    # When the correction's own boost is most of that figure, the recording needs less.
    recording, boost = (headroom_excess_split_db(headroom) if isinstance(headroom, dict) else None) or (0.0, 0.0)
    if boost > recording > 0.0:
        shortfall = int(np.ceil(recording))
    reason = "The microphone level is too high for a safe result. "
    if shortfall is not None:
        return reason + f"Lower the gain by about {shortfall} dB, then record again."
    return reason + "Lower the gain, then record again."


def validate_analysis(eq_settings, spectrum_db, freqs):
    """
    Multi-criteria validation of analysis results.

    Combines multiple checks to detect invalid recordings:
    - Peak count: Detect voice presence (need formant structure)
    - Dynamic range: Ensure sufficient variation (not silent/flat)
    - Noise-referenced SNR: Ensure speech exceeds a matched noise capture
    - Spectral contrast/flatness: Reject featureless noise-like captures

    Args:
        eq_settings: Calculated EQ settings (dict with band_gains)
        spectrum_db: Measured spectrum before optional EQ-fitting smoothing, in dB
        freqs: Frequency array in Hz

    Returns:
        result: ValidationResult with passed flag and generic error message
    """
    # Check 1: Peak count (detect voice presence)
    peak_freqs, peak_values = find_octave_spaced_peaks(
        spectrum_db,
        freqs,
        octave_fraction=3
    )
    peak_count = len(peak_freqs)

    # Focus metrics on voice band to avoid out-of-band skew.
    voice_mask = (freqs >= 80.0) & (freqs <= 8000.0)
    if np.any(voice_mask):
        spectrum_voice = spectrum_db[voice_mask]
        freqs_voice = freqs[voice_mask]
    else:
        spectrum_voice = spectrum_db
        freqs_voice = freqs

    # Check 2: Dynamic range in voice band (log-frequency weighted percentile spread)
    voice_weights = log_freq_quadrature_weights(freqs_voice)
    dynamic_range = float(
        weighted_quantile(spectrum_voice, voice_weights, 0.95)
        - weighted_quantile(spectrum_voice, voice_weights, 0.05)
    )

    # Check 3: use matched noise-referenced SNR when the analysis pipeline
    # supplied it. Spectral contrast is tracked separately and never labelled
    # as SNR.
    spectral_contrast_db = calculate_spectral_contrast(freqs_voice, spectrum_voice)
    band_snr_values = np.asarray(
        [
            value
            for value in eq_settings.get("band_snr_db", [])
            if value is not None
        ],
        dtype=float,
    )
    snr_reference_available = bool(
        eq_settings.get("snr_reference_available", False)
        and band_snr_values.size
        and np.any(np.isfinite(band_snr_values))
    )
    global_snr = eq_settings.get("noise_referenced_snr_db")
    snr_db = (
        float(global_snr)
        if snr_reference_available and global_snr is not None
        else (
            float(np.median(band_snr_values[np.isfinite(band_snr_values)]))
            if snr_reference_available
            else None
        )
    )

    # Check 4: Spectral flatness (structured spectrum vs noise-like spectrum)
    flatness = calculate_spectral_flatness(spectrum_voice, freqs=freqs_voice)

    # Check 5: Excessive correction request suggests unreliable capture.
    band_gains = np.asarray(eq_settings.get("band_gains", []), dtype=float)
    clipped_gains = int(np.sum(np.abs(band_gains) >= 11.5)) if band_gains.size else 0
    gain_rms = float(np.sqrt(np.mean(np.square(band_gains)))) if band_gains.size else 0.0
    headroom = eq_settings.get("headroom_validation") or {}
    headroom_safe = True
    headroom_unavailable = False
    headroom_explained = False
    if isinstance(headroom, dict):
        headroom_safe = bool(headroom.get("safe", False))
        headroom_unavailable = headroom.get("status") == "unavailable"
        # The EQ-only dialog explains these itself: a correction kept because it is no
        # worse than the current EQ, or one left out because it would leave less room.
        headroom_explained = headroom.get("status") in ("risk_not_worsened", "risk_worse")

    # Evaluate all criteria. Use tiered gating to reduce false rejections.
    hard_fail_reasons: list[str] = []
    hard_fail_codes: set[str] = set()
    soft_failures: list[str] = []
    soft_fail_codes: set[str] = set()

    if peak_count < max(2, ANALYSIS_MIN_PEAK_COUNT - 1):
        hard_fail_reasons.append(f"peak_count ({peak_count} too low)")
        hard_fail_codes.add("peak_count")

    if flatness > min(0.92, ANALYSIS_MAX_SPECTRAL_FLATNESS + 0.10):
        hard_fail_reasons.append(f"flatness ({flatness:.2f} too noise-like)")
        hard_fail_codes.add("flatness")

    if clipped_gains >= 6:
        hard_fail_reasons.append(f"clipped_gains ({clipped_gains} >= 6)")
        hard_fail_codes.add("clipped_gains")
    if gain_rms > 10.0:
        hard_fail_reasons.append(f"gain_rms ({gain_rms:.1f} > 10.0 dB)")
        hard_fail_codes.add("gain_rms")
    if not headroom_safe and not headroom_unavailable and not headroom_explained:
        hard_fail_reasons.append("headroom risk after downstream simulation")
        hard_fail_codes.add("headroom_risk")

    if peak_count < ANALYSIS_MIN_PEAK_COUNT:
        soft_failures.append(f"peak_count ({peak_count} < {ANALYSIS_MIN_PEAK_COUNT})")
        soft_fail_codes.add("peak_count")
    if dynamic_range < ANALYSIS_MIN_DYNAMIC_RANGE:
        soft_failures.append(
            f"dynamic_range ({dynamic_range:.1f} < {ANALYSIS_MIN_DYNAMIC_RANGE} dB)"
        )
        soft_fail_codes.add("dynamic_range")
    if snr_db is not None and snr_db < ANALYSIS_MIN_SNR:
        soft_failures.append(f"snr ({snr_db:.1f} < {ANALYSIS_MIN_SNR} dB)")
        soft_fail_codes.add("snr")
    if not snr_reference_available and spectral_contrast_db < ANALYSIS_MIN_SNR:
        soft_failures.append(
            f"spectral_contrast ({spectral_contrast_db:.1f} < {ANALYSIS_MIN_SNR} dB)"
        )
        soft_fail_codes.add("spectral_contrast")
    if flatness > ANALYSIS_MAX_SPECTRAL_FLATNESS:
        soft_failures.append(f"flatness ({flatness:.2f} > {ANALYSIS_MAX_SPECTRAL_FLATNESS})")
        soft_fail_codes.add("flatness")
    if clipped_gains >= 4:
        soft_failures.append(f"clipped_gains ({clipped_gains} >= 4)")
        soft_fail_codes.add("clipped_gains")
    if gain_rms > 8.0:
        soft_failures.append(f"gain_rms ({gain_rms:.1f} > 8.0 dB)")
        soft_fail_codes.add("gain_rms")

    # Fail only on a hard criterion, or when multiple soft criteria fail together.
    failures = list(hard_fail_reasons)
    failure_codes = set(hard_fail_codes)
    if not failures and len(soft_failures) >= 2:
        failures = soft_failures
        failure_codes = set(soft_fail_codes)

    # DEBUG: Log validation results
    debug_log(
        f"[VALIDATION] peak_count={peak_count}, dynamic_range={dynamic_range:.1f}dB, "
        f"snr={snr_db if snr_db is not None else 'unavailable'}, "
        f"spectral_contrast={spectral_contrast_db:.1f}dB, "
        f"flatness={flatness:.2f}, clipped={clipped_gains}, "
        f"gain_rms={gain_rms:.1f}, soft_failures={len(soft_failures)}"
    )
    if failures:
        debug_log(f"[VALIDATION] FAILED: {', '.join(failures)}")
    else:
        debug_log("[VALIDATION] PASSED")

    # Build result
    if failures:
        if failure_codes == {"headroom_risk"}:
            reason = _headroom_refusal(headroom)
        else:
            hints: list[str] = []
            if failure_codes & {"snr", "spectral_contrast"}:
                hints.append("background noise was too close to your voice — move closer to the mic or quiet the room")
            if "dynamic_range" in failure_codes:
                hints.append("the recorded voice spectrum looked too flat or muted — check mic gain and speak closer")
            if failure_codes & {"flatness", "peak_count"}:
                hints.append("your voice sounded too quiet or noise-like — check mic gain and speak closer")
            if failure_codes & {"clipped_gains", "gain_rms"}:
                hints.append("the room or mic frequency balance was too uneven to correct safely")
            if "headroom_risk" in failure_codes:
                hints.append(_headroom_refusal(headroom).rstrip("."))
            reason = (
                "Recording too unclear: " + "; ".join(hints) + ". Please try again."
                if hints
                else "Recording too unclear. Please try again."
            )
        return ValidationResult(
            passed=False,
            reason=reason,
            details={
                'peak_count': peak_count,
                'dynamic_range_db': dynamic_range,
                'snr_db': snr_db,
                'snr_reference_available': snr_reference_available,
                'spectral_contrast_db': spectral_contrast_db,
                'flatness': flatness,
                'clipped_gains': clipped_gains,
                'gain_rms_db': gain_rms,
                'headroom_safe': headroom_safe,
                'failures': failures,
            }
        )
    else:
        return ValidationResult(
            passed=True,
            reason=None,
            details={
                'peak_count': peak_count,
                'dynamic_range_db': dynamic_range,
                'snr_db': snr_db,
                'snr_reference_available': snr_reference_available,
                'spectral_contrast_db': spectral_contrast_db,
                'flatness': flatness,
                'clipped_gains': clipped_gains,
                'gain_rms_db': gain_rms,
                'headroom_safe': headroom_safe,
            }
        )
