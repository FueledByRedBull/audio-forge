"""Multi-criteria failure detection for auto-EQ analysis.

Computations run in the native Rust core (``mic_eq_core``); this module
preserves the Python dataclasses, exception type, debug hook, and wrapper
signatures expected by callers and tests.
"""

from __future__ import annotations

from dataclasses import dataclass

from mic_eq.config import (
    ANALYSIS_MAX_SPECTRAL_FLATNESS,
    ANALYSIS_MIN_DYNAMIC_RANGE,
    ANALYSIS_MIN_PEAK_COUNT,
    ANALYSIS_MIN_SNR,
)
from .. import mic_eq_core as _core
from .auto_eq_parts.constants import debug_log


@dataclass
class ValidationResult:
    """Result of analysis validation."""

    passed: bool  # True if analysis is valid
    reason: str | None  # Error message if failed (generic, user-facing)
    details: dict  # Technical details for debugging (optional)


class AnalysisValidationError(ValueError):
    """Validation failed; ``failures`` lists the criteria that failed."""

    def __init__(self, reason: str, failures: list[str]):
        super().__init__(reason)
        self.failures = failures


def calculate_spectral_flatness(spectrum_db, freqs=None):
    """Calculate spectral flatness (Wiener entropy) in ``[0.0, 1.0]``."""
    return float(_core.calculate_spectral_flatness(spectrum_db, freqs))


def calculate_spectral_contrast(freqs, spectrum_db):
    """Measure robust 80th-to-20th-percentile spectral contrast in the voice band (dB)."""
    return float(_core.calculate_spectral_contrast(freqs, spectrum_db))


def calculate_dynamic_range(spectrum_db, freqs=None):
    """Calculate log-frequency weighted 95th-to-5th-percentile dynamic range (dB)."""
    return float(_core.calculate_dynamic_range(spectrum_db, freqs))


def validate_analysis(eq_settings, spectrum_db, freqs):
    """Multi-criteria validation of Auto-EQ analysis results."""
    raw = _core.validate_auto_eq_analysis(eq_settings, spectrum_db, freqs)
    details = dict(raw["details"])
    snr_db = details.get("snr_db")
    failures = details.get("failures")

    debug_log(
        f"[VALIDATION] peak_count={details['peak_count']}, "
        f"dynamic_range={details['dynamic_range_db']:.1f}dB, "
        f"snr={snr_db if snr_db is not None else 'unavailable'}, "
        f"spectral_contrast={details['spectral_contrast_db']:.1f}dB, "
        f"flatness={details['flatness']:.2f}, clipped={details['clipped_gains']}, "
        f"gain_rms={details['gain_rms_db']:.1f}, "
        f"failures={len(failures) if failures else 0}"
    )
    if failures:
        debug_log(f"[VALIDATION] FAILED: {', '.join(failures)}")
    else:
        debug_log("[VALIDATION] PASSED")

    return ValidationResult(
        passed=bool(raw["passed"]),
        reason=raw["reason"],
        details=details,
    )


__all__ = [
    "ANALYSIS_MAX_SPECTRAL_FLATNESS",
    "ANALYSIS_MIN_DYNAMIC_RANGE",
    "ANALYSIS_MIN_PEAK_COUNT",
    "ANALYSIS_MIN_SNR",
    "AnalysisValidationError",
    "ValidationResult",
    "calculate_dynamic_range",
    "calculate_spectral_contrast",
    "calculate_spectral_flatness",
    "debug_log",
    "validate_analysis",
]
