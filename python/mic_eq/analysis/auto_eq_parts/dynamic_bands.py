"""Dynamic band selection and reliability helpers for Auto-EQ (delegates to ``mic_eq_core``)."""

from __future__ import annotations

from typing import Any

from ...array_utils import FloatBuffer, as_f64_array
from ...mic_eq_core import (
    auto_eq_estimate_q_from_residual as _native_estimate_q_from_residual,
    auto_eq_high_shelf_range_hz as _native_high_shelf_range_hz,
    auto_eq_snr_aware_gain_upper_bounds as _native_snr_aware_gain_upper_bounds,
    auto_eq_spectral_tilt_fit as _native_spectral_tilt_fit,
)
from .constants import SAMPLE_RATE


def _high_shelf_range_hz(sample_rate: float = SAMPLE_RATE) -> tuple[float, float]:
    lo_hz, hi_hz = _native_high_shelf_range_hz(float(sample_rate))
    return float(lo_hz), float(hi_hz)


def _estimate_q_from_residual(
    dense_freqs: Any,
    residual_db: Any,
    center_hz: float,
    q_min: float,
    q_max: float,
    fallback_q: float,
    sample_rate: float = SAMPLE_RATE,
) -> float:
    return float(
        _native_estimate_q_from_residual(
            dense_freqs,
            residual_db,
            float(center_hz),
            float(q_min),
            float(q_max),
            float(fallback_q),
            float(sample_rate),
        )
    )


def _spectral_tilt_fit(
    freqs: Any,
    measured_db: Any,
) -> tuple[FloatBuffer, float, float]:
    tilt, slope, r2 = _native_spectral_tilt_fit(freqs, measured_db)
    return as_f64_array(tilt), float(slope), float(r2)


def _snr_aware_gain_upper_bounds(snr_db: Any) -> FloatBuffer:
    return as_f64_array(_native_snr_aware_gain_upper_bounds(snr_db))
