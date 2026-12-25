"""EQ response prediction for Auto-EQ optimization.

Delegates Vicanek (2016) Nyquist-matched SVF + RBJ fallback coefficient and
magnitude-response computation directly to the native Rust core
(``mic_eq_core``), keeping one source of truth shared with the live EQ.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from ...array_utils import FloatBuffer
from ...mic_eq_core import (
    predict_eq_response_native as _predict_eq_response_native,
    rbj_biquad_coefficients as _native_rbj_biquad_coefficients,
    vicanek_biquad_coefficients as _native_vicanek_biquad_coefficients,
)
from .constants import SAMPLE_RATE

FILTER_PEAK = "peak"
FILTER_LOW_SHELF = "low_shelf"
FILTER_HIGH_SHELF = "high_shelf"
FILTER_NOTCH = "notch"
FILTER_HIGH_PASS = "high_pass"
FILTER_LOW_PASS = "low_pass"


def _rbj_biquad_coefficients(
    gain_db: float,
    q: float,
    fc: float,
    filter_type: str,
    sample_rate: float,
) -> tuple[float, float, float, float, float, float]:
    """Return exact bilinear RBJ biquad coefficients from the native Rust core."""
    return _native_rbj_biquad_coefficients(gain_db, q, fc, filter_type, sample_rate)


def _biquad_coefficients(
    gain_db: float,
    q: float,
    fc: float,
    filter_type: str,
    sample_rate: float = SAMPLE_RATE,
) -> tuple[float, float, float, float, float, float]:
    """Return Vicanek (2016) Nyquist-matched biquad coefficients matching Rust SVF."""
    return _native_vicanek_biquad_coefficients(gain_db, q, fc, filter_type, sample_rate)


def _native_typed_response(
    freqs: Any,
    bands: list[tuple[str, float, float, float, int, bool]],
    sample_rate: float,
) -> FloatBuffer | None:
    """Retained compatibility hook; ``_predict_eq_response`` always uses Rust."""
    _ = (freqs, bands, sample_rate)
    return None


def _predict_eq_response(
    freqs: Any,
    gains: Any,
    qs: Any,
    center_freqs: Any,
    filter_types: Sequence[str] | None = None,
    *,
    slopes_db_per_octave: Sequence[int] | None = None,
    enabled: Sequence[bool] | None = None,
    sample_rate: float = SAMPLE_RATE,
) -> FloatBuffer:
    """Predict how EQ settings affect frequency response via ``mic_eq_core``.

    With no filter metadata this retains the legacy untyped layout: low shelf
    on band 0, high shelf on the last band, bells in between. Typed callers can
    supply filter types, slopes, and enable flags for arbitrary band counts.
    """
    return _predict_eq_response_native(
        freqs,
        gains,
        qs,
        center_freqs,
        filter_types,
        slopes_db_per_octave=slopes_db_per_octave,
        enabled=enabled,
        sample_rate=sample_rate,
    )
