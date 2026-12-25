"""PyO3 boundary and cross-API parity contracts for Vicanek EQ prediction.

Pure Rust Vicanek/SVF math, symmetry, decramping, fallback, and near-Nyquist
tests live in ``rust-core/src/dsp/migrated_eq_tests.rs``.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

import mic_eq
from mic_eq.analysis.auto_eq_parts.response import (
    FILTER_HIGH_PASS,
    FILTER_HIGH_SHELF,
    FILTER_LOW_PASS,
    FILTER_LOW_SHELF,
    FILTER_NOTCH,
    FILTER_PEAK,
    _biquad_coefficients,
    _predict_eq_response,
    _rbj_biquad_coefficients,
)


@pytest.mark.parametrize(
    "filter_type",
    [
        FILTER_PEAK,
        FILTER_LOW_SHELF,
        FILTER_HIGH_SHELF,
        FILTER_LOW_PASS,
        FILTER_HIGH_PASS,
        FILTER_NOTCH,
    ],
)
def test_coefficient_bindings_return_valid_tuples_and_unity_at_zero_gain(
    filter_type: str,
) -> None:
    if not mic_eq.CORE_AVAILABLE:
        pytest.skip("native mic_eq_core extension is unavailable")

    vicanek = _biquad_coefficients(0.0, 1.4, 12_000.0, filter_type, 48_000.0)
    rbj = _rbj_biquad_coefficients(0.0, 1.4, 12_000.0, filter_type, 48_000.0)
    assert len(vicanek) == 6
    assert len(rbj) == 6
    assert vicanek[3] == 1.0
    assert all(math.isfinite(c) for c in vicanek)
    assert all(math.isfinite(c) for c in rbj)
    if filter_type in {FILTER_PEAK, FILTER_LOW_SHELF, FILTER_HIGH_SHELF}:
        assert vicanek == (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)


def test_coefficient_bindings_reject_unknown_filter_type() -> None:
    if not mic_eq.CORE_AVAILABLE:
        pytest.skip("native mic_eq_core extension is unavailable")

    with pytest.raises(ValueError, match="unsupported EQ filter type"):
        _biquad_coefficients(0.0, 1.0, 1_000.0, "unknown", 48_000.0)
    with pytest.raises(ValueError, match="unsupported EQ filter type"):
        _rbj_biquad_coefficients(0.0, 1.0, 1_000.0, "unknown", 48_000.0)


@pytest.mark.parametrize("sample_rate", [44_100.0, 48_000.0, 96_000.0])
def test_predict_eq_response_matches_eq_magnitude_response_v2(
    sample_rate: float,
) -> None:
    if not mic_eq.CORE_AVAILABLE:
        pytest.skip("native mic_eq_core extension is unavailable")

    bands = [
        ("high_pass", 80.0, 0.0, 0.707, 24, True),
        ("low_shelf", 120.0, 3.5, 0.8, 12, True),
        ("bell", 320.0, -4.0, 1.5, 12, True),
        ("bell", 1_000.0, 5.0, 2.0, 12, True),
        ("notch", 2_800.0, 0.0, 6.0, 12, True),
        ("bell", 6_000.0, -3.0, 1.2, 12, True),
        ("bell", 12_000.0, 7.5, 1.4, 12, True),
        ("bell", 16_000.0, -5.5, 1.8, 12, True),
        ("high_shelf", 14_000.0, 4.5, 0.75, 12, True),
        ("low_pass", 18_000.0, 0.0, 0.707, 48, True),
    ]
    freqs = np.concatenate(
        ([0.0], np.geomspace(20.0, sample_rate * 0.49, 200), [sample_rate * 0.5])
    )
    native = np.asarray(
        mic_eq.eq_magnitude_response_v2(freqs.tolist(), bands, sample_rate),
        dtype=float,
    )
    predicted = _predict_eq_response(
        freqs,
        [b[2] for b in bands],
        [b[3] for b in bands],
        [b[1] for b in bands],
        filter_types=[b[0] for b in bands],
        slopes_db_per_octave=[b[4] for b in bands],
        enabled=[b[5] for b in bands],
        sample_rate=sample_rate,
    )

    np.testing.assert_allclose(predicted, native, rtol=0.0, atol=1.0e-9)
