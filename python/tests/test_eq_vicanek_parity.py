"""Vicanek (2016) Nyquist-matched EQ design and Rust/Python parity tests."""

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


def _analog_prototype_mag_db(
    filter_type: str,
    fc: float,
    gain_db: float,
    q: float,
    freq_hz: float,
) -> float:
    u = freq_hz / fc
    u2 = u * u
    amp = 10.0 ** (gain_db / 40.0)
    if filter_type == FILTER_PEAK:
        re = 1.0 - u2
        num_im = amp * u / q
        den_im = u / (amp * q)
        mag_sq = (re * re + num_im * num_im) / (re * re + den_im * den_im)
    elif filter_type == FILTER_LOW_SHELF:
        num_re = amp - u2
        den_re = 1.0 - amp * u2
        im = math.sqrt(amp) * u / q
        mag_sq = amp * amp * (num_re * num_re + im * im) / (den_re * den_re + im * im)
    elif filter_type == FILTER_HIGH_SHELF:
        num_re = 1.0 - amp * u2
        den_re = amp - u2
        im = math.sqrt(amp) * u / q
        mag_sq = amp * amp * (num_re * num_re + im * im) / (den_re * den_re + im * im)
    elif filter_type == FILTER_LOW_PASS:
        re = 1.0 - u2
        im = u / q
        mag_sq = 1.0 / (re * re + im * im)
    elif filter_type == FILTER_HIGH_PASS:
        re = 1.0 - u2
        im = u / q
        mag_sq = (u2 * u2) / (re * re + im * im)
    elif filter_type == FILTER_NOTCH:
        re = 1.0 - u2
        im = u / q
        mag_sq = (re * re) / (re * re + im * im)
    else:
        raise ValueError(f"unsupported filter_type: {filter_type}")
    return 20.0 * math.log10(max(math.sqrt(max(0.0, mag_sq)), 1.0e-10))


def _eval_biquad_db(
    coeffs: tuple[float, float, float, float, float, float],
    freqs: np.ndarray,
    sample_rate: float,
) -> np.ndarray:
    b0, b1, b2, a0, a1, a2 = coeffs
    b0 /= a0
    b1 /= a0
    b2 /= a0
    a1 /= a0
    a2 /= a0
    w = 2.0 * np.pi * freqs / sample_rate
    cos_w = np.cos(w)
    sin_w = np.sin(w)
    cos_2w = np.cos(2.0 * w)
    sin_2w = np.sin(2.0 * w)
    num_re = b0 + b1 * cos_w + b2 * cos_2w
    num_im = -b1 * sin_w - b2 * sin_2w
    den_re = 1.0 + a1 * cos_w + a2 * cos_2w
    den_im = -a1 * sin_w - a2 * sin_2w
    mag = np.sqrt(
        (num_re**2 + num_im**2) / np.maximum(den_re**2 + den_im**2, 1.0e-30)
    )
    return 20.0 * np.log10(np.maximum(mag, 1.0e-10))


def _biquad_to_svf_mag_db(
    coeffs: tuple[float, float, float, float, float, float],
    freqs: np.ndarray,
    sample_rate: float,
) -> np.ndarray:
    """Evaluate the exact Cytomic ZDF SVF transfer function mapped from a biquad."""
    b0, b1, b2, a0, a1, a2 = coeffs
    b0 /= a0
    b1 /= a0
    b2 /= a0
    a1 /= a0
    a2 /= a0
    s_plus = 1.0 + a1 + a2
    s_minus = 1.0 - a1 + a2
    g = math.sqrt(s_plus / s_minus)
    denom_prod = math.sqrt(s_plus * s_minus)
    k = 2.0 * (1.0 - a2) / denom_prod
    m0 = (b0 - b1 + b2) / s_minus
    h_dc = (b0 + b1 + b2) / s_plus
    m2 = h_dc - m0
    m1 = 2.0 * (b0 - b2) / denom_prod - m0 * k

    out = np.empty_like(freqs, dtype=float)
    for idx, f in enumerate(freqs):
        if f <= 0.0:
            mag = abs(m0 + m2)
        elif f >= 0.5 * sample_rate:
            mag = abs(m0)
        else:
            w = math.tan(math.pi * float(f) / sample_rate)
            g2 = g * g
            w2 = w * w
            den_re = g2 - w2
            den_im = k * g * w
            num_re = m0 * den_re + m2 * g2
            num_im = (m0 * k + m1) * g * w
            mag = math.sqrt(
                (num_re * num_re + num_im * num_im)
                / max(den_re * den_re + den_im * den_im, 1.0e-300)
            )
        out[idx] = 20.0 * math.log10(max(mag, 1.0e-10))
    return out


@pytest.mark.parametrize("sample_rate", [44_100.0, 48_000.0, 96_000.0])
@pytest.mark.parametrize(
    ("filter_type", "fc", "gain_db", "q"),
    [
        (FILTER_PEAK, 1_000.0, 6.0, 1.4),
        (FILTER_PEAK, 12_000.0, -9.0, 2.0),
        (FILTER_PEAK, 16_000.0, 12.0, 1.2),
        (FILTER_LOW_SHELF, 120.0, 6.0, 0.707),
        (FILTER_LOW_SHELF, 12_000.0, -6.0, 0.8),
        (FILTER_HIGH_SHELF, 12_000.0, 6.0, 0.707),
        (FILTER_HIGH_SHELF, 16_000.0, -9.0, 0.9),
        (FILTER_LOW_PASS, 12_000.0, 0.0, 0.707),
        (FILTER_HIGH_PASS, 12_000.0, 0.0, 0.707),
        (FILTER_NOTCH, 12_000.0, 0.0, 4.0),
    ],
)
def test_python_vicanek_biquad_matches_svf_transfer_function(
    sample_rate: float,
    filter_type: str,
    fc: float,
    gain_db: float,
    q: float,
) -> None:
    freqs = np.concatenate(
        ([0.0], np.geomspace(20.0, sample_rate * 0.49, 64), [sample_rate * 0.5])
    )
    coeffs = _biquad_coefficients(gain_db, q, fc, filter_type, sample_rate)
    assert coeffs[3] == 1.0

    # Single-band typed call uses the Python offline fallback (< 10 bands).
    predicted = _predict_eq_response(
        freqs,
        [gain_db],
        [q],
        [fc],
        filter_types=[filter_type],
        slopes_db_per_octave=[12],
        enabled=[True],
        sample_rate=sample_rate,
    )
    if filter_type in {FILTER_LOW_PASS, FILTER_HIGH_PASS}:
        # 12 dB/oct Butterworth pass filter overrides Q to 1/sqrt(2).
        coeffs = _biquad_coefficients(
            0.0, 1.0 / math.sqrt(2.0), fc, filter_type, sample_rate
        )
    svf_db = _biquad_to_svf_mag_db(coeffs, freqs, sample_rate)
    np.testing.assert_allclose(predicted, svf_db, rtol=0.0, atol=1.0e-9)


@pytest.mark.parametrize(
    "filter_type", [FILTER_PEAK, FILTER_LOW_SHELF, FILTER_HIGH_SHELF]
)
@pytest.mark.parametrize("fc", [80.0, 1_000.0, 8_000.0, 12_000.0, 16_000.0, 20_000.0])
@pytest.mark.parametrize("gain_db", [3.0, 6.0, 12.0])
@pytest.mark.parametrize("q", [0.5, 0.7071067811865476, 1.4, 4.0])
def test_python_vicanek_boost_cut_symmetry_is_exact(
    filter_type: str,
    fc: float,
    gain_db: float,
    q: float,
) -> None:
    sample_rate = 48_000.0
    freqs = np.array(
        [0.0, 20.0, 100.0, 1_000.0, 4_000.0, 8_000.0, 12_000.0, 16_000.0, 20_000.0, 24_000.0]
    )
    boost = _predict_eq_response(
        freqs, [gain_db], [q], [fc], filter_types=[filter_type], sample_rate=sample_rate
    )
    cut = _predict_eq_response(
        freqs, [-gain_db], [q], [fc], filter_types=[filter_type], sample_rate=sample_rate
    )
    np.testing.assert_allclose(boost + cut, 0.0, rtol=0.0, atol=1.0e-9)


@pytest.mark.parametrize(
    ("filter_type", "fc", "gain_db", "q"),
    [
        (FILTER_PEAK, 12_000.0, 9.0, 1.4),
        (FILTER_PEAK, 16_000.0, -9.0, 2.0),
        (FILTER_HIGH_SHELF, 12_000.0, 6.0, 0.707),
        (FILTER_HIGH_SHELF, 16_000.0, -6.0, 0.8),
        (FILTER_LOW_SHELF, 12_000.0, 6.0, 0.707),
        (FILTER_LOW_PASS, 12_000.0, 0.0, 0.707),
        (FILTER_LOW_PASS, 16_000.0, 0.0, 0.707),
        (FILTER_HIGH_PASS, 12_000.0, 0.0, 0.707),
        (FILTER_NOTCH, 12_000.0, 0.0, 2.0),
    ],
)
def test_python_vicanek_decramps_near_nyquist_versus_rbj(
    filter_type: str,
    fc: float,
    gain_db: float,
    q: float,
) -> None:
    sample_rate = 48_000.0
    nyquist = sample_rate * 0.5
    probes = np.geomspace(20.0, 22_000.0, 120)
    if filter_type == FILTER_NOTCH:
        probes = probes[np.abs(probes - fc) >= 0.05 * fc]

    vicanek_coeffs = _biquad_coefficients(gain_db, q, fc, filter_type, sample_rate)
    rbj_coeffs = _rbj_biquad_coefficients(gain_db, q, fc, filter_type, sample_rate)
    vicanek_db = _eval_biquad_db(vicanek_coeffs, probes, sample_rate)
    rbj_db = _eval_biquad_db(rbj_coeffs, probes, sample_rate)
    analog_db = np.array(
        [_analog_prototype_mag_db(filter_type, fc, gain_db, q, float(f)) for f in probes]
    )

    vicanek_err = float(np.max(np.abs(vicanek_db - analog_db)))
    rbj_err = float(np.max(np.abs(rbj_db - analog_db)))
    assert vicanek_err < rbj_err
    assert vicanek_err < (2.5 if filter_type == FILTER_LOW_PASS else 1.5)

    # Exact Nyquist match for Nyquist-constrained filter types (LowPass uses
    # Vicanek Section 4.1 1st-order numerator to guarantee zero passband boost).
    if filter_type in {FILTER_PEAK, FILTER_LOW_SHELF, FILTER_HIGH_SHELF}:
        nyq_db = float(_eval_biquad_db(vicanek_coeffs, np.array([nyquist]), sample_rate)[0])
        expected_nyq = _analog_prototype_mag_db(filter_type, fc, gain_db, q, nyquist)
        assert nyq_db == pytest.approx(expected_nyq, abs=1.0e-9)
    elif filter_type == FILTER_LOW_PASS:
        fc_db = float(_eval_biquad_db(vicanek_coeffs, np.array([fc]), sample_rate)[0])
        assert fc_db == pytest.approx(20.0 * math.log10(q), abs=1.0e-8)


@pytest.mark.parametrize(
    "filter_type", [FILTER_PEAK, FILTER_LOW_SHELF, FILTER_HIGH_SHELF]
)
def test_python_vicanek_zero_gain_is_exact_unity(filter_type: str) -> None:
    sample_rate = 48_000.0
    freqs = np.array([0.0, 20.0, 1_000.0, 12_000.0, 20_000.0, 24_000.0])
    coeffs = _biquad_coefficients(0.0, 1.4, 12_000.0, filter_type, sample_rate)
    mag_db = _eval_biquad_db(coeffs, freqs, sample_rate)
    np.testing.assert_allclose(mag_db, 0.0, rtol=0.0, atol=1.0e-12)


def test_python_vicanek_extreme_boundary_fallback_is_finite() -> None:
    sample_rate = 48_000.0
    freqs = np.array([0.0, 20.0, 1_000.0, 20_000.0, 24_000.0])
    # Very low fc triggers phi2 < 1e-10 RBJ fallback cleanly.
    for filter_type in (
        FILTER_PEAK,
        FILTER_LOW_SHELF,
        FILTER_HIGH_SHELF,
        FILTER_LOW_PASS,
        FILTER_HIGH_PASS,
        FILTER_NOTCH,
    ):
        coeffs = _biquad_coefficients(6.0, 1.0, 0.01, filter_type, sample_rate)
        assert all(math.isfinite(c) for c in coeffs)
        mag_db = _eval_biquad_db(coeffs, freqs, sample_rate)
        assert np.all(np.isfinite(mag_db))


def test_python_vicanek_near_nyquist_lowpass_and_shelves_stay_bounded() -> None:
    # 48 dB/oct Butterworth LowPass cascade at 44.1 kHz / 20 kHz and 48 kHz / 23,999 Hz
    # must stay maximally flat (<= 0 dB) with zero midband overshoot.
    but4_qs = (
        0.509_795_579_104_159_2,
        0.601_344_886_935_045_3,
        0.899_976_223_136_415_6,
        2.562_915_447_741_506,
    )
    for sr, fc in ((44_100.0, 20_000.0), (48_000.0, 20_000.0), (48_000.0, 23_999.0)):
        probes = np.linspace(0.0, 0.5 * sr, 401)
        single = _predict_eq_response(
            probes, [0.0], [math.sqrt(0.5)], [fc], filter_types=[FILTER_LOW_PASS], sample_rate=sr
        )
        assert float(np.max(single)) <= 1.0e-6
        cascade = np.zeros_like(probes)
        for q in but4_qs:
            cascade += _predict_eq_response(
                probes, [0.0], [q], [fc], filter_types=[FILTER_LOW_PASS], sample_rate=sr
            )
        assert float(np.max(cascade)) <= 1.0e-5

    # LowShelf and HighShelf stay closely bounded to the analog prototype up to fs/2 - 1 Hz.
    for filter_type in (FILTER_LOW_SHELF, FILTER_HIGH_SHELF):
        for sr, fc, gain_db, q in (
            (44_100.0, 20_000.0, 12.0, math.sqrt(0.5)),
            (48_000.0, 23_999.0, 6.0, math.sqrt(0.5)),
            (48_000.0, 23_999.0, 12.0, math.sqrt(0.5)),
            (192_000.0, 95_999.0, 0.0001, 10.0),
        ):
            probes = np.linspace(0.0, 0.5 * sr, 401)
            boost = _predict_eq_response(
                probes, [gain_db], [q], [fc], filter_types=[filter_type], sample_rate=sr
            )
            cut = _predict_eq_response(
                probes, [-gain_db], [q], [fc], filter_types=[filter_type], sample_rate=sr
            )
            analog = np.array(
                [_analog_prototype_mag_db(filter_type, fc, gain_db, q, float(f)) for f in probes]
            )
            np.testing.assert_allclose(boost + cut, 0.0, rtol=0.0, atol=1.0e-9)
            assert float(np.max(np.abs(boost - analog))) < 1.0


@pytest.mark.parametrize("sample_rate", [44_100.0, 48_000.0, 96_000.0])
def test_python_fallback_matches_native_eq_magnitude_response_v2(
    monkeypatch: pytest.MonkeyPatch,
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

    monkeypatch.setattr(mic_eq, "CORE_AVAILABLE", False)
    fallback = _predict_eq_response(
        freqs,
        [b[2] for b in bands],
        [b[3] for b in bands],
        [b[1] for b in bands],
        filter_types=[b[0] for b in bands],
        slopes_db_per_octave=[b[4] for b in bands],
        enabled=[b[5] for b in bands],
        sample_rate=sample_rate,
    )

    np.testing.assert_allclose(fallback, native, rtol=0.0, atol=1.0e-9)
