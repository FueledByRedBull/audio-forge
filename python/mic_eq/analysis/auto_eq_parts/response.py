"""EQ response prediction for Auto-EQ optimization."""

from __future__ import annotations

import math
import sys

import numpy as np

from .constants import SAMPLE_RATE

_VICANEK_PHI2_MIN = 1.0e-10
_VICANEK_DISC_TOL = 1.0e-12
_UNITY_GAIN_EPS_DB = 1.0e-12
_MIN_SVF_Q = 1.0e-6

FILTER_PEAK = "peak"
FILTER_LOW_SHELF = "low_shelf"
FILTER_HIGH_SHELF = "high_shelf"
FILTER_NOTCH = "notch"
FILTER_HIGH_PASS = "high_pass"
FILTER_LOW_PASS = "low_pass"
SUPPORTED_FILTER_TYPES = frozenset(
    {
        FILTER_PEAK,
        "bell",
        "peaking",
        FILTER_LOW_SHELF,
        FILTER_HIGH_SHELF,
        FILTER_NOTCH,
        FILTER_HIGH_PASS,
        FILTER_LOW_PASS,
    }
)
SUPPORTED_PASS_SLOPES_DB_PER_OCTAVE = (12, 24, 36, 48)


def _normalize_filter_type(filter_type: str) -> str:
    if filter_type in {"bell", "peaking"}:
        return FILTER_PEAK
    if filter_type not in SUPPORTED_FILTER_TYPES:
        raise ValueError(f"unsupported EQ filter type: {filter_type}")
    return filter_type


def _is_gain_filter(filter_type: str) -> bool:
    return _normalize_filter_type(filter_type) in {
        FILTER_PEAK,
        FILTER_LOW_SHELF,
        FILTER_HIGH_SHELF,
    }


def _default_filter_types(num_bands: int) -> list[str]:
    if num_bands <= 0:
        return []
    return [
        FILTER_LOW_SHELF if index == 0 else FILTER_HIGH_SHELF if index == num_bands - 1 else FILTER_PEAK
        for index in range(num_bands)
    ]


def _vicanek_poles(w0: float, q: float) -> tuple[float, float, float]:
    """Cancellation-free impulse-invariant poles (a1, a2, 1 + a1 + a2) for Vicanek (2016)."""
    q_inv = 1.0 / (2.0 * q)
    if q_inv <= 1.0:
        decay = math.exp(-q_inv * w0)
        theta = w0 * math.sqrt(max(0.0, 1.0 - q_inv * q_inv))
        a2 = decay * decay
        a1 = -2.0 * decay * math.cos(theta)
        one_minus_e = -math.expm1(-q_inv * w0)
        sin_half_theta = math.sin(0.5 * theta)
        s_plus = one_minus_e * one_minus_e + 4.0 * decay * sin_half_theta * sin_half_theta
        return a1, a2, s_plus
    s = math.sqrt(q_inv * q_inv - 1.0)
    r_plus = q_inv + s
    r_minus = 1.0 / r_plus
    p1 = math.exp(-w0 * r_minus)
    p2 = math.exp(-w0 * r_plus)
    one_minus_p1 = -math.expm1(-w0 * r_minus)
    one_minus_p2 = -math.expm1(-w0 * r_plus)
    return -(p1 + p2), p1 * p2, one_minus_p1 * one_minus_p2


def _vicanek_denom_sq_at(a2: float, s_plus: float, w: float) -> float:
    """Cancellation-free squared denominator magnitude |1 + a1 e^{-jw} + a2 e^{-2jw}|^2."""
    sin_half = math.sin(0.5 * w)
    phi1 = sin_half * sin_half
    re = s_plus - 2.0 * (1.0 + a2) * phi1
    im = (1.0 - a2) * math.sin(w)
    return re * re + im * im


def _solve_b_from_phi_basis(
    big_b0: float, big_b1: float, big_b2: float
) -> tuple[float, float, float] | None:
    """Reconstruct minimum-phase numerator (b0, b1, b2) from Vicanek phi-basis."""
    if not (math.isfinite(big_b0) and math.isfinite(big_b1) and math.isfinite(big_b2)):
        return None
    if big_b0 < 0.0 or big_b1 < 0.0:
        return None
    r0 = math.sqrt(big_b0)
    r1 = math.sqrt(big_b1)
    w = 0.5 * (r0 + r1)
    b1 = 0.5 * (r0 - r1)
    w_sq = w * w
    disc = w_sq + big_b2
    if disc < -_VICANEK_DISC_TOL * max(w_sq, 1.0e-30):
        return None
    sdisc = math.sqrt(max(0.0, disc))
    b0 = 0.5 * (w + sdisc)
    b2 = 0.5 * (w - sdisc)
    return b0, b1, b2


def _invert_biquad(
    b0: float, b1: float, b2: float, a1: float, a2: float
) -> tuple[float, float, float, float, float] | None:
    if not math.isfinite(b0) or abs(b0) <= sys.float_info.min:
        return None
    inv_b0 = 1.0 / b0
    if not math.isfinite(inv_b0):
        return None
    return inv_b0, a1 * inv_b0, a2 * inv_b0, b1 * inv_b0, b2 * inv_b0


def _is_valid_svf_biquad(
    b0: float, b1: float, b2: float, a1: float, a2: float
) -> bool:
    """Match Rust `biquad_to_svf` stability and finiteness checks exactly."""
    if not (
        math.isfinite(b0)
        and math.isfinite(b1)
        and math.isfinite(b2)
        and math.isfinite(a1)
        and math.isfinite(a2)
    ):
        return False
    s_plus = 1.0 + a1 + a2
    s_minus = 1.0 - a1 + a2
    one_minus_a2 = 1.0 - a2
    if not (s_plus > 0.0 and s_minus > 0.0 and one_minus_a2 > 0.0):
        return False
    g = math.sqrt(s_plus / s_minus)
    denom_prod = math.sqrt(s_plus * s_minus)
    if not (denom_prod > 0.0 and math.isfinite(denom_prod)):
        return False
    k = 2.0 * one_minus_a2 / denom_prod
    m0 = (b0 - b1 + b2) / s_minus
    h_dc = (b0 + b1 + b2) / s_plus
    m2 = h_dc - m0
    m1 = 2.0 * (b0 - b2) / denom_prod - m0 * k
    return (
        math.isfinite(g)
        and g > 0.0
        and math.isfinite(k)
        and k > 0.0
        and math.isfinite(m0)
        and math.isfinite(m1)
        and math.isfinite(m2)
    )


def _rbj_biquad_coefficients(
    gain_db: float,
    q: float,
    fc: float,
    filter_type: str,
    sample_rate: float,
) -> tuple[float, float, float, float, float, float]:
    """Return exact bilinear RBJ biquad coefficients (fallback for extreme boundaries)."""
    amplitude = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * math.pi * fc / sample_rate
    alpha = math.sin(w0) / (2.0 * max(q, _MIN_SVF_Q))
    cos_w0 = math.cos(w0)

    if filter_type == FILTER_LOW_SHELF:
        two_sqrt_a_alpha = 2.0 * math.sqrt(amplitude) * alpha
        b0 = amplitude * ((amplitude + 1.0) - (amplitude - 1.0) * cos_w0 + two_sqrt_a_alpha)
        b1 = 2.0 * amplitude * ((amplitude - 1.0) - (amplitude + 1.0) * cos_w0)
        b2 = amplitude * ((amplitude + 1.0) - (amplitude - 1.0) * cos_w0 - two_sqrt_a_alpha)
        a0 = (amplitude + 1.0) + (amplitude - 1.0) * cos_w0 + two_sqrt_a_alpha
        a1 = -2.0 * ((amplitude - 1.0) + (amplitude + 1.0) * cos_w0)
        a2 = (amplitude + 1.0) + (amplitude - 1.0) * cos_w0 - two_sqrt_a_alpha
    elif filter_type == FILTER_HIGH_SHELF:
        two_sqrt_a_alpha = 2.0 * math.sqrt(amplitude) * alpha
        b0 = amplitude * ((amplitude + 1.0) + (amplitude - 1.0) * cos_w0 + two_sqrt_a_alpha)
        b1 = -2.0 * amplitude * ((amplitude - 1.0) + (amplitude + 1.0) * cos_w0)
        b2 = amplitude * ((amplitude + 1.0) + (amplitude - 1.0) * cos_w0 - two_sqrt_a_alpha)
        a0 = (amplitude + 1.0) - (amplitude - 1.0) * cos_w0 + two_sqrt_a_alpha
        a1 = 2.0 * ((amplitude - 1.0) - (amplitude + 1.0) * cos_w0)
        a2 = (amplitude + 1.0) - (amplitude - 1.0) * cos_w0 - two_sqrt_a_alpha
    elif filter_type == FILTER_NOTCH:
        b0 = 1.0
        b1 = -2.0 * cos_w0
        b2 = 1.0
        a0 = 1.0 + alpha
        a1 = -2.0 * cos_w0
        a2 = 1.0 - alpha
    elif filter_type == FILTER_HIGH_PASS:
        sin_half_sq = math.sin(0.5 * w0) ** 2
        cos_half_sq = 1.0 - sin_half_sq
        b0 = cos_half_sq
        b1 = -2.0 * cos_half_sq
        b2 = cos_half_sq
        a0 = 1.0 + alpha
        a1 = -2.0 * cos_w0
        a2 = 1.0 - alpha
    elif filter_type == FILTER_LOW_PASS:
        sin_half_sq = math.sin(0.5 * w0) ** 2
        b0 = sin_half_sq
        b1 = 2.0 * sin_half_sq
        b2 = sin_half_sq
        a0 = 1.0 + alpha
        a1 = -2.0 * cos_w0
        a2 = 1.0 - alpha
    else:
        b0 = 1.0 + alpha * amplitude
        b1 = -2.0 * cos_w0
        b2 = 1.0 - alpha * amplitude
        a0 = 1.0 + alpha / amplitude
        a1 = -2.0 * cos_w0
        a2 = 1.0 - alpha / amplitude
    return b0, b1, b2, a0, a1, a2


def _biquad_coefficients(
    gain_db: float,
    q: float,
    fc: float,
    filter_type: str,
    sample_rate: float = SAMPLE_RATE,
) -> tuple[float, float, float, float, float, float]:
    """Return Vicanek (2016) Nyquist-matched biquad coefficients matching Rust SVF.

    Returns normalized `(b0, b1, b2, 1.0, a1, a2)` in lockstep with
    `rust-core/src/dsp/svf.rs`, falling back to exact bilinear RBJ coefficients
    only at extreme DC/Nyquist (`phi2 < 1e-10`) or degenerate boundaries.
    """
    filter_type = _normalize_filter_type(filter_type)
    q_safe = max(float(q), _MIN_SVF_Q)
    gain = float(gain_db)
    freq = float(fc)
    sr = float(sample_rate)

    w0 = 2.0 * math.pi * freq / sr
    f0 = 2.0 * freq / sr
    f0_sq = f0 * f0
    sh = math.sin(0.5 * w0)
    phi1 = sh * sh
    phi0 = 1.0 - phi1
    phi2 = 4.0 * phi0 * phi1
    if not math.isfinite(phi2) or phi2 < _VICANEK_PHI2_MIN:
        return _rbj_biquad_coefficients(gain, q_safe, freq, filter_type, sr)

    if filter_type == FILTER_PEAK:
        if abs(gain) < _UNITY_GAIN_EPS_DB:
            return 1.0, 0.0, 0.0, 1.0, 0.0, 0.0
        g_lin = 10.0 ** (abs(gain) / 20.0)
        a = math.sqrt(g_lin)
        a1, a2, s_plus = _vicanek_poles(w0, a * q_safe)
        big_a0 = s_plus * s_plus
        big_a1 = (1.0 - a1 + a2) ** 2
        one_minus_f0_sq = 1.0 - f0_sq
        term_sq = one_minus_f0_sq * one_minus_f0_sq
        num_term = a * f0 / q_safe
        den_term = f0 / (a * q_safe)
        h_nyq_sq = (term_sq + num_term * num_term) / (term_sq + den_term * den_term)
        g_sq = g_lin * g_lin
        big_b0 = big_a0
        big_b1 = big_a1 * h_nyq_sq
        denom_at_w0 = _vicanek_denom_sq_at(a2, s_plus, w0)
        big_b2 = (g_sq * denom_at_w0 - big_b0 * phi0 - big_b1 * phi1) / phi2
        solved = _solve_b_from_phi_basis(big_b0, big_b1, big_b2)
        if solved is None:
            return _rbj_biquad_coefficients(gain, q_safe, freq, filter_type, sr)
        b0, b1, b2 = solved
        if gain < 0.0:
            inverted = _invert_biquad(b0, b1, b2, a1, a2)
            if inverted is None:
                return _rbj_biquad_coefficients(gain, q_safe, freq, filter_type, sr)
            b0, b1, b2, a1, a2 = inverted
    elif filter_type == FILTER_LOW_SHELF:
        if abs(gain) < _UNITY_GAIN_EPS_DB:
            return 1.0, 0.0, 0.0, 1.0, 0.0, 0.0
        a = 10.0 ** (abs(gain) / 40.0)
        sa = math.sqrt(a)
        a1, a2, s_plus = _vicanek_poles(w0 / sa, q_safe)
        big_a0 = s_plus * s_plus
        big_a1 = (1.0 - a1 + a2) ** 2
        a_sq = a * a
        cross = sa * f0 / q_safe
        cross_sq = cross * cross
        num_real = a * f0_sq - 1.0
        den_real = f0_sq - a
        h_nyq_sq = (
            a_sq * (num_real * num_real + cross_sq) / (den_real * den_real + cross_sq)
        )
        big_b0 = a_sq * a_sq * big_a0
        big_b1 = h_nyq_sq * big_a1
        wm = min(w0, 0.5 * math.pi)
        u_sq = (wm / w0) ** 2
        num_m = (a - u_sq) ** 2 + (a / (q_safe * q_safe)) * u_sq
        den_m = (1.0 - a * u_sq) ** 2 + (a / (q_safe * q_safe)) * u_sq
        h_m_sq = a_sq * (num_m / den_m)
        shm = math.sin(0.5 * wm)
        phi1_m = shm * shm
        phi0_m = 1.0 - phi1_m
        phi2_m = 4.0 * phi0_m * phi1_m
        denom_at_wm = _vicanek_denom_sq_at(a2, s_plus, wm)
        big_b2 = (h_m_sq * denom_at_wm - big_b0 * phi0_m - big_b1 * phi1_m) / phi2_m
        solved = _solve_b_from_phi_basis(big_b0, big_b1, big_b2)
        if solved is None:
            return _rbj_biquad_coefficients(gain, q_safe, freq, filter_type, sr)
        b0, b1, b2 = solved
        if gain < 0.0:
            inverted = _invert_biquad(b0, b1, b2, a1, a2)
            if inverted is None:
                return _rbj_biquad_coefficients(gain, q_safe, freq, filter_type, sr)
            b0, b1, b2, a1, a2 = inverted
    elif filter_type == FILTER_HIGH_SHELF:
        if abs(gain) < _UNITY_GAIN_EPS_DB:
            return 1.0, 0.0, 0.0, 1.0, 0.0, 0.0
        a = 10.0 ** (abs(gain) / 40.0)
        sa = math.sqrt(a)
        a1, a2, s_plus = _vicanek_poles(w0 / sa, q_safe)
        big_a0 = s_plus * s_plus
        big_a1 = (1.0 - a1 + a2) ** 2
        inv_a_sq = 1.0 / (a * a)
        cross = sa * f0 / q_safe
        cross_sq = cross * cross
        num_real = a * f0_sq - 1.0
        den_real = f0_sq - a
        h_nyq_sq = (
            inv_a_sq
            * (num_real * num_real + cross_sq)
            / (den_real * den_real + cross_sq)
        )
        big_b0 = big_a0
        big_b1 = h_nyq_sq * big_a1
        wm = min(w0, 0.5 * math.pi)
        u_sq = (wm / w0) ** 2
        num_m = (a - u_sq) ** 2 + (a / (q_safe * q_safe)) * u_sq
        den_m = (1.0 - a * u_sq) ** 2 + (a / (q_safe * q_safe)) * u_sq
        h_m_sq = inv_a_sq * (num_m / den_m)
        shm = math.sin(0.5 * wm)
        phi1_m = shm * shm
        phi0_m = 1.0 - phi1_m
        phi2_m = 4.0 * phi0_m * phi1_m
        denom_at_wm = _vicanek_denom_sq_at(a2, s_plus, wm)
        big_b2 = (h_m_sq * denom_at_wm - big_b0 * phi0_m - big_b1 * phi1_m) / phi2_m
        solved = _solve_b_from_phi_basis(big_b0, big_b1, big_b2)
        if solved is None:
            return _rbj_biquad_coefficients(gain, q_safe, freq, filter_type, sr)
        b0, b1, b2 = solved
        if gain > 0.0:
            inverted = _invert_biquad(b0, b1, b2, a1, a2)
            if inverted is None:
                return _rbj_biquad_coefficients(gain, q_safe, freq, filter_type, sr)
            b0, b1, b2, a1, a2 = inverted
    elif filter_type == FILTER_LOW_PASS:
        a1, a2, s_plus = _vicanek_poles(w0, q_safe)
        big_a0 = s_plus * s_plus
        denom_at_w0 = _vicanek_denom_sq_at(a2, s_plus, w0)
        r1_sq = (q_safe * q_safe * denom_at_w0 - big_a0 * phi0) / phi1
        if not math.isfinite(r1_sq) or r1_sq < -_VICANEK_DISC_TOL * max(big_a0, 1.0e-30):
            return _rbj_biquad_coefficients(gain, q_safe, freq, filter_type, sr)
        r0 = s_plus
        r1 = math.sqrt(max(0.0, r1_sq))
        b0 = 0.5 * (r0 + r1)
        b1 = 0.5 * (r0 - r1)
        b2 = 0.0
    elif filter_type == FILTER_HIGH_PASS:
        a1, a2, s_plus = _vicanek_poles(w0, q_safe)
        denom_at_w0 = _vicanek_denom_sq_at(a2, s_plus, w0)
        b0 = math.sqrt(denom_at_w0) * q_safe / (4.0 * phi1)
        b1 = -2.0 * b0
        b2 = b0
    else:  # FILTER_NOTCH
        a1, a2, s_plus = _vicanek_poles(w0, q_safe)
        g_scale = s_plus / (4.0 * phi1)
        b0 = g_scale
        b1 = -2.0 * math.cos(w0) * g_scale
        b2 = g_scale

    if not _is_valid_svf_biquad(b0, b1, b2, a1, a2):
        return _rbj_biquad_coefficients(gain, q_safe, freq, filter_type, sr)
    return b0, b1, b2, 1.0, a1, a2


def _native_typed_response(
    freqs: np.ndarray,
    bands: list[tuple[str, float, float, float, int, bool]],
    sample_rate: float,
) -> np.ndarray | None:
    """Use the runtime EQ renderer when its native extension is available."""
    try:
        from mic_eq import CORE_AVAILABLE, eq_magnitude_response_v2
    except ImportError:
        return None
    # The native entry point implements the persisted 10-band EQ contract.
    # Short arbitrary filter collections use the equivalent Python calculation.
    if not CORE_AVAILABLE or len(bands) != 10:
        return None
    native_bands = [
        (
            "bell" if filter_type == FILTER_PEAK else filter_type,
            frequency_hz,
            gain_db,
            q,
            slope_db_per_octave,
            is_enabled,
        )
        for (
            filter_type,
            frequency_hz,
            gain_db,
            q,
            slope_db_per_octave,
            is_enabled,
        ) in bands
    ]
    return np.asarray(
        eq_magnitude_response_v2(freqs.tolist(), native_bands, sample_rate),
        dtype=float,
    )


def _pass_section_count(slope_db_per_octave: int) -> int:
    if slope_db_per_octave not in SUPPORTED_PASS_SLOPES_DB_PER_OCTAVE:
        raise ValueError(
            "pass filter slope must be one of "
            f"{SUPPORTED_PASS_SLOPES_DB_PER_OCTAVE} dB/octave"
        )
    return slope_db_per_octave // 12


def _predict_eq_response(
    freqs,
    gains,
    qs,
    center_freqs,
    filter_types: list[str] | tuple[str, ...] | None = None,
    *,
    slopes_db_per_octave: list[int] | tuple[int, ...] | None = None,
    enabled: list[bool] | tuple[bool, ...] | None = None,
    sample_rate: float = SAMPLE_RATE,
):
    """
    Predict how EQ settings affect frequency response.

    With no filter metadata this retains the legacy 10-band optimizer layout:
    shelves on bands zero and nine, bells in between. Typed callers can supply
    filter types, slopes, and enable flags; those use the native renderer when
    available and the same steady-state biquad sections as an offline fallback.
    The calculation does not model the live coefficient crossfade during edits.
    """
    try:
        sample_rate = float(sample_rate)
    except (TypeError, ValueError) as exc:
        raise ValueError("EQ response sample rate must be finite and positive") from exc
    if not np.isfinite(sample_rate) or sample_rate <= 0.0:
        raise ValueError("EQ response sample rate must be finite and positive")
    freqs_arr = np.asarray(freqs, dtype=float)
    if freqs_arr.ndim != 1 or not np.all(np.isfinite(freqs_arr)):
        raise ValueError("EQ response frequencies must be finite and one-dimensional")
    if np.any(freqs_arr < 0.0) or np.any(freqs_arr > sample_rate / 2.0):
        raise ValueError("EQ response frequencies must be between zero and Nyquist")
    gains_arr = np.asarray(gains, dtype=float)
    qs_arr = np.asarray(qs, dtype=float)
    centers_arr = np.asarray(center_freqs, dtype=float)
    if not (
        gains_arr.ndim == qs_arr.ndim == centers_arr.ndim == 1
        and gains_arr.size == qs_arr.size == centers_arr.size
    ):
        raise ValueError("gain, Q, and center frequency arrays must have the same length")
    if not (
        np.isfinite(gains_arr).all()
        and np.isfinite(qs_arr).all()
        and np.isfinite(centers_arr).all()
        and np.all(qs_arr > 0.0)
    ):
        raise ValueError("EQ gains, Q values, and center frequencies must be finite")
    typed = filter_types is not None
    if typed:
        filter_types = [_normalize_filter_type(str(value)) for value in filter_types]
    else:
        filter_types = _default_filter_types(gains_arr.size)
    if len(filter_types) != gains_arr.size:
        raise ValueError("filter_types length must match gains")
    if slopes_db_per_octave is None:
        slopes_db_per_octave = [12] * gains_arr.size
    if len(slopes_db_per_octave) != gains_arr.size:
        raise ValueError("slope length must match gains")
    if any(
        isinstance(value, bool) or not isinstance(value, (int, np.integer))
        for value in slopes_db_per_octave
    ):
        raise ValueError("typed EQ slopes must be integers")
    slopes = [int(value) for value in slopes_db_per_octave]
    if enabled is None:
        enabled = [True] * gains_arr.size
    if len(enabled) != gains_arr.size or any(
        not isinstance(value, (bool, np.bool_)) for value in enabled
    ):
        raise ValueError("enabled flags must match gains and contain booleans")
    enabled_flags = [bool(value) for value in enabled]
    if typed:
        if np.any(centers_arr < 20.0) or np.any(
            centers_arr > sample_rate / 2.0 - 1.0
        ):
            raise ValueError("typed EQ centers must be at least 20 Hz and below Nyquist by 1 Hz")
        if np.any(gains_arr < -12.0) or np.any(gains_arr > 12.0):
            raise ValueError("typed EQ gains must be between -12 and 12 dB")
        if np.any(qs_arr < 0.1) or np.any(qs_arr > 10.0):
            raise ValueError("typed EQ Q values must be between 0.1 and 10")
        if any(slope not in SUPPORTED_PASS_SLOPES_DB_PER_OCTAVE for slope in slopes):
            raise ValueError(
                "typed EQ slopes must be one of "
                f"{SUPPORTED_PASS_SLOPES_DB_PER_OCTAVE} dB/octave"
            )
    elif np.any(centers_arr <= 0.0) or np.any(centers_arr >= sample_rate / 2.0):
        raise ValueError("legacy EQ centers must be between zero and Nyquist")

    typed_bands = [
        (
            str(filter_type),
            float(center),
            float(gain),
            float(q),
            slope,
            enabled_flag,
        )
        for filter_type, center, gain, q, slope, enabled_flag in zip(
            filter_types,
            centers_arr,
            gains_arr,
            qs_arr,
            slopes,
            enabled_flags,
            strict=True,
        )
    ]
    if typed:
        native_response = _native_typed_response(freqs_arr, typed_bands, sample_rate)
        if native_response is not None:
            return native_response

    w = 2.0 * np.pi * freqs_arr / sample_rate
    sin_half_w = np.sin(0.5 * w)
    phi1 = sin_half_w * sin_half_w
    sin_w = np.sin(w)
    response_db = np.zeros_like(freqs_arr, dtype=float)

    for gain_db, q, fc, filter_type, slope, is_enabled in zip(
        gains_arr,
        qs_arr,
        centers_arr,
        filter_types,
        slopes,
        enabled_flags,
        strict=True,
    ):
        if not is_enabled:
            continue
        filter_type = _normalize_filter_type(str(filter_type))
        is_pass = filter_type in {FILTER_HIGH_PASS, FILTER_LOW_PASS}
        if not is_pass and _is_gain_filter(filter_type) and gain_db == 0.0:
            continue
        sections = _pass_section_count(slope) if is_pass else 1
        for section_index in range(sections):
            section_q = float(q)
            section_gain = float(gain_db)
            if is_pass:
                angle = (2 * section_index + 1) * np.pi / (2 * 2 * sections)
                section_q = float(1.0 / (2.0 * np.cos(angle)))
                section_gain = 0.0
            elif filter_type == FILTER_NOTCH:
                section_gain = 0.0
            b0, b1, b2, a0, a1, a2 = _biquad_coefficients(
                section_gain,
                section_q,
                float(fc),
                str(filter_type),
                sample_rate,
            )
            b0 /= a0
            b1 /= a0
            b2 /= a0
            a1 /= a0
            a2 /= a0
            # Evaluate e^(jw)*H(e^(jw)) using cos(w) = 1 - 2*sin^2(w/2) to avoid
            # low-frequency catastrophic cancellation in high-pass / notch zeros.
            numerator_real = (b0 + b1 + b2) - 2.0 * (b0 + b2) * phi1
            numerator_imag = (b0 - b2) * sin_w
            denominator_real = (1.0 + a1 + a2) - 2.0 * (1.0 + a2) * phi1
            denominator_imag = (1.0 - a2) * sin_w
            numerator_power = numerator_real**2 + numerator_imag**2
            denominator_power = denominator_real**2 + denominator_imag**2
            magnitude = np.sqrt(numerator_power / np.maximum(denominator_power, 1.0e-30))
            response_db += 20.0 * np.log10(np.maximum(magnitude, 1.0e-10))

    return response_db
