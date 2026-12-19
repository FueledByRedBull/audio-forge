"""Analysis signal operations.

Clamping, band means, resampling and peak detection run in the native core;
the Welch density stays in NumPy.
"""

from __future__ import annotations

import numpy as np

from ..mic_eq_core import band_mean, clamp, find_peaks_distance_prominence, resample_poly


def log_freq_quadrature_weights(freqs: np.ndarray) -> np.ndarray:
    """Normalized trapezoidal quadrature weights in log-frequency space.

    Matches uniform-per-octave weighting (equivalent to ``df / f`` for positive
    bins) and safely assigns zero weight to DC (``freq <= 0``).
    """
    f = np.asarray(freqs, dtype=float)
    if f.size == 0:
        return np.empty(0, dtype=float)
    if f.size == 1:
        return np.ones(1, dtype=float)
    valid = np.isfinite(f) & (f > 0.0)
    if int(np.count_nonzero(valid)) == 0:
        return np.full(f.shape, 1.0 / f.size, dtype=float)
    if int(np.count_nonzero(valid)) == 1:
        out = np.zeros(f.shape, dtype=float)
        out[valid] = 1.0
        return out

    order = np.argsort(np.where(valid, f, -np.inf), kind="stable")
    valid_sorted = valid[order]
    pos_indices = np.flatnonzero(valid_sorted)
    log_pos = np.log(f[order[pos_indices]])
    widths = np.zeros(pos_indices.size, dtype=float)
    widths[0] = max(0.0, float(log_pos[1] - log_pos[0]))
    widths[-1] = max(0.0, float(log_pos[-1] - log_pos[-2]))
    if pos_indices.size > 2:
        widths[1:-1] = np.maximum(0.0, 0.5 * (log_pos[2:] - log_pos[:-2]))
    weights = np.zeros(f.shape, dtype=float)
    weights[order[pos_indices]] = widths
    total = float(np.sum(weights))
    if total <= 0.0 or not np.isfinite(total):
        out = np.zeros(f.shape, dtype=float)
        out[valid] = 1.0 / float(np.count_nonzero(valid))
        return out
    return weights / total


def weighted_quantile(
    values: np.ndarray,
    weights: np.ndarray,
    quantile: float,
) -> float:
    """Weighted quantile in ``[0, 1]`` for 1-D finite arrays."""
    vals = np.asarray(values, dtype=float).reshape(-1)
    wts = np.asarray(weights, dtype=float).reshape(-1)
    if vals.size == 0:
        return 0.0
    if vals.size == 1:
        return float(vals[0])
    finite = np.isfinite(vals) & np.isfinite(wts) & (wts > 0.0)
    if not np.any(finite):
        return float(np.quantile(vals[np.isfinite(vals)], quantile)) if np.any(np.isfinite(vals)) else 0.0
    vals = vals[finite]
    wts = wts[finite]
    order = np.argsort(vals, kind="stable")
    vals = vals[order]
    wts = wts[order]
    cdf = np.cumsum(wts)
    cdf /= cdf[-1]
    return float(np.interp(float(np.clip(quantile, 0.0, 1.0)), cdf, vals))


def snr_reliability_weight(snr_db: float | np.ndarray) -> float | np.ndarray:
    """Smooth Wiener-based SNR reliability in ``[0, 1]``: ``(snr / (1 + snr))^2``.

    Suppresses low SNR (``< 0 dB`` -> ``< 0.25``) and approaches ``1.0`` smoothly
    for clean speech (``>= 15 dB`` -> ``>= 0.94``). NaN or ``-inf`` maps to ``0.0``.
    """
    is_scalar = np.ndim(snr_db) == 0
    arr = np.asarray(snr_db, dtype=float)
    finite = np.isfinite(arr)
    clipped = np.clip(np.where(finite, arr, -60.0), -60.0, 60.0)
    snr_lin = np.power(10.0, clipped / 10.0)
    wiener = snr_lin / (1.0 + snr_lin)
    weight = np.where(finite, wiener * wiener, np.where(np.isposinf(arr), 1.0, 0.0))
    if is_scalar:
        return float(weight)
    return weight


def welch_hamming_density(
    samples: np.ndarray, sample_rate: float, nperseg: int, noverlap: int
) -> tuple[np.ndarray, np.ndarray]:
    """Return the 1-D, constant-detrended Hamming Welch density used by EQ."""
    values = np.asarray(samples, dtype=np.float64)
    if values.ndim != 1:
        raise ValueError("audio spectrum input must be one-dimensional")
    if sample_rate <= 0 or nperseg < 1 or values.size < nperseg:
        raise ValueError("sample rate and segment size must fit the input")
    if noverlap < 0 or noverlap >= nperseg:
        raise ValueError("noverlap must be in [0, nperseg)")

    frames = np.lib.stride_tricks.sliding_window_view(values, nperseg)[
        :: nperseg - noverlap
    ]
    frames = frames - frames.mean(axis=1, keepdims=True)
    window = 0.54 - 0.46 * np.cos(2.0 * np.pi * np.arange(nperseg) / nperseg)
    scale = sample_rate * np.sum(window * window)
    psd = np.abs(np.fft.rfft(frames * window, axis=1)) ** 2 / scale
    if nperseg % 2 == 0:
        psd[:, 1:-1] *= 2.0
    else:
        psd[:, 1:] *= 2.0
    return np.fft.rfftfreq(nperseg, 1.0 / sample_rate), psd.mean(axis=0)


__all__ = [
    "band_mean",
    "clamp",
    "find_peaks_distance_prominence",
    "log_freq_quadrature_weights",
    "resample_poly",
    "snr_reliability_weight",
    "weighted_quantile",
    "welch_hamming_density",
]
