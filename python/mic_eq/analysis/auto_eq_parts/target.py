"""Target curve interpolation for Auto-EQ."""

import numpy as np

from mic_eq.config import EQ_FREQUENCIES, TARGET_CURVES

from ..signal_processing import (
    band_mean as _band_mean,
    log_freq_quadrature_weights,
)

# Documented long-term average speech spectrum (LTASS) reference values from
# evaluation/auto-eq-tone-layer-2026-10-report.json (~-6.0 dB/oct roll-off).
LTASS_BODY_PRESENCE_DB = 14.5
LTASS_SIBILANCE_PRESENCE_DB = -11.3
LTASS_TILT_DB_PER_OCTAVE = -6.0


def _weighted_band_mean(
    freqs: np.ndarray,
    values: np.ndarray,
    low_hz: float,
    high_hz: float,
) -> float:
    """Compute a log-frequency quadrature-weighted band mean with safe fallback."""
    mask = (freqs >= low_hz) & (freqs <= high_hz) & np.isfinite(values)
    if int(np.count_nonzero(mask)) < 2:
        return _band_mean(freqs, values, low_hz, high_hz)
    band_freqs = freqs[mask]
    band_values = values[mask]
    weights = log_freq_quadrature_weights(band_freqs)
    total = float(np.sum(weights))
    if weights.size != band_values.size or total <= 0.0 or not np.isfinite(total):
        return _band_mean(freqs, values, low_hz, high_hz)
    return float(np.dot(weights, band_values) / total)


def _adaptive_voice_offsets(
    freqs: np.ndarray,
    measured_db: np.ndarray,
) -> np.ndarray:
    """Derive bounded identity-preserving target offsets from measured voice balance."""
    if measured_db.size == 0:
        return np.zeros_like(freqs, dtype=float)

    body_db = _weighted_band_mean(freqs, measured_db, 180.0, 800.0)
    presence_db = _weighted_band_mean(freqs, measured_db, 1200.0, 3500.0)
    sibilance_db = _weighted_band_mean(freqs, measured_db, 5500.0, 8500.0)
    low_mid_balance = float(
        np.tanh(((body_db - presence_db) - LTASS_BODY_PRESENCE_DB) / 8.0)
    )
    sibilance_ratio = float(
        np.tanh(((sibilance_db - presence_db) - LTASS_SIBILANCE_PRESENCE_DB) / 7.0)
    )

    voice_mask = (
        (freqs >= 100.0)
        & (freqs <= 8000.0)
        & np.isfinite(freqs)
        & np.isfinite(measured_db)
    )
    tilt_db_per_octave = LTASS_TILT_DB_PER_OCTAVE
    if int(np.count_nonzero(voice_mask)) >= 2:
        voice_freqs = freqs[voice_mask]
        xv = np.log2(np.clip(voice_freqs, 20.0, None))
        yv = measured_db[voice_mask]
        wv = log_freq_quadrature_weights(voice_freqs)
        w_sum = float(np.sum(wv))
        if w_sum > 0.0 and np.isfinite(w_sum):
            wv = wv / w_sum
            x_mean = float(np.dot(wv, xv))
            y_mean = float(np.dot(wv, yv))
            xc = xv - x_mean
            yc = yv - y_mean
            denom = float(np.dot(wv, xc * xc))
            if denom > 0.0:
                tilt_db_per_octave = float(np.dot(wv, xc * yc) / denom)
    tilt_norm = float(
        np.tanh((tilt_db_per_octave - LTASS_TILT_DB_PER_OCTAVE) / 4.0)
    )

    offsets = np.zeros_like(freqs, dtype=float)
    # Preserve speaker identity by keeping adaptive offsets small and broad.
    warmth_offset = np.clip(-0.9 * low_mid_balance, -1.2, 1.2)
    presence_offset = np.clip(0.8 * low_mid_balance - 0.5 * tilt_norm, -1.5, 1.5)
    sibilance_offset = np.clip(-1.2 * sibilance_ratio, -1.8, 1.2)

    safe_freqs = np.clip(freqs, 20.0, None)
    offsets += warmth_offset * np.exp(
        -((np.log2(safe_freqs / 350.0)) ** 2) / (2 * 0.8**2)
    )
    offsets += presence_offset * np.exp(
        -((np.log2(safe_freqs / 2200.0)) ** 2) / (2 * 0.9**2)
    )
    offsets += sibilance_offset * np.exp(
        -((np.log2(safe_freqs / 7000.0)) ** 2) / (2 * 0.65**2)
    )
    return np.clip(offsets, -2.0, 2.0)


def get_target_curve(
    freqs, target_preset="broadcast", measured_db=None, target_mode="adaptive"
):
    """
    Get target curve values at specified frequencies.

    Args:
        freqs: Frequency array (Hz)
        target_preset: Target curve name ('broadcast', 'podcast', 'streaming', 'warm', 'flat')
        target_mode: 'adaptive' applies a bounded reference-free tone layer
            (flat is neutral); 'static' uses the catalog curve exactly.

    Returns:
        target_db: Target dB values at each frequency
    """
    if target_preset not in TARGET_CURVES:
        raise ValueError(f"Unknown target preset: {target_preset}")
    target_mode = str(target_mode or "adaptive").strip().lower()
    if target_mode not in {"adaptive", "static"}:
        raise ValueError(f"Unknown target mode: {target_mode}")

    target_curve = TARGET_CURVES[target_preset]

    # Interpolate target curve to requested frequencies
    freqs = np.asarray(freqs, dtype=float)
    target_db = np.interp(
        freqs,
        EQ_FREQUENCIES,
        target_curve.band_targets,
        left=target_curve.band_targets[0],
        right=target_curve.band_targets[-1],
    )
    if target_mode == "adaptive" and measured_db is not None:
        # The catalog is a listening-style preference, not a microphone
        # transfer-function measurement. Keep the automatic tone layer small
        # enough that speech formants remain the speaker's own.
        target_db = np.clip(target_db * 0.4, -2.0, 2.0)
        measured_arr = np.asarray(measured_db, dtype=float)
        if measured_arr.shape == freqs.shape and target_preset not in {"flat", "warm"}:
            target_db = target_db + _adaptive_voice_offsets(
                freqs,
                measured_arr,
            )
        target_db = np.clip(target_db, -2.0, 2.0)

    return target_db
