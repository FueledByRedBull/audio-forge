"""Conservative low-mid dynamic mud detector and proposer for Auto-EQ."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import numpy as np

from ...config_parts.settings import EQ_DYNAMIC_BOUNDS
from ..signal_processing import log_freq_quadrature_weights
from ..vad import map_causal_vad_probabilities

MUD_MIN_HZ = 125.0
MUD_MAX_HZ = 280.0
MID_MIN_HZ = 500.0
MID_MAX_HZ = 2000.0
MIN_CAPTURE_CONFIDENCE = 0.55
MIN_GLOBAL_SNR_DB = 10.0
MIN_ACTIVE_FRAMES = 12
FRAME_DURATION_S = 0.040
HOP_DURATION_S = 0.020
MUD_BAND_INDEX = 1
MUD_DEFAULT_FREQ_HZ = 160.0
MUD_FREQ_MIN_HZ = 130.0
MUD_FREQ_MAX_HZ = 260.0
MUD_THRESHOLD_MIN_DB = -34.0
MUD_THRESHOLD_MAX_DB = -14.0
MUD_RANGE_MIN_MAG_DB = 1.5
MUD_RANGE_MAX_MAG_DB = 3.5
MUD_ATTACK_MS = 18.0
MUD_RELEASE_MS = 130.0
DETECTOR_BLOCK_DURATION_S = 0.002
DETECTOR_ENV_FLOOR_SQ = 1e-30
DETECTOR_LEVEL_FLOOR_SQ = 1e-12
MIN_BIQUAD_FREQUENCY_HZ = 1e-3
NYQUIST_FRACTION_MAX = 0.5 * (1.0 - 1e-9)
F0_MIN_HZ = 70.0
F0_MAX_HZ = 320.0
F0_VOICED_CORR_MIN = 0.55
F0_MAX_ANALYSIS_FRAMES = 200
F0_GUARD_OCTAVES = 0.25


def _rbj_bandpass_coeffs(
    frequency_hz: float,
    q: float,
    sample_rate: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Return constant-0-dB-peak RBJ BandPass coefficients matching ``eq.rs``/``biquad.rs``."""
    sr = float(sample_rate)
    max_freq = max(MIN_BIQUAD_FREQUENCY_HZ, sr * NYQUIST_FRACTION_MAX)
    freq = float(np.clip(frequency_hz, MIN_BIQUAD_FREQUENCY_HZ, max_freq))
    q_det = float(np.clip(q, 0.5, 6.0))
    omega = 2.0 * math.pi * freq / sr
    sin_omega = math.sin(omega)
    cos_omega = math.cos(omega)
    alpha = sin_omega / (2.0 * q_det)
    a0 = 1.0 + alpha
    b = np.array([alpha / a0, 0.0, -alpha / a0], dtype=np.float64)
    a = np.array([1.0, -2.0 * cos_omega / a0, (1.0 - alpha) / a0], dtype=np.float64)
    return b, a


def _filter_biquad(
    audio: np.ndarray,
    b: np.ndarray,
    a: np.ndarray,
) -> np.ndarray:
    """Filter 1-D audio with a stable second-order IIR section in pure NumPy.

    Uses overlap-add linear convolution with the truncated impulse response so
    runtime builds do not depend on ``scipy`` (excluded from packaged bundles).
    """
    x = np.asarray(audio, dtype=np.float64).reshape(-1)
    if x.size == 0:
        return np.empty(0, dtype=np.float64)

    a0 = float(a[0])
    b_norm = np.asarray(b, dtype=np.float64) / a0
    a_norm = np.asarray(a, dtype=np.float64) / a0
    pole_radius = math.sqrt(max(float(a_norm[2]), 0.0))
    if 0.0 < pole_radius < 1.0:
        # Decay below -120 dB so circular/truncation error stays negligible.
        tail_len = int(math.ceil(math.log(1e-6) / math.log(pole_radius)))
        tail_len = max(1, min(tail_len, 262_144))
    else:
        tail_len = 1

    # Evaluate the causal impulse response without wrap-around aliasing.
    n_h = 1 << (max(2 * tail_len, 256) - 1).bit_length()
    omega = 2.0 * np.pi * np.fft.rfftfreq(n_h)
    z_inv = np.exp(-1j * omega)
    z_inv2 = z_inv * z_inv
    h_freq = (b_norm[0] + b_norm[1] * z_inv + b_norm[2] * z_inv2) / (
        a_norm[0] + a_norm[1] * z_inv + a_norm[2] * z_inv2
    )
    ir = np.fft.irfft(h_freq, n=n_h)[:tail_len]

    n_fft = 1 << (max(4 * tail_len, 16_384) - 1).bit_length()
    step = n_fft - tail_len + 1
    ir_fft = np.fft.rfft(ir, n=n_fft)
    out = np.zeros(x.size + tail_len - 1, dtype=np.float64)
    for start in range(0, x.size, step):
        end = min(start + step, x.size)
        chunk = x[start:end]
        conv = np.fft.irfft(np.fft.rfft(chunk, n=n_fft) * ir_fft, n=n_fft)
        valid_len = min(out.size - start, n_fft)
        out[start : start + valid_len] += conv[:valid_len]
    return out[: x.size]


def _detector_envelope_db(
    audio: np.ndarray,
    sample_rate: float,
    frequency_hz: float,
    q: float,
    attack_ms: float,
    release_ms: float,
    frame_ends: np.ndarray,
    frame_size: int | None = None,
) -> np.ndarray:
    """Estimate the ``eq.rs`` dynamic sidechain envelope level (dBFS) per frame."""
    sr = float(sample_rate)
    b, a = _rbj_bandpass_coeffs(frequency_hz, q, sr)
    sc = _filter_biquad(audio, b, a)
    if sc.size == 0 or frame_ends.size == 0:
        return np.empty(0, dtype=np.float64)

    inst_sq = sc * sc
    block_len = max(1, int(round(sr * DETECTOR_BLOCK_DURATION_S)))
    num_full = inst_sq.size // block_len
    rem = inst_sq.size % block_len
    if num_full > 0:
        block_sq = inst_sq[: num_full * block_len].reshape(num_full, block_len).mean(axis=1)
        if rem > 0:
            tail_mean = float(np.mean(inst_sq[num_full * block_len :]))
            block_sq = np.append(block_sq, tail_mean)
    else:
        block_sq = np.array([float(np.mean(inst_sq))], dtype=np.float64)

    dt = block_len / sr
    # Match `eq.rs`'s `power_envelope_time_constant_to_coeff`: power tracks E(t)^2,
    # so `tau_power = max(0.5 * tau_amp, 0.001 ms)` yields exact -8.6859 dB per tau
    # and guards subnormal positive values against division by zero.
    atk_tau_s = max(0.5 * attack_ms, 0.001) / 1000.0 if attack_ms > 0.0 else 0.0
    rel_tau_s = max(0.5 * release_ms, 0.001) / 1000.0 if release_ms > 0.0 else 0.0
    atk = math.exp(-dt / atk_tau_s) if atk_tau_s > 0.0 else 0.0
    rel = math.exp(-dt / rel_tau_s) if rel_tau_s > 0.0 else 0.0
    dt_tail = (rem / sr) if rem > 0 else dt
    atk_tail = math.exp(-dt_tail / atk_tau_s) if atk_tau_s > 0.0 else 0.0
    rel_tail = math.exp(-dt_tail / rel_tau_s) if rel_tau_s > 0.0 else 0.0

    env_sq = 0.0
    env_blocks = np.empty(block_sq.size, dtype=np.float64)
    last_idx = block_sq.size - 1
    for idx, raw_val in enumerate(block_sq):
        val = float(raw_val)
        if rem > 0 and idx == last_idx:
            coeff = atk_tail if val > env_sq else rel_tail
        else:
            coeff = atk if val > env_sq else rel
        env_sq = coeff * env_sq + (1.0 - coeff) * val
        if env_sq < DETECTOR_ENV_FLOOR_SQ or not math.isfinite(env_sq):
            env_sq = 0.0
        env_blocks[idx] = env_sq

    eff_frame_size = (
        int(frame_size)
        if frame_size is not None
        else max(256, int(round(sr * FRAME_DURATION_S)))
    )
    frame_centers = np.asarray(frame_ends, dtype=np.int64) - eff_frame_size // 2
    block_indices = np.clip(frame_centers // block_len, 0, env_blocks.size - 1)
    env_sq_frames = env_blocks[block_indices]
    return 10.0 * np.log10(np.maximum(env_sq_frames, DETECTOR_LEVEL_FLOOR_SQ))


def _estimate_voiced_f0_hz(
    active_frames: np.ndarray,
    sample_rate: float,
) -> float | None:
    """Estimate median voiced fundamental frequency (Hz) via FFT autocorrelation."""
    frames = np.asarray(active_frames, dtype=np.float64)
    sr = float(sample_rate)
    if frames.ndim != 2 or frames.shape[0] == 0 or frames.shape[1] < 16 or sr <= 0.0:
        return None

    frame_size = frames.shape[1]
    lag_min = max(1, int(sr / F0_MAX_HZ))
    lag_max = min(frame_size // 2, int(sr / F0_MIN_HZ))
    if lag_min >= lag_max:
        return None

    if frames.shape[0] > F0_MAX_ANALYSIS_FRAMES:
        indices = np.linspace(0, frames.shape[0] - 1, F0_MAX_ANALYSIS_FRAMES, dtype=int)
        sampled = frames[indices]
    else:
        sampled = frames

    sampled = sampled - np.mean(sampled, axis=1, keepdims=True)
    n_fft = 1 << (2 * frame_size - 1).bit_length()
    spectrum = np.fft.rfft(sampled, n=n_fft, axis=1)
    power = spectrum.real * spectrum.real + spectrum.imag * spectrum.imag
    autocorr = np.fft.irfft(power, n=n_fft, axis=1)[:, : lag_max + 1]

    f0_estimates: list[float] = []
    for row in autocorr:
        r0 = float(row[0])
        if not math.isfinite(r0) or r0 <= 1e-12:
            continue
        rn = row / r0
        search = rn[lag_min : lag_max + 1]
        rel_idx = int(np.argmax(search))
        peak = float(search[rel_idx])
        if not math.isfinite(peak) or peak < F0_VOICED_CORR_MIN:
            continue
        idx = lag_min + rel_idx
        lag = float(idx)
        if lag_min < idx < lag_max:
            left = float(rn[idx - 1])
            center = float(rn[idx])
            right = float(rn[idx + 1])
            denom = left - 2.0 * center + right
            if math.isfinite(denom) and abs(denom) > 1e-12:
                delta = 0.5 * (left - right) / denom
                if -0.5 <= delta <= 0.5:
                    lag = float(idx) + delta
        if lag > 0.0:
            f0_hz = float(np.clip(sr / lag, F0_MIN_HZ, F0_MAX_HZ))
            f0_estimates.append(f0_hz)

    min_voiced = max(3, min(6, max(3, sampled.shape[0] // 4)))
    if len(f0_estimates) < min_voiced:
        return None
    return float(np.median(f0_estimates))


def _finite_float(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.number)):
        return None
    parsed = float(value)
    return parsed if math.isfinite(parsed) else None


def _global_snr_db(eq_settings: Mapping[str, Any]) -> float | None:
    for key in ("noise_referenced_snr_db", "spectrum_snr_db", "global_snr_db"):
        parsed = _finite_float(eq_settings.get(key))
        if parsed is not None:
            return parsed
    return None


def _within_dynamic_bounds(
    *,
    threshold_db: float,
    range_db: float,
    attack_ms: float,
    release_ms: float,
) -> bool:
    checks = (
        ("dynamic_threshold_db", threshold_db),
        ("dynamic_range_db", range_db),
        ("dynamic_attack_ms", attack_ms),
        ("dynamic_release_ms", release_ms),
    )
    for key, value in checks:
        lo, hi = EQ_DYNAMIC_BOUNDS[key]
        if not (math.isfinite(value) and lo <= value <= hi):
            return False
    return True


def propose_dynamic_mud_band(
    audio_data: np.ndarray,
    sample_rate: float,
    freqs: np.ndarray,
    measured_db: np.ndarray,
    target_db: np.ndarray,
    eq_settings: Mapping[str, Any],
    vad_probabilities: np.ndarray | None = None,
) -> dict[str, Any] | None:
    """Propose a conservative dynamic cut for bursty low-mid proximity boom/mud.

    Returns a JSON-serializable proposal dict targeting tone band 1, or ``None``
    when static Auto-EQ abstains, capture confidence/SNR is insufficient, or the
    recording lacks clear low-mid excess plus bursty surges.
    """
    if not bool(eq_settings.get("apply_recommended", False)):
        return None

    capture_confidence = _finite_float(eq_settings.get("capture_confidence"))
    if capture_confidence is None or capture_confidence < MIN_CAPTURE_CONFIDENCE:
        return None

    global_snr_db = _global_snr_db(eq_settings)
    if global_snr_db is not None and global_snr_db < MIN_GLOBAL_SNR_DB:
        return None

    sr = _finite_float(sample_rate)
    if sr is None or sr < 8000.0:
        return None

    audio = np.asarray(audio_data, dtype=np.float64).reshape(-1)
    freqs_arr = np.asarray(freqs, dtype=np.float64).reshape(-1)
    measured_arr = np.asarray(measured_db, dtype=np.float64).reshape(-1)
    target_arr = np.asarray(target_db, dtype=np.float64).reshape(-1)
    if (
        audio.size == 0
        or not np.all(np.isfinite(audio))
        or freqs_arr.size == 0
        or freqs_arr.shape != measured_arr.shape
        or freqs_arr.shape != target_arr.shape
    ):
        return None

    mud_mask = (
        np.isfinite(freqs_arr)
        & (freqs_arr >= MUD_MIN_HZ)
        & (freqs_arr <= MUD_MAX_HZ)
        & np.isfinite(measured_arr)
        & np.isfinite(target_arr)
    )
    if not np.any(mud_mask):
        return None

    mud_freqs = freqs_arr[mud_mask]
    excess_db = measured_arr[mud_mask] - target_arr[mud_mask]
    peak_idx = int(np.argmax(excess_db))
    peak_excess_db = float(excess_db[peak_idx])
    if not math.isfinite(peak_excess_db) or peak_excess_db < 1.5:
        return None

    mud_weights = log_freq_quadrature_weights(mud_freqs)
    weighted_excess_db = float(np.sum(mud_weights * excess_db))
    raw_peak_freq = float(mud_freqs[peak_idx])
    if math.isfinite(raw_peak_freq) and raw_peak_freq > 0.0:
        frequency_hz = float(
            np.clip(round(raw_peak_freq / 5.0) * 5.0, MUD_FREQ_MIN_HZ, MUD_FREQ_MAX_HZ)
        )
    else:
        frequency_hz = MUD_DEFAULT_FREQ_HZ

    frame_size = max(256, int(round(sr * FRAME_DURATION_S)))
    hop_size = max(128, int(round(sr * HOP_DURATION_S)))
    if audio.size < frame_size:
        return None

    frames = np.lib.stride_tricks.sliding_window_view(audio, frame_size)[::hop_size]
    if frames.shape[0] < MIN_ACTIVE_FRAMES:
        return None

    frame_power = np.mean(frames * frames, axis=1)
    frame_db = 10.0 * np.log10(np.maximum(frame_power, 1e-12))
    frame_ends = np.arange(frames.shape[0], dtype=int) * hop_size + frame_size

    frame_vad = map_causal_vad_probabilities(
        vad_probabilities,
        frame_ends,
        int(round(sr)),
    )
    if frame_vad is not None and int(np.count_nonzero(frame_vad >= 0.5)) >= MIN_ACTIVE_FRAMES:
        active_mask = frame_vad >= 0.5
    else:
        p10 = float(np.percentile(frame_db, 10.0))
        p90 = float(np.percentile(frame_db, 90.0))
        energy_threshold_db = max(-60.0, min(p10 + 6.0, p90 - 12.0))
        active_mask = frame_db >= energy_threshold_db

    if int(np.count_nonzero(active_mask)) < MIN_ACTIVE_FRAMES:
        return None

    fft_freqs = np.fft.rfftfreq(frame_size, 1.0 / sr)
    fft_mud_mask = (fft_freqs >= MUD_MIN_HZ) & (fft_freqs <= MUD_MAX_HZ)
    fft_mid_mask = (fft_freqs >= MID_MIN_HZ) & (fft_freqs <= MID_MAX_HZ)
    if not np.any(fft_mud_mask) or not np.any(fft_mid_mask):
        return None

    active_frames = frames[active_mask]
    active_frames = active_frames - np.mean(active_frames, axis=1, keepdims=True)
    f0_hz = _estimate_voiced_f0_hz(active_frames, sr)
    if (
        f0_hz is not None
        and math.isfinite(raw_peak_freq)
        and raw_peak_freq > 0.0
        and abs(math.log2(raw_peak_freq / f0_hz)) < F0_GUARD_OCTAVES
    ):
        guard_keep = np.abs(np.log2(np.maximum(mud_freqs, 1e-9) / f0_hz)) >= F0_GUARD_OCTAVES
        if not np.any(guard_keep):
            return None
        mud_freqs = mud_freqs[guard_keep]
        excess_db = excess_db[guard_keep]
        peak_idx = int(np.argmax(excess_db))
        peak_excess_db = float(excess_db[peak_idx])
        if not math.isfinite(peak_excess_db) or peak_excess_db < 1.5:
            return None
        mud_weights = log_freq_quadrature_weights(mud_freqs)
        weighted_excess_db = float(np.sum(mud_weights * excess_db))
        raw_peak_freq = float(mud_freqs[peak_idx])
        if math.isfinite(raw_peak_freq) and raw_peak_freq > 0.0:
            frequency_hz = float(
                np.clip(round(raw_peak_freq / 5.0) * 5.0, MUD_FREQ_MIN_HZ, MUD_FREQ_MAX_HZ)
            )
        else:
            frequency_hz = MUD_DEFAULT_FREQ_HZ

    window = np.hanning(frame_size)
    window_energy = float(np.sum(window * window))
    if window_energy <= 0.0:
        return None

    spectrum_power = np.square(np.abs(np.fft.rfft(active_frames * window, axis=1)))
    one_sided = np.full(fft_freqs.shape, 2.0, dtype=np.float64)
    one_sided[0] = 1.0
    if frame_size % 2 == 0:
        one_sided[-1] = 1.0
    # Parseval normalization: band power directly approximates time-domain band RMS (dBFS).
    norm = float(frame_size) * window_energy
    band_psd = (spectrum_power * one_sided) / norm

    mud_frame_ms = np.sum(band_psd[:, fft_mud_mask], axis=1)
    mid_frame_ms = np.sum(band_psd[:, fft_mid_mask], axis=1)
    mud_frame_db = 10.0 * np.log10(np.maximum(mud_frame_ms, 1e-12))
    mid_frame_db = 10.0 * np.log10(np.maximum(mid_frame_ms, 1e-12))

    mud_to_mid_db = mud_frame_db - mid_frame_db
    mud_burst_db = float(
        np.percentile(mud_to_mid_db, 90.0) - np.percentile(mud_to_mid_db, 50.0)
    )
    if not math.isfinite(mud_burst_db):
        return None

    triggered = (
        (mud_burst_db >= 4.5 and peak_excess_db >= 1.5)
        or (peak_excess_db >= 3.5 and mud_burst_db >= 3.0)
    )
    if not triggered:
        return None

    excess_prominence = max(0.0, peak_excess_db - weighted_excess_db)
    q = round(float(np.clip(1.6 + 0.2 * excess_prominence, 1.3, 2.0)), 2)
    attack_ms = MUD_ATTACK_MS
    release_ms = MUD_RELEASE_MS

    det_env_db = _detector_envelope_db(
        audio,
        sr,
        frequency_hz,
        q,
        attack_ms,
        release_ms,
        frame_ends,
        frame_size=frame_size,
    )
    if det_env_db.size != active_mask.size:
        return None
    active_det_db = det_env_db[active_mask]
    mud_sidechain_p75_db = float(np.percentile(active_det_db, 75.0))
    if not math.isfinite(mud_sidechain_p75_db):
        return None

    threshold_db = float(
        np.clip(
            round(mud_sidechain_p75_db * 2.0) / 2.0,
            MUD_THRESHOLD_MIN_DB,
            MUD_THRESHOLD_MAX_DB,
        )
    )
    raw_range_mag = (
        1.2
        + 0.35 * max(0.0, peak_excess_db - 1.5)
        + 0.25 * max(0.0, mud_burst_db - 3.0)
    )
    range_db = -float(
        round(
            np.clip(raw_range_mag, MUD_RANGE_MIN_MAG_DB, MUD_RANGE_MAX_MAG_DB) * 2.0
        )
        / 2.0
    )

    if not _within_dynamic_bounds(
        threshold_db=threshold_db,
        range_db=range_db,
        attack_ms=attack_ms,
        release_ms=release_ms,
    ):
        return None

    proposal: dict[str, Any] = {
        "enabled": True,
        "band_index": MUD_BAND_INDEX,
        "frequency_hz": frequency_hz,
        "q": q,
        "threshold_db": threshold_db,
        "range_db": range_db,
        "attack_ms": attack_ms,
        "release_ms": release_ms,
        "peak_excess_db": round(peak_excess_db, 2),
        "mud_burst_db": round(mud_burst_db, 2),
        "reason": "low-mid proximity boom detected",
    }
    if f0_hz is not None:
        proposal["estimated_f0_hz"] = round(f0_hz, 1)
    return proposal


__all__ = ["propose_dynamic_mud_band"]
