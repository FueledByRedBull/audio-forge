"""Uncertainty-aware Auto Voice Setup analysis and combined DSP validation.

Recommendations use energy-VAD-masked speech, BS.1770 K-weighted momentary and
three-second short-term loudness, active loudness spread, and robust band-energy
summaries. Candidate settings are checked through the offline DSP simulator
before the UI offers to apply them.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import KW_ONLY, asdict, dataclass
from typing import Any, NamedTuple

import numpy as np

from .auto_eq import analyze_auto_eq, simulate_candidate_chain
from .auto_eq_parts.headroom import _typed_eq_payload
from .cancellation import AnalysisCancelled, check_analysis_cancelled
from .compressor_calibration import (
    _COMPRESSOR_P95_TARGET_TOLERANCE_DB,
    _calibrate_compressor_threshold,
    _compressor_p95_target_status,
    normalise_limiter_settings,
    normalise_warmth_settings,
)
from .deesser_fusion import (
    CLIP_FEATURE_NAMES,
    ENABLE_PROBABILITY_THRESHOLD,
    MODEL_VERSION as DEESSER_MODEL_VERSION,
    persistent_shape_evidence,
    predict_clip_probability,
    predict_frame_probabilities,
)
from ..mic_eq_core import (
    HEADROOM_TARGET_DB,
    LIMITER_GAIN_REDUCTION_WARN_DB,
    NATIVE_SAFETY_METRICS,
    TRUE_PEAK_GAIN_REDUCTION_WARN_DB,
    headroom_excess_db,
    is_headroom_safe,
)
from .signal_processing import (
    band_mean as _band_mean,
    clamp as _clamp,
    resample_poly,
    snr_reliability_weight,
)
from .noise_reference import (
    MIN_NOISE_DURATION_S,
    SILENT_REFERENCE_REASON,
    CaptureMetadata,
    analyze_noise_reference,
)
from .joint_tuning import tune_gate_suppression_dynamics
from .listening_comparison import _chain_settings as _comparison_chain_settings
from .spectrum import (
    analyze_voice_spectrum,
    smooth_spectrum_perceptual,
)
from .vad import (
    VAD_SPEECH_EVIDENCE_THRESHOLD,
    VAD_STRONG_SPEECH_THRESHOLD,
    analyze_offline_vad,
    map_causal_vad_probabilities,
)
from ..config import (
    DeEsserSettings,
    EQ_FREQUENCIES,
    EQSettings,
    GateSettings,
    RNNoiseSettings,
    build_eq_candidate_settings,
)

NOISE_MIN_DURATION_S = MIN_NOISE_DURATION_S
SPEECH_MIN_DURATION_S = 3.0
FRAME_MS = 40.0
HOP_MS = 20.0
# Full-chain verification advises when noise suppression takes more than this many
# decibels off the voice's sibilants. Advice only. Qualified on held-out simulated
# users (ignored models/evaluation-details/voice-setup-verification-fix-2026-10/).
SUPPRESSOR_DULLING_THRESHOLD_DB = 6.0
SUPPRESSOR_DULLING_MIN_FRAMES = 8
_DULLING_FRAME, _DULLING_HOP = 1024, 512
# In full-chain verification with the noise suppressor enabled, the tonal check
# ("target error") measures a second render of the same takes through the same chain
# with only the suppressor switched off; every other finding comes from the real
# render. True is the shipped check; the switch exists so the tests and the
# evaluator can read the unbypassed render.
# Qualified on held-out simulated users in
# evaluation/voice-setup-verification-tonal-check-2026-10-report.json.
TONAL_CHECK_BYPASSES_SUPPRESSOR = True
# A raw capture is clipped when it holds full scale for CLIP_FLAT_TOP_S, or recurs
# at it more than CLIP_MAX_EVENTS times. On 12 real-speech takes the takes it
# accepts were hard-clipped by at most 0.5 dB, with a clipping error of -51.5 dB or
# less of the take's energy. It refuses some milder cases too (all 12 takes at +1 dB).
# It also accepts up to CLIP_MAX_EVENTS isolated clicks. Evidence and limits: ignored
# models/evaluation-details/capture-clip-rule-2026-10/README.md.
CLIP_LEVEL = 0.999
CLIP_FLAT_TOP_S = 0.000125
CLIP_MAX_EVENTS = 20

GATE_MODE_LABELS = {
    0: "Threshold Only",
    1: "VAD Assisted",
    2: "VAD Only",
}

DYNAMICS_PROFILES: dict[str, dict[str, float]] = {
    "gentle": {
        "target_p95_db": 2.0,
        "target_median_db": 0.7,
        "peak_cap_db": 6.0,
        "ratio_scale": 0.82,
    },
    "balanced": {
        "target_p95_db": 3.5,
        "target_median_db": 1.4,
        "peak_cap_db": 8.0,
        "ratio_scale": 1.0,
    },
    "dense": {
        "target_p95_db": 5.5,
        "target_median_db": 2.5,
        "peak_cap_db": 10.0,
        "ratio_scale": 1.22,
    },
}


def _bounded_quality_score(
    components: list[tuple[float, float]],
) -> float:
    """Combine bounded quality evidence without letting one metric dominate."""
    if not components:
        return 0.0
    values = np.asarray([np.clip(value, 0.0, 1.0) for value, _weight in components])
    weights = np.asarray([max(0.0, weight) for _value, weight in components])
    if float(np.sum(weights)) <= 0.0:
        return 0.0
    weights /= float(np.sum(weights))
    # A weighted geometric mean makes a genuinely weak prerequisite visible,
    # unlike an arithmetic score that can hide it behind unrelated strengths.
    return float(np.exp(np.sum(weights * np.log(np.maximum(values, 0.03)))))


def _rms_db(audio: np.ndarray) -> float:
    audio = np.asarray(audio, dtype=float)
    if audio.size == 0:
        return -120.0
    return float(20.0 * np.log10(np.sqrt(np.mean(audio * audio)) + 1e-9))


def raw_capture_is_clipped(audio: np.ndarray, sample_rate: int = 48_000) -> bool:
    """Whether a raw setup capture is non-finite or held at full scale.

    A click or a loudest peak that merely touches full scale is not clipping. A
    flat top is: a run of samples at or above CLIP_LEVEL lasting CLIP_FLAT_TOP_S
    (the same time at any rate, 6 samples at 44.1 and 48 kHz), or more than
    CLIP_MAX_EVENTS separate runs of any length.
    """
    samples = np.asarray(audio).reshape(-1)
    if not np.isfinite(samples).all():
        return True
    edges = np.flatnonzero(np.diff(np.abs(samples) >= CLIP_LEVEL, prepend=False, append=False))
    runs = edges[1::2] - edges[::2]
    flat_top = max(2, round(sample_rate * CLIP_FLAT_TOP_S))
    return runs.size > CLIP_MAX_EVENTS or bool(np.any(runs >= flat_top))


def _peak_db(audio: np.ndarray) -> float:
    audio = np.asarray(audio, dtype=float)
    if audio.size == 0:
        return -120.0
    return float(20.0 * np.log10(np.max(np.abs(audio)) + 1e-9))


def _frame_rms_db(audio: np.ndarray, sample_rate: int) -> np.ndarray:
    frame_size = max(256, int(sample_rate * FRAME_MS / 1000.0))
    hop_size = max(128, int(sample_rate * HOP_MS / 1000.0))
    if audio.size < frame_size:
        return np.asarray([_rms_db(audio)], dtype=float)

    frames = np.lib.stride_tricks.sliding_window_view(audio, frame_size)[::hop_size]
    frame_power = np.mean(frames * frames, axis=1)
    return 10.0 * np.log10(frame_power + 1e-12)


def _active_speech_gain_db(features: Mapping[str, Any], output_db: np.ndarray) -> float:
    source_db = np.asarray(features["frame_db"], dtype=float)
    count = min(source_db.size, output_db.size)
    active = np.asarray(features["active_frame_mask"], dtype=bool)[:count].copy()
    active &= np.isfinite(source_db[:count]) & np.isfinite(output_db[:count])
    if np.count_nonzero(active) < 3:
        return 0.0
    return float(np.median(output_db[:count][active] - source_db[:count][active]))


def _k_weighted_48k(audio: np.ndarray, sample_rate: int) -> np.ndarray:
    """Return the BS.1770 K-weighted signal at 48 kHz."""
    from ..mic_eq_core import _k_weighted_48k as native_k_weighted_48k

    signal = np.asarray(audio, dtype=np.float64)
    if sample_rate != 48_000:
        divisor = int(np.gcd(sample_rate, 48_000))
        signal = resample_poly(signal, 48_000 // divisor, sample_rate // divisor)
    return native_k_weighted_48k(signal)


def _active_loudness_windows(
    weighted: np.ndarray,
    active_mask: np.ndarray,
    *,
    window_samples: int,
    hop_samples: int,
) -> np.ndarray:
    values: list[float] = []
    if weighted.size >= window_samples:
        for start in range(0, weighted.size - window_samples + 1, hop_samples):
            stop = start + window_samples
            if float(np.mean(active_mask[start:stop])) < 0.55:
                continue
            mean_square = float(np.mean(np.square(weighted[start:stop])))
            values.append(float(-0.691 + 10.0 * np.log10(mean_square + 1e-12)))
    return np.asarray(values, dtype=float)


def _vad_masked_speech_features(
    speech: np.ndarray,
    sample_rate: int,
    noise_rms_db: float,
    vad_probabilities: np.ndarray | None = None,
    noise_audio: np.ndarray | None = None,
) -> dict[str, Any]:
    """Extract posterior/energy-masked loudness, range, and band features."""
    signal = np.asarray(speech, dtype=np.float64)
    frame_size = max(256, int(sample_rate * FRAME_MS / 1000.0))
    hop_size = max(128, int(sample_rate * HOP_MS / 1000.0))
    if signal.size < frame_size:
        frames = signal[np.newaxis, :]
        starts = np.asarray([0], dtype=int)
    else:
        frames = np.lib.stride_tricks.sliding_window_view(signal, frame_size)[::hop_size]
        starts = np.arange(frames.shape[0], dtype=int) * hop_size
    frame_power = np.mean(frames * frames, axis=1)
    frame_db = 10.0 * np.log10(frame_power + 1e-12)
    adaptive_floor = max(noise_rms_db + 6.0, float(np.percentile(frame_db, 30.0)) + 2.0)
    energy_active_frames = frame_db >= adaptive_floor
    frame_starts = np.arange(frame_db.size, dtype=int) * hop_size
    frame_vad_probabilities = map_causal_vad_probabilities(
        vad_probabilities,
        frame_starts + frame_size,
        sample_rate,
    )
    active_frames = energy_active_frames
    if frame_vad_probabilities is not None:
        supported_energy = frame_db >= max(noise_rms_db + 2.0, adaptive_floor - 4.0)
        posterior_active = (
            (
                (frame_vad_probabilities >= VAD_SPEECH_EVIDENCE_THRESHOLD)
                & supported_energy
            )
            | (frame_vad_probabilities >= VAD_STRONG_SPEECH_THRESHOLD)
        )
        # Require enough posterior-supported material to replace the energy
        # mask; otherwise a failed/under-confident model must not erase a
        # usable capture.
        if int(np.count_nonzero(posterior_active)) >= 6:
            active_frames = posterior_active
    if active_frames.size >= 3:
        active_frames = np.convolve(active_frames.astype(int), np.ones(3, dtype=int), mode="same") > 0

    sample_mask = np.zeros(signal.size, dtype=bool)
    for start, active in zip(starts, active_frames):
        if active:
            sample_mask[start : min(signal.size, start + frame_size)] = True
    active_duration_s = float(np.count_nonzero(sample_mask) / max(sample_rate, 1))
    active_ratio = float(np.mean(sample_mask)) if sample_mask.size else 0.0

    weighted = _k_weighted_48k(signal, sample_rate)
    if sample_rate == 48_000:
        weighted_mask = sample_mask
    else:
        divisor = int(np.gcd(sample_rate, 48_000))
        weighted_mask = (
            resample_poly(
                sample_mask.astype(np.float64),
                48_000 // divisor,
                sample_rate // divisor,
            )
            >= 0.5
        )
    if weighted_mask.size < weighted.size:
        weighted_mask = np.pad(weighted_mask, (0, weighted.size - weighted_mask.size))
    elif weighted_mask.size > weighted.size:
        weighted_mask = weighted_mask[: weighted.size]
    momentary_loudness = _active_loudness_windows(
        weighted,
        weighted_mask,
        window_samples=int(0.400 * 48_000),
        hop_samples=int(0.100 * 48_000),
    )
    short_term_loudness = _active_loudness_windows(
        weighted,
        weighted_mask,
        window_samples=int(3.000 * 48_000),
        hop_samples=int(1.000 * 48_000),
    )
    if momentary_loudness.size == 0:
        active_weighted = weighted[weighted_mask]
        mean_square = float(np.mean(np.square(active_weighted))) if active_weighted.size else 0.0
        momentary_loudness = np.asarray(
            [float(-0.691 + 10.0 * np.log10(mean_square + 1e-12))],
            dtype=float,
        )
    momentary_lufs = float(np.median(momentary_loudness))
    short_term_window_count = int(short_term_loudness.size)
    short_term_lufs = (
        float(np.median(short_term_loudness))
        if short_term_window_count
        else momentary_lufs
    )
    short_term_lufs_source = (
        "short_term_3s" if short_term_window_count else "momentary_400ms_fallback"
    )
    active_loudness_spread_db = (
        float(
            np.percentile(momentary_loudness, 95.0)
            - np.percentile(momentary_loudness, 10.0)
        )
        if momentary_loudness.size >= 4
        else 0.0
    )

    window = np.hanning(frame_size)
    frequencies = np.fft.rfftfreq(frame_size, 1.0 / sample_rate)
    # Silero correctly treats many sibilants as unvoiced and can assign them a
    # low speech posterior. Keep energy-supported unvoiced frames in the
    # spectral/de-esser analysis while retaining the stricter posterior mask
    # for loudness and speech-duration measurements.
    spectral_active_frames = active_frames | energy_active_frames
    active_indices = np.flatnonzero(spectral_active_frames)
    band_ranges = {
        "low": (80.0, 250.0),
        "body": (250.0, 2000.0),
        "presence": (2000.0, 5000.0),
        "sibilance": (5000.0, min(10_000.0, sample_rate * 0.45)),
    }
    band_rows: dict[str, list[float]] = {name: [] for name in band_ranges}
    active_power_rows: list[np.ndarray] = []
    for frame_index in active_indices:
        frame = frames[frame_index] - float(np.mean(frames[frame_index]))
        power = np.square(np.abs(np.fft.rfft(frame * window))) + 1e-18
        active_power_rows.append(power)
        for name, (low_hz, high_hz) in band_ranges.items():
            mask = (frequencies >= low_hz) & (frequencies <= high_hz)
            band_rows[name].append(float(10.0 * np.log10(np.sum(power[mask]) + 1e-18)))
    robust_bands = {
        name: float(np.median(values)) if values else -120.0
        for name, values in band_rows.items()
    }

    deesser_evidence: dict[str, Any] = {
        "available": False,
        "confidence": 0.0,
        "frame_probabilities": np.empty(0, dtype=float),
        "frame_feature_rows": np.empty((0, 6), dtype=float),
        "frame_indices": np.empty(0, dtype=int),
        "excess_p90_db": -120.0,
        "temporal_contrast_db": 0.0,
        "candidate_frame_ratio": 0.0,
        "candidate_snr_db": 0.0,
        "peak_hz": 6500.0,
    }
    if active_power_rows:
        active_power = np.asarray(active_power_rows, dtype=float)
        voice_reference_mask = (frequencies >= 250.0) & (frequencies <= 4500.0)
        sibilance_mask = (frequencies >= 5000.0) & (
            frequencies <= min(9500.0, sample_rate * 0.45)
        )
        if np.any(voice_reference_mask) and np.any(sibilance_mask):
            voice_reference_rows = 10.0 * np.log10(
                np.sum(active_power[:, voice_reference_mask], axis=1) + 1e-18
            )
            sibilance_rows = 10.0 * np.log10(
                np.sum(active_power[:, sibilance_mask], axis=1) + 1e-18
            )
            excess_rows = sibilance_rows - voice_reference_rows
            noise_sibilance_db = float(np.percentile(sibilance_rows, 10.0))
            noise_arr = (
                np.asarray(noise_audio, dtype=float).reshape(-1)
                if noise_audio is not None
                else np.empty(0, dtype=float)
            )
            if noise_arr.size >= frame_size:
                noise_frames = np.lib.stride_tricks.sliding_window_view(
                    noise_arr,
                    frame_size,
                )[::hop_size]
                noise_band_levels: list[float] = []
                for noise_frame in noise_frames:
                    centered = noise_frame - float(np.mean(noise_frame))
                    noise_power = (
                        np.square(np.abs(np.fft.rfft(centered * window))) + 1e-18
                    )
                    noise_band_levels.append(
                        float(
                            10.0
                            * np.log10(np.sum(noise_power[sibilance_mask]) + 1e-18)
                        )
                    )
                if noise_band_levels:
                    noise_sibilance_db = float(np.median(noise_band_levels))

            sibilance_snr_rows = sibilance_rows - noise_sibilance_db
            excess_median = float(np.median(excess_rows))
            excess_p90 = float(np.percentile(excess_rows, 90.0))
            temporal_contrast = max(0.0, excess_p90 - excess_median)
            local_sibilance_power = active_power[:, sibilance_mask]
            local_sibilance_db = 10.0 * np.log10(
                np.maximum(local_sibilance_power, 1e-18)
            )
            local_freqs = frequencies[sibilance_mask]
            peak_indices = np.argmax(local_sibilance_power, axis=1)
            peak_freqs = local_freqs[peak_indices]
            peak_prominence_db = np.max(local_sibilance_db, axis=1) - np.median(
                local_sibilance_db,
                axis=1,
            )
            if frame_vad_probabilities is not None:
                active_vad = np.clip(
                    frame_vad_probabilities[active_indices],
                    0.0,
                    1.0,
                )
                unvoiced_evidence = 1.0 - active_vad
            else:
                unvoiced_evidence = np.full(excess_rows.shape, 0.5, dtype=float)
            peak_location_score = np.exp(
                -0.5
                * np.square(
                    np.log2(np.maximum(peak_freqs, 1.0) / 6500.0) / 0.70
                )
            )
            frame_feature_rows = np.column_stack(
                [
                    np.clip((excess_rows - 0.50) / 5.0, 0.0, 1.0),
                    np.clip(
                        (excess_rows - excess_median - 0.20) / 3.0,
                        0.0,
                        1.0,
                    ),
                    np.clip((sibilance_snr_rows - 3.0) / 15.0, 0.0, 1.0),
                    unvoiced_evidence,
                    np.clip((peak_prominence_db - 1.0) / 8.0, 0.0, 1.0),
                    np.clip(peak_location_score, 0.0, 1.0),
                ]
            )
            frame_probabilities = predict_frame_probabilities(frame_feature_rows)
            candidate_ratio = float(np.mean(frame_probabilities))
            probability_sum = max(float(np.sum(frame_probabilities)), 1e-9)
            candidate_snr = float(
                np.dot(frame_probabilities, sibilance_snr_rows) / probability_sum
            )
            candidate_spectrum = np.average(
                active_power,
                axis=0,
                weights=np.maximum(frame_probabilities, 1e-6),
            )
            candidate_spectrum_db = 10.0 * np.log10(
                np.maximum(candidate_spectrum, 1e-18)
            )
            peak_hz = float(
                local_freqs[
                    int(np.argmax(candidate_spectrum[sibilance_mask]))
                ]
            )

            temporal_score = _clamp((temporal_contrast - 0.50) / 2.5, 0.0, 1.0)
            frame_p90 = float(np.percentile(frame_probabilities, 90.0))
            top_count = max(1, int(np.ceil(frame_probabilities.size * 0.10)))
            frame_top_mean = float(
                np.mean(np.partition(frame_probabilities, -top_count)[-top_count:])
            )
            deesser_evidence = {
                "available": True,
                "confidence": frame_p90,
                "frame_probabilities": frame_probabilities,
                "frame_feature_rows": frame_feature_rows,
                "frame_indices": active_indices,
                "frame_probability_p90": frame_p90,
                "frame_probability_top_mean": frame_top_mean,
                "temporal_score": temporal_score,
                "absolute_hf_strength_p90": float(
                    np.percentile(frame_feature_rows[:, 0], 90.0)
                ),
                "noise_reliability_p90": float(
                    np.percentile(frame_feature_rows[:, 2], 90.0)
                ),
                "excess_p90_db": excess_p90,
                "temporal_contrast_db": temporal_contrast,
                "candidate_frame_ratio": candidate_ratio,
                "candidate_snr_db": candidate_snr,
                "peak_hz": peak_hz,
                "candidate_spectrum_db": candidate_spectrum_db,
                "candidate_freqs": frequencies,
            }

    deesser_evidence["persistent_shape"] = persistent_shape_evidence(speech, sample_rate)
    # Empirical intra-phrase silent gap runs (< 400 ms) between active speech frames.
    intra_phrase_gaps_ms: list[float] = []
    active_idx = np.flatnonzero(active_frames)
    if active_idx.size >= 2:
        first_active = int(active_idx[0])
        last_active = int(active_idx[-1])
        run_len = 0
        for is_active in active_frames[first_active : last_active + 1]:
            if not is_active:
                run_len += 1
            elif run_len > 0:
                gap_ms = run_len * HOP_MS
                if gap_ms < 400.0:
                    intra_phrase_gaps_ms.append(gap_ms)
                run_len = 0
    return {
        "frame_db": frame_db,
        "active_frame_mask": active_frames,
        "intra_phrase_gaps_ms": intra_phrase_gaps_ms,
        "active_duration_s": active_duration_s,
        "active_ratio": active_ratio,
        "vad_probability_used": frame_vad_probabilities is not None,
        "vad_active_frame_ratio": (
            float(
                np.mean(
                    frame_vad_probabilities >= VAD_SPEECH_EVIDENCE_THRESHOLD
                )
            )
            if frame_vad_probabilities is not None
            else 0.0
        ),
        "short_term_lufs": short_term_lufs,
        "short_term_window_count": short_term_window_count,
        "short_term_lufs_source": short_term_lufs_source,
        "momentary_lufs": momentary_lufs,
        "active_loudness_spread_db": active_loudness_spread_db,
        # Compatibility key retained for persisted/UI consumers. The value is
        # an active 400 ms loudness spread, not standards-defined EBU LRA.
        "loudness_range_db": active_loudness_spread_db,
        "loudness_window_count": int(momentary_loudness.size),
        "band_energy_db": robust_bands,
        "sibilance_excess_db": robust_bands["sibilance"] - robust_bands["presence"],
        "deesser_frame_evidence": deesser_evidence,
    }


def _gate_range_db_bounds() -> tuple[float, float]:
    try:
        from ..config_parts.validation import validation_ranges
        return validation_ranges()["gate"]["range_db"]
    except (ImportError, KeyError):
        return (6.0, 36.0)


def _recommend_gate_settings(
    *,
    vad_available: bool,
    noise_rms_db: float,
    speech_floor_db: float,
    speech_body_db: float,
    speech_snr_db: float,
    speech_dynamic_range_db: float,
    range_db: float = 36.0,
    noise_p95_db: float | None = None,
    noise_rms_spread_db: float | None = None,
    intra_phrase_gaps_ms: Sequence[float] | None = None,
) -> dict[str, Any]:
    if noise_p95_db is not None or noise_rms_spread_db is not None:
        spread = max(0.0, float(noise_rms_spread_db or 0.0))
        p95 = float(noise_p95_db) if noise_p95_db is not None else float(noise_rms_db)
        cfar_floor = max(p95 + 2.0, float(noise_rms_db) + 2.0 * spread)
        raw_threshold = min(speech_floor_db - 3.0, cfar_floor)
        margin_db = _clamp(raw_threshold - float(noise_rms_db), 4.0, 12.0)
    else:
        margin_db = _clamp(speech_floor_db - noise_rms_db - 3.0, 4.0, 12.0)
    threshold_db = _clamp(noise_rms_db + margin_db, -80.0, -10.0)
    # Corrected and calibrated Silero v6.2.1 (retained for v6.3) is stable near 0.45-0.48 across
    # 0-20 dB mixtures. Keep only a small SNR adjustment instead of the old
    # wide range tuned against the shipped stateless/truncated VAD adapter.
    vad_threshold = _clamp(0.46 - (speech_snr_db - 10.0) / 800.0, 0.42, 0.50)
    quietness_gap_db = max(0.0, -22.0 - speech_body_db)
    vad_pre_gain = _clamp(10.0 ** (quietness_gap_db / 20.0), 1.0, 3.0)
    if intra_phrase_gaps_ms is not None and len(intra_phrase_gaps_ms) >= 3:
        vad_hold_time_ms = _clamp(
            float(np.percentile(np.asarray(intra_phrase_gaps_ms, dtype=float), 80.0)) + 20.0,
            140.0,
            260.0,
        )
    else:
        vad_hold_time_ms = _clamp(140.0 + speech_dynamic_range_db * 6.0, 140.0, 260.0)

    # Prefer VAD-assisted gating over VAD-only. It is safer when speech is soft
    # or the backend becomes temporarily unavailable.
    gate_mode = 1 if vad_available else 0

    range_lo, range_hi = _gate_range_db_bounds()
    return {
        "enabled": True,
        "threshold_db": threshold_db,
        "attack_ms": 5.0,
        "release_ms": 120.0,
        "range_db": _clamp(float(range_db), range_lo, range_hi),
        "gate_mode": gate_mode,
        "vad_threshold": vad_threshold,
        "vad_hold_time_ms": vad_hold_time_ms,
        "vad_pre_gain": vad_pre_gain,
        "auto_threshold_enabled": bool(vad_available),
        "gate_margin_db": margin_db,
    }


def _measure_sibilance_band_hz(
    freqs: np.ndarray,
    spectrum_db: np.ndarray,
    peak_hz: float,
) -> tuple[float, float]:
    """Measure -4.5 dB sibilance crossings around ``peak_hz`` with constant-Q fallback."""
    from ..config_parts.validation import processing_constants, validation_ranges

    try:
        deesser_ranges = validation_ranges()["deesser"]
        low_min, low_max = deesser_ranges["low_cut_hz"]
        high_min, high_max = deesser_ranges["high_cut_hz"]
    except (ImportError, OSError, KeyError, TypeError, ValueError):
        low_min, low_max = 2000.0, 12000.0
        high_min, high_max = 2200.0, 16000.0
    min_bw_hz = float(processing_constants().get("deesser_min_bandwidth_hz", 200.0))
    effective_min_bw = max(min_bw_hz, 200.0)

    fallback_low = peak_hz * (2.0 ** -0.45)
    fallback_high = peak_hz * (2.0 ** 0.45)
    raw_low: float | None = None
    raw_high: float | None = None

    freqs_arr = np.asarray(freqs, dtype=float)
    spec_arr = np.asarray(spectrum_db, dtype=float)
    if freqs_arr.ndim == 1 and spec_arr.shape == freqs_arr.shape and freqs_arr.size >= 3:
        valid = np.isfinite(freqs_arr) & (freqs_arr > 0.0) & np.isfinite(spec_arr)
        if int(np.count_nonzero(valid)) >= 3:
            f_v = freqs_arr[valid]
            s_v = spec_arr[valid]
            idx = int(np.argmin(np.abs(f_v - peak_hz)))
            peak_db = float(s_v[idx])
            threshold_db = peak_db - 4.5

            left = idx
            while left > 0 and float(s_v[left - 1]) >= threshold_db:
                left -= 1
            if left > 0 and float(s_v[left - 1]) < threshold_db <= float(s_v[left]):
                denom = float(s_v[left] - s_v[left - 1])
                t = _clamp((float(s_v[left]) - threshold_db) / denom, 0.0, 1.0) if denom > 1e-12 else 0.0
                log_f = float(np.log2(f_v[left])) * (1.0 - t) + float(np.log2(f_v[left - 1])) * t
                raw_low = float(2.0 ** log_f)

            right = idx
            while right < f_v.size - 1 and float(s_v[right + 1]) >= threshold_db:
                right += 1
            if right < f_v.size - 1 and float(s_v[right + 1]) < threshold_db <= float(s_v[right]):
                denom = float(s_v[right] - s_v[right + 1])
                t = _clamp((float(s_v[right]) - threshold_db) / denom, 0.0, 1.0) if denom > 1e-12 else 0.0
                log_f = float(np.log2(f_v[right])) * (1.0 - t) + float(np.log2(f_v[right + 1])) * t
                raw_high = float(2.0 ** log_f)

    use_measured = (
        raw_low is not None
        and raw_high is not None
        and raw_high > raw_low > 0.0
        and 0.25 <= float(np.log2(raw_high / raw_low)) <= 1.8
    )
    if use_measured and raw_low is not None and raw_high is not None:
        chosen_low, chosen_high = raw_low, raw_high
    else:
        chosen_low, chosen_high = fallback_low, fallback_high

    low_cut_hz = _clamp(chosen_low, float(low_min), min(float(low_max), float(high_max) - effective_min_bw))
    high_cut_hz = _clamp(
        chosen_high,
        max(float(high_min), low_cut_hz + effective_min_bw),
        float(high_max),
    )
    return low_cut_hz, high_cut_hz


def _recommend_deesser_settings(
    *,
    freqs: np.ndarray,
    spectrum_db: np.ndarray,
    capture_confidence: float,
    noise_reference_quality: float = 1.0,
    noise_reference_status: str = "usable",
    robust_sibilance_excess_db: float | None = None,
    frame_evidence: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    presence_db = _band_mean(freqs, spectrum_db, 2500.0, 4500.0)
    sibilance_db = _band_mean(freqs, spectrum_db, 5000.0, 9000.0)
    sib_mask = (freqs >= 4500.0) & (freqs <= 9500.0)
    if np.any(sib_mask):
        sib_freqs = freqs[sib_mask]
        sib_spec = spectrum_db[sib_mask]
        peak_index = int(np.argmax(sib_spec))
        peak_hz = float(sib_freqs[peak_index])
    else:
        peak_hz = 6500.0

    spectral_excess_db = sibilance_db - presence_db
    aggregate_excess_db = (
        spectral_excess_db
        if robust_sibilance_excess_db is None
        else float(0.35 * spectral_excess_db + 0.65 * robust_sibilance_excess_db)
    )
    frame_data = frame_evidence or {}
    frame_available = bool(frame_data.get("available"))
    evidence_confidence = 0.0
    sibilance_excess_db = (
        float(frame_data.get("excess_p90_db", aggregate_excess_db))
        if frame_available
        else aggregate_excess_db
    )
    if frame_available:
        peak_hz = float(frame_data.get("peak_hz", peak_hz))
    clip_feature_values = np.asarray(
        [
            float(frame_data.get("frame_probability_p90", 0.0)),
            float(frame_data.get("frame_probability_top_mean", 0.0)),
            float(frame_data.get("candidate_frame_ratio", 0.0)),
            float(frame_data.get("temporal_score", 0.0)),
            float(frame_data.get("absolute_hf_strength_p90", 0.0)),
            float(frame_data.get("noise_reliability_p90", 0.0)),
        ],
        dtype=float,
    )
    detection_probability = 0.0
    if frame_available:
        detection_probability = predict_clip_probability(clip_feature_values)
        evidence_confidence = _bounded_quality_score(
            [
                (detection_probability, 0.70),
                (noise_reference_quality, 0.20),
                (capture_confidence, 0.10),
            ]
        )
    invalid_evidence = bool(
        not frame_available
        or str(noise_reference_status).strip().lower() == "invalid"
        or not np.isfinite(clip_feature_values).all()
    )
    shape_data = dict(frame_data.get("persistent_shape", {}))
    shape_score = shape_data.get("score")
    persistent_resonance = bool(
        not invalid_evidence
        and shape_data.get("supported")
        and isinstance(shape_score, (int, float))
        and np.isfinite(shape_score)
        and shape_score >= 0.0
    )
    shape_data["applied"] = persistent_resonance
    enabled = bool(
        not invalid_evidence
        and (detection_probability >= ENABLE_PROBABILITY_THRESHOLD or persistent_resonance)
    )
    auto_amount = _clamp(
        0.18
        + 0.55 * detection_probability
        + 0.12 * _clamp(sibilance_excess_db / 6.0, 0.0, 1.0),
        0.20,
        0.85,
    )
    candidate_freqs = frame_data.get("candidate_freqs")
    candidate_spec_db = frame_data.get("candidate_spectrum_db")
    if candidate_freqs is not None and candidate_spec_db is not None:
        low_cut_hz, high_cut_hz = _measure_sibilance_band_hz(
            candidate_freqs,
            candidate_spec_db,
            peak_hz,
        )
    else:
        low_cut_hz, high_cut_hz = _measure_sibilance_band_hz(
            freqs,
            spectrum_db,
            peak_hz,
        )
    ratio = _clamp(2.5 + max(0.0, sibilance_excess_db) * 0.45, 2.0, 5.5)
    max_reduction_db = _clamp(3.5 + max(0.0, sibilance_excess_db) * 0.65, 3.0, 8.0)
    if persistent_resonance:
        # Independent persistent evidence warrants the factory Auto profile
        # even when transient evidence is weak. Keep stronger transient action.
        factory = DeEsserSettings()
        low_cut_hz, high_cut_hz = factory.low_cut_hz, factory.high_cut_hz
        auto_amount = max(auto_amount, factory.auto_amount)
        max_reduction_db = max(max_reduction_db, factory.max_reduction_db)

    settings = {
        "enabled": enabled,
        "auto_enabled": True,
        "auto_amount": auto_amount,
        "low_cut_hz": low_cut_hz,
        "high_cut_hz": high_cut_hz,
        "threshold_db": -28.0,
        "ratio": ratio,
        "attack_ms": 2.0,
        "release_ms": 80.0,
        "max_reduction_db": max_reduction_db,
    }
    diagnostics = {
        "enabled": enabled,
        "sibilance_excess_db": float(sibilance_excess_db),
        "peak_hz": peak_hz,
        "frame_evidence_available": frame_available,
        "frame_evidence_confidence": evidence_confidence,
        "detection_probability": detection_probability,
        "enable_probability_threshold": ENABLE_PROBABILITY_THRESHOLD,
        "model_version": DEESSER_MODEL_VERSION,
        "clip_features": {
            name: float(value)
            for name, value in zip(
                CLIP_FEATURE_NAMES,
                clip_feature_values,
                strict=True,
            )
        },
        "invalid_evidence": invalid_evidence,
        "persistent_shape": shape_data,
        "temporal_contrast_db": float(
            frame_data.get("temporal_contrast_db", 0.0)
        ),
        "candidate_frame_ratio": float(
            frame_data.get("candidate_frame_ratio", 0.0)
        ),
        "candidate_snr_db": float(
            frame_data.get("candidate_snr_db", 0.0)
        ),
    }
    return settings, diagnostics


def _recommend_compressor_settings(
    *,
    speech_body_db: float,
    speech_loudness_lufs: float,
    loudness_range_db: float,
    speech_snr_db: float,
    capture_confidence: float,
    dynamics_intensity: str,
    custom_target_p95_db: float,
    custom_peak_cap_db: float,
    target_lufs: float | None = None,
    capture_reliable: bool = True,
    speech_peak_db: float | None = None,
) -> tuple[dict[str, Any], dict[str, float | bool]]:
    profile_name = dynamics_intensity.lower()
    if profile_name == "custom":
        bounded_target_p95 = _clamp(custom_target_p95_db, 1.0, 8.0)
        profile = {
            "target_p95_db": bounded_target_p95,
            "target_median_db": _clamp(bounded_target_p95 * 0.42, 0.3, 4.0),
            "peak_cap_db": _clamp(
                custom_peak_cap_db,
                bounded_target_p95 + 0.5,
                12.0,
            ),
            "ratio_scale": _clamp(0.72 + bounded_target_p95 / 12.5, 0.8, 1.35),
        }
    else:
        profile_name = profile_name if profile_name in DYNAMICS_PROFILES else "balanced"
        profile = DYNAMICS_PROFILES[profile_name]
    requested_target_lufs = _clamp(
        -18.0 if target_lufs is None else float(target_lufs), -24.0, -12.0
    )
    threshold_db = _clamp(speech_body_db - 5.5, -48.0, -14.0)
    ratio = _clamp(
        (2.2 + loudness_range_db / 5.0) * profile["ratio_scale"],
        1.8,
        5.5,
    )
    attack_ms = _clamp(11.0 - loudness_range_db / 2.5, 4.0, 12.0)
    if speech_peak_db is not None and np.isfinite(float(speech_peak_db)):
        crest_db = float(speech_peak_db) - float(speech_body_db)
        if crest_db > 14.0:
            # Sharp transients: faster attack (4-6 ms).
            crest_t = _clamp((crest_db - 14.0) / 8.0, 0.0, 1.0)
            attack_ms = min(attack_ms, 6.0 - 2.0 * crest_t)
        elif crest_db < 8.0:
            # Low crest: gentler attack (9-12 ms).
            crest_t = _clamp((8.0 - crest_db) / 4.0, 0.0, 1.0)
            attack_ms = max(attack_ms, 9.0 + 3.0 * crest_t)
        if crest_db < 5.0:
            # Already-squashed mic: taper ratio down toward 1.8.
            ratio_t = _clamp(crest_db / 5.0, 0.0, 1.0)
            ratio = _clamp(1.8 + (ratio - 1.8) * ratio_t, 1.8, 5.5)
    release_ms = _clamp(135.0 + loudness_range_db * 11.0, 120.0, 260.0)
    base_release_ms = _clamp(50.0 + loudness_range_db * 6.0, 50.0, 140.0)
    auto_makeup_enabled = bool(
        capture_reliable and capture_confidence >= 0.55 and speech_snr_db >= 10.0
    )
    makeup_gain_db = 0.0
    if not auto_makeup_enabled:
        makeup_gain_db = _clamp(requested_target_lufs - speech_loudness_lufs, 0.0, 6.0)

    settings = {
        "enabled": True,
        "threshold_db": threshold_db,
        "ratio": ratio,
        "attack_ms": attack_ms,
        "release_ms": release_ms,
        "makeup_gain_db": makeup_gain_db,
        "adaptive_release": True,
        "base_release_ms": base_release_ms,
        "auto_makeup_enabled": auto_makeup_enabled,
        "target_lufs": requested_target_lufs,
        "sidechain_highpass_enabled": True,
        "measured_short_term_lufs": speech_loudness_lufs,
        "measured_loudness_range_db": loudness_range_db,
        "dynamics_intensity": profile_name,
        "target_p95_reduction_db": profile["target_p95_db"],
        "peak_reduction_cap_db": profile["peak_cap_db"],
    }
    diagnostics = {
        "auto_makeup_enabled": auto_makeup_enabled,
        "target_lufs": requested_target_lufs,
        "dynamics_intensity": profile_name,
        "target_p95_reduction_db": profile["target_p95_db"],
        "target_median_reduction_db": profile["target_median_db"],
        "peak_reduction_cap_db": profile["peak_cap_db"],
    }
    return settings, diagnostics


def _loudness_floor(compressor: Mapping[str, Any]) -> tuple[str, float]:
    """Return the setting that carries the loudness and the lowest value it takes."""
    if bool(compressor.get("auto_makeup_enabled", False)):
        return "target_lufs", -24.0
    return "makeup_gain_db", 0.0


# The most the limiter may take off the loudest peaks of a voice that automatic
# makeup raises, in the final check and in verification. Zero is the released
# rule: peaks keep a decibel unused below the limiter. Qualified, with the
# narrowing that decides where it applies, on held-out simulated users in
# evaluation/voice-setup-limiter-allowance-narrow-2026-10-report.json.
LIMITER_ALLOWANCE_DB = 3.0


def _limiter_excess_db(simulation: Mapping[str, Any], allowance_db: float) -> float:
    """Return how far a render's peaks pass what the allowance accepts; it fits at <= 0.

    The final true-peak stage keeps its own limit.
    """
    try:
        headroom, limiter_gr, true_peak_gr = (
            float(simulation[name]) for name in NATIVE_SAFETY_METRICS
        )
    except (KeyError, TypeError, ValueError):
        return float("inf")
    if not np.isfinite([headroom, limiter_gr, true_peak_gr]).all():
        return float("inf")
    return max(
        -headroom - allowance_db,
        limiter_gr - allowance_db,
        true_peak_gr - TRUE_PEAK_GAIN_REDUCTION_WARN_DB,
    )


def _released_excess_db(simulation: Mapping[str, Any]) -> float:
    """Return how far a render passes the released headroom check, whichever term fails most.

    It fits at <= 0; a reading that is not finite is infinite. A missing
    reading, or one float() rejects, raises.
    """
    return headroom_excess_db(
        {name: float(simulation[name]) for name in NATIVE_SAFETY_METRICS}
    )


def _headroom_safe(simulation: dict[str, Any], allowance_db: float) -> bool:
    """Apply the released headroom check, or the limiter allowance when one applies."""
    if allowance_db <= 0.0:
        return is_headroom_safe(simulation)
    return _limiter_excess_db(simulation, allowance_db) <= 0.0


def _input_too_hot(short_term_lufs: float, compressor: Mapping[str, Any]) -> bool:
    """Whether the voice gets no makeup at all, so only less input gain can help.

    A voice already louder than the lowest target gets none, nor does manual makeup.
    """
    return short_term_lufs >= -24.0 or not bool(compressor.get("auto_makeup_enabled"))


def _limiter_allowance_db(
    limiter: Mapping[str, Any], compressor: Mapping[str, Any], input_too_hot: bool
) -> float:
    """Return the limiter allowance the final check may lean on, or 0.0 for the released rule.

    The limiter may catch the loudest peaks of a voice that automatic makeup
    raises. Where makeup does not back off against it (a voice too hot for
    makeup, manual makeup) or nothing catches the peaks, the released rule holds.
    """
    return (
        LIMITER_ALLOWANCE_DB
        if bool(limiter.get("enabled", True))
        and bool(compressor.get("enabled", True))
        and bool(compressor.get("auto_makeup_enabled"))
        and not input_too_hot
        else 0.0
    )


def _fit_loudness_to_headroom(
    compressor: Mapping[str, Any],
    simulation: dict[str, Any],
    render: Callable[[dict[str, Any]], dict[str, Any]],
    allowance_db: float = 0.0,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return the loudest makeup at or below the request that keeps headroom.

    A natural voice peaks about 20 dB above its loudness, so a loud target
    with light compression leaves the limiter catching peaks and fails the
    headroom check. Verification answers limiter pressure by lowering the
    loudness target one decibel at a time and gives up after three steps;
    finding the whole step here lets the proposal pass instead. When no step
    keeps headroom the request is returned unchanged: quieter and still
    failing would cost loudness and gain nothing.
    """
    key, floor = _loudness_floor(compressor)
    requested = float(compressor.get(key, floor))
    # Whole decibels, as the dialog and verification step the target.
    steps = int(np.ceil(requested - floor))
    if allowance_db > 0.0:
        shortfall = _limiter_excess_db(simulation, allowance_db)
    else:
        try:
            shortfall = max(
                HEADROOM_TARGET_DB - float(simulation[NATIVE_SAFETY_METRICS[0]]),
                *(float(simulation[name]) for name in NATIVE_SAFETY_METRICS[1:]),
            )
        except (KeyError, TypeError, ValueError):
            return dict(compressor), simulation
    if _headroom_safe(simulation, allowance_db) or steps < 1 or not np.isfinite(shortfall):
        return dict(compressor), simulation

    tried: dict[int, tuple[dict[str, Any], dict[str, Any]]] = {}

    def at(step: int) -> tuple[dict[str, Any], dict[str, Any]]:
        if step not in tried:
            quieter = {**compressor, key: max(floor, requested - step)}
            tried[step] = (quieter, render(quieter))
        return tried[step]

    # The smallest step that keeps headroom lies in [low, high], if any does.
    # The shortfall itself is that step unless makeup is pinned by its cap,
    # where lowering the target changes nothing until it passes the cap.
    low, high = 1, steps
    probe = min(max(1, int(np.ceil(shortfall))), max(low, high - 1))
    while low < high:
        if _headroom_safe(at(probe)[1], allowance_db):
            high = probe
            probe = max(low, high - 1)
        else:
            low = probe + 1
            probe = (low + high) // 2
    fitted = at(low)
    return fitted if _headroom_safe(fitted[1], allowance_db) else (dict(compressor), simulation)


@dataclass(frozen=True, eq=False)
class VoiceSetupRequest:
    """Inputs of one Voice Setup analysis; the fields keep the analysis's parameter names.

    ``eq=False`` because the capture arrays have no meaningful equality or hash.
    """

    noise_audio: np.ndarray
    speech_audio: np.ndarray
    sample_rate: int
    target_preset: str = "broadcast"
    _: KW_ONLY
    vad_available: bool = True
    dynamics_intensity: str = "balanced"
    custom_target_p95_db: float = 3.5
    custom_peak_cap_db: float = 8.0
    target_lufs: float | None = None
    limiter_settings: Mapping[str, Any] | None = None
    warmth_settings: Mapping[str, Any] | None = None
    noise_model: str = RNNoiseSettings.model
    suppressor_strength: float = RNNoiseSettings.strength
    suppressor_enabled: bool = RNNoiseSettings.enabled
    incumbent_settings: Mapping[str, Any] | None = None
    raw_noise_audio: np.ndarray | None = None
    raw_speech_audio: np.ndarray | None = None
    input_cleanup_mode: str = "off"
    processing_mode: str = "normal"
    noise_metadata: CaptureMetadata | Mapping[str, Any] | None = None
    speech_metadata: CaptureMetadata | Mapping[str, Any] | None = None


def analyze_voice_setup(
    request: VoiceSetupRequest,
    *,
    cancel_check: Callable[[], bool] | None = None,
    progress_callback: Callable[[str, int], None] | None = None,
) -> dict[str, Any]:
    """Analyze 48 kHz captures and validate the combined recommended chain."""
    noise_audio = request.noise_audio
    speech_audio = request.speech_audio
    sample_rate = request.sample_rate
    target_preset = request.target_preset
    vad_available = request.vad_available
    dynamics_intensity = request.dynamics_intensity
    custom_target_p95_db = request.custom_target_p95_db
    custom_peak_cap_db = request.custom_peak_cap_db
    target_lufs = request.target_lufs
    limiter_settings = request.limiter_settings
    warmth_settings = request.warmth_settings
    noise_model = request.noise_model
    suppressor_strength = request.suppressor_strength
    suppressor_enabled = request.suppressor_enabled
    incumbent_settings = request.incumbent_settings
    raw_noise_audio = request.raw_noise_audio
    raw_speech_audio = request.raw_speech_audio
    input_cleanup_mode = request.input_cleanup_mode
    processing_mode = request.processing_mode
    noise_metadata = request.noise_metadata
    speech_metadata = request.speech_metadata
    check_analysis_cancelled(cancel_check)
    if progress_callback is not None:
        progress_callback("Measuring speech and room noise...", 5)
    if sample_rate != 48_000:
        raise ValueError("Voice setup analysis requires a 48000 Hz sample rate")
    effective_limiter_settings = normalise_limiter_settings(limiter_settings)
    if effective_limiter_settings is None:
        raise ValueError("limiter settings are incomplete")
    effective_warmth_settings = normalise_warmth_settings(warmth_settings)
    if effective_warmth_settings is None:
        raise ValueError("warmth settings are incomplete")
    noise_arr = np.asarray(noise_audio, dtype=float)
    speech_arr = np.asarray(speech_audio, dtype=float)
    raw_noise_arr = (
        np.asarray(raw_noise_audio, dtype=np.float32)
        if raw_noise_audio is not None
        else None
    )
    raw_speech_arr = (
        np.asarray(raw_speech_audio, dtype=np.float32)
        if raw_speech_audio is not None
        else None
    )
    if raw_noise_arr is not None and raw_speech_arr is not None:
        if raw_noise_arr.ndim != 1 or raw_speech_arr.ndim != 1:
            raise ValueError("raw setup captures must be mono one-dimensional arrays")
        if raw_noise_arr.size != noise_arr.size or raw_speech_arr.size != speech_arr.size:
            raise ValueError("raw and filtered setup captures must have matching lengths")
        if raw_noise_arr.size == 0 or raw_speech_arr.size == 0:
            raise ValueError("raw setup captures are empty")
    if any(
        raw is not None and raw_capture_is_clipped(raw, sample_rate)
        for raw in (raw_noise_arr, raw_speech_arr)
    ):
        raise ValueError("raw setup captures are non-finite or clipped")
    if not (np.isfinite(noise_arr).all() and np.isfinite(speech_arr).all()):
        raise ValueError("filtered setup captures are non-finite")

    if noise_arr.size < int(sample_rate * NOISE_MIN_DURATION_S):
        raise ValueError("Room-noise capture was too short for setup.")
    if speech_arr.size < int(sample_rate * SPEECH_MIN_DURATION_S):
        raise ValueError("Voice capture was too short for setup.")

    noise_rms_db = _rms_db(noise_arr)
    noise_peak_db = _peak_db(noise_arr)
    speech_rms_db = _rms_db(speech_arr)
    speech_peak_db = _peak_db(speech_arr)
    vad_probabilities = None
    vad_analysis_backend = "energy_fallback"
    if vad_available:
        vad_probabilities, vad_analysis_backend = analyze_offline_vad(
            speech_arr,
            sample_rate,
        )
        check_analysis_cancelled(cancel_check)
    noise_vad_probabilities = None
    noise_vad_backend = "energy_fallback"
    if vad_available:
        noise_vad_probabilities, noise_vad_backend = analyze_offline_vad(
            noise_arr,
            sample_rate,
        )
        check_analysis_cancelled(cancel_check)
    noise_reference = analyze_noise_reference(
        noise_arr,
        speech_arr,
        sample_rate,
        noise_metadata=noise_metadata,
        speech_metadata=speech_metadata,
        noise_vad_probabilities=noise_vad_probabilities,
        speech_vad_probabilities=vad_probabilities,
    )
    check_analysis_cancelled(cancel_check)
    conservative_noise_spectrum = (
        noise_reference.frequencies,
        noise_reference.conservative_spectrum_db,
    )
    conservative_noise_rms_db = noise_reference.conservative_noise_rms_db
    features = _vad_masked_speech_features(
        speech_arr,
        sample_rate,
        conservative_noise_rms_db,
        vad_probabilities=vad_probabilities,
        noise_audio=noise_arr,
    )
    check_analysis_cancelled(cancel_check)
    frame_rms = np.asarray(features["frame_db"], dtype=float)
    active_frames = frame_rms[np.asarray(features["active_frame_mask"], dtype=bool)]
    if active_frames.size < 6:
        active_frames = frame_rms

    speech_floor_db = float(np.percentile(active_frames, 20.0))
    speech_body_db = float(np.percentile(active_frames, 60.0))
    speech_frame_peak_db = float(np.percentile(active_frames, 95.0))
    frame_dynamic_range_db = max(0.0, speech_frame_peak_db - speech_floor_db)
    speech_dynamic_range_db = float(features["loudness_range_db"])
    speech_snr_db = speech_body_db - conservative_noise_rms_db

    spectrum_result = analyze_voice_spectrum(
        speech_arr,
        sample_rate,
        vad_probabilities=vad_probabilities,
        noise_audio=noise_arr,
        noise_spectrum_override=conservative_noise_spectrum,
        noise_reference_source_override="validated_conservative",
    )
    check_analysis_cancelled(cancel_check)
    smoothed_spectrum = smooth_spectrum_perceptual(
        spectrum_result.freqs,
        spectrum_result.median_spectrum_db,
    )
    check_analysis_cancelled(cancel_check)
    spectral_confidence = float(spectrum_result.residual_confidence)
    noise_referenced_snr_db = float(spectrum_result.snr_db)
    snr_confidence = float(snr_reliability_weight(noise_referenced_snr_db))
    active_duration_confidence = _clamp(float(features["active_duration_s"]) / 3.0, 0.0, 1.0)
    loudness_confidence = _clamp(float(features["loudness_window_count"]) / 8.0, 0.0, 1.0)
    if int(features["short_term_window_count"]) == 0:
        loudness_confidence *= 0.6
    capture_confidence = _bounded_quality_score(
        [
            (spectral_confidence, 0.30),
            (snr_confidence, 0.22),
            (noise_reference.quality_score, 0.23),
            (active_duration_confidence, 0.17),
            (loudness_confidence, 0.08),
        ]
    )
    voice_reliable = bool(
        noise_referenced_snr_db >= 6.0
        and float(features["active_duration_s"]) >= 2.0
        and not spectrum_result.used_single_spectrum_fallback
    )
    # Automatic makeup rides the measured loudness, so it is offered only
    # for a capture that can be relied on, whatever its score.
    capture_reliable = bool(voice_reliable and noise_reference.status == "usable")
    # A questionable recording withholds only the gate and suppressor tuned on it.
    joint_withheld_for = (
        "questionable_noise_reference" if noise_reference.status == "questionable" else None
    )
    # A silent recording with no quiet frames in the voice take leaves no noise estimate,
    # so the speech-to-noise ratio reads against -120 dB and means nothing.
    noise_floor_unknown = bool(
        SILENT_REFERENCE_REASON in noise_reference.reasons
        and noise_reference.in_capture_spectrum_db is None
    )

    range_lo, range_hi = _gate_range_db_bounds()
    incumbent_range_db = range_hi
    if isinstance(incumbent_settings, Mapping):
        raw_incumbent_gate = incumbent_settings.get("gate")
        if isinstance(raw_incumbent_gate, Mapping):
            raw_range = raw_incumbent_gate.get("range_db")
            if isinstance(raw_range, (int, float)) and not isinstance(raw_range, bool):
                if np.isfinite(float(raw_range)):
                    incumbent_range_db = _clamp(float(raw_range), range_lo, range_hi)

    noise_frame_db = _frame_rms_db(noise_arr, sample_rate)
    noise_p95_db = float(np.percentile(noise_frame_db, 95.0)) if noise_frame_db.size else conservative_noise_rms_db
    raw_spread = noise_reference.metrics.get("rms_spread_db")
    noise_rms_spread_db = float(raw_spread) if isinstance(raw_spread, (int, float)) and np.isfinite(float(raw_spread)) else None
    gate_settings = _recommend_gate_settings(
        vad_available=vad_available,
        noise_rms_db=conservative_noise_rms_db,
        speech_floor_db=speech_floor_db,
        speech_body_db=speech_body_db,
        speech_snr_db=speech_snr_db,
        speech_dynamic_range_db=speech_dynamic_range_db,
        range_db=incumbent_range_db,
        noise_p95_db=noise_p95_db,
        noise_rms_spread_db=noise_rms_spread_db,
        intra_phrase_gaps_ms=features.get("intra_phrase_gaps_ms"),
    )
    # Reuse proposed-gate evidence across suppression candidates. Compressor
    # calibration later uses the final selected frontend's activity evidence.
    joint_vad_probabilities = vad_probabilities
    joint_noise_vad_probabilities = noise_vad_probabilities
    joint_vad_backend = vad_analysis_backend
    joint_noise_vad_backend = noise_vad_backend
    # The posteriors depend on the pre-gain alone, so at unity gain they are the ones above.
    if joint_withheld_for is None and vad_available and float(gate_settings["vad_pre_gain"]) != 1.0:
        joint_vad_probabilities, joint_vad_backend = analyze_offline_vad(
            speech_arr,
            sample_rate,
            threshold=float(gate_settings["vad_threshold"]),
            pre_gain=float(gate_settings["vad_pre_gain"]),
        )
        joint_noise_vad_probabilities, joint_noise_vad_backend = (
            analyze_offline_vad(
                noise_arr,
                sample_rate,
                threshold=float(gate_settings["vad_threshold"]),
                pre_gain=float(gate_settings["vad_pre_gain"]),
            )
        )
        check_analysis_cancelled(cancel_check)
    deesser_settings, deesser_diag = _recommend_deesser_settings(
        freqs=spectrum_result.freqs,
        spectrum_db=smoothed_spectrum,
        capture_confidence=capture_confidence,
        noise_reference_quality=noise_reference.quality_score,
        noise_reference_status=noise_reference.status,
        robust_sibilance_excess_db=float(features["sibilance_excess_db"]),
        frame_evidence=features["deesser_frame_evidence"],
    )
    compressor_settings, compressor_diag = _recommend_compressor_settings(
        speech_body_db=speech_body_db,
        speech_loudness_lufs=float(features["short_term_lufs"]),
        loudness_range_db=speech_dynamic_range_db,
        speech_snr_db=speech_snr_db,
        capture_confidence=capture_confidence,
        dynamics_intensity=dynamics_intensity,
        custom_target_p95_db=custom_target_p95_db,
        custom_peak_cap_db=custom_peak_cap_db,
        target_lufs=target_lufs,
        capture_reliable=capture_reliable,
        speech_peak_db=speech_peak_db,
    )
    compressor_settings["noise_reference_reliability"] = float(
        np.clip(noise_reference.quality_score, 0.0, 1.0)
    )

    if progress_callback is not None:
        progress_callback("Fitting voice EQ...", 20)
    eq_settings: dict[str, Any] | None = None
    eq_error: str | None = None
    try:
        eq_settings, _validation = analyze_auto_eq(
            speech_arr,
            sample_rate,
            target_preset,
            vad_probabilities=vad_probabilities,
            noise_audio=noise_arr,
            noise_spectrum_override=conservative_noise_spectrum,
            noise_reference_quality=noise_reference.quality_score,
            noise_reference_status=noise_reference.status,
            noise_reference_reasons=noise_reference.reasons,
            chain_settings={
                "deesser": deesser_settings,
                # Fit EQ before compressor calibration.  The initial
                # auto-makeup proposal must not make a valid EQ candidate
                # look unsafe before the compressor search can repair it.
                "compressor": {"enabled": False},
                "limiter": dict(effective_limiter_settings),
            },
            cancel_check=cancel_check,
        )
    except AnalysisCancelled:
        raise
    except Exception as exc:  # pragma: no cover - exercised through return shape
        eq_error = str(exc)

    incumbent_payload = dict(incumbent_settings or {})
    incumbent_eq = incumbent_payload.get("eq")

    simulation_eq_settings = eq_settings or {
        "band_freqs": list(EQ_FREQUENCIES),
        "band_gains": [0.0] * len(EQ_FREQUENCIES),
        "band_qs": [1.41] * len(EQ_FREQUENCIES),
    }
    compressor_calibration: dict[str, Any] = {
        "backend": "unavailable",
        "target_gain_reduction_db": float(compressor_diag["target_p95_reduction_db"]),
        "measured_gain_reduction_db": None,
        "target_p95_gain_reduction_db": float(
            compressor_diag["target_p95_reduction_db"]
        ),
        "measured_p95_gain_reduction_db": None,
        "target_p95_tolerance_db": _COMPRESSOR_P95_TARGET_TOLERANCE_DB,
        "target_p95_met": False,
        "iterations": 0,
    }
    check_analysis_cancelled(cancel_check)

    incumbent_gate = incumbent_payload.get("gate")
    incumbent_suppressor = incumbent_payload.get("suppressor") or incumbent_payload.get(
        "rnnoise"
    )
    if progress_callback is not None and joint_withheld_for is None:
        progress_callback("Tuning noise suppression and gate...", 25)
    joint_tuning = tune_gate_suppression_dynamics(
        noise_arr,
        speech_arr,
        sample_rate,
        gate_settings,
        compressor_settings,
        simulation_eq_settings,
        deesser_settings,
        effective_limiter_settings,
        vad_probabilities=joint_vad_probabilities,
        noise_vad_probabilities=joint_noise_vad_probabilities,
        noise_model=noise_model,
        suppressor_strength=suppressor_strength,
        suppressor_enabled=suppressor_enabled,
        incumbent_settings={
            "gate": incumbent_gate or gate_settings,
            "suppressor": incumbent_suppressor
            or {
                "enabled": suppressor_enabled,
                "strength": suppressor_strength,
                "model": noise_model,
            },
        },
        withheld_for=joint_withheld_for,
        cancel_check=cancel_check,
        progress_callback=progress_callback,
    )
    if joint_tuning.get("apply_recommended"):
        gate_settings = dict(joint_tuning.get("gate_settings") or gate_settings)
        suppressor_settings = dict(
            joint_tuning.get("suppressor_settings")
            or {
                "enabled": suppressor_enabled,
                "strength": suppressor_strength,
                "model": noise_model,
            }
        )
    else:
        # Inconclusive or unavailable evidence preserves the caller's exact
        # controls. Other setup stages may still be independently reviewed.
        # A withheld search recommends nothing from the recording: without the
        # caller's gate, the factory one stands.
        fallback_gate = asdict(GateSettings()) if joint_withheld_for else gate_settings
        gate_settings = dict(incumbent_gate or fallback_gate)
        suppressor_settings = dict(
            incumbent_suppressor
            or {
                "enabled": suppressor_enabled,
                "strength": suppressor_strength,
                "model": noise_model,
            }
        )

    # The panel turns legacy Auto-EQ arrays into the typed correction/tone
    # layers during apply. Recreate that same payload for the pre-apply safety
    # simulation whenever the incumbent typed EQ is available.
    full_chain_eq_settings: dict[str, Any] | None = simulation_eq_settings
    full_chain_eq_error: str | None = None
    if eq_settings is not None and "bands" not in eq_settings:
        try:
            current_eq = (
                EQSettings()
                if incumbent_eq is None
                else EQSettings.from_dict(_typed_eq_payload(incumbent_eq))
            )
            full_chain_eq_settings = build_eq_candidate_settings(
                current_eq,
                eq_settings["band_freqs"],
                eq_settings["band_gains"],
                eq_settings["band_qs"],
                layer="correction",
                enabled=bool(eq_settings.get("enabled", True)),
                dynamic_mud_proposal=eq_settings.get("dynamic_mud_proposal"),
            ).to_dict()
        except (KeyError, TypeError, ValueError) as exc:
            full_chain_eq_settings = None
            full_chain_eq_error = f"{type(exc).__name__}: {exc}"

    full_chain_raw_available = raw_noise_arr is not None and raw_speech_arr is not None
    full_chain_speech = raw_speech_arr if full_chain_raw_available else speech_arr
    full_chain_settings = {
        "gate": dict(gate_settings),
        "rnnoise": dict(suppressor_settings),
        "deesser": dict(deesser_settings),
        "compressor": dict(compressor_settings),
        "warmth": dict(effective_warmth_settings),
        "limiter": dict(effective_limiter_settings),
        "full_chain": True,
        "input_pre_filtered": not full_chain_raw_available,
        "input_cleanup_mode": str(input_cleanup_mode),
        "processing_mode": str(processing_mode),
        "vad_available": bool(vad_available),
        "return_output_audio": True,
    }
    if eq_settings is not None and full_chain_eq_settings is not None:
        check_analysis_cancelled(cancel_check)
        if progress_callback is not None:
            progress_callback("Preparing selected input processing for compression...", 55)
        # Render the selected frontend once. Every compressor candidate then
        # receives the same processed audio and causal controller evidence.
        frontend = simulate_candidate_chain(
            np.asarray(full_chain_speech, dtype=np.float32),
            sample_rate,
            {**full_chain_eq_settings, "enabled": False},
            {
                **full_chain_settings,
                "deesser": {"enabled": False},
                "compressor": {**compressor_settings, "enabled": False},
                "warmth": {"enabled": False},
                "limiter": {"enabled": False},
                "return_auto_makeup_activity": True,
            },
        )
        compressor_settings, compressor_calibration = _calibrate_compressor_threshold(
            speech_audio=np.asarray(frontend["output_audio"], dtype=np.float32),
            sample_rate=sample_rate,
            eq_settings=full_chain_eq_settings,
            deesser_settings=deesser_settings,
            compressor_settings=compressor_settings,
            target_p95_db=float(compressor_diag["target_p95_reduction_db"]),
            target_median_db=float(compressor_diag["target_median_reduction_db"]),
            peak_cap_db=float(compressor_diag["peak_reduction_cap_db"]),
            limiter_settings=effective_limiter_settings,
            warmth_settings=effective_warmth_settings,
            auto_makeup_activity=frontend["auto_makeup_activity"],
            cancel_check=cancel_check,
            progress_callback=progress_callback,
        )
        full_chain_settings["compressor"] = dict(compressor_settings)

    dynamics_confidence = _clamp(speech_dynamic_range_db / 8.0, 0.0, 1.0)
    quiet_room_confidence = _clamp(
        (-32.0 - conservative_noise_rms_db) / 18.0,
        0.0,
        1.0,
    )
    eq_confidence = float(eq_settings.get("analysis_confidence", capture_confidence)) if eq_settings else capture_confidence
    gate_confidence = float(np.clip(0.55 * capture_confidence + 0.45 * snr_confidence, 0.0, 1.0))
    deesser_confidence = _bounded_quality_score(
        [
            (capture_confidence, 0.55),
            (float(deesser_diag["frame_evidence_confidence"]), 0.45),
        ]
    )
    compressor_confidence = float(np.clip(0.55 * capture_confidence + 0.45 * dynamics_confidence, 0.0, 1.0))

    if progress_callback is not None:
        progress_callback("Checking final headroom and dynamics...", 95)
    offline_validation: dict[str, Any] | None = None
    offline_validation_passed = False
    requested_loudness_headroom_safe = False
    loudness_key, loudness_floor = _loudness_floor(compressor_settings)
    requested_loudness = float(compressor_settings[loudness_key])
    input_too_hot = _input_too_hot(float(features["short_term_lufs"]), compressor_settings)
    allowance_db = _limiter_allowance_db(
        effective_limiter_settings, compressor_settings, input_too_hot
    )
    input_gain_shortfall_db = 0.0
    full_chain_active_gain_db = 0.0
    full_chain_voice_dropout = False
    full_chain_headroom_safe = False

    try:
        if full_chain_eq_settings is None:
            raise ValueError(
                "typed candidate EQ settings are unavailable"
                + (f" ({full_chain_eq_error})" if full_chain_eq_error else "")
            )
        offline_validation = simulate_candidate_chain(
            np.asarray(full_chain_speech, dtype=np.float32),
            sample_rate,
            full_chain_eq_settings,
            full_chain_settings,
        )
        requested_loudness_headroom_safe = _headroom_safe(offline_validation, allowance_db)

        def render_with(compressor: dict[str, Any]) -> dict[str, Any]:
            check_analysis_cancelled(cancel_check)
            return simulate_candidate_chain(
                np.asarray(full_chain_speech, dtype=np.float32),
                sample_rate,
                full_chain_eq_settings,
                {**full_chain_settings, "compressor": compressor},
            )

        compressor_settings, offline_validation = _fit_loudness_to_headroom(
            full_chain_settings["compressor"], offline_validation, render_with, allowance_db
        )
        if input_too_hot and not _headroom_safe(offline_validation, allowance_db):
            # Nothing fits, so this is still the request's reading. Makeup can
            # go down to the floor; only what is short there needs less gain.
            floor_reading = render_with({**compressor_settings, loudness_key: loudness_floor})
            input_gain_shortfall_db = _released_excess_db(floor_reading)
        full_chain_settings["compressor"] = dict(compressor_settings)
        rendered_full_chain = np.asarray(
            offline_validation.pop("output_audio"), dtype=np.float32
        )
        full_chain_active_gain_db = _active_speech_gain_db(
            features, _frame_rms_db(rendered_full_chain, sample_rate)
        )
        full_chain_voice_dropout = full_chain_active_gain_db < -12.0
        full_chain_headroom_safe = _headroom_safe(offline_validation, allowance_db)
        output_true_peak = float(offline_validation.get("output_true_peak_db", 120.0))
        ceiling = float(
            offline_validation.get(
                "limiter_effective_ceiling_db",
                effective_limiter_settings["ceiling_db"],
            )
        )
        compressor_gr = float(
            offline_validation.get("compressor_gain_reduction_db", 120.0)
        )
        compressor_p95 = float(
            offline_validation.get("compressor_gain_reduction_p95_db", compressor_gr)
        )
        deesser_gr = float(offline_validation.get("deesser_gain_reduction_db", 120.0))
        offline_validation_passed = bool(
            np.isfinite([output_true_peak, compressor_gr, deesser_gr]).all()
            and output_true_peak <= ceiling + 0.15
            and compressor_gr
            <= float(compressor_diag["peak_reduction_cap_db"]) + 0.25
            and compressor_p95
            <= float(compressor_diag["target_p95_reduction_db"]) + 1.25
            and deesser_gr <= 10.0
            and not full_chain_voice_dropout
            and full_chain_raw_available
            and full_chain_headroom_safe
        )
    except AnalysisCancelled:
        raise
    except Exception as exc:  # pragma: no cover - defensive diagnostics
        offline_validation = {"error": str(exc), "simulation_backend": "unavailable"}

    weak_capture = bool(
        not voice_reliable
        or noise_reference.status not in ("usable", "questionable")
        or noise_floor_unknown
        or noise_referenced_snr_db < 8.0
        or capture_confidence < 0.50
    )
    eq_apply_recommended = bool(
        eq_settings is not None
        and eq_settings.get("apply_recommended", True)
    )
    eq_blocks_apply = not eq_apply_recommended

    setup_confidence = _bounded_quality_score(
        [
            (eq_confidence, 0.35),
            (gate_confidence, 0.25),
            (max(deesser_confidence, 0.50) if not deesser_diag["enabled"] else deesser_confidence, 0.15),
            (compressor_confidence, 0.15),
            (quiet_room_confidence, 0.10),
        ]
    )

    uncertainty_reasons: list[str] = []
    uncertainty_reasons.extend(noise_reference.reasons)
    compressor_target_met, compressor_target_reason = _compressor_p95_target_status(
        compressor_calibration,
        float(compressor_diag["target_p95_reduction_db"]),
    )
    compressor_calibration["target_p95_met"] = compressor_target_met
    compressor_calibration[
        "target_p95_tolerance_db"
    ] = _COMPRESSOR_P95_TARGET_TOLERANCE_DB
    if compressor_target_reason is not None:
        uncertainty_reasons.append(compressor_target_reason)
    if float(features["active_duration_s"]) < 2.0:
        uncertainty_reasons.append("too little VAD-active speech")
    if noise_referenced_snr_db < 8.0:
        uncertainty_reasons.append("speech-to-noise ratio is weak")
    if spectrum_result.used_single_spectrum_fallback:
        uncertainty_reasons.append("too few voiced frames for a stable spectrum")
    elif capture_confidence < 0.50:
        uncertainty_reasons.append("overall capture quality is low")
    if not offline_validation_passed:
        if offline_validation is not None and "error" in offline_validation:
            uncertainty_reasons.append(
                f"full-chain validation failed: {offline_validation['error']}"
            )
        elif full_chain_voice_dropout:
            uncertainty_reasons.append(
                "full-chain gate/suppressor silenced active speech"
            )
        elif not full_chain_raw_available:
            uncertainty_reasons.append(
                "raw full-chain capture is unavailable for input validation"
            )
        elif offline_validation is not None and not _headroom_safe(offline_validation, allowance_db):
            # No makeup keeps headroom.
            uncertainty_reasons.append(
                "the microphone level leaves too little headroom; lower the input gain by about "
                f"{np.ceil(input_gain_shortfall_db):.0f} dB"
                if np.isfinite(input_gain_shortfall_db) and input_gain_shortfall_db > 0.0
                else "final full-chain headroom validation did not pass"
            )
        else:
            uncertainty_reasons.append("offline DSP validation did not pass")
    if offline_validation and offline_validation.get("simulation_backend") != "rust":
        uncertainty_reasons.append("offline DSP validation could not run, so these settings are advisory")
        setup_confidence *= 0.90
    if eq_blocks_apply:
        uncertainty_reasons.append("Auto-EQ abstained from this capture")
    apply_recommended = bool(
        not weak_capture
        and not eq_blocks_apply
        and offline_validation_passed
        and compressor_target_met
    )
    if weak_capture:
        setup_confidence = min(setup_confidence, 0.49)
    setup_confidence = float(np.clip(setup_confidence, 0.0, 1.0))

    return {
        "eq_settings": eq_settings,
        "eq_error": eq_error,
        "gate_settings": gate_settings,
        "suppressor_settings": suppressor_settings,
        "deesser_settings": deesser_settings,
        "compressor_settings": compressor_settings,
        "limiter_settings": dict(effective_limiter_settings),
        "diagnostics": {
            "joint_tuning": joint_tuning,
            "setup_confidence": setup_confidence,
            "recommendation_uncertainty": 1.0 - setup_confidence,
            "confidence_semantics": "bounded_quality_score",
            "uncertainty_reasons": uncertainty_reasons,
            "weak_capture": weak_capture,
            "apply_recommended": apply_recommended,
            "capture_confidence": capture_confidence,
            "eq_confidence": eq_confidence,
            "gate_confidence": gate_confidence,
            "deesser_confidence": deesser_confidence,
            "compressor_confidence": compressor_confidence,
            "noise_rms_db": noise_rms_db,
            "conservative_noise_rms_db": conservative_noise_rms_db,
            "noise_reference_quality": noise_reference.diagnostics(),
            "noise_peak_db": noise_peak_db,
            "speech_rms_db": speech_rms_db,
            "speech_peak_db": speech_peak_db,
            "speech_floor_db": speech_floor_db,
            "speech_body_db": speech_body_db,
            "speech_dynamic_range_db": speech_dynamic_range_db,
            "speech_frame_dynamic_range_db": frame_dynamic_range_db,
            "speech_snr_db": speech_snr_db,
            "noise_referenced_snr_db": noise_referenced_snr_db,
            "noise_reference_source": spectrum_result.noise_reference_source,
            "vad_active_duration_s": features["active_duration_s"],
            "vad_active_ratio": features["active_ratio"],
            "short_term_lufs": features["short_term_lufs"],
            "short_term_loudness_window_count": features[
                "short_term_window_count"
            ],
            "short_term_lufs_source": features["short_term_lufs_source"],
            "momentary_lufs": features["momentary_lufs"],
            "active_loudness_spread_db": features[
                "active_loudness_spread_db"
            ],
            "loudness_range_db": features["loudness_range_db"],
            "robust_band_energy_db": features["band_energy_db"],
            "gate_mode_label": GATE_MODE_LABELS[gate_settings["gate_mode"]],
            "sibilance_excess_db": deesser_diag["sibilance_excess_db"],
            "sibilance_peak_hz": deesser_diag["peak_hz"],
            "deesser_enabled": deesser_diag["enabled"],
            "deesser_detection_probability": deesser_diag[
                "detection_probability"
            ],
            "deesser_enable_probability_threshold": deesser_diag[
                "enable_probability_threshold"
            ],
            "deesser_model_version": deesser_diag["model_version"],
            "deesser_clip_features": deesser_diag["clip_features"],
            "deesser_persistent_shape": deesser_diag["persistent_shape"],
            "deesser_frame_evidence_confidence": deesser_diag[
                "frame_evidence_confidence"
            ],
            "deesser_temporal_contrast_db": deesser_diag[
                "temporal_contrast_db"
            ],
            "deesser_candidate_frame_ratio": deesser_diag[
                "candidate_frame_ratio"
            ],
            "deesser_candidate_snr_db": deesser_diag["candidate_snr_db"],
            "compressor_auto_makeup_enabled": compressor_diag["auto_makeup_enabled"],
            "compressor_target_lufs": compressor_diag["target_lufs"],
            "dynamics_intensity": compressor_diag["dynamics_intensity"],
            "compressor_calibration": compressor_calibration,
            "requested_loudness_headroom_safe": requested_loudness_headroom_safe,
            "loudness_lowered_db": requested_loudness - float(compressor_settings[loudness_key]),
            "vad_available": bool(vad_available),
            "vad_analysis_backend": vad_analysis_backend,
            "noise_vad_analysis_backend": noise_vad_backend,
            "joint_vad_analysis_backend": joint_vad_backend,
            "joint_noise_vad_analysis_backend": joint_noise_vad_backend,
            "joint_vad_threshold": float(gate_settings["vad_threshold"]),
            "joint_vad_pre_gain": float(gate_settings["vad_pre_gain"]),
            "vad_probability_used": bool(features["vad_probability_used"]),
            "vad_active_frame_ratio": float(features["vad_active_frame_ratio"]),
            "offline_validation_passed": offline_validation_passed,
            "offline_validation_full_chain": True,
            "full_chain_raw_capture_used": full_chain_raw_available,
            "full_chain_active_gain_db": full_chain_active_gain_db,
            "full_chain_voice_dropout": full_chain_voice_dropout,
            "limiter_allowance_db": allowance_db,
            "offline_headroom_safe": bool(
                _headroom_safe(offline_validation, allowance_db)
                if offline_validation is not None
                else False
            ),
            "offline_validation": offline_validation,
        },
    }


def _shape_error_db(
    measured_freqs: np.ndarray,
    measured_db: np.ndarray,
    target_preset: str,
    *,
    reference_db: np.ndarray | None = None,
) -> float:
    """Return voice-band error for a house curve or a voice-safe tone delta."""
    from .auto_eq_parts.target import get_target_curve
    from .signal_processing import log_freq_quadrature_weights, weighted_quantile

    mask = (measured_freqs >= 80.0) & (measured_freqs <= 12_000.0)
    if np.count_nonzero(mask) < 8:
        return float("inf")
    measured = np.asarray(measured_db[mask], dtype=float)
    freqs = np.asarray(measured_freqs[mask], dtype=float)
    if reference_db is None:
        reference = measured.copy()
    else:
        reference_arr = np.asarray(reference_db, dtype=float)
        if reference_arr.shape != np.asarray(measured_db).shape:
            return float("inf")
        reference = reference_arr[mask]
    if reference.shape != measured.shape:
        return float("inf")
    target = np.asarray(
        get_target_curve(freqs, target_preset, reference, target_mode="adaptive"),
        dtype=float,
    )
    weights = log_freq_quadrature_weights(freqs)
    if reference_db is None:
        measured -= weighted_quantile(measured, weights, 0.5)
        target -= weighted_quantile(target, weights, 0.5)
        return float(np.sqrt(np.sum(weights * np.square(measured - target))))

    measured_delta = measured - reference
    measured_delta -= weighted_quantile(measured_delta, weights, 0.5)
    target -= weighted_quantile(target, weights, 0.5)
    return float(np.sqrt(np.sum(weights * np.square(measured_delta - target))))


def _verification_outcome(
    decision: str,
    reasons: list[str],
    reason_codes: list[str],
    reduction_targets: list[str] | None = None,
    **details: Any,
) -> dict[str, Any]:
    """Build a stable verifier result, including actionable diagnostics."""
    result: dict[str, Any] = {
        "decision": decision,
        "reasons": list(reasons),
        "reason_codes": list(reason_codes),
        "reduction_targets": list(reduction_targets or ()),
        "perceptual_validation": False,
    }
    result.update(details)
    return result


def _band_levels_db(audio: np.ndarray, sample_rate: int, low_hz: float, high_hz: float) -> np.ndarray:
    frames = np.lib.stride_tricks.sliding_window_view(
        np.asarray(audio, dtype=float), _DULLING_FRAME
    )[::_DULLING_HOP] * np.hanning(_DULLING_FRAME)
    power = np.abs(np.fft.rfft(frames, axis=1)) ** 2
    freqs = np.fft.rfftfreq(_DULLING_FRAME, 1.0 / sample_rate)
    return 10.0 * np.log10(power[:, (freqs >= low_hz) & (freqs < high_hz)].sum(axis=1) + 1e-20)


def _sibilant_change_db(
    voice_in: np.ndarray,
    voice_out: np.ndarray,
    noise_in: np.ndarray,
    sample_rate: int,
) -> tuple[float | None, int]:
    """How much the frontend took off the voice's own sibilants, from the take alone.

    Mean level change of 5-9 kHz in the sibilant frames (top tenth of the input by
    that band, and 10 dB above the room-noise capture's median there) minus the
    mean change of 250-2000 Hz in the voiced frames (top third of the input by
    that band). Negative is a loss. ``None`` when fewer than
    ``SUPPRESSOR_DULLING_MIN_FRAMES`` frames qualify. The two takes must be aligned
    sample for sample, which the native simulator's output is.
    """
    if voice_in.size != voice_out.size or voice_in.size < _DULLING_FRAME or noise_in.size < _DULLING_FRAME:
        return None, 0
    high_in, high_out = (_band_levels_db(audio, sample_rate, 5_000.0, 9_000.0) for audio in (voice_in, voice_out))
    body_in, body_out = (_band_levels_db(audio, sample_rate, 250.0, 2_000.0) for audio in (voice_in, voice_out))
    room_high = float(np.median(_band_levels_db(noise_in, sample_rate, 5_000.0, 9_000.0)))
    sibilant = (high_in >= np.percentile(high_in, 90)) & (high_in >= room_high + 10.0)
    count = int(np.count_nonzero(sibilant))
    if count < SUPPRESSOR_DULLING_MIN_FRAMES:
        return None, count
    voiced = body_in >= np.percentile(body_in, 67)
    return float(np.mean((high_out - high_in)[sibilant]) - np.mean((body_out - body_in)[voiced])), count


def validate_voice_setup_verification(
    noise_audio: np.ndarray,
    original_speech_audio: np.ndarray,
    verification_speech_audio: np.ndarray,
    sample_rate: int,
    setup_result: Mapping[str, Any],
    target_preset: str,
    *,
    raw_noise_audio: np.ndarray | None = None,
    raw_verification_speech_audio: np.ndarray | None = None,
    verification_chain_settings: Mapping[str, Any] | None = None,
    cancel_check: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    """Validate the exact candidate chain against a second speech capture.

    Callers without full-chain context validate downstream stages only.
    Voice Setup supplies raw captures and the exact post-apply chain to
    enable the native full-chain renderer.
    """
    check_analysis_cancelled(cancel_check)
    noise = np.asarray(noise_audio, dtype=np.float32)
    original = np.asarray(original_speech_audio, dtype=np.float32)
    verification = np.asarray(verification_speech_audio, dtype=np.float32)
    if verification.size < int(sample_rate * SPEECH_MIN_DURATION_S):
        return _verification_outcome(
            "retry",
            ["verification passage was too short; repeat for at least 3 seconds"],
            ["verification_capture_too_short"],
        )
    if raw_capture_is_clipped(verification, sample_rate):
        return _verification_outcome(
            "retry",
            [
                "verification passage was non-finite or clipped; "
                "lower input gain and repeat"
            ],
            ["verification_capture_invalid"],
        )

    effective_limiter_settings = normalise_limiter_settings(
        setup_result.get("limiter_settings"),
        require_complete=True,
    )
    if effective_limiter_settings is None:
        return _verification_outcome(
            "rollback",
            ["candidate limiter settings are missing"],
            ["candidate_settings_incomplete"],
        )

    raw_eq_settings = setup_result.get("eq_settings")
    if not isinstance(raw_eq_settings, Mapping):
        return _verification_outcome(
            "rollback",
            ["candidate EQ settings are missing"],
            ["candidate_settings_incomplete"],
        )
    eq_settings = dict(raw_eq_settings)
    if "bands" in eq_settings:
        try:
            from ..config import EQSettings

            EQSettings.from_dict(_typed_eq_payload(eq_settings))
        except (TypeError, ValueError):
            return _verification_outcome(
                "rollback",
                ["candidate EQ bands are incomplete"],
                ["candidate_settings_incomplete"],
            )
    elif any(
        key not in eq_settings
        or not isinstance(eq_settings[key], (list, tuple))
        or len(eq_settings[key]) != len(EQ_FREQUENCIES)
        for key in ("band_freqs", "band_gains", "band_qs")
    ):
        return _verification_outcome(
            "rollback",
            ["candidate EQ bands are incomplete"],
            ["candidate_settings_incomplete"],
        )

    requested_chain = verification_chain_settings
    if requested_chain is None:
        candidate_chain = setup_result.get("verification_chain_settings")
        if isinstance(candidate_chain, Mapping):
            requested_chain = candidate_chain
    full_chain = bool(
        isinstance(requested_chain, Mapping) and requested_chain.get("full_chain")
    )
    if full_chain:
        chain = _comparison_chain_settings(setup_result, requested_chain)
        if isinstance(requested_chain, Mapping) and "vad_available" in requested_chain:
            chain["vad_available"] = bool(requested_chain["vad_available"])
        else:
            diagnostics = setup_result.get("diagnostics")
            if isinstance(diagnostics, Mapping) and "vad_available" in diagnostics:
                chain["vad_available"] = bool(diagnostics["vad_available"])
        raw_inputs = (raw_noise_audio, raw_verification_speech_audio)
        if all(audio is not None for audio in raw_inputs):
            chain["input_pre_filtered"] = False
            render_noise = np.asarray(raw_noise_audio, dtype=np.float32)
            render_verification = np.asarray(
                raw_verification_speech_audio, dtype=np.float32
            )
        else:
            # A headless caller can still verify the gate and suppressor
            # on captures that were already passed through the fixed pre-filter.
            chain["input_pre_filtered"] = True
            render_noise = noise
            render_verification = verification
        chain["return_output_audio"] = True
    else:
        chain = {
            "deesser": dict(setup_result.get("deesser_settings") or {}),
            "compressor": dict(setup_result.get("compressor_settings") or {}),
            "limiter": dict(effective_limiter_settings),
            "return_output_audio": True,
        }
        if isinstance(setup_result.get("warmth_settings"), Mapping):
            chain["warmth"] = dict(setup_result["warmth_settings"])
        render_noise = noise
        render_verification = verification

    if full_chain:
        for name, audio in (
            ("noise", render_noise),
            ("verification", render_verification),
        ):
            if raw_capture_is_clipped(audio, sample_rate):
                return _verification_outcome(
                    "retry",
                    [f"raw {name} capture was non-finite or clipped"],
                    ["verification_capture_invalid"],
                )
    processed = simulate_candidate_chain(
        render_verification,
        sample_rate,
        eq_settings,
        chain,
    )
    check_analysis_cancelled(cancel_check)
    processed_noise = simulate_candidate_chain(
        render_noise,
        sample_rate,
        eq_settings,
        chain,
    )
    check_analysis_cancelled(cancel_check)
    if (
        processed.get("simulation_backend") != "rust"
        or "output_audio" not in processed
        or "output_audio" not in processed_noise
    ):
        return _verification_outcome(
            "rollback",
            ["native verification renderer is unavailable"],
            ["native_verification_unavailable"],
            simulation_backend=processed.get("simulation_backend", "unavailable"),
        )

    rendered = np.asarray(processed.pop("output_audio"), dtype=np.float32)
    rendered_noise = np.asarray(processed_noise.pop("output_audio"), dtype=np.float32)
    suppressor = chain.get("suppressor") or {}
    suppressor_on = full_chain and suppressor.get("enabled", True) is not False
    frontend_voice = None
    if suppressor_on:
        # The frontend alone (pre-filter, gate, suppressor), as analyze_voice_setup renders it.
        frontend_chain = {
            **chain,
            "deesser": {"enabled": False},
            "compressor": {**dict(chain.get("compressor") or {}), "enabled": False},
            "limiter": {"enabled": False},
        }
        frontend_voice = np.asarray(
            simulate_candidate_chain(
                render_verification, sample_rate, {**eq_settings, "enabled": False}, frontend_chain
            )["output_audio"],
            dtype=np.float32,
        )
        check_analysis_cancelled(cancel_check)
    tone_audio = None
    if TONAL_CHECK_BYPASSES_SUPPRESSOR and suppressor_on:
        bypass_chain = {**chain, "suppressor": {**suppressor, "enabled": False}}
        tone_audio = tuple(
            np.asarray(
                simulate_candidate_chain(audio, sample_rate, eq_settings, bypass_chain)["output_audio"],
                dtype=np.float32,
            )
            for audio in (render_verification, render_noise)
        )
        check_analysis_cancelled(cancel_check)
    original_spectrum = analyze_voice_spectrum(original, sample_rate)
    check_analysis_cancelled(cancel_check)
    before_spectrum = analyze_voice_spectrum(
        verification,
        sample_rate,
        noise_audio=noise,
    )
    check_analysis_cancelled(cancel_check)
    after_spectrum = analyze_voice_spectrum(
        rendered,
        sample_rate,
        noise_audio=rendered_noise,
    )
    check_analysis_cancelled(cancel_check)
    # Only the tonal check reads this; the SNR findings keep the real render's spectrum.
    tone_spectrum = (
        after_spectrum
        if tone_audio is None
        else analyze_voice_spectrum(tone_audio[0], sample_rate, noise_audio=tone_audio[1])
    )
    check_analysis_cancelled(cancel_check)
    before_error = _shape_error_db(
        before_spectrum.freqs,
        before_spectrum.median_spectrum_db,
        target_preset,
        reference_db=before_spectrum.median_spectrum_db,
    )
    after_error = _shape_error_db(
        tone_spectrum.freqs,
        tone_spectrum.median_spectrum_db,
        target_preset,
        reference_db=before_spectrum.median_spectrum_db,
    )
    original_shape = np.interp(
        before_spectrum.freqs,
        original_spectrum.freqs,
        original_spectrum.median_spectrum_db,
    )
    repeatability_mask = (
        (before_spectrum.freqs >= 80.0) & (before_spectrum.freqs <= 12_000.0)
    )
    repeatability_delta = (
        before_spectrum.median_spectrum_db[repeatability_mask]
        - original_shape[repeatability_mask]
    )
    repeatability_delta -= float(np.median(repeatability_delta))
    shape_delta = float(np.sqrt(np.mean(np.square(repeatability_delta))))
    original_level = _rms_db(original)
    verification_level = _rms_db(verification)
    before_features = _vad_masked_speech_features(
        verification,
        sample_rate,
        _rms_db(noise),
        noise_audio=noise,
    )
    check_analysis_cancelled(cancel_check)
    after_features = _vad_masked_speech_features(
        rendered,
        sample_rate,
        _rms_db(rendered_noise),
        noise_audio=rendered_noise,
    )
    check_analysis_cancelled(cancel_check)
    full_chain_active_gain_db = 0.0
    full_chain_voice_dropout = False
    if full_chain:
        full_chain_active_gain_db = _active_speech_gain_db(
            before_features, np.asarray(after_features["frame_db"], dtype=float)
        )
        full_chain_voice_dropout = full_chain_active_gain_db < -12.0
    compressor = setup_result.get("compressor_settings") or {}
    setup_diagnostics = setup_result.get("diagnostics")
    target_p95 = float(compressor.get("target_p95_reduction_db", 3.5))
    peak_cap = float(compressor.get("peak_reduction_cap_db", 8.0))
    measured_p95 = float(
        processed.get("compressor_gain_reduction_p95_db", 120.0)
    )
    measured_peak = float(processed.get("compressor_gain_reduction_db", 120.0))
    output_true_peak = float(processed.get("output_true_peak_db", 120.0))
    ceiling = float(
        processed.get(
            "limiter_effective_ceiling_db",
            effective_limiter_settings["ceiling_db"],
        )
    )
    limiter_events = int(processed.get("true_peak_limited_events", 0))
    main_limiter_gain_reduction = float(processed.get("limiter_gain_reduction_db", 0.0))
    true_peak_limiter_gain_reduction = float(
        processed.get("true_peak_limiter_gain_reduction_db", 0.0)
    )
    limiter_gain_reduction = max(main_limiter_gain_reduction, true_peak_limiter_gain_reduction)
    compressor_p95_excess = measured_p95 > target_p95 + _COMPRESSOR_P95_TARGET_TOLERANCE_DB
    deesser_p95 = float(processed.get("deesser_gain_reduction_p95_db", 0.0))
    deesser_limit = float(
        (setup_result.get("deesser_settings") or {}).get("max_reduction_db", 6.0)
    )
    deesser_excess = deesser_p95 > deesser_limit * 0.9
    # Only a setup that recorded the limiter allowance may lean on it; its final
    # true-peak stage keeps its limit. Anything else keeps the released rule.
    allowance_db = (
        float(setup_diagnostics.get("limiter_allowance_db", 0.0))
        if isinstance(setup_diagnostics, Mapping)
        else 0.0
    )
    main_limiter_limit = allowance_db if allowance_db > 0.0 else LIMITER_GAIN_REDUCTION_WARN_DB
    if allowance_db > 0.0:
        limiter_pressure = (
            main_limiter_gain_reduction > allowance_db
            or true_peak_limiter_gain_reduction > LIMITER_GAIN_REDUCTION_WARN_DB
        )
    else:
        limiter_pressure = limiter_gain_reduction > LIMITER_GAIN_REDUCTION_WARN_DB
    reduction_targets: list[str] = []
    if compressor_p95_excess:
        reduction_targets.append("compressor")
    if limiter_pressure:
        reduction_targets.append("limiter")
    if deesser_excess:
        reduction_targets.append("deesser")
    noise_reference = render_noise if full_chain else noise
    speech_reference = render_verification if full_chain else verification
    noise_change_db = _rms_db(rendered_noise) - _rms_db(noise_reference)
    speech_input_db = (
        _rms_db(speech_reference)
        if full_chain
        else float(processed.get("input_rms_db", _rms_db(verification)))
    )
    speech_gain_db = float(
        processed.get("output_rms_db", _rms_db(rendered))
    ) - speech_input_db
    relative_noise_change_db = noise_change_db - speech_gain_db
    snr_change_db = float(after_spectrum.snr_db - before_spectrum.snr_db)
    reasons: list[str] = []
    reason_codes: list[str] = []

    delivery_reasons: list[str] = []
    safety_reasons: list[str] = []
    safety_codes: list[str] = []
    if full_chain_voice_dropout:
        safety_codes.append("voice_gate_silencing")
        safety_reasons.append(
            "full-chain gate/suppressor reduced active speech by "
            f"{-full_chain_active_gain_db:.1f} dB"
        )
    if abs(verification_level - original_level) > 8.0:
        delivery_reasons.append(
            f"delivery level delta was {abs(verification_level - original_level):.1f} dB"
        )
    if shape_delta > 5.0:
        delivery_reasons.append(f"delivery shape delta was {shape_delta:.1f} dB")
    if not delivery_reasons:
        if after_error > before_error + 1.0:
            safety_codes.append("target_error")
            safety_reasons.append(
                f"target error worsened from {before_error:.1f} to {after_error:.1f} dB"
            )
        if relative_noise_change_db > 4.0:
            safety_codes.append("noise_safety_limit")
            safety_reasons.append(
                f"relative noise floor increased by {relative_noise_change_db:.1f} dB"
            )
        if snr_change_db < -4.0:
            safety_codes.append("snr_safety_limit")
            safety_reasons.append(f"SNR fell by {-snr_change_db:.1f} dB")
        if measured_peak > peak_cap + 0.25:
            safety_codes.append("compressor_peak_cap")
            safety_reasons.append(
                f"compressor peak reduction reached {measured_peak:.1f} dB "
                f"(cap {peak_cap:.1f} dB)"
            )
        if output_true_peak > ceiling + 0.15:
            safety_codes.append("true_peak_ceiling")
            safety_reasons.append(
                f"output true peak reached {output_true_peak:.1f} dBTP "
                f"(ceiling {ceiling:.1f} dBTP)"
            )
    if delivery_reasons:
        decision = "retry"
        reason_codes.append("verification_delivery_mismatch")
        reasons.append(
            "verification delivery differs too much from the setup passage ("
            + ", ".join(delivery_reasons)
            + "). Repeat the same passage at the same microphone distance "
            "and natural speaking level."
        )
    elif safety_reasons:
        decision = "rollback"
        reason_codes.extend(safety_codes)
        reasons.extend(safety_reasons)
    elif relative_noise_change_db > 3.0 and not reduction_targets:
        decision = "rollback"
        reason_codes.append("noise_deterioration")
        reasons.append(
            f"candidate increased relative noise floor by {relative_noise_change_db:.1f} dB"
        )
    elif reduction_targets:
        decision = "reduce"
        reason_codes.extend(f"{target}_excess" for target in reduction_targets)
        reasons.extend(
            {
                "compressor": (
                    f"compressor p95 reduction exceeded target by "
                    f"{measured_p95 - target_p95:.1f} dB"
                ),
                "limiter": " and ".join(
                    f"{stage} pressure reached {gain_reduction:.1f} dB"
                    for stage, gain_reduction, limit in (
                        ("limiter", main_limiter_gain_reduction, main_limiter_limit),
                        ("true-peak limiter", true_peak_limiter_gain_reduction, 1.0),
                    )
                    if gain_reduction > limit
                ),
                "deesser": (
                    f"de-esser p95 reduction reached {deesser_p95:.1f} dB"
                ),
            }[target]
            for target in reduction_targets
        )
    else:
        decision = "accept"
        reason_codes.append("accepted")
        scope = "full-chain" if full_chain else "downstream"
        reasons.append(f"repeatability and {scope} DSP constraints passed")

    # Advice only: the decision above is already made and stays. It is measured, and
    # offered in its own field, only when the proposal has a suppressor to blame.
    dulling_details: dict[str, Any] = {}
    if frontend_voice is not None:
        sibilant_change, _ = _sibilant_change_db(verification, frontend_voice, noise, sample_rate)
        dulling_db = None if sibilant_change is None else -sibilant_change
        advice = None
        if dulling_db is not None and dulling_db > SUPPRESSOR_DULLING_THRESHOLD_DB:
            reason_codes.append("suppressor_dulling")
            advice = f"noise suppression is dulling consonants by about {dulling_db:.0f} dB; lower its strength"
            if suppressor.get("model", "rnnoise") == "rnnoise":
                advice += " or use DeepFilterNet LL"
        dulling_details = {
            "suppressor_dulling_db": dulling_db,
            "suppressor_dulling_abstained": dulling_db is None,
            "suppressor_dulling_advice": advice,
        }

    spectral_snr = after_spectrum.spectral_snr_db
    snr_bands: dict[str, float] = {}
    if spectral_snr is not None:
        for name, low, high in (
            ("low", 80.0, 250.0),
            ("body", 250.0, 1_000.0),
            ("presence", 1_000.0, 4_500.0),
            ("sibilance", 4_500.0, 10_000.0),
        ):
            mask = (after_spectrum.freqs >= low) & (after_spectrum.freqs < high)
            if np.any(mask):
                snr_bands[name] = float(np.median(spectral_snr[mask]))

    return {
        **_verification_outcome(
            decision,
            reasons,
            reason_codes,
            reduction_targets,
        ),
        "evidence_scope": (
            "repeatability_and_full_chain_dsp_constraints"
            if full_chain
            else "repeatability_and_downstream_dsp_constraints"
        ),
        "full_chain": full_chain,
        "full_chain_active_gain_db": full_chain_active_gain_db,
        "full_chain_voice_dropout": full_chain_voice_dropout,
        "spectral_target_error_before_db": before_error,
        "spectral_target_error_after_db": after_error,
        "frequency_dependent_snr_db": snr_bands,
        "loudness_variation_before_db": float(
            before_features["active_loudness_spread_db"]
        ),
        "loudness_variation_after_db": float(
            after_features["active_loudness_spread_db"]
        ),
        "noise_floor_change_db": noise_change_db,
        "relative_noise_floor_change_db": relative_noise_change_db,
        "snr_change_db": snr_change_db,
        "compressor_gain_reduction_median_db": float(
            processed.get("compressor_gain_reduction_median_db", 0.0)
        ),
        "compressor_gain_reduction_p95_db": measured_p95,
        "compressor_gain_reduction_peak_db": measured_peak,
        "deesser_gain_reduction_median_db": float(
            processed.get("deesser_gain_reduction_median_db", 0.0)
        ),
        "deesser_gain_reduction_p95_db": float(
            processed.get("deesser_gain_reduction_p95_db", 0.0)
        ),
        "output_true_peak_db": output_true_peak,
        "limiter_activity_events": limiter_events,
        "limiter_gain_reduction_db": float(
            processed.get("limiter_gain_reduction_db", 0.0)
        ),
        "true_peak_limiter_gain_reduction_db": true_peak_limiter_gain_reduction,
        "limiter_pressure_db": limiter_gain_reduction,
        "clipped": bool(np.max(np.abs(rendered)) >= 1.0),
        "simulation_backend": processed.get("simulation_backend"),
        **dulling_details,
    }


# Verification's automatic reductions. The Voice Setup dialog applies them to the live
# controls and python/tools/bench_metrics.py replays them offline; both call these.
MAX_VERIFICATION_ADJUSTMENTS = 3
MAX_VERIFICATION_BAD_CAPTURES = 3
LIMITER_PRESSURE_STEP_DB = 1.0
TARGET_LUFS_MIN = -24.0
TARGET_LUFS_MAX = -12.0
REDUCIBLE_TARGETS = ("compressor", "limiter", "deesser")
_REDUCTION_METRIC_KEYS = {
    "compressor": "compressor_gain_reduction_p95_db",
    "limiter": "limiter_pressure_db",
    "deesser": "deesser_gain_reduction_p95_db",
}


class VerificationReduction(NamedTuple):
    """Gentler compressor and de-esser sections, what changed in words, and a lowered auto target."""

    compressor: dict[str, Any]
    deesser: dict[str, Any]
    notes: list[str]
    adjusted_target_lufs: float | None


def reducible_targets(targets: Iterable[Any] | None) -> list[str]:
    """The verdict's reduction targets that a reduction can act on, in the verdict's order."""
    return [target for target in targets or () if target in REDUCIBLE_TARGETS]


def reduction_metrics(outcome: Mapping[str, Any]) -> dict[str, float]:
    """The verdict's finite pressure reading for each reducible target."""
    values: dict[str, float] = {}
    for target, key in _REDUCTION_METRIC_KEYS.items():
        value = outcome.get(key)
        if isinstance(value, (int, float)) and np.isfinite(float(value)):
            values[target] = float(value)
    return values


def verification_stop(
    adjustments: int,
    targets: list[str],
    previous_metrics: Mapping[str, float] | None,
    metrics: Mapping[str, float],
) -> str | None:
    """Why verification stops reducing: no target, three adjustments made, or the last one did not help."""
    if not targets:
        return "no_target"
    if adjustments >= MAX_VERIFICATION_ADJUSTMENTS:
        return "three_adjustments"
    if previous_metrics is not None:
        comparable = [
            (previous_metrics[target], metrics[target])
            for target in targets
            if target in previous_metrics and target in metrics
        ]
        if comparable and not any(now < before - 0.05 for before, now in comparable):
            return "no_help"
    return None


def reduce_for_verification(
    compressor: Mapping[str, Any],
    deesser: Mapping[str, Any],
    targets: Iterable[str],
    *,
    verification_metrics: Mapping[str, float] | None = None,
) -> VerificationReduction:
    """One automatic reduction of the targets a verification implicated; the inputs are not modified."""
    targets = set(targets)
    compressor, deesser = dict(compressor), dict(deesser)
    metrics = verification_metrics or {}
    notes: list[str] = []
    adjusted_target_lufs: float | None = None
    if "compressor" in targets:
        ratio = float(compressor.get("ratio", 2.5))
        measured_p95 = metrics.get("compressor_gain_reduction_p95_db", metrics.get("compressor"))
        target_p95 = compressor.get("target_p95_reduction_db")
        if (
            measured_p95 is not None
            and target_p95 is not None
            and np.isfinite(float(measured_p95))
            and np.isfinite(float(target_p95))
            and ratio > 1.01
            and float(measured_p95) > float(target_p95)
        ):
            delta_t = _clamp(
                (float(measured_p95) - float(target_p95)) / (1.0 - 1.0 / ratio),
                0.5,
                12.0,
            )
        else:
            delta_t = 2.0
        compressor["threshold_db"] = min(0.0, float(compressor.get("threshold_db", -24.0)) + delta_t)
        compressor["ratio"] = max(1.0, ratio * 0.9)
        notes.append("reduced compressor intensity")
    if "limiter" in targets:
        excess_limiter = metrics.get("excess_limiter_gr_db")
        if excess_limiter is not None and np.isfinite(float(excess_limiter)) and float(excess_limiter) > 0.0:
            step_db = _clamp(float(excess_limiter), 0.5, 6.0)
        else:
            step_db = LIMITER_PRESSURE_STEP_DB
        if bool(compressor.get("auto_makeup_enabled", False)):
            target_lufs = float(compressor.get("target_lufs", -18.0))
            adjusted = max(TARGET_LUFS_MIN, min(TARGET_LUFS_MAX, target_lufs - step_db))
            compressor["target_lufs"] = adjusted
            if adjusted != target_lufs:
                adjusted_target_lufs = adjusted
                notes.append(f"lowered auto target loudness to {adjusted:.0f} LUFS")
        else:
            makeup_gain = float(compressor.get("makeup_gain_db", 0.0))
            adjusted = max(0.0, makeup_gain - step_db)
            compressor["makeup_gain_db"] = adjusted
            if adjusted != makeup_gain:
                notes.append(f"lowered manual makeup to {adjusted:.1f} dB")
    if "deesser" in targets:
        deesser["auto_amount"] = max(0.0, float(deesser.get("auto_amount", 0.0)) * 0.85)
        notes.append("reduced de-esser intensity")
    return VerificationReduction(compressor, deesser, notes, adjusted_target_lufs)


__all__ = [
    "GATE_MODE_LABELS",
    "VoiceSetupRequest",
    "analyze_voice_setup",
    "validate_voice_setup_verification",
]
