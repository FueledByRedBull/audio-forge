"""Uncertainty-aware Auto Voice Setup analysis and combined DSP validation.

All DSP feature extraction, recommendations, orchestration, verification, and
automatic reductions run natively in ``mic_eq_core`` (``voice_setup_features``,
``voice_setup_verify``, and ``voice_setup``). This module keeps the public API,
constants, dataclasses, and monkeypatch hooks expected by callers and tests.
"""

from __future__ import annotations

from array import array
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import KW_ONLY, asdict, dataclass
import math
from typing import Any, NamedTuple

from .. import mic_eq_core as _core
from ..array_utils import FloatBuffer, as_bool_list, as_f64_array, median_float
from ..config import DeEsserSettings, RNNoiseSettings
from . import compressor_calibration as _compressor_cal_mod
from . import failure_detection as _failure_detection_mod
from . import joint_tuning as _joint_tuning_mod
from .auto_eq import analyze_auto_eq, simulate_candidate_chain
from .compressor_calibration import (
    _calibrate_compressor_threshold,
    _compressor_p95_target_status,
    normalise_limiter_settings,
    normalise_warmth_settings,
)
from .joint_tuning import tune_gate_suppression_dynamics
from .noise_reference import MIN_NOISE_DURATION_S, CaptureMetadata, analyze_noise_reference
from .signal_processing import (
    band_mean as _band_mean,  # noqa: F401
    clamp as _clamp,  # noqa: F401
    resample_poly,
    snr_reliability_weight,
)
from .spectrum import analyze_voice_spectrum, smooth_spectrum_perceptual
from .vad import analyze_offline_vad

NOISE_MIN_DURATION_S = float(getattr(_core, "VOICE_SETUP_NOISE_MIN_DURATION_S", MIN_NOISE_DURATION_S))
SPEECH_MIN_DURATION_S = float(getattr(_core, "VOICE_SETUP_SPEECH_MIN_DURATION_S", 3.0))
FRAME_MS = float(getattr(_core, "VOICE_SETUP_FRAME_MS", 40.0))
HOP_MS = float(getattr(_core, "VOICE_SETUP_HOP_MS", 20.0))
SUPPRESSOR_DULLING_THRESHOLD_DB = float(getattr(_core, "VOICE_SETUP_SUPPRESSOR_DULLING_THRESHOLD_DB", 6.0))
SUPPRESSOR_DULLING_MIN_FRAMES = int(getattr(_core, "VOICE_SETUP_SUPPRESSOR_DULLING_MIN_FRAMES", 8))
_DULLING_FRAME, _DULLING_HOP = 1024, 512
TONAL_CHECK_BYPASSES_SUPPRESSOR = bool(getattr(_core, "VOICE_SETUP_TONAL_CHECK_BYPASSES_SUPPRESSOR", True))
CLIP_LEVEL = float(getattr(_core, "VOICE_SETUP_CLIP_LEVEL", 0.999))
CLIP_FLAT_TOP_S = float(getattr(_core, "VOICE_SETUP_CLIP_FLAT_TOP_S", 0.000125))
CLIP_MAX_EVENTS = int(getattr(_core, "VOICE_SETUP_CLIP_MAX_EVENTS", 20))
LIMITER_ALLOWANCE_DB = float(getattr(_core, "VOICE_SETUP_LIMITER_ALLOWANCE_DB", 3.0))

GATE_MODE_LABELS = {0: "Threshold Only", 1: "VAD Assisted", 2: "VAD Only"}
DYNAMICS_PROFILES: dict[str, dict[str, float]] = {
    "gentle": {"target_p95_db": 2.0, "target_median_db": 0.7, "peak_cap_db": 6.0, "ratio_scale": 0.82},
    "balanced": {"target_p95_db": 3.5, "target_median_db": 1.4, "peak_cap_db": 8.0, "ratio_scale": 1.0},
    "dense": {"target_p95_db": 5.5, "target_median_db": 2.5, "peak_cap_db": 10.0, "ratio_scale": 1.22},
}

MAX_VERIFICATION_ADJUSTMENTS = int(getattr(_core, "MAX_VERIFICATION_ADJUSTMENTS", 3))
MAX_VERIFICATION_BAD_CAPTURES = int(getattr(_core, "MAX_VERIFICATION_BAD_CAPTURES", 3))
LIMITER_PRESSURE_STEP_DB = float(getattr(_core, "LIMITER_PRESSURE_STEP_DB", 1.0))
TARGET_LUFS_MIN = float(getattr(_core, "TARGET_LUFS_MIN", -24.0))
TARGET_LUFS_MAX = float(getattr(_core, "TARGET_LUFS_MAX", -12.0))
REDUCIBLE_TARGETS = tuple(getattr(_core, "REDUCIBLE_TARGETS", ("compressor", "limiter", "deesser")))
_REDUCTION_METRIC_KEYS = {
    "compressor": "compressor_gain_reduction_p95_db",
    "limiter": "limiter_pressure_db",
    "deesser": "deesser_gain_reduction_p95_db",
}


def _bounded_quality_score(components: list[tuple[float, float]]) -> float:
    """Combine bounded quality evidence without letting one metric dominate."""
    return float(_core.voice_setup_bounded_quality_score(components))


def _percentile(values: Sequence[float], percentile: float) -> float:
    ordered = sorted(float(v) for v in values)
    if not ordered:
        return 0.0
    if len(ordered) == 1:
        return ordered[0]
    pos = (float(percentile) / 100.0) * (len(ordered) - 1)
    lo = int(math.floor(pos))
    hi = min(len(ordered) - 1, lo + 1)
    frac = pos - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


def _rms_db(audio: Any) -> float:
    return float(_core.voice_setup_rms_db(audio))


def raw_capture_is_clipped(audio: Any, sample_rate: int = 48_000) -> bool:
    """Whether a raw setup capture is non-finite or held at full scale."""
    return bool(_core.raw_capture_is_clipped(audio, int(sample_rate)))


def _peak_db(audio: Any) -> float:
    return float(_core.voice_setup_peak_db(audio))


def _frame_rms_db(audio: Any, sample_rate: int) -> FloatBuffer:
    return as_f64_array(_core.voice_setup_frame_rms_db(audio, int(sample_rate)))


def _active_speech_gain_db(features: Mapping[str, Any], output_db: Any) -> float:
    return float(
        _core.voice_setup_active_speech_gain_db(
            features["frame_db"],
            features["active_frame_mask"],
            output_db,
        )
    )


def _k_weighted_48k(audio: Any, sample_rate: int) -> FloatBuffer:
    """Return the BS.1770 K-weighted signal at 48 kHz."""
    signal = as_f64_array(audio)
    if sample_rate != 48_000:
        divisor = math.gcd(sample_rate, 48_000)
        signal = resample_poly(signal, 48_000 // divisor, sample_rate // divisor)
    return _core._k_weighted_48k(signal)


def _active_loudness_windows(
    weighted: Any,
    active_mask: Any,
    *,
    window_samples: int,
    hop_samples: int,
) -> FloatBuffer:
    w = as_f64_array(weighted)
    mask = as_bool_list(active_mask)
    values: list[float] = []
    n = len(w)
    if n >= window_samples:
        for start in range(0, n - window_samples + 1, hop_samples):
            stop = start + window_samples
            active_count = sum(1 for flag in mask[start:stop] if flag)
            if active_count / window_samples < 0.55:
                continue
            mean_square = sum(v * v for v in w[start:stop]) / window_samples
            values.append(float(-0.691 + 10.0 * math.log10(mean_square + 1e-12)))
    return array("d", values)


def _vad_masked_speech_features(
    speech: Any,
    sample_rate: int,
    noise_rms_db: float,
    vad_probabilities: Any | None = None,
    noise_audio: Any | None = None,
) -> dict[str, Any]:
    """Extract posterior/energy-masked loudness, range, and band features."""
    result = dict(
        _core.voice_setup_vad_masked_speech_features(
            speech,
            int(sample_rate),
            float(noise_rms_db),
            vad_probabilities,
            noise_audio,
        )
    )
    if _k_weighted_48k is not _DEFAULT_K_WEIGHTED_48K:
        signal = as_f64_array(speech)
        frame_size = max(256, int(sample_rate * FRAME_MS / 1000.0))
        hop_size = max(128, int(sample_rate * HOP_MS / 1000.0))
        active_frames = as_bool_list(result["active_frame_mask"])
        sample_mask = [False] * len(signal)
        for idx, active in enumerate(active_frames):
            if active:
                start = idx * hop_size
                stop = min(len(signal), start + frame_size)
                for pos in range(start, stop):
                    sample_mask[pos] = True
        weighted = as_f64_array(_k_weighted_48k(signal, sample_rate))
        if sample_rate == 48_000:
            weighted_mask = sample_mask
        else:
            divisor = math.gcd(sample_rate, 48_000)
            resampled_mask = resample_poly(
                array("d", (1.0 if flag else 0.0 for flag in sample_mask)),
                48_000 // divisor,
                sample_rate // divisor,
            )
            weighted_mask = [float(v) >= 0.5 for v in resampled_mask]
        if len(weighted_mask) < len(weighted):
            weighted_mask.extend([False] * (len(weighted) - len(weighted_mask)))
        elif len(weighted_mask) > len(weighted):
            weighted_mask = weighted_mask[: len(weighted)]
        momentary = _active_loudness_windows(
            weighted, weighted_mask, window_samples=int(0.400 * 48_000), hop_samples=int(0.100 * 48_000)
        )
        short_term = _active_loudness_windows(
            weighted, weighted_mask, window_samples=int(3.000 * 48_000), hop_samples=int(1.000 * 48_000)
        )
        if len(momentary) == 0:
            active_w = [v for v, flag in zip(weighted, weighted_mask, strict=True) if flag]
            msq = (sum(v * v for v in active_w) / len(active_w)) if active_w else 0.0
            momentary = array("d", [float(-0.691 + 10.0 * math.log10(msq + 1e-12))])
        momentary_lufs = median_float(momentary)
        st_count = len(short_term)
        short_term_lufs = median_float(short_term) if st_count else momentary_lufs
        spread_db = (
            float(_percentile(momentary, 95.0) - _percentile(momentary, 10.0))
            if len(momentary) >= 4
            else 0.0
        )
        result.update(
            short_term_lufs=short_term_lufs,
            short_term_window_count=st_count,
            short_term_lufs_source="short_term_3s" if st_count else "momentary_400ms_fallback",
            momentary_lufs=momentary_lufs,
            active_loudness_spread_db=spread_db,
            loudness_range_db=spread_db,
            loudness_window_count=len(momentary),
        )
    return result


def _gate_range_db_bounds() -> tuple[float, float]:
    lo, hi = _core.voice_setup_gate_range_db_bounds()
    return float(lo), float(hi)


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
    gaps = None if intra_phrase_gaps_ms is None else [float(g) for g in intra_phrase_gaps_ms]
    return dict(
        _core.voice_setup_recommend_gate(
            bool(vad_available),
            float(noise_rms_db),
            float(speech_floor_db),
            float(speech_body_db),
            float(speech_snr_db),
            float(speech_dynamic_range_db),
            float(range_db),
            None if noise_p95_db is None else float(noise_p95_db),
            None if noise_rms_spread_db is None else float(noise_rms_spread_db),
            gaps,
        )
    )


def _measure_sibilance_band_hz(
    freqs: Any,
    spectrum_db: Any,
    peak_hz: float,
) -> tuple[float, float]:
    lo, hi = _core.voice_setup_measure_sibilance_band(freqs, spectrum_db, float(peak_hz))
    return float(lo), float(hi)


def _recommend_deesser_settings(
    *,
    freqs: Any,
    spectrum_db: Any,
    capture_confidence: float,
    noise_reference_quality: float = 1.0,
    noise_reference_status: str = "usable",
    robust_sibilance_excess_db: float | None = None,
    frame_evidence: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    settings, diag = _core.voice_setup_recommend_deesser(
        freqs,
        spectrum_db,
        float(capture_confidence),
        float(noise_reference_quality),
        str(noise_reference_status),
        None if robust_sibilance_excess_db is None else float(robust_sibilance_excess_db),
        frame_evidence,
        asdict(DeEsserSettings()),
    )
    return dict(settings), dict(diag)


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
    settings, diag = _core.voice_setup_recommend_compressor(
        float(speech_body_db),
        float(speech_loudness_lufs),
        float(loudness_range_db),
        float(speech_snr_db),
        float(capture_confidence),
        str(dynamics_intensity),
        float(custom_target_p95_db),
        float(custom_peak_cap_db),
        None if target_lufs is None else float(target_lufs),
        bool(capture_reliable),
        None if speech_peak_db is None else float(speech_peak_db),
    )
    return dict(settings), dict(diag)


def _loudness_floor(compressor: Mapping[str, Any]) -> tuple[str, float]:
    key, floor = _core.voice_setup_loudness_floor(compressor)
    return str(key), float(floor)


def _limiter_excess_db(simulation: Mapping[str, Any], allowance_db: float) -> float:
    return float(_core.voice_setup_limiter_excess_db(simulation, float(allowance_db)))


def _released_excess_db(simulation: Mapping[str, Any]) -> float:
    return float(_core.voice_setup_released_excess_db(simulation))


def _headroom_safe(simulation: dict[str, Any], allowance_db: float) -> bool:
    return bool(_core.voice_setup_headroom_safe(simulation, float(allowance_db)))


def _input_too_hot(short_term_lufs: float, compressor: Mapping[str, Any]) -> bool:
    return bool(_core.voice_setup_input_too_hot(float(short_term_lufs), compressor))


def _limiter_allowance_db(
    limiter: Mapping[str, Any], compressor: Mapping[str, Any], input_too_hot: bool
) -> float:
    return float(_core.voice_setup_limiter_allowance_db(limiter, compressor, bool(input_too_hot)))


def _fit_loudness_to_headroom(
    compressor: Mapping[str, Any],
    simulation: dict[str, Any],
    render: Callable[[dict[str, Any]], dict[str, Any]],
    allowance_db: float = 0.0,
) -> tuple[dict[str, Any], dict[str, Any]]:
    fitted_comp, fitted_sim = _core.voice_setup_fit_loudness_to_headroom(
        compressor, simulation, render, float(allowance_db)
    )
    return dict(fitted_comp), fitted_sim


@dataclass(frozen=True, eq=False)
class VoiceSetupRequest:
    """Inputs of one Voice Setup analysis; the fields keep the analysis's parameter names.

    ``eq=False`` because the capture arrays have no meaningful equality or hash.
    """

    noise_audio: Any
    speech_audio: Any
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
    raw_noise_audio: Any | None = None
    raw_speech_audio: Any | None = None
    input_cleanup_mode: str = "off"
    processing_mode: str = "normal"
    noise_metadata: CaptureMetadata | Mapping[str, Any] | None = None
    speech_metadata: CaptureMetadata | Mapping[str, Any] | None = None


def _collect_analyze_hooks() -> dict[str, Any] | None:
    hooks: dict[str, Any] = {}
    for name, default in _ANALYZE_HOOK_DEFAULTS.items():
        current = globals()[name]
        if current is not default:
            hooks[name] = current
    if _k_weighted_48k is not _DEFAULT_K_WEIGHTED_48K and "_vad_masked_speech_features" not in hooks:
        hooks["_vad_masked_speech_features"] = _vad_masked_speech_features
    if (
        _failure_detection_mod.validate_analysis is not _DEFAULT_VALIDATE_ANALYSIS
        and "analyze_auto_eq" not in hooks
    ):
        hooks["analyze_auto_eq"] = analyze_auto_eq
    if LIMITER_ALLOWANCE_DB != _DEFAULT_LIMITER_ALLOWANCE_DB:
        hooks["LIMITER_ALLOWANCE_DB"] = float(LIMITER_ALLOWANCE_DB)
    return hooks or None


def analyze_voice_setup(
    request: VoiceSetupRequest,
    *,
    cancel_check: Callable[[], bool] | None = None,
    cancel_token: Any | None = None,
    progress_callback: Callable[[str, int], None] | None = None,
) -> dict[str, Any]:
    """Analyze 48 kHz captures and validate the combined recommended chain."""
    if cancel_token is not None and getattr(cancel_check, "__self__", None) is cancel_token:
        cancel_check = None
    return dict(
        _core.voice_setup_analyze(
            request.noise_audio,
            request.speech_audio,
            int(request.sample_rate),
            request.target_preset,
            vad_available=bool(request.vad_available),
            dynamics_intensity=request.dynamics_intensity,
            custom_target_p95_db=float(request.custom_target_p95_db),
            custom_peak_cap_db=float(request.custom_peak_cap_db),
            target_lufs=None if request.target_lufs is None else float(request.target_lufs),
            limiter_settings=request.limiter_settings,
            warmth_settings=request.warmth_settings,
            noise_model=request.noise_model,
            suppressor_strength=float(request.suppressor_strength),
            suppressor_enabled=bool(request.suppressor_enabled),
            incumbent_settings=request.incumbent_settings,
            raw_noise_audio=request.raw_noise_audio,
            raw_speech_audio=request.raw_speech_audio,
            input_cleanup_mode=str(request.input_cleanup_mode),
            processing_mode=str(request.processing_mode),
            noise_metadata=request.noise_metadata,
            speech_metadata=request.speech_metadata,
            cancel_check=cancel_check,
            cancel_token=cancel_token,
            progress_callback=progress_callback,
            hooks=_collect_analyze_hooks(),
            joint_workers=max(1, int(_joint_tuning_mod.ANALYSIS_WORKERS)),
            compressor_workers=max(1, int(_compressor_cal_mod.ANALYSIS_WORKERS)),
        )
    )


def _shape_error_db(
    measured_freqs: Any,
    measured_db: Any,
    target_preset: str,
    *,
    reference_db: Any | None = None,
) -> float:
    """Return voice-band error for a house curve or a voice-safe tone delta."""
    return float(
        _core.voice_setup_shape_error_db(
            measured_freqs, measured_db, target_preset, reference_db=reference_db
        )
    )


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


def _band_levels_db(audio: Any, sample_rate: int, low_hz: float, high_hz: float) -> FloatBuffer:
    return as_f64_array(
        _core.voice_setup_band_levels_db(audio, int(sample_rate), float(low_hz), float(high_hz))
    )


def _sibilant_change_db(
    voice_in: Any,
    voice_out: Any,
    noise_in: Any,
    sample_rate: int,
) -> tuple[float | None, int]:
    """How much the frontend took off the voice's own sibilants, from the take alone."""
    change, count = _core.voice_setup_sibilant_change_db(voice_in, voice_out, noise_in, int(sample_rate))
    return (None if change is None else float(change)), int(count)


def validate_voice_setup_verification(
    noise_audio: Any,
    original_speech_audio: Any,
    verification_speech_audio: Any,
    sample_rate: int,
    setup_result: Mapping[str, Any],
    target_preset: str,
    *,
    raw_noise_audio: Any | None = None,
    raw_verification_speech_audio: Any | None = None,
    verification_chain_settings: Mapping[str, Any] | None = None,
    cancel_check: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    """Validate the exact candidate chain against a second speech capture."""
    feat_hook = (
        _vad_masked_speech_features
        if (
            _vad_masked_speech_features is not _DEFAULT_VAD_MASKED_SPEECH_FEATURES
            or _k_weighted_48k is not _DEFAULT_K_WEIGHTED_48K
        )
        else None
    )
    result = dict(
        _core.voice_setup_validate_verification(
            noise_audio,
            original_speech_audio,
            verification_speech_audio,
            int(sample_rate),
            setup_result,
            target_preset,
            raw_noise_audio=raw_noise_audio,
            raw_verification_speech_audio=raw_verification_speech_audio,
            verification_chain_settings=verification_chain_settings,
            cancel_check=cancel_check,
            simulate_fn=simulate_candidate_chain if simulate_candidate_chain is not _DEFAULT_SIMULATE_CANDIDATE_CHAIN else None,
            analyze_spectrum_fn=analyze_voice_spectrum if analyze_voice_spectrum is not _DEFAULT_ANALYZE_VOICE_SPECTRUM else None,
            shape_error_fn=_shape_error_db if _shape_error_db is not _DEFAULT_SHAPE_ERROR_DB else None,
            speech_features_fn=feat_hook,
            tonal_check_bypasses_suppressor=bool(TONAL_CHECK_BYPASSES_SUPPRESSOR),
        )
    )
    if (
        SUPPRESSOR_DULLING_THRESHOLD_DB != _DEFAULT_SUPPRESSOR_DULLING_THRESHOLD_DB
        and "suppressor_dulling_db" in result
    ):
        dulling_db = result.get("suppressor_dulling_db")
        codes: list[str] = list(result.get("reason_codes", ()))
        if dulling_db is not None and dulling_db > SUPPRESSOR_DULLING_THRESHOLD_DB:
            if "suppressor_dulling" not in codes:
                codes.append("suppressor_dulling")
            result["reason_codes"] = codes
            if result.get("suppressor_dulling_advice") is None:
                chain = verification_chain_settings or setup_result.get("verification_chain_settings") or {}
                sup = chain.get("suppressor") or {} if isinstance(chain, Mapping) else {}
                advice = f"noise suppression is dulling consonants by about {dulling_db:.0f} dB; lower its strength"
                if sup.get("model", "rnnoise") == "rnnoise":
                    advice += " or use DeepFilterNet LL"
                result["suppressor_dulling_advice"] = advice
        else:
            result["reason_codes"] = [code for code in codes if code != "suppressor_dulling"]
            result["suppressor_dulling_advice"] = None
    return result


class VerificationReduction(NamedTuple):
    """Gentler compressor and de-esser sections, what changed in words, and a lowered auto target."""

    compressor: dict[str, Any]
    deesser: dict[str, Any]
    notes: list[str]
    adjusted_target_lufs: float | None


def reducible_targets(targets: Iterable[Any] | None) -> list[str]:
    """The verdict's reduction targets that a reduction can act on, in the verdict's order."""
    return list(_core.voice_setup_reducible_targets(targets))


def reduction_metrics(outcome: Mapping[str, Any]) -> dict[str, float]:
    """The verdict's finite pressure reading for each reducible target."""
    return dict(_core.voice_setup_reduction_metrics(outcome))


def verification_stop(
    adjustments: int,
    targets: list[str],
    previous_metrics: Mapping[str, float] | None,
    metrics: Mapping[str, float],
) -> str | None:
    """Why verification stops reducing: no target, three adjustments made, or the last one did not help."""
    return _core.voice_setup_verification_stop(int(adjustments), list(targets), previous_metrics, metrics)


def reduce_for_verification(
    compressor: Mapping[str, Any],
    deesser: Mapping[str, Any],
    targets: Iterable[str],
    *,
    verification_metrics: Mapping[str, float] | None = None,
) -> VerificationReduction:
    """One automatic reduction of the targets a verification implicated; the inputs are not modified."""
    comp, deess, notes, adjusted = _core.voice_setup_reduce_for_verification(
        compressor, deesser, list(targets), verification_metrics=verification_metrics
    )
    return VerificationReduction(dict(comp), dict(deess), list(notes), adjusted)


_DEFAULT_K_WEIGHTED_48K = _k_weighted_48k
_DEFAULT_VALIDATE_ANALYSIS = _failure_detection_mod.validate_analysis
_DEFAULT_LIMITER_ALLOWANCE_DB = LIMITER_ALLOWANCE_DB
_DEFAULT_SUPPRESSOR_DULLING_THRESHOLD_DB = SUPPRESSOR_DULLING_THRESHOLD_DB
_DEFAULT_SIMULATE_CANDIDATE_CHAIN = simulate_candidate_chain
_DEFAULT_ANALYZE_VOICE_SPECTRUM = analyze_voice_spectrum
_DEFAULT_SHAPE_ERROR_DB = _shape_error_db
_DEFAULT_VAD_MASKED_SPEECH_FEATURES = _vad_masked_speech_features

_ANALYZE_HOOK_DEFAULTS: dict[str, Any] = {
    "analyze_offline_vad": analyze_offline_vad,
    "analyze_noise_reference": analyze_noise_reference,
    "_vad_masked_speech_features": _vad_masked_speech_features,
    "analyze_voice_spectrum": analyze_voice_spectrum,
    "smooth_spectrum_perceptual": smooth_spectrum_perceptual,
    "snr_reliability_weight": snr_reliability_weight,
    "_bounded_quality_score": _bounded_quality_score,
    "_rms_db": _rms_db,
    "_peak_db": _peak_db,
    "_frame_rms_db": _frame_rms_db,
    "_active_speech_gain_db": _active_speech_gain_db,
    "raw_capture_is_clipped": raw_capture_is_clipped,
    "_recommend_gate_settings": _recommend_gate_settings,
    "_recommend_deesser_settings": _recommend_deesser_settings,
    "_recommend_compressor_settings": _recommend_compressor_settings,
    "analyze_auto_eq": analyze_auto_eq,
    "tune_gate_suppression_dynamics": tune_gate_suppression_dynamics,
    "_calibrate_compressor_threshold": _calibrate_compressor_threshold,
    "simulate_candidate_chain": simulate_candidate_chain,
    "_fit_loudness_to_headroom": _fit_loudness_to_headroom,
    "_compressor_p95_target_status": _compressor_p95_target_status,
    "normalise_limiter_settings": normalise_limiter_settings,
    "normalise_warmth_settings": normalise_warmth_settings,
}

__all__ = [
    "GATE_MODE_LABELS",
    "VoiceSetupRequest",
    "analyze_voice_setup",
    "validate_voice_setup_verification",
]
