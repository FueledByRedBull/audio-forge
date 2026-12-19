"""Bounded joint tuning for noise suppression and gating.

The live gate and suppressor process speech followed by the noise capture.
The resulting speech/noise renders are then sent through the existing native
downstream simulator with the compressor bypassed. Voice Setup calibrates
compression after selecting the input stages, then validates the full chain.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from concurrent.futures import Future, ThreadPoolExecutor
import threading
import time
from typing import Any

import numpy as np

from ..config_parts.validation import processing_constants
from .auto_eq import simulate_candidate_chain
from .cancellation import AnalysisCancelled, check_analysis_cancelled
from .parallel import ANALYSIS_WORKERS
from .signal_processing import clamp as _clamp, resample_poly
from .vad import (
    VAD_SPEECH_EVIDENCE_THRESHOLD,
    analyze_offline_vad,
    map_causal_vad_probabilities,
)

_SIMULATION_RATE = 48_000
_FRAME_SAMPLES = 480
_MIN_SPEECH_RETAINED = 0.72
_MAX_FALSE_CLOSURE = 0.08
_MIN_TAIL_RETAINED = 0.45
_MIN_NOISE_ATTENUATION_DB = 2.0
_MAX_CHATTER_EVENTS = 8
_MAX_RUNTIME_FACTOR = 1.0
_IMPROVEMENT_MARGIN = 0.03
_MAX_CANDIDATES_PER_MODEL = 10
_SUPPORTED_NOISE_MODELS = ("rnnoise", "deepfilter-ll", "deepfilter")
_DEEPFILTER_MODELS = ("deepfilter-ll", "deepfilter")
_DEEPFILTER_SELECTION_POLICY = "retain_deepfilter_family_v1"
# Live native latencies at 48 kHz are 10 ms for RNNoise, 15 ms for
# DeepFilterNet LL, and 35 ms for standard DeepFilterNet (including the
# 5 ms DeepFilter worker transit queue).
_DEFAULT_MAX_SUPPRESSOR_LATENCY_MS = 35.0
_MAX_CONFIGURED_SUPPRESSOR_LATENCY_MS = 100.0
_FALLBACK_LIVE_SUPPRESSOR_LATENCIES_MS: Mapping[str, float] = {
    "rnnoise": 10.0,
    "deepfilter-ll": 15.0,
    "deepfilter": 35.0,
}
_POST_SPEECH_NOISE_SETTLE_SAMPLES = 28_800  # 600 ms at the simulation rate.
_MAX_POST_SPEECH_NOISE_INCREASE_DB = 1.0


def _db(value: float) -> float:
    return float(20.0 * np.log10(max(float(value), 1.0e-12)))


def _rms(audio: np.ndarray) -> float:
    values = np.asarray(audio, dtype=np.float64).reshape(-1)
    if values.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(values))))


def _frame_rms(audio: np.ndarray) -> np.ndarray:
    values = np.asarray(audio, dtype=np.float64).reshape(-1)
    if values.size == 0:
        return np.empty(0, dtype=float)
    return np.asarray(
        [
            _rms(values[start : start + _FRAME_SAMPLES])
            for start in range(0, values.size, _FRAME_SAMPLES)
        ],
        dtype=float,
    )


def _to_simulation_rate(audio: np.ndarray, sample_rate: int) -> np.ndarray:
    values = np.asarray(audio, dtype=np.float32).reshape(-1)
    if int(sample_rate) == _SIMULATION_RATE:
        return np.ascontiguousarray(values)
    divisor = int(np.gcd(int(sample_rate), _SIMULATION_RATE))
    return np.ascontiguousarray(
        resample_poly(
            values.astype(np.float64, copy=False),
            _SIMULATION_RATE // divisor,
            int(sample_rate) // divisor,
        ),
        dtype=np.float32,
    )


def _align_probabilities(
    probabilities: np.ndarray | None,
    target_sample_count: int,
) -> np.ndarray:
    target_count = max(1, (int(target_sample_count) + _FRAME_SAMPLES - 1) // _FRAME_SAMPLES)
    if probabilities is None:
        return np.zeros(target_count, dtype=np.float32)
    values = np.asarray(probabilities, dtype=float).reshape(-1)
    if values.size == 0 or not np.isfinite(values).all():
        return np.zeros(target_count, dtype=np.float32)
    mapped = map_causal_vad_probabilities(
        values,
        np.arange(target_count, dtype=np.int64) * _FRAME_SAMPLES,
        _SIMULATION_RATE,
    )
    return np.zeros(target_count, dtype=np.float32) if mapped is None else mapped


def _energy_probabilities(audio: np.ndarray, noise_floor_db: float) -> np.ndarray:
    frames = _frame_rms(audio)
    if frames.size == 0:
        return np.zeros(1, dtype=np.float32)
    levels = np.asarray([_db(value) for value in frames], dtype=float)
    # This is only a simulator control signal when Silero was unavailable;
    # the live threshold-only gate still remains the authoritative behavior.
    return np.asarray(
        np.clip((levels - float(noise_floor_db) - 4.0) / 18.0, 0.0, 1.0),
        dtype=np.float32,
    )


def _tail_mask(active: np.ndarray) -> np.ndarray:
    values = np.asarray(active, dtype=bool).reshape(-1)
    tail = np.zeros(values.size, dtype=bool)
    tail_frames = max(1, int(round(0.20 * _SIMULATION_RATE / _FRAME_SAMPLES)))
    for index in np.flatnonzero(values[:-1] & ~values[1:]):
        tail[index + 1 : min(values.size, index + 1 + tail_frames)] = True
    return tail


def _retained_ratio(
    output_rms: np.ndarray,
    input_rms: np.ndarray,
    mask: np.ndarray,
) -> float:
    count = min(output_rms.size, input_rms.size, mask.size)
    if count == 0 or not np.any(mask[:count]):
        return 1.0
    ratios = output_rms[:count][mask[:count]] / np.maximum(input_rms[:count][mask[:count]], 1.0e-9)
    return float(np.clip(np.median(ratios), 0.0, 4.0))


def _candidate_settings(
    gate_settings: Mapping[str, Any],
    *,
    noise_floor_db: float,
    threshold_delta_db: float,
    release_delta_ms: float,
) -> tuple[dict[str, Any], dict[str, Any]]:
    gate = dict(gate_settings)
    auto_threshold = bool(gate.get("auto_threshold_enabled", False)) and int(
        gate.get("gate_mode", 0)
    ) > 0
    from ..config_parts.validation import validation_ranges
    gate_ranges = validation_ranges()["gate"]
    threshold_lo, threshold_hi = gate_ranges["threshold_db"]
    margin_lo, margin_hi = gate_ranges["gate_margin_db"]
    release_lo, release_hi = gate_ranges["release_ms"]
    attack_lo, attack_hi = gate_ranges["attack_ms"]
    vad_lo, vad_hi = gate_ranges["vad_threshold"]
    range_lo, range_hi = gate_ranges["range_db"]
    mode_lo, mode_hi = gate_ranges["gate_mode"]
    if auto_threshold:
        base_margin = float(gate.get("gate_margin_db", 10.0))
        margin = _clamp(base_margin + threshold_delta_db, margin_lo, margin_hi)
        threshold = _clamp(noise_floor_db + margin, threshold_lo, threshold_hi)
        gate["gate_margin_db"] = margin
    else:
        threshold = _clamp(
            float(gate.get("threshold_db", -40.0)) + threshold_delta_db,
            threshold_lo,
            threshold_hi,
        )
        gate["threshold_db"] = threshold
    gate["release_ms"] = _clamp(
        float(gate.get("release_ms", 120.0)) + release_delta_ms,
        release_lo,
        release_hi,
    )
    # The native offline gate accepts the manual threshold. For auto-threshold
    # candidates, use the capture's measured floor plus the selected margin.
    simulator_gate = {
        "gate_enabled": bool(gate.get("enabled", True)),
        "gate_vad_threshold": _clamp(
            float(gate.get("vad_threshold", 0.48)), vad_lo, vad_hi
        ),
        "gate_vad_hold_time_ms": float(gate.get("vad_hold_time_ms", 200.0)),
        "gate_vad_pre_gain": float(gate.get("vad_pre_gain", 1.0)),
        "gate_auto_threshold_enabled": bool(gate.get("auto_threshold_enabled", True)),
        "gate_margin_db": float(gate.get("gate_margin_db", 10.0)),
        "gate_threshold_db": threshold,
        "gate_attack_ms": _clamp(float(gate.get("attack_ms", 5.0)), attack_lo, attack_hi),
        "gate_release_ms": gate["release_ms"],
        "gate_range_db": _clamp(float(gate.get("range_db", range_hi)), range_lo, range_hi),
        "gate_mode": int(_clamp(float(gate.get("gate_mode", 0)), mode_lo, mode_hi)),
    }
    return gate, simulator_gate


def _load_native_simulator() -> Callable[..., Any] | None:
    try:
        from mic_eq import CORE_AVAILABLE
        from mic_eq.mic_eq_core import simulate_gate_suppressor_order
    except (ImportError, OSError):
        return None
    return simulate_gate_suppressor_order if CORE_AVAILABLE else None


def _run_gate_suppressor(
    simulator: Callable[..., Any],
    audio: np.ndarray,
    probabilities: np.ndarray,
    settings: Mapping[str, Any],
    *,
    suppressor_strength: float,
    noise_model: str,
    return_dry_audio: bool = False,
) -> dict[str, Any]:
    simulator_settings = {
        **dict(settings),
        "noise_model": str(noise_model),
    }
    if return_dry_audio:
        simulator_settings["return_dry_audio"] = True
    result = simulator(
        np.ascontiguousarray(audio, dtype=np.float32),
        probabilities.tolist(),
        False,
        float(suppressor_strength),
        simulator_settings,
    )
    if not isinstance(result, Mapping):
        raise RuntimeError("native gate/suppressor simulator returned a non-mapping result")
    normalized = {str(key): value for key, value in result.items()}
    output = np.asarray(normalized.get("output_audio", []), dtype=np.float32).reshape(-1)
    if output.size != audio.size or not np.isfinite(output).all():
        raise RuntimeError("native gate/suppressor simulator returned invalid audio")
    normalized["output_audio"] = output
    dry_audio = normalized.get("dry_audio")
    if return_dry_audio and dry_audio is None:
        raise RuntimeError("native gate/suppressor simulator did not return dry_audio")
    if dry_audio is not None:
        dry = np.asarray(dry_audio, dtype=np.float32).reshape(-1)
        if dry.size != audio.size or not np.isfinite(dry).all():
            raise RuntimeError("native gate/suppressor simulator returned invalid dry audio")
        normalized["dry_audio"] = dry
    activity = normalized.get("auto_makeup_activity")
    if activity is None:
        raise RuntimeError(
            "native gate/suppressor simulator did not return auto_makeup_activity"
        )
    expected_frames = (audio.size + _FRAME_SAMPLES - 1) // _FRAME_SAMPLES
    try:
        activity_array = np.asarray(activity, dtype=float)
    except (TypeError, ValueError):
        raise RuntimeError(
            "native gate/suppressor simulator returned invalid auto_makeup_activity"
        ) from None
    if activity_array.shape != (expected_frames, 4):
        raise RuntimeError(
            "native gate/suppressor simulator returned auto_makeup_activity "
            f"with shape {activity_array.shape}, expected ({expected_frames}, 4)"
        )
    if (
        not np.isfinite(activity_array).all()
        or np.any(activity_array[:, [0, 1, 3]] < 0.0)
        or np.any(activity_array[:, [0, 1, 3]] > 1.0)
        or np.any(activity_array[:, 2] < -120.0)
        or np.any(activity_array[:, 2] > 0.0)
    ):
        raise RuntimeError(
            "native gate/suppressor simulator returned invalid auto_makeup_activity"
        )
    normalized["auto_makeup_activity"] = [
        tuple(row) for row in activity_array.tolist()
    ]
    return normalized


class _Render:
    """A full-wet render that every candidate with the same simulator input shares.

    Candidates evaluated together ask for it at once; the first renders it and the
    rest wait on the lock. A failed render is left empty, so the next one retries.
    """

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.result: dict[str, Any] | None = None


def _array_identity(values: np.ndarray) -> tuple[int, int, tuple[int, ...]]:
    array = np.asarray(values)
    pointer = int(array.__array_interface__["data"][0]) if array.size else 0
    return pointer, int(array.size), tuple(int(stride) for stride in array.strides)


def _settings_identity(settings: Mapping[str, Any]) -> tuple[tuple[str, str], ...]:
    return tuple(sorted((str(key), repr(value)) for key, value in settings.items()))


def _mix_cached_suppressor_render(
    rendered: Mapping[str, Any],
    strength: float,
) -> dict[str, Any]:
    wet = np.asarray(rendered["output_audio"], dtype=np.float32)
    dry_audio = np.asarray(rendered["dry_audio"], dtype=np.float32)
    mix = np.float32(_clamp(float(strength), 0.0, 1.0))
    output = wet * mix + dry_audio * np.float32(1.0 - float(mix))
    result = dict(rendered)
    result["output_audio"] = np.ascontiguousarray(output, dtype=np.float32)
    return result


def _join_captures(
    speech: np.ndarray,
    noise: np.ndarray,
    speech_probabilities: np.ndarray,
    noise_probabilities: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, int]:
    speech_frames = (speech.size + _FRAME_SAMPLES - 1) // _FRAME_SAMPLES
    noise_start = speech_frames * _FRAME_SAMPLES
    # Native processing already zero-pads its last partial 10 ms frame. Keep
    # that boundary so the two causal control/activity tapes stay aligned.
    audio = np.concatenate((
        speech,
        np.zeros(noise_start - speech.size, dtype=np.float32),
        noise,
    ))
    probabilities = np.concatenate((speech_probabilities, noise_probabilities))
    return audio, probabilities, noise_start


def _metric_float(result: Mapping[str, Any], key: str, default: float) -> float:
    value = result.get(key, default)
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return float(default)
    return parsed if np.isfinite(parsed) else float(default)


def _score(metrics: Mapping[str, float]) -> float:
    # Speech/tail minima, headroom and runtime are feasibility gates. Their
    # penalties are zero for every selectable candidate, so rank only the
    # remaining tradeoffs. Keep this qualified policy until a challenger wins.
    noise_attenuation = float(metrics["noise_attenuation_db"])
    noise_quality = _clamp(
        (noise_attenuation - _MIN_NOISE_ATTENUATION_DB) / 12.0,
        0.0,
        1.0,
    )
    return float(
        1.4 * metrics["false_closure_rate"]
        + 0.85 * (1.0 - noise_quality)
        + 0.08 * metrics["chatter_events"]
        + 0.06
        * metrics["suppressor_latency_ms"]
        / max(metrics["max_suppressor_latency_ms"], 1.0e-9)
    )


def _gates(
    metrics: Mapping[str, float],
    incumbent_metrics: Mapping[str, float] | None = None,
) -> dict[str, bool]:
    gates = {
        "active_speech_retention": metrics["speech_retained_ratio"] >= _MIN_SPEECH_RETAINED,
        "false_closure": metrics["false_closure_rate"] <= _MAX_FALSE_CLOSURE,
        "gate_tail": metrics["tail_retained_ratio"] >= _MIN_TAIL_RETAINED,
        "noise_reduction": metrics["noise_attenuation_db"] >= _MIN_NOISE_ATTENUATION_DB,
        "post_speech_noise_evidence": metrics["post_speech_noise_frame_count"] > 0,
        "chatter": metrics["chatter_events"] <= _MAX_CHATTER_EVENTS,
        "headroom": bool(
            metrics["output_true_peak_db"]
            <= metrics["limiter_ceiling_db"] + 0.15
            and metrics["pre_limiter_headroom_db"] >= 0.0
        ),
        "finite": metrics["non_finite_output"] < 0.5,
        "runtime": metrics["runtime_factor"] <= _MAX_RUNTIME_FACTOR,
        "suppressor_latency": metrics["suppressor_latency_ms"]
        <= metrics["max_suppressor_latency_ms"],
    }
    if incumbent_metrics is not None:
        gates["post_speech_noise"] = bool(
            metrics["post_speech_noise_frame_count"] > 0
            and incumbent_metrics["post_speech_noise_frame_count"] > 0
            and metrics["post_speech_noise_db"] - incumbent_metrics["post_speech_noise_db"]
            < _MAX_POST_SPEECH_NOISE_INCREASE_DB
        )
    return gates


def _canonical_noise_model(value: Any) -> str:
    model = str(value).strip().lower()
    if model in {"deepfilterll", "deepfilternet-ll"}:
        return "deepfilter-ll"
    if model == "deepfilternet":
        return "deepfilter"
    return model


def _model_selection_metadata(incumbent_model: str) -> dict[str, Any]:
    if incumbent_model in _DEEPFILTER_MODELS:
        candidate_models = list(_DEEPFILTER_MODELS)
        excluded_models = ["rnnoise"]
        reason = (
            "retain the DeepFilter family after unrestricted DeepFilterNet LL "
            "to RNNoise selections failed the independent clean-speech gate"
        )
        policy = _DEEPFILTER_SELECTION_POLICY
    else:
        candidate_models = list(_SUPPORTED_NOISE_MODELS)
        excluded_models = []
        reason = "evaluate every supported suppressor model"
        policy = "all_supported_models_v1"
    return {
        "id": policy,
        "incumbent_model": incumbent_model,
        "candidate_models": candidate_models,
        "excluded_models": excluded_models,
        "reason": reason,
    }


def _model_order(incumbent_model: str) -> list[str]:
    metadata = _model_selection_metadata(incumbent_model)
    return [
        incumbent_model,
        *(
            model
            for model in metadata["candidate_models"]
            if model != incumbent_model
        ),
    ]


def _latency_samples(result: Mapping[str, Any]) -> int:
    value = result.get("suppressor_latency_samples")
    if value is None or isinstance(value, bool):
        raise RuntimeError("native simulator returned an invalid suppressor latency")
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        raise RuntimeError("native simulator did not report suppressor latency") from None
    if not np.isfinite(parsed) or parsed < 0.0 or parsed != round(parsed):
        raise RuntimeError("native simulator returned an invalid suppressor latency")
    return int(parsed)


def _live_suppressor_latency_ms(
    model: str,
    offline_latency_ms: float,
    *,
    enabled: bool = True,
    strength: float = 1.0,
) -> float:
    """Return the live suppressor latency budget figure in milliseconds.

    Offline simulation omits the DeepFilter worker transit queue (+5 ms at
    48 kHz), so compare against the canonical live latency reported by
    ``mic_eq_core.processing_constants()["suppressor_latencies_ms"]`` when
    suppression is enabled with positive strength.
    """
    canonical = _canonical_noise_model(model)
    if not enabled or strength <= 0.0 or canonical == "off":
        return 0.0
    latencies = processing_constants().get("suppressor_latencies_ms")
    live_ms: float | None = None
    if isinstance(latencies, Mapping) and canonical in latencies:
        raw = latencies[canonical]
        if raw is not None and not isinstance(raw, bool):
            try:
                parsed = float(raw)
            except (TypeError, ValueError):
                parsed = float("nan")
            if np.isfinite(parsed) and parsed >= 0.0:
                live_ms = parsed
    if live_ms is None:
        live_ms = _FALLBACK_LIVE_SUPPRESSOR_LATENCIES_MS.get(canonical)
    if live_ms is None:
        return offline_latency_ms
    return max(offline_latency_ms, live_ms)


def _validate_latency_limit(value: float) -> float:
    if isinstance(value, bool):
        raise ValueError("max_suppressor_latency_ms must be finite")
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        raise ValueError("max_suppressor_latency_ms must be finite") from None
    if (
        not np.isfinite(parsed)
        or parsed <= 0.0
        or parsed > _MAX_CONFIGURED_SUPPRESSOR_LATENCY_MS
    ):
        raise ValueError(
            "max_suppressor_latency_ms must be greater than 0 and at most "
            f"{_MAX_CONFIGURED_SUPPRESSOR_LATENCY_MS:g}"
        )
    return parsed


def _model_evaluation(
    model: str,
    candidates: list[dict[str, Any]],
    *,
    status: str = "available",
    reason: str | None = None,
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "model": model,
        "status": status,
        "candidate_count": len(candidates),
        "passing_candidate_count": sum(
            bool(candidate.get("passes", False)) for candidate in candidates
        ),
    }
    if candidates:
        best = min(candidates, key=lambda candidate: float(candidate["score"]))
        result["best_score"] = float(best["score"])
        result["best_latency_ms"] = float(
            best["metrics"]["suppressor_latency_ms"]
        )
    if reason:
        result["reason"] = str(reason)[:256]
    return result


def _unavailable_result(
    gate_settings: Mapping[str, Any],
    *,
    noise_model: str,
    suppressor_strength: float,
    suppressor_enabled: bool,
    incumbent_suppressor: Mapping[str, Any] | None,
    reason: str,
    runtime_ms: float,
    max_suppressor_latency_ms: float = _DEFAULT_MAX_SUPPRESSOR_LATENCY_MS,
    model_evaluations: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    retained_suppressor = dict(incumbent_suppressor or {})
    retained_suppressor.setdefault("enabled", bool(suppressor_enabled))
    retained_suppressor.setdefault("strength", _clamp(float(suppressor_strength), 0.0, 1.0))
    retained_suppressor.setdefault("model", str(noise_model))
    retained_suppressor["auto_tuned"] = False
    model_selection = _model_selection_metadata(str(noise_model))
    return {
        "status": "unavailable",
        "decision": "retain_incumbent",
        "apply_recommended": False,
        "evidence_scope": "joint_noise_speech_gate_suppressor_downstream_compressor_bypassed",
        "selection_split": (
            "no candidate evaluation; evidence unavailable or disabled"
        ),
        "objective": "speech_retention_noise_reduction_safety_v2",
        "reason": str(reason)[:256],
        "reasons": [str(reason)[:256]],
        "candidate_count": 0,
        "selected_candidate": None,
        "suppressor_settings": retained_suppressor,
        "gate_settings": dict(gate_settings),
        "runtime_ms": float(runtime_ms),
        "gates": {},
        "candidates": [],
        "model_evaluations": list(model_evaluations or []),
        "model_selection_policy": model_selection,
        "max_suppressor_latency_ms": float(max_suppressor_latency_ms),
        "latency_tradeoff": (
            "RNNoise and DeepFilterNet LL target 10 ms; standard DeepFilterNet "
            "target is 30 ms and is accepted only within the configured bound"
        ),
    }


def tune_gate_suppression_dynamics(
    noise_audio: np.ndarray,
    speech_audio: np.ndarray,
    sample_rate: int,
    gate_settings: Mapping[str, Any],
    compressor_settings: Mapping[str, Any],
    eq_settings: Mapping[str, Any],
    deesser_settings: Mapping[str, Any],
    limiter_settings: Mapping[str, Any],
    *,
    vad_probabilities: np.ndarray | None = None,
    noise_vad_probabilities: np.ndarray | None = None,
    noise_model: str = "rnnoise",
    suppressor_strength: float = 1.0,
    suppressor_enabled: bool = True,
    incumbent_settings: Mapping[str, Any] | None = None,
    noise_floor_db: float | None = None,
    cancel_check: Callable[[], bool] | None = None,
    max_suppressor_latency_ms: float = _DEFAULT_MAX_SUPPRESSOR_LATENCY_MS,
    progress_callback: Callable[[str, int], None] | None = None,
    withheld_for: str | None = None,
) -> dict[str, Any]:
    """Select a gate/suppressor candidate with compression left for calibration.

    The search is deliberately small and deterministic. It never returns a
    candidate for application unless every predefined gate passes; this keeps
    weak captures and unavailable native assets on the incumbent settings.
    ``withheld_for`` names why the search is not run at all: the incumbent
    stays, and the answer carries that cause instead of a sentence to explain.
    """
    started = time.perf_counter()
    check_analysis_cancelled(cancel_check)
    if isinstance(sample_rate, bool) or not isinstance(sample_rate, int) or not 8000 <= sample_rate <= 192000:
        raise ValueError("Unsupported capture sample rate")
    latency_limit_ms = _validate_latency_limit(max_suppressor_latency_ms)
    if withheld_for is not None:
        return {
            "status": "withheld",
            "decision": "retain_incumbent",
            "apply_recommended": False,
            "withheld_for": str(withheld_for),
            "reasons": [],
        }
    base_gate = dict(gate_settings)
    strength = _clamp(float(suppressor_strength), 0.0, 1.0)
    incumbent_payload = dict(incumbent_settings or {})
    incumbent_gate = dict(incumbent_payload.get("gate") or base_gate)
    incumbent_suppressor_payload = dict(
        incumbent_payload.get("suppressor")
        or {
            "enabled": bool(suppressor_enabled),
            "strength": strength,
            "model": str(noise_model),
        }
    )
    incumbent_enabled = bool(
        incumbent_suppressor_payload.get("enabled", suppressor_enabled)
    )
    incumbent_strength = _clamp(
        float(incumbent_suppressor_payload.get("strength", strength)), 0.0, 1.0
    )
    requested_model = _canonical_noise_model(noise_model)
    incumbent_model = _canonical_noise_model(
        incumbent_suppressor_payload.get("model", requested_model)
    )
    model_order = _model_order(incumbent_model)
    if not incumbent_enabled:
        return _unavailable_result(
            incumbent_gate,
            noise_model=incumbent_model,
            suppressor_strength=incumbent_strength,
            suppressor_enabled=False,
            incumbent_suppressor=incumbent_suppressor_payload,
            reason="noise suppression is disabled in the incumbent settings",
            runtime_ms=(time.perf_counter() - started) * 1000.0,
            max_suppressor_latency_ms=latency_limit_ms,
            model_evaluations=[
                _model_evaluation(
                    model,
                    [],
                    status="skipped" if model != incumbent_model else "disabled",
                    reason="incumbent suppression is disabled",
                )
                for model in model_order
            ],
        )
    noise = np.asarray(noise_audio, dtype=np.float32).reshape(-1)
    speech = np.asarray(speech_audio, dtype=np.float32).reshape(-1)
    if (
        noise.size == 0
        or speech.size == 0
        or not np.isfinite(noise).all()
        or not np.isfinite(speech).all()
    ):
        return _unavailable_result(
            incumbent_gate,
            noise_model=incumbent_model,
            suppressor_strength=strength,
            suppressor_enabled=incumbent_enabled,
            incumbent_suppressor=incumbent_suppressor_payload,
            reason="joint tuning captures were empty or non-finite",
            runtime_ms=(time.perf_counter() - started) * 1000.0,
            max_suppressor_latency_ms=latency_limit_ms,
            model_evaluations=[
                _model_evaluation(
                    model,
                    [],
                    status="skipped",
                    reason="captures were empty or non-finite",
                )
                for model in model_order
            ],
        )

    if (vad_probabilities is None) != (noise_vad_probabilities is None):
        # One native stream cannot switch VAD availability between captures.
        # Partial evidence does not establish the candidate's live behavior.
        return _unavailable_result(
            incumbent_gate,
            noise_model=incumbent_model,
            suppressor_strength=incumbent_strength,
            suppressor_enabled=incumbent_enabled,
            incumbent_suppressor=incumbent_suppressor_payload,
            reason="speech/noise VAD availability differs; continuous evidence is unavailable",
            runtime_ms=(time.perf_counter() - started) * 1000.0,
            max_suppressor_latency_ms=latency_limit_ms,
        )

    simulator = _load_native_simulator()
    if simulator is None:
        return _unavailable_result(
            incumbent_gate,
            noise_model=incumbent_model,
            suppressor_strength=strength,
            suppressor_enabled=incumbent_enabled,
            incumbent_suppressor=incumbent_suppressor_payload,
            reason="native gate/suppressor simulator is unavailable",
            runtime_ms=(time.perf_counter() - started) * 1000.0,
            max_suppressor_latency_ms=latency_limit_ms,
            model_evaluations=[
                _model_evaluation(
                    model,
                    [],
                    status="unavailable",
                    reason="native gate/suppressor simulator is unavailable",
                )
                for model in model_order
            ],
        )

    if progress_callback is not None:
        progress_callback("Searching suppression candidates...", 25)
    simulation_noise = _to_simulation_rate(noise, sample_rate)
    simulation_speech = _to_simulation_rate(speech, sample_rate)
    # Split before estimating fallback context so held-out noise cannot affect
    # the candidate threshold or the energy-VAD baseline.
    noise_split = (simulation_noise.size // (2 * _FRAME_SAMPLES)) * _FRAME_SAMPLES
    speech_split = (simulation_speech.size // (2 * _FRAME_SAMPLES)) * _FRAME_SAMPLES
    noise_floor_source = (
        "explicit_precomputed_context"
        if noise_floor_db is not None
        else "training_noise_split"
    )
    measured_noise_floor = (
        float(noise_floor_db)
        if noise_floor_db is not None
        else _db(_rms(simulation_noise[:noise_split]))
    )
    speech_probabilities = _align_probabilities(
        vad_probabilities,
        simulation_speech.size,
    )
    noise_probabilities = _align_probabilities(
        noise_vad_probabilities,
        simulation_noise.size,
    )
    if vad_probabilities is None:
        speech_probabilities = _energy_probabilities(simulation_speech, measured_noise_floor)
    if noise_vad_probabilities is None:
        noise_probabilities = np.zeros(
            max(1, (simulation_noise.size + _FRAME_SAMPLES - 1) // _FRAME_SAMPLES),
            dtype=np.float32,
        )
    speech_evidence_probabilities = speech_probabilities
    evidence_active = np.asarray(
        speech_evidence_probabilities >= VAD_SPEECH_EVIDENCE_THRESHOLD,
        dtype=bool,
    )
    if float(np.mean(evidence_active)) < 0.05:
        speech_evidence_probabilities = _energy_probabilities(
            simulation_speech,
            measured_noise_floor,
        )

    base_detector_gain = max(0.1, float(base_gate.get("vad_pre_gain", 1.0)))
    base_detector_threshold = _clamp(
        float(base_gate.get("vad_threshold", 0.48)),
        0.0,
        1.0,
    )
    # The posteriors depend on the pre-gain alone; the threshold never reaches them.
    detector_probability_cache: dict[
        float,
        tuple[np.ndarray, np.ndarray, bool, bool] | None,
    ] = {
        base_detector_gain: (
            speech_probabilities,
            noise_probabilities,
            vad_probabilities is not None,
            noise_vad_probabilities is not None,
        )
    }

    def detector_probabilities(
        detector_gate: Mapping[str, Any],
    ) -> tuple[np.ndarray, np.ndarray, bool, bool] | None:
        """Return posteriors for the detector settings under evaluation."""
        detector_gain = max(
            0.1,
            float(detector_gate.get("vad_pre_gain", base_detector_gain)),
        )
        detector_threshold = _clamp(
            float(detector_gate.get("vad_threshold", base_detector_threshold)),
            0.0,
            1.0,
        )
        if detector_gain in detector_probability_cache:
            return detector_probability_cache[detector_gain]
        if vad_probabilities is None:
            return (
                speech_probabilities,
                noise_probabilities,
                False,
                noise_vad_probabilities is not None,
            )

        speech_raw, speech_backend = analyze_offline_vad(
            simulation_speech,
            _SIMULATION_RATE,
            threshold=detector_threshold,
            pre_gain=detector_gain,
        )
        noise_raw, noise_backend = analyze_offline_vad(
            simulation_noise,
            _SIMULATION_RATE,
            threshold=detector_threshold,
            pre_gain=detector_gain,
        )
        if (
            speech_backend != "silero"
            or speech_raw is None
            or noise_backend != "silero"
            or noise_raw is None
        ):
            cached = None
        else:
            cached = (
                _align_probabilities(
                    speech_raw,
                    simulation_speech.size,
                ),
                _align_probabilities(
                    noise_raw,
                    simulation_noise.size,
                ),
                True,
                True,
            )
        detector_probability_cache[detector_gain] = cached
        return cached

    base_release = float(base_gate.get("release_ms", 120.0))
    deltas = (
        (0.0, 0.0, 0.0),
        (-0.25, -3.0, 0.0),
        (-0.25, 3.0, 0.0),
        (0.15, -3.0, 0.0),
        (0.15, 3.0, 0.0),
        (0.0, -3.0, -35.0),
        (0.0, 3.0, 35.0),
        (0.0, 0.0, -70.0),
        (0.0, 0.0, 70.0),
    )
    candidates: list[dict[str, Any]] = []
    failure_reasons: list[str] = []
    model_failure_reasons: dict[str, list[str]] = {}
    progress_total = max(1, len(model_order) * _MAX_CANDIDATES_PER_MODEL + 2)
    progress_attempts = 0

    def report_search_progress(detail: str) -> None:
        nonlocal progress_attempts
        progress_attempts += 1
        if progress_callback is not None:
            progress = min(
                55,
                25 + int(30 * progress_attempts / progress_total),
            )
            progress_callback(detail, progress)

    # The native renders report wall time, which runs longer the more of them share the
    # processors. The feasibility gate asks whether a model keeps up with real time, so each
    # model's cost is taken from its first candidate, evaluated alone, and every other
    # candidate of the model, and its held-out check, carries that figure.
    probe_runtime_factors: dict[str, float] = {}
    render_cache: dict[tuple[Any, ...], _Render] = {}
    joined_capture_cache: dict[tuple[Any, ...], tuple[np.ndarray, np.ndarray, int]] = {}
    # Candidates are evaluated on several threads; the caches are shared between them.
    cache_lock = threading.Lock()

    def run_cached_suppressor(
        audio: np.ndarray,
        probabilities: np.ndarray,
        settings: Mapping[str, Any],
        *,
        candidate_strength: float,
        candidate_model: str,
        capture_name: str,
        vad_available: bool,
    ) -> dict[str, Any]:
        """Reuse full-wet renders only when native provides aligned dry audio."""
        # Capture/VAD owners outlive these slices and this per-analysis cache.
        render_settings = {
            **dict(settings),
            "return_auto_makeup_activity": True,
            "vad_available": bool(vad_available),
        }
        cache_key = (
            capture_name,
            _array_identity(audio),
            _array_identity(probabilities),
            str(candidate_model),
            _settings_identity(render_settings),
        )
        with cache_lock:
            render = render_cache.setdefault(cache_key, _Render())
        with render.lock:
            if render.result is None:
                render.result = _run_gate_suppressor(
                    simulator,
                    audio,
                    probabilities,
                    render_settings,
                    suppressor_strength=1.0,
                    noise_model=candidate_model,
                    return_dry_audio=True,
                )
        return _mix_cached_suppressor_render(render.result, candidate_strength)

    def evaluate(
        candidate_model: str,
        candidate_base: Mapping[str, Any],
        requested_strength: float,
        threshold_delta: float,
        release_delta: float,
        is_incumbent: bool,
        evaluation_noise: np.ndarray,
        evaluation_speech: np.ndarray,
        evaluation_noise_probabilities: np.ndarray,
        evaluation_speech_probabilities: np.ndarray,
        evaluation_noise_vad_available: bool,
        evaluation_speech_vad_available: bool,
        evaluation_speech_evidence_probabilities: np.ndarray,
        render_namespace: str,
        model_runtime_factor: float | None = None,
    ) -> dict[str, Any] | str:
        """Return the evaluated candidate, or why it could not be evaluated.

        ``model_runtime_factor`` is the model's measured cost (see ``probe_runtime_factors``);
        without one, the candidate's own timings are its cost.
        """
        check_analysis_cancelled(cancel_check)
        candidate_strength = _clamp(float(requested_strength), 0.0, 1.0)
        candidate_gate, simulator_gate = _candidate_settings(
            candidate_base,
            noise_floor_db=measured_noise_floor,
            threshold_delta_db=threshold_delta,
            release_delta_ms=release_delta,
        )
        # Keep quality metrics comparable across candidates. The candidate's
        # threshold controls the simulator; the fixed evidence mask measures
        # the same speech material for every candidate.
        active = np.asarray(
            evaluation_speech_evidence_probabilities
            >= VAD_SPEECH_EVIDENCE_THRESHOLD,
            dtype=bool,
        )
        tails = _tail_mask(active)
        continuous_vad_available = (
            evaluation_speech_vad_available and evaluation_noise_vad_available
        )
        try:
            joined_key = (
                render_namespace,
                _array_identity(evaluation_speech),
                _array_identity(evaluation_noise),
                _array_identity(evaluation_speech_probabilities),
                _array_identity(evaluation_noise_probabilities),
            )
            with cache_lock:
                if joined_key not in joined_capture_cache:
                    joined_capture_cache[joined_key] = _join_captures(
                        evaluation_speech, evaluation_noise,
                        evaluation_speech_probabilities, evaluation_noise_probabilities,
                    )
                joined_audio, joined_probabilities, noise_start = joined_capture_cache[joined_key]
            rendered = run_cached_suppressor(
                joined_audio,
                joined_probabilities,
                simulator_gate,
                candidate_strength=candidate_strength,
                candidate_model=candidate_model,
                capture_name=render_namespace,
                vad_available=continuous_vad_available,
            )
            # Native output and dry audio already have suppressor latency
            # removed. Activity is indexed by the corresponding input frames.
            speech_output = rendered["output_audio"][:evaluation_speech.size]
            noise_output = rendered["output_audio"][noise_start:]
            speech_frames = noise_start // _FRAME_SAMPLES
            speech_activity = rendered["auto_makeup_activity"][:speech_frames]
            noise_activity = rendered["auto_makeup_activity"][speech_frames:]
            speech_latency_samples = _latency_samples(rendered)
            offline_latency_ms = (
                speech_latency_samples * 1000.0 / _SIMULATION_RATE
            )
            suppressor_latency_ms = _live_suppressor_latency_ms(
                candidate_model,
                offline_latency_ms,
                enabled=candidate_model != "off",
                strength=candidate_strength,
            )
            check_analysis_cancelled(cancel_check)
            downstream_chain: dict[str, Any] = {
                "deesser": dict(deesser_settings),
                # Its threshold is calibrated only after frontend selection.
                "compressor": {**compressor_settings, "enabled": False},
                "limiter": dict(limiter_settings),
            }
            # Reuse the frontend tape so auto-makeup sees the same causal
            # evidence, including conservative confidence when VAD is absent.
            speech_downstream = simulate_candidate_chain(
                speech_output,
                _SIMULATION_RATE,
                dict(eq_settings),
                {
                    **downstream_chain,
                    "auto_makeup_activity": speech_activity,
                },
            )
            noise_downstream = simulate_candidate_chain(
                noise_output,
                _SIMULATION_RATE,
                dict(eq_settings),
                {
                    **downstream_chain,
                    "auto_makeup_activity": noise_activity,
                },
            )
            check_analysis_cancelled(cancel_check)
            if (
                speech_downstream.get("simulation_backend") != "rust"
                or noise_downstream.get("simulation_backend") != "rust"
            ):
                raise RuntimeError("native downstream simulator is unavailable")
            # Known noise follows speech without resetting the gate or model.
            # Exclude the existing 600 ms pause boundary allowance before
            # measuring attenuation or comparing with the incumbent.
            settled_noise = evaluation_noise[_POST_SPEECH_NOISE_SETTLE_SAMPLES:]
            settled_output = noise_output[_POST_SPEECH_NOISE_SETTLE_SAMPLES:]
            noise_in_rms = _rms(settled_noise)
            noise_out_rms = _rms(settled_output)
            speech_in_rms = _frame_rms(evaluation_speech)
            speech_out_rms = _frame_rms(speech_output)
            active_count = min(active.size, speech_in_rms.size, speech_out_rms.size)
            active_slice = active[:active_count]
            speech_ratios = speech_out_rms[:active_count] / np.maximum(
                speech_in_rms[:active_count], 1.0e-9
            )
            false_closure_rate = (
                float(np.mean(speech_ratios[active_slice] < 0.25))
                if np.any(active_slice)
                else 1.0
            )
            measured_runtime_factor = (
                _metric_float(rendered, "runtime_ms", 0.0)
                + _metric_float(speech_downstream, "candidate_runtime_ms", 0.0)
                + _metric_float(noise_downstream, "candidate_runtime_ms", 0.0)
            ) / max(
                1.0,
                1000.0
                * (evaluation_noise.size + evaluation_speech.size)
                / _SIMULATION_RATE,
            )
            metrics = {
                "speech_retained_ratio": _retained_ratio(
                    speech_out_rms, speech_in_rms, active
                ),
                "false_closure_rate": false_closure_rate,
                "tail_retained_ratio": _retained_ratio(
                    speech_out_rms, speech_in_rms, tails
                ),
                "noise_attenuation_db": _db(noise_in_rms) - _db(noise_out_rms),
                "post_speech_noise_db": _db(noise_out_rms),
                "post_speech_noise_frame_count": float(settled_output.size // _FRAME_SAMPLES),
                "continuous_vad_available": float(continuous_vad_available),
                "chatter_events": float(rendered.get("gate_chatter_event_count", 0)),
                "compressor_p95_db": _metric_float(
                    speech_downstream, "compressor_gain_reduction_p95_db", 120.0
                ),
                "compressor_median_db": _metric_float(
                    speech_downstream, "compressor_gain_reduction_median_db", 120.0
                ),
                "compressor_peak_db": _metric_float(
                    speech_downstream, "compressor_gain_reduction_db", 120.0
                ),
                "compressor_pumping_db": _metric_float(
                    speech_downstream, "compressor_pumping_score_db", 120.0
                ),
                "compressor_target_p95_db": float(
                    compressor_settings.get("target_p95_reduction_db", 3.5)
                ),
                "compressor_peak_cap_db": float(
                    compressor_settings.get("peak_reduction_cap_db", 8.0)
                ),
                "output_true_peak_db": _metric_float(
                    speech_downstream, "output_true_peak_db", 120.0
                ),
                "limiter_ceiling_db": _metric_float(
                    speech_downstream,
                    "limiter_effective_ceiling_db",
                    float(limiter_settings.get("ceiling_db", -0.5)),
                ),
                "pre_limiter_headroom_db": _metric_float(
                    speech_downstream, "pre_limiter_true_peak_headroom_db", -120.0
                ),
                "non_finite_output": float(
                    bool(speech_downstream.get("non_finite_output", True))
                ),
                "runtime_factor": (
                    measured_runtime_factor
                    if model_runtime_factor is None
                    else model_runtime_factor
                ),
                "suppressor_latency_samples": float(speech_latency_samples),
                "suppressor_latency_ms": suppressor_latency_ms,
                "max_suppressor_latency_ms": latency_limit_ms,
            }
            candidate = {
                "model": candidate_model,
                "gate": candidate_gate,
                "suppressor_strength": candidate_strength,
                "simulator_gate": simulator_gate,
                "metrics": metrics,
                "gates": _gates(metrics),
                "is_incumbent": is_incumbent,
            }
            candidate["score"] = _score(metrics)
            candidate["passes"] = bool(all(candidate["gates"].values()))
            return candidate
        except AnalysisCancelled:
            raise
        except Exception as exc:
            return f"{type(exc).__name__}: {exc}"

    def settled(model: str, outcome: dict[str, Any] | str) -> dict[str, Any] | None:
        """Pass an evaluated candidate through; note why a failed one failed, in the order asked."""
        if isinstance(outcome, str):
            failure_reasons.append(f"{model} unavailable: {outcome}")
            model_failure_reasons.setdefault(model, []).append(outcome)
            return None
        return outcome

    # Split at complete 10 ms frames; only the first half selects parameters.
    if min(noise_split, speech_split) < _FRAME_SAMPLES:
        return _unavailable_result(
            incumbent_gate,
            noise_model=incumbent_model,
            suppressor_strength=incumbent_strength,
            suppressor_enabled=incumbent_enabled,
            incumbent_suppressor=incumbent_suppressor_payload,
            reason="joint tuning captures are too short for a held-out split",
            runtime_ms=(time.perf_counter() - started) * 1000.0,
            max_suppressor_latency_ms=latency_limit_ms,
            model_evaluations=[
                _model_evaluation(
                    model,
                    [],
                    status="skipped",
                    reason="captures are too short for a held-out split",
                )
                for model in model_order
            ],
        )

    model_evaluations: list[dict[str, Any]] = []
    for candidate_model in model_order:
        check_analysis_cancelled(cancel_check)
        is_incumbent_model = candidate_model == incumbent_model
        candidate_specs: list[
            tuple[Mapping[str, Any], float, float, float, float, bool]
        ] = []
        seen_specs: set[tuple[Any, ...]] = set()

        def add_candidate_spec(
            candidate_base: Mapping[str, Any],
            requested_strength: float,
            strength_delta: float,
            threshold_delta: float,
            release_delta: float,
            candidate_is_incumbent: bool,
        ) -> None:
            _candidate_gate, simulator_gate = _candidate_settings(
                candidate_base,
                noise_floor_db=measured_noise_floor,
                threshold_delta_db=threshold_delta,
                release_delta_ms=release_delta,
            )
            key = (
                tuple(sorted((str(k), repr(v)) for k, v in simulator_gate.items())),
                round(float(requested_strength), 8),
            )
            if key in seen_specs or len(candidate_specs) >= _MAX_CANDIDATES_PER_MODEL:
                return
            seen_specs.add(key)
            candidate_specs.append(
                (
                    candidate_base,
                    requested_strength,
                    strength_delta,
                    threshold_delta,
                    release_delta,
                    candidate_is_incumbent,
                )
            )

        if is_incumbent_model:
            add_candidate_spec(
                incumbent_gate,
                incumbent_strength,
                0.0,
                0.0,
                0.0,
                True,
            )
        else:
            add_candidate_spec(base_gate, strength, 0.0, 0.0, 0.0, False)
        for strength_delta, threshold_delta, release_delta in deltas:
            add_candidate_spec(
                base_gate,
                strength * (1.0 + strength_delta),
                strength_delta,
                threshold_delta,
                release_delta,
                False,
            )

        evaluated_for_model: list[dict[str, Any]] = []
        with ThreadPoolExecutor(max_workers=ANALYSIS_WORKERS) as pool:

            def start(
                spec: tuple[Mapping[str, Any], float, float, float, float, bool],
            ) -> Future[dict[str, Any] | str] | str:
                """Queue one candidate, or say why its detector evidence is missing."""
                (
                    candidate_base,
                    requested_strength,
                    _delta,
                    threshold_delta,
                    release_delta,
                    candidate_is_incumbent,
                ) = spec
                candidate_gate, _simulator_gate = _candidate_settings(
                    candidate_base,
                    noise_floor_db=measured_noise_floor,
                    threshold_delta_db=threshold_delta,
                    release_delta_ms=release_delta,
                )
                detector_evidence = detector_probabilities(candidate_gate)
                if detector_evidence is None:
                    detector_gain = float(candidate_gate.get("vad_pre_gain", 1.0))
                    return (
                        f"VAD evidence unavailable for detector pre-gain "
                        f"{detector_gain:g}"
                    )
                (
                    candidate_speech_probabilities,
                    candidate_noise_probabilities,
                    candidate_speech_vad_available,
                    candidate_noise_vad_available,
                ) = detector_evidence
                return pool.submit(
                    evaluate,
                    candidate_model,
                    candidate_base,
                    requested_strength,
                    threshold_delta,
                    release_delta,
                    candidate_is_incumbent,
                    simulation_noise[:noise_split],
                    simulation_speech[:speech_split],
                    candidate_noise_probabilities[: noise_split // _FRAME_SAMPLES],
                    candidate_speech_probabilities[: speech_split // _FRAME_SAMPLES],
                    candidate_noise_vad_available,
                    candidate_speech_vad_available,
                    speech_evidence_probabilities[: speech_split // _FRAME_SAMPLES],
                    "training",
                    probe_runtime_factors.get(candidate_model),
                )

            def record(queued: Future[dict[str, Any] | str] | str) -> None:
                """Take in one candidate's outcome; callers go in candidate order."""
                outcome = queued.result() if isinstance(queued, Future) else queued
                candidate = settled(candidate_model, outcome)
                report_search_progress(
                    f"Searching suppression candidates ({progress_attempts + 1} checked)..."
                )
                if candidate is not None:
                    candidates.append(candidate)
                    evaluated_for_model.append(candidate)

            # A model's first attempt is its backend availability probe.
            # Do not spend the remaining bounded budget repeating a known
            # unavailable backend; retain the reason in model_evaluations.
            record(start(candidate_specs[0]))
            if evaluated_for_model:
                probe_runtime_factors[candidate_model] = evaluated_for_model[0]["metrics"][
                    "runtime_factor"
                ]
                for queued in [start(spec) for spec in candidate_specs[1:]]:
                    record(queued)
        model_evaluations.append(
            _model_evaluation(
                candidate_model,
                evaluated_for_model,
                status="available" if evaluated_for_model else "unavailable",
                reason=(
                    model_failure_reasons.get(candidate_model, ["model unavailable"])[0]
                    if not evaluated_for_model
                    else None
                ),
            )
        )

    elapsed_ms = (time.perf_counter() - started) * 1000.0
    incumbent = next(
        (candidate for candidate in candidates if candidate["is_incumbent"]),
        None,
    )
    if incumbent is None:
        return _unavailable_result(
            incumbent_gate,
            noise_model=incumbent_model,
            suppressor_strength=incumbent_strength,
            suppressor_enabled=incumbent_enabled,
            incumbent_suppressor=incumbent_suppressor_payload,
            reason=failure_reasons[0] if failure_reasons else "joint candidate evaluation failed",
            runtime_ms=elapsed_ms,
            max_suppressor_latency_ms=latency_limit_ms,
            model_evaluations=model_evaluations,
        )

    for candidate in candidates:
        candidate["gates"] = _gates(candidate["metrics"], incumbent["metrics"])
        candidate["passes"] = bool(all(candidate["gates"].values()))
    for model_evaluation in model_evaluations:
        model_evaluation["passing_candidate_count"] = sum(
            candidate["passes"] for candidate in candidates
            if candidate["model"] == model_evaluation["model"]
        )
    passing = [candidate for candidate in candidates if candidate["passes"]]
    best = (
        min(
            passing,
            key=lambda candidate: (
                float(candidate["score"]),
                float(candidate["metrics"]["suppressor_latency_ms"]),
                float(candidate["suppressor_strength"]),
                float(candidate["gate"].get("release_ms", base_release)),
                model_order.index(candidate["model"]),
            ),
        )
        if passing
        else incumbent
    )
    selected = best
    decision = "apply_candidate"
    if best is incumbent or (
        incumbent.get("passes", False)
        and float(incumbent["score"]) - float(best["score"]) <= _IMPROVEMENT_MARGIN
    ):
        selected = incumbent
        decision = "retain_incumbent"
    holdout = None
    holdout_improved = False
    if decision == "apply_candidate":
        selected_detector_evidence = detector_probabilities(selected["gate"])
        incumbent_detector_evidence = detector_probabilities(incumbent_gate)
        if selected_detector_evidence is None or incumbent_detector_evidence is None:
            decision = "retain_incumbent"
            selected = incumbent
            failure_reasons.append(
                "holdout skipped because detector evidence was unavailable"
            )
        else:
            (
                selected_speech_probabilities,
                selected_noise_probabilities,
                selected_speech_vad_available,
                selected_noise_vad_available,
            ) = selected_detector_evidence
            (
                incumbent_speech_probabilities,
                incumbent_noise_probabilities,
                incumbent_speech_vad_available,
                incumbent_noise_vad_available,
            ) = incumbent_detector_evidence
            with ThreadPoolExecutor(max_workers=min(2, ANALYSIS_WORKERS)) as pool:
                queued_holdout = pool.submit(
                    evaluate,
                    selected["model"],
                    selected["gate"],
                    selected["suppressor_strength"],
                    0.0,
                    0.0,
                    False,
                    simulation_noise[noise_split:],
                    simulation_speech[speech_split:],
                    selected_noise_probabilities[noise_split // _FRAME_SAMPLES :],
                    selected_speech_probabilities[speech_split // _FRAME_SAMPLES :],
                    selected_noise_vad_available,
                    selected_speech_vad_available,
                    speech_evidence_probabilities[speech_split // _FRAME_SAMPLES :],
                    "holdout",
                    probe_runtime_factors[selected["model"]],
                )
                queued_holdout_incumbent = pool.submit(
                    evaluate,
                    incumbent_model,
                    incumbent_gate,
                    incumbent_strength,
                    0.0,
                    0.0,
                    True,
                    simulation_noise[noise_split:],
                    simulation_speech[speech_split:],
                    incumbent_noise_probabilities[noise_split // _FRAME_SAMPLES :],
                    incumbent_speech_probabilities[speech_split // _FRAME_SAMPLES :],
                    incumbent_noise_vad_available,
                    incumbent_speech_vad_available,
                    speech_evidence_probabilities[speech_split // _FRAME_SAMPLES :],
                    "holdout",
                    probe_runtime_factors[incumbent_model],
                )
                holdout = settled(selected["model"], queued_holdout.result())
                report_search_progress(
                    f"Checking suppression holdout ({progress_attempts + 1} checked)..."
                )
                holdout_incumbent = settled(
                    incumbent_model, queued_holdout_incumbent.result()
                )
                report_search_progress(
                    f"Checking suppression holdout ({progress_attempts + 1} checked)..."
                )
            if holdout is not None and holdout_incumbent is not None:
                holdout["gates"] = _gates(holdout["metrics"], holdout_incumbent["metrics"])
                holdout["passes"] = bool(all(holdout["gates"].values()))
            holdout_improved = bool(
                holdout is not None
                and holdout["passes"]
                and holdout_incumbent is not None
                and (
                    not holdout_incumbent["passes"]
                    or float(holdout_incumbent["score"])
                    - float(holdout["score"])
                    > _IMPROVEMENT_MARGIN
                )
            )
            if not holdout_improved:
                decision = "retain_incumbent"
                selected = incumbent
    if decision == "retain_incumbent":
        selected_gate = dict(incumbent_gate)
        selected_strength = incumbent_strength
        selected_model = incumbent_model
    else:
        selected_gate = dict(selected["gate"])
        selected_strength = float(selected["suppressor_strength"])
        selected_model = str(selected["model"])
    if progress_callback is not None:
        progress_callback("Suppression and gate search complete", 55)
    reasons: list[str] = []
    model_selection = _model_selection_metadata(incumbent_model)
    if decision == "retain_incumbent":
        reasons.append("incumbent retained unless a bounded candidate clearly improves all gates")
    else:
        reasons.append("bounded candidate passed speech, noise, safety, and runtime gates with compression bypassed")
    if not passing:
        reasons.append("no candidate passed every predefined gate")
    if incumbent["metrics"]["post_speech_noise_frame_count"] == 0:
        reasons.append("noise capture has no complete frame after the 600 ms settling interval")
    if failure_reasons:
        reasons.append(f"{len(failure_reasons)} candidate evaluations were unavailable")
    return {
        "status": "accepted" if decision == "apply_candidate" else "retained",
        "decision": decision,
        "apply_recommended": decision == "apply_candidate",
        "holdout_passed": holdout_improved,
        "holdout_evaluated": holdout is not None,
        "holdout_gates": dict(holdout["gates"]) if holdout is not None else {},
        "evidence_scope": "joint_noise_speech_gate_suppressor_downstream_compressor_bypassed",
        "selection_split": (
            "first complete capture half selects candidates; second complete half "
            "is the narrow holdout, with the training noise floor retained"
        ),
        "training_frame_count": int(
            min(noise_split, speech_split) // _FRAME_SAMPLES
        ),
        "holdout_frame_count": int(
            min(
                simulation_noise.size - noise_split,
                simulation_speech.size - speech_split,
            )
            // _FRAME_SAMPLES
        ),
        "objective": "speech_retention_noise_reduction_safety_v2",
        "reasons": reasons,
        "candidate_count": len(candidates),
        "selected_candidate": {
            "noise_model": selected_model,
            "suppressor_strength": selected_strength,
            "gate_settings": selected_gate,
            "score": float(selected["score"]),
            "passes": bool(selected["passes"]),
            "metrics": dict(selected["metrics"]),
            "gates": dict(selected["gates"]),
        },
        "suppressor_settings": {
            "enabled": bool(incumbent_enabled),
            "strength": selected_strength,
            "model": selected_model,
            "auto_tuned": decision == "apply_candidate",
        },
        "gate_settings": selected_gate,
        "runtime_ms": (time.perf_counter() - started) * 1000.0,
        "noise_floor_db": measured_noise_floor,
        "noise_floor_source": noise_floor_source,
        "gates": dict(selected["gates"]),
        "model_evaluations": model_evaluations,
        "model_selection_policy": model_selection,
        "max_suppressor_latency_ms": latency_limit_ms,
        "latency_tradeoff": (
            "RNNoise and DeepFilterNet LL target 10 ms; standard DeepFilterNet "
            "target is 30 ms and is accepted only within the configured bound"
        ),
        "candidates": [
            {
                "noise_model": candidate["model"],
                "suppressor_strength": float(candidate["suppressor_strength"]),
                "gate_settings": dict(candidate["gate"]),
                "score": float(candidate["score"]),
                "passes": bool(candidate["passes"]),
                "metrics": dict(candidate["metrics"]),
                "gates": dict(candidate["gates"]),
            }
            for candidate in candidates
        ],
        "failure_reasons": failure_reasons[:4],
    }


__all__ = ["tune_gate_suppression_dynamics"]
