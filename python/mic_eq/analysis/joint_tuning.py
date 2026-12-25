"""Bounded joint tuning for noise suppression and gating.

All candidate generation, render caching, parallel execution, scoring, gating,
and holdout verification live natively in ``mic_eq_core``. This module keeps
the public API, helper utilities, and monkeypatch hooks used by tests.
"""

from __future__ import annotations

from array import array
from collections.abc import Callable, Mapping
import math
from typing import Any

from .. import mic_eq_core
from ..array_utils import (
    FloatBuffer,
    all_finite,
    as_f32_array,
    as_f64_array,
    empty_f64,
    zeros_f32,
)
from ..config_parts.validation import processing_constants
from .auto_eq import simulate_candidate_chain
from .cancellation import check_analysis_cancelled
from .parallel import ANALYSIS_WORKERS
from .signal_processing import clamp as _clamp, resample_poly
from .vad import analyze_offline_vad, map_causal_vad_probabilities

_DEFAULT_SIMULATE_CANDIDATE_CHAIN = simulate_candidate_chain
_DEFAULT_ANALYZE_OFFLINE_VAD = analyze_offline_vad
_DEFAULT_PROCESSING_CONSTANTS = processing_constants

_SIMULATION_RATE = 48_000
_FRAME_SAMPLES = 480
_SUPPORTED_NOISE_MODELS = ("rnnoise", "deepfilter-ll", "deepfilter")
_DEEPFILTER_MODELS = ("deepfilter-ll", "deepfilter")
_DEEPFILTER_SELECTION_POLICY = "retain_deepfilter_family_v1"
_DEFAULT_MAX_SUPPRESSOR_LATENCY_MS = float(
    mic_eq_core.JOINT_DEFAULT_MAX_SUPPRESSOR_LATENCY_MS
)
_MAX_CONFIGURED_SUPPRESSOR_LATENCY_MS = 100.0
_FALLBACK_LIVE_SUPPRESSOR_LATENCIES_MS: Mapping[str, float] = {
    "rnnoise": 10.0,
    "deepfilter-ll": 15.0,
    "deepfilter": 35.0,
}


def _db(value: float) -> float:
    return float(20.0 * math.log10(max(float(value), 1.0e-12)))


def _rms(audio: Any) -> float:
    values = as_f64_array(audio)
    if len(values) == 0:
        return 0.0
    return math.sqrt(sum(v * v for v in values) / len(values))


def _frame_rms(audio: Any) -> FloatBuffer:
    values = as_f64_array(audio)
    if len(values) == 0:
        return empty_f64()
    return array(
        "d",
        (
            _rms(values[start : start + _FRAME_SAMPLES])
            for start in range(0, len(values), _FRAME_SAMPLES)
        ),
    )


def _to_simulation_rate(audio: Any, sample_rate: int) -> FloatBuffer:
    values = as_f32_array(audio)
    if int(sample_rate) == _SIMULATION_RATE:
        return values
    divisor = math.gcd(int(sample_rate), _SIMULATION_RATE)
    return as_f32_array(
        resample_poly(
            as_f64_array(values),
            _SIMULATION_RATE // divisor,
            int(sample_rate) // divisor,
        )
    )


def _align_probabilities(
    probabilities: Any | None,
    target_sample_count: int,
) -> FloatBuffer:
    target_count = max(
        1, (int(target_sample_count) + _FRAME_SAMPLES - 1) // _FRAME_SAMPLES
    )
    if probabilities is None:
        return zeros_f32(target_count)
    values = as_f64_array(probabilities)
    if len(values) == 0 or not all_finite(values):
        return zeros_f32(target_count)
    mapped = map_causal_vad_probabilities(
        values,
        array("q", (i * _FRAME_SAMPLES for i in range(target_count))),
        _SIMULATION_RATE,
    )
    return zeros_f32(target_count) if mapped is None else mapped


def _candidate_settings(
    gate_settings: Mapping[str, Any],
    *,
    noise_floor_db: float,
    threshold_delta_db: float,
    release_delta_ms: float,
) -> tuple[dict[str, Any], dict[str, Any]]:
    gate, sim_gate = mic_eq_core.joint_candidate_settings(
        dict(gate_settings),
        float(noise_floor_db),
        float(threshold_delta_db),
        float(release_delta_ms),
    )
    return dict(gate), dict(sim_gate)


def _load_native_simulator() -> Callable[..., Any] | None:
    try:
        from mic_eq import CORE_AVAILABLE
        from mic_eq.mic_eq_core import simulate_gate_suppressor_order
    except (ImportError, OSError):
        return None
    return simulate_gate_suppressor_order if CORE_AVAILABLE else None


_DEFAULT_LOAD_NATIVE_SIMULATOR = _load_native_simulator
_NATIVE_GATE_SUPPRESSOR = _load_native_simulator()


def _run_gate_suppressor(
    simulator: Callable[..., Any],
    audio: Any,
    probabilities: Any,
    settings: Mapping[str, Any],
    *,
    suppressor_strength: float,
    noise_model: str,
    return_dry_audio: bool = False,
) -> dict[str, Any]:
    audio_f32 = as_f32_array(audio)
    simulator_settings = {
        **dict(settings),
        "noise_model": str(noise_model),
    }
    if return_dry_audio:
        simulator_settings["return_dry_audio"] = True
    result = simulator(
        audio_f32,
        list(probabilities),
        False,
        float(suppressor_strength),
        simulator_settings,
    )
    if not isinstance(result, Mapping):
        raise RuntimeError(
            "native gate/suppressor simulator returned a non-mapping result"
        )
    normalized = {str(key): value for key, value in result.items()}
    output = as_f32_array(normalized.get("output_audio", []))
    if len(output) != len(audio_f32) or not all_finite(output):
        raise RuntimeError("native gate/suppressor simulator returned invalid audio")
    normalized["output_audio"] = output
    dry_audio = normalized.get("dry_audio")
    if return_dry_audio and dry_audio is None:
        raise RuntimeError("native gate/suppressor simulator did not return dry_audio")
    if dry_audio is not None:
        dry = as_f32_array(dry_audio)
        if len(dry) != len(audio_f32) or not all_finite(dry):
            raise RuntimeError(
                "native gate/suppressor simulator returned invalid dry audio"
            )
        normalized["dry_audio"] = dry
    activity = normalized.get("auto_makeup_activity")
    if activity is None:
        raise RuntimeError(
            "native gate/suppressor simulator did not return auto_makeup_activity"
        )
    expected_frames = (len(audio_f32) + _FRAME_SAMPLES - 1) // _FRAME_SAMPLES
    try:
        rows = [tuple(float(v) for v in row) for row in activity]
    except (TypeError, ValueError):
        raise RuntimeError(
            "native gate/suppressor simulator returned invalid auto_makeup_activity"
        ) from None
    if len(rows) != expected_frames or any(len(row) != 4 for row in rows):
        actual_cols = len(rows[0]) if rows else 0
        raise RuntimeError(
            "native gate/suppressor simulator returned auto_makeup_activity "
            f"with shape ({len(rows)}, {actual_cols}), expected ({expected_frames}, 4)"
        )
    for row in rows:
        if (
            not all(math.isfinite(v) for v in row)
            or row[0] < 0.0
            or row[0] > 1.0
            or row[1] < 0.0
            or row[1] > 1.0
            or row[2] < -120.0
            or row[2] > 0.0
            or row[3] < 0.0
            or row[3] > 1.0
        ):
            raise RuntimeError(
                "native gate/suppressor simulator returned invalid auto_makeup_activity"
            )
    normalized["auto_makeup_activity"] = rows
    return normalized


def _array_identity(values: Any) -> tuple[int, int, tuple[int, ...]]:
    if hasattr(values, "__array_interface__"):
        iface = values.__array_interface__
        shape = tuple(int(s) for s in iface.get("shape", ()))
        size = 1
        for dim in shape:
            size *= dim
        pointer = int(iface["data"][0]) if size else 0
        raw_strides = iface.get("strides")
        if raw_strides is None:
            itemsize = int(getattr(values, "itemsize", 1))
            strides_list: list[int] = []
            acc = itemsize
            for dim in reversed(shape):
                strides_list.append(acc)
                acc *= dim
            strides = tuple(reversed(strides_list))
        else:
            strides = tuple(int(s) for s in raw_strides)
        return pointer, size, strides
    if isinstance(values, array):
        pointer, length = values.buffer_info()
        return (int(pointer) if length else 0), int(length), (int(values.itemsize),)
    buf = as_f32_array(values)
    pointer, length = buf.buffer_info()
    return (int(pointer) if length else 0), int(length), (int(buf.itemsize),)


_DEFAULT_ARRAY_IDENTITY = _array_identity


def _join_captures(
    speech: Any,
    noise: Any,
    speech_probabilities: Any,
    noise_probabilities: Any,
) -> tuple[FloatBuffer, FloatBuffer, int]:
    speech_arr = as_f32_array(speech)
    noise_arr = as_f32_array(noise)
    speech_probs = as_f32_array(speech_probabilities)
    noise_probs = as_f32_array(noise_probabilities)
    speech_frames = (len(speech_arr) + _FRAME_SAMPLES - 1) // _FRAME_SAMPLES
    noise_start = speech_frames * _FRAME_SAMPLES
    audio = array("f", speech_arr)
    pad = noise_start - len(speech_arr)
    if pad > 0:
        audio.extend(zeros_f32(pad))
    audio.extend(noise_arr)
    probabilities = array("f", speech_probs)
    probabilities.extend(noise_probs)
    return audio, probabilities, noise_start


def _gates(
    metrics: Mapping[str, float],
    incumbent_metrics: Mapping[str, float] | None = None,
) -> dict[str, bool]:
    return dict(mic_eq_core.joint_gates(dict(metrics), incumbent_metrics))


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
        *(model for model in metadata["candidate_models"] if model != incumbent_model),
    ]


_DEFAULT_MODEL_ORDER = _model_order


def _live_suppressor_latency_ms(
    model: str,
    offline_latency_ms: float,
    *,
    enabled: bool = True,
    strength: float = 1.0,
) -> float:
    """Return the live suppressor latency budget figure in milliseconds."""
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
            if math.isfinite(parsed) and parsed >= 0.0:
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
        not math.isfinite(parsed)
        or parsed <= 0.0
        or parsed > _MAX_CONFIGURED_SUPPRESSOR_LATENCY_MS
    ):
        raise ValueError(
            "max_suppressor_latency_ms must be greater than 0 and at most "
            f"{_MAX_CONFIGURED_SUPPRESSOR_LATENCY_MS:g}"
        )
    return parsed


def tune_gate_suppression_dynamics(
    noise_audio: Any,
    speech_audio: Any,
    sample_rate: int,
    gate_settings: Mapping[str, Any],
    compressor_settings: Mapping[str, Any],
    eq_settings: Mapping[str, Any],
    deesser_settings: Mapping[str, Any],
    limiter_settings: Mapping[str, Any],
    *,
    vad_probabilities: Any | None = None,
    noise_vad_probabilities: Any | None = None,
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
    """Select a gate/suppressor candidate with compression left for calibration."""
    check_analysis_cancelled(cancel_check)
    if (
        isinstance(sample_rate, bool)
        or not isinstance(sample_rate, int)
        or not 8000 <= sample_rate <= 192000
    ):
        raise ValueError("Unsupported capture sample rate")
    latency_limit_ms = _validate_latency_limit(max_suppressor_latency_ms)

    incumbent_payload = dict(incumbent_settings or {})
    incumbent_suppressor_payload = dict(
        incumbent_payload.get("suppressor")
        or {
            "enabled": bool(suppressor_enabled),
            "strength": _clamp(float(suppressor_strength), 0.0, 1.0),
            "model": str(noise_model),
        }
    )
    requested_model = _canonical_noise_model(noise_model)
    incumbent_model = _canonical_noise_model(
        incumbent_suppressor_payload.get("model", requested_model)
    )

    model_order_override: list[str] | None = None
    if _model_order is not _DEFAULT_MODEL_ORDER:
        model_order_override = list(_model_order(incumbent_model))

    latencies_map: dict[str, float] | None = None
    if processing_constants is not _DEFAULT_PROCESSING_CONSTANTS:
        raw_lat = processing_constants().get("suppressor_latencies_ms")
        latencies_map = dict(raw_lat) if isinstance(raw_lat, Mapping) else {}

    if withheld_for is None:
        simulator = _load_native_simulator()
        simulator_available = simulator is not None
    else:
        simulator = None
        simulator_available = True
    suppressor_override: Callable[..., Any] | None = None
    if (
        simulator is not None
        and _load_native_simulator is not _DEFAULT_LOAD_NATIVE_SIMULATOR
        and simulator is not _NATIVE_GATE_SUPPRESSOR
    ):
        sim_fn = simulator

        def _py_suppressor(
            audio: Any,
            probs: Any,
            sim_gate: Mapping[str, Any],
            model: str,
            vad_available: bool,
        ) -> dict[str, Any]:
            render_settings = {
                **dict(sim_gate),
                "return_auto_makeup_activity": True,
                "vad_available": bool(vad_available),
            }
            return _run_gate_suppressor(
                sim_fn,
                audio,
                probs,
                render_settings,
                suppressor_strength=1.0,
                noise_model=model,
                return_dry_audio=True,
            )

        suppressor_override = _py_suppressor

    downstream_override: Callable[..., Any] | None = None
    if simulate_candidate_chain is not _DEFAULT_SIMULATE_CANDIDATE_CHAIN:
        down_fn = simulate_candidate_chain
        base_down_chain: dict[str, Any] = {
            "deesser": dict(deesser_settings),
            "compressor": {**compressor_settings, "enabled": False},
            "limiter": dict(limiter_settings),
        }

        def _py_downstream(
            audio: Any,
            activity: list[tuple[float, float, float, float]],
        ) -> dict[str, Any]:
            return down_fn(
                audio,
                _SIMULATION_RATE,
                dict(eq_settings),
                {**base_down_chain, "auto_makeup_activity": activity},
            )

        downstream_override = _py_downstream

    vad_override: Callable[..., Any] | None = None
    if analyze_offline_vad is not _DEFAULT_ANALYZE_OFFLINE_VAD:
        vad_fn = analyze_offline_vad

        def _py_vad(
            audio: Any,
            threshold: float,
            pre_gain: float,
        ) -> tuple[Any, str]:
            return vad_fn(
                audio,
                _SIMULATION_RATE,
                threshold=threshold,
                pre_gain=pre_gain,
            )

        vad_override = _py_vad

    disable_render_cache = _array_identity is not _DEFAULT_ARRAY_IDENTITY

    # Pre-resample with the shared Kaiser filter only when needed so non-48 kHz
    # captures remain bit-identical to prior behavior.
    sim_noise_48k: FloatBuffer | None = None
    sim_speech_48k: FloatBuffer | None = None
    if withheld_for is None and simulator_available and sample_rate != _SIMULATION_RATE:
        noise_flat = as_f64_array(noise_audio)
        speech_flat = as_f64_array(speech_audio)
        if (
            len(noise_flat) > 0
            and len(speech_flat) > 0
            and all_finite(noise_flat)
            and all_finite(speech_flat)
        ):
            sim_noise_48k = _to_simulation_rate(noise_flat, sample_rate)
            sim_speech_48k = _to_simulation_rate(speech_flat, sample_rate)

    return dict(
        mic_eq_core.tune_gate_suppression_dynamics(
            noise_audio,
            speech_audio,
            sample_rate,
            dict(gate_settings),
            dict(compressor_settings),
            dict(eq_settings),
            dict(deesser_settings),
            dict(limiter_settings),
            vad_probabilities=vad_probabilities,
            noise_vad_probabilities=noise_vad_probabilities,
            noise_model=str(noise_model),
            suppressor_strength=float(suppressor_strength),
            suppressor_enabled=bool(suppressor_enabled),
            incumbent_settings=incumbent_settings,
            noise_floor_db=None if noise_floor_db is None else float(noise_floor_db),
            cancel_check=cancel_check,
            max_suppressor_latency_ms=latency_limit_ms,
            progress_callback=progress_callback,
            withheld_for=withheld_for,
            simulation_noise_48k=sim_noise_48k,
            simulation_speech_48k=sim_speech_48k,
            model_order_override=model_order_override,
            suppressor_latencies_ms=latencies_map,
            simulator_available=simulator_available,
            suppressor_override=suppressor_override,
            downstream_override=downstream_override,
            vad_override=vad_override,
            disable_render_cache=disable_render_cache,
            workers=max(1, int(ANALYSIS_WORKERS)),
        )
    )


__all__ = ["tune_gate_suppression_dynamics"]
