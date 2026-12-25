"""Offline, same-capture before/after rendering for candidate review."""

from __future__ import annotations

from array import array
from collections.abc import Callable, Iterable, Mapping
from copy import deepcopy
from dataclasses import dataclass
import logging
import math
from typing import Any

from ..array_utils import FloatBuffer, FloatInput, all_finite, as_bool_list, as_f32_array
from .auto_eq import simulate_candidate_chain
from .cancellation import AnalysisCancelled
from ..mic_eq_core import (
    comparison_common_safety_gain_db,
    comparison_fallback_speech_mask,
    comparison_playback_safe,
    comparison_prepare_clips,
    comparison_vad_speech_mask,
    flatten_chain_settings,
    validate_comparison_capture,
)


logger = logging.getLogger(__name__)

MAX_COMPARISON_SECONDS = 60.0
MAX_LEVEL_MATCH_DB = 12.0
PLAYBACK_PEAK_DB = -1.0
_VAD_THRESHOLD = 0.48

RENDERED_STAGES = (
    "input cleanup",
    "gate/VAD",
    "noise suppression",
    "deesser",
    "correction EQ",
    "tone EQ",
    "compressor",
    "warmth",
    "limiter",
    "output safety",
)
EXCLUDED_STAGES: tuple[str, ...] = ()


def _common_safety_gain_db(samples: Iterable[Any]) -> float:
    return float(comparison_common_safety_gain_db(list(samples), PLAYBACK_PEAK_DB))


def _check_cancel(cancel_check: Callable[[], bool] | None) -> None:
    if cancel_check is not None and cancel_check():
        raise AnalysisCancelled()


def _validate_capture(audio_data: Any, sample_rate: int) -> FloatBuffer:
    return as_f32_array(
        validate_comparison_capture(audio_data, sample_rate, MAX_COMPARISON_SECONDS)
    )


def _as_mapping(value: Any) -> Mapping[str, Any] | None:
    return value if isinstance(value, Mapping) else None


def _eq_settings(settings: Mapping[str, Any]) -> dict[str, Any]:
    """Accept EqPanel, Auto-EQ, or full Voice Setup settings."""
    nested = _as_mapping(settings.get("eq_settings")) or _as_mapping(
        settings.get("eq")
    )
    source = nested or settings

    # Keep the typed schema intact.  The native simulator accepts the same
    # six-field tuples as the live processor, so custom filter types and
    # slopes can be rendered without a second Python filter implementation.
    if "bands" in source:
        from ..config import EQSettings

        typed = EQSettings.from_dict(
            {
                key: source[key]
                for key in ("schema_version", "enabled", "bands", "layers")
                if key in source
            }
        )
        tone = typed.bands
        correction = typed.correction_bands or ()
        payload = typed.to_dict()
        payload.update(
            {
                "band_freqs": [band.frequency_hz for band in tone],
                "band_gains": [
                    band.gain_db if band.enabled else 0.0 for band in tone
                ],
                "band_qs": [band.q for band in tone],
                # These flat aliases are retained for callers that display
                # legacy metrics; simulate_candidate_chain uses the typed
                # layers above for native rendering.
                "eq_enabled": typed.enabled,
                "eq_bands": [band.to_native() for band in tone],
            }
        )
        if correction:
            payload["correction_bands"] = [
                band.to_native() for band in correction
            ]
        return payload

    # Keep this import local so importing the comparison helper does not load
    # the entire UI configuration surface in headless analysis tools.
    from ..config import EQ_FREQUENCIES

    frequencies = list(source.get("band_freqs") or EQ_FREQUENCIES)
    gains = list(source.get("band_gains") or [0.0] * 10)
    qs = list(source.get("band_qs") or [1.41] * 10)
    if not (len(frequencies) == len(gains) == len(qs) == 10):
        raise ValueError("comparison EQ settings must contain 10 complete bands")

    enabled = bool(source.get("enabled", source.get("eq_enabled", True)))
    if not enabled:
        gains = [0.0] * 10
    return {
        "band_freqs": [float(value) for value in frequencies],
        "band_gains": [float(value) for value in gains],
        "band_qs": [float(value) for value in qs],
        "eq_enabled": enabled,
    }


def _chain_settings(
    settings: Mapping[str, Any], override: Mapping[str, Any] | None
) -> dict[str, Any]:
    if override is not None:
        chain: dict[str, Any] = deepcopy(dict(override))
    else:
        nested = _as_mapping(settings.get("chain_settings"))
        chain = deepcopy(dict(nested)) if nested is not None else {}

    aliases = {
        "deesser": ("deesser", "deesser_settings"),
        "compressor": ("compressor", "compressor_settings"),
        "warmth": ("warmth", "warmth_settings"),
        "limiter": ("limiter", "limiter_settings"),
    }
    for component, keys in aliases.items():
        if component in chain:
            continue
        for key in keys:
            candidate = _as_mapping(settings.get(key))
            if candidate is not None:
                chain[component] = deepcopy(dict(candidate))
                break

    gate = _as_mapping(chain.get("gate")) or _as_mapping(
        chain.get("gate_settings")
    ) or _as_mapping(settings.get("gate")) or _as_mapping(
        settings.get("gate_settings")
    )
    if gate is not None:
        chain["gate"] = deepcopy(dict(gate))
        chain.pop("gate_settings", None)

    suppressor = (
        _as_mapping(chain.get("suppressor"))
        or _as_mapping(chain.get("suppression"))
        or _as_mapping(chain.get("rnnoise"))
        or _as_mapping(chain.get("suppressor_settings"))
        or _as_mapping(settings.get("rnnoise"))
        or _as_mapping(settings.get("suppressor_settings"))
    )
    if suppressor is not None:
        chain["suppressor"] = deepcopy(dict(suppressor))
        for alias in ("suppression", "rnnoise", "suppressor_settings"):
            chain.pop(alias, None)

    for key in ("full_chain", "input_pre_filtered", "input_cleanup_mode", "processing_mode"):
        if key not in chain and key in settings:
            chain[key] = deepcopy(settings[key])
    if chain.get("full_chain"):
        # Full-chain audition captures use the optional pre-filter tap. Older
        # callers can still mark an already filtered capture explicitly.
        chain.setdefault("input_pre_filtered", False)

    # The native simulator only honors these deterministic stages. Retain any
    # other metadata for callers, but always request the rendered samples.
    chain["return_output_audio"] = True
    return chain


def _speech_mask(audio: FloatInput, sample_rate: int) -> tuple[list[bool], str]:
    """Return a capture-wide mask, preferring the existing VAD when available."""
    try:
        from mic_eq import CORE_AVAILABLE
        from mic_eq.mic_eq_core import analyze_vad_probabilities

        if CORE_AVAILABLE:
            probabilities = as_f32_array(
                analyze_vad_probabilities(audio, int(sample_rate), _VAD_THRESHOLD)
            )
            vad_mask = comparison_vad_speech_mask(
                probabilities, int(sample_rate), int(len(audio)), _VAD_THRESHOLD
            )
            if vad_mask is not None:
                return as_bool_list(vad_mask), "silero_vad"
    except Exception:
        logger.debug("VAD unavailable for listening comparison", exc_info=True)

    # Advisory fallback for reduced/native-less builds. The threshold is
    # capture-relative and therefore does not claim to identify speech.
    mask = comparison_fallback_speech_mask(audio)
    return as_bool_list(mask), "level_gate_fallback"


def _simulation_audio(simulation: Mapping[str, Any], expected_size: int) -> FloatBuffer:
    raw = simulation.get("output_audio")
    if raw is None:
        raise RuntimeError("offline simulator did not return rendered audio")
    if isinstance(raw, memoryview):
        if raw.ndim != 1:
            raise RuntimeError("offline simulator returned audio with the wrong length")
    elif hasattr(raw, "ndim"):
        if raw.ndim != 1:
            raise RuntimeError("offline simulator returned audio with the wrong length")
    elif isinstance(raw, (list, tuple)) and raw and isinstance(raw[0], (list, tuple, array)):
        raise RuntimeError("offline simulator returned audio with the wrong length")
    output = as_f32_array(raw)
    if len(output) != expected_size:
        raise RuntimeError("offline simulator returned audio with the wrong length")
    if not all_finite(output):
        raise RuntimeError("offline simulator returned non-finite audio")
    return output


def _playback_safe(
    samples: Any,
    *,
    level_match_gain_db: float,
    safety_gain_db: float | None = None,
) -> tuple[FloatBuffer, float]:
    matched, applied_safety_db = comparison_playback_safe(
        samples,
        level_match_gain_db=float(level_match_gain_db),
        safety_gain_db=float(safety_gain_db) if safety_gain_db is not None else None,
        playback_peak_db=PLAYBACK_PEAK_DB,
    )
    return as_f32_array(matched), float(applied_safety_db)


@dataclass(frozen=True)
class RenderedComparisonClip:
    """One playback clip and its un-matched level evidence."""

    label: str
    samples: FloatInput
    actual_level_db: float
    actual_level_delta_db: float
    playback_level_db: float
    peak_db: float
    level_match_gain_db: float
    safety_gain_db: float
    simulation_backend: str
    render_scope: str = "unaltered Original capture"
    rendered_stages: tuple[str, ...] = ()


@dataclass(frozen=True)
class ComparisonRenderResult:
    """All three renderings from one immutable capture."""

    sample_rate: int
    original: RenderedComparisonClip
    current: RenderedComparisonClip
    proposed: RenderedComparisonClip
    level_match: bool
    level_match_reference_db: float
    speech_detection: str
    alignment_samples: int
    alignment_ms: float
    rendered_stages: tuple[str, ...] = RENDERED_STAGES
    excluded_stages: tuple[str, ...] = EXCLUDED_STAGES
    native_authoritative: bool = False

    @property
    def scope_label(self) -> str:
        if self.current.render_scope == self.proposed.render_scope:
            return f"Offline {self.current.render_scope} preview"
        return (
            f"Offline comparison: current {self.current.render_scope}; "
            f"proposed {self.proposed.render_scope}"
        )

    @property
    def clips(self) -> tuple[RenderedComparisonClip, ...]:
        return (self.original, self.current, self.proposed)

    def clip(self, label: str) -> RenderedComparisonClip:
        for clip in self.clips:
            if clip.label == label:
                return clip
        raise KeyError(label)


def _render_processed(
    audio: FloatInput,
    sample_rate: int,
    settings: Mapping[str, Any],
    chain_override: Mapping[str, Any] | None,
) -> tuple[FloatBuffer, Mapping[str, Any]]:
    chain = _chain_settings(settings, chain_override)
    simulation = simulate_candidate_chain(
        audio,
        sample_rate,
        _eq_settings(settings),
        chain,
    )
    if not isinstance(simulation, Mapping):
        raise RuntimeError("offline simulator returned an invalid result")
    if chain.get("full_chain") and simulation.get("simulation_backend") != "rust":
        failure = simulation.get("native_simulation_failure")
        detail = "native full-chain renderer is unavailable"
        if isinstance(failure, Mapping) and failure.get("message"):
            detail += f": {failure['message']}"
        raise RuntimeError(detail)
    return _simulation_audio(simulation, len(audio)), simulation


def _render_scope(
    chain: Mapping[str, Any], settings: Mapping[str, Any],
) -> tuple[str, tuple[str, ...]]:
    """Describe enabled stages at one clip's actual rendering boundary."""
    mode = str(chain.get("processing_mode", "normal")).strip().lower()
    if chain.get("full_chain") and mode == "raw":
        return "full-chain Raw output safety", ("output safety",)
    if chain.get("full_chain") and mode == "bypass":
        stages = ("output safety",) if chain.get("input_pre_filtered") else (
            "input pre-filter", "output safety",
        )
        return "full-chain Bypass output", stages
    controls = flatten_chain_settings(dict(chain))
    eq_enabled = _eq_settings(settings)["eq_enabled"]
    stages = list(RENDERED_STAGES if chain.get("full_chain") else RENDERED_STAGES[3:])
    for stage, enabled in (
        ("gate/VAD", controls["gate_enabled"]),
        ("noise suppression", controls["suppressor_enabled"]),
        ("deesser", controls["deesser_enabled"]),
        ("compressor", controls["compressor_enabled"]),
        ("warmth", controls["warmth_enabled"]),
        ("limiter", controls["limiter_enabled"]),
        ("correction EQ", eq_enabled),
        ("tone EQ", eq_enabled),
    ):
        if not enabled and stage in stages:
            stages.remove(stage)
    scope = "full-chain Normal processing" if chain.get("full_chain") else "downstream EQ and dynamics"
    return scope, tuple(stages)


def render_comparison(
    audio_data: Any,
    sample_rate: int,
    current_settings: Mapping[str, Any],
    proposed_settings: Mapping[str, Any],
    *,
    current_chain_settings: Mapping[str, Any] | None = None,
    proposed_chain_settings: Mapping[str, Any] | None = None,
    level_match: bool = False,
    cancel_check: Callable[[], bool] | None = None,
) -> ComparisonRenderResult:
    """Render unaltered, current, and proposed audio from the same capture.

    The existing Rust simulation removes its deterministic chain latency before
    returning ``output_audio``. ``alignment_samples`` reports that native
    offset so callers can show the evidence while the three clips share the
    capture timeline. Unavailable native simulation raises instead of returning
    an approximate comparison.
    """
    audio = _validate_capture(audio_data, sample_rate)
    rate = int(sample_rate)
    if not isinstance(current_settings, Mapping) or not isinstance(
        proposed_settings, Mapping
    ):
        raise ValueError("current and proposed settings must be mappings")

    current_chain = _chain_settings(current_settings, current_chain_settings)
    proposed_chain = _chain_settings(proposed_settings, proposed_chain_settings)
    _check_cancel(cancel_check)
    current_audio, current_simulation = _render_processed(
        audio, rate, current_settings, current_chain
    )
    _check_cancel(cancel_check)
    proposed_audio, proposed_simulation = _render_processed(
        audio, rate, proposed_settings, proposed_chain
    )
    _check_cancel(cancel_check)

    mask, detection = _speech_mask(audio, rate)
    prepared = comparison_prepare_clips(
        audio,
        current_audio,
        proposed_audio,
        mask,
        level_match=bool(level_match),
        max_level_match_db=MAX_LEVEL_MATCH_DB,
        playback_peak_db=PLAYBACK_PEAK_DB,
    )
    reference_level_db = float(prepared["reference_level_db"])
    current_scope, current_stages = _render_scope(current_chain, current_settings)
    proposed_scope, proposed_stages = _render_scope(proposed_chain, proposed_settings)

    def wrap_clip(
        key: str,
        simulation_backend: str,
        render_scope: str = "unaltered Original capture",
        rendered_stages: tuple[str, ...] = (),
    ) -> RenderedComparisonClip:
        entry = prepared[key]
        return RenderedComparisonClip(
            label=str(entry["label"]),
            samples=as_f32_array(entry["samples"]),
            actual_level_db=float(entry["actual_level_db"]),
            actual_level_delta_db=float(entry["actual_level_delta_db"]),
            playback_level_db=float(entry["playback_level_db"]),
            peak_db=float(entry["peak_db"]),
            level_match_gain_db=float(entry["level_match_gain_db"]),
            safety_gain_db=float(entry["safety_gain_db"]),
            simulation_backend=simulation_backend,
            render_scope=render_scope,
            rendered_stages=rendered_stages,
        )

    original = wrap_clip("original", "capture")
    current = wrap_clip(
        "current",
        str(current_simulation.get("simulation_backend", "unknown")),
        current_scope,
        current_stages,
    )
    proposed = wrap_clip(
        "proposed",
        str(proposed_simulation.get("simulation_backend", "unknown")),
        proposed_scope,
        proposed_stages,
    )
    latencies = [
        int(value)
        for value in (
            current_simulation.get("chain_latency_samples", 0),
            proposed_simulation.get("chain_latency_samples", 0),
        )
        if isinstance(value, (int, float)) and math.isfinite(float(value)) and value >= 0
    ]
    alignment_samples = max(latencies, default=0)
    native_authoritative = all(
        clip.simulation_backend == "rust" for clip in (current, proposed)
    )
    return ComparisonRenderResult(
        sample_rate=rate,
        original=original,
        current=current,
        proposed=proposed,
        level_match=bool(level_match),
        level_match_reference_db=float(reference_level_db),
        speech_detection=detection,
        alignment_samples=alignment_samples,
        alignment_ms=float(alignment_samples * 1000.0 / rate),
        # Shared fields describe only stages common to both clips. The per-clip
        # metadata preserves mixed scopes without presenting their union as parity.
        rendered_stages=tuple(stage for stage in current_stages if stage in proposed_stages),
        excluded_stages=tuple(
            stage for stage in RENDERED_STAGES
            if stage not in current_stages and stage not in proposed_stages
        ),
        native_authoritative=native_authoritative,
    )


__all__ = [
    "ComparisonRenderResult",
    "MAX_COMPARISON_SECONDS",
    "MAX_LEVEL_MATCH_DB",
    "PLAYBACK_PEAK_DB",
    "RenderedComparisonClip",
    "render_comparison",
]
