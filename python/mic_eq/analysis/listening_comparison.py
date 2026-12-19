"""Offline, same-capture before/after rendering for candidate review."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from copy import deepcopy
from dataclasses import dataclass, replace
import logging
from typing import Any

import numpy as np

from .auto_eq import simulate_candidate_chain
from .cancellation import AnalysisCancelled
from ..mic_eq_core import flatten_chain_settings


logger = logging.getLogger(__name__)

MAX_COMPARISON_SECONDS = 60.0
MAX_LEVEL_MATCH_DB = 12.0
PLAYBACK_PEAK_DB = -1.0
_MIN_DB = -120.0
_VAD_THRESHOLD = 0.48
_VAD_FRAME_SECONDS = 512.0 / 16_000.0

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


def _db_from_rms(samples: np.ndarray) -> float:
    if samples.size == 0:
        return _MIN_DB
    rms = float(np.sqrt(np.mean(np.square(samples, dtype=np.float64))))
    if not np.isfinite(rms) or rms <= 1.0e-12:
        return _MIN_DB
    return float(20.0 * np.log10(rms))


def _db_from_peak(samples: np.ndarray) -> float:
    if samples.size == 0:
        return _MIN_DB
    peak = float(np.max(np.abs(samples)))
    if not np.isfinite(peak) or peak <= 1.0e-12:
        return _MIN_DB
    return float(20.0 * np.log10(peak))


def _linear_from_db(value: float) -> float:
    return float(10.0 ** (float(value) / 20.0))


def _common_safety_gain_db(samples: Iterable[np.ndarray]) -> float:
    safe_peak = _linear_from_db(PLAYBACK_PEAK_DB)
    peak = max(
        (
            float(np.max(np.abs(audio)))
            for audio in samples
            if audio.size
        ),
        default=0.0,
    )
    if np.isfinite(peak) and peak > safe_peak:
        return float(20.0 * np.log10(safe_peak / peak))
    return 0.0


def _check_cancel(cancel_check: Callable[[], bool] | None) -> None:
    if cancel_check is not None and cancel_check():
        raise AnalysisCancelled()


def _validate_capture(audio_data: Any, sample_rate: int) -> np.ndarray:
    try:
        rate = int(sample_rate)
    except (TypeError, ValueError) as exc:
        raise ValueError("sample_rate must be an integer") from exc
    if not 8_000 <= rate <= 768_000:
        raise ValueError("sample_rate must be between 8000 and 768000 Hz")

    audio = np.asarray(audio_data, dtype=np.float32)
    if audio.ndim != 1:
        raise ValueError("comparison capture must be a mono one-dimensional array")
    if audio.size == 0:
        raise ValueError("comparison capture is empty")
    if audio.size > int(rate * MAX_COMPARISON_SECONDS):
        raise ValueError(
            f"comparison capture is longer than {MAX_COMPARISON_SECONDS:.0f} seconds"
        )
    if not np.isfinite(audio).all():
        raise ValueError("comparison capture contains non-finite samples")
    return np.ascontiguousarray(audio, dtype=np.float32).copy()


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


def _speech_mask(audio: np.ndarray, sample_rate: int) -> tuple[np.ndarray, str]:
    """Return a capture-wide mask, preferring the existing VAD when available."""
    try:
        from mic_eq import CORE_AVAILABLE
        from mic_eq.mic_eq_core import analyze_vad_probabilities

        if CORE_AVAILABLE:
            probabilities = np.asarray(
                analyze_vad_probabilities(audio, int(sample_rate), _VAD_THRESHOLD),
                dtype=np.float32,
            )
            if probabilities.size:
                frame = max(1, int(round(sample_rate * _VAD_FRAME_SECONDS)))
                mask = np.repeat(probabilities >= _VAD_THRESHOLD, frame)
                mask = mask[: audio.size]
                if mask.size < audio.size:
                    mask = np.pad(mask, (0, audio.size - mask.size), constant_values=False)
                if np.any(mask):
                    return mask, "silero_vad"
    except Exception:
        logger.debug("VAD unavailable for listening comparison", exc_info=True)

    # Advisory fallback for reduced/native-less builds. The threshold is
    # capture-relative and therefore does not claim to identify speech.
    magnitude = np.abs(audio.astype(np.float64, copy=False))
    threshold = max(1.0e-4, float(np.percentile(magnitude, 35.0)))
    mask = magnitude >= threshold
    if not np.any(mask):
        mask = np.ones(audio.size, dtype=bool)
    return mask, "level_gate_fallback"


def _speech_level(samples: np.ndarray, mask: np.ndarray) -> float:
    selected = samples[mask] if mask.size == samples.size and np.any(mask) else samples
    return _db_from_rms(selected)


def _simulation_audio(simulation: Mapping[str, Any], expected_size: int) -> np.ndarray:
    raw = simulation.get("output_audio")
    if raw is None:
        raise RuntimeError("offline simulator did not return rendered audio")
    output = np.asarray(raw, dtype=np.float32)
    if output.ndim != 1 or output.size != expected_size:
        raise RuntimeError("offline simulator returned audio with the wrong length")
    if not np.isfinite(output).all():
        raise RuntimeError("offline simulator returned non-finite audio")
    return np.ascontiguousarray(output, dtype=np.float32)


def _playback_safe(
    samples: np.ndarray,
    *,
    level_match_gain_db: float,
    safety_gain_db: float | None = None,
) -> tuple[np.ndarray, float]:
    matched = samples.astype(np.float32, copy=True)
    if level_match_gain_db:
        matched *= np.float32(_linear_from_db(level_match_gain_db))

    if safety_gain_db is None:
        peak = float(np.max(np.abs(matched))) if matched.size else 0.0
        safe_peak = _linear_from_db(PLAYBACK_PEAK_DB)
        safety_gain_db = 0.0
        if np.isfinite(peak) and peak > safe_peak:
            safety_gain_db = float(20.0 * np.log10(safe_peak / peak))
    if safety_gain_db:
        matched *= np.float32(_linear_from_db(safety_gain_db))
    return np.ascontiguousarray(matched, dtype=np.float32), float(safety_gain_db)


def _apply_common_safety_gain(
    clip: RenderedComparisonClip,
    gain_db: float,
    mask: np.ndarray,
) -> RenderedComparisonClip:
    samples = np.ascontiguousarray(
        clip.samples * np.float32(_linear_from_db(gain_db)),
        dtype=np.float32,
    )
    return replace(
        clip,
        samples=samples,
        playback_level_db=_speech_level(samples, mask),
        peak_db=_db_from_peak(samples),
        safety_gain_db=float(gain_db),
    )


@dataclass(frozen=True)
class RenderedComparisonClip:
    """One playback clip and its un-matched level evidence."""

    label: str
    samples: np.ndarray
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
    audio: np.ndarray,
    sample_rate: int,
    settings: Mapping[str, Any],
    chain_override: Mapping[str, Any] | None,
) -> tuple[np.ndarray, Mapping[str, Any]]:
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
    return _simulation_audio(simulation, audio.size), simulation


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
    reference_level_db = _speech_level(audio, mask)
    current_level_db = _speech_level(current_audio, mask)
    proposed_level_db = _speech_level(proposed_audio, mask)

    def prepare(
        label: str,
        rendered: np.ndarray,
        actual_level_db: float,
        simulation: Mapping[str, Any] | None,
    ) -> RenderedComparisonClip:
        delta = float(actual_level_db - reference_level_db)
        match_gain = 0.0
        if level_match and label != "original" and np.isfinite(delta):
            match_gain = float(np.clip(-delta, -MAX_LEVEL_MATCH_DB, MAX_LEVEL_MATCH_DB))
        # Apply level matching now, but defer peak protection until all three
        # clips are available so one hot clip attenuates the set equally.
        playback, _ = _playback_safe(
            rendered,
            level_match_gain_db=match_gain,
            safety_gain_db=0.0,
        )
        simulation_backend = (
            str(simulation.get("simulation_backend", "unknown"))
            if simulation is not None
            else "capture"
        )
        return RenderedComparisonClip(
            label=label,
            samples=playback,
            actual_level_db=float(actual_level_db),
            actual_level_delta_db=delta,
            playback_level_db=_speech_level(playback, mask),
            peak_db=_db_from_peak(playback),
            level_match_gain_db=match_gain,
            safety_gain_db=0.0,
            simulation_backend=simulation_backend,
        )

    original = prepare("original", audio, reference_level_db, None)
    current_scope, current_stages = _render_scope(current_chain, current_settings)
    proposed_scope, proposed_stages = _render_scope(proposed_chain, proposed_settings)
    current = replace(
        prepare("current", current_audio, current_level_db, current_simulation),
        render_scope=current_scope, rendered_stages=current_stages,
    )
    proposed = replace(
        prepare("proposed", proposed_audio, proposed_level_db, proposed_simulation),
        render_scope=proposed_scope, rendered_stages=proposed_stages,
    )
    clips = (original, current, proposed)
    common_safety_gain_db = _common_safety_gain_db(
        clip.samples for clip in clips
    )
    if common_safety_gain_db:
        clips = tuple(
            _apply_common_safety_gain(clip, common_safety_gain_db, mask)
            for clip in clips
        )
    original, current, proposed = clips
    latencies = [
        int(value)
        for value in (
            current_simulation.get("chain_latency_samples", 0),
            proposed_simulation.get("chain_latency_samples", 0),
        )
        if isinstance(value, (int, float)) and np.isfinite(float(value)) and value >= 0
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
