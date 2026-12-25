"""Shared candidate evaluation and threshold-only compressor calibration.

All search logic, analytical seeding, scoring, and parallel batch evaluation
live natively in ``mic_eq_core``. This module keeps the public API, settings
validation, and monkeypatch hooks used by tests.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from typing import Any

from .. import mic_eq_core
from ..array_utils import as_f32_array
from ..config import LimiterSettings, WarmthSettings
from .auto_eq import simulate_candidate_chain
from .parallel import ANALYSIS_WORKERS
from .signal_processing import clamp as _clamp

_DEFAULT_SIMULATE_CANDIDATE_CHAIN = simulate_candidate_chain
_DEFAULT_THREAD_POOL_EXECUTOR = ThreadPoolExecutor

_DEFAULT_LIMITER_SETTINGS: dict[str, Any] = asdict(LimiterSettings())
_LIMITER_SETTING_KEYS = frozenset(_DEFAULT_LIMITER_SETTINGS)
_DEFAULT_WARMTH_SETTINGS: dict[str, Any] = asdict(WarmthSettings())
_WARMTH_SETTING_KEYS = frozenset(_DEFAULT_WARMTH_SETTINGS)


def normalise_limiter_settings(
    settings: Mapping[str, Any] | None = None,
    *,
    require_complete: bool = False,
) -> dict[str, Any] | None:
    if settings is None:
        return None if require_complete else dict(_DEFAULT_LIMITER_SETTINGS)
    if not isinstance(settings, Mapping):
        raise ValueError("limiter settings must be a mapping")
    missing = _LIMITER_SETTING_KEYS.difference(settings)
    if missing:
        if require_complete:
            return None
        raise ValueError(
            "limiter settings are missing: " + ", ".join(sorted(missing))
        )
    return dict(settings)


def normalise_warmth_settings(
    settings: Mapping[str, Any] | None = None,
    *,
    require_complete: bool = False,
) -> dict[str, Any] | None:
    if settings is None:
        return None if require_complete else dict(_DEFAULT_WARMTH_SETTINGS)
    if not isinstance(settings, Mapping):
        raise ValueError("warmth settings must be a mapping")
    missing = _WARMTH_SETTING_KEYS.difference(settings)
    if missing:
        if require_complete:
            return None
        raise ValueError(
            "warmth settings are missing: " + ", ".join(sorted(missing))
        )
    return dict(settings)


_COMPRESSOR_SEARCH_BUDGET = int(mic_eq_core.COMPRESSOR_SEARCH_BUDGET)
_COMPRESSOR_P95_TARGET_TOLERANCE_DB = float(
    mic_eq_core.COMPRESSOR_P95_TARGET_TOLERANCE_DB
)


def analytical_threshold_seed_db(
    *,
    l95_db: float,
    target_p95_db: float,
    ratio: float,
    fallback_db: float,
) -> float:
    """Analytical static-curve threshold seed: ``T0 = L95 - target_gr / (1 - 1/ratio)``."""
    return float(
        mic_eq_core.analytical_threshold_seed_db(
            float(l95_db),
            float(target_p95_db),
            float(ratio),
            float(fallback_db),
        )
    )


def _compressor_p95_target_status(
    calibration: Mapping[str, Any],
    target_p95_db: float,
) -> tuple[bool, str | None]:
    met, reason = mic_eq_core.compressor_p95_target_status(
        calibration,
        float(target_p95_db),
    )
    return bool(met), None if reason is None else str(reason)


def _resolve_workers() -> int:
    workers = max(1, int(ANALYSIS_WORKERS))
    if ThreadPoolExecutor is not _DEFAULT_THREAD_POOL_EXECUTOR:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            workers = max(1, int(getattr(executor, "_max_workers", workers)))
    return workers


def _calibrate_compressor_threshold(
    *,
    speech_audio: Any,
    sample_rate: int,
    eq_settings: dict[str, Any],
    deesser_settings: dict[str, Any],
    compressor_settings: dict[str, Any],
    target_p95_db: float,
    target_median_db: float,
    peak_cap_db: float,
    limiter_settings: Mapping[str, Any] | None = None,
    warmth_settings: Mapping[str, Any] | None = None,
    auto_makeup_activity: list[tuple[float, float, float, float]] | None = None,
    cancel_check: Callable[[], bool] | None = None,
    progress_callback: Callable[[str, int], None] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Calibrate only threshold while preserving the selected compressor controls."""
    effective_limiter_settings = normalise_limiter_settings(limiter_settings)
    if effective_limiter_settings is None:
        raise ValueError("limiter settings are incomplete")
    effective_warmth_settings = normalise_warmth_settings(warmth_settings)
    if effective_warmth_settings is None:
        raise ValueError("warmth settings are incomplete")

    audio_f32 = as_f32_array(speech_audio)
    workers = _resolve_workers()

    candidate_evaluator: Callable[..., Any] | None = None
    if simulate_candidate_chain is not _DEFAULT_SIMULATE_CANDIDATE_CHAIN:
        sim_fn = simulate_candidate_chain

        def _py_evaluate(
            threshold_db: float,
            ratio: float,
            attack_ms: float,
            release_ms: float,
            include_warmth: bool,
        ) -> dict[str, Any]:
            candidate = {
                **compressor_settings,
                "threshold_db": float(threshold_db),
                "ratio": float(ratio),
                "attack_ms": float(attack_ms),
                "release_ms": float(release_ms),
            }
            simulation_chain: dict[str, Any] = {
                "deesser": deesser_settings,
                "compressor": candidate,
                "limiter": dict(effective_limiter_settings),
            }
            if include_warmth:
                simulation_chain["warmth"] = dict(effective_warmth_settings)
            if auto_makeup_activity is not None:
                simulation_chain["auto_makeup_activity"] = auto_makeup_activity
            return sim_fn(audio_f32, sample_rate, eq_settings, simulation_chain)

        candidate_evaluator = _py_evaluate

    calibrated, diagnostics = mic_eq_core.calibrate_compressor_threshold(
        audio_f32,
        int(sample_rate),
        eq_settings,
        deesser_settings,
        compressor_settings,
        float(target_p95_db),
        float(target_median_db),
        float(peak_cap_db),
        limiter_settings=effective_limiter_settings,
        warmth_settings=effective_warmth_settings,
        auto_makeup_activity=auto_makeup_activity,
        cancel_check=cancel_check,
        progress_callback=progress_callback,
        candidate_evaluator=candidate_evaluator,
        workers=workers,
    )
    return dict(calibrated), dict(diagnostics)


__all__ = [
    "_clamp",
    "analytical_threshold_seed_db",
    "normalise_limiter_settings",
    "normalise_warmth_settings",
]
