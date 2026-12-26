"""High-level Auto-EQ analysis pipeline (delegates to ``mic_eq_core``).

Orchestration runs inside ``rust-core/src/analysis/pipeline.rs`` while keeping
``apply_headroom_validation`` and optional test monkeypatch hooks wired cleanly
from Python.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from mic_eq.config import TARGET_CURVES
from ...mic_eq_core import auto_eq_analyze as _native_auto_eq_analyze
from .. import failure_detection as _failure_detection_mod
from ..failure_detection import ValidationResult
from .headroom import apply_headroom_validation
from .optimizer import calculate_eq_bands
from .target import get_target_curve

_BUILTIN_TARGET_PRESETS = frozenset({"broadcast", "podcast", "streaming", "warm", "flat"})
_DEFAULT_CALCULATE_EQ_BANDS = calculate_eq_bands
_DEFAULT_GET_TARGET_CURVE = get_target_curve
_DEFAULT_VALIDATE_ANALYSIS = _failure_detection_mod.validate_analysis


def analyze_auto_eq(
    audio_data,
    sample_rate,
    target_preset="broadcast",
    *,
    target_mode="adaptive",
    smoothing_strength="conservative",
    chain_settings=None,
    headroom_candidate_base_eq_settings=None,
    headroom_audio_data=None,
    headroom_chain_settings=None,
    vad_probabilities=None,
    noise_audio=None,
    noise_spectrum_override=None,
    noise_reference_quality=1.0,
    noise_reference_status="usable",
    noise_reference_reasons=None,
    tilt_policy="voice_safe",
    cancel_check: Callable[[], bool] | None = None,
    cancel_token: Any | None = None,
):
    """Complete Auto-EQ analysis pipeline backed by the native Rust core."""
    band_targets = (
        None
        if target_preset in _BUILTIN_TARGET_PRESETS or target_preset not in TARGET_CURVES
        else TARGET_CURVES[target_preset].band_targets
    )
    eq_hook = calculate_eq_bands if calculate_eq_bands is not _DEFAULT_CALCULATE_EQ_BANDS else None
    target_hook = get_target_curve if get_target_curve is not _DEFAULT_GET_TARGET_CURVE else None
    validate_hook = (
        _failure_detection_mod.validate_analysis
        if _failure_detection_mod.validate_analysis is not _DEFAULT_VALIDATE_ANALYSIS
        else None
    )

    if cancel_token is not None and getattr(cancel_check, "__self__", None) is cancel_token:
        cancel_check = None

    eq_settings, raw_validation = _native_auto_eq_analyze(
        audio_data,
        sample_rate,
        target_preset,
        target_mode=target_mode,
        smoothing_strength=smoothing_strength,
        band_targets=band_targets,
        chain_settings=chain_settings,
        headroom_candidate_base_eq_settings=headroom_candidate_base_eq_settings,
        headroom_audio_data=headroom_audio_data,
        headroom_chain_settings=headroom_chain_settings,
        vad_probabilities=vad_probabilities,
        noise_audio=noise_audio,
        noise_spectrum_override=noise_spectrum_override,
        noise_reference_quality=float(noise_reference_quality),
        noise_reference_status=str(noise_reference_status or "unavailable"),
        noise_reference_reasons=noise_reference_reasons,
        tilt_policy=tilt_policy,
        cancel_check=cancel_check,
        cancel_token=cancel_token,
        headroom_callback=apply_headroom_validation,
        calculate_eq_bands_hook=eq_hook,
        get_target_curve_hook=target_hook,
        validate_analysis_hook=validate_hook,
    )
    validation = ValidationResult(
        passed=bool(raw_validation["passed"]),
        reason=raw_validation["reason"],
        details=dict(raw_validation["details"]),
    )
    return dict(eq_settings), validation


__all__ = [
    "analyze_auto_eq",
    "apply_headroom_validation",
    "calculate_eq_bands",
    "get_target_curve",
]
