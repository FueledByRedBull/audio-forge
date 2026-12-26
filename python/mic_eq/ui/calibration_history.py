"""Save calibration evidence, never recordings or reusable stale confidence."""

from __future__ import annotations

import json
from typing import Any

from ..config import save_config
from ..config_parts.calibration import (
    CalibrationResult,
    calibration_settings_parts,
)
from . import dialogs
from .processing_configuration import preset_payload


def calibration_settings(owner: Any) -> dict:
    return json.loads(preset_payload(owner.configuration.current))


def current_calibration(owner: Any, scope: str) -> CalibrationResult | None:
    settings = calibration_settings(owner)
    correction, _verification = calibration_settings_parts(settings)
    context = owner._calibration_context_key()
    for result in reversed(owner.config.calibration_results):
        if result.scope != scope:
            continue
        if result.matches_capture_and_correction(context, correction):
            return result
    return None


def calibration_verification_matches(owner: Any, result: CalibrationResult) -> bool:
    """Whether a matching capture/correction record still verifies output."""
    settings = calibration_settings(owner)
    _correction, verification = calibration_settings_parts(settings)
    return result.matches_verification(verification)


def save_calibration_result(
    owner: Any, scope: str, curve: str, stages: tuple[str, ...]
) -> bool:
    context = owner._calibration_context_key()
    if not context:
        raise ValueError("Audio device and capture format are unavailable")
    reliability = (
        (
            owner.compressor_state.get_settings(
                include_calibration=True
            ).get("noise_reference_reliability", 0.0)
        )
        if scope == "full_voice_setup"
        else 0.0
    )
    settings = calibration_settings(owner)
    correction, verification = calibration_settings_parts(settings)
    result = CalibrationResult.capture(
        scope,
        context,
        settings,
        curve,
        stages,
        reliability,
        correction_settings=correction,
        verification_settings=verification,
    )
    previous = list(owner.config.calibration_results)
    owner.config.calibration_results = [
        entry
        for entry in previous
        if (entry.scope, entry.context_hash) != (result.scope, result.context_hash)
    ][-15:] + [result]
    try:
        saved = save_config(owner.config)
    except Exception:
        owner.config.calibration_results = previous
        raise
    if not saved:
        owner.config.calibration_results = previous
    return saved


def calibration_summary(owner: Any) -> str:
    results = owner.config.calibration_results
    if not results:
        return "No saved calibration"
    config = getattr(owner, "configuration", None)
    history = getattr(config, "history", None)
    context = owner._calibration_context_key()
    last_result = results[-1]
    cache_key: tuple[Any, ...] | None = None
    owner_dict = getattr(owner, "__dict__", None)
    if history is not None and hasattr(history, "revision") and isinstance(owner_dict, dict):
        route_fn = getattr(owner, "_current_device_route_key", None)
        route_key = route_fn() if callable(route_fn) else None
        mode_fn = getattr(owner, "_processing_mode", None)
        mode = mode_fn() if callable(mode_fn) else None
        cache_key = (
            history.revision,
            route_key,
            context,
            mode,
            len(results),
            id(last_result),
        )
        cached = owner_dict.get("_calibration_summary_cache")
        if cached is not None and cached[0] == cache_key and cached[1] == last_result:
            return cached[2]

    settings = calibration_settings(owner)
    correction, verification = calibration_settings_parts(settings)
    summary = "Saved calibration is stale: devices or settings differ; recalibrate"
    for scope, label in (("full_voice_setup", "Voice setup"), ("eq_only", "Auto-EQ")):
        matched: CalibrationResult | None = None
        for result in reversed(results):
            if result.scope != scope:
                continue
            if result.matches_capture_and_correction(context, correction):
                matched = result
                break
        if matched is not None:
            if scope == "full_voice_setup" and not matched.verified_stages:
                summary = f"{label}: applied without verification recording ({matched.created_at[:10]})"
            elif (
                scope == "full_voice_setup"
                and not matched.matches_verification(verification)
            ):
                summary = (
                    f"{label}: microphone/correction match; output verification "
                    f"outdated ({matched.created_at[:10]})"
                )
            else:
                summary = f"{label}: matching devices/settings ({matched.created_at[:10]})"
            break

    if cache_key is not None and isinstance(owner_dict, dict):
        owner_dict["_calibration_summary_cache"] = (cache_key, last_result, summary)
    return summary


def persist_calibration(
    dialog: Any, owner: Any, scope: str, curve: str, stages: tuple[str, ...]
) -> None:
    # Standalone dialogs without application persistence still support calibration.
    if not hasattr(owner, "config") or not hasattr(owner, "configuration"):
        return
    while True:
        try:
            if save_calibration_result(owner, scope, curve, stages):
                sync = getattr(owner, "_sync_calibration_evidence", None)
                if callable(sync):
                    sync()
                owner._update_session_summary()
                return
            reason = "Settings storage refused the write."
        except (OSError, ValueError, TypeError) as error:
            reason = str(error)
        if (
            dialogs.question(
                dialog,
                "Calibration applied, but not saved",
                "Your processing settings are applied for this session, but the calibration "
                f"record was not saved. {reason}",
                ("Retry", "Close"),
                default="Retry",
                icon="warning",
            )
            != "Retry"
        ):
            return
