"""Headroom-aware Auto-EQ validation and offline chain simulation (thin wrapper over Rust)."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

from ... import mic_eq_core
from ...array_utils import as_f32_array, as_f64_array
from ...mic_eq_core import (
    HEADROOM_TARGET_DB,
    LIMITER_GAIN_REDUCTION_WARN_DB,
    NATIVE_SAFETY_METRICS,
    TRUE_PEAK_GAIN_REDUCTION_WARN_DB,
    auto_eq_apply_headroom_validation,
    auto_eq_headroom_excess_split_db,
    auto_eq_headroom_shortfall_db,
    auto_eq_refresh_scaled_eq_metadata,
    band_array_eq_inputs,
    flatten_chain_settings,
    headroom_excess_db,
    is_headroom_safe,
    safety_metric_problems,
    simulate_auto_eq_chain,
)
from ..eq_quality import evaluate_eq_quality, weighted_target_error
from .constants import SAMPLE_RATE

_DEFAULT_EVALUATE_EQ_QUALITY = evaluate_eq_quality
_DEFAULT_WEIGHTED_TARGET_ERROR = weighted_target_error


def _native_failure(kind: str, *, message: str) -> dict[str, str]:
    """Return a bounded, user-safe reason for an unavailable native path."""
    return {
        "kind": kind,
        "message": str(message)[:256],
    }


def _native_simulate(
    audio_data: Any,
    sample_rate: int,
    bands: list[tuple[float, float, float]],
    flat_settings: dict[str, Any],
) -> tuple[dict[str, Any] | None, dict[str, str] | None]:
    try:
        audio = as_f32_array(audio_data)
        simulator = (
            simulate_auto_eq_chain
            if simulate_auto_eq_chain is not _DEFAULT_SIMULATE_AUTO_EQ_CHAIN
            else mic_eq_core.simulate_auto_eq_chain
        )
        result: Any = simulator(audio, float(sample_rate), bands, flat_settings)
        if not isinstance(result, Mapping):
            return None, _native_failure(
                "invalid_result",
                message=(
                    "native simulator returned "
                    f"{type(result).__name__}, expected a mapping"
                ),
            )
        normalized = {str(key): value for key, value in result.items()}
        invalid_metrics = safety_metric_problems(normalized)
        if invalid_metrics:
            return None, _native_failure(
                "invalid_result",
                message="native simulator safety metrics invalid: "
                + "; ".join(invalid_metrics),
            )
        return normalized, None
    except Exception as exc:
        return None, _native_failure(
            "runtime_error",
            message=f"native simulator failed: {type(exc).__name__}: {exc}",
        )


def _typed_eq_payload(eq_settings: Mapping[str, Any]) -> dict[str, Any]:
    """Keep the typed EQ fields; a payload from ``EQState.get_settings()`` also carries legacy arrays."""
    return {
        key: eq_settings[key]
        for key in ("schema_version", "enabled", "bands", "layers")
        if key in eq_settings
    }


def simulate_candidate_chain(
    audio_data: Any,
    sample_rate: int,
    eq_settings: dict[str, Any],
    chain_settings: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Simulate the deterministic downstream chain for a candidate EQ."""
    flat_settings = flatten_chain_settings(chain_settings)
    if "bands" in eq_settings:
        from ...config import EQSettings

        typed = EQSettings.from_dict(_typed_eq_payload(eq_settings))
        bands = [(band.frequency_hz, band.gain_db, band.q) for band in typed.bands]
        flat_settings.update(
            eq_enabled=typed.enabled,
            eq_bands=[band.to_native() for band in typed.bands],
        )
        if any(band.dynamic_enabled for band in typed.bands):
            flat_settings["eq_tone_dynamic_bands"] = [
                band.dynamic_to_native() for band in typed.bands
            ]
        if typed.correction_bands:
            flat_settings["correction_bands"] = [
                band.to_native() for band in typed.correction_bands
            ]
            if any(band.dynamic_enabled for band in typed.correction_bands):
                flat_settings["eq_correction_dynamic_bands"] = [
                    band.dynamic_to_native() for band in typed.correction_bands
                ]
    else:
        bands, flat_settings["eq_enabled"] = band_array_eq_inputs(eq_settings)
    native, native_failure = _native_simulate(
        audio_data, sample_rate, bands, flat_settings
    )
    if native is not None:
        native["simulation_backend"] = "rust"
        native["safety_authority"] = "authoritative"
        return native

    reason = (native_failure or {}).get("message", "native simulator unavailable")
    raise RuntimeError(f"This configuration requires native DSP simulation: {reason}")


_DEFAULT_NATIVE_SIMULATE = _native_simulate
_DEFAULT_SIMULATE_CANDIDATE_CHAIN = simulate_candidate_chain
_DEFAULT_SIMULATE_AUTO_EQ_CHAIN = simulate_auto_eq_chain


def headroom_shortfall_db(validation: Mapping[str, Any]) -> int | None:
    """Whole decibels of level that let the full correction meet the rule, or None."""
    return auto_eq_headroom_shortfall_db(validation)


def headroom_excess_split_db(validation: Mapping[str, Any]) -> tuple[float, float] | None:
    """Split the full correction's excess into (the recording's part, the part the correction adds)."""
    return auto_eq_headroom_excess_split_db(validation)


def _add_abstention(result: dict[str, Any], reason: str) -> None:
    reasons = list(result.get("abstention_reasons") or [])
    if reason not in reasons:
        reasons.append(reason)
    result["abstention_reasons"] = reasons
    result["recommendation_status"] = "abstain"
    result["apply_recommended"] = False


def _refresh_scaled_eq_metadata(
    result: dict[str, Any],
    analysis_freqs: Any | None,
    measured_db: Any | None,
    target_db: Any | None,
    fit_context: Mapping[str, Any] | None = None,
    sample_rate: float = SAMPLE_RATE,
) -> None:
    auto_eq_refresh_scaled_eq_metadata(
        result,
        analysis_freqs,
        measured_db,
        target_db,
        fit_context,
        sample_rate=float(sample_rate),
    )
    if (
        evaluate_eq_quality is not _DEFAULT_EVALUATE_EQ_QUALITY
        or weighted_target_error is not _DEFAULT_WEIGHTED_TARGET_ERROR
    ):
        band_freqs = list(result.get("band_freqs") or [])
        band_gains = list(result.get("band_gains") or [])
        band_qs = list(result.get("band_qs") or [])
        if len(band_freqs) == 10 and len(band_gains) == 10 and len(band_qs) == 10:
            if evaluate_eq_quality is not _DEFAULT_EVALUATE_EQ_QUALITY:
                quality = evaluate_eq_quality(
                    band_freqs, band_gains, band_qs, sample_rate=sample_rate
                )
                result["eq_quality"] = (
                    quality.to_dict() if hasattr(quality, "to_dict") else quality
                )
            if (
                weighted_target_error is not _DEFAULT_WEIGHTED_TARGET_ERROR
                and analysis_freqs is not None
                and measured_db is not None
                and target_db is not None
            ):
                freqs_arr = as_f64_array(analysis_freqs)
                meas_arr = as_f64_array(measured_db)
                targ_arr = as_f64_array(target_db)
                result["validation_after_error_db"] = float(
                    weighted_target_error(
                        freqs_arr,
                        meas_arr,
                        targ_arr,
                        as_f64_array(band_gains),
                        as_f64_array(band_qs),
                        as_f64_array(band_freqs),
                        sample_rate=sample_rate,
                    )
                )


def apply_headroom_validation(
    audio_data: Any,
    sample_rate: int,
    eq_settings: dict[str, Any],
    chain_settings: dict[str, Any] | None = None,
    *,
    analysis_freqs: Any | None = None,
    measured_db: Any | None = None,
    target_db: Any | None = None,
    fit_context: Mapping[str, Any] | None = None,
    candidate_base_eq_settings: Mapping[str, Any] | None = None,
    cancel_check: Callable[[], bool] | None = None,
    cancel_token: Any | None = None,
) -> dict[str, Any]:
    """Scale Auto-EQ boosts/cuts when offline chain simulation predicts headroom risk."""
    audio = as_f32_array(audio_data)
    use_override = (
        simulate_candidate_chain is not _DEFAULT_SIMULATE_CANDIDATE_CHAIN
        or _native_simulate is not _DEFAULT_NATIVE_SIMULATE
        or simulate_auto_eq_chain is not _DEFAULT_SIMULATE_AUTO_EQ_CHAIN
        or mic_eq_core.simulate_auto_eq_chain is not _DEFAULT_SIMULATE_AUTO_EQ_CHAIN
    )
    simulate_override: Callable[[dict[str, Any]], dict[str, Any]] | None = None
    if use_override:

        def _override(eq_payload: dict[str, Any]) -> dict[str, Any]:
            return simulate_candidate_chain(
                audio, sample_rate, eq_payload, chain_settings
            )

        simulate_override = _override

    return auto_eq_apply_headroom_validation(
        audio,
        float(sample_rate),
        eq_settings,
        chain_settings,
        analysis_freqs=analysis_freqs,
        measured_db=measured_db,
        target_db=target_db,
        fit_context=fit_context,
        candidate_base_eq_settings=candidate_base_eq_settings,
        cancel_check=cancel_check,
        cancel_token=cancel_token,
        simulate_override=simulate_override,
    )


__all__ = [
    "HEADROOM_TARGET_DB",
    "LIMITER_GAIN_REDUCTION_WARN_DB",
    "NATIVE_SAFETY_METRICS",
    "TRUE_PEAK_GAIN_REDUCTION_WARN_DB",
    "_add_abstention",
    "_native_failure",
    "_native_simulate",
    "_refresh_scaled_eq_metadata",
    "_typed_eq_payload",
    "apply_headroom_validation",
    "band_array_eq_inputs",
    "flatten_chain_settings",
    "headroom_excess_db",
    "headroom_excess_split_db",
    "headroom_shortfall_db",
    "is_headroom_safe",
    "safety_metric_problems",
    "simulate_auto_eq_chain",
    "simulate_candidate_chain",
]
