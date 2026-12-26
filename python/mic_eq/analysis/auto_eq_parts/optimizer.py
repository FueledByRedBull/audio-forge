"""Constrained least-squares optimizer for Auto-EQ (delegates to ``mic_eq_core``).

All numerical work runs inside ``rust-core/src/analysis/optimizer.rs``. This
module preserves the Python helper signatures, constants, and monkeypatch hooks
used by callers and tests.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .headroom import apply_headroom_validation

from ...array_utils import FloatBuffer, as_f64_array
from ...mic_eq_core import (
    auto_eq_adjacent_gain_limits as _native_adjacent_gain_limits,
    auto_eq_calculate_eq_bands as _native_calculate_eq_bands,
    auto_eq_constrained_gain_refinement as _native_constrained_gain_refinement,
    auto_eq_gain_only_residuals as _native_gain_only_residuals,
    auto_eq_log_frequency_gain_curvature as _native_log_frequency_gain_curvature,
    auto_eq_validate_and_attenuate_solution as _native_validate_and_attenuate_solution,
)
from ..eq_quality import evaluate_eq_quality, weighted_target_error
from .constants import (
    GAIN_MAX_DB,
    GAIN_MIN_DB,
    LAMBDA_G,
    LAMBDA_TILT,
    NUM_EQ_BANDS,
    SAMPLE_RATE,
)
from .eq_fit import bounded_least_squares, project_gains, refine_gains


def __getattr__(name: str) -> Any:
    # Lazily resolve to avoid a circular import with headroom.py, which imports
    # fit/confidence helpers from this module.
    if name == "apply_headroom_validation":
        from .headroom import apply_headroom_validation

        return apply_headroom_validation
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _gain_only_residuals(
    gains: Any,
    dense_freqs: Any,
    measured_dense_db: Any,
    target_dense_db: Any,
    center_freqs: list[float] | Any,
    fixed_qs: Any,
    weights: Any,
    sample_rate: float = SAMPLE_RATE,
) -> FloatBuffer:
    return as_f64_array(
        _native_gain_only_residuals(
            gains,
            dense_freqs,
            measured_dense_db,
            target_dense_db,
            center_freqs,
            fixed_qs,
            weights,
            float(sample_rate),
        )
    )


def _log_frequency_gain_curvature(
    gains: Any,
    centers_hz: Any,
) -> FloatBuffer:
    return as_f64_array(_native_log_frequency_gain_curvature(gains, centers_hz))


def _adjacent_gain_limits(centers_hz: Any) -> FloatBuffer:
    return as_f64_array(_native_adjacent_gain_limits(centers_hz))


def _constrained_gain_refinement(
    gains: Any,
    dense_freqs: Any,
    measured_dense_db: Any,
    target_dense_db: Any,
    qs: Any,
    centers_hz: Any,
    weights: Any,
    gain_lower: Any | None = None,
    gain_upper: Any | None = None,
    cancel_check: Callable[[], bool] | None = None,
    sample_rate: float = SAMPLE_RATE,
) -> tuple[FloatBuffer, bool]:
    out, ok = _native_constrained_gain_refinement(
        gains,
        dense_freqs,
        measured_dense_db,
        target_dense_db,
        qs,
        centers_hz,
        weights,
        gain_lower,
        gain_upper,
        cancel_check,
        float(sample_rate),
    )
    return as_f64_array(out), bool(ok)


def _validate_and_attenuate_solution(
    dense_freqs: Any,
    measured_dense_db: Any,
    target_dense_db: Any,
    gains: Any,
    qs: Any,
    centers_hz: Any,
    weights: Any,
    cancel_check: Callable[[], bool] | None = None,
    sample_rate: float = SAMPLE_RATE,
) -> tuple[FloatBuffer, float, float, float, dict[str, object]]:
    out, before_err, after_err, scale, metrics = _native_validate_and_attenuate_solution(
        dense_freqs,
        measured_dense_db,
        target_dense_db,
        gains,
        qs,
        centers_hz,
        weights,
        cancel_check,
        float(sample_rate),
    )
    return (
        as_f64_array(out),
        float(before_err),
        float(after_err),
        float(scale),
        dict(metrics),
    )


_DEFAULT_BOUNDED_LEAST_SQUARES = bounded_least_squares
_DEFAULT_PROJECT_GAINS = project_gains
_DEFAULT_REFINE_GAINS = refine_gains
_DEFAULT_EVALUATE_EQ_QUALITY = evaluate_eq_quality
_DEFAULT_WEIGHTED_TARGET_ERROR = weighted_target_error
_DEFAULT_CONSTRAINED_GAIN_REFINEMENT = _constrained_gain_refinement
_DEFAULT_VALIDATE_AND_ATTENUATE_SOLUTION = _validate_and_attenuate_solution


def _active_hooks() -> dict[str, Any] | None:
    hooks: dict[str, Any] = {}
    if bounded_least_squares is not _DEFAULT_BOUNDED_LEAST_SQUARES:
        hooks["bounded_least_squares"] = bounded_least_squares
    if project_gains is not _DEFAULT_PROJECT_GAINS:
        hooks["project_gains"] = project_gains
    if refine_gains is not _DEFAULT_REFINE_GAINS:
        hooks["refine_gains"] = refine_gains
    if evaluate_eq_quality is not _DEFAULT_EVALUATE_EQ_QUALITY:
        hooks["evaluate_eq_quality"] = evaluate_eq_quality
    if weighted_target_error is not _DEFAULT_WEIGHTED_TARGET_ERROR:
        hooks["weighted_target_error"] = weighted_target_error
    if _constrained_gain_refinement is not _DEFAULT_CONSTRAINED_GAIN_REFINEMENT:
        hooks["constrained_gain_refinement"] = _constrained_gain_refinement
    if _validate_and_attenuate_solution is not _DEFAULT_VALIDATE_AND_ATTENUATE_SOLUTION:
        hooks["validate_and_attenuate_solution"] = _validate_and_attenuate_solution
    return hooks or None


def calculate_eq_bands(
    freqs,
    measured_db,
    target_db,
    *,
    spectral_repeatability=None,
    spectral_uncertainty_db=None,
    phonetic_coverage=None,
    voiced_window_ratio=1.0,
    analysis_confidence=None,
    global_snr_db=None,
    spectral_snr_db=None,
    noise_reference_source="unavailable",
    noise_reference_quality=1.0,
    noise_reference_status="usable",
    noise_reference_reasons=None,
    target_profile="static",
    used_spectrum_fallback=False,
    smoothing_strength="conservative",
    tilt_policy="preserve",
    fit_context: dict[str, object] | None = None,
    cancel_check: Callable[[], bool] | None = None,
    cancel_token: Any | None = None,
    sample_rate: float = SAMPLE_RATE,
):
    """Calculate optimal 10-band EQ settings using the native Rust optimizer."""
    return dict(
        _native_calculate_eq_bands(
            freqs,
            measured_db,
            target_db,
            spectral_repeatability=spectral_repeatability,
            spectral_uncertainty_db=spectral_uncertainty_db,
            phonetic_coverage=phonetic_coverage,
            voiced_window_ratio=voiced_window_ratio,
            analysis_confidence=analysis_confidence,
            global_snr_db=global_snr_db,
            spectral_snr_db=spectral_snr_db,
            noise_reference_source=noise_reference_source,
            noise_reference_quality=noise_reference_quality,
            noise_reference_status=noise_reference_status,
            noise_reference_reasons=noise_reference_reasons,
            target_profile=target_profile,
            used_spectrum_fallback=bool(used_spectrum_fallback),
            smoothing_strength=smoothing_strength,
            tilt_policy=tilt_policy,
            fit_context=fit_context,
            cancel_check=cancel_check,
            cancel_token=cancel_token,
            sample_rate=sample_rate,
            hooks=_active_hooks(),
        )
    )


__all__ = [
    "GAIN_MAX_DB",
    "GAIN_MIN_DB",
    "LAMBDA_G",
    "LAMBDA_TILT",
    "NUM_EQ_BANDS",
    "SAMPLE_RATE",
    "_adjacent_gain_limits",
    "_constrained_gain_refinement",
    "_gain_only_residuals",
    "_log_frequency_gain_curvature",
    "_validate_and_attenuate_solution",
    "apply_headroom_validation",
    "bounded_least_squares",
    "calculate_eq_bands",
    "evaluate_eq_quality",
    "project_gains",
    "refine_gains",
    "weighted_target_error",
]
