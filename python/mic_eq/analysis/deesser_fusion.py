"""Versioned, interpretable soft-fusion model for de-esser setup evidence.

Computations and model constants live in the native Rust core
(``mic_eq_core``); this module exposes the Python API expected by
callers, tools, and tests.
"""

from __future__ import annotations

from typing import Any

from .. import mic_eq_core as _core
from ..array_utils import FloatBuffer, as_f64_array

MODEL_VERSION: str = _core.DEESSER_MODEL_VERSION

FRAME_FEATURE_NAMES: tuple[str, ...] = tuple(_core.DEESSER_FRAME_FEATURE_NAMES)
CLIP_FEATURE_NAMES: tuple[str, ...] = tuple(_core.DEESSER_CLIP_FEATURE_NAMES)

FRAME_INTERCEPT: float = float(_core.DEESSER_FRAME_INTERCEPT)
FRAME_COEFFICIENTS = as_f64_array(_core.DEESSER_FRAME_COEFFICIENTS)
CLIP_INTERCEPT: float = float(_core.DEESSER_CLIP_INTERCEPT)
CLIP_COEFFICIENTS = as_f64_array(_core.DEESSER_CLIP_COEFFICIENTS)

ENABLE_PROBABILITY_THRESHOLD: float = float(_core.DEESSER_ENABLE_PROBABILITY_THRESHOLD)


def predict_frame_probabilities(feature_rows: Any) -> FloatBuffer:
    """Return calibrated fixture-model probability for each analysis frame."""
    return as_f64_array(_core.deesser_predict_frame_probabilities(feature_rows))


def predict_clip_probability(features: Any) -> float:
    """Return continuous clip-level probability that de-essing is warranted."""
    return float(_core.deesser_predict_clip_probability(features))


def _persistent_shape_features(audio: Any) -> FloatBuffer | None:
    """Summarize signed curvature on fixed-prefiltered, unsuppressed 48 kHz audio."""
    result = _core.deesser_persistent_shape_features(audio)
    return None if result is None else as_f64_array(result)


def persistent_shape_evidence(
    audio: Any,
    sample_rate: int,
) -> dict[str, float | bool | str | None]:
    """Score the first ten seconds of conditioned setup audio, before suppression.

    Short or unsupported captures retain the transient-only recommendation.
    This analysis runs once during setup, never on the realtime audio path.
    """
    return dict(_core.deesser_persistent_shape_evidence(audio, int(sample_rate)))


__all__ = [
    "CLIP_COEFFICIENTS",
    "CLIP_FEATURE_NAMES",
    "CLIP_INTERCEPT",
    "ENABLE_PROBABILITY_THRESHOLD",
    "FRAME_COEFFICIENTS",
    "FRAME_FEATURE_NAMES",
    "FRAME_INTERCEPT",
    "MODEL_VERSION",
    "persistent_shape_evidence",
    "predict_clip_probability",
    "predict_frame_probabilities",
]
