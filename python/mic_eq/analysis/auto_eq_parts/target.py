"""Target curve interpolation for Auto-EQ (delegates to ``mic_eq_core``)."""

from __future__ import annotations

from typing import Any

from mic_eq.config import TARGET_CURVES
from ...array_utils import FloatBuffer, as_f64_array
from ...mic_eq_core import (
    auto_eq_adaptive_voice_offsets as _native_adaptive_voice_offsets,
    auto_eq_get_target_curve as _native_get_target_curve,
)
from ..signal_processing import band_mean as _band_mean  # noqa: F401

# Documented long-term average speech spectrum (LTASS) reference values from
# evaluation/auto-eq-tone-layer-2026-10-report.json (~-6.0 dB/oct roll-off).
LTASS_BODY_PRESENCE_DB = 14.5
LTASS_SIBILANCE_PRESENCE_DB = -11.3
LTASS_TILT_DB_PER_OCTAVE = -6.0

_BUILTIN_TARGET_PRESETS = frozenset({"broadcast", "podcast", "streaming", "warm", "flat"})


def _adaptive_voice_offsets(
    freqs: Any,
    measured_db: Any,
) -> FloatBuffer:
    """Derive bounded identity-preserving target offsets from measured voice balance."""
    return as_f64_array(_native_adaptive_voice_offsets(freqs, measured_db))


def get_target_curve(
    freqs, target_preset="broadcast", measured_db=None, target_mode="adaptive"
):
    """
    Get target curve values at specified frequencies.

    Args:
        freqs: Frequency array (Hz)
        target_preset: Target curve name ('broadcast', 'podcast', 'streaming', 'warm', 'flat')
        target_mode: 'adaptive' applies a bounded reference-free tone layer
            (flat is neutral); 'static' uses the catalog curve exactly.

    Returns:
        target_db: Target dB values at each frequency
    """
    if target_preset not in TARGET_CURVES:
        raise ValueError(f"Unknown target preset: {target_preset}")
    mode = str(target_mode or "adaptive").strip().lower()
    if mode not in {"adaptive", "static"}:
        raise ValueError(f"Unknown target mode: {mode}")

    band_targets = (
        None
        if target_preset in _BUILTIN_TARGET_PRESETS
        else TARGET_CURVES[target_preset].band_targets
    )
    return as_f64_array(
        _native_get_target_curve(
            freqs,
            target_preset,
            measured_db=measured_db,
            target_mode=mode,
            band_targets=band_targets,
        )
    )
