"""Shared EQ response quality metrics (delegates to ``mic_eq_core``)."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

from ..mic_eq_core import (
    evaluate_eq_quality_native as _native_evaluate_eq_quality,
    max_boost_warning_severity as _native_max_boost_warning_severity,
    weighted_target_error_native as _native_weighted_target_error,
)
from .auto_eq_parts.constants import SAMPLE_RATE

MAX_BOOST_WARNING_DB = 10.5


def max_boost_warning_severity(max_boost_db: float) -> float:
    """Normalized [0, 1] severity for combined EQ boost above the warning threshold."""
    return float(_native_max_boost_warning_severity(float(max_boost_db)))


@dataclass(frozen=True, slots=True)
class EqInteractionWarning:
    """A localized EQ interaction warning."""

    kind: str
    frequency_hz: float
    severity: float
    message: str


@dataclass(frozen=True, slots=True)
class EqQualityMetrics:
    """Summary metrics for a combined 10-band EQ response."""

    max_boost_db: float
    max_cut_db: float
    ripple_db: float
    overlapping_adjacent_bands: int
    shelf_peak_stacking: int
    narrow_boost_risk: int
    warnings: tuple[EqInteractionWarning, ...]

    @property
    def risk_score(self) -> float:
        return (
            max(0.0, self.max_boost_db - 9.0) / 6.0
            + max(0.0, self.max_cut_db - 12.0) / 6.0
            + max(0.0, self.ripple_db - 10.0) / 8.0
            + self.overlapping_adjacent_bands * 0.4
            + self.shelf_peak_stacking * 0.45
            + self.narrow_boost_risk * 0.5
        )

    @property
    def safe_for_auto_eq(self) -> bool:
        """Whether the combined response stays inside the automatic bounds."""
        return (
            self.max_boost_db <= 6.0 + 1e-9
            and self.max_cut_db <= 6.0 + 1e-9
            and self.ripple_db <= 8.0 + 1e-9
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "max_boost_db": self.max_boost_db,
            "max_cut_db": self.max_cut_db,
            "ripple_db": self.ripple_db,
            "overlapping_adjacent_bands": self.overlapping_adjacent_bands,
            "shelf_peak_stacking": self.shelf_peak_stacking,
            "narrow_boost_risk": self.narrow_boost_risk,
            "risk_score": self.risk_score,
            "safe_for_auto_eq": self.safe_for_auto_eq,
            "warnings": [
                {
                    "kind": warning.kind,
                    "frequency_hz": warning.frequency_hz,
                    "severity": warning.severity,
                    "message": warning.message,
                }
                for warning in self.warnings
            ],
        }


def evaluate_eq_quality(
    freqs: Iterable[float],
    gains: Iterable[float],
    qs: Iterable[float],
    sample_rate: float = SAMPLE_RATE,
    *,
    filter_types: Iterable[str] | None = None,
    enabled: Iterable[bool] | None = None,
    slopes_db_per_octave: Iterable[int] | None = None,
) -> EqQualityMetrics:
    """Evaluate legacy or typed EQ interaction risks and response bounds."""
    raw = _native_evaluate_eq_quality(
        list(freqs),
        list(gains),
        list(qs),
        float(sample_rate),
        filter_types=None if filter_types is None else list(filter_types),
        enabled=None if enabled is None else list(enabled),
        slopes_db_per_octave=None
        if slopes_db_per_octave is None
        else list(slopes_db_per_octave),
    )
    warnings = tuple(
        EqInteractionWarning(
            kind=str(item["kind"]),
            frequency_hz=float(item["frequency_hz"]),
            severity=float(item["severity"]),
            message=str(item["message"]),
        )
        for item in raw["warnings"]
    )
    return EqQualityMetrics(
        max_boost_db=float(raw["max_boost_db"]),
        max_cut_db=float(raw["max_cut_db"]),
        ripple_db=float(raw["ripple_db"]),
        overlapping_adjacent_bands=int(raw["overlapping_adjacent_bands"]),
        shelf_peak_stacking=int(raw["shelf_peak_stacking"]),
        narrow_boost_risk=int(raw["narrow_boost_risk"]),
        warnings=warnings,
    )


def weighted_target_error(
    freqs: Any,
    measured_db: Any,
    target_db: Any,
    gains: Iterable[float],
    qs: Iterable[float],
    center_freqs: Iterable[float],
    weights: Any | None = None,
    *,
    sample_rate: float = SAMPLE_RATE,
) -> float:
    """Return weighted RMS target error after applying an EQ curve."""
    return float(
        _native_weighted_target_error(
            freqs,
            measured_db,
            target_db,
            list(gains),
            list(qs),
            list(center_freqs),
            weights,
            sample_rate=float(sample_rate),
        )
    )
