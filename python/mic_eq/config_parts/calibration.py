"""Bounded, audio-free calibration evidence tied to its exact processing context."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any

from .shared import CURRENT_VERSION, _native_core

CALIBRATION_SCHEMA_VERSION = 2
CALIBRATION_COMPATIBILITY = "capture-eq-v1"


def calibration_fingerprint(value: object) -> str:
    return str(_native_core().calibration_fingerprint(value))


def calibration_settings_parts(
    settings: Mapping[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Split correction identity from settings that affect output verification."""
    correction, verification = _native_core().calibration_settings_parts(settings)
    return dict(correction), dict(verification)


@dataclass(frozen=True)
class CalibrationResult:
    scope: str
    context_hash: str
    settings_hash: str
    created_at: str
    target_curve: str
    verified_stages: tuple[str, ...]
    noise_reference_reliability: float = 0.0
    version: int = CALIBRATION_SCHEMA_VERSION
    app_version: str = CURRENT_VERSION
    correction_hash: str = field(kw_only=True)
    verification_hash: str = field(kw_only=True)
    compatibility: str = CALIBRATION_COMPATIBILITY

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_value(cls, value: object) -> CalibrationResult | None:
        normalized = _native_core().calibration_validate_result(value)
        if not isinstance(normalized, dict):
            return None
        return cls(
            scope=normalized["scope"],
            context_hash=normalized["context_hash"],
            settings_hash=normalized["settings_hash"],
            created_at=normalized["created_at"],
            target_curve=normalized["target_curve"],
            verified_stages=tuple(normalized["verified_stages"]),
            noise_reference_reliability=float(normalized["noise_reference_reliability"]),
            version=int(normalized["version"]),
            app_version=normalized["app_version"],
            correction_hash=normalized["correction_hash"],
            verification_hash=normalized["verification_hash"],
            compatibility=normalized["compatibility"],
        )

    @classmethod
    def capture(
        cls,
        scope: str,
        context: str,
        settings: dict[str, Any],
        target_curve: str,
        verified_stages: tuple[str, ...],
        reliability: float = 0.0,
        *,
        correction_settings: Mapping[str, Any] | None = None,
        verification_settings: Mapping[str, Any] | None = None,
    ) -> CalibrationResult:
        correction = settings if correction_settings is None else correction_settings
        verification = (
            settings if verification_settings is None else verification_settings
        )
        result = cls(
            scope=scope,
            context_hash=calibration_fingerprint(context),
            settings_hash=calibration_fingerprint(settings),
            created_at=datetime.now(timezone.utc).isoformat(),
            target_curve=target_curve,
            verified_stages=verified_stages,
            noise_reference_reliability=reliability,
            version=CALIBRATION_SCHEMA_VERSION,
            app_version=CURRENT_VERSION,
            correction_hash=calibration_fingerprint(correction),
            verification_hash=calibration_fingerprint(verification),
            compatibility=CALIBRATION_COMPATIBILITY,
        )
        if cls.from_value(result.to_dict()) is None:
            raise ValueError("Invalid calibration evidence")
        return result

    def matches_capture(self, context: str | None) -> bool:
        return (
            bool(context)
            and self.context_hash == calibration_fingerprint(context)
            and self.compatibility == CALIBRATION_COMPATIBILITY
        )

    def matches_correction(self, settings: Mapping[str, Any]) -> bool:
        return self.correction_hash == calibration_fingerprint(settings)

    def matches_verification(self, settings: Mapping[str, Any]) -> bool:
        return (
            bool(self.verified_stages)
            and self.compatibility == CALIBRATION_COMPATIBILITY
            and self.verification_hash == calibration_fingerprint(settings)
        )

    def matches_capture_and_correction(
        self,
        context: str | None,
        correction_settings: Mapping[str, Any],
    ) -> bool:
        return self.matches_capture(context) and self.matches_correction(
            correction_settings
        )


def parse_calibration_results(value: object) -> list[CalibrationResult]:
    parsed = _native_core().calibration_parse_results(value)
    return [
        result
        for item in parsed
        if (result := CalibrationResult.from_value(item)) is not None
    ]
