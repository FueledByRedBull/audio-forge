"""Bounded, transactional history for immutable processing snapshots."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

from .. import mic_eq_core
from ..config import Preset


DEFAULT_HISTORY_LIMIT = int(mic_eq_core.DEFAULT_HISTORY_LIMIT)


@dataclass(frozen=True, slots=True)
class ConfigurationSnapshot:
    """One canonical, immutable, validated preset payload."""

    payload_json: str
    label: str
    source: str
    noise_reference_reliability: float = 0.0
    calibration_context_key: str | None = None
    processing_mode: str | None = None
    # The preset the window showed with this sound. The entries of one load share it, so a later
    # save shows through all of them; a different load is a different record.
    preset_record: dict[str, Any] | None = field(default=None, compare=False, repr=False)
    # Monotonic seconds when the entry was taken; only the age shown beside Undo reads it.
    taken_at: float = field(default=0.0, compare=False, repr=False)

    def __post_init__(self) -> None:
        mic_eq_core.validate_snapshot_processing_mode(self.processing_mode)

    @classmethod
    def from_preset(
        cls,
        preset: Preset,
        *,
        label: str,
        source: str,
        noise_reference_reliability: float = 0.0,
        calibration_context_key: str | None = None,
        processing_mode: str | None = None,
        preset_record: dict[str, Any] | None = None,
        taken_at: float = 0.0,
    ) -> "ConfigurationSnapshot":
        if not 0.0 <= noise_reference_reliability <= 1.0:
            raise ValueError("noise-reference reliability must be finite and between 0 and 1")
        canonical = Preset.from_dict(preset.to_dict()).to_dict()
        payload_json = json.dumps(
            canonical,
            allow_nan=False,
            ensure_ascii=True,
            separators=(",", ":"),
            sort_keys=True,
        )
        return cls(
            payload_json,
            str(label),
            str(source),
            noise_reference_reliability,
            calibration_context_key,
            processing_mode,
            preset_record,
            taken_at,
        )

    def payload(self) -> dict[str, Any]:
        parsed = json.loads(self.payload_json)
        if not isinstance(parsed, dict):
            raise ValueError("configuration snapshot root must be an object")
        return parsed

    def to_preset(self) -> Preset:
        if not 0.0 <= self.noise_reference_reliability <= 1.0:
            raise ValueError("noise-reference reliability must be finite and between 0 and 1")
        return Preset.from_dict(self.payload())


class BoundedConfigurationHistory:
    """A bounded history whose cursor moves only after successful restore."""

    def __init__(self, limit: int = DEFAULT_HISTORY_LIMIT) -> None:
        self._core = mic_eq_core.ConfigurationHistoryCore(limit)

    @property
    def limit(self) -> int:
        return int(self._core.limit)

    @property
    def size(self) -> int:
        return int(self._core.size)

    @property
    def cursor(self) -> int:
        return int(self._core.cursor)

    @property
    def revision(self) -> int:
        return int(self._core.revision)

    @property
    def current(self) -> ConfigurationSnapshot | None:
        return self._core.current

    @property
    def previous(self) -> ConfigurationSnapshot | None:
        return self._core.previous

    @property
    def can_undo(self) -> bool:
        return bool(self._core.can_undo)

    @property
    def can_redo(self) -> bool:
        return bool(self._core.can_redo)

    @property
    def undo_label(self) -> str | None:
        return self._core.undo_label

    @property
    def redo_label(self) -> str | None:
        return self._core.redo_label

    def steps_to(self, matches: Callable[[ConfigurationSnapshot], bool]) -> int | None:
        """Undo or redo steps from the cursor to the nearest entry that ``matches``; None when none does."""
        return self._core.steps_to(matches)

    def initialize(self, snapshot: ConfigurationSnapshot) -> None:
        snapshot.to_preset()
        self._core.initialize(
            snapshot,
            snapshot.payload_json,
            snapshot.label,
            processing_mode=snapshot.processing_mode,
            calibration_context_key=snapshot.calibration_context_key,
            noise_reference_reliability=snapshot.noise_reference_reliability,
            preset_record=snapshot.preset_record,
        )

    def record(self, snapshot: ConfigurationSnapshot) -> bool:
        snapshot.to_preset()
        return bool(
            self._core.record(
                snapshot,
                snapshot.payload_json,
                snapshot.label,
                processing_mode=snapshot.processing_mode,
                calibration_context_key=snapshot.calibration_context_key,
                noise_reference_reliability=snapshot.noise_reference_reliability,
                preset_record=snapshot.preset_record,
            )
        )

    def undo(
        self,
        restore: Callable[[ConfigurationSnapshot], None],
    ) -> ConfigurationSnapshot | None:
        return self._core.undo(restore)

    def redo(
        self,
        restore: Callable[[ConfigurationSnapshot], None],
    ) -> ConfigurationSnapshot | None:
        return self._core.redo(restore)


def changed_configuration_paths(
    previous: Mapping[str, Any],
    current: Mapping[str, Any],
) -> set[str]:
    """Return changed preset value paths, excluding metadata/provenance."""
    return set(mic_eq_core.changed_configuration_paths(previous, current))


def explicit_provenance_after_edit(
    previous: ConfigurationSnapshot,
    current_preset: Preset,
) -> dict[str, str]:
    """Preserve old provenance and mark only changed value paths explicit."""
    previous_payload = previous.payload()
    current_payload = current_preset.to_dict()
    from ..config_parts.presets import _preset_value_paths

    valid_paths = _preset_value_paths(current_payload)
    return dict(
        mic_eq_core.explicit_provenance_after_edit(
            previous_payload, current_payload, valid_paths
        )
    )


__all__ = [
    "BoundedConfigurationHistory",
    "ConfigurationSnapshot",
    "changed_configuration_paths",
    "explicit_provenance_after_edit",
]
