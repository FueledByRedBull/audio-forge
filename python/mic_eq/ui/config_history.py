"""Bounded, transactional history for immutable processing snapshots."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

from ..config import Preset


DEFAULT_HISTORY_LIMIT = 50
_CONFIGURATION_ROOTS = frozenset(
    {
        "gate",
        "eq",
        "rnnoise",
        "deesser",
        "compressor",
        "warmth",
        "limiter",
        "bypass",
    }
)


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
        if self.processing_mode not in {None, "normal", "bypass", "raw"}:
            raise ValueError("processing mode must be normal, bypass, or raw")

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
        preset = Preset.from_dict(preset.to_dict())
        payload_json = json.dumps(
            preset.to_dict(),
            allow_nan=False,
            ensure_ascii=True,
            separators=(",", ":"),
            sort_keys=True,
        )
        snapshot = cls(
            payload_json, str(label), str(source),
            noise_reference_reliability, calibration_context_key, processing_mode, preset_record,
            taken_at,
        )
        snapshot.to_preset()
        return snapshot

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
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 2:
            raise ValueError("history limit must be an integer of at least two")
        self._limit = limit
        self._entries: list[ConfigurationSnapshot] = []
        self._cursor = -1
        # Moves whenever the entries or the cursor do, so a reading of the history can be reused.
        self._revision = 0
        # The live (route key, noise-reference reliability) as of the last commit or restore.
        # A route change moves it without being an edit, so it is kept apart from the entries.
        self._observed: tuple[str | None, float] = (None, 0.0)

    @property
    def limit(self) -> int:
        return self._limit

    @property
    def size(self) -> int:
        return len(self._entries)

    @property
    def cursor(self) -> int:
        return self._cursor

    @property
    def revision(self) -> int:
        return self._revision

    @property
    def current(self) -> ConfigurationSnapshot | None:
        if not 0 <= self._cursor < len(self._entries):
            return None
        return self._entries[self._cursor]

    @property
    def previous(self) -> ConfigurationSnapshot | None:
        return self._entries[self._cursor - 1] if self.can_undo else None

    @property
    def can_undo(self) -> bool:
        return self._cursor > 0

    @property
    def can_redo(self) -> bool:
        return 0 <= self._cursor < len(self._entries) - 1

    @property
    def undo_label(self) -> str | None:
        return self.current.label if self.can_undo and self.current else None

    @property
    def redo_label(self) -> str | None:
        if not self.can_redo:
            return None
        return self._entries[self._cursor + 1].label

    def steps_to(self, matches: Callable[[ConfigurationSnapshot], bool]) -> int | None:
        """Undo or redo steps from the cursor to the nearest entry that ``matches``; None when none does."""
        for distance in range(len(self._entries)):
            for index in (self._cursor - distance, self._cursor + distance):
                if 0 <= index < len(self._entries) and matches(self._entries[index]):
                    return distance
        return None

    def initialize(self, snapshot: ConfigurationSnapshot) -> None:
        snapshot.to_preset()
        self._entries = [snapshot]
        self._cursor = 0
        self._revision += 1
        self._observe(snapshot)

    def record(self, snapshot: ConfigurationSnapshot) -> bool:
        snapshot.to_preset()
        current = self.current
        # A route change is context, not an edit: it alters the key and clears or returns the live
        # reliability with the configuration untouched, and recording it would put a phantom entry
        # on top of the history for every undo press to step over. So the commit is judged against
        # the last state observed, not the last entry. Restore trusts a reliability only under a
        # matching key, so an entry kept under an old key never carries calibration to a new route.
        # A route that cannot be identified (a device briefly gone) has no key and counts like any.
        if current is not None and (
            current.payload_json == snapshot.payload_json
            and current.processing_mode == snapshot.processing_mode
            and current.preset_record is snapshot.preset_record
        ):
            key, reliability = self._observed
            if snapshot.calibration_context_key != key:
                self._observe(snapshot)
                return False
            if snapshot.noise_reference_reliability == reliability:
                self._observe(snapshot)
                return False
        if self._cursor < len(self._entries) - 1:
            del self._entries[self._cursor + 1 :]
        self._entries.append(snapshot)
        self._cursor = len(self._entries) - 1
        self._revision += 1
        self._observe(snapshot)
        overflow = len(self._entries) - self._limit
        if overflow > 0:
            del self._entries[:overflow]
            self._cursor -= overflow
        return True

    def undo(
        self,
        restore: Callable[[ConfigurationSnapshot], None],
    ) -> ConfigurationSnapshot | None:
        if not self.can_undo:
            return None
        target_index = self._cursor - 1
        target = self._entries[target_index]
        target.to_preset()
        restore(target)
        self._cursor = target_index
        self._revision += 1
        self._observe_restored(target)
        return target

    def redo(
        self,
        restore: Callable[[ConfigurationSnapshot], None],
    ) -> ConfigurationSnapshot | None:
        if not self.can_redo:
            return None
        target_index = self._cursor + 1
        target = self._entries[target_index]
        target.to_preset()
        restore(target)
        self._cursor = target_index
        self._revision += 1
        self._observe_restored(target)
        return target

    def _observe(self, snapshot: ConfigurationSnapshot) -> None:
        self._observed = (snapshot.calibration_context_key, snapshot.noise_reference_reliability)

    def _observe_restored(self, target: ConfigurationSnapshot) -> None:
        """A restore leaves the route alone and brings back a reliability only on its own route."""
        key = self._observed[0]
        trusted = key is not None and target.calibration_context_key == key
        self._observed = (key, target.noise_reference_reliability if trusted else 0.0)


def changed_configuration_paths(
    previous: Mapping[str, Any],
    current: Mapping[str, Any],
) -> set[str]:
    """Return changed preset value paths, excluding metadata/provenance."""

    changed: set[str] = set()

    def visit(before: object, after: object, path: str) -> None:
        if before is None and isinstance(after, Mapping):
            before = {}
        if after is None and isinstance(before, Mapping):
            after = {}
        if before is None and isinstance(after, list):
            before = []
        if after is None and isinstance(before, list):
            after = []
        if isinstance(before, Mapping) and isinstance(after, Mapping):
            for key in sorted(set(before) | set(after)):
                child = f"{path}.{key}" if path else str(key)
                visit(before.get(key), after.get(key), child)
            return
        if isinstance(before, list) and isinstance(after, list):
            for index in range(max(len(before), len(after))):
                child = f"{path}.{index}"
                left = before[index] if index < len(before) else None
                right = after[index] if index < len(after) else None
                visit(left, right, child)
            return
        if before != after:
            changed.add(path)

    for root in sorted(_CONFIGURATION_ROOTS):
        visit(previous.get(root), current.get(root), root)
    return changed


def explicit_provenance_after_edit(
    previous: ConfigurationSnapshot,
    current_preset: Preset,
) -> dict[str, str]:
    """Preserve old provenance and mark only changed value paths explicit."""

    previous_payload = previous.payload()
    current_payload = current_preset.to_dict()
    provenance_raw = previous_payload.get("value_provenance", {})
    if not isinstance(provenance_raw, dict):
        raise ValueError("snapshot value_provenance must be an object")
    from ..config_parts.presets import _preset_value_paths

    valid_paths = _preset_value_paths(current_payload)
    provenance = {str(key): str(value) for key, value in provenance_raw.items()
                  if key in valid_paths}
    for path in changed_configuration_paths(previous_payload, current_payload):
        if path in valid_paths:
            provenance[path] = "explicit"
    return provenance


__all__ = [
    "BoundedConfigurationHistory",
    "ConfigurationSnapshot",
    "changed_configuration_paths",
    "explicit_provenance_after_edit",
]
