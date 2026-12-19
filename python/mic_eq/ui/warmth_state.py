"""Warmth settings and native writes, independent of the view."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict

from PySide6.QtCore import QObject

from ..config import WarmthSettings
from .control_specs import CONTROL_RANGES
from .stage_state import RateLimitedStageState, validated_settings


WARMTH_RANGES = CONTROL_RANGES["warmth"]


class WarmthState(RateLimitedStageState[dict]):
    """Keep exact requested values independently of the view's formatting.

    Interactive changes are visible immediately and coalesced for native writes.
    Only successful writes produce history entries; a rejected write restores the
    last applied values and reports its error to both the caller and the view.
    """

    _stage_name = "Warmth"

    def __init__(
        self,
        processor,
        parent: QObject | None = None,
        *,
        stop_audio: Callable[[], object] | None = None,
    ):
        super().__init__(processor, asdict(WarmthSettings()), parent, stop_audio=stop_audio)

    def get_settings(self) -> dict:
        """Return the latest desired values, including any queued edit."""
        return self._settings.copy()

    def get_applied_settings(self) -> dict:
        """Return the last complete settings accepted by the processor."""
        return self._applied_settings.copy()

    def control_enabled(self, name: str) -> bool:
        return name in self._settings

    def _validated(self, settings: dict) -> dict:
        return validated_settings(
            self._settings, settings, section="warmth", noun="warmth",
            booleans={"enabled"}, ranges=WARMTH_RANGES,
        )

    def set_value(self, name: str, value: object) -> None:
        """Apply one interactive edit without rounding other stored values."""
        candidate = self._validated({name: value})
        if candidate == self._settings:
            return
        self._queue(candidate, label="Warmth edit")

    def set_settings(self, settings: dict) -> None:
        """Apply a preset inline, superseding any queued interactive write."""
        candidate = self._validated(settings)
        self._apply_inline(candidate)

    def _write(self, settings: dict) -> None:
        apply_all = getattr(self.processor, "apply_warmth_settings", None)
        if callable(apply_all):
            apply_all(settings)
            return
        self.processor.set_warmth_drive_db(settings["drive_db"])
        self.processor.set_warmth_character(settings["character"])
        self.processor.set_warmth_mix(settings["mix"])
        self.processor.set_warmth_enabled(settings["enabled"])
