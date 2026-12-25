"""The processing mode (normal, bypass, raw): what is selected, what the engine runs, and how a change fails.

Nothing here touches Qt. Mode transition and status rules live in ``mic_eq_core``.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Protocol

from .. import mic_eq_core


class ModeChoice(Protocol):
    def currentData(self) -> object: ...
    def currentIndex(self) -> int: ...
    def findData(self, data: Any, /) -> int: ...
    def setCurrentIndex(self, index: int, /) -> None: ...
    def blockSignals(self, blocked: bool, /) -> object: ...


class ProcessingModeState:
    def __init__(
        self,
        processor: Any,
        choice: ModeChoice,
        *,
        hold_mute: Callable[[bool], None],
        show_status: Callable[[str, int], None],
        on_changed: Callable[[], None],
    ) -> None:
        self.processor = processor
        self._choice = choice
        self._hold_mute = hold_mute
        self._show_status = show_status
        self._on_changed = on_changed
        self.applied = "normal"

    def selected(self) -> str:
        """The mode the choice shows, or the last applied one if it shows none."""
        return str(mic_eq_core.normalize_processing_mode(self._choice.currentData(), self.applied))

    def select(self, mode: str, *, notify: bool = False) -> None:
        """Show ``mode`` and apply it; raises RuntimeError, leaving ``applied`` unchanged, if the engine refuses."""
        target, raw_enabled, bypass_enabled, status_text = mic_eq_core.processing_mode_transition(mode)
        index = self._choice.findData(target)
        if index >= 0 and self._choice.currentIndex() != index:
            self._choice.blockSignals(True)
            self._choice.setCurrentIndex(index)
            self._choice.blockSignals(False)

        try:
            if hasattr(self.processor, "set_raw_monitor_enabled"):
                self.processor.set_raw_monitor_enabled(raw_enabled)
            if hasattr(self.processor, "set_bypass"):
                self.processor.set_bypass(bypass_enabled)
        except Exception as error:
            message, _timeout = mic_eq_core.processing_mode_error_message(str(error), "refused")
            raise RuntimeError(message) from error
        self.applied = target

        if notify:
            self._show_status(status_text, 0)
        self._on_changed()

    def choose(self) -> bool:
        """Apply the mode the user picked; return False if it was refused."""
        previous = self.applied
        try:
            self.select(self.selected(), notify=True)
        except RuntimeError as error:
            try:
                self.select(previous)
            except RuntimeError:
                self._hold_mute(True)
                message, timeout = mic_eq_core.processing_mode_error_message(str(error), "mute_failed")
                self._show_status(message, timeout)
                return False
            message, timeout = mic_eq_core.processing_mode_error_message(str(error), "restored")
            self._show_status(message, timeout)
            return False
        self._hold_mute(False)
        return True
