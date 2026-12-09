"""Checking GitHub for a newer release."""

import time
import weakref
from typing import TYPE_CHECKING, Any

from ... import __version__, update_check

if TYPE_CHECKING:
    from ...config import AppConfig
    from ..shell_state import StatusState


class UpdatesMixin:
    """Starting an update check in the background or on request, and replaying a missed notice."""

    # The tests run these methods on stand-ins for the window, so ``self`` stays unannotated
    # and the mixin names what it reads from the window instead.
    if TYPE_CHECKING:
        config: AppConfig
        status_message: StatusState
        _quitting: bool
        _pending_update_release: update_check.ReleaseInfo | None
        _update_check_in_flight: bool

        def _save_preference(self, message: str) -> None: ...

    def _replay_pending_update_notice(self) -> None:
        pending_update = self.__dict__.get("_pending_update_release")
        if (
            pending_update is not None
            and getattr(self.__dict__.get("config"), "check_for_updates_enabled", True)
            and "status_message" in self.__dict__
        ):
            self._pending_update_release = None
            self.status_message.showMessage(
                f"Update available: AudioForge {pending_update.tag} (you have v{__version__}). "
                "Open Settings > Help > Check for updates to download.",
                12000,
            )

    def _on_auto_update_checks_toggled(self, enabled: bool) -> None:
        enabled_flag = bool(enabled)
        self.config.check_for_updates_enabled = enabled_flag
        if not enabled_flag:
            self._pending_update_release = None
        self._save_preference(
            "Automatic update checks enabled"
            if enabled_flag
            else "Automatic update checks disabled"
        )

    @staticmethod
    def _emit_update_check_result(
        window_ref: weakref.ReferenceType[Any],
        info: object,
        interactive: bool,
    ) -> None:
        window = window_ref()
        if window is None or getattr(window, "_quitting", True):
            return
        try:
            window._update_check_ready.emit(info, interactive)
        except RuntimeError:
            pass

    def _start_background_update_check(self) -> None:
        if self._quitting or self.__dict__.get("_update_check_in_flight", False):
            return
        if not getattr(self.config, "check_for_updates_enabled", True):
            return
        if not update_check.should_auto_check():
            return
        if time.monotonic() < float(self.__dict__.get("_update_check_retry_after", 0.0)):
            return
        if not update_check.should_check_now(
            getattr(self.config, "last_update_check_utc", "")
        ):
            return
        win_ref = weakref.ref(self)
        self._update_check_in_flight = True
        started = update_check.check_for_update_async(
            __version__,
            lambda info: self._emit_update_check_result(win_ref, info, False),
        )
        if not started:
            self._update_check_in_flight = False

    def _check_for_updates_interactive(self) -> None:
        if self.__dict__.get("_update_check_in_flight", False):
            self.status_message.showMessage("Already checking GitHub for updates...", 3000)
            return
        self._update_check_in_flight = True
        self.status_message.showMessage("Checking GitHub for a newer AudioForge release...", 4000)
        win_ref = weakref.ref(self)
        started = update_check.check_for_update_async(
            __version__,
            lambda info: self._emit_update_check_result(win_ref, info, True),
            force=True,
        )
        if not started:
            self._update_check_in_flight = False
