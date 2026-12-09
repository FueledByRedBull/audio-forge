"""The global mute shortcut: registering it, choosing its key and mode, and what a press does."""
# The methods annotate ``self`` as the window that inherits them, which is not a supertype of the mixin.
# pyright: reportGeneralTypeIssues=false

from typing import TYPE_CHECKING

from ...config_parts.app_config import MUTE_HOTKEY_MODES
from ..desktop_integration import GlobalMuteHotkey
from .shared import (
    DEFAULT_MUTE_HOTKEY,
    HOLD_MUTE_REASON,
    HOLD_NEEDS_PORTAL,
    MUTE_HOTKEY_MODE_LABELS,
    _set_checked_quietly,
)

if TYPE_CHECKING:
    from ..main_window import MainWindow


class MuteHotkeyMixin:
    """The Settings switch, key field and mode menu of the global mute shortcut."""

    def _on_mute_hotkey_toggled(self: "MainWindow", checked: bool) -> None:
        configured_hotkey = self._mute_hotkey_key if checked else ""
        setattr(self.config, "mute_hotkey", configured_hotkey)
        if checked:
            registered = self._register_mute_hotkey(configured_hotkey)
        else:
            self._unregister_mute_hotkey()
            registered = True
        saved = self._save_config_safely()
        if checked and not registered:
            return
        message = (
            f"Global mute shortcut {'enabled' if checked else 'disabled'}"
        )
        if not saved:
            message += "; preference could not be saved"
        self.status_message.showMessage(message, 5000 if not saved else 3000)

    def _register_mute_hotkey(self: "MainWindow", shortcut: str) -> bool:
        self._unregister_mute_hotkey()
        error = self._try_mute_hotkey(shortcut)
        if error is not None:
            self._disable_mute_hotkey(error)
            return False
        self.mute_hotkey_field.set_error("")
        return True

    def _try_mute_hotkey(self: "MainWindow", shortcut: str) -> str | None:
        """Register ``shortcut`` in the saved mode; the error when the desktop refused it."""
        hold = self.config.mute_hotkey_mode == "hold"
        hotkey = GlobalMuteHotkey(
            shortcut, self._mute_hotkey_pressed, self._mute_hotkey_lost, self._mute_hotkey_availability,
            self._mute_hotkey_released if hold else None,
        )
        registered, error = hotkey.register()
        if not registered:
            return error or "the shortcut could not be registered"
        self._mute_hotkey = hotkey
        return None

    def _on_mute_hotkey_capture(self: "MainWindow", active: bool) -> None:
        """Let go of the key while a new one is recorded, so pressing the same keys reaches the page."""
        if active:
            self._unregister_mute_hotkey()
        elif self.config.mute_hotkey:
            self._register_mute_hotkey(self.config.mute_hotkey)

    def _choose_mute_hotkey(self: "MainWindow", shortcut: str) -> str:
        """Use ``shortcut`` from now on and switch the global shortcut on; the error to show if refused."""
        previous = self.config.mute_hotkey
        self._unregister_mute_hotkey()
        error = self._try_mute_hotkey(shortcut)
        if error is not None:
            message = f"{shortcut} is not available: {error}"
            restore_error = self._try_mute_hotkey(previous) if previous else None
            if restore_error is not None:
                self._disable_mute_hotkey(f"{previous} could not be registered again: {restore_error}")
                message += f"; {previous} could not be registered again, so the shortcut is off"
            self.status_message.showMessage(f"Global mute shortcut not changed: {message}", 8000)
            return message
        self.config.mute_hotkey = shortcut
        self._show_mute_hotkey_key(shortcut)
        action = self._mute_hotkey_action
        if action is not None and not action.isChecked():
            _set_checked_quietly(action, True)
        self._save_preference(f"Global mute shortcut set to {shortcut}")
        return ""

    def _show_mute_hotkey_key(self: "MainWindow", shortcut: str) -> None:
        """Make ``shortcut`` the key the switch turns on, in the menu and on the Settings row."""
        self._mute_hotkey_key = shortcut
        self.mute_hotkey_field.set_shortcut(shortcut)
        self._describe_mute_hotkey("")

    def _reset_mute_hotkey(self: "MainWindow") -> None:
        """Go back to the default key; the switch stays on or off as it was."""
        if self.config.mute_hotkey:
            self.mute_hotkey_field.set_error(self._choose_mute_hotkey(DEFAULT_MUTE_HOTKEY))
            return
        # Off, the key lives only here until the switch saves it.
        self._show_mute_hotkey_key(DEFAULT_MUTE_HOTKEY)
        self.mute_hotkey_field.set_error("")
        self.status_message.showMessage(
            f"Global mute shortcut set to {DEFAULT_MUTE_HOTKEY}; it is still off", 3000
        )

    def _set_mute_hotkey_mode(self: "MainWindow", mode: str) -> None:
        if mode not in MUTE_HOTKEY_MODES or mode == self.config.mute_hotkey_mode:
            return
        self.config.mute_hotkey_mode = mode
        self._mute_hotkey_mode_actions[mode].setChecked(True)
        if self.config.mute_hotkey:
            # A hotkey made for the other mode reports the wrong events.
            self._register_mute_hotkey(self.config.mute_hotkey)
        self._save_preference(f"Global mute shortcut: {MUTE_HOTKEY_MODE_LABELS[mode]}")

    def _mute_hotkey_pressed(self: "MainWindow") -> None:
        if self.config.mute_hotkey_mode == "hold":
            self.engine_session.hold_mute(HOLD_MUTE_REASON, True)
        else:
            self._toggle_mute_from_hotkey()

    def _mute_hotkey_released(self: "MainWindow") -> None:
        self.engine_session.hold_mute(HOLD_MUTE_REASON, False)

    def _mute_hotkey_lost(self: "MainWindow", error: str) -> None:
        """The desktop refused or dropped a shortcut that registered."""
        self._mute_hotkey = None
        self._disable_mute_hotkey(error)
        self._save_config_safely()

    def _mute_hotkey_availability(self: "MainWindow", reason: str) -> None:
        """The desktop cannot hold the shortcut now, or can again; the saved setting stays."""
        self._describe_mute_hotkey(reason)
        if reason:
            self.status_message.showMessage(f"Global mute shortcut unavailable: {reason}", 8000)

    def _describe_mute_hotkey(self: "MainWindow", unavailable: str) -> None:
        # Without the portal the desktop runs --toggle-mute, which cannot tell a press from a release.
        self.mute_hotkey_field.set_note(
            HOLD_NEEDS_PORTAL if unavailable and self.config.mute_hotkey_mode == "hold" else ""
        )
        action = self._mute_hotkey_action
        if action is None:
            return
        key = self._mute_hotkey_key
        action.setText(
            f"Global mute shortcut ({key}): unavailable"
            if unavailable
            else f"Enable global mute shortcut ({key})"
        )
        action.setToolTip(
            unavailable or "Mute the output from any application while AudioForge is running."
        )

    def _disable_mute_hotkey(self: "MainWindow", error: str | None) -> None:
        self.config.mute_hotkey = ""
        self.mute_hotkey_field.set_error(f"Not registered: {error}")
        self._describe_mute_hotkey("")
        if self._mute_hotkey_action is not None:
            _set_checked_quietly(self._mute_hotkey_action, False)
        self.status_message.showMessage(
            f"Global mute shortcut unavailable: {error}",
            8000,
        )

    def _unregister_mute_hotkey(self: "MainWindow") -> None:
        if self._mute_hotkey is None:
            return
        self._mute_hotkey.unregister()
        self._mute_hotkey = None
        self._describe_mute_hotkey("")

    def _toggle_mute_from_hotkey(self: "MainWindow") -> None:
        self.user_mute_checkbox_action.setChecked(not self.user_mute_checkbox_action.isChecked())
