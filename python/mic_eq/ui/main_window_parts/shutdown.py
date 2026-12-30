"""Closing the window and what is saved and stopped on the way out."""
# The methods annotate ``self`` as the window that inherits them, which is not a supertype of the mixin.
# pyright: reportGeneralTypeIssues=false

from typing import TYPE_CHECKING

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QGuiApplication

from .. import dialogs
from .shared import ENGINE_CALL_WAIT_MS, SESSION_ENDING_PROPERTY, _close_compact_window, logger

if TYPE_CHECKING:
    from ..main_window import MainWindow


def _session_is_ending() -> bool:
    app = QGuiApplication.instance()
    return app is not None and bool(app.property(SESSION_ENDING_PROPERTY))


class ShutdownMixin:
    """The close decision, then saving the settings and stopping audio."""

    def handle_close(self: "MainWindow", event):
        """Close the window, or the error screen standing in for it."""
        # A Windows sign-out or shutdown waits on this close, so it never asks or refuses.
        session_ending = _session_is_ending()
        if not self._quitting and not session_ending:
            if (
                self._tray_icon is not None
                and self._tray_icon.isVisible()
                and self._close_to_tray_action is not None
                and self._close_to_tray_action.isChecked()
            ):
                choice = "tray"
            else:
                choice = self._quit_choice()
            if choice == "tray":
                self._hide_to_tray()
            if choice != "quit":
                event.ignore()
                return

        if not session_ending and not self.configuration.confirm_discard():
            self._quitting = False
            self._quit_dont_ask = False
            event.ignore()
            return
        self._quitting = True
        saved = self._shutdown()
        if not saved and not session_ending:
            dialogs.warning(
                self,
                "Settings Not Saved",
                "Audio processing has stopped, but window settings could not be saved.",
            )
        event.accept()
        app = QGuiApplication.instance()
        if app is not None and not QGuiApplication.quitOnLastWindowClosed():
            # The app quits by itself only with this window: the compact window and the tray stay
            # up while it is hidden. Not at once, so a renderer relaunch that fails can show it again.
            QTimer.singleShot(0, self._quit_after_close)

    def _quit_after_close(self: "MainWindow") -> None:
        app = QGuiApplication.instance()
        if app is not None and self._quitting and not self.isVisible():
            app.quit()

    def _shutdown(self: "MainWindow") -> bool:
        """Save the settings and stop audio; closeEvent and an app quit without a close share this."""
        eq_state = self.__dict__.get("eq_state")
        if eq_state is not None:
            eq_state.release_original()  # a held compare must not reach the saved settings
        if self._quit_dont_ask:
            self.config.confirm_quit_when_live = False
        watch = self.__dict__.get("virtual_microphone_watch")
        if watch is not None:
            watch.stop()
        poll_timer = self.__dict__.get("_platform_poll_timer")
        if poll_timer is not None:
            poll_timer.stop()
        platform_services = self.__dict__.get("platform_services")
        if platform_services is not None:
            try:
                platform_services.shutdown(QGuiApplication.instance())
            except Exception:
                logger.warning("Platform services shutdown failed", exc_info=True)
        verify_self_test = self.__dict__.get("verify_self_test")
        if verify_self_test is not None:
            try:
                verify_self_test.stop_playback()
            except Exception:
                logger.warning("Verify self-test playback stop failed", exc_info=True)
        apo_transport = self.__dict__.get("apo_transport")
        if apo_transport is not None:
            try:
                apo_transport.close()
            except Exception:
                logger.warning("Direct APO transport close failed", exc_info=True)
        _close_compact_window(self)
        return self.engine_session.shutdown(ENGINE_CALL_WAIT_MS, save=self._save_on_shutdown)

    def _save_on_shutdown(self: "MainWindow") -> bool:
        self._unregister_mute_hotkey()
        if self._tray_icon is not None:
            self._tray_icon.hide()
        # The client area, as setGeometry() restores it, and unaffected by maximizing.
        screen = self.__dict__.get("error_screen")
        normal = self._normal_geometry if screen is None else screen.normalGeometry()
        geometry = {
            "x": normal.x(),
            "y": normal.y(),
            "width": normal.width(),
            "height": normal.height(),
        }
        if self.windowState() & Qt.WindowState.WindowMaximized:
            geometry["maximized"] = True
        self.config.window_geometry = geometry
        return self._save_ui_state()
