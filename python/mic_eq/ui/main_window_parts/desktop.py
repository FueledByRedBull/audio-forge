"""The tray icon, the compact window and quitting from either."""
# The methods annotate ``self`` as the window that inherits them, which is not a supertype of the mixin.
# pyright: reportGeneralTypeIssues=false

import os
import sys
from typing import TYPE_CHECKING

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QAction, QGuiApplication, QIcon

from .. import dialogs
from ..desktop_integration import activate_window, send_ipc_command, show_in_state
from ..engine_session import QuitChoice
from ..quick_scene import open_dialogs
from ..theme import muted_icon
from ..tray import QSystemTrayIcon, TrayIcon, tray_available
from .shared import (
    SESSION_ENDING_PROPERTY,
    TRAY_HOST_RETRIES,
    TRAY_HOST_SERVICE,
    _close_compact_window,
    _set_checked_quietly,
    logger,
)

if TYPE_CHECKING:
    from ..main_window import MainWindow


_NATIVE_TRAY_READY_TIMEOUT_S = 1.2


def _release_surface_resources(window: "MainWindow") -> None:
    """Release Qt Quick scene-graph/GPU resources while hidden in the tray."""
    surface_fn = getattr(window, "surface", None)
    if not callable(surface_fn):
        return
    try:
        surface = surface_fn()
    except Exception:
        logger.debug("Could not access window surface for resource release", exc_info=True)
        return
    release = getattr(surface, "releaseResources", None)
    if callable(release):
        try:
            release()
        except Exception:
            logger.debug("Could not release QML scene-graph resources", exc_info=True)


def _end_session_query() -> None:
    app = QGuiApplication.instance()
    if app is not None:
        app.setProperty(SESSION_ENDING_PROPERTY, False)


class DesktopIntegrationMixin:
    """Tray setup and its commands, the compact window, and the quit question."""

    def _setup_desktop_integration(self: "MainWindow", *, tray_only: bool = False) -> None:
        """Create the optional tray icon and register the configured hotkey."""
        app = QGuiApplication.instance()
        if app is not None and not tray_only:
            app.aboutToQuit.connect(self._on_about_to_quit)
            if isinstance(app, QGuiApplication):
                # Direct, so the flags are set before Qt closes the windows for a Windows
                # sign-out or shutdown; that close asks nothing, hides nothing and never refuses.
                app.commitDataRequest.connect(
                    self._on_commit_data, Qt.ConnectionType.DirectConnection
                )

        configured_hotkey = str(getattr(self.config, "mute_hotkey", "") or "")
        if configured_hotkey and not tray_only:
            self._register_mute_hotkey(configured_hotkey)
        if not tray_available():
            if self._close_to_tray_action is not None:
                self._close_to_tray_action.setEnabled(False)
                _set_checked_quietly(self._close_to_tray_action, False)
            self._watch_for_tray_host()
            return

        if self._close_to_tray_action is not None:
            self._close_to_tray_action.setEnabled(True)
            _set_checked_quietly(self._close_to_tray_action, bool(self.config.close_to_tray))

        icon = self.icon()
        if icon.isNull() and isinstance(app, QGuiApplication):
            icon = app.windowIcon()
        if icon.isNull():
            icon = QIcon.fromTheme("audio-card")
        self._tray_icons = (icon, muted_icon(icon))

        show_action = QAction("Show AudioForge", self)
        show_action.triggered.connect(self._show_from_tray)
        self._tray_mute_action = QAction("Mute Output", self)
        self._tray_mute_action.setCheckable(True)
        self._tray_mute_action.setChecked(self.engine_session.view.user_muted)
        self._tray_mute_action.toggled.connect(self._on_tray_mute_toggled)
        quit_action = QAction("Quit AudioForge", self)
        quit_action.triggered.connect(self._quit_from_tray)
        entries: list[QAction | None] = [
            show_action, self.compact_window_action, self._tray_mute_action, None,
        ]
        if self._close_to_tray_action is not None:
            entries.append(self._close_to_tray_action)
        entries += [None, quit_action]
        self._tray_icon = TrayIcon(icon, self, entries)
        self._tray_icon.setToolTip("AudioForge microphone processor")
        self._tray_icon.activated.connect(self._on_tray_activated)
        self._tray_icon.show()
        self._update_session_summary()

    def _watch_for_tray_host(self: "MainWindow") -> None:
        """Set the tray up once a panel that started after the app offers one."""
        if sys.platform != "linux" or self._tray_host_watcher is not None:
            return
        from PySide6.QtDBus import QDBusConnection, QDBusServiceWatcher

        watcher = QDBusServiceWatcher(
            TRAY_HOST_SERVICE,
            QDBusConnection.sessionBus(),
            QDBusServiceWatcher.WatchModeFlag.WatchForRegistration,
            self,
        )
        watcher.serviceRegistered.connect(self._on_tray_host_registered)
        self._tray_host_watcher = watcher

    def _on_tray_host_registered(self: "MainWindow", _service: str = "") -> None:
        if self._tray_icon is not None or self.engine_session.closed:
            return
        self._setup_desktop_integration(tray_only=True)
        # A panel registers the watcher before its own host, which Qt also waits for.
        if self._tray_icon is None and self._tray_host_retries < TRAY_HOST_RETRIES:
            self._tray_host_retries += 1
            QTimer.singleShot(1000, self._on_tray_host_registered)

    def _on_commit_data(self: "MainWindow") -> None:
        app = QGuiApplication.instance()
        if app is not None:
            app.setProperty(SESSION_ENDING_PROPERTY, True)
        # Qt does not say when another program refuses the sign-out; the query is over when this
        # call returns to the event loop, and a closeEvent in it has run by then.
        QTimer.singleShot(0, _end_session_query)

    def _on_about_to_quit(self: "MainWindow") -> None:
        """Shut down a window Qt never closed: hidden in the tray, or the app quit without it."""
        self._quitting = True
        if not self.engine_session.closed:
            self._shutdown()

    def _show_from_tray(self: "MainWindow") -> None:
        compact = self.compact_window
        if compact is not None and compact.isVisible():
            self._expand_compact_window()
        else:
            activate_window(self)

    def _open_compact_window(self: "MainWindow") -> None:
        """Show the compact window in place of this one; closing it puts this one back as it was."""
        compact = self.compact_window
        if compact is None:
            from ..compact_window import CompactWindow, CompactWindowLoadError

            bridge = self.__dict__.get("quick_bridge")  # absent while the error screen shows
            if bridge is None:
                self.status_message.showMessage("The compact window needs the main view, which is not running", 5000)
                return
            try:
                compact = CompactWindow(bridge)
            except CompactWindowLoadError:
                logger.exception("Compact window could not be shown")
                self.status_message.showMessage("The compact window could not be shown", 5000)
                return
            compact.setIcon(self.icon())
            compact.shownChanged.connect(self._sync_meter_timer)
            compact.expandRequested.connect(self._expand_compact_window)
            compact.closed.connect(self._on_compact_window_closed)
            # Top-level, so nothing else ties it to this window's lifetime.
            self.destroyed.connect(compact.deleteLater)
            self.compact_window = compact
        if not compact.isVisible():
            self._compact_return_state = self.windowState() if self.isVisible() else None
        activate_window(compact)
        # Plainly hidden, not to the tray: the app is on screen, so no tray notice.
        self.hide()

    def _expand_compact_window(self: "MainWindow") -> None:
        self._compact_return_state = self.windowState() & ~Qt.WindowState.WindowMinimized
        if self.compact_window is not None:
            self.compact_window.close()

    def _on_compact_window_closed(self: "MainWindow") -> None:
        state, self._compact_return_state = self._compact_return_state, None
        if self._quitting:
            return
        if state is None:
            # Back to the tray it came from; without one, nothing would be left on screen.
            if self._tray_icon is not None and self._tray_icon.isVisible():
                return
            state = Qt.WindowState.WindowNoState
        self.setWindowState(state)
        show_in_state(self, state)
        if not state & Qt.WindowState.WindowMinimized:
            self.raise_()
            self.requestActivate()

    def close_compact_window(self: "MainWindow") -> None:
        """Close the compact window for good: the scene it shows is being dropped.

        This window shows again in its place, so what replaces the scene is seen.
        """
        compact = self.compact_window
        if compact is not None and compact.isVisible():
            self._compact_return_state = self.windowState() & ~Qt.WindowState.WindowMinimized
        _close_compact_window(self)

    def _on_tray_activated(self: "MainWindow", reason: QSystemTrayIcon.ActivationReason) -> None:
        if reason in (
            QSystemTrayIcon.ActivationReason.Trigger,
            QSystemTrayIcon.ActivationReason.DoubleClick,
        ):
            self._show_from_tray()

    def _on_tray_mute_toggled(self: "MainWindow", checked: bool) -> None:
        if self.user_mute_checkbox_action.isChecked() != bool(checked):
            self.user_mute_checkbox_action.setChecked(bool(checked))

    def _on_close_to_tray_toggled(self: "MainWindow", checked: bool) -> None:
        self.config.close_to_tray = bool(checked)
        self._save_preference("Close-to-tray enabled" if checked else "Close-to-tray disabled")

    def _on_confirm_quit_toggled(self: "MainWindow", checked: bool) -> None:
        self.config.confirm_quit_when_live = bool(checked)
        if not self._save_config_safely():
            self.status_message.showMessage("Preference could not be saved", 5000)

    def _quit_from_tray(self: "MainWindow") -> None:
        # An open setup dialog holds provisional settings and puts the old ones back when it
        # is rejected; do that before the unsaved-changes prompt can offer to save them.
        # A message box on top of the setup dialog is closed first, then the dialog under it.
        dialogs.close_all()
        for dialog in reversed(open_dialogs()):
            dialog.reject()
        choice = self._quit_choice()
        if choice == "tray":
            self._hide_to_tray()
            return
        if choice == "cancel":
            return
        self._quitting = True
        if self.close():
            app = QGuiApplication.instance()
            if app is not None:
                app.quit()

    def _quit_choice(self: "MainWindow") -> str:
        """Ask before a quit stops live audio: "quit", "tray" (hide, keep running) or "cancel"."""
        close_to_tray = (
            self._close_to_tray_action is not None and self._close_to_tray_action.isChecked()
        )
        return self.engine_session.quit_choice(
            self._ask_to_quit, confirm=not close_to_tray and self.config.confirm_quit_when_live
        )

    def _ask_to_quit(self: "MainWindow") -> QuitChoice:
        tray = self._tray_icon is not None and self._tray_icon.isVisible()
        box = dialogs.MessageDialog(
            self,
            "Stop Audio and Quit?",
            "AudioForge is processing audio. Quitting stops it.",
            ("Quit", "Keep Running in Tray", "Cancel") if tray else ("Quit", "Cancel"),
            default="Cancel",
            escape="Cancel",
            check="Don't ask again",
        )
        clicked = box.exec()
        if clicked == "Quit":
            # closeEvent applies it once the quit goes ahead, and saves the config on the way out.
            self._quit_dont_ask = box.checked
            return "quit"
        # A box closed without a button answers Cancel.
        return "tray" if clicked == "Keep Running in Tray" else "cancel"

    def _hide_to_tray(self: "MainWindow") -> None:
        assert self._tray_icon is not None
        apo = self.__dict__.get("apo_transport")
        config = self.__dict__.get("config")
        transport = str(getattr(config, "processing_transport", "virtual_cable"))
        apo_alive = False
        if apo is not None and callable(getattr(apo, "is_alive", None)):
            try:
                apo_alive = bool(apo.is_alive())
            except Exception:
                logger.warning("Could not query Direct APO status before tray exit", exc_info=True)
        resident_tray_host = bool(self.__dict__.get("_resident_tray_host", False))
        if (
            resident_tray_host
            and not self.__dict__.get("_quitting", False)
            and not os.environ.get("AUDIOFORGE_SMOKE_TEST")
        ):
            try:
                send_ipc_command("window-closing")
            except Exception:
                logger.debug("Could not notify native tray of window close", exc_info=True)
            self._quitting = True
            self._shutdown()
            app = QGuiApplication.instance()
            if app is not None:
                app.quit()
            return
        if (
            apo is not None
            and transport == "direct_apo"
            and apo_alive
            and not self.__dict__.get("_quitting", False)
            and not os.environ.get("AUDIOFORGE_SMOKE_TEST")
            and callable(getattr(apo, "launch_native_tray", None))
        ):
            saved_hotkey = str(getattr(config, "mute_hotkey", "") or "")
            unregister_hotkey = getattr(self, "_unregister_mute_hotkey", None)
            global_hotkey = self.__dict__.get("_mute_hotkey") or self.__dict__.get(
                "_global_mute_hotkey"
            )
            did_unregister_hotkey = False
            if callable(unregister_hotkey):
                try:
                    unregister_hotkey()
                    did_unregister_hotkey = True
                except Exception:
                    logger.warning(
                        "Could not unregister global mute hotkey before launching native tray",
                        exc_info=True,
                    )
            elif global_hotkey is not None and callable(
                getattr(global_hotkey, "unregister", None)
            ):
                try:
                    global_hotkey.unregister()
                    did_unregister_hotkey = True
                except Exception:
                    logger.warning(
                        "Could not unregister global mute hotkey before launching native tray",
                        exc_info=True,
                    )
            si = self.__dict__.get("single_instance")
            if si is not None and callable(getattr(si, "close", None)):
                try:
                    si.close()
                except Exception:
                    logger.warning(
                        "Could not release single-instance lock before launching native tray",
                        exc_info=True,
                    )
            try:
                result = apo.launch_native_tray(
                    hotkey=saved_hotkey,
                    hotkey_mode=str(getattr(config, "mute_hotkey_mode", "toggle") or "toggle"),
                    lock_mutes=bool(getattr(config, "power_release_on_lock", False)),
                    wait_ready_timeout_s=_NATIVE_TRAY_READY_TIMEOUT_S,
                )
            except Exception:
                logger.warning("Could not launch native tray helper", exc_info=True)
                result = None
            launched = bool(
                result is not None
                and (
                    getattr(result, "ok", False)
                    if hasattr(result, "ok")
                    else getattr(result, "success", False)
                )
            )
            if launched:
                self._quitting = True
                self._shutdown()
                app = QGuiApplication.instance()
                if app is not None:
                    app.quit()
                return
            if si is not None and callable(getattr(si, "acquire", None)):
                try:
                    si.acquire(activate_existing=False)
                except Exception:
                    logger.warning(
                        "Could not re-acquire single-instance lock after tray launch failed",
                        exc_info=True,
                    )
            if did_unregister_hotkey and saved_hotkey:
                register_hotkey = getattr(self, "_register_mute_hotkey", None)
                if callable(register_hotkey):
                    try:
                        register_hotkey(saved_hotkey)
                    except Exception:
                        logger.warning(
                            "Could not re-register global mute hotkey after tray launch failed",
                            exc_info=True,
                        )
                elif global_hotkey is not None and callable(
                    getattr(global_hotkey, "register", None)
                ):
                    try:
                        global_hotkey.register()
                    except Exception:
                        logger.warning(
                            "Could not re-register global mute hotkey after tray launch failed",
                            exc_info=True,
                        )
        if not self.__dict__.get("_hidden_to_tray"):
            self._tray_icon.showMessage(
                "AudioForge is running in the background",
                "Audio continues while the window is closed. "
                "Use the tray icon to show the window or Quit AudioForge.",
                QSystemTrayIcon.MessageIcon.Information,
                8000,
            )
        self._hidden_to_tray = True
        self.hide()
        _release_surface_resources(self)
        self.status_message.showMessage(
            "AudioForge is still running in the tray; use Quit AudioForge to exit",
            5000,
        )
