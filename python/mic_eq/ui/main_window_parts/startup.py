"""What the window does as it opens: login startup, start-on-open and restoring the saved settings."""
# The methods annotate ``self`` as the window that inherits them, which is not a supertype of the mixin.
# pyright: reportGeneralTypeIssues=false

import os
import sys
import time
from typing import TYPE_CHECKING

from PySide6.QtGui import QGuiApplication

from ...config import coerce_device_identity
from .. import login_startup
from ..device_selection import records_own_microphone
from ..processing_configuration import LoadStatus
from ..tray import QSystemTrayIcon
from .shared import SAVED_ROUTE_NO_MICROPHONE, _set_checked_quietly, logger

if TYPE_CHECKING:
    from ..main_window import MainWindow


class StartupMixin:
    """The login shortcut, the saved route a launch starts, and the restore from config."""

    def _refresh_login_startup_action(self: "MainWindow") -> None:
        packaged = sys.platform in {"win32", "linux"} and bool(getattr(sys, "frozen", False))
        state = (
            login_startup.registration_state(login_startup.launch_executable())
            if packaged
            else "absent"
        )
        self._login_startup_action.setEnabled(packaged and state in {"absent", "configured"})
        _set_checked_quietly(self._login_startup_action, state == "configured")
        messages = {
            "absent": "No login shortcut configured",
            "configured": (
                "Shortcut configured; Windows may disable it"
                if sys.platform == "win32"
                else "Autostart entry configured"
            ),
            "other": "Login shortcut belongs to another copy or is unrecognized",
            "unreadable": "Login shortcut could not be read; left unchanged",
        }
        self._login_startup_status_action.setText(
            messages[state] if packaged else "Login startup requires the packaged executable"
        )
        self._login_startup_action.setToolTip(
            "Windows Settings > Apps > Startup controls whether this shortcut runs. "
            "Moving a portable copy requires removing its shortcut before moving it."
            if sys.platform == "win32"
            else "Your desktop's autostart settings control whether this entry runs. "
            "Moving a portable copy requires removing its entry before moving it."
        )

    def _on_login_startup_toggled(self: "MainWindow", checked: bool) -> None:
        if not checked:
            self._cancel_login_startup()
        try:
            login_startup.set_login_startup(login_startup.launch_executable(), checked)
        except Exception as error:
            logger.exception("Could not change the login shortcut")
            self.status_message.showMessage(str(error), 8000)
        self._refresh_login_startup_action()

    def begin_login_startup(self: "MainWindow") -> None:
        """Wait up to a minute for the tray and the saved route, without focus."""
        self._hidden_to_tray = True
        now = time.monotonic()
        self._login_startup_deadline = now + 60.0
        self._login_startup_fallback_at = now + 10.0
        self._login_startup_next_retry = 0.0
        self._service_login_startup()

    def _cancel_login_startup(self: "MainWindow", message: str = "") -> None:
        pending = self.__dict__.get("_login_startup_deadline") is not None
        self._login_startup_deadline = None
        self._login_startup = False
        if pending or message:
            self._login_startup_message = message
            if message:
                logger.warning(message)
                self.status_message.showMessage(message)
                tray = self.__dict__.get("_tray_icon")
                if (
                    self.__dict__.get("_hidden_to_tray", False)
                    and tray is not None
                    and tray.isVisible()
                    and self.quick_view_failure is None
                ):
                    title = (
                        "AudioForge needs attention"
                        if message.startswith("Login needs attention:")
                        else "AudioForge did not start audio"
                    )
                    lowered = message.lower()
                    body = (
                        message
                        if "open audioforge" in lowered or "use stop" in lowered
                        else f"{message}. Open AudioForge from the tray to pick your devices."
                    )
                    tray.showMessage(
                        title,
                        body,
                        QSystemTrayIcon.MessageIcon.Warning,
                        10000,
                    )
            self._update_session_summary()

    def _service_login_startup(self: "MainWindow") -> None:
        deadline = self.__dict__.get("_login_startup_deadline")
        if deadline is None or self._quitting:
            return
        now = time.monotonic()
        if now < self._login_startup_next_retry:
            return
        self._login_startup_next_retry = now + 1.0
        if self._tray_icon is None:
            self._setup_desktop_integration(tray_only=True)
        if self._tray_icon is None or not self._tray_icon.isVisible():
            if now >= deadline:
                tray = "Windows tray" if sys.platform == "win32" else "System tray"
                self._cancel_login_startup(f"Login stopped: {tray} unavailable; exiting")
                app = QGuiApplication.instance()
                if app is not None:
                    app.exit(1)
            return
        if self.quick_view_failure is not None:
            # Nobody can see or stop audio from a window that did not open.
            self._cancel_login_startup("Login stopped: the main window could not open")
            self._tray_icon.showMessage(
                "AudioForge could not open its main window",
                "Audio was not started. Choose Show AudioForge in the tray menu to see why.",
                QSystemTrayIcon.MessageIcon.Critical,
                10000,
            )
            return
        if login_startup.registration_state(login_startup.launch_executable()) != "configured":
            self._cancel_login_startup("Login stopped: this copy's shortcut is no longer configured")
            return
        refusal = self._saved_route_refusal()
        if refusal:
            self._cancel_login_startup(f"Login stopped: {refusal}")
            return
        fallback_at = self.__dict__.get("_login_startup_fallback_at", deadline)
        self._refresh_devices()
        absent = self._saved_route_absence()
        use_name_fallback = False
        if absent and now >= fallback_at:
            # After an initial exact-endpoint wait, try a unique friendly-name
            # fallback so a USB mic moved to another port starts promptly.
            if not self._saved_route_absence(allow_name_fallback=True):
                absent = ""
                use_name_fallback = True
        if absent:
            if now >= deadline:
                reason = (
                    SAVED_ROUTE_NO_MICROPHONE
                    if records_own_microphone(self._login_startup_route[0]) or self.no_microphone()
                    else "saved endpoints did not become available"
                )
                self._cancel_login_startup(f"Login stopped: {reason}")
                return
            # A USB or Bluetooth microphone may still come within the wait.
            self._login_startup_message = (
                "Login waiting for a microphone" if absent == SAVED_ROUTE_NO_MICROPHONE
                else "Login waiting for saved audio endpoints"
            )
            self.status_message.showMessage(self._login_startup_message)
            self.stop_btn_action.setEnabled(True)
            return
        refusal = self._select_saved_route(allow_name_fallback=use_name_fallback)
        if refusal:
            self._cancel_login_startup(f"Login stopped: {refusal}")
            return
        self._cancel_login_startup()
        if not self.engine_session.start_now(interactive=False):
            message = (
                "Login needs attention: audio may still be running; use Stop"
                if self.processor.is_running()
                else "Login stopped: audio could not start safely; open AudioForge"
            )
            self._cancel_login_startup(message)
        elif use_name_fallback:
            matched_in = self.input_choice.currentText() or "microphone"
            matched_out = self.output_choice.currentText() or "output"
            notice = (
                f"Login matched moved device by name ({matched_in} -> {matched_out}); "
                "open AudioForge to confirm your route if needed."
            )
            self.status_message.showMessage(notice, 10000)
            tray_icon = self.__dict__.get("_tray_icon")
            if tray_icon is not None and tray_icon.isVisible():
                tray_icon.showMessage(
                    "AudioForge — Device Reconnected",
                    notice,
                    QSystemTrayIcon.MessageIcon.Information,
                    8000,
                )

    def _on_start_on_open_toggled(self: "MainWindow", checked: bool) -> None:
        self.config.start_audio_on_open = bool(checked)
        self._save_preference("Audio will start when AudioForge opens" if checked else "Audio will wait for Start")

    def _maybe_start_audio_on_open(self: "MainWindow") -> None:
        """On a normal launch, start the saved route when the user asked for it; never guess another."""
        if (
            not self.config.start_audio_on_open
            or os.environ.get("AUDIOFORGE_SMOKE_TEST")
            or self._quitting
            or self.quick_view_failure is not None
            or self.config.first_run_setup_state in {"not_started", "in_progress"}
            or self.processor.is_running()
            or self.engine_session.view.in_use
        ):
            return
        # When the window is already visible on screen, wait until Qt Quick confirms
        # it can render so a silent GPU failure can still relaunch in software mode
        # before live audio starts.
        if (
            self.isVisible()
            and not self.isMinimized()
            and "quick_bridge" in self.__dict__
        ):
            from ..quick_shell import _renderer_ready

            if not _renderer_ready(self):
                self._pending_open_audio_start = True
                return
        self._pending_open_audio_start = False
        reason = self._saved_route_refusal() or self._saved_route_absence() or self._select_saved_route()
        if reason:
            self.status_message.showMessage(f"Audio not started: {reason}")
            return
        # On the worker, so the window paints while the devices open; start_route and a failed
        # start put their own notice on the status line.
        self.engine_session.request_start("open")

    def _on_renderer_ready(self: "MainWindow") -> None:
        """Resume deferred start-audio-on-open once Qt Quick presents its first frame."""
        if self.__dict__.pop("_pending_open_audio_start", False):
            self._maybe_start_audio_on_open()

    # Login startup and start-on-open start the saved route through these, so they
    # refuse, wait for and prepare the same route.

    def _saved_route_refusal(self: "MainWindow") -> str:
        """Why the saved route may not start in this session at all; "" when it may."""
        if not self._startup_restore_ready or self.config.load_warning or self.config.save_blocked_reason:
            return "saved settings could not be restored"
        if any(identity is None or not identity.endpoint_id for identity in self._login_startup_route):
            return "select and save both exact audio endpoints"
        return ""

    def _saved_route_absence(self: "MainWindow", *, allow_name_fallback: bool = False) -> str:
        """Which saved device is not listed now; "" when both are."""
        saved_input, saved_output = self._login_startup_route
        if self.no_microphone():
            return SAVED_ROUTE_NO_MICROPHONE
        for combo, identity, name in (
            (self.input_choice, saved_input, "microphone"), (self.output_choice, saved_output, "output device"),
        ):
            if self._find_combo_index_by_identity(
                combo, identity, allow_name_fallback=allow_name_fallback
            ) < 0:
                saved = f" ({identity.name})" if identity is not None else ""
                return f"the saved {name}{saved} is not available"
        if records_own_microphone(saved_input):
            # A saved Follow-system-default input has no microphone to follow yet.
            return SAVED_ROUTE_NO_MICROPHONE
        return ""

    def _select_saved_route(self: "MainWindow", *, allow_name_fallback: bool = False) -> str:
        """Select the listed saved route with its preferences and bound preset; why not, or ""."""
        saved_input, saved_output = self._login_startup_route
        for combo, identity in ((self.input_choice, saved_input), (self.output_choice, saved_output)):
            blocked = combo.blockSignals(True)
            combo.setCurrentIndex(
                self._find_combo_index_by_identity(
                    combo, identity, allow_name_fallback=allow_name_fallback
                )
            )
            combo.blockSignals(blocked)
        self._apply_input_preferences_for_current_route()
        self._apply_latency_compensation_for_current_devices()
        route_key = self._current_device_route_key()
        if (
            self.config.auto_apply_device_presets
            and route_key in self.config.device_preset_bindings
            and not self._apply_bound_preset_for_current_route()
        ):
            return "saved route preset could not be restored"
        return ""

    def _restore_from_config(self: "MainWindow"):
        """Restore settings from loaded config."""
        restored_count = 0
        config_dirty = False
        requested_preset = bool(self.config.startup_preset or self.config.last_preset)

        self.input_choice.blockSignals(True)
        self.output_choice.blockSignals(True)

        # Restore input device
        input_identity = self.config.last_input_device_identity
        if input_identity is None and self.config.last_input_device:
            input_identity = coerce_device_identity(self.config.last_input_device)
        if input_identity is not None:
            index = self._find_combo_index_by_identity(self.input_choice, input_identity)
            if index >= 0:
                self.input_choice.setCurrentIndex(index)
                resolved = self._combo_device_identity(self.input_choice)
                if (
                    resolved is not None
                    and resolved.to_dict() != input_identity.to_dict()
                ):
                    self.config.last_input_device = resolved.name
                    self.config.last_input_device_identity = resolved
                    config_dirty = True
                restored_count += 1
            else:
                if self.__dict__.get("_login_startup", False):
                    self.input_choice.setCurrentIndex(-1)
                self.status_message.showMessage(
                    f"Previous input device '{input_identity.name}' is disconnected; "
                    + ("waiting for the saved endpoint" if self.__dict__.get("_login_startup", False)
                       else "using the default until it returns")
                )

        # Restore output device
        output_identity = self.config.last_output_device_identity
        if output_identity is None and self.config.last_output_device:
            output_identity = coerce_device_identity(self.config.last_output_device)
        if output_identity is not None:
            index = self._find_combo_index_by_identity(
                self.output_choice, output_identity
            )
            if index >= 0:
                self.output_choice.setCurrentIndex(index)
                resolved = self._combo_device_identity(self.output_choice)
                if (
                    resolved is not None
                    and resolved.to_dict() != output_identity.to_dict()
                ):
                    self.config.last_output_device = resolved.name
                    self.config.last_output_device_identity = resolved
                    config_dirty = True
                restored_count += 1
            else:
                self.output_choice.setCurrentIndex(-1)
                self.output_choice.setPlaceholderText("Select a replacement destination")
                self.status_message.showMessage(
                    f"Destination '{output_identity.name}' is disconnected; select a replacement"
                )

        # Restore input exclusive capture preference (Windows WASAPI opt-in)
        exclusive_enabled = bool(getattr(self.config, "input_exclusive_mode", False))
        if "_input_exclusive_mode_action" in self.__dict__:
            _set_checked_quietly(self._input_exclusive_mode_action, exclusive_enabled)
        if sys.platform == "win32":
            self._apply_input_exclusive_mode(exclusive_enabled)

        # Restore preset (startup preset takes priority over last used)
        restore = self.configuration.restore_saved_preset()
        config_dirty = config_dirty or restore.config_changed
        startup = restore.startup
        if startup is not None:
            self._report_load(startup)
            if startup.loaded:
                self.status_message.showMessage(f"Startup preset: {restore.startup_name}", 5000)
                restored_count += 1
            else:
                if startup.read_failed:
                    logger.warning(
                        "Failed to load startup preset %s", restore.startup_name, exc_info=startup.error
                    )
                    self.status_message.showMessage(
                        f"Failed to load startup preset: {restore.startup_name}", 5000
                    )
                logger.warning(
                    "Startup preset %r not found; falling back to last used",
                    restore.startup_name,
                )
                refusal = self._age_refusal(self.config.startup_preset, startup.status)
                self._report_preset_problem(
                    "startup_preset",
                    self.config.startup_preset,
                    f"Startup preset '{restore.startup_name}' was not opened. {refusal}"
                    if refusal
                    else f"Startup preset '{restore.startup_name}' could not be loaded",
                    5000,
                )

        last_used = restore.last_used
        if last_used is not None:
            self._report_load(last_used)
            restored_count += int(last_used.loaded)
            if last_used.status is LoadStatus.MISSING:
                builtin_key = restore.last_used_id.removeprefix("builtin:")
                self._report_preset_problem(
                    "last_preset",
                    restore.last_used_id,
                    "Previous preset file not found, starting with defaults"
                    if builtin_key == restore.last_used_id
                    else f"Previous preset '{builtin_key}' not found, starting with defaults",
                )
            elif last_used.read_failed:
                logger.warning("Preset restore failed", exc_info=last_used.error)
                warning = f"Could not restore the previous preset; starting with defaults. {last_used.error}"
                self.config.load_warning = "\n".join(
                    text for text in (self.config.load_warning, warning) if text
                )
                # An invalid file loses its reference; one unreadable right now may load next time.
                if last_used.status is LoadStatus.INVALID and not self._save_config_safely():
                    self.config.load_warning += "\nThe cleared preset reference could not be saved."

        self._startup_restore_ready = (startup is None or startup.loaded) and (
            restore.loaded or not requested_preset
        )
        # Show appropriate status message
        if self.config.load_warning:
            self.status_message.showMessage(self.config.load_warning)
        elif not self.configuration.identity.remembered:
            self.status_message.showMessage(
                "Preset applied for this session, but could not be remembered for the next launch",
                6000,
            )
        elif restored_count == 0:
            self.status_message.showMessage("Ready")
        elif restored_count < 3:
            self.status_message.showMessage(
                "Restored partial settings (some devices/presets unavailable)"
            )
        else:
            self.status_message.showMessage("Restored settings from previous session")

        self._apply_latency_compensation_for_current_devices()
        if (
            "input_channel_mode_choice" in self.__dict__
            and "input_cleanup_mode_choice" in self.__dict__
        ):
            self._apply_input_preferences_for_current_route()

        # Route-specific DSP is more specific than the generic startup/last-used
        # preset and is intentionally applied only after both endpoints resolve.
        if not self.__dict__.get("_login_startup", False):
            self._apply_bound_preset_for_current_route()

        self.input_choice.blockSignals(False)
        self.output_choice.blockSignals(False)
        if "input_channel_mode_choice" in self.__dict__:
            self.input_channel_mode_choice.blockSignals(False)
        if "input_cleanup_mode_choice" in self.__dict__:
            self.input_cleanup_mode_choice.blockSignals(False)

        if config_dirty:
            if not self._save_config_safely():
                self.status_message.showMessage(
                    "Restored settings applied for this session, but could not be saved",
                    6000,
                )

        apply_v130 = getattr(self, "_apply_v130_dsp_settings", None)
        if callable(apply_v130):
            apply_v130()
        sync_platform = getattr(self, "_sync_platform_services_from_config", None)
        if callable(sync_platform):
            sync_platform()
