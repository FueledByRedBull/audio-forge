"""Start, stop, mute and processing mode: how the window follows the engine session."""
# The methods annotate ``self`` as the window that inherits them, which is not a supertype of the mixin.
# pyright: reportGeneralTypeIssues=false

import sys
from dataclasses import replace
from typing import TYPE_CHECKING

from .. import dialogs
from ..capture_session import selected_device_identities
from ..desktop_integration import build_tray_tooltip
from ..device_selection import (
    OWN_MICROPHONE_MESSAGE,
    OwnMicrophoneError,
    note_own_microphone_refusal,
    records_own_microphone,
)
from ..engine_session import (
    AudioBorrowed,
    AudioReleased,
    BackgroundStopFailed,
    ControlsChanged,
    InputSwitchRefused,
    MuteApplied,
    RestartFailed,
    Restarted,
    Route,
    SessionView,
    Started,
    StartFailed,
    StopFailed,
    Stopped,
    StopSource,
)
from ..overview_presentation import NO_MIC_REASON
from ..shell_specs import ACTION_SPECS, PROCESSING_MODE_OPTIONS
from .shared import NO_DESTINATION_WARNING, NO_MIC_START_TIP, _set_checked_quietly, logger

if TYPE_CHECKING:
    from ..main_window import MainWindow


class AudioSessionMixin:
    """The Start/Stop commands, the session's events and the summary line they redraw."""

    def _processing_mode(self: "MainWindow") -> str:
        """Return the selected mode."""
        return self.processing_mode_state.selected()

    def _set_processing_mode(self: "MainWindow", mode: str, *, notify: bool = False) -> None:
        self.processing_mode_state.select(mode, notify=notify)

    def _on_processing_mode_changed(self: "MainWindow", _index: int) -> None:
        if self.processing_mode_state.choose():
            self.configuration.note_edit()

    def set_temporary_output_mute(
        self: "MainWindow", muted: bool, reason: str = "calibration"
    ) -> None:
        """Set one temporary mute owner; releasing it never changes user mute."""
        self.engine_session.hold_mute(reason, muted)

    def _on_user_mute_toggled(self: "MainWindow", checked: bool) -> None:
        self.engine_session.set_user_muted(checked)
        config = self.__dict__.get("config")
        if str(getattr(config, "processing_transport", "virtual_cable")) == "direct_apo":
            apo = self.__dict__.get("apo_transport")
            if apo is not None and callable(getattr(apo, "set_output_muted", None)):
                try:
                    apo.set_output_muted(bool(checked))
                except Exception:
                    logger.warning("Could not mirror user mute to Direct APO", exc_info=True)
        saved = False
        if config is not None:
            self.config.user_muted = bool(checked)
            saved = self._save_config_safely()
        services = self.__dict__.get("platform_services")
        if services is not None and callable(getattr(services, "update_status_pill", None)):
            running = bool(getattr(self, "processor", None) and self.processor.is_running())
            try:
                services.update_status_pill(
                    running=running,
                    muted=bool(self.engine_session.view.mute_requested),
                    aec_active=bool(self.__dict__.get("_v130_telemetry", {}).get("aec_active", False)),
                    faulted=bool(self.__dict__.get("_v130_telemetry", {}).get("breaker_tripped", False)),
                )
            except Exception:
                logger.warning("Could not update status pill after mute toggle", exc_info=True)
        mute = self.engine_session.view
        if mute.mute_error:
            message = "Output mute change could not be applied"
            if saved:
                message += "; preference saved for the next start"
        elif mute.mute_requested:
            message = "Output muted"
        else:
            message = "Output unmuted"
        if not saved:
            message += "; preference could not be saved"
        self.status_message.showMessage(message, 6000 if not saved else 3000)

    def _update_session_summary(self: "MainWindow") -> None:
        """Keep the compact route/preset/transmission summary current."""
        # The shared state this reads exists once _setup_shell_models has built the route choices.
        if "output_choice" not in self.__dict__:
            return
        note_preset = getattr(self, "_note_configuration_preset_change", None)
        if callable(note_preset):
            note_preset()
        input_name = self._device_name_from_identity(
            self._combo_device_identity(self.input_choice)
        ) or "Default input"
        output_name = self._device_name_from_identity(
            self._combo_device_identity(self.output_choice)
        ) or "Select a destination"
        self.shell_texts["route_status_label"].update(text=f"Route: {input_name} -> {output_name}")
        identity = self.configuration.identity
        state = "unsaved changes" if identity.modified else "saved"
        self.shell_texts["preset_status_label"].update(
            text=f"Preset: {identity.name or 'Default'} ({state})",
            data={"name": identity.name, "modified": identity.modified},
        )
        running = bool(getattr(self, "processor", None) and self.processor.is_running())
        mode = self._processing_mode()
        mode_label = next(label for label, value in PROCESSING_MODE_OPTIONS if value == mode)
        transmission = f"{'Running' if running else 'Stopped'} / {mode_label}"
        mute = self.engine_session.view
        muted = mute.output_muted
        pending = mute.mute_error
        if pending:
            transmission += " / Mute pending"
        elif muted:
            transmission += " / Muted"
        used_by = str(self.__dict__.get("_used_by_text", "") or "").strip()
        if used_by:
            if used_by.lower().startswith("used by:"):
                transmission += f" / {used_by}"
            else:
                transmission += f" / Used by: {used_by}"
        # The status dot follows this state: green while heard, amber while muted.
        self.shell_texts["transmission_status_label"].update(
            text=f"Transmission: {transmission}",
            status="idle" if not running else "warn" if muted or pending else "ok",
        )
        self.output_meter.set_muted(muted)
        tray = self.__dict__.get("_tray_icon")
        if tray is not None:
            tray_muted = mute.mute_requested
            health_text = self.shell_texts["health_summary_label"].text.removeprefix("Health: ")
            tray_inputs = (running, tray_muted, health_text, input_name, output_name)
            # This runs every diagnostics tick; skip string building and shell updates when unchanged.
            if tray_inputs != self.__dict__.get("_tray_tooltip_inputs"):
                self._tray_tooltip_inputs = tray_inputs
                tooltip = build_tray_tooltip(
                    processing=running,
                    muted=tray_muted,
                    health=health_text,
                    route=(input_name, output_name),
                )
                if tooltip != self.__dict__.get("_tray_tooltip"):
                    self._tray_tooltip = tooltip
                    tray.setToolTip(tooltip)
            if tray_muted != self.__dict__.get("_tray_icon_muted", False):
                self._tray_icon_muted = tray_muted
                tray.setIcon(self._tray_icons[tray_muted])
        if self.configuration.history_started and not self.__dict__.get("_calibration_dialog_open"):
            results = self.config.calibration_results
            last_result = results[-1] if results else None
            cal_inputs = (
                self.configuration.history.revision,
                self._calibration_context_key(),
                mode,
                len(results),
            )
            cached = self.__dict__.get("_calibration_refresh_inputs")
            if cached is None or cached[0] != cal_inputs or cached[1] != last_result:
                self._calibration_refresh_inputs = (cal_inputs, last_result)
                self._refresh_calibration_status()

    def _on_start_clicked(self: "MainWindow") -> None:
        """The shared Start/Stop button; the engine starts on the worker, so the window stays alive."""
        self.engine_session.request_start("button")

    def _on_menu_start(self: "MainWindow") -> None:
        """File > Start Processing and its shortcut."""
        self.engine_session.request_start("menu")

    def _on_stop_clicked(self: "MainWindow") -> None:
        self._request_stop("button")

    def _on_menu_stop(self: "MainWindow") -> None:
        self._request_stop("menu")

    def _on_restart_audio_clicked(self: "MainWindow") -> None:
        self._cancel_login_startup_for_click()
        services = self.__dict__.get("platform_services")
        if services is not None and callable(getattr(services, "reset_restart_breaker", None)):
            try:
                services.reset_restart_breaker()
            except Exception:
                logger.warning("Could not reset restart breaker", exc_info=True)
        telemetry = self.__dict__.get("_v130_telemetry")
        if isinstance(telemetry, dict):
            telemetry["breaker_tripped"] = False
            telemetry["breaker_failures_in_window"] = 0
        self.engine_session.request_restart()

    def _request_stop(self: "MainWindow", source: StopSource) -> None:
        """A Stop the user pressed: live audio asks first, since callers would hear nothing."""
        if source in ("button", "menu") and self.engine_session.stop_needs_confirm():
            # The answer was for live audio; if it stopped meanwhile, a pending retry is not
            # the user's to abandon here.
            if not self._confirm_stop() or not self.engine_session.audio_is_live():
                return
        self._cancel_login_startup_for_click()
        self.engine_session.request_stop(source)

    def _confirm_stop(self: "MainWindow") -> bool:
        box = dialogs.MessageDialog(
            self,
            "Stop Audio?",
            "Callers will hear nothing until audio is started again.",
            ("Stop audio", "Keep running"),
            default="Stop audio",
            escape="Keep running",
        )
        self._stop_box = box
        try:
            return box.exec() == "Stop audio"
        finally:
            self._stop_box = None

    def _cancel_login_startup_for_click(self: "MainWindow") -> None:
        if self.engine_session.view.busy is None and self.__dict__.get("_login_startup_deadline") is not None:
            self._cancel_login_startup()

    def start_route(self: "MainWindow", interactive: bool) -> Route | bool:
        """The route a window Start opens, or the final answer when there is nothing to start."""
        if interactive:
            if self.__dict__.get("_login_startup_deadline") is not None:
                self._cancel_login_startup()
            self._login_startup = False
            self._login_startup_message = ""
        if self.processor.is_running():
            return True

        if "configuration" in self.engine_session.view.mute_reasons:
            self.status_message.showMessage(
                "Audio remains stopped and muted because configuration recovery failed; "
                "reload the preset or restart AudioForge before starting",
                7000,
            )
            self._sync_processing_controls()
            return False

        if self._combo_device_identity(self.output_choice) is None:
            self.status_message.showMessage("Select an available destination before starting")
            banner = self.shell_texts["device_warning_banner"]
            if not banner.shown:
                banner.update(text=NO_DESTINATION_WARNING, shown=True)
            return False

        if self.no_microphone():
            self.status_message.showMessage(NO_MIC_REASON)
            if interactive:
                self.shell_page.setIndex(0)
            return False

        self._apply_input_preferences_for_current_route()
        return (
            self._combo_device_identity(self.input_choice),
            self._combo_device_identity(self.output_choice),
        )

    def selected_route(self: "MainWindow") -> Route:
        return selected_device_identities(self)

    def engine_started(self: "MainWindow") -> None:
        self._apply_latency_compensation_for_current_devices()

    def _on_session_changed(self: "MainWindow", view: SessionView) -> None:
        """Redraw from the engine session; its event names the prompt a transition asks for."""
        stop_box = self._stop_box
        if (
            stop_box is not None
            and not isinstance(view.event, MuteApplied)
            and not self.engine_session.audio_is_live()
        ):
            stop_box.close()  # audio that stopped on its own is not asked about; this is Keep running
        match view.event:
            case MuteApplied():
                tray_mute_action = self.__dict__.get("_tray_mute_action")
                if tray_mute_action is not None:
                    tray_mute_action.blockSignals(True)
                    tray_mute_action.setChecked(view.user_muted)
                    tray_mute_action.blockSignals(False)
                self._update_session_summary()
            case ControlsChanged():
                self._sync_processing_controls()
            case Started(result=result):
                self._failed_switch_device = ""
                self.status_message.showMessage(f"Processing: {result}")
                self._clear_own_microphone_problem()
                self.start_btn_action.setEnabled(False)
                self.stop_btn_action.setEnabled(True)
                self.input_choice.setEnabled(False)
                self.output_choice.setEnabled(False)
                self.refresh_btn_action.setEnabled(False)
                self._processing = True
                self._notify_session_platform_state(running=True, reset_breaker=True, faulted=False)
                self._update_session_summary()
                self._sync_meter_timer()
            case StartFailed(error=error, interactive=interactive, switched_input=switched_input):
                if switched_input is not None:
                    # The label: two microphones of the same name are told apart only there.
                    self._failed_switch_device = self.input_choice.itemText(
                        self._find_combo_index_by_identity(self.input_choice, switched_input)
                    )
                # The Overview names a failed switch on the page, so no dialog covers it.
                self._show_start_failure(error, interactive and switched_input is None)
            case Stopped(source=source):
                self.status_message.showMessage("Processing stopped")
                self._sync_start_action(True)
                self.stop_btn_action.setEnabled(False)
                self.input_choice.setEnabled(True)
                self.output_choice.setEnabled(True)
                self.refresh_btn_action.setEnabled(True)
                self._processing = False
                self.health_monitor.memory = replace(self.health_monitor.memory, device_wait_since=None)
                self._notify_session_platform_state(running=False, reset_breaker=False, faulted=False)
                self._sync_meter_timer()
                self._update_session_summary()
                if source == "own_microphone":
                    self._report_problem("own_microphone", OWN_MICROPHONE_MESSAGE)
            case StopFailed(error=error, source=source):
                dialogs.critical(self, "Error", f"Failed to stop processing:\n{error}")
                if source == "own_microphone":
                    self._report_problem("own_microphone", OWN_MICROPHONE_MESSAGE)
            case Restarted(reason=reason):
                suffix = f" after: {reason}" if reason else ""
                self.status_message.showMessage(
                    f"Audio restarted automatically{suffix}; you may have heard a short gap",
                    4000,
                )
                self._notify_session_platform_state(running=True, reset_breaker=True, faulted=False)
                self._sync_processing_controls()
                self._reconcile_live_monitoring()
            case RestartFailed(error=error):
                breaker_allowed = True
                services = self.__dict__.get("platform_services")
                if services is not None and callable(getattr(services, "record_restart_attempt", None)):
                    try:
                        breaker_allowed = bool(services.record_restart_attempt())
                    except Exception:
                        logger.warning("Could not record restart attempt", exc_info=True)
                if not breaker_allowed:
                    telemetry = self.__dict__.setdefault("_v130_telemetry", {})
                    telemetry["breaker_tripped"] = True
                    message = (
                        "Automatic audio restart paused after repeated failures; "
                        "click Restart Audio to retry"
                    )
                else:
                    message = "The selected devices are not available, so AudioForge keeps retrying"
                self._notify_session_platform_state(
                    running=False, reset_breaker=False, faulted=not breaker_allowed
                )
                self.status_message.showMessage(f"{message}: {error}" if error else message, 6000)
                self._sync_processing_controls()
            case InputSwitchRefused(identity=identity):
                self.status_message.showMessage(
                    f"{identity.name} is no longer in the Input list; refresh the audio devices", 6000
                )
            case BackgroundStopFailed(error=error):
                self.status_message.showMessage(f"Stopping audio failed: {error}; restart AudioForge")
            case AudioBorrowed(started=started):
                if started:
                    self._clear_own_microphone_problem()
                self._sync_processing_controls()
            case AudioReleased(report=report):
                if report.error is not None:
                    self.status_message.showMessage(f"Stopping audio failed: {report.error}", 7000)
                self._sync_processing_controls()

    def _show_start_failure(self: "MainWindow", error: Exception, interactive: bool) -> None:
        own_microphone = isinstance(error, OwnMicrophoneError)
        if own_microphone:
            self._set_problem("own_microphone", OWN_MICROPHONE_MESSAGE)
        error_msg = str(error)
        # Provide actionable guidance based on error type
        if "device" in error_msg.lower() or "audio" in error_msg.lower():
            guidance = (
                "Try these steps:\n"
                "1. Press the refresh button (the circular arrow) next to the Output list\n"
                "2. Ensure your microphone is connected\n"
                "3. Check "
                + ("Windows audio settings" if sys.platform == "win32" else "your sound settings")
                + "\n"
                "4. Try selecting a different device"
            )
        else:
            guidance = (
                "Try these steps:\n"
                "1. Stop and restart the application\n"
                "2. Check that no other app is using the audio device"
            )
        if interactive:
            dialogs.critical(
                self,
                "Error Starting Processing",
                # Refreshing the lists cannot help; the message says what does.
                error_msg if own_microphone else f"Failed to start audio processing:\n\n{error}\n\n{guidance}",
            )
        self.status_message.showMessage(f"Could not start processing: {error}")
        self._sync_processing_controls()

    def _sync_processing_controls(self: "MainWindow") -> None:
        """Reflect the native processor state after recovery or a failed start."""
        # The engine is mid-call: nothing may be pressed, and the processor is not asked.
        busy = self.engine_session.view.busy is not None
        running = not busy and bool(self.processor.is_running())
        idle = not (busy or running)
        self._sync_start_action(idle)
        self.stop_btn_action.setEnabled(
            not busy
            and (running or self._restart_pending() or self.__dict__.get("_login_startup_deadline") is not None)
        )
        self.input_choice.setEnabled(idle)
        self.output_choice.setEnabled(idle)
        self.refresh_btn_action.setEnabled(idle)
        self.restart_audio_btn_action.setEnabled(not busy)
        self.choose_microphone_btn_action.setEnabled(not busy)
        monitor_action = self.__dict__.get("monitor_toggle_action")
        monitor_choice = self.__dict__.get("monitor_choice")
        if monitor_action is not None:
            can_monitor = running and (monitor_choice is None or monitor_choice.count() > 0)
            monitor_action.setEnabled(can_monitor)
            if not running:
                _set_checked_quietly(monitor_action, False)
                monitor_action.setText("Listen to myself")
                monitor_status = self.__dict__.get("monitor_status_text")
                if monitor_status is not None and monitor_status.text.startswith("Listening"):
                    monitor_status.update(text="")
        if busy:
            return
        self._update_session_summary()
        self._sync_meter_timer()

    def no_microphone(self: "MainWindow") -> bool:
        """Whether the device listing worked and found no input to start from."""
        return self._input_listing_empty and self.input_choice.count() == 0

    def _sync_start_action(self: "MainWindow", idle: bool) -> None:
        blocked = self.no_microphone()
        self.start_btn_action.setEnabled(idle and not blocked)
        self.start_btn_action.setToolTip(NO_MIC_START_TIP if blocked else ACTION_SPECS["start_btn"].tip)

    def _on_input_list_changed(self: "MainWindow") -> None:
        # The engine is not asked while it is mid-call; the session resyncs the controls after.
        if self.engine_session.view.busy is None:
            self._sync_start_action(not self.processor.is_running())

    def _restart_pending(self: "MainWindow") -> bool:
        """Whether the engine, streams stopped, is waiting to retry a failed restart; Stop cancels it."""
        getter = getattr(self.processor, "is_recovery_requested", None)
        return callable(getter) and bool(getter())

    def _stop_audio_on_worker(self: "MainWindow") -> None:
        """Stop the engine after a failed configuration; a start or recovery on the worker may hold the lock."""
        self.engine_session.stop_in_background()

    def _on_model_changed(self: "MainWindow", index: int):
        state = self.noise_suppression_state
        models = state.models
        # The Quick picker activates the model that is already selected.
        if not 0 <= index < len(models) or models[index][0] == state.get_settings()["model"]:
            return
        try:
            state.set_value("model", models[index][0])
        except RuntimeError as error:
            dialogs.warning(self, "Model Switch Failed", str(error))
        else:
            self.status_message.showMessage(f"Switched to {models[index][1]}")

    def _notify_session_platform_state(
        self: "MainWindow",
        *,
        running: bool,
        reset_breaker: bool,
        faulted: bool,
    ) -> None:
        sync_platform = getattr(self, "_sync_platform_services_from_config", None)
        if callable(sync_platform):
            try:
                sync_platform()
            except Exception:
                logger.warning("Could not sync platform services from config", exc_info=True)
        services = self.__dict__.get("platform_services")
        if services is None:
            return
        if reset_breaker and callable(getattr(services, "reset_restart_breaker", None)):
            try:
                services.reset_restart_breaker()
            except Exception:
                logger.warning("Could not reset restart breaker", exc_info=True)
            self.__dict__.setdefault("_v130_telemetry", {})["breaker_tripped"] = False
        if callable(getattr(services, "update_status_pill", None)):
            try:
                services.update_status_pill(
                    running=running,
                    muted=bool(self.engine_session.view.mute_requested),
                    aec_active=bool(self.__dict__.get("_v130_telemetry", {}).get("aec_active", False))
                    if running
                    else False,
                    faulted=faulted,
                )
            except Exception:
                logger.warning("Could not update status pill", exc_info=True)

    def _clear_own_microphone_problem(self: "MainWindow") -> None:
        """Called by every start that worked, the window's and a dialog's borrow."""
        if "own_microphone" in self._problems:
            self._set_problem("own_microphone", None)

    def _stop_for_own_microphone(self: "MainWindow") -> bool:
        """Linux: stop, once, when a Follow-system-default input would now record AudioForge Mic.

        That happens when the last real microphone goes away: the session manager then makes
        AudioForge Mic the default, and the input would follow it into a loop. The stop also
        takes a pending restart with it, so the engine's own recovery cannot reopen the loop.
        """
        if not records_own_microphone(self._combo_device_identity(self.input_choice)):
            return False
        if not (self.processor.is_running() or self._restart_pending()):
            return False
        logger.warning("Stopping audio: %s", OWN_MICROPHONE_MESSAGE)
        note_own_microphone_refusal()
        self.engine_session.request_stop("own_microphone")
        return True
