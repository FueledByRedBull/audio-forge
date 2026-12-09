"""Resumable first-run setup for selecting a route and running checks."""

from __future__ import annotations

import logging
import sys
from collections.abc import Callable
from typing import Any

from PySide6.QtCore import Qt, QTimer, QUrl
from PySide6.QtGui import QCloseEvent, QDesktopServices
from PySide6.QtQuick import QQuickItem

from ..config import DeviceIdentity, coerce_device_identity, save_config
from ..config_parts.app_config import FIRST_RUN_SETUP_STEPS
from ..runtime_snapshot import RuntimeSnapshot
from . import dialogs
from .device_selection import find_identity_index, is_virtual_cable_name
from .first_run_setup_view import FirstRunSetupView
from .health import RecentStreamHealth
from .quick_scene import QML_DIR, SceneDialog, load_scene, quick_theme
from .quick_shell import register_qml_types


logger = logging.getLogger(__name__)

DEFAULT_SETUP_STEPS = ("devices", "route", "voice")

MUTE_TIP = (
    "Keep transmission muted until you turn this off. "
    "Calibration and stream recovery may use a separate temporary mute."
)


STEP_CONTENT = {
    "devices": (
        "Choose devices",
        "Select the microphone and destination for your calls, games, or recording. "
        + (
            "Choose a virtual cable when another app should receive AudioForge output."
            if sys.platform == "win32"
            else "Choose AudioForge Mic Input when another app should receive AudioForge "
            "output; that app then records from AudioForge Mic."
        ),
        "Use this route",
    ),
    "route": (
        "Check speech and clipping",
        "Start processing, speak at a normal level, and watch the input and output "
        "levels and clipping indicators. Then check your call, game, or recording "
        "app for the microphone signal and confirm it below. AudioForge cannot "
        "check automatically that the other app receives it.",
        "Check levels",
    ),
    "latency": (
        "Advanced latency calibration",
        "Measure the selected route when you use a loopback cable or a "
        "speaker-to-microphone path. This is optional and is also available on the "
        "Settings page.",
        "Open latency calibration",
    ),
    "voice": (
        "Calibrate the voice chain",
        "Run voice setup to tune the chain. After it finishes, check the result in your destination app.",
        "Open Voice Setup",
    ),
}


# What the step rail says about each step: the one shown, then the saved states.
STEP_STATE_WORDS = {"current": "This step", "completed": "Done", "skipped": "Skipped", "pending": "Not started"}

# The main button says one of these; the scene sizes the dialog for the longest.
ACTION_LABELS = [*(content[2] for content in STEP_CONTENT.values()), "Confirm signal", "Retry save"]


def route_health_reason(
    processor: object, *, health_window: RecentStreamHealth | None = None,
    now: float | None = None,
) -> tuple[bool, str]:
    """Return a conservative live-stream health decision for setup."""
    is_running = getattr(processor, "is_running", None)
    try:
        running = callable(is_running) and bool(is_running())
    except Exception:
        running = False
    if not running:
        return False, "Processing did not start. Check device availability and retry."

    diagnostics_getter = getattr(processor, "get_runtime_diagnostics", None)
    try:
        diagnostics = diagnostics_getter() if callable(diagnostics_getter) else {}
    except Exception:
        return False, "Audio stream health could not be read. Retry the route."
    snapshot = RuntimeSnapshot.parse(diagnostics if isinstance(diagnostics, dict) else {})
    window = health_window if health_window is not None else RecentStreamHealth()
    try:
        recent_events = window.observe(snapshot, now=now)
    except ValueError:
        return (
            False,
            "Audio stream health data was invalid. Restart AudioForge and retry.",
        )
    if recent_events - {"gate_chatter_event_count"}:
        return (
            False,
            "The audio stream reported an error or recovery recently. "
            "Wait for five stable seconds, then retry the route.",
        )
    for name in ("is_recovering", "is_recovery_requested"):
        getter = getattr(processor, name, None)
        if callable(getter):
            try:
                if getter():
                    return False, "Audio stream recovery is pending. Check the selected route."
            except (TypeError, ValueError, OSError, RuntimeError):
                return False, "Audio stream recovery status could not be read. Retry the route."

    for label, getter_name in (
        ("input", "get_input_callback_age_ms"),
        ("output", "get_output_callback_age_ms"),
    ):
        getter = getattr(processor, getter_name, None)
        if not callable(getter):
            return (
                False,
                f"The {label} stream health check is unavailable. Retry the route.",
            )
        try:
            raw_age = getter()
        except (TypeError, ValueError, OverflowError, OSError, RuntimeError):
            return (
                False,
                f"The {label} stream health check could not be read. Retry the route.",
            )
        if (
            isinstance(raw_age, bool)
            or not isinstance(raw_age, (int, float))
            or not 0.0 <= float(raw_age) < float("inf")
        ):
            return False, f"The {label} stream health value is invalid. Retry the route."
        age_ms = float(raw_age)
        if age_ms > 2_000.0:
            return (
                False,
                f"The {label} audio stream stopped responding ({age_ms:.0f} ms). Retry the route.",
            )
    return (
        True,
        "Audio stream is healthy. Confirm the microphone signal in your destination app.",
    )


class FirstRunSetupLoadError(RuntimeError):
    """The dialog's Qt Quick scene did not load, so there is nothing to show."""


class FirstRunSetupDialog(SceneDialog):
    """Persisted setup flow for selecting a route and running checks."""

    def __init__(
        self,
        owner: Any,
        *,
        restart_completed: bool = False,
        device_changed: Callable[[], object],
        run_voice_setup: Callable[[], bool],
        run_latency: Callable[[], bool] | None,
    ):
        """The ``run_*`` callables open Voice Setup and latency calibration and say whether each
        applied or saved; without ``run_latency`` the setup offers no latency calibration.
        """
        super().__init__(owner, "AudioForge Setup")
        self._device_changed = device_changed
        self._run_voice_setup = run_voice_setup
        self._run_latency = run_latency
        # The scene comes first: if it cannot load, the saved progress is left as it was.
        self._setup_ui()
        monitor = getattr(owner, "health_monitor", None)
        self._stream_health = getattr(monitor, "stream_health", None) or RecentStreamHealth()
        self.config = owner.config
        self._finalized = False
        self._progress_unsaved = False
        # A re-run never writes "in_progress", so quitting mid-run cannot re-prompt at launch.
        self._exit_state = (
            self.config.first_run_setup_state
            if self.config.first_run_setup_state in {"completed", "completed_with_skips"}
            else "in_progress"
        )

        # A paused re-run resumes; only a fully finished setup restarts from scratch.
        paused = any(
            self.config.first_run_setup_steps.get(step) == "pending"
            for step in DEFAULT_SETUP_STEPS
        )
        if (
            restart_completed
            and self.config.first_run_setup_state == "completed"
            and not paused
        ):
            self.config.first_run_setup_steps = {
                step: "pending" for step in FIRST_RUN_SETUP_STEPS
            }
            self.config.first_run_setup_step = "devices"
        elif self._exit_state != "in_progress" and (
            paused or self._exit_state == "completed_with_skips"
        ):
            for step in DEFAULT_SETUP_STEPS:
                if self.config.first_run_setup_steps.get(step) == "skipped":
                    self.config.first_run_setup_steps[step] = "pending"
            self.config.first_run_setup_step = next(
                (
                    step
                    for step in DEFAULT_SETUP_STEPS
                    if self.config.first_run_setup_steps.get(step) == "pending"
                ),
                "devices",
            )
        self.config.first_run_setup_state = self._exit_state
        self._advanced_latency_mode = (
            self.config.first_run_setup_step == "latency"
            and self.config.first_run_setup_steps.get("latency") != "completed"
        )
        self._route_check_phase = "speech"
        self._route_check_pending = False
        self._started_processing = False
        self._step_index = self._initial_step_index()
        self._save_progress()
        self._route_check_timer = QTimer(self)
        self._route_check_timer.setSingleShot(True)
        self._route_check_timer.timeout.connect(self._finish_route_check)
        self._route_feedback_timer = QTimer(self)
        self._route_feedback_timer.setInterval(100)
        self._route_feedback_timer.timeout.connect(self._update_route_feedback)

        owner_mute_checkbox = getattr(self.owner, "user_mute_checkbox_action", None)
        if owner_mute_checkbox is not None and hasattr(owner_mute_checkbox, "toggled"):
            owner_mute_checkbox.toggled.connect(self._sync_mute_control)
        self._render_step()
        # The scene's own minimum grows with the text size; the dialog opens at least that wide.
        # Its header stands above the page, which keeps the height it needs.
        scene = self.rootObject()
        minimum_width = max(440, int(scene.property("minimumWidth")))
        self.fit_to_screen(
            preferred_width=max(620, minimum_width),
            preferred_height=660,
            minimum_width=minimum_width,
            minimum_height=340 + int(scene.property("headerHeight")),
        )
        # Only what changes from here on is announced; the first step is read as the window opens.
        self.view_model.announcer.attach(self)

    def _setup_ui(self) -> None:
        input_choice, output_choice = self.owner.input_choice, self.owner.output_choice
        # The dialog holds a snapshot; a device refresh can reorder the owner.
        self._input_identities = [
            input_choice.itemData(index) for index in range(input_choice.count())
        ]
        self._output_identities = [
            output_choice.itemData(index) for index in range(output_choice.count())
        ]
        self.view_model = FirstRunSetupView(
            pause=self.reject,
            back=self._go_back,
            skip=self._skip_step,
            act=self._run_current_step,
            open_latency=self._run_latency_calibration,
            request_mute=self._on_mute_toggled,
            refresh_devices=self._refresh_device_choices,
            open_vb_cable=self._open_vb_cable_download,
            on_output_picked=lambda _index: self._sync_route_warnings(),
            action_labels=ACTION_LABELS,
            inputs=[input_choice.itemText(index) for index in range(input_choice.count())],
            outputs=[output_choice.itemText(index) for index in range(output_choice.count())],
            input_index=input_choice.currentIndex(),
            output_index=output_choice.currentIndex(),
            mute_tip=MUTE_TIP,
            parent=self,
        )
        self.view_model.set_muted(self.owner.engine_session.view.user_muted)
        self.view_model.set_page(
            latencyEnabled=self._run_latency is not None
        )
        register_qml_types()
        reason = load_scene(
            self,
            QML_DIR / "FirstRunSetup.qml",
            quick_theme(),
            {"vm": self.view_model},
            name="Audio setup content",
        )
        if reason is not None:
            # Nothing is connected yet; the half-built window goes with this exception.
            raise FirstRunSetupLoadError(f"The setup view did not load: {reason}")

    def _initial_step_index(self) -> int:
        current = self.config.first_run_setup_step
        if current in DEFAULT_SETUP_STEPS:
            current_index = DEFAULT_SETUP_STEPS.index(current)
            if self.config.first_run_setup_steps.get(current) != "completed":
                return current_index
        for index, step in enumerate(DEFAULT_SETUP_STEPS):
            if self.config.first_run_setup_steps.get(step) != "completed":
                return index
        return len(DEFAULT_SETUP_STEPS) - 1

    @property
    def current_step(self) -> str:
        if self._advanced_latency_mode:
            return "latency"
        return DEFAULT_SETUP_STEPS[self._step_index]

    def _set_route_feedback_active(self, active: bool) -> None:
        if active:
            if not self._route_feedback_timer.isActive():
                self._route_feedback_timer.start()
            self._update_route_feedback()
            return

        self._route_feedback_timer.stop()
        for meter in (self.view_model.input_meter, self.view_model.output_meter):
            meter.decay_timer.stop()

    def _update_route_feedback(self) -> None:
        if self.current_step != "route":
            return
        running = self.owner.processor.is_running()
        for direction, meter in (
            ("input", self.view_model.input_meter),
            ("output", self.view_model.output_meter),
        ):
            if running:
                source_meter = getattr(self.owner, f"{direction}_meter")
                source = self.owner.shell_texts[f"{direction}_health_label"]
                if not getattr(source_meter, "measurement_available", True):
                    meter.set_unavailable()
                elif not getattr(source_meter, "peak_available", True):
                    meter.set_rms_level(source_meter.rms_db)
                else:
                    meter.set_levels(source_meter.rms_db, source_meter.peak_db)
                text, state = source.text, source.state
            else:
                meter.set_unavailable()
                text, state = f"{direction.title()}: --", "idle"
            self.view_model.set_health(direction, text, state)

    def _save_progress(self) -> bool:
        self.config.first_run_setup_step = self.current_step
        try:
            saved = save_config(self.config)
        except (OSError, TypeError, ValueError):
            saved = False
        self._progress_unsaved = not bool(saved)
        return bool(saved)

    def _default_setup_finished(self) -> bool:
        return all(
            self.config.first_run_setup_steps.get(step) in {"completed", "skipped"}
            for step in DEFAULT_SETUP_STEPS
        )

    def _render_step(self) -> None:
        step = self.current_step
        if step != "route":
            self._route_check_timer.stop()
            self._route_check_pending = False
            self._started_processing = False
            self._route_check_phase = "speech"
            self._set_route_feedback_active(False)
        else:
            self._set_route_feedback_active(True)
        title, description, action = STEP_CONTENT[step]
        state = self.config.first_run_setup_steps.get(step, "pending")
        completed_count = sum(
            self.config.first_run_setup_steps.get(default_step) == "completed"
            for default_step in DEFAULT_SETUP_STEPS
        )
        if (
            step == "voice"
            and self._progress_unsaved
            and self._default_setup_finished()
        ):
            action = "Retry save"
        elif step == "route" and self._route_check_phase == "destination":
            action = "Confirm signal"
        self.view_model.set_page(
            title=title,
            description=description,
            progressCount=completed_count,
            progressTotal=len(DEFAULT_SETUP_STEPS),
            progressText=f"{completed_count} of {len(DEFAULT_SETUP_STEPS)} steps completed",
            steps=[self._rail_entry(default_step) for default_step in DEFAULT_SETUP_STEPS],
            devicesShown=step == "devices",
            routeShown=step == "route",
            latencyShown=step != "latency",
            actionText=action,
            backEnabled=self._advanced_latency_mode or self._step_index > 0,
            **({} if step == "route" else {"actionEnabled": True}),
        )
        self._sync_route_warnings()
        self._sync_mute_control()
        if self._progress_unsaved:
            self.view_model.set_status(
                "Progress is unsaved. You can continue, but some steps may need to be "
                "repeated if settings cannot be saved.",
                "warn",
            )
        else:
            self.view_model.set_status(
                "This step was completed. You can run it again or continue."
                if state == "completed"
                else "Ready. Progress is saved if you close this window.",
                "info",
            )

    def _selected_output_is_virtual(self) -> bool:
        if self.current_step == "devices":
            idx = self.view_model.output_index
            outputs = self.view_model.output_names
            name = str(outputs[idx]) if 0 <= idx < len(outputs) else ""
        else:
            name = str(self.owner.output_choice.currentText() or "")
        return is_virtual_cable_name(name)

    def _has_any_virtual_output(self) -> bool:
        return any(is_virtual_cable_name(str(name)) for name in self.view_model.output_names)

    def _sync_route_warnings(self) -> None:
        if sys.platform != "win32":
            self.view_model.set_page(vbCableMissing=False, speakerWarning="")
            return
        vb_missing = not self._has_any_virtual_output()
        if (
            self.current_step in ("devices", "route")
            and self.view_model.output_names
            and not self._selected_output_is_virtual()
        ):
            if self.current_step == "devices":
                speaker_warning = (
                    "Warning: your destination is speakers/headphones, not a virtual cable. "
                    "Discord won't hear AudioForge, and Step 2 may cause mic-to-speaker feedback "
                    "(use headphones or install VB-CABLE first)."
                )
            else:
                speaker_warning = (
                    "Warning: your destination is speakers/headphones, not a virtual cable. "
                    "Testing now may cause mic-to-speaker feedback — mute speakers or use headphones, "
                    "or go back to Step 1 and pick a virtual cable."
                )
        else:
            speaker_warning = ""
        self.view_model.set_page(
            vbCableMissing=vb_missing,
            speakerWarning=speaker_warning,
        )

    @staticmethod
    def _normalize_identity(item: Any) -> DeviceIdentity | None:
        if item is None:
            return None
        if isinstance(item, DeviceIdentity):
            return item
        return DeviceIdentity(
            name=str(getattr(item, "name", "") or ""),
            endpoint_id=str(getattr(item, "endpoint_id", "") or ""),
            name_ordinal=getattr(item, "name_ordinal", None),
            is_default=bool(getattr(item, "is_default", False)),
            direction=str(getattr(item, "direction", "") or ""),
        )

    @classmethod
    def _match_identity_index(cls, identities: list[Any], target: Any) -> tuple[int, bool]:
        """Return ``(index, used_name_fallback)`` preserving exact endpoint IDs first."""
        normalized_target = cls._normalize_identity(target)
        if normalized_target is None:
            return -1, False
        normalized_candidates = [cls._normalize_identity(candidate) for candidate in identities]
        exact = find_identity_index(
            normalized_candidates,
            normalized_target,
            allow_name_fallback=False,
        )
        if exact >= 0:
            return exact, False
        fallback = find_identity_index(
            normalized_candidates,
            normalized_target,
            allow_name_fallback=True,
        )
        if fallback >= 0:
            return fallback, bool(normalized_target.endpoint_id)
        return -1, False

    def _refresh_device_choices(self) -> None:
        processor = getattr(self.owner, "processor", None)
        is_running = getattr(processor, "is_running", None)
        if callable(is_running) and bool(is_running()):
            self._set_status("Stop audio before refreshing the device list.", "warn")
            return
        prev_input = self._picked_identity(self._input_identities, self.view_model.input_index)
        prev_output = self._picked_identity(self._output_identities, self.view_model.output_index)
        refresh = getattr(self.owner, "_refresh_devices", None)
        if callable(refresh):
            try:
                refresh()
            except Exception:
                logger.warning("Device refresh inside setup dialog failed", exc_info=True)
                self._set_status("Could not refresh audio devices.", "warn")
                return
        input_choice, output_choice = self.owner.input_choice, self.owner.output_choice
        self._input_identities = [
            input_choice.itemData(index) for index in range(input_choice.count())
        ]
        self._output_identities = [
            output_choice.itemData(index) for index in range(output_choice.count())
        ]
        matched_input, input_by_name = self._match_identity_index(self._input_identities, prev_input)
        matched_output, output_by_name = self._match_identity_index(self._output_identities, prev_output)
        missing: list[str] = []
        if prev_input is not None and matched_input < 0:
            missing.append(f"microphone '{getattr(prev_input, 'name', '') or 'previous'}'")
        if prev_output is not None and matched_output < 0:
            missing.append(f"output '{getattr(prev_output, 'name', '') or 'previous'}'")
        self.view_model.set_devices(
            inputs=[input_choice.itemText(index) for index in range(input_choice.count())],
            outputs=[output_choice.itemText(index) for index in range(output_choice.count())],
            input_index=(
                matched_input if matched_input >= 0 else input_choice.currentIndex()
            ),
            output_index=(
                matched_output if matched_output >= 0 else output_choice.currentIndex()
            ),
        )
        self._sync_route_warnings()
        refresh_errors = list(getattr(self.owner, "_last_device_refresh_errors", ()) or ())
        if refresh_errors:
            self._set_status(
                "Could not list " + " or ".join(str(e) for e in refresh_errors) + ".",
                "warn",
            )
        elif missing:
            self._set_status(
                "Device list refreshed, but your previously selected "
                + " and ".join(missing)
                + " is no longer uniquely available — please confirm your route.",
                "warn",
            )
        elif input_by_name or output_by_name:
            self._set_status(
                "Device list refreshed (reconnected by device name — please confirm your selection).",
                "warn",
            )
        else:
            self._set_status("Device list refreshed.", "info")

    @staticmethod
    def _open_vb_cable_download() -> None:
        QDesktopServices.openUrl(QUrl("https://vb-audio.com/Cable/"))

    def _rail_entry(self, step: str) -> dict[str, str]:
        state = "current" if step == self.current_step else self.config.first_run_setup_steps.get(step, "pending")
        return {"name": STEP_CONTENT[step][0], "state": state, "word": STEP_STATE_WORDS[state]}

    def _set_status(self, message: str, state: str) -> None:
        if self._progress_unsaved:
            message += " Progress is unsaved."
        self.view_model.set_status(message, state)

    def _on_mute_toggled(self, checked: bool) -> None:
        """Route the onboarding control through the main window's mute owner."""
        self.view_model.set_muted(checked)
        self.owner.user_mute_checkbox_action.setChecked(checked)

    def _sync_mute_control(self, _checked: bool | None = None) -> None:
        """Mirror the live mute owner when a hotkey or tray action changes it."""
        self.view_model.set_muted(self.owner.engine_session.view.user_muted)

    def _picked_identity(self, identities: list, index: int) -> Any:
        return identities[index] if 0 <= index < len(identities) else None

    def _selected_devices_ready(self) -> bool:
        if self.current_step == "devices":
            input_data = self._picked_identity(
                self._input_identities, self.view_model.input_index
            )
            output_data = self._picked_identity(
                self._output_identities, self.view_model.output_index
            )
        else:
            input_data = self.owner.input_choice.currentData()
            output_data = self.owner.output_choice.currentData()
        return (
            coerce_device_identity(input_data) is not None
            and coerce_device_identity(output_data) is not None
        )

    def _apply_selected_devices(self) -> bool:
        input_combo = self.owner.input_choice
        output_combo = self.owner.output_choice
        # The dialog holds a snapshot; a device refresh can reorder the owner.
        input_identity = self._picked_identity(
            self._input_identities, self.view_model.input_index
        )
        output_identity = self._picked_identity(
            self._output_identities, self.view_model.output_index
        )
        if input_identity is None or output_identity is None:
            return False
        input_index = input_combo.findData(input_identity)
        output_index = output_combo.findData(output_identity)
        if input_index < 0 or output_index < 0:
            return False
        route_changed = (
            input_combo.currentIndex() != input_index
            or output_combo.currentIndex() != output_index
        )
        if route_changed and self.owner.processor.is_running():
            self.owner.engine_session.stop_now()
            if self.owner.processor.is_running():
                return False
        input_signals_blocked = input_combo.blockSignals(True)
        output_signals_blocked = output_combo.blockSignals(True)
        try:
            input_combo.setCurrentIndex(input_index)
            output_combo.setCurrentIndex(output_index)
        except (RuntimeError, TypeError, ValueError):
            return False
        finally:
            input_combo.blockSignals(input_signals_blocked)
            output_combo.blockSignals(output_signals_blocked)
        if route_changed:
            self._route_check_phase = "speech"
            self._device_changed()
        return (
            input_combo.currentIndex() == input_index
            and output_combo.currentIndex() == output_index
            and self._selected_devices_ready()
        )

    def _run_current_step(self) -> None:
        step = self.current_step
        if step == "devices":
            if not self._selected_devices_ready():
                self._set_status(
                    "Both a microphone and a destination must be available and selected.",
                    "bad",
                )
                return
            if not self._apply_selected_devices():
                self._set_status(
                    "Those devices are no longer available. Return to the main window, "
                    "refresh the device list, and try again.",
                    "bad",
                )
                return
            self._complete_step("Microphone and destination selected.")
            return
        if step == "route":
            if not self._selected_devices_ready():
                self._route_check_phase = "speech"
                self._set_status(
                    "The selected route is unavailable. Return to step 1.", "bad"
                )
                return
            if self.owner.engine_session.view.user_muted:
                action = (
                    "confirm the destination signal"
                    if self._route_check_phase == "destination"
                    else "run this check"
                )
                self._set_status(
                    f"Output is muted. Turn off Mute output above, then {action}.",
                    "warn",
                )
                return
            if self._route_check_phase == "destination":
                healthy, reason = route_health_reason(
                    self.owner.processor, health_window=self._stream_health
                )
                if not healthy:
                    self._route_check_phase = "speech"
                    self._set_status(reason, "bad")
                    self.view_model.set_page(actionText="Check levels")
                    return
                self._complete_step("You confirmed the destination signal.")
                return
            if not self.owner.processor.is_running():
                self.owner.engine_session.start_now()
                self._started_processing = self.owner.processor.is_running()
            self.view_model.set_page(actionEnabled=False)
            self._route_check_pending = True
            self._set_status("Checking the audio stream...", "info")
            self._route_check_timer.start(750)
            return
        if step == "latency":
            self._run_latency_calibration()
            return
        if step == "voice":
            if self._progress_unsaved and self._default_setup_finished():
                self._finish_setup()
                return
            launcher = self._scene_focus()
            self.hide()
            try:
                applied = bool(self._run_voice_setup())
            except Exception:
                logger.exception("Voice Setup failed inside the first-run setup")
                applied = False
            finally:
                self.show()
                self._restore_scene_focus(launcher)
            if applied:
                self._complete_step(
                    "Voice setup applied settings after downstream validation. "
                    "Check the result in your destination app."
                )
            else:
                self._set_status(
                    "Voice Setup closed without applying a chain. Retry or skip this step.",
                    "warn",
                )

    def _finish_route_check(self) -> None:
        if not self._route_check_pending or self.current_step != "route":
            return
        self._route_check_timer.stop()
        self._route_check_pending = False
        self.view_model.set_page(actionEnabled=True)
        healthy, reason = route_health_reason(
            self.owner.processor, health_window=self._stream_health
        )
        if healthy:
            self._route_check_phase = "destination"
            self._set_status(
                f"{reason} Check your destination app, then confirm that it receives "
                "your microphone signal.",
                "ok",
            )
            self.view_model.set_page(actionText="Confirm signal")
        else:
            self._route_check_phase = "speech"
            self.view_model.set_page(actionText="Check levels")
            self._set_status(reason, "bad")

    def _scene_focus(self) -> QQuickItem | None:
        return self.activeFocusItem()

    def _restore_scene_focus(self, item: QQuickItem | None) -> None:
        """Hiding the dialog drops the scene's focus; give it back to the button that was used."""
        if item is None or not item.isVisible() or not item.isEnabled():
            item = self.rootObject().findChild(QQuickItem, "actionButton")
        if item is not None:
            keyboard = bool(item.property("visualFocus"))  # the focus ring follows the keyboard
            item.forceActiveFocus(Qt.FocusReason.TabFocusReason if keyboard else Qt.FocusReason.OtherFocusReason)

    def _run_latency_calibration(self) -> None:
        self._set_route_feedback_active(False)
        launcher = self._scene_focus()
        self.hide()
        try:
            if self._run_latency is None:
                raise RuntimeError("this setup has no latency calibration to run")
            saved = bool(self._run_latency())
        except Exception:
            logger.exception("Latency calibration failed inside the first-run setup")
            saved = False
        finally:
            self.show()
            self._restore_scene_focus(launcher)
            self._set_route_feedback_active(self.current_step == "route")
        if saved:
            self.config.first_run_setup_steps["latency"] = "completed"
            if self._advanced_latency_mode:
                self._advanced_latency_mode = False
                self._step_index = self._initial_step_index()
            self._save_progress()
            self._render_step()
        else:
            self._set_status(
                "No latency result was saved. Retry when needed, or continue with the "
                "standard setup.",
                "warn",
            )

    def _complete_step(self, message: str) -> None:
        self.config.first_run_setup_steps[self.current_step] = "completed"
        self._set_status(message, "ok")
        self._advance_or_finish()

    def _skip_step(self) -> None:
        self.config.first_run_setup_steps[self.current_step] = "skipped"
        self._advance_or_finish()

    def _advance_or_finish(self) -> None:
        if self._advanced_latency_mode:
            self._advanced_latency_mode = False
            self._step_index = self._initial_step_index()
        elif self._step_index < len(DEFAULT_SETUP_STEPS) - 1:
            self._step_index += 1
        else:
            self._finish_setup()
            return
        self._save_progress()
        self._render_step()

    def _go_back(self) -> None:
        if self._advanced_latency_mode:
            self._advanced_latency_mode = False
        elif self._step_index == 0:
            return
        self._step_index = max(0, self._step_index - 1)
        self._route_check_phase = "speech"
        self._save_progress()
        self._render_step()

    def _finish_setup(self) -> bool:
        skipped = any(
            self.config.first_run_setup_steps.get(step) == "skipped"
            for step in DEFAULT_SETUP_STEPS
        )
        pending = any(
            self.config.first_run_setup_steps.get(step) == "pending"
            for step in DEFAULT_SETUP_STEPS
        )
        if pending:
            if not self._save_progress():
                self._render_step()
                return False
            dialogs.information(
                self,
                "Setup paused",
                "Some steps are still pending. Progress was saved and can be resumed later.",
            )
            return True
        previous_state = self.config.first_run_setup_state
        self.config.first_run_setup_state = (
            "completed_with_skips" if skipped else "completed"
        )
        if not self._save_progress():
            self.config.first_run_setup_state = previous_state
            self._finalized = False
            self._render_step()
            return False
        self._finalized = True
        self.accept()
        return True

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self._set_route_feedback_active(self.current_step == "route")

    def hideEvent(self, event) -> None:
        timer = getattr(self, "_route_check_timer", None)
        if timer is not None:
            timer.stop()
        self._route_check_pending = False
        if hasattr(self, "view_model"):
            self.view_model.set_page(actionEnabled=True)
        if hasattr(self, "_route_feedback_timer"):
            self._set_route_feedback_active(False)
        super().hideEvent(event)

    def closeEvent(self, event: QCloseEvent) -> None:
        self.reject()
        event.accept()

    def reject(self) -> None:
        self._route_check_timer.stop()
        self._route_check_pending = False
        self._set_route_feedback_active(False)
        if self._started_processing and self.owner.processor.is_running():
            self.owner.engine_session.stop_now()
        self._started_processing = False
        if not self._finalized:
            self.config.first_run_setup_state = self._exit_state
            if not self._save_progress():
                self.owner.status_message.showMessage(
                    "Setup progress could not be saved; some steps may need to be repeated",
                    6000,
                )
        super().reject()


__all__ = ["FirstRunSetupDialog", "FirstRunSetupLoadError", "route_health_reason"]
