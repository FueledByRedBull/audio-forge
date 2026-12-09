"""Listening to yourself: the headphone monitor's device, volume and stream."""
# The methods annotate ``self`` as the window that inherits them, which is not a supertype of the mixin.
# pyright: reportGeneralTypeIssues=false

from typing import TYPE_CHECKING

from ...config import DeviceIdentity
from ..device_selection import identity_is_persistable, is_virtual_cable_name
from ..shell_state import ChoiceState
from .shared import _set_checked_quietly, logger

if TYPE_CHECKING:
    from ..main_window import MainWindow


class MonitoringMixin:
    """The "Listen to myself" switch and what keeps its stream in step with the engine."""

    def _preferred_monitor_combo_index(self: "MainWindow", combo: ChoiceState) -> int:
        """Pick the first non-virtual output different from the primary Output."""
        primary = self._combo_device_identity(self.output_choice)
        fallback = -1
        for index in range(combo.count()):
            identity = combo.itemData(index)
            name = identity.name if isinstance(identity, DeviceIdentity) else combo.itemText(index)
            if is_virtual_cable_name(name):
                continue
            same_as_primary = (
                primary is not None
                and isinstance(identity, DeviceIdentity)
                and (
                    (primary.endpoint_id and identity.endpoint_id == primary.endpoint_id)
                    or (not primary.endpoint_id and identity.name == primary.name)
                )
            )
            if not same_as_primary:
                return index
            if fallback < 0:
                fallback = index
        return fallback if fallback >= 0 else (0 if combo.count() > 0 else -1)

    def _apply_monitor_gain(self: "MainWindow", gain: float) -> None:
        clamped = max(0.0, min(1.0, float(gain)))
        setter = getattr(self.processor, "set_monitor_gain", None)
        if callable(setter):
            try:
                setter(clamped)
            except Exception:
                logger.warning("Could not apply monitor gain", exc_info=True)
                self.status_message.showMessage("Could not change the headphone volume.", 6000)

    def _on_monitor_volume_changed(self: "MainWindow", percent: float) -> None:
        gain = max(0.0, min(1.0, float(percent) / 100.0))
        self.config.monitor_volume = gain
        self._apply_monitor_gain(gain)

    def _on_monitor_volume_committed(self: "MainWindow") -> None:
        self._save_config_safely()

    def _on_monitor_device_changed(self: "MainWindow", _index: int) -> None:
        identity = self._combo_device_identity(self.monitor_choice)
        if identity is not None and identity_is_persistable(
            self._combo_identities(self.monitor_choice), identity
        ):
            self.config.monitor_device_identity = identity
            self._save_config_safely()
        monitor_action = self.__dict__.get("monitor_toggle_action")
        if monitor_action is not None and monitor_action.isChecked():
            self._start_live_monitoring()

    def _on_monitor_toggled(self: "MainWindow", checked: bool) -> None:
        if checked:
            self._start_live_monitoring()
        else:
            self._stop_live_monitoring()

    def _start_live_monitoring(self: "MainWindow") -> None:
        monitor_action = self.monitor_toggle_action
        monitor_status = self.monitor_status_text
        if not self.processor.is_running():
            self._reset_monitor_toggle()
            monitor_status.update(text="Start audio first to listen to yourself.", status="warn")
            return
        starter = getattr(self.processor, "start_monitoring", None)
        if not callable(starter):
            self._reset_monitor_toggle()
            monitor_status.update(text="Headphone monitoring is unavailable in this build.", status="warn")
            return
        identity = self._combo_device_identity(self.monitor_choice)
        if identity is None:
            self._reset_monitor_toggle()
            monitor_status.update(text="Choose headphones first.", status="warn")
            return
        self._apply_monitor_gain(self.config.monitor_volume)
        try:
            opened = starter(
                device_name=identity.name,
                device_name_ordinal=identity.name_ordinal,
                device_endpoint_id=identity.endpoint_id,
            )
        except Exception as exc:
            message = str(exc).strip() or "Could not start headphone monitoring."
            # Ensure any previously active monitor stream is also stopped when a
            # device switch is rejected so the UI and native stream never diverge.
            self._stop_live_monitoring(status_message=message)
            self.status_message.showMessage(message, 6000)
            return
        monitor_action.setText("Listening")
        note = f"Listening on {opened}"
        if is_virtual_cable_name(str(opened)):
            note += " (warning: virtual cable selected)"
        monitor_status.update(text=note, status="ok")
        if (
            identity_is_persistable(self._combo_identities(self.monitor_choice), identity)
            and self.config.monitor_device_identity != identity
        ):
            self.config.monitor_device_identity = identity
            self._save_config_safely()

    def _reset_monitor_toggle(self: "MainWindow") -> None:
        monitor_action = self.__dict__.get("monitor_toggle_action")
        if monitor_action is not None:
            _set_checked_quietly(monitor_action, False)
            monitor_action.setText("Listen to myself")

    def _stop_live_monitoring(self: "MainWindow", *, status_message: str = "") -> None:
        stopper = getattr(self.processor, "stop_monitoring", None)
        if callable(stopper):
            try:
                stopper()
            except Exception:
                logger.warning("Could not stop monitor stream", exc_info=True)
                self.status_message.showMessage("Could not stop headphone monitoring.", 6000)
                is_monitoring = getattr(self.processor, "is_monitoring", None)
                if callable(is_monitoring) and is_monitoring():
                    # The stream is still open, so the switch must keep saying so.
                    monitor_action = self.__dict__.get("monitor_toggle_action")
                    if monitor_action is not None:
                        _set_checked_quietly(monitor_action, True)
                        monitor_action.setText("Listening")
                    monitor_status = self.__dict__.get("monitor_status_text")
                    if monitor_status is not None:
                        monitor_status.update(
                            text="Could not turn off headphone monitoring; it is still on.", status="warn"
                        )
                    return
        self._reset_monitor_toggle()
        monitor_status = self.__dict__.get("monitor_status_text")
        if monitor_status is not None:
            monitor_status.update(text=status_message, status="warn" if status_message else "")

    def _reconcile_live_monitoring(self: "MainWindow") -> None:
        """Re-arm headphone monitoring if the toggle is on after an automatic restart."""
        monitor_action = self.__dict__.get("monitor_toggle_action")
        if monitor_action is None or not monitor_action.isChecked():
            return
        engine_session = self.__dict__.get("engine_session")
        if engine_session is not None and engine_session.view.busy is not None:
            return
        if not self.processor.is_running():
            return
        is_monitoring = getattr(self.processor, "is_monitoring", None)
        if callable(is_monitoring) and not is_monitoring():
            self._start_live_monitoring()

    def _poll_monitor_health(self: "MainWindow") -> None:
        monitor_action = self.__dict__.get("monitor_toggle_action")
        if monitor_action is None or not monitor_action.isChecked():
            return
        error_getter = getattr(self.processor, "monitor_error", None)
        if callable(error_getter):
            err = error_getter()
            if err:
                message = f"Headphone monitoring stopped: {err}"
                self._stop_live_monitoring(status_message=message)
                self.status_message.showMessage(message, 6000)
                return
        self._reconcile_live_monitoring()
