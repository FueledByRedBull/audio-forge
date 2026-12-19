"""The device route the window has selected, and the input preferences saved for it."""
# The methods annotate ``self`` as the window that inherits them, which is not a supertype of the mixin.
# pyright: reportGeneralTypeIssues=false

from functools import partial
from typing import TYPE_CHECKING

from ...config import (
    DeviceIdentity,
    build_device_route_key,
    build_input_device_preference_key,
    coerce_device_identity,
)
from ...runtime_snapshot import RuntimeSnapshot
from ..device_selection import identity_is_persistable
from ..input_preferences import (
    InputPreferences,
    RouteSave,
    is_valid_channel_mode,
    is_valid_cleanup_mode,
)
from ..shell_state import ChoiceState
from .shared import NO_DESTINATION_WARNING, logger

if TYPE_CHECKING:
    from ..main_window import MainWindow


class DeviceRouteMixin:
    """Route keys, per-route input preferences and the microphone menu."""

    def _select_input_channel_mode(self: "MainWindow", mode: str) -> None:
        target = mode if is_valid_channel_mode(mode) else "phase_safe_mono"
        index = self.input_channel_mode_choice.findData(target)
        self.input_channel_mode_choice.setCurrentIndex(index if index >= 0 else 0)

    def _apply_input_channel_mode(self: "MainWindow", mode: str) -> None:
        target = mode if is_valid_channel_mode(mode) else "phase_safe_mono"
        try:
            if hasattr(self.processor, "set_input_channel_mode"):
                self.processor.set_input_channel_mode(target)
        except Exception:
            logger.warning("Failed to apply input channel mode", exc_info=True)

    def _select_input_cleanup_mode(self: "MainWindow", mode: str) -> None:
        target = mode if is_valid_cleanup_mode(mode) else "off"
        index = self.input_cleanup_mode_choice.findData(target)
        self.input_cleanup_mode_choice.setCurrentIndex(index if index >= 0 else 0)

    def _apply_input_cleanup_mode(self: "MainWindow", mode: str) -> None:
        target = mode if is_valid_cleanup_mode(mode) else "off"
        try:
            if hasattr(self.processor, "set_input_cleanup_mode"):
                self.processor.set_input_cleanup_mode(target)
        except Exception:
            logger.warning("Failed to apply input cleanup mode", exc_info=True)

    def _apply_input_exclusive_mode(self: "MainWindow", enabled: bool) -> None:
        setter = getattr(self.processor, "set_input_exclusive_mode", None)
        if not callable(setter):
            return
        try:
            setter(bool(enabled))
        except Exception:
            logger.warning("Failed to apply exclusive microphone capture mode", exc_info=True)

    def _on_input_exclusive_mode_toggled(self: "MainWindow", enabled: bool) -> None:
        """Persist and apply opt-in WASAPI exclusive microphone capture."""
        enabled = bool(enabled)
        self.config.input_exclusive_mode = enabled
        self._apply_input_exclusive_mode(enabled)
        self._apply_latency_compensation_for_current_devices()
        saved = self._save_config_safely()
        running = False
        try:
            running = bool(self.processor.is_running())
        except Exception:
            running = False
        if running:
            self.engine_session.request_restart()
            message = (
                "Exclusive microphone capture enabled; restarting audio"
                if enabled
                else "Exclusive microphone capture disabled; restarting audio"
            )
        else:
            message = (
                "Exclusive microphone capture enabled"
                if enabled
                else "Exclusive microphone capture disabled"
            )
        if not saved:
            message += "; preference could not be saved"
        self.status_message.showMessage(message, 4000 if saved else 6000)

    def _current_input_preference_key(self: "MainWindow") -> str | None:
        identity = self._combo_device_identity(self.input_choice)
        if identity is None or not identity_is_persistable(
            self._combo_identities(self.input_choice), identity
        ):
            return None
        return build_input_device_preference_key(identity)

    def _apply_input_preferences_for_current_route(self: "MainWindow") -> None:
        preference = self.input_preferences.lookup(
            self._current_device_route_key(), self._current_input_preference_key()
        )
        self._select_input_channel_mode(preference.channel_mode)
        self._select_input_cleanup_mode(preference.cleanup_mode)
        self._apply_input_channel_mode(preference.channel_mode)
        self._apply_input_cleanup_mode(preference.cleanup_mode)
        if hasattr(self, "config"):
            self.config.input_channel_mode = preference.channel_mode
            self.config.input_cleanup_mode = preference.cleanup_mode

    def _set_route_input_preference(
        self: "MainWindow", *, channel_mode: str, cleanup_mode: str
    ) -> bool:
        """Persist an exact-route override; return false when stable IDs are absent."""
        result = self.input_preferences.set_for_route(
            self._current_device_route_key(),
            channel_mode=channel_mode,
            cleanup_mode=cleanup_mode,
            save=self._save_config_safely,
        )
        if result is RouteSave.NOT_SAVED:
            self.status_message.showMessage("Route input settings could not be saved", 6000)
        if result is not RouteSave.SAVED:
            return False
        self._apply_input_preferences_for_current_route()
        return True

    def _save_current_route_input_preference(self: "MainWindow", _checked: bool = False) -> bool:
        """Save the visible input controls as an exact-route override."""
        channel_mode = self.input_channel_mode_choice.currentData()
        cleanup_mode = self.input_cleanup_mode_choice.currentData()
        if not (
            isinstance(channel_mode, str) and isinstance(cleanup_mode, str)
        ):
            return False
        if self._current_device_route_key() is None:
            self.status_message.showMessage(
                "Connect devices with stable endpoint IDs before saving route input settings",
                5000,
            )
            return False
        if self._set_route_input_preference(
            channel_mode=channel_mode,
            cleanup_mode=cleanup_mode,
        ):
            self.status_message.showMessage(
                "Saved input settings for the current device route", 4000
            )
            return True
        return False

    def _current_device_route_key(self: "MainWindow") -> str | None:
        input_identity = self._combo_device_identity(self.input_choice)
        output_identity = self._combo_device_identity(self.output_choice)
        if input_identity is None or output_identity is None:
            return None
        if not identity_is_persistable(
            self._combo_identities(self.input_choice), input_identity
        ) or not identity_is_persistable(
            self._combo_identities(self.output_choice), output_identity
        ):
            return None
        return build_device_route_key(input_identity, output_identity)

    def _current_capture_format_context(self: "MainWindow") -> tuple[int | None, ...]:
        """Return mutable endpoint format fields used by calibration evidence."""
        input_identity = self._combo_device_identity(self.input_choice)
        output_identity = self._combo_device_identity(self.output_choice)
        context = [
            getattr(input_identity, "sample_rate", None),
            getattr(input_identity, "channels", None),
            getattr(output_identity, "sample_rate", None),
            getattr(output_identity, "channels", None),
        ]
        processor = self.__dict__.get("processor")
        try:
            if processor is not None and processor.is_running():
                snapshot = RuntimeSnapshot.parse(processor.get_runtime_diagnostics())
                for index, value in ((0, snapshot.input_sample_rate), (2, snapshot.output_sample_rate)):
                    if value is not None:
                        rate = int(value)
                        if rate > 0:
                            context[index] = rate
        except Exception:
            logger.debug("Could not read active audio format", exc_info=True)
        return tuple(context)

    def _on_device_changed(self: "MainWindow", changed: ChoiceState | None = None):
        """Save the route; only the picker the user changed, as the other may show a stand-in.

        A saved device that is unplugged leaves its picker on the default device or on nothing,
        and the saved one must still be there when it returns. No ``changed`` saves both.
        """
        if self.__dict__.get("_login_startup_deadline") is not None:
            self._cancel_login_startup()
        self._login_startup = False
        banner = self.shell_texts["device_warning_banner"]
        if banner.text == NO_DESTINATION_WARNING:
            banner.update(shown=False)
        if hasattr(self, "config"):  # Check config is initialized
            if changed is not self.output_choice:
                self._failed_switch_device = ""
                self._set_problem("input_device", None)
                input_identity = self._combo_device_identity(self.input_choice)
                self.config.last_input_device_identity = input_identity
                self.config.last_input_device = self._device_name_from_identity(input_identity)
            if changed is not self.input_choice:
                self._set_problem("output_device", None)
                output_identity = self._combo_device_identity(self.output_choice)
                self.config.last_output_device_identity = output_identity
                self.config.last_output_device = self._device_name_from_identity(output_identity)
            self._apply_input_preferences_for_current_route()
            saved = self._save_config_safely()
            self._apply_latency_compensation_for_current_devices()
            self._apply_bound_preset_for_current_route()
            self._sync_calibration_evidence(force_reset=True)
            if not saved:
                self.status_message.showMessage(
                    "Device route applied for this session, but could not be saved",
                    6000,
                )
            self._update_session_summary()

    def _on_input_channel_mode_changed(self: "MainWindow"):
        """Persist and apply the selected input channel mixdown mode."""
        if not hasattr(self, "config"):
            return
        mode = self.input_channel_mode_choice.currentData()
        if not is_valid_channel_mode(mode):
            mode = "phase_safe_mono"
        cleanup_mode = getattr(self.config, "input_cleanup_mode", "off")
        self.input_preferences.store(
            self._current_device_route_key(),
            self._current_input_preference_key(),
            channel_mode=mode,
            cleanup_mode=cleanup_mode,
        )
        self._apply_input_channel_mode(mode)
        self._save_input_preferences()
        self._sync_calibration_evidence(force_reset=True)

    def _on_input_cleanup_mode_changed(self: "MainWindow"):
        """Persist and apply the selected adaptive input cleanup mode."""
        if not hasattr(self, "config"):
            return
        mode = self.input_cleanup_mode_choice.currentData()
        if not is_valid_cleanup_mode(mode):
            mode = "off"
        channel_mode = getattr(self.config, "input_channel_mode", "phase_safe_mono")
        self.input_preferences.store(
            self._current_device_route_key(),
            self._current_input_preference_key(),
            channel_mode=channel_mode,
            cleanup_mode=mode,
        )
        self._apply_input_cleanup_mode(mode)
        self._save_input_preferences()
        self._sync_calibration_evidence(force_reset=True)

    @property
    def input_preferences(self: "MainWindow") -> InputPreferences:
        """Read and write the input preferences of whatever config the window holds now."""
        return InputPreferences(self.config)

    def _save_input_preferences(self: "MainWindow") -> None:
        saved = self._save_config_safely()
        if not saved:
            self.status_message.showMessage(
                "Input settings applied for this session, but could not be saved", 6000
            )

    def _refresh_choose_microphone_menu(self: "MainWindow") -> None:
        menu = self.choose_microphone_menu
        menu.clear()
        current = self.input_choice.currentIndex()
        for index in range(self.input_choice.count()):
            identity = coerce_device_identity(self.input_choice.itemData(index))
            if identity is None:
                continue
            item = menu.addAction(self.input_choice.itemText(index))
            item.setCheckable(True)
            item.setChecked(index == current)
            item.triggered.connect(partial(self._on_microphone_chosen, identity))
        if menu.isEmpty():
            menu.addAction("No microphones found").setEnabled(False)

    def _on_microphone_chosen(self: "MainWindow", identity: DeviceIdentity, _checked: bool = False) -> None:
        self._cancel_login_startup_for_click()
        self.engine_session.request_input_switch(identity)

    def has_input(self: "MainWindow", identity: DeviceIdentity) -> bool:
        return self._find_combo_index_by_identity(self.input_choice, identity) >= 0

    def select_input(self: "MainWindow", identity: DeviceIdentity) -> None:
        self._select_combo_identity(self.input_choice, identity)
