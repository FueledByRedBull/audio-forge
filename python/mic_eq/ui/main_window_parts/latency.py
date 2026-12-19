"""The measured route latency: its saved profiles, the compensation and the calibration dialog."""
# The methods annotate ``self`` as the window that inherits them, which is not a supertype of the mixin.
# pyright: reportGeneralTypeIssues=false

from typing import TYPE_CHECKING

from ...config import LatencyCalibrationProfile, legacy_latency_profile_key
from .. import dialogs
from ..latency_calibration_dialog import (
    LatencyCalibrationDialog,
    LatencyCalibrationLoadError,
    engine_config_signature,
)
from ..quick_scene import DialogCode
from .shared import logger

if TYPE_CHECKING:
    from ..main_window import MainWindow


class LatencyMixin:
    """Latency profiles for the current device pair and the commands that measure or reset them."""

    def _current_capture_mode(self: "MainWindow") -> str:
        config = getattr(self, "config", None)
        return (
            "exclusive"
            if bool(getattr(config, "input_exclusive_mode", False))
            else "shared"
        )

    def _latency_profile_matches_capture_mode(
        self: "MainWindow", profile: LatencyCalibrationProfile
    ) -> bool:
        if profile.capture_mode is None:
            return True
        if (
            profile.compensation_basis == "measured_live_qpc_route"
            and profile.capture_mode == "shared"
        ):
            return True
        return profile.capture_mode == self._current_capture_mode()

    def _latency_profile_matches_capture_format(
        self: "MainWindow", profile: LatencyCalibrationProfile
    ) -> bool:
        context = profile.capture_format_context
        current = self._current_capture_format_context()
        return (
            context is not None
            and len(context) == len(current)
            and all(
                isinstance(value, int) and not isinstance(value, bool) and value > 0
                for value in context
            )
            and all(
                isinstance(value, int) and not isinstance(value, bool) and value > 0
                for value in current
            )
            and context == current
        )

    def _latency_profile_key(self: "MainWindow") -> str | None:
        return self._current_device_route_key()

    def _legacy_latency_profile_key(self: "MainWindow") -> str:
        input_name = self._device_name_from_identity(
            self._combo_device_identity(self.input_choice)
        )
        output_name = self._device_name_from_identity(
            self._combo_device_identity(self.output_choice)
        )
        return legacy_latency_profile_key(
            input_name or "default-input",
            output_name or "default-output",
        )

    def _current_latency_profile(self: "MainWindow") -> LatencyCalibrationProfile | None:
        key = self._latency_profile_key()
        if key is None:
            return None
        profiles = self.config.latency_calibration_profiles
        profile = profiles.get(key)
        if profile is not None:
            return (
                profile
                if self._latency_profile_matches_capture_format(profile)
                and self._latency_profile_matches_capture_mode(profile)
                else None
            )

        legacy_key = self._legacy_latency_profile_key()
        profile = profiles.get(legacy_key)
        if profile is not None:
            profiles[key] = profile
            if legacy_key != key and legacy_key in profiles:
                del profiles[legacy_key]
            saved = self._save_config_safely()
            if not saved:
                self.status_message.showMessage("Updated latency profile could not be saved", 6000)
        return (
            profile
            if profile is not None
            and self._latency_profile_matches_capture_format(profile)
            and self._latency_profile_matches_capture_mode(profile)
            else None
        )

    def _sync_latency_profile_for_current_devices(
        self: "MainWindow", profile: LatencyCalibrationProfile
    ) -> str:
        key = self._latency_profile_key()
        if key is None:
            raise ValueError(
                "Stable endpoint identity is unavailable for this duplicate-name route"
            )
        if not (
            self._latency_profile_matches_capture_format(profile)
            and self._latency_profile_matches_capture_mode(profile)
        ):
            raise ValueError(
                "Latency calibration result is stale for the current route or format"
            )
        legacy_key = self._legacy_latency_profile_key()
        self.config.latency_calibration_profiles[key] = profile
        if legacy_key != key and legacy_key in self.config.latency_calibration_profiles:
            del self.config.latency_calibration_profiles[legacy_key]
        return key

    def _refresh_latency_profile_engine(
        self: "MainWindow", profile: LatencyCalibrationProfile
    ) -> bool:
        try:
            if not self.processor.is_running():
                return False
            engine_latency_ms = max(0.0, float(self.processor.get_engine_latency_ms()))
            signature = engine_config_signature(self.processor)
        except Exception:
            logger.exception("Failed to refresh engine latency profile")
            return False
        if engine_latency_ms <= 0.0:
            # Right after Start the loop has not published its latency yet.
            return False

        route_latency_ms = max(
            0.0,
            float(profile.route_latency_ms or profile.applied_compensation_ms),
        )
        total_latency_ms = route_latency_ms + engine_latency_ms
        changed = (
            abs(profile.engine_latency_ms - engine_latency_ms) > 0.01
            or abs(profile.total_latency_ms - total_latency_ms) > 0.01
            or profile.engine_config_signature != signature
        )
        if changed:
            profile.engine_latency_ms = engine_latency_ms
            profile.total_latency_ms = total_latency_ms
            profile.engine_config_signature = signature
        return changed

    def _apply_latency_compensation_for_current_devices(self: "MainWindow"):
        compensation_ms = 0.0
        profile = self._current_latency_profile()

        if self.config.use_measured_latency and profile is not None:
            self._refresh_latency_profile_engine(profile)
            route_latency_ms = float(profile.route_latency_ms)
            if route_latency_ms <= 0.0:
                # Compatibility for profiles constructed in-memory by older
                # callers; persisted profiles are migrated by from_dict().
                route_latency_ms = float(profile.applied_compensation_ms)
            compensation_ms = max(0.0, route_latency_ms)

        self.shell_texts["latency_readout_label"].update(data={"measured": compensation_ms > 0.0})
        try:
            self.processor.set_latency_compensation_ms(compensation_ms)
        except Exception:
            logger.exception("Failed to apply latency compensation")

    def _on_use_measured_latency_toggled(self: "MainWindow", enabled: bool):
        self.config.use_measured_latency = bool(enabled)
        self._apply_latency_compensation_for_current_devices()
        saved = self._save_config_safely()
        mode = "enabled" if enabled else "disabled"
        message = f"Measured route delay in latency estimate {mode}"
        if not saved:
            message += "; preference could not be saved"
        self.status_message.showMessage(message, 4000 if saved else 6000)

    def _on_latency_calibration_clicked(self: "MainWindow") -> bool:
        if self._latency_profile_key() is None:
            self.status_message.showMessage(
                "Cannot persist calibration: duplicate device names lack stable endpoint IDs",
                6000,
            )
            return False
        profile = self._current_latency_profile()
        if profile is not None:
            self._refresh_latency_profile_engine(profile)
        existing_profile = profile.to_dict() if profile is not None else None

        try:
            dialog = LatencyCalibrationDialog(
                self,
                existing_profile=existing_profile,
                save_profile=self._on_latency_calibration_saved,
                reset_profile=self._on_latency_calibration_reset,
            )
        except LatencyCalibrationLoadError as error:
            logger.error("Latency calibration did not open: %s", error)
            dialogs.critical(
                self,
                "Latency Calibration",
                "The latency calibration window could not open. The log has the details.",
            )
            return False
        return self._exec_setup_dialog(dialog, commits_edits=False) == DialogCode.Accepted

    def _on_latency_calibration_saved(self: "MainWindow", profile_data: dict) -> bool:
        previous = dict(self.config.latency_calibration_profiles)
        try:
            profile = LatencyCalibrationProfile.from_dict(profile_data)
            self._sync_latency_profile_for_current_devices(profile)
        except ValueError as error:
            self.status_message.showMessage(str(error), 6000)
            return False
        saved = self._save_config_safely()
        if not saved:
            self.config.latency_calibration_profiles = previous
            self.status_message.showMessage("Latency calibration could not be saved; retry saving", 6000)
            return False
        self._apply_latency_compensation_for_current_devices()
        route_latency_ms = float(profile.route_latency_ms)
        if (
            route_latency_ms <= 0.0
            and profile.compensation_basis != "measured_live_qpc_route"
        ):
            route_latency_ms = float(profile.measured_round_trip_ms)
        self.status_message.showMessage(
            f"Measured route latency saved for current device pair ({route_latency_ms:.1f} ms)",
            5000,
        )
        return True

    def _on_latency_calibration_reset(self: "MainWindow") -> bool:
        key = self._latency_profile_key()
        if key is None:
            self._apply_latency_compensation_for_current_devices()
            return False
        legacy_key = self._legacy_latency_profile_key()
        previous = dict(self.config.latency_calibration_profiles)
        removed = False
        for candidate in {key, legacy_key}:
            if candidate in self.config.latency_calibration_profiles:
                del self.config.latency_calibration_profiles[candidate]
                removed = True
        if removed:
            saved = self._save_config_safely()
            if not saved:
                self.config.latency_calibration_profiles = previous
                self.status_message.showMessage("Latency calibration reset could not be saved", 6000)
                return False
        self._apply_latency_compensation_for_current_devices()
        self.status_message.showMessage(
            "Latency calibration reset for current device pair", 4000
        )
        return True
