"""Guided Setup, Auto-EQ, Voice Setup and Test My Sound, and the calibration evidence they leave."""
# The methods annotate ``self`` as the window that inherits them, which is not a supertype of the mixin.
# pyright: reportGeneralTypeIssues=false

import json
import os
from contextlib import nullcontext
from typing import TYPE_CHECKING

from ...diagnostics_export import sanitize_setup_result
from .. import dialogs
from ..calibration_dialog import CalibrationDialog
from ..capture_session import recovery_paused
from ..first_run_setup_dialog import FirstRunSetupDialog, FirstRunSetupLoadError
from ..quick_scene import SceneDialog
from ..voice_setup_dialog import VoiceSetupDialog
from .shared import logger

if TYPE_CHECKING:
    from ..main_window import MainWindow

# Enable debug logging
DEBUG = False


def _exec_and_release(dialog: SceneDialog) -> int:
    """Run a modal dialog, then release its window, which would otherwise outlive the run."""
    try:
        return dialog.exec()
    finally:
        dialog.deleteLater()


class SetupDialogsMixin:
    """Opening the setup dialogs and recording what they applied."""

    def _refresh_calibration_status(self: "MainWindow") -> None:
        from ..calibration_history import calibration_summary

        self.shell_texts["calibration_status_label"].update(text=calibration_summary(self))

    def _sync_calibration_evidence(self: "MainWindow", *, force_reset: bool = False) -> None:
        """Apply calibration-derived DSP state after an explicit state change.

        Rendering calibration status is deliberately read-only. This method is
        called by configuration and route commands so a matching capture keeps
        its noise reference after a tone edit, while a changed route or
        correction clears it explicitly.
        """
        if self.__dict__.get("_calibration_dialog_open") or self.configuration.replaying:
            return
        if not hasattr(self, "config") or not hasattr(self, "compressor_state"):
            return
        from ..calibration_history import current_calibration

        records = getattr(self.config, "calibration_results", ())
        if not records:
            if not force_reset and not self.__dict__.get(
                "_persisted_calibration_active", False
            ):
                return
            result = None
        else:
            result = current_calibration(self, "full_voice_setup")
        reliability = result.noise_reference_reliability if result is not None else 0.0
        current = self.compressor_state.get_settings(
            include_calibration=True
        )
        current_reliability = current["noise_reference_reliability"]
        if current_reliability != reliability:
            self.compressor_state.set_settings(
                {"noise_reference_reliability": reliability}
            )
        self._persisted_calibration_active = result is not None

    def _maybe_show_first_run_setup(self: "MainWindow") -> None:
        if self.__dict__.get("_login_startup", False) or os.environ.get("PYTEST_CURRENT_TEST") or os.environ.get(
            "AUDIOFORGE_SMOKE_TEST"
        ):
            return
        if self.__dict__.get("quick_view_failure") is not None:
            return  # the error screen is what to read now
        if self.config.first_run_setup_state in {"not_started", "in_progress"}:
            self._show_first_run_setup(restart_completed=False)

    def _show_first_run_setup(
        self: "MainWindow", _checked: bool = False, *, restart_completed: bool = True
    ) -> None:
        try:
            dialog = FirstRunSetupDialog(
                self,
                restart_completed=restart_completed,
                device_changed=self._on_device_changed,
                run_voice_setup=self._on_auto_voice_setup_clicked,
                run_latency=self._on_latency_calibration_clicked,
            )
        except FirstRunSetupLoadError as error:
            logger.error("Guided Setup did not open: %s", error)
            dialogs.critical(
                self,
                "Guided Setup",
                "The setup window could not open. The log has the details.",
            )
            return
        _exec_and_release(dialog)

    def _exec_setup_dialog(self: "MainWindow", dialog: SceneDialog, *, commits_edits: bool) -> int:
        """Run a setup dialog inside the configuration's dialog session, the open flag, the recovery pause.

        With ``commits_edits`` the session commits a pending edit first, while calibration
        evidence still syncs, and the dialog's changes become one history entry.
        """
        with self.configuration.dialog_session() if commits_edits else nullcontext():
            self._calibration_dialog_open = True
            try:
                with recovery_paused(self.processor):
                    return _exec_and_release(dialog)
            finally:
                self._calibration_dialog_open = False

    def _on_auto_eq_clicked(self: "MainWindow"):
        """Open Auto-EQ calibration dialog."""
        if DEBUG:
            logger.debug("Auto-EQ button clicked; opening calibration dialog")

        dialog = CalibrationDialog(self, configuration=self.configuration)
        # Connect signal to handle auto-EQ completion (preset save, undo button enable)
        dialog.auto_eq_applied.connect(self.on_auto_eq_applied)
        self._exec_setup_dialog(dialog, commits_edits=True)
        self._sync_calibration_evidence()
        if DEBUG:
            logger.debug("Calibration dialog closed, result=%s", dialog.result())
            is_running = self.processor.is_running()
            logger.debug("After calibration - processor running=%s", is_running)

    def _on_test_my_sound_clicked(self: "MainWindow") -> None:
        from ..listening_comparison_dialog import open_test_my_sound

        open_test_my_sound(self)

    def _on_auto_voice_setup_clicked(self: "MainWindow") -> bool:
        """Open the multi-stage voice setup wizard."""
        dialog = VoiceSetupDialog(self, configuration=self.configuration)
        applied = False

        def on_applied(target_curve: str) -> None:
            nonlocal applied
            applied = True
            self.on_voice_setup_applied(target_curve)

        dialog.setup_applied.connect(on_applied)
        self._exec_setup_dialog(dialog, commits_edits=True)
        self._sync_calibration_evidence()
        return applied

    def record_setup_result(self: "MainWindow", result: dict) -> None:
        """Keep the latest setup outcome for the diagnostics export; the setup dialogs call this."""
        try:
            clean = sanitize_setup_result(result)
        except Exception:
            logger.exception("Setup result could not be recorded")
            return
        if clean is not None:
            self.last_setup_result = clean

    def _calibration_context_key(self: "MainWindow") -> str | None:
        route = self._current_device_route_key()
        if route is None:
            return None
        return json.dumps((
            route,
            self.config.input_channel_mode,
            self.config.input_cleanup_mode,
            self._current_capture_format_context(),
            self._processing_mode(),
        ))

    def on_auto_eq_applied(self: "MainWindow", target_curve: str):
        """
        Handle auto-EQ application completion.

        Shows undo button, prompts for preset save.

        Args:
            target_curve: The target curve used ('broadcast', 'podcast', etc.)
        """
        from ...config import generate_auto_eq_preset_name

        self.configuration.commit_edit(
            label=f"Auto-EQ ({target_curve.title()})",
            source="auto_eq",
        )

        preset_name = generate_auto_eq_preset_name(target_curve)
        self._prompt_save_current_preset(
            title="Save Auto-EQ as Preset?",
            question=(
                f"Save these full processing-chain settings from Auto-EQ as preset "
                f"'{preset_name}'?"
            ),
            preset_name=preset_name,
            description=(
                "Complete processing preset with Auto-EQ using "
                f"the {target_curve.title()} tone preset"
            ),
        )

    def on_voice_setup_applied(self: "MainWindow", target_curve: str):
        """Offer to save the applied voice-setup chain as a preset."""
        self.configuration.commit_edit(
            label=f"Auto Voice Setup ({target_curve.title()})",
            source="voice_setup",
        )
        preset_name = f"Voice Setup {target_curve.title()}"
        self._prompt_save_current_preset(
            title="Save Voice Setup as Preset?",
            question=f"Save these calibrated voice-chain settings as preset '{preset_name}'?",
            preset_name=preset_name,
            description=(
                "Auto-generated voice chain with EQ, gate/VAD, de-esser, and compressor "
                f"tuned for the {target_curve.title()} target"
            ),
        )
