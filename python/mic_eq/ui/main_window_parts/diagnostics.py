"""The meter and diagnostics ticks, the Health page readings and the diagnostics export."""
# The methods annotate ``self`` as the window that inherits them, which is not a supertype of the mixin.
# pyright: reportGeneralTypeIssues=false

import math
import time
from contextlib import nullcontext
from dataclasses import replace
from functools import partial
from typing import TYPE_CHECKING

from PySide6.QtGui import QGuiApplication

from ... import __version__
from ...diagnostics_export import (
    build_diagnostics_snapshot,
    diagnostics_filename,
    write_diagnostics_snapshot,
)
from ...runtime_snapshot import RuntimeSnapshot
from .. import dialogs
from ..device_selection import own_microphone_diagnostics
from ..health import READINGS_UNAVAILABLE, Chip, HealthView, health_summary
from ..shell_specs import HEALTH_DECISION_KEYS, HEALTH_LAYOUT_KEYS, TEXT_SPECS
from .shared import HEALTH_NOT_READ, _compact_shown, logger

if TYPE_CHECKING:
    from ..main_window import MainWindow


def _finite_float(value: object) -> float | None:
    """Return ``value`` as a finite float, or ``None`` if unavailable or non-finite."""
    if value is None:
        return None
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def _has_native_live_telemetry(processor) -> bool:
    """True when ``processor``'s own class defines ``get_live_telemetry`` (not via ``__getattr__``)."""
    return callable(getattr(type(processor), "get_live_telemetry", None))


def _apply_meter_peaks(
    window: "MainWindow",
    input_peak: float | None,
    pre_limiter_peak: float | None,
    output_peak: float | None,
    input_count: int | None,
    output_count: int | None,
    *,
    resumed: bool = False,
) -> None:
    if resumed:
        input_peak = pre_limiter_peak = output_peak = None
        window.input_meter.forget_full_scale_count()
        window.output_meter.forget_full_scale_count()
    window.input_meter.note_peak(input_peak, input_peak, input_count)
    window.output_meter.note_peak(pre_limiter_peak, output_peak, output_count)
    if window.limiter_state.get_applied_settings()["enabled"]:
        # Health calls a limiter holding the output at its ceiling normal, so the
        # marker means a full-scale output only while the limiter is off. Bypass
        # and Raw monitor skip the lookahead limiter, but the final true-peak
        # limiter and the ceiling still apply there.
        window.output_meter.clear_clip_marker()


def _level_reading(processor, name: str) -> float | None:
    """One finite number from the audio engine, or ``None`` when it cannot be read."""
    try:
        value = float(getattr(processor, name)())
    except (AttributeError, OSError, RuntimeError, TypeError, ValueError, OverflowError):
        return None
    return value if math.isfinite(value) else None


class DiagnosticsMixin:
    """What the two timers read from the engine and how the Health page shows it."""

    def _set_health_chip(self: "MainWindow", key: str, text: str, state: str) -> None:
        self.shell_texts[key].update(text=text, status=state)

    def _reset_health_labels(self: "MainWindow", *, running: bool = False) -> None:
        """Clear every Health reading; ``running`` says the stream is up but has no summary yet."""
        startup_message = self.__dict__.get("_login_startup_message", "")
        idle_summary = HEALTH_NOT_READ if running else TEXT_SPECS["health_summary_label"].text
        self._set_health_chip(
            "health_summary_label",
            startup_message or idle_summary,
            "warn" if startup_message else "idle",
        )
        for key in HEALTH_DECISION_KEYS + HEALTH_LAYOUT_KEYS:
            self._set_health_chip(key, TEXT_SPECS[key].text, "idle")
        # What the last reading explained must not outlive it.
        self.shell_texts["health_advice_label"].update(text=TEXT_SPECS["health_advice_label"].text)
        self._set_health_chip("latency_readout_label", TEXT_SPECS["latency_readout_label"].text, "idle")
        for key in (
            "health_summary_label", "recovery_diag_label", "dropped_label", "latency_label", "latency_readout_label",
        ):
            self.shell_texts[key].update(tip=TEXT_SPECS[key].tip)

    def _sync_meter_timer(self: "MainWindow") -> None:
        timer = self.__dict__.get("meter_timer")
        if timer is None or self.engine_session.view.in_use:
            return
        try:
            running = self.processor.is_running()
        except (AttributeError, OSError, RuntimeError):
            running = False
        if running and (self.isVisible() and not self.isMinimized() or _compact_shown(self)):
            if not timer.isActive():
                # The getters kept collecting while the timer was stopped; the
                # first tick must not report that whole gap as new clipping.
                self._note_meter_peaks(partial(_level_reading, self.processor), resumed=True)
                timer.start()
        else:
            timer.stop()
            self._clear_input_analyser()
            if not running:
                self._invalidate_live_meters()

    def _invalidate_live_meters(self: "MainWindow") -> None:
        self._clear_input_analyser()
        if self.__dict__.get("_live_meters_invalidated"):
            return
        self.input_meter.set_unavailable()
        self.output_meter.set_unavailable()
        self.processing_meters.compressor_gr.set_gain_reduction(None)
        self.processing_meters.update_auto_makeup(None, None)
        self.processing_meters.text_states["current_release"].update(text="--")
        self.processing_meters.deesser_gr.set_gain_reduction(None)
        self.processing_meters.limiter_gr.set_gain_reduction(None)
        self.gate_state.update_vad_confidence(None)
        self._live_meters_invalidated = True

    def _update_meters(self: "MainWindow"):
        """Refresh available live measurements; keep recovery on its own timer."""
        if self.engine_session.view.in_use:
            return
        if self.__dict__.get("_hidden_to_tray"):
            is_visible = getattr(self, "isVisible", None)
            visible = bool(is_visible()) if callable(is_visible) else False
            if not visible and not _compact_shown(self):
                try:
                    running = self.processor.is_running()
                except (AttributeError, OSError, RuntimeError):
                    running = False
                if not running:
                    self._invalidate_live_meters()
                    self.health_monitor.memory = replace(
                        self.health_monitor.memory, backend_warning=None
                    )
                    self._reset_health_labels()
                return

        if _has_native_live_telemetry(self.processor):
            snapshot = self._note_meter_peaks(None, return_snapshot=True)
            if snapshot is None or not snapshot.running:
                self._invalidate_live_meters()
                self.health_monitor.memory = replace(self.health_monitor.memory, backend_warning=None)
                self._reset_health_labels()
                return
            self._live_meters_invalidated = False
            self._last_live_telemetry = snapshot
            self.input_meter.set_levels(
                _finite_float(snapshot.input_rms_db),
                _finite_float(snapshot.input_peak_db),
            )
            self.output_meter.set_levels(
                _finite_float(snapshot.output_rms_db),
                _finite_float(snapshot.output_peak_db),
            )
            _apply_meter_peaks(
                self,
                _finite_float(snapshot.input_peak_since_read),
                _finite_float(snapshot.output_pre_limiter_peak_since_read),
                _finite_float(snapshot.output_peak_since_read),
                int(snapshot.input_full_scale_count),
                int(snapshot.output_full_scale_count),
                resumed=False,
            )
            self.processing_meters.compressor_gr.set_gain_reduction(
                _finite_float(snapshot.compressor_gain_reduction_db)
            )
            self.processing_meters.deesser_gr.set_gain_reduction(
                _finite_float(snapshot.deesser_gain_reduction_db)
            )
            release_active = (
                bool(snapshot.compressor_enabled)
                and not bool(snapshot.bypass)
                and not bool(snapshot.raw_monitor)
            )
            release_value = (
                _finite_float(snapshot.compressor_current_release_ms) if release_active else None
            )
            self.processing_meters.text_states["current_release"].update(
                text=f"{release_value:.0f} ms" if release_value is not None else "--"
            )
            auto_makeup_enabled = bool(snapshot.compressor_auto_makeup_enabled)
            self.processing_meters.update_auto_makeup(
                _finite_float(snapshot.compressor_current_lufs) if auto_makeup_enabled else None,
                _finite_float(snapshot.compressor_current_makeup_gain) if auto_makeup_enabled else None,
            )
            vad_prob = _finite_float(snapshot.vad_probability)
            vad_backend = getattr(snapshot, "vad_backend_available", None)
            vad_fresh = getattr(snapshot, "vad_result_fresh", None)
            if (
                vad_backend is not None
                and vad_fresh is not None
                and hasattr(snapshot, "noise_floor_db")
            ):
                self.gate_state.update_vad_confidence(
                    vad_prob,
                    vad_backend_available=bool(vad_backend),
                    vad_result_fresh=bool(vad_fresh),
                    noise_floor_db=_finite_float(snapshot.noise_floor_db),
                    gate_effective_threshold_db=_finite_float(
                        getattr(snapshot, "gate_effective_threshold_db", None)
                    ),
                )
            else:
                self.gate_state.update_vad_confidence(vad_prob)
        else:
            try:
                running = self.processor.is_running()
            except (AttributeError, OSError, RuntimeError):
                running = False
            if not running:
                self._invalidate_live_meters()
                self.health_monitor.memory = replace(self.health_monitor.memory, backend_warning=None)
                self._reset_health_labels()
                return
            self._live_meters_invalidated = False

            reading = partial(_level_reading, self.processor)
            self.input_meter.set_levels(reading("get_input_rms_db"), reading("get_input_peak_db"))
            self.output_meter.set_levels(reading("get_output_rms_db"), reading("get_output_peak_db"))
            self._note_meter_peaks(reading)
            self.processing_meters.compressor_gr.set_gain_reduction(reading("get_compressor_gain_reduction_db"))
            self.processing_meters.deesser_gr.set_gain_reduction(reading("get_deesser_gain_reduction_db"))
            self.processing_meters.update_current_release()
            try:
                auto_makeup_enabled = self.processor.get_compressor_auto_makeup_enabled()
            except (AttributeError, OSError, RuntimeError):
                auto_makeup_enabled = False
            self.processing_meters.update_auto_makeup(
                reading("get_compressor_current_lufs") if auto_makeup_enabled else None,
                reading("get_compressor_current_makeup_gain") if auto_makeup_enabled else None,
            )
            self.gate_state.update_vad_confidence(reading("get_vad_probability"))

        # Every other tick: the analyser needs about 30 readings a second, not 60.
        self._analyser_tick = not self.__dict__.get("_analyser_tick", False)
        if self._analyser_tick:
            self._update_input_analyser()

    def _update_input_analyser(self: "MainWindow") -> None:
        """Read the input spectrum while the Equalizer page is on screen; clear it anywhere else."""
        analyser = self.__dict__.get("input_analyser")
        if analyser is None:
            return
        if (
            self.shell_page.currentIndex() == self.EQUALIZER_PAGE_INDEX
            and self.isVisible()
            and not self.isMinimized()
        ):
            analyser.poll(self.processor)
        else:
            analyser.clear()

    def _clear_input_analyser(self: "MainWindow") -> None:
        analyser = self.__dict__.get("input_analyser")
        if analyser is not None:
            analyser.clear()

    def _note_meter_peaks(
        self: "MainWindow",
        reading,
        *,
        resumed: bool = False,
        return_snapshot: bool = False,
    ):
        """Take the held peaks and full-scale counts into the meter models.

        Destructive peak reads (``get_live_telemetry(consume_peaks=True)`` and
        the legacy ``take_*`` getters) reset what they return, so this is the
        only caller in the app; dialogs and Health read the meter models. With
        ``resumed`` the peaks are taken and dropped and the counts only set a
        new baseline.
        """
        if _has_native_live_telemetry(self.processor):
            try:
                snapshot = self.processor.get_live_telemetry(consume_peaks=True)
            except (AttributeError, OSError, RuntimeError, TypeError, ValueError, OverflowError):
                return None
            if return_snapshot:
                return snapshot
            _apply_meter_peaks(
                self,
                _finite_float(snapshot.input_peak_since_read),
                _finite_float(snapshot.output_pre_limiter_peak_since_read),
                _finite_float(snapshot.output_peak_since_read),
                int(snapshot.input_full_scale_count),
                int(snapshot.output_full_scale_count),
                resumed=resumed,
            )
            return None

        def count(name: str) -> int | None:
            value = reading(name)
            return None if value is None else int(value)

        input_peak = reading("take_input_peak_since_read")
        pre_limiter_peak = reading("take_output_pre_limiter_peak_since_read")
        output_peak = reading("take_output_peak_since_read")
        _apply_meter_peaks(
            self,
            input_peak,
            pre_limiter_peak,
            output_peak,
            count("get_input_full_scale_count"),
            count("get_output_full_scale_count"),
            resumed=resumed,
        )
        return None

    def _update_diagnostics(self: "MainWindow"):
        """Update slower diagnostics and service recovery."""
        if self.engine_session.view.in_use:
            return
        watch = self.__dict__.get("virtual_microphone_watch")
        if watch is not None:
            watch.poll()
        # Before the recovery below, so no restart reopens the loop.
        if self._stop_for_own_microphone():
            return
        if self.__dict__.get("_login_startup_deadline") is not None:
            try:
                self._service_login_startup()
            except Exception:
                logger.exception("Login route restoration failed")
                self._cancel_login_startup("Login stopped: route restoration failed; open AudioForge")
                if self._tray_icon is None or not self._tray_icon.isVisible():
                    app = QGuiApplication.instance()
                    if app is not None:
                        app.exit(1)
        running = self.processor.is_running()
        # What the stopped-state work below reads besides the engine; while it is
        # unchanged, a stopped tick redoes only the recovery service and the summary.
        start_action = self.__dict__.get("start_btn_action")
        stopped_state = None if running else (
            self._restart_pending(),
            self.__dict__.get("_login_startup_deadline") is not None,
            self.__dict__.get("_login_startup_message", ""),
            # Controls left showing a start the engine never reached get resynced.
            start_action is not None and start_action.isEnabled(),
        )
        stopped_changed = stopped_state is None or stopped_state != self.__dict__.get("_stopped_tick_state")
        self._stopped_tick_state = stopped_state
        sync_meters = getattr(self, "_sync_meter_timer", None)
        if callable(sync_meters) and stopped_changed:
            sync_meters()
        if not running:
            self._processing = False
            self.health_monitor.memory = replace(
                self.health_monitor.memory, device_wait_since=None, backend_warning=None
            )
            if stopped_changed:
                self._reset_health_labels()
            # Only service native recovery while stopped if a restart or login
            # wait is actually pending (avoid dispatching worker tasks 4x/sec
            # indefinitely while idle in the tray). If a processor stand-in
            # does not expose is_recovery_requested(), keep polling safely.
            has_recovery_probe = callable(getattr(self.processor, "is_recovery_requested", None))
            pending_work = (
                stopped_changed
                or self._restart_pending()
                or not has_recovery_probe
                or self.__dict__.get("_login_startup_deadline") is not None
            )
            if pending_work:
                self.engine_session.tick()
            is_visible_fn = getattr(self, "isVisible", None)
            is_minimized_fn = getattr(self, "isMinimized", None)
            window_visible = bool(is_visible_fn()) if callable(is_visible_fn) else True
            window_minimized = bool(is_minimized_fn()) if callable(is_minimized_fn) else False
            diag_timer = self.__dict__.get("diagnostics_timer")
            if diag_timer is not None:
                idle_hidden = (
                    not pending_work
                    and (not window_visible or window_minimized)
                )
                target_interval = 1000 if idle_hidden else 250
                if diag_timer.interval() != target_interval:
                    diag_timer.setInterval(target_interval)
            if stopped_changed:
                self._sync_processing_controls()
            elif window_visible and not window_minimized:
                # Route, preset, mode and mute edits made while stopped show here.
                update_summary = getattr(self, "_update_session_summary", None)
                if callable(update_summary):
                    update_summary()
            return

        gate_state = self.__dict__.get("gate_state")
        gate_range_db = (
            float(gate_state.get_settings().get("range_db", 36.0))
            if gate_state is not None
            else 36.0
        )
        reading = self.health_monitor.read(
            self.processor,
            self.input_meter,
            self.output_meter,
            limiter_enabled=bool(self.limiter_state.get_settings()["enabled"]),
            output_muted=self.engine_session.view.output_muted,
            processing=self._processing,
            gate_range_db=gate_range_db,
        )
        diag_timer = self.__dict__.get("diagnostics_timer")
        if diag_timer is not None and diag_timer.interval() != 250:
            diag_timer.setInterval(250)
        if reading is None:
            self.processing_meters.limiter_gr.set_gain_reduction(None)
            self._show_health(READINGS_UNAVAILABLE)
        else:
            limiter = reading[0].get("limiter_gain_reduction_db")
            self.processing_meters.limiter_gr.set_gain_reduction(
                float(limiter) if isinstance(limiter, int | float) else None
            )
            self._show_health(self.health_monitor.judge(*reading, now=time.monotonic()))
        # Missing presentation data must not suppress native recovery service.
        poll_monitor = getattr(self, "_poll_monitor_health", None)
        if callable(poll_monitor):
            poll_monitor()
        self.engine_session.tick()

    def _show_health(self: "MainWindow", view: HealthView) -> None:
        """Render one tick's Health view; ``health.HealthMonitor`` decides it."""
        bridge = self.__dict__.get("quick_bridge")
        overview = bridge.model.get("overview") if bridge is not None else None
        batch = getattr(overview, "batch", None)
        with batch() if callable(batch) else nullcontext():
            if view.reset:
                self._reset_health_labels(running=True)
            for key, chip in view.chips.items():
                self._set_health_chip(key, chip.text, chip.state)
                if chip.tip is not None:
                    self.shell_texts[key].update(tip=chip.tip)
            for message, timeout in view.messages:
                self.status_message.showMessage(message, timeout)
            if view.advice is not None:
                self.shell_texts["health_advice_label"].update(text=view.advice)
            if not view.reset:
                self._update_health_summary()

    def _update_health_summary(self: "MainWindow") -> None:
        """Summarize the worst health chip and say what to do about it."""
        rows = [
            Chip(self.shell_texts[key].text, self.shell_texts[key].state)
            for key in HEALTH_DECISION_KEYS + HEALTH_LAYOUT_KEYS
        ]
        summary = health_summary(rows, mute_error=self.engine_session.view.mute_error)
        self._set_health_chip("health_summary_label", summary.text, summary.state)
        self.shell_texts["health_advice_label"].update(text=summary.tip)
        self.shell_texts["health_summary_label"].update(tip=summary.tip)
        self._update_session_summary()

    def _export_diagnostics(self: "MainWindow") -> None:
        """Export an allowlisted support snapshot off the realtime path."""
        filepath = dialogs.save_file_name(
            self,
            "Export AudioForge Diagnostics",
            diagnostics_filename(__version__),
            ["JSON Files (*.json)", "All Files (*)"],
        )
        if not filepath:
            return

        try:
            runtime = dict(self.processor.get_runtime_diagnostics())
            # Without levels a microphone that delivers silence looks healthy.
            for key in ("input_rms_db", "input_peak_db"):
                try:
                    runtime[key] = float(getattr(self.processor, f"get_{key}")())
                except (AttributeError, OSError, RuntimeError, TypeError, ValueError, OverflowError):
                    runtime[key] = None  # one failed read must not lose the report
            runtime.update(own_microphone_diagnostics())
            preset = self.configuration.current.to_dict()
            snapshot = build_diagnostics_snapshot(
                app_version=__version__,
                runtime_diagnostics=RuntimeSnapshot.parse(runtime),
                config=self.config,
                processing_settings=preset,
                input_device=self._combo_device_identity(self.input_choice),
                output_device=self._combo_device_identity(self.output_choice),
                processing_sample_rate_hz=int(self.processor.sample_rate()),
                output_sample_rate_hz=int(self.processor.output_sample_rate()),
                running=bool(self.processor.is_running()),
                setup_result=self.last_setup_result,
                interface=self._interface_snapshot(),
            )
            write_diagnostics_snapshot(filepath, snapshot)
        except Exception:
            logger.exception("Diagnostics export failed")
            dialogs.critical(
                self,
                "Diagnostics Export Failed",
                "AudioForge could not create the diagnostics file. Check that the folder "
                "is writable and has free space, then try again.",
            )
            return

        self.status_message.showMessage("Privacy-safe diagnostics exported", 4000)
        text = (
            "The snapshot was saved without raw audio, device names, "
            "environment variables, secrets, or arbitrary paths."
        )
        if snapshot["setup_result"] is not None:
            text += (
                " It lists the outcome, reason codes and numbers of your last Voice Setup or "
                "Auto-EQ run, but not the messages shown to you."
            )
        dialogs.information(self, "Diagnostics Exported", text)

    def _interface_snapshot(self: "MainWindow") -> dict[str, str | None]:
        """Which view is showing and why, as fixed words for the diagnostics export."""
        if "quick_bridge" in self.__dict__:
            from ..quick_shell import graphics_api

            return {"view": "quick", "classic_reason": "none", "graphics_api": graphics_api(self)}
        return {
            "view": "error",
            "classic_reason": self.quick_view_failure,
            "graphics_api": self.quick_view_graphics_api,
        }

    def _reset_dropped_samples(self: "MainWindow"):
        """Reset the dropped samples counter."""
        if self.processor:
            self.processor.reset_dropped_samples()
            self.status_message.showMessage("Dropped-sample count reset to zero", 3000)
