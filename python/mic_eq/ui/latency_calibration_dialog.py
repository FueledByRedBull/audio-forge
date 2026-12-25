"""Latency calibration dialog for the selected output-to-input route."""

from __future__ import annotations

import json
import logging
import math
import threading
import time
from collections.abc import Callable
from math import gcd
from typing import Any

from PySide6.QtCore import QCoreApplication, QThread, QTimer, Signal, Slot
from PySide6.QtQml import QQmlProperty
from ..analysis.latency_calibration import (
    analyze_latency,
    generate_probe_signal,
    result_to_profile,
)
from ..analysis.signal_processing import resample_poly
from ..analysis.wasapi_qpc_latency import (
    DEFAULT_DURATION_S as LIVE_QPC_DURATION_S,
    INSUFFICIENT_EVENTS_MESSAGE,
    RAW_MODE_INTERFACE_UNAVAILABLE,
    RAW_MODE_REJECTED_FALLBACK,
    measure_live_route_qpc,
)
from ..array_utils import FloatBuffer, FloatInput, as_f32_array, as_f64_array, median_float
from ..runtime_snapshot import RuntimeSnapshot
from . import dialogs
from .components import session_is_ending
from .latency_calibration_view import NO_READINGS, LatencyCalibrationView
from .capture_session import (
    CaptureSession,
    active_device_identities,
    capture_route_context,
    find_processor_owner,
    known_capture_format_context as _known_capture_format_context,
    processor_output_sample_rate as _output_sample_rate,
    processor_sample_rate as _capture_sample_rate,
    restart_processor_for_route,
    route_identities_match,
    selected_device_identities,
)
from .engine_session import AudioLease, AudioUnavailable, EngineBusy, RouteMismatch
from .quick_scene import QML_DIR, DialogCode, SceneDialog, load_scene, quick_theme
from .quick_shell import register_qml_types


logger = logging.getLogger(__name__)


DEBUG = False


def _resample_probe(
    probe: FloatInput, source_rate: int, output_rate: int
) -> FloatBuffer:
    if source_rate == output_rate:
        return as_f32_array(probe)
    divisor = gcd(source_rate, output_rate)
    resampled = resample_poly(
        as_f64_array(probe),
        output_rate // divisor,
        source_rate // divisor,
    )
    return as_f32_array(resampled)


def engine_config_signature(processor: Any) -> str:
    snapshot = RuntimeSnapshot.parse(processor.get_runtime_diagnostics())
    fields = {
        "limiter_enabled": bool(processor.is_limiter_enabled()),
        "input_fixed_buffer_frames": int(snapshot.input_fixed_buffer_frames),
        "noise_enabled": bool(processor.is_rnnoise_enabled()),
        "noise_model": str(processor.get_noise_model()),
        "output_resampler_active": snapshot.output_resampler_active,
        "output_fixed_buffer_frames": int(snapshot.output_fixed_buffer_frames),
        "output_sample_rate": int(processor.output_sample_rate()),
        "processing_sample_rate": int(processor.sample_rate()),
    }
    return json.dumps(fields, sort_keys=True, separators=(",", ":"))


class LatencyCalibrationWorker(QThread):
    """Background worker for CPU-only latency analysis."""

    result_ready = Signal(dict)
    failed = Signal(str)

    def __init__(
        self,
        probe: FloatInput,
        recording: FloatInput,
        sample_rate: int,
        expected_playback_start_ms: float | None = None,
        expected_playback_jitter_ms: float | None = None,
        engine_latency_ms: float = 0.0,
        engine_config_signature: str = "",
    ):
        super().__init__()
        self.probe = probe
        self.recording = recording
        self.sample_rate = sample_rate
        self.expected_playback_start_ms = expected_playback_start_ms
        self.expected_playback_jitter_ms = expected_playback_jitter_ms
        self.engine_latency_ms = engine_latency_ms
        self.engine_config_signature = engine_config_signature
        self._stop_event = threading.Event()

    def run(self):
        try:
            if self._stop_event.is_set():
                return

            analysis = analyze_latency(
                reference_probe=self.probe,
                recorded_signal=self.recording,
                sample_rate=self.sample_rate,
                min_search_ms=5.0,
                max_search_ms=500.0,
                expected_playback_start_ms=self.expected_playback_start_ms,
                expected_playback_jitter_ms=self.expected_playback_jitter_ms,
            )

            if self._stop_event.is_set():
                return

            if not analysis.success:
                self.failed.emit(analysis.message or "Low confidence latency estimate.")
                return

            payload = {
                "analysis": analysis,
                "profile": result_to_profile(
                    analysis,
                    sample_rate=self.sample_rate,
                    engine_latency_ms=self.engine_latency_ms,
                    engine_config_signature=self.engine_config_signature,
                ),
            }
            self.result_ready.emit(payload)
        except Exception as e:
            logger.exception("Latency calibration analysis failed")
            self.failed.emit(f"Latency calibration failed: {type(e).__name__}: {e}")

    def stop(self):
        self._stop_event.set()


class LiveQpcCalibrationWorker(QThread):
    """Background worker for Windows WASAPI QPC live-route latency measurement."""

    progress_changed = Signal(int)
    level_changed = Signal(float)
    status_changed = Signal(str)
    result_ready = Signal(dict)
    failed = Signal(str)

    def __init__(
        self,
        *,
        sample_rate: int,
        input_endpoint_id: str | None = None,
        input_name: str | None = None,
        output_endpoint_id: str | None = None,
        output_name: str | None = None,
        duration_s: float = LIVE_QPC_DURATION_S,
        engine_config_signature: str = "",
        sample_engine_latency: Callable[[], float] | None = None,
        fallback_engine_latency_ms: float = 0.0,
    ):
        super().__init__()
        self.sample_rate = sample_rate
        self.input_endpoint_id = input_endpoint_id
        self.input_name = input_name
        self.output_endpoint_id = output_endpoint_id
        self.output_name = output_name
        self.duration_s = duration_s
        self.engine_config_signature = engine_config_signature
        self._sample_engine_latency = sample_engine_latency
        self._fallback_engine_latency_ms = fallback_engine_latency_ms
        self._stop_event = threading.Event()

    def run(self):
        try:
            if self._stop_event.is_set():
                return
            self.status_changed.emit("Clap or say short words 4-5 times...")
            qpc_analysis, result = measure_live_route_qpc(
                input_endpoint_id=self.input_endpoint_id,
                input_name=self.input_name,
                output_endpoint_id=self.output_endpoint_id,
                output_name=self.output_name,
                duration_s=self.duration_s,
                engine_latency_ms=self._fallback_engine_latency_ms,
                sample_engine_latency=self._sample_engine_latency,
                cancel_event=self._stop_event,
                on_progress=lambda frac: self.progress_changed.emit(int(min(99.0, max(0.0, frac * 100.0)))),
                on_level_db=self.level_changed.emit,
            )
            if self._stop_event.is_set():
                return
            if not result.success:
                self.failed.emit(result.message or INSUFFICIENT_EVENTS_MESSAGE)
                return
            engine_ms = max(0.0, float(result.measured_round_trip_ms) - float(result.route_latency_ms))
            payload = {
                "analysis": result,
                "raw_mode_status": (
                    qpc_analysis.get("input_raw_mode_status")
                    if isinstance(qpc_analysis, dict)
                    else None
                ),
                "raw_mode_hresult": (
                    qpc_analysis.get("input_raw_mode_hresult")
                    if isinstance(qpc_analysis, dict)
                    else None
                ),
                "profile": result_to_profile(
                    result,
                    sample_rate=self.sample_rate,
                    engine_latency_ms=engine_ms,
                    engine_config_signature=self.engine_config_signature,
                ),
            }
            self.result_ready.emit(payload)
        except Exception as e:
            if self._stop_event.is_set():
                return
            logger.exception("Live route QPC latency measurement failed")
            self.failed.emit(f"Live route measurement failed: {type(e).__name__}: {e}")

    def stop(self):
        self._stop_event.set()


class LatencyCalibrationLoadError(RuntimeError):
    """The dialog's Qt Quick scene did not load, so there is nothing to show."""


class LatencyCalibrationDialog(SceneDialog):
    """Dialog that runs and applies latency calibration."""

    def __init__(
        self,
        parent=None,
        existing_profile: dict | None = None,
        *,
        save_profile: Callable[[dict], bool],
        reset_profile: Callable[[], bool],
    ):
        """``save_profile`` stores a measured profile, ``reset_profile`` drops it; both say if that was saved."""
        super().__init__(parent, "Latency Calibration")
        self._save_profile = save_profile
        self._reset_profile = reset_profile

        self.worker: LatencyCalibrationWorker | LiveQpcCalibrationWorker | None = None
        self._capture_session: CaptureSession | None = None
        self._live_recovery_owned = False
        self._previous_live_recovery_suppressed = False
        self._temporarily_disabled_exclusive = False
        self._restore_exclusive_restart_needed = False
        self._close_requested = False
        self._close_result = False
        self._audio_lease: AudioLease | None = None
        self._latest_profile: dict | None = existing_profile
        self._capture_timer = QTimer(self)
        self._capture_timer.setInterval(50)
        self._capture_timer.timeout.connect(self._poll_capture)
        self._probe: FloatInput | None = None
        self._playback_probe: FloatInput | None = None
        self._capture_started_at = 0.0
        self._capture_sample_rate = 0
        self._recording_duration_s = 2.5
        self._playback_delay_s = 0.45
        self._played_probe = False
        self._probe_started = False
        self._probe_started_at: float | None = None
        self._engine_latency_samples: list[float] = []
        self._engine_signature = ""
        self._measurement_route_key: str | None = None
        self._measurement_format_context: tuple[int, int, int, int] | None = None
        self._measurement_context_key: str | None = None
        self._last_measured_capture_mode: str | None = None
        self._last_live_route_used_shared_fallback = False
        owner = find_processor_owner(self.owner)
        if owner is not None:
            context = capture_route_context(owner)
            self._measurement_route_key = context.route_key
            self._measurement_context_key = context.context_key
        if existing_profile is not None:
            self._measurement_format_context = _known_capture_format_context(
                existing_profile.get("capture_format_context")
            )

        self._setup_ui(existing_profile)
        # The scene's own minimum grows with the text size; fit once on load and follow the
        # first layout polish so the collapsed page opens with no scrollbar at any font size.
        self._minimum_width = max(460, int(self.rootObject().property("minimumWidth")))
        self._preferred_width = max(620, self._minimum_width)
        self._last_auto_height = 0
        self._fit_initial_height(force=True)
        follow = self.metaObject().indexOfMethod("_on_preferred_height_changed()")
        QQmlProperty(self.rootObject(), "preferredHeight").connectNotifySignal(self, follow)
        # Only what changes from here on is announced; the first page is read as the window opens.
        self.view_model.announcer.attach(self)

        app = QCoreApplication.instance()
        if app is not None:
            app.aboutToQuit.connect(self._wait_for_worker)

    @Slot()
    def _on_preferred_height_changed(self) -> None:
        self._fit_initial_height(force=False)

    def _fit_initial_height(self, *, force: bool) -> None:
        if not force and (self.view_model.detailsShown or self.height() != self._last_auto_height):
            return
        preferred_height = max(620, int(self.rootObject().property("preferredHeight")) + 4)
        if not force and preferred_height <= self.height():
            return
        self.fit_to_screen(
            preferred_width=self._preferred_width,
            preferred_height=preferred_height,
            minimum_width=self._minimum_width,
            # The intro in the header takes room from the page, which still has to hold the meter and status.
            minimum_height=380,
        )
        self._last_auto_height = self.height()

    def _setup_ui(self, existing_profile: dict | None):
        self.view_model = LatencyCalibrationView(
            run=self._on_run_clicked,
            run_live_route=self._on_live_route_clicked,
            accept=self._on_accept_clicked,
            reset=self._on_reset_clicked,
            close=self._on_close_clicked,
            parent=self,
        )
        self.view_model.set_accept_enabled(existing_profile is not None)
        if existing_profile:
            self._apply_profile_to_labels(existing_profile)

        register_qml_types()
        reason = load_scene(
            self,
            QML_DIR / "LatencyCalibration.qml",
            quick_theme(),
            {"vm": self.view_model},
            name="Latency calibration content",
        )
        if reason is not None:
            # Nothing is connected yet; the half-built window goes with this exception.
            raise LatencyCalibrationLoadError(f"The latency calibration view did not load: {reason}")

    def _on_run_clicked(self):
        if self._close_requested or (self.worker is not None and self.worker.isRunning()):
            self.view_model.set_status("Wait for the previous latency analysis to stop.")
            return
        owner = find_processor_owner(self.owner)
        if owner is None:
            dialogs.critical(self, "Error", "Could not find audio processor.")
            return

        if owner.engine_session.view.user_muted:
            dialogs.information(
                self, "Output muted", "Unmute output before measuring latency."
            )
            return

        self._latest_profile = None
        self._measurement_route_key = None
        self._measurement_format_context = None
        self._measurement_context_key = None
        self._last_measured_capture_mode = None
        self._last_live_route_used_shared_fallback = False
        self._apply_profile_to_labels(None)
        self.view_model.set_accept_enabled(False)

        try:
            lease = owner.engine_session.borrow("latency_calibration")
        except RouteMismatch:
            self._on_worker_failed(
                "Latency calibration requires the selected route to match the active stream."
            )
            return
        except EngineBusy as e:
            dialogs.critical(self, "Audio error", str(e))
            return
        except AudioUnavailable as e:
            dialogs.critical(
                self, "Audio error", f"Failed to start processing: {e}"
            )
            return
        self._audio_lease = lease
        self._last_measured_capture_mode = (
            "exclusive" if self._is_exclusive_mode_enabled(owner) else "shared"
        )
        self._last_live_route_used_shared_fallback = False

        context = capture_route_context(owner)
        self._measurement_route_key = context.route_key
        self._measurement_format_context = context.format_context
        self._measurement_context_key = context.context_key
        if (
            self._measurement_route_key is None
            or self._measurement_format_context is None
        ):
            self._on_worker_failed(
                "Latency calibration requires known input and output sample rates and channels."
            )
            return

        self.view_model.set_run_enabled(False)
        self.view_model.set_accept_enabled(False)
        self.view_model.set_progress(0)
        self.view_model.set_status("Preparing probe...")

        try:
            self._capture_sample_rate = _capture_sample_rate(owner)
            self._probe = generate_probe_signal(
                sample_rate=self._capture_sample_rate,
                duration_ms=80.0,
            )
            self._playback_probe = _resample_probe(
                self._probe,
                self._capture_sample_rate,
                _output_sample_rate(owner),
            )
            self._engine_signature = engine_config_signature(owner.processor)
            self._engine_latency_samples = []
            self._capture_session = CaptureSession(owner.processor, lease)
            self._capture_session.start(self._recording_duration_s)
        except Exception as e:
            self._on_worker_failed(
                f"Latency calibration failed: {type(e).__name__}: {e}"
            )
            return

        self._played_probe = False
        self._probe_started = False
        self._probe_started_at = None
        self._capture_started_at = time.monotonic()
        self._capture_timer.start()

    def _on_live_route_clicked(self):
        if self._close_requested or (self.worker is not None and self.worker.isRunning()):
            self.view_model.set_status("Wait for the previous latency analysis to stop.")
            return
        owner = find_processor_owner(self.owner)
        if owner is None:
            dialogs.critical(self, "Error", "Could not find audio processor.")
            return

        if owner.engine_session.view.user_muted:
            dialogs.information(
                self, "Output muted", "Unmute output before measuring latency."
            )
            return

        self._latest_profile = None
        self._measurement_route_key = None
        self._measurement_format_context = None
        self._measurement_context_key = None
        self._last_measured_capture_mode = None
        self._last_live_route_used_shared_fallback = False
        self._apply_profile_to_labels(None)
        self.view_model.set_accept_enabled(False)

        if not self._prepare_shared_mode_for_live_route(owner):
            return
        self._last_measured_capture_mode = "shared"
        self._last_live_route_used_shared_fallback = bool(
            self._temporarily_disabled_exclusive
        )

        try:
            # Deliberately do NOT mute output: Stream B taps AudioForge's live output.
            lease = owner.engine_session.borrow("latency_live_route")
        except RouteMismatch:
            self._on_worker_failed(
                "Live route measurement requires the selected route to match the active stream."
            )
            return
        except EngineBusy as e:
            self._restore_exclusive_mode(owner)
            dialogs.critical(self, "Audio error", str(e))
            return
        except AudioUnavailable as e:
            self._restore_exclusive_mode(owner)
            dialogs.critical(
                self, "Audio error", f"Failed to start processing: {e}"
            )
            return
        self._audio_lease = lease

        context = capture_route_context(owner)
        self._measurement_route_key = context.route_key
        self._measurement_format_context = context.format_context
        self._measurement_context_key = context.context_key
        if (
            self._measurement_route_key is None
            or self._measurement_format_context is None
        ):
            self._on_worker_failed(
                "Latency calibration requires known input and output sample rates and channels."
            )
            return

        try:
            self._capture_sample_rate = _capture_sample_rate(owner)
            self._engine_signature = engine_config_signature(owner.processor)
            selected_in, selected_out = selected_device_identities(owner)
            active_in, active_out = active_device_identities(owner.processor)
            input_identity = active_in if active_in is not None else selected_in
            output_identity = active_out if active_out is not None else selected_out
            get_suppressed = getattr(owner.processor, "is_recovery_suppressed", None)
            if callable(get_suppressed):
                self._previous_live_recovery_suppressed = bool(get_suppressed())
            set_suppressed = getattr(owner.processor, "set_recovery_suppressed", None)
            if callable(set_suppressed):
                self._live_recovery_owned = True
                set_suppressed(True)
            fallback_engine_ms = 0.0
            try:
                raw_engine_ms = float(owner.processor.get_engine_latency_ms())
                if math.isfinite(raw_engine_ms) and raw_engine_ms >= 0.0:
                    fallback_engine_ms = raw_engine_ms
            except Exception:
                pass
        except Exception as e:
            self._on_worker_failed(
                f"Live route measurement failed: {type(e).__name__}: {e}"
            )
            return

        self.view_model.set_run_enabled(False)
        self.view_model.set_accept_enabled(False)
        self.view_model.set_progress(0)
        if not self._temporarily_disabled_exclusive:
            self.view_model.set_status("Clap or say short words 4-5 times...")

        processor = owner.processor

        def sample_engine_latency() -> float:
            return float(processor.get_engine_latency_ms())

        worker = LiveQpcCalibrationWorker(
            sample_rate=self._capture_sample_rate,
            input_endpoint_id=input_identity.endpoint_id if input_identity is not None else None,
            input_name=input_identity.name if input_identity is not None else None,
            output_endpoint_id=output_identity.endpoint_id if output_identity is not None else None,
            output_name=output_identity.name if output_identity is not None else None,
            duration_s=LIVE_QPC_DURATION_S,
            engine_config_signature=self._engine_signature,
            sample_engine_latency=sample_engine_latency,
            fallback_engine_latency_ms=fallback_engine_ms,
        )
        worker.progress_changed.connect(self.view_model.set_progress)
        worker.level_changed.connect(self._on_level_update)
        worker.status_changed.connect(self.view_model.set_status)
        worker.result_ready.connect(self._on_worker_finished)
        worker.failed.connect(self._on_worker_failed)
        worker.finished.connect(worker.deleteLater)
        worker.finished.connect(lambda w=worker: self._on_thread_finished(w))
        try:
            self.worker = worker
            worker.start()
        except Exception as e:
            self.worker = None
            self._on_worker_failed(
                f"Live route measurement failed: {type(e).__name__}: {e}"
            )

    def _poll_capture(self):
        owner = find_processor_owner(self.owner)
        if owner is None:
            self._on_worker_failed("Could not find audio processor.")
            return

        try:
            elapsed = time.monotonic() - self._capture_started_at
            engine_latency = float(owner.processor.get_engine_latency_ms())
            if math.isfinite(engine_latency) and engine_latency >= 0.0:
                self._engine_latency_samples.append(engine_latency)
            if (not self._probe_started) and elapsed >= self._playback_delay_s:
                self.view_model.set_status("Playing probe signal...")
                self._probe_started = True
                self._probe_started_at = time.monotonic()
                if self._playback_probe is None:
                    self._on_worker_failed("Probe signal is unavailable.")
                    return
                owner.processor.queue_output_probe(self._playback_probe)

            if self._probe_started and owner.processor.is_output_probe_complete():
                self._played_probe = True

            self._on_level_update(float(owner.processor.recording_level_db()))
            progress = int(min(99.0, (elapsed / self._recording_duration_s) * 100.0))
            self.view_model.set_progress(progress)

            if (
                elapsed < self._recording_duration_s
                and not owner.processor.is_recording_complete()
            ):
                return

            self._capture_timer.stop()

            if not self._played_probe:
                self._on_worker_failed("Probe signal was not played.")
                return

            self.view_model.set_status("Analyzing captured signal...")
            session, self._capture_session = self._capture_session, None
            raw = (
                session.stop_recording()
                if session is not None
                else owner.processor.stop_raw_recording()
            )
            if raw is None:
                self._on_worker_failed("Failed to capture recording for calibration.")
                return

            recording = as_f32_array(raw)
            if self._probe_started_at is not None:
                expected_start_ms = max(
                    0.0, (self._probe_started_at - self._capture_started_at) * 1000.0
                )
            else:
                expected_start_ms = self._playback_delay_s * 1000.0
            expected_jitter_ms = max(50.0, float(self._capture_timer.interval()))
            if self._probe is None:
                self._on_worker_failed("Probe signal is unavailable.")
                return
            self.worker = LatencyCalibrationWorker(
                probe=self._probe,
                recording=recording,
                sample_rate=self._capture_sample_rate,
                expected_playback_start_ms=expected_start_ms,
                expected_playback_jitter_ms=expected_jitter_ms,
                engine_latency_ms=(
                    median_float(self._engine_latency_samples)
                    if self._engine_latency_samples
                    else float(owner.processor.get_engine_latency_ms())
                ),
                engine_config_signature=self._engine_signature,
            )
            self.worker.result_ready.connect(self._on_worker_finished)
            self.worker.failed.connect(self._on_worker_failed)
            self.worker.finished.connect(self.worker.deleteLater)
            self.worker.finished.connect(
                lambda worker=self.worker: self._on_thread_finished(worker)
            )
            self.worker.start()
        except Exception as e:
            self._on_worker_failed(
                f"Latency calibration failed: {type(e).__name__}: {e}"
            )

    def _on_level_update(self, rms_db: float):
        self.view_model.level_meter.set_rms_level(rms_db)

    def _on_worker_finished(self, payload: dict):
        if self._close_requested:
            return
        analysis = payload.get("analysis")
        profile = payload.get("profile")
        if not isinstance(profile, dict) or self._measurement_format_context is None:
            self._on_worker_failed("Latency calibration produced no usable format context.")
            return

        profile = dict(profile)
        profile["capture_format_context"] = list(self._measurement_format_context)
        if self._last_measured_capture_mode is not None:
            profile["capture_mode"] = self._last_measured_capture_mode

        self._latest_profile = profile
        self._apply_profile_to_labels(profile)

        self.view_model.set_progress(100)
        ambiguity = (
            float(profile.get("ambiguity_score", 0.0) or 0.0) if profile else 0.0
        )
        raw_mode_status = payload.get("raw_mode_status")
        raw_fallback = raw_mode_status in (
            RAW_MODE_REJECTED_FALLBACK,
            RAW_MODE_INTERFACE_UNAVAILABLE,
        )
        if ambiguity >= 0.75:
            status = (
                "Calibration found the direct path, but echoes are close. Review before accepting."
            )
            if self._last_live_route_used_shared_fallback:
                status += " (Measured in shared mode; Exclusive mode restored.)"
        elif self._last_live_route_used_shared_fallback:
            status = (
                "Calibration succeeded (measured in shared mode; Exclusive mode restored). "
                "Review the values, then select Accept."
            )
        else:
            status = "Calibration succeeded. Review the values, then select Accept."
        if raw_fallback:
            status += " (Note: microphone RAW mode was unavailable; measured in standard shared mode.)"
        self.view_model.set_status(status)
        self.view_model.set_run_enabled(True)
        self.view_model.set_accept_enabled(True)

        if analysis is not None and DEBUG:
            logger.debug(
                "Latency calibration success route=%.2fms conf=%.2f raw_mode=%s",
                analysis.measured_round_trip_ms,
                analysis.confidence,
                raw_mode_status,
            )

        self._teardown_worker()

    def _on_worker_failed(self, message: str):
        if self._close_requested:
            return
        self.view_model.set_status(message)
        self.view_model.set_run_enabled(True)
        self.view_model.set_accept_enabled(self._latest_profile is not None)

        self._teardown_worker()
        self._stop_owned_processor()

    def _apply_profile_to_labels(self, profile: dict | None):
        if not profile:
            self.view_model.set_readings(NO_READINGS)
            return

        directional = profile.get("directional_latency_ms")
        route_latency = float(profile.get("route_latency_ms", 0.0) or 0.0)
        if (
            route_latency <= 0.0
            and profile.get("compensation_basis") != "measured_live_qpc_route"
        ):
            route_latency = float(
                profile.get(
                    "measured_round_trip_ms",
                    profile.get("applied_compensation_ms", 0.0),
                )
                or 0.0
            )
        self.view_model.set_readings(
            {
                "total": f"{profile.get('total_latency_ms', 0.0):.2f} ms",
                "confidence": f"{profile.get('confidence', 0.0):.2f}",
                "roundTrip": f"{profile.get('measured_round_trip_ms', 0.0):.2f} ms",
                "oneWay": (
                    f"{float(directional):.2f} ms"
                    if directional is not None
                    else "Not inferred"
                ),
                "comp": f"{route_latency:.2f} ms",
                "agreement": f"{profile.get('agreement_ms', 0.0):.2f} ms across probes",
                "ambiguity": f"{profile.get('ambiguity_score', 0.0):.2f}",
                "engine": f"{profile.get('engine_latency_ms', 0.0):.2f} ms",
            }
        )

    def _on_accept_clicked(self):
        if not self._latest_profile:
            dialogs.information(self, "No result", "Run calibration first.")
            return

        owner = find_processor_owner(self.owner)
        context = capture_route_context(owner)
        profile_context = _known_capture_format_context(
            self._latest_profile.get("capture_format_context")
        )
        if (
            context.route_key != self._measurement_route_key
            or context.format_context != self._measurement_format_context
            or context.context_key != self._measurement_context_key
            or profile_context != self._measurement_format_context
        ):
            self.view_model.set_status(
                "Calibration is stale because the route or format changed. Run it again."
            )
            return

        if owner is None or not self._save_profile(self._latest_profile):
            self.view_model.set_status(
                "Calibration could not be saved. Check settings-folder access and retry."
            )
            return
        self.accept()

    def _on_reset_clicked(self):
        if find_processor_owner(self.owner) is None or not self._reset_profile():
            self.view_model.set_status("Calibration reset could not be saved. Retry when settings can be saved.")
            return
        self._latest_profile = None
        self._apply_profile_to_labels(None)
        self.view_model.set_accept_enabled(False)
        self.view_model.set_status("Calibration reset. Using estimated latency.")

    def _on_close_clicked(self):
        self.reject()

    def _stop_owned_processor(self):
        if self._audio_lease is not None:
            self._audio_lease.release()

    def _is_exclusive_mode_enabled(self, owner: Any) -> bool:
        get_exclusive = getattr(owner.processor, "is_input_exclusive_mode", None)
        if callable(get_exclusive):
            raw = get_exclusive()
            if isinstance(raw, bool):
                return raw
        config = getattr(owner, "config", None)
        return bool(getattr(config, "input_exclusive_mode", False))

    def _prepare_shared_mode_for_live_route(self, owner: Any) -> bool:
        """Temporarily switch exclusive mic capture to shared mode without altering saved config."""
        if not self._is_exclusive_mode_enabled(owner):
            return True
        set_exclusive = getattr(owner.processor, "set_input_exclusive_mode", None)
        if not callable(set_exclusive):
            return True
        if owner.engine_session.view.in_use:
            return True
        was_running = bool(owner.processor.is_running())
        if was_running:
            has_pickers = hasattr(owner, "input_choice") or hasattr(owner, "output_choice")
            selected = selected_device_identities(owner)
            active = active_device_identities(owner.processor)
            if has_pickers and not route_identities_match(selected, active):
                return True
            target_route = (active[0] or selected[0], active[1] or selected[1])
        else:
            target_route = (None, None)

        self.view_model.set_status(
            "Temporarily switching microphone to shared mode for live route measurement..."
        )
        self._temporarily_disabled_exclusive = True
        self._restore_exclusive_restart_needed = False
        try:
            set_exclusive(False)
            if was_running:
                restart_processor_for_route(owner.processor, target_route, target_route)
                self._restore_exclusive_restart_needed = True
        except Exception as e:
            try:
                set_exclusive(True)
            except Exception:
                logger.warning("Failed to restore exclusive microphone mode", exc_info=True)
            self._temporarily_disabled_exclusive = False
            self._restore_exclusive_restart_needed = False
            self._on_worker_failed(
                f"Could not temporarily switch microphone to shared mode: {type(e).__name__}: {e}"
            )
            return False
        return True

    def _restore_exclusive_mode(self, owner: Any | None = None) -> None:
        if not self._temporarily_disabled_exclusive:
            return
        self._temporarily_disabled_exclusive = False
        restart_needed = self._restore_exclusive_restart_needed
        self._restore_exclusive_restart_needed = False
        if owner is None:
            owner = find_processor_owner(self.owner)
        if owner is None:
            return
        set_exclusive = getattr(owner.processor, "set_input_exclusive_mode", None)
        if not callable(set_exclusive):
            return
        try:
            set_exclusive(True)
        except Exception:
            logger.warning("Failed to restore exclusive microphone mode", exc_info=True)
            return
        if not restart_needed:
            return
        try:
            if not owner.processor.is_running():
                return
            selected = selected_device_identities(owner)
            active = active_device_identities(owner.processor)
            target_route = (active[0] or selected[0], active[1] or selected[1])
            restart_processor_for_route(owner.processor, target_route, target_route)
        except Exception:
            logger.warning(
                "Failed to restart audio stream in exclusive mode after live route measurement",
                exc_info=True,
            )

    def _on_thread_finished(self, worker: LatencyCalibrationWorker | LiveQpcCalibrationWorker) -> None:
        if self.worker is worker:
            self.worker = None
        if self.worker is None:
            self._restore_exclusive_mode()
        if self._close_requested:
            self._finish_close()

    def _teardown_worker(self):
        self._capture_timer.stop()
        owner = find_processor_owner(self.owner)

        if self.worker is not None and self.worker.isRunning():
            self.worker.stop()
        session, self._capture_session = self._capture_session, None
        if session is not None:
            session.cleanup()
        if self._live_recovery_owned and owner is not None:
            set_suppressed = getattr(owner.processor, "set_recovery_suppressed", None)
            if callable(set_suppressed):
                try:
                    set_suppressed(self._previous_live_recovery_suppressed)
                except Exception:
                    logger.warning("Failed to restore audio recovery state", exc_info=True)
            self._live_recovery_owned = False
        if owner is not None:
            try:
                owner.processor.cancel_output_probe()
            except Exception:
                pass
        if self.worker is None:
            self._restore_exclusive_mode(owner)
        self._probe_started = False
        self._played_probe = False

    def _finish_close(self) -> None:
        if not self._close_requested or self.worker is not None:
            return
        self._close_requested = False
        SceneDialog.done(
            self,
            int(DialogCode.Accepted if self._close_result else DialogCode.Rejected),
        )

    # A real method, so Qt drops the aboutToQuit connection when the dialog is destroyed.
    def _wait_for_worker(self) -> None:
        """Keep application shutdown from destroying a running QThread."""
        self._request_close(False)
        if self.worker is not None:
            self.worker.wait()
            self.worker = None
        self._restore_exclusive_mode()

    def _request_close(self, accepted: bool) -> None:
        if self._close_requested:
            return
        self._close_requested = True
        self._close_result = accepted
        self._teardown_worker()
        self._stop_owned_processor()
        if self.worker is not None:
            self.view_model.set_run_enabled(False)
            self.view_model.set_accept_enabled(False)
            self.view_model.set_status("Canceling latency analysis...")
            return
        self._finish_close()

    def closeEvent(self, event):
        if session_is_ending():
            # A veto here would stop Windows from signing out: stop the work, join its thread, close.
            self._wait_for_worker()
            self._finish_close()
            event.accept()
            return
        self._request_close(False)
        event.ignore()

    def reject(self):
        self._request_close(False)

    def accept(self):
        self._request_close(True)
