"""A cancelled latency analysis must finish before its dialog can close."""

from __future__ import annotations

import threading
import time
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
from PySide6.QtCore import QTimer
from PySide6.QtGui import QWindow

from mic_eq.config import DeviceIdentity
from mic_eq.ui import latency_calibration_dialog as latency_ui
from capture_helpers import wired_latency_dialog
from engine_fakes import fake_session


def test_cancel_keeps_running_latency_worker_owned_until_it_stops(qapp, monkeypatch):
    entered = threading.Event()
    release = threading.Event()

    def slow_analysis(**_kwargs):
        entered.set()
        release.wait(5.0)
        return None

    monkeypatch.setattr(latency_ui, "analyze_latency", slow_analysis)
    owner = QWindow()
    processor = Mock()
    setattr(owner, "processor", processor)
    processor.get_engine_latency_ms.return_value = 0.0
    processor.is_output_probe_complete.return_value = True
    processor.recording_level_db.return_value = -40.0
    processor.is_recording_complete.return_value = True
    processor.stop_raw_recording.return_value = np.zeros(48_000, dtype=np.float32)
    dialog = wired_latency_dialog(owner)
    dialog._probe = np.zeros(64, dtype=np.float32)
    dialog._probe_started = True
    dialog._played_probe = True
    dialog._capture_sample_rate = 48_000
    dialog._capture_started_at = time.monotonic() - 3.0
    dialog.show()
    worker = None
    ui_ticks = 0

    def tick():
        nonlocal ui_ticks
        ui_ticks += 1

    timer = QTimer(dialog)
    timer.setInterval(10)
    timer.timeout.connect(tick)
    try:
        dialog._poll_capture()
        worker = dialog.worker
        assert worker is not None and entered.wait(5.0)

        timer.start()
        started = time.monotonic()
        dialog.reject()
        # The old implementation blocked here for 1.5 seconds; the margin tolerates a loaded runner.
        assert time.monotonic() - started < 1.0

        assert worker.isRunning()
        assert dialog.worker is worker
        assert dialog.isVisible()
        assert "cancel" in dialog.view_model.status_text.lower()

        deadline = time.monotonic() + 1.65
        while time.monotonic() < deadline:
            qapp.processEvents()
            time.sleep(0.005)
        assert ui_ticks >= 50
        assert worker.isRunning()
        assert dialog.worker is worker
        assert dialog.isVisible()
        assert "cancel" in dialog.view_model.status_text.lower()

        release.set()
        deadline = time.monotonic() + 5.0
        while dialog.isVisible() and time.monotonic() < deadline:
            qapp.processEvents()
            time.sleep(0.01)
        assert not dialog.isVisible()
    finally:
        timer.stop()
        release.set()
        if worker is not None:
            worker.wait(2_000)
        dialog.close()
        owner.close()


def test_latency_meter_shows_measured_rms_without_inventing_peak(qapp):
    owner = QWindow()
    setattr(owner, "processor", Mock())
    dialog = wired_latency_dialog(owner)
    try:
        dialog._on_level_update(-20.0)

        meter = dialog.view_model.level_meter
        assert meter.rms_db == -20.0
        assert meter.peak_db == meter.DB_MIN
        assert meter.peak_hold_db == meter.DB_MIN
        assert meter.is_clipping is False
    finally:
        dialog.close()
        owner.close()


def _exclusive_live_route_owner():
    mic = DeviceIdentity(name="Mic", endpoint_id="mic-id", direction="input")
    out = DeviceIdentity(name="Cable", endpoint_id="out-id", direction="output")
    state = {"running": True, "exclusive": True}
    events: list[str] = []

    class FakeProc:
        def is_running(self) -> bool:
            return state["running"]

        def is_input_exclusive_mode(self) -> bool:
            return state["exclusive"]

        def set_input_exclusive_mode(self, enabled: bool) -> None:
            state["exclusive"] = bool(enabled)
            events.append(f"exclusive:{enabled}")

        def start(self, *_args, **_kwargs) -> str:
            events.append(f"start:{state['exclusive']}")
            state["running"] = True
            return "started"

        def stop(self) -> None:
            events.append("stop")
            state["running"] = False

        def sample_rate(self) -> int:
            return 48_000

        def output_sample_rate(self) -> int:
            return 48_000

        def get_engine_latency_ms(self) -> float:
            return 10.0

        def get_runtime_diagnostics(self) -> dict:
            return {}

        def is_limiter_enabled(self) -> bool:
            return True

        def is_rnnoise_enabled(self) -> bool:
            return False

        def get_noise_model(self) -> str:
            return "rnnoise"

        def is_recovery_suppressed(self) -> bool:
            return False

        def set_recovery_suppressed(self, _value: bool) -> None:
            pass

        def cancel_output_probe(self) -> None:
            pass

        def get_active_input_device(self) -> str:
            return mic.name

        def get_active_input_device_endpoint_id(self) -> str:
            return mic.endpoint_id or ""

        def get_active_input_device_name_ordinal(self) -> int:
            return 0

        def get_active_output_device(self) -> str:
            return out.name

        def get_active_output_device_endpoint_id(self) -> str:
            return out.endpoint_id or ""

        def get_active_output_device_name_ordinal(self) -> int:
            return 0

    owner = QWindow()
    proc = FakeProc()
    setattr(owner, "processor", proc)
    setattr(owner, "config", SimpleNamespace(input_exclusive_mode=True))
    setattr(owner, "engine_session", fake_session(proc, route=(mic, out)))
    setattr(owner, "_current_device_route_key", lambda: "route")
    setattr(owner, "_current_capture_format_context", lambda: (48_000, 1, 48_000, 2))
    setattr(owner, "_calibration_context_key", lambda: "ctx")
    return owner, state, events


def test_cancel_live_route_defers_exclusive_restore_until_worker_exits(qapp, monkeypatch):
    entered = threading.Event()
    release = threading.Event()

    def slow_live_measure(**kwargs):
        entered.set()
        release.wait(5.0)
        return {"success": False, "message": "cancelled"}, Mock(success=False, message="cancelled")

    monkeypatch.setattr(latency_ui, "measure_live_route_qpc", slow_live_measure)
    owner, state, events = _exclusive_live_route_owner()
    dialog = wired_latency_dialog(owner)
    dialog.show()
    worker = None
    try:
        dialog._on_live_route_clicked()
        worker = dialog.worker
        assert worker is not None and entered.wait(5.0)

        dialog.reject()
        qapp.processEvents()

        # Stream A may still be releasing handles: exclusive must stay off while worker runs.
        assert worker.isRunning()
        assert state["exclusive"] is False
        assert events == ["exclusive:False", "stop", "start:False"]

        release.set()
        deadline = time.monotonic() + 5.0
        while dialog.isVisible() and time.monotonic() < deadline:
            qapp.processEvents()
            time.sleep(0.01)

        assert not dialog.isVisible()
        assert state["exclusive"] is True
        assert events == [
            "exclusive:False",
            "stop",
            "start:False",
            "exclusive:True",
            "stop",
            "start:True",
        ]
    finally:
        release.set()
        if worker is not None:
            worker.wait(2_000)
        dialog.close()
        owner.close()


def test_wait_for_worker_restores_exclusive_mode_after_join(qapp, monkeypatch):
    entered = threading.Event()
    release = threading.Event()

    def slow_live_measure(**kwargs):
        entered.set()
        release.wait(5.0)
        return {"success": False, "message": "cancelled"}, Mock(success=False, message="cancelled")

    monkeypatch.setattr(latency_ui, "measure_live_route_qpc", slow_live_measure)
    owner, state, events = _exclusive_live_route_owner()
    dialog = wired_latency_dialog(owner)
    worker = None
    try:
        dialog._on_live_route_clicked()
        worker = dialog.worker
        assert worker is not None and entered.wait(5.0)

        releaser = threading.Timer(0.15, release.set)
        releaser.start()
        dialog._wait_for_worker()

        assert not worker.isRunning()
        assert dialog.worker is None
        assert state["exclusive"] is True
        assert events == [
            "exclusive:False",
            "stop",
            "start:False",
            "exclusive:True",
            "stop",
            "start:True",
        ]
    finally:
        release.set()
        if worker is not None:
            worker.wait(2_000)
        dialog.close()
        owner.close()


def test_live_route_exclusive_fallback_records_shared_capture_mode_and_accepts(
    qapp, monkeypatch
):
    from mic_eq.analysis.wasapi_qpc_latency import qpc_analysis_to_result

    def fake_measure(**_kwargs):
        analysis = {
            "success": True,
            "total_latency_ms": 74.0,
            "agreement_ms": 0.3,
            "confidence": 0.94,
            "ambiguity_score": 0.12,
            "repetition_count": 4,
            "route_kind": "live_qpc_loopback",
            "message": "ok",
        }
        return analysis, qpc_analysis_to_result(analysis, engine_latency_ms=14.0)

    monkeypatch.setattr(latency_ui, "measure_live_route_qpc", fake_measure)
    owner, state, _events = _exclusive_live_route_owner()
    saved_profiles: list[dict] = []
    setattr(owner, "_on_latency_calibration_saved", lambda profile: (saved_profiles.append(profile) or True))
    dialog = wired_latency_dialog(owner)
    dialog.show()
    try:
        dialog._on_live_route_clicked()
        deadline = time.monotonic() + 5.0
        while dialog.worker is not None and time.monotonic() < deadline:
            qapp.processEvents()
            time.sleep(0.01)
        qapp.processEvents()

        assert state["exclusive"] is True
        assert dialog._latest_profile is not None
        assert dialog._latest_profile["capture_mode"] == "shared"
        assert dialog._latest_profile["ambiguity_score"] == 0.12
        status = dialog.view_model.status_text.lower()
        assert "shared mode" in status
        assert "exclusive mode restored" in status

        dialog._on_accept_clicked()
        assert len(saved_profiles) == 1
        assert saved_profiles[0]["capture_mode"] == "shared"
    finally:
        dialog.close()
        owner.close()
