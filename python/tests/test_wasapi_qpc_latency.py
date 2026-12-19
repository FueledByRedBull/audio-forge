"""Unit tests for Windows WASAPI QPC live route latency measurement and UI wiring."""

from __future__ import annotations

import threading
import time
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import Mock

import numpy as np
import pytest
from PySide6.QtGui import QWindow

from mic_eq.analysis.latency_calibration import result_to_profile
from mic_eq.analysis.wasapi_qpc_latency import (
    DEVICE_IN_USE_MESSAGE,
    INSUFFICIENT_EVENTS_MESSAGE,
    QpcStream,
    _ComError,
    analyze_qpc_streams,
    find_paired_virtual_cable_capture_endpoint,
    qpc_analysis_to_result,
)
from mic_eq.config import DeviceIdentity, LatencyCalibrationProfile
from mic_eq.runtime_snapshot import RuntimeSnapshot
from mic_eq.ui import latency_calibration_dialog as latency_ui
from mic_eq.ui.health import HealthMemory, HealthReadings, runtime_health
from mic_eq.ui.latency_calibration_view import LatencyCalibrationView
from capture_helpers import wired_latency_dialog
from engine_fakes import fake_session


def _make_stream_pair(
    delay_ms: float,
    *,
    rate_a: int = 48_000,
    rate_b: int = 48_000,
    duration_s: float = 5.0,
    event_times_s: tuple[float, ...] = (0.6, 1.4, 2.2, 3.0, 3.8),
    attenuate_b: float = 1.0,
    invert_b: bool = False,
    noise_sigma: float = 0.0005,
    t0_b_offset_s: float = 0.0,
    seed: int = 1234,
) -> tuple[QpcStream, QpcStream]:
    rng = np.random.default_rng(seed)
    n_a = int(round(duration_s * rate_a))
    n_b = int(round(duration_s * rate_b))
    sig_a = rng.normal(0.0, noise_sigma, n_a).astype(np.float32)
    sig_b = rng.normal(0.0, noise_sigma, n_b).astype(np.float32)

    burst_s = 0.032
    for idx, t_sec in enumerate(event_times_s):
        burst_len_a = int(round(burst_s * rate_a))
        t_local_a = np.arange(burst_len_a, dtype=np.float64) / rate_a
        env_a = np.hanning(burst_len_a)
        # Distinct amplitude modulation so envelope correlation has a sharp peak.
        am_a = 0.55 + 0.45 * np.sin(2.0 * np.pi * (95.0 + 17.0 * idx) * t_local_a)
        burst_noise = rng.standard_normal(burst_len_a)
        carrier_a = np.sin(2.0 * np.pi * 620.0 * t_local_a) + 0.5 * burst_noise
        burst_a = (0.35 * carrier_a * env_a * am_a).astype(np.float32)

        start_a = int(round(t_sec * rate_a))
        if start_a + burst_len_a <= n_a:
            sig_a[start_a : start_a + burst_len_a] += burst_a

        burst_len_b = int(round(burst_s * rate_b))
        t_local_b = np.arange(burst_len_b, dtype=np.float64) / rate_b
        env_b = np.hanning(burst_len_b)
        am_b = 0.55 + 0.45 * np.sin(2.0 * np.pi * (95.0 + 17.0 * idx) * t_local_b)
        # Simulate DSP phase/spectral changes (e.g. DeepFilter + EQ + polarity flip).
        if invert_b:
            carrier_b = np.cos(2.0 * np.pi * 880.0 * t_local_b)
        elif burst_len_b == burst_len_a:
            carrier_b = np.sin(2.0 * np.pi * 620.0 * t_local_b) + 0.5 * burst_noise
        else:
            carrier_b = np.sin(2.0 * np.pi * 620.0 * t_local_b) + 0.5 * rng.standard_normal(burst_len_b)
        sign = -1.0 if invert_b else 1.0
        burst_b = (sign * attenuate_b * 0.35 * carrier_b * env_b * am_b).astype(np.float32)

        # Place B using exact sample-fractional timing relative to B's QPC clock origin.
        t_event_b = t_sec + delay_ms / 1000.0 - t0_b_offset_s
        exact_start_b = t_event_b * rate_b
        base_b = int(np.floor(exact_start_b))
        frac = exact_start_b - base_b
        if 0 <= base_b and base_b + burst_len_b + 1 < n_b:
            sig_b[base_b : base_b + burst_len_b] += burst_b * (1.0 - frac)
            sig_b[base_b + 1 : base_b + 1 + burst_len_b] += burst_b * frac

    pkt_a = np.arange(0, n_a, 480, dtype=np.int64)
    pkt_b = np.arange(0, n_b, 480, dtype=np.int64)
    stream_a = QpcStream("a", rate_a, sig_a, pkt_a, pkt_a.astype(np.float64) / rate_a)
    stream_b = QpcStream(
        "b",
        rate_b,
        sig_b,
        pkt_b,
        t0_b_offset_s + pkt_b.astype(np.float64) / rate_b,
    )
    return stream_a, stream_b


@pytest.mark.parametrize("delay_ms", [65.0, 128.5])
def test_analyze_qpc_streams_recovers_exact_delay(delay_ms: float) -> None:
    stream_a, stream_b = _make_stream_pair(delay_ms)
    analysis = analyze_qpc_streams(stream_a, stream_b)

    assert analysis["success"] is True
    assert analysis["total_latency_ms"] == pytest.approx(delay_ms, abs=0.5)
    assert analysis["agreement_ms"] < 0.5
    assert analysis["confidence"] >= 0.85
    assert analysis["repetition_count"] == 5


def test_analyze_qpc_streams_tolerates_attenuation_and_spectral_change() -> None:
    stream_a, stream_b = _make_stream_pair(
        92.5,
        rate_a=44_100,
        rate_b=48_000,
        attenuate_b=0.25,
        invert_b=True,
        t0_b_offset_s=0.013,
    )
    analysis = analyze_qpc_streams(
        stream_a,
        stream_b,
        route_kind="live_qpc_virtual_cable",
    )

    assert analysis["success"] is True
    assert analysis["route_kind"] == "live_qpc_virtual_cable"
    assert analysis["total_latency_ms"] == pytest.approx(92.5, abs=0.5)
    assert analysis["confidence"] >= 0.7
    assert analysis["repetition_count"] == 5


def test_analyze_qpc_streams_reports_insufficient_events_clearly() -> None:
    rate = 48_000
    n = rate * 3
    pkts = np.arange(0, n, 480, dtype=np.int64)
    times = pkts.astype(np.float64) / rate
    silence = np.zeros(n, dtype=np.float32)
    stream_a = QpcStream("a", rate, silence, pkts, times)
    stream_b = QpcStream("b", rate, silence, pkts, times)

    analysis = analyze_qpc_streams(stream_a, stream_b)
    assert analysis["success"] is False
    assert analysis["message"] == INSUFFICIENT_EVENTS_MESSAGE
    assert analysis["repetition_count"] == 0


def test_find_paired_virtual_cable_capture_endpoint() -> None:
    captures = [
        {"id": "cap-mic", "name": "Razer Seiren Mini (USB Audio)"},
        {"id": "cap-cable", "name": "CABLE Output (VB-Audio Virtual Cable)"},
        {"id": "cap-cable-a", "name": "CABLE-A Output (VB-Audio Cable A)"},
        {"id": "cap-vm", "name": "VoiceMeeter Output (VB-Audio VoiceMeeter VAIO)"},
    ]

    assert (
        find_paired_virtual_cable_capture_endpoint(
            "CABLE Input (VB-Audio Virtual Cable)", captures
        )
        == captures[1]
    )
    assert (
        find_paired_virtual_cable_capture_endpoint(
            "CABLE In 16ch (VB-Audio Virtual Cable)", captures
        )
        == captures[1]
    )
    assert (
        find_paired_virtual_cable_capture_endpoint(
            "CABLE-A Input (VB-Audio Cable A)", captures
        )
        == captures[2]
    )
    assert (
        find_paired_virtual_cable_capture_endpoint(
            "VoiceMeeter Input (VB-Audio VoiceMeeter VAIO)", captures
        )
        == captures[3]
    )
    assert (
        find_paired_virtual_cable_capture_endpoint(
            "Speakers (Realtek(R) Audio)", captures
        )
        is None
    )


def test_qpc_result_to_profile_preserves_measured_total_latency() -> None:
    analysis = {
        "success": True,
        "total_latency_ms": 84.5,
        "agreement_ms": 0.4,
        "confidence": 0.93,
        "repetition_count": 5,
        "route_kind": "live_qpc_virtual_cable",
        "message": "ok",
    }
    result = qpc_analysis_to_result(analysis, engine_latency_ms=24.5)
    assert result.route_latency_ms == pytest.approx(60.0)
    assert result.applied_compensation_ms == pytest.approx(60.0)
    assert result.measured_round_trip_ms == pytest.approx(84.5)
    assert result.directional_latency_ms == pytest.approx(84.5)
    assert result.compensation_basis == "measured_live_qpc_route"
    assert result.route_kind == "live_qpc_virtual_cable"

    profile_dict = result_to_profile(
        result,
        sample_rate=48_000,
        engine_latency_ms=24.5,
        engine_config_signature='{"noise_model":"deepfilter"}',
    )
    assert profile_dict["route_latency_ms"] + profile_dict["engine_latency_ms"] == pytest.approx(84.5)
    assert profile_dict["total_latency_ms"] == pytest.approx(84.5)

    parsed = LatencyCalibrationProfile.from_dict(profile_dict)
    assert parsed.route_kind == "live_qpc_virtual_cable"
    assert parsed.compensation_basis == "measured_live_qpc_route"
    assert parsed.route_latency_ms == pytest.approx(60.0)
    assert parsed.total_latency_ms == pytest.approx(84.5)


def test_qpc_result_with_route_zero_does_not_double_count_engine_latency() -> None:
    analysis = {
        "success": True,
        "total_latency_ms": 20.0,
        "agreement_ms": 0.2,
        "confidence": 0.9,
        "repetition_count": 4,
        "route_kind": "live_qpc_loopback",
        "message": "ok",
    }
    result = qpc_analysis_to_result(analysis, engine_latency_ms=25.0)
    assert result.route_latency_ms == 0.0
    profile_dict = result_to_profile(result, sample_rate=48_000, engine_latency_ms=25.0)
    assert profile_dict["route_latency_ms"] == 0.0
    assert profile_dict["total_latency_ms"] == 25.0
    parsed = LatencyCalibrationProfile.from_dict(profile_dict)
    assert parsed.route_latency_ms == 0.0
    assert parsed.total_latency_ms == 25.0


def _find_item(root: Any, name: str) -> Any:
    for child in root.childItems():
        if child.objectName() == name:
            return child
        found = _find_item(child, name)
        if found is not None:
            return found
    return None


def test_live_route_button_runs_unmuted_and_populates_review(qapp, monkeypatch) -> None:
    entered = threading.Event()

    def fake_measure(**kwargs):
        entered.set()
        kwargs["on_level_db"](-24.0)
        kwargs["on_progress"](0.6)
        analysis = {
            "success": True,
            "total_latency_ms": 78.0,
            "agreement_ms": 0.3,
            "confidence": 0.91,
            "repetition_count": 5,
            "route_kind": "live_qpc_virtual_cable",
            "message": "ok",
        }
        return analysis, qpc_analysis_to_result(analysis, engine_latency_ms=28.0)

    monkeypatch.setattr(latency_ui, "measure_live_route_qpc", fake_measure)
    owner: Any = QWindow()
    processor = Mock()
    processor.is_running.return_value = False
    processor.sample_rate.return_value = 48_000
    processor.output_sample_rate.return_value = 48_000
    processor.get_engine_latency_ms.return_value = 28.0
    processor.get_runtime_diagnostics.return_value = {}
    processor.is_limiter_enabled.return_value = True
    processor.is_rnnoise_enabled.return_value = True
    processor.get_noise_model.return_value = "rnnoise"
    processor.is_recovery_suppressed.return_value = False
    owner.processor = processor
    owner.engine_session = fake_session(processor)
    owner._current_device_route_key = lambda: "route"
    owner._current_capture_format_context = lambda: (48_000, 1, 48_000, 2)
    owner._calibration_context_key = lambda: "ctx"

    dialog = wired_latency_dialog(owner)
    dialog.show()
    qapp.processEvents()
    try:
        dialog._on_live_route_clicked()
        assert entered.wait(5.0)
        deadline = time.monotonic() + 5.0
        while dialog.worker is not None and time.monotonic() < deadline:
            qapp.processEvents()
            time.sleep(0.01)
        qapp.processEvents()

        # Live route measurement MUST leave output unmuted.
        processor.set_output_mute.assert_not_called()
        assert dialog._latest_profile is not None
        assert dialog._latest_profile["compensation_basis"] == "measured_live_qpc_route"
        assert dialog._latest_profile["total_latency_ms"] == pytest.approx(78.0)
        assert dialog._latest_profile["route_latency_ms"] == pytest.approx(50.0)
        assert dialog.view_model.acceptEnabled is True
        assert dialog.view_model.progress == 100
        readings = cast(dict[str, str], dialog.view_model.property("readings"))
        assert readings["total"] == "78.00 ms"
        assert readings["comp"] == "50.00 ms"
    finally:
        dialog.close()
        owner.deleteLater()
        qapp.processEvents()


def test_live_route_button_respects_view_model_command(qapp, monkeypatch) -> None:
    calls: list[str] = []
    model = LatencyCalibrationView(
        run=lambda: calls.append("run"),
        run_live_route=lambda: calls.append("live"),
        accept=lambda: calls.append("accept"),
        reset=lambda: calls.append("reset"),
        close=lambda: calls.append("close"),
        live_route_supported=True,
    )
    assert model.liveRouteSupported is True
    model.runLiveRoute()
    assert calls == ["live"]

    called: list[str] = []
    monkeypatch.setattr(
        latency_ui.LatencyCalibrationDialog,
        "_on_live_route_clicked",
        lambda _self: called.append("live"),
    )
    owner: Any = QWindow()
    owner.processor = Mock()
    dialog = wired_latency_dialog(owner)
    try:
        button = _find_item(dialog.rootObject(), "liveRouteButton")
        assert button is not None
        assert button.property("text") == "Measure live route"
        if dialog.view_model.liveRouteSupported:
            dialog.show()
            qapp.processEvents()
            dialog.view_model.runLiveRoute()
            assert called == ["live"]
    finally:
        dialog.close()
        owner.deleteLater()
        qapp.processEvents()


def test_health_latency_tooltip_reports_input_latency_and_exclusive_mode() -> None:
    readings = HealthReadings(latency_ms=25.0, dsp_time_ms=1.2, input_buf=128, rnnoise_buf=64)

    active_snap = RuntimeSnapshot.parse(
        {
            "output_device_buffer_known": True,
            "input_device_latency_ms": 9.4,
            "input_exclusive_mode_requested": True,
            "input_exclusive_mode_active": True,
            "input_exclusive_mode_failure_code": 0,
        }
    )
    active_report = runtime_health(
        active_snap, readings, recent_events=frozenset(), memory=HealthMemory(), now=1.0
    )
    active_tip = active_report.chips["latency_label"].tip or ""
    assert "Input device latency: 9.4 ms." in active_tip
    assert "Exclusive capture active." in active_tip

    fallback_snap = RuntimeSnapshot.parse(
        {
            "output_device_buffer_known": True,
            "input_device_latency_ms": 21.0,
            "input_exclusive_mode_requested": True,
            "input_exclusive_mode_active": False,
            "input_exclusive_mode_failure_code": 0x8889000E,
        }
    )
    fallback_report = runtime_health(
        fallback_snap, readings, recent_events=frozenset(), memory=HealthMemory(), now=1.0
    )
    fallback_tip = fallback_report.chips["latency_label"].tip or ""
    assert "Input device latency: 21.0 ms." in fallback_tip
    assert "shared mode" in fallback_tip.lower()


@pytest.mark.parametrize("hr", [0x8889000A, -2004287478])
def test_com_error_translates_device_in_use_hresult(hr: int) -> None:
    err = _ComError("IAudioClient::Initialize", hr)
    assert str(err) == DEVICE_IN_USE_MESSAGE
    assert "0x" not in str(err)
    assert "exclusive mode" in str(err).lower()
    assert err.hr == hr


def test_com_error_preserves_other_hresults() -> None:
    err = _ComError("IAudioClient::Initialize", -2004287474)
    assert "0x8889000E" in str(err)
    assert "IAudioClient::Initialize" in str(err)


def _make_exclusive_owner(*, running: bool = True, exclusive: bool = True):
    mic = DeviceIdentity(name="Mic", endpoint_id="mic-id", direction="input")
    out = DeviceIdentity(name="Cable", endpoint_id="out-id", direction="output")
    events: list[str] = []
    state = {"running": running, "exclusive": exclusive}

    class FakeExclusiveProcessor:
        def is_running(self) -> bool:
            return state["running"]

        def is_input_exclusive_mode(self) -> bool:
            return state["exclusive"]

        def set_input_exclusive_mode(self, enabled: bool) -> None:
            state["exclusive"] = bool(enabled)
            events.append(f"exclusive:{enabled}")

        def start(self, *_args: Any, **_kwargs: Any) -> str:
            events.append(f"start(exclusive={state['exclusive']})")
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
            return 20.0

        def get_runtime_diagnostics(self) -> dict[str, Any]:
            return {}

        def is_limiter_enabled(self) -> bool:
            return True

        def is_rnnoise_enabled(self) -> bool:
            return True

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

    owner: Any = QWindow()
    processor = FakeExclusiveProcessor()
    owner.processor = processor
    owner.config = SimpleNamespace(input_exclusive_mode=exclusive)
    owner.engine_session = fake_session(processor, route=(mic, out))
    owner._current_device_route_key = lambda: "route"
    owner._current_capture_format_context = lambda: (48_000, 1, 48_000, 2)
    owner._calibration_context_key = lambda: "ctx"
    owner._on_latency_calibration_saved = Mock(return_value=True)
    return owner, processor, events, state


def test_live_route_temporarily_disables_exclusive_mode_and_restores_after_worker_finishes(
    qapp, monkeypatch
) -> None:
    entered = threading.Event()
    release = threading.Event()

    def fake_measure(**kwargs):
        entered.set()
        release.wait(5.0)
        analysis = {
            "success": True,
            "total_latency_ms": 72.0,
            "agreement_ms": 0.2,
            "confidence": 0.92,
            "repetition_count": 5,
            "route_kind": "live_qpc_loopback",
            "message": "ok",
        }
        return analysis, qpc_analysis_to_result(analysis, engine_latency_ms=20.0)

    monkeypatch.setattr(latency_ui, "measure_live_route_qpc", fake_measure)
    owner, _processor, events, state = _make_exclusive_owner(running=True, exclusive=True)
    dialog = wired_latency_dialog(owner)
    dialog.show()
    qapp.processEvents()
    try:
        dialog._on_live_route_clicked()
        assert entered.wait(5.0)

        # Saved config stays untouched, and exclusive mode is NOT restored while worker holds Stream A.
        assert owner.config.input_exclusive_mode is True
        assert state["exclusive"] is False
        assert events == ["exclusive:False", "stop", "start(exclusive=False)"]

        release.set()
        deadline = time.monotonic() + 5.0
        while dialog.worker is not None and time.monotonic() < deadline:
            qapp.processEvents()
            time.sleep(0.01)
        qapp.processEvents()

        assert state["exclusive"] is True
        assert state["running"] is True
        assert owner.config.input_exclusive_mode is True
        assert events == [
            "exclusive:False",
            "stop",
            "start(exclusive=False)",
            "exclusive:True",
            "stop",
            "start(exclusive=True)",
        ]

        # Restoring exclusive mode with identical format context must NOT mark calibration stale.
        dialog._on_accept_clicked()
        owner._on_latency_calibration_saved.assert_called_once()
        assert "stale" not in dialog.view_model.status_text.lower()
    finally:
        release.set()
        dialog.close()
        owner.deleteLater()
        qapp.processEvents()


def test_live_route_shared_mode_switch_failure_restores_exclusive_flag(qapp) -> None:
    owner, processor, events, state = _make_exclusive_owner(running=True, exclusive=True)

    def fail_start(*_args: Any, **_kwargs: Any) -> str:
        events.append("start_fail")
        raise RuntimeError("device busy")

    processor.start = fail_start  # type: ignore[method-assign]
    dialog = wired_latency_dialog(owner)
    try:
        dialog._on_live_route_clicked()
        assert dialog.worker is None
        assert state["exclusive"] is True
        assert dialog._temporarily_disabled_exclusive is False
        assert dialog._restore_exclusive_restart_needed is False
        assert owner.config.input_exclusive_mode is True
        assert "shared mode" in dialog.view_model.status_text.lower()
        assert events[0] == "exclusive:False"
        assert events[-1] == "exclusive:True"
    finally:
        dialog.close()
        owner.deleteLater()
        qapp.processEvents()


def test_live_route_stopped_exclusive_processor_restores_flag_without_restart(
    qapp, monkeypatch
) -> None:
    def fake_measure(**_kwargs):
        analysis = {
            "success": True,
            "total_latency_ms": 60.0,
            "agreement_ms": 0.2,
            "confidence": 0.9,
            "repetition_count": 4,
            "route_kind": "live_qpc_loopback",
            "message": "ok",
        }
        return analysis, qpc_analysis_to_result(analysis, engine_latency_ms=20.0)

    monkeypatch.setattr(latency_ui, "measure_live_route_qpc", fake_measure)
    owner, _processor, events, state = _make_exclusive_owner(running=False, exclusive=True)
    dialog = wired_latency_dialog(owner)
    dialog.show()
    qapp.processEvents()
    try:
        dialog._on_live_route_clicked()
        deadline = time.monotonic() + 5.0
        while dialog.worker is not None and time.monotonic() < deadline:
            qapp.processEvents()
            time.sleep(0.01)
        qapp.processEvents()

        assert state["exclusive"] is True
        assert owner.config.input_exclusive_mode is True
        assert events == [
            "exclusive:False",
            "start(exclusive=False)",
            "exclusive:True",
        ]
    finally:
        dialog.close()
        owner.deleteLater()
        qapp.processEvents()


def test_live_route_exclusive_restore_failure_logs_warning_without_crashing(
    qapp, monkeypatch, caplog
) -> None:
    def fake_measure(**_kwargs):
        analysis = {
            "success": True,
            "total_latency_ms": 64.0,
            "agreement_ms": 0.2,
            "confidence": 0.9,
            "repetition_count": 4,
            "route_kind": "live_qpc_loopback",
            "message": "ok",
        }
        return analysis, qpc_analysis_to_result(analysis, engine_latency_ms=20.0)

    monkeypatch.setattr(latency_ui, "measure_live_route_qpc", fake_measure)
    owner, processor, _events, state = _make_exclusive_owner(running=True, exclusive=True)
    original_start = processor.start

    def fail_on_exclusive_restore(*args: Any, **kwargs: Any) -> str:
        if state["exclusive"]:
            raise RuntimeError("exclusive denied")
        return original_start(*args, **kwargs)

    processor.start = fail_on_exclusive_restore  # type: ignore[method-assign]
    dialog = wired_latency_dialog(owner)
    dialog.show()
    qapp.processEvents()
    try:
        with caplog.at_level("WARNING"):
            dialog._on_live_route_clicked()
            deadline = time.monotonic() + 5.0
            while dialog.worker is not None and time.monotonic() < deadline:
                qapp.processEvents()
                time.sleep(0.01)
            qapp.processEvents()

        assert state["exclusive"] is True
        assert dialog._temporarily_disabled_exclusive is False
        assert "exclusive mode" in caplog.text.lower()
    finally:
        dialog.close()
        owner.deleteLater()
        qapp.processEvents()


def test_live_route_borrow_failure_restores_exclusive_mode_immediately(qapp, monkeypatch) -> None:
    owner, _processor, events, state = _make_exclusive_owner(running=True, exclusive=True)
    owner.engine_session.borrow = Mock(side_effect=latency_ui.AudioUnavailable("no device"))
    monkeypatch.setattr(latency_ui.dialogs, "critical", Mock())
    dialog = wired_latency_dialog(owner)
    try:
        dialog._on_live_route_clicked()
        assert state["exclusive"] is True
        assert dialog._temporarily_disabled_exclusive is False
        assert events == [
            "exclusive:False",
            "stop",
            "start(exclusive=False)",
            "exclusive:True",
            "stop",
            "start(exclusive=True)",
        ]
    finally:
        dialog.close()
        owner.deleteLater()
        qapp.processEvents()


def test_live_route_route_mismatch_does_not_disable_exclusive_mode(qapp) -> None:
    from mic_eq.ui.shell_state import ChoiceState

    owner, _processor, events, state = _make_exclusive_owner(running=True, exclusive=True)
    owner.input_choice = ChoiceState(owner)
    owner.output_choice = ChoiceState(owner)
    owner.input_choice.addItem(
        "Other Mic",
        DeviceIdentity(name="Other Mic", endpoint_id="other-mic", direction="input"),
    )
    owner.output_choice.addItem(
        "Cable",
        DeviceIdentity(name="Cable", endpoint_id="out-id", direction="output"),
    )
    owner.engine_session = fake_session(owner.processor, owner=owner)
    dialog = wired_latency_dialog(owner)
    try:
        dialog._on_live_route_clicked()
        assert state["exclusive"] is True
        assert events == []
        assert "selected route" in dialog.view_model.status_text.lower()
    finally:
        dialog.close()
        owner.deleteLater()
        qapp.processEvents()


def _make_per_event_stream_pair(
    event_specs: list[tuple[float, float, list[tuple[float, float]]]],
    *,
    rate: int = 48_000,
    duration_s: float = 6.0,
    noise_sigma: float = 0.0005,
    seed: int = 4321,
) -> tuple[QpcStream, QpcStream]:
    """Build a QPC stream pair with per-event delays and optional echoes.

    Each entry in ``event_specs`` is ``(t_a_s, primary_delay_ms, echoes)`` where
    ``echoes`` is a list of ``(extra_delay_ms, amplitude_ratio)``.
    """
    rng = np.random.default_rng(seed)
    n = int(round(duration_s * rate))
    sig_a = rng.normal(0.0, noise_sigma, n).astype(np.float32)
    sig_b = rng.normal(0.0, noise_sigma, n).astype(np.float32)

    burst_s = 0.032
    burst_len = int(round(burst_s * rate))
    t_local = np.arange(burst_len, dtype=np.float64) / rate
    env = np.hanning(burst_len)

    for idx, (t_sec, delay_ms, echoes) in enumerate(event_specs):
        am = 0.55 + 0.45 * np.sin(2.0 * np.pi * (95.0 + 17.0 * idx) * t_local)
        carrier = np.sin(2.0 * np.pi * 620.0 * t_local) + 0.5 * rng.standard_normal(burst_len)
        burst = (0.35 * carrier * env * am).astype(np.float32)

        start_a = int(round(t_sec * rate))
        if start_a + burst_len <= n:
            sig_a[start_a : start_a + burst_len] += burst

        start_b = int(round((t_sec + delay_ms / 1000.0) * rate))
        if 0 <= start_b and start_b + burst_len <= n:
            sig_b[start_b : start_b + burst_len] += burst

        for echo_offset_ms, echo_amp in echoes:
            echo_start = int(round((t_sec + (delay_ms + echo_offset_ms) / 1000.0) * rate))
            if 0 <= echo_start and echo_start + burst_len <= n:
                sig_b[echo_start : echo_start + burst_len] += (burst * echo_amp).astype(np.float32)

    pkts = np.arange(0, n, 480, dtype=np.int64)
    times = pkts.astype(np.float64) / rate
    return (
        QpcStream("a", rate, sig_a, pkts, times),
        QpcStream("b", rate, sig_b, pkts, times),
    )


def test_analyze_qpc_streams_rejects_outlier_clap_delay() -> None:
    stream_a, stream_b = _make_per_event_stream_pair(
        [
            (0.6, 45.0, []),
            (1.4, 45.2, []),
            (2.2, 44.8, []),
            (3.0, 45.1, []),
            (3.8, 130.0, []),
        ]
    )
    analysis = analyze_qpc_streams(stream_a, stream_b)

    assert analysis["success"] is True
    assert analysis["repetition_count"] == 4
    assert analysis["total_latency_ms"] == pytest.approx(45.0, abs=0.5)
    assert analysis["agreement_ms"] < 0.5
    rejected = [ev for ev in analysis["events"] if not ev["accepted"]]
    assert len(rejected) == 1
    assert "outlier" in str(rejected[0]["reject_reason"]).lower()


def test_analyze_qpc_streams_rejects_ambiguous_echo_peaks() -> None:
    # Equal-strength echo 60 ms after direct path creates sidelobe >= 0.70 with tiny margin.
    stream_a, stream_b = _make_per_event_stream_pair(
        [
            (0.6, 45.0, [(60.0, 0.99)]),
            (1.4, 45.0, [(60.0, 0.99)]),
            (2.2, 45.0, [(60.0, 0.99)]),
        ]
    )
    analysis = analyze_qpc_streams(stream_a, stream_b)

    assert analysis["success"] is False
    assert analysis["ambiguity_score"] == 0.0
    assert len(analysis["events"]) == 3
    for ev in analysis["events"]:
        assert ev["accepted"] is False
        assert ev["sidelobe_ncc"] >= 0.70
        assert ev["peak_margin"] < 0.08
        assert "ambiguous" in str(ev["reject_reason"]).lower()


def test_qpc_analysis_to_result_forwards_clamped_ambiguity_score() -> None:
    analysis = {
        "success": True,
        "total_latency_ms": 80.0,
        "agreement_ms": 0.5,
        "confidence": 0.88,
        "ambiguity_score": 0.62,
        "repetition_count": 4,
        "route_kind": "live_qpc_loopback",
        "message": "ok",
    }
    result = qpc_analysis_to_result(analysis, engine_latency_ms=20.0)
    assert result.ambiguity_score == pytest.approx(0.62)

    over = qpc_analysis_to_result({**analysis, "ambiguity_score": 1.5}, engine_latency_ms=20.0)
    assert over.ambiguity_score == 1.0

    under = qpc_analysis_to_result({**analysis, "ambiguity_score": -0.2}, engine_latency_ms=20.0)
    assert under.ambiguity_score == 0.0


def test_composite_confidence_penalizes_jitter_fewer_events_and_sidelobes() -> None:
    clean_a, clean_b = _make_per_event_stream_pair(
        [(0.6, 50.0, []), (1.4, 50.0, []), (2.2, 50.0, []), (3.0, 50.0, [])]
    )
    clean = analyze_qpc_streams(clean_a, clean_b)
    assert clean["success"] is True

    few_a, few_b = _make_per_event_stream_pair(
        [(0.6, 50.0, []), (1.4, 50.0, [])]
    )
    few = analyze_qpc_streams(few_a, few_b)
    assert few["success"] is True

    jitter_a, jitter_b = _make_per_event_stream_pair(
        [(0.6, 40.0, []), (1.4, 46.0, []), (2.2, 54.0, []), (3.0, 60.0, [])]
    )
    jitter = analyze_qpc_streams(jitter_a, jitter_b)
    assert jitter["success"] is True

    echo_a, echo_b = _make_per_event_stream_pair(
        [(0.6, 50.0, []), (1.4, 50.0, []), (2.2, 50.0, []), (3.0, 50.0, [])],
        seed=5555,
    )
    # Place a distorted secondary echo (sidelobe NCC ~0.75-0.88, margin >= 0.08)
    # so the events are accepted with elevated ambiguity_score > 0.5.
    rng = np.random.default_rng(7777)
    echo_rate = echo_b.rate
    echo_offset = int(round(0.060 * echo_rate))
    echo_len = int(round(0.032 * echo_rate))
    for t_sec in (0.6, 1.4, 2.2, 3.0):
        src = int(round((t_sec + 0.050) * echo_rate))
        dst = src + echo_offset
        clean_burst = echo_b.samples[src : src + echo_len]
        distortion = (0.12 * rng.standard_normal(echo_len)).astype(np.float32)
        echo_b.samples[dst : dst + echo_len] += 0.55 * clean_burst + distortion
    echo = analyze_qpc_streams(echo_a, echo_b)
    assert echo["success"] is True
    assert echo["ambiguity_score"] > 0.5

    assert clean["confidence"] > 0.90
    assert few["confidence"] < clean["confidence"]
    assert jitter["confidence"] < clean["confidence"]
    assert echo["confidence"] < clean["confidence"]


def test_audio_client_properties_matches_windows_abi() -> None:
    import ctypes

    from mic_eq.analysis import wasapi_qpc_latency as qpc

    props = qpc._AudioClientProperties(
        cbSize=ctypes.sizeof(qpc._AudioClientProperties),
        bIsOffload=0,
        eCategory=qpc._AUDIO_CATEGORY_OTHER,
        Options=qpc._AUDCLNT_STREAMOPTIONS_RAW,
    )
    assert ctypes.sizeof(qpc._AudioClientProperties) == 16
    assert props.cbSize == 16
    assert props.bIsOffload == 0
    assert props.eCategory == 0
    assert props.Options == 1


def test_try_enable_raw_mode_reports_accepted_rejected_and_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import ctypes

    from mic_eq.analysis import wasapi_qpc_latency as qpc

    released: list[int] = []
    seen_props: list[tuple[int, int, int, int]] = []

    class _FakeClient2:
        def __init__(self, address: int, hr_props: int) -> None:
            self.address = address
            self._hr_props = hr_props

        def raw(self, index: int, argtypes: list[Any], *args: Any) -> int:
            assert index == 16
            assert argtypes == [ctypes.c_void_p]
            props = ctypes.cast(args[0], ctypes.POINTER(qpc._AudioClientProperties)).contents
            seen_props.append((props.cbSize, props.bIsOffload, props.eCategory, props.Options))
            return self._hr_props

        def release(self) -> None:
            released.append(self.address)
            self.address = 0

    class _FakeClient:
        def __init__(self, hr_qi: int, out_ptr: int) -> None:
            self._hr_qi = hr_qi
            self._out_ptr = out_ptr

        def raw(self, index: int, argtypes: list[Any], *args: Any) -> int:
            assert index == 0
            assert len(argtypes) == 2
            out = ctypes.cast(args[1], ctypes.POINTER(ctypes.c_void_p))
            out.contents.value = self._out_ptr
            return self._hr_qi

    # 1) Accepted
    monkeypatch.setattr(qpc, "_Com", lambda addr: _FakeClient2(addr, 0))
    status, hr = qpc._try_enable_raw_mode(cast(Any, _FakeClient(0, 0x1001)))
    assert status == qpc.RAW_MODE_ACCEPTED
    assert hr == 0
    assert seen_props == [(16, 0, 0, 1)]
    assert released == [0x1001]

    # 2) Rejected by driver -> fallback, still releases IAudioClient2
    released.clear()
    reject_hr = -2004287456  # AUDCLNT_E_RAW_MODE_UNSUPPORTED (0x88890020)
    monkeypatch.setattr(qpc, "_Com", lambda addr: _FakeClient2(addr, reject_hr))
    status, hr = qpc._try_enable_raw_mode(cast(Any, _FakeClient(0, 0x1002)))
    assert status == qpc.RAW_MODE_REJECTED_FALLBACK
    assert hr == reject_hr
    assert released == [0x1002]

    # 3) QueryInterface unavailable (E_NOINTERFACE)
    released.clear()
    e_nointerface = -2147467262
    status, hr = qpc._try_enable_raw_mode(cast(Any, _FakeClient(e_nointerface, 0)))
    assert status == qpc.RAW_MODE_INTERFACE_UNAVAILABLE
    assert hr == e_nointerface
    assert released == []


def test_capture_worker_requests_raw_before_get_mix_format_and_skips_loopback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from mic_eq.analysis import wasapi_qpc_latency as qpc

    events: list[str] = []

    class _FakeMixFormat:
        def __init__(self, _address: int, _ole32: Any) -> None:
            self.address = 0x2000
            self.rate = 48_000
            self.channels = 1
            self.bits = 32
            self.block_align = 4
            self.is_float = True

        def free(self) -> None:
            events.append("fmt.free")

    class _FakeCapture:
        def release(self) -> None:
            events.append("capture.release")

    class _FakeClient:
        def call(self, index: int, what: str, argtypes: list[Any], *args: Any) -> int:
            del argtypes, args
            events.append(f"client.{index}:{what}")
            return 0

        def out(self, index: int, what: str, argtypes: list[Any], *args: Any) -> Any:
            del argtypes, args
            events.append(f"client.{index}:{what}")
            return _FakeCapture()

        def raw(self, index: int, argtypes: list[Any], *args: Any) -> int:
            del argtypes, args
            events.append(f"client.raw.{index}")
            return 0

        def release(self) -> None:
            events.append("client.release")

    class _FakeDevice:
        def out(self, index: int, what: str, argtypes: list[Any], *args: Any) -> Any:
            del index, what, argtypes, args
            events.append("dev.activate")
            return _FakeClient()

        def release(self) -> None:
            events.append("dev.release")

    class _FakeEnum:
        def out(self, index: int, what: str, argtypes: list[Any], *args: Any) -> Any:
            del index, what, argtypes, args
            return _FakeDevice()

        def release(self) -> None:
            events.append("enum.release")

    kernel32 = SimpleNamespace(
        CreateEventW=lambda *_args: 0x3000,
        WaitForSingleObject=lambda *_args: 0,
        CloseHandle=lambda *_args: 1,
    )
    ole32 = SimpleNamespace(
        CoInitializeEx=lambda *_args: 0,
        CoUninitialize=lambda: None,
    )

    monkeypatch.setattr(qpc, "_win32_libs", lambda: (kernel32, ole32))
    monkeypatch.setattr(qpc, "_create_enumerator", lambda _ole32: _FakeEnum())
    monkeypatch.setattr(qpc, "_MixFormat", _FakeMixFormat)
    monkeypatch.setattr(qpc._CaptureWorker, "_drain", lambda self, *_args: self.stop_event.set())

    def fake_try_raw(_client: Any) -> tuple[str, int]:
        events.append("try_enable_raw_mode")
        return qpc.RAW_MODE_ACCEPTED, 0

    monkeypatch.setattr(qpc, "_try_enable_raw_mode", fake_try_raw)

    # Capture stream requests RAW before GetMixFormat and Initialize
    worker = qpc._CaptureWorker("a", "mic-1", loopback=False, request_raw=True)
    worker.run()
    assert worker.error is None
    assert worker.raw_mode_status == qpc.RAW_MODE_ACCEPTED
    assert worker.raw_mode_hresult == 0
    assert worker.capture_format == {
        "sample_rate_hz": 48_000,
        "channels": 1,
        "bits_per_sample": 32,
        "is_float": True,
    }
    assert events.index("try_enable_raw_mode") < events.index("client.8:IAudioClient::GetMixFormat")
    assert events.index("try_enable_raw_mode") < events.index("client.3:IAudioClient::Initialize")

    # Loopback stream never requests RAW capture properties
    events.clear()
    loop_worker = qpc._CaptureWorker("b", "spk-1", loopback=True, request_raw=True)
    loop_worker.run()
    assert loop_worker.error is None
    assert loop_worker.raw_mode_status == qpc.RAW_MODE_NOT_REQUESTED
    assert "try_enable_raw_mode" not in events

    # Initialization failure records RAW_MODE_FAILED
    class _FailingClient(_FakeClient):
        def call(self, index: int, what: str, argtypes: list[Any], *args: Any) -> int:
            if index == 3:
                raise qpc._ComError(what, -2004287478)
            return super().call(index, what, argtypes, *args)

    class _FailingDevice(_FakeDevice):
        def out(self, index: int, what: str, argtypes: list[Any], *args: Any) -> Any:
            del index, what, argtypes, args
            return _FailingClient()

    class _FailingEnum(_FakeEnum):
        def out(self, index: int, what: str, argtypes: list[Any], *args: Any) -> Any:
            del index, what, argtypes, args
            return _FailingDevice()

    monkeypatch.setattr(qpc, "_create_enumerator", lambda _ole32: _FailingEnum())
    fail_worker = qpc._CaptureWorker("a", "mic-1", loopback=False, request_raw=True)
    fail_worker.run()
    assert fail_worker.error is not None
    assert fail_worker.raw_mode_status == qpc.RAW_MODE_FAILED


def test_live_route_worker_and_dialog_surface_raw_mode_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    from mic_eq.analysis import wasapi_qpc_latency as qpc
    from mic_eq.analysis.latency_calibration import LatencyCalibrationResult
    from mic_eq.ui import latency_calibration_dialog as lcd

    fake_result = LatencyCalibrationResult(
        success=True,
        measured_round_trip_ms=52.0,
        estimated_one_way_ms=32.0,
        applied_compensation_ms=32.0,
        confidence=0.92,
        peak_sample_offset=1536,
        message="Measured live route.",
        ambiguity_score=0.1,
        route_latency_ms=32.0,
    )

    def fake_measure(**_kwargs: Any) -> tuple[dict[str, Any], LatencyCalibrationResult]:
        return (
            {
                "input_raw_mode_status": qpc.RAW_MODE_REJECTED_FALLBACK,
                "input_raw_mode_hresult": -2004287480,
            },
            fake_result,
        )

    monkeypatch.setattr(lcd, "measure_live_route_qpc", fake_measure)
    worker = lcd.LiveQpcCalibrationWorker(
        sample_rate=48_000,
        input_endpoint_id="mic-1",
        output_endpoint_id="out-1",
        fallback_engine_latency_ms=20.0,
    )
    payloads: list[dict[str, Any]] = []
    worker.result_ready.connect(payloads.append)
    worker.run()

    assert len(payloads) == 1
    assert payloads[0]["raw_mode_status"] == qpc.RAW_MODE_REJECTED_FALLBACK
    assert payloads[0]["raw_mode_hresult"] == -2004287480

    statuses: list[str] = []

    class _DummyVM:
        def set_progress(self, _value: int) -> None:
            pass

        def set_status(self, text: str) -> None:
            statuses.append(text)

        def set_run_enabled(self, _value: bool) -> None:
            pass

        def set_accept_enabled(self, _value: bool) -> None:
            pass

    class _DummyDialog:
        _close_requested = False
        _measurement_format_context = ("48000", "48000", "shared")
        _last_measured_capture_mode = "shared"
        _last_live_route_used_shared_fallback = False
        _latest_profile: dict[str, Any] | None = None
        view_model = _DummyVM()

        def _apply_profile_to_labels(self, _profile: dict[str, Any]) -> None:
            pass

        def _teardown_worker(self) -> None:
            pass

    dummy = _DummyDialog()
    lcd.LatencyCalibrationDialog._on_worker_finished(dummy, payloads[0])  # type: ignore[arg-type]
    assert "RAW mode was unavailable" in statuses[-1]

    accepted_payload = dict(payloads[0], raw_mode_status=qpc.RAW_MODE_ACCEPTED)
    lcd.LatencyCalibrationDialog._on_worker_finished(dummy, accepted_payload)  # type: ignore[arg-type]
    assert "RAW mode was unavailable" not in statuses[-1]
