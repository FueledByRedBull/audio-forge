"""Unit tests for Windows WASAPI QPC live route latency measurement and UI wiring."""

from __future__ import annotations

import threading
import time
from typing import Any, cast
from unittest.mock import Mock

import numpy as np
import pytest
from PySide6.QtGui import QWindow

from mic_eq.analysis.latency_calibration import result_to_profile
from mic_eq.analysis.wasapi_qpc_latency import (
    INSUFFICIENT_EVENTS_MESSAGE,
    QpcStream,
    analyze_qpc_streams,
    find_paired_virtual_cable_capture_endpoint,
    qpc_analysis_to_result,
)
from mic_eq.config import LatencyCalibrationProfile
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
