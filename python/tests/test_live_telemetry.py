"""Tests for batched live telemetry, LevelMeterTracker, and compute_eq_graph_curves."""

from __future__ import annotations

import math
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest

from mic_eq import (
    AudioProcessor,
    LevelMeterTracker,
    LiveTelemetrySnapshot,
    compute_eq_graph_curves,
    eq_magnitude_response_v2,
    input_prefilter_response_db,
)
from mic_eq.ui.eq_graph import OFF_BAND, EQGraphModel
from mic_eq.ui.health import HealthMonitor
from mic_eq.ui.level_meter import LevelMeter
from mic_eq.ui.main_window_parts.diagnostics import DiagnosticsMixin

FLAT = [("bell", 1000.0, 0.0, 1.0, 12, True)] * 10


def _band_alone(bands, index: int, *, enabled: bool | None = None):
    result = [OFF_BAND] * len(bands)
    band = bands[index]
    result[index] = band if enabled is None else (*band[:5], enabled)
    return result


def test_get_live_telemetry_returns_snapshot_without_consuming_by_default():
    processor = AudioProcessor()
    try:
        snapshot = processor.get_live_telemetry()
        assert isinstance(snapshot, LiveTelemetrySnapshot)
        assert snapshot.running is False
        assert snapshot.input_peak_since_read is None
        assert snapshot.output_pre_limiter_peak_since_read is None
        assert snapshot.output_peak_since_read is None
        assert len(snapshot.eq_dynamic_gains_db) == 10
        assert isinstance(snapshot.input_full_scale_count, int)
        assert isinstance(snapshot.output_full_scale_count, int)

        consumed = processor.get_live_telemetry(consume_peaks=True)
        assert consumed.input_peak_since_read == 0.0
        assert consumed.output_pre_limiter_peak_since_read == 0.0
        assert consumed.output_peak_since_read == 0.0
    finally:
        processor.stop()


def test_update_meters_makes_one_batched_call_on_native_shaped_processor(qapp):
    calls: list[bool] = []
    snapshot = SimpleNamespace(
        running=True,
        bypass=False,
        raw_monitor=False,
        input_rms_db=-18.0,
        input_peak_db=-6.0,
        output_rms_db=-20.0,
        output_peak_db=-8.0,
        input_peak_since_read=0.5,
        output_pre_limiter_peak_since_read=0.6,
        output_peak_since_read=0.4,
        input_full_scale_count=10,
        output_full_scale_count=2,
        compressor_enabled=True,
        compressor_gain_reduction_db=3.5,
        compressor_current_release_ms=120.0,
        compressor_auto_makeup_enabled=True,
        compressor_current_lufs=-19.2,
        compressor_current_makeup_gain=1.8,
        deesser_gain_reduction_db=1.2,
        limiter_gain_reduction_db=0.5,
        vad_probability=0.75,
        gate_gain_db=0.0,
        gate_detector_db=-25.0,
        gate_effective_threshold_db=-40.0,
        eq_dynamic_gains_db=[0.0] * 10,
    )

    class _BatchedProcessor:
        def get_live_telemetry(self, consume_peaks: bool = False):
            calls.append(consume_peaks)
            return snapshot

        def is_running(self) -> bool:
            raise AssertionError("batched path must not call is_running separately")

        def get_input_rms_db(self) -> float:
            raise AssertionError("batched path must not call individual getters")

    release_text = Mock()
    update_auto_makeup = Mock()
    update_vad = Mock()
    window: Any = SimpleNamespace(
        processor=_BatchedProcessor(),
        engine_session=SimpleNamespace(view=SimpleNamespace(in_use=False)),
        input_meter=LevelMeter("IN"),
        output_meter=LevelMeter("OUT"),
        limiter_state=SimpleNamespace(get_applied_settings=lambda: {"enabled": True}),
        processing_meters=SimpleNamespace(
            compressor_gr=SimpleNamespace(set_gain_reduction=Mock()),
            deesser_gr=SimpleNamespace(set_gain_reduction=Mock()),
            text_states={"current_release": release_text},
            update_auto_makeup=update_auto_makeup,
        ),
        gate_state=SimpleNamespace(update_vad_confidence=update_vad),
        health_monitor=HealthMonitor(),
        isVisible=lambda: True,
        isMinimized=lambda: False,
        _invalidate_live_meters=Mock(),
        _reset_health_labels=Mock(),
        _update_input_analyser=Mock(),
    )
    window._note_meter_peaks = lambda *args, **kwargs: getattr(
        DiagnosticsMixin, "_note_meter_peaks"
    )(window, *args, **kwargs)

    getattr(DiagnosticsMixin, "_update_meters")(window)

    assert calls == [True]
    assert window._last_live_telemetry is snapshot
    assert window.input_meter.rms_db == -18.0
    assert window.output_meter.rms_db == -20.0
    assert window.input_meter.peak_hold_db == pytest.approx(-6.0, abs=0.05)
    assert window.output_meter.peak_hold_db == pytest.approx(20.0 * math.log10(0.6), abs=0.05)
    window.processing_meters.compressor_gr.set_gain_reduction.assert_called_once_with(3.5)
    window.processing_meters.deesser_gr.set_gain_reduction.assert_called_once_with(1.2)
    release_text.update.assert_called_once_with(text="120 ms")
    update_auto_makeup.assert_called_once_with(-19.2, 1.8)
    update_vad.assert_called_once_with(0.75)


def test_level_meter_tracker_validates_bounds_and_computes_bar_positions():
    with pytest.raises(ValueError):
        LevelMeterTracker(db_min=0.0, db_max=-60.0)
    with pytest.raises(ValueError):
        LevelMeterTracker(peak_decay_rate=-1.0)

    tracker = LevelMeterTracker()
    assert tracker.set_levels(-30.0, -15.0, 10.0) is True
    rms_norm, peak_norm, rms_y, peak_y = tracker.bar_positions(100.0)
    assert rms_norm == pytest.approx(0.5)
    assert peak_norm == pytest.approx(0.75)
    assert rms_y == pytest.approx(50.0)
    assert peak_y == pytest.approx(25.0)
    assert tracker.db_to_y(-60.0, 100.0) == pytest.approx(100.0)
    assert tracker.db_to_y(0.0, 100.0) == pytest.approx(0.0)


def test_compute_eq_graph_curves_matches_individual_native_calls():
    bands = list(FLAT)
    bands[0] = ("low_shelf", 160.0, 4.0, 0.7, 12, True)
    bands[1] = ("bell", 220.0, 3.0, 1.4, 12, True)
    bands[3] = ("bell", 650.0, 5.0, 1.0, 12, False)
    correction = list(FLAT)
    correction[4] = ("bell", 1200.0, -2.5, 1.2, 12, True)
    base_freqs = EQGraphModel.generate_log_frequencies(20.0, 20_000.0, 100)
    dyn_gains = [0.0, -4.0] + [0.0] * 8

    curves = compute_eq_graph_curves(
        base_freqs,
        bands,
        48_000.0,
        correction_bands=correction,
        cleanup_mode="gentle",
        engine_mode="normal",
        eq_enabled=True,
        dynamic_gains_db=dyn_gains,
    )

    expected_freqs = sorted(
        {*base_freqs, *(b[1] for b in bands if b[5]), *(b[1] for b in correction if b[5])}
    )
    assert curves.freq_points == expected_freqs
    assert curves.static_tone_response_db == pytest.approx(
        eq_magnitude_response_v2(expected_freqs, bands, 48_000.0), abs=1e-12
    )
    assert curves.correction_response_db == pytest.approx(
        eq_magnitude_response_v2(expected_freqs, correction, 48_000.0), abs=1e-12
    )
    assert curves.input_filter_db == pytest.approx(
        input_prefilter_response_db(expected_freqs, "gentle", 48_000.0), abs=1e-12
    )
    assert curves.static_band_curves_db[3] == []
    assert curves.static_band_curves_db[1] == pytest.approx(
        eq_magnitude_response_v2(expected_freqs, _band_alone(bands, 1), 48_000.0), abs=1e-12
    )
    expected_handle_0 = max(
        -12.0,
        min(12.0, eq_magnitude_response_v2([160.0], _band_alone(bands, 0, enabled=True), 48_000.0)[0]),
    )
    assert curves.handle_db[0] == pytest.approx(expected_handle_0, abs=1e-12)
    assert curves.handle_db[3] == pytest.approx(5.0, abs=1e-9)

    effective_bands = list(bands)
    effective_bands[1] = ("bell", 220.0, -1.0, 1.4, 12, True)
    expected_live_tone = eq_magnitude_response_v2(expected_freqs, effective_bands, 48_000.0)
    assert curves.tone_response_db == pytest.approx(expected_live_tone, abs=1e-11)
    assert curves.total_response_db == pytest.approx(
        [
            inp + tone + corr
            for inp, tone, corr in zip(
                curves.input_filter_db,
                curves.tone_response_db,
                curves.correction_response_db,
                strict=True,
            )
        ],
        abs=1e-11,
    )

    raw_curves = compute_eq_graph_curves(
        base_freqs, bands, 48_000.0, engine_mode="raw", eq_enabled=True
    )
    assert raw_curves.input_filter_db == [0.0] * len(raw_curves.freq_points)
    assert raw_curves.total_response_db == [0.0] * len(raw_curves.freq_points)
