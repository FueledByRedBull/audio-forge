"""The Noise Gate inspector's live level, threshold line and state, and the Compressor's reduction at the top."""

from __future__ import annotations

import math

import pytest
from PySide6.QtCore import QPointF, Qt, QTimer
from PySide6.QtGui import QImage, QPainter
from PySide6.QtTest import QTest

from mic_eq.config import AppConfig
from mic_eq.ui.gate_state import GATE_MODE_VAD_ASSISTED, GATE_MODE_VAD_ONLY
from mic_eq.ui.level_meter import GainReductionMeter, GateLevelMeter
from mic_eq.ui.main_window import MainWindow
from mic_eq.ui.quick_meter import QuickMeterItem
from mic_eq.ui.theme import PALETTE, qcolor


def test_the_gate_meter_says_open_or_closed_and_how_far_down():
    meter = GateLevelMeter("Gate level")
    assert meter.valueText == "no reading"
    meter.set_reading(-20.0, 0.0)
    assert (meter.valueText, meter.accessibleText) == ("Open", "Open. Level -20 dB, threshold -40 dB.")
    meter.set_reading(-10.5, -36.0)
    assert meter.valueText == "Closed, 36 dB down"
    # The expander eases in: a dB or two is still open.
    meter.set_reading(-38.0, -1.5)
    assert meter.valueText == "Open"
    meter.set_enabled(False)
    assert (meter.valueText, meter.accessibleText) == ("Off", "Off. Threshold -40 dB.")


@pytest.mark.parametrize("reading", [(None, 0.0), (-20.0, None), (math.nan, 0.0), (-20.0, math.inf)])
def test_a_missing_or_broken_gate_reading_is_unavailable(reading):
    meter = GateLevelMeter()
    meter.set_reading(-20.0, 0.0)
    meter.set_reading(*reading)
    assert (meter.measurement_available, meter.valueText) == (False, "no reading")


def test_the_gate_meter_clamps_to_its_scale_and_emits_only_on_change():
    meter = GateLevelMeter()
    changes = []
    meter.changed.connect(lambda: changes.append(1))
    meter.set_reading(5.0, 3.0)
    assert (meter.level_db, meter.attenuation_db) == (0.0, 0.0)
    meter.set_reading(5.0, 3.0)
    meter.set_threshold(-200.0)
    assert meter.threshold_db == meter.DB_MIN
    assert len(changes) == 2
    assert meter.x_of(-40.0, 160.0) == 80.0


def test_the_gate_meter_paints_the_level_and_the_threshold_line(qapp):
    meter = GateLevelMeter()
    meter.set_threshold(-40.0)
    meter.set_reading(-20.0, 0.0)
    image = QImage(160, 18, QImage.Format.Format_ARGB32)
    image.fill(0)
    painter = QPainter(image)
    meter.paint_meter(painter, 160, 18)
    painter.end()
    surface = qcolor(PALETTE.data_surface).rgb()
    # Filled up to -20 dB (x = 120), the track after it, the threshold line at -40 dB (x = 80).
    assert image.pixel(100, 9) != surface
    assert image.pixel(140, 9) == surface
    assert image.pixel(80, 9) == qcolor(PALETTE.meter_peak).rgb()


def test_while_voice_detection_decides_the_meter_says_so_and_draws_no_threshold(qapp):
    meter = GateLevelMeter()
    meter.set_threshold(-40.0)
    meter.set_threshold(None)
    meter.set_reading(-10.5, -36.0)
    assert meter.valueText == "Closed, 36 dB down; voice detection decides"
    assert meter.accessibleText == "Closed, 36 dB down; voice detection decides. Level -10 dB."
    meter.set_enabled(False)
    assert meter.accessibleText == "Off. Voice detection decides."
    meter.set_enabled(True)
    meter.set_reading(-70.0, -36.0)
    image = QImage(160, 18, QImage.Format.Format_ARGB32)
    image.fill(0)
    painter = QPainter(image)
    meter.paint_meter(painter, 160, 18)
    painter.end()
    # Where the -40 dB line was drawn, past the quiet fill, is bare track.
    assert image.pixel(80, 9) == qcolor(PALETTE.data_surface).rgb()


def _load_config_without_devices(monkeypatch) -> None:
    monkeypatch.setattr("mic_eq.ui.main_window.load_config", AppConfig)
    monkeypatch.setattr("mic_eq.ui.main_window.save_config", lambda _config: True)
    monkeypatch.setattr("mic_eq.ui.main_window_parts.presets.list_presets", lambda: [])
    monkeypatch.setattr("mic_eq.ui.main_window.list_input_devices", lambda: [])
    monkeypatch.setattr("mic_eq.ui.main_window.list_output_devices", lambda: [])


@pytest.fixture
def quick_window(qapp, monkeypatch):
    _load_config_without_devices(monkeypatch)
    window = MainWindow()
    window.resize(1500, 1000)
    window.show()
    qapp.processEvents()
    # Telemetry comes from the tests, not from a stopped engine's refreshes.
    for timer in window.findChildren(QTimer):
        timer.stop()
    return window


class _GateReadings:
    """The window's processor, with the gate reporting what the test sets."""

    def __init__(self, processor, level_db: float, gain_db: float):
        self._processor, self.level_db, self.gain_db = processor, level_db, gain_db

    def get_gate_detector_db(self) -> float:
        return self.level_db

    def get_gate_gain_db(self) -> float:
        return self.gain_db

    def __getattr__(self, name):
        return getattr(self._processor, name)


def _stage(window, key: str) -> dict:
    return next(stage for stage in window.quick_bridge.model["stages"] if stage["key"] == key)


def _lead(window, key: str) -> dict:
    """The card's row marked to show above its controls."""
    (row,) = [row for row in _stage(window, key)["rows"] if row.get("lead")]
    return row


def _item(window, accept):
    pending = [window.rootObject()]
    while pending:
        child = pending.pop()
        if accept(child):
            return child
        pending.extend(child.childItems())
    raise AssertionError("no such item in the scene")


def _meter_item(window, source) -> QuickMeterItem:
    return _item(window, lambda item: isinstance(item, QuickMeterItem) and item.property("source") is source)


@pytest.mark.parametrize("key", ["gate", "compressor"])
def test_the_stage_reading_shows_above_the_stage_controls(quick_window, key):
    lead = _lead(quick_window, key)
    if key == "gate":
        assert lead["kind"] == "gateMeter"
        assert isinstance(lead["proxy"], GateLevelMeter)
        assert lead["threshold"].name == "Gate manual threshold"
    else:
        assert lead["proxy"] is quick_window.processing_meters.compressor_gr
        assert isinstance(lead["proxy"], GainReductionMeter)
        assert (lead["kind"], lead["height"]) == ("meter", 26)
    quick_window.quick_bridge.model["inspector"].show(key)
    QTest.qWait(400)
    meter = _meter_item(quick_window, lead["proxy"])
    threshold = _item(quick_window, lambda item: (
        item.metaObject().className().startswith("Fader")
        and item.property("proxy") is _stage(quick_window, key)["rows"][0]["proxy"]
    ))
    assert meter.isVisible() and threshold.isVisible()
    assert meter.mapToScene(QPointF(0, 0)).y() < threshold.mapToScene(QPointF(0, 0)).y()


def test_the_gate_meter_reads_the_engine_while_its_inspector_shows(quick_window, monkeypatch):
    bridge = quick_window.quick_bridge
    meter = _lead(quick_window, "gate")["proxy"]
    monkeypatch.setattr(quick_window, "processor", _GateReadings(quick_window.processor, -10.5, -36.0))
    quick_window.input_meter.set_levels(-12.0, -7.5)

    bridge._sample_gate()
    assert not meter.measurement_available  # The inspector is closed: nothing is read.

    bridge.model["inspector"].show("gate")
    bridge._sample_gate()
    assert (meter.level_db, meter.valueText) == (-10.5, "Closed, 36 dB down")

    quick_window.input_meter.set_unavailable()
    bridge._sample_gate()
    assert meter.valueText == "no reading"


def test_the_threshold_line_follows_the_gate_setting_and_the_gate_switch(quick_window):
    meter = _lead(quick_window, "gate")["proxy"]
    gate = quick_window.gate_state
    gate.set_value("threshold_db", -52.0)
    gate.flush()
    assert meter.threshold_db == -52.0
    gate.set_value("enabled", False)
    gate.flush()
    assert meter.valueText == "Off"


def test_a_drag_along_the_gate_bar_sets_the_threshold(quick_window, qapp):
    bridge = quick_window.quick_bridge
    meter = _lead(quick_window, "gate")["proxy"]
    gate = quick_window.gate_state
    gate.set_settings({"gate_mode": 0, "threshold_db": -40.0})
    bridge.model["inspector"].show("gate")
    QTest.qWait(400)
    item = _meter_item(quick_window, meter)
    # Three quarters along a -80..0 dB bar is -20 dB.
    point = item.mapToScene(QPointF(item.width() * 0.75, item.height() / 2)).toPoint()
    QTest.mousePress(quick_window, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, point)
    QTest.mouseRelease(quick_window, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, point)
    qapp.processEvents()
    assert gate.get_settings()["threshold_db"] == pytest.approx(-20.0, abs=1.0)
    assert meter.threshold_db == pytest.approx(-20.0, abs=1.0)


def _open_gate_bar(quick_window, threshold_db: float):
    bridge = quick_window.quick_bridge
    meter = _lead(quick_window, "gate")["proxy"]
    gate = quick_window.gate_state
    gate.set_settings({"gate_mode": 0, "threshold_db": threshold_db})
    bridge.model["inspector"].show("gate")
    QTest.qWait(400)
    item = _meter_item(quick_window, meter)
    handle = _item(quick_window, lambda child: child.objectName() == "gateThresholdHandle")
    return gate, item, handle


def _along(item, share: float, offset_px: float = 0.0):
    return item.mapToScene(QPointF(item.width() * share + offset_px, item.height() / 2)).toPoint()


def test_a_press_near_the_threshold_line_holds_it_where_it_is_and_the_drag_moves_it_relatively(quick_window, qapp):
    gate, item, handle = _open_gate_bar(quick_window, -40.0)
    # The line is half way along a -80..0 dB bar; the press is a few pixels off it.
    assert not handle.isVisible()
    QTest.mousePress(quick_window, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, _along(item, 0.5, 6))
    qapp.processEvents()
    assert gate.get_settings()["threshold_db"] == pytest.approx(-40.0)  # no jump to the pointer
    assert handle.isVisible()  # the line is lit while it is held
    # A quarter of the bar to the right is 20 dB, whatever the few pixels the press was off by.
    QTest.mouseMove(quick_window, _along(item, 0.75, 6), delay=5)
    qapp.processEvents()
    assert gate.get_settings()["threshold_db"] == pytest.approx(-20.0, abs=0.5)
    QTest.mouseRelease(quick_window, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, _along(item, 0.75, 6))
    qapp.processEvents()
    assert not handle.isVisible()


def test_a_press_far_from_the_threshold_line_still_puts_it_there(quick_window, qapp):
    gate, item, handle = _open_gate_bar(quick_window, -40.0)
    QTest.mousePress(quick_window, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, _along(item, 0.25))
    qapp.processEvents()
    assert gate.get_settings()["threshold_db"] == pytest.approx(-60.0, abs=1.0)
    assert handle.isVisible()
    QTest.mouseRelease(quick_window, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, _along(item, 0.25))


def test_the_bar_does_not_move_a_threshold_the_gate_does_not_use(quick_window, qapp, monkeypatch):
    bridge = quick_window.quick_bridge
    meter = _lead(quick_window, "gate")["proxy"]
    gate = quick_window.gate_state
    gate.set_settings({"gate_mode": 0, "threshold_db": -40.0})
    # Speech-only mode keeps the level threshold only as a fallback; its slider is locked, and so is the bar.
    monkeypatch.setattr(gate, "_read_vad_available", lambda: True)
    gate.set_value("gate_mode", 2)
    gate.flush()
    assert gate.get_settings()["gate_mode"] == 2
    bridge.model["inspector"].show("gate")
    QTest.qWait(400)
    item = _meter_item(quick_window, meter)
    point = item.mapToScene(QPointF(item.width() * 0.75, item.height() / 2)).toPoint()
    QTest.mouseClick(quick_window, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, point)
    qapp.processEvents()
    assert gate.get_settings()["threshold_db"] == -40.0


def test_the_level_threshold_uses_the_tracked_floor_in_automatic_mode(quick_window, monkeypatch):
    gate = quick_window.gate_state
    monkeypatch.setattr(gate, "_read_vad_available", lambda: True)
    gate.set_settings({"threshold_db": -40.0, "gate_margin_db": 6.0, "auto_threshold_enabled": True})
    gate.set_value("gate_mode", GATE_MODE_VAD_ASSISTED)
    gate.flush()
    gate.noise_floor_db = -60.0
    assert gate.level_threshold_db() == -54.0
    assert "Effective Threshold: -54.0 dB" in gate.presentation()["threshold_status"]
    gate.noise_floor_db = None
    assert gate.level_threshold_db() == -40.0


def test_the_drawn_line_follows_the_tracked_floor_only_while_the_gate_inspector_shows(quick_window, monkeypatch):
    bridge = quick_window.quick_bridge
    meter = _lead(quick_window, "gate")["proxy"]
    gate = quick_window.gate_state
    monkeypatch.setattr(gate, "_read_vad_available", lambda: True)
    gate.set_settings({"threshold_db": -40.0, "gate_margin_db": 6.0, "auto_threshold_enabled": True})
    gate.set_value("gate_mode", GATE_MODE_VAD_ASSISTED)
    gate.flush()
    gate.noise_floor_db = -60.0
    gate.telemetryChanged.emit()
    bridge._sample_gate()
    assert meter.threshold_db == -40.0  # closed: the floor's ticks don't redraw it
    bridge.model["inspector"].show("gate")
    bridge._sample_gate()
    assert meter.threshold_db == -54.0
    gate.noise_floor_db = -50.0
    bridge._sample_gate()
    assert meter.threshold_db == -44.0


def test_speech_only_mode_hides_the_threshold_line_and_says_voice_detection_decides(quick_window, monkeypatch):
    bridge = quick_window.quick_bridge
    meter = _lead(quick_window, "gate")["proxy"]
    gate = quick_window.gate_state
    monkeypatch.setattr(quick_window, "processor", _GateReadings(quick_window.processor, -10.5, -36.0))
    quick_window.input_meter.set_levels(-12.0, -7.5)
    monkeypatch.setattr(gate, "_read_vad_available", lambda: True)
    gate.set_value("gate_mode", GATE_MODE_VAD_ONLY)
    gate.flush()
    bridge.model["inspector"].show("gate")
    bridge._sample_gate()
    assert meter.voice_decides
    assert meter.valueText == "Closed, 36 dB down; voice detection decides"
    assert "threshold" not in meter.accessibleText

    # Without voice detection the mode falls back to the level threshold, so the line returns.
    monkeypatch.setattr(gate, "_read_vad_available", lambda: False)
    gate.refresh_vad_status()
    assert not meter.voice_decides and meter.valueText == "Closed, 36 dB down"
