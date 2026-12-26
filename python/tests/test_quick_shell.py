"""The Qt Quick view renders and edits the shared settings."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import time
from types import SimpleNamespace
from typing import Any

import pytest
from shiboken6 import getCppPointer
from PySide6.QtCore import (
    QCoreApplication,
    QEvent,
    QObject,
    QPoint,
    QPointF,
    QRect,
    QRectF,
    QSignalBlocker,
    QSize,
    Qt,
    QTimer,
    qInstallMessageHandler,
)
from PySide6.QtGui import QAccessible, QColor, QFont, QGuiApplication, QImage, QKeyEvent, QMouseEvent, QPainter, QPen
from PySide6.QtTest import QSignalSpy, QTest
from PySide6.QtQml import QQmlProperty, qmlTypeId
from PySide6.QtQuick import QQuickView, QSGRendererInterface

from mic_eq.config import AppConfig, DeviceIdentity
from mic_eq.config_parts.settings import q_from_bandwidth_octaves
from mic_eq.ui import health, platform_text
from mic_eq.ui.engine_session import AudioBorrowed, Restarted, RestartFailed
from mic_eq.ui.health import HealthReadings
from mic_eq.ui.main_window import NO_MIC_START_TIP, PAGE_NAMES, MainWindow
from mic_eq.ui.processing_configuration import PresetOrigin
from mic_eq.ui import quick_shell
from mic_eq.ui.action_menu import ActionMenu
from mic_eq.ui.calibration_history import persist_calibration
from mic_eq.ui.eq_quick_graph import EQGraphItem, EQGraphPreview
from mic_eq.ui.eq_graph import EQGraphGeometry
from mic_eq.ui.quick_meter import QuickMeterItem
from mic_eq.ui.overview_presentation import (
    CLIPPING_NOTE,
    MUTE_PENDING_ISSUE,
    MUTED_DETAIL,
    NO_MIC_DETAIL,
    NO_MIC_REASON,
    RECOMMEND_SETUP_HINT,
    SOUND_SETTINGS_FAILED,
    SOUND_SETTINGS_LINE,
)
from mic_eq.ui.quick_shell import InspectorState, SettingControl
from mic_eq.ui.theme import PALETTE


@pytest.fixture
def quick_window(qapp, monkeypatch):
    _load_config_without_devices(monkeypatch)
    scene_messages: list[str] = []
    previous = qInstallMessageHandler(
        lambda _mode, _context, message: scene_messages.append(message)
        if ".qml" in message
        else None
    )
    window = MainWindow()
    window.show()
    qapp.processEvents()
    qInstallMessageHandler(previous)
    vars(window)["scene_messages"] = scene_messages
    return window


def _rows(card: dict) -> dict:
    return {row["label"]: row for row in card["rows"] + card["advanced"]}


@pytest.mark.parametrize("name", ["input", "output", "compressor", "deesser", "eq"])
def test_live_data_changes_repaint_existing_qml_items(quick_window, name) -> None:
    window = quick_window
    window.resize(1500, 1000)
    window.shell_page.setIndex(window.EQUALIZER_PAGE_INDEX if name == "eq" else 0)
    # Supply telemetry without opening audio devices or running stopped-stream refreshes.
    for timer in window.findChildren(QTimer):
        timer.stop()
    if name in {"compressor", "deesser"}:
        # A stage's meter is in its inspector.
        window.quick_bridge.model["inspector"].show(name)
        QTest.qWait(400)
    target = {
        "input": window.input_meter,
        "output": window.output_meter,
        "compressor": window.processing_meters.compressor_gr,
        "deesser": window.processing_meters.deesser_gr,
        "eq": window.eq_presentation.graph_model,
    }[name]
    view = window
    pending = [view.rootObject()]
    item = None
    while pending:
        child = pending.pop()
        if isinstance(child, QuickMeterItem) and child.property("source") is target:
            item = child
            break
        if isinstance(child, EQGraphItem) and child.graph is target:
            item = child
            break
        pending.extend(child.childItems())
    assert item is not None
    item.ensurePolished()
    item.forceActiveFocus()

    def snapshot():
        QTest.qWait(75)
        frame = view.grabWindow()
        assert not frame.isNull()
        rect = item.mapRectToScene(QRectF(0, 0, item.width(), item.height()))
        assert QRect(0, 0, view.width(), view.height()).contains(rect.toAlignedRect())
        scale = frame.width() / view.width()
        return frame.copy(QRectF(rect.x() * scale, rect.y() * scale,
                                rect.width() * scale, rect.height() * scale).toAlignedRect())

    previous = snapshot()
    for level in (-30.0, -6.0, -45.0):
        if name in {"input", "output"}:
            target.set_levels(level, level + 3.0)
        elif name == "eq":
            target.set_all_params([("bell", 1000.0, level / 5.0, 1.41, 12, True)])
        else:
            target.set_gain_reduction(-level / 3.0)
        current = snapshot()
        assert current != previous, f"{name} did not repaint after its data changed"
        previous = current


@pytest.mark.parametrize(
    ("item", "slot"),
    [(QuickMeterItem, "_source_changed()"), (EQGraphItem, "_update_graph()")],
)
def test_qml_item_callbacks_are_registered_slots(item, slot) -> None:
    # A callback PySide registers at connect time is never called once the
    # scene declares a property on the element.
    assert item.staticMetaObject.indexOfSlot(slot) >= 0


def test_transport_follows_the_stop_action(quick_window) -> None:
    window = quick_window
    root = window.rootObject()
    assert root.property("running") is False
    # The action states a Start and a Stop leave behind.
    window.start_btn_action.setEnabled(False)
    window.stop_btn_action.setEnabled(True)
    assert root.property("running") is True
    window.start_btn_action.setEnabled(True)
    window.stop_btn_action.setEnabled(False)
    assert root.property("running") is False


def test_start_and_stop_differ_by_shape_not_only_colour(quick_window, qapp) -> None:
    # A play mark while stopped and a stop mark while running, never both: a colour-blind
    # user tells the two buttons apart by shape.
    window = quick_window
    root = window.rootObject()
    play, stop = root.findChild(QObject, "playMark"), root.findChild(QObject, "stopMark")
    assert play is not None and stop is not None

    def marks() -> tuple[bool, bool]:
        qapp.processEvents()
        return play.property("visible"), stop.property("visible")

    assert marks() == (True, False)
    window.start_btn_action.setEnabled(False)
    window.stop_btn_action.setEnabled(True)
    assert marks() == (False, True)
    window.start_btn_action.setEnabled(True)
    window.stop_btn_action.setEnabled(False)
    assert marks() == (True, False)


def test_a_quick_session_keeps_the_scene_from_start_to_close(quick_window, monkeypatch) -> None:
    """Start, run, change pages and close with the scene as the window's content."""

    window = quick_window
    refreshes: list[int] = []
    monkeypatch.setattr(
        window, "_refresh_login_startup_action", lambda: refreshes.append(window.shell_page.currentIndex())
    )

    def assert_scene_shown() -> None:
        assert window.quick_view_failure is None
        assert isinstance(window, QQuickView)

    def text(key: str) -> str:
        return window.shell_texts[key].text

    assert_scene_shown()
    before = window.configuration.current
    window.configuration.apply(before)
    window.configuration.commit_edit()
    window.input_meter.set_levels(-30.0, -20.0)
    window.output_meter.set_levels(-24.0, -12.0)
    window._update_meters()
    window._update_diagnostics()
    _judge(window, diagnostics={}, latency_ms=10.0, dsp_time_ms=0.2, input_buf=0, rnnoise_buf=0)
    window._set_health_chip("input_health_label", "Input: hot", "warn")
    window.quick_bridge.stepBand(1)
    window.quick_bridge._sample_levels()
    window.status_message.showMessage("Probe")
    window.shell_page.setIndex(window.SETTINGS_PAGE_INDEX)
    window.shell_page.setIndex(0)
    window.processing_mode_choice.setIndex(1)
    assert text("transmission_status_label") == "Transmission: Stopped / Bypass"
    window.processing_mode_choice.setIndex(0)
    assert text("transmission_status_label") == "Transmission: Stopped / Normal"
    window.shell_texts["config_warning_banner"].update(text="Warning", shown=True)

    # A transport cycle with the audio engine faked: no device is opened.
    native = window.processor

    class Engine:
        running = False

        def __getattr__(self, name):
            return getattr(native, name)

        def is_running(self) -> bool:
            return self.running

        def stop(self) -> None:
            self.running = False

        def set_noise_model(self, _model: str) -> bool:
            return True

    engine: Any = Engine()

    def start(processor: Engine, *_devices: object) -> str:
        processor.running = True
        return "started"

    monkeypatch.setattr("mic_eq.ui.engine_session.start_processor_for_route", start)
    window.processor = window.engine_session.processor = engine
    noise = window.noise_suppression_state
    monkeypatch.setattr(noise, "processor", engine)
    monkeypatch.setattr(noise, "models", (*noise.models, ("deepfilter-ll", "DeepFilterNet LL")))

    # A device change updates the route text.
    window.input_choice.addItem("Microphone", DeviceIdentity(name="Microphone", direction="input"))
    window.output_choice.addItem("Destination", DeviceIdentity(name="Destination", direction="output"))
    window.output_choice.setCurrentIndex(window.output_choice.count() - 1)
    assert text("route_status_label") == "Route: Microphone -> Destination"
    window.input_choice.addItem("Headset", DeviceIdentity(name="Headset", direction="input"))
    window.input_choice.setCurrentIndex(window.input_choice.count() - 1)
    assert text("route_status_label") == "Route: Headset -> Destination"
    monkeypatch.setattr(window, "_apply_input_preferences_for_current_route", lambda: None)

    window.user_mute_checkbox_action.setChecked(True)
    assert text("transmission_status_label") == "Transmission: Stopped / Normal / Muted"
    window.user_mute_checkbox_action.setChecked(False)
    assert text("transmission_status_label") == "Transmission: Stopped / Normal"

    # Applying a preset makes it the saved one; a noise-model edit then modifies it.
    preset = window.configuration.current
    preset.name = "Probe"
    assert window._report_load(window.configuration.load(preset, PresetOrigin(), remember=True))
    assert text("preset_status_label") == "Preset: Probe (saved)"
    noise.set_value("model", "deepfilter-ll")
    assert text("preset_status_label") == "Preset: Probe (unsaved changes)"

    window.start_btn_action.trigger()
    assert engine.running
    assert text("transmission_status_label") == "Transmission: Running / Normal"
    assert window.stop_btn_action.isEnabled() and not window.start_btn_action.isEnabled()
    window._update_meters()
    window._update_diagnostics()
    window.stop_btn_action.trigger()
    assert not engine.running
    assert text("transmission_status_label") == "Transmission: Stopped / Normal"
    assert window.start_btn_action.isEnabled() and not window.stop_btn_action.isEnabled()
    window._update_meters()

    assert refreshes == [window.SETTINGS_PAGE_INDEX]
    assert window.configuration.current.eq.to_dict() == before.eq.to_dict()
    assert_scene_shown()
    window._quitting = True
    window.close()
    assert_scene_shown()


def test_failed_gate_initialization_retains_configuration_recovery_barrier(qapp, monkeypatch) -> None:
    _load_config_without_devices(monkeypatch)

    def fail_gate(*_args):
        raise RuntimeError("gate unavailable during initialization and recovery")

    monkeypatch.setattr("mic_eq.ui.gate_state.GateState._write", fail_gate)
    window = MainWindow()
    assert "configuration" in window.engine_session.view.mute_reasons
    assert not window.processor.is_running()


def test_deesser_controls_share_exact_settings_and_derived_availability(quick_window) -> None:
    bridge = quick_window.quick_bridge
    rows = _rows(bridge.model["stages"][2])
    state = quick_window.deesser_state
    state.set_settings({"auto_enabled": False, "attack_ms": 2.125})
    attack = rows["Attack"]["proxy"]
    assert attack.value == 2.13
    rows["Auto"]["proxy"].click()
    rows["Auto"]["proxy"].released()
    assert not rows["Threshold"]["proxy"].enabled
    assert not rows["Ratio"]["proxy"].enabled
    rows["Low cut"]["proxy"].setValue(12000)
    rows["Low cut"]["proxy"].released()
    assert rows["High cut"]["proxy"].value == 12200
    assert state.get_settings()["attack_ms"] == 2.125
    assert quick_window.configuration.current.deesser.high_cut_hz == 12200


def test_deesser_auto_hint_shows_while_auto_is_on(quick_window) -> None:
    hint = quick_window.shell_texts["deesser_auto_hint"]
    card = quick_window.quick_bridge.model["stages"][2]
    assert hint in [row["proxy"] for row in card["rows"]]
    assert hint.text == "Threshold and ratio follow Auto while it is on."
    quick_window.deesser_state.set_settings({"auto_enabled": True})
    assert hint.shown
    quick_window.deesser_state.set_settings({"auto_enabled": False})
    assert not hint.shown
    quick_window.deesser_state.set_settings({"auto_enabled": True})
    assert hint.shown


def test_limiter_reads_shared_state_without_polling(quick_window) -> None:
    bridge = quick_window.quick_bridge
    control = _rows(bridge.model["stages"][-1])["Ceiling"]["proxy"]
    assert isinstance(control, SettingControl)
    assert not hasattr(bridge, "_timer")
    seen = []
    control.changed.connect(lambda: seen.append(control.value))

    quick_window.limiter_state.set_settings({"ceiling_db": -3.257})
    assert seen[-1] == -3.26
    # The control shows a rounded value; the exact one stays the product state.
    assert quick_window.configuration.current.limiter.ceiling_db == -3.257


def test_limiter_quick_edits_preserve_exact_preset_and_undo(quick_window) -> None:
    preset = quick_window.configuration.current
    preset.limiter.ceiling_db = -3.257
    quick_window.configuration.apply(preset)
    quick_window.configuration.commit_edit(label="Exact limiter preset")
    control = _rows(quick_window.quick_bridge.model["stages"][-1])["Ceiling"]["proxy"]
    control.setText("-2.25 dB")
    assert quick_window.configuration.current.limiter.ceiling_db == -2.25
    quick_window.undo_configuration()
    assert quick_window.configuration.current.limiter.ceiling_db == -3.257
    assert control.value == -3.26
    quick_window.redo_configuration()
    assert control.value == -2.25
    assert quick_window.configuration.current.limiter.ceiling_db == -2.25


@pytest.mark.parametrize(("value", "rounded"), [(-1.125, -1.13), (-2.125, -2.13), (-2.005, -2.0)])
def test_limiter_uses_qt_rounding(quick_window, value, rounded) -> None:
    state = quick_window.limiter_state
    control = _rows(quick_window.quick_bridge.model["stages"][-1])["Ceiling"]["proxy"]
    state.set_settings({"ceiling_db": value})
    assert control.value == rounded
    assert state.get_settings()["ceiling_db"] == value
    control.setValue(value)
    control.released()
    assert state.get_settings()["ceiling_db"] == rounded


def test_limiter_quick_rejected_write_restores_state_and_reports_failure(quick_window) -> None:
    state = quick_window.limiter_state
    native = state.processor

    class RejectCeiling:
        def __getattr__(self, name):
            return getattr(native, name)

        def set_limiter_ceiling(self, value):
            if value == -2.0:
                raise RuntimeError("test limiter write refused")
            native.set_limiter_ceiling(value)

    before = state.get_settings()
    state.processor = RejectCeiling()
    control = _rows(quick_window.quick_bridge.model["stages"][-1])["Ceiling"]["proxy"]
    control.setText("-2 dB")
    assert state.get_settings() == before
    assert control.value == round(float(before["ceiling_db"]), 2)
    assert "test limiter write refused" in quick_window.status_message.text
    control.setText("not a number")
    assert state.get_settings() == before


def test_pending_limiter_failure_cannot_enter_history(quick_window) -> None:
    state = quick_window.limiter_state
    native = state.processor

    class RejectCeiling:
        def __getattr__(self, name):
            return getattr(native, name)

        def set_limiter_ceiling(self, value):
            if value == -2.0:
                raise RuntimeError("pending write refused")
            native.set_limiter_ceiling(value)

    state.set_settings({})
    state._rate_limiter.interval_ms = 5000
    state.processor = RejectCeiling()
    before = quick_window.configuration.history.current
    state.set_value("ceiling_db", -2.0)
    assert state.get_settings()["ceiling_db"] == -2.0
    assert not quick_window.configuration.commit_edit()
    assert quick_window.configuration.history.current == before
    assert state.get_settings()["ceiling_db"] != -2.0


def test_failed_limiter_recovery_blocks_restart_until_configuration_reapplied(quick_window) -> None:
    state = quick_window.limiter_state
    native = state.processor
    preset = quick_window.configuration.current

    class RejectWrites:
        def __getattr__(self, name):
            return getattr(native, name)

        def set_limiter_ceiling(self, _value):
            raise RuntimeError("ceiling unavailable during rollback too")

    state.processor = RejectWrites()
    control = _rows(quick_window.quick_bridge.model["stages"][-1])["Ceiling"]["proxy"]
    control.setText("-2 dB")
    assert "configuration" in quick_window.engine_session.view.mute_reasons
    assert not quick_window.engine_session.start_now(interactive=False)
    assert "recovery failed" in quick_window.status_message.text
    assert not quick_window.configuration.commit_edit()
    state.processor = native
    quick_window.configuration.apply(preset)
    assert "configuration" not in quick_window.engine_session.view.mute_reasons


def test_scene_loads_cleanly(quick_window) -> None:
    view = quick_window
    assert isinstance(view, QQuickView)
    assert view.status() == QQuickView.Status.Ready
    assert view.errors() == []
    # Binding errors are only warnings to Qt; here they fail the test.
    assert vars(quick_window)["scene_messages"] == []
    # Meters age their own peak holds, so nothing needs a visible widget to run.
    meter = quick_window.input_meter
    meter.set_levels(-30.0, -0.2)
    assert meter.is_clipping and meter.decay_timer.isActive()


def test_the_window_can_shrink_to_900_by_640(quick_window) -> None:
    assert quick_window.minimumWidth() <= 900
    assert quick_window.minimumHeight() <= 640


def test_the_page_state_ignores_an_index_outside_the_pages(quick_window) -> None:
    page = quick_window.shell_page
    page.setIndex(len(PAGE_NAMES))
    page.setIndex(-1)
    assert page.currentIndex() == 0
    page.setIndex(quick_window.HEALTH_PAGE_INDEX)
    page.setIndex(len(PAGE_NAMES))
    assert page.currentIndex() == quick_window.HEALTH_PAGE_INDEX


def test_field_proxy_writes_through_to_the_gate_state(quick_window) -> None:
    gate = _rows(quick_window.quick_bridge.model["stages"][1])
    threshold = gate["Threshold"]["proxy"]
    state = quick_window.gate_state

    threshold.setValue(-33.0)
    assert state.get_settings()["threshold_db"] == pytest.approx(-33.0)
    assert threshold.value == pytest.approx(-33.0)

    threshold.setText("-28 dB")
    assert state.get_settings()["threshold_db"] == pytest.approx(-28.0)
    threshold.setText("not a number")
    assert state.get_settings()["threshold_db"] == pytest.approx(-28.0)

    threshold.setValue(1000.0)
    assert state.get_settings()["threshold_db"] == threshold.maximum


def test_toggle_combo_and_page_proxies(quick_window) -> None:
    model = quick_window.quick_bridge.model
    gate_card = model["stages"][1]
    state = quick_window.gate_state
    before = state.get_settings()["enabled"]
    gate_card["toggle"].click()
    assert state.get_settings()["enabled"] is not before
    assert gate_card["toggle"].checked is state.get_settings()["enabled"]

    mode = model["top"]["mode"]
    choice = quick_window.processing_mode_choice
    assert mode.items == [choice.itemText(i) for i in range(choice.count())]
    mode.setIndex(1)
    assert choice.currentData() == "bypass" and quick_window.processor.is_bypass()

    model["page"].setIndex(MainWindow.HEALTH_PAGE_INDEX)
    assert quick_window.shell_page.currentIndex() == MainWindow.HEALTH_PAGE_INDEX


def test_health_notifies_without_widget_polling(quick_window) -> None:
    bridge = quick_window.quick_bridge
    status = bridge.model["health"]["signal"][0]["proxy"]
    seen: list[str] = []
    status.changed.connect(lambda: seen.append(status.text))
    quick_window._set_health_chip("input_health_label", "Input: hot", "warn")
    assert seen == ["Input: hot"]
    assert status.state == "warn"


def test_chain_lines_stay_quiet_on_a_meter_tick_that_changes_no_line(quick_window) -> None:
    lines = quick_window.quick_bridge.model["sidebar"]["lines"]
    before = lines.lines
    emitted = QSignalSpy(lines.changed)
    quick_window.processing_meters.compressor_gr.changed.emit()
    assert emitted.count() == 0
    assert lines.lines == before


def test_opening_settings_refreshes_the_login_shortcut(quick_window, monkeypatch) -> None:
    window = quick_window
    opened: list[int] = []
    monkeypatch.setattr(
        window, "_refresh_login_startup_action", lambda: opened.append(window.shell_page.currentIndex())
    )
    page = window.quick_bridge.model["page"]
    page.setIndex(window.HEALTH_PAGE_INDEX)
    assert opened == []
    page.setIndex(window.SETTINGS_PAGE_INDEX)
    page.setIndex(0)
    page.setIndex(window.SETTINGS_PAGE_INDEX)
    assert opened == [window.SETTINGS_PAGE_INDEX] * 2


def test_every_stage_is_in_the_model(quick_window) -> None:
    model = quick_window.quick_bridge.model
    assert [card["title"] for card in model["stages"]] == [
        "NOISE SUPPRESSION",
        "NOISE GATE",
        "DE-ESSER",
        "COMPRESSOR",
        "WARMTH",
        "LIMITER",
    ]
    for card in model["stages"]:
        assert card["toggle"] is not None
        assert card["rows"]
    assert len(model["eq"]["bands"]) == 10
    assert [card["title"] for card in model["settings"]["cards"]] == [
        "OPTIONS",
        "TRAY AND BACKGROUND",
        "HELP",
    ]


def test_native_quick_graph_paints_and_selects_shared_state(quick_window) -> None:
    eq = quick_window.quick_bridge.model["eq"]
    curve = quick_window.eq_presentation.graph_model
    item = EQGraphItem()
    item.setWidth(900)
    item.setHeight(300)
    item.graph = eq["curve"]

    image = QImage(900, 300, QImage.Format.Format_ARGB32_Premultiplied)
    image.fill(Qt.GlobalColor.transparent)
    painter = QPainter(image)
    item.paint(painter)
    painter.end()
    assert image.pixelColor(450, 150).alpha() > 0

    x, y = EQGraphGeometry.band_handle_position(curve.bands, 3, 900, 300)
    press = QMouseEvent(
        QEvent.Type.MouseButtonPress,
        QPointF(x, y),
        QPointF(x, y),
        Qt.MouseButton.LeftButton,
        Qt.MouseButton.LeftButton,
        Qt.KeyboardModifier.NoModifier,
    )
    item.mousePressEvent(press)
    assert eq["band"].index == 3


def _find(item, kind: str, proxy):
    for child in item.childItems():
        if kind in child.metaObject().className() and child.property("proxy") is proxy:
            return child
        found = _find(child, kind, proxy)
        if found is not None:
            return found
    return None


def test_scene_controls_drive_the_shared_state(quick_window, qapp) -> None:
    """Click and drag in the scene itself, not on the proxies."""

    from PySide6.QtTest import QTest

    quick_window.resize(1400, 900)
    qapp.processEvents()
    view = quick_window
    model = quick_window.quick_bridge.model

    mute = _find(view.rootObject(), "MuteBtn", model["top"]["mute"])
    assert mute is not None
    assert not quick_window.user_mute_checkbox_action.isChecked()
    QTest.mouseClick(
        view,
        Qt.MouseButton.LeftButton,
        pos=mute.mapToScene(QPointF(12, mute.height() / 2)).toPoint(),
    )
    assert quick_window.user_mute_checkbox_action.isChecked()
    assert quick_window.engine_session.view.user_muted

    def band_gain() -> float:
        return quick_window.eq_state.get_eq_settings().bands[0].gain_db

    quick_window.shell_page.setIndex(quick_window.EQUALIZER_PAGE_INDEX)
    # The page lays out once it shows; read the fader's place after that.
    QTest.qWait(50)
    fader = _find(view.rootObject(), "Fader", model["eq"]["bands"][0]["gain"])
    assert fader is not None
    start = fader.mapToScene(QPointF(fader.width() / 2, fader.height() / 2)).toPoint()
    end = fader.mapToScene(QPointF(fader.width() * 0.8, fader.height() / 2)).toPoint()
    assert band_gain() == 0
    QTest.mousePress(view, Qt.MouseButton.LeftButton, pos=start)
    QTest.mouseMove(view, end)
    QTest.mouseRelease(view, Qt.MouseButton.LeftButton, pos=end)
    assert band_gain() > 3


def test_dragging_the_headphone_volume_lands_on_every_whole_percent(quick_window, qapp) -> None:
    view = quick_window
    page = _scene_item(view, "overviewPage")
    fader = _scene_item(view, "monitorVolumeFader")

    def travel() -> float:
        return fader.property("availableWidth") - fader.property("handle").width()

    # The narrowest window gives the handle the least travel: still a pixel per percent.
    view.resize(view.minimumWidth(), 900)
    QTest.qWait(50)
    assert travel() >= 100

    view.resize(1400, 900)
    QTest.qWait(50)
    _reveal(page, fader)
    start = fader.mapToScene(QPointF(0, fader.height() / 2)).toPoint()
    seen = set()
    QTest.mousePress(view, Qt.MouseButton.LeftButton, pos=start)
    for x in range(int(fader.width()) + 1):
        QTest.mouseMove(view, start + QPoint(x, 0))
        seen.add(view.monitor_volume_state.value)
    QTest.mouseRelease(view, Qt.MouseButton.LeftButton, pos=start + QPoint(int(fader.width()), 0))
    assert seen == {float(percent) for percent in range(101)}


def test_dragging_a_band_gain_lands_on_every_half_decibel_and_the_keys_set_the_tenths(quick_window, qapp) -> None:
    view = quick_window

    def band_gain() -> float:
        return view.eq_state.get_eq_settings().bands[0].gain_db

    view.shell_page.setIndex(view.EQUALIZER_PAGE_INDEX)
    view.resize(1400, 900)
    QTest.qWait(50)
    fader = _scene_item(view, "bandGainFader")
    start = fader.mapToScene(QPointF(0, fader.height() / 2)).toPoint()
    seen = set()
    QTest.mousePress(view, Qt.MouseButton.LeftButton, pos=start)
    for x in range(int(fader.width()) + 1):
        QTest.mouseMove(view, start + QPoint(x, 0))
        seen.add(band_gain())
    QTest.mouseRelease(view, Qt.MouseButton.LeftButton, pos=start + QPoint(int(fader.width()), 0))
    assert seen == {half / 2 for half in range(-24, 25)}

    fader.forceActiveFocus(Qt.FocusReason.TabFocusReason)
    QTest.keyClick(view, Qt.Key.Key_Left)
    assert band_gain() == pytest.approx(11.9)


def test_the_sidebar_marks_the_health_and_settings_pages_while_they_are_shown(quick_window, qapp) -> None:
    view = quick_window
    ground = _scene_item(view, "healthCurrentGround")
    settings = _scene_item(view, "settingsButton")

    def marked() -> tuple[bool, bool]:
        qapp.processEvents()
        return ground.isVisible(), settings.property("current")

    assert marked() == (False, False)
    view.shell_page.setIndex(view.HEALTH_PAGE_INDEX)
    assert marked() == (True, False)
    view.shell_page.setIndex(view.SETTINGS_PAGE_INDEX)
    assert marked() == (False, True)
    # The chosen button wears the ground a hovered one does, without the pointer.
    assert not settings.property("hovered")
    assert settings.property("background").property("color") == QColor(PALETTE.control_hover)
    view.shell_page.setIndex(0)
    assert marked() == (False, False)


def test_the_health_mark_is_drawn_again_in_a_new_theme(quick_window, qapp, monkeypatch) -> None:
    from mic_eq.ui.quick_scene import refresh_theme

    view = quick_window
    mark = next(
        item for item in _items(_scene_item(view, "healthChip")) if item.objectName() == "badgeCanvas"
    )
    meta = mark.metaObject()
    QTest.qWait(50)
    paints = QSignalSpy(mark, meta.method(meta.indexOfSignal("painted()")))
    # Whichever way the desktop has it, the other way is a new theme.
    reduced = view.quick_bridge.model["theme"]["reducedMotion"]
    monkeypatch.setenv("AUDIOFORGE_REDUCED_MOTION", "0" if reduced else "1")
    assert refresh_theme()
    assert _wait_until(lambda: paints.count() > 0)


def _graph_item(item):
    for child in item.childItems():
        if isinstance(child, EQGraphItem):
            return child
        found = _graph_item(child)
        if found is not None:
            return found
    return None


@pytest.fixture
def mic_page(quick_window, qapp):
    """The EQ graph and the Equalizer page holding it, in a window the page overflows."""
    quick_window.shell_page.setIndex(quick_window.EQUALIZER_PAGE_INDEX)
    # Below the window's own minimum, which the page fits once no banner takes room.
    quick_window.setMinimumSize(QSize(0, 0))
    quick_window.resize(900, 600)
    qapp.processEvents()
    graph = _graph_item(quick_window.rootObject())
    assert graph is not None
    page = graph
    while page.property("contentY") is None:
        page = page.parentItem()
    assert page.property("contentHeight") > page.height()
    return graph, page


def _handle_point(window, item, band: int) -> QPoint:
    x, y = EQGraphGeometry.band_handle_position(
        window.eq_presentation.graph_model.bands, band, item.width(), item.height()
    )
    return item.mapToScene(QPointF(x, y)).toPoint()


def _drag_distance() -> int:
    return QGuiApplication.styleHints().startDragDistance()


def _drag_up(view, start: QPoint, steps: int = 8, step: int = 8):
    """Press at ``start``, yield after each move up, release when exhausted."""
    QTest.mousePress(view, Qt.MouseButton.LeftButton, pos=start)
    pos = start
    for _ in range(steps):
        pos = pos - QPoint(0, step)
        QTest.mouseMove(view, pos, delay=5)
        yield pos
    QTest.mouseRelease(view, Qt.MouseButton.LeftButton, pos=pos)


def _wait_until(condition, timeout_ms: int = 3000) -> bool:
    """Run the event loop in short slices until ``condition()`` holds or time runs out."""
    deadline = time.monotonic() + timeout_ms / 1000
    while not condition() and time.monotonic() < deadline:
        QTest.qWait(5)
    return condition()


def _touch_drag_up(view, start: QPoint, steps: int, step: int):
    """Like :func:`_drag_up` with a finger.

    Qt Quick delivers a touch move with the next frame and merges moves that
    arrive within one frame, so each move waits for two frames to be rendered:
    the second begins after the move was queued.
    """
    frames = QSignalSpy(view.afterRendering)
    touch = QTest.touchEvent(view, QTest.createTouchDevice())
    touch.press(0, start, view)
    touch.commit()
    pos = start
    for _ in range(steps):
        pos = pos - QPoint(0, step)
        touch.move(0, pos, view)
        touch.commit()
        rendered = frames.count() + 2
        _wait_until(lambda: frames.count() >= rendered)
        yield pos
    touch.release(0, pos, view)
    touch.commit()


def test_a_band_drag_is_not_taken_over_by_the_page(quick_window, mic_page) -> None:
    item, page = mic_page
    graph = quick_window.eq_presentation.graph_model
    band = 4
    finished = QSignalSpy(graph.bandDragFinished)

    gains = []
    for pos in _drag_up(
        quick_window,
        _handle_point(quick_window, item, band),
        step=_drag_distance() + 2,
    ):
        assert graph.dragging_band_index == band
        assert page.property("contentY") == 0
        gains.append(graph.bands[band][2])

    assert all(before < after for before, after in zip(gains, gains[1:]))
    assert gains[-1] == EQGraphGeometry.y_to_gain(
        item.mapFromScene(QPointF(pos)).y(), item.width(), item.height()
    )
    # An ordinary release finishes the drag once, and Qt's later ungrab adds nothing.
    assert graph.dragging_band_index is None
    assert finished.count() == 1
    assert finished.at(0)[0] == band and finished.at(0)[2] == gains[-1]
    assert not item.keepMouseGrab()
    committed = quick_window.eq_state.get_eq_settings().bands[band].gain_db
    assert committed == pytest.approx(gains[-1])


def test_a_mouse_drag_does_not_scroll_the_page_but_the_wheel_does(
    quick_window, mic_page
) -> None:
    item, page = mic_page
    view = quick_window
    margin = QPointF(3, 200)
    for owner, spot in ((page, margin), (item, QPointF(10, 10))):
        for _ in _drag_up(view, owner.mapToScene(spot).toPoint()):
            assert page.property("contentY") == 0

    QTest.wheelEvent(view, page.mapToScene(margin), QPoint(0, -120))
    assert _wait_until(lambda: page.property("contentY") > 0)


def test_a_lost_mouse_grab_finishes_the_band_drag(quick_window, mic_page) -> None:
    item, _page = mic_page
    view = quick_window
    graph = quick_window.eq_presentation.graph_model
    band = 4
    start = _handle_point(quick_window, item, band)
    finished = QSignalSpy(graph.bandDragFinished)

    QTest.mousePress(view, Qt.MouseButton.LeftButton, pos=start)
    QTest.mouseMove(view, start - QPoint(0, 24), delay=5)
    assert graph.dragging_band_index == band
    gain = graph.bands[band][2]
    assert gain > 0

    item.ungrabMouse()

    assert graph.dragging_band_index is None
    assert not item.keepMouseGrab()
    assert finished.count() == 1
    assert finished.at(0)[0] == band and finished.at(0)[2] == gain
    committed = quick_window.eq_state.get_eq_settings().bands[band].gain_db
    assert committed == pytest.approx(gain)
    # No stale origin is left for Escape to jump back to.
    QTest.keyClick(view, Qt.Key.Key_Escape)
    assert graph.bands[band][2] == gain
    # The button coming up afterwards finishes nothing twice.
    QTest.mouseRelease(view, Qt.MouseButton.LeftButton, pos=start - QPoint(0, 24))
    assert finished.count() == 1 and graph.bands[band][2] == gain


def test_touch_still_flicks_the_page(quick_window, mic_page) -> None:
    _item, page = mic_page
    start = page.mapToScene(QPointF(200, page.height() - 30)).toPoint()
    for _ in _touch_drag_up(quick_window, start, steps=12, step=10):
        pass
    assert page.property("contentY") > 0


def test_a_touch_band_drag_is_not_taken_over_by_the_page(
    quick_window, mic_page
) -> None:
    item, page = mic_page
    graph = quick_window.eq_presentation.graph_model
    band = 4
    start = _handle_point(quick_window, item, band)

    gains = []
    for _ in _touch_drag_up(
        quick_window, start, steps=8, step=_drag_distance() + 2
    ):
        assert graph.dragging_band_index == band
        assert page.property("contentY") == 0
        gains.append(graph.bands[band][2])

    assert all(before < after for before, after in zip(gains, gains[1:]))
    assert graph.dragging_band_index is None
    committed = quick_window.eq_state.get_eq_settings().bands[band].gain_db
    assert committed == pytest.approx(gains[-1])


def test_a_click_does_not_scroll_its_control_away(quick_window, mic_page, qapp) -> None:
    item, page = mic_page
    view = quick_window
    graph = quick_window.eq_presentation.graph_model
    band = 4
    quick_window.requestActivate()
    page.setProperty("contentY", 150)
    qapp.processEvents()
    assert not item.hasActiveFocus()
    start = _handle_point(quick_window, item, band)
    assert page.contains(page.mapFromScene(QPointF(start)))
    gain = graph.bands[band][2]

    QTest.mousePress(view, Qt.MouseButton.LeftButton, pos=start)
    assert item.hasActiveFocus()
    assert page.property("contentY") == 150
    QTest.mouseMove(view, start + QPoint(1, 0), delay=5)
    QTest.mouseRelease(view, Qt.MouseButton.LeftButton, pos=start + QPoint(1, 0))

    assert page.property("contentY") == 150
    assert graph.bands[band][2] == gain


def _rebaseline(window) -> None:
    """Make the current state the saved preset and the start of the history."""
    window.configuration.mark_saved(window.configuration.current, Path("rebaselined.json"))
    window.configuration.start_history()


@pytest.mark.parametrize("offset", [(0, 0), (5, 5)])
def test_a_click_on_a_knob_leaves_the_band_alone(
    quick_window, mic_page, qapp, offset
) -> None:
    item, _page = mic_page
    state = quick_window.eq_state
    graph = quick_window.eq_presentation.graph_model
    band = 4
    # Off the graph's whole-Hz, 0.1 dB grid, so snapping to it would show.
    state.set_band(
        band, replace(state.get_band(band), frequency_hz=437.5, gain_db=2.35), edited=False
    )
    state.flush()
    qapp.processEvents()
    _rebaseline(quick_window)
    before = state.get_band(band)
    assert graph.bands[band][1:3] == (437.5, 2.35)

    QTest.mouseClick(
        quick_window,
        Qt.MouseButton.LeftButton,
        pos=_handle_point(quick_window, item, band) + QPoint(*offset),
    )
    qapp.processEvents()

    assert graph.bands[band][1:3] == (437.5, 2.35)
    assert state.get_band(band) == before
    assert not quick_window.quick_bridge.model["presets"]["status"].data["modified"]
    assert not quick_window._undo_action.isEnabled()


def test_a_click_on_an_octave_bandwidth_band_keeps_its_bandwidth(
    quick_window, mic_page, qapp
) -> None:
    item, _page = mic_page
    view = quick_window
    state = quick_window.eq_state
    band = 4
    octave = replace(
        state.get_band(band),
        frequency_hz=437.5,
        gain_db=2.35,
        q=q_from_bandwidth_octaves(437.5, 1.0),
        bandwidth_mode="octaves",
        bandwidth_octaves=1.0,
    )
    state.set_band(band, octave, edited=False)
    state.flush()
    qapp.processEvents()
    _rebaseline(quick_window)

    QTest.mouseClick(view, Qt.MouseButton.LeftButton, pos=_handle_point(quick_window, item, band))
    qapp.processEvents()

    assert state.get_band(band) == octave
    assert not quick_window.quick_bridge.model["presets"]["status"].data["modified"]
    assert not quick_window._undo_action.isEnabled()

    start = _handle_point(quick_window, item, band)
    QTest.mousePress(view, Qt.MouseButton.LeftButton, pos=start)
    QTest.mouseMove(view, start + QPoint(30, 0), delay=5)
    QTest.mouseRelease(view, Qt.MouseButton.LeftButton, pos=start + QPoint(30, 0))

    dragged = state.get_band(band)
    assert dragged.frequency_hz != octave.frequency_hz
    assert (dragged.bandwidth_mode, dragged.bandwidth_octaves) == ("q", None)


def test_escape_puts_an_octave_bandwidth_band_back_whole(
    quick_window, mic_page, qapp
) -> None:
    item, _page = mic_page
    view = quick_window
    state = quick_window.eq_state
    band = 4
    octave = replace(
        state.get_band(band),
        frequency_hz=1280.0,
        gain_db=0.0,
        q=q_from_bandwidth_octaves(1280.0, 1.0),
        bandwidth_mode="octaves",
        bandwidth_octaves=1.0,
    )
    state.set_band(band, octave, edited=False)
    state.flush()
    qapp.processEvents()
    _rebaseline(quick_window)

    start = _handle_point(quick_window, item, band)
    QTest.mousePress(view, Qt.MouseButton.LeftButton, pos=start)
    QTest.mouseMove(view, start + QPoint(30, -20), delay=5)
    assert state.get_band(band).bandwidth_mode == "q"
    QTest.keyClick(view, Qt.Key.Key_Escape)
    QTest.mouseRelease(view, Qt.MouseButton.LeftButton, pos=start + QPoint(30, -20))
    qapp.processEvents()

    assert state.get_band(band) == octave
    assert not quick_window.quick_bridge.model["presets"]["status"].data["modified"]
    assert not quick_window._undo_action.isEnabled()


def test_a_drag_moves_the_band_by_the_pointers_travel(quick_window, mic_page) -> None:
    item, page = mic_page
    view = quick_window
    graph = quick_window.eq_presentation.graph_model
    band = 4
    width, height = item.width(), item.height()
    x, y = EQGraphGeometry.band_handle_position(graph.bands, band, width, height)
    # Pressed 10 px from the handle's centre, still inside its hit radius.
    start = _handle_point(quick_window, item, band) + QPoint(7, 7)

    QTest.mousePress(view, Qt.MouseButton.LeftButton, pos=start)
    # The first move already passes the drag distance, and the band takes all of it.
    for dx, dy in ((_drag_distance() + 2, 0), (30, -16)):
        QTest.mouseMove(view, start + QPoint(dx, dy), delay=5)
        assert page.property("contentY") == 0
        assert graph.bands[band][1] == pytest.approx(
            EQGraphGeometry.x_to_frequency(x + dx, width, height), abs=1.0
        )
        assert graph.bands[band][2] == pytest.approx(
            EQGraphGeometry.y_to_gain(y + dy, width, height), abs=0.11
        )
    QTest.mouseRelease(view, Qt.MouseButton.LeftButton, pos=start + QPoint(30, -16))

    committed = quick_window.eq_state.get_band(band)
    assert committed.frequency_hz == pytest.approx(graph.bands[band][1])
    assert committed.gain_db == pytest.approx(graph.bands[band][2])


@pytest.fixture
def wide_page(quick_window, mic_page, qapp):
    """The Equalizer page in a window wide enough for the whole EQ card to show."""
    page = mic_page[1]
    # The Equalizer page holds the EQ card alone, so only a window below the minimum overflows it.
    quick_window.resize(1300, 560)
    qapp.processEvents()
    assert page.property("contentHeight") > page.height()
    return page


def _reveal(page, item) -> QPoint:
    """Scroll ``item`` to the middle of the page and return its centre in the scene."""
    top = item.mapToItem(page.property("contentItem"), QPointF(0, 0)).y()
    limit = page.property("contentHeight") - page.height()
    page.setProperty("contentY", min(max(0, top - page.height() / 2), limit))
    centre = item.mapToScene(QPointF(item.width() / 2, item.height() / 2))
    assert page.contains(page.mapFromScene(centre))
    return centre.toPoint()


def _band_box(window, name: str):
    """The selected band's control ``name``, and its value box in the scene."""
    eq = window.quick_bridge.model["eq"]
    proxy = eq["bands"][eq["band"].index][name]
    return proxy, _find(window.rootObject(), "ValueBox", proxy)


def _type(window, text: str) -> None:
    """Type ``text`` into the window's focused item; QTest.keyClicks takes widgets only."""
    for char in text:
        QTest.keyClick(window, ord(char))


def _escape_event() -> QKeyEvent:
    return QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Escape, Qt.KeyboardModifier.NoModifier)


def test_escape_puts_the_shown_value_back_in_a_value_box(quick_window, wide_page) -> None:
    page = wide_page
    view = quick_window
    index = quick_window.quick_bridge.model["eq"]["band"].index
    frequency, box = _band_box(quick_window, "frequency")
    gain, readout = _band_box(quick_window, "gain")
    shown = frequency.text
    stored = quick_window.eq_state.get_band(index).frequency_hz

    QTest.mouseClick(view, Qt.MouseButton.LeftButton, pos=_reveal(page, box))
    field = view.activeFocusItem()
    QTest.keyClick(view, Qt.Key.Key_A, Qt.KeyboardModifier.ControlModifier)
    _type(view, "777")
    assert field.property("text") == "777"
    QTest.keyClick(view, Qt.Key.Key_Escape)
    assert field.property("text") == shown

    # Focus leaving the box applies nothing.
    QTest.mouseClick(view, Qt.MouseButton.LeftButton, pos=_reveal(page, readout))
    assert frequency.text == shown
    assert quick_window.eq_state.get_band(index).frequency_hz == stored


def test_escape_is_swallowed_only_when_a_value_box_has_an_edit_to_cancel(
    quick_window, wide_page
) -> None:
    page = wide_page
    view = quick_window
    _frequency, box = _band_box(quick_window, "frequency")

    QTest.mouseClick(view, Qt.MouseButton.LeftButton, pos=_reveal(page, box))
    untouched = _escape_event()
    QCoreApplication.sendEvent(view, untouched)
    assert not untouched.isAccepted()

    _type(view, "7")
    edited = _escape_event()
    QCoreApplication.sendEvent(view, edited)
    assert edited.isAccepted()


def test_a_clicked_readout_lets_the_wheel_scroll_the_page(quick_window, wide_page) -> None:
    page = wide_page
    view = quick_window
    _gain, readout = _band_box(quick_window, "gain")

    centre = _reveal(page, readout)
    QTest.mouseClick(view, Qt.MouseButton.LeftButton, pos=centre)
    field = view.activeFocusItem()
    assert field.property("readOnly") and field.hasActiveFocus()
    # The readout sits low on the page, so the page has room to scroll back up.
    before = page.property("contentY")
    assert before > 0
    QTest.wheelEvent(view, QPointF(centre), QPoint(0, 120))

    assert _wait_until(lambda: page.property("contentY") < before)


def test_a_focused_editable_box_still_steps_with_the_wheel(quick_window, wide_page) -> None:
    page = wide_page
    view = quick_window
    frequency, box = _band_box(quick_window, "frequency")

    centre = _reveal(page, box)
    QTest.mouseClick(view, Qt.MouseButton.LeftButton, pos=centre)
    before, scrolled = frequency.value, page.property("contentY")
    QTest.wheelEvent(view, QPointF(centre), QPoint(0, 120))

    assert _wait_until(lambda: frequency.value > before)
    assert page.property("contentY") == scrolled


def test_the_export_names_the_quick_view_and_the_graphics_backend_qt_chose(quick_window) -> None:
    snapshot = quick_window._interface_snapshot()
    assert snapshot["view"] == "quick" and snapshot["classic_reason"] == "none"
    interface = quick_window.rendererInterface()
    expected = {
        QSGRendererInterface.GraphicsApi.Software: "software",
        QSGRendererInterface.GraphicsApi.OpenGL: "opengl",
        QSGRendererInterface.GraphicsApi.Direct3D11: "direct3d11",
        QSGRendererInterface.GraphicsApi.Vulkan: "vulkan",
        QSGRendererInterface.GraphicsApi.Null: "null",
    }
    assert snapshot["graphics_api"] == (
        "unknown" if interface is None else expected.get(interface.graphicsApi(), "unknown")
    )


def _load_config_without_devices(monkeypatch) -> None:
    monkeypatch.setattr("mic_eq.ui.main_window.load_config", AppConfig)
    monkeypatch.setattr("mic_eq.ui.main_window.save_config", lambda _config: True)
    monkeypatch.setattr("mic_eq.ui.main_window_parts.presets.list_presets", lambda: [])
    monkeypatch.setattr("mic_eq.ui.main_window.list_input_devices", lambda: [])
    monkeypatch.setattr("mic_eq.ui.main_window.list_output_devices", lambda: [])


def _judge(window, *, diagnostics, now: float = 0.0, **readings) -> None:
    """One diagnostics tick at monotonic time ``now``: the window's health monitor judges it and the window shows it."""
    view = window.health_monitor.judge(
        diagnostics,
        HealthReadings(
            output_muted=window.engine_session.view.output_muted, processing=window._processing, **readings
        ),
        now=now,
    )
    window._show_health(view)


def test_level_history_follows_the_meters_and_clears_when_they_stop(quick_window) -> None:
    bridge = quick_window.quick_bridge
    quick_window.input_meter.set_levels(-30.0, -20.0)
    quick_window.output_meter.set_levels(-24.0, -12.0)
    bridge._sample_levels()
    bridge._sample_levels()
    assert bridge.levels == [[-30.0, -24.0], [-30.0, -24.0]]
    quick_window.input_meter.set_unavailable()
    quick_window.output_meter.set_unavailable()
    bridge._sample_levels()
    assert bridge.levels == []


def test_the_level_trace_timer_runs_only_while_the_window_shows(quick_window, qapp) -> None:
    timer = quick_window.quick_bridge._trace_timer
    assert timer.isActive()
    quick_window.hide()
    assert not timer.isActive()
    quick_window.show()
    assert timer.isActive()
    quick_window.setWindowState(Qt.WindowState.WindowMinimized)
    qapp.processEvents()
    assert not timer.isActive()
    quick_window.setWindowState(Qt.WindowState.WindowNoState)
    qapp.processEvents()
    assert timer.isActive()


def test_the_undo_age_refreshes_once_a_second_and_only_while_the_window_shows(quick_window, qapp) -> None:
    timer = quick_window.quick_bridge._age_timer
    assert timer.interval() == 1000 and timer.isActive()
    quick_window.hide()
    assert not timer.isActive()
    quick_window.show()
    assert timer.isActive()
    quick_window.setWindowState(Qt.WindowState.WindowMinimized)
    qapp.processEvents()
    assert not timer.isActive()
    quick_window.setWindowState(Qt.WindowState.WindowNoState)
    qapp.processEvents()
    assert timer.isActive()


def test_settings_rows_tell_switches_menus_and_actions_apart(quick_window) -> None:
    cards = quick_window.quick_bridge.model["settings"]["cards"]
    kinds = {row["proxy"].text: row["kind"] for card in cards for row in card["rows"]}
    assert kinds["Startup preset: Last used"] == "menu"
    assert kinds["Run Guided Setup"] == "action"
    assert kinds["Keep running in tray when window is closed"] == "toggle"


def test_scene_gets_structured_values_instead_of_parsing_labels(quick_window) -> None:
    model = quick_window.quick_bridge.model
    status = model["presets"]["status"]
    assert status.data == {
        "name": quick_window.configuration.identity.name,
        "modified": quick_window.configuration.identity.modified,
    }
    assert model["eq"]["diagnostics"].data == {"calibrated": False}
    noise, gate = model["stages"][:2]
    assert noise["trace"] and noise["alert"] is not None
    assert not gate["trace"] and gate["alert"] is None


def _settings_row(window, text: str):
    cards = window.quick_bridge.model["settings"]["cards"]
    return next(
        row["proxy"] for card in cards for row in card["rows"] if row["proxy"].text.startswith(text)
    )


def test_settings_switch_follows_an_action_the_window_corrects_silently(
    quick_window, monkeypatch
) -> None:
    """A refused global shortcut unchecks its action with signals blocked."""

    monkeypatch.setattr(
        "mic_eq.ui.main_window_parts.mute_hotkey.GlobalMuteHotkey.register", lambda _self: (False, "in use")
    )
    action = quick_window._mute_hotkey_action
    row = _settings_row(quick_window, "Enable global mute shortcut")
    with QSignalBlocker(action):
        action.setChecked(True)
    action.changed.emit()
    assert row.checked

    assert not quick_window._register_mute_hotkey("Ctrl+Alt+M")
    assert not action.isChecked()
    assert not row.checked


def test_scene_control_reads_back_a_mode_the_processor_refused(quick_window) -> None:
    mode = quick_window.quick_bridge.model["top"]["mode"]
    choice = quick_window.processing_mode_choice
    native = quick_window.processor

    class RejectBypass:
        def __getattr__(self, name):
            return getattr(native, name)

        def set_bypass(self, enabled):
            if enabled:
                raise RuntimeError("bypass unavailable")
            native.set_bypass(enabled)

    quick_window.processor = quick_window.engine_session.processor = RejectBypass()
    quick_window.processing_mode_state.processor = quick_window.processor
    notified: list[bool] = []
    mode.changed.connect(lambda: notified.append(True))
    mode.setIndex(1)
    assert choice.currentIndex() == 0 and mode.index == 0
    assert notified


def test_redo_button_follows_the_history(quick_window) -> None:
    redo = quick_window.quick_bridge.model["presets"]["redo"]
    assert not quick_window.redo_button_action.isEnabled()
    quick_window.gate_state.set_value("enabled", not quick_window.gate_state.get_settings()["enabled"])
    quick_window.undo_configuration()
    assert quick_window.redo_button_action.isEnabled() == quick_window._redo_action.isEnabled()
    assert quick_window.redo_button_action.isEnabled()
    assert redo.enabled


def test_keyboard_focus_scrolls_its_control_into_view(quick_window, qapp) -> None:
    quick_window.resize(900, 600)
    quick_window.requestActivate()
    view = quick_window
    qapp.processEvents()
    compressor = quick_window.quick_bridge.model["stages"][3]
    quick_window.quick_bridge.model["inspector"].show("compressor")
    QTest.qWait(400)
    disclosure = next(
        item for item in _items(view.rootObject())
        if item.metaObject().className().startswith("Disclosure") and item.property("subject") == "Compressor"
    )
    disclosure.setProperty("open", True)
    QTest.qWait(100)  # the opened rows are laid out
    toggle = _find(view.rootObject(), "Toggle", _rows(compressor)["Sidechain high-pass"]["proxy"])
    assert toggle is not None
    page = toggle
    while page is not None and page.property("contentY") is None:
        page = page.parentItem()
    assert page is not None and page.property("contentY") == 0
    toggle.forceActiveFocus()
    assert _wait_until(lambda: page.property("contentY") > 0)


def _items(root):
    for child in root.childItems():
        yield child
        yield from _items(child)


def test_the_inspector_state_opens_known_stages_and_keeps_the_last_one_while_closed(qapp) -> None:
    owner = QObject()
    state = InspectorState(owner, ["gate", "limiter"])
    spy = QSignalSpy(state.changed)
    state.show("equalizer")
    assert (state.shown, state.stageKey, spy.count()) == (False, "", 0)
    state.show("gate")
    state.show("gate")
    assert (state.shown, state.stageKey, spy.count()) == (True, "gate", 1)
    state.show("limiter")
    state.close()
    state.close()
    # The panel that fades out is the one that was open.
    assert (state.shown, state.stageKey, spy.count()) == (False, "limiter", 3)


# The software renderer's solid glass is checked under that renderer, in quick_software_checks.py.
GLASS_CASES = {
    "blurred": ({}, True),
    "reduced-transparency": ({"theme": {"reducedTransparency": True}}, False),
    "contrast": ({"theme": {"highContrast": True}}, False),
}


def _glass_probe(theme_changes: dict, glass_body: str = ""):
    """A GlassPanel over a plain backdrop in an engine of its own: (probe or None, engine, errors)."""
    from PySide6.QtCore import QByteArray, QUrl
    from PySide6.QtQml import QQmlComponent, QQmlEngine

    from mic_eq.ui.quick_scene import QML_DIR, quick_theme

    theme = {**quick_theme(), "reducedTransparency": False, "highContrast": False, **theme_changes}
    engine = QQmlEngine()
    engine.rootContext().setContextProperty("theme", theme)
    # Owned by the engine, so what it creates outlives this function.
    component = QQmlComponent(engine, engine)
    source = (
        "import QtQuick\nItem {\n    Rectangle { id: behind; width: 200; height: 200 }\n"
        f"    GlassPanel {{ objectName: \"glass\"; width: 100; height: 100; backdrop: behind; {glass_body} }}\n}}\n"
    )
    component.setData(QByteArray(source.encode()), QUrl.fromLocalFile(str(QML_DIR / "GlassProbe.qml")))
    probe = component.create()
    return probe, engine, [error.toString() for error in component.errors()]


def test_hidden_glass_captures_and_blurs_nothing(qapp) -> None:
    probe, engine, errors = _glass_probe({})
    assert probe is not None, errors
    glass, blur = (probe.findChild(QObject, name) for name in ("glass", "glassBlur"))
    assert glass is not None and blur is not None
    assert blur.property("active") is True
    glass.setProperty("visible", False)
    assert blur.property("active") is False
    glass.setProperty("visible", True)
    assert blur.property("active") is True
    probe.deleteLater()
    engine.deleteLater()


def test_the_glass_blur_follows_the_renderer_and_cannot_be_forced(qapp) -> None:
    probe, engine, errors = _glass_probe({}, "blurAllowed: false")
    assert probe is None
    assert any("blurAllowed" in error and "read-only" in error for error in errors), errors
    engine.deleteLater()


@pytest.mark.parametrize("case", GLASS_CASES)
def test_the_glass_panel_is_solid_without_its_blur(qapp, case) -> None:
    changes, blurred = GLASS_CASES[case]
    probe, engine, errors = _glass_probe(changes.get("theme", {}))
    assert probe is not None, errors
    glass, blur, fill = (probe.findChild(QObject, name) for name in ("glass", "glassBlur", "glassFill"))
    assert glass is not None and blur is not None and fill is not None
    assert glass.property("effectsOn") is blurred
    assert blur.property("active") is blurred
    assert fill.property("color").name(QColor.NameFormat.HexArgb) == (
        PALETTE.glass if blurred else PALETTE.glass_solid
    )
    probe.deleteLater()
    engine.deleteLater()


def _queue_limiter_ceiling(window, *, reject: bool = False) -> list[float]:
    state = window.limiter_state
    native = state.processor
    state.set_settings({"ceiling_db": -1.0})
    written: list[float] = []

    class CeilingProbe:
        def __getattr__(self, name):
            return getattr(native, name)

        def set_limiter_ceiling(self, value):
            if reject and value == -3.0:
                raise RuntimeError("queued ceiling rejected")
            native.set_limiter_ceiling(value)
            written.append(value)

    state.processor = CeilingProbe()
    state._rate_limiter.interval_ms = 60000
    state.set_value("ceiling_db", -3.0)
    assert state.get_settings()["ceiling_db"] == -3.0
    assert state._rate_limiter._pending_fn is not None
    assert written == []
    return written


def test_failed_bulk_configuration_restores_applied_not_queued_settings(quick_window) -> None:
    window = quick_window
    candidate = window.configuration.current
    candidate.deesser.threshold_db = -22.0
    written = _queue_limiter_ceiling(window)
    native = window.deesser_state.processor

    class RejectCandidate:
        def __getattr__(self, name):
            return getattr(native, name)

        def apply_deesser_settings(self, settings):
            if settings["threshold_db"] == -22.0:
                raise RuntimeError("bulk de-esser candidate rejected")
            native.apply_deesser_settings(settings)

    window.deesser_state.processor = RejectCandidate()
    with pytest.raises(RuntimeError, match="previous sound restored"):
        window.configuration.apply(candidate)
    assert window.limiter_state.get_settings()["ceiling_db"] == -1.0
    assert window.limiter_state._rate_limiter._pending_fn is None
    assert written == [-1.0]


@pytest.mark.parametrize("entrypoint", ["owned", "save_as", "prompt"])
@pytest.mark.parametrize("reject", [True, False], ids=["rejected", "accepted"])
def test_save_entrypoints_capture_only_accepted_pending_settings(
    quick_window, monkeypatch, tmp_path, entrypoint, reject,
) -> None:
    window = quick_window
    written = _queue_limiter_ceiling(window, reject=reject)
    window.configuration.mark_saved(window.configuration.current, tmp_path / "owned.json")
    monkeypatch.setattr("mic_eq.ui.main_window_parts.presets.get_presets_dir", lambda: tmp_path)
    monkeypatch.setattr("mic_eq.ui.dialogs.get_text", lambda *_args, **_kwargs: "Saved sound")
    monkeypatch.setattr("mic_eq.ui.dialogs.question", lambda *_args, **_kwargs: "Yes")
    saved: list[float] = []

    def capture_save(preset, *, filepath=None):
        assert window.limiter_state._rate_limiter._pending_fn is None
        assert written == [-3.0]
        saved.append(preset.limiter.ceiling_db)
        return filepath or tmp_path / "saved.json"

    monkeypatch.setattr(window, "_save_preset_file", capture_save)
    if entrypoint == "owned":
        result = window._save_preset()
    elif entrypoint == "save_as":
        result = window._save_preset_as()
    else:
        result = window._prompt_save_current_preset(
            title="Save", question="Save this sound?", preset_name="Saved sound", description="",
        )
    assert result is (None if entrypoint == "prompt" else not reject)
    assert saved == ([] if reject else [-3.0])
    assert written == ([-1.0] if reject else [-3.0])
    assert window.limiter_state.get_settings()["ceiling_db"] == (-1.0 if reject else -3.0)


def _picker_text(picker) -> str:
    return picker.property("contentItem").property("text")


def test_health_rows_show_their_plain_text_without_opening_technical_details(quick_window) -> None:
    rows = quick_window.quick_bridge.model["health"]["stream"]
    assert all("coded" not in row for row in rows)
    qml_dir = Path(__file__).parents[1] / "mic_eq" / "ui" / "qml"
    qml = "\n".join(path.read_text(encoding="utf-8") for path in qml_dir.glob("*.qml"))
    assert "coded" not in qml and "technical" not in (qml_dir / "HealthRow.qml").read_text(encoding="utf-8")


def test_quick_picker_shows_the_placeholder_while_nothing_is_selected(quick_window, qapp) -> None:
    choice = quick_window.output_choice
    assert choice.property("placeholder") == ""
    choice.clear()
    choice.setPlaceholderText("Select a replacement destination")
    assert choice.property("placeholder") == "Select a replacement destination"
    qapp.processEvents()
    picker = _find(quick_window.rootObject(), "Picker", choice)
    assert picker is not None
    assert _picker_text(picker) == "Select a replacement destination"
    assert picker.property("prompting") is True, "a prompt is set apart from a real choice"
    choice.addItem("Cable Input", DeviceIdentity(name="Cable Input", direction="output"))
    qapp.processEvents()
    assert _picker_text(picker) == "Cable Input"
    assert picker.property("prompting") is False


def test_a_device_name_cut_short_at_the_minimum_window_size_is_whole_in_the_tooltip(
    quick_window, qapp
) -> None:
    from pathlib import Path

    from PySide6.QtGui import QFontDatabase

    # Qt's offscreen platform has no fonts, which makes every name look short.
    font = Path("C:/Windows/Fonts/segoeui.ttf")
    if not font.is_file():
        pytest.skip("The Windows UI font is not installed")
    families = QFontDatabase.applicationFontFamilies(QFontDatabase.addApplicationFont(str(font)))
    previous = qapp.font()
    qapp.setFont(QFont(families[0], 9))
    try:
        quick_window.resize(900, 640)
        names = {
            quick_window.input_choice: "Studio Microphone Array (Realtek High Definition Audio USB Device)",
            quick_window.output_choice: "CABLE Input (VB-Audio Virtual Cable) on the Realtek Digital Output",
        }
        for choice, name in names.items():
            choice.addItem(name, DeviceIdentity(name=name, direction="input"))
        for _ in range(3):
            qapp.processEvents()
        root = quick_window.rootObject()
        for choice, name in names.items():
            picker = _find(root, "Picker", choice)
            assert picker is not None
            assert picker.property("contentItem").property("truncated")
            hint = next(c for c in picker.children() if "Hint" in c.metaObject().className())
            assert hint.property("text") == name
    finally:
        qapp.setFont(previous)


class _AccessibleScene:
    """Qt's accessibility layer on, for reading the names assistive technology gets."""

    def __enter__(self):
        from PySide6.QtGui import QAccessible

        self._accessible, self._was_active = QAccessible, QAccessible.isActive()
        QAccessible.setActive(True)
        return self

    def __exit__(self, *_exc) -> None:
        self._accessible.setActive(self._was_active)

    def name(self, item) -> str:
        return self._accessible.queryAccessibleInterface(item).text(self._accessible.Text.Name)

    def description(self, item) -> str:
        return self._accessible.queryAccessibleInterface(item).text(self._accessible.Text.Description)


def spoken_announcements(monkeypatch) -> list[str]:
    """What is announced to assistive technology from now on, as the messages in order."""
    from PySide6.QtGui import QAccessible, QAccessibleAnnouncementEvent

    sent: list[str] = []
    def record(event) -> None:
        if isinstance(event, QAccessibleAnnouncementEvent):
            sent.append(event.message())

    monkeypatch.setattr(QAccessible, "isActive", staticmethod(lambda: True))
    monkeypatch.setattr(QAccessible, "updateAccessibility", staticmethod(record))
    return sent


def _tab_stops(window, qapp, presses: int = 120) -> list:
    """The items that real Tab presses focus in turn, wrapping around."""
    window.resize(1400, 900)
    window.requestActivate()
    qapp.processEvents()
    stops = []
    for _ in range(presses):
        QTest.keyClick(window, Qt.Key.Key_Tab)
        stops.append(window.activeFocusItem())
    return stops


def test_the_health_chip_is_a_toggle_the_keyboard_reaches_and_names(quick_window, qapp) -> None:
    from PySide6.QtGui import QAccessible

    window = quick_window
    view = window
    with _AccessibleScene() as scene:
        stops = _tab_stops(window, qapp)
        named = [item for item in stops if item.objectName() == "healthToggle"]
        assert named, "Tab never reaches the Health chip"
        toggle = named[0]
        # Voice control says what it sees: the visible text names the button.
        chip = window.shell_texts["health_summary_label"]
        shown = view.rootObject().findChild(QObject, "healthChip").property("shown")
        assert scene.name(toggle) == shown == chip.text == "Health: not running"
        assert scene.description(toggle) == "Show audio health details"
        window._set_health_chip("health_summary_label", "Health: Check input", "warn")
        qapp.processEvents()
        assert scene.name(toggle) == "Health: Check input"
        interface = QAccessible.queryAccessibleInterface(toggle)
        assert interface.role() == QAccessible.Role.Button
        assert not interface.state().checked

        assert window.shell_page.currentIndex() == 0
        # Focus the chip through Tab alone, then use the keys a button answers to.
        while view.activeFocusItem().objectName() != toggle.objectName():
            QTest.keyClick(view, Qt.Key.Key_Tab)
        QTest.keyClick(view, Qt.Key.Key_Space)
        assert window.shell_page.currentIndex() == window.HEALTH_PAGE_INDEX
        assert QAccessible.queryAccessibleInterface(toggle).state().checked
        QTest.keyClick(view, Qt.Key.Key_Return)
        assert window.shell_page.currentIndex() == 0

        centre = toggle.mapToScene(QPointF(toggle.width() / 2, toggle.height() / 2)).toPoint()
        QTest.mouseClick(view, Qt.MouseButton.LeftButton, pos=centre)
        assert window.shell_page.currentIndex() == window.HEALTH_PAGE_INDEX
        QTest.mouseClick(view, Qt.MouseButton.LeftButton, pos=centre)
        assert window.shell_page.currentIndex() == 0


def test_a_read_only_value_box_is_no_tab_stop_copies_and_shows_no_edit_ring(
    quick_window, wide_page, qapp
) -> None:
    window, page = quick_window, wide_page
    view = window
    gain, readout = _band_box(window, "gain")
    assert readout is not None

    stops = _tab_stops(window, qapp)
    assert not [item for item in stops if item.property("readOnly")]
    assert any(item.metaObject().className().startswith("QQuickTextInput") for item in stops)

    field = next(
        child for child in readout.childItems() if child.metaObject().className().startswith("QQuickTextInput")
    )
    assert field.property("readOnly") and not field.property("activeFocusOnTab")
    with _AccessibleScene() as scene:
        assert scene.name(field) == gain.name

    def border_colour(box):
        return QQmlProperty.read(box, "border.color").name()

    def rings(box):
        return [c for c in box.childItems() if c.metaObject().className().startswith("FocusRing") and c.isVisible()]

    edge = window.quick_bridge.model["theme"]["control_edge"].lower()
    QGuiApplication.clipboard().clear()
    QTest.mouseClick(view, Qt.MouseButton.LeftButton, pos=_reveal(page, readout))
    QTest.keyClick(view, Qt.Key.Key_A, Qt.KeyboardModifier.ControlModifier)
    QTest.keyClick(view, Qt.Key.Key_C, Qt.KeyboardModifier.ControlModifier)
    assert QGuiApplication.clipboard().text() == field.property("text") != ""
    assert rings(readout) == []

    # An editable box still shows it has focus, with the ring every control wears.
    _frequency, editable = _band_box(window, "frequency")
    QTest.mouseClick(view, Qt.MouseButton.LeftButton, pos=_reveal(page, editable))
    assert len(rings(editable)) == 1
    assert border_colour(editable).lower() == border_colour(readout).lower() == edge


def test_the_drops_tooltip_does_not_promise_a_right_click_quick_lacks(quick_window) -> None:
    drops = quick_window.shell_texts["dropped_label"]
    assert "right-click" not in drops.toolTip.lower()
    _judge(quick_window, diagnostics={}, latency_ms=10.0, dsp_time_ms=0.2, input_buf=0, rnnoise_buf=0)
    assert "Technical counters" in drops.toolTip
    assert "right-click" not in drops.toolTip.lower()


def test_the_health_text_is_exposed_once_as_the_buttons_name(quick_window, qapp) -> None:
    from PySide6.QtGui import QAccessible

    def texts(interface) -> list[str]:
        found = [interface.text(QAccessible.Text.Name), interface.text(QAccessible.Text.Value)]
        for index in range(interface.childCount()):
            child = interface.child(index)
            found += texts(child) if child is not None else []
        return found

    with _AccessibleScene():
        view = quick_window
        qapp.processEvents()
        health =quick_window.shell_texts["health_summary_label"].text
        tree = texts(QAccessible.queryAccessibleInterface(view))
        assert sum(health in text for text in tree) == 1


def test_a_held_return_toggles_the_health_page_once(quick_window, qapp) -> None:
    window = quick_window
    view = window
    window.requestActivate()
    toggle = view.rootObject().findChild(QObject, "healthToggle")
    toggle.forceActiveFocus(Qt.FocusReason.TabFocusReason)
    qapp.processEvents()

    def press(repeat: bool) -> None:
        QCoreApplication.sendEvent(
            view,
            QKeyEvent(
                QEvent.Type.KeyPress, Qt.Key.Key_Return, Qt.KeyboardModifier.NoModifier,
                "\r", repeat, 1,
            ),
        )

    press(False)
    assert window.shell_page.currentIndex() == window.HEALTH_PAGE_INDEX
    for _ in range(3):
        press(True)
    assert window.shell_page.currentIndex() == window.HEALTH_PAGE_INDEX


class _Engine:
    """The audio engine, faked: Start and Stop flip a flag and open no device."""

    mute_error = False

    def __init__(self, native) -> None:
        self.native, self.running = native, False

    def __getattr__(self, name):
        return getattr(self.native, name)

    def is_running(self) -> bool:
        return self.running

    def stop(self) -> None:
        self.running = False

    def set_output_mute(self, muted: bool) -> None:
        if self.mute_error:
            raise RuntimeError("unavailable")
        self.native.set_output_mute(muted)


@pytest.fixture
def engine_window(quick_window, monkeypatch):
    """The window with a faked engine and a route, driven by hand instead of by its timers."""
    window = quick_window
    window.meter_timer.stop()
    window.diagnostics_timer.stop()
    engine: Any = _Engine(window.processor)
    window.processor = window.engine_session.processor = engine
    window.input_choice.addItem("Microphone", DeviceIdentity(name="Microphone", direction="input"))
    window.output_choice.addItem("Destination", DeviceIdentity(name="Destination", direction="output"))
    monkeypatch.setattr(window, "_apply_input_preferences_for_current_route", lambda: None)

    def start(processor: _Engine, *_devices: object) -> str:
        processor.running = True
        return "started"

    monkeypatch.setattr("mic_eq.ui.engine_session.start_processor_for_route", start)
    return window, engine


def _status_dot(window):
    return window.rootObject().findChild(QObject, "overviewToneDot")


def _menu_start(window):
    for menu in window.findChildren(ActionMenu):
        for action in menu.actions():
            if action.text() == "&Start Processing":
                return action
    raise AssertionError("File > Start Processing is missing")


def test_no_mic_window_blocks_start(quick_window, qapp) -> None:
    window = quick_window
    assert window.input_choice.count() == 0
    assert not window.start_btn_action.isEnabled()
    start = window.quick_bridge.model["top"]["start"]
    assert start.toolTip == NO_MIC_START_TIP
    qapp.processEvents()
    reason = window.rootObject().findChild(QObject, "startBlockedReason")
    assert reason is not None and reason.property("visible")
    assert reason.property("text") == NO_MIC_REASON


def test_menu_start_without_mic_shows_no_failure_dialog(quick_window, monkeypatch) -> None:
    window = quick_window
    window.output_choice.addItem("Destination", DeviceIdentity(name="Destination", direction="output"))
    dialogs: list[str] = []
    monkeypatch.setattr("mic_eq.ui.dialogs.critical", lambda *args, **_kw: dialogs.append(str(args[2:])))
    monkeypatch.setattr("mic_eq.ui.dialogs.MessageDialog.exec", lambda *_args: dialogs.append("exec"))
    opened: list[object] = []
    monkeypatch.setattr(
        "mic_eq.ui.engine_session.start_processor_for_route",
        lambda *args: opened.append(args) or "started",
    )
    _menu_start(window).trigger()
    window.engine_session.request_start("menu")
    QTest.qWait(100)
    assert dialogs == [] and opened == []
    assert not window.processor.is_running()
    assert window.quick_bridge.model["overview"].state == "no_mic"


def test_start_re_enables_when_a_mic_appears(quick_window) -> None:
    window = quick_window
    assert not window.start_btn_action.isEnabled()
    window.input_choice.addItem("Microphone", DeviceIdentity(name="Microphone", direction="input"))
    assert window.start_btn_action.isEnabled()
    assert window.quick_bridge.model["top"]["start"].toolTip == "Start processing (Ctrl+Return)"


def test_empty_input_picker_says_nothing_to_select_yet(quick_window) -> None:
    window = quick_window
    choice = window.quick_bridge.model["top"]["input"]
    assert choice.placeholder == "Nothing to select yet"
    picker = _find(window.rootObject(), "Picker", choice)
    assert picker is not None and picker.property("prompting")
    assert picker.property("prompt") == "Nothing to select yet"


def _diagnostic_labels(window, **changes) -> None:
    _judge(window, **{
        "diagnostics": {}, "latency_ms": 10.0, "dsp_time_ms": 0.2, "input_buf": 0,
        "rnnoise_buf": 0, "input_rms_db": -30.0, "output_rms_db": -30.0,
        "input_callback_age_ms": 0, "output_callback_age_ms": 0, **changes,
    })


def test_the_status_dot_shows_sound_running_and_heard(engine_window, qapp) -> None:
    window, engine = engine_window
    dot = _status_dot(window)

    def colour(expected_name: str | None = None) -> str:
        # The dot fades to its new colour over the theme's status time.
        _wait_for_colour(
            window,
            lambda: dot.property("color"),
            None if expected_name is None else palette(expected_name),
        )
        return dot.property("color").name()

    def palette(name: str) -> str:
        return QColor(getattr(PALETTE, name)).name()

    assert colour() == palette("control_edge")
    # Stop is offered while a login start waits for its devices, but nothing is running.
    window._login_startup_deadline = time.monotonic() + 60
    window._sync_processing_controls()
    assert window.stop_btn_action.isEnabled()
    assert window.shell_texts["transmission_status_label"].text.startswith("Transmission: Stopped")
    assert colour() == palette("control_edge")
    window._login_startup_deadline = None
    window._sync_processing_controls()

    window.start_btn_action.trigger()
    assert colour("status_ok_text") == palette("status_ok_text")
    window.user_mute_checkbox_action.setChecked(True)
    assert colour("mute") == palette("mute")
    window.user_mute_checkbox_action.setChecked(False)
    assert colour("status_ok_text") == palette("status_ok_text")
    engine.mute_error = True
    window.user_mute_checkbox_action.setChecked(True)
    assert window.shell_texts["transmission_status_label"].text.endswith("Mute pending")
    assert colour("status_warn_text") == palette("status_warn_text")

    window.stop_btn_action.trigger()
    assert colour("control_edge") == palette("control_edge")


def _scene_item(window, name: str):
    return window.rootObject().findChild(QObject, name)


def _sentence(window) -> tuple[str, str]:
    return tuple(_scene_item(window, name).property("text") for name in ("overviewHeadline", "overviewDetail"))


def _nav_detail(window, name: str) -> str:
    root = window.rootObject()
    return next(
        item.property("detail") for item in _items(root)
        if item.property("name") == name and item.property("detail") is not None
    )


def _wait_for_colour(
    window,
    read=None,
    expected: str | QColor | None = None,
    timeout_ms: int | None = None,
) -> None:
    """Wait for a themed colour animation to finish, even under heavy CPU contention."""
    motion_ms = int(window.quick_bridge.model["theme"]["motionStatus"])
    if read is None or expected is None:
        QTest.qWait(motion_ms + 30)
        return
    target = expected.name() if isinstance(expected, QColor) else QColor(expected).name()
    limit = max(motion_ms * 4, 1000) if timeout_ms is None else timeout_ms
    deadline = time.monotonic() + limit / 1000
    while QColor(read()).name() != target and time.monotonic() < deadline:
        QTest.qWait(15)


def _voice_setup_saved(window, scope: str, monkeypatch) -> None:
    def refused(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("the calibration record was not saved")

    monkeypatch.setattr("mic_eq.ui.dialogs.question", refused)
    persist_calibration(window, window, scope, "flat", ("eq",))


def test_the_no_mic_overview_says_what_was_checked_and_how_to_go_on(quick_window, qapp) -> None:
    window = quick_window
    qapp.processEvents()
    assert _sentence(window) == ("No microphone found", NO_MIC_DETAIL)
    assert _nav_detail(window, "Overview") == "Stopped · no microphone"
    # The Overview says it, with what was checked, instead of a banner above it.
    assert not window.shell_texts["device_warning_banner"].shown
    assert _scene_item(window, "overviewChecks").property("visible")
    assert _scene_item(window, "overviewRefresh").property("text") == "Refresh audio devices"
    assert _scene_item(window, "ribbonCaption").property("text") == "Level · waiting for audio"
    _wait_for_colour(
        window, lambda: _status_dot(window).property("color"), PALETTE.status_warn_text
    )
    assert _status_dot(window).property("color").name() == QColor(PALETTE.status_warn_text).name()


def test_only_a_lost_device_offers_restart_audio(engine_window, qapp, monkeypatch) -> None:
    window, _engine = engine_window
    texts = window.shell_texts
    restart = _scene_item(window, "overviewRestart")
    line = _scene_item(window, "overviewRestartLine")
    qapp.processEvents()
    assert not restart.property("visible") and not line.property("visible")

    window.start_btn_action.trigger()
    qapp.processEvents()
    assert not restart.property("visible")

    texts["callback_health_label"].update(text="Callbacks: stalled", status="bad")
    qapp.processEvents()
    assert _sentence(window)[0] == "Your callers can't hear you"
    assert restart.property("visible") and line.property("visible")
    assert restart.property("text") == "Restart audio" and restart.property("look") == "primary"
    assert restart.property("enabled") and restart.property("activeFocusOnTab")
    assert window.quick_bridge.model["top"]["restart"].name == "Restart audio"
    assert line.property("text") == (
        "Stops the audio and starts it again with the same microphone and output."
    )

    restarts: list[None] = []
    monkeypatch.setattr(window.engine_session, "request_restart", lambda: restarts.append(None))
    window.quick_bridge.model["top"]["restart"].click()
    assert restarts == [None]

    texts["callback_health_label"].update(text="Callbacks: OK", status="ok")
    qapp.processEvents()
    assert not restart.property("visible") and not line.property("visible")


def test_a_lost_device_that_the_engine_retries_offers_no_restart(engine_window, qapp, monkeypatch) -> None:
    window, engine = engine_window
    restart = _scene_item(window, "overviewRestart")
    monkeypatch.setattr(engine, "is_recovery_requested", lambda: True, raising=False)
    window.shell_texts["callback_health_label"].update(text="Callbacks: stalled", status="bad")
    qapp.processEvents()

    assert _sentence(window)[0] == "Your callers can't hear you"
    assert not restart.property("visible")


def test_a_restart_from_the_overview_stops_and_starts_the_audio(engine_window, qapp) -> None:
    window, engine = engine_window
    window.start_btn_action.trigger()
    calls: list[str] = []
    stop = engine.stop

    def recorded_stop() -> None:
        calls.append("stop" if engine.running else "stop while stopped")
        stop()

    engine.stop = recorded_stop
    window.quick_bridge.model["top"]["restart"].click()
    qapp.processEvents()

    assert calls == ["stop"] and engine.running
    assert _sentence(window)[0] == "Live · your voice is clean"


CLIPPED_CHIP = "Input: CLIPPED (peak 0.0 dB, full scale 3 times)"


def _clipping_notice(window) -> dict:
    names = {
        "block": "overviewClippingNotice", "line": "overviewSoundSettingsLine",
        "failure": "overviewSoundSettingsFailure", "show": "overviewShowMeHow", "later": "overviewRemindLater",
    }
    return {key: _scene_item(window, name) for key, name in names.items()}


def _clip(window, qapp, clipping: bool = True) -> None:
    window.shell_texts["input_health_label"].update(
        text=CLIPPED_CHIP if clipping else "Input: OK (-30 dB average, peaks -12.0 dB)",
        status="bad" if clipping else "ok",
    )
    qapp.processEvents()


def _on_windows(window, qapp, monkeypatch, windows: bool = True) -> None:
    monkeypatch.setattr(platform_text, "IS_WINDOWS", windows)
    window.quick_bridge.model["overview"].changed.emit()
    qapp.processEvents()


def _explained(window) -> None:
    """The sentence names the fix and says why the limiter cannot do it, whatever the notice does."""
    advice = health.advice_for(CLIPPED_CHIP)
    assert advice
    assert _sentence(window) == ("Live \u00b7 your mic is clipping", f"{advice} {CLIPPING_NOTE}")


def test_the_clipping_notice_offers_the_way_to_sound_settings_and_the_sentence_keeps_the_reason(
    engine_window, qapp, monkeypatch,
) -> None:
    window, _engine = engine_window
    _on_windows(window, qapp, monkeypatch)
    notice = _clipping_notice(window)
    window.start_btn_action.trigger()
    qapp.processEvents()
    assert not notice["block"].property("visible")

    _clip(window, qapp)
    _explained(window)
    assert notice["block"].property("visible")
    assert notice["line"].property("visible")
    assert notice["line"].property("text") == SOUND_SETTINGS_LINE
    assert SOUND_SETTINGS_LINE == "\u201cShow me how\u201d opens Windows Sound settings."
    assert not notice["failure"].property("visible")
    assert notice["show"].property("visible")
    assert notice["show"].property("text") == "Show me how" and notice["show"].property("look") == "primary"
    assert notice["later"].property("text") == "Remind me later" and notice["later"].property("look") == "plain"
    # The reason is said once on the Overview, in the sentence the notice sits under.
    assert _scene_item(window, "overviewPage").findChildren(QObject, "overviewClippingNote") == []

    _clip(window, qapp, clipping=False)
    assert not notice["block"].property("visible")


def test_show_me_how_opens_windows_sound_settings_through_the_injected_opener(
    engine_window, qapp, monkeypatch,
) -> None:
    window, _engine = engine_window
    _on_windows(window, qapp, monkeypatch)
    overview = window.quick_bridge.model["overview"]
    opened: list[str] = []
    overview.open_url = lambda url: opened.append(url) or True
    window.start_btn_action.trigger()
    _clip(window, qapp)
    notice = _clipping_notice(window)

    notice["show"].click()
    qapp.processEvents()
    assert opened == ["ms-settings:sound"]
    assert not notice["failure"].property("visible")
    assert notice["block"].property("visible")


def test_a_sound_settings_that_does_not_open_says_so_in_words(engine_window, qapp, monkeypatch) -> None:
    window, _engine = engine_window
    _on_windows(window, qapp, monkeypatch)
    overview = window.quick_bridge.model["overview"]
    results = iter([False, True])
    overview.open_url = lambda _url: next(results)
    window.start_btn_action.trigger()
    _clip(window, qapp)
    notice = _clipping_notice(window)

    notice["show"].click()
    qapp.processEvents()
    assert notice["failure"].property("visible")
    assert notice["failure"].property("text") == SOUND_SETTINGS_FAILED
    assert "Settings > System > Sound" in SOUND_SETTINGS_FAILED
    with _AccessibleScene() as scene:
        interface = QAccessible.queryAccessibleInterface(notice["failure"])
        assert interface.role() == QAccessible.Role.AlertMessage
        assert scene.name(notice["failure"]) == SOUND_SETTINGS_FAILED
        assert QAccessible.queryAccessibleInterface(notice["block"]).role() == QAccessible.Role.Grouping
        assert scene.name(notice["block"]) == "Clipping actions"

    notice["show"].click()
    qapp.processEvents()
    assert not notice["failure"].property("visible")


def test_remind_me_later_hides_the_notice_until_processing_stops_or_starts(
    engine_window, qapp, monkeypatch,
) -> None:
    window, _engine = engine_window
    _on_windows(window, qapp, monkeypatch)
    window.start_btn_action.trigger()
    _clip(window, qapp)
    notice = _clipping_notice(window)

    notice["later"].click()
    qapp.processEvents()
    assert not notice["block"].property("visible")
    # The sentence keeps its advice and the reason; only the actions go.
    _explained(window)
    _clip(window, qapp, clipping=False)
    _clip(window, qapp)
    assert not notice["block"].property("visible")
    _explained(window)

    # A button Start right after a button Stop is dropped; the menu's is not.
    window.stop_btn_action.trigger()
    qapp.processEvents()
    _menu_start(window).trigger()
    _clip(window, qapp)
    assert notice["block"].property("visible")

    # Stopping alone also ends the wait.
    notice["later"].click()
    qapp.processEvents()
    assert not notice["block"].property("visible")
    window.stop_btn_action.trigger()
    qapp.processEvents()
    assert window.quick_bridge.model["overview"]._notice_dismissed is False
    _menu_start(window).trigger()
    _clip(window, qapp)
    assert notice["block"].property("visible")


def test_a_recovery_restart_brings_the_reminded_notice_back_but_a_borrowed_lease_does_not(
    engine_window, qapp, monkeypatch,
) -> None:
    window, engine = engine_window
    _on_windows(window, qapp, monkeypatch)
    session = window.engine_session
    events: list[object] = []
    session.changed.connect(lambda view: events.append(view.event))
    engine.get_last_restart_reason = lambda: "audio stalled"
    engine.get_last_stream_error = lambda: "device gone"
    opener_calls: list[str] = []
    window.quick_bridge.model["overview"].open_url = lambda url: opener_calls.append(url) or False
    window.start_btn_action.trigger()
    _clip(window, qapp)
    notice = _clipping_notice(window)

    notice["later"].click()
    qapp.processEvents()
    assert not notice["block"].property("visible")
    # A Voice Setup lease is part of the same run.
    session._emit(AudioBorrowed("voice_setup", False))
    qapp.processEvents()
    assert not notice["block"].property("visible")

    session._recovery_serviced(True)
    qapp.processEvents()
    assert events[-1] == Restarted("audio stalled")
    assert notice["block"].property("visible")
    _explained(window)

    notice["show"].click()
    qapp.processEvents()
    assert notice["failure"].property("visible") and opener_calls == ["ms-settings:sound"]
    session._recovery_serviced(False)
    qapp.processEvents()
    assert events[-1] == RestartFailed("device gone")
    assert notice["block"].property("visible") and not notice["failure"].property("visible")

    notice["later"].click()
    qapp.processEvents()
    assert not notice["block"].property("visible")
    session._recovery_serviced(False)
    qapp.processEvents()
    assert notice["block"].property("visible")


def test_the_clipping_notice_offers_no_sound_settings_off_windows(engine_window, qapp, monkeypatch) -> None:
    window, _engine = engine_window
    _on_windows(window, qapp, monkeypatch)
    window.start_btn_action.trigger()
    _clip(window, qapp)
    notice = _clipping_notice(window)
    assert notice["show"].property("visible") and notice["line"].property("visible")

    _on_windows(window, qapp, monkeypatch, windows=False)
    assert not notice["show"].property("visible") and not notice["line"].property("visible")
    # The way to wait it out stays, and the sentence still says why.
    assert notice["block"].property("visible") and notice["later"].property("visible")
    _explained(window)


def test_tab_reaches_both_clipping_notice_buttons_and_assistive_technology_names_them(
    engine_window, qapp, monkeypatch,
) -> None:
    window, _engine = engine_window
    _on_windows(window, qapp, monkeypatch)
    window.start_btn_action.trigger()
    _clip(window, qapp)
    notice = _clipping_notice(window)
    assert notice["show"].property("activeFocusOnTab") and notice["later"].property("activeFocusOnTab")

    with _AccessibleScene() as scene:
        names = [item.objectName() for item in _tab_stops(window, qapp)]
        assert "overviewShowMeHow" in names and "overviewRemindLater" in names
        assert names.index("overviewShowMeHow") < names.index("overviewRemindLater")
        assert scene.name(notice["show"]) == "Show me how"
        assert scene.name(notice["later"]) == "Remind me later"


def test_the_clipping_notice_fits_its_contents_at_the_minimum_width_with_the_failure_shown(
    engine_window, qapp, monkeypatch,
) -> None:
    window, _engine = engine_window
    _on_windows(window, qapp, monkeypatch)
    window.resize(900, 900)
    # Long enough to wrap onto several lines, where a height taken from one line would run short.
    monkeypatch.setattr(quick_shell, "SOUND_SETTINGS_FAILED", " ".join([SOUND_SETTINGS_FAILED] * 6))
    window.quick_bridge.model["overview"].open_url = lambda _url: False
    window.start_btn_action.trigger()
    _clip(window, qapp)
    notice = _clipping_notice(window)
    notice["show"].click()
    qapp.processEvents()
    assert notice["failure"].property("visible")

    def span(item) -> tuple[float, float]:
        top = item.mapToScene(QPointF(0, 0)).y()
        return top, top + item.height()

    # The scene lays out a changed notice on its next frame.
    QTest.qWait(300)
    _, block_bottom = span(notice["block"])
    parts = [span(notice[key]) for key in ("line", "failure", "show")]
    # Each line is drawn whole, below the one before it, and inside the box.
    for key in ("line", "failure"):
        assert notice[key].height() >= notice[key].property("implicitHeight") - 1, key
    assert notice["failure"].height() > 2 * notice["line"].height()
    for (_, above), (below, _) in zip(parts, parts[1:]):
        assert above <= below + 1
    assert parts[-1][1] <= block_bottom
    # The next item on the page starts below the box.
    assert block_bottom <= span(_scene_item(window, "ribbonCaption"))[0]
HEADSET = DeviceIdentity(name="Headset", direction="input")


def _lose_the_device(window, qapp) -> None:
    window.start_btn_action.trigger()
    window.shell_texts["callback_health_label"].update(text="Callbacks: stalled", status="bad")
    qapp.processEvents()


def _microphone_menu(window) -> dict[str, Any]:
    menu = window.choose_microphone_menu
    menu.aboutToShow.emit()
    return {action.text(): action for action in menu.actions()}


def test_a_lost_device_offers_another_microphone_even_while_the_engine_retries(
    engine_window, qapp, monkeypatch
) -> None:
    window, engine = engine_window
    choose = _scene_item(window, "overviewChooseMicrophone")
    line = _scene_item(window, "overviewChooseMicrophoneLine")
    qapp.processEvents()
    assert not choose.property("visible") and not line.property("visible")

    window.start_btn_action.trigger()
    qapp.processEvents()
    assert not choose.property("visible")

    texts = window.shell_texts
    texts["callback_health_label"].update(text="Callbacks: stalled", status="bad")
    qapp.processEvents()
    assert choose.property("visible") and line.property("visible")
    assert choose.property("text") == "Choose another microphone" and choose.property("look") == "plain"
    assert choose.property("enabled") and choose.property("activeFocusOnTab")
    assert window.quick_bridge.model["top"]["chooseMicrophone"].name == "Choose another microphone"
    assert line.property("text") == (
        "Pick another microphone from the Input list; the audio starts on it, and it stays your choice."
    )
    assert line.property("text") == window.choose_microphone_btn_action.toolTip()

    # The engine waits to retry: Restart would cancel that, another microphone is still the way out.
    window.stop_btn_action.trigger()
    monkeypatch.setattr(engine, "is_recovery_requested", lambda: True, raising=False)
    texts["callback_health_label"].update(text="Callbacks: OK", status="ok")
    qapp.processEvents()
    assert _sentence(window)[0] == "Your callers can't hear you"
    assert choose.property("visible") and not _scene_item(window, "overviewRestart").property("visible")

    monkeypatch.setattr(engine, "is_recovery_requested", lambda: False, raising=False)
    window.engine_session.changed.emit(window.engine_session.view)
    qapp.processEvents()
    assert _sentence(window)[0] == "Ready when you are"
    assert not choose.property("visible") and not line.property("visible")


def test_the_microphone_list_is_the_input_pickers_own(engine_window) -> None:
    window, _engine = engine_window
    window.input_choice.addItem("Headset", HEADSET)
    actions = _microphone_menu(window)

    assert list(actions) == [window.input_choice.itemText(i) for i in range(window.input_choice.count())]
    assert actions["Microphone"].isChecked() and not actions["Headset"].isChecked()


def test_an_empty_input_list_offers_no_microphone_to_pick(engine_window, monkeypatch) -> None:
    window, _engine = engine_window
    window.input_choice.clear()
    switches: list[object] = []
    monkeypatch.setattr(window.engine_session, "request_input_switch", switches.append)
    actions = _microphone_menu(window)

    assert list(actions) == ["No microphones found"]
    assert not actions["No microphones found"].isEnabled()
    actions["No microphones found"].trigger()
    assert switches == []


def test_a_microphone_gone_from_the_list_stops_nothing_and_says_so(engine_window, qapp, monkeypatch) -> None:
    window, engine = engine_window
    window.input_choice.addItem("Headset", HEADSET)
    actions = _microphone_menu(window)
    monkeypatch.setattr(engine, "is_recovery_requested", lambda: True, raising=False)
    stops: list[None] = []
    engine.stop = lambda: stops.append(None)
    window.engine_session.changed.emit(window.engine_session.view)
    qapp.processEvents()
    assert _sentence(window)[0] == "Your callers can't hear you"
    window.input_choice.clear()  # a refresh while the list was open
    window.input_choice.addItem("Microphone", DeviceIdentity(name="Microphone", direction="input"))

    actions["Headset"].trigger()
    qapp.processEvents()

    assert stops == [] and window.status_message.text == (
        "Headset is no longer in the Input list; refresh the audio devices"
    )
    assert _sentence(window)[0] == "Your callers can't hear you"
    assert _scene_item(window, "overviewChooseMicrophone").property("visible")


def test_a_microphone_picked_on_the_lost_device_page_stops_saves_it_and_starts_on_it(
    engine_window, qapp, monkeypatch
) -> None:
    window, engine = engine_window
    window.input_choice.addItem("Headset", HEADSET)
    saved: list[DeviceIdentity | None] = []
    monkeypatch.setattr(
        "mic_eq.ui.main_window.save_config",
        lambda config: saved.append(config.last_input_device_identity) or True,
    )
    starts: list[object] = []

    def start(processor, *devices) -> str:
        starts.append(devices[0])
        processor.running = True
        return "started"

    monkeypatch.setattr("mic_eq.ui.engine_session.start_processor_for_route", start)
    _lose_the_device(window, qapp)
    calls: list[str] = []
    stop = engine.stop

    def recorded_stop() -> None:
        calls.append("stop" if engine.running else "stop while stopped")
        stop()

    engine.stop = recorded_stop
    starts.clear()

    _microphone_menu(window)["Headset"].trigger()
    qapp.processEvents()

    assert calls == ["stop"] and starts == [HEADSET] and engine.running
    assert window._combo_device_identity(window.input_choice) == HEADSET
    assert saved[-1] == HEADSET and window.config.last_input_device == "Headset"
    window.shell_texts["callback_health_label"].update(text="Callbacks: OK", status="ok")
    qapp.processEvents()
    assert _sentence(window)[0] == "Live · your voice is clean"


def test_cancelling_the_microphone_list_changes_nothing(engine_window, qapp, monkeypatch) -> None:
    window, engine = engine_window
    window.input_choice.addItem("Headset", HEADSET)
    _lose_the_device(window, qapp)
    switches: list[object] = []
    monkeypatch.setattr(window.engine_session, "request_input_switch", switches.append)
    before = (window.input_choice.currentIndex(), window.config.last_input_device_identity, engine.running)

    window.resize(1400, 900)
    window.requestActivate()
    qapp.processEvents()
    button = _scene_item(window, "overviewChooseMicrophone")
    QTest.mouseClick(
        window, Qt.MouseButton.LeftButton,
        pos=button.mapToScene(QPointF(button.width() / 2, button.height() / 2)).toPoint(),
    )
    menu = _scene_item(window, "actionMenu")
    assert _wait_until(lambda: menu.property("visible"))
    QTest.keyClick(window, Qt.Key.Key_Escape)
    qapp.processEvents()

    assert _wait_until(lambda: not menu.property("visible")) and switches == []
    assert (window.input_choice.currentIndex(), window.config.last_input_device_identity, engine.running) == before
    assert _sentence(window)[0] == "Your callers can't hear you"


def test_a_microphone_that_does_not_start_is_named_on_the_page_and_both_ways_out_stay(
    engine_window, qapp, monkeypatch
) -> None:
    window, engine = engine_window
    window.input_choice.addItem("Headset", HEADSET)
    dialogs: list[str] = []
    monkeypatch.setattr("mic_eq.ui.dialogs.critical", lambda *args, **_kw: dialogs.append(str(args[2])))
    monkeypatch.setattr("mic_eq.ui.dialogs.MessageDialog.exec", lambda *_args: dialogs.append("exec"))

    def start(processor, *devices) -> str:
        if devices[0] == HEADSET:
            raise RuntimeError("audio device is busy")
        processor.running = True
        return "started"

    monkeypatch.setattr("mic_eq.ui.engine_session.start_processor_for_route", start)
    _lose_the_device(window, qapp)
    _microphone_menu(window)["Headset"].trigger()
    qapp.processEvents()

    # The page carries the failure: no dialog covers it, and the status bar keeps the error.
    assert not engine.running and dialogs == []
    assert window.status_message.text == "Could not start processing: audio device is busy"
    headline, detail = _sentence(window)
    assert headline == "Your callers can't hear you"
    assert "could not start on Headset" in detail and "the audio is stopped" in detail
    for name in ("overviewRestart", "overviewChooseMicrophone", "overviewCallersNotice"):
        assert _scene_item(window, name).property("visible"), name

    # A microphone that starts ends it.
    _microphone_menu(window)["Microphone"].trigger()
    window.shell_texts["callback_health_label"].update(text="Callbacks: OK", status="ok")
    qapp.processEvents()
    assert engine.running and _sentence(window)[0] == "Live · your voice is clean"


def test_a_failed_switch_names_the_microphone_as_the_input_list_does(engine_window, qapp, monkeypatch) -> None:
    window, engine = engine_window
    first = DeviceIdentity(name="USB Mic", direction="input", endpoint_id="{mic-1}", name_ordinal=0)
    second = DeviceIdentity(name="USB Mic", direction="input", endpoint_id="{mic-2}", name_ordinal=1)
    window.input_choice.addItem("[#1] USB Mic", first)
    window.input_choice.addItem("[#2] USB Mic", second)
    monkeypatch.setattr("mic_eq.ui.dialogs.critical", lambda *_args, **_kw: None)

    def start(processor, *devices) -> str:
        if devices[0] == second:
            raise RuntimeError("audio device is busy")
        processor.running = True
        return "started"

    monkeypatch.setattr("mic_eq.ui.engine_session.start_processor_for_route", start)
    _lose_the_device(window, qapp)
    _microphone_menu(window)["[#2] USB Mic"].trigger()
    qapp.processEvents()

    assert not engine.running
    assert "could not start on [#2] USB Mic," in _sentence(window)[1]


def test_both_actions_are_named_for_assistive_technology(engine_window, qapp) -> None:
    window, _engine = engine_window
    _lose_the_device(window, qapp)
    with _AccessibleScene() as scene:
        assert scene.name(_scene_item(window, "overviewRestart")) == "Restart audio"
        assert scene.name(_scene_item(window, "overviewChooseMicrophone")) == "Choose another microphone"
        assert scene.description(_scene_item(window, "overviewChooseMicrophone")) == (
            window.choose_microphone_btn_action.toolTip()
        )
        from PySide6.QtGui import QAccessible

        sentence = "Callers hear nothing until the audio is back."
        root = window.rootObject()
        nodes = [
            iface for iface in (QAccessible.queryAccessibleInterface(item) for item in _items(root))
            if iface is not None and iface.text(QAccessible.Text.Name) == sentence
        ]
        assert len(nodes) == 1  # read once, not again for the text inside
        assert nodes[0].object() is _scene_item(window, "overviewCallersNotice")
        assert nodes[0].role() == QAccessible.Role.AlertMessage


def test_the_mute_keeps_its_violet_while_the_callers_notice_shows(engine_window, qapp) -> None:
    window, _engine = engine_window
    _lose_the_device(window, qapp)
    window.quick_bridge.model["top"]["mute"].click()
    qapp.processEvents()
    mute = _find(window.rootObject(), "MuteBtn", window.quick_bridge.model["top"]["mute"])

    assert _scene_item(window, "overviewCallersNotice").property("visible")
    assert mute is not None and mute.property("on")
    _wait_for_colour(
        window, lambda: QQmlProperty.read(mute, "background.color"), PALETTE.mute_fill
    )
    _wait_for_colour(
        window, lambda: QQmlProperty.read(mute, "background.border.color"), PALETTE.mute_edge
    )
    assert QQmlProperty.read(mute, "background.color") == QColor(PALETTE.mute_fill)
    assert QQmlProperty.read(mute, "background.border.color") == QColor(PALETTE.mute_edge)


def test_the_lost_device_page_says_in_words_that_callers_hear_nothing(engine_window, qapp) -> None:
    window, _engine = engine_window
    notice = _scene_item(window, "overviewCallersNotice")
    words = _scene_item(window, "overviewCallersNoticeText")
    qapp.processEvents()
    assert not notice.property("visible")

    _lose_the_device(window, qapp)
    assert notice.property("visible")
    assert words.property("text") == "Callers hear nothing until the audio is back."
    assert notice.property("color") == QColor(PALETTE.callers_affected_fill)
    assert QQmlProperty.read(notice, "border.color") == QColor(PALETTE.callers_affected_edge)
    assert words.property("color") == QColor(PALETTE.callers_affected_text)

    window.shell_texts["callback_health_label"].update(text="Callbacks: OK", status="ok")
    qapp.processEvents()
    assert not notice.property("visible")


def test_tab_goes_from_restart_audio_to_choose_another_microphone(engine_window, qapp) -> None:
    window, _engine = engine_window
    window.resize(1400, 900)
    window.requestActivate()
    _lose_the_device(window, qapp)
    view = window
    restart = _scene_item(window, "overviewRestart")
    restart.forceActiveFocus(Qt.FocusReason.TabFocusReason)
    qapp.processEvents()
    assert view.activeFocusItem() is restart

    QTest.keyClick(view, Qt.Key.Key_Tab)
    assert view.activeFocusItem() is _scene_item(window, "overviewChooseMicrophone")


def test_ready_recommends_auto_voice_setup_until_one_is_saved(engine_window, qapp, monkeypatch) -> None:
    window, _engine = engine_window
    qapp.processEvents()
    headline, detail = _sentence(window)
    assert headline == "Ready when you are"
    assert detail.startswith("Microphone > Destination · ")
    assert _nav_detail(window, "Overview") == "Ready · not running"
    setup = _scene_item(window, "voiceSetupButton")
    assert setup.property("text") == "Run Auto Voice Setup" and setup.property("look") == "soft"
    assert _scene_item(window, "setupLine").property("text") == RECOMMEND_SETUP_HINT
    # An EQ-only calibration is not the whole setup, so the recommendation stays.
    _voice_setup_saved(window, "eq_only", monkeypatch)
    qapp.processEvents()
    assert setup.property("look") == "soft"
    _voice_setup_saved(window, "full_voice_setup", monkeypatch)
    qapp.processEvents()
    assert setup.property("look") == "plain"
    assert _scene_item(window, "setupLine").property("text") == "Last Auto Voice Setup: today"
    assert _sentence(window)[0] == "Ready when you are"


def test_each_live_state_is_said_in_words_and_marked_by_the_dot(engine_window, qapp) -> None:
    window, engine = engine_window
    texts = window.shell_texts

    def dot(expected_name: str) -> str:
        _wait_for_colour(
            window, lambda: _status_dot(window).property("color"), palette(expected_name)
        )
        return _status_dot(window).property("color").name()

    def palette(name: str) -> str:
        return QColor(getattr(PALETTE, name)).name()

    window.start_btn_action.trigger()
    assert _sentence(window)[0] == "Live · your voice is clean"
    assert _nav_detail(window, "Overview") == "Live · all stages"
    assert _scene_item(window, "ribbonCaption").property("text") == "Level · last 10 seconds"
    assert dot("status_ok_text") == palette("status_ok_text")

    window.user_mute_checkbox_action.setChecked(True)
    assert _sentence(window) == ("Muted · others hear silence", MUTED_DETAIL)
    assert dot("mute") == palette("mute")
    window.user_mute_checkbox_action.setChecked(False)

    texts["input_health_label"].update(text="Input: CLIPPING", status="bad")
    headline, detail = _sentence(window)
    assert headline == "Live · your mic is clipping" and detail.endswith(CLIPPING_NOTE)
    assert dot("status_bad_text") == palette("status_bad_text")
    texts["input_health_label"].update(text="Input: OK", status="ok")

    texts["callback_health_label"].update(text="Callbacks: stalled", status="bad")
    headline_item = _scene_item(window, "overviewHeadline")
    assert headline_item.property("text") == "Your callers can't hear you"
    assert window.quick_bridge.model["overview"].callersAffected
    assert dot("callers_affected") == palette("callers_affected")
    assert headline_item.property("color").name() == palette("callers_affected_text")
    texts["callback_health_label"].update(text="Callbacks: OK", status="ok")
    assert _sentence(window)[0] == "Live · your voice is clean"

    window.stop_btn_action.trigger()
    assert engine.running is False
    assert _sentence(window)[0] == "Ready when you are"


def test_a_refused_mute_is_an_issue_and_never_says_others_hear_silence(engine_window, qapp) -> None:
    window, engine = engine_window
    window.start_btn_action.trigger()
    engine.mute_error = True
    window.user_mute_checkbox_action.setChecked(True)
    qapp.processEvents()
    assert _sentence(window) == ("Live · 1 issue", MUTE_PENDING_ISSUE)
    assert window.quick_bridge.model["overview"].state == "live_issue"
    _wait_for_colour(
        window, lambda: _status_dot(window).property("color"), PALETTE.status_warn_text
    )
    assert _status_dot(window).property("color").name() == QColor(PALETTE.status_warn_text).name()
    # Once the engine takes the mute, callers hear silence.
    engine.mute_error = False
    window.user_mute_checkbox_action.setChecked(False)
    window.user_mute_checkbox_action.setChecked(True)
    qapp.processEvents()
    assert _sentence(window) == ("Muted · others hear silence", MUTED_DETAIL)


def test_the_overview_counts_live_issues_and_names_the_mode(engine_window, qapp) -> None:
    window, _engine = engine_window
    texts = window.shell_texts
    window.start_btn_action.trigger()
    texts["output_health_label"].update(text="Output: Too quiet", status="warn")
    texts["dropped_label"].update(text="Drops: 12", status="warn")
    qapp.processEvents()
    assert _sentence(window)[0] == "Live · 2 issues"
    assert _nav_detail(window, "Overview") == "Live · 2 issues"
    texts["output_health_label"].update(text="Output: OK", status="ok")
    texts["dropped_label"].update(text="Drops: 0", status="ok")
    window.processing_mode_choice.setIndex(1)
    qapp.processEvents()
    assert _sentence(window)[0] == "Live · Bypass, voice chain off"
    window.processing_mode_choice.setIndex(2)
    qapp.processEvents()
    assert _sentence(window)[0] == "Live · Raw Monitor, no processing"


def test_the_overview_announces_each_new_state_once(engine_window, qapp, monkeypatch) -> None:
    window, _engine = engine_window
    heard: list[str] = []
    # Only the Overview's own announcements, not the status line's.
    monkeypatch.setattr(quick_shell, "announce", lambda target, text: heard.append(text))
    overview = window.quick_bridge.model["overview"]
    window.start_btn_action.trigger()
    qapp.processEvents()
    assert heard == [f"{overview.headline}. {overview.detail}"]
    # New readings of the same state are not announced again.
    for _ in range(3):
        overview.refresh()
        qapp.processEvents()
    assert len(heard) == 1
    # A state that is over before the tick settles is never announced.
    window.user_mute_checkbox_action.setChecked(True)
    window.user_mute_checkbox_action.setChecked(False)
    qapp.processEvents()
    assert len(heard) == 1
    window.user_mute_checkbox_action.setChecked(True)
    qapp.processEvents()
    assert heard[1:] == [f"Muted · others hear silence. {MUTED_DETAIL}"]


def test_stopped_chain_rows_read_idle_and_name_their_settings(quick_window, qapp) -> None:
    window = quick_window
    qapp.processEvents()
    assert _nav_detail(window, "Compressor") == "Idle"
    assert _nav_detail(window, "Limiter") == "Idle"
    assert _nav_detail(window, "Noise gate").endswith(" dB")
    assert _nav_detail(window, "Input cleanup").startswith("HP 80 Hz")
    window.limiter_state.set_value("enabled", False)
    qapp.processEvents()
    assert _nav_detail(window, "Limiter") == "Off"


def test_the_limiter_row_reads_the_reduction_of_each_diagnostics_tick(engine_window, qapp) -> None:
    window, engine = engine_window
    native = engine.native
    engine.get_runtime_diagnostics = lambda: {**native.get_runtime_diagnostics(), "limiter_gain_reduction_db": 3.24}
    window.start_btn_action.trigger()
    window._update_diagnostics()
    qapp.processEvents()
    assert _nav_detail(window, "Limiter") == "Cut 3.2 dB"
    window.stop_btn_action.trigger()
    qapp.processEvents()
    assert _nav_detail(window, "Limiter") == "Idle"


def test_the_overview_previews_the_curve_without_taking_focus(quick_window, qapp) -> None:
    window = quick_window
    root = window.rootObject()
    preview =_scene_item(window, "eqPreview")
    assert isinstance(preview, EQGraphPreview) and not isinstance(preview, EQGraphItem)
    assert preview.property("graph") is window.quick_bridge.model["eq"]["curve"]
    assert preview not in _tab_stops(window, qapp)
    graph = _graph_item(root)
    assert graph is not None and graph.objectName() == "eqGraph"
    open_button = _scene_item(window, "openEqualizer")
    QTest.mouseClick(
        window, Qt.MouseButton.LeftButton,
        pos=open_button.mapToScene(QPointF(open_button.width() / 2, open_button.height() / 2)).toPoint(),
    )
    assert window.shell_page.currentIndex() == window.EQUALIZER_PAGE_INDEX


def test_the_device_grace_starts_over_after_stop_and_start(engine_window) -> None:
    window, _engine = engine_window
    clock = [1000.0]
    never = 2**64 - 1  # what the engine reports before a device's first callback
    row = window.shell_texts["callback_health_label"]

    def tick() -> None:
        _diagnostic_labels(window, input_callback_age_ms=never, output_callback_age_ms=never, now=clock[0])

    window.start_btn_action.trigger()
    tick()
    clock[0] += health.DEVICE_STARTUP_GRACE_SECONDS + 1
    tick()
    assert row.state == "warn"

    window.stop_btn_action.trigger()
    clock[0] += 1
    window.start_btn_action.trigger()
    tick()

    assert row.state != "warn"


def _meter_items(item):
    for child in item.childItems():
        if isinstance(child, QuickMeterItem):
            yield child
        yield from _meter_items(child)


def test_a_muted_output_says_its_levels_are_from_before_the_mute(engine_window, qapp) -> None:
    from PySide6.QtGui import QAccessible

    window, engine = engine_window
    window.start_btn_action.trigger()
    row = window.shell_texts["output_health_label"]
    summary = window.shell_texts["health_summary_label"]
    # With no limiter, full scale is a fault, unless nobody hears it.
    loud = {
        "diagnostics": {"output_true_peak_db": -30.4}, "output_rms_db": -36.0,
        "output_at_full_scale": True, "limiter_enabled": False,
    }
    root = window.rootObject()
    item = next(child for child in _meter_items(root) if child.property("source") is window.output_meter)

    def description() -> str:
        qapp.processEvents()
        return QAccessible.queryAccessibleInterface(item).text(QAccessible.Text.Description)

    was_active = QAccessible.isActive()
    QAccessible.setActive(True)
    try:
        _diagnostic_labels(window, **loud)
        assert row.state == "bad" and summary.state == "bad"
        assert "mute" not in description()

        window.user_mute_checkbox_action.setChecked(True)
        _diagnostic_labels(window, **loud)
        assert (row.text, row.state) == (
            "Output: Muted (before mute: -36 dB average, peaks -30.4 dB)", "info",
        )
        assert summary.state == "ok"
        assert "before the mute" in description()

        window.user_mute_checkbox_action.setChecked(False)
        assert "mute" not in description()

        # The row, the meter and the dot follow one state: a mute change the engine
        # refused is pending, not muted, whatever the engine still reports.
        window.user_mute_checkbox_action.setChecked(True)
        engine.mute_error = True
        window.user_mute_checkbox_action.setChecked(False)
        _diagnostic_labels(window, **{**loud, "diagnostics": {**loud["diagnostics"], "output_muted": True}})
        assert window.shell_texts["transmission_status_label"].text.endswith("Mute pending")
        assert row.state == "bad"
        assert "mute" not in description()
    finally:
        QAccessible.setActive(was_active)


def _qobjects_in(value, found: list | None = None) -> list:
    found = [] if found is None else found
    if isinstance(value, QObject):
        found.append(value)
    elif isinstance(value, dict):
        for item in value.values():
            _qobjects_in(item, found)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _qobjects_in(item, found)
    return found


def test_objects_the_scene_reads_keep_the_metaobject_of_their_class(quick_window) -> None:
    """A plain bound method connected to a signal gives its object a metaobject of its own.

    That metaobject is freed with the object, but QML keeps the property layout it built from it, keyed
    by address, for the life of the process. A later object whose metaobject lands on that address is read
    with the wrong layout: a bool written into a string (an access violation) or a wrong value.
    Connect a @Slot, or a lambda, instead.
    """
    bridge = quick_window.quick_bridge
    scene = quick_window.rootObject()
    own = sorted({
        type(item).__name__
        for item in _qobjects_in([bridge, bridge.model, scene.findChildren(QObject)])
        if type(item).__module__.startswith("mic_eq")
        and getCppPointer(item.metaObject())[0] != getCppPointer(type(item).staticMetaObject)[0]
    })
    assert own == []


def test_a_second_window_registers_no_further_qml_types(quick_window) -> None:
    """Qt keeps every registration for the life of the process; each window used to add four."""

    def registered() -> list[int]:
        return [
            qmlTypeId("AudioForge", 1, 0, name)  # type: ignore[arg-type]  # the stub says bytes; str works
            for name in ("EQGraphItem", "QuickMeterItem", "LevelTrace", "QuickBridge")
        ]

    first = registered()
    assert all(type_id >= 0 for type_id in first)

    view = MainWindow()

    assert isinstance(view, QQuickView) and view.status() == QQuickView.Status.Ready
    assert registered() == first


def test_the_measure_latency_link_runs_the_route_measurement_command(quick_window, qapp, monkeypatch) -> None:
    window = quick_window
    window.resize(1400, 900)
    qapp.processEvents()
    view = window
    link = _find(view.rootObject(), "LinkBtn", window.quick_bridge.model["sidebar"]["measureLatency"])
    assert link is not None and link.isVisible()
    assert link.property("text") == "Measure latency"
    # Without a stable route the command refuses before any dialog opens, and says why.
    monkeypatch.setattr(window, "_latency_profile_key", lambda: None)
    triggered = QSignalSpy(window.latency_calibration_action.triggered)
    QTest.mouseClick(
        view, Qt.MouseButton.LeftButton, pos=link.mapToScene(QPointF(link.width() / 2, link.height() / 2)).toPoint()
    )
    assert triggered.count() == 1
    assert window.status_message.text.startswith("Cannot persist calibration")


def test_the_toolbar_latency_says_whether_the_route_was_measured(quick_window, qapp, monkeypatch) -> None:
    window = quick_window
    window.resize(1400, 900)
    qapp.processEvents()
    toolbar = window.rootObject().findChild(QObject, "toolbar")

    def texts(item) -> list:
        found = []
        for child in item.childItems():
            if child.metaObject().className() == "QQuickText":
                found.append(child)
            found += texts(child)
        return found

    def heard(diagnostics: dict | None = None) -> str:
        """What a screen reader hears from the toolbar's latency figure, after one diagnostics tick."""
        if diagnostics is not None:
            _judge(
                window, diagnostics=diagnostics, latency_ms=10.0, dsp_time_ms=0.2, input_buf=0, rnnoise_buf=0,
                input_rms_db=-20.0, output_rms_db=-20.0, input_callback_age_ms=0, output_callback_age_ms=0,
            )
        qapp.processEvents()
        figure = window.shell_texts["latency_readout_label"].text
        shown = [item for item in texts(toolbar) if item.isVisible() and item.property("text") == figure]
        assert len(shown) == 1, figure
        with _AccessibleScene() as scene:
            return scene.name(shown[0])

    window._apply_latency_compensation_for_current_devices()
    assert heard() == "Latency, not measured: --"
    assert heard({}) == "Latency, not measured: ≥ 10 ms"

    # A measured route sets the compensation, and the figure then holds the whole delay.
    profile = SimpleNamespace(route_latency_ms=48.0, applied_compensation_ms=48.0)
    window.config.use_measured_latency = True
    monkeypatch.setattr(window, "_current_latency_profile", lambda: profile)
    monkeypatch.setattr(window, "_refresh_latency_profile_engine", lambda _profile: False)
    window._apply_latency_compensation_for_current_devices()
    assert heard({"latency_compensation_ms": 48.0}) == "Latency: ~10 ms"


def test_the_level_card_waits_for_start_again_after_a_stop(engine_window, qapp) -> None:
    window, engine = engine_window

    def shown(name: str) -> bool:
        qapp.processEvents()
        return _scene_item(window, name).isVisible()

    def legend() -> list[str]:
        heading = _scene_item(window, "ribbonCaption").parentItem()
        keys = [item for row in heading.childItems() for item in row.childItems()]
        return [item.property("text") for item in keys if str(item.property("text") or "").startswith(("IN", "OUT"))]

    assert shown("ribbonWaiting") and not shown("levelRibbon")
    # Stopped, the legend only keys the colours; the card spells the halves out.
    assert legend() == ["IN \u2014", "OUT \u2014"]
    assert _scene_item(window, "ribbonInLabel").property("text") == "IN \u00b7 your microphone"
    assert _scene_item(window, "ribbonOutLabel").property("text") == "OUT \u00b7 what others hear"
    window.start_btn_action.trigger()
    assert engine.running and shown("levelRibbon") and not shown("ribbonWaiting")
    assert [text.split(" ", 1)[1] for text in legend()] == [meter.valueText for meter in window.quick_bridge.model["meters"]]
    window.stop_btn_action.trigger()
    assert engine.running is False
    assert shown("ribbonWaiting") and not shown("levelRibbon")
    assert legend() == ["IN \u2014", "OUT \u2014"]


def test_the_shortcut_row_shows_the_windows_own_shortcuts_one_phrase_each(quick_window, qapp) -> None:
    from mic_eq.ui.command_palette import SHORTCUT

    window = quick_window
    qapp.processEvents()
    row = _scene_item(window, "shortcutRow")
    items = [item for item in row.childItems() if item.metaObject().className().startswith("QQuickRow")]
    actions = (window.start_menu_action, window.stop_menu_action, window.user_mute_checkbox_action)
    real = [action.shortcut().toString() for action in actions] + [SHORTCUT]
    assert real == ["Ctrl+Return", "Ctrl+.", "Ctrl+M", "Ctrl+K"]

    def caps(item) -> list[str]:
        return [
            label.property("text")
            for key in item.childItems() if key.metaObject().className().startswith("QQuickRectangle")
            for label in key.childItems()
        ]

    # The caps spell the real keys; Return is labelled Enter, as on the key itself.
    assert ["+".join(caps(item)).replace("Enter", "Return") for item in items] == real
    with _AccessibleScene() as scene:
        assert [scene.name(item) for item in items] == [
            "Ctrl+Enter: Start", "Ctrl+.: Stop", "Ctrl+M: Mute", "Ctrl+K: Search",
        ]


def test_the_level_trace_tells_output_from_input_by_more_than_colour(qapp) -> None:
    class PenLog(QPainter):
        def __init__(self, image: QImage) -> None:
            super().__init__(image)
            self.pens: list = []

        def setPen(self, pen) -> None:  # type: ignore[override]
            self.pens.append(pen)
            super().setPen(pen)

    trace = quick_shell.LevelTrace()
    trace.setWidth(240)
    trace.setHeight(52)
    trace.setProperty("points", [[-30.0 - index % 7, -20.0 - index % 5] for index in range(40)])
    image = QImage(240, 52, QImage.Format.Format_ARGB32)
    painter = PenLog(image)
    trace.paint(painter)
    painter.end()
    lines = [pen for pen in painter.pens if isinstance(pen, QPen)]
    assert len(lines) == 2
    input_line, output_line = lines
    assert (input_line.style(), output_line.style()) == (Qt.PenStyle.SolidLine, Qt.PenStyle.DashLine)
    assert input_line.color() != output_line.color()
    # Dash lengths are in pen widths; the legend draws them in pixels.
    dash, gap = (length * output_line.widthF() for length in output_line.dashPattern()[:2])

    # The legend's swatches are those lines: a solid one, and two dashes a gap apart.
    legend = (Path(quick_shell.__file__).parent / "qml" / "InspectorPanel.qml").read_text(encoding="utf-8")
    assert '["Input", Look.t.text_muted, false], ["Output", Look.t.accent, true]' in legend
    assert f"width: key.modelData[2] ? {dash:g} : {2 * dash + gap:g}" in legend
    assert "model: key.modelData[2] ? 2 : 1" in legend


def test_inspector_sliders_snap_to_control_steps_while_preserving_typed_values(quick_window, qapp) -> None:
    view = quick_window
    view.resize(1400, 900)
    QTest.qWait(50)

    # Every inspector slider sits on its own step grid from minimum to maximum.
    for stage in view.quick_bridge.model["stages"]:
        for row in stage["rows"] + stage["advanced"]:
            if row["kind"] != "field":
                continue
            proxy = row["proxy"]
            step = float(proxy.property("step"))
            minimum = float(proxy.property("minimum"))
            maximum = float(proxy.property("maximum"))
            assert step > 0, row["label"]
            assert round(minimum / step) == pytest.approx(minimum / step, abs=1e-6), row["label"]
            assert round((maximum - minimum) / step) == pytest.approx((maximum - minimum) / step, abs=1e-6), row["label"]

    view.quick_bridge.model["inspector"].show("gate")
    inspector = _scene_item(view, "inspector")
    deadline = time.monotonic() + 2.0
    while float(inspector.property("progress")) < 0.999 and time.monotonic() < deadline:
        QTest.qWait(20)
    assert float(inspector.property("progress")) >= 0.999
    threshold_fader = next(
        item for item in _items(inspector)
        if item.metaObject().className().startswith("Fader")
        and item.property("proxy") is not None
        and item.property("proxy").property("name") == "Gate manual threshold"
    )
    assert threshold_fader.property("snap") == pytest.approx(1.0)

    start = threshold_fader.mapToScene(QPointF(2, threshold_fader.height() / 2)).toPoint()
    seen: set[float] = set()
    QTest.mousePress(view, Qt.MouseButton.LeftButton, pos=start)
    for x in range(0, int(threshold_fader.width()) - 2, 7):
        QTest.mouseMove(view, start + QPoint(x, 0))
        seen.add(float(view.gate_state.get_settings()["threshold_db"]))
    QTest.mouseRelease(view, Qt.MouseButton.LeftButton, pos=start + QPoint(int(threshold_fader.width()) - 4, 0))
    assert len(seen) > 10
    assert all(val.is_integer() for val in seen)

    # Typing an exact fractional value in the box is not overwritten by the fader,
    # and clicking the stationary thumb leaves that fractional value untouched.
    threshold_fader.property("proxy").setText("-42.37")
    qapp.processEvents()
    assert float(view.gate_state.get_settings()["threshold_db"]) == pytest.approx(-42.37)

    handle = threshold_fader.property("handle")
    thumb_center = handle.mapToScene(QPointF(handle.width() / 2, handle.height() / 2)).toPoint()
    QTest.mousePress(view, Qt.MouseButton.LeftButton, pos=thumb_center)
    QTest.mouseRelease(view, Qt.MouseButton.LeftButton, pos=thumb_center)
    qapp.processEvents()
    assert float(view.gate_state.get_settings()["threshold_db"]) == pytest.approx(-42.37)

    # Stationary clicks (and 1 px jitter) anywhere across the 16 px thumb — including near its edges —
    # still preserve -42.37.
    for press_offset in (-7, -5, 0, 2, 5, 7):
        press_pos = thumb_center + QPoint(press_offset, 0)
        QTest.mousePress(view, Qt.MouseButton.LeftButton, pos=press_pos)
        QTest.mouseRelease(view, Qt.MouseButton.LeftButton, pos=press_pos)
        qapp.processEvents()
        assert float(view.gate_state.get_settings()["threshold_db"]) == pytest.approx(-42.37), press_offset

        QTest.mousePress(view, Qt.MouseButton.LeftButton, pos=press_pos)
        QTest.mouseMove(view, press_pos + QPoint(1, 0))
        QTest.mouseRelease(view, Qt.MouseButton.LeftButton, pos=press_pos + QPoint(1, 0))
        qapp.processEvents()
        assert float(view.gate_state.get_settings()["threshold_db"]) == pytest.approx(-42.37), press_offset

    # Stationary touchscreen tap 7 px left of thumb centre also preserves -42.37.
    touch_device = QTest.createTouchDevice()
    touch_tap = thumb_center + QPoint(-7, 0)
    QTest.touchEvent(view, touch_device).press(0, touch_tap)
    QTest.touchEvent(view, touch_device).release(0, touch_tap)
    qapp.processEvents()
    assert float(view.gate_state.get_settings()["threshold_db"]) == pytest.approx(-42.37)

    # A single short drag (7 px) starting from a resting endpoint (-80 dB) is committed, not discarded.
    threshold_fader.property("proxy").setText("-80.0")
    qapp.processEvents()
    endpoint_thumb = handle.mapToScene(QPointF(handle.width() / 2, handle.height() / 2)).toPoint()
    QTest.mousePress(view, Qt.MouseButton.LeftButton, pos=endpoint_thumb)
    QTest.mouseMove(view, endpoint_thumb + QPoint(7, 0))
    QTest.mouseRelease(view, Qt.MouseButton.LeftButton, pos=endpoint_thumb + QPoint(7, 0))
    qapp.processEvents()
    short_drag_val = float(view.gate_state.get_settings()["threshold_db"])
    assert short_drag_val > -80.0
    assert short_drag_val.is_integer()

    # At rest, faders still expose their accessible step size to UI Automation RangeValue.
    with _AccessibleScene():
        for fader_item, expected_step in (
            (threshold_fader, 1.0),
            (_scene_item(view, "monitorVolumeFader"), 1.0),
        ):
            iface = QAccessible.queryAccessibleInterface(fader_item)
            assert iface is not None
            value_iface = iface.valueInterface()
            assert value_iface is not None
            assert float(value_iface.minimumStepSize()) == pytest.approx(expected_step)

    # A deliberate click on the track away from the thumb snaps cleanly to a whole dB.
    threshold_fader.property("proxy").setText("-42.37")
    qapp.processEvents()
    track_click = threshold_fader.mapToScene(QPointF(threshold_fader.width() * 0.2, threshold_fader.height() / 2)).toPoint()
    QTest.mousePress(view, Qt.MouseButton.LeftButton, pos=track_click)
    QTest.mouseRelease(view, Qt.MouseButton.LeftButton, pos=track_click)
    qapp.processEvents()
    track_val = float(view.gate_state.get_settings()["threshold_db"])
    assert track_val != pytest.approx(-42.37)
    assert track_val.is_integer()

    # Seed a fractional value before dragging the gate level meter bar to confirm it snaps to a new integer dB.
    threshold_fader.property("proxy").setText("-42.37")
    qapp.processEvents()
    grab = next(item for item in _items(inspector) if item.objectName() == "gateThresholdGrab")
    bar_start = grab.mapToScene(QPointF(0, grab.height() / 2)).toPoint()
    target_x = int(grab.width() * 0.25)
    QTest.mousePress(view, Qt.MouseButton.LeftButton, pos=bar_start + QPoint(target_x, 0))
    QTest.mouseMove(view, bar_start + QPoint(target_x + 4, 0))
    QTest.mouseRelease(view, Qt.MouseButton.LeftButton, pos=bar_start + QPoint(target_x + 4, 0))
    qapp.processEvents()
    bar_val = float(view.gate_state.get_settings()["threshold_db"])
    assert bar_val != pytest.approx(-42.37)
    assert bar_val.is_integer()


def test_listen_to_myself_is_plain_when_off_and_does_not_compete_with_voice_setup(quick_window, qapp, monkeypatch) -> None:
    view = quick_window
    qapp.processEvents()
    listen = _scene_item(view, "listenToMyselfButton")
    setup = _scene_item(view, "voiceSetupButton")
    assert view.quick_bridge.model["overview"].recommendSetup is True
    assert setup.property("look") == "soft"
    assert not view.monitor_toggle_action.isChecked()
    assert listen.property("look") == "plain"

    toggles: list[bool] = []
    monkeypatch.setattr(view, "_start_live_monitoring", lambda: toggles.append(True))
    monkeypatch.setattr(view, "_stop_live_monitoring", lambda: toggles.append(False))
    view.monitor_toggle_action.setEnabled(True)
    qapp.processEvents()

    with _AccessibleScene():
        iface = QAccessible.queryAccessibleInterface(listen)
        assert iface is not None
        actions = iface.actionInterface()
        assert actions is not None
        assert iface.state().checkable
        assert not iface.state().checked

        # Screen readers invoke Toggle on checkable buttons; both directions must route through the action.
        actions.doAction(actions.toggleAction())
        qapp.processEvents()
        assert toggles == [True]
        assert view.monitor_toggle_action.isChecked()
        assert listen.property("look") == "primary"
        assert iface.state().checked

        actions.doAction(actions.toggleAction())
        qapp.processEvents()
        assert toggles == [True, False]
        assert not view.monitor_toggle_action.isChecked()
        assert listen.property("look") == "plain"
        assert not iface.state().checked


def test_equalizer_page_distinguishes_the_auto_eq_view_from_the_run_action(quick_window, qapp) -> None:
    view = quick_window
    view.shell_page.setIndex(view.EQUALIZER_PAGE_INDEX)
    qapp.processEvents()
    eq_page = _scene_item(view, "equalizerPage")
    layer_tab = next(item for item in _items(eq_page) if item.objectName() == "eqShow_auto_eq")
    run_button = _scene_item(view, "runAutoEqButton")
    assert layer_tab.property("text") == "Auto-EQ"
    assert run_button.property("text") == "Run Auto-EQ"
    assert layer_tab.property("text") != run_button.property("text")
    with _AccessibleScene():
        gain_iface = QAccessible.queryAccessibleInterface(_scene_item(view, "bandGainFader"))
        assert gain_iface is not None and gain_iface.valueInterface() is not None
        assert float(gain_iface.valueInterface().minimumStepSize()) == pytest.approx(0.5)


def test_settings_rows_use_sentence_case_consistently(quick_window) -> None:
    cards = quick_window.quick_bridge.model["settings"]["cards"]
    allowed_caps = {"AudioForge", "Guided", "Setup"}
    for card in cards:
        for row in card["rows"]:
            if row["kind"] == "hotkey":
                continue
            label = str(row["proxy"].text).split(":", 1)[0].strip()
            if not label:
                continue
            words = label.split()
            for word in words[1:]:
                clean = word.strip("().")
                if not clean or "+" in clean:
                    continue
                if clean in allowed_caps:
                    continue
                assert clean == clean.lower(), f"unexpected Title Case word {word!r} in Settings row {label!r}"


def test_window_shortcuts_ignore_keys_while_a_transient_child_is_active(quick_window, qapp) -> None:
    from mic_eq.ui.quick_scene import SceneDialog

    window = quick_window
    window.requestActivate()
    assert QTest.qWaitForWindowActive(window)
    assert window.quick_bridge.focused is True
    assert window.user_mute_checkbox_action.isChecked() is False

    dialog = SceneDialog(window, "Main modal dialog")
    dialog.show()
    dialog.requestActivate()
    assert QTest.qWaitForWindowActive(dialog)
    qapp.processEvents()
    try:
        assert window.quick_bridge.focused is False
        QTest.keyClick(dialog, Qt.Key.Key_M, Qt.KeyboardModifier.ControlModifier)
        QTest.keyClick(window, Qt.Key.Key_M, Qt.KeyboardModifier.ControlModifier)
        qapp.processEvents()
        assert window.user_mute_checkbox_action.isChecked() is False
    finally:
        dialog.close()
        dialog.deleteLater()

    window.requestActivate()
    assert QTest.qWaitForWindowActive(window)
    qapp.processEvents()
    assert window.quick_bridge.focused is True
    QTest.keyClick(window, Qt.Key.Key_M, Qt.KeyboardModifier.ControlModifier)
    qapp.processEvents()
    assert window.user_mute_checkbox_action.isChecked() is True
    QTest.keyClick(window, Qt.Key.Key_M, Qt.KeyboardModifier.ControlModifier)
    qapp.processEvents()
    assert window.user_mute_checkbox_action.isChecked() is False

    window.compact_window_action.trigger()
    qapp.processEvents()
    compact = window.compact_window
    assert compact is not None and compact.isVisible()
    compact.requestActivate()
    assert QTest.qWaitForWindowActive(compact)
    assert compact.focused is True

    compact_dialog = SceneDialog(compact, "Compact modal dialog")
    compact_dialog.show()
    compact_dialog.requestActivate()
    assert QTest.qWaitForWindowActive(compact_dialog)
    qapp.processEvents()
    try:
        assert compact.focused is False
        close_keys = Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.ShiftModifier
        QTest.keyClick(compact_dialog, Qt.Key.Key_A, close_keys)
        QTest.keyClick(compact, Qt.Key.Key_A, close_keys)
        qapp.processEvents()
        assert compact.isVisible() and not window.isVisible()
    finally:
        compact_dialog.close()
        compact_dialog.deleteLater()

    compact.requestActivate()
    assert QTest.qWaitForWindowActive(compact)
    qapp.processEvents()
    assert compact.focused is True
    QTest.keyClick(
        compact, Qt.Key.Key_A,
        Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.ShiftModifier,
    )
    qapp.processEvents()
    assert window.isVisible() and not compact.isVisible()
