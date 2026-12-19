"""The latency calibration dialog is a Qt Quick scene: it loads, names its controls and takes the keyboard."""
# pyright: reportMissingImports=false
# (the sibling test modules are found by pytest at run time)

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
from PySide6.QtCore import QPointF, Qt, qInstallMessageHandler
from PySide6.QtGui import QAccessible, QFont, QGuiApplication, QWindow
from PySide6.QtQuick import QQuickView
from PySide6.QtTest import QTest

from mic_eq.ui.latency_calibration_dialog import LatencyCalibrationDialog, LatencyCalibrationLoadError
from mic_eq.ui.latency_calibration_view import NO_READINGS, LatencyCalibrationView
from mic_eq.ui.quick_scene import DialogCode, open_dialogs
from test_first_run_setup import settle
from test_quick_shell import _AccessibleScene, spoken_announcements
from capture_helpers import wired_latency_dialog

PROFILE = {
    "capture_format_context": [48_000, 1, 48_000, 2],
    "measured_round_trip_ms": 42.0,
    "total_latency_ms": 53.5,
}
BUTTONS = ["closeButton", "resetButton", "runButton", "acceptButton"]


@pytest.fixture(autouse=True)
def no_qml_messages():
    """Fail a test that makes the scene print a warning or error."""
    messages: list[str] = []
    previous = qInstallMessageHandler(
        lambda _mode, _context, message: messages.append(message) if ".qml" in message else None
    )
    yield messages
    qInstallMessageHandler(previous)
    assert messages == [], "the scene printed: " + "; ".join(messages[:3])


@pytest.fixture
def dialog(qapp):
    made: list[LatencyCalibrationDialog] = []

    def make(profile: dict | None = None) -> LatencyCalibrationDialog:
        dialog = wired_latency_dialog(None, existing_profile=profile)
        made.append(dialog)
        dialog.show()
        qapp.processEvents()
        dialog.requestActivate()
        qapp.processEvents()
        return dialog

    yield make
    for dialog in made:
        dialog.close()
        dialog.deleteLater()
    qapp.processEvents()


def _all_items(root: Any, *, only_visible: bool = False):
    """The scene's items by their visual parents: a Repeater's items are not QObject children."""
    for child in root.childItems():
        if child.isVisible() or not only_visible:
            yield child
            yield from _all_items(child, only_visible=only_visible)


def _item(dialog: Any, name: str) -> Any:
    item = next((i for i in _all_items(dialog.rootObject()) if i.objectName() == name), None)
    assert item is not None, name
    return item


def _items_named(dialog: Any, name: str) -> list:
    return [i for i in _all_items(dialog.rootObject()) if i.objectName() == name]


def _focus_item_name(dialog: Any) -> str:
    return dialog.activeFocusItem().objectName()


def _resize(dialog: Any, width: int, height: int) -> None:
    """Resize as a window manager does: never below the dialog's minimum (the offscreen platform
    does not enforce it)."""
    dialog.resize(max(width, dialog.minimumWidth()), max(height, dialog.minimumHeight()))


def _within_page(dialog: Any, item: Any) -> bool:
    scroll = _item(dialog, "contentScroll")
    top = item.mapToItem(scroll, QPointF(0, 0)).y()
    return top >= 0 and top + item.height() <= scroll.height()


def test_the_scene_loads_and_every_control_has_its_accessible_name(dialog) -> None:
    made = dialog(PROFILE)
    assert made.status() == QQuickView.Status.Ready and made.errors() == []
    with _AccessibleScene() as scene:
        names = {
            "progressBar": "Latency calibration progress",
            "levelMeter": "Latency calibration capture level",
            "acceptButton": "Accept latency calibration",
            "resetButton": "Reset latency calibration",
            "closeButton": "Close latency calibration",
            "runButton": "Run calibration",
            "detailsButton": "Show details",
        }
        assert {key: scene.name(_item(made, key)) for key in names} == names
        interface = QAccessible.queryAccessibleInterface(made.rootObject())
        assert interface is not None and interface.text(QAccessible.Text.Name) == "Latency calibration content"
        window = QAccessible.queryAccessibleInterface(made)
        assert window is not None and window.text(QAccessible.Text.Name) == made.title()

        made.view_model.set_status("Moving closer helps")
        assert scene.name(_item(made, "statusText")) == "Moving closer helps"
        total = _item(made, "totalReading")
        made.view_model.set_readings({**NO_READINGS, "total": "12.00 ms"})
        interfaces = [QAccessible.queryAccessibleInterface(child) for child in total.childItems()]
        assert "Total latency: 12.00 ms" in [
            i.text(QAccessible.Text.Name) for i in interfaces if i is not None
        ]
        siblings = QAccessible.queryAccessibleInterface(total.childItems()[1]).parent()
        heard = [siblings.child(i).text(QAccessible.Text.Name) for i in range(siblings.childCount())]
        assert "Total latency: 12.00 ms" in heard and "Total latency" not in heard, "a name is read once"


def test_tab_visits_close_reset_run_then_accept_left_to_right(dialog, qapp) -> None:
    made = dialog(PROFILE)
    visited: list[str] = []
    for _ in range(8):
        QTest.keyClick(made, Qt.Key.Key_Tab)
        visited.append(made.activeFocusItem().objectName())
    assert [name for name in visited if name in BUTTONS][:4] == BUTTONS
    xs = [_item(made, name).mapToScene(QPointF(0, 0)).x() for name in BUTTONS]
    assert xs == sorted(xs)


def test_enter_presses_the_focused_button_and_escape_closes_the_dialog(dialog, qapp) -> None:
    made = dialog()
    _item(made, "closeButton").forceActiveFocus(Qt.FocusReason.TabFocusReason)
    QTest.keyClick(made, Qt.Key.Key_Return)
    qapp.processEvents()
    assert not made.isVisible() and made.result() == DialogCode.Rejected

    again = dialog()
    QTest.keyClick(again, Qt.Key.Key_Escape)
    qapp.processEvents()
    assert not again.isVisible() and again.result() == DialogCode.Rejected


@pytest.mark.parametrize(("profile", "command"), [(None, "_on_run_clicked"), (PROFILE, "_on_accept_clicked")])
def test_enter_outside_a_button_does_what_the_main_button_does(dialog, monkeypatch, qapp, profile, command) -> None:
    calls: list[str] = []
    monkeypatch.setattr(LatencyCalibrationDialog, command, lambda self: calls.append(command))
    made = dialog(profile)
    QTest.keyClick(made, Qt.Key.Key_Return)
    assert calls == [command]


def test_the_actions_fit_and_the_page_scrolls_only_vertically_in_a_small_dialog(dialog, qapp) -> None:
    made = dialog()
    _resize(made, 460, 360)
    qapp.processEvents()
    qapp.processEvents()
    made.view_model.toggleDetails()
    QTest.qWait(30)
    scroll, column =_item(made, "contentScroll"), _item(made, "contentColumn")
    right = scroll.mapToScene(QPointF(scroll.width(), 0)).x()
    wide = [
        (item.objectName(), item.mapToScene(QPointF(item.width(), 0)).x())
        for item in _all_items(column, only_visible=True)
        if item.mapToScene(QPointF(item.width(), 0)).x() > right + 0.5
    ]
    assert wide == [], "items run past the right edge of the page"
    assert scroll.property("contentHeight") > scroll.height()
    accept = _item(made, "acceptButton")
    assert accept.mapToScene(QPointF(accept.width(), 0)).x() <= made.width()


def test_the_view_model_reports_changes_once_and_forwards_its_commands(qapp) -> None:
    calls: list[str] = []
    model = LatencyCalibrationView(
        run=lambda: calls.append("run"),
        accept=lambda: calls.append("accept"),
        reset=lambda: calls.append("reset"),
        close=lambda: calls.append("close"),
    )
    changes: list[str] = []
    model.statusChanged.connect(lambda: changes.append("status"))
    model.detailsShownChanged.connect(lambda: changes.append("details"))
    model.set_status("Ready")
    model.set_status("Preparing probe...")
    model.toggleDetails()
    assert changes == ["status", "details"] and model.status_text == "Preparing probe..." and model.detailsShown
    model.run()
    model.accept()
    model.reset()
    model.close()
    assert calls == ["run", "accept", "reset", "close"]


def test_the_keyboard_alone_scrolls_a_small_dialog_down_to_its_status_line(dialog, qapp) -> None:
    made = dialog()
    scroll, status = _item(made, "contentScroll"), _item(made, "statusText")
    _resize(made, 460, int(made.height() - scroll.height() + 200))
    qapp.processEvents()
    qapp.processEvents()
    # Re-read chrome after width wrap so the viewport sits below statusText on every font metric.
    _resize(made, 460, int(made.height() - scroll.height() + 200))
    qapp.processEvents()
    qapp.processEvents()
    assert scroll.property("contentHeight") > scroll.height() and not _within_page(made, status)

    for _ in range(3):
        if _focus_item_name(made) == "contentScroll":
            break
        QTest.keyClick(made, Qt.Key.Key_Tab)
    assert _focus_item_name(made) == "contentScroll", "the page is a tab stop"

    def press(key: Qt.Key) -> float:
        QTest.keyClick(made, key)
        qapp.processEvents()
        settle(scroll)
        return scroll.property("contentY")

    line = press(Qt.Key.Key_Down)
    assert 0 < line < scroll.height()
    page = press(Qt.Key.Key_PageDown)
    assert page > line
    assert press(Qt.Key.Key_PageUp) < page
    assert press(Qt.Key.Key_Home) == 0
    assert press(Qt.Key.Key_Up) == 0
    last = press(Qt.Key.Key_End)
    assert last == scroll.property("contentHeight") - scroll.height()
    assert press(Qt.Key.Key_Down) == last
    assert _within_page(made, status) and _within_page(made, _item(made, "levelMeter"))


def test_the_page_shows_a_focus_ring_and_a_name_when_it_has_the_keyboard(dialog, qapp) -> None:
    made = dialog()
    ring = _item(made, "scrollFocusRing")
    assert not ring.isVisible()
    _item(made, "contentScroll").forceActiveFocus(Qt.FocusReason.TabFocusReason)
    qapp.processEvents()
    assert ring.isVisible()
    with _AccessibleScene() as scene:
        assert scene.name(_item(made, "contentScroll")) == "Latency calibration page"


def test_a_details_button_that_takes_the_keyboard_is_scrolled_into_view(dialog, qapp) -> None:
    made = dialog()
    _resize(made, 460, 360)
    qapp.processEvents()
    qapp.processEvents()
    made.view_model.toggleDetails()
    QTest.qWait(30)
    scroll, button =_item(made, "contentScroll"), _item(made, "detailsButton")
    scroll.setProperty("contentY", scroll.property("contentHeight") - scroll.height())
    qapp.processEvents()
    assert not _within_page(made, button)
    button.forceActiveFocus(Qt.FocusReason.TabFocusReason)
    settle(scroll)
    assert _within_page(made, button)


def test_no_reading_name_is_cut_short_at_a_large_text_size(dialog, qapp) -> None:
    previous = qapp.font()
    large = QFont(previous)
    large.setPointSize(14)
    qapp.setFont(large)
    try:
        made = dialog()
        made.view_model.toggleDetails()
        QTest.qWait(30)
        labels = _items_named(made, "readingLabel")
        assert len(labels) == 8
        widest = max(label.property("implicitWidth") for label in labels)
        assert made.minimumWidth() >= widest, "the dialog is never narrower than its names"
        made.resize(made.minimumWidth(), 620)
        qapp.processEvents()
        qapp.processEvents()
        assert [
            (label.property("text"), label.width(), label.property("implicitWidth"))
            for label in labels
            if label.property("truncated") or label.width() < label.property("implicitWidth")
        ] == []
    finally:
        qapp.setFont(previous)


@pytest.mark.parametrize(
    ("profile", "button", "command"),
    [
        (None, "runButton", "_on_run_clicked"),
        (PROFILE, "acceptButton", "_on_accept_clicked"),
        (PROFILE, "resetButton", "_on_reset_clicked"),
    ],
)
def test_pressing_a_scene_button_runs_the_dialogs_command(dialog, monkeypatch, qapp, profile, button, command) -> None:
    calls: list[str] = []
    monkeypatch.setattr(LatencyCalibrationDialog, command, lambda self: calls.append(command))
    made = dialog(profile)
    item = _item(made, button)
    item.forceActiveFocus(Qt.FocusReason.TabFocusReason)
    QTest.keyClick(made, Qt.Key.Key_Space)
    assert calls == [command]

    centre = item.mapToScene(item.boundingRect().center()).toPoint()
    QTest.mouseClick(made, Qt.MouseButton.LeftButton, pos=centre)
    qapp.processEvents()
    assert calls == [command, command]


def test_a_scene_that_does_not_load_raises_before_anything_is_connected(qapp, monkeypatch) -> None:
    connected: list[object] = []
    quitting = SimpleNamespace(aboutToQuit=SimpleNamespace(connect=connected.append))
    monkeypatch.setattr(
        "mic_eq.ui.latency_calibration_dialog.QCoreApplication", SimpleNamespace(instance=lambda: quitting)
    )
    monkeypatch.setattr(
        "mic_eq.ui.latency_calibration_dialog.load_scene", lambda *_args, **_kwargs: "no such file"
    )
    parent = QWindow()
    with pytest.raises(LatencyCalibrationLoadError, match="no such file"):
        wired_latency_dialog(parent)
    assert connected == []
    # The half-built window is neither shown nor counted among the open setup dialogs.
    assert open_dialogs() == []
    assert [
        window
        for window in QGuiApplication.allWindows()
        if isinstance(window, LatencyCalibrationDialog) and window.isVisible()
    ] == []
    parent.deleteLater()
    qapp.processEvents()


def test_dialog_header_esc_and_close_cancel_the_dialog(dialog, qapp, monkeypatch) -> None:
    clicks: list[None] = []
    closes: list[bool] = []
    on_close, request_close = LatencyCalibrationDialog._on_close_clicked, LatencyCalibrationDialog._request_close

    def counted_click(self) -> None:
        clicks.append(None)
        on_close(self)

    def counted_close(self, accepted: bool) -> None:
        if not self._close_requested:
            closes.append(accepted)
        request_close(self, accepted)

    monkeypatch.setattr(LatencyCalibrationDialog, "_on_close_clicked", counted_click)
    monkeypatch.setattr(LatencyCalibrationDialog, "_request_close", counted_close)

    made = dialog()
    assert _item(made, "dialogTitle").property("text") == "Latency Calibration"
    assert _item(made, "dialogSubtitle").property("text").startswith("Measure the delay of the selected microphone")
    # OS-framed dialogs carry no duplicate header cross; Close button and Esc dismiss the dialog.
    assert _items_named(made, "headerCloseButton") == []
    with _AccessibleScene() as scene:
        assert scene.name(_item(made, "closeButton")) == "Close latency calibration"
    item = _item(made, "closeButton")
    centre = item.mapToScene(item.boundingRect().center()).toPoint()
    QTest.mouseClick(made, Qt.MouseButton.LeftButton, pos=centre)
    qapp.processEvents()
    assert (len(clicks), closes) == (1, [False])
    assert not made.isVisible() and made.result() == DialogCode.Rejected

    clicks.clear()
    closes.clear()
    again = dialog()
    QTest.keyClick(again, Qt.Key.Key_Escape)
    qapp.processEvents()
    assert (len(clicks), closes) == (0, [False])
    assert not again.isVisible() and again.result() == DialogCode.Rejected


def test_a_new_status_is_announced_once_and_the_same_one_is_not(dialog, qapp, monkeypatch) -> None:
    open_dialog = dialog()
    view = open_dialog.view_model
    spoken = spoken_announcements(monkeypatch)
    view.set_status("Playing probe signal...")
    view.set_progress(30)
    view.set_status("Playing probe signal...")
    qapp.processEvents()
    assert spoken == ["Playing probe signal..."]
    view.set_status("Analyzing captured signal...")
    qapp.processEvents()
    assert spoken[1:] == ["Analyzing captured signal..."]


def test_dialog_sets_window_icon_and_fits_without_scrolling(dialog, qapp) -> None:
    made = dialog()
    qapp.processEvents()
    assert not made.icon().isNull()
    scroll = _item(made, "contentScroll")
    assert scroll.property("contentHeight") <= scroll.height(), (
        scroll.property("contentHeight"),
        scroll.height(),
    )
