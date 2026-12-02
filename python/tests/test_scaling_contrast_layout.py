"""Defects found by screenshotting the Qt Quick windows at each display scale and contrast theme."""

from __future__ import annotations

import time
from collections.abc import Iterator
from typing import Any

import pytest
from PySide6.QtCore import Q_ARG, Q_RETURN_ARG, QMetaObject, QObject, QTimer
from PySide6.QtGui import QAction, QKeySequence
from PySide6.QtQuick import QQuickItem, QQuickView
from PySide6.QtTest import QTest

from mic_eq.ui import dialogs
from mic_eq.ui.action_menu import ActionMenu
from mic_eq.ui.quick_scene import QML_DIR, load_scene, quick_theme

_WAIT = dialogs._wait

MENU_SCENE = """
import QtQuick
import "%s"

Item {
    width: 900; height: 640
    Item { id: anchor; objectName: "anchor"; x: 20; y: 20; width: 80; height: 30 }
    ActionMenuPopup { id: menu; objectName: "menu" }
    function entries() {
        const rows = []
        for (let i = 0; i < menu.count; ++i)
            rows.push({ text: menu.itemAt(i).text, wide: menu.itemAt(i).implicitWidth })
        return rows
    }
    function retitle(index, text) { menu.itemAt(index).text = text }
}
"""


def _wait_until(condition, timeout_ms: int = 3000) -> bool:
    deadline = time.monotonic() + timeout_ms / 1000
    while not condition() and time.monotonic() < deadline:
        QTest.qWait(5)
    return condition()


@pytest.fixture
def menu_scene(qapp, tmp_path) -> Iterator[QQuickView]:
    source = tmp_path / "MenuScene.qml"
    source.write_text(MENU_SCENE % QML_DIR.as_uri(), encoding="utf-8")
    view = QQuickView()
    assert load_scene(view, source, quick_theme(), {}) is None
    view.resize(900, 640)
    view.show()
    qapp.processEvents()
    yield view
    view.close()
    view.deleteLater()
    qapp.processEvents()


def _entries(view: QQuickView) -> list[dict]:
    rows: Any = QMetaObject.invokeMethod(view.rootObject(), "entries", Q_RETURN_ARG("QVariant"))
    return rows.toVariant()


def _open(view: QQuickView, model: ActionMenu) -> tuple[QObject, list[dict]]:
    root = view.rootObject()
    menu = root.findChild(QObject, "menu")
    anchor = root.findChild(QQuickItem, "anchor")
    assert menu is not None and anchor is not None
    QMetaObject.invokeMethod(menu, "openUnder", Q_ARG("QVariant", anchor), Q_ARG("QVariant", model))
    assert _wait_until(lambda: menu.property("opened"))
    return menu, _entries(view)


def test_a_menu_is_as_wide_as_its_widest_entry_with_its_shortcut(menu_scene) -> None:
    model = ActionMenu("Presets")
    model.addAction("Save Preset").setShortcut(QKeySequence("Ctrl+S"))
    long_entry = model.addAction("Save Input Settings for Current Microphone...")
    long_entry.setShortcut(QKeySequence("Ctrl+Shift+Alt+S"))
    menu, rows = _open(menu_scene, model)
    padding = menu.property("leftPadding") + menu.property("rightPadding")
    widest = max(row["wide"] for row in rows)
    # Before the fix the menu kept its 220 px background width and cut the long entry off.
    assert widest > 220 - padding
    assert menu.property("width") >= widest + padding


def test_an_open_menu_widens_when_an_entry_grows(menu_scene) -> None:
    model = ActionMenu("Presets")
    model.addAction("Save")
    menu, _rows = _open(menu_scene, model)
    before, padding = menu.property("width"), menu.property("leftPadding") + menu.property("rightPadding")
    QMetaObject.invokeMethod(
        menu_scene.rootObject(), "retitle", Q_ARG("QVariant", 0),
        Q_ARG("QVariant", "Save Input Settings for Current Microphone..."),
    )

    def widest() -> float:
        return _entries(menu_scene)[0]["wide"]

    # The entry lays its label out on the next polish, so its width grows a moment later.
    assert _wait_until(lambda: widest() + padding > before)
    assert _wait_until(lambda: menu.property("width") >= widest() + padding)


def test_a_submenus_entry_shows_the_submenus_title(menu_scene) -> None:
    model = ActionMenu("Options")
    model.addAction(QAction("Run Guided Setup...", model))
    model.addMenu("Startup &Preset...").addAction("Default")
    _menu, rows = _open(menu_scene, model)
    assert [row["text"] for row in rows] == ["Run Guided Setup...", "Startup Preset..."]


def test_qt_s_own_file_picker_stays_open_over_a_qt_quick_window(qapp, tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(dialogs, "_wait", _WAIT)  # conftest refuses every wait; this test answers its own
    host = QQuickView()
    host.resize(400, 300)
    host.show()
    picker = dialogs.FilePicker(host, "Load Preset", str(tmp_path), ["JSON Files (*.json)"], saving=False)
    seen: list[bool] = []

    def look_then_cancel() -> None:
        # Moving the picker from the host into its own window must not answer it.
        window = picker.window
        seen.append(window is not None and window.isVisible() and bool(picker.picker().property("visible")))
        QMetaObject.invokeMethod(picker.picker(), "reject")

    QTimer.singleShot(100, look_then_cancel)
    try:
        assert picker.exec() is None
        assert seen == [True]
    finally:
        host.close()
        host.deleteLater()
        qapp.processEvents()
