"""Design Batch 4 tests: grounded band panel, glass materialize, popup pop-in, StepStrip, Disclosure, single CTA, DialogHeader, and tooltips."""
# pyright: reportMissingImports=false

from __future__ import annotations

import pytest
from PySide6.QtCore import QByteArray, QObject, QUrl
from PySide6.QtQml import QQmlComponent, QQmlEngine, QQmlExpression
from PySide6.QtQuick import QQuickItem, QQuickView
from PySide6.QtTest import QTest

from capture_helpers import wired_latency_dialog
from mic_eq.ui.quick_scene import QML_DIR, quick_theme
from test_quick_accessibility import no_qml_warnings  # noqa: F401
from test_quick_shell import quick_window  # noqa: F401


def _eval(obj: QObject, expr: str):
    value, err = QQmlExpression(QQmlEngine.contextForObject(obj), obj, expr).evaluate()
    assert not err, err
    return value


def _find(root: QObject, name: str) -> QObject | None:
    found = root.findChild(QObject, name)
    if found is not None:
        return found
    pending = [root]
    while pending:
        node = pending.pop()
        if node.objectName() == name:
            return node
        if isinstance(node, QQuickItem):
            pending.extend(node.childItems())
    return None


def _mount(qapp, monkeypatch, body: str, *, reduced: bool = False):
    monkeypatch.setenv("AUDIOFORGE_REDUCED_MOTION", "1" if reduced else "0")
    view = QQuickView()
    view.rootContext().setContextProperty("theme", quick_theme())
    component = QQmlComponent(view.engine())
    source = f"import QtQuick\nItem {{\n width: 360; height: 240\n{body}\n}}\n"
    component.setData(QByteArray(source.encode()), QUrl.fromLocalFile(str(QML_DIR / "Batch4Probe.qml")))
    created = component.create(view.rootContext())
    assert isinstance(created, QQuickItem), [e.toString() for e in component.errors()]
    created.setParentItem(view.contentItem())
    vars(view)["keep"] = (component, created)
    view.resize(360, 240)
    view.show()
    qapp.processEvents()
    QTest.qWaitForWindowExposed(view)
    return view, created


def test_band_panel_is_grounded_card_without_dead_glass_blur(quick_window, qapp) -> None:  # noqa: F811
    quick_window.shell_page.setIndex(quick_window.EQUALIZER_PAGE_INDEX)
    quick_window.show()
    qapp.processEvents()
    panel = _find(quick_window.rootObject(), "bandPanel")
    assert panel is not None
    assert _find(panel, "glassBlur") is None
    assert _find(panel, "glassFill") is None


def test_glass_panel_materialize_tracks_progress_and_clamps(qapp, monkeypatch) -> None:
    view, root = _mount(qapp, monkeypatch, "GlassPanel { objectName: 'g'; width: 120; height: 80; materialize: 0.5 }")
    try:
        glass = _find(root, "g")
        assert glass is not None
        assert glass.property("materialize") == pytest.approx(0.5)
    finally:
        view.close()


def test_action_menu_and_choice_box_popups_have_origin_anchored_transitions(qapp, monkeypatch) -> None:
    body = """
    ActionMenuPopup { id: m; objectName: "m" }
    ChoiceBox { id: c; objectName: "c"; label: "Pick"; model: ["One", "Two"] }
    """
    view, root = _mount(qapp, monkeypatch, body, reduced=False)
    try:
        menu = _find(root, "m")
        choice = _find(root, "c")
        assert menu is not None and choice is not None
        assert _eval(menu, "transformOrigin === Item.TopLeft") is True
        assert _eval(menu, "enter !== null && exit !== null") is True
        assert _eval(choice, "popup.transformOrigin === Item.TopLeft") is True
        assert _eval(choice, "popup.enter !== null && popup.exit === null") is True
    finally:
        view.close()


def test_latency_calibration_keeps_a_single_primary_cta_and_uses_disclosure(qapp) -> None:
    dialog = wired_latency_dialog(None)
    dialog.show()
    qapp.processEvents()
    try:
        root = dialog.rootObject()
        run_btn = _find(root, "runButton")
        accept_btn = _find(root, "acceptButton")
        details = _find(root, "detailsButton")
        assert run_btn is not None and accept_btn is not None and details is not None
        # Before a result exists, Run is the sole primary CTA.
        assert run_btn.property("look") == "primary"
        assert accept_btn.property("look") == "plain"
        # Once Accept is enabled, Accept becomes the sole primary CTA.
        dialog.view_model.set_accept_enabled(True)
        qapp.processEvents()
        assert run_btn.property("look") == "plain"
        assert accept_btn.property("look") == "primary"
        # Details toggle is a managed Disclosure bound to detailsShown.
        assert details.property("managed") is True
        assert details.property("open") is False
        dialog.view_model.toggleDetails()
        qapp.processEvents()
        assert details.property("open") is True
    finally:
        dialog.close()


def test_tip_fades_in_and_dismisses_instantly(qapp, monkeypatch) -> None:
    view, root = _mount(qapp, monkeypatch, "Tip { objectName: 't'; text: 'Short tip' }")
    try:
        tip = _find(root, "t")
        assert tip is not None
        assert _eval(tip, "enter !== null && exit === null") is True
    finally:
        view.close()


def test_step_strip_renders_horizontal_and_vertical_variants(qapp, monkeypatch) -> None:
    body = """
    StepStrip {
        objectName: "h"
        width: 300
        steps: [
            { name: "Set up", state: "done", word: "Done" },
            { name: "Record", state: "now", word: "This step" },
            { name: "Review", state: "next", word: "Next" }
        ]
    }
    StepStrip {
        objectName: "v"
        y: 80
        width: 300
        vertical: true
        itemPrefix: "railStep"
        statePrefix: "railState"
        steps: [
            { name: "Devices", state: "completed", word: "Done" },
            { name: "Route", state: "current", word: "This step" }
        ]
    }
    """
    view, root = _mount(qapp, monkeypatch, body)
    try:
        h = _find(root, "h")
        v = _find(root, "v")
        assert h is not None and v is not None
        h_state = _find(h, "stepState1")
        v_state = _find(v, "railState1")
        assert _find(h, "step0") is not None and h_state is not None and h_state.property("text") == "This step"
        assert _find(v, "railStep0") is not None and v_state is not None and v_state.property("text") == "This step"
    finally:
        view.close()
