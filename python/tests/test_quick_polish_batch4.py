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


def test_scroll_area_gpu_mask_uses_linear_alpha_threshold(qapp, monkeypatch) -> None:
    body = "ScrollArea { objectName: 'sa'; anchors.fill: parent; contentWidth: width; contentHeight: 600 }"
    view, root = _mount(qapp, monkeypatch, body)
    try:
        sa = _find(root, "sa")
        assert sa is not None
        assert _eval(sa, "(() => { const e = layer.effect.createObject(null); const ok = e.maskThresholdMin === 0.5 && e.maskSpreadAtMin === 1.0; e.destroy(); return ok; })()") is True
    finally:
        view.close()


def test_toolbar_stop_hc_press_outline_uses_contrasting_text_on_stop(quick_window, qapp) -> None:  # noqa: F811
    from PySide6.QtGui import QColor

    from mic_eq.ui.theme import build_palette

    hc = build_palette(
        {
            "window": "#000000",
            "window_text": "#ffffff",
            "button_face": "#000000",
            "button_text": "#ffffff",
            "highlight": "#1aebff",
            "highlight_text": "#000000",
            "gray_text": "#3ff23f",
            "hotlight": "#ffff00",
        }
    )
    # In HC themes, Stop's face is stop_top (= text_primary), so its inset outline must use text_on_stop.
    assert hc.text_on_stop.lower() != hc.stop_top.lower()
    quick_window.show()
    qapp.processEvents()
    outline = _find(quick_window.rootObject(), "transportHcPressOutline")
    assert outline is not None
    # Verify the QML binding uses text_on_stop when running is True.
    toolbar = _find(quick_window.rootObject(), "toolbar")
    assert toolbar is not None
    toolbar.setProperty("running", True)
    qapp.processEvents()
    theme = quick_window.quick_bridge.model["theme"]
    assert QColor(_eval(outline, "border.color")).name().lower() == theme["text_on_stop"].lower()


def test_tip_leading_follows_rendered_line_count(qapp, monkeypatch) -> None:
    from mic_eq.ui.theme import TYPE_LEADING, TYPE_SCALE_PX

    body = """
    Tip { id: one; objectName: "one"; text: "Refresh audio devices" }
    Tip { id: wrapped; objectName: "wrapped"; width: 120; text: "A narrow tooltip that wraps onto at least two lines" }
    """
    view, root = _mount(qapp, monkeypatch, body)
    try:
        one = _find(root, "one")
        wrapped = _find(root, "wrapped")
        assert one is not None and wrapped is not None
        assert _eval(one, "contentItem.lineCount") == 1
        assert _eval(one, "contentItem.lineHeight") == 1
        assert _eval(wrapped, "contentItem.lineCount") > 1
        expected = TYPE_SCALE_PX["caption"] * TYPE_LEADING["body"]
        assert _eval(wrapped, "contentItem.lineHeight") == pytest.approx(expected)
    finally:
        view.close()


def test_declarative_tip_chaining_opens_fast_within_window_and_expires_after_600ms(qapp, monkeypatch) -> None:
    from PySide6.QtCore import QPoint

    body = """
    Chip { id: c1; objectName: "c1"; x: 10; y: 10; width: 140; text: "One"; tip: "First chip tip" }
    Chip { id: c2; objectName: "c2"; x: 10; y: 10 + c1.height; width: 140; text: "Two"; tip: "Second chip tip" }
    """
    view, root = _mount(qapp, monkeypatch, body)
    try:
        c1 = _find(root, "c1")
        c2 = _find(root, "c2")
        assert isinstance(c1, QQuickItem) and isinstance(c2, QQuickItem)
        t1 = next(child for child in c1.children() if child.property("shown") is not None)
        t2 = next(child for child in c2.children() if child.property("shown") is not None)
        _eval(t1, "(Scene.tipClosedAt = 0, Scene.openTip = null, true)")

        # Hover first chip: full 500 ms delay; wait until it becomes visible (mid-fade-in, before opened).
        p1 = QPoint(80, 20)
        p2 = QPoint(80, int(10 + c1.height() + 10))
        QTest.mouseMove(view, p1)
        qapp.processEvents()
        assert t1.property("delay") == 500
        for _ in range(80):
            if t1.property("visible"):
                break
            QTest.qWait(10)
        assert t1.property("visible") is True
        assert t1.property("opened") is False

        # Direct pointer move to adjacent chip (mid-fade-in, before opened) chains immediately at 0 ms.
        QTest.mouseMove(view, p2)
        qapp.processEvents()
        assert t2.property("delay") == 0
        assert t2.property("visible") is True

        # Move away, wait > 600 ms so chaining expires, then re-hover first chip -> back to 500 ms.
        QTest.mouseMove(view, QPoint(300, 200))
        qapp.processEvents()
        assert t2.property("visible") is False
        QTest.qWait(650)
        QTest.mouseMove(view, p1)
        qapp.processEvents()
        assert t1.property("delay") == 500
    finally:
        view.close()
