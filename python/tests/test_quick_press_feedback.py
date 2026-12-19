"""Pointer-down feedback and direct manipulation: pressed fills, the press scale, the EQ handles and the band line."""

from __future__ import annotations

import time

import pytest
from PySide6.QtCore import QByteArray, QPoint, QPointF, Qt, QUrl
from PySide6.QtGui import QColor, QGuiApplication, QImage, QPainter
from PySide6.QtQml import QQmlComponent
from PySide6.QtQuick import QQuickItem, QQuickView
from PySide6.QtTest import QTest

from mic_eq.ui.eq_graph import EQGraphModel, EQGraphRenderer
from mic_eq.ui.eq_quick_graph import EQGraphItem
from mic_eq.ui.quick_scene import QML_DIR, quick_theme
from mic_eq.ui.theme import (
    CONTROL_BOUNDARY_PAIRS,
    PALETTE,
    PRESS_SCALE,
    TEXT_CONTRAST_PAIRS,
    build_palette,
    contrast_ratio,
)

PRESSED = QColor(PALETTE.control_pressed)


def _mount(qapp, monkeypatch, body: str, *, reduced: bool = False):
    """``body`` as the scene's content, in a shown window; the view, and what the QML made."""
    monkeypatch.setenv("AUDIOFORGE_REDUCED_MOTION", "1" if reduced else "0")
    view = QQuickView()
    view.rootContext().setContextProperty("theme", quick_theme())
    component = QQmlComponent(view.engine())
    source = f"import QtQuick\nItem {{\n width: 240; height: 120\n Tip {{ id: tip }}\n Component.onCompleted: Scene.tip = tip\n{body}\n}}\n"
    component.setData(QByteArray(source.encode()), QUrl.fromLocalFile(str(QML_DIR / "Probe.qml")))
    created = component.create(view.rootContext())
    assert isinstance(created, QQuickItem), [error.toString() for error in component.errors()]
    root = created
    root.setParentItem(view.contentItem())
    vars(view)["keep"] = (component, root)
    view.resize(240, 120)
    view.show()
    qapp.processEvents()
    QTest.qWaitForWindowExposed(view)
    return view, root


def _centre(view, item) -> QPoint:
    return item.mapToScene(QPointF(item.width() / 2, item.height() / 2)).toPoint()


def _fill(item) -> QColor:
    return item.property("background").property("color")


GLYPH_MODEL = "({glyphs: {expand: 'v', next: '>'}})"
PROXY = "({shown: true, enabled: true, checked: false, text: 'Row', toolTip: 'Row', name: 'Row', click: function() {}})"

CONTROLS = {
    "IconBtn": "IconBtn { objectName: 'under'; x: 10; y: 10; glyph: 'x'; label: 'x'; filled: true }",
    "CloseCross": "CloseCross { objectName: 'under'; x: 10; y: 10 }",
    "MuteButton": "MuteButton { objectName: 'under'; x: 10; y: 10; proxy: QtObject { property bool checked: false; property bool enabled: true; property string name: 'Mute'; property string toolTip: ''; function click() {} } }",
    "NavRow": "NavRow { x: 10; y: 10; width: 200; name: 'Mic' }",
    "SettingRow": f"SettingRow {{ objectName: 'under'; x: 10; y: 10; width: 200; m: {GLYPH_MODEL}; row: ({{kind: 'action', proxy: {PROXY}}}) }}",
    "Disclosure": f"Disclosure {{ objectName: 'under'; x: 10; y: 10; width: 200; text: 'More'; subject: 'x'; m: {GLYPH_MODEL} }}",
    "ChoiceBox": "ChoiceBox { objectName: 'under'; x: 10; y: 10; label: 'Pick'; model: ['a', 'b'] }",
}


@pytest.mark.parametrize("kind", CONTROLS)
def test_a_press_fills_the_control_at_once_and_differs_from_hover(qapp, monkeypatch, kind) -> None:
    view, root = _mount(qapp, monkeypatch, CONTROLS[kind])
    try:
        control = root.childItems()[-1]
        if kind == "NavRow":  # its button is the row's first child
            control = control.childItems()[0]
        centre = _centre(view, control)
        QTest.mouseMove(view, centre)
        QTest.qWait(250)  # a fade in hover finishes
        hovered = _fill(control)
        assert hovered != PRESSED

        QTest.mousePress(view, Qt.MouseButton.LeftButton, pos=centre)
        # No wait: the fill is there on the press, not after the release or a fade.
        assert _fill(control) == PRESSED
        assert _fill(control) != hovered

        QTest.mouseRelease(view, Qt.MouseButton.LeftButton, pos=centre)
        QTest.qWait(250)
        assert _fill(control) != PRESSED
    finally:
        view.close()


def _wait_for_condition(qapp, predicate, *, timeout_ms: int = 450, step_ms: int = 15) -> bool:
    deadline = time.monotonic() + timeout_ms / 1000.0
    while True:
        qapp.processEvents()
        if predicate():
            return True
        if time.monotonic() >= deadline:
            return False
        QTest.qWait(step_ms)


def _scale(button) -> float:
    return button.property("background").property("scale")


PUSH = "PushButton { objectName: 'under'; x: 10; y: 10; text: 'Go'; look: '%s' }"


def test_a_press_sinks_the_button_over_a_short_ease_and_the_release_eases_back(qapp, monkeypatch) -> None:
    view, root = _mount(qapp, monkeypatch, PUSH % "plain")
    try:
        button = root.childItems()[-1]
        centre = _centre(view, button)
        QTest.mouseMove(view, centre)
        assert _scale(button) == 1
        QTest.mousePress(view, Qt.MouseButton.LeftButton, pos=centre)
        # It is not one frame: the scale has not reached its end yet, and is on its way.
        assert _scale(button) > PRESS_SCALE
        assert _wait_for_condition(qapp, lambda: PRESS_SCALE < _scale(button) < 1), (
            f"press scale did not ease through intermediate range (at {_scale(button)})"
        )
        assert _wait_for_condition(
            qapp, lambda: _scale(button) == pytest.approx(PRESS_SCALE), timeout_ms=800
        ), f"press scale did not settle at {PRESS_SCALE} (at {_scale(button)})"

        QTest.mouseRelease(view, Qt.MouseButton.LeftButton, pos=centre)
        assert _wait_for_condition(qapp, lambda: PRESS_SCALE < _scale(button) < 1), (
            f"release scale did not ease through intermediate range (at {_scale(button)})"
        )
        assert _wait_for_condition(
            qapp, lambda: _scale(button) == pytest.approx(1), timeout_ms=800
        ), f"release scale did not settle at 1 (at {_scale(button)})"
    finally:
        view.close()


@pytest.mark.parametrize(
    ("look", "pressed"),
    [("plain", PALETTE.control_pressed), ("primary", PALETTE.accent_pressed), ("soft", PALETTE.control_pressed)],
)
def test_reduced_motion_tints_a_pressed_button_instead_of_scaling_it(qapp, monkeypatch, look, pressed) -> None:
    view, root = _mount(qapp, monkeypatch, PUSH % look, reduced=True)
    try:
        button = root.childItems()[-1]
        centre = _centre(view, button)
        QTest.mouseMove(view, centre)
        resting = _fill(button)
        QTest.mousePress(view, Qt.MouseButton.LeftButton, pos=centre)
        QTest.qWait(250)
        assert _scale(button) == 1
        assert _fill(button) == QColor(pressed) != resting
        QTest.mouseRelease(view, Qt.MouseButton.LeftButton, pos=centre)
        assert _fill(button) != QColor(pressed)
    finally:
        view.close()


@pytest.mark.parametrize("motion", ["full", "reduced"])
def test_the_transport_button_sinks_with_motion_and_darkens_without(request, qapp, monkeypatch, motion) -> None:
    window = request.getfixturevalue(f"{motion}_motion_window")
    monkeypatch.setattr(window, "no_microphone", lambda: False)
    window.resize(1400, 900)
    window.show()
    # Without a microphone Start is off; the press is let go outside, so it starts nothing.
    window.start_btn_action.setEnabled(True)
    qapp.processEvents()
    QTest.qWait(100)
    transport =_named(window.rootObject(), "transport")
    tint = _named(transport, "transportPressTint")
    back = transport.property("background")
    centre = _centre(window, transport)
    QTest.mouseMove(window, centre)
    QTest.mousePress(window, Qt.MouseButton.LeftButton, pos=centre)
    # Session refreshes switch Start off again soon, so look as soon as the press has settled.
    for _ in range(100):
        if tint.isVisible() or back.property("scale") == pytest.approx(PRESS_SCALE):
            break
        QTest.qWait(5)
    if motion == "full":
        assert (tint.isVisible(), back.property("scale")) == (False, pytest.approx(PRESS_SCALE))
    else:
        assert (tint.isVisible(), back.property("scale")) == (True, 1)
    QTest.mouseMove(window, QPoint(2, 2))
    QTest.mouseRelease(window, Qt.MouseButton.LeftButton, pos=QPoint(2, 2))


def _named(root, name: str):
    pending = [root]
    while pending:
        item = pending.pop()
        if item.objectName() == name:
            return item
        pending.extend(item.childItems())
    raise AssertionError(f"no {name} in the scene")


def test_the_pressed_fill_holds_its_contrast_and_stands_apart_from_hover() -> None:
    pairs = {name: (fg, bg) for name, fg, bg in TEXT_CONTRAST_PAIRS}
    for name in ("chosen text on a pressed control", "primary action text while pressed"):
        assert contrast_ratio(*pairs[name]) >= 4.5, name
    assert {name for name in pairs if "pressed face" in name} == {
        f"{control} text on its pressed face, {end}" for control in ("Start", "Stop") for end in ("top", "bottom")
    }
    assert all(contrast_ratio(*pairs[name]) >= 4.5 for name in pairs if "pressed" in name)
    # The edge of a control still reads against its pressed fill, which sits a step over hover.
    assert contrast_ratio(PALETTE.control_edge, PALETTE.control_pressed) >= 3
    assert contrast_ratio(PALETTE.control_pressed, PALETTE.control_hover) >= 1.15
    assert contrast_ratio(PALETTE.control_pressed, PALETTE.control_surface) >= 1.3
    # A contrast theme gives a pressed control the highlight, as it gives hover, with the text chosen for it.
    contrast = build_palette(
        {"window": "#102030", "window_text": "#f0e0d0", "gray_text": "#80ff80",
         "highlight": "#ffee00", "highlight_text": "#000011"}
    )
    assert contrast.control_pressed == contrast.control_hover == "#ffee00"
    assert contrast_ratio(contrast.hover_text, contrast.control_pressed) >= 4.5
    assert all(contrast_ratio(fg, bg) >= 3 for _name, fg, bg in CONTROL_BOUNDARY_PAIRS)


# The EQ graph's handles.

WIDTH, HEIGHT = 640, 300


def _graph_item(qapp):
    model = EQGraphModel()
    item = EQGraphItem()
    item.setWidth(WIDTH)
    item.setHeight(HEIGHT)
    item.setProperty("graph", model)
    return model, item


def _shape(item) -> Qt.CursorShape:
    return item.cursor().shape()


def _paint(model) -> QImage:
    image = QImage(WIDTH, HEIGHT, QImage.Format.Format_ARGB32)
    image.fill(0)
    painter = QPainter(image)
    EQGraphRenderer.paint(painter, model, WIDTH, HEIGHT, handles=True, show="total")
    painter.end()
    return image


def test_a_handle_shows_an_open_hand_under_the_pointer_and_a_closed_one_while_held(qapp) -> None:
    model, item = _graph_item(qapp)
    x, y = model.band_handle_position(4, WIDTH, HEIGHT)
    far = QGuiApplication.styleHints().startDragDistance() + 8

    assert _shape(item) == Qt.CursorShape.ArrowCursor
    model.set_hover(x, y - 80, WIDTH, HEIGHT)
    assert _shape(item) == Qt.CursorShape.ArrowCursor
    model.set_hover(x, y, WIDTH, HEIGHT)
    assert _shape(item) == Qt.CursorShape.OpenHandCursor
    assert model.hovered_band_index == 4

    # Held from the press, before it has travelled the drag distance.
    assert model.mouse_press(x, y, WIDTH, HEIGHT)
    assert model.dragging_band_index is None and model.pressed_band_index == 4
    assert _shape(item) == Qt.CursorShape.ClosedHandCursor and item.property("grabbed") is True
    assert model.mouse_move(x, y - far, WIDTH, HEIGHT) and model.dragging_band_index == 4
    assert _shape(item) == Qt.CursorShape.ClosedHandCursor

    # Let go with the pointer on the handle: the open hand again.
    assert model.mouse_release(x, y - far, WIDTH, HEIGHT)
    assert _shape(item) == Qt.CursorShape.OpenHandCursor and item.property("grabbed") is False
    model.clear_hover()
    assert _shape(item) == Qt.CursorShape.ArrowCursor


def test_the_auto_eq_view_has_no_handles_to_reach_for(qapp) -> None:
    model, item = _graph_item(qapp)
    item.setProperty("show", "auto_eq")
    x, y = model.band_handle_position(4, WIDTH, HEIGHT)
    model.set_hover(x, y, WIDTH, HEIGHT)
    assert _shape(item) == Qt.CursorShape.ArrowCursor


def test_a_handle_gets_a_halo_on_hover_and_a_stronger_one_the_moment_it_is_pressed(qapp) -> None:
    model, item = _graph_item(qapp)
    x, y = model.band_handle_position(4, WIDTH, HEIGHT)
    # Inside the halo, outside the handle, off the curve.
    spot = (round(x), round(y) - 8)
    rest = _paint(model).pixelColor(*spot)

    model.set_hover(x, y, WIDTH, HEIGHT)
    hovered = _paint(model).pixelColor(*spot)
    assert hovered != rest

    model.mouse_press(x, y, WIDTH, HEIGHT)
    assert model.dragging_band_index is None  # the pointer has not travelled
    held = _paint(model).pixelColor(*spot)
    assert held not in (rest, hovered)
    assert held.alpha() >= hovered.alpha() and held.lightness() != hovered.lightness()


# The band line under the graph.


@pytest.fixture
def full_motion_window(request, monkeypatch):
    # The window reads the preference as it is made, and Windows can report animations off.
    monkeypatch.setenv("AUDIOFORGE_REDUCED_MOTION", "0")
    return request.getfixturevalue("isolated_main_window")


@pytest.fixture
def reduced_motion_window(request, monkeypatch):
    monkeypatch.setenv("AUDIOFORGE_REDUCED_MOTION", "1")
    return request.getfixturevalue("isolated_main_window")


def _step_window(window, qapp):
    window.resize(1400, 1100)
    window.shell_page.setIndex(window.EQUALIZER_PAGE_INDEX)
    window.show()
    qapp.processEvents()
    QTest.qWait(50)
    return window


def _line_x(connector) -> float:
    return connector.mapToScene(QPointF(0, 0)).x()


def _handle_x(graph, band: int) -> float:
    return graph.mapToScene(QPointF(graph.handleX(band), 0)).x()


def _graph_and_line(window):
    return _named(window.rootObject(), "eqGraph"), _named(window.rootObject(), "bandConnector")


def test_the_band_line_glides_to_the_next_band_and_arrives(full_motion_window, qapp) -> None:
    window = _step_window(full_motion_window, qapp)
    graph, line = _graph_and_line(window)
    start, end = _handle_x(graph, 0), _handle_x(graph, 1)
    assert abs(_line_x(line) - start) <= 1 and abs(end - start) > 20

    window.quick_bridge.stepBand(1)
    # On its way: neither where it was nor at the new handle.
    assert _wait_for_condition(qapp, lambda: start + 1 < _line_x(line) < end - 1), (
        f"band line did not enter glide between {start:.1f} and {end:.1f} (at {_line_x(line):.1f})"
    )
    assert _wait_for_condition(
        qapp, lambda: abs(_line_x(line) - end) <= 1, timeout_ms=1500
    ), f"band line did not arrive at {end:.1f} (at {_line_x(line):.1f})"

    # The previous band is a glide too, the other way.
    window.quick_bridge.stepBand(-1)
    assert _wait_for_condition(qapp, lambda: start + 1 < _line_x(line) < end - 1), (
        f"band line did not enter return glide between {start:.1f} and {end:.1f} (at {_line_x(line):.1f})"
    )
    assert _wait_for_condition(
        qapp, lambda: abs(_line_x(line) - start) <= 1, timeout_ms=1500
    ), f"band line did not arrive at {start:.1f} (at {_line_x(line):.1f})"


def test_the_band_line_follows_a_dragged_handle_with_no_lag(full_motion_window, qapp) -> None:
    window = _step_window(full_motion_window, qapp)
    graph, line = _graph_and_line(window)
    model = window.eq_presentation.graph_model
    target = _handle_x(graph, 1)
    window.quick_bridge.stepBand(1)
    assert _wait_for_condition(
        qapp, lambda: abs(_line_x(line) - target) <= 1, timeout_ms=1500
    ), f"band line did not arrive at {target:.1f} (at {_line_x(line):.1f})"
    # Pressing another band's handle takes the line to it at once, and a drag keeps it there.
    handle = graph.mapToScene(QPointF(*model.band_handle_position(5, graph.width(), graph.height()))).toPoint()
    QTest.mousePress(window, Qt.MouseButton.LeftButton, pos=handle)
    assert model.pressed_band_index == 5
    assert abs(_line_x(line) - _handle_x(graph, 5)) <= 1
    far = QGuiApplication.styleHints().startDragDistance() + 2
    position = handle
    for _ in range(6):
        position = position + QPoint(far, 0)
        QTest.mouseMove(window, position, delay=5)
        assert model.dragging_band_index == 5
        assert abs(_line_x(line) - _handle_x(graph, 5)) <= 1
    QTest.mouseRelease(window, Qt.MouseButton.LeftButton, pos=position)


def test_a_pointer_moving_over_a_handle_in_the_window_shows_the_open_hand(full_motion_window, qapp) -> None:
    window = _step_window(full_motion_window, qapp)
    graph, _ = _graph_and_line(window)
    model = window.eq_presentation.graph_model
    handle = graph.mapToScene(QPointF(*model.band_handle_position(5, graph.width(), graph.height()))).toPoint()
    QTest.mouseMove(window, QPoint(2, 2))
    QTest.mouseMove(window, handle)
    assert _wait_for_condition(
        qapp,
        lambda: model.hovered_band_index == 5 and graph.cursor().shape() == Qt.CursorShape.OpenHandCursor,
    )
    QTest.mouseMove(window, QPoint(2, 2))
    assert _wait_for_condition(
        qapp,
        lambda: model.hovered_band_index is None and graph.cursor().shape() == Qt.CursorShape.ArrowCursor,
    )


def test_the_band_line_does_not_glide_under_reduced_motion(reduced_motion_window, qapp) -> None:
    window = _step_window(reduced_motion_window, qapp)
    graph, line = _graph_and_line(window)
    window.quick_bridge.stepBand(1)
    QTest.qWait(50)
    assert abs(_line_x(line) - _handle_x(graph, 1)) <= 1


def test_rapid_repress_interrupts_the_release_spring_smoothly(qapp, monkeypatch) -> None:
    view, root = _mount(qapp, monkeypatch, PUSH % "plain")
    try:
        button = root.childItems()[-1]
        centre = _centre(view, button)
        QTest.mouseMove(view, centre)
        QTest.mousePress(view, Qt.MouseButton.LeftButton, pos=centre)
        assert _wait_for_condition(
            qapp, lambda: _scale(button) == pytest.approx(PRESS_SCALE), timeout_ms=800
        ), f"press scale did not settle at {PRESS_SCALE} (at {_scale(button)})"
        # Release briefly, then press again mid-return; scale turns smoothly back down without snapping.
        QTest.mouseRelease(view, Qt.MouseButton.LeftButton, pos=centre)
        assert _wait_for_condition(qapp, lambda: PRESS_SCALE < _scale(button) < 1), (
            f"release scale did not enter intermediate range (at {_scale(button)})"
        )
        mid = _scale(button)
        QTest.mousePress(view, Qt.MouseButton.LeftButton, pos=centre)
        assert _scale(button) == pytest.approx(mid, abs=0.002)
        assert _wait_for_condition(
            qapp, lambda: _scale(button) == pytest.approx(PRESS_SCALE), timeout_ms=800
        ), f"re-press scale did not settle at {PRESS_SCALE} (at {_scale(button)})"
    finally:
        view.close()


@pytest.mark.parametrize("reduced", [False, True])
@pytest.mark.parametrize("look", ["plain", "soft", "danger"])
def test_high_contrast_pressed_button_ink_and_hc_outline(qapp, monkeypatch, look, reduced) -> None:
    from mic_eq.ui import quick_scene

    hc_theme = {**quick_theme(), "reducedMotion": reduced, "highContrast": True}
    monkeypatch.setattr(quick_scene, "quick_theme", lambda: hc_theme)
    view = QQuickView()
    view.rootContext().setContextProperty("theme", hc_theme)
    component = QQmlComponent(view.engine())
    source = (
        "import QtQuick\nItem {\n width: 240; height: 120\n"
        f" Tip {{ id: tip }}\n Component.onCompleted: Scene.tip = tip\n{PUSH % look}\n}}\n"
    )
    component.setData(QByteArray(source.encode()), QUrl.fromLocalFile(str(QML_DIR / "Probe.qml")))
    created = component.create(view.rootContext())
    assert isinstance(created, QQuickItem), [error.toString() for error in component.errors()]
    created.setParentItem(view.contentItem())
    vars(view)["keep"] = (component, created)
    view.resize(240, 120)
    view.show()
    qapp.processEvents()
    QTest.qWaitForWindowExposed(view)
    try:
        button = created.childItems()[-1]
        centre = _centre(view, button)
        QTest.mouseMove(view, centre)
        QTest.mousePress(view, Qt.MouseButton.LeftButton, pos=centre)
        qapp.processEvents()
        outline = _named(button, "hcPressOutline")
        assert outline.isVisible()
        if reduced:
            assert QColor(button.property("contentItem").property("color")).name().lower() == hc_theme["hover_text"].lower()
    finally:
        view.close()


def test_mute_and_choice_drop_raised_gradient_on_press_and_icon_uses_hover_text(qapp, monkeypatch) -> None:
    from PySide6.QtQml import QQmlEngine, QQmlExpression

    raised_mute = CONTROLS["MuteButton"].replace("x: 10; y: 10;", "x: 10; y: 10; raised: true;")
    raised_choice = "ChoiceBox { objectName: 'under'; x: 10; y: 10; raised: true; label: 'Pick'; model: ['a', 'b'] }"
    for kind, qml in (
        ("MuteButton", raised_mute),
        ("ChoiceBox", raised_choice),
        ("IconBtn", CONTROLS["IconBtn"]),
    ):
        view, root = _mount(qapp, monkeypatch, qml)
        try:
            control = root.childItems()[-1]
            bg = control.property("background")
            centre = _centre(view, control)
            if kind in ("MuteButton", "ChoiceBox"):
                had_grad, err = QQmlExpression(QQmlEngine.contextForObject(bg), bg, "Boolean(gradient)").evaluate()
                assert not err and had_grad is True
            QTest.mouseMove(view, centre)
            QTest.mousePress(view, Qt.MouseButton.LeftButton, pos=centre)
            qapp.processEvents()
            if kind in ("MuteButton", "ChoiceBox"):
                has_grad, err = QQmlExpression(QQmlEngine.contextForObject(bg), bg, "Boolean(gradient)").evaluate()
                assert not err and has_grad is False
            if kind == "IconBtn":
                assert QColor(control.property("contentItem").property("color")).name().lower() == PALETTE.hover_text.lower()
            QTest.mouseRelease(view, Qt.MouseButton.LeftButton, pos=centre)
        finally:
            view.close()


def test_selected_handle_halo_extends_outside_selection_ring(qapp) -> None:
    from mic_eq.ui.eq_graph import EQGraphGeometry

    model, _item = _graph_item(qapp)
    model.select_band(2)
    x, y = model.band_handle_position(2, WIDTH, HEIGHT)
    # Sample 2 px past SELECTION_RING_RADIUS, where hovered/held halos must be visible.
    outside = (round(x), round(y) - int(EQGraphGeometry.SELECTION_RING_RADIUS) - 2)
    rest = _paint(model).pixelColor(*outside)
    model.set_hover(x, y, WIDTH, HEIGHT)
    hovered = _paint(model).pixelColor(*outside)
    model.mouse_press(x, y, WIDTH, HEIGHT)
    held = _paint(model).pixelColor(*outside)
    assert hovered != rest
    assert held not in (rest, hovered)


def test_grabbing_a_handle_mid_glide_stops_the_band_line_immediately(full_motion_window, qapp) -> None:
    window = _step_window(full_motion_window, qapp)
    graph, line = _graph_and_line(window)
    model = window.eq_presentation.graph_model
    # Start a glide from band 0 toward band 1, then grab band 5 while the glide is in flight.
    glide_start, glide_end = _handle_x(graph, 0), _handle_x(graph, 1)
    window.quick_bridge.stepBand(1)
    assert _wait_for_condition(
        qapp, lambda: min(glide_start, glide_end) + 1 < _line_x(line) < max(glide_start, glide_end) - 1
    ), f"band line did not enter initial glide (at {_line_x(line):.1f})"
    handle = graph.mapToScene(QPointF(*model.band_handle_position(5, graph.width(), graph.height()))).toPoint()
    QTest.mousePress(window, Qt.MouseButton.LeftButton, pos=handle)
    qapp.processEvents()
    assert model.pressed_band_index == 5
    assert abs(_line_x(line) - _handle_x(graph, 5)) <= 1
    QTest.mouseRelease(window, Qt.MouseButton.LeftButton, pos=handle)
    qapp.processEvents()
    # Future keyboard band steps still glide smoothly after the snap-and-rebind.
    start = _handle_x(graph, 5)
    end = _handle_x(graph, 4)
    window.quick_bridge.stepBand(-1)
    assert _wait_for_condition(
        qapp, lambda: min(start, end) + 1 < _line_x(line) < max(start, end) - 1
    ), f"band line did not enter glide between {start:.1f} and {end:.1f} (at {_line_x(line):.1f})"
    assert _wait_for_condition(
        qapp, lambda: abs(_line_x(line) - end) <= 1, timeout_ms=1500
    ), f"band line did not arrive at {end:.1f} (at {_line_x(line):.1f})"
