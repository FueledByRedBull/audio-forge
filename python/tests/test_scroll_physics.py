"""Scroll physics: overshoot at the ends, scrolls from code that glide and give way, and edge fades."""
# pyright: reportMissingImports=false
# (the sibling test modules are found by pytest at run time)

from __future__ import annotations

from typing import Any

import pytest
from PySide6.QtCore import QByteArray, QObject, QPoint, QPointF, Qt, QUrl
from PySide6.QtGui import QGuiApplication, QWheelEvent
from PySide6.QtQml import QQmlComponent, QQmlEngine, QQmlExpression
from PySide6.QtQuick import QQuickItem, QQuickView
from PySide6.QtTest import QTest

from mic_eq.ui.quick_scene import QML_DIR, quick_theme, refresh_theme
from test_quick_command_palette import _scene, _show
from test_quick_shell import _wait_until
from test_quick_shell import quick_window  # noqa: F401  (a fixture)

GLIDE_MS = 200


def _mount(qapp, monkeypatch, *, motion: bool = True, transparency: bool = True) -> tuple[QQuickView, Any]:
    """A 200 x 100 ScrollArea over 600 px of content, in a shown window."""
    monkeypatch.setenv("AUDIOFORGE_REDUCED_MOTION", "0" if motion else "1")
    monkeypatch.setenv("AUDIOFORGE_REDUCED_TRANSPARENCY", "0" if transparency else "1")
    view = QQuickView()
    view.rootContext().setContextProperty("theme", quick_theme())
    component = QQmlComponent(view.engine())
    source = (
        "import QtQuick\n"
        "ScrollArea { objectName: 'area'; width: 200; height: 100; contentWidth: 200; contentHeight: 600\n"
        "  Rectangle { width: 200; height: 600; color: 'transparent' } }\n"
    )
    component.setData(QByteArray(source.encode()), QUrl.fromLocalFile(str(QML_DIR / "Probe.qml")))
    area = component.create(view.rootContext())
    assert isinstance(area, QQuickItem), [error.toString() for error in component.errors()]
    area.setParentItem(view.contentItem())
    vars(view)["keep"] = (component, area)
    view.resize(200, 100)
    view.show()
    qapp.processEvents()
    QTest.qWaitForWindowExposed(view)
    return view, area


def _wheel(view, area, delta: int) -> None:
    centre = QPointF(100, 50)
    event = QWheelEvent(
        centre, view.mapToGlobal(centre), QPoint(0, 0), QPoint(0, delta),
        Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier, Qt.ScrollPhase.NoScrollPhase, False,
    )
    QGuiApplication.sendEvent(view, event)


def _overshoots(view) -> bool:
    """Whether a Flickable both stretches past its ends under a drag and springs back from a flick."""
    expression = QQmlExpression(
        QQmlEngine.contextForObject(view), view, "boundsBehavior === Flickable.DragAndOvershootBounds"
    )
    value, undefined = expression.evaluate()
    assert not undefined
    return bool(value)


@pytest.fixture
def full_motion_window(request, monkeypatch):
    # CI runners and desktop settings can report animations off; glide and overshoot tests need full motion.
    monkeypatch.setenv("AUDIOFORGE_REDUCED_MOTION", "0")
    return request.getfixturevalue("quick_window")


def test_the_page_and_the_palette_list_stretch_past_their_ends(qapp, monkeypatch, full_motion_window) -> None:
    view, area = _mount(qapp, monkeypatch)
    try:
        assert _overshoots(area)
    finally:
        view.close()
    _show(full_motion_window, qapp)
    assert _overshoots(_scene(full_motion_window, "paletteList"))


def test_a_scroll_from_code_glides_to_its_place_in_an_ease_out(qapp, monkeypatch) -> None:
    view, area = _mount(qapp, monkeypatch)
    try:
        area.scrollTo(300)
        assert area.property("gliding") is True
        assert area.property("contentY") < 300, "it has not jumped"
        QTest.qWait(GLIDE_MS // 4)
        quarter = area.property("contentY")
        assert 0 < quarter < 300
        assert quarter > 300 / 4, "an ease-out is past a linear glide early on"
        assert _wait_until(lambda: not area.property("gliding"), 2 * GLIDE_MS + 500)
        assert area.property("contentY") == 300
    finally:
        view.close()


def test_a_scroll_from_code_is_instant_under_reduced_motion(qapp, monkeypatch) -> None:
    view, area = _mount(qapp, monkeypatch, motion=False)
    try:
        area.scrollTo(300)
        assert area.property("contentY") == 300
        assert area.property("gliding") is False
    finally:
        view.close()


def test_a_new_target_takes_over_from_where_the_page_is_with_nothing_queued(qapp, monkeypatch) -> None:
    view, area = _mount(qapp, monkeypatch)
    try:
        area.scrollTo(300)
        QTest.qWait(GLIDE_MS // 2)
        between = area.property("contentY")
        assert 0 < between < 300
        area.scrollTo(50)
        assert _wait_until(lambda: not area.property("gliding"), 2 * GLIDE_MS + 500)
        assert area.property("contentY") == 50, "the first target is dropped, not visited after"
    finally:
        view.close()


def test_a_wheel_turn_ends_a_glide_where_it_is(qapp, monkeypatch) -> None:
    view, area = _mount(qapp, monkeypatch)
    try:
        area.scrollTo(300)
        QTest.qWait(GLIDE_MS // 2)
        before = area.property("contentY")
        _wheel(view, area, 120)  # up, against the glide
        assert area.property("gliding") is False
        QTest.qWait(2 * GLIDE_MS)
        assert area.property("contentY") < before, "the glide did not carry on to its old target"
    finally:
        view.close()


def test_the_scroll_bar_taking_hold_ends_a_glide(qapp, monkeypatch) -> None:
    view, area = _mount(qapp, monkeypatch)
    try:
        area.scrollTo(300)
        QTest.qWait(GLIDE_MS // 2)
        QTest.mousePress(view, Qt.MouseButton.LeftButton, pos=QPoint(197, 50))
        try:
            assert area.property("gliding") is False
        finally:
            QTest.mouseRelease(view, Qt.MouseButton.LeftButton, pos=QPoint(197, 50))
    finally:
        view.close()


def test_the_palette_list_glides_to_the_selected_row_and_jumps_once_motion_is_reduced(
    qapp, monkeypatch, full_motion_window
) -> None:
    _show(full_motion_window, qapp)
    palette = full_motion_window.quick_bridge.model["palette"]
    palette.show_palette()
    qapp.processEvents()
    listing = _scene(full_motion_window, "paletteList")
    end = listing.property("contentHeight") - listing.height()
    assert end > 0, "there are more rows than fit"

    palette.select(len(palette.rows) - 1)
    qapp.processEvents()
    assert listing.property("contentY") < end, "it is on its way, not there"
    assert _wait_until(lambda: listing.property("contentY") == end)

    # The desktop turns animations off while the app runs: the next move is a jump.
    monkeypatch.setenv("AUDIOFORGE_REDUCED_MOTION", "1")
    assert refresh_theme()
    palette.select(0)
    qapp.processEvents()
    assert listing.property("contentY") == 0


def _find(area, name: str) -> Any:
    return area.findChild(QObject, name)


def _fade(edge):
    """The edge's gradient and its hairline, which one of the two is shown."""
    fade, hairline = edge.childItems()
    return fade.isVisible(), hairline.isVisible()


@pytest.mark.parametrize("name", ["topEdge", "bottomEdge"])
def test_an_edge_shows_only_while_the_content_is_scrolled_past_it(qapp, monkeypatch, name) -> None:
    view, area = _mount(qapp, monkeypatch, motion=False)
    try:
        top, bottom = _find(area, "topEdge"), _find(area, "bottomEdge")
        assert not top.isVisible() and bottom.isVisible(), "at the top only the bottom edge has content past it"
        area.scrollTo(300)
        qapp.processEvents()
        assert top.isVisible() and bottom.isVisible()
        area.scrollTo(area.property("maxY"))
        qapp.processEvents()
        assert top.isVisible() and not bottom.isVisible()
        assert (top if name == "topEdge" else bottom).property("height") == area.property("edgeFade")
        area.scrollTo(area.property("edgeFade") / 2)
        qapp.processEvents()
        assert 0 < top.property("shade") < 1, "it fades in over the first pixels"
    finally:
        view.close()


def test_an_edge_does_not_take_input_or_cover_a_control_scrolled_to(qapp, monkeypatch) -> None:
    view, area = _mount(qapp, monkeypatch, motion=False)
    try:
        bottom = _find(area, "bottomEdge")
        assert not bottom.acceptedMouseButtons() & Qt.MouseButton.LeftButton
        assert bottom.property("enabled") is True and not bottom.activeFocusOnTab()
        assert area.property("focusMargin") > area.property("edgeFade"), "a followed control keeps clear of the fade"
    finally:
        view.close()


def test_a_fade_is_a_gradient_and_reduced_transparency_gives_a_hairline_instead(qapp, monkeypatch) -> None:
    view, area = _mount(qapp, monkeypatch, motion=False)
    try:
        area.scrollTo(300)
        qapp.processEvents()
        assert _fade(_find(area, "topEdge")) == (True, False)
    finally:
        view.close()
    view, area = _mount(qapp, monkeypatch, motion=False, transparency=False)
    try:
        area.scrollTo(300)
        qapp.processEvents()
        assert _fade(_find(area, "topEdge")) == (False, True)
        assert _fade(_find(area, "bottomEdge")) == (False, True)
        area.scrollTo(0)
        qapp.processEvents()
        assert not _find(area, "topEdge").isVisible(), "no divider where nothing is scrolled past"
    finally:
        view.close()


def test_the_inspector_pages_fade_into_the_panel_and_leave_dividing_to_their_hairlines(
    qapp, monkeypatch, quick_window  # noqa: F811
) -> None:
    _show(quick_window, qapp)
    panel = _scene(quick_window, "inspector")
    assert panel is not None
    pages = [item for item in _items(panel) if item.property("edgeDividers") is not None]
    assert pages, "the panel's pages are scroll areas"
    assert all(page.property("edgeDividers") is False for page in pages)


def _items(item):
    yield item
    for child in item.childItems():
        yield from _items(child)


def test_reduced_motion_disables_overshoot_and_finishes_active_glide(qapp, monkeypatch) -> None:
    view, area = _mount(qapp, monkeypatch, motion=False)
    try:
        assert not _overshoots(area)
    finally:
        view.close()

    # Turning reduced motion on mid-glide snaps to the target instead of continuing to glide.
    from mic_eq.ui.quick_scene import track_theme

    view, area = _mount(qapp, monkeypatch, motion=True)
    track_theme(view.rootContext())
    try:
        area.scrollTo(300)
        assert area.property("gliding") is True
        monkeypatch.setenv("AUDIOFORGE_REDUCED_MOTION", "1")
        assert refresh_theme()
        qapp.processEvents()
        assert area.property("gliding") is False
        assert area.property("contentY") == 300
        assert not _overshoots(area)
    finally:
        view.close()


def test_a_wheel_turn_against_the_top_boundary_still_cancels_a_downward_glide(qapp, monkeypatch) -> None:
    view, area = _mount(qapp, monkeypatch)
    try:
        assert area.property("contentY") == 0
        area.scrollTo(300)
        assert area.property("gliding") is True
        _wheel(view, area, 120)  # up against the top boundary
        assert area.property("gliding") is False
        QTest.qWait(2 * GLIDE_MS)
        assert area.property("contentY") == 0
    finally:
        view.close()
