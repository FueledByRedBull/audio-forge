"""Type: tracking and line height by size, applied by the shared text components; the faces chosen."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from PySide6.QtCore import QByteArray, QUrl
from PySide6.QtGui import QFontDatabase
from PySide6.QtQml import QQmlComponent
from PySide6.QtQuick import QQuickItem, QQuickView
from PySide6.QtTest import QTest

from mic_eq.ui import theme
from mic_eq.ui.quick_scene import QML_DIR, quick_theme
from mic_eq.ui.theme import (
    DISPLAY_FONT_FAMILY,
    TYPE_LEADING,
    TYPE_SCALE_PX,
    TYPE_TRACKING_EM,
    UI_FONT_FAMILIES,
    display_font_family,
    ui_font_families,
)

LONG = "Audio stream is healthy. Confirm the microphone signal in your destination app, then carry on."


def _mount(qapp, body: str, *, tokens: dict | None = None):
    """``body`` as the content of a 200 px wide Item, in a shown window; the view and the item."""
    view = QQuickView()
    view.rootContext().setContextProperty("theme", {**quick_theme(), **(tokens or {})})
    component = QQmlComponent(view.engine())
    source = f"import QtQuick\nItem {{\n width: 200; height: 300\n{body}\n}}\n"
    component.setData(QByteArray(source.encode()), QUrl.fromLocalFile(str(QML_DIR / "Probe.qml")))
    root = component.create(view.rootContext())
    assert isinstance(root, QQuickItem), [error.toString() for error in component.errors()]
    root.setParentItem(view.contentItem())
    vars(view)["keep"] = (component, root)
    view.resize(200, 300)
    view.show()
    qapp.processEvents()
    QTest.qWaitForWindowExposed(view)
    return view, root


def _spacing(item) -> float:
    return item.property("font").letterSpacing()


def _near(value: float):
    """A font stores its spacing in sixty-fourths of a pixel."""
    return pytest.approx(value, abs=0.05)


def _pitch(item) -> float:
    """The distance from one line of wrapped text to the next."""
    return item.property("implicitHeight") / item.property("lineCount")


def test_the_tracking_follows_the_brief_by_size() -> None:
    assert TYPE_TRACKING_EM["display"] == pytest.approx(-0.02)
    assert TYPE_TRACKING_EM["title"] == pytest.approx(-0.01)
    assert TYPE_TRACKING_EM["body"] == 0
    assert 0.01 <= TYPE_TRACKING_EM["caption"] <= 0.02
    assert set(TYPE_TRACKING_EM) >= set(TYPE_SCALE_PX), "every size tier has a tracking"


def test_the_line_heights_follow_the_brief() -> None:
    assert 1.4 <= TYPE_LEADING["body"] <= 1.45
    assert 1.1 <= TYPE_LEADING["heading"] <= 1.15


def test_the_scene_reads_a_tracking_in_pixels_from_the_size_tier(qapp) -> None:
    view, root = _mount(
        qapp,
        "property real display: Look.tracking(Look.fsDisplay)\n"
        "property real title: Look.tracking(Look.fsTitle)\n"
        "property real body: Look.tracking(Look.fsBody)\n"
        "property real caption: Look.tracking(Look.fsCaption)\n"
        "property real between: Look.tracking(Look.fsTitle + 1)\n"
        "property real leadBody: Look.leading(Look.fsBody)\n"
        "property real leadHeading: Look.leading(Look.fsHeading)\n",
    )
    try:
        scale = TYPE_SCALE_PX
        assert root.property("display") == pytest.approx(scale["display"] * -0.02)
        assert root.property("title") == pytest.approx(scale["title"] * -0.01)
        assert root.property("body") == 0
        assert root.property("caption") == pytest.approx(scale["caption"] * TYPE_TRACKING_EM["caption"])
        assert root.property("between") == pytest.approx((scale["title"] + 1) * -0.01), "a size takes the tier below it"
        assert root.property("leadBody") == TYPE_LEADING["body"]
        assert root.property("leadHeading") == TYPE_LEADING["heading"]
    finally:
        view.close()


def test_the_shared_text_components_are_tracked_by_their_size(qapp) -> None:
    view, root = _mount(
        qapp,
        "MutedText { objectName: 'muted'; text: 'a' }\n"
        "MutedText { objectName: 'caption'; text: 'a'; font.pixelSize: Look.fsCaption }\n"
        "BodyText { objectName: 'body'; text: 'a' }\n"
        "SectionLabel { objectName: 'section'; text: 'a' }\n"
        "Heading { objectName: 'heading'; text: 'a' }\n"
        "Heading { objectName: 'display'; text: 'a'; font.pixelSize: Look.fsDisplay }\n",
    )
    try:
        items = {child.objectName(): child for child in root.childItems()}
        px = TYPE_SCALE_PX
        assert _spacing(items["muted"]) == 0
        assert _spacing(items["body"]) == 0
        assert _spacing(items["section"]) == 0
        assert _spacing(items["caption"]) == _near(px["caption"] * TYPE_TRACKING_EM["caption"])
        assert _spacing(items["heading"]) == _near(px["title"] * TYPE_TRACKING_EM["title"])
        assert _spacing(items["display"]) == _near(px["display"] * TYPE_TRACKING_EM["display"])
    finally:
        view.close()


def test_a_titles_spacing_scales_with_its_size(qapp) -> None:
    view, root = _mount(
        qapp,
        "Title { objectName: 'small'; text: 'Level' ; font.pixelSize: 12 }\n"
        "Title { objectName: 'large'; text: 'Level'; font.pixelSize: 24 }\n"
        "Title { objectName: 'plain'; text: 'Level' }\n",
    )
    try:
        items = {child.objectName(): child for child in root.childItems()}
        caps = TYPE_TRACKING_EM["caps"]
        assert _spacing(items["small"]) == _near(12 * caps)
        assert _spacing(items["large"]) == _near(24 * caps)
        assert _spacing(items["large"]) == _near(2 * _spacing(items["small"]))
        assert _spacing(items["plain"]) == _near(TYPE_SCALE_PX["body"] * caps)
        assert _spacing(items["plain"]) != 1.1, "the hard-coded spacing is gone"
    finally:
        view.close()


def test_a_size_that_changes_while_running_is_tracked_again(qapp) -> None:
    view, root = _mount(qapp, "Title { objectName: 'title'; text: 'Level'; font.pixelSize: 12 }")
    try:
        title = root.childItems()[0]
        title.setProperty("font", _with_pixel_size(title.property("font"), 20))
        qapp.processEvents()
        assert _spacing(title) == _near(20 * TYPE_TRACKING_EM["caps"])
    finally:
        view.close()


def _with_pixel_size(font, size: int):
    font.setPixelSize(size)
    return font


def test_running_text_that_wraps_takes_the_open_line_and_one_line_keeps_its_own(qapp) -> None:
    view, root = _mount(
        qapp,
        "BodyText { objectName: 'wrapped'; width: 120; text: '%s' }\n"
        "MutedText { objectName: 'mutedWrapped'; width: 120; wrapMode: Text.Wrap; text: '%s' }\n"
        "MutedText { objectName: 'mutedOne'; text: 'Ready' }\n" % (LONG, LONG),
    )
    try:
        items = {child.objectName(): child for child in root.childItems()}
        body = TYPE_SCALE_PX["body"] * TYPE_LEADING["body"]
        assert items["wrapped"].property("lineCount") > 1
        assert _pitch(items["wrapped"]) == pytest.approx(body, abs=0.5)
        assert items["mutedWrapped"].property("lineCount") > 1
        assert _pitch(items["mutedWrapped"]) == pytest.approx(body, abs=0.5)
        assert items["mutedOne"].property("lineHeight") == 1, "one line of a label keeps its own height"
    finally:
        view.close()


def test_a_heading_that_wraps_sets_a_tight_line_and_one_that_does_not_keeps_its_own(qapp) -> None:
    view, root = _mount(
        qapp,
        "Heading { objectName: 'wrapped'; width: 120; wrapMode: Text.Wrap; text: '%s' }\n"
        "Heading { objectName: 'single'; text: 'Level' }\n" % LONG,
    )
    try:
        items = {child.objectName(): child for child in root.childItems()}
        wrapped = items["wrapped"]
        lines = wrapped.property("lineCount")
        assert lines > 1
        assert _pitch(wrapped) == pytest.approx(TYPE_SCALE_PX["title"] * TYPE_LEADING["heading"], abs=0.5)
        assert items["single"].property("lineHeight") == 1
    finally:
        view.close()


class _Fonts:
    """QFontDatabase with a given desktop font and installed families."""

    SystemFont = QFontDatabase.SystemFont

    def __init__(self, general: str, installed: list[str]) -> None:
        self._general, self._installed = general, installed

    def systemFont(self, _kind):
        return SimpleNamespace(family=lambda: self._general)

    def families(self) -> list[str]:
        return self._installed


def _on(monkeypatch, platform: str, general: str = "Cantarell", installed: tuple[str, ...] = ()) -> None:
    monkeypatch.setattr(theme.sys, "platform", platform)
    monkeypatch.setattr(theme, "QFontDatabase", _Fonts(general, list(installed)))


def test_on_linux_the_app_font_is_the_desktops_own(monkeypatch) -> None:
    _on(monkeypatch, "linux", general="Cantarell")
    assert ui_font_families() == ("Cantarell",)


def test_on_linux_a_desktop_that_names_no_font_leaves_the_default_families(monkeypatch) -> None:
    _on(monkeypatch, "linux", general="")
    assert ui_font_families() == UI_FONT_FAMILIES


def test_on_windows_the_app_font_stays_segoe_ui_whatever_is_installed(monkeypatch) -> None:
    _on(monkeypatch, "win32", general="Something Else", installed=(DISPLAY_FONT_FAMILY,))
    assert ui_font_families() == UI_FONT_FAMILIES


def test_on_windows_titles_take_the_display_face_where_it_is_installed(monkeypatch) -> None:
    _on(monkeypatch, "win32", installed=("Segoe UI", DISPLAY_FONT_FAMILY))
    assert display_font_family() == DISPLAY_FONT_FAMILY == "Segoe UI Variable Display"


def test_on_windows_without_the_display_face_titles_keep_the_app_font(monkeypatch) -> None:
    _on(monkeypatch, "win32", installed=("Segoe UI", "Arial"))
    assert display_font_family() == ""


def test_off_windows_titles_keep_the_app_font_even_if_the_display_face_is_installed(monkeypatch) -> None:
    _on(monkeypatch, "linux", installed=(DISPLAY_FONT_FAMILY,))
    assert display_font_family() == ""


@pytest.mark.parametrize(("display", "expected"), [("Segoe UI Variable Display", "Segoe UI Variable Display"), ("", None)])
def test_display_text_is_set_in_the_display_face_and_other_text_is_not(qapp, display, expected) -> None:
    view, root = _mount(
        qapp,
        "Heading { objectName: 'title'; text: 'Level' }\n"
        "Heading { objectName: 'small'; text: 'Level'; font.pixelSize: Look.fsBody }\n"
        "MutedText { objectName: 'body'; text: 'Level' }\n"
        "property string family: Look.displayFamily\n",
        tokens={"displayFont": display},
    )
    try:
        items = {child.objectName(): child for child in root.childItems()}
        app_family = root.property("family") if not display else None
        def face(name):
            return items[name].property("font").family()
        if expected:
            assert root.property("family") == expected
            assert face("title") == expected
            assert face("small") != expected, "only the title and display sizes take the display face"
            assert face("body") != expected
        else:
            assert face("title") == app_family and face("title") == face("body")
    finally:
        view.close()
