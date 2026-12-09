"""What the desktop says about motion and contrast: where it is read from, and the live refresh."""

from __future__ import annotations

import ctypes
from ctypes import wintypes
import sys
from types import SimpleNamespace
from typing import Any

import pytest
from PySide6 import QtDBus
from PySide6.QtCore import QByteArray, QUrl
from PySide6.QtDBus import QDBusMessage, QDBusVariant
from PySide6.QtQml import QQmlComponent
from PySide6.QtQuick import QQuickItem, QQuickView
from PySide6.QtTest import QTest
import shiboken6

from mic_eq.ui import quick_scene, system_preferences, theme
from mic_eq.ui.quick_scene import QML_DIR, quick_theme, refresh_theme, track_theme
from mic_eq.ui.system_preferences import (
    ANIMATIONS_KEY,
    APPEARANCE_NAMESPACE,
    CONTRAST_KEY,
    INTERFACE_NAMESPACE,
    REDUCED_MOTION_KEY,
    REFRESH_DELAY_MS,
    WM_SETTINGCHANGE,
    SystemPreferenceWatcher,
    _PortalListener,
    _SettingChangeFilter,
    clear_portal_cache,
    gtk_animations_enabled,
    linux_high_contrast,
    linux_reduced_motion,
    portal_change_concerns_us,
    portal_setting,
)


def _portal(monkeypatch, **values: Any) -> None:
    """A portal that holds ``values`` by key; any other key is unknown to it."""
    monkeypatch.setattr(system_preferences, "portal_setting", lambda _space, key: values.get(key))


def _gtk(monkeypatch, value: bool | None) -> None:
    monkeypatch.setattr(system_preferences, "gtk_animations_enabled", lambda: value)


def _qt(monkeypatch, value: bool | None) -> None:
    monkeypatch.setattr(system_preferences, "qt_high_contrast", lambda: value)


@pytest.mark.parametrize(
    ("portal", "gtk", "expected"),
    [
        (False, None, True),   # the portal says animations are off
        (True, None, False),
        (True, False, False),  # the portal outranks GTK's file
        (False, True, True),
        (None, False, True),   # no portal answer: GTK's file
        (None, True, False),
        (None, None, None),    # nothing says
        ("yes", False, True),  # a portal answer of the wrong kind is no answer
    ],
)
def test_reduced_motion_reads_the_portal_then_gtk(monkeypatch, portal, gtk, expected) -> None:
    _portal(monkeypatch, **{ANIMATIONS_KEY: portal})
    _gtk(monkeypatch, gtk)
    assert linux_reduced_motion() is expected


@pytest.mark.parametrize(
    ("portal", "qt", "expected"),
    [
        (1, False, True),    # the portal asks for more contrast
        (0, True, False),    # the portal outranks Qt's hint
        (None, True, True),  # no portal answer: Qt's hint
        (None, False, False),
        (None, None, None),
        (2, True, True),     # a value this does not know is no answer
        (True, False, False),  # nor is a boolean
    ],
)
def test_high_contrast_reads_the_portal_then_qt(monkeypatch, portal, qt, expected) -> None:
    _portal(monkeypatch, **{CONTRAST_KEY: portal})
    _qt(monkeypatch, qt)
    assert linux_high_contrast() is expected


def _linux(monkeypatch) -> None:
    monkeypatch.setattr(theme.sys, "platform", "linux")


def test_an_environment_override_outranks_everything_else_on_linux(monkeypatch) -> None:
    _linux(monkeypatch)
    monkeypatch.setattr(theme, "linux_reduced_motion", lambda: True)
    monkeypatch.setenv("AUDIOFORGE_REDUCED_MOTION", "0")
    assert theme.prefers_reduced_motion() is False
    monkeypatch.setenv("AUDIOFORGE_REDUCED_MOTION", "1")
    monkeypatch.setattr(theme, "linux_reduced_motion", lambda: False)
    assert theme.prefers_reduced_motion() is True


def test_on_linux_without_an_override_the_desktop_answers(monkeypatch) -> None:
    _linux(monkeypatch)
    monkeypatch.delenv("AUDIOFORGE_REDUCED_MOTION", raising=False)
    monkeypatch.setattr(theme, "linux_reduced_motion", lambda: True)
    monkeypatch.setattr(theme, "linux_high_contrast", lambda: True)
    assert theme.prefers_reduced_motion() is True
    assert theme.prefers_high_contrast() is True
    monkeypatch.setattr(theme, "linux_reduced_motion", lambda: None)
    monkeypatch.setattr(theme, "linux_high_contrast", lambda: None)
    assert theme.prefers_reduced_motion() is False, "a desktop that does not say is not reduced"
    assert theme.prefers_high_contrast() is False


class _Reply:
    def __init__(self, kind: QDBusMessage.MessageType, arguments=(), error: str = "") -> None:
        self._kind, self._arguments, self._error = kind, list(arguments), error

    def type(self):
        return self._kind

    def arguments(self) -> list:
        return self._arguments

    def errorName(self) -> str:
        return self._error


def _answer(*arguments) -> _Reply:
    return _Reply(QDBusMessage.MessageType.ReplyMessage, arguments)


def _error(name: str = "org.freedesktop.DBus.Error.ServiceUnknown") -> _Reply:
    return _Reply(QDBusMessage.MessageType.ErrorMessage, error=name)


def _bus(monkeypatch, *, connected: bool = True, replies=(), raises: Exception | None = None) -> list[str]:
    """A session bus that answers each call with the next of ``replies``; the methods called."""
    calls: list[str] = []
    queue = list(replies)

    class Bus:
        def isConnected(self) -> bool:
            return connected

        def call(self, message, _mode, _timeout):
            calls.append(message.member())
            if raises is not None:
                raise raises
            return queue.pop(0)

    monkeypatch.setattr(QtDBus, "QDBusConnection", SimpleNamespace(sessionBus=Bus))
    return calls


def test_the_portal_answers_with_its_value(monkeypatch) -> None:
    calls = _bus(monkeypatch, replies=[_answer(1)])
    assert portal_setting(APPEARANCE_NAMESPACE, CONTRAST_KEY) == 1
    assert calls == ["ReadOne"]


def test_an_older_portal_is_asked_with_read_and_its_double_wrapped_answer_is_unwrapped(monkeypatch) -> None:
    calls = _bus(
        monkeypatch,
        replies=[_error("org.freedesktop.DBus.Error.UnknownMethod"), _answer(QDBusVariant(QDBusVariant(False)))],
    )
    assert portal_setting(INTERFACE_NAMESPACE, ANIMATIONS_KEY) is False
    assert calls == ["ReadOne", "Read"]


@pytest.mark.parametrize(
    "bus",
    [
        {"connected": False},
        {"replies": [_error()]},
        {"replies": [_error("org.freedesktop.DBus.Error.UnknownMethod"), _error()]},
        {"replies": [_error("org.freedesktop.DBus.Error.NoReply")]},
        {"replies": [_answer()]},
        {"raises": RuntimeError("the bus went away")},
        {"raises": TypeError("the reply was not what was expected")},
    ],
)
def test_a_desktop_that_cannot_be_asked_expresses_no_preference(monkeypatch, bus) -> None:
    _bus(monkeypatch, **bus)
    assert portal_setting(APPEARANCE_NAMESPACE, CONTRAST_KEY) is None


def test_a_bus_that_cannot_be_reached_turns_nothing_on(monkeypatch) -> None:
    _linux(monkeypatch)
    _bus(monkeypatch, raises=RuntimeError("no session bus"))
    _gtk(monkeypatch, None)
    _qt(monkeypatch, None)
    monkeypatch.delenv("AUDIOFORGE_REDUCED_MOTION", raising=False)
    assert linux_reduced_motion() is None and linux_high_contrast() is None
    assert theme.prefers_reduced_motion() is False and theme.prefers_high_contrast() is False


def _settings_file(root, version: str, text: str) -> None:
    folder = root / version
    folder.mkdir(parents=True)
    (folder / "settings.ini").write_text(text, encoding="utf-8")


def test_gtks_settings_file_says_whether_animations_are_on(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    assert gtk_animations_enabled() is None
    _settings_file(tmp_path, "gtk-3.0", "[Settings]\ngtk-enable-animations=true\n")
    assert gtk_animations_enabled() is True
    _settings_file(tmp_path, "gtk-4.0", "[Settings]\ngtk-enable-animations=false\n")
    assert gtk_animations_enabled() is False, "GTK 4's file outranks GTK 3's"


@pytest.mark.parametrize("text", ["", "[Settings]\ngtk-theme-name=Adwaita\n", "not an ini file", "[Settings\nbroken"])
def test_a_gtk_file_that_does_not_say_is_no_answer(monkeypatch, tmp_path, text) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    _settings_file(tmp_path, "gtk-4.0", text)
    assert gtk_animations_enabled() is None


def test_only_the_settings_read_here_count_as_a_portal_change() -> None:
    assert portal_change_concerns_us([APPEARANCE_NAMESPACE, CONTRAST_KEY, 1])
    assert portal_change_concerns_us([APPEARANCE_NAMESPACE, REDUCED_MOTION_KEY, 1])
    assert portal_change_concerns_us([INTERFACE_NAMESPACE, ANIMATIONS_KEY, False])
    assert not portal_change_concerns_us([APPEARANCE_NAMESPACE, "color-scheme", 1])
    assert not portal_change_concerns_us([INTERFACE_NAMESPACE, "font-name", "Cantarell 11"])
    assert portal_change_concerns_us([]), "a signal that cannot be told apart is treated as ours"


def test_xdg_appearance_reduced_motion_outranks_gnome_and_gtk(monkeypatch) -> None:
    _portal(monkeypatch, **{REDUCED_MOTION_KEY: 1, ANIMATIONS_KEY: True})
    _gtk(monkeypatch, True)
    assert linux_reduced_motion() is True
    _portal(monkeypatch, **{REDUCED_MOTION_KEY: 0, ANIMATIONS_KEY: False})
    _gtk(monkeypatch, False)
    assert linux_reduced_motion() is False


def test_portal_cache_avoids_repeat_dbus_calls_until_setting_changed(qapp, monkeypatch) -> None:
    _linux(monkeypatch)
    monkeypatch.setattr(system_preferences.sys, "platform", "linux")
    connected_bus = SimpleNamespace(
        isConnected=lambda: True,
        connect=lambda *_args: True,
        disconnect=lambda *_args: True,
    )
    monkeypatch.setattr(QtDBus, "QDBusConnection", SimpleNamespace(sessionBus=lambda: connected_bus))
    calls: list[tuple[str, str]] = []
    values = {(APPEARANCE_NAMESPACE, CONTRAST_KEY): 0}

    def fake_portal(ns: str, key: str):
        calls.append((ns, key))
        return values.get((ns, key))

    monkeypatch.setattr(system_preferences, "portal_setting", fake_portal)
    clear_portal_cache()
    watcher = SystemPreferenceWatcher(lambda: None)
    try:
        assert linux_high_contrast() is False
        assert linux_high_contrast() is False
        assert calls == [(APPEARANCE_NAMESPACE, CONTRAST_KEY)]
        # A matching SettingChanged clears the cache so the next read queries the portal again.
        values[(APPEARANCE_NAMESPACE, CONTRAST_KEY)] = 1
        assert watcher._portal is not None
        watcher._portal.on_setting_changed(SimpleNamespace(arguments=lambda: [APPEARANCE_NAMESPACE, CONTRAST_KEY, 1]))
        assert linux_high_contrast() is True
        assert len(calls) == 2
    finally:
        watcher.stop()


def test_a_portal_signal_for_a_setting_read_here_is_passed_on(qapp) -> None:
    listener = _PortalListener()
    heard: list[bool] = []
    listener.changed.connect(lambda: heard.append(True))
    listener.on_setting_changed(SimpleNamespace(arguments=lambda: [INTERFACE_NAMESPACE, "font-name", "x"]))
    assert heard == []
    listener.on_setting_changed(SimpleNamespace(arguments=lambda: [INTERFACE_NAMESPACE, ANIMATIONS_KEY, False]))
    assert heard == [True]


def test_a_burst_of_changes_refreshes_once_after_a_short_wait(qapp) -> None:
    calls: list[bool] = []
    watcher = SystemPreferenceWatcher(lambda: calls.append(True))
    try:
        for _ in range(4):
            watcher.schedule()
        assert calls == []
        QTest.qWait(REFRESH_DELAY_MS * 3)
        assert calls == [True]
    finally:
        watcher.stop()


def test_a_stopped_watcher_drops_a_refresh_that_was_waiting(qapp) -> None:
    calls: list[bool] = []
    watcher = SystemPreferenceWatcher(lambda: calls.append(True))
    watcher.schedule()
    watcher.stop()
    QTest.qWait(REFRESH_DELAY_MS * 3)
    assert calls == []


@pytest.mark.skipif(sys.platform != "win32", reason="WM_SETTINGCHANGE is a Windows message")
def test_windows_tells_the_watcher_when_its_settings_change_and_not_otherwise(qapp) -> None:
    heard: list[bool] = []
    native = _SettingChangeFilter(lambda: heard.append(True))
    message = wintypes.MSG()
    for kind, expected in ((0x000F, []), (WM_SETTINGCHANGE, [True])):  # WM_PAINT, then WM_SETTINGCHANGE
        heard.clear()
        message.message = kind
        handled, _ = native.nativeEventFilter(b"windows_generic_MSG", ctypes.addressof(message))
        assert handled is False, "the message goes on to Qt"
        assert heard == expected
    heard.clear()
    native.nativeEventFilter(b"xcb_generic_event_t", 0)
    assert heard == []


FLAGS = (
    "property bool motion: Look.reducedMotion\n"
    "property bool transparency: Look.t.reducedTransparency\n"
    "property bool contrast: Look.t.highContrast\n"
)


def _mount(qapp):
    view = QQuickView()
    view.rootContext().setContextProperty("theme", quick_theme())
    track_theme(view.rootContext())
    component = QQmlComponent(view.engine())
    source = f"import QtQuick\nItem {{\n{FLAGS}}}\n"
    component.setData(QByteArray(source.encode()), QUrl.fromLocalFile(str(QML_DIR / "Probe.qml")))
    root = component.create(view.rootContext())
    assert isinstance(root, QQuickItem), [error.toString() for error in component.errors()]
    vars(view)["keep"] = (component, root)
    return view, root


def _flags(root) -> tuple[bool, bool, bool]:
    return root.property("motion"), root.property("transparency"), root.property("contrast")


def test_a_change_of_the_desktops_preferences_reaches_a_running_scene(qapp, monkeypatch) -> None:
    for name in ("AUDIOFORGE_REDUCED_MOTION", "AUDIOFORGE_REDUCED_TRANSPARENCY"):
        monkeypatch.setenv(name, "0")
    monkeypatch.setattr(quick_scene, "_theme_contexts", [])
    monkeypatch.setattr(quick_scene, "SYSTEM_CONTRAST_COLORS", None)
    monkeypatch.setattr(quick_scene, "prefers_high_contrast", lambda: False)
    view, root = _mount(qapp)
    try:
        assert _flags(root) == (False, False, False)
        assert refresh_theme() is False, "nothing changed, nothing is pushed"

        monkeypatch.setenv("AUDIOFORGE_REDUCED_MOTION", "1")
        assert refresh_theme() is True
        assert _flags(root) == (True, False, False)

        monkeypatch.setenv("AUDIOFORGE_REDUCED_TRANSPARENCY", "1")
        monkeypatch.setattr(quick_scene, "prefers_high_contrast", lambda: True)
        assert refresh_theme() is True
        assert _flags(root) == (True, True, True)

        monkeypatch.setenv("AUDIOFORGE_REDUCED_MOTION", "0")
        monkeypatch.setenv("AUDIOFORGE_REDUCED_TRANSPARENCY", "0")
        monkeypatch.setattr(quick_scene, "prefers_high_contrast", lambda: False)
        assert refresh_theme() is True
        assert _flags(root) == (False, False, False)
    finally:
        view.close()


def test_a_scene_that_is_gone_is_dropped_from_the_refresh(qapp, monkeypatch) -> None:
    monkeypatch.setenv("AUDIOFORGE_REDUCED_MOTION", "0")
    view, _root = _mount(qapp)
    context = view.rootContext()
    assert context in quick_scene._theme_contexts
    del _root
    view.deleteLater()
    del view, context
    qapp.sendPostedEvents(None, 0)
    monkeypatch.setenv("AUDIOFORGE_REDUCED_MOTION", "1")
    refresh_theme()  # must not touch the freed context
    assert all(shiboken6.isValid(known) for known in quick_scene._theme_contexts)


def test_the_watcher_refreshes_the_scene_when_the_desktop_changes(qapp, monkeypatch) -> None:
    monkeypatch.setenv("AUDIOFORGE_REDUCED_MOTION", "0")
    view, root = _mount(qapp)
    watcher = SystemPreferenceWatcher(refresh_theme)
    try:
        assert root.property("motion") is False
        monkeypatch.setenv("AUDIOFORGE_REDUCED_MOTION", "1")
        watcher.schedule()
        QTest.qWait(REFRESH_DELAY_MS * 3)
        assert root.property("motion") is True
    finally:
        watcher.stop()
        view.close()
