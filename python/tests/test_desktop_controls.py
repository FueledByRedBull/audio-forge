"""Focused checks for the optional desktop controls."""

from __future__ import annotations

import sys
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest
from PySide6.QtCore import QRect, QSize, Qt, QUrl
from PySide6.QtGui import QColor, QDesktopServices, QIcon, QPixmap, QWindow

from mic_eq.ui import dialogs
from mic_eq.ui.desktop_integration import (
    MOD_ALT,
    MOD_CONTROL,
    MOD_SHIFT,
    parse_global_hotkey,
)
from mic_eq.ui.main_window import MainWindow
from mic_eq.ui.noise_suppression_state import NoiseSuppressionState
from mic_eq.ui.processing_mode_state import ProcessingModeState
from mic_eq.ui import desktop_integration
from mic_eq.ui.theme import PALETTE, muted_icon
from engine_fakes import fake_session

_WIN32_HOTKEY = pytest.mark.skipif(sys.platform != "win32", reason="Win32 RegisterHotKey backend")


class _ModeCombo:
    def __init__(self) -> None:
        self._mode = "normal"
        self._blocked = False

    def currentData(self) -> str:
        return self._mode

    def currentIndex(self) -> int:
        return {"normal": 0, "bypass": 1, "raw": 2}[self._mode]

    def findData(self, mode: str) -> int:
        return {"normal": 0, "bypass": 1, "raw": 2}.get(mode, -1)

    def blockSignals(self, blocked: bool) -> None:
        self._blocked = blocked

    def setCurrentIndex(self, index: int) -> None:
        self._mode = ("normal", "bypass", "raw")[index]


class _Processor:
    def __init__(self) -> None:
        self.bypass: bool | None = None
        self.raw: bool | None = None

    def set_bypass(self, enabled: bool) -> None:
        self.bypass = enabled

    def set_raw_monitor_enabled(self, enabled: bool) -> None:
        self.raw = enabled


@pytest.mark.parametrize(
    ("shortcut", "modifiers", "key"),
    (
        ("Ctrl+Alt+M", MOD_CONTROL | MOD_ALT, ord("M")),
        ("Shift+F12", MOD_SHIFT, 0x7B),
        ("Control+Space", MOD_CONTROL, 0x20),
    ),
)
def test_parse_global_hotkey(shortcut: str, modifiers: int, key: int) -> None:
    assert parse_global_hotkey(shortcut) == (modifiers, key)


def test_parse_global_hotkey_rejects_ambiguous_shortcut() -> None:
    with pytest.raises(ValueError, match="modifier"):
        parse_global_hotkey("M")
    with pytest.raises(ValueError, match="function key"):
        parse_global_hotkey("Ctrl+F25")


def test_processing_mode_updates_both_native_flags() -> None:
    owner: Any = MainWindow.__new__(MainWindow)
    owner.processing_mode_choice = _ModeCombo()
    owner.processor = _Processor()
    owner.status_message = SimpleNamespace(showMessage=lambda *_args: None)
    owner._update_session_summary = lambda: None
    owner.processing_mode_state = ProcessingModeState(
        owner.processor,
        owner.processing_mode_choice,
        hold_mute=lambda _muted: None,
        show_status=lambda *_args: None,
        on_changed=owner._update_session_summary,
    )

    MainWindow._set_processing_mode(owner, "bypass")
    assert owner._processing_mode() == "bypass"
    assert owner.processor.bypass is True
    assert owner.processor.raw is False

    MainWindow._set_processing_mode(owner, "raw")
    assert owner._processing_mode() == "raw"
    assert owner.processor.bypass is False
    assert owner.processor.raw is True

    MainWindow._set_processing_mode(owner, "invalid")
    assert owner._processing_mode() == "normal"
    assert owner.processor.bypass is False
    assert owner.processor.raw is False


def test_tray_close_keeps_audio_running_until_explicit_quit() -> None:
    owner: Any = SimpleNamespace(
        _quitting=False, _quit_dont_ask=False,
        _tray_icon=SimpleNamespace(isVisible=lambda: True, hide=Mock(), showMessage=Mock()),
        _close_to_tray_action=SimpleNamespace(isChecked=lambda: True), hide=Mock(),
        status_message=Mock(), _unregister_mute_hotkey=Mock(), config=SimpleNamespace(),
        _normal_geometry=QRect(0, 0, 1280, 850), windowState=lambda: Qt.WindowState.WindowNoState,
        _save_ui_state=lambda: True, processor=Mock(),
        configuration=SimpleNamespace(confirm_discard=lambda: True), _engine=Mock(),
    )
    owner.engine_session = fake_session(owner.processor)
    owner.handle_close = lambda event: MainWindow.handle_close(owner, event)
    owner._hide_to_tray = lambda: MainWindow._hide_to_tray(owner)
    owner._shutdown = lambda: MainWindow._shutdown(owner)
    owner._save_on_shutdown = lambda: MainWindow._save_on_shutdown(owner)
    owner._quit_after_close = Mock()
    event = Mock()
    MainWindow.closeEvent(owner, event)
    owner.hide.assert_called_once()
    owner.processor.stop.assert_not_called()
    owner._tray_icon.showMessage.assert_called_once()
    event.ignore.assert_called_once()
    owner._quitting = True
    MainWindow.closeEvent(owner, event)
    owner.processor.stop.assert_called_once()
    owner._unregister_mute_hotkey.assert_called_once()
    event.accept.assert_called_once()


@_WIN32_HOTKEY
def test_hotkey_registration_is_idempotent_and_released(qapp, monkeypatch):
    register = Mock()
    unregister = Mock(return_value=True)
    monkeypatch.setattr(desktop_integration, "_register_hotkey", register)
    monkeypatch.setattr(desktop_integration, "_unregister_hotkey", unregister)
    hotkey = desktop_integration.GlobalMuteHotkey("Ctrl+Alt+M", lambda: None)
    try:
        assert hotkey.register() == (True, None)
        assert hotkey.register() == (True, None)
        register.assert_called_once()
        assert register.call_args.args[1] & desktop_integration.MOD_NOREPEAT
    finally:
        hotkey.unregister()
    hotkey.unregister()
    unregister.assert_called_once()
    assert not hotkey.registered


@_WIN32_HOTKEY
def test_failed_hotkey_registration_reports_the_error_of_the_failing_call(qapp, monkeypatch):
    def refuse(*_args):
        raise OSError(1409, "Hot key is already registered")

    monkeypatch.setattr(desktop_integration, "_register_hotkey", refuse)

    registered, error = desktop_integration.GlobalMuteHotkey("Ctrl+Alt+M", lambda: None).register()

    assert not registered
    assert error is not None and "1409" in error


@_WIN32_HOTKEY
def test_native_register_hotkey_keeps_the_os_error_code():
    mods = (
        desktop_integration.MOD_ALT
        | desktop_integration.MOD_CONTROL
        | desktop_integration.MOD_SHIFT
        | desktop_integration.MOD_WIN
        | desktop_integration.MOD_NOREPEAT
    )
    first_id, second_id = 0xBFE1, 0xBFE2
    desktop_integration._unregister_hotkey(first_id)
    try:
        desktop_integration._register_hotkey(first_id, mods, 0x7B)
        with pytest.raises(OSError) as exc_info:
            desktop_integration._register_hotkey(second_id, mods, 0x7B)
        assert exc_info.value.winerror == 1409 or "1409" in str(exc_info.value)
    finally:
        desktop_integration._unregister_hotkey(first_id)
        desktop_integration._unregister_hotkey(second_id)


def test_failed_hotkey_registration_is_not_shown_or_saved_as_enabled(monkeypatch):
    hotkey = SimpleNamespace(register=lambda: (False, "Shortcut already in use"))
    monkeypatch.setattr("mic_eq.ui.main_window_parts.mute_hotkey.GlobalMuteHotkey", lambda *_: hotkey)
    owner: Any = SimpleNamespace(
        config=SimpleNamespace(mute_hotkey="Ctrl+Alt+M", mute_hotkey_mode="toggle"),
        _unregister_mute_hotkey=lambda: None,
        _mute_hotkey_pressed=lambda: None, _mute_hotkey_released=lambda: None,
        _mute_hotkey_lost=lambda _error: None, _mute_hotkey_availability=lambda _reason: None,
        _describe_mute_hotkey=lambda _reason: None,
        _mute_hotkey_action=Mock(), status_message=Mock(), mute_hotkey_field=Mock(),
    )
    owner._try_mute_hotkey = lambda shortcut: MainWindow._try_mute_hotkey(owner, shortcut)
    owner._disable_mute_hotkey = lambda error: MainWindow._disable_mute_hotkey(owner, error)
    assert not MainWindow._register_mute_hotkey(owner, "Ctrl+Alt+M")
    assert owner.config.mute_hotkey == ""
    owner._mute_hotkey_action.setChecked.assert_called_once_with(False)


class _DesktopHotkey:
    """The desktop end of the shortcut; the window around it is real."""

    made: list[_DesktopHotkey] = []

    def __init__(self, shortcut, callback, on_failure, on_availability, on_release=None):
        self.on_failure, self.on_availability = on_failure, on_availability
        self.made.append(self)

    def register(self):
        return True, None

    def unregister(self):
        pass


def test_a_desktop_that_cannot_hold_the_shortcut_keeps_the_saved_setting_and_says_so(
    isolated_main_window, monkeypatch
):
    window: Any = isolated_main_window
    _DesktopHotkey.made = []
    monkeypatch.setattr("mic_eq.ui.main_window_parts.mute_hotkey.GlobalMuteHotkey", _DesktopHotkey)
    saved: list[str] = []
    monkeypatch.setattr(
        "mic_eq.ui.main_window.save_config", lambda config: saved.append(config.mute_hotkey) or True
    )
    action = window._mute_hotkey_action
    label = action.text()

    action.setChecked(True)
    hotkey = _DesktopHotkey.made[-1]
    assert saved == ["Ctrl+Alt+M"]

    hotkey.on_availability("no GlobalShortcuts portal answered; bind the command `x --toggle-mute`")

    assert window.config.mute_hotkey == "Ctrl+Alt+M" and saved == ["Ctrl+Alt+M"]
    assert action.isChecked()
    assert "unavailable" in action.text() and "no GlobalShortcuts portal" in action.toolTip()
    assert "no GlobalShortcuts portal" in window.status_message.text

    hotkey.on_availability("")  # the portal is back and holds the key
    assert action.text() == label and window.config.mute_hotkey == "Ctrl+Alt+M"

    hotkey.on_availability("the desktop portal went away")
    action.setChecked(False)  # switching it off clears the setting and the warning
    assert window.config.mute_hotkey == "" and action.text() == label


def test_a_desktop_that_refuses_the_shortcut_still_clears_the_saved_setting(
    isolated_main_window, monkeypatch
):
    window: Any = isolated_main_window
    _DesktopHotkey.made = []
    monkeypatch.setattr("mic_eq.ui.main_window_parts.mute_hotkey.GlobalMuteHotkey", _DesktopHotkey)
    window._mute_hotkey_action.setChecked(True)

    _DesktopHotkey.made[-1].on_failure("BindShortcuts was refused by the desktop")

    assert window.config.mute_hotkey == "" and not window._mute_hotkey_action.isChecked()


def test_failed_model_switch_retains_previous_model_and_strength(qapp, monkeypatch):
    host = QWindow()
    warning = Mock()
    monkeypatch.setattr("mic_eq.ui.dialogs.warning", warning)
    processor = SimpleNamespace(
        list_noise_models=lambda: [(model, model) for model in (
            "rnnoise", "deepfilter-ll", "deepfilter",
        )],
        set_noise_model=Mock(side_effect=lambda model: model != "deepfilter"),
        set_rnnoise_enabled=Mock(),
        set_rnnoise_strength=Mock(),
    )
    state = NoiseSuppressionState(processor, host)
    state.set_settings({"model": "deepfilter-ll", "strength": 0.123456789})
    processor.set_noise_model.reset_mock()
    owner: Any = SimpleNamespace(noise_suppression_state=state, status_message=Mock())
    try:
        MainWindow._on_model_changed(owner, 2)
        assert state.get_settings()["model"] == "deepfilter-ll"
        assert state.get_settings()["strength"] == 0.123456789
        assert state.latency_text == "Latency: ~15ms (DeepFilterNet LL)"
        assert [call.args[0] for call in processor.set_noise_model.call_args_list] == [
            "deepfilter", "deepfilter-ll",
        ]
        warning.assert_called_once()
    finally:
        host.deleteLater()
        qapp.processEvents()


def test_the_tray_icon_carries_the_muted_badge_only_while_output_is_muted(
    isolated_main_window, monkeypatch
):
    window: Any = isolated_main_window
    base = QPixmap(32, 32)
    base.fill(QColor(PALETTE.card_surface))
    window.setIcon(QIcon(base))
    monkeypatch.setattr("mic_eq.ui.main_window_parts.desktop.tray_available", lambda: True)
    window._setup_desktop_integration(tray_only=True)
    tray = window._tray_icon

    def shown():
        return tray.icon().pixmap(QSize(32, 32)).toImage()

    heard = shown()
    badged = muted_icon(QIcon(base)).pixmap(QSize(32, 32)).toImage()
    assert badged != heard

    window.user_mute_checkbox_action.setChecked(True)
    assert shown() == badged
    window.user_mute_checkbox_action.setChecked(False)
    assert shown() == heard
    window.engine_session.hold_mute("configuration", True)  # any mute owner counts
    assert shown() == badged
    window.engine_session.hold_mute("configuration", False)
    assert shown() == heard
    tray.hide()


def _tray_menu(window: Any, monkeypatch):
    base = QPixmap(32, 32)
    base.fill(QColor(PALETTE.card_surface))
    window.setIcon(QIcon(base))
    monkeypatch.setattr("mic_eq.ui.main_window_parts.desktop.tray_available", lambda: True)
    window._setup_desktop_integration(tray_only=True)
    return window._tray_icon.menu


def test_tray_menu_keeps_its_items_and_mute_check(isolated_main_window, monkeypatch):
    window: Any = isolated_main_window
    menu = _tray_menu(window, monkeypatch)
    try:
        assert [action.text() for action in menu.actions() if not action.isSeparator()] == [
            "Show AudioForge",
            "Compact window",
            "Mute Output",
            "Keep running in tray when window is closed",
            "Quit AudioForge",
        ]
        assert [action.isSeparator() for action in menu.actions()] == [False, False, False, True, False, True, False]
        assert window.compact_window_action.shortcut().toString() == "Ctrl+Shift+A"
        assert window._tray_mute_action.isCheckable()
        assert menu.testAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
    finally:
        window._tray_icon.hide()


def test_menu_items_meet_the_target_size(isolated_main_window, monkeypatch, qapp):
    window: Any = isolated_main_window
    menu = _tray_menu(window, monkeypatch)
    try:
        menu.show()
        qapp.processEvents()
        heights = [menu.actionGeometry(action).height() for action in menu.actions() if not action.isSeparator()]
        assert len(heights) == 5 and min(heights) >= 36, heights
        menu.close()
    finally:
        window._tray_icon.hide()


@pytest.mark.parametrize("folder_exists", [True, False])
def test_the_presets_folder_opens_through_the_desktop_services_or_says_it_cannot(
    isolated_main_window, monkeypatch, tmp_path, folder_exists
):
    window: Any = isolated_main_window
    folder = tmp_path / "presets"
    if folder_exists:
        folder.mkdir()
    monkeypatch.setattr("mic_eq.ui.main_window_parts.presets.get_presets_dir", lambda: folder)
    opened: list[QUrl] = []
    monkeypatch.setattr(QDesktopServices, "openUrl", lambda url: opened.append(url) or True)
    shown: list[str] = []
    monkeypatch.setattr(dialogs, "warning", lambda _parent, _title, text: shown.append(text))

    window._open_presets_folder()

    if folder_exists:
        assert opened == [QUrl.fromLocalFile(str(folder))] and not shown
    else:
        assert not opened and str(folder) in shown[0]


@pytest.mark.skipif(sys.platform != "linux", reason="Linux panels offer the tray over D-Bus")
def test_a_panel_that_starts_after_the_app_still_gets_the_tray(
    isolated_main_window, monkeypatch, session_bus, qapp
):
    import os
    import time

    from jeepney.bus_messages import message_bus  # pyright: ignore[reportMissingImports]
    from jeepney.io.blocking import open_dbus_connection  # pyright: ignore[reportMissingImports]
    from PySide6.QtDBus import QDBusConnection

    from mic_eq.ui.main_window import TRAY_HOST_SERVICE

    window: Any = isolated_main_window
    # Qt keeps one session bus connection per process; hand the window the test's bus.
    bus = QDBusConnection.connectToBus(os.environ["DBUS_SESSION_BUS_ADDRESS"], "audioforge-tray-test")
    monkeypatch.setattr(QDBusConnection, "sessionBus", lambda: bus)
    window._tray_host_watcher = None  # the window was built with no bus to watch
    available = False
    monkeypatch.setattr("mic_eq.ui.main_window_parts.desktop.tray_available", lambda: available)
    window._setup_desktop_integration(tray_only=True)
    assert window._tray_icon is None

    available = True
    with open_dbus_connection("SESSION") as panel:
        panel.send_and_get_reply(message_bus.RequestName(TRAY_HOST_SERVICE))
        deadline = time.monotonic() + 5
        while window._tray_icon is None and time.monotonic() < deadline:
            qapp.processEvents()
            time.sleep(0.01)
    try:
        assert window._tray_icon is not None
    finally:
        if window._tray_icon is not None:
            window._tray_icon.hide()
        QDBusConnection.disconnectFromBus("audioforge-tray-test")


def test_the_about_box_names_the_version_in_its_title(isolated_main_window, monkeypatch):
    from mic_eq import __version__

    shown = []
    monkeypatch.setattr(dialogs, "about", lambda _parent, title, text: shown.append((title, text)))
    isolated_main_window._show_about()
    assert shown and shown[0][0] == f"About AudioForge v{__version__}"
