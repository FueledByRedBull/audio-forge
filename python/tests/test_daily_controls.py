"""The rebindable global mute shortcut, its hold mode, and starting audio when the window opens."""

from __future__ import annotations

import sys
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest
from PySide6.QtCore import Qt

from mic_eq.config import AppConfig, DeviceIdentity, DevicePresetBinding
from mic_eq.ui import desktop_integration, main_window
from mic_eq.ui.desktop_integration import (
    HOLD_POLL_MS,
    GlobalMuteHotkey,
    MuteHotkeyField,
    shortcut_from_key,
)
from mic_eq.ui.main_window import DEFAULT_MUTE_HOTKEY, HOLD_MUTE_REASON, HOLD_NEEDS_PORTAL, MainWindow
from mic_eq.ui.tray import TrayIcon

CTRL = Qt.KeyboardModifier.ControlModifier.value
ALT = Qt.KeyboardModifier.AltModifier.value
SHIFT = Qt.KeyboardModifier.ShiftModifier.value
META = Qt.KeyboardModifier.MetaModifier.value


# --- settings -------------------------------------------------------------------------------


def test_the_new_settings_default_and_round_trip():
    old = AppConfig.from_dict({"schema_version": 3, "mute_hotkey": "Ctrl+Alt+M"})
    assert old.mute_hotkey_mode == "toggle" and old.start_audio_on_open is True
    assert old.monitor_device_identity is None and old.monitor_volume == pytest.approx(0.8)

    explicit_off = AppConfig.from_dict({"schema_version": 3, "start_audio_on_open": False})
    assert explicit_off.start_audio_on_open is False

    old.mute_hotkey_mode = "hold"
    old.start_audio_on_open = False
    old.monitor_device_identity = DeviceIdentity(
        name="Headphones", endpoint_id="render-hp", direction="output"
    )
    old.monitor_volume = 0.65
    saved = old.to_dict()
    assert saved["schema_version"] == 3
    again = AppConfig.from_dict(saved)
    assert again.mute_hotkey_mode == "hold" and again.start_audio_on_open is False
    assert again.monitor_device_identity == old.monitor_device_identity
    assert again.monitor_volume == pytest.approx(0.65)


def test_corrupt_monitor_volume_clamps_or_falls_back():
    assert AppConfig.from_dict({"monitor_volume": 1.8}).monitor_volume == pytest.approx(1.0)
    assert AppConfig.from_dict({"monitor_volume": -0.5}).monitor_volume == pytest.approx(0.0)
    assert AppConfig.from_dict({"monitor_volume": "loud"}).monitor_volume == pytest.approx(0.8)


@pytest.mark.parametrize("mode", ["Hold", "push", 1, None, ["hold"]])
def test_an_unknown_mute_shortcut_mode_reads_as_toggle(mode):
    assert AppConfig.from_dict({"mute_hotkey_mode": mode}).mute_hotkey_mode == "toggle"


def test_a_corrupt_start_on_open_flag_stays_off():
    assert AppConfig.from_dict({"start_audio_on_open": "yes"}).start_audio_on_open is False


# --- key capture ----------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("key", "modifiers", "expected"),
    [
        (Qt.Key.Key_M, CTRL | ALT, "Ctrl+Alt+M"),
        (Qt.Key.Key_F9, CTRL | SHIFT, "Ctrl+Shift+F9"),
        (Qt.Key.Key_F12, SHIFT, "Shift+F12"),
        (Qt.Key.Key_Space, ALT, "Alt+Space"),
        (Qt.Key.Key_Home, META, "Win+Home"),
        (Qt.Key.Key_7, CTRL | ALT, "Ctrl+Alt+7"),
        (Qt.Key.Key_Backtab, CTRL | SHIFT, "Ctrl+Shift+Tab"),
    ],
)
def test_capture_names_a_combination_the_global_shortcut_takes(key, modifiers, expected):
    assert shortcut_from_key(key, modifiers) == expected
    desktop_integration.parse_global_hotkey(expected)


@pytest.mark.parametrize(
    ("key", "modifiers", "reason"),
    [
        (Qt.Key.Key_M, 0, "Hold Ctrl"),
        (Qt.Key.Key_F13, 0, "Hold Ctrl"),  # parse_global_hotkey needs a modifier, F13 included
        (Qt.Key.Key_M, SHIFT, "Shift alone"),
        (Qt.Key.Key_Space, SHIFT, "Shift alone"),
        (Qt.Key.Key_Exclam, CTRL, "Use a letter"),
        (Qt.Key.Key_F25, CTRL, "Use a letter"),
    ],
)
def test_capture_refuses_a_combination_with_the_reason(key, modifiers, reason):
    with pytest.raises(ValueError, match=reason):
        shortcut_from_key(key, modifiers)


def test_a_modifier_alone_keeps_the_capture_waiting():
    assert shortcut_from_key(Qt.Key.Key_Control, CTRL) is None
    assert shortcut_from_key(Qt.Key.Key_Alt, CTRL | ALT) is None


def test_the_field_records_until_a_combination_works_and_esc_cancels(qapp):
    captures: list[bool] = []
    chosen: list[str] = []
    field: Any = MuteHotkeyField(
        None, "Ctrl+Alt+M", on_capture=captures.append, on_chosen=lambda s: chosen.append(s) or ""
    )
    field.begin()
    assert field.capturing and captures == [True]

    assert not field.submit(Qt.Key.Key_K, 0)
    assert field.capturing and "Hold Ctrl" in field.error and chosen == []
    assert not field.submit(Qt.Key.Key_Control, CTRL)
    assert field.capturing

    assert field.submit(Qt.Key.Key_K, CTRL | ALT)
    assert not field.capturing and chosen == ["Ctrl+Alt+K"] and field.error == ""
    assert captures == [True]  # the choice registers the key itself, so no resume

    field.begin()
    field.cancel()
    assert not field.capturing and captures == [True, True, False]


# --- the held key ---------------------------------------------------------------------------


def _held_hotkey(monkeypatch, down: list[bool]):
    events: list[str] = []
    monkeypatch.setattr(desktop_integration, "_key_down", lambda _key: down[0])
    hotkey = GlobalMuteHotkey(
        "Ctrl+Alt+M", lambda: events.append("press"), on_release=lambda: events.append("release")
    )
    return hotkey, events


def test_a_held_key_is_polled_until_it_comes_up(qapp, monkeypatch):
    down = [True]
    hotkey, events = _held_hotkey(monkeypatch, down)
    hotkey._pressed()
    assert events == ["press"] and hotkey.held and hotkey.polling
    assert hotkey._release_poll is not None and hotkey._release_poll.interval() == HOLD_POLL_MS

    hotkey._pressed()  # a second press while held changes nothing
    hotkey._poll_release()
    assert events == ["press"] and hotkey.polling

    down[0] = False
    hotkey._poll_release()
    assert events == ["press", "release"] and not hotkey.held and not hotkey.polling


def test_unregistering_a_held_key_releases_it_and_stops_the_poll(qapp, monkeypatch):
    hotkey, events = _held_hotkey(monkeypatch, [True])
    hotkey._pressed()
    hotkey.unregister()
    assert events == ["press", "release"] and not hotkey.polling
    hotkey.unregister()
    assert events == ["press", "release"]


def test_a_portal_press_while_held_releases_the_hold(qapp, monkeypatch):
    # The portal path never polls; a desktop that drops Deactivated must not leave the output muted.
    hotkey, events = _held_hotkey(monkeypatch, [True])
    hotkey._portal = Mock()
    hotkey._pressed()
    assert events == ["press"] and hotkey.held and not hotkey.polling
    hotkey._pressed()
    assert events == ["press", "release"] and not hotkey.held
    hotkey._portal = None


def test_a_toggle_key_never_polls(qapp, monkeypatch):
    monkeypatch.setattr(desktop_integration, "_key_down", Mock(side_effect=AssertionError))
    presses: list[str] = []
    hotkey = GlobalMuteHotkey("Ctrl+Alt+M", lambda: presses.append("press"))
    hotkey._pressed()
    hotkey._pressed()
    assert presses == ["press", "press"] and not hotkey.polling


@pytest.mark.skipif(sys.platform != "win32", reason="Win32 RegisterHotKey backend")
def test_the_win32_hotkey_message_starts_the_hold(qapp, monkeypatch):
    monkeypatch.setattr(desktop_integration._user32(), "RegisterHotKey", Mock(return_value=True))
    monkeypatch.setattr(desktop_integration._user32(), "UnregisterHotKey", Mock(return_value=True))
    hotkey, events = _held_hotkey(monkeypatch, [True])
    try:
        assert hotkey.register() == (True, None)
        assert hotkey._event_filter is not None
        hotkey._event_filter.callback()
        assert events == ["press"] and hotkey.polling
        assert hotkey._virtual_key == ord("M")
    finally:
        hotkey.unregister()
    assert events == ["press", "release"] and not hotkey.polling


# --- the window -----------------------------------------------------------------------------


class _Hotkey:
    """The desktop end of the shortcut: it registers unless its key is in ``refused``."""

    made: list[_Hotkey] = []
    refused: set[str] = set()

    def __init__(self, shortcut, callback, on_failure, on_availability, on_release=None):
        self.shortcut, self.callback, self.on_release = shortcut, callback, on_release
        self.on_failure, self.on_availability = on_failure, on_availability
        self.registered = False
        self.made.append(self)

    def register(self):
        if self.shortcut in self.refused:
            return False, "Hot key is already registered"
        self.registered = True
        return True, None

    def unregister(self):
        if self.registered and self.on_release is not None:
            self.on_release()
        self.registered = False


@pytest.fixture
def hotkey_window(isolated_main_window, monkeypatch):
    _Hotkey.made, _Hotkey.refused = [], set()
    monkeypatch.setattr("mic_eq.ui.main_window_parts.mute_hotkey.GlobalMuteHotkey", _Hotkey)
    saves: list[tuple[str, str]] = []
    monkeypatch.setattr(
        main_window, "save_config",
        lambda config: saves.append((config.mute_hotkey, config.mute_hotkey_mode)) or True,
    )
    return isolated_main_window, saves


def _live() -> list[Any]:
    return [hotkey for hotkey in _Hotkey.made if hotkey.registered]


def test_hold_mode_mutes_while_held_and_never_saves(hotkey_window):
    window: Any
    window, saves = hotkey_window
    window._set_mute_hotkey_mode("hold")
    window._mute_hotkey_action.setChecked(True)
    assert saves[-1] == (DEFAULT_MUTE_HOTKEY, "hold")
    saved_before = len(saves)
    [hotkey] = _live()
    assert hotkey.on_release is not None

    hotkey.callback()
    view = window.engine_session.view
    assert HOLD_MUTE_REASON in view.mute_reasons and view.mute_requested and not view.user_muted
    hotkey.on_release()
    view = window.engine_session.view
    assert HOLD_MUTE_REASON not in view.mute_reasons and not view.mute_requested
    assert len(saves) == saved_before and window.config.user_muted is False


def test_releasing_the_hold_leaves_the_users_own_mute_on(hotkey_window):
    window: Any
    window, _ = hotkey_window
    window._set_mute_hotkey_mode("hold")
    window._mute_hotkey_action.setChecked(True)
    window.user_mute_checkbox_action.setChecked(True)
    [hotkey] = _live()

    hotkey.callback()
    hotkey.on_release()

    view = window.engine_session.view
    assert view.user_muted and view.mute_requested and window.user_mute_checkbox_action.isChecked()


def test_toggle_mode_flips_the_users_mute(hotkey_window):
    window: Any
    window, _ = hotkey_window
    window._mute_hotkey_action.setChecked(True)
    [hotkey] = _live()
    assert hotkey.on_release is None
    hotkey.callback()
    assert window.user_mute_checkbox_action.isChecked()
    hotkey.callback()
    assert not window.user_mute_checkbox_action.isChecked()


def test_changing_the_mode_registers_the_key_again_for_it(hotkey_window):
    window: Any
    window, _ = hotkey_window
    window._mute_hotkey_action.setChecked(True)
    window._mute_hotkey_mode_actions["hold"].trigger()
    [hotkey] = _live()
    assert hotkey.on_release is not None and window.config.mute_hotkey_mode == "hold"
    assert window._mute_hotkey_mode_actions["hold"].isChecked()


def test_quitting_while_held_releases_the_hold(hotkey_window):
    window: Any
    window, _ = hotkey_window
    window._set_mute_hotkey_mode("hold")
    window._mute_hotkey_action.setChecked(True)
    [hotkey] = _live()
    hotkey.callback()
    window._on_about_to_quit()
    assert not hotkey.registered and HOLD_MUTE_REASON not in window.engine_session.view.mute_reasons


def test_a_recorded_combination_is_used_saved_and_switches_the_shortcut_on(hotkey_window):
    window: Any
    window, saves = hotkey_window
    field = window.mute_hotkey_field
    field.begin()
    assert field.submit(Qt.Key.Key_K, CTRL | SHIFT)
    assert [hotkey.shortcut for hotkey in _live()] == ["Ctrl+Shift+K"]
    assert window.config.mute_hotkey == "Ctrl+Shift+K" and saves[-1][0] == "Ctrl+Shift+K"
    assert window._mute_hotkey_action.isChecked() and "Ctrl+Shift+K" in window._mute_hotkey_action.text()
    assert field.shortcut == "Ctrl+Shift+K" and field.error == ""

    # Off and on again keeps the chosen key.
    window._mute_hotkey_action.setChecked(False)
    window._mute_hotkey_action.setChecked(True)
    assert [hotkey.shortcut for hotkey in _live()] == ["Ctrl+Shift+K"]

    window._reset_mute_hotkey()
    assert window.config.mute_hotkey == DEFAULT_MUTE_HOTKEY and field.shortcut == DEFAULT_MUTE_HOTKEY


def test_recording_lets_go_of_the_current_key_and_cancel_takes_it_back(hotkey_window):
    window: Any
    window, saves = hotkey_window
    window._mute_hotkey_action.setChecked(True)
    saved = len(saves)
    field = window.mute_hotkey_field
    field.begin()
    assert _live() == []
    field.cancel()
    assert [hotkey.shortcut for hotkey in _live()] == [DEFAULT_MUTE_HOTKEY] and len(saves) == saved


def test_a_combination_another_app_holds_shows_the_error_and_keeps_the_old_key(hotkey_window):
    window: Any
    window, saves = hotkey_window
    window._mute_hotkey_action.setChecked(True)
    saved = len(saves)
    _Hotkey.refused = {"Ctrl+Alt+K"}
    field = window.mute_hotkey_field

    field.begin()
    assert field.submit(Qt.Key.Key_K, CTRL | ALT)

    assert "Ctrl+Alt+K is not available" in field.error and "already registered" in field.error
    assert "not changed" in window.status_message.text
    assert window.config.mute_hotkey == DEFAULT_MUTE_HOTKEY and len(saves) == saved
    assert [hotkey.shortcut for hotkey in _live()] == [DEFAULT_MUTE_HOTKEY]


def test_when_the_old_key_cannot_come_back_either_the_row_says_both(hotkey_window):
    window: Any
    window, _ = hotkey_window
    window._mute_hotkey_action.setChecked(True)
    _Hotkey.refused = {"Ctrl+Alt+K", DEFAULT_MUTE_HOTKEY}
    field = window.mute_hotkey_field

    field.begin()
    assert field.submit(Qt.Key.Key_K, CTRL | ALT)

    assert "Ctrl+Alt+K is not available" in field.error
    assert f"{DEFAULT_MUTE_HOTKEY} could not be registered again" in field.error
    assert f"{DEFAULT_MUTE_HOTKEY} could not be registered again" in window.status_message.text
    assert not window._mute_hotkey_action.isChecked() and window.config.mute_hotkey == "" and _live() == []


def test_reset_changes_the_key_and_leaves_the_switch_as_it_was(hotkey_window):
    window: Any
    window, _ = hotkey_window
    field = window.mute_hotkey_field
    field.begin()
    assert field.submit(Qt.Key.Key_K, CTRL | SHIFT)  # recording a combination switches it on
    window._mute_hotkey_action.setChecked(False)

    window._reset_mute_hotkey()
    assert not window._mute_hotkey_action.isChecked() and window.config.mute_hotkey == "" and _live() == []
    assert field.shortcut == DEFAULT_MUTE_HOTKEY and field.error == ""
    assert DEFAULT_MUTE_HOTKEY in window._mute_hotkey_action.text()

    window._mute_hotkey_action.setChecked(True)
    assert [hotkey.shortcut for hotkey in _live()] == [DEFAULT_MUTE_HOTKEY]


def test_a_refused_key_at_switch_on_shows_the_error_on_the_settings_row(hotkey_window):
    window: Any
    window, _ = hotkey_window
    _Hotkey.refused = {DEFAULT_MUTE_HOTKEY}
    window._mute_hotkey_action.setChecked(True)
    assert not window._mute_hotkey_action.isChecked()
    assert "already registered" in window.mute_hotkey_field.error


def test_hold_mode_says_the_desktop_fallback_only_toggles(hotkey_window):
    window: Any
    window, _ = hotkey_window
    window._set_mute_hotkey_mode("hold")
    window._mute_hotkey_action.setChecked(True)
    [hotkey] = _live()
    hotkey.on_availability("no GlobalShortcuts portal answered; bind the command `x --toggle-mute`")
    assert HOLD_NEEDS_PORTAL in window.mute_hotkey_field.toolTip
    hotkey.on_availability("")
    assert HOLD_NEEDS_PORTAL not in window.mute_hotkey_field.toolTip


def test_the_settings_card_holds_the_new_rows_after_the_switch(isolated_main_window):
    window: Any = isolated_main_window
    [card] = [card for card in window.shell_settings_cards if card["title"] == "TRAY AND BACKGROUND"]
    kinds = [(row["kind"], row["proxy"].text) for row in card["rows"]]
    switch = next(i for i, (_kind, text) in enumerate(kinds) if text.startswith("Enable global mute shortcut"))
    assert kinds[switch + 1] == ("hotkey", f"Mute shortcut: {DEFAULT_MUTE_HOTKEY}")
    assert kinds[switch + 2] == ("menu", "Global mute shortcut mode: Toggle mute")
    assert kinds[switch + 3] == ("action", f"Reset mute shortcut to {DEFAULT_MUTE_HOTKEY}")
    assert ("toggle", "Start audio when AudioForge opens") in kinds


# --- start when the window opens ------------------------------------------------------------


def _endpoint(name, endpoint_id):
    return SimpleNamespace(
        name=name, is_default=True, endpoint_id=endpoint_id, host_api="WASAPI",
        sample_rate=48_000, channels=2, name_ordinal=0,
    )


def _engine():
    running: list[bool] = []
    engine = Mock()
    engine.is_running.side_effect = lambda: bool(running)
    engine.is_recovery_requested.return_value = False
    engine.start.side_effect = lambda *_args, **_kwargs: running.append(True) or "started"
    engine.stop.side_effect = running.clear
    return engine


@pytest.fixture
def open_window(qapp, monkeypatch):
    """Build a window as a launch would, with the saved route listed unless a test removes it."""
    devices = {"input": [_endpoint("Mic", "capture-A")], "output": [_endpoint("Cable", "render-A")]}
    config = AppConfig(
        last_input_device_identity=DeviceIdentity(name="Mic", endpoint_id="capture-A", direction="input"),
        last_output_device_identity=DeviceIdentity(name="Cable", endpoint_id="render-A", direction="output"),
        first_run_setup_state="completed",
    )
    monkeypatch.setattr(main_window, "load_config", lambda: config)
    monkeypatch.setattr(main_window, "save_config", lambda _config: True)
    monkeypatch.setattr("mic_eq.ui.main_window_parts.presets.list_presets", lambda: [])
    monkeypatch.setattr("mic_eq.ui.login_startup.registration_state", lambda _: "configured")
    monkeypatch.setattr(main_window, "list_input_devices", lambda: devices["input"])
    monkeypatch.setattr(main_window, "list_output_devices", lambda: devices["output"])
    windows: list[MainWindow] = []

    def build(*, login: bool = False) -> Any:
        # The option is read when the queued check runs, after the engine below is in place.
        config.start_audio_on_open = False
        window: Any = MainWindow(login_startup=True) if login else MainWindow()
        window.processor = window.engine_session.processor = _engine()
        window.meter_timer.stop()
        window.diagnostics_timer.stop()
        config.start_audio_on_open = True
        windows.append(window)
        return window

    yield build, config, devices
    for window in windows:
        window.meter_timer.stop()
        window.diagnostics_timer.stop()
        if window._tray_icon is not None:
            window._tray_icon.hide()
        window.close()
        window.deleteLater()
    qapp.processEvents()


def test_a_normal_launch_starts_the_saved_route_once(open_window, qapp):
    build, _config, _devices = open_window
    window = build()
    # On the worker: the blocking start would hold the window unpainted while the devices open.
    window.engine_session.start_now = Mock(side_effect=AssertionError("started on the GUI thread"))
    qapp.processEvents()
    window.processor.start.assert_called_once()
    started = window.processor.start.call_args.kwargs
    assert started["input_device_endpoint_id"] == "capture-A"
    assert started["output_device_endpoint_id"] == "render-A"
    window._maybe_start_audio_on_open()
    window.processor.start.assert_called_once()


def test_the_option_off_leaves_audio_stopped(open_window, qapp):
    build, config, _devices = open_window
    window = build()
    config.start_audio_on_open = False
    qapp.processEvents()
    window.processor.start.assert_not_called()


def test_first_run_setup_comes_first(open_window, qapp):
    build, config, _devices = open_window
    config.first_run_setup_state = "not_started"
    window = build()
    qapp.processEvents()
    window.processor.start.assert_not_called()


def test_the_smoke_test_never_starts_audio(open_window, qapp, monkeypatch):
    build, _config, _devices = open_window
    monkeypatch.setenv("AUDIOFORGE_SMOKE_TEST", "1")
    window = build()
    qapp.processEvents()
    window.processor.start.assert_not_called()


def test_a_login_launch_starts_once_through_its_own_path(open_window, qapp):
    build, _config, _devices = open_window
    window = build(login=True)
    tray = TrayIcon(window.icon(), window, [])
    window._tray_icon = tray
    tray.show()
    window.begin_login_startup()
    qapp.processEvents()
    window.processor.start.assert_called_once()
    # Even a login start that gave up is not retried by the open-time start.
    window.processor.stop()
    qapp.processEvents()
    window.processor.start.assert_called_once()


@pytest.mark.parametrize(
    ("missing", "notice"),
    [("input", "saved microphone (Mic) is not available"), ("output", "saved output device (Cable) is not available")],
)
def test_a_missing_saved_device_stays_stopped_and_says_so(open_window, qapp, missing, notice):
    build, _config, devices = open_window
    devices[missing] = [_endpoint("Other", f"{missing}-B")]
    window = build()
    qapp.processEvents()
    window.processor.start.assert_not_called()
    assert window.status_message.text == f"Audio not started: the {notice}"


def test_a_route_saved_without_its_exact_endpoint_is_not_started(open_window, qapp):
    # Login startup refuses the same route: a name alone could start some other device.
    build, config, _devices = open_window
    config.last_input_device_identity = DeviceIdentity(name="Mic", endpoint_id="", direction="input")
    window = build()
    qapp.processEvents()
    window.processor.start.assert_not_called()
    assert window.status_message.text == "Audio not started: select and save both exact audio endpoints"


def test_the_route_preset_is_applied_before_the_start_and_a_failed_one_stops_it(open_window, qapp):
    build, config, _devices = open_window
    window = build()
    route_key = window._current_device_route_key()
    assert route_key is not None
    config.auto_apply_device_presets = True
    config.device_preset_bindings[route_key] = DevicePresetBinding(preset_id="builtin:missing")
    qapp.processEvents()
    window.processor.start.assert_not_called()
    assert window.status_message.text == "Audio not started: saved route preset could not be restored"


def test_listen_to_myself_picks_headphones_toggles_live_and_isolates_errors(open_window, qapp):
    build, config, devices = open_window
    devices["output"] = [
        _endpoint("CABLE Input (VB-Audio Virtual Cable)", "render-A"),
        _endpoint("Headphones (USB Audio)", "render-hp"),
    ]
    config.last_output_device_identity = DeviceIdentity(
        name="CABLE Input (VB-Audio Virtual Cable)", endpoint_id="render-A", direction="output"
    )
    window = build()
    qapp.processEvents()

    # Auto-picks non-virtual headphones different from the primary virtual cable.
    assert "Headphones (USB Audio)" in window.monitor_choice.currentText()
    assert window.monitor_toggle_action.isChecked() is False

    # Wire mock native monitoring hooks onto the test processor.
    monitor_error_box: list[str | None] = [None]
    window.processor.start_monitoring = Mock(return_value="Headphones (USB Audio)")
    window.processor.stop_monitoring = Mock()
    window.processor.set_monitor_gain = Mock()
    window.processor.monitor_error = Mock(side_effect=lambda: monitor_error_box[0])
    window._sync_processing_controls()
    assert window.monitor_toggle_action.isEnabled() is True

    # Toggling ON opens monitoring on the selected headphones with saved volume.
    window.monitor_toggle_action.setChecked(True)
    window.processor.start_monitoring.assert_called_once_with(
        device_name="Headphones (USB Audio)",
        device_name_ordinal=0,
        device_endpoint_id="render-hp",
    )
    assert window.monitor_toggle_action.text() == "Listening"
    assert "Listening on Headphones (USB Audio)" in window.monitor_status_text.text

    # Volume slider updates live gain and persists on release.
    window.monitor_volume_state.setValue(60.0)
    assert config.monitor_volume == pytest.approx(0.6)
    window.processor.set_monitor_gain.assert_called_with(pytest.approx(0.6))

    # Headphone unplug error stops monitoring cleanly without stopping primary audio.
    monitor_error_box[0] = "device unplugged"
    window._poll_monitor_health()
    window.processor.stop_monitoring.assert_called_once()
    assert window.monitor_toggle_action.isChecked() is False
    assert "device unplugged" in window.monitor_status_text.text
    assert window.processor.is_running() is True

    # Turning ON when stopped is disabled cleanly.
    window.processor.stop()
    window._sync_processing_controls()
    assert window.monitor_toggle_action.isEnabled() is False


def test_listen_to_myself_reconciles_rejected_switch_and_automatic_recovery(open_window, qapp):
    build, config, devices = open_window
    devices["output"] = [
        _endpoint("CABLE Input (VB-Audio Virtual Cable)", "render-A"),
        _endpoint("Headphones (USB Audio)", "render-hp"),
    ]
    config.last_output_device_identity = DeviceIdentity(
        name="CABLE Input (VB-Audio Virtual Cable)", endpoint_id="render-A", direction="output"
    )
    window = build()
    qapp.processEvents()

    monitoring = [False]

    def _start_mon(**kwargs):
        if kwargs.get("device_endpoint_id") == "render-A":
            raise RuntimeError("Choose headphones different from your primary Output device")
        monitoring[0] = True
        return kwargs["device_name"]

    def _stop_mon():
        monitoring[0] = False

    window.processor.start_monitoring = Mock(side_effect=_start_mon)
    window.processor.stop_monitoring = Mock(side_effect=_stop_mon)
    window.processor.is_monitoring = Mock(side_effect=lambda: monitoring[0])
    window.processor.set_monitor_gain = Mock()
    window.processor.monitor_error = Mock(return_value=None)
    window._sync_processing_controls()

    # Start monitoring on headphones.
    window.monitor_toggle_action.setChecked(True)
    assert monitoring[0] is True

    # Simulate an automatic recovery tearing down the native monitor stream while
    # primary audio stays running: reconciliation re-arms live monitoring.
    monitoring[0] = False
    window._reconcile_live_monitoring()
    assert monitoring[0] is True
    assert window.monitor_toggle_action.isChecked() is True
    assert window.processor.start_monitoring.call_count == 2

    # Switching to the primary virtual cable is rejected and MUST stop the prior
    # native monitor stream so UI and audio never diverge.
    cable_index = next(
        i
        for i in range(window.monitor_choice.count())
        if "CABLE Input" in window.monitor_choice.itemText(i)
    )
    window.monitor_choice.setCurrentIndex(cable_index)
    assert monitoring[0] is False
    window.processor.stop_monitoring.assert_called_once()
    assert window.monitor_toggle_action.isChecked() is False


def _monitoring_window(open_window, qapp):
    build, _config, devices = open_window
    devices["output"] = [
        _endpoint("CABLE Input (VB-Audio Virtual Cable)", "render-A"),
        _endpoint("Headphones (USB Audio)", "render-hp"),
    ]
    window = build()
    qapp.processEvents()
    return window


def test_a_failed_headphone_volume_change_is_logged_and_shown(open_window, qapp, caplog):
    window = _monitoring_window(open_window, qapp)
    window.processor.set_monitor_gain = Mock(side_effect=RuntimeError("stream gone"))

    window.monitor_volume_state.setValue(40.0)

    assert window.status_message.text == "Could not change the headphone volume."
    assert any(
        record.levelname == "WARNING" and "monitor gain" in record.getMessage() for record in caplog.records
    )


@pytest.mark.parametrize("still_open", [True, False])
def test_a_failed_stop_shows_the_engines_real_monitor_state(open_window, qapp, caplog, still_open):
    window = _monitoring_window(open_window, qapp)
    window.processor.start_monitoring = Mock(return_value="Headphones (USB Audio)")
    window.processor.set_monitor_gain = Mock()
    window.processor.monitor_error = Mock(return_value=None)
    window.processor.stop_monitoring = Mock(side_effect=RuntimeError("stream busy"))
    window.processor.is_monitoring = Mock(return_value=True)
    window._sync_processing_controls()
    window.monitor_toggle_action.setChecked(True)
    assert window.monitor_toggle_action.text() == "Listening"
    window.processor.is_monitoring.return_value = still_open

    window.monitor_toggle_action.setChecked(False)

    assert window.status_message.text == "Could not stop headphone monitoring."
    assert any(
        record.levelname == "WARNING" and "monitor stream" in record.getMessage() for record in caplog.records
    )
    assert window.monitor_toggle_action.isChecked() is still_open
    if still_open:
        assert window.monitor_toggle_action.text() == "Listening"
        assert "still on" in window.monitor_status_text.text
    else:
        assert window.monitor_toggle_action.text() == "Listen to myself"
