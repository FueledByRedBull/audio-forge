"""Quiet launch policy on a real window with fake audio, device and clock boundaries."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from mic_eq import mic_eq_core
from mic_eq.config import AppConfig, DeviceIdentity, DevicePresetBinding, build_device_route_key
from mic_eq.ui import device_selection, login_startup, main_window
from mic_eq.ui.device_selection import FOLLOW_DEFAULT_INPUT_ENDPOINT
from mic_eq.ui.main_window import BUILTIN_PRESETS, MainWindow
from mic_eq.ui.tray import TrayIcon


def _endpoint(name, endpoint_id):
    """One record of the native device enumeration."""
    return SimpleNamespace(
        name=name, is_default=True, endpoint_id=endpoint_id, host_api="WASAPI",
        sample_rate=48_000, channels=2, name_ordinal=0,
    )


def _engine():
    """Audio engine stand-in that remembers whether it is running."""
    running = []
    engine = Mock()
    engine.is_running.side_effect = lambda: bool(running)
    engine.is_recovery_requested.return_value = False
    engine.start.side_effect = lambda *_args, **_kwargs: running.append(True) or "started"
    engine.stop.side_effect = running.clear
    return engine


@pytest.fixture
def startup_window(qapp, monkeypatch):
    """A real login-launched window plus the clock and the device list it sees."""
    clock = [10.0]
    devices = {
        "input": [_endpoint("Mic", "capture-A")],
        "output": [_endpoint("Cable", "render-A")],
        "lookups": 0,
    }

    def list_outputs():
        devices["lookups"] += 1
        return devices["output"]

    config = AppConfig(
        last_input_device_identity=DeviceIdentity(
            name="Mic", endpoint_id="capture-A", direction="input"
        ),
        last_output_device_identity=DeviceIdentity(
            name="Cable", endpoint_id="render-A", direction="output"
        ),
    )
    fake_time = SimpleNamespace(monotonic=lambda: clock[0])
    for module in (
        "main_window", "main_window_parts.startup", "main_window_parts.diagnostics", "main_window_parts.updates"
    ):
        monkeypatch.setattr(f"mic_eq.ui.{module}.time", fake_time)
    monkeypatch.setattr(login_startup, "registration_state", lambda _: "configured")
    monkeypatch.setattr(main_window, "load_config", lambda: config)
    monkeypatch.setattr(main_window, "save_config", lambda _config: True)
    monkeypatch.setattr("mic_eq.ui.main_window_parts.presets.list_presets", lambda: [])
    monkeypatch.setattr(main_window, "list_input_devices", lambda: devices["input"])
    monkeypatch.setattr(main_window, "list_output_devices", list_outputs)
    window = MainWindow(login_startup=True)
    window.processor = window.engine_session.processor = _engine()
    tray = TrayIcon(window.icon(), window, [])
    window._tray_icon = tray
    tray.show()
    # Tests drive updates directly instead of through the event loop.
    window.meter_timer.stop()
    window.diagnostics_timer.stop()
    yield window, clock, devices
    window.meter_timer.stop()
    window.diagnostics_timer.stop()
    if window._tray_icon is not None:
        window._tray_icon.hide()
    window.close()
    window.deleteLater()
    qapp.processEvents()


def test_login_starts_once_on_exact_saved_route(startup_window):
    window, clock, _ = startup_window
    window.begin_login_startup()
    window._service_login_startup()
    clock[0] += 20
    window._service_login_startup()
    window.processor.start.assert_called_once()
    started = window.processor.start.call_args.kwargs
    assert started["input_device_endpoint_id"] == "capture-A"
    assert started["output_device_endpoint_id"] == "render-A"
    assert window._login_startup_deadline is None
    assert window.stop_btn_action.isEnabled() and not window.start_btn_action.isEnabled()


def test_missing_endpoint_waits_without_selecting_same_name_replacement(startup_window):
    window, clock, devices = startup_window
    devices["input"] = [_endpoint("Mic", "capture-B")]
    window.begin_login_startup()
    window.processor.start.assert_not_called()
    assert window.config.last_input_device_identity.endpoint_id == "capture-A"
    assert window._login_startup_deadline is not None
    # Waiting leaves Stop available to cancel the pending start.
    assert window.stop_btn_action.isEnabled()
    # A reconnect can change the friendly name and ordinal while retaining the endpoint.
    devices["input"] = [_endpoint("Renamed Mic", "capture-A")]
    clock[0] += 2
    window._service_login_startup()
    window.processor.start.assert_called_once()


@pytest.mark.parametrize("unsupported", ["missing_id", "restore_failed", "config_warning"])
def test_unsupported_restoration_stays_stopped(startup_window, unsupported):
    window, _, _ = startup_window
    if unsupported == "missing_id":
        window._login_startup_route[0].endpoint_id = ""
    elif unsupported == "restore_failed":
        window._startup_restore_ready = False
    else:
        window.config.load_warning = "Unreadable config"
    window.begin_login_startup()
    window.processor.start.assert_not_called()
    assert window._login_startup_deadline is None
    assert "stopped" in window._login_startup_message.lower()


def test_wait_is_bounded_and_does_not_retry_after_deadline(startup_window):
    window, clock, devices = startup_window
    devices["output"] = []
    window.begin_login_startup()
    clock[0] += 61
    window._service_login_startup()
    count = devices["lookups"]
    clock[0] += 61
    window._service_login_startup()
    assert devices["lookups"] == count
    window.processor.start.assert_not_called()
    assert "stopped" in window._login_startup_message.lower()


@pytest.fixture
def follow_default_login(startup_window, monkeypatch):
    """A saved Follow-system-default input on a Linux desktop whose only default is AudioForge Mic."""
    window, clock, devices = startup_window
    follow = DeviceIdentity(
        name="Follow system default", is_default=True,
        endpoint_id=FOLLOW_DEFAULT_INPUT_ENDPOINT, direction="input",
    )
    devices["input"] = [_endpoint("Follow system default", FOLLOW_DEFAULT_INPUT_ENDPOINT)]
    window._login_startup_route = (follow, window._login_startup_route[1])
    desktop = SimpleNamespace(default_is_own=True)
    monkeypatch.setattr(device_selection, "sys", SimpleNamespace(platform="linux"))
    monkeypatch.setattr(
        mic_eq_core, "default_source_is_virtual_microphone", lambda: desktop.default_is_own,
        raising=False,
    )
    return window, clock, desktop


def test_login_waits_for_a_microphone_when_the_only_default_is_audioforge_mic(follow_default_login):
    window, clock, desktop = follow_default_login
    window.begin_login_startup()
    for _ in range(30):  # half a minute of retries
        clock[0] += 1
        window._service_login_startup()

    window.processor.start.assert_not_called()
    assert window._login_startup_deadline is not None
    assert window._login_startup_message == "Login waiting for a microphone"
    assert window.stop_btn_action.isEnabled()  # Stop still cancels the wait

    desktop.default_is_own = False  # a late USB or Bluetooth microphone
    clock[0] += 1
    window._service_login_startup()

    window.processor.start.assert_called_once()
    assert window.processor.start.call_args.kwargs["input_device_endpoint_id"] == (
        FOLLOW_DEFAULT_INPUT_ENDPOINT
    )
    assert window._login_startup_deadline is None
    assert window.stop_btn_action.isEnabled() and not window.start_btn_action.isEnabled()


def test_login_stops_at_the_deadline_and_names_the_missing_microphone(follow_default_login):
    window, clock, _ = follow_default_login
    window.begin_login_startup()
    clock[0] += 61
    window._service_login_startup()

    window.processor.start.assert_not_called()
    assert window._login_startup_deadline is None
    assert window._login_startup_message == "Login stopped: no microphone is available"
    assert window.status_message.text == "Login stopped: no microphone is available"


def test_login_with_no_microphone_at_all_waits_for_one_and_says_so_at_the_deadline(startup_window):
    window, clock, devices = startup_window
    devices["input"] = []
    window.begin_login_startup()
    clock[0] += 30
    window._service_login_startup()

    assert window.no_microphone()
    assert window._login_startup_message == "Login waiting for a microphone"
    assert window.status_message.text == "Login waiting for a microphone"
    clock[0] += 31
    window._service_login_startup()

    window.processor.start.assert_not_called()
    assert window._login_startup_deadline is None
    assert window._login_startup_message == "Login stopped: no microphone is available"
    assert window.status_message.text == "Login stopped: no microphone is available"


def test_login_with_a_saved_specific_microphone_starts_at_once_whatever_the_default(
    startup_window, monkeypatch
):
    window, _, _ = startup_window
    monkeypatch.setattr(device_selection, "sys", SimpleNamespace(platform="linux"))
    monkeypatch.setattr(
        mic_eq_core, "default_source_is_virtual_microphone", lambda: True, raising=False
    )

    window.begin_login_startup()

    window.processor.start.assert_called_once()


@pytest.mark.parametrize("cancel", [
    lambda window, _monkeypatch: window.stop_btn_action.trigger(),
    lambda _window, monkeypatch: monkeypatch.setattr(
        login_startup, "registration_state", lambda _: "absent"
    ),
], ids=["stop", "external-opt-out"])
def test_stop_or_opt_out_cancels_pending_start_even_when_audio_was_never_running(startup_window, monkeypatch, cancel):
    window, clock, devices = startup_window
    devices["output"] = []
    window.begin_login_startup()
    cancel(window, monkeypatch)
    devices["output"] = [_endpoint("Cable", "render-A")]
    clock[0] += 2
    window._service_login_startup()
    window.processor.start.assert_not_called()
    assert window._login_startup_deadline is None


def test_no_tray_exits_without_starting_audio_or_showing_window(startup_window, monkeypatch):
    window, clock, _ = startup_window
    window._tray_icon = None
    app_exit = Mock()
    monkeypatch.setattr(main_window.QGuiApplication, "exit", app_exit)
    window.begin_login_startup()
    assert window._login_startup_deadline is not None
    clock[0] += 61
    window._service_login_startup()
    app_exit.assert_called_once_with(1)
    window.processor.start.assert_not_called()
    assert not window.isVisible()
    assert "tray" in window._login_startup_message.lower()


def test_route_edit_cancels_retry_before_persisting_the_explicit_new_route(startup_window):
    window, clock, devices = startup_window
    devices["output"] = []
    window.begin_login_startup()
    devices["output"] = [_endpoint("Chosen Cable", "render-B")]
    window.refresh_btn_action.trigger()
    window.output_choice.setCurrentIndex(0)
    clock[0] += 2
    window._service_login_startup()
    window.processor.start.assert_not_called()
    assert window.config.last_output_device_identity.endpoint_id == "render-B"
    assert window._login_startup_deadline is None


def test_failed_route_preset_cannot_start_audio(startup_window):
    window, _, _ = startup_window
    window.config.auto_apply_device_presets = True
    route_key = window._current_device_route_key()
    assert route_key is not None
    window.config.device_preset_bindings[route_key] = DevicePresetBinding(
        preset_id="builtin:missing"
    )
    window.begin_login_startup()
    window.processor.start.assert_not_called()
    assert "preset" in window._login_startup_message.lower()


def test_login_does_not_open_first_run_setup(startup_window, monkeypatch):
    window, _, _ = startup_window
    window.config.first_run_setup_state = "not_started"
    show_setup = Mock()
    monkeypatch.setattr(window, "_show_first_run_setup", show_setup)
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    monkeypatch.delenv("AUDIOFORGE_SMOKE_TEST", raising=False)
    window._maybe_show_first_run_setup()
    show_setup.assert_not_called()


def test_missing_requested_startup_preset_is_not_authorized_by_last_used_fallback(startup_window):
    window, _, _ = startup_window
    previous_key = next(iter(BUILTIN_PRESETS))
    window.config.startup_preset = "builtin:missing"
    window.config.last_preset = f"builtin:{previous_key}"
    window._restore_from_config()
    assert window.configuration.identity.name == BUILTIN_PRESETS[previous_key].name
    assert not window._startup_restore_ready


def test_error_after_native_start_stops_audio_on_quiet_path(startup_window, monkeypatch):
    window, _, _ = startup_window
    monkeypatch.setattr(
        window, "_apply_latency_compensation_for_current_devices",
        Mock(side_effect=RuntimeError("latency failed")),
    )
    modal = Mock()
    monkeypatch.setattr(main_window.dialogs, "critical", modal)
    assert not window.engine_session.start_now(interactive=False)
    window.processor.start.assert_called_once()
    assert not window.processor.is_running()
    # A quiet start that failed asks nothing and leaves Start, not Stop, on offer.
    modal.assert_not_called()
    assert window.start_btn_action.isEnabled() and not window.stop_btn_action.isEnabled()


@pytest.mark.parametrize("mute_failure", ["before", "after"])
def test_a_quiet_start_whose_mute_cannot_be_set_asks_nothing_and_leaves_start_on_offer(
    startup_window, monkeypatch, mute_failure
):
    window, _, _ = startup_window
    mutes = []

    def set_output_mute(_muted):
        mutes.append(_muted)
        if len(mutes) == (1 if mute_failure == "before" else 2):
            raise OSError("unavailable")

    window.processor.set_output_mute.side_effect = set_output_mute
    modal = Mock(side_effect=AssertionError("Quiet start must not show a modal"))
    monkeypatch.setattr(main_window.dialogs, "critical", modal)

    assert not window.engine_session.start_now(interactive=False)

    # Before the start nothing runs; after it the audio that did start is stopped again.
    assert window.processor.start.call_count == (0 if mute_failure == "before" else 1)
    assert window.processor.stop.call_count == (0 if mute_failure == "before" else 1)
    assert not window.processor.is_running()
    modal.assert_not_called()
    assert window.start_btn_action.isEnabled() and not window.stop_btn_action.isEnabled()


def test_manual_refresh_resumes_route_preset_behavior_after_login_finishes(startup_window):
    window, _, devices = startup_window
    window.begin_login_startup()
    window.stop_btn_action.trigger()
    other = _endpoint("Other Cable", "render-B")
    other_identity = MainWindow._identity_from_device_info(other, "output")
    window.config.last_output_device_identity = other_identity
    window.config.device_preset_bindings[
        build_device_route_key(
            MainWindow._identity_from_device_info(devices["input"][0], "input"), other_identity
        )
    ] = DevicePresetBinding(preset_id="builtin:voice")
    devices["output"] = [other]
    window.refresh_btn_action.trigger()
    assert window.configuration.identity.name == BUILTIN_PRESETS["voice"].name


def test_opt_out_does_not_report_running_audio_as_stopped(startup_window, monkeypatch):
    window, _, _ = startup_window
    window.processor.is_running.side_effect = lambda: True
    shown = []
    window.status_message.changed.connect(lambda: shown.append(window.status_message.text))
    monkeypatch.setattr(login_startup, "set_login_startup", Mock(return_value=True))
    window._on_login_startup_toggled(False)
    assert not any("audio remains stopped" in message.lower() for message in shown)


@pytest.fixture
def packaged_registry(startup_window, monkeypatch):
    """The login-shortcut menu of a frozen copy over a fake registration store."""
    window = startup_window[0]
    registry = {"state": "absent", "calls": [], "error": None}

    def set_login_startup(executable, enabled):
        registry["calls"].append((executable, enabled))
        if registry["error"] is not None:
            raise registry["error"]
        registry["state"] = "configured" if enabled else "absent"
        return True

    monkeypatch.setattr(login_startup, "registration_state", lambda _executable: registry["state"])
    monkeypatch.setattr(login_startup, "set_login_startup", set_login_startup)
    with monkeypatch.context() as frozen:
        frozen.setattr(sys, "frozen", True, raising=False)
        yield window, registry


CONFIGURED_TEXT = (
    "Shortcut configured; Windows may disable it"
    if sys.platform == "win32"
    else "Autostart entry configured"
)


@pytest.mark.parametrize(
    ("state", "checked", "enabled", "text"),
    [
        ("absent", False, True, "No login shortcut configured"),
        ("configured", True, True, CONFIGURED_TEXT),
        ("other", False, False, "Login shortcut belongs to another copy or is unrecognized"),
        ("unreadable", False, False, "Login shortcut could not be read; left unchanged"),
    ],
)
def test_login_shortcut_menu_follows_the_registration_state(
    packaged_registry, state, checked, enabled, text
):
    window, registry = packaged_registry
    registry["state"] = state
    window._refresh_login_startup_action()
    assert window._login_startup_action.isChecked() is checked
    assert window._login_startup_action.isEnabled() is enabled
    assert window._login_startup_status_action.text() == text


def test_login_shortcut_menu_is_disabled_outside_the_packaged_executable(startup_window):
    window = startup_window[0]
    assert not hasattr(sys, "frozen")
    window._refresh_login_startup_action()
    assert not window._login_startup_action.isEnabled()
    assert window._login_startup_status_action.text() == "Login startup requires the packaged executable"


def test_ticking_the_login_shortcut_registers_this_copy(packaged_registry):
    window, registry = packaged_registry
    window._refresh_login_startup_action()
    window._login_startup_action.trigger()
    assert registry["calls"] == [(Path(sys.executable), True)]
    assert window._login_startup_action.isChecked()
    assert window._login_startup_status_action.text() == CONFIGURED_TEXT


def test_failed_login_shortcut_change_is_reported_and_leaves_the_menu_unchanged(packaged_registry):
    window, registry = packaged_registry
    registry["error"] = PermissionError("Startup folder is not writable")
    window._refresh_login_startup_action()
    window._login_startup_action.trigger()
    assert registry["calls"] == [(Path(sys.executable), True)]
    assert window.status_message.text == "Startup folder is not writable"
    assert not window._login_startup_action.isChecked()
    assert window._login_startup_status_action.text() == "No login shortcut configured"


def test_find_identity_index_name_fallback_requires_unique_match():
    from mic_eq.config import DeviceIdentity

    target = DeviceIdentity(name="USB Mic", endpoint_id="old-id", direction="input")
    unique_list: list[DeviceIdentity | None] = [
        DeviceIdentity(name="USB Mic", endpoint_id="new-id", direction="input"),
        DeviceIdentity(name="Other Mic", endpoint_id="other-id", direction="input"),
    ]
    assert device_selection.find_identity_index(unique_list, target, allow_name_fallback=False) == -1
    assert device_selection.find_identity_index(unique_list, target, allow_name_fallback=True) == 0

    duplicate_list: list[DeviceIdentity | None] = [
        DeviceIdentity(name="USB Mic", endpoint_id="new-id-1", direction="input"),
        DeviceIdentity(name="USB Mic", endpoint_id="new-id-2", direction="input"),
    ]
    assert device_selection.find_identity_index(duplicate_list, target, allow_name_fallback=True) == -1


def test_login_startup_uses_unique_name_fallback_after_ten_seconds_and_notifies(startup_window):
    window, clock, devices = startup_window
    # Move the saved microphone to a new USB port (same friendly name, new endpoint ID).
    devices["input"] = [_endpoint("Mic", "capture-MOVED")]
    window.begin_login_startup()
    # Before the 10-second fallback threshold, wait for the exact endpoint ID.
    clock[0] += 5
    window._service_login_startup()
    window.processor.start.assert_not_called()

    # After 10 seconds, unique friendly-name fallback matches and announces it.
    clock[0] += 6
    window._service_login_startup()
    window.processor.start.assert_called_once()
    assert "matched moved device by name" in window.status_message.text

