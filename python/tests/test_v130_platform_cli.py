"""Regression tests for v1.30 CLI args, native tray handoff, WTS registration, and diagnostics enums."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from mic_eq.diagnostics_export import sanitize_v130_runtime
from mic_eq.ui import app_bootstrap, desktop_integration, platform_services
from mic_eq.ui.platform_services import PlatformServicesCoordinator


def test_parse_cli_args_apply_preset_not_headless() -> None:
    cmd = desktop_integration.parse_cli_args(
        ["AudioForge.exe", "--ui-window", "--apply-preset", "Studio Voice"]
    )
    assert cmd.ui_window is True
    assert cmd.apply_preset == "Studio Voice"
    assert cmd.control_command is None
    assert cmd.toggle_mute_shortcut is False

    eq_cmd = desktop_integration.parse_cli_args(
        ["AudioForge.exe", "--apply-preset=Warm Broadcast"]
    )
    assert eq_cmd.apply_preset == "Warm Broadcast"
    assert eq_cmd.control_command is None

    # A flag immediately after --apply-preset must not be swallowed as the preset name.
    missing_cmd = desktop_integration.parse_cli_args(
        ["AudioForge.exe", "--apply-preset", "--ui-window"]
    )
    assert missing_cmd.ui_window is True
    assert missing_cmd.apply_preset is None

    # Headless --preset still maps to control_command.
    headless = desktop_integration.parse_cli_args(["AudioForge.exe", "--preset", "Podcast"])
    assert headless.control_command == desktop_integration.SET_PRESET_COMMAND
    assert headless.control_payload == {"preset": "Podcast"}
    assert headless.apply_preset is None


def test_strip_bootstrap_args_removes_apply_preset_value() -> None:
    stripped = app_bootstrap._strip_bootstrap_args(
        [
            "AudioForge.exe",
            "--ui-window",
            "--apply-preset",
            "Studio",
            "--login-startup",
            "--apply-preset=Other",
            "--tray-host",
            "extra",
        ]
    )
    assert stripped == ["AudioForge.exe", "extra"]


def test_ui_window_pipe_name_and_lock_name_are_scoped() -> None:
    pipe = desktop_integration.ui_window_pipe_name()
    lock = desktop_integration.ui_window_lock_name()
    assert pipe.startswith("AudioForge.UiWindow.v1.")
    assert lock.startswith("AudioForge.UiWindow.")
    assert lock.endswith(".lock")
    assert pipe != desktop_integration.SINGLE_INSTANCE_SERVER


def test_single_instance_forwards_when_listen_fails_against_live_native_tray(
    qapp, tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    lock_path = tmp_path / "native-tray.lock"
    coord = desktop_integration.SingleInstanceCoordinator(
        server_name="AudioForge.Test.NativeTrayPipe",
        lock_path=lock_path,
    )
    monkeypatch.setattr(coord, "_listen_for_activation", lambda: False)
    requested: list[bool] = []
    monkeypatch.setattr(coord, "_request_activation", lambda: requested.append(True) or True)

    status = coord.acquire(activate_existing=True)
    assert status == coord.FORWARDED
    assert requested == [True]
    assert coord._lock_file is None

    # When no live peer responds, acquire still fails closed.
    monkeypatch.setattr(coord, "_request_activation", lambda: False)
    assert coord.acquire(activate_existing=True) == coord.FAILED
    assert coord._lock_file is None


def test_diagnostics_v130_enum_allowlists_match_apo_names() -> None:
    for slot in ("none", "efx", "sfx", "mfx", "unknown", "other"):
        cleaned = sanitize_v130_runtime({"apo_slot": slot.upper()})
        assert cleaned["apo_slot"] == slot

    for status in (
        "unloaded",
        "active",
        "bypass",
        "fault_passthrough",
        "fault passthrough",
        "disabled",
        "unknown",
        "other",
    ):
        cleaned = sanitize_v130_runtime({"apo_status": status.upper()})
        assert cleaned["apo_status"] == status

    stale = sanitize_v130_runtime({"apo_slot": "slot_a", "apo_status": "faulted"})
    assert stale["apo_slot"] == "other"
    assert stale["apo_status"] == "other"


def test_platform_services_registers_and_unregisters_wts_notifications(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    registered: list[int] = []
    unregistered: list[int] = []
    monkeypatch.setattr(
        platform_services,
        "register_wts_notifications",
        lambda hwnd: registered.append(hwnd) or True,
    )
    monkeypatch.setattr(
        platform_services,
        "unregister_wts_notifications",
        lambda hwnd: unregistered.append(hwnd),
    )

    app = SimpleNamespace(
        filters=[],
        installNativeEventFilter=lambda f: None,
        removeNativeEventFilter=lambda f: None,
    )
    window = SimpleNamespace(winId=lambda: 0x2468)

    coord = PlatformServicesCoordinator(core=SimpleNamespace(), is_windows=True)
    assert coord.install_power_filter(app, window=window) is True
    assert registered == [0x2468]
    assert coord._wts_hwnd == 0x2468

    # Repeated install does not register twice.
    assert coord.install_power_filter(app, window=window) is True
    assert registered == [0x2468]

    coord.uninstall_power_filter(app)
    assert unregistered == [0x2468]
    assert coord._wts_hwnd == 0


def test_wire_ipc_commands_registers_show_and_deferred_quit(
    qapp, monkeypatch: pytest.MonkeyPatch
) -> None:
    json_handlers: dict[str, Any] = {}
    plain_handlers: dict[str, Any] = {}
    instance = SimpleNamespace(
        set_command_callback=lambda cmd, fn: plain_handlers.__setitem__(cmd, fn),
        set_json_command_callback=lambda cmd, fn: json_handlers.__setitem__(cmd, fn),
    )
    dispatched: list[tuple[str, dict[str, Any]]] = []
    window = SimpleNamespace(
        _handle_ipc_command=lambda cmd, payload: dispatched.append((cmd, payload)) or {"ok": True}
    )

    scheduled: list[Any] = []
    monkeypatch.setattr(
        app_bootstrap.QTimer,
        "singleShot",
        lambda _ms, fn: scheduled.append(fn),
    )

    app_bootstrap._wire_ipc_commands(instance, window)  # type: ignore[arg-type]
    assert "show" in json_handlers
    assert "quit" in json_handlers

    show_reply = json_handlers["show"]({"cmd": "show"})
    assert show_reply == {"ok": True}
    assert dispatched == [("show", {"cmd": "show"})]

    quit_reply = json_handlers["quit"]({"cmd": "quit"})
    assert quit_reply == {"ok": True, "command": "quit"}
    assert len(dispatched) == 1
    assert len(scheduled) == 1
    scheduled[0]()
    assert dispatched[-1] == ("quit", {"cmd": "quit"})
