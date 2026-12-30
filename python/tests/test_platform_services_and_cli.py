from __future__ import annotations

import json
import threading
import time
from types import SimpleNamespace
from typing import Any
from uuid import uuid4

import pytest

from mic_eq import mic_eq_core
from mic_eq.ui import desktop_integration
from mic_eq.ui.platform_services import (
    PlatformServicesCoordinator,
    format_used_by_consumers,
)
from mic_eq.ui.win_power_session import (
    PBT_APMRESUMEAUTOMATIC,
    PBT_APMSUSPEND,
    WM_POWERBROADCAST,
    WM_WTSSESSION_CHANGE,
    WTS_SESSION_LOCK,
    WTS_SESSION_UNLOCK,
)


def _server_name() -> str:
    return f"AudioForge.test.cli.{uuid4().hex}"


class _FakeClock:
    def __init__(self, start: float = 100.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class _FakeVolumeLock:
    def __init__(self) -> None:
        self.active = False
        self.target_percent = 80.0
        self.device_hint: str | None = None
        self.restore_count = 0
        self.calls: list[tuple[Any, ...]] = []

    def start(self, device_name_hint: str | None = None, target_percent: float = 100.0) -> bool:
        self.active = True
        self.device_hint = device_name_hint
        self.target_percent = target_percent
        self.calls.append(("start", device_name_hint, target_percent))
        return True

    def set_target_percent(self, target_percent: float) -> None:
        self.target_percent = target_percent
        self.calls.append(("set_target_percent", target_percent))

    def stop(self) -> None:
        self.active = False
        self.calls.append(("stop",))

    def is_active(self) -> bool:
        return self.active

    def snapshot(self) -> dict[str, Any]:
        return {
            "active": self.active,
            "target_percent": self.target_percent,
            "current_percent": self.target_percent,
            "restore_count": self.restore_count,
            "last_external_percent": None,
            "last_message": None,
            "last_error": None,
        }


class _FakeStatusPill:
    def __init__(self) -> None:
        self.updates: list[tuple[bool, str, str, str, str | None]] = []
        self.hidden = 0
        self.closed = 0

    def update(
        self,
        visible: bool,
        corner: str,
        tone: str,
        label: str,
        consumer_app: str | None = None,
    ) -> None:
        self.updates.append((visible, corner, tone, label, consumer_app))

    def hide(self) -> None:
        self.hidden += 1

    def close(self) -> None:
        self.closed += 1


class _FakeCore:
    def __init__(self) -> None:
        self.EventDeltaTrace = mic_eq_core.EventDeltaTrace
        self.RestartCircuitBreaker = mic_eq_core.RestartCircuitBreaker
        self.AppPresetMatcher = mic_eq_core.AppPresetMatcher
        self.consumers: list[tuple[int, str, str]] = []
        self.foreground_game: tuple[int, str, str, bool] | None = None
        self.volume_locks: list[_FakeVolumeLock] = []
        self.pills: list[_FakeStatusPill] = []

    def list_capture_endpoint_consumers(
        self, _endpoint_name_substring: str | None = None
    ) -> list[tuple[int, str, str]]:
        return list(self.consumers)

    def detect_foreground_game(
        self,
        _extra_exes: list[str] | None = None,
        _ignore_exes: list[str] | None = None,
    ) -> tuple[int, str, str, bool] | None:
        return self.foreground_game

    def MicVolumeLock(self) -> _FakeVolumeLock:  # noqa: N802 - matches Rust API
        lock = _FakeVolumeLock()
        self.volume_locks.append(lock)
        return lock

    def NativeStatusPill(self) -> _FakeStatusPill:  # noqa: N802 - matches Rust API
        pill = _FakeStatusPill()
        self.pills.append(pill)
        return pill


class _FakeApp:
    def __init__(self) -> None:
        self.filters: list[Any] = []

    def installNativeEventFilter(self, event_filter: Any) -> None:  # noqa: N802 - Qt API
        self.filters.append(event_filter)

    def removeNativeEventFilter(self, event_filter: Any) -> None:  # noqa: N802 - Qt API
        if event_filter in self.filters:
            self.filters.remove(event_filter)


@pytest.mark.parametrize(
    ("argv", "expected"),
    [
        (["AudioForge.exe", "--mute"], ("mute", {})),
        (["AudioForge.exe", "--unmute"], ("unmute", {})),
        (["AudioForge.exe", "--toggle-mute"], ("toggle-mute", {})),
        (["AudioForge.exe", "--toggle-aec"], ("toggle-aec", {})),
        (["AudioForge.exe", "--preset", "Broadcast"], ("set-preset", {"preset": "Broadcast"})),
        (["AudioForge.exe", "--preset=Podcast"], ("set-preset", {"preset": "Podcast"})),
        (["AudioForge.exe", "--status-json"], ("status", {})),
        (["AudioForge.exe"], None),
        (["AudioForge.exe", "--login-startup"], None),
        (["AudioForge.exe", "--tray-host"], None),
        (["AudioForge.exe", "--ui-window"], None),
    ],
)
def test_parse_cli_control_command(argv, expected):
    assert desktop_integration.parse_cli_control_command(argv) == expected


@pytest.mark.parametrize(
    ("consumers", "expected"),
    [
        ([], ""),
        (["discord.exe"], "Used by: Discord"),
        (["discord.exe", "obs64.exe"], "Used by: Discord, OBS"),
        (
            ["discord.exe", "obs64.exe", "zoom.exe", "chrome.exe"],
            "Used by: Discord, OBS +2",
        ),
        ([r"C:\Apps\ms-teams.exe", "custom_recorder.exe"], "Used by: Teams, Custom Recorder"),
    ],
)
def test_format_used_by_consumers(consumers, expected):
    assert format_used_by_consumers(consumers) == expected


def test_app_preset_rules_debounce_manual_override_and_restore():
    core = _FakeCore()
    clock = _FakeClock(0.0)
    matched: list[str | None] = []
    consumers_seen: list[tuple[tuple[str, ...], str]] = []
    coord = PlatformServicesCoordinator(
        core=core,
        clock=clock,
        is_windows=True,
        on_consumers_changed=lambda c, label: consumers_seen.append((c, label)),
        on_app_preset_matched=matched.append,
    )
    config = SimpleNamespace(
        volume_lock_enabled=True,
        volume_lock_target_percent=75.0,
        app_preset_debounce_secs=2.0,
        app_preset_restore_on_exit=True,
        app_preset_rules=[
            {
                "pattern": "discord.exe",
                "preset_name": "builtin:voice",
                "match_fullscreen_game": False,
                "priority": 10,
                "enabled": True,
            }
        ],
    )
    coord.apply_config(
        config,
        input_device_name="USB Mic",
        baseline_preset_id="builtin:default",
    )

    assert coord.status_snapshot().volume_lock_active is True
    assert coord.status_snapshot().volume_lock_target_percent == 75.0

    # Transient appearance (< 2s) does not trigger a preset switch.
    core.consumers = [(100, "Discord.exe", "Discord")]
    consumers, text, active = coord.poll_consumers_and_rules()
    assert consumers == ("Discord",)
    assert text == "Used by: Discord"
    assert active is None
    assert matched == []

    # Sustained >= 2s triggers the switch.
    clock.advance(2.1)
    _, _, active = coord.poll_consumers_and_rules()
    assert active == "builtin:voice"
    assert matched == ["builtin:voice"]

    # Manual override while Discord stays open is never overwritten.
    coord.note_manual_preset_change("builtin:podcast")
    clock.advance(5.0)
    _, _, active = coord.poll_consumers_and_rules()
    assert active == "builtin:voice"
    assert matched == ["builtin:voice"]

    # Exiting Discord continuously for >= 2s restores the baseline preset.
    core.consumers = []
    coord.poll_consumers_and_rules()
    clock.advance(2.1)
    _, _, active = coord.poll_consumers_and_rules()
    assert active is None
    assert matched[-1] == "builtin:default"
    assert consumers_seen[0] == (("Discord",), "Used by: Discord")


def test_game_mode_status_pill_and_event_trace():
    core = _FakeCore()
    game_events: list[bool] = []
    coord = PlatformServicesCoordinator(
        core=core,
        is_windows=True,
        on_game_mode_changed=game_events.append,
    )
    coord.apply_config(
        SimpleNamespace(
            game_mode_pause_ui=True,
            status_pill_enabled=True,
            status_pill_corner="top-left",
        )
    )

    core.foreground_game = (42, "cs2.exe", "fullscreen", True)
    assert coord.poll_game_mode() is True
    assert coord.poll_game_mode() is True
    core.foreground_game = None
    assert coord.poll_game_mode() is False
    assert game_events == [True, False]

    # Status pill deduplicates identical updates.
    coord.update_status_pill(running=True, muted=False, speaking=True, aec_active=True)
    coord.update_status_pill(running=True, muted=False, speaking=True, aec_active=True)
    coord.update_status_pill(running=True, muted=True)
    pill = core.pills[0]
    assert len(pill.updates) == 2
    assert pill.updates[0] == (True, "top_left", "active", "Live • AEC", None)
    assert pill.updates[1] == (True, "top_left", "muted", "Muted", None)

    coord.record_telemetry_sample(
        uptime_ms=1000,
        input_peak_db=-12.0,
        output_peak_db=-6.0,
        clock_drift_ppm=1.5,
        input_queue_ms=10.0,
        output_queue_ms=10.0,
        delay_resets=0,
        discontinuities=0,
        device_restarts=0,
        queue_overflows=0,
        xruns=0,
    )
    parsed = json.loads(coord.export_event_trace_json())
    assert len(parsed) == 1
    assert isinstance(coord.export_event_trace_summary(), str)

    coord.shutdown()
    assert pill.hidden == 1
    assert pill.closed == 1


def test_screen_lock_auto_mute_and_power_callbacks(qapp):
    core = _FakeCore()
    events: list[tuple[str, Any]] = []
    coord = PlatformServicesCoordinator(
        core=core,
        is_windows=True,
        on_power_suspend=lambda: events.append(("suspend", None)),
        on_power_resume=lambda: events.append(("resume", None)),
        on_screen_lock_changed=lambda locked: events.append(("lock", locked)),
    )
    coord.apply_config(
        SimpleNamespace(
            auto_mute_on_screen_lock=True,
            power_release_on_lock=False,
        )
    )
    app = _FakeApp()
    assert coord.install_power_filter(app) is True
    assert coord.power_filter is not None

    power_filter = coord.power_filter
    messages: list[tuple[int, int]] = []
    power_filter._message_parser = lambda _msg: messages.pop(0)

    messages.append((WM_WTSSESSION_CHANGE, WTS_SESSION_LOCK))
    power_filter.nativeEventFilter(b"windows_generic_MSG", 1)
    assert coord.status_snapshot().screen_locked is True
    assert coord.status_snapshot().auto_muted_by_lock is True

    messages.append((WM_WTSSESSION_CHANGE, WTS_SESSION_UNLOCK))
    power_filter.nativeEventFilter(b"windows_generic_MSG", 1)
    assert coord.status_snapshot().screen_locked is False
    assert coord.status_snapshot().auto_muted_by_lock is False

    # Suspend dispatches immediately; resume is debounced via timer callback.
    power_filter._resume_delay_ms = 0
    messages.append((WM_POWERBROADCAST, PBT_APMSUSPEND))
    power_filter.nativeEventFilter(b"windows_generic_MSG", 1)
    messages.append((WM_POWERBROADCAST, PBT_APMRESUMEAUTOMATIC))
    power_filter.nativeEventFilter(b"windows_generic_MSG", 1)
    power_filter._dispatch_resume()

    assert events == [("lock", True), ("lock", False), ("suspend", None), ("resume", None)]
    coord.uninstall_power_filter(app)
    assert app.filters == []


def test_restart_circuit_breaker_trips_on_three_faults_and_resets():
    core = _FakeCore()
    clock = _FakeClock(10.0)
    coord = PlatformServicesCoordinator(core=core, clock=clock, is_windows=False)

    assert coord.record_restart_attempt() is True
    clock.advance(10.0)
    assert coord.record_restart_attempt() is True
    clock.advance(10.0)
    assert coord.record_restart_attempt() is False

    snap = coord.status_snapshot()
    assert snap.breaker_tripped is True
    assert snap.breaker_failures_in_window == 3

    coord.reset_restart_breaker()
    snap = coord.status_snapshot()
    assert snap.breaker_tripped is False
    assert snap.breaker_failures_in_window == 0


def test_single_instance_json_command_round_trip(qapp, tmp_path):
    server_name = _server_name()
    lock_path = tmp_path / "json-ipc.lock"
    primary = desktop_integration.SingleInstanceCoordinator(
        server_name=server_name, lock_path=lock_path
    )
    client = desktop_integration.SingleInstanceCoordinator(
        server_name=server_name, lock_path=lock_path
    )
    state = {"muted": False, "aec": False, "preset": "Default"}

    primary.set_json_command_callback(
        desktop_integration.STATUS_COMMAND,
        lambda _p: {"ok": True, "alive": True, **state},
    )
    primary.set_json_command_callback(
        desktop_integration.MUTE_COMMAND,
        lambda _p: (state.__setitem__("muted", True) or {"ok": True, "muted": True}),
    )
    primary.set_json_command_callback(
        desktop_integration.UNMUTE_COMMAND,
        lambda _p: (state.__setitem__("muted", False) or {"ok": True, "muted": False}),
    )
    primary.set_json_command_callback(
        desktop_integration.TOGGLE_AEC_COMMAND,
        lambda _p: (
            state.__setitem__("aec", not state["aec"]) or {"ok": True, "aec": state["aec"]}
        ),
    )
    primary.set_json_command_callback(
        desktop_integration.SET_PRESET_COMMAND,
        lambda p: (
            state.__setitem__("preset", str(p["preset"]))
            or {"ok": True, "preset": state["preset"]}
        ),
    )

    try:
        assert primary.acquire() == primary.ACQUIRED
        replies: list[dict[str, Any] | None] = []

        def run_client() -> None:
            replies.append(client.send_json_command({"cmd": "status"}))
            replies.append(client.send_json_command({"cmd": "mute"}))
            replies.append(client.send_json_command({"cmd": "unmute"}))
            replies.append(client.send_json_command({"cmd": "toggle-aec"}))
            replies.append(
                client.send_json_command({"cmd": "set-preset", "name": "Studio Warm"})
            )
            replies.append(client.send_json_command({"cmd": "status"}))

        thread = threading.Thread(target=run_client)
        thread.start()
        deadline = time.monotonic() + 10.0
        while thread.is_alive() and time.monotonic() < deadline:
            qapp.processEvents()
            thread.join(0.01)

        assert not thread.is_alive()
        assert replies[0] == {
            "ok": True,
            "alive": True,
            "muted": False,
            "aec": False,
            "preset": "Default",
        }
        assert replies[1] == {"ok": True, "muted": True}
        assert replies[2] == {"ok": True, "muted": False}
        assert replies[3] == {"ok": True, "aec": True}
        assert replies[4] == {"ok": True, "preset": "Studio Warm"}
        assert replies[5] == {
            "ok": True,
            "alive": True,
            "muted": False,
            "aec": True,
            "preset": "Studio Warm",
        }
    finally:
        client.close()
        primary.close()
        qapp.processEvents()
