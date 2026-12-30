"""Regression tests for MainWindow v1.30 wiring: Direct APO sync, tray handoff, power suspend, and IPC."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest

from mic_eq.ui.engine_session import MuteApplied, SessionView
from mic_eq.ui.main_window import MainWindow, _WindowConfigurationHost
from mic_eq.ui.main_window_parts import desktop as desktop_mod


def test_hide_to_tray_resident_host_sends_window_closing_without_spawning(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sent: list[str] = []
    monkeypatch.setattr(desktop_mod, "send_ipc_command", lambda cmd: sent.append(cmd) or True)

    fake_app = SimpleNamespace(quit=Mock())
    monkeypatch.setattr(desktop_mod.QGuiApplication, "instance", lambda: fake_app)

    apo = SimpleNamespace(
        is_alive=lambda: True,
        launch_native_tray=Mock(side_effect=AssertionError("must not spawn duplicate tray")),
    )
    owner: Any = SimpleNamespace(
        _tray_icon=SimpleNamespace(showMessage=Mock()),
        apo_transport=apo,
        config=SimpleNamespace(processing_transport="direct_apo"),
        _resident_tray_host=True,
        _quitting=False,
        _shutdown=Mock(),
        hide=Mock(),
        status_message=Mock(),
    )

    MainWindow._hide_to_tray(owner)
    assert sent == ["window-closing"]
    assert owner._quitting is True
    owner._shutdown.assert_called_once()
    fake_app.quit.assert_called_once()
    apo.launch_native_tray.assert_not_called()
    owner.hide.assert_not_called()


def test_hide_to_tray_standalone_releases_lock_before_launching_native_tray(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    order: list[str] = []
    fake_app = SimpleNamespace(quit=Mock())
    monkeypatch.setattr(desktop_mod.QGuiApplication, "instance", lambda: fake_app)

    si = SimpleNamespace(
        close=lambda: order.append("si.close"),
        acquire=lambda *, activate_existing=False: order.append(
            f"si.acquire:{activate_existing}"
        ),
    )
    apo = SimpleNamespace(
        is_alive=lambda: True,
        launch_native_tray=lambda **_kw: (
            order.append("launch_native_tray") or SimpleNamespace(ok=True)
        ),
    )
    owner: Any = SimpleNamespace(
        _tray_icon=SimpleNamespace(showMessage=Mock()),
        apo_transport=apo,
        single_instance=si,
        config=SimpleNamespace(
            processing_transport="direct_apo",
            mute_hotkey="Ctrl+Alt+M",
            mute_hotkey_mode="toggle",
        ),
        _resident_tray_host=False,
        _quitting=False,
        _shutdown=lambda: order.append("shutdown"),
        hide=Mock(),
        status_message=Mock(),
    )

    MainWindow._hide_to_tray(owner)
    assert order == ["si.close", "launch_native_tray", "shutdown"]
    assert owner._quitting is True
    fake_app.quit.assert_called_once()

    # If launch fails, re-acquire single_instance and fall back to Qt hide-to-tray.
    order.clear()
    owner._quitting = False
    owner._hidden_to_tray = False
    apo.launch_native_tray = lambda **_kw: (
        order.append("launch_native_tray") or SimpleNamespace(ok=False)
    )
    MainWindow._hide_to_tray(owner)
    assert order == ["si.close", "launch_native_tray", "si.acquire:False"]
    assert owner._quitting is False
    owner.hide.assert_called_once()
    owner._tray_icon.showMessage.assert_called_once()


def test_direct_apo_sync_on_config_mode_and_mute_events() -> None:
    synced: list[str] = []
    muted_calls: list[bool] = []
    window: Any = SimpleNamespace(
        config=SimpleNamespace(processing_transport="direct_apo"),
        apo_transport=SimpleNamespace(set_output_muted=lambda m: muted_calls.append(m)),
        _note_configuration_preset_change=lambda: None,
        _update_session_summary=lambda: None,
        _update_history_actions=lambda: None,
        _set_processing_mode=lambda mode: synced.append(f"mode:{mode}"),
        _apply_v130_dsp_settings=lambda: synced.append("sync_dsp"),
    )

    host = _WindowConfigurationHost(window)
    host.configuration_changed()
    assert synced == ["sync_dsp"]

    host.set_processing_mode("bypass")
    assert synced == ["sync_dsp", "mode:bypass", "sync_dsp"]

    MainWindow._on_processing_mode_state_changed(window)
    assert synced[-1] == "sync_dsp"

    view = SessionView(
        busy=None,
        user_muted=False,
        mute_reasons=frozenset({"screen_lock"}),
        mute_error=False,
        event=MuteApplied(),
    )
    MainWindow._sync_direct_apo_on_session_event(window, view)
    assert muted_calls == [True]

    # Virtual cable mode does not trigger Direct APO sync.
    synced.clear()
    muted_calls.clear()
    window.config.processing_transport = "virtual_cable"
    host.configuration_changed()
    host.set_processing_mode("normal")
    MainWindow._sync_direct_apo_on_session_event(window, view)
    assert synced == ["mode:normal"]
    assert muted_calls == []


def test_power_suspend_always_releases_while_lock_respects_config() -> None:
    calls: list[str] = []
    owner: Any = SimpleNamespace(
        config=SimpleNamespace(
            power_release_on_lock=False,
            auto_mute_on_screen_lock=False,
        ),
        _suspend_audio_for_power=lambda: calls.append("suspend"),
        _resume_audio_after_power=lambda: calls.append("resume"),
    )

    MainWindow._on_power_suspend(owner)
    assert calls == ["suspend"]

    # Screen lock remains gated by power_release_on_lock.
    calls.clear()
    MainWindow._on_screen_lock_changed(owner, True)
    assert calls == []

    owner.config.power_release_on_lock = True
    MainWindow._on_screen_lock_changed(owner, True)
    MainWindow._on_screen_lock_changed(owner, False)
    assert calls == ["suspend", "resume"]


def test_handle_ipc_command_supports_quit_show_and_set_preset() -> None:
    calls: list[str] = []
    owner: Any = SimpleNamespace(
        config=SimpleNamespace(processing_transport="direct_apo"),
        apo_transport=SimpleNamespace(is_alive=lambda: True),
        processor=SimpleNamespace(is_running=lambda: False),
        configuration=SimpleNamespace(
            load_id=lambda preset_id, remember=True: (
                calls.append(f"load:{preset_id}:{remember}")
                or SimpleNamespace(loaded=True)
            )
        ),
        _note_configuration_preset_change=lambda: calls.append("note_preset"),
        _apply_v130_dsp_settings=lambda: calls.append("apply_v130"),
        _show_from_tray=lambda: calls.append("show"),
        quit_application=lambda: calls.append("quit"),
    )

    preset_reply = MainWindow._handle_ipc_command(
        owner, "set-preset", {"preset": "Studio"}
    )
    assert preset_reply["ok"] is True
    assert calls == ["load:Studio:True", "note_preset", "apply_v130"]

    show_reply = MainWindow._handle_ipc_command(owner, "show")
    assert show_reply["ok"] is True
    assert calls[-1] == "show"

    quit_reply = MainWindow._handle_ipc_command(owner, "quit")
    assert quit_reply["ok"] is True
    assert calls[-1] == "quit"


def test_hide_to_tray_unregisters_hotkey_passes_lock_mutes_and_restores_on_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    order: list[str] = []
    launch_kwargs: list[dict[str, Any]] = []
    fake_app = SimpleNamespace(quit=Mock())
    monkeypatch.setattr(desktop_mod.QGuiApplication, "instance", lambda: fake_app)

    released: list[bool] = []
    si = SimpleNamespace(
        close=lambda: order.append("si.close"),
        acquire=lambda *, activate_existing=False: order.append(
            f"si.acquire:{activate_existing}"
        ),
    )
    apo = SimpleNamespace(
        is_alive=lambda: True,
        launch_native_tray=lambda **kw: (
            launch_kwargs.append(dict(kw))
            or order.append("launch_native_tray")
            or SimpleNamespace(ok=True)
        ),
    )
    owner: Any = SimpleNamespace(
        _tray_icon=SimpleNamespace(showMessage=Mock()),
        apo_transport=apo,
        single_instance=si,
        config=SimpleNamespace(
            processing_transport="direct_apo",
            mute_hotkey="Ctrl+Alt+M",
            mute_hotkey_mode="toggle",
            power_release_on_lock=True,
        ),
        _resident_tray_host=False,
        _quitting=False,
        _unregister_mute_hotkey=lambda: order.append("hotkey.unregister"),
        _register_mute_hotkey=lambda key: order.append(f"hotkey.register:{key}"),
        _shutdown=lambda: order.append("shutdown"),
        surface=lambda: SimpleNamespace(releaseResources=lambda: released.append(True)),
        hide=Mock(),
        status_message=Mock(),
    )

    MainWindow._hide_to_tray(owner)
    assert order == ["hotkey.unregister", "si.close", "launch_native_tray", "shutdown"]
    assert launch_kwargs[0]["lock_mutes"] is True
    assert launch_kwargs[0]["hotkey"] == "Ctrl+Alt+M"
    assert launch_kwargs[0]["wait_ready_timeout_s"] == pytest.approx(
        desktop_mod._NATIVE_TRAY_READY_TIMEOUT_S
    )
    fake_app.quit.assert_called_once()

    # On failure: re-acquires single_instance, re-registers hotkey, hides and releases GPU resources.
    order.clear()
    owner._quitting = False
    owner._hidden_to_tray = False
    apo.launch_native_tray = lambda **_kw: (
        order.append("launch_native_tray") or SimpleNamespace(ok=False)
    )
    MainWindow._hide_to_tray(owner)
    assert order == [
        "hotkey.unregister",
        "si.close",
        "launch_native_tray",
        "si.acquire:False",
        "hotkey.register:Ctrl+Alt+M",
    ]
    assert owner._quitting is False
    owner.hide.assert_called_once()
    assert released == [True]


def test_virtual_cable_hide_to_tray_and_begin_tray_host_release_resources(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    released: list[str] = []
    started: list[bool] = []
    owner: Any = SimpleNamespace(
        _tray_icon=SimpleNamespace(showMessage=Mock()),
        apo_transport=None,
        config=SimpleNamespace(processing_transport="virtual_cable"),
        _resident_tray_host=False,
        _quitting=False,
        _hidden_to_tray=False,
        surface=lambda: SimpleNamespace(releaseResources=lambda: released.append("released")),
        hide=lambda: released.append("hidden"),
        status_message=Mock(),
        _hide_to_tray=lambda: MainWindow._hide_to_tray(owner),
        _maybe_start_audio_on_open=lambda: started.append(True),
    )

    MainWindow.begin_tray_host(owner)
    assert started == [True]
    assert released == ["hidden", "released"]
    owner._tray_icon.showMessage.assert_not_called()


def test_engine_session_tick_respects_recovery_circuit_breaker(qapp) -> None:
    from mic_eq.ui.engine_session import EngineSession

    recovery_calls = 0

    class _SyncTasks:
        threaded = False

        def submit(self, call, done) -> None:
            done(call())

        def wait(self, timeout_ms: int = -1) -> bool:
            _ = timeout_ms
            return True

    def _service_recovery() -> bool:
        nonlocal recovery_calls
        recovery_calls += 1
        return True

    processor = SimpleNamespace(
        service_recovery=_service_recovery,
        get_last_restart_reason=lambda: "",
        get_last_stream_error=lambda: "",
    )
    prepare = SimpleNamespace(
        engine_started=lambda: None,
    )
    allowed = [False]
    session = EngineSession(
        processor,
        _SyncTasks(),
        prepare,  # type: ignore[arg-type]
        recovery_allowed_cb=lambda: allowed[0],
    )

    # Tripped breaker: tick() must skip processor.service_recovery().
    session.tick()
    session.tick()
    assert recovery_calls == 0

    # After reset: recovery resumes immediately.
    allowed[0] = True
    session.tick()
    assert recovery_calls == 1

    # MainWindow._can_attempt_recovery delegates to platform_services breaker.
    tripped = [True]
    win: Any = SimpleNamespace(
        platform_services=SimpleNamespace(
            can_attempt_restart=lambda: not tripped[0],
        )
    )
    assert MainWindow._can_attempt_recovery(win) is False
    tripped[0] = False
    assert MainWindow._can_attempt_recovery(win) is True
