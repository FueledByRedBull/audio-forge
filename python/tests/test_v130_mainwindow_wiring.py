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
