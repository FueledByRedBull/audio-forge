"""What the window does when Qt Quick starts without a renderer.

Not collected by the normal run: ``test_quick_no_renderer.py`` runs this file in a
child pytest with ``QT_QUICK_BACKEND=rhi`` on the offscreen platform. That asks for
a hardware backend the offscreen platform cannot give, so Qt logs "Failed to get a
QRhi", leaves the view Ready and emits no ``sceneGraphError``: the blank window.
The process spawn is recorded, not made.
"""
# pyright: reportMissingImports=false
# (the sibling test modules are found by pytest at run time)

from __future__ import annotations

import sys

import pytest
from PySide6.QtCore import QTimer
from PySide6.QtQuick import QQuickView, QQuickWindow
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QPlainTextEdit

from mic_eq.ui import desktop_integration, quick_shell
from mic_eq.ui.desktop_integration import RENDERER_RELAUNCH_ENV, SingleInstanceCoordinator
from mic_eq.ui.main_window import MainWindow
from mic_eq.ui.tray import TrayIcon
from mic_eq.ui.virtual_microphone import VirtualMicrophoneWatch
from quick_child import BusName
from test_quick_shell import _load_config_without_devices

SETTLE_MS = 500  # several checks at the interval below
SURVIVED = 7  # the exit code of an event loop that was still running after SETTLE_MS


@pytest.fixture
def spawned(qapp, monkeypatch):
    _load_config_without_devices(monkeypatch)
    monkeypatch.delenv(RENDERER_RELAUNCH_ENV, raising=False)
    monkeypatch.delenv("AUDIOFORGE_SMOKE_TEST", raising=False)
    monkeypatch.setattr(quick_shell, "RENDERER_CHECK_MS", 20)
    monkeypatch.setattr(quick_shell, "RENDERER_CHECKS", 2)
    commands: list[tuple[list[str], dict[str, str]]] = []
    monkeypatch.setattr(
        desktop_integration.subprocess, "Popen",
        lambda command, env: commands.append((command, env)),
    )
    return commands


def _window() -> MainWindow:
    window = MainWindow()
    # The reproduction: loaded and Ready, but nothing will ever draw it.
    assert isinstance(window, QQuickView) and window.status() == QQuickView.Status.Ready
    return window


def test_a_cancelled_quit_starts_no_copy_and_shows_the_error_screen(spawned, monkeypatch) -> None:
    window = _window()
    # The unsaved-changes prompt answered Cancel.
    monkeypatch.setattr(window.configuration, "confirm_discard", lambda: False)
    window.show()
    QTest.qWait(SETTLE_MS)

    assert spawned == [] and not window._quitting and window.isVisible()
    assert window._interface_snapshot()["classic_reason"] == "no_renderer"


def test_running_audio_is_kept_and_starts_no_copy(spawned) -> None:
    class RunningProcessor:
        def __init__(self, real) -> None:
            self._real = real

        def is_running(self) -> bool:
            return True

        def stop(self) -> None:
            pass

        def __getattr__(self, name: str):
            return getattr(self._real, name)

    window = _window()
    setattr(window, "processor", RunningProcessor(window.processor))
    window.show()
    QTest.qWait(SETTLE_MS)

    assert spawned == [] and window.isVisible()
    assert window._interface_snapshot()["classic_reason"] == "no_renderer"


def test_a_copy_that_was_already_relaunched_shows_the_error_screen(spawned, monkeypatch) -> None:
    monkeypatch.setenv(RENDERER_RELAUNCH_ENV, "1")
    window = _window()
    window.show()
    QTest.qWait(SETTLE_MS)

    assert spawned == []
    assert window._interface_snapshot() == {
        "view": "error", "classic_reason": "no_renderer",
        # Qt Quick's default scene graph backend on each platform.
        "graphics_api": "direct3d11" if sys.platform == "win32" else "opengl",
    }
    assert window.isVisible()


def test_a_start_reported_as_a_scene_graph_error_still_relaunches(spawned) -> None:
    # On Linux a QQuickWindow reports the failed start through sceneGraphError; on Windows
    # it is silent. Both must end in the one software relaunch, not the error screen.
    window = _window()
    window.show()
    window.sceneGraphError.emit(QQuickWindow.SceneGraphError.ContextNotAvailable, "no context")
    QTest.qWait(SETTLE_MS)

    assert len(spawned) == 1


def test_a_window_that_is_not_shown_is_not_judged(spawned) -> None:
    window = _window()
    QTest.qWait(SETTLE_MS)
    assert spawned == [] and "quick_bridge" in window.__dict__

    window.show()
    QTest.qWait(SETTLE_MS)
    assert len(spawned) == 1


def test_a_minimized_window_is_not_judged_until_it_is_restored(spawned) -> None:
    window = _window()
    window.showMinimized()
    QTest.qWait(SETTLE_MS)
    assert window.isMinimized() and spawned == []

    window.showNormal()
    QTest.qWait(SETTLE_MS)
    assert len(spawned) == 1


def test_hiding_the_window_restarts_the_count(spawned, monkeypatch) -> None:
    monkeypatch.setattr(quick_shell, "RENDERER_CHECK_MS", 50)
    monkeypatch.setattr(quick_shell, "RENDERER_CHECKS", 4)
    window = _window()
    for _ in range(2):  # two checks shown, then hidden: never four in a row
        window.show()
        QTest.qWait(130)
        window.hide()
        QTest.qWait(130)
    assert spawned == []

    window.show()
    QTest.qWait(SETTLE_MS)
    assert len(spawned) == 1


def test_the_smoke_test_never_relaunches(spawned, monkeypatch) -> None:
    monkeypatch.setenv("AUDIOFORGE_SMOKE_TEST", "1")
    window = _window()
    window.show()
    QTest.qWait(SETTLE_MS)

    assert spawned == [] and window._interface_snapshot()["view"] == "quick"


def test_start_audio_on_open_waits_for_renderer_so_software_relaunch_runs(spawned, monkeypatch) -> None:
    window = _window()
    window.config.start_audio_on_open = True
    window.config.first_run_setup_state = "completed"
    monkeypatch.setattr(window, "_saved_route_refusal", lambda: "")
    monkeypatch.setattr(window, "_saved_route_absence", lambda **_kw: "")
    monkeypatch.setattr(window, "_select_saved_route", lambda **_kw: "")
    started: list[str] = []
    monkeypatch.setattr(window.engine_session, "request_start", started.append)

    window.show()
    QTest.qWait(SETTLE_MS)

    # Normal auto-start stayed deferred until renderer readiness, allowing the
    # watchdog to relaunch in software rendering without starting live audio first.
    assert started == []
    assert len(spawned) == 1


def _run_until_settled(qapp, window: MainWindow) -> tuple[int, dict]:
    """Run the real event loop; a copy that is still up after SETTLE_MS exits with SURVIVED."""

    state: dict = {}

    def settled() -> None:
        # Read here: aboutToQuit, emitted as the loop ends, shuts every window down.
        tray = window._tray_icon
        state.update(
            visible=window.isVisible(), quitting=window._quitting,
            tray_visible=tray is not None and tray.isVisible(),
            snapshot=window._interface_snapshot(),
            watch_stopped=getattr(window.__dict__.get("virtual_microphone_watch"), "_stopped", None),
        )
        qapp.exit(SURVIVED)

    watchdog = QTimer()
    watchdog.setSingleShot(True)
    watchdog.timeout.connect(settled)
    watchdog.start(SETTLE_MS)
    try:
        return qapp.exec(), state
    finally:
        watchdog.stop()


def _record_save_and_spawn(window: MainWindow, monkeypatch, *, spawn_error: Exception | None) -> list[str]:
    events: list[str] = []
    monkeypatch.setattr(window, "_save_ui_state", lambda: events.append("closeEvent saved") or True)

    def spawn(_command, env):
        events.append("spawn")
        if spawn_error is not None:
            raise spawn_error

    monkeypatch.setattr(desktop_integration.subprocess, "Popen", spawn)
    return events


def _guard(window: MainWindow, tmp_path) -> tuple[SingleInstanceCoordinator, dict]:
    names = {"server_name": f"AudioForge.test.renderer.{id(window)}", "lock_path": tmp_path / "instance.lock"}
    guard = SingleInstanceCoordinator(**names)
    assert guard.acquire() == SingleInstanceCoordinator.ACQUIRED
    setattr(window, "single_instance", guard)
    return guard, names


def _visible_tray(window: MainWindow, *, close_to_tray: bool) -> TrayIcon:
    """A shown tray icon; with close_to_tray a plain close() only hides the window to it."""

    tray = TrayIcon(window.icon(), window, [])
    window._tray_icon = tray
    tray.show()
    assert window._close_to_tray_action is not None
    window._close_to_tray_action.setChecked(close_to_tray)
    return tray


@pytest.mark.parametrize("close_to_tray", [False, True])
def test_the_copy_quits_and_spawns_once_after_the_window_closed(
    spawned, qapp, monkeypatch, tmp_path, close_to_tray
) -> None:
    window = _window()
    events = _record_save_and_spawn(window, monkeypatch, spawn_error=None)
    _visible_tray(window, close_to_tray=close_to_tray)
    _, names = _guard(window, tmp_path)
    setattr(window, "application_bus", BusName(events))
    window.show()

    code, _state = _run_until_settled(qapp, window)

    assert code == 0 and events == ["closeEvent saved", "name released", "spawn"]
    successor = SingleInstanceCoordinator(**names)
    assert successor.acquire() == SingleInstanceCoordinator.ACQUIRED  # the new copy can take the guard
    successor.close()


@pytest.mark.parametrize(
    ("close_to_tray", "spawn_error"),
    [(False, OSError("blocked")), (True, OSError("blocked"))],
    ids=["os-error", "os-error-in-tray-mode"],
)
def test_a_spawn_that_fails_keeps_the_app_and_its_guard_and_shows_the_error_screen(
    spawned, qapp, monkeypatch, tmp_path, close_to_tray, spawn_error
) -> None:
    window = _window()
    events = _record_save_and_spawn(window, monkeypatch, spawn_error=spawn_error)
    guard, names = _guard(window, tmp_path)
    setattr(window, "application_bus", BusName(events))
    _visible_tray(window, close_to_tray=close_to_tray)
    setattr(window, "virtual_microphone_watch", VirtualMicrophoneWatch())
    window.config.mute_hotkey = "Ctrl+Alt+M"
    registered: list[str] = []
    monkeypatch.setattr(window, "_unregister_mute_hotkey", lambda: None)
    monkeypatch.setattr(window, "_register_mute_hotkey", lambda shortcut: registered.append(shortcut) or True)
    window.show()

    code, state = _run_until_settled(qapp, window)

    assert code == SURVIVED  # nothing quit the app
    # The shown window is saved once more as the loop ends, which is what a real quit does.
    assert events == ["closeEvent saved", "name released", "spawn", "name taken back", "closeEvent saved"]
    assert state["visible"] and not state["quitting"]
    assert state["snapshot"]["view"] == "error" and state["snapshot"]["classic_reason"] == "no_renderer"
    assert state["tray_visible"] and registered == ["Ctrl+Alt+M"]
    assert state["watch_stopped"] is False  # the close stopped the microphone watch; the kept app needs it
    shown = window.error_screen.findChild(QPlainTextEdit)
    assert shown is not None and "could not restart itself with software rendering" in shown.toPlainText()
    rival = SingleInstanceCoordinator(**names)
    assert rival.acquire(activate_existing=False) == SingleInstanceCoordinator.ALREADY_RUNNING
    guard.close()
