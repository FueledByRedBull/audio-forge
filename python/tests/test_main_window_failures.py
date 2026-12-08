"""Failures and leftovers around the main window: logged, kept, or cleaned up."""

from __future__ import annotations

import logging
from typing import Any

import pytest
import shiboken6
from PySide6.QtCore import QCoreApplication, QEvent, Qt, Signal
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import QSystemTrayIcon

from mic_eq.ui import dialogs, main_window
from mic_eq.ui.desktop_integration import activate_window
from mic_eq.ui.main_window import MainWindow
from mic_eq.ui.quick_scene import DialogCode, SceneDialog
from test_eq_editing_state import eq_control
from test_quick_shell import _load_config_without_devices


class _BrokenProcessor:
    """The real processor, except for the calls named in `broken`."""

    def __init__(self, real: Any, *broken: str) -> None:
        self._real = real
        self._broken = set(broken)

    def __getattr__(self, name: str):
        if name in self._broken:
            def fail(*_args, **_kwargs):
                raise RuntimeError(f"{name} failed")

            return fail
        return getattr(self._real, name)


@pytest.mark.parametrize(
    ("method", "argument", "failing_call"),
    [
        ("_apply_input_channel_mode", "phase_safe_mono", "set_input_channel_mode"),
        ("_apply_input_cleanup_mode", "off", "set_input_cleanup_mode"),
        ("_on_user_mute_toggled", True, "set_output_mute"),
    ],
)
def test_a_processor_call_that_fails_is_logged_above_debug(
    isolated_main_window, caplog, method, argument, failing_call
):
    window: Any = isolated_main_window
    window.processor = window.engine_session.processor = _BrokenProcessor(window.processor, failing_call)
    caplog.set_level(logging.INFO)

    getattr(window, method)(*(() if argument is None else (argument,)))

    assert any(
        r.levelno >= logging.WARNING and r.exc_info and f"{failing_call} failed" in str(r.exc_info[1])
        for r in caplog.records
    )


@pytest.mark.parametrize(
    ("name", "target", "raising"),
    [
        ("Kept Sound", "mic_eq.ui.main_window_parts.presets.load_preset", True),
        # The real ``open`` inside ``load_preset`` fails; its error arrives wrapped in PresetValidationError.
        ("Locked Sound", "mic_eq.config_parts.presets.open", False),
    ],
    ids=["unreadable-preset", "locked-while-loading"],
)
def test_an_unreadable_last_preset_is_kept_for_the_next_launch(
    qapp, monkeypatch, tmp_path, name, target, raising
):
    from mic_eq.config import load_config
    from mic_eq.config_parts import shared

    monkeypatch.setattr(shared, "_config_base_dir", lambda: tmp_path)
    monkeypatch.setattr(main_window, "list_input_devices", lambda: [])
    monkeypatch.setattr(main_window, "list_output_devices", lambda: [])

    window = MainWindow()
    try:
        preset = window.configuration.current
        preset.name = name
        filepath = window._save_preset_file(preset)
        assert filepath is not None
    finally:
        window.close()
        window.deleteLater()
        qapp.processEvents()

    def locked(*_args, **_kwargs):
        raise PermissionError(32, "being used by another process")

    monkeypatch.setattr(target, locked, raising=raising)
    restored = MainWindow()
    try:
        assert restored.config.last_preset == str(filepath)
        assert "Could not restore the previous preset" in (restored.config.load_warning or "")
    finally:
        restored.close()
        restored.deleteLater()
        qapp.processEvents()
    assert load_config().last_preset == str(filepath)


class _CountingTray(QSystemTrayIcon):
    def __init__(self) -> None:
        super().__init__()
        self.tooltips: list[str] = []

    def setToolTip(self, tip: str) -> None:
        self.tooltips.append(tip)
        super().setToolTip(tip)


def test_the_tray_tooltip_is_only_rewritten_when_its_text_changes(isolated_main_window):
    window: Any = isolated_main_window
    tray = _CountingTray()
    window._tray_icon = tray

    for _ in range(4):
        window._update_session_summary()
    assert len(tray.tooltips) == 1

    window.engine_session.set_user_muted(True)
    window._update_session_summary()
    assert len(tray.tooltips) == 2 and "Muted" in tray.tooltips[-1]


class _ProvisionalSettingsDialog(SceneDialog):
    """Stands in for a setup dialog: rejecting it puts the earlier setting back."""

    def __init__(self, owner, restore) -> None:
        super().__init__(owner)
        self._restore = restore

    def reject(self) -> None:
        self._restore()
        super().reject()


@pytest.mark.parametrize("under_a_message_box", [False, True], ids=["bare", "under a message box"])
def test_quitting_from_the_tray_rolls_back_a_setup_dialog_before_asking_to_save(
    isolated_main_window, monkeypatch, under_a_message_box
):
    window: Any = isolated_main_window
    gain = eq_control(window, "gain", 4)
    saved_gain = gain.value
    gain.setValue(saved_gain + 6.0)  # the dialog's provisional candidate
    assert window.configuration.identity.modified
    prompts: list[str] = []

    def question(_parent, title, *_args, **_kwargs):
        prompts.append(title)
        return "Discard"

    monkeypatch.setattr(dialogs, "question", question)
    monkeypatch.setattr(QGuiApplication, "quit", staticmethod(lambda: None))
    dialog = _ProvisionalSettingsDialog(window, lambda: gain.setValue(saved_gain))
    dialog.show()
    box = dialogs.MessageDialog(dialog, "Setup", "Something went wrong", icon="warning") if under_a_message_box else None
    try:
        if box is not None:
            box.show()
            assert box.window is not None and box.window.isVisible()
            assert box.window.transientParent() is dialog
        window._quit_from_tray()
        if box is not None:
            QCoreApplication.processEvents()
            assert box.window is not None and not box.window.isVisible()
    finally:
        if box is not None:
            box.close()
        dialog.hide()

    if not under_a_message_box:
        assert prompts == []
    assert gain.value == saved_gain


def test_a_second_launch_brings_a_maximized_error_screen_back_maximized(qapp, monkeypatch, tmp_path):
    _load_config_without_devices(monkeypatch)
    monkeypatch.setattr("mic_eq.ui.quick_shell.QML_DIR", tmp_path)  # the scene cannot load
    window = MainWindow()
    try:
        surface = window.surface()
        assert surface is not window
        window.showMaximized()
        # Minimized from the title bar: the system keeps the maximized state under it.
        surface.setWindowStates(Qt.WindowState.WindowMaximized | Qt.WindowState.WindowMinimized)

        activate_window(window)  # a second launch, or Show AudioForge in the tray menu

        assert window.windowState() == Qt.WindowState.WindowMaximized
    finally:
        window.hide()


class _FakeSetupDialog(SceneDialog):
    """A real dialog window that returns from exec() at once; the heavy setup dialogs are not under test."""

    setup_applied = Signal(str)
    auto_eq_applied = Signal(object)

    def __init__(self, parent, *_args, **_kwargs) -> None:
        super().__init__(parent)

    def exec(self) -> int:
        return int(DialogCode.Rejected)


@pytest.mark.parametrize(
    ("dialog_name", "opener"),
    [
        ("VoiceSetupDialog", "_on_auto_voice_setup_clicked"),
        ("CalibrationDialog", "_on_auto_eq_clicked"),
        ("FirstRunSetupDialog", "_show_first_run_setup"),
    ],
)
def test_a_setup_dialog_is_destroyed_once_it_closes(
    isolated_main_window, monkeypatch, dialog_name, opener
):
    window: Any = isolated_main_window
    opened: list[_FakeSetupDialog] = []

    def make(parent, *args, **kwargs) -> _FakeSetupDialog:
        opened.append(_FakeSetupDialog(parent, *args, **kwargs))
        return opened[-1]

    monkeypatch.setattr(f"mic_eq.ui.main_window_parts.setup_dialogs.{dialog_name}", make)

    getattr(window, opener)()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)

    assert len(opened) == 1 and not shiboken6.isValid(opened[0])

