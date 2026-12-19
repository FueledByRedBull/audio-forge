"""Tests for WindowSurface, early ACTION_SPECS shortcuts, MuteHotkeyField single source of truth, and _sample_eq_dynamic."""
# pyright: reportMissingImports=false

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, cast

from PySide6.QtCore import Qt
from PySide6.QtGui import QKeySequence, QWindow
from PySide6.QtQuick import QQuickView
from PySide6.QtWidgets import QWidget

from mic_eq.config import AppConfig
from mic_eq.ui import dialogs
from mic_eq.ui.desktop_integration import MuteHotkeyField
from mic_eq.ui.main_window import MainWindow
from mic_eq.ui.main_window_parts.mute_hotkey import MuteHotkeyMixin
from mic_eq.ui.main_window_parts.shared import DEFAULT_MUTE_HOTKEY
from mic_eq.ui.main_window_parts.window_surface import WindowSurface
from mic_eq.ui.quick_error_screen import show_quick_error
from mic_eq.ui.quick_shell import QuickBridge
from test_quick_shell import _load_config_without_devices


class _FakeStatusMessage:
    def __init__(self) -> None:
        self.messages: list[str] = []

    def showMessage(self, text: str, _timeout_ms: int = 0) -> None:
        self.messages.append(text)


class _FakeAction:
    def __init__(self, *, checked: bool = False) -> None:
        self._checked = checked
        self.text = ""
        self.tooltip = ""
        self.changed = SimpleNamespace(emit=lambda: None)

    def isChecked(self) -> bool:
        return self._checked

    def setChecked(self, checked: bool) -> None:
        self._checked = bool(checked)

    def blockSignals(self, _block: bool) -> bool:
        return False

    def setText(self, text: str) -> None:
        self.text = text

    def setToolTip(self, tip: str) -> None:
        self.tooltip = tip


class _FakeHotkey:
    instances: list["_FakeHotkey"] = []
    fail_for: set[str] = set()

    def __init__(self, shortcut: str, *_args) -> None:
        self.shortcut = shortcut
        self.unregistered = False
        _FakeHotkey.instances.append(self)

    def register(self) -> tuple[bool, str]:
        if self.shortcut in _FakeHotkey.fail_for:
            return False, "already in use"
        return True, ""

    def unregister(self) -> None:
        self.unregistered = True


class _HotkeyHarness(MuteHotkeyMixin):
    def __init__(self, *, configured: str = "") -> None:
        self.config = AppConfig(mute_hotkey=configured, mute_hotkey_mode="toggle")
        self.status_message = _FakeStatusMessage()
        self._mute_hotkey = None
        self._mute_hotkey_action = _FakeAction(checked=bool(configured))
        self.mute_hotkey_field = MuteHotkeyField(
            None,
            self.config.mute_hotkey or DEFAULT_MUTE_HOTKEY,
            on_capture=cast(Any, self)._on_mute_hotkey_capture,
            on_chosen=cast(Any, self)._choose_mute_hotkey,
        )

    def _save_config_safely(self) -> bool:
        return True

    def _save_preference(self, message: str) -> None:
        self.status_message.showMessage(message, 3000)


class _FakeGraphModel:
    def __init__(self, initial: list[float] | None = None) -> None:
        self.dynamic_gains_db: list[float] = list(initial or [0.0] * 10)
        self.calls: list[list[float] | None] = []

    def set_dynamic_gains(self, gains: list[float] | None) -> None:
        self.calls.append(list(gains) if gains is not None else None)
        self.dynamic_gains_db = [0.0] * 10 if gains is None else list(gains)


class _DynamicEqBridgeHarness:
    def __init__(
        self,
        *,
        has_dynamic: bool,
        running: bool,
        page_index: int,
        eq_index: int | None = 3,
        initial_gains: list[float] | None = None,
        returned_gains: list[float] | None = None,
    ) -> None:
        self.calls = 0
        self._returned_gains = returned_gains if returned_gains is not None else [-1.5] + [0.0] * 9
        self._page_index = page_index
        self._running = running
        graph = _FakeGraphModel(initial_gains)
        self._model = {"eq": {"curve": graph}}
        self.graph = graph

        def getter():
            self.calls += 1
            return list(self._returned_gains)

        page = SimpleNamespace(currentIndex=lambda: self._page_index)
        processor = SimpleNamespace(
            is_running=lambda: self._running,
            get_eq_dynamic_gains_db=getter,
        )
        window_kwargs: dict[str, Any] = {
            "eq_state": SimpleNamespace(has_dynamic_bands=has_dynamic),
            "processor": processor,
            "shell_page": page,
        }
        if eq_index is not None:
            window_kwargs["EQUALIZER_PAGE_INDEX"] = eq_index
        self._window = SimpleNamespace(**window_kwargs)


def test_window_surface_delegates_before_and_after_show_quick_error(qapp, monkeypatch) -> None:
    _load_config_without_devices(monkeypatch)
    window = MainWindow()
    try:
        assert isinstance(window.window_surface, WindowSurface)
        assert not window.window_surface.has_error_screen
        assert not window.window_surface.is_quick_failed
        assert window.window_surface.dialog_parent_widget() is None
        assert "error_screen" not in vars(window)
        assert window.surface() is window
        assert window.window_surface.handle() is window
        assert window.quick_view_failure is None
        assert window.quick_view_graphics_api == "not_applicable"
        assert not dialogs._quick_failed(window)

        window.show()
        assert window.isVisible()
        assert QQuickView.isVisible(window)

        # Backward-compatible setter/getter round-trip before attaching an error screen.
        window.quick_view_failure = "temporary_failure"
        assert window.window_surface.quick_view_failure == "temporary_failure"
        assert window.window_surface.is_quick_failed
        assert window.__dict__["quick_view_failure"] == "temporary_failure"
        assert dialogs._quick_failed(window)
        window.quick_view_failure = None
        assert not window.window_surface.is_quick_failed
        assert not dialogs._quick_failed(window)

        show_quick_error(window, "scene_graph_error", "adapter lost", graphics_api="software")
        screen = window.error_screen
        assert isinstance(screen, QWidget)
        assert window.window_surface.has_error_screen
        assert window.window_surface.is_quick_failed
        assert window.window_surface.error_screen is screen
        assert window.window_surface.dialog_parent_widget() is screen
        assert window.__dict__["error_screen"] is screen
        assert window.quick_view_failure == "scene_graph_error"
        assert window.quick_view_graphics_api == "software"
        assert window.surface() is screen.windowHandle()
        assert window.window_surface.handle() is screen.windowHandle()
        assert not QQuickView.isVisible(window)
        assert window.isVisible()

        # Window state calls act on the attached error screen handle.
        window.setWindowState(Qt.WindowState.WindowMaximized)
        assert window.windowState() == Qt.WindowState.WindowMaximized
        assert window.window_surface.windowState() == Qt.WindowState.WindowMaximized
        assert not window.isMinimized()

        # dialogs._quick_failed and _plain_parent resolve via window_surface (including transient children).
        child = QWindow()
        child.setTransientParent(window)
        try:
            assert dialogs._quick_failed(window)
            assert dialogs._quick_failed(child)
            prompt = dialogs.MessageDialog(window, "Notice", "Hello")
            assert prompt.plain is True
            assert prompt._plain_parent() is screen
        finally:
            child.deleteLater()

        window.hide()
        assert not window.isVisible()
        assert not screen.isVisible()
    finally:
        window.hide()


def test_dialogs_fall_back_to_dict_for_plain_qwindow_without_window_surface(qapp) -> None:
    host = QWindow()
    fallback_widget = QWidget()
    try:
        assert not dialogs._quick_failed(host)
        host.__dict__["quick_view_failure"] = "legacy_double"
        host.__dict__["error_screen"] = fallback_widget
        assert dialogs._quick_failed(host)
        dialog = dialogs.MessageDialog(host, "Notice", "Hello")
        assert dialog.plain is True
        assert dialog._plain_parent() is fallback_widget
    finally:
        host.deleteLater()
        fallback_widget.deleteLater()


def test_action_spec_shortcuts_registered_before_quick_bridge_runs(qapp, monkeypatch, tmp_path) -> None:
    _load_config_without_devices(monkeypatch)

    def fail_bridge(_self, _window):
        raise RuntimeError("bridge exploded before building model")

    monkeypatch.setattr("mic_eq.ui.quick_shell.QuickBridge._build_model", fail_bridge)
    window = MainWindow()
    try:
        assert window.quick_view_failure == "bridge_failed"
        assert "quick_bridge" not in vars(window)

        mute_action = window.user_mute_checkbox_action
        assert mute_action.shortcut() == QKeySequence("Ctrl+M")
        assert mute_action.autoRepeat() is False
        assert mute_action in window.window_actions
        assert window.error_screen is not None
        assert mute_action in window.error_screen.actions()
    finally:
        window.hide()


def test_mute_hotkey_field_is_single_source_of_truth(monkeypatch) -> None:
    _FakeHotkey.instances.clear()
    _FakeHotkey.fail_for.clear()
    monkeypatch.setattr("mic_eq.ui.main_window_parts.mute_hotkey.GlobalMuteHotkey", _FakeHotkey)

    harness: Any = _HotkeyHarness(configured="")
    assert not hasattr(harness, "_mute_hotkey_key")
    assert harness.mute_hotkey_field.shortcut == DEFAULT_MUTE_HOTKEY
    assert harness.config.mute_hotkey == ""

    # Toggle on uses the field's shortcut and stores it in config.
    harness._on_mute_hotkey_toggled(True)
    assert harness.config.mute_hotkey == DEFAULT_MUTE_HOTKEY
    assert harness.mute_hotkey_field.shortcut == DEFAULT_MUTE_HOTKEY
    assert harness._mute_hotkey is not None
    assert harness._mute_hotkey.shortcut == DEFAULT_MUTE_HOTKEY

    # Choose a new shortcut updates field and config without any shadow attribute.
    error = harness._choose_mute_hotkey("Ctrl+Shift+F9")
    assert error == ""
    assert harness.config.mute_hotkey == "Ctrl+Shift+F9"
    assert harness.mute_hotkey_field.shortcut == "Ctrl+Shift+F9"
    assert "Ctrl+Shift+F9" in harness._mute_hotkey_action.text
    assert not hasattr(harness, "_mute_hotkey_key")

    # Toggle off clears config.mute_hotkey while keeping the field's chosen key.
    harness._on_mute_hotkey_toggled(False)
    assert harness.config.mute_hotkey == ""
    assert harness.mute_hotkey_field.shortcut == "Ctrl+Shift+F9"

    # Toggle back on re-registers the key owned by the field.
    harness._on_mute_hotkey_toggled(True)
    assert harness.config.mute_hotkey == "Ctrl+Shift+F9"
    assert harness._mute_hotkey is not None
    assert harness._mute_hotkey.shortcut == "Ctrl+Shift+F9"

    # Refused shortcut keeps previous active key intact.
    _FakeHotkey.fail_for.add("Ctrl+Alt+X")
    assert "not available" in harness._choose_mute_hotkey("Ctrl+Alt+X")
    assert harness.config.mute_hotkey == "Ctrl+Shift+F9"
    assert harness.mute_hotkey_field.shortcut == "Ctrl+Shift+F9"

    # Reset while on chooses and persists DEFAULT_MUTE_HOTKEY.
    harness._reset_mute_hotkey()
    assert harness.config.mute_hotkey == DEFAULT_MUTE_HOTKEY
    assert harness.mute_hotkey_field.shortcut == DEFAULT_MUTE_HOTKEY

    # Reset while off updates the field only and leaves config.mute_hotkey empty.
    harness._on_mute_hotkey_toggled(False)
    harness._show_mute_hotkey_key("Ctrl+Alt+K")
    assert harness.mute_hotkey_field.shortcut == "Ctrl+Alt+K"
    assert harness.config.mute_hotkey == ""
    harness._reset_mute_hotkey()
    assert harness.mute_hotkey_field.shortcut == DEFAULT_MUTE_HOTKEY
    assert harness.config.mute_hotkey == ""
    assert DEFAULT_MUTE_HOTKEY in harness._mute_hotkey_action.text
    assert not hasattr(harness, "_mute_hotkey_key")


def test_sample_eq_dynamic_clears_when_stopped_and_polls_overview_and_eq() -> None:
    # Stopped processor clears existing dynamic gains and does not poll.
    stopped = _DynamicEqBridgeHarness(
        has_dynamic=True,
        running=False,
        page_index=0,
        initial_gains=[-2.0] + [0.0] * 9,
    )
    QuickBridge._sample_eq_dynamic(stopped)  # type: ignore[arg-type]
    assert stopped.calls == 0
    assert stopped.graph.calls == [None]
    assert not any(stopped.graph.dynamic_gains_db)

    # Disabling dynamic EQ also clears existing gains without polling.
    disabled = _DynamicEqBridgeHarness(
        has_dynamic=False,
        running=True,
        page_index=3,
        initial_gains=[-1.0] + [0.0] * 9,
    )
    QuickBridge._sample_eq_dynamic(disabled)  # type: ignore[arg-type]
    assert disabled.calls == 0
    assert disabled.graph.calls == [None]

    # Overview (0) polls live dynamic gains.
    overview = _DynamicEqBridgeHarness(has_dynamic=True, running=True, page_index=0)
    QuickBridge._sample_eq_dynamic(overview)  # type: ignore[arg-type]
    assert overview.calls == 1
    assert overview.graph.dynamic_gains_db[0] == -1.5

    # Equalizer (3) polls live dynamic gains.
    equalizer = _DynamicEqBridgeHarness(has_dynamic=True, running=True, page_index=3)
    QuickBridge._sample_eq_dynamic(equalizer)  # type: ignore[arg-type]
    assert equalizer.calls == 1
    assert equalizer.graph.dynamic_gains_db[0] == -1.5

    # Health (1) and Settings (2) are skipped.
    for other_page in (1, 2):
        other = _DynamicEqBridgeHarness(has_dynamic=True, running=True, page_index=other_page)
        QuickBridge._sample_eq_dynamic(other)  # type: ignore[arg-type]
        assert other.calls == 0
        assert other.graph.calls == []

    # Fallback default EQUALIZER_PAGE_INDEX (1) still works when window omits it.
    fallback = _DynamicEqBridgeHarness(has_dynamic=True, running=True, page_index=1, eq_index=None)
    QuickBridge._sample_eq_dynamic(fallback)  # type: ignore[arg-type]
    assert fallback.calls == 1
