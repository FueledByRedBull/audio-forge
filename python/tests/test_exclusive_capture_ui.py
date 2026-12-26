"""Startup wiring, Settings row visibility, and live restart for exclusive mic capture."""

from __future__ import annotations

import sys
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest
from PySide6.QtGui import QAction
from PySide6.QtQuick import QQuickItem
from PySide6.QtTest import QTest

from mic_eq.config import AppConfig
from mic_eq.ui.main_window import MainWindow


def _patch_platform(monkeypatch: pytest.MonkeyPatch, platform: str) -> None:
    fake_sys = SimpleNamespace(platform=platform, frozen=getattr(sys, "frozen", False))
    monkeypatch.setattr("mic_eq.ui.main_window_parts.menus.sys", fake_sys)
    monkeypatch.setattr("mic_eq.ui.main_window_parts.startup.sys", fake_sys)


def _build_window(
    monkeypatch: pytest.MonkeyPatch,
    *,
    platform: str,
    exclusive_mode: bool = False,
) -> tuple[MainWindow, list[bool]]:
    _patch_platform(monkeypatch, platform)
    config = AppConfig(input_exclusive_mode=exclusive_mode)
    saves: list[bool] = []
    monkeypatch.setattr("mic_eq.ui.main_window.load_config", lambda: config)
    monkeypatch.setattr(
        "mic_eq.ui.main_window.save_config",
        lambda cfg: saves.append(bool(cfg.input_exclusive_mode)) or True,
    )
    monkeypatch.setattr("mic_eq.ui.main_window_parts.presets.list_presets", lambda: [])
    monkeypatch.setattr(
        "mic_eq.ui.main_window_parts.presets.find_presets_refused_for_age",
        lambda: [],
    )
    monkeypatch.setattr("mic_eq.ui.main_window.list_input_devices", lambda: [])
    monkeypatch.setattr("mic_eq.ui.main_window.list_output_devices", lambda: [])

    window = MainWindow()
    window.meter_timer.stop()
    window.diagnostics_timer.stop()
    return window, saves


def _close_window(window: MainWindow, qapp: Any) -> None:
    try:
        window.processor.stop()
    except Exception:
        pass
    window.close()
    window.deleteLater()
    qapp.processEvents()


def _exclusive_row(window: MainWindow) -> dict[str, Any]:
    [options_card] = [
        card for card in window.shell_settings_cards if card["title"] == "OPTIONS"
    ]
    [row] = [
        item
        for item in options_card["rows"]
        if item["proxy"].text == "Exclusive microphone capture"
    ]
    return row


def _find_item(item: QQuickItem, object_name: str) -> QQuickItem | None:
    if item.objectName() == object_name:
        return item
    for child in item.childItems():
        found = _find_item(child, object_name)
        if found is not None:
            return found
    return None


def _visible_texts(item: QQuickItem) -> list[str]:
    texts: list[str] = []
    for child in item.childItems():
        if not child.isVisible():
            continue
        value = child.property("text")
        if isinstance(value, str) and value:
            texts.append(value)
        texts.extend(_visible_texts(child))
    return texts


@pytest.mark.parametrize("saved_value", [True, False])
def test_startup_applies_saved_exclusive_mode_on_windows_without_restart(
    qapp: Any, monkeypatch: pytest.MonkeyPatch, saved_value: bool
) -> None:
    toggle_calls: list[bool] = []
    orig_toggle = MainWindow._on_input_exclusive_mode_toggled

    def spy_toggle(self: MainWindow, checked: bool) -> None:
        toggle_calls.append(bool(checked))
        orig_toggle(self, checked)

    monkeypatch.setattr(MainWindow, "_on_input_exclusive_mode_toggled", spy_toggle)
    window, saves = _build_window(
        monkeypatch, platform="win32", exclusive_mode=saved_value
    )
    try:
        # Real processor received saved value during _restore_from_config before start()
        # without triggering the user toggle handler.
        assert window.processor.is_input_exclusive_mode() is saved_value
        assert window._input_exclusive_mode_action.isChecked() is saved_value
        assert toggle_calls == []

        # Re-running _restore_from_config with a flipped config syncs UI quietly.
        saves.clear()
        action: QAction = window._input_exclusive_mode_action
        toggled: list[bool] = []
        action.toggled.connect(toggled.append)
        window.config.input_exclusive_mode = not saved_value
        window._restore_from_config()

        assert action.isChecked() is (not saved_value)
        assert window.processor.is_input_exclusive_mode() is (not saved_value)
        assert toggled == []
        assert toggle_calls == []
        assert saves == []
    finally:
        _close_window(window, qapp)


def test_startup_skips_applying_exclusive_mode_on_non_windows(
    qapp: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    toggle_calls: list[bool] = []
    orig_toggle = MainWindow._on_input_exclusive_mode_toggled

    def spy_toggle(self: MainWindow, checked: bool) -> None:
        toggle_calls.append(bool(checked))
        orig_toggle(self, checked)

    monkeypatch.setattr(MainWindow, "_on_input_exclusive_mode_toggled", spy_toggle)
    window, _saves = _build_window(
        monkeypatch, platform="linux", exclusive_mode=True
    )
    try:
        assert window.processor.is_input_exclusive_mode() is False
        assert window._input_exclusive_mode_action.isChecked() is True
        assert window._input_exclusive_mode_action.isVisible() is False
        assert toggle_calls == []
    finally:
        _close_window(window, qapp)


def test_toggle_persists_applies_and_restarts_only_when_running() -> None:
    owner: Any = SimpleNamespace(
        config=AppConfig(input_exclusive_mode=False),
        processor=SimpleNamespace(
            set_input_exclusive_mode=Mock(),
            is_running=Mock(return_value=False),
        ),
        _apply_latency_compensation_for_current_devices=Mock(),
        _save_config_safely=Mock(return_value=True),
        engine_session=SimpleNamespace(request_restart=Mock()),
        status_message=Mock(),
    )
    owner._apply_input_exclusive_mode = (
        lambda enabled: MainWindow._apply_input_exclusive_mode(owner, enabled)
    )

    # Stopped: updates config, processor, latency, saves, does NOT restart.
    MainWindow._on_input_exclusive_mode_toggled(owner, True)
    assert owner.config.input_exclusive_mode is True
    owner.processor.set_input_exclusive_mode.assert_called_once_with(True)
    owner._apply_latency_compensation_for_current_devices.assert_called_once()
    owner._save_config_safely.assert_called_once()
    owner.engine_session.request_restart.assert_not_called()
    assert "enabled" in owner.status_message.showMessage.call_args.args[0]
    assert "restarting" not in owner.status_message.showMessage.call_args.args[0]

    # Running: restarts audio stream cleanly.
    owner.processor.is_running.return_value = True
    MainWindow._on_input_exclusive_mode_toggled(owner, False)
    assert owner.config.input_exclusive_mode is False
    owner.processor.set_input_exclusive_mode.assert_called_with(False)
    owner.engine_session.request_restart.assert_called_once()
    assert "restarting audio" in owner.status_message.showMessage.call_args.args[0]

    # Save failure is surfaced in the status message.
    owner._save_config_safely.return_value = False
    MainWindow._on_input_exclusive_mode_toggled(owner, True)
    assert "could not be saved" in owner.status_message.showMessage.call_args.args[0]


def test_toggle_tolerates_processor_without_exclusive_setter() -> None:
    owner: Any = SimpleNamespace(
        config=AppConfig(input_exclusive_mode=False),
        processor=SimpleNamespace(is_running=Mock(return_value=False)),
        _apply_latency_compensation_for_current_devices=Mock(),
        _save_config_safely=Mock(return_value=True),
        engine_session=SimpleNamespace(request_restart=Mock()),
        status_message=Mock(),
    )
    owner._apply_input_exclusive_mode = (
        lambda enabled: MainWindow._apply_input_exclusive_mode(owner, enabled)
    )

    MainWindow._on_input_exclusive_mode_toggled(owner, True)
    assert owner.config.input_exclusive_mode is True
    owner.engine_session.request_restart.assert_not_called()


@pytest.mark.parametrize(
    ("platform", "expected_shown"),
    [("win32", True), ("linux", False)],
)
def test_settings_card_visibility_and_tooltip_by_platform(
    qapp: Any,
    monkeypatch: pytest.MonkeyPatch,
    platform: str,
    expected_shown: bool,
) -> None:
    window, _saves = _build_window(
        monkeypatch, platform=platform, exclusive_mode=True
    )
    try:
        row = _exclusive_row(window)
        proxy = row["proxy"]
        assert row["kind"] == "toggle"
        assert proxy.shown is expected_shown
        assert proxy.checked is True
        tooltip = proxy.toolTip.lower()
        assert "windows audio mixer" in tooltip
        assert "other apps cannot open the microphone" in tooltip
        assert "shared mode" in tooltip
    finally:
        _close_window(window, qapp)


def test_settings_proxy_click_toggles_saves_and_restarts_when_running(
    qapp: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    window, saves = _build_window(
        monkeypatch, platform="win32", exclusive_mode=False
    )
    real_processor = window.processor
    try:
        saves.clear()
        row = _exclusive_row(window)
        proxy = row["proxy"]
        restart_mock = Mock()
        monkeypatch.setattr(window.engine_session, "request_restart", restart_mock)

        # Stopped click (real processor is not running): updates state and config, no restart.
        proxy.click()
        assert window.config.input_exclusive_mode is True
        assert real_processor.is_input_exclusive_mode() is True
        assert proxy.checked is True
        assert saves == [True]
        restart_mock.assert_not_called()

        # Running click: swap in a lightweight processor wrapper since PyO3 attributes are read-only.
        fake_processor: Any = SimpleNamespace(
            set_input_exclusive_mode=real_processor.set_input_exclusive_mode,
            is_input_exclusive_mode=real_processor.is_input_exclusive_mode,
            is_running=lambda: True,
            get_runtime_diagnostics=real_processor.get_runtime_diagnostics,
            set_latency_compensation_ms=real_processor.set_latency_compensation_ms,
        )
        window.processor = fake_processor
        proxy.click()
        assert window.config.input_exclusive_mode is False
        assert real_processor.is_input_exclusive_mode() is False
        assert proxy.checked is False
        assert saves == [True, False]
        restart_mock.assert_called_once()
    finally:
        window.processor = real_processor
        _close_window(window, qapp)


@pytest.mark.parametrize(
    ("platform", "expected_visible"),
    [("win32", True), ("linux", False)],
)
def test_settings_page_qml_shows_exclusive_row_only_on_windows(
    qapp: Any,
    monkeypatch: pytest.MonkeyPatch,
    platform: str,
    expected_visible: bool,
) -> None:
    window, _saves = _build_window(
        monkeypatch, platform=platform, exclusive_mode=False
    )
    try:
        window.resize(1100, 760)
        window.show()
        window.shell_page.setIndex(window.SETTINGS_PAGE_INDEX)
        for _ in range(3):
            qapp.processEvents()
            QTest.qWait(30)

        root = window.rootObject()
        assert isinstance(root, QQuickItem)
        options_card = _find_item(root, "settingsCard_options")
        assert isinstance(options_card, QQuickItem)
        texts = _visible_texts(options_card)
        assert ("Exclusive microphone capture" in texts) is expected_visible
    finally:
        _close_window(window, qapp)
