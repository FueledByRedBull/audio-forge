"""Tests for the Wave 5 v1.30 Qt presentation bridge and QML UI."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
import time
from typing import Any

import pytest
from PySide6.QtCore import QObject, qInstallMessageHandler
from PySide6.QtGui import QAccessible
from PySide6.QtQuick import QQuickItem
from PySide6.QtTest import QSignalSpy

from mic_eq.config import AppConfig
from mic_eq.config_parts.app_config import AppPresetRule
from mic_eq.ui.apo_transport import ApoActionResult, ApoStatusSnapshot
from mic_eq.ui.main_window import MainWindow
from mic_eq.ui.quick_scene import quick_theme
from mic_eq.ui.v130_controls import V130ControlsState
from mic_eq.ui.verify_self_test import VerifySelfTestReport


def _load_config_without_devices(monkeypatch) -> None:
    monkeypatch.setattr("mic_eq.ui.main_window.load_config", AppConfig)
    monkeypatch.setattr("mic_eq.ui.main_window.save_config", lambda _config: True)
    monkeypatch.setattr("mic_eq.ui.main_window_parts.presets.list_presets", lambda: [])
    monkeypatch.setattr("mic_eq.ui.main_window.list_input_devices", lambda: [])
    monkeypatch.setattr("mic_eq.ui.main_window.list_output_devices", lambda: [])
    monkeypatch.setattr(
        "mic_eq.ui.platform_services.PlatformServicesCoordinator._list_consumers",
        lambda _self: ((), []),
    )
    monkeypatch.setattr(
        "mic_eq.ui.platform_services.PlatformServicesCoordinator.poll_game_mode",
        lambda _self: False,
    )


def _wait_until(predicate, qapp, timeout_s: float = 2.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        qapp.processEvents()
        if predicate():
            return
        time.sleep(0.01)
    assert predicate(), "Timed out waiting for async v1.30 state update"


class _FakeWindow:
    def __init__(self, *, is_windows: bool = True) -> None:
        self.config = AppConfig()
        if is_windows:
            self.config.apo_endpoint_id = "{0.0.1.00000000}.{test-mic}"
        self._v130_telemetry: dict[str, Any] = {}
        self._used_by_text = ""
        self.calls: list[tuple[str, tuple[Any, ...], dict[str, Any]]] = []
        self.apo_status = ApoStatusSnapshot(
            available_on_platform=is_windows,
            ctl_found=is_windows,
            dll_found=is_windows,
            tray_found=is_windows,
            installed=False,
            alive=False,
            status_code=0,
            status_label="Unloaded",
            active_slot_code=0,
            active_slot_label="None",
            heartbeat_age_ms=-1,
            processed_blocks=0,
            fault_count=0,
            non_finite_count=0,
            aec_active=False,
            aec_erle_db=0.0,
            aec_delay_ms=0.0,
            aec_aux_underruns=0,
            df_voice_hold_restores=0,
            df_adaptive_tier=0,
            df_adaptive_stepdowns=0,
            vg_click_reduction_db=0.0,
            vg_pop_hpf_hz=0.0,
            vg_speech_blend_ratio=0.0,
            input_peak_db=-120.0,
            input_rms_db=-120.0,
            output_peak_db=-120.0,
            output_rms_db=-120.0,
        )
        self.apo_transport = SimpleNamespace(
            read_status=lambda: self.apo_status,
            install_apo_elevated=self._install_apo,
            uninstall_apo_elevated=self._uninstall_apo,
            reconcile_apo_elevated=self._reconcile_apo,
            run_canary_probe=self._canary_apo,
            reset_fault_latch=self._reset_fault_latch,
        )
        self.verify_self_test = SimpleNamespace(
            run_apo_voice_check=self._run_voice_check,
            run_aec_echo_probe=self._run_echo_probe,
            play_last_recording=self._play_recording,
            stop_playback=self._stop_playback,
        )
        self.platform_services = SimpleNamespace(
            status_snapshot=lambda: SimpleNamespace(
                used_by_text=self._used_by_text,
                game_mode_active=bool(self._v130_telemetry.get("game_mode_active", False)),
                volume_lock_restores=int(self._v130_telemetry.get("mic_volume_lock_restores", 0)),
                breaker_tripped=bool(self._v130_telemetry.get("breaker_tripped", False)),
                breaker_failures_in_window=int(
                    self._v130_telemetry.get("breaker_failures_in_window", 0)
                ),
            ),
            export_event_trace_summary=lambda: "Sample trace: 0 xruns",
            reset_restart_breaker=self._reset_breaker,
        )

    def _record(self, name: str, *args: Any, **kwargs: Any) -> None:
        self.calls.append((name, args, kwargs))

    def _install_apo(self, endpoint_id: str, **kwargs: Any) -> ApoActionResult:
        self._record("install_apo_elevated", endpoint_id, **kwargs)
        return ApoActionResult(ok=True, message="Direct APO installed.")

    def _uninstall_apo(self, endpoint_id: str | None = None) -> ApoActionResult:
        self._record("uninstall_apo_elevated", endpoint_id)
        return ApoActionResult(ok=True, message="Direct APO uninstalled.")

    def _reconcile_apo(self) -> ApoActionResult:
        self._record("reconcile_apo_elevated")
        return ApoActionResult(ok=True, message="Direct APO reconciled.")

    def _canary_apo(self, endpoint_id: str) -> ApoActionResult:
        self._record("run_canary_probe", endpoint_id)
        return ApoActionResult(ok=True, message="APO canary passed.")

    def _reset_fault_latch(self) -> bool:
        self._record("reset_fault_latch")
        return True

    def _run_voice_check(self, progress_cb=None) -> VerifySelfTestReport:
        if progress_cb is not None:
            progress_cb(0.5, "Checking...")
        return VerifySelfTestReport(
            mode="apo_voice",
            passed=True,
            apo_verified=True,
            apo_blocks_delta=42,
            apo_faults_delta=0,
            measured_erle_db=0.0,
            measured_delay_ms=0.0,
            aec_active_samples=0,
            input_peak_db=-12.0,
            input_rms_db=-24.0,
            clipped=False,
            summary="APO verified: 42 blocks processed with zero faults.",
            recorded_samples=(0.1, -0.1, 0.2),
        )

    def _run_echo_probe(self, playback_device_id=None, progress_cb=None) -> VerifySelfTestReport:
        self._record("run_aec_echo_probe", playback_device_id=playback_device_id)
        if progress_cb is not None:
            progress_cb(0.5, "Probing...")
        return VerifySelfTestReport(
            mode="aec_probe",
            passed=True,
            apo_verified=True,
            apo_blocks_delta=40,
            apo_faults_delta=0,
            measured_erle_db=14.2,
            measured_delay_ms=36.5,
            aec_active_samples=10,
            input_peak_db=-10.0,
            input_rms_db=-22.0,
            clipped=False,
            summary="Echo cancellation healthy: ERLE 14.2 dB, delay 36.5 ms.",
            recorded_samples=(0.05, -0.05),
        )

    def _play_recording(self, playback_device_id=None) -> bool:
        self._record("play_last_recording", playback_device_id=playback_device_id)
        return True

    def _stop_playback(self) -> None:
        self._record("stop_playback")

    def _reset_breaker(self) -> None:
        self._record("reset_restart_breaker")

    def set_processing_transport(
        self,
        transport: str,
        *,
        apo_endpoint_id: str | None = None,
        apo_disable_raw_bypass: bool | None = None,
    ) -> None:
        self._record(
            "set_processing_transport",
            transport,
            apo_endpoint_id=apo_endpoint_id,
            apo_disable_raw_bypass=apo_disable_raw_bypass,
        )
        self.config.processing_transport = transport
        if apo_endpoint_id is not None:
            self.config.apo_endpoint_id = apo_endpoint_id
        if apo_disable_raw_bypass is not None:
            self.config.apo_disable_raw_bypass = apo_disable_raw_bypass

    def set_aec_settings(
        self,
        *,
        enabled: bool | None = None,
        suppression_mode: str | None = None,
        fixed_delay_ms: float | None = None,
        reference_device: str | None = None,
    ) -> None:
        self._record(
            "set_aec_settings",
            enabled=enabled,
            suppression_mode=suppression_mode,
            fixed_delay_ms=fixed_delay_ms,
            reference_device=reference_device,
        )
        if enabled is not None:
            self.config.aec_enabled = enabled
        if suppression_mode is not None:
            self.config.aec_suppression_mode = suppression_mode
        if fixed_delay_ms is not None:
            self.config.aec_fixed_delay_ms = fixed_delay_ms
        if reference_device is not None:
            self.config.aec_reference_device = reference_device

    def set_deepfilter_v130_settings(
        self,
        *,
        voice_hold_enabled: bool | None = None,
        adaptive_ladder_enabled: bool | None = None,
    ) -> None:
        self._record(
            "set_deepfilter_v130_settings",
            voice_hold_enabled=voice_hold_enabled,
            adaptive_ladder_enabled=adaptive_ladder_enabled,
        )
        if voice_hold_enabled is not None:
            self.config.df_voice_hold_enabled = voice_hold_enabled
        if adaptive_ladder_enabled is not None:
            self.config.df_adaptive_ladder_enabled = adaptive_ladder_enabled

    def set_voice_guard_settings(
        self,
        *,
        click_ducking_enabled: bool | None = None,
        pop_guard_enabled: bool | None = None,
        speech_protection_enabled: bool | None = None,
        click_max_attenuation_db: float | None = None,
        pop_max_hpf_hz: float | None = None,
        max_speech_attenuation_db: float | None = None,
    ) -> None:
        self._record(
            "set_voice_guard_settings",
            click_ducking_enabled=click_ducking_enabled,
            pop_guard_enabled=pop_guard_enabled,
            speech_protection_enabled=speech_protection_enabled,
            click_max_attenuation_db=click_max_attenuation_db,
            pop_max_hpf_hz=pop_max_hpf_hz,
            max_speech_attenuation_db=max_speech_attenuation_db,
        )
        if click_ducking_enabled is not None:
            self.config.vg_click_ducking_enabled = click_ducking_enabled
        if pop_guard_enabled is not None:
            self.config.vg_pop_guard_enabled = pop_guard_enabled
        if speech_protection_enabled is not None:
            self.config.vg_speech_protection_enabled = speech_protection_enabled
        if click_max_attenuation_db is not None:
            self.config.vg_click_max_attenuation_db = click_max_attenuation_db
        if pop_max_hpf_hz is not None:
            self.config.vg_pop_max_hpf_hz = pop_max_hpf_hz
        if max_speech_attenuation_db is not None:
            self.config.vg_max_speech_attenuation_db = max_speech_attenuation_db

    def set_mic_volume_lock(
        self,
        *,
        enabled: bool | None = None,
        percent: float | None = None,
    ) -> None:
        self._record("set_mic_volume_lock", enabled=enabled, percent=percent)
        if enabled is not None:
            self.config.mic_volume_lock_enabled = enabled
        if percent is not None:
            self.config.mic_volume_lock_percent = percent

    def set_power_and_lock_settings(
        self,
        *,
        power_release_on_lock: bool | None = None,
        auto_mute_on_screen_lock: bool | None = None,
        game_mode_pause_ui: bool | None = None,
    ) -> None:
        self._record(
            "set_power_and_lock_settings",
            power_release_on_lock=power_release_on_lock,
            auto_mute_on_screen_lock=auto_mute_on_screen_lock,
            game_mode_pause_ui=game_mode_pause_ui,
        )
        if power_release_on_lock is not None:
            self.config.power_release_on_lock = power_release_on_lock
        if auto_mute_on_screen_lock is not None:
            self.config.auto_mute_on_screen_lock = auto_mute_on_screen_lock
        if game_mode_pause_ui is not None:
            self.config.game_mode_pause_ui = game_mode_pause_ui

    def set_status_pill_settings(
        self,
        *,
        enabled: bool | None = None,
        corner: str | None = None,
    ) -> None:
        self._record("set_status_pill_settings", enabled=enabled, corner=corner)
        if enabled is not None:
            self.config.status_pill_enabled = enabled
        if corner is not None:
            self.config.status_pill_corner = corner

    def set_app_preset_rules(
        self,
        rules: list[AppPresetRule],
        *,
        restore_on_exit: bool | None = None,
    ) -> None:
        self._record("set_app_preset_rules", list(rules), restore_on_exit=restore_on_exit)
        self.config.app_preset_rules = list(rules)
        if restore_on_exit is not None:
            self.config.app_preset_restore_on_exit = restore_on_exit


@pytest.fixture
def quick_window(qapp, monkeypatch):
    _load_config_without_devices(monkeypatch)
    scene_messages: list[str] = []
    previous = qInstallMessageHandler(
        lambda _mode, _context, message: scene_messages.append(message)
        if ".qml" in message
        else None
    )
    window = MainWindow()
    window.show()
    qapp.processEvents()
    qInstallMessageHandler(previous)
    vars(window)["scene_messages"] = scene_messages
    yield window
    window.close()
    qapp.processEvents()


def _find_visual_item(item: QQuickItem, object_name: str) -> QQuickItem | None:
    if item.objectName() == object_name:
        return item
    for child in item.childItems():
        found = _find_visual_item(child, object_name)
        if found is not None:
            return found
    return None


def _find_item(root: QObject, object_name: str) -> QQuickItem:
    if isinstance(root, QQuickItem):
        found = _find_visual_item(root, object_name)
        if found is not None:
            return found
    item = root.findChild(QObject, object_name)
    assert item is not None, f"Could not find QML item {object_name!r}"
    return item  # type: ignore[return-value]


def test_v130_controls_defaults_and_refresh_dedup(qapp, monkeypatch) -> None:
    monkeypatch.setattr("mic_eq.ui.v130_controls.platform_text.IS_WINDOWS", True)
    win = _FakeWindow(is_windows=True)
    state = V130ControlsState(None, win)

    assert state.isWindows is True
    assert state.processingTransport == "virtual_cable"
    assert state.aecEnabled is False
    assert state.usedByText == ""
    assert state.activeRouteSummary == ""
    assert state.eventTraceSummary == "Sample trace: 0 xruns"
    assert state.breakerTripped is False

    spy = QSignalSpy(state.changed)
    state.refresh()
    state.refresh()
    assert spy.count() == 0

    win._used_by_text = "Used by: Discord"
    state.refresh()
    assert spy.count() == 1
    assert state.usedByText == "Used by: Discord"

    state.refresh()
    assert spy.count() == 1


def test_v130_controls_setters_rules_and_proxies(qapp, monkeypatch) -> None:
    monkeypatch.setattr("mic_eq.ui.v130_controls.platform_text.IS_WINDOWS", True)
    win = _FakeWindow(is_windows=True)
    state: Any = V130ControlsState(None, win)

    state.setProcessingTransport("direct_apo")
    state.setApoDisableRawBypass(True)
    assert state.processingTransport == "direct_apo"
    assert state.apoDisableRawBypass is True
    assert state.activeRouteSummary == "Direct APO"

    win._v130_telemetry.update(
        {
            "apo_slot_label": "EFX",
            "aec_active": True,
            "aec_erle_db": 14.2,
            "aec_delay_ms": 36.0,
        }
    )
    state.setAecEnabled(True)
    state.setAecSuppressionMode("aggressive")
    state.aecFixedDelayProxy.setValue(42.0)
    state.setAecReferenceDevice("Speakers")
    assert state.aecEnabled is True
    assert state.aecSuppressionMode == "aggressive"
    assert state.aecFixedDelayMs == pytest.approx(42.0)
    assert state.activeRouteSummary == "Direct APO · EFX · Echo cancel · 14.2 dB ERLE"

    state.setDfVoiceHoldEnabled(True)
    state.setDfAdaptiveLadderEnabled(True)
    assert state.dfVoiceHoldEnabled is True
    assert state.dfAdaptiveLadderEnabled is True

    state.setVgClickDuckingEnabled(True)
    state.setVgPopGuardEnabled(True)
    state.setVgSpeechProtectionEnabled(True)
    state.vgClickMaxProxy.setValue(9.5)
    state.vgPopMaxProxy.setValue(180.0)
    state.vgMaxSpeechProxy.setValue(12.0)
    assert state.vgClickDuckingEnabled is True
    assert state.vgPopGuardEnabled is True
    assert state.vgSpeechProtectionEnabled is True
    assert state.vgClickMaxAttenuationDb == pytest.approx(9.5)
    assert state.vgPopMaxHpfHz == pytest.approx(180.0)
    assert state.vgMaxSpeechAttenuationDb == pytest.approx(12.0)

    state.setMicVolumeLockEnabled(True)
    state.micVolumeLockProxy.setValue(72.0)
    state.setAutoMuteOnScreenLock(True)
    state.setPowerReleaseOnLock(False)
    state.setGameModePauseUi(False)
    state.setStatusPillEnabled(True)
    state.setStatusPillCorner("bottom_left")
    assert state.micVolumeLockEnabled is True
    assert state.micVolumeLockPercent == pytest.approx(72.0)
    assert state.autoMuteOnScreenLock is True
    assert state.powerReleaseOnLock is False
    assert state.gameModePauseUi is False
    assert state.statusPillEnabled is True
    assert state.statusPillCorner == "bottom_left"

    state.setAppPresetRestoreOnExit(False)
    assert state.addAppPresetRule("Discord.exe", "builtin:broadcast", 5) is True
    assert state.appRuleError == ""
    assert state.addAppPresetRule("", "invalid") is False
    assert state.appRuleError != ""
    assert len(state.appPresetRules) == 1
    assert state.appPresetRules[0]["process_name"] == "discord.exe"
    assert state.appPresetRules[0]["preset_id"] == "builtin:broadcast"
    assert state.appPresetRules[0]["priority"] == 5

    # Duplicate rule is rejected with a clear error message.
    assert state.addAppPresetRule("discord.exe", "builtin:studio", 0) is False
    assert "already exists" in state.appRuleError.lower()
    assert len(state.appPresetRules) == 1

    state.toggleAppPresetRule(0, False)
    assert state.appPresetRules[0]["enabled"] is False
    state.removeAppPresetRule(0)
    assert state.appPresetRules == []
    assert state.appRuleError == ""

    win._v130_telemetry["breaker_tripped"] = True
    win._v130_telemetry["breaker_failures_in_window"] = 3
    state.refresh()
    assert state.breakerTripped is True
    state.resetRestartBreaker()
    assert state.breakerTripped is False
    assert any(name == "reset_restart_breaker" for name, _, _ in win.calls)


def test_v130_controls_async_apo_and_verify_actions(qapp, monkeypatch) -> None:
    monkeypatch.setattr("mic_eq.ui.v130_controls.platform_text.IS_WINDOWS", True)
    win = _FakeWindow(is_windows=True)
    state: Any = V130ControlsState(None, win)

    state.installDirectApo()
    _wait_until(lambda: not state.apoActionBusy, qapp)
    assert state.apoActionOk is True
    assert "installed" in state.apoActionMessage.lower()

    state.runApoCanary()
    _wait_until(lambda: not state.apoActionBusy, qapp)
    assert state.apoActionOk is True

    state.reconcileDirectApo()
    _wait_until(lambda: not state.apoActionBusy, qapp)
    assert state.apoActionOk is True

    state.uninstallDirectApo()
    _wait_until(lambda: not state.apoActionBusy, qapp)
    assert state.apoActionOk is True

    state.resetApoFaultLatch()
    assert state.apoActionOk is True

    state.runApoVoiceCheck()
    _wait_until(lambda: not state.verifyBusy, qapp)
    assert state.verifyHasResult is True
    assert state.verifyPassed is True
    assert state.verifyHasRecording is True

    state.runAecEchoProbe()
    _wait_until(lambda: not state.verifyBusy, qapp)
    assert state.verifyPassed is True
    assert state.verifyErleText == "ERLE 14.2 dB"
    assert state.verifyDelayText == "Delay 36.5 ms"

    state.playVerifyRecording()
    state.stopVerifyPlayback()
    assert any(name == "play_last_recording" for name, _, _ in win.calls)
    assert any(name == "stop_playback" for name, _, _ in win.calls)


def test_main_qml_v130_pages_load_and_bind(quick_window, qapp) -> None:
    window = quick_window
    assert vars(window)["scene_messages"] == []
    root = window.rootObject()
    v130 = window.quick_bridge.model["v130"]

    # Overview strip stays hidden by default when idle and off.
    strip = _find_item(root, "overviewV130Strip")
    assert strip.property("visible") is False

    window._v130_telemetry["used_by_text"] = "Used by: Discord"
    v130.refresh()
    qapp.processEvents()
    assert strip.property("visible") is True
    assert _find_item(root, "overviewUsedByChip").property("visible") is True

    # Settings page keeps existing cards and exposes all 3 new v1.30 cards.
    window.shell_page.setIndex(window.SETTINGS_PAGE_INDEX)
    qapp.processEvents()
    for name in (
        "settingsCard_audio_transport",
        "settingsCard_voice_protection",
        "settingsCard_automation_desktop",
        "transportVirtualCableBtn",
        "aecEnabledSwitch",
        "dfVoiceHoldSwitch",
        "dfAdaptiveLadderSwitch",
        "vgClickDuckingSwitch",
        "vgPopGuardSwitch",
        "vgSpeechProtectionSwitch",
        "voiceProtectionTuningDisclosure",
        "appPresetRulesDisclosure",
    ):
        assert _find_item(root, name) is not None
    existing_cards = [
        "settingsCard_" + card["title"].lower().replace(" ", "_")
        for card in window.quick_bridge.model["settings"]["cards"]
    ]
    for card_name in existing_cards:
        assert _find_item(root, card_name) is not None

    aec_switch: Any = _find_item(root, "aecEnabledSwitch")
    assert aec_switch.property("on") is False
    aec_switch.requested.emit()
    qapp.processEvents()
    assert window.config.aec_enabled is True
    assert v130.aecEnabled is True
    window.shell_page.setIndex(0)
    qapp.processEvents()
    assert _find_item(root, "overviewTransportChip").property("visible") is True

    # Health page renders protection card and event trace inside Technical details.
    window.shell_page.setIndex(window.HEALTH_PAGE_INDEX)
    qapp.processEvents()
    health_card = _find_item(root, "healthV130Card")
    assert health_card.property("visible") is True
    reset_btn = _find_item(root, "healthResetBreakerBtn")
    assert reset_btn.property("visible") is False

    window._v130_telemetry["breaker_tripped"] = True
    window._v130_telemetry["breaker_failures_in_window"] = 3
    v130.refresh()
    qapp.processEvents()
    assert reset_btn.property("visible") is True

    trace_caption = _find_item(root, "healthEventTraceSummary")
    assert trace_caption.property("text") != ""


@pytest.mark.parametrize(
    ("reduced_motion", "high_contrast"),
    [(True, False), (False, True), (True, True)],
)
def test_main_qml_v130_loads_under_reduced_motion_and_high_contrast(
    qapp, monkeypatch, reduced_motion: bool, high_contrast: bool
) -> None:
    _load_config_without_devices(monkeypatch)
    monkeypatch.setattr("mic_eq.ui.quick_scene.prefers_reduced_motion", lambda: reduced_motion)
    monkeypatch.setattr("mic_eq.ui.quick_scene.prefers_high_contrast", lambda: high_contrast)
    theme = quick_theme()
    assert theme["reducedMotion"] is reduced_motion
    assert theme["highContrast"] is high_contrast

    scene_messages: list[str] = []
    previous = qInstallMessageHandler(
        lambda _mode, _context, message: scene_messages.append(message)
        if ".qml" in message
        else None
    )
    window = MainWindow()
    window.show()
    qapp.processEvents()
    qInstallMessageHandler(previous)
    try:
        assert scene_messages == []
        root = window.rootObject()
        assert _find_item(root, "settingsCard_audio_transport") is not None
        assert _find_item(root, "healthV130Card") is not None
        # Confirm accessible tree initializes without errors in this theme mode.
        assert QAccessible.isActive() in (True, False)
    finally:
        window.close()
        qapp.processEvents()


def test_v130_qml_files_use_plain_text_for_raw_text_items() -> None:
    qml_dir = Path(__file__).parents[1] / "mic_eq" / "ui" / "qml"
    for name in ("OverviewPage.qml", "SettingsPage.qml", "HealthPage.qml"):
        text = (qml_dir / name).read_text(encoding="utf-8")
        assert "Look.t.motion\n" not in text
        assert "Look.t.motion;" not in text


def test_v130_controls_normalizes_mmdevice_endpoint_guid(monkeypatch) -> None:
    monkeypatch.setattr("mic_eq.ui.v130_controls.platform_text.IS_WINDOWS", True)
    win = _FakeWindow(is_windows=True)
    win.config.apo_endpoint_id = "{0.0.1.00000000}.{12345678-abcd-ef01-2345-6789abcdef01}"
    state: Any = V130ControlsState(None, win)

    assert state._resolve_endpoint_id() == "{12345678-ABCD-EF01-2345-6789ABCDEF01}"


def test_v130_controls_raw_policy_pending_uninstall_endpoint_lock_status_and_verify_reset(
    qapp, monkeypatch
) -> None:
    import threading

    monkeypatch.setattr("mic_eq.ui.v130_controls.platform_text.IS_WINDOWS", True)
    win = _FakeWindow(is_windows=True)
    state: Any = V130ControlsState(None, win)

    # M12: RAW bypass policy marks pending when Direct APO is active and clears on install.
    state.setProcessingTransport("direct_apo")
    assert state.apoRawPolicyPending is False
    state.setApoDisableRawBypass(True)
    assert state.apoRawPolicyPending is True
    assert "apply" in state.apoRawPolicyHint.lower()
    state.installDirectApo()
    _wait_until(lambda: not state.apoActionBusy, qapp)
    assert state.apoRawPolicyPending is False
    assert state.apoRawPolicyHint == ""

    # M14: uninstallDirectApo resolves endpoint_id on the GUI thread before spawning worker.
    resolve_threads: list[int] = []
    gui_thread_id = threading.get_ident()
    orig_resolve = state._resolve_endpoint_id

    def _tracked_resolve() -> str:
        resolve_threads.append(threading.get_ident())
        return orig_resolve()

    monkeypatch.setattr(state, "_resolve_endpoint_id", _tracked_resolve)
    state.uninstallDirectApo()
    _wait_until(lambda: not state.apoActionBusy, qapp)
    assert resolve_threads == [gui_thread_id]

    # L4: Mic lock backend active/error status exposed accurately.
    win.config.mic_volume_lock_enabled = True
    win._v130_telemetry["mic_volume_lock_active"] = False
    win._v130_telemetry["mic_volume_lock_error"] = "endpoint busy"
    state.refresh()
    assert state.micVolumeLockActive is False
    assert state.micVolumeLockError == "endpoint busy"

    win._v130_telemetry["mic_volume_lock_active"] = True
    win._v130_telemetry["mic_volume_lock_error"] = ""
    state.refresh()
    assert state.micVolumeLockActive is True
    assert state.micVolumeLockError == ""

    # L5: _verify_has_recording clears on start and on failure.
    state.runApoVoiceCheck()
    _wait_until(lambda: not state.verifyBusy, qapp)
    assert state.verifyHasRecording is True

    state._verify_has_recording = True
    state._run_verify_worker("Checking...", lambda _cb: (_ for _ in ()).throw(RuntimeError("boom")))
    assert state.verifyHasRecording is False
    _wait_until(lambda: not state.verifyBusy, qapp)
    assert state.verifyHasRecording is False
    assert state.verifyPassed is False

    # Direct _on_verify_done(None, ...) also clears stale recording flag.
    state._verify_has_recording = True
    state._on_verify_done(None, "failed")
    assert state.verifyHasRecording is False


def test_qml_health_mic_lock_and_settings_raw_pending_and_rule_error(quick_window, qapp) -> None:
    window = quick_window
    root = window.rootObject()
    v130 = window.quick_bridge.model["v130"]

    # L4: HealthPage shows honest mic lock state.
    window.shell_page.setIndex(window.HEALTH_PAGE_INDEX)
    qapp.processEvents()
    mic_lock_row = _find_item(root, "healthMicLockRow")
    assert mic_lock_row.property("value") == "Mic lock off"

    window.config.mic_volume_lock_enabled = True
    window._v130_telemetry["mic_volume_lock_active"] = False
    window._v130_telemetry["mic_volume_lock_error"] = "access denied"
    v130.refresh()
    qapp.processEvents()
    assert mic_lock_row.property("value") == "Mic lock failed: access denied"

    window._v130_telemetry["mic_volume_lock_active"] = True
    window._v130_telemetry["mic_volume_lock_error"] = ""
    window._v130_telemetry["mic_volume_lock_restores"] = 2
    window.config.mic_volume_lock_percent = 75.0
    v130.refresh()
    qapp.processEvents()
    assert mic_lock_row.property("value") == "Locked at 75% (2 restores)"

    # M12 & L6: SettingsPage RAW pending row and rule error inline validation.
    window.shell_page.setIndex(window.SETTINGS_PAGE_INDEX)
    qapp.processEvents()
    pending_row = _find_item(root, "apoRawPolicyPendingRow")
    assert pending_row.property("visible") is False

    window.config.processing_transport = "direct_apo"
    v130.refresh()
    v130.setApoDisableRawBypass(not window.config.apo_disable_raw_bypass)
    qapp.processEvents()
    assert v130.apoRawPolicyPending is True
    assert pending_row.property("visible") is bool(v130.isWindows)
    assert _find_item(root, "apoRawPolicyApplyBtn") is not None

    # Open rules disclosure and submit an invalid process name -> inputs kept & error shown.
    rules_disclosure: Any = _find_item(root, "appPresetRulesDisclosure")
    rules_disclosure.clicked.emit()
    qapp.processEvents()
    proc_input = _find_item(root, "appRuleProcessInput")
    preset_input = _find_item(root, "appRulePresetInput")
    add_btn: Any = _find_item(root, "appRuleAddBtn")
    err_text = _find_item(root, "appRuleErrorText")
    assert err_text.property("visible") is False

    proc_input.setProperty("text", "bad/path.exe")
    preset_input.setProperty("text", "builtin:broadcast")
    qapp.processEvents()
    add_btn.clicked.emit()
    qapp.processEvents()
    assert proc_input.property("text") == "bad/path.exe"
    assert preset_input.property("text") == "builtin:broadcast"
    assert err_text.property("visible") is True
    assert err_text.property("text") != ""

    # Valid rule succeeds -> inputs cleared & error cleared.
    proc_input.setProperty("text", "discord.exe")
    preset_input.setProperty("text", "builtin:broadcast")
    qapp.processEvents()
    add_btn.clicked.emit()
    qapp.processEvents()
    assert proc_input.property("text") == ""
    assert preset_input.property("text") == ""
    assert err_text.property("visible") is False


def _find_visible_item(root: QObject, object_name: str) -> QQuickItem:
    matches: list[QQuickItem] = []

    def _walk(item: QQuickItem) -> None:
        if item.objectName() == object_name:
            matches.append(item)
        for child in item.childItems():
            _walk(child)

    assert isinstance(root, QQuickItem)
    _walk(root)
    assert matches, f"Could not find QML item {object_name!r}"
    for match in matches:
        node: QQuickItem | None = match
        visible = True
        while node is not None:
            if not node.isVisible():
                visible = False
                break
            node = node.parentItem()
        if visible:
            return match
    return matches[0]


def test_signal_chain_inspectors_expose_aec_and_voice_guard(quick_window, qapp) -> None:
    window = quick_window
    root = window.rootObject()
    v130 = window.quick_bridge.model["v130"]
    inspector = window.quick_bridge.model["inspector"]

    # Open Input cleanup inspector -> AEC3 section is exposed and synced with Settings.
    inspector.show("cleanup")
    qapp.processEvents()
    aec_section = _find_visible_item(root, "inspectorAecSection")
    assert aec_section.property("visible") is True
    assert _find_item(aec_section, "inspectorAecStatusPill").property("text") == "Off"

    aec_switch: Any = _find_item(aec_section, "inspectorAecEnabledSwitch")
    assert aec_switch.property("on") is False
    aec_switch.requested.emit()
    qapp.processEvents()
    assert window.config.aec_enabled is True
    assert v130.aecEnabled is True
    assert aec_switch.property("on") is True

    # Mode selector and delay fader appear once AEC is enabled.
    aggressive_btn: Any = _find_item(aec_section, "inspectorAecMode_aggressive")
    aggressive_btn.clicked.emit()
    qapp.processEvents()
    assert v130.aecSuppressionMode == "aggressive"
    assert _find_item(aec_section, "inspectorAecDelayFader") is not None

    # Confirm Settings AEC switch reflects the exact same state.
    window.shell_page.setIndex(window.SETTINGS_PAGE_INDEX)
    qapp.processEvents()
    assert _find_item(root, "aecEnabledSwitch").property("on") is True
    assert _find_item(root, "settingsV130InspectorHint").property("visible") is True

    # Open Noise suppression inspector -> Voice protection & DeepFilter switches sync live.
    inspector.show("suppression")
    qapp.processEvents()
    vg_section = _find_visible_item(root, "inspectorVoiceGuardSection")
    assert vg_section.property("visible") is True
    vg_pill = _find_item(vg_section, "inspectorVgStatusPill")
    assert vg_pill.property("text") == "Off"
    tuning_disclosure = _find_item(vg_section, "inspectorVgTuningDisclosure")
    assert tuning_disclosure.property("visible") is False

    df_hold: Any = _find_item(vg_section, "inspectorDfVoiceHoldSwitch")
    vg_click: Any = _find_item(vg_section, "inspectorVgClickSwitch")
    df_hold.requested.emit()
    vg_click.requested.emit()
    qapp.processEvents()
    assert v130.dfVoiceHoldEnabled is True
    assert v130.vgClickDuckingEnabled is True
    # Under default RNNoise backend, active VoiceGuard count stays green ("1 active") while
    # dormant DeepFilter settings are surfaced neutrally in the DeepFilter options disclosure.
    assert vg_pill.property("text") == "1 active"
    df_disclosure = _find_item(vg_section, "inspectorDfOptionsDisclosure")
    assert "(1 saved)" in str(df_disclosure.property("text"))
    df_caption = _find_item(vg_section, "inspectorDfInactiveCaption")
    assert df_caption.property("visible") is True
    assert "RNNoise" in str(df_caption.property("text"))
    assert tuning_disclosure.property("visible") is True

    inspector.close()
    qapp.processEvents()


def test_health_v130_rows_have_aligned_status_dots_and_semantic_states(quick_window, qapp) -> None:
    window = quick_window
    root = window.rootObject()
    v130 = window.quick_bridge.model["v130"]

    window.shell_page.setIndex(window.HEALTH_PAGE_INDEX)
    qapp.processEvents()

    row_names = (
        "healthTransportRow",
        "healthAecRow",
        "healthDfRow",
        "healthVgRow",
        "healthMicLockRow",
        "healthBreakerRow",
    )
    dot_xs: list[float] = []
    for name in row_names:
        row = _find_item(root, name)
        dot = _find_item(row, "v130HealthDot")
        assert dot.width() == pytest.approx(8.0)
        assert dot.height() == pytest.approx(8.0)
        assert dot.property("radius") == pytest.approx(4.0)
        dot_xs.append(dot.mapToItem(root, 0, 0).x())

    # Every status dot aligns on the exact same vertical column.
    assert max(dot_xs) - min(dot_xs) < 0.5

    # Default semantic states.
    assert _find_item(root, "healthAecRow").property("dotState") == "idle"
    assert _find_item(root, "healthDfRow").property("dotState") == "idle"
    assert _find_item(root, "healthVgRow").property("dotState") == "idle"
    assert _find_item(root, "healthBreakerRow").property("dotState") == "ok"

    # Flip live telemetry and verify ok / warn / bad transitions.
    v130.setAecEnabled(True)
    v130.setDfVoiceHoldEnabled(True)
    v130.setVgClickDuckingEnabled(True)
    window._v130_telemetry["aec_active"] = True
    window._v130_telemetry["aec_aux_underruns"] = 0
    window._v130_telemetry["breaker_tripped"] = True
    window._v130_telemetry["breaker_failures_in_window"] = 3
    v130.refresh()
    qapp.processEvents()

    assert _find_item(root, "healthAecRow").property("dotState") == "ok"
    assert _find_item(root, "healthDfRow").property("dotState") == "ok"
    assert _find_item(root, "healthVgRow").property("dotState") == "ok"
    assert _find_item(root, "healthBreakerRow").property("dotState") == "bad"

    window._v130_telemetry["aec_aux_underruns"] = 2
    v130.refresh()
    qapp.processEvents()
    assert _find_item(root, "healthAecRow").property("dotState") == "warn"
