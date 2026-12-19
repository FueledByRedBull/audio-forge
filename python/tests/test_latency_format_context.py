"""Latency evidence stays tied to the negotiated endpoint format."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import Mock

import pytest
from PySide6.QtCore import QObject
from PySide6.QtGui import QWindow

from mic_eq.config import (
    AppConfig,
    DeviceIdentity,
    LatencyCalibrationProfile,
    build_device_route_key,
)
from mic_eq.ui.main_window import MainWindow
from mic_eq.ui.latency_calibration_dialog import LatencyCalibrationLoadError
from mic_eq.ui.quick_scene import DialogCode
from mic_eq.ui.shell_state import ChoiceState
from engine_fakes import fake_session
from capture_helpers import wired_latency_dialog


def _profile(context: tuple[int | None, ...] | None) -> LatencyCalibrationProfile:
    return LatencyCalibrationProfile(
        measured_round_trip_ms=42.0,
        estimated_one_way_ms=21.0,
        applied_compensation_ms=42.0,
        confidence=0.9,
        route_latency_ms=42.0,
        capture_format_context=context,
    )


def _owner(
    input_identity: DeviceIdentity,
    output_identity: DeviceIdentity,
    profile: LatencyCalibrationProfile,
    *,
    config: Any | None = None,
) -> Any:
    owner = cast(Any, MainWindow.__new__(MainWindow))
    owner.choice_host = QObject()
    owner.input_choice = ChoiceState(owner.choice_host)
    owner.output_choice = ChoiceState(owner.choice_host)
    owner.input_choice.addItem(input_identity.name, input_identity)
    owner.output_choice.addItem(output_identity.name, output_identity)
    route_key = build_device_route_key(input_identity, output_identity)
    owner.config = config or SimpleNamespace(
        use_measured_latency=True,
        latency_calibration_profiles={route_key: profile},
    )
    owner.processor = Mock()
    owner.processor.is_running.return_value = False
    return owner


def _latency_readout(owner: Any) -> Mock:
    """The toolbar's latency figure, which hears whether a measured route is applied."""
    readout = Mock()
    owner.shell_texts = {"latency_readout_label": readout}
    return readout


def _close_owner(owner: Any, qapp) -> None:
    owner.choice_host.deleteLater()
    qapp.processEvents()


def _wasapi_route() -> tuple[DeviceIdentity, DeviceIdentity]:
    return (
        DeviceIdentity(
            name="Mic",
            endpoint_id="input-route",
            host_api="WASAPI",
            direction="input",
            sample_rate=48_000,
            channels=1,
        ),
        DeviceIdentity(
            name="Cable",
            endpoint_id="output-route",
            host_api="WASAPI",
            direction="output",
            sample_rate=48_000,
            channels=2,
        ),
    )


@pytest.mark.parametrize("operation", ["save", "reset"])
@pytest.mark.parametrize("write_error", [False, True])
def test_latency_profile_write_failure_preserves_previous_profile_and_allows_retry(
    qapp, monkeypatch, operation, write_error
):
    input_identity = DeviceIdentity(name="Mic", endpoint_id="in", direction="input", sample_rate=48_000, channels=1)
    output_identity = DeviceIdentity(name="Cable", endpoint_id="out", direction="output", sample_rate=48_000, channels=2)
    previous = _profile((48_000, 1, 48_000, 2))
    owner = _owner(input_identity, output_identity, previous)
    owner.status_message = Mock()
    owner._apply_latency_compensation_for_current_devices = Mock()
    replacement = _profile((48_000, 1, 48_000, 2))
    replacement.route_latency_ms = 65.0
    action = (
        lambda: owner._on_latency_calibration_saved(replacement.to_dict())
    ) if operation == "save" else owner._on_latency_calibration_reset
    save = Mock(side_effect=OSError("disk full")) if write_error else Mock(return_value=False)
    monkeypatch.setattr("mic_eq.ui.main_window.save_config", save)
    try:
        assert action() is False
        assert list(owner.config.latency_calibration_profiles.values()) == [previous]
        owner._apply_latency_compensation_for_current_devices.assert_not_called()
        assert "could not be saved" in owner.status_message.showMessage.call_args.args[0]

        monkeypatch.setattr("mic_eq.ui.main_window.save_config", lambda _config: True)
        assert action() is True
        owner._apply_latency_compensation_for_current_devices.assert_called_once()
        profiles = list(owner.config.latency_calibration_profiles.values())
        assert [profile.route_latency_ms for profile in profiles] == (
            [65.0] if operation == "save" else []
        )
    finally:
        _close_owner(owner, qapp)


def test_latency_dialog_waits_for_successful_save_before_accepting(qapp):
    owner = cast(Any, QWindow())
    owner.processor = Mock()
    owner._current_device_route_key = lambda: "route"
    owner._current_capture_format_context = lambda: (48_000, 1, 48_000, 2)
    owner._calibration_context_key = lambda: "context"
    owner._on_latency_calibration_saved = Mock(return_value=False)
    profile = _profile((48_000, 1, 48_000, 2)).to_dict()
    dialog = wired_latency_dialog(owner, existing_profile=profile)
    try:
        dialog._on_accept_clicked()
        assert dialog.result() == DialogCode.Rejected
        assert dialog._latest_profile == profile
        assert "could not be saved" in dialog.view_model.status_text

        owner._on_latency_calibration_saved.return_value = True
        dialog._on_accept_clicked()
        assert dialog.result() == DialogCode.Accepted
        owner._on_latency_calibration_saved.assert_called_with(profile)
    finally:
        dialog.close()
        owner.deleteLater()
        qapp.processEvents()


def test_cancelled_latency_dialog_does_not_report_an_old_profile_as_saved(monkeypatch):
    owner = SimpleNamespace(
        _latency_profile_key=lambda: "route",
        _current_latency_profile=lambda: _profile((48_000, 1, 48_000, 2)),
        _refresh_latency_profile_engine=lambda _profile: False,
        _on_latency_calibration_saved=Mock(),
        _on_latency_calibration_reset=Mock(),
        _calibration_dialog_open=False,
        processor=Mock(is_recovery_suppressed=Mock(return_value=False)),
    )
    owner._exec_setup_dialog = lambda dialog, **kwargs: MainWindow._exec_setup_dialog(
        cast(Any, owner), dialog, **kwargs
    )
    dialog = Mock()
    dialog.exec.return_value = 0
    monkeypatch.setattr("mic_eq.ui.main_window_parts.latency.LatencyCalibrationDialog", lambda *args, **kwargs: dialog)
    assert MainWindow._on_latency_calibration_clicked(cast(Any, owner)) is False
    assert owner._calibration_dialog_open is False


def test_a_latency_dialog_that_cannot_load_tells_the_user_and_reports_nothing_saved(monkeypatch, caplog):
    owner = SimpleNamespace(
        _latency_profile_key=lambda: "route",
        _current_latency_profile=lambda: None,
        _on_latency_calibration_saved=Mock(),
        _on_latency_calibration_reset=Mock(),
        _calibration_dialog_open=False,
        processor=Mock(is_recovery_suppressed=Mock(return_value=False)),
    )

    def broken(*_args, **_kwargs):
        raise LatencyCalibrationLoadError("The latency calibration view did not load: no details")

    shown: list[tuple] = []
    monkeypatch.setattr("mic_eq.ui.main_window_parts.latency.LatencyCalibrationDialog", broken)
    monkeypatch.setattr("mic_eq.ui.dialogs.critical", lambda *args: shown.append(args))
    assert MainWindow._on_latency_calibration_clicked(cast(Any, owner)) is False
    assert owner._calibration_dialog_open is False
    assert len(shown) == 1 and "could not open" in shown[0][2]
    assert "no details" not in shown[0][2], "the details are for the log, not the message box"
    assert "no details" in caplog.text


def test_same_route_with_changed_sample_rate_or_channels_drops_old_compensation(qapp):
    input_identity, output_identity = _wasapi_route()
    profile = _profile((48_000, 1, 48_000, 2))
    owner = _owner(input_identity, output_identity, profile)
    readout = _latency_readout(owner)
    try:
        changed_input = DeviceIdentity(
            name="Mic",
            endpoint_id="input-route",
            host_api="WASAPI",
            direction="input",
            sample_rate=44_100,
            channels=2,
        )
        owner.input_choice.clear()
        owner.input_choice.addItem(changed_input.name, changed_input)

        assert MainWindow._current_device_route_key(owner) == build_device_route_key(
            input_identity, output_identity
        )
        MainWindow._apply_latency_compensation_for_current_devices(owner)

        owner.processor.set_latency_compensation_ms.assert_called_once_with(0.0)
        readout.update.assert_called_once_with(data={"measured": False})
    finally:
        _close_owner(owner, qapp)


def test_matching_format_reuses_profile_without_relabeling_context(qapp):
    input_identity, output_identity = _wasapi_route()
    profile = _profile((48_000, 1, 48_000, 2))
    config = SimpleNamespace(
        use_measured_latency=True,
        latency_calibration_profiles={},
    )
    owner = _owner(input_identity, output_identity, profile, config=config)
    readout = _latency_readout(owner)
    try:
        MainWindow._sync_latency_profile_for_current_devices(owner, profile)
        MainWindow._apply_latency_compensation_for_current_devices(owner)

        assert profile.capture_format_context == (48_000, 1, 48_000, 2)
        owner.processor.set_latency_compensation_ms.assert_called_once_with(42.0)
        readout.update.assert_called_once_with(data={"measured": True})
    finally:
        _close_owner(owner, qapp)


def test_running_processor_context_uses_negotiated_sample_rates(qapp):
    input_identity = DeviceIdentity(
        name="Mic",
        endpoint_id="input-route",
        host_api="WASAPI",
        direction="input",
        sample_rate=44_100,
        channels=1,
    )
    output_identity = DeviceIdentity(
        name="Cable",
        endpoint_id="output-route",
        host_api="WASAPI",
        direction="output",
        sample_rate=44_100,
        channels=2,
    )
    owner = _owner(input_identity, output_identity, _profile(None))
    owner.processor.is_running.return_value = True
    owner.processor.get_runtime_diagnostics.return_value = {
        "input_sample_rate": 48_000,
        "output_sample_rate": 48_000,
    }
    owner.processor.output_sample_rate.return_value = 48_000
    try:
        assert MainWindow._current_capture_format_context(owner) == (
            48_000,
            1,
            48_000,
            2,
        )
    finally:
        _close_owner(owner, qapp)


def test_an_engine_latency_not_published_yet_leaves_the_profile_alone(qapp):
    input_identity, output_identity = _wasapi_route()
    profile = _profile((48_000, 1, 48_000, 2))
    profile.engine_latency_ms = 12.5
    profile.total_latency_ms = 54.5
    profile.engine_config_signature = "measured"
    owner = _owner(input_identity, output_identity, profile)
    _latency_readout(owner)
    processor = owner.processor
    processor.is_running.return_value = True
    processor.get_runtime_diagnostics.return_value = {
        "input_sample_rate": 48_000,
        "output_sample_rate": 48_000,
    }
    processor.is_limiter_enabled.return_value = True
    processor.is_rnnoise_enabled.return_value = False
    processor.get_noise_model.return_value = "RNNoise"
    processor.output_sample_rate.return_value = 48_000
    processor.sample_rate.return_value = 48_000
    try:
        # Right after Start the loop has not published its latency yet.
        processor.get_engine_latency_ms.return_value = 0.0
        MainWindow._apply_latency_compensation_for_current_devices(owner)
        assert (profile.engine_latency_ms, profile.total_latency_ms) == (12.5, 54.5)
        assert profile.engine_config_signature == "measured"

        processor.get_engine_latency_ms.return_value = 30.0
        MainWindow._apply_latency_compensation_for_current_devices(owner)
        assert (profile.engine_latency_ms, profile.total_latency_ms) == (30.0, 72.0)
        assert profile.engine_config_signature != "measured"
    finally:
        _close_owner(owner, qapp)


def test_restart_preserves_context_but_legacy_profile_is_not_applied(qapp):
    input_identity, output_identity = _wasapi_route()
    route_key = build_device_route_key(input_identity, output_identity)
    config = AppConfig(
        use_measured_latency=True,
        last_input_device_identity=input_identity,
        last_output_device_identity=output_identity,
        latency_calibration_profiles={
            route_key: _profile((48_000, 1, 48_000, 2))
        },
    )
    restored = AppConfig.from_dict(config.to_dict())
    owner = _owner(
        input_identity,
        output_identity,
        restored.latency_calibration_profiles[route_key],
        config=restored,
    )
    try:
        assert MainWindow._current_latency_profile(owner) is not None

        legacy_data = config.to_dict()
        legacy_data["latency_calibration_profiles"][route_key].pop(
            "capture_format_context"
        )
        legacy = AppConfig.from_dict(legacy_data)
        owner.config = legacy
        assert MainWindow._current_latency_profile(owner) is None
    finally:
        _close_owner(owner, qapp)


def test_profile_context_parser_requires_positive_known_values():
    raw = _profile((48_000, 1, 48_000, 2)).to_dict()
    raw["capture_format_context[0]"] = 0
    restored = LatencyCalibrationProfile.from_dict(raw)
    assert restored.capture_format_context == (48_000, 1, 48_000, 2)

    raw["capture_format_context"] = [0, 1, 48_000, 2]
    with pytest.raises(ValueError, match=r"capture_format_context\[0\]"):
        LatencyCalibrationProfile.from_dict(raw)


def test_dialog_rejects_result_after_route_context_changes(qapp):
    class Owner(QWindow):
        def __init__(self):
            super().__init__()
            self.processor = Mock()
            self.route = "route-a"
            self.context = "context-a"

        def _current_device_route_key(self):
            return self.route

        def _current_capture_format_context(self):
            return (48_000, 1, 48_000, 2)

        def _calibration_context_key(self):
            return self.context

    owner = Owner()
    dialog = wired_latency_dialog(
        owner,
        existing_profile={
            "capture_format_context": [48_000, 1, 48_000, 2],
            "measured_round_trip_ms": 42.0,
        },
    )
    owner.route = "route-b"
    dialog._on_accept_clicked()

    assert "stale" in dialog.view_model.status_text.lower()
    dialog.close()
    owner.deleteLater()
    qapp.processEvents()


def test_failed_retake_clears_old_profile_before_accept(qapp, monkeypatch):
    from mic_eq.ui import latency_calibration_dialog as latency_module

    class Owner(QWindow):
        def __init__(self):
            super().__init__()
            self.processor = Mock()
            self.processor.is_running.return_value = False
            self.processor.start.side_effect = RuntimeError("start failed")
            self.engine_session = fake_session(self.processor)
            self.route = "route-a"

        def _current_device_route_key(self):
            return self.route

        def _current_capture_format_context(self):
            return (48_000, 1, 48_000, 2)

        def _calibration_context_key(self):
            return self.route

    owner = Owner()
    dialog = wired_latency_dialog(
        owner,
        existing_profile={
            "capture_format_context": [48_000, 1, 48_000, 2],
            "measured_round_trip_ms": 42.0,
        },
    )
    critical = Mock()
    information = Mock()
    monkeypatch.setattr(latency_module.dialogs, "critical", critical)
    monkeypatch.setattr(latency_module.dialogs, "information", information)
    owner.route = "route-b"

    dialog._on_run_clicked()
    assert dialog._latest_profile is None

    dialog._on_accept_clicked()
    assert information.called
    dialog.close()
    owner.deleteLater()
    qapp.processEvents()


def test_running_stream_on_different_route_is_rejected(qapp):
    class Owner(QWindow):
        def __init__(self):
            super().__init__()
            self.processor = Mock()
            self.processor.is_running.return_value = True
            self.processor.get_active_input_device.return_value = "Mic A"
            self.processor.get_active_input_device_endpoint_id.return_value = "in-a"
            self.processor.get_active_input_device_name_ordinal.return_value = 0
            self.processor.get_active_output_device.return_value = "Cable A"
            self.processor.get_active_output_device_endpoint_id.return_value = "out-a"
            self.processor.get_active_output_device_name_ordinal.return_value = 0
            self.input_choice = ChoiceState(self)
            self.output_choice = ChoiceState(self)
            self.input_choice.addItem(
                "Mic B",
                DeviceIdentity(
                    name="Mic B",
                    endpoint_id="in-b",
                    direction="input",
                    sample_rate=48_000,
                    channels=1,
                ),
            )
            self.output_choice.addItem(
                "Cable B",
                DeviceIdentity(
                    name="Cable B",
                    endpoint_id="out-b",
                    direction="output",
                    sample_rate=48_000,
                    channels=2,
                ),
            )
            self.engine_session = fake_session(self.processor, owner=self)

        def _current_device_route_key(self):
            return "selected-route"

        def _current_capture_format_context(self):
            return (48_000, 1, 48_000, 2)

        def _calibration_context_key(self):
            return "selected-context"

    owner = Owner()
    dialog = wired_latency_dialog(owner)

    dialog._on_run_clicked()

    owner.processor.start.assert_not_called()
    assert "selected route" in dialog.view_model.status_text.lower()
    dialog.close()
    owner.deleteLater()
    qapp.processEvents()


def test_calibration_context_tracks_endpoint_format_without_changing_route_key(qapp) -> None:
    owner = cast(Any, MainWindow.__new__(MainWindow))
    owner.choice_host = QObject()
    owner.input_choice = ChoiceState(owner.choice_host)
    owner.output_choice = ChoiceState(owner.choice_host)
    owner.config = SimpleNamespace(
        input_channel_mode="phase_safe_mono", input_cleanup_mode="off"
    )
    owner.processing_mode_state = SimpleNamespace(selected=lambda: "normal")
    input_identity, output_identity = _wasapi_route()
    owner.input_choice.addItem("Mic", input_identity)
    owner.output_choice.addItem("Cable", output_identity)
    try:
        route_key = MainWindow._current_device_route_key(owner)
        context_before = MainWindow._calibration_context_key(owner)
        owner.input_choice.clear()
        owner.input_choice.addItem(
            "Mic",
            DeviceIdentity(
                name="Mic",
                endpoint_id="input-route",
                host_api="WASAPI",
                direction="input",
                sample_rate=44_100,
                channels=2,
            ),
        )

        assert MainWindow._current_device_route_key(owner) == route_key
        assert MainWindow._calibration_context_key(owner) != context_before
    finally:
        owner.choice_host.deleteLater()
        qapp.processEvents()


@pytest.mark.parametrize("mode", [None, "shared", "exclusive"])
def test_profile_capture_mode_round_trip(mode: str | None) -> None:
    profile = _profile((48_000, 1, 48_000, 2))
    profile.capture_mode = mode
    payload = profile.to_dict()
    if mode is None:
        assert "capture_mode" not in payload
    else:
        assert payload["capture_mode"] == mode
    restored = LatencyCalibrationProfile.from_dict(payload)
    assert restored.capture_mode == mode


@pytest.mark.parametrize("invalid_mode", ["wasapi", "", 123, True])
def test_profile_rejects_invalid_capture_mode(invalid_mode: Any) -> None:
    payload = _profile((48_000, 1, 48_000, 2)).to_dict()
    payload["capture_mode"] = invalid_mode
    with pytest.raises(ValueError, match="capture_mode"):
        LatencyCalibrationProfile.from_dict(payload)


def test_loopback_profile_requires_matching_capture_mode_while_legacy_and_live_route_stay_usable(
    qapp,
) -> None:
    input_identity, output_identity = _wasapi_route()
    route_key = build_device_route_key(input_identity, output_identity)
    shared_loopback = _profile((48_000, 1, 48_000, 2))
    shared_loopback.capture_mode = "shared"
    exclusive_loopback = _profile((48_000, 1, 48_000, 2))
    exclusive_loopback.capture_mode = "exclusive"
    legacy_profile = _profile((48_000, 1, 48_000, 2))
    legacy_profile.capture_mode = None
    live_route = LatencyCalibrationProfile(
        measured_round_trip_ms=72.0,
        estimated_one_way_ms=72.0,
        applied_compensation_ms=52.0,
        confidence=0.92,
        route_latency_ms=52.0,
        route_kind="live_qpc_loopback",
        compensation_basis="measured_live_qpc_route",
        capture_format_context=(48_000, 1, 48_000, 2),
        capture_mode="shared",
    )

    config = SimpleNamespace(
        use_measured_latency=True,
        input_exclusive_mode=False,
        latency_calibration_profiles={route_key: shared_loopback},
    )
    owner = _owner(input_identity, output_identity, shared_loopback, config=config)
    try:
        # Shared loopback matches shared mode, not exclusive mode.
        assert MainWindow._current_latency_profile(owner) is shared_loopback
        owner.config.input_exclusive_mode = True
        assert MainWindow._current_latency_profile(owner) is None

        # Exclusive loopback matches exclusive mode, not shared mode.
        owner.config.latency_calibration_profiles[route_key] = exclusive_loopback
        assert MainWindow._current_latency_profile(owner) is exclusive_loopback
        owner.config.input_exclusive_mode = False
        assert MainWindow._current_latency_profile(owner) is None

        # Legacy profile (capture_mode=None) remains usable in both modes.
        owner.config.latency_calibration_profiles[route_key] = legacy_profile
        assert MainWindow._current_latency_profile(owner) is legacy_profile
        owner.config.input_exclusive_mode = True
        assert MainWindow._current_latency_profile(owner) is legacy_profile

        # Live route measured in shared mode remains usable across Exclusive toggle.
        owner.config.latency_calibration_profiles[route_key] = live_route
        assert MainWindow._current_latency_profile(owner) is live_route
        owner.config.input_exclusive_mode = False
        assert MainWindow._current_latency_profile(owner) is live_route
    finally:
        _close_owner(owner, qapp)


def test_toggling_input_exclusive_mode_refreshes_latency_compensation(qapp) -> None:
    input_identity, output_identity = _wasapi_route()
    shared_loopback = _profile((48_000, 1, 48_000, 2))
    shared_loopback.capture_mode = "shared"
    route_key = build_device_route_key(input_identity, output_identity)
    config = SimpleNamespace(
        use_measured_latency=True,
        input_exclusive_mode=False,
        latency_calibration_profiles={route_key: shared_loopback},
    )
    owner = _owner(input_identity, output_identity, shared_loopback, config=config)
    readout = _latency_readout(owner)
    owner.status_message = Mock()
    owner._save_config_safely = Mock(return_value=True)
    owner.engine_session = Mock()
    try:
        MainWindow._on_input_exclusive_mode_toggled(owner, True)
        assert owner.config.input_exclusive_mode is True
        owner.processor.set_latency_compensation_ms.assert_called_with(0.0)
        readout.update.assert_called_with(data={"measured": False})

        MainWindow._on_input_exclusive_mode_toggled(owner, False)
        assert owner.config.input_exclusive_mode is False
        owner.processor.set_latency_compensation_ms.assert_called_with(42.0)
        readout.update.assert_called_with(data={"measured": True})
    finally:
        _close_owner(owner, qapp)
