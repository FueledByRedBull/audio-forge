"""Listening review never applies on reject and always releases its mute owner."""

from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import numpy as np
import pytest
from PySide6.QtWidgets import QWidget

from mic_eq.ui import dialogs
from mic_eq.ui.calibration_dialog import CalibrationDialog
from mic_eq.ui.quick_scene import DialogCode
from mic_eq.ui.voice_setup_dialog import VoiceSetupDialog
from mic_eq.config import EQSettings, Preset
from mic_eq.ui.calibration_support import AutoEqCandidate


@pytest.mark.parametrize("dialog_type", [CalibrationDialog, VoiceSetupDialog])
@pytest.mark.parametrize("keep", [False, True])
def test_comparison_uses_one_capture_and_existing_apply_path(qapp, monkeypatch, dialog_type, keep):
    from mic_eq.ui import listening_comparison_dialog

    owner: Any = QWidget()
    owner.processor = SimpleNamespace(sample_rate=lambda: 48000, get_input_cleanup_mode=lambda: "off")
    owner.configuration = SimpleNamespace(
        current=Preset(), processing_mode="raw",
        states=SimpleNamespace(eq=SimpleNamespace(get_settings=lambda: {"band_gains": [0.0] * 10})),
    )
    owner.engine_session = Mock()
    dialog = dialog_type(owner, configuration=owner.configuration)
    flow = dialog if dialog_type is CalibrationDialog else dialog.flow
    def unexpected_warning(_parent, title, message):
        pytest.fail(f"Unexpected comparison warning: {title}: {message}")

    monkeypatch.setattr(dialogs, "warning", unexpected_warning)
    audio = np.zeros(48000, dtype=np.float32)
    monkeypatch.setattr(flow, "_candidate_identity_error", lambda *args: None)
    apply = Mock()
    if dialog_type is CalibrationDialog:
        dialog.audio_data = audio
        dialog.preview_audio_data = audio
        dialog.eq_settings = {"band_gains": [1.0] * 10}
        dialog._candidate_proposal = AutoEqCandidate.create(
            Preset(),
            EQSettings(band_gains=[1.0] * 10),
            {"full_chain": True, "input_pre_filtered": False, "processing_mode": "raw"},
        )
        dialog.recording_state = "ready"
        monkeypatch.setattr(dialog, "_apply_eq_settings", apply)
    else:
        dialog.flow.voice_audio = audio
        dialog.flow.preview_voice_audio = audio
        eq = EQSettings(band_gains=[1.0] * 10)
        dialog.flow.setup_result = {
            "eq_settings": {"band_freqs": eq.band_freqs, "band_gains": eq.band_gains, "band_qs": eq.band_qs},
            "gate_settings": {}, "deesser_settings": {}, "compressor_settings": {}, "limiter_settings": {}}
        dialog.flow.setup_state = "completed"
        monkeypatch.setattr(dialog.flow, "apply", apply)
    comparison = Mock()
    comparison.exec.return_value = int(DialogCode.Accepted if keep else DialogCode.Rejected)
    factory = Mock(return_value=comparison)
    monkeypatch.setattr(listening_comparison_dialog, "ListeningComparisonDialog", factory)
    try:
        (flow._compare_recording if dialog_type is CalibrationDialog else flow.compare)()
        assert factory.call_args.kwargs["audio_data"] is audio
        assert factory.call_args.kwargs["current_chain_settings"]["full_chain"] is True
        assert factory.call_args.kwargs["current_chain_settings"]["input_pre_filtered"] is False
        assert factory.call_args.kwargs["proposed_chain_settings"]["full_chain"] is True
        assert factory.call_args.kwargs["current_chain_settings"]["processing_mode"] == "raw"
        assert factory.call_args.kwargs["proposed_chain_settings"]["processing_mode"] == (
            "raw" if dialog_type is CalibrationDialog else "normal"
        )
        assert apply.call_count == int(keep)
        assert owner.engine_session.hold_mute.call_args_list == [
            (("listening_comparison", True),), (("listening_comparison", False),)]
        comparison.deleteLater.assert_called_once()
    finally:
        dialog.reject()
        dialog.deleteLater()
        owner.deleteLater()


def test_calibration_copy_filters_dc_and_does_not_hide_native_failure(monkeypatch):
    from mic_eq.ui.calibration_dialog import _filtered_capture_for_analysis

    audio = np.full(48000, 0.1, dtype=np.float32)
    filtered = _filtered_capture_for_analysis(audio, 48000)
    assert np.max(np.abs(filtered[24000:])) < 0.001
    assert np.all(audio == np.float32(0.1))
    monkeypatch.setattr("mic_eq.mic_eq_core.simulate_auto_eq_chain",
                        Mock(side_effect=RuntimeError("native failure")))
    with pytest.raises(RuntimeError, match="native failure"):
        _filtered_capture_for_analysis(audio, 48000)
