"""Wave B1 tests: engine gate effective threshold, DeepFilter attenuation limit, and dynamic EQ."""

from __future__ import annotations

from dataclasses import asdict, replace

import pytest
from PySide6.QtCore import QObject

from mic_eq import mic_eq_core
from mic_eq.config import (
    EQBandSettings,
    EQSettings,
    GateSettings,
    Preset,
    PresetValidationError,
    RNNoiseSettings,
)
from mic_eq.ui.eq_controls import EQControl
from mic_eq.ui.eq_graph import EQGraphModel
from mic_eq.ui.eq_state import EQState
from mic_eq.ui.gate_state import GATE_MODE_VAD_ASSISTED, GATE_MODE_VAD_ONLY, GateState
from mic_eq.ui.noise_controls import NoiseControl
from mic_eq.ui.noise_suppression_state import NoiseSuppressionState


# ---------------------------------------------------------------------------
# Feature 1: engine-driven gate effective threshold
# ---------------------------------------------------------------------------


class _EngineGateProcessor:
    def __init__(self, effective: float | None = None):
        self.settings = asdict(GateSettings())
        self.vad_available = True
        self.noise_floor = -60.0
        self.effective_threshold = effective

    def apply_gate_settings(self, settings):
        self.settings.update({key: settings[key] for key in self.settings if key in settings})

    def is_vad_available(self):
        return self.vad_available

    def get_noise_floor(self):
        return self.noise_floor

    def get_gate_effective_threshold_db(self):
        return self.effective_threshold


def test_gate_state_prefers_engine_effective_threshold_db(qapp):
    native = _EngineGateProcessor(effective=-51.5)
    state = GateState(native)
    state.set_settings({"gate_mode": GATE_MODE_VAD_ASSISTED, "gate_margin_db": 8.0})
    state.update_vad_confidence(0.8)

    assert state.effective_threshold_db == pytest.approx(-51.5)
    assert state.tracked_threshold_db() == pytest.approx(-51.5)
    assert state.level_threshold_db() == pytest.approx(-51.5)
    assert "Effective Threshold: -51.5 dB" in state.presentation()["threshold_status"]

    # VAD-only mode with fresh VAD still returns None for level_threshold_db().
    state.set_settings({"gate_mode": GATE_MODE_VAD_ONLY})
    state.update_vad_confidence(0.8)
    assert state.level_threshold_db() is None

    # Returning None while idle falls back cleanly to tracked floor + margin.
    state.set_settings({"gate_mode": GATE_MODE_VAD_ASSISTED, "gate_margin_db": 8.0})
    native.effective_threshold = None
    state.update_vad_confidence(0.8)
    assert state.effective_threshold_db is None
    assert state.tracked_threshold_db() == pytest.approx(-52.0)
    assert state.level_threshold_db() == pytest.approx(-52.0)

    # Engine effective threshold updates immediately on _after_apply too.
    native.effective_threshold = -47.25
    state.set_value("gate_margin_db", 12.0)
    state.flush()
    assert state.effective_threshold_db == pytest.approx(-47.25)
    assert state.level_threshold_db() == pytest.approx(-47.25)


def test_gate_state_handles_manual_engine_threshold_without_noise_floor(qapp):
    native = _EngineGateProcessor(effective=-38.0)
    native.vad_available = False
    state = GateState(native)
    state.update_vad_confidence(None)

    assert state.effective_threshold_db == pytest.approx(-38.0)
    assert state.level_threshold_db() == pytest.approx(-38.0)


def test_gate_state_handles_broken_effective_threshold_reader(qapp):
    native = _EngineGateProcessor(effective=-50.0)

    def broken():
        raise RuntimeError("boom")

    native.get_gate_effective_threshold_db = broken  # type: ignore[method-assign]
    state = GateState(native)
    state.set_settings({"gate_mode": GATE_MODE_VAD_ASSISTED, "gate_margin_db": 10.0})
    state.update_vad_confidence(0.6)

    assert state.effective_threshold_db is None
    assert state.level_threshold_db() == pytest.approx(-50.0)


# ---------------------------------------------------------------------------
# Feature 2: DeepFilter attenuation_limit_db
# ---------------------------------------------------------------------------


class _NoiseProcessor:
    def __init__(self):
        self.writes: list[tuple[str, object]] = []
        self.models = [
            ("rnnoise", "RNNoise"),
            ("deepfilter-ll", "DeepFilterNet LL"),
            ("deepfilter", "DeepFilterNet"),
        ]

    def list_noise_models(self):
        return list(self.models)

    def set_noise_model(self, model):
        self.writes.append(("model", model))
        return True

    def set_rnnoise_enabled(self, enabled):
        self.writes.append(("enabled", enabled))

    def set_rnnoise_strength(self, strength):
        self.writes.append(("strength", strength))

    def set_noise_suppression_attenuation_limit_db(self, limit_db):
        self.writes.append(("attenuation_limit_db", limit_db))


def test_old_preset_omitting_attenuation_limit_loads_with_default():
    data = Preset(name="LegacyNoise").to_dict()
    del data["rnnoise"]["attenuation_limit_db"]

    loaded = Preset.from_dict(data)
    assert loaded.rnnoise.attenuation_limit_db == 30.0

    # Round-trip preserves custom values and rejects out-of-range values.
    data["rnnoise"]["attenuation_limit_db"] = 18.0
    assert Preset.from_dict(data).rnnoise.attenuation_limit_db == 18.0
    data["rnnoise"]["attenuation_limit_db"] = 5.0
    with pytest.raises(PresetValidationError, match="attenuation_limit_db"):
        Preset.from_dict(data)
    data["rnnoise"]["attenuation_limit_db"] = 31.0
    with pytest.raises(PresetValidationError, match="attenuation_limit_db"):
        Preset.from_dict(data)


def test_noise_attenuation_control_enabled_only_for_deepfilter_models(qapp):
    processor = _NoiseProcessor()
    state = NoiseSuppressionState(processor)
    parent = QObject()
    atten = NoiseControl(state, "attenuation_limit_db", parent)

    assert atten.minimum == 6.0
    assert atten.maximum == 30.0
    assert atten.step == 1.0
    assert atten.value == 30.0
    assert atten.text == "30 dB"
    assert not atten.enabled
    assert "RNNoise" in str(atten.toolTip)

    # Ignored while RNNoise is active.
    atten.setValue(18.0)
    assert state.get_settings()["attenuation_limit_db"] == 30.0
    assert not processor.writes

    # Enabled for DeepFilterNet LL and DeepFilterNet.
    state.set_value("model", "deepfilter-ll")
    assert atten.enabled
    atten.setValue(18.4)
    assert atten.value == 18.0
    assert atten.text == "18 dB"
    assert state.get_settings()["attenuation_limit_db"] == 18.0
    assert ("attenuation_limit_db", 18.0) in processor.writes

    atten.setText("12 dB")
    assert state.get_settings()["attenuation_limit_db"] == 12.0
    atten.setValue(99.0)
    assert state.get_settings()["attenuation_limit_db"] == 30.0
    atten.setValue(1.0)
    assert state.get_settings()["attenuation_limit_db"] == 6.0

    state.set_value("model", "deepfilter")
    assert atten.enabled


def test_noise_suppression_state_writes_real_native_attenuation_limit(qapp):
    processor = mic_eq_core.AudioProcessor()
    state = NoiseSuppressionState(processor)
    state.set_value("attenuation_limit_db", 16.0)
    reader = getattr(processor, "get_noise_suppression_attenuation_limit_db")
    assert reader() == pytest.approx(16.0)
    assert RNNoiseSettings().attenuation_limit_db == 30.0
    if any(model_id == "deepfilter-ll" for model_id, _ in processor.list_noise_models()):
        assert processor.set_noise_model("deepfilter-ll")
        diag = processor.get_runtime_diagnostics()
        assert diag["noise_attenuation_limit_db"] == pytest.approx(16.0)
        assert processor.set_noise_model("rnnoise")
        assert processor.get_runtime_diagnostics()["noise_attenuation_limit_db"] is None


def test_noise_suppression_state_works_with_mock_lacking_attenuation_setter(qapp):
    class LegacyNoiseProc:
        def list_noise_models(self):
            return [("rnnoise", "RNNoise"), ("deepfilter", "DeepFilterNet")]

        def set_noise_model(self, _model):
            return True

        def set_rnnoise_enabled(self, _enabled):
            pass

        def set_rnnoise_strength(self, _strength):
            pass

    state = NoiseSuppressionState(LegacyNoiseProc())
    state.set_value("attenuation_limit_db", 20.0)
    assert state.get_settings()["attenuation_limit_db"] == 20.0


# ---------------------------------------------------------------------------
# Feature 3: Dynamic EQ config, state, controls, graph, and native sync
# ---------------------------------------------------------------------------


def test_eq_band_dynamic_fields_omitted_when_default_and_round_trip_when_active():
    default_band = EQBandSettings("bell", 160.0, 0.0, 1.41)
    default_dict = default_band.to_dict()
    for key in (
        "dynamic_enabled",
        "dynamic_threshold_db",
        "dynamic_range_db",
        "dynamic_attack_ms",
        "dynamic_release_ms",
    ):
        assert key not in default_dict

    # Old serialized band without dynamic keys loads with defaults.
    restored_default = EQBandSettings.from_dict(default_dict, index=1)
    assert restored_default == default_band
    assert not restored_default.dynamic_enabled
    assert restored_default.dynamic_threshold_db == -24.0
    assert restored_default.dynamic_range_db == 0.0
    assert restored_default.dynamic_attack_ms == 15.0
    assert restored_default.dynamic_release_ms == 120.0

    # Active dynamic band serializes all 5 keys and round-trips through Preset.
    dyn_band = replace(
        default_band,
        dynamic_enabled=True,
        dynamic_threshold_db=-22.0,
        dynamic_range_db=-4.5,
        dynamic_attack_ms=12.0,
        dynamic_release_ms=150.0,
    )
    dyn_dict = dyn_band.to_dict()
    assert dyn_dict["dynamic_enabled"] is True
    assert dyn_dict["dynamic_threshold_db"] == -22.0
    assert dyn_dict["dynamic_range_db"] == -4.5
    assert dyn_dict["dynamic_attack_ms"] == 12.0
    assert dyn_dict["dynamic_release_ms"] == 150.0

    bands = list(EQSettings().bands)
    bands[1] = dyn_band
    preset = Preset(name="DynEQ", eq=EQSettings(bands=bands))
    loaded = Preset.from_dict(preset.to_dict())
    assert loaded.eq.bands[1] == dyn_band


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"dynamic_enabled": "yes"}, "dynamic_enabled"),
        ({"dynamic_threshold_db": -61.0}, "dynamic_threshold_db"),
        ({"dynamic_threshold_db": 1.0}, "dynamic_threshold_db"),
        ({"dynamic_range_db": -19.0}, "dynamic_range_db"),
        ({"dynamic_range_db": 19.0}, "dynamic_range_db"),
        ({"dynamic_attack_ms": 0.5}, "dynamic_attack_ms"),
        ({"dynamic_attack_ms": 101.0}, "dynamic_attack_ms"),
        ({"dynamic_release_ms": 9.0}, "dynamic_release_ms"),
        ({"dynamic_release_ms": 501.0}, "dynamic_release_ms"),
    ],
)
def test_eq_band_dynamic_validation_rejects_invalid_values(kwargs, match):
    with pytest.raises(ValueError, match=match):
        EQBandSettings("bell", 160.0, 0.0, 1.41, **kwargs)


def test_eq_state_and_controls_sync_dynamic_eq_to_real_native_processor(qapp):
    processor = mic_eq_core.AudioProcessor()
    state = EQState(processor)
    assert not state.has_dynamic_bands

    get_dyn = getattr(processor, "get_eq_band_dynamic")
    # Untouched bands remain inactive in Rust.
    assert get_dyn(1) == (False, -24.0, 0.0, 15.0, 120.0)

    # Set a custom gain on band 4 to verify mud tamer leaves other bands untouched.
    state.set_band_value(4, "gain_db", 2.5)
    state.flush()

    target = state.apply_proximity_mud_tamer()
    assert target == 1
    assert state.selected_band == 1
    assert state.has_dynamic_bands
    assert state.get_band(4).gain_db == 2.5
    band1 = state.get_band(1)
    assert band1.enabled is True
    assert band1.dynamic_enabled is True
    assert band1.dynamic_threshold_db == -22.0
    assert band1.dynamic_range_db == -4.5
    assert band1.dynamic_attack_ms == 15.0
    assert band1.dynamic_release_ms == 120.0
    assert get_dyn(1) == (True, -22.0, -4.5, 15.0, 120.0)

    # Verify QML EQControls reflect dynamic state and hide for pass filters.
    dyn_toggle = EQControl(state, "dynamicEnabled", 1)
    dyn_thr = EQControl(state, "dynamicThreshold", 1)
    dyn_rng = EQControl(state, "dynamicRange", 1)
    dyn_atk = EQControl(state, "dynamicAttack", 1)
    dyn_rel = EQControl(state, "dynamicRelease", 1)
    assert dyn_toggle.shown and dyn_toggle.enabled and dyn_toggle.checked
    assert dyn_thr.shown and dyn_thr.value == -22.0
    assert dyn_rng.shown and dyn_rng.value == -4.5 and dyn_rng.text == "-4.5"
    assert dyn_atk.shown and dyn_atk.value == 15.0 and dyn_atk.text == "15"
    assert dyn_rel.shown and dyn_rel.value == 120.0 and dyn_rel.text == "120"

    dyn_rng.setText("-6.0 dB")
    assert state.get_band(1).dynamic_range_db == -6.0
    dyn_atk.setText("20 ms")
    assert state.get_band(1).dynamic_attack_ms == 20.0
    dyn_rel.setText("180 ms")
    assert state.get_band(1).dynamic_release_ms == 180.0
    dyn_thr.setText("-28.5 dB")
    assert state.get_band(1).dynamic_threshold_db == -28.5

    # Switching band to high_pass hides and disables dynamic controls.
    state.set_band_value(1, "filter_type", "high_pass")
    assert not dyn_toggle.shown and not dyn_toggle.enabled
    assert not dyn_thr.shown and not dyn_rng.shown

    # Turning off dynamicEnabled via toggle hides sliders again.
    state.set_band_value(1, "filter_type", "bell")
    assert dyn_toggle.shown and dyn_thr.shown
    dyn_toggle.click()
    assert not state.get_band(1).dynamic_enabled
    assert not dyn_thr.shown


def test_eq_graph_model_applies_dynamic_gain_offsets_without_moving_handles(qapp):
    model = EQGraphModel()
    before_handle = list(model.handle_db)
    before_response = list(model.tone_response_db)

    model.set_dynamic_gains([0.0, -4.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    assert model.handle_db == before_handle
    assert model.tone_response_db != before_response
    assert min(model.tone_response_db) < -3.0

    # Clearing resets back to exact static curve.
    model.set_dynamic_gains(None)
    assert model.tone_response_db == pytest.approx(before_response, abs=1e-9)
