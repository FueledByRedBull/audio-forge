"""End-to-end Warmth stage tests: config, presets, state, presentation, and QML scene."""
# pyright: reportMissingImports=false

from __future__ import annotations

from dataclasses import asdict
import math

import pytest
from PySide6.QtCore import QRectF

from mic_eq import AudioProcessor, mic_eq_core
from mic_eq.config import (
    PRESET_FORMAT_VERSION,
    Preset,
    PresetValidationError,
    WarmthSettings,
)
from mic_eq.config_parts.shared import OLDEST_OPENED_VERSION
from mic_eq.config_parts.validation import validation_ranges
from mic_eq.ui.chain_presentation import ChainInputs, describe_chain
from mic_eq.ui.control_specs import CONTROL_RANGES
from mic_eq.ui.overview_presentation import DOT
from mic_eq.ui.warmth_state import WarmthState
from test_quick_shell import quick_window as shell_window  # noqa: F401


@pytest.fixture
def quick_window(shell_window):  # noqa: F811
    return shell_window


def test_warmth_settings_defaults_and_range_parity() -> None:
    defaults = asdict(WarmthSettings())
    native_defaults = mic_eq_core.processing_defaults()["warmth"]
    native_ranges = mic_eq_core.processing_ranges()["warmth"]

    assert defaults == {
        "enabled": False,
        "drive_db": 6.0,
        "character": 0.35,
        "mix": 0.5,
    }
    assert defaults == dict(native_defaults)
    assert dict(validation_ranges()["warmth"]) == native_ranges
    assert dict(CONTROL_RANGES["warmth"]) == native_ranges
    assert native_ranges == {
        "drive_db": (0.0, 18.0),
        "character": (0.0, 1.0),
        "mix": (0.0, 1.0),
    }
    for key, (low, high) in native_ranges.items():
        assert low <= defaults[key] <= high


def test_preset_warmth_roundtrip_and_backward_compatibility() -> None:
    original = Preset(
        name="Tube Broadcast",
        warmth=WarmthSettings(enabled=True, drive_db=9.5, character=0.72, mix=0.65),
    )
    payload = original.to_dict()
    assert payload["version"] == PRESET_FORMAT_VERSION
    assert payload["warmth"] == {
        "enabled": True,
        "drive_db": 9.5,
        "character": 0.72,
        "mix": 0.65,
    }
    loaded = Preset.from_dict(payload)
    assert loaded.warmth == original.warmth
    assert loaded.value_provenance["warmth.enabled"] == "explicit"
    assert loaded.value_provenance["warmth.drive_db"] == "explicit"

    # Pre-warmth 1.27.0 presets omitting "warmth" load cleanly with defaults.
    without_warmth_current = original.to_dict()
    without_warmth_current.pop("warmth")
    without_warmth_current["value_provenance"] = {
        k: v
        for k, v in without_warmth_current["value_provenance"].items()
        if not k.startswith("warmth.")
    }
    loaded_current = Preset.from_dict(without_warmth_current)
    assert loaded_current.warmth == WarmthSettings()
    assert loaded_current.value_provenance["warmth.enabled"] == "migration_default"

    # Older opened presets omitting "warmth" also load cleanly with defaults.
    older = dict(without_warmth_current)
    older["version"] = OLDEST_OPENED_VERSION
    loaded_older = Preset.from_dict(older)
    assert loaded_older.warmth == WarmthSettings()
    assert loaded_older.version == PRESET_FORMAT_VERSION


@pytest.mark.parametrize(
    "bad_warmth",
    [
        "not-an-object",
        None,
        {"enabled": False, "drive_db": 6.0, "character": 0.35},  # missing mix
        {
            "enabled": False,
            "drive_db": 6.0,
            "character": 0.35,
            "mix": 0.5,
            "extra": 1,
        },
        {"enabled": "yes", "drive_db": 6.0, "character": 0.35, "mix": 0.5},
        {"enabled": True, "drive_db": -0.1, "character": 0.35, "mix": 0.5},
        {"enabled": True, "drive_db": 18.1, "character": 0.35, "mix": 0.5},
        {"enabled": True, "drive_db": 6.0, "character": -0.01, "mix": 0.5},
        {"enabled": True, "drive_db": 6.0, "character": 1.01, "mix": 0.5},
        {"enabled": True, "drive_db": 6.0, "character": 0.35, "mix": -0.01},
        {"enabled": True, "drive_db": 6.0, "character": 0.35, "mix": 1.01},
        {"enabled": True, "drive_db": float("nan"), "character": 0.35, "mix": 0.5},
        {"enabled": True, "drive_db": True, "character": 0.35, "mix": 0.5},
    ],
)
def test_preset_rejects_malformed_or_out_of_range_warmth(bad_warmth) -> None:
    payload = Preset(name="Invalid Warmth").to_dict()
    payload["warmth"] = bad_warmth
    with pytest.raises(PresetValidationError):
        Preset.from_dict(payload)


def test_warmth_state_live_native_writes_and_validation(qapp) -> None:
    processor = AudioProcessor()
    state = WarmthState(processor)
    edits: list[str] = []
    state.configurationEdited.connect(edits.append)

    state.set_settings({})
    assert processor.is_warmth_enabled() is False
    assert processor.get_warmth_drive_db() == pytest.approx(6.0)
    assert processor.get_warmth_character() == pytest.approx(0.35)
    assert processor.get_warmth_mix() == pytest.approx(0.5)

    state._rate_limiter.interval_ms = 5000
    state.set_value("enabled", True)
    state.set_value("drive_db", 12.5)
    state.set_value("character", 0.8)
    state.set_value("mix", 0.65)
    state.flush()

    assert processor.is_warmth_enabled() is True
    assert processor.get_warmth_drive_db() == pytest.approx(12.5)
    assert processor.get_warmth_character() == pytest.approx(0.8)
    assert processor.get_warmth_mix() == pytest.approx(0.65)
    assert state.get_applied_settings() == {
        "enabled": True,
        "drive_db": 12.5,
        "character": 0.8,
        "mix": 0.65,
    }
    assert edits == ["Warmth edit"]

    previous = state.get_settings()
    for name, value in (
        ("enabled", "true"),
        ("drive_db", -0.1),
        ("drive_db", 18.1),
        ("drive_db", math.nan),
        ("drive_db", True),
        ("character", -0.1),
        ("character", 1.1),
        ("mix", -0.1),
        ("mix", 1.1),
        ("unknown", 0.5),
    ):
        with pytest.raises(ValueError):
            state.set_value(name, value)
        with pytest.raises(ValueError):
            state.set_settings({name: value})
    assert state.get_settings() == previous


@pytest.mark.parametrize("interactive", [False, True])
def test_warmth_state_failure_rolls_back_previous_values(qapp, interactive: bool) -> None:
    class RecordingProcessor:
        def __init__(self) -> None:
            self.settings = asdict(WarmthSettings())
            self.fail_next_mix = False

        def set_warmth_enabled(self, value: bool) -> None:
            self.settings["enabled"] = value

        def set_warmth_drive_db(self, value: float) -> None:
            self.settings["drive_db"] = value

        def set_warmth_character(self, value: float) -> None:
            self.settings["character"] = value

        def set_warmth_mix(self, value: float) -> None:
            if self.fail_next_mix:
                self.fail_next_mix = False
                raise RuntimeError("mix write rejected")
            self.settings["mix"] = value

    processor = RecordingProcessor()
    state = WarmthState(processor)
    state.set_settings({"enabled": True, "drive_db": 8.5, "character": 0.4, "mix": 0.6})
    state._rate_limiter.interval_ms = 5000
    previous = state.get_settings()
    edits: list[str] = []
    errors: list[str] = []
    state.configurationEdited.connect(edits.append)
    state.writeFailed.connect(errors.append)
    processor.fail_next_mix = True

    with pytest.raises(RuntimeError, match="mix write rejected"):
        if interactive:
            state.set_value("drive_db", 14.0)
            assert state.get_settings()["drive_db"] == 14.0
            state.flush()
        else:
            state.set_settings({"enabled": False, "drive_db": 14.0})

    assert state.get_settings() == previous
    assert state.get_applied_settings() == previous
    assert processor.settings == previous
    assert not edits
    assert errors == ["mix write rejected"]


def test_describe_chain_warmth_line_formatting() -> None:
    off = describe_chain(ChainInputs())
    assert list(off) == [
        "cleanup",
        "gate",
        "suppression",
        "deesser",
        "eq",
        "compressor",
        "warmth",
        "limiter",
    ]
    assert off["warmth"].line == "Off"
    assert off["warmth"].metered is False
    assert off["warmth"].activity == 0.0

    on_default = describe_chain(ChainInputs(warmth_enabled=True))
    assert on_default["warmth"].line == f"6 dB {DOT} 50%"

    on_custom = describe_chain(
        ChainInputs(warmth_enabled=True, warmth_drive_db=10.5, warmth_mix=0.73)
    )
    assert on_custom["warmth"].line == f"10.5 dB {DOT} 73%"


def test_qml_scene_warmth_row_inspector_and_controls(quick_window, qapp) -> None:
    window = quick_window
    window.resize(1400, 900)
    qapp.processEvents()

    root = window.rootObject()
    assert root is not None

    def walk_items(item):
        yield item
        for child in item.childItems():
            yield from walk_items(child)

    by_name = {item.objectName(): item for item in walk_items(root) if item.objectName()}
    comp_row = by_name.get("chainNavRow_compressor")
    warmth_row = by_name.get("chainNavRow_warmth")
    limiter_row = by_name.get("chainNavRow_limiter")
    assert comp_row is not None
    assert warmth_row is not None
    assert limiter_row is not None

    def top_y(item) -> float:
        rect = item.mapRectToScene(QRectF(0, 0, item.width(), item.height()))
        return float(rect.top())

    assert top_y(comp_row) < top_y(warmth_row) < top_y(limiter_row)
    assert warmth_row.property("detail") == "Off"

    # Open Warmth inspector via the sidebar row signal.
    warmth_row.opened.emit()
    qapp.processEvents()
    inspector = window.quick_bridge.model["inspector"]
    assert inspector.shown is True
    assert inspector.stageKey == "warmth"

    # Locate the Warmth stage card controls and edit them.
    stages = {stage["key"]: stage for stage in window.quick_bridge.model["stages"]}
    warmth_stage = stages["warmth"]
    assert warmth_stage["title"] == "WARMTH"
    rows = {row["label"]: row["proxy"] for row in warmth_stage["rows"]}
    assert set(rows) == {"Drive", "Character", "Mix"}

    warmth_stage["toggle"].click()
    warmth_stage["toggle"].released()
    rows["Drive"].setValue(11.5)
    rows["Drive"].released()
    rows["Character"].setValue(0.80)
    rows["Character"].released()
    rows["Mix"].setValue(0.70)
    rows["Mix"].released()
    qapp.processEvents()

    assert window.warmth_state.get_settings() == {
        "enabled": True,
        "drive_db": 11.5,
        "character": 0.8,
        "mix": 0.7,
    }
    assert window.processor.is_warmth_enabled() is True
    assert window.processor.get_warmth_drive_db() == pytest.approx(11.5)
    assert window.processor.get_warmth_character() == pytest.approx(0.8)
    assert window.processor.get_warmth_mix() == pytest.approx(0.7)
    assert warmth_row.property("detail") == f"11.5 dB {DOT} 70%"
    assert window.configuration.current.warmth == WarmthSettings(
        enabled=True, drive_db=11.5, character=0.8, mix=0.7
    )
    assert not window.scene_messages


def test_listening_comparison_tracks_warmth_stage() -> None:
    import numpy as np

    from mic_eq.analysis.listening_comparison import render_comparison

    sr = 48_000
    t = np.arange(sr // 2, dtype=np.float32) / sr
    audio = (0.25 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)
    eq = {"enabled": True, "band_gains": [0.0] * 10}
    base_chain = {
        "deesser": {"enabled": False},
        "compressor": {"enabled": False},
        "limiter": {"enabled": True, "ceiling_db": -1.0},
    }

    off_result = render_comparison(
        audio,
        sr,
        eq,
        eq,
        current_chain_settings={**base_chain, "warmth": {"enabled": False}},
        proposed_chain_settings={**base_chain, "warmth": {"enabled": False}},
    )
    assert "warmth" not in off_result.current.rendered_stages
    assert "warmth" not in off_result.proposed.rendered_stages

    on_result = render_comparison(
        audio,
        sr,
        eq,
        eq,
        current_chain_settings={
            **base_chain,
            "warmth": {"enabled": True, "drive_db": 12.0, "character": 0.6, "mix": 1.0},
        },
        proposed_chain_settings={
            **base_chain,
            "warmth": {"enabled": True, "drive_db": 12.0, "character": 0.6, "mix": 1.0},
        },
    )
    assert "warmth" in on_result.current.rendered_stages
    assert on_result.current.rendered_stages.index("warmth") < on_result.current.rendered_stages.index("limiter")


def test_voice_setup_passes_preserved_warmth_into_simulation(monkeypatch) -> None:
    import numpy as np

    from mic_eq.analysis import voice_setup as vs
    from mic_eq.analysis.compressor_calibration import normalise_warmth_settings

    assert normalise_warmth_settings(None) == asdict(WarmthSettings())
    with pytest.raises(ValueError, match="warmth settings are missing"):
        normalise_warmth_settings({"enabled": True})

    seen_warmth: list[dict[str, object]] = []
    real_simulate = vs.simulate_candidate_chain

    def spy_simulate(audio_data, sample_rate, eq_settings, chain_settings=None):
        if isinstance(chain_settings, dict) and "warmth" in chain_settings:
            seen_warmth.append(dict(chain_settings["warmth"]))
        return real_simulate(audio_data, sample_rate, eq_settings, chain_settings)

    monkeypatch.setattr(vs, "simulate_candidate_chain", spy_simulate)

    rng = np.random.default_rng(7)
    sr = 48_000
    noise = (rng.normal(0.0, 0.002, sr * 3)).astype(np.float32)
    t = np.arange(sr * 4, dtype=np.float32) / sr
    envelope = (0.5 * (1.0 + np.sin(2.0 * np.pi * 2.5 * t))).astype(np.float32)
    speech = (
        0.15 * envelope * (np.sin(2.0 * np.pi * 190.0 * t) + 0.4 * np.sin(2.0 * np.pi * 570.0 * t))
        + rng.normal(0.0, 0.002, sr * 4)
    ).astype(np.float32)

    warmth = {"enabled": True, "drive_db": 12.0, "character": 0.5, "mix": 0.75}
    request = vs.VoiceSetupRequest(
        noise,
        speech,
        sr,
        raw_noise_audio=noise,
        raw_speech_audio=speech,
        warmth_settings=warmth,
    )
    vs.analyze_voice_setup(request)

    assert any(entry == warmth for entry in seen_warmth)
    # The frontend-only render before compressor calibration must keep warmth disabled.
    assert any(entry == {"enabled": False} for entry in seen_warmth)
