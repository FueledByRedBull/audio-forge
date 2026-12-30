"""Preset and app-config persistence: legacy migration, schema validation, corrupt-file recovery, and latency-profile and route-key round trips."""

import json
import math
import os
import tempfile
from pathlib import Path
from unittest.mock import Mock

import pytest

from mic_eq import config
from mic_eq.config_parts.presets import MAX_PRESET_FILE_BYTES
from mic_eq.config_parts import app_config as app_config_module
from mic_eq.config_parts.calibration import CalibrationResult
from mic_eq.config_parts import presets as presets_module
from mic_eq.config_parts import shared as shared_module


Preset = config.Preset
AppConfig = config.AppConfig
AppPresetRule = config.AppPresetRule
LatencyCalibrationProfile = config.LatencyCalibrationProfile
DeviceIdentity = config.DeviceIdentity
DevicePresetBinding = config.DevicePresetBinding
InputDevicePreference = config.InputDevicePreference
build_device_route_key = config.build_device_route_key
build_input_device_preference_key = config.build_input_device_preference_key
legacy_latency_profile_key = config.legacy_latency_profile_key


def test_minimal_preset_disables_voice_dynamics_but_keeps_output_protection():
    preset = config.BUILTIN_PRESETS["minimal"]
    assert preset.gate.enabled and preset.rnnoise.enabled
    assert not preset.eq.enabled
    assert not preset.deesser.enabled
    assert not preset.compressor.enabled
    assert preset.limiter.enabled and preset.limiter.careful_output_enabled


def test_new_preset_noise_strength_is_the_factory_default():
    assert Preset().rnnoise.strength == 1.0
    assert config.BUILTIN_PRESETS["minimal"].rnnoise.strength == 1.0


def test_preset_save_is_atomic_and_preserves_existing_file_on_replace_failure(
    tmp_path,
    monkeypatch,
):
    destination = tmp_path / "voice.json"
    destination.write_text("existing", encoding="utf-8")

    def fail_replace(_source, _destination):
        raise OSError("simulated replace failure")

    monkeypatch.setattr(presets_module.os, "replace", fail_replace)

    with pytest.raises(OSError, match="simulated replace failure"):
        config.save_preset(Preset(name="Voice"), destination, overwrite=True)

    assert destination.read_text(encoding="utf-8") == "existing"
    assert list(tmp_path.glob("*.tmp")) == []


def test_list_presets_skips_recursively_malformed_json(tmp_path, monkeypatch):
    presets_dir = tmp_path / "presets"
    presets_dir.mkdir()
    monkeypatch.setattr(presets_module, "get_presets_dir", lambda: presets_dir)
    depth = 1200
    malformed = "{" + '"nested":{' * depth + "0" + "}" * depth + "\n"
    (presets_dir / "deep.json").write_text(malformed, encoding="utf-8")

    assert config.list_presets() == []


def test_load_preset_normalizes_deep_malformed_json(tmp_path, monkeypatch):
    presets_dir = tmp_path / "presets"
    imports_dir = tmp_path / "imports"
    presets_dir.mkdir()
    imports_dir.mkdir()
    monkeypatch.setattr(presets_module, "get_presets_dir", lambda: presets_dir)
    monkeypatch.setattr(presets_module, "get_preset_imports_dir", lambda: imports_dir)
    depth = 1200
    filepath = presets_dir / "deep.json"
    filepath.write_text(
        "{" + '"nested":{' * depth + "0" + "}" * depth + "\n",
        encoding="utf-8",
    )

    with pytest.raises(config.PresetValidationError, match="invalid or corrupted"):
        config.load_preset(filepath)


def _set_huge_integer(data: dict, target: str) -> None:
    huge = int("9" * 400)
    if target == "eq_gain":
        data["eq"]["bands"][0]["gain_db"] = huge
    else:
        data["gate"][target] = huge


@pytest.mark.parametrize("target", ["threshold_db", "gate_mode", "eq_gain"])
def test_oversized_integer_in_preset_is_rejected_and_skipped(
    tmp_path, monkeypatch, target
):
    presets_dir = tmp_path / "presets"
    imports_dir = tmp_path / "imports"
    presets_dir.mkdir()
    imports_dir.mkdir()
    monkeypatch.setattr(presets_module, "get_presets_dir", lambda: presets_dir)
    monkeypatch.setattr(presets_module, "get_preset_imports_dir", lambda: imports_dir)
    good_path = config.save_preset(Preset(name="Good"))
    data = Preset(name="Huge").to_dict()
    _set_huge_integer(data, target)
    huge_path = presets_dir / "huge.json"
    huge_path.write_text(json.dumps(data), encoding="utf-8")

    with pytest.raises(config.PresetValidationError):
        Preset.from_dict(data)
    with pytest.raises(config.PresetValidationError):
        config.load_preset(huge_path)
    assert config.list_presets() == [("Good", good_path)]


def test_oversized_integer_is_rejected_by_lenient_range_validation():
    data = Preset(name="Older").to_dict()
    data["version"] = shared_module.OLDEST_OPENED_VERSION
    data["gate"]["threshold_db"] = int("9" * 400)

    with pytest.raises(config.PresetValidationError, match="threshold_db"):
        Preset.from_dict(data)


def test_oversized_integer_is_a_value_error_in_eq_settings():
    data = Preset(name="Huge").to_dict()["eq"]
    data["bands"][0]["gain_db"] = int("9" * 400)

    with pytest.raises(ValueError, match="gain_db must be a finite number"):
        config.EQSettings.from_dict(data)


def test_exclusive_preset_creation_wins_against_a_competing_writer(
    tmp_path, monkeypatch
):
    destination = tmp_path / "race.json"

    def competing_writer(_source, target):
        Path(target).write_text("occupied", encoding="utf-8")
        raise FileExistsError("destination appeared during publication")

    monkeypatch.setattr(presets_module.os, "rename", competing_writer)
    monkeypatch.setattr(presets_module.os, "link", competing_writer)

    with pytest.raises(FileExistsError):
        config.save_preset(Preset(name="Race"), destination)

    assert destination.read_text(encoding="utf-8") == "occupied"
    assert list(tmp_path.glob("*.tmp")) == []


def test_invalid_config_is_preserved_before_falling_back_to_defaults(
    tmp_path, monkeypatch
):
    filepath = tmp_path / "config.json"
    source = '{"window_geometry":'
    filepath.write_text(source, encoding="utf-8")
    monkeypatch.setattr(app_config_module, "get_config_file", lambda: filepath)

    assert app_config_module.load_config() == AppConfig()
    assert filepath.read_text(encoding="utf-8") == source
    assert filepath.with_name("config.json.corrupt").read_text(encoding="utf-8") == source


def test_newer_config_schema_is_preserved_before_falling_back_to_defaults(
    tmp_path, monkeypatch
):
    filepath = tmp_path / "config.json"
    source = json.dumps({"schema_version": config.CONFIG_SCHEMA_VERSION + 1})
    filepath.write_text(source, encoding="utf-8")
    monkeypatch.setattr(app_config_module, "get_config_file", lambda: filepath)

    loaded = app_config_module.load_config()
    assert loaded == AppConfig()
    assert loaded.save_blocked_reason
    assert app_config_module.save_config(loaded) is False
    assert filepath.read_text(encoding="utf-8") == source
    assert filepath.with_name("config.json.corrupt").read_text(encoding="utf-8") == source


def test_invalid_config_backup_collision_uses_exclusive_next_slot(tmp_path, monkeypatch):
    filepath = tmp_path / "config.json"
    filepath.write_text('{"broken":', encoding="utf-8")
    existing_backup = filepath.with_name("config.json.corrupt")
    existing_backup.write_text("keep this recovery copy", encoding="utf-8")
    monkeypatch.setattr(app_config_module, "get_config_file", lambda: filepath)

    app_config_module.load_config()

    assert existing_backup.read_text(encoding="utf-8") == "keep this recovery copy"
    assert filepath.with_name("config.json.corrupt.1").read_text(encoding="utf-8") == (
        '{"broken":'
    )


def test_a_schema_2_config_without_the_quit_prompt_key_asks_and_then_saves_it():
    loaded = AppConfig.from_dict({"schema_version": 2, "close_to_tray": True})
    assert loaded.confirm_quit_when_live is True and loaded.close_to_tray is True
    loaded.confirm_quit_when_live = False
    saved = loaded.to_dict()
    assert saved["schema_version"] == config.CONFIG_SCHEMA_VERSION == 5
    assert AppConfig.from_dict(saved).confirm_quit_when_live is False
    assert AppConfig.from_dict({"confirm_quit_when_live": "no"}).confirm_quit_when_live is True


def _config_as_1_25_0_wrote_it(start_audio_on_open: bool) -> dict:
    """Every key 1.25.0's AppConfig.to_dict wrote, under schema 2, mostly non-default."""
    mic = DeviceIdentity(
        name="Studio Mic", endpoint_id="{0.0.1.00000000}.{abc}", host_api="WASAPI",
        direction="input",
    )
    out = DeviceIdentity(
        name="Speakers", endpoint_id="{0.0.0.00000000}.{def}", host_api="WASAPI",
        direction="output",
    )
    route = build_device_route_key(mic, out)
    return {
        "schema_version": 2,
        "last_input_device": mic.name,
        "last_output_device": out.name,
        "last_input_device_identity": mic.to_dict(),
        "last_output_device_identity": out.to_dict(),
        "preview_playback_device_id": "preview-id",
        "input_channel_mode": "left",
        "input_cleanup_mode": "gentle",
        "last_preset": "builtin:voice",
        "startup_preset": "custom:Warm",
        "window_geometry": {"x": 10, "y": 20, "width": 900, "height": 700},
        "use_measured_latency": False,
        "voice_setup_dynamics_intensity": "custom",
        "voice_setup_custom_p95_db": 4.5,
        "voice_setup_custom_peak_cap_db": 9.0,
        "latency_calibration_profiles": {},
        "auto_apply_device_presets": False,
        "device_preset_bindings": {
            route: {"preset_id": "custom:Warm", "provenance": "explicit_user"}
        },
        "input_device_preferences": {
            build_input_device_preference_key(mic): {
                "channel_mode": "left", "cleanup_mode": "gentle",
                "provenance": "explicit_user",
            }
        },
        "route_input_preferences": {},
        "user_muted": True,
        "close_to_tray": True,
        "confirm_quit_when_live": False,
        "mute_hotkey": "Ctrl+Alt+M",
        "mute_hotkey_mode": "hold",
        "start_audio_on_open": start_audio_on_open,
        "calibration_results": [],
        "first_run_setup_state": "completed",
        "first_run_setup_step": "voice",
        "first_run_setup_steps": {
            step: "completed" for step in app_config_module.FIRST_RUN_SETUP_STEPS
        },
    }


@pytest.mark.parametrize("start_audio_on_open", [True, False])
def test_a_1_25_0_config_upgrades_to_schema_3_on_the_next_save(
    tmp_path, monkeypatch, start_audio_on_open
):
    stored = _config_as_1_25_0_wrote_it(start_audio_on_open)
    assert set(stored) == set(AppConfig().to_dict()) - {
        "input_exclusive_mode", "monitor_device_identity", "monitor_volume",
        "check_for_updates_enabled", "last_update_check_utc",
        "processing_transport", "apo_endpoint_id", "apo_disable_raw_bypass",
        "aec_enabled", "aec_suppression_mode", "aec_fixed_delay_ms",
        "aec_reference_device", "df_voice_hold_enabled",
        "df_adaptive_ladder_enabled", "vg_click_ducking_enabled",
        "vg_pop_guard_enabled", "vg_speech_protection_enabled",
        "vg_click_max_attenuation_db", "vg_pop_max_hpf_hz",
        "vg_max_speech_attenuation_db", "mic_volume_lock_enabled",
        "mic_volume_lock_percent", "app_preset_rules",
        "app_preset_restore_on_exit", "game_mode_pause_ui",
        "status_pill_enabled", "status_pill_corner",
        "power_release_on_lock", "auto_mute_on_screen_lock",
    }
    filepath = tmp_path / "config.json"
    source = json.dumps(stored, indent=2)
    filepath.write_text(source, encoding="utf-8")
    monkeypatch.setattr(app_config_module, "get_config_file", lambda: filepath)

    loaded = app_config_module.load_config()

    assert loaded.load_warning is None and loaded.save_blocked_reason is None
    assert filepath.read_text(encoding="utf-8") == source
    assert not filepath.with_name("config.json.corrupt").exists()
    written = loaded.to_dict()
    assert {key: written[key] for key in stored if key != "schema_version"} == {
        key: value for key, value in stored.items() if key != "schema_version"
    }
    assert loaded.start_audio_on_open is start_audio_on_open
    assert loaded.monitor_device_identity is None
    assert loaded.monitor_volume == 0.8
    assert loaded.check_for_updates_enabled is True
    assert loaded.last_update_check_utc == ""

    assert app_config_module.save_config(loaded) is True
    assert json.loads(filepath.read_text(encoding="utf-8"))["schema_version"] == 5
    assert app_config_module.load_config() == loaded


def test_a_schema_2_config_without_start_on_open_keeps_audio_off_at_open():
    stored = _config_as_1_25_0_wrote_it(True)
    del stored["start_audio_on_open"]
    assert AppConfig.from_dict(stored).start_audio_on_open is False
    assert AppConfig.from_dict({**stored, "start_audio_on_open": "yes"}).start_audio_on_open is False
    del stored["schema_version"]
    assert AppConfig.from_dict({**stored, "schema_version": 3}).start_audio_on_open is True


def test_a_schema_3_config_keeps_the_monitor_and_update_check_settings(
    tmp_path, monkeypatch
):
    original = AppConfig(
        monitor_device_identity=DeviceIdentity(
            name="Headphones", endpoint_id="render-hp", host_api="WASAPI", direction="output"
        ),
        monitor_volume=0.35,
        check_for_updates_enabled=False,
        last_update_check_utc="2026-12-01T09:30:00Z",
    )
    filepath = tmp_path / "config.json"
    monkeypatch.setattr(app_config_module, "get_config_file", lambda: filepath)

    assert app_config_module.save_config(original) is True
    written = json.loads(filepath.read_text(encoding="utf-8"))
    loaded = app_config_module.load_config()

    assert written["schema_version"] == 5
    assert loaded.load_warning is None
    assert loaded == original
    assert loaded.check_for_updates_enabled is False
    assert loaded.monitor_device_identity == original.monitor_device_identity


def test_a_schema_3_config_migrates_input_exclusive_mode_default_and_round_trips():
    old = AppConfig.from_dict({"schema_version": 3, "use_measured_latency": True})
    assert old.input_exclusive_mode is False
    old.input_exclusive_mode = True
    saved = old.to_dict()
    assert saved["schema_version"] == 5
    assert saved["input_exclusive_mode"] is True
    assert AppConfig.from_dict(saved).input_exclusive_mode is True
    assert AppConfig.from_dict({"schema_version": 4, "input_exclusive_mode": "yes"}).input_exclusive_mode is False


def test_negative_config_schema_is_rejected():
    with pytest.raises(config.PresetValidationError, match="cannot be negative"):
        AppConfig.from_dict({"schema_version": -1})


def test_config_write_is_blocked_when_recovery_copy_cannot_be_created(
    tmp_path, monkeypatch
):
    filepath = tmp_path / "config.json"
    filepath.write_text('{"broken":', encoding="utf-8")
    monkeypatch.setattr(app_config_module, "get_config_file", lambda: filepath)
    monkeypatch.setattr(
        app_config_module.shutil,
        "copyfileobj",
        Mock(side_effect=OSError("read-only")),
    )

    loaded = app_config_module.load_config()

    assert loaded.save_blocked_reason
    assert app_config_module.save_config(loaded) is False
    assert filepath.read_text(encoding="utf-8") == '{"broken":'
    assert not filepath.with_name("config.json.corrupt").exists()


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("name", {"not": "text"}, "preset name must be a string"),
        ("description", ["not", "text"], "preset description must be a string"),
    ],
)
def test_preset_rejects_non_string_metadata(field, value, message):
    with pytest.raises(config.PresetValidationError, match=message):
        Preset.from_dict({field: value})


def test_app_config_latency_profiles_round_trip():
    profile = LatencyCalibrationProfile(
        measured_round_trip_ms=36.5,
        estimated_one_way_ms=18.25,
        applied_compensation_ms=18.25,
        confidence=0.92,
        sample_rate=48000,
        timestamp_utc="2026-02-16T00:00:00Z",
        route_latency_ms=36.5,
        engine_latency_ms=24.0,
        total_latency_ms=60.5,
        engine_config_signature='{"noise_model":"rnnoise"}',
    )
    input_identity = DeviceIdentity(name="Mic A", is_default=False)
    output_identity = DeviceIdentity(name="Out B", is_default=True)
    key = build_device_route_key(input_identity, output_identity)

    cfg = AppConfig(
        last_input_device="Mic A",
        last_output_device="Out B",
        preview_playback_device_id="preview-id",
        last_input_device_identity=input_identity,
        last_output_device_identity=output_identity,
        input_channel_mode="phase_safe_mono",
        use_measured_latency=True,
        latency_calibration_profiles={key: profile},
    )

    raw = cfg.to_dict()
    assert raw["schema_version"] == config.CONFIG_SCHEMA_VERSION
    restored = AppConfig.from_dict(raw)

    assert restored.use_measured_latency is True
    assert restored.input_channel_mode == "phase_safe_mono"
    assert key in restored.latency_calibration_profiles
    assert restored.last_input_device_identity == input_identity
    assert restored.last_output_device_identity == output_identity
    assert restored.preview_playback_device_id == "preview-id"
    restored_profile = restored.latency_calibration_profiles[key]
    assert restored_profile.measured_round_trip_ms == 36.5
    assert restored_profile.estimated_one_way_ms == 18.25
    assert restored_profile.applied_compensation_ms == 18.25
    assert restored_profile.route_latency_ms == 36.5
    assert restored_profile.engine_latency_ms == 24.0
    assert restored_profile.total_latency_ms == 60.5
    assert restored_profile.engine_config_signature == '{"noise_model":"rnnoise"}'
    assert restored_profile.confidence == 0.92


def test_invalid_latency_profile_is_dropped_without_discarding_other_config():
    route_key = build_device_route_key(
        DeviceIdentity(name="Mic"),
        DeviceIdentity(name="Output"),
    )

    restored = AppConfig.from_dict(
        {
            "input_channel_mode": "left",
            "latency_calibration_profiles": {
                route_key: {
                    "measured_round_trip_ms": 20.0,
                    "estimated_one_way_ms": 0.0,
                    "applied_compensation_ms": 20.0,
                    "confidence": 0.9,
                    "route_latency_ms": "nan",
                }
            },
        }
    )

    assert restored.input_channel_mode == "left"
    assert restored.latency_calibration_profiles == {}


def test_latency_profile_total_is_derived_from_validated_components():
    profile = LatencyCalibrationProfile.from_dict(
        {
            "measured_round_trip_ms": 20.0,
            "estimated_one_way_ms": 0.0,
            "applied_compensation_ms": 20.0,
            "confidence": 0.9,
            "route_latency_ms": 20.0,
            "engine_latency_ms": 7.5,
            "total_latency_ms": 9999.0,
        }
    )

    assert profile.total_latency_ms == 27.5


def test_device_route_keys_ignore_default_status_and_survive_endpoint_rename():
    original_input = DeviceIdentity(
        name="Old Mic Name",
        is_default=False,
        endpoint_id="endpoint-input",
        host_api="WASAPI",
        direction="input",
    )
    renamed_input = DeviceIdentity(
        name="New Mic Name",
        is_default=True,
        endpoint_id="endpoint-input",
        host_api="wasapi",
        direction="input",
    )
    output = DeviceIdentity(
        name="Cable",
        endpoint_id="endpoint-output",
        host_api="WASAPI",
        direction="output",
    )

    assert build_device_route_key(
        original_input, output
    ) == build_device_route_key(renamed_input, output)


def test_fallback_route_keys_survive_windows_format_changes():
    original_input = DeviceIdentity(
        name="Microphone",
        host_api="WASAPI",
        direction="input",
        sample_rate=44_100,
        channels=1,
        name_ordinal=0,
    )
    changed_input = DeviceIdentity(
        name="Microphone",
        host_api="wasapi",
        direction="input",
        sample_rate=48_000,
        channels=2,
        name_ordinal=0,
    )
    output = DeviceIdentity(name="Cable", direction="output", name_ordinal=0)

    assert build_device_route_key(
        original_input, output
    ) == build_device_route_key(changed_input, output)


def test_device_identity_rejects_nonfinite_or_mistyped_persisted_fields():
    identity = DeviceIdentity.from_dict(
        {
            "name": "Microphone",
            "is_default": "false",
            "endpoint_id": {"not": "an id"},
            "host_api": ["WASAPI"],
            "direction": 123,
            "sample_rate": math.inf,
            "channels": 1.5,
            "name_ordinal": -1,
        }
    )

    assert identity == DeviceIdentity(name="Microphone")
    assert DeviceIdentity.from_dict({"name": {"not": "a name"}}) is None


def test_endpoint_route_keys_round_trip_through_app_config_without_collapsing():
    input_device = DeviceIdentity(
        name="Microphone",
        endpoint_id="endpoint-input",
        host_api="WASAPI",
        direction="input",
    )
    output_device = DeviceIdentity(
        name="Cable",
        endpoint_id="endpoint-output",
        host_api="WASAPI",
        direction="output",
    )
    route_key = build_device_route_key(input_device, output_device)
    profile = LatencyCalibrationProfile(
        measured_round_trip_ms=12.0,
        estimated_one_way_ms=12.0,
        applied_compensation_ms=12.0,
        confidence=0.9,
        route_latency_ms=12.0,
    )
    configured = AppConfig(
        latency_calibration_profiles={route_key: profile},
        device_preset_bindings={route_key: DevicePresetBinding("builtin:broadcast")},
    )

    restored = AppConfig.from_dict(configured.to_dict())

    assert set(restored.latency_calibration_profiles) == {route_key}
    assert set(restored.device_preset_bindings) == {route_key}
    assert '{"input":null,"output":null}' not in restored.device_preset_bindings


def test_structured_route_keys_preserve_delimiters_in_device_names():
    input_device = DeviceIdentity(
        name="USB Mic || Desk",
        host_api="WASAPI",
        direction="input",
    )
    output_device = DeviceIdentity(name="Speakers", direction="output")
    route_key = build_device_route_key(input_device, output_device)
    profile = LatencyCalibrationProfile(
        measured_round_trip_ms=12.0,
        estimated_one_way_ms=12.0,
        applied_compensation_ms=12.0,
        confidence=0.9,
    )

    restored = AppConfig.from_dict(
        {"latency_calibration_profiles": {route_key: profile.to_dict()}}
    )

    assert set(restored.latency_calibration_profiles) == {route_key}
    parsed = config.parse_latency_profile_key(route_key)
    assert parsed is not None
    parsed_input, parsed_output = parsed
    assert parsed_input is not None
    assert parsed_output is not None
    assert parsed_input.name == input_device.name.lower()
    assert parsed_input.host_api == input_device.host_api.lower()
    assert parsed_output.name == output_device.name.lower()


def test_malformed_route_keys_are_dropped_instead_of_collapsing_to_null_route():
    profile = LatencyCalibrationProfile(
        measured_round_trip_ms=12.0,
        estimated_one_way_ms=12.0,
        applied_compensation_ms=12.0,
        confidence=0.9,
    )
    malformed_keys = ("{}", '{"input":null,"output":null}', "||")
    restored = AppConfig.from_dict(
        {
            "latency_calibration_profiles": {
                key: profile.to_dict() for key in malformed_keys
            },
            "device_preset_bindings": {
                key: "builtin:broadcast" for key in malformed_keys
            },
        }
    )

    assert restored.latency_calibration_profiles == {}
    assert restored.device_preset_bindings == {}


def test_malformed_legacy_device_names_are_not_stringified():
    restored = AppConfig.from_dict(
        {
            "last_input_device": {"unexpected": "object"},
            "last_output_device": 42,
        }
    )

    assert restored.last_input_device == ""
    assert restored.last_output_device == ""
    assert restored.last_input_device_identity is None
    assert restored.last_output_device_identity is None


def test_device_preset_bindings_round_trip_with_provenance():
    route_key = build_device_route_key(
        DeviceIdentity(name="Mic", is_default=True),
        DeviceIdentity(name="Cable", is_default=False),
    )
    config_value = AppConfig(
        auto_apply_device_presets=False,
        device_preset_bindings={
            route_key: DevicePresetBinding("builtin:broadcast", "explicit_user")
        },
    )

    restored = AppConfig.from_dict(config_value.to_dict())
    assert restored.auto_apply_device_presets is False
    assert restored.device_preset_bindings[route_key] == DevicePresetBinding(
        "builtin:broadcast", "explicit_user"
    )

    file_bound = AppConfig(
        device_preset_bindings={
            route_key: DevicePresetBinding("custom-file:Voice.json", "explicit_user")
        }
    )
    file_restored = AppConfig.from_dict(file_bound.to_dict())
    assert file_restored.device_preset_bindings[route_key] == DevicePresetBinding(
        "custom-file:Voice.json", "explicit_user"
    )

    marked = AppConfig(
        device_preset_bindings={
            route_key: DevicePresetBinding("custom:Voice.json", "legacy_migration")
        }
    )
    assert AppConfig.from_dict(marked.to_dict()).device_preset_bindings == (
        marked.device_preset_bindings
    )


def test_first_run_setup_progress_round_trips_and_invalid_values_fail_closed():
    configured = AppConfig(
        first_run_setup_state="in_progress",
        first_run_setup_step="latency",
        first_run_setup_steps={
            "devices": "completed",
            "route": "completed",
            "latency": "pending",
            "voice": "skipped",
        },
    )
    restored = AppConfig.from_dict(configured.to_dict())
    assert restored.first_run_setup_state == "in_progress"
    assert restored.first_run_setup_step == "latency"
    assert restored.first_run_setup_steps == configured.first_run_setup_steps

    invalid = AppConfig.from_dict(
        {
            "first_run_setup_state": "magical",
            "first_run_setup_step": "telemetry",
            "first_run_setup_steps": {"devices": "unknown", "route": "completed"},
        }
    )
    assert invalid.first_run_setup_state == "not_started"
    assert invalid.first_run_setup_step == "devices"
    assert invalid.first_run_setup_steps == {
        "devices": "pending",
        "route": "completed",
        "latency": "pending",
        "voice": "pending",
    }


def test_a_config_without_first_run_progress_starts_the_first_run_setup():
    loaded = AppConfig.from_dict(
        {
            "last_input_device": "Existing Microphone",
            "use_measured_latency": False,
        }
    )

    assert loaded.first_run_setup_state == "not_started"
    assert set(loaded.first_run_setup_steps.values()) == {"pending"}


def test_voice_setup_dynamics_preferences_round_trip_and_migrate():
    configured = AppConfig(
        voice_setup_dynamics_intensity="custom",
        voice_setup_custom_p95_db=4.25,
        voice_setup_custom_peak_cap_db=9.5,
    )
    restored = AppConfig.from_dict(configured.to_dict())

    assert restored.voice_setup_dynamics_intensity == "custom"
    assert restored.voice_setup_custom_p95_db == 4.25
    assert restored.voice_setup_custom_peak_cap_db == 9.5

    legacy = AppConfig.from_dict({})
    assert legacy.voice_setup_dynamics_intensity == "balanced"
    assert legacy.voice_setup_custom_p95_db == 3.5
    assert legacy.voice_setup_custom_peak_cap_db == 8.0

    invalid = AppConfig.from_dict(
        {
            "voice_setup_dynamics_intensity": "maximum",
            "voice_setup_custom_p95_db": 50,
            "voice_setup_custom_peak_cap_db": -2,
        }
    )
    assert invalid.voice_setup_dynamics_intensity == "balanced"
    assert invalid.voice_setup_custom_p95_db == 8.0
    assert invalid.voice_setup_custom_peak_cap_db == 1.5


@pytest.mark.parametrize(
    ("raw", "expected"),
    [(9.0, 8.0), (0.2, 1.0), ("12", 8.0), (4.25, 4.25), (float("nan"), 3.5),
     (float("inf"), 3.5), ("x", 3.5), (True, 3.5), (None, 3.5), (10**400, 3.5)],
)
def test_an_out_of_range_custom_p95_is_clamped_not_reset(raw, expected):
    assert AppConfig.from_dict({"voice_setup_custom_p95_db": raw}).voice_setup_custom_p95_db == expected


@pytest.mark.parametrize("payload", [[], "bad", None])
def test_app_config_non_object_payload_returns_defaults(payload):
    restored = AppConfig.from_dict(payload)

    assert restored == AppConfig()


@pytest.mark.parametrize(
    ("value", "expected"), [(False, False), ("false", True)], ids=["false-boolean", "corrupt-string-to-default"]
)
def test_app_config_restores_a_boolean_and_defaults_a_corrupt_one(value, expected):
    restored = AppConfig.from_dict({"use_measured_latency": value})

    assert restored.use_measured_latency is expected


@pytest.mark.parametrize(
    ("value", "expected"),
    [(value, "phase_safe_mono") for value in ["bad", "", 1, True, None, ["left"]]]
    + [(value, value) for value in ["average", "left", "right", "max_rms"]],
    ids=["bad", "empty", "int", "bool", "none", "list", "average", "left", "right", "max_rms"],
)
def test_app_config_normalizes_input_channel_mode(value, expected):
    restored = AppConfig.from_dict({"input_channel_mode": value})

    assert restored.input_channel_mode == expected


def test_app_config_uses_phase_safe_input_for_new_config():
    assert AppConfig().input_channel_mode == "phase_safe_mono"
    assert AppConfig.from_dict({}).input_channel_mode == "phase_safe_mono"


@pytest.mark.parametrize("payload", [[], "bad", None])
def test_load_config_falls_back_to_defaults_for_non_object_json(
    payload, monkeypatch, tmp_path
):
    config_path = tmp_path / "config.json"
    with open(config_path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle)

    monkeypatch.setattr(app_config_module, "get_config_file", lambda: config_path)

    restored = app_config_module.load_config()

    assert restored == AppConfig()


def test_app_config_ignores_invalid_window_geometry_values():
    for value in (
        ["not", "a", "dict"],
        "invalid",
        {"x": 1, "y": 2},
        {"x": 1, "y": 2, "width": math.inf, "height": 700},
        {"x": 1, "y": 2, "width": 10**400, "height": 700},
    ):
        restored = AppConfig.from_dict(
            {"window_geometry": value, "last_preset": "Keep"}
        )

        assert restored.window_geometry is None
        assert restored.last_preset == "Keep"


@pytest.mark.parametrize("field", ["calibration_reliability", "custom_p95"])
def test_oversized_integer_in_config_json_keeps_the_other_settings(
    tmp_path, monkeypatch, field
):
    huge = 10**400
    payload: dict = {"schema_version": config.CONFIG_SCHEMA_VERSION, "last_preset": "Keep"}
    if field == "calibration_reliability":
        entry = CalibrationResult.capture(
            "eq_only", "route", {"eq": {}}, "flat", ("eq",), 0.5
        ).to_dict()
        entry["noise_reference_reliability"] = huge
        payload["calibration_results"] = [entry]
    else:
        payload["voice_setup_custom_p95_db"] = huge
    filepath = tmp_path / "config.json"
    filepath.write_text(json.dumps(payload), encoding="utf-8")
    monkeypatch.setattr(app_config_module, "get_config_file", lambda: filepath)

    loaded = app_config_module.load_config()

    assert loaded.last_preset == "Keep"
    assert loaded.calibration_results == []
    assert not filepath.with_name("config.json.corrupt").exists()


@pytest.mark.parametrize(
    "field", ["last_preset", "startup_preset"]
)
@pytest.mark.parametrize(
    "value", [123, ["builtin:voice"], {"preset": "voice"}, True, None]
)
def test_app_config_normalizes_invalid_preset_ids_to_safe_strings(field, value):
    restored = AppConfig.from_dict({field: value})

    assert getattr(restored, field) == ""
    assert isinstance(getattr(restored, field), str)


def test_app_config_ignores_retired_window_layout_fields():
    restored = AppConfig.from_dict(
        {
            "main_splitter_sizes": [420, 680],
            "main_control_tab_index": 1,
            "last_preset": "builtin:voice",
        }
    )

    assert restored.last_preset == "builtin:voice"
    saved = restored.to_dict()
    assert "main_splitter_sizes" not in saved
    assert "main_control_tab_index" not in saved


def test_app_config_accepts_and_clamps_valid_window_geometry():
    restored = AppConfig.from_dict(
        {"window_geometry": {"x": 10.2, "y": 20.7, "width": 300.0, "height": 200.0}}
    )

    assert restored.window_geometry == {"x": 10, "y": 21, "width": 640, "height": 480}


def test_app_config_keeps_only_a_true_maximized_window_flag():
    geometry = {"x": 10, "y": 20, "width": 800, "height": 600}
    restored = AppConfig.from_dict({"window_geometry": {**geometry, "maximized": True}})
    assert restored.window_geometry == {**geometry, "maximized": True}
    for value in (False, 1, "yes", None):
        restored = AppConfig.from_dict({"window_geometry": {**geometry, "maximized": value}})
        assert restored.window_geometry == geometry


def test_app_config_migrates_legacy_device_names_and_profile_keys():
    profile = LatencyCalibrationProfile(
        measured_round_trip_ms=28.0,
        estimated_one_way_ms=14.0,
        applied_compensation_ms=14.0,
        confidence=0.8,
        sample_rate=48000,
        timestamp_utc="2026-03-27T00:00:00Z",
    )
    legacy_key = legacy_latency_profile_key("Mic A", "Out B")

    restored = AppConfig.from_dict(
        {
            "last_input_device": "Mic A",
            "last_output_device": "Out B",
            "latency_calibration_profiles": {
                legacy_key: profile.to_dict(),
            },
        }
    )

    expected_key = build_device_route_key(
        DeviceIdentity(name="Mic A", is_default=False),
        DeviceIdentity(name="Out B", is_default=False),
    )

    assert restored.last_input_device_identity == DeviceIdentity(
        name="Mic A", is_default=False
    )
    assert restored.last_output_device_identity == DeviceIdentity(
        name="Out B", is_default=False
    )
    assert expected_key in restored.latency_calibration_profiles
    assert legacy_key not in restored.latency_calibration_profiles
    restored_profile = restored.latency_calibration_profiles[expected_key]
    assert restored_profile.measured_round_trip_ms == 28.0
    assert restored_profile.route_latency_ms == 28.0
    assert restored_profile.engine_latency_ms == 0.0
    assert restored_profile.total_latency_ms == 28.0


def test_load_preset_rejects_path_outside_allowlisted_roots():
    with (
        tempfile.TemporaryDirectory() as appdata_dir,
        tempfile.TemporaryDirectory() as outside_dir,
    ):
        old_appdata = os.environ.get("APPDATA")
        os.environ["APPDATA"] = appdata_dir
        try:
            outside_path = Path(outside_dir) / "outside.json"
            with open(outside_path, "w", encoding="utf-8") as f:
                json.dump(Preset(name="Outside").to_dict(), f, indent=2)

            try:
                config.load_preset(outside_path)
                assert False, (
                    "Expected PresetValidationError for outside allowlisted roots"
                )
            except config.PresetValidationError as e:
                assert "allowed preset roots" in str(e)
        finally:
            if old_appdata is None:
                os.environ.pop("APPDATA", None)
            else:
                os.environ["APPDATA"] = old_appdata


def test_load_preset_allows_imports_root():
    with tempfile.TemporaryDirectory() as appdata_dir:
        old_appdata = os.environ.get("APPDATA")
        os.environ["APPDATA"] = appdata_dir
        try:
            imports_dir = config.get_preset_imports_dir()
            preset_path = imports_dir / "imported.json"
            with open(preset_path, "w", encoding="utf-8") as f:
                json.dump(Preset(name="Imported").to_dict(), f, indent=2)

            loaded = config.load_preset(preset_path)
            assert loaded.name == "Imported"
        finally:
            if old_appdata is None:
                os.environ.pop("APPDATA", None)
            else:
                os.environ["APPDATA"] = old_appdata


def test_load_preset_rejects_oversized_file_before_json_parse(tmp_path, monkeypatch):
    monkeypatch.setenv("APPDATA", str(tmp_path))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    preset_path = config.get_presets_dir() / "oversized.json"
    preset_path.write_bytes(b"{" + b" " * MAX_PRESET_FILE_BYTES)

    with pytest.raises(config.PresetValidationError, match="file too large"):
        config.load_preset(preset_path)


def test_preset_rejects_non_finite_numeric_values():
    data = Preset(name="Bad").to_dict()
    for band in data["eq"]["bands"]:
        band["gain_db"] = math.nan

    try:
        Preset.from_dict(data)
        assert False, "Expected non-finite EQ gain to be rejected"
    except config.PresetValidationError as e:
        assert "finite number" in str(e)


def test_preset_rejects_string_booleans():
    data = Preset(name="Bad").to_dict()
    data["eq"]["enabled"] = "false"

    try:
        Preset.from_dict(data)
        assert False, "Expected string boolean to be rejected"
    except config.PresetValidationError as e:
        assert "must be true or false" in str(e)


@pytest.mark.parametrize(
    ("section", "field", "value", "related"),
    [
        ("rnnoise", "model", "unknown-model", None),
        ("gate", "gate_mode", 1.5, None),
        ("deesser", "low_cut_hz", 12000.0, {"high_cut_hz": 11000.0}),
        ("gate", "vad_threshold", float("nan"), None),
        ("compressor", "ratio", [4], None),
    ],
)
def test_current_schema_rejects_semantic_repairs(section, field, value, related):
    payload = Preset().to_dict()
    payload[section][field] = value
    if related:
        payload[section].update(related)

    with pytest.raises(config.PresetValidationError):
        Preset.from_dict(payload)


def test_save_rejects_invalid_current_schema_without_overwriting_existing_file(
    tmp_path,
):
    destination = tmp_path / "existing.json"
    destination.write_text("preserve me", encoding="utf-8")
    preset = Preset()
    preset.rnnoise.model = "unknown-model"

    with pytest.raises(config.PresetValidationError):
        config.save_preset(preset, destination, overwrite=True)

    assert destination.read_text(encoding="utf-8") == "preserve me"


@pytest.mark.parametrize("mutation", ["unknown", "missing"])
def test_current_schema_rejects_unknown_or_missing_section_fields(mutation):
    payload = Preset().to_dict()
    if mutation == "unknown":
        payload["gate"]["threshold_dbb"] = -30.0
    else:
        del payload["gate"]["release_ms"]

    with pytest.raises(config.PresetValidationError):
        Preset.from_dict(payload)


def test_eq_band_frequencies_round_trip():
    data = Preset(name="Auto EQ").to_dict()
    frequencies = [
        72.0,
        144.0,
        300.0,
        650.0,
        1300.0,
        2600.0,
        5100.0,
        8200.0,
        11800.0,
        15500.0,
    ]
    for band, frequency in zip(data["eq"]["bands"], frequencies):
        band["frequency_hz"] = frequency

    preset = Preset.from_dict(data)

    assert preset.eq.band_freqs == frequencies


def test_saved_auto_eq_preset_round_trips_dynamic_band_frequencies():
    with tempfile.TemporaryDirectory() as appdata_dir:
        old_appdata = os.environ.get("APPDATA")
        os.environ["APPDATA"] = appdata_dir
        try:
            dynamic_freqs = [
                83.0,
                205.0,
                310.0,
                490.0,
                760.0,
                2300.0,
                3650.0,
                5800.0,
                8400.0,
                15600.0,
            ]
            preset = Preset(name="Auto EQ Dynamic")
            preset.eq.band_freqs = dynamic_freqs
            preset.eq.band_gains = [
                -1.0,
                0.0,
                0.5,
                -0.3,
                1.0,
                2.4,
                -1.2,
                0.7,
                -0.4,
                1.1,
            ]
            preset.eq.band_qs = [1.0, 1.4, 1.6, 1.8, 2.1, 4.8, 2.4, 1.9, 1.3, 0.8]

            path = config.save_preset(
                preset, config.get_presets_dir() / "auto_eq_dynamic.json"
            )
            loaded = config.load_preset(path)

            assert loaded.eq.band_freqs == dynamic_freqs
            assert loaded.eq.band_gains == preset.eq.band_gains
            assert loaded.eq.band_qs == preset.eq.band_qs
        finally:
            if old_appdata is None:
                os.environ.pop("APPDATA", None)
            else:
                os.environ["APPDATA"] = old_appdata


def test_legacy_input_modes_migrate_only_to_the_known_stable_device() -> None:
    input_identity = DeviceIdentity(
        name="Old mic",
        endpoint_id="input-old",
        host_api="WASAPI",
        direction="input",
    )
    config = AppConfig.from_dict(
        {
            "last_input_device": input_identity.name,
            "last_input_device_identity": input_identity.to_dict(),
            "input_channel_mode": "left",
            "input_cleanup_mode": "gentle",
        }
    )

    key = build_input_device_preference_key(input_identity)
    assert config.input_device_preferences[key] == InputDevicePreference(
        "left", "gentle", "legacy_migration"
    )
    assert AppConfig.from_dict(config.to_dict()).input_device_preferences == config.input_device_preferences


def test_route_input_preference_round_trip_keeps_exact_route_override() -> None:
    input_identity = DeviceIdentity(name="Mic", endpoint_id="in", direction="input")
    output_identity = DeviceIdentity(name="Cable", endpoint_id="out", direction="output")
    route_key = build_device_route_key(input_identity, output_identity)
    config = AppConfig(
        input_device_preferences={
            build_input_device_preference_key(input_identity): InputDevicePreference(
                "left", "gentle"
            )
        },
        route_input_preferences={
            route_key: InputDevicePreference("right", "strong")
        },
    )

    restored = AppConfig.from_dict(config.to_dict())
    assert restored.route_input_preferences[route_key] == InputDevicePreference(
        "right", "strong"
    )


def test_list_presets_resolves_the_preset_folders_once_not_per_file(tmp_path, monkeypatch):
    presets_dir = tmp_path / "presets"
    imports_dir = tmp_path / "imports"
    presets_dir.mkdir()
    imports_dir.mkdir()
    calls: list[str] = []
    monkeypatch.setattr(
        presets_module, "get_presets_dir", lambda: calls.append("presets") or presets_dir
    )
    monkeypatch.setattr(
        presets_module, "get_preset_imports_dir", lambda: calls.append("imports") or imports_dir
    )
    expected = [
        (f"Voice {index}", config.save_preset(Preset(name=f"Voice {index}"))) for index in range(5)
    ]
    calls.clear()

    assert config.list_presets() == expected
    assert calls == ["presets", "imports"]


def test_list_presets_leaves_the_imports_folder_alone_when_there_are_no_presets(tmp_path, monkeypatch):
    presets_dir = tmp_path / "presets"
    imports_dir = tmp_path / "imports"
    presets_dir.mkdir()
    monkeypatch.setattr(presets_module, "get_presets_dir", lambda: presets_dir)

    def creates_imports_dir():
        imports_dir.mkdir()
        return imports_dir

    monkeypatch.setattr(presets_module, "get_preset_imports_dir", creates_imports_dir)

    assert config.list_presets() == []
    assert not imports_dir.exists()


def test_list_presets_skips_files_while_the_imports_folder_cannot_be_resolved(tmp_path, monkeypatch):
    presets_dir = tmp_path / "presets"
    imports_dir = tmp_path / "imports"
    presets_dir.mkdir()
    imports_dir.mkdir()
    monkeypatch.setattr(presets_module, "get_presets_dir", lambda: presets_dir)
    monkeypatch.setattr(presets_module, "get_preset_imports_dir", lambda: imports_dir)
    saved = config.save_preset(Preset(name="Voice"))

    def unavailable():
        raise OSError("imports folder is unavailable")

    monkeypatch.setattr(presets_module, "get_preset_imports_dir", unavailable)
    assert config.list_presets() == []

    monkeypatch.setattr(presets_module, "get_preset_imports_dir", lambda: imports_dir)
    assert config.list_presets() == [("Voice", saved)]


def test_base_release_range_is_the_one_in_the_validation_table():
    from mic_eq.config_parts.validation import validation_ranges
    from mic_eq.ui.control_specs import CONTROL_RANGES

    assert validation_ranges()["compressor"]["base_release_ms"] == (20.0, 200.0)
    assert CONTROL_RANGES["compressor"]["base_release_ms"] == (20.0, 200.0)
    for inside in (20.0, 200.0):
        data = Preset(name="Release").to_dict()
        data["compressor"]["base_release_ms"] = inside
        assert Preset.from_dict(data).compressor.base_release_ms == inside
    for outside in (19.9, 200.1):
        data = Preset(name="Release").to_dict()
        data["compressor"]["base_release_ms"] = outside
        with pytest.raises(config.PresetValidationError, match="base_release_ms"):
            Preset.from_dict(data)


def test_v4_config_migrates_to_v5_with_safe_defaults(tmp_path, monkeypatch):
    filepath = tmp_path / "config.json"
    v4_payload = {
        "schema_version": 4,
        "last_preset": "builtin:voice",
        "input_exclusive_mode": True,
        "monitor_volume": 0.45,
        "check_for_updates_enabled": False,
    }
    filepath.write_text(json.dumps(v4_payload), encoding="utf-8")
    monkeypatch.setattr(app_config_module, "get_config_file", lambda: filepath)

    loaded = app_config_module.load_config()
    assert loaded.load_warning is None and loaded.save_blocked_reason is None
    assert loaded.last_preset == "builtin:voice"
    assert loaded.input_exclusive_mode is True
    assert loaded.monitor_volume == 0.45
    assert loaded.check_for_updates_enabled is False

    assert loaded.processing_transport == "virtual_cable"
    assert loaded.apo_endpoint_id == ""
    assert loaded.apo_disable_raw_bypass is False
    assert loaded.aec_enabled is False
    assert loaded.aec_suppression_mode == "moderate"
    assert loaded.aec_fixed_delay_ms == 0.0
    assert loaded.aec_reference_device == ""
    assert loaded.df_voice_hold_enabled is False
    assert loaded.df_adaptive_ladder_enabled is False
    assert loaded.vg_click_ducking_enabled is False
    assert loaded.vg_pop_guard_enabled is False
    assert loaded.vg_speech_protection_enabled is False
    assert loaded.vg_click_max_attenuation_db == 12.0
    assert loaded.vg_pop_max_hpf_hz == 150.0
    assert loaded.vg_max_speech_attenuation_db == 15.0
    assert loaded.mic_volume_lock_enabled is False
    assert loaded.mic_volume_lock_percent == 80.0
    assert loaded.app_preset_rules == []
    assert loaded.app_preset_restore_on_exit is True
    assert loaded.game_mode_pause_ui is True
    assert loaded.status_pill_enabled is False
    assert loaded.status_pill_corner == "top_right"
    assert loaded.power_release_on_lock is True
    assert loaded.auto_mute_on_screen_lock is False

    assert app_config_module.save_config(loaded) is True
    saved = json.loads(filepath.read_text(encoding="utf-8"))
    assert saved["schema_version"] == 5
    assert app_config_module.load_config() == loaded


def test_v5_fields_round_trip():
    cfg = AppConfig(
        processing_transport="direct_apo",
        apo_endpoint_id="{0.0.1.00000000}.{apo-1}",
        apo_disable_raw_bypass=True,
        aec_enabled=True,
        aec_suppression_mode="aggressive",
        aec_fixed_delay_ms=125.5,
        aec_reference_device="Headphones (USB)",
        df_voice_hold_enabled=True,
        df_adaptive_ladder_enabled=True,
        vg_click_ducking_enabled=True,
        vg_pop_guard_enabled=True,
        vg_speech_protection_enabled=True,
        vg_click_max_attenuation_db=9.5,
        vg_pop_max_hpf_hz=180.0,
        vg_max_speech_attenuation_db=21.0,
        mic_volume_lock_enabled=True,
        mic_volume_lock_percent=72.5,
        app_preset_rules=[
            AppPresetRule("discord.exe", "builtin:voice", priority=10, enabled=True),
            AppPresetRule("obs64.exe", "custom:Stream", priority=-5, enabled=False),
        ],
        app_preset_restore_on_exit=False,
        game_mode_pause_ui=False,
        status_pill_enabled=True,
        status_pill_corner="bottom_left",
        power_release_on_lock=False,
        auto_mute_on_screen_lock=True,
    )
    raw = cfg.to_dict()
    assert raw["schema_version"] == 5
    assert AppConfig.from_dict(raw) == cfg


def test_v5_enum_string_and_float_clamping_and_fallbacks():
    restored = AppConfig.from_dict(
        {
            "schema_version": 5,
            "processing_transport": "invalid",
            "apo_endpoint_id": "x" * 513,
            "aec_suppression_mode": "extreme",
            "aec_fixed_delay_ms": 9999.0,
            "aec_reference_device": "  dev\0bad  ",
            "vg_click_max_attenuation_db": -3.0,
            "vg_pop_max_hpf_hz": float("nan"),
            "vg_max_speech_attenuation_db": float("inf"),
            "mic_volume_lock_percent": 0.0,
            "status_pill_corner": "middle",
            "app_preset_restore_on_exit": "no",
            "game_mode_pause_ui": 0,
            "power_release_on_lock": "false",
            "auto_mute_on_screen_lock": "true",
        }
    )
    assert restored.processing_transport == "virtual_cable"
    assert restored.apo_endpoint_id == ""
    assert restored.aec_suppression_mode == "moderate"
    assert restored.aec_fixed_delay_ms == 500.0
    assert restored.aec_reference_device == ""
    assert restored.vg_click_max_attenuation_db == 0.0
    assert restored.vg_pop_max_hpf_hz == 150.0
    assert restored.vg_max_speech_attenuation_db == 15.0
    assert restored.mic_volume_lock_percent == 1.0
    assert restored.status_pill_corner == "top_right"
    assert restored.app_preset_restore_on_exit is True
    assert restored.game_mode_pause_ui is True
    assert restored.power_release_on_lock is True
    assert restored.auto_mute_on_screen_lock is False

    clamped_high = AppConfig.from_dict(
        {
            "schema_version": 5,
            "apo_endpoint_id": "  ep-42  ",
            "aec_reference_device": "  Speakers  ",
            "aec_fixed_delay_ms": -5.0,
            "vg_click_max_attenuation_db": 40.0,
            "vg_pop_max_hpf_hz": 500.0,
            "vg_max_speech_attenuation_db": 1.0,
            "mic_volume_lock_percent": 150.0,
        }
    )
    assert clamped_high.apo_endpoint_id == "ep-42"
    assert clamped_high.aec_reference_device == "Speakers"
    assert clamped_high.aec_fixed_delay_ms == 0.0
    assert clamped_high.vg_click_max_attenuation_db == 18.0
    assert clamped_high.vg_pop_max_hpf_hz == 220.0
    assert clamped_high.vg_max_speech_attenuation_db == 3.0
    assert clamped_high.mic_volume_lock_percent == 100.0


def test_app_preset_rule_validation_dedup_and_cap():
    assert AppPresetRule.from_value("bad") is None
    assert AppPresetRule.from_value({"process_name": "C:\\a\\b.exe", "preset_id": "x"}) is None
    assert AppPresetRule.from_value({"process_name": "a/b.exe", "preset_id": "x"}) is None
    assert AppPresetRule.from_value({"process_name": "bad\0.exe", "preset_id": "x"}) is None
    assert AppPresetRule.from_value({"process_name": "   ", "preset_id": "x"}) is None
    assert AppPresetRule.from_value({"process_name": "a" * 129, "preset_id": "x"}) is None
    assert AppPresetRule.from_value({"process_name": "ok.exe", "preset_id": "   "}) is None
    assert AppPresetRule.from_value({"process_name": "ok.exe", "preset_id": "p" * 257}) is None
    assert AppPresetRule.from_value(
        {"process_name": "  Discord.EXE ", "preset_id": " builtin:voice ", "priority": True, "enabled": "no"}
    ) == AppPresetRule("discord.exe", "builtin:voice", priority=0, enabled=True)
    assert AppPresetRule.from_value(
        {"process_name": "discord.exe", "preset_id": "Plain Name", "priority": 10**400}
    ) == AppPresetRule("discord.exe", "Plain Name", priority=1000, enabled=True)
    assert AppPresetRule.from_value(
        {"process_name": "discord.exe", "preset_id": "Plain Name", "priority": -(10**400)}
    ) == AppPresetRule("discord.exe", "Plain Name", priority=-1000, enabled=True)

    raw_rules = [
        {"process_name": "  Discord.EXE ", "preset_id": "builtin:voice", "priority": 5000, "enabled": False},
        {"process_name": "discord.exe", "preset_id": "builtin:voice", "priority": -1, "enabled": True},
        {"process_name": "bad/path.exe", "preset_id": "builtin:voice"},
        {"process_name": "ok.exe", "preset_id": ""},
        *[
            {"process_name": f"app{i}.exe", "preset_id": "custom:Stream", "priority": -5000}
            for i in range(80)
        ],
    ]
    restored = AppConfig.from_dict({"schema_version": 5, "app_preset_rules": raw_rules})
    assert len(restored.app_preset_rules) == 64
    assert restored.app_preset_rules[0] == AppPresetRule(
        "discord.exe", "builtin:voice", priority=1000, enabled=False
    )
    assert restored.app_preset_rules[1] == AppPresetRule(
        "app0.exe", "custom:Stream", priority=-1000, enabled=True
    )


def test_v5_constants_reexported_from_config():
    assert config.CONFIG_SCHEMA_VERSION == 5
    assert config.PROCESSING_TRANSPORTS == ("virtual_cable", "direct_apo")
    assert config.AEC_SUPPRESSION_MODES == ("conservative", "moderate", "aggressive")
    assert config.STATUS_PILL_CORNERS == (
        "top_left",
        "top_right",
        "bottom_left",
        "bottom_right",
    )
    assert config.AppPresetRule is app_config_module.AppPresetRule
