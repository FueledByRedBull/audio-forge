"""Application config schema and persistence delegating to Rust."""

from __future__ import annotations

import logging
import os  # noqa: F401  (re-exported for atomic fsync fault-injection tests)
import shutil  # noqa: F401  (re-exported for recovery copy fault-injection tests)
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .calibration import CalibrationResult
from .settings import LatencyCalibrationProfile
from .shared import (
    DeviceIdentity,
    LAST_CONVERTING_VERSION,
    PresetValidationError,
    _native_core,
    get_config_file,
)

logger = logging.getLogger(__name__)

CONFIG_SCHEMA_VERSION = 5
MIN_CONFIG_SCHEMA_VERSION = 2
_last_blocked_save_reason: str | None = None

INPUT_CHANNEL_MODES = frozenset(
    {"average", "left", "right", "max_rms", "phase_safe_mono"}
)
INPUT_CLEANUP_MODES = frozenset({"off", "gentle", "strong"})
DEVICE_PRESET_PROVENANCE = frozenset({"explicit_user", "legacy_migration"})
INPUT_PREFERENCE_PROVENANCE = frozenset({"explicit_user", "legacy_migration"})
FIRST_RUN_SETUP_STEPS = ("devices", "route", "latency", "voice")
MUTE_HOTKEY_MODES = ("toggle", "hold")
PROCESSING_TRANSPORTS = ("virtual_cable", "direct_apo")
AEC_SUPPRESSION_MODES = ("conservative", "moderate", "aggressive")
STATUS_PILL_CORNERS = ("top_left", "top_right", "bottom_left", "bottom_right")

_MAX_APP_PRESET_RULES = 64
_APP_PRESET_PROCESS_NAME_MAX_CHARS = 128
_APP_PRESET_ID_MAX_CHARS = 256
_APP_PRESET_PRIORITY_MIN = -1000
_APP_PRESET_PRIORITY_MAX = 1000


@dataclass(frozen=True, slots=True)
class DevicePresetBinding:
    """Reference a saved DSP preset without embedding route preferences in it."""

    preset_id: str
    provenance: str = "explicit_user"

    def to_dict(self) -> dict[str, str]:
        return {"preset_id": self.preset_id, "provenance": self.provenance}

    @classmethod
    def from_value(cls, value: object) -> DevicePresetBinding | None:
        if not isinstance(value, dict):
            return None
        preset_id = str(value.get("preset_id", "")).strip()
        provenance = str(value.get("provenance", "explicit_user")).strip()
        if not preset_id.startswith(("builtin:", "custom:", "custom-file:")):
            return None
        if provenance not in DEVICE_PRESET_PROVENANCE:
            provenance = "legacy_migration"
        return cls(preset_id=preset_id, provenance=provenance)


@dataclass(frozen=True, slots=True)
class InputDevicePreference:
    """Input interpretation preferences for one stable device or route."""

    channel_mode: str = "phase_safe_mono"
    cleanup_mode: str = "off"
    provenance: str = "explicit_user"

    def to_dict(self) -> dict[str, str]:
        return {
            "channel_mode": self.channel_mode,
            "cleanup_mode": self.cleanup_mode,
            "provenance": self.provenance,
        }

    @classmethod
    def from_value(cls, value: object) -> InputDevicePreference | None:
        if not isinstance(value, dict):
            return None
        channel_mode = value.get("channel_mode", value.get("input_channel_mode"))
        cleanup_mode = value.get("cleanup_mode", value.get("input_cleanup_mode"))
        if not (
            isinstance(channel_mode, str)
            and channel_mode in INPUT_CHANNEL_MODES
            and isinstance(cleanup_mode, str)
            and cleanup_mode in INPUT_CLEANUP_MODES
        ):
            return None
        provenance = str(value.get("provenance", "explicit_user")).strip()
        if provenance not in INPUT_PREFERENCE_PROVENANCE:
            provenance = "legacy_migration"
        return cls(channel_mode, cleanup_mode, provenance)


def build_input_device_preference_key(identity: DeviceIdentity) -> str:
    """Return the rename-stable key used for one input device's preferences."""
    return str(_native_core().config_build_input_preference_key(identity.to_dict()))


@dataclass(frozen=True, slots=True)
class AppPresetRule:
    """Rule mapping a process name to a preset identifier."""

    process_name: str
    preset_id: str
    priority: int = 0
    enabled: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "process_name": self.process_name,
            "preset_id": self.preset_id,
            "priority": self.priority,
            "enabled": self.enabled,
        }

    @classmethod
    def from_value(cls, value: object) -> AppPresetRule | None:
        if not isinstance(value, dict):
            return None
        raw_process = value.get("process_name")
        raw_preset_id = value.get("preset_id")
        if not isinstance(raw_process, str) or not isinstance(raw_preset_id, str):
            return None
        stripped_process = raw_process.strip()
        if (
            not stripped_process
            or "\0" in stripped_process
            or "/" in stripped_process
            or "\\" in stripped_process
        ):
            return None
        process_name = stripped_process.lower()
        if not process_name or len(process_name) > _APP_PRESET_PROCESS_NAME_MAX_CHARS:
            return None
        preset_id = raw_preset_id.strip()
        if (
            not preset_id
            or "\0" in preset_id
            or len(preset_id) > _APP_PRESET_ID_MAX_CHARS
        ):
            return None
        raw_priority = value.get("priority", 0)
        if isinstance(raw_priority, int) and not isinstance(raw_priority, bool):
            priority = max(
                _APP_PRESET_PRIORITY_MIN, min(_APP_PRESET_PRIORITY_MAX, raw_priority)
            )
        else:
            priority = 0
        raw_enabled = value.get("enabled", True)
        enabled = raw_enabled if isinstance(raw_enabled, bool) else True
        return cls(
            process_name=process_name,
            preset_id=preset_id,
            priority=priority,
            enabled=enabled,
        )


@dataclass
class AppConfig:
    """Application configuration (persisted settings)."""

    last_input_device: str = ""
    last_output_device: str = ""
    last_input_device_identity: DeviceIdentity | None = None
    last_output_device_identity: DeviceIdentity | None = None
    preview_playback_device_id: str = ""
    input_channel_mode: str = "phase_safe_mono"
    input_cleanup_mode: str = "off"
    input_exclusive_mode: bool = False
    last_preset: str = ""
    startup_preset: str = ""
    window_geometry: dict[str, Any] | None = None
    use_measured_latency: bool = True
    voice_setup_dynamics_intensity: str = "balanced"
    voice_setup_custom_p95_db: float = 3.5
    voice_setup_custom_peak_cap_db: float = 8.0
    latency_calibration_profiles: dict[str, LatencyCalibrationProfile] = field(default_factory=dict)
    auto_apply_device_presets: bool = True
    device_preset_bindings: dict[str, DevicePresetBinding] = field(default_factory=dict)
    input_device_preferences: dict[str, InputDevicePreference] = field(
        default_factory=dict
    )
    route_input_preferences: dict[str, InputDevicePreference] = field(
        default_factory=dict
    )
    user_muted: bool = False
    close_to_tray: bool = False
    confirm_quit_when_live: bool = True
    mute_hotkey: str = ""
    mute_hotkey_mode: str = "toggle"
    start_audio_on_open: bool = True
    monitor_device_identity: DeviceIdentity | None = None
    monitor_volume: float = 0.8
    check_for_updates_enabled: bool = True
    last_update_check_utc: str = ""
    calibration_results: list[CalibrationResult] = field(default_factory=list)
    first_run_setup_state: str = "not_started"
    first_run_setup_step: str = "devices"
    first_run_setup_steps: dict[str, str] = field(
        default_factory=lambda: {step: "pending" for step in FIRST_RUN_SETUP_STEPS}
    )
    processing_transport: str = "virtual_cable"
    apo_endpoint_id: str = ""
    apo_disable_raw_bypass: bool = False
    aec_enabled: bool = False
    aec_suppression_mode: str = "moderate"
    aec_fixed_delay_ms: float = 0.0
    aec_reference_device: str = ""
    df_voice_hold_enabled: bool = False
    df_adaptive_ladder_enabled: bool = False
    vg_click_ducking_enabled: bool = False
    vg_pop_guard_enabled: bool = False
    vg_speech_protection_enabled: bool = False
    vg_click_max_attenuation_db: float = 12.0
    vg_pop_max_hpf_hz: float = 150.0
    vg_max_speech_attenuation_db: float = 15.0
    mic_volume_lock_enabled: bool = False
    mic_volume_lock_percent: float = 80.0
    app_preset_rules: list[AppPresetRule] = field(default_factory=list)
    app_preset_restore_on_exit: bool = True
    game_mode_pause_ui: bool = True
    status_pill_enabled: bool = False
    status_pill_corner: str = "top_right"
    power_release_on_lock: bool = True
    auto_mute_on_screen_lock: bool = False
    load_warning: str | None = field(default=None, init=False, repr=False, compare=False)
    save_blocked_reason: str | None = field(
        default=None, init=False, repr=False, compare=False
    )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": CONFIG_SCHEMA_VERSION,
            "last_input_device": self.last_input_device,
            "last_output_device": self.last_output_device,
            "last_input_device_identity": (
                self.last_input_device_identity.to_dict()
                if self.last_input_device_identity is not None
                else None
            ),
            "last_output_device_identity": (
                self.last_output_device_identity.to_dict()
                if self.last_output_device_identity is not None
                else None
            ),
            "preview_playback_device_id": self.preview_playback_device_id,
            "input_channel_mode": self.input_channel_mode,
            "input_cleanup_mode": self.input_cleanup_mode,
            "input_exclusive_mode": self.input_exclusive_mode,
            "last_preset": self.last_preset,
            "startup_preset": self.startup_preset,
            "window_geometry": self.window_geometry,
            "use_measured_latency": self.use_measured_latency,
            "voice_setup_dynamics_intensity": self.voice_setup_dynamics_intensity,
            "voice_setup_custom_p95_db": self.voice_setup_custom_p95_db,
            "voice_setup_custom_peak_cap_db": self.voice_setup_custom_peak_cap_db,
            "latency_calibration_profiles": {
                key: profile.to_dict()
                for key, profile in self.latency_calibration_profiles.items()
            },
            "auto_apply_device_presets": self.auto_apply_device_presets,
            "device_preset_bindings": {
                key: binding.to_dict()
                for key, binding in self.device_preset_bindings.items()
            },
            "input_device_preferences": {
                key: preference.to_dict()
                for key, preference in self.input_device_preferences.items()
            },
            "route_input_preferences": {
                key: preference.to_dict()
                for key, preference in self.route_input_preferences.items()
            },
            "user_muted": self.user_muted,
            "close_to_tray": self.close_to_tray,
            "confirm_quit_when_live": self.confirm_quit_when_live,
            "mute_hotkey": self.mute_hotkey,
            "mute_hotkey_mode": self.mute_hotkey_mode,
            "start_audio_on_open": self.start_audio_on_open,
            "monitor_device_identity": (
                self.monitor_device_identity.to_dict()
                if self.monitor_device_identity is not None
                else None
            ),
            "monitor_volume": self.monitor_volume,
            "check_for_updates_enabled": self.check_for_updates_enabled,
            "last_update_check_utc": self.last_update_check_utc,
            "calibration_results": [result.to_dict() for result in self.calibration_results[-16:]],
            "first_run_setup_state": self.first_run_setup_state,
            "first_run_setup_step": self.first_run_setup_step,
            "first_run_setup_steps": dict(self.first_run_setup_steps),
            "processing_transport": self.processing_transport,
            "apo_endpoint_id": self.apo_endpoint_id,
            "apo_disable_raw_bypass": self.apo_disable_raw_bypass,
            "aec_enabled": self.aec_enabled,
            "aec_suppression_mode": self.aec_suppression_mode,
            "aec_fixed_delay_ms": self.aec_fixed_delay_ms,
            "aec_reference_device": self.aec_reference_device,
            "df_voice_hold_enabled": self.df_voice_hold_enabled,
            "df_adaptive_ladder_enabled": self.df_adaptive_ladder_enabled,
            "vg_click_ducking_enabled": self.vg_click_ducking_enabled,
            "vg_pop_guard_enabled": self.vg_pop_guard_enabled,
            "vg_speech_protection_enabled": self.vg_speech_protection_enabled,
            "vg_click_max_attenuation_db": self.vg_click_max_attenuation_db,
            "vg_pop_max_hpf_hz": self.vg_pop_max_hpf_hz,
            "vg_max_speech_attenuation_db": self.vg_max_speech_attenuation_db,
            "mic_volume_lock_enabled": self.mic_volume_lock_enabled,
            "mic_volume_lock_percent": self.mic_volume_lock_percent,
            "app_preset_rules": [rule.to_dict() for rule in self.app_preset_rules],
            "app_preset_restore_on_exit": self.app_preset_restore_on_exit,
            "game_mode_pause_ui": self.game_mode_pause_ui,
            "status_pill_enabled": self.status_pill_enabled,
            "status_pill_corner": self.status_pill_corner,
            "power_release_on_lock": self.power_release_on_lock,
            "auto_mute_on_screen_lock": self.auto_mute_on_screen_lock,
        }

    @classmethod
    def from_dict(cls, data: object) -> AppConfig:
        if not isinstance(data, dict):
            return cls()
        normalized = _native_core().config_normalize_app_config(data)
        return cls._from_normalized(normalized)

    @classmethod
    def _from_normalized(cls, data: dict[str, Any]) -> AppConfig:
        raw_in = data.get("last_input_device_identity")
        raw_out = data.get("last_output_device_identity")
        raw_mon = data.get("monitor_device_identity")
        return cls(
            last_input_device=data["last_input_device"],
            last_output_device=data["last_output_device"],
            last_input_device_identity=DeviceIdentity(**raw_in) if isinstance(raw_in, dict) else None,
            last_output_device_identity=DeviceIdentity(**raw_out) if isinstance(raw_out, dict) else None,
            preview_playback_device_id=data["preview_playback_device_id"],
            input_channel_mode=data["input_channel_mode"],
            input_cleanup_mode=data["input_cleanup_mode"],
            input_exclusive_mode=data["input_exclusive_mode"],
            last_preset=data["last_preset"],
            startup_preset=data["startup_preset"],
            window_geometry=data["window_geometry"],
            use_measured_latency=data["use_measured_latency"],
            voice_setup_dynamics_intensity=data["voice_setup_dynamics_intensity"],
            voice_setup_custom_p95_db=data["voice_setup_custom_p95_db"],
            voice_setup_custom_peak_cap_db=data["voice_setup_custom_peak_cap_db"],
            latency_calibration_profiles={
                k: LatencyCalibrationProfile(**{
                    **v,
                    "capture_format_context": (
                        tuple(v["capture_format_context"])
                        if v.get("capture_format_context") is not None
                        else None
                    ),
                })
                for k, v in data["latency_calibration_profiles"].items()
            },
            auto_apply_device_presets=data["auto_apply_device_presets"],
            device_preset_bindings={
                k: DevicePresetBinding(**v)
                for k, v in data["device_preset_bindings"].items()
            },
            input_device_preferences={
                k: InputDevicePreference(**v)
                for k, v in data["input_device_preferences"].items()
            },
            route_input_preferences={
                k: InputDevicePreference(**v)
                for k, v in data["route_input_preferences"].items()
            },
            user_muted=data["user_muted"],
            close_to_tray=data["close_to_tray"],
            confirm_quit_when_live=data["confirm_quit_when_live"],
            mute_hotkey=data["mute_hotkey"],
            mute_hotkey_mode=data["mute_hotkey_mode"],
            start_audio_on_open=data["start_audio_on_open"],
            monitor_device_identity=DeviceIdentity(**raw_mon) if isinstance(raw_mon, dict) else None,
            monitor_volume=data["monitor_volume"],
            check_for_updates_enabled=data["check_for_updates_enabled"],
            last_update_check_utc=data["last_update_check_utc"],
            calibration_results=[
                CalibrationResult(
                    scope=r["scope"],
                    context_hash=r["context_hash"],
                    settings_hash=r["settings_hash"],
                    created_at=r["created_at"],
                    target_curve=r["target_curve"],
                    verified_stages=tuple(r["verified_stages"]),
                    noise_reference_reliability=float(r["noise_reference_reliability"]),
                    version=int(r["version"]),
                    app_version=r["app_version"],
                    correction_hash=r["correction_hash"],
                    verification_hash=r["verification_hash"],
                    compatibility=r["compatibility"],
                )
                for r in data["calibration_results"]
            ],
            first_run_setup_state=data["first_run_setup_state"],
            first_run_setup_step=data["first_run_setup_step"],
            first_run_setup_steps=dict(data["first_run_setup_steps"]),
            processing_transport=data["processing_transport"],
            apo_endpoint_id=data["apo_endpoint_id"],
            apo_disable_raw_bypass=data["apo_disable_raw_bypass"],
            aec_enabled=data["aec_enabled"],
            aec_suppression_mode=data["aec_suppression_mode"],
            aec_fixed_delay_ms=data["aec_fixed_delay_ms"],
            aec_reference_device=data["aec_reference_device"],
            df_voice_hold_enabled=data["df_voice_hold_enabled"],
            df_adaptive_ladder_enabled=data["df_adaptive_ladder_enabled"],
            vg_click_ducking_enabled=data["vg_click_ducking_enabled"],
            vg_pop_guard_enabled=data["vg_pop_guard_enabled"],
            vg_speech_protection_enabled=data["vg_speech_protection_enabled"],
            vg_click_max_attenuation_db=data["vg_click_max_attenuation_db"],
            vg_pop_max_hpf_hz=data["vg_pop_max_hpf_hz"],
            vg_max_speech_attenuation_db=data["vg_max_speech_attenuation_db"],
            mic_volume_lock_enabled=data["mic_volume_lock_enabled"],
            mic_volume_lock_percent=data["mic_volume_lock_percent"],
            app_preset_rules=[
                rule
                for raw_rule in data["app_preset_rules"]
                if (rule := AppPresetRule.from_value(raw_rule)) is not None
            ][:_MAX_APP_PRESET_RULES],
            app_preset_restore_on_exit=data["app_preset_restore_on_exit"],
            game_mode_pause_ui=data["game_mode_pause_ui"],
            status_pill_enabled=data["status_pill_enabled"],
            status_pill_corner=data["status_pill_corner"],
            power_release_on_lock=data["power_release_on_lock"],
            auto_mute_on_screen_lock=data["auto_mute_on_screen_lock"],
        )


def _config_schema_is_older(data: object) -> bool:
    if not isinstance(data, dict):
        return False
    version = data.get("schema_version", 0)
    return (
        isinstance(version, int)
        and not isinstance(version, bool)
        and version < MIN_CONFIG_SCHEMA_VERSION
    )


def save_config(config: AppConfig) -> bool:
    global _last_blocked_save_reason
    blocked_reason = getattr(config, "save_blocked_reason", None)
    if blocked_reason:
        if blocked_reason != _last_blocked_save_reason:
            logger.warning(
                "Refusing to replace protected AudioForge config: %s",
                blocked_reason,
            )
            _last_blocked_save_reason = blocked_reason
        return False
    _last_blocked_save_reason = None
    core = _native_core()
    filepath = get_config_file()
    encoded = core.config_json_dumps(config.to_dict(), indent=2)
    core.config_write_atomic(str(filepath), encoded.encode("utf-8"), overwrite=True)
    return True


def load_config() -> AppConfig:
    filepath = get_config_file()
    if not filepath.exists():
        return AppConfig()

    core = _native_core()
    data: object = None
    try:
        text = filepath.read_text(encoding="utf-8")
        data = core.config_json_loads(text)
        if not isinstance(data, dict):
            raise PresetValidationError("Configuration root must be an object")
        if "schema_version" not in data:
            raise PresetValidationError(
                f"Configuration was saved before settings schema {MIN_CONFIG_SCHEMA_VERSION}, "
                f"which this version no longer converts. Run AudioForge "
                f"{LAST_CONVERTING_VERSION} once to convert it."
            )
        return AppConfig.from_dict(data)
    except (OSError, OverflowError, KeyError, TypeError, ValueError, PresetValidationError, UnicodeError) as exc:
        preserved = _preserve_invalid_config(filepath)
        newer_schema = (
            isinstance(data, dict)
            and isinstance(data.get("schema_version"), int)
            and not isinstance(data.get("schema_version"), bool)
            and data["schema_version"] > CONFIG_SCHEMA_VERSION
        )
        config = AppConfig()
        if newer_schema:
            config.load_warning = (
                "AudioForge found a newer config format. It was preserved; "
                "settings changes cannot be saved until this build is upgraded."
            )
            config.save_blocked_reason = "config was written by a newer build"
        elif not preserved:
            config.load_warning = (
                "AudioForge could not read or preserve config.json. "
                "Settings changes cannot be saved while the original file is protected."
            )
            config.save_blocked_reason = "invalid config could not be preserved"
        elif _config_schema_is_older(data):
            config.load_warning = (
                "AudioForge found a config.json from an older version and preserved "
                "a recovery copy. Defaults are in use until settings are saved. To keep "
                f"the old settings, run AudioForge {LAST_CONVERTING_VERSION} once first."
            )
        else:
            config.load_warning = (
                "AudioForge found an invalid config.json and preserved a recovery copy. "
                "Defaults are in use until settings are saved."
            )
        logger.warning("Loading AudioForge config failed: %s", exc, exc_info=True)
        return config


def _preserve_invalid_config(filepath: Path) -> bool:
    """Keep a recoverable copy before the next save can replace bad input."""
    return bool(_native_core().config_preserve_invalid_config(str(filepath)))


__all__ = [
    "AEC_SUPPRESSION_MODES",
    "AppConfig",
    "AppPresetRule",
    "CONFIG_SCHEMA_VERSION",
    "MIN_CONFIG_SCHEMA_VERSION",
    "DevicePresetBinding",
    "InputDevicePreference",
    "PROCESSING_TRANSPORTS",
    "STATUS_PILL_CORNERS",
    "build_input_device_preference_key",
    "INPUT_CLEANUP_MODES",
    "FIRST_RUN_SETUP_STEPS",
    "load_config",
    "save_config",
]
