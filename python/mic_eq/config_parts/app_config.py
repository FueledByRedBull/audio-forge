"""Application config schema and persistence."""

from __future__ import annotations

import filecmp
import json
import logging
import math
import os
import shutil
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

from .settings import LatencyCalibrationProfile
from .calibration import CalibrationResult, parse_calibration_results
from .shared import (
    DeviceIdentity,
    LAST_CONVERTING_VERSION,
    PresetValidationError,
    _reject_json_constant,
    build_device_route_key,
    coerce_device_identity,
    get_config_file,
    parse_latency_profile_key,
    replace_file,
)
from .validation import _coerce_config_bool, _coerce_window_geometry


logger = logging.getLogger(__name__)

CONFIG_SCHEMA_VERSION = 4
# The oldest stamp this build still reads; 2 (1.24.0 and 1.25.0) lacks the
# monitor, update-check and exclusive-mode fields, which then take their defaults.
MIN_CONFIG_SCHEMA_VERSION = 2
_last_blocked_save_reason: str | None = None

INPUT_CHANNEL_MODES = frozenset(
    {"average", "left", "right", "max_rms", "phase_safe_mono"}
)
INPUT_CLEANUP_MODES = frozenset({"off", "gentle", "strong"})
DYNAMICS_INTENSITIES = frozenset({"gentle", "balanced", "dense", "custom"})
DEVICE_PRESET_PROVENANCE = frozenset({"explicit_user", "legacy_migration"})
INPUT_PREFERENCE_PROVENANCE = frozenset({"explicit_user", "legacy_migration"})
FIRST_RUN_SETUP_STATES = frozenset(
    {"not_started", "in_progress", "completed", "completed_with_skips"}
)
FIRST_RUN_SETUP_STEPS = ("devices", "route", "latency", "voice")
FIRST_RUN_STEP_STATES = frozenset({"pending", "completed", "skipped"})
# "toggle": each press mutes or unmutes; "hold": muted while the key is held.
MUTE_HOTKEY_MODES = ("toggle", "hold")


@dataclass(frozen=True, slots=True)
class DevicePresetBinding:
    """Reference a saved DSP preset without embedding route preferences in it."""

    preset_id: str
    provenance: str = "explicit_user"

    def to_dict(self) -> dict[str, str]:
        return {"preset_id": self.preset_id, "provenance": self.provenance}

    @classmethod
    def from_value(cls, value: object) -> "DevicePresetBinding | None":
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
    def from_value(cls, value: object) -> "InputDevicePreference | None":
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


def _coerce_input_channel_mode(value: object) -> str:
    return (
        value
        if isinstance(value, str) and value in INPUT_CHANNEL_MODES
        else "phase_safe_mono"
    )


def _coerce_input_cleanup_mode(value: object) -> str:
    return value if isinstance(value, str) and value in INPUT_CLEANUP_MODES else "off"


def build_input_device_preference_key(identity: DeviceIdentity) -> str:
    """Return the rename-stable key used for one input device's preferences."""
    return json.dumps(identity.stable_dict(), sort_keys=True, separators=(",", ":"))


def _canonical_input_preference_key(value: object) -> str | None:
    """Canonicalize a JSON endpoint key; a plain friendly name is not a key."""
    if not isinstance(value, str) or not value.strip():
        return None
    text = value.strip()
    try:
        payload = json.loads(text)
    except (json.JSONDecodeError, TypeError, RecursionError):
        payload = None
    if not isinstance(payload, dict):
        return None
    if payload.get("endpoint_id") and not payload.get("name"):
        payload = {**payload, "name": f"endpoint:{payload['endpoint_id']}"}
    identity = coerce_device_identity(payload)
    return build_input_device_preference_key(identity) if identity is not None else None


def _coerce_float(value: object, default: float, low: float, high: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        return default
    try:
        parsed = float(value)
    except (TypeError, ValueError, OverflowError):
        return default
    if not math.isfinite(parsed):
        return default
    return min(high, max(low, parsed))


def _coerce_dynamics_intensity(value: object) -> str:
    return value if isinstance(value, str) and value in DYNAMICS_INTENSITIES else "balanced"


def _coerce_first_run_steps(value: object) -> dict[str, str]:
    source = value if isinstance(value, dict) else {}
    return {
        step: (
            str(source.get(step))
            if str(source.get(step)) in FIRST_RUN_STEP_STATES
            else "pending"
        )
        for step in FIRST_RUN_SETUP_STEPS
    }


def _coerce_device_name(
    value: object,
    identity: DeviceIdentity | None,
) -> str:
    if isinstance(value, str):
        name = value.strip()
        if name and len(name) <= 4096 and "\x00" not in name:
            return name
    return identity.name if identity is not None else ""


@dataclass
class AppConfig:
    """Application configuration (persisted settings)."""

    last_input_device: str = ""
    last_output_device: str = ""
    last_input_device_identity: DeviceIdentity | None = None
    last_output_device_identity: DeviceIdentity | None = None
    # Optional preview-only route; it never changes the live processing output.
    preview_playback_device_id: str = ""
    input_channel_mode: str = "phase_safe_mono"
    input_cleanup_mode: str = "off"
    input_exclusive_mode: bool = False
    last_preset: str = ""
    startup_preset: str = ""
    window_geometry: dict | None = None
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
    # Runtime-only load state.  These fields deliberately never enter the
    # persisted schema; they keep a damaged/newer config from being silently
    # replaced and give the UI a visible recovery message.
    load_warning: str | None = field(default=None, init=False, repr=False, compare=False)
    save_blocked_reason: str | None = field(
        default=None, init=False, repr=False, compare=False
    )

    def to_dict(self) -> dict:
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
        }

    @classmethod
    def from_dict(cls, data: object) -> "AppConfig":
        if not isinstance(data, dict):
            return cls()

        schema_version = _check_config_version(data)

        input_identity = coerce_device_identity(data.get("last_input_device_identity"))
        if input_identity is None:
            input_identity = coerce_device_identity(data.get("last_input_device"))

        output_identity = coerce_device_identity(data.get("last_output_device_identity"))
        if output_identity is None:
            output_identity = coerce_device_identity(data.get("last_output_device"))

        monitor_identity = coerce_device_identity(data.get("monitor_device_identity"))
        # Schema 2 builds started audio on open only when the user turned it on.
        raw_start_on_open = data.get("start_audio_on_open", schema_version >= 3)
        start_audio_on_open = raw_start_on_open if isinstance(raw_start_on_open, bool) else False

        raw_profiles = data.get("latency_calibration_profiles", {}) or {}
        parsed_profiles: dict[str, LatencyCalibrationProfile] = {}
        if isinstance(raw_profiles, dict):
            for key, value in raw_profiles.items():
                if not isinstance(value, dict):
                    continue
                try:
                    profile = LatencyCalibrationProfile.from_dict(value)
                except (TypeError, ValueError):
                    continue
                parsed_key = str(key)
                parsed_devices = parse_latency_profile_key(parsed_key)
                if parsed_devices is None:
                    continue
                parsed_key = build_device_route_key(*parsed_devices)
                parsed_profiles[parsed_key] = profile

        raw_bindings = data.get("device_preset_bindings", {}) or {}
        parsed_bindings: dict[str, DevicePresetBinding] = {}
        if isinstance(raw_bindings, dict):
            for key, value in raw_bindings.items():
                binding = DevicePresetBinding.from_value(value)
                if binding is None:
                    continue
                parsed_key = str(key)
                parsed_devices = parse_latency_profile_key(parsed_key)
                if parsed_devices is None:
                    continue
                parsed_key = build_device_route_key(*parsed_devices)
                parsed_bindings[parsed_key] = binding

        raw_device_preferences = data.get("input_device_preferences", {}) or {}
        parsed_device_preferences: dict[str, InputDevicePreference] = {}
        if isinstance(raw_device_preferences, dict):
            for key, value in raw_device_preferences.items():
                preference = InputDevicePreference.from_value(value)
                if preference is None:
                    continue
                parsed_key = _canonical_input_preference_key(key)
                if parsed_key is not None:
                    parsed_device_preferences[parsed_key] = preference

        raw_route_preferences = data.get("route_input_preferences", {}) or {}
        parsed_route_preferences: dict[str, InputDevicePreference] = {}
        if isinstance(raw_route_preferences, dict):
            for key, value in raw_route_preferences.items():
                preference = InputDevicePreference.from_value(value)
                if preference is None:
                    continue
                parsed_devices = parse_latency_profile_key(str(key))
                if parsed_devices is None:
                    continue
                parsed_key = build_device_route_key(*parsed_devices)
                parsed_route_preferences[parsed_key] = preference

        # Older builds stored one global pair. Associate it only with a
        # stable legacy input endpoint; unknown/new devices get safe defaults.
        known_input_identity = (
            input_identity
            if input_identity is not None and input_identity.endpoint_id
            else None
        )
        if not parsed_device_preferences and known_input_identity is not None and (
            "input_channel_mode" in data or "input_cleanup_mode" in data
        ):
            parsed_device_preferences[build_input_device_preference_key(known_input_identity)] = (
                InputDevicePreference(
                    channel_mode=_coerce_input_channel_mode(
                        data.get("input_channel_mode")
                    ),
                    cleanup_mode=_coerce_input_cleanup_mode(
                        data.get("input_cleanup_mode")
                    ),
                    provenance="legacy_migration",
                )
            )

        first_run_steps = _coerce_first_run_steps(
            data.get("first_run_setup_steps")
        )
        preview_device_id = data.get("preview_playback_device_id", "")
        if not (
            isinstance(preview_device_id, str)
            and len(preview_device_id) <= 4096
            and "\x00" not in preview_device_id
        ):
            preview_device_id = ""

        return cls(
            last_input_device=_coerce_device_name(
                data.get("last_input_device"), input_identity
            ),
            last_output_device=_coerce_device_name(
                data.get("last_output_device"), output_identity
            ),
            last_input_device_identity=input_identity,
            last_output_device_identity=output_identity,
            preview_playback_device_id=preview_device_id,
            input_channel_mode=_coerce_input_channel_mode(data.get("input_channel_mode")),
            input_cleanup_mode=_coerce_input_cleanup_mode(data.get("input_cleanup_mode")),
            input_exclusive_mode=_coerce_config_bool(
                data.get("input_exclusive_mode", False), False
            ),
            last_preset=data.get("last_preset", "") if isinstance(data.get("last_preset", ""), str) else "",
            startup_preset=(
                data.get("startup_preset", "")
                if isinstance(data.get("startup_preset", ""), str)
                else ""
            ),
            window_geometry=_coerce_window_geometry(data.get("window_geometry")),
            use_measured_latency=_coerce_config_bool(data.get("use_measured_latency", True), True),
            voice_setup_dynamics_intensity=_coerce_dynamics_intensity(
                data.get("voice_setup_dynamics_intensity")
            ),
            voice_setup_custom_p95_db=_coerce_float(
                data.get("voice_setup_custom_p95_db"),
                3.5,
                1.0,
                8.0,
            ),
            voice_setup_custom_peak_cap_db=_coerce_float(
                data.get("voice_setup_custom_peak_cap_db"),
                8.0,
                1.5,
                12.0,
            ),
            latency_calibration_profiles=parsed_profiles,
            auto_apply_device_presets=_coerce_config_bool(
                data.get("auto_apply_device_presets", True), True
            ),
            device_preset_bindings=parsed_bindings,
            input_device_preferences=parsed_device_preferences,
            route_input_preferences=parsed_route_preferences,
            user_muted=_coerce_config_bool(data.get("user_muted", False), False),
            close_to_tray=_coerce_config_bool(data.get("close_to_tray", False), False),
            confirm_quit_when_live=_coerce_config_bool(
                data.get("confirm_quit_when_live", True), True
            ),
            mute_hotkey=(data["mute_hotkey"] if isinstance(data.get("mute_hotkey"), str)
                         and len(data["mute_hotkey"]) <= 80 else ""),
            mute_hotkey_mode=(
                data["mute_hotkey_mode"] if data.get("mute_hotkey_mode") in MUTE_HOTKEY_MODES else "toggle"
            ),
            start_audio_on_open=start_audio_on_open,
            monitor_device_identity=monitor_identity,
            monitor_volume=_coerce_float(data.get("monitor_volume"), 0.8, 0.0, 1.0),
            check_for_updates_enabled=_coerce_config_bool(
                data.get("check_for_updates_enabled", True), True
            ),
            last_update_check_utc=str(data.get("last_update_check_utc", "") or "")[:40],
            calibration_results=parse_calibration_results(data.get("calibration_results")),
            first_run_setup_state=(
                str(data.get("first_run_setup_state"))
                if str(data.get("first_run_setup_state")) in FIRST_RUN_SETUP_STATES
                else "not_started"
            ),
            first_run_setup_step=(
                str(data.get("first_run_setup_step"))
                if str(data.get("first_run_setup_step")) in FIRST_RUN_SETUP_STEPS
                else "devices"
            ),
            first_run_setup_steps=first_run_steps,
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


def _older_schema_error() -> PresetValidationError:
    return PresetValidationError(
        f"Configuration was saved before settings schema {MIN_CONFIG_SCHEMA_VERSION}, "
        f"which this version no longer converts. Run AudioForge "
        f"{LAST_CONVERTING_VERSION} once to convert it."
    )


def _check_config_version(data: dict) -> int:
    """Return the config's schema, refusing one this build cannot read as written."""
    raw_version = data.get("schema_version", CONFIG_SCHEMA_VERSION)
    if isinstance(raw_version, bool) or not isinstance(raw_version, int):
        raise PresetValidationError("Configuration schema_version must be an integer")
    if raw_version < 0:
        raise PresetValidationError("Configuration schema_version cannot be negative")
    if raw_version > CONFIG_SCHEMA_VERSION:
        raise PresetValidationError(
            "Configuration was written by a newer AudioForge build"
        )
    if raw_version < MIN_CONFIG_SCHEMA_VERSION:
        raise _older_schema_error()
    return raw_version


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
    filepath = get_config_file()
    filepath.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(
        prefix=f".{filepath.name}.",
        suffix=".tmp",
        dir=filepath.parent,
        text=True,
    )
    temp_path = Path(temp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(config.to_dict(), handle, indent=2, allow_nan=False)
            handle.flush()
            os.fsync(handle.fileno())
        replace_file(temp_path, filepath)
    except Exception:
        try:
            temp_path.unlink(missing_ok=True)
        finally:
            raise
    return True


def load_config() -> AppConfig:
    filepath = get_config_file()
    if not filepath.exists():
        return AppConfig()

    data: object = None
    try:
        with open(filepath, "r", encoding="utf-8") as handle:
            data = json.load(handle, parse_constant=_reject_json_constant)
        if not isinstance(data, dict):
            raise PresetValidationError("Configuration root must be an object")
        if "schema_version" not in data:
            raise _older_schema_error()
        return AppConfig.from_dict(data)
    except (
        OSError,
        OverflowError,
        json.JSONDecodeError,
        KeyError,
        TypeError,
        ValueError,
        PresetValidationError,
        RecursionError,
        UnicodeError,
    ) as exc:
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
    for index in range(1000):
        suffix = ".corrupt" if index == 0 else f".corrupt.{index}"
        backup = filepath.with_name(filepath.name + suffix)
        source = None
        destination = None
        descriptor = None
        created = False
        try:
            source = filepath.open("rb")
            descriptor = os.open(
                backup,
                os.O_WRONLY | os.O_CREAT | os.O_EXCL,
                0o600,
            )
            created = True
            destination = os.fdopen(descriptor, "wb")
            descriptor = None
            shutil.copyfileobj(source, destination)
            destination.flush()
            os.fsync(destination.fileno())
            logger.warning("Preserved invalid AudioForge config at %s", backup)
            return True
        except FileExistsError:
            # An identical copy from an earlier launch already protects this file.
            try:
                if filecmp.cmp(filepath, backup, shallow=False):
                    return True
            except OSError:
                pass
            # Otherwise another process or an older bad file holds the slot.
            continue
        except OSError:
            if destination is not None:
                destination.close()
                destination = None
            if descriptor is not None:
                os.close(descriptor)
                descriptor = None
            if created:
                try:
                    backup.unlink(missing_ok=True)
                except OSError:
                    logger.warning(
                        "Could not clean an incomplete invalid-config recovery copy",
                        exc_info=True,
                    )
            logger.warning("Could not preserve invalid AudioForge config", exc_info=True)
            return False
        finally:
            if destination is not None:
                destination.close()
            if descriptor is not None:
                os.close(descriptor)
            if source is not None:
                source.close()
    logger.warning("Could not find an unused recovery path for invalid AudioForge config")
    return False


__all__ = [
    "AppConfig",
    "CONFIG_SCHEMA_VERSION",
    "MIN_CONFIG_SCHEMA_VERSION",
    "DevicePresetBinding",
    "InputDevicePreference",
    "build_input_device_preference_key",
    "INPUT_CLEANUP_MODES",
    "FIRST_RUN_SETUP_STEPS",
    "load_config",
    "save_config",
]
