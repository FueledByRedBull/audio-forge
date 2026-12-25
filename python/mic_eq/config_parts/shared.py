"""Shared config primitives, versioning, and persistence paths."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .. import __version__ as CURRENT_VERSION


APPDATA_DIR_NAME = "AudioForge"
# The release whose preset format this build writes, stamped into presets as
# "version". Raise it to the release being prepared only when the fields, the EQ
# schema or the accepted values change: a build refuses presets stamped newer than
# its own format and does not repair values under its own stamp.
PRESET_FORMAT_VERSION = "1.27.0"
# The oldest stamp a preset can carry and still be in a format this build reads.
# 1.13.0 is the first release that wrote it; builds leading up to it stamped 1.12.x.
OLDEST_OPENED_VERSION = "1.12.0"
# The last release that converts older settings and presets.
LAST_CONVERTING_VERSION = "1.23.0"


class PresetValidationError(Exception):
    """Raised when preset or config validation fails with actionable detail."""


class PresetTooOldError(PresetValidationError):
    """Raised for a preset in a format this build no longer converts."""


def _native_core() -> Any:
    """Return the native ``mic_eq_core`` module, or raise the standard missing-core error."""
    try:
        from .. import mic_eq_core
    except ImportError as error:
        raise ImportError(
            "mic_eq_core is unavailable. Build it with: maturin develop --release. "
            f"Native import error: {error}"
        ) from error
    return mic_eq_core


def _version_tuple(version: str) -> tuple[int, int, int]:
    """Convert semantic version string to tuple for safe ordering."""
    major, minor, patch = _native_core().config_version_tuple(str(version))
    return (int(major), int(minor), int(patch))


def replace_file(source: Path, destination: Path) -> None:
    """os.replace that rides out a scanner or editor briefly holding the target open."""
    _native_core().config_replace_file(str(source), str(destination))


def publish_exclusive(temporary_path: Path, destination: Path) -> None:
    """Move temporary_path to destination, raising FileExistsError if it exists."""
    _native_core().config_publish_exclusive(str(temporary_path), str(destination))


def _config_base_dir() -> Path:
    if os.name == "nt":
        return Path(os.environ.get("APPDATA", Path.home()))
    # The XDG Base Directory spec ignores a relative XDG_CONFIG_HOME.
    xdg_config = os.environ.get("XDG_CONFIG_HOME", "")
    if os.path.isabs(xdg_config):
        return Path(xdg_config)
    return Path.home() / ".config"


def _config_dir() -> Path:
    config_dir = _config_base_dir() / APPDATA_DIR_NAME
    config_dir.mkdir(parents=True, exist_ok=True)
    return config_dir


def get_presets_dir() -> Path:
    """Get the presets directory, creating it if necessary."""
    presets_dir = _config_dir() / "presets"
    presets_dir.mkdir(parents=True, exist_ok=True)
    return presets_dir


def get_preset_imports_dir() -> Path:
    """Get the preset imports directory, creating it if necessary."""
    imports_dir = get_presets_dir().parent / "imports"
    imports_dir.mkdir(parents=True, exist_ok=True)
    return imports_dir


def get_config_file() -> Path:
    """Get the main config file path."""
    return _config_dir() / "config.json"


def get_log_dir() -> Path:
    """Get the log folder beside the config; it is not created."""
    return _config_base_dir() / APPDATA_DIR_NAME / "logs"


@dataclass(slots=True)
class DeviceIdentity:
    """Persisted audio device identity used by the UI/config layer."""

    name: str = ""
    # Default-route status is transient policy, not part of endpoint identity.
    is_default: bool = field(default=False, compare=False)
    endpoint_id: str = ""
    host_api: str = ""
    direction: str = ""
    # Mutable Windows format fields are diagnostic evidence, not route-key
    # material; changing endpoint format must not orphan a binding.
    sample_rate: int | None = None
    channels: int | None = None
    name_ordinal: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "is_default": self.is_default,
            "endpoint_id": self.endpoint_id,
            "host_api": self.host_api,
            "direction": self.direction,
            "sample_rate": self.sample_rate,
            "channels": self.channels,
            "name_ordinal": self.name_ordinal,
        }

    def stable_dict(self) -> dict[str, Any]:
        """Return rename-stable fields suitable for route/profile keys."""
        return dict(_native_core().config_device_identity_stable_dict(self.to_dict()))

    @classmethod
    def from_dict(
        cls, data: dict[str, Any] | str | DeviceIdentity | None
    ) -> DeviceIdentity | None:
        if isinstance(data, cls):
            return data if data.name else None
        if data is None or not isinstance(data, (dict, str)):
            return None
        normalized = _native_core().config_normalize_device_identity(data)
        return cls(**normalized) if isinstance(normalized, dict) else None


def coerce_device_identity(data: object) -> DeviceIdentity | None:
    """Normalize persisted device identity data from legacy or structured inputs."""
    if isinstance(data, (DeviceIdentity, dict, str)) or data is None:
        return DeviceIdentity.from_dict(data)
    return None


def legacy_latency_profile_key(input_name: str, output_name: str) -> str:
    """Legacy latency profile key based on friendly device names."""
    return f"{input_name}||{output_name}"


def build_device_route_key(
    input_device: DeviceIdentity | None,
    output_device: DeviceIdentity | None,
) -> str:
    """Build a deterministic key for an input/output endpoint pair."""
    return str(
        _native_core().config_build_device_route_key(
            input_device.to_dict() if input_device is not None else None,
            output_device.to_dict() if output_device is not None else None,
        )
    )


def parse_latency_profile_key(
    key: str,
) -> tuple[DeviceIdentity | None, DeviceIdentity | None] | None:
    """Parse a latency profile key from either legacy or structured format."""
    parsed = _native_core().config_parse_latency_profile_key(str(key))
    if parsed is None:
        return None
    raw_in, raw_out = parsed
    return DeviceIdentity(**raw_in), DeviceIdentity(**raw_out)


__all__ = [
    "APPDATA_DIR_NAME",
    "CURRENT_VERSION",
    "DeviceIdentity",
    "LAST_CONVERTING_VERSION",
    "OLDEST_OPENED_VERSION",
    "PRESET_FORMAT_VERSION",
    "PresetTooOldError",
    "PresetValidationError",
    "_native_core",
    "_version_tuple",
    "build_device_route_key",
    "coerce_device_identity",
    "get_config_file",
    "get_log_dir",
    "get_preset_imports_dir",
    "get_presets_dir",
    "legacy_latency_profile_key",
    "parse_latency_profile_key",
    "publish_exclusive",
    "replace_file",
]
