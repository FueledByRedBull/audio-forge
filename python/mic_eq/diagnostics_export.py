"""Privacy-safe, versioned AudioForge support snapshots delegating to Rust."""

from __future__ import annotations

import platform
import secrets
from collections.abc import Mapping
from dataclasses import asdict, is_dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .runtime_snapshot import RuntimeSnapshot

SCHEMA_NAME = "audioforge-support-snapshot"
SCHEMA_VERSION = 3
MAX_SERIALIZED_BYTES = 128 * 1024


def _allowlists() -> dict[str, Any]:
    from . import mic_eq_core

    return dict(mic_eq_core.diagnostics_allowlists())


def __getattr__(name: str) -> Any:
    mapping = {
        "_PROCESSING_FIELDS": "processing_fields",
        "_PROCESSING_ENUMS": "processing_enums",
        "_EQ_BAND_FIELDS": "eq_band_fields",
        "_RUNTIME_ENUMS": "runtime_enums",
    }
    key = mapping.get(name)
    if key is not None:
        return _allowlists()[key]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _to_plain_dict(obj: object) -> dict[str, Any]:
    if isinstance(obj, Mapping):
        return {str(k): v for k, v in obj.items()}
    if is_dataclass(obj) and not isinstance(obj, type):
        return asdict(obj)
    if hasattr(obj, "__dict__"):
        return dict(vars(obj))
    return {}


def _device_to_native(device: object) -> object:
    if device is None or isinstance(device, str):
        return device
    if isinstance(device, Mapping):
        return dict(device)
    if is_dataclass(device) and not isinstance(device, type):
        return asdict(device)
    return {
        "name": getattr(device, "name", ""),
        "is_default": getattr(device, "is_default", False),
        "endpoint_id": getattr(device, "endpoint_id", ""),
        "host_api": getattr(device, "host_api", ""),
        "direction": getattr(device, "direction", ""),
        "name_ordinal": getattr(device, "name_ordinal", None),
        "sample_rate": getattr(device, "sample_rate", None),
        "channels": getattr(device, "channels", None),
    }


def _system_snapshot() -> dict[str, str]:
    return {
        "operating_system": platform.system(),
        "os_release": platform.release(),
        "os_version": platform.version(),
        "architecture": platform.machine(),
        "python_version": platform.python_version(),
        "python_implementation": platform.python_implementation(),
    }


def _timestamp_utc(value: datetime | None) -> str:
    timestamp = value or datetime.now(timezone.utc)
    if timestamp.tzinfo is None:
        raise ValueError("diagnostics timestamp must be timezone-aware")
    return timestamp.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def sanitize_setup_result(result: object) -> dict[str, Any] | None:
    """Validate and bound one setup result; anything that is not a mapping gives ``None``."""
    from . import mic_eq_core

    cleaned = mic_eq_core.diagnostics_sanitize_setup_result(result)
    return dict(cleaned) if isinstance(cleaned, dict) else None


def build_diagnostics_snapshot(
    *,
    app_version: str,
    runtime_diagnostics: RuntimeSnapshot,
    config: object,
    processing_settings: object,
    input_device: object,
    output_device: object,
    processing_sample_rate_hz: int,
    output_sample_rate_hz: int,
    running: bool,
    setup_result: Mapping[str, object] | None = None,
    interface: Mapping[str, object] | None = None,
    generated_at: datetime | None = None,
    pseudonym_key: bytes | None = None,
    system_info: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Build an allowlisted support snapshot without local identifiers."""
    from . import mic_eq_core

    key = pseudonym_key if pseudonym_key is not None else secrets.token_bytes(32)
    runtime_values = {
        name: getattr(runtime_diagnostics, name)
        for name in runtime_diagnostics.valid
    }
    return dict(
        mic_eq_core.diagnostics_build_snapshot(
            str(app_version),
            runtime_values,
            sorted(runtime_diagnostics.present),
            sorted(runtime_diagnostics.valid),
            _to_plain_dict(config),
            _to_plain_dict(processing_settings),
            _device_to_native(input_device),
            _device_to_native(output_device),
            processing_sample_rate_hz,
            output_sample_rate_hz,
            bool(running),
            dict(setup_result) if isinstance(setup_result, Mapping) else setup_result,
            dict(interface) if isinstance(interface, Mapping) else interface,
            _timestamp_utc(generated_at),
            bytes(key),
            dict(system_info) if system_info is not None else _system_snapshot(),
        )
    )


def serialize_diagnostics_snapshot(snapshot: Mapping[str, object]) -> bytes:
    """Validate and serialize a diagnostics snapshot to UTF-8 JSON bytes."""
    from . import mic_eq_core

    return bytes(mic_eq_core.diagnostics_serialize_snapshot(snapshot))


def diagnostics_filename(app_version: str, generated_at: datetime | None = None) -> str:
    """Format a safe diagnostics export filename."""
    from . import mic_eq_core

    timestamp = generated_at or datetime.now(timezone.utc)
    if timestamp.tzinfo is None:
        raise ValueError("diagnostics filename timestamp must be timezone-aware")
    stamp = timestamp.astimezone(timezone.utc).strftime("%Y%m%d-%H%M%SZ")
    return str(mic_eq_core.diagnostics_filename(str(app_version), stamp))


def write_diagnostics_snapshot(
    path: str | Path,
    snapshot: Mapping[str, object],
) -> None:
    """Atomically write one validated snapshot."""
    from . import mic_eq_core

    mic_eq_core.diagnostics_write_snapshot(str(Path(path)), snapshot)


__all__ = [
    "MAX_SERIALIZED_BYTES",
    "SCHEMA_NAME",
    "SCHEMA_VERSION",
    "build_diagnostics_snapshot",
    "diagnostics_filename",
    "sanitize_setup_result",
    "serialize_diagnostics_snapshot",
    "write_diagnostics_snapshot",
]
