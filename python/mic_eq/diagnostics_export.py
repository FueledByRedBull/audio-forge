"""Privacy-safe, versioned AudioForge support snapshots delegating to Rust."""

from __future__ import annotations

import json
import math
import os
import platform
import re
import secrets
import tempfile
from collections.abc import Mapping
from dataclasses import asdict, is_dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .runtime_snapshot import RuntimeSnapshot

SCHEMA_NAME = "audioforge-support-snapshot"
SCHEMA_VERSION = 3
MAX_SERIALIZED_BYTES = 128 * 1024
_MAX_EVENT_DELTA_SUMMARY_CHARS = 512
_OPTIONAL_ROOT_KEYS = ("event_delta_summary", "v130_runtime")

_V130_BOOL_FIELDS = frozenset(
    {
        "aec_active",
        "game_mode_active",
        "apo_alive",
        "breaker_tripped",
    }
)
_V130_INT_FIELDS = frozenset(
    {
        "aec_aux_underruns",
        "df_voice_hold_restores",
        "df_adaptive_tier",
        "df_adaptive_stepdowns",
        "mic_volume_lock_restores",
        "apo_fault_count",
    }
)
_V130_FLOAT_FIELDS = frozenset(
    {
        "aec_erle_db",
        "aec_delay_ms",
        "vg_click_reduction_db",
        "vg_pop_hpf_hz",
        "vg_speech_blend_ratio",
    }
)
_V130_ENUM_FIELDS: dict[str, frozenset[str]] = {
    "apo_status": frozenset(
        {
            "ok",
            "idle",
            "active",
            "passthrough",
            "faulted",
            "disconnected",
            "unavailable",
            "stopped",
            "unknown",
            "other",
        }
    ),
    "apo_slot": frozenset(
        {
            "none",
            "a",
            "b",
            "slot_a",
            "slot_b",
            "primary",
            "secondary",
            "unknown",
            "other",
        }
    ),
    "processing_transport": frozenset({"virtual_cable", "direct_apo", "other"}),
    "aec_suppression_mode": frozenset({"conservative", "moderate", "aggressive", "other"}),
}
_V130_ALLOWED_FIELDS = (
    _V130_BOOL_FIELDS | _V130_INT_FIELDS | _V130_FLOAT_FIELDS | frozenset(_V130_ENUM_FIELDS)
)
_MAX_SAFE_INT = (1 << 53) - 1
_PATH_PATTERN = re.compile(
    r"(?:[A-Za-z]:\\|\\\\|/(?:home|Users|root|tmp|var|etc|opt|mnt|media)/)[^\s,;\"']+"
)
_SECRET_PATTERN = re.compile(
    r"(?i)\b(?:token|password|passwd|secret|api_key|apikey|auth)\s*[:=]\s*[^\s,;\"']+"
)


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


def sanitize_event_delta_summary(value: object) -> str | None:
    """Return a bounded, path- and secret-redacted EventDeltaTrace summary string."""
    if not isinstance(value, str):
        return None
    cleaned = "".join(" " if ord(ch) < 32 or ord(ch) == 127 else ch for ch in value)
    cleaned = _SECRET_PATTERN.sub("[redacted]", cleaned)
    cleaned = _PATH_PATTERN.sub("[path]", cleaned)
    cleaned = " ".join(cleaned.split())
    if not cleaned:
        return None
    if len(cleaned) > _MAX_EVENT_DELTA_SUMMARY_CHARS:
        cleaned = cleaned[:_MAX_EVENT_DELTA_SUMMARY_CHARS].rstrip()
    return cleaned


def sanitize_v130_runtime(value: object) -> dict[str, Any]:
    """Keep strictly allowlisted v1.30 runtime scalars and enums; drop everything else."""
    if not isinstance(value, Mapping):
        return {}
    out: dict[str, Any] = {}
    for key in sorted(_V130_ALLOWED_FIELDS):
        if key not in value:
            continue
        raw = value[key]
        if key in _V130_BOOL_FIELDS:
            if isinstance(raw, bool):
                out[key] = raw
        elif key in _V130_INT_FIELDS:
            if isinstance(raw, int) and not isinstance(raw, bool):
                out[key] = max(0, min(raw, _MAX_SAFE_INT))
        elif key in _V130_FLOAT_FIELDS:
            if isinstance(raw, (int, float)) and not isinstance(raw, bool):
                num = float(raw)
                if math.isfinite(num):
                    out[key] = num
        elif key in _V130_ENUM_FIELDS:
            allowed = _V130_ENUM_FIELDS[key]
            if isinstance(raw, str):
                candidate = raw.strip().lower()
                out[key] = candidate if candidate in allowed else "other"
            else:
                out[key] = "other"
    return out


def _split_optional_v130_fields(
    snapshot: Mapping[str, object],
) -> tuple[dict[str, object], dict[str, Any]]:
    base: dict[str, object] = {}
    extras: dict[str, Any] = {}
    for key, val in snapshot.items():
        if key in _OPTIONAL_ROOT_KEYS:
            extras[key] = val
        else:
            base[key] = val
    return base, extras


def _validate_optional_v130_fields(extras: Mapping[str, Any]) -> dict[str, Any]:
    validated: dict[str, Any] = {}
    if "event_delta_summary" in extras:
        raw_summary = extras["event_delta_summary"]
        if not isinstance(raw_summary, str):
            raise ValueError("diagnostics snapshot event_delta_summary must be a string")
        cleaned_summary = sanitize_event_delta_summary(raw_summary)
        if cleaned_summary is None:
            raise ValueError("diagnostics snapshot event_delta_summary is empty")
        validated["event_delta_summary"] = cleaned_summary
    if "v130_runtime" in extras:
        raw_runtime = extras["v130_runtime"]
        if not isinstance(raw_runtime, Mapping):
            raise ValueError("diagnostics snapshot v130_runtime must be an object")
        unknown_keys = [k for k in raw_runtime if k not in _V130_ALLOWED_FIELDS]
        if unknown_keys:
            raise ValueError("diagnostics snapshot contains unexpected v130_runtime fields")
        validated["v130_runtime"] = sanitize_v130_runtime(raw_runtime)
    return validated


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
    event_delta_summary: str | None = None,
    v130_runtime: Mapping[str, object] | None = None,
) -> dict[str, Any]:
    """Build an allowlisted support snapshot without local identifiers."""
    from . import mic_eq_core

    key = pseudonym_key if pseudonym_key is not None else secrets.token_bytes(32)
    runtime_values = {
        name: getattr(runtime_diagnostics, name)
        for name in runtime_diagnostics.valid
    }
    snapshot = dict(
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
    if event_delta_summary is not None:
        cleaned_summary = sanitize_event_delta_summary(event_delta_summary)
        if cleaned_summary is not None:
            snapshot["event_delta_summary"] = cleaned_summary
    if v130_runtime is not None:
        cleaned_runtime = sanitize_v130_runtime(v130_runtime)
        if cleaned_runtime:
            snapshot["v130_runtime"] = cleaned_runtime
    return snapshot


def serialize_diagnostics_snapshot(snapshot: Mapping[str, object]) -> bytes:
    """Validate and serialize a diagnostics snapshot to UTF-8 JSON bytes."""
    from . import mic_eq_core

    base, extras = _split_optional_v130_fields(snapshot)
    base_bytes = bytes(mic_eq_core.diagnostics_serialize_snapshot(base))
    if not extras:
        return base_bytes
    validated_extras = _validate_optional_v130_fields(extras)
    payload = json.loads(base_bytes.decode("utf-8"))
    payload.update(validated_extras)
    encoded = (
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False)
        + "\n"
    ).encode("utf-8")
    if len(encoded) > MAX_SERIALIZED_BYTES:
        raise ValueError("diagnostics snapshot exceeds the size limit")
    return encoded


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

    target = Path(path)
    _base, extras = _split_optional_v130_fields(snapshot)
    if not extras:
        mic_eq_core.diagnostics_write_snapshot(str(target), snapshot)
        return
    encoded = serialize_diagnostics_snapshot(snapshot)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=".audioforge-diag-",
        suffix=".tmp",
        dir=str(target.parent),
    )
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(encoded)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, target)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


__all__ = [
    "MAX_SERIALIZED_BYTES",
    "SCHEMA_NAME",
    "SCHEMA_VERSION",
    "build_diagnostics_snapshot",
    "diagnostics_filename",
    "sanitize_event_delta_summary",
    "sanitize_setup_result",
    "sanitize_v130_runtime",
    "serialize_diagnostics_snapshot",
    "write_diagnostics_snapshot",
]
