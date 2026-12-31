"""Direct APO transport controller for AudioForge.

Manages the lock-free shared-memory bridge (``ApoStateBridge``), binary
discovery for ``audioforge-apo-ctl.exe`` / ``audioforge_apo.dll`` /
``audioforge-tray.exe``, non-elevated status/canary queries, explicit
user-initiated UAC elevation for install/uninstall/reconcile, and resident
native tray launching/IPC commands.
"""

from __future__ import annotations

import ctypes
import ctypes.wintypes
import json
import math
import re
import subprocess
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

APO_SLOT_NAMES: dict[int, str] = {
    0: "None",
    1: "EFX",
    2: "SFX",
    3: "MFX",
}

APO_STATUS_NAMES: dict[int, str] = {
    0: "Unloaded",
    1: "Active",
    2: "Bypass",
    3: "Fault Passthrough",
}

_VALID_INSTALL_SLOTS = frozenset({"auto", "efx", "sfx", "mfx"})
_DB_FLOOR = -120.0
_EQ_BAND_COUNT = 10

_DEFAULT_EQ_FREQUENCIES: tuple[float, ...] = (
    80.0,
    160.0,
    320.0,
    640.0,
    1280.0,
    2500.0,
    5000.0,
    8000.0,
    12000.0,
    16000.0,
)
_DEFAULT_EQ_FILTER_TYPES: tuple[int, ...] = (0, 1, 1, 1, 1, 1, 1, 1, 1, 2)

_INPUT_CHANNEL_MODE_MAP: dict[str, int] = {
    "average": 0,
    "left": 1,
    "right": 2,
    "max_rms": 3,
    "phase_safe_mono": 4,
}
_INPUT_CLEANUP_MODE_MAP: dict[str, int] = {
    "off": 0,
    "gentle": 1,
    "strong": 2,
}
_SUPPRESSOR_MODEL_MAP: dict[str, int] = {
    "rnnoise": 0,
    "deepfilter-ll": 1,
    "deepfilterll": 1,
    "deepfilter_ll": 1,
    "deepfilter": 2,
    "deepfilternet": 2,
    "deepfilter_std": 2,
}
_AEC_SUPPRESSION_MODE_MAP: dict[str, int] = {
    "conservative": 0,
    "moderate": 1,
    "aggressive": 2,
}
_GATE_MODE_MAP: dict[str, int] = {
    "threshold_only": 0,
    "threshold": 0,
    "vad_assisted": 1,
    "vad_only": 2,
}
_EQ_FILTER_TYPE_MAP: dict[str, int] = {
    "low_shelf": 0,
    "lowshelf": 0,
    "bell": 1,
    "peaking": 1,
    "high_shelf": 2,
    "highshelf": 2,
    "notch": 3,
    "high_pass": 4,
    "highpass": 4,
    "low_pass": 5,
    "lowpass": 5,
}

_CTL_BINARY_NAME = "audioforge-apo-ctl.exe"
_DLL_BINARY_NAME = "audioforge_apo.dll"
_TRAY_BINARY_NAME = "audioforge-tray.exe"

_MMDEVICE_ENDPOINT_RE = re.compile(
    r"^\{0\.0\.[01]\.00000000\}\.(\{[0-9a-fA-F-]{36}\})$"
)
_BARE_GUID_RE = re.compile(r"^\{[0-9a-fA-F-]{36}\}$")

SEE_MASK_NOCLOSEPROCESS = 0x00000040
SEE_MASK_NOASYNC = 0x00000100
SW_HIDE = 0
ERROR_CANCELLED = 1223
WAIT_OBJECT_0 = 0x00000000
WAIT_TIMEOUT = 0x00000102


class SHELLEXECUTEINFOW(ctypes.Structure):
    """Win32 ``SHELLEXECUTEINFOW`` structure for direct ``ShellExecuteExW`` elevation."""

    _fields_ = [
        ("cbSize", ctypes.wintypes.DWORD),
        ("fMask", ctypes.wintypes.ULONG),
        ("hwnd", ctypes.wintypes.HWND),
        ("lpVerb", ctypes.wintypes.LPCWSTR),
        ("lpFile", ctypes.wintypes.LPCWSTR),
        ("lpParameters", ctypes.wintypes.LPCWSTR),
        ("lpDirectory", ctypes.wintypes.LPCWSTR),
        ("nShow", ctypes.c_int),
        ("hInstApp", ctypes.wintypes.HINSTANCE),
        ("lpIDList", ctypes.c_void_p),
        ("lpClass", ctypes.wintypes.LPCWSTR),
        ("hkeyClass", ctypes.wintypes.HANDLE),
        ("dwHotKey", ctypes.wintypes.DWORD),
        ("hIcon", ctypes.wintypes.HANDLE),
        ("hProcess", ctypes.wintypes.HANDLE),
    ]


def normalize_endpoint_guid(raw: str) -> str:
    """Normalize a Windows MMDevice endpoint ID or bare GUID to uppercase ``{GUID}``."""
    stripped = str(raw or "").strip()
    if not stripped:
        return ""
    mm_match = _MMDEVICE_ENDPOINT_RE.match(stripped)
    if mm_match is not None:
        return mm_match.group(1).upper()
    if _BARE_GUID_RE.match(stripped):
        return stripped.upper()
    return stripped


@dataclass(frozen=True, slots=True)
class ApoStatusSnapshot:
    """Immutable snapshot of Direct APO binary availability and live telemetry."""

    available_on_platform: bool
    ctl_found: bool
    dll_found: bool
    tray_found: bool
    installed: bool
    alive: bool
    status_code: int
    status_label: str
    active_slot_code: int
    active_slot_label: str
    heartbeat_age_ms: int
    processed_blocks: int
    fault_count: int
    non_finite_count: int
    aec_active: bool
    aec_erle_db: float
    aec_delay_ms: float
    aec_aux_underruns: int
    df_voice_hold_restores: int
    df_adaptive_tier: int
    df_adaptive_stepdowns: int
    vg_click_reduction_db: float
    vg_pop_hpf_hz: float
    vg_speech_blend_ratio: float
    input_peak_db: float
    input_rms_db: float
    output_peak_db: float
    output_rms_db: float
    last_error: str = ""


@dataclass(frozen=True, slots=True)
class ApoActionResult:
    """Result returned by APO CLI, UAC elevation, and tray IPC operations."""

    ok: bool
    message: str
    exit_code: int = 0
    payload: dict[str, Any] = field(default_factory=dict)


def _linear_to_dbfs(value: Any) -> float:
    """Convert a linear amplitude to dBFS with a ``-120.0`` floor."""
    try:
        amp = float(value)
    except (TypeError, ValueError, OverflowError):
        return _DB_FLOOR
    if not math.isfinite(amp) or amp <= 0.0:
        return _DB_FLOOR
    return max(_DB_FLOOR, 20.0 * math.log10(abs(amp)))


def _default_runtime_roots() -> list[Path]:
    """Return trusted runtime roots matching ``app_bootstrap._trusted_runtime_roots``."""
    try:
        from .app_bootstrap import _trusted_runtime_roots

        return list(_trusted_runtime_roots())
    except Exception:
        if getattr(sys, "frozen", False):
            app_root = Path(sys.executable).resolve().parent
            meipass = Path(getattr(sys, "_MEIPASS", app_root)).resolve()
            candidates = [meipass, app_root]
        else:
            candidates = [Path(__file__).resolve().parents[3]]
        roots: list[Path] = []
        for candidate in candidates:
            resolved = candidate.resolve()
            if resolved not in roots:
                roots.append(resolved)
        return roots


def find_apo_binary(
    name: str,
    search_roots: Sequence[Path] | None = None,
) -> Path | None:
    """Locate an APO helper binary or DLL across runtime and build directories."""
    if not name or Path(name).name != name:
        return None
    roots = list(search_roots) if search_roots is not None else _default_runtime_roots()
    subdirs = (
        Path("."),
        Path("apo"),
        Path("target") / "release",
        Path("target") / "debug",
    )
    for root in roots:
        base = Path(root)
        for subdir in subdirs:
            candidate = base / subdir / name
            if candidate.is_file():
                return candidate
    return None


def _creation_flags(*, detached: bool = False) -> int:
    if sys.platform != "win32":
        return 0
    flags = int(getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000))
    if detached:
        flags |= int(getattr(subprocess, "DETACHED_PROCESS", 0x00000008))
    return flags


def _parse_json_object(raw: str) -> dict[str, Any]:
    """Parse JSON stdout into a dictionary, returning ``{}`` on non-JSON output."""
    text = raw.strip()
    if not text:
        return {}
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return {}
    if isinstance(parsed, dict):
        return parsed
    return {"value": parsed}


def _get_value(source: object, key: str, default: Any = None) -> Any:
    if source is None:
        return default
    if isinstance(source, Mapping):
        return source.get(key, default)
    return getattr(source, key, default)


def _as_bool(value: Any, default: bool = False) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value != 0
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"true", "1", "yes", "on"}:
            return True
        if lowered in {"false", "0", "no", "off"}:
            return False
    return default


def _as_float(value: Any, default: float, lo: float, hi: float) -> float:
    if isinstance(value, bool):
        return default
    try:
        parsed = float(value)
    except (TypeError, ValueError, OverflowError):
        return default
    if not math.isfinite(parsed):
        return default
    return max(lo, min(hi, parsed))


def _as_int(value: Any, default: int, lo: int, hi: int) -> int:
    if isinstance(value, bool):
        return int(value) if lo <= int(value) <= hi else default
    try:
        parsed = int(value)
    except (TypeError, ValueError, OverflowError):
        return default
    return max(lo, min(hi, parsed))


def _as_enum(
    value: Any,
    mapping: Mapping[str, int],
    default: int,
    lo: int,
    hi: int,
) -> int:
    if isinstance(value, str):
        mapped = mapping.get(value.strip().lower())
        if mapped is not None:
            return mapped
        try:
            parsed = int(value)
        except ValueError:
            return default
        return max(lo, min(hi, parsed))
    if isinstance(value, bool):
        return default
    try:
        parsed = int(value)
    except (TypeError, ValueError, OverflowError):
        return default
    return max(lo, min(hi, parsed))


def _normalize_slope(value: Any, default: int = 12) -> int:
    raw = _as_int(value, default, 12, 48)
    if raw < 18:
        return 12
    if raw < 30:
        return 24
    if raw < 42:
        return 36
    return 48


def _default_eq_band(index: int) -> dict[str, Any]:
    return {
        "frequency_hz": _DEFAULT_EQ_FREQUENCIES[index],
        "gain_db": 0.0,
        "q": 1.41,
        "dynamic_threshold_db": -24.0,
        "dynamic_range_db": 0.0,
        "dynamic_attack_ms": 15.0,
        "dynamic_release_ms": 120.0,
        "filter_type": _DEFAULT_EQ_FILTER_TYPES[index],
        "slope_db_per_octave": 12,
        "enabled": True,
        "dynamic_enabled": False,
    }


def _normalize_eq_band(raw: Any, index: int) -> dict[str, Any]:
    base = _default_eq_band(index)
    if raw is None:
        return base
    if isinstance(raw, tuple) and len(raw) >= 6:
        filter_raw, freq_raw, gain_raw, q_raw, slope_raw, enabled_raw = raw[:6]
        base["filter_type"] = _as_enum(
            filter_raw, _EQ_FILTER_TYPE_MAP, int(base["filter_type"]), 0, 5
        )
        base["frequency_hz"] = _as_float(
            freq_raw, float(base["frequency_hz"]), 20.0, 20_000.0
        )
        base["gain_db"] = _as_float(gain_raw, 0.0, -24.0, 24.0)
        base["q"] = _as_float(q_raw, 1.41, 0.1, 24.0)
        base["slope_db_per_octave"] = _normalize_slope(slope_raw, 12)
        base["enabled"] = _as_bool(enabled_raw, True)
        return base

    base["frequency_hz"] = _as_float(
        _get_value(raw, "frequency_hz", base["frequency_hz"]),
        float(base["frequency_hz"]),
        20.0,
        20_000.0,
    )
    base["gain_db"] = _as_float(_get_value(raw, "gain_db", 0.0), 0.0, -24.0, 24.0)
    base["q"] = _as_float(_get_value(raw, "q", 1.41), 1.41, 0.1, 24.0)
    base["dynamic_threshold_db"] = _as_float(
        _get_value(raw, "dynamic_threshold_db", -24.0), -24.0, -80.0, 0.0
    )
    base["dynamic_range_db"] = _as_float(
        _get_value(raw, "dynamic_range_db", 0.0), 0.0, -24.0, 24.0
    )
    base["dynamic_attack_ms"] = _as_float(
        _get_value(raw, "dynamic_attack_ms", 15.0), 15.0, 0.5, 200.0
    )
    base["dynamic_release_ms"] = _as_float(
        _get_value(raw, "dynamic_release_ms", 120.0), 120.0, 5.0, 2000.0
    )
    base["filter_type"] = _as_enum(
        _get_value(raw, "filter_type", base["filter_type"]),
        _EQ_FILTER_TYPE_MAP,
        int(base["filter_type"]),
        0,
        5,
    )
    base["slope_db_per_octave"] = _normalize_slope(
        _get_value(raw, "slope_db_per_octave", 12), 12
    )
    base["enabled"] = _as_bool(_get_value(raw, "enabled", True), True)
    base["dynamic_enabled"] = _as_bool(_get_value(raw, "dynamic_enabled", False), False)
    return base


def _normalize_eq_array(raw_bands: Any) -> list[dict[str, Any]]:
    items: Sequence[Any] = raw_bands if isinstance(raw_bands, Sequence) and not isinstance(raw_bands, (str, bytes)) else ()
    return [
        _normalize_eq_band(items[i] if i < len(items) else None, i)
        for i in range(_EQ_BAND_COUNT)
    ]


def build_install_args(
    endpoint_id: str,
    *,
    slot: str = "auto",
    aec: bool = False,
    disable_raw: bool = False,
    verify: bool = True,
    canary_timeout_ms: int = 2500,
    dll_path: Path | None = None,
    source_dir: str | Path | None = None,
    state_path: Path | None = None,
) -> list[str]:
    """Build exact ``audioforge-apo-ctl.exe install`` CLI arguments."""
    cleaned_endpoint = normalize_endpoint_guid(endpoint_id)
    if not cleaned_endpoint:
        raise ValueError("endpoint_id must not be empty")
    normalized_slot = slot.strip().lower()
    if normalized_slot not in _VALID_INSTALL_SLOTS:
        raise ValueError(
            f"invalid APO slot {slot!r}; expected one of {sorted(_VALID_INSTALL_SLOTS)}"
        )

    args = [
        "install",
        "--endpoint",
        cleaned_endpoint,
        "--slot",
        normalized_slot,
    ]
    if aec:
        args.append("--aec")
    if disable_raw:
        args.append("--disable-raw")
    if verify:
        args.extend(["--verify", "--canary-timeout-ms", str(max(100, int(canary_timeout_ms)))])
    if source_dir is not None:
        args.extend(["--source-dir", str(source_dir)])
    if dll_path is not None:
        args.extend(["--dll", str(dll_path)])
    if state_path is not None:
        args.extend(["--state-path", str(state_path)])
    return args


def build_apo_params_from_state(
    config: object,
    processing_settings: Mapping[str, Any] | None = None,
    *,
    bypass: bool = False,
    raw_monitor: bool = False,
    output_muted: bool = False,
) -> dict[str, Any]:
    """Build a dict matching ``mic_eq_core.ApoStateBridge.write_params``."""
    settings: Mapping[str, Any] = processing_settings if isinstance(processing_settings, Mapping) else {}

    def _pick(flat_key: str, section_name: str, section_key: str, default: Any) -> Any:
        if flat_key in settings:
            return settings[flat_key]
        section = settings.get(section_name)
        if section is not None:
            sentinel = object()
            value = _get_value(section, section_key, sentinel)
            if value is not sentinel:
                return value
        sentinel = object()
        cfg_value = _get_value(config, flat_key, sentinel)
        if cfg_value is not sentinel:
            return cfg_value
        return default

    def _pick_cfg(key: str, default: Any) -> Any:
        if key in settings:
            return settings[key]
        sentinel = object()
        value = _get_value(config, key, sentinel)
        if value is not sentinel:
            return value
        return default

    eq_section = settings.get("eq")
    eq_layers = _get_value(eq_section, "layers", None) if eq_section is not None else None
    raw_correction = (
        settings.get("eq_correction")
        if "eq_correction" in settings
        else _get_value(eq_layers, "correction", None)
        if eq_layers is not None
        else _get_value(eq_section, "correction_bands", None)
    )
    raw_tone = (
        settings.get("eq_tone")
        if "eq_tone" in settings
        else _get_value(eq_layers, "tone", None)
        if eq_layers is not None
        else _get_value(eq_section, "tone_bands", None)
    )
    if raw_tone is None and eq_section is not None:
        raw_tone = _get_value(eq_section, "bands", None)

    gate_auto_raw = _pick("gate_auto_threshold", "gate", "auto_threshold_enabled", None)
    if gate_auto_raw is None:
        gate_auto_raw = _pick("gate_auto_threshold", "gate", "auto_threshold", True)

    gate_vad_hold_raw = _pick("gate_vad_hold_ms", "gate", "vad_hold_time_ms", None)
    if gate_vad_hold_raw is None:
        gate_vad_hold_raw = _pick("gate_vad_hold_ms", "gate", "vad_hold_ms", 200.0)

    comp_release_raw = _pick("comp_base_release_ms", "compressor", "base_release_ms", None)
    if comp_release_raw is None:
        comp_release_raw = _pick("comp_base_release_ms", "compressor", "release_ms", 200.0)

    vg_section = settings.get("voice_guard")
    def _pick_vg(flat_key: str, section_key: str, default: Any) -> Any:
        if flat_key in settings:
            return settings[flat_key]
        if vg_section is not None:
            sentinel = object()
            value = _get_value(vg_section, section_key, sentinel)
            if value is not sentinel:
                return value
        sentinel = object()
        cfg_value = _get_value(config, flat_key, sentinel)
        if cfg_value is not sentinel:
            return cfg_value
        return default

    return {
        # Global modes
        "bypass": bool(bypass),
        "raw_monitor": bool(raw_monitor),
        "output_muted": bool(output_muted),
        "input_channel_mode": _as_enum(
            _pick_cfg("input_channel_mode", 0),
            _INPUT_CHANNEL_MODE_MAP,
            0,
            0,
            5,
        ),
        "input_cleanup_mode": _as_enum(
            _pick_cfg("input_cleanup_mode", 0),
            _INPUT_CLEANUP_MODE_MAP,
            0,
            0,
            2,
        ),
        # AEC3 (Config v5)
        "aec_enabled": _as_bool(_pick_cfg("aec_enabled", False), False),
        "aec_suppression_mode": _as_enum(
            _pick_cfg("aec_suppression_mode", 1),
            _AEC_SUPPRESSION_MODE_MAP,
            1,
            0,
            2,
        ),
        "aec_fixed_delay_ms": _as_float(
            _pick_cfg("aec_fixed_delay_ms", 0.0), 0.0, 0.0, 500.0
        ),
        # Gate
        "gate_enabled": _as_bool(_pick("gate_enabled", "gate", "enabled", True), True),
        "gate_mode": _as_enum(
            _pick("gate_mode", "gate", "gate_mode", 0), _GATE_MODE_MAP, 0, 0, 2
        ),
        "gate_auto_threshold": _as_bool(gate_auto_raw, True),
        "gate_threshold_db": _as_float(
            _pick("gate_threshold_db", "gate", "threshold_db", -40.0),
            -40.0,
            -80.0,
            0.0,
        ),
        "gate_range_db": _as_float(
            _pick("gate_range_db", "gate", "range_db", 36.0), 36.0, 0.0, 100.0
        ),
        "gate_attack_ms": _as_float(
            _pick("gate_attack_ms", "gate", "attack_ms", 10.0), 10.0, 0.1, 200.0
        ),
        "gate_release_ms": _as_float(
            _pick("gate_release_ms", "gate", "release_ms", 100.0), 100.0, 5.0, 2000.0
        ),
        "gate_vad_threshold": _as_float(
            _pick("gate_vad_threshold", "gate", "vad_threshold", 0.48),
            0.48,
            0.0,
            1.0,
        ),
        "gate_vad_hold_ms": _as_float(gate_vad_hold_raw, 200.0, 0.0, 2000.0),
        "gate_vad_pre_gain": _as_float(
            _pick("gate_vad_pre_gain", "gate", "vad_pre_gain", 1.0), 1.0, 0.1, 10.0
        ),
        "gate_margin_db": _as_float(
            _pick("gate_margin_db", "gate", "gate_margin_db", 10.0), 10.0, 0.0, 30.0
        ),
        # Noise suppressor + DeepFilter opt-in flags (Config v5)
        "suppressor_enabled": _as_bool(
            _pick("suppressor_enabled", "rnnoise", "enabled", True), True
        ),
        "suppressor_model": _as_enum(
            _pick("suppressor_model", "rnnoise", "model", 0),
            _SUPPRESSOR_MODEL_MAP,
            0,
            0,
            2,
        ),
        "df_voice_hold_enabled": _as_bool(
            _pick("df_voice_hold_enabled", "rnnoise", "df_voice_hold_enabled", False),
            False,
        ),
        "df_adaptive_ladder_enabled": _as_bool(
            _pick(
                "df_adaptive_ladder_enabled",
                "rnnoise",
                "df_adaptive_ladder_enabled",
                False,
            ),
            False,
        ),
        "suppressor_strength": _as_float(
            _pick("suppressor_strength", "rnnoise", "strength", 1.0), 1.0, 0.0, 1.0
        ),
        "suppressor_attenuation_limit_db": _as_float(
            _pick(
                "suppressor_attenuation_limit_db",
                "rnnoise",
                "attenuation_limit_db",
                30.0,
            ),
            30.0,
            0.0,
            100.0,
        ),
        # VoiceGuard (Config v5)
        "vg_click_ducking_enabled": _as_bool(
            _pick_vg("vg_click_ducking_enabled", "click_ducking_enabled", False),
            False,
        ),
        "vg_pop_guard_enabled": _as_bool(
            _pick_vg("vg_pop_guard_enabled", "pop_guard_enabled", False), False
        ),
        "vg_speech_protection_enabled": _as_bool(
            _pick_vg(
                "vg_speech_protection_enabled", "speech_protection_enabled", False
            ),
            False,
        ),
        "vg_click_max_attenuation_db": _as_float(
            _pick_vg("vg_click_max_attenuation_db", "click_max_attenuation_db", 12.0),
            12.0,
            0.0,
            18.0,
        ),
        "vg_pop_max_hpf_hz": _as_float(
            _pick_vg("vg_pop_max_hpf_hz", "pop_max_hpf_hz", 150.0),
            150.0,
            80.0,
            220.0,
        ),
        "vg_max_speech_attenuation_db": _as_float(
            _pick_vg(
                "vg_max_speech_attenuation_db", "max_speech_attenuation_db", 15.0
            ),
            15.0,
            3.0,
            30.0,
        ),
        # De-esser
        "deesser_enabled": _as_bool(
            _pick("deesser_enabled", "deesser", "enabled", False), False
        ),
        "deesser_auto_enabled": _as_bool(
            _pick("deesser_auto_enabled", "deesser", "auto_enabled", True), True
        ),
        "deesser_auto_amount": _as_float(
            _pick("deesser_auto_amount", "deesser", "auto_amount", 0.5),
            0.5,
            0.0,
            1.0,
        ),
        "deesser_low_cut_hz": _as_float(
            _pick("deesser_low_cut_hz", "deesser", "low_cut_hz", 4000.0),
            4000.0,
            2000.0,
            12_000.0,
        ),
        "deesser_high_cut_hz": _as_float(
            _pick("deesser_high_cut_hz", "deesser", "high_cut_hz", 11_000.0),
            11_000.0,
            3000.0,
            18_000.0,
        ),
        "deesser_threshold_db": _as_float(
            _pick("deesser_threshold_db", "deesser", "threshold_db", -28.0),
            -28.0,
            -60.0,
            0.0,
        ),
        "deesser_ratio": _as_float(
            _pick("deesser_ratio", "deesser", "ratio", 4.0), 4.0, 1.0, 20.0
        ),
        "deesser_attack_ms": _as_float(
            _pick("deesser_attack_ms", "deesser", "attack_ms", 2.0), 2.0, 0.1, 50.0
        ),
        "deesser_release_ms": _as_float(
            _pick("deesser_release_ms", "deesser", "release_ms", 80.0),
            80.0,
            5.0,
            500.0,
        ),
        "deesser_max_reduction_db": _as_float(
            _pick("deesser_max_reduction_db", "deesser", "max_reduction_db", 6.0),
            6.0,
            0.0,
            24.0,
        ),
        # EQ
        "eq_enabled": _as_bool(_pick("eq_enabled", "eq", "enabled", True), True),
        "eq_correction": _normalize_eq_array(raw_correction),
        "eq_tone": _normalize_eq_array(raw_tone),
        # Compressor
        "comp_enabled": _as_bool(
            _pick("comp_enabled", "compressor", "enabled", True), True
        ),
        "comp_adaptive_release": _as_bool(
            _pick("comp_adaptive_release", "compressor", "adaptive_release", False),
            False,
        ),
        "comp_auto_makeup_enabled": _as_bool(
            _pick(
                "comp_auto_makeup_enabled", "compressor", "auto_makeup_enabled", False
            ),
            False,
        ),
        "comp_sidechain_highpass_enabled": _as_bool(
            _pick(
                "comp_sidechain_highpass_enabled",
                "compressor",
                "sidechain_highpass_enabled",
                True,
            ),
            True,
        ),
        "comp_threshold_db": _as_float(
            _pick("comp_threshold_db", "compressor", "threshold_db", -20.0),
            -20.0,
            -60.0,
            0.0,
        ),
        "comp_ratio": _as_float(
            _pick("comp_ratio", "compressor", "ratio", 4.0), 4.0, 1.0, 20.0
        ),
        "comp_attack_ms": _as_float(
            _pick("comp_attack_ms", "compressor", "attack_ms", 10.0),
            10.0,
            0.1,
            200.0,
        ),
        "comp_base_release_ms": _as_float(comp_release_raw, 200.0, 10.0, 2000.0),
        "comp_makeup_gain_db": _as_float(
            _pick("comp_makeup_gain_db", "compressor", "makeup_gain_db", 0.0),
            0.0,
            -12.0,
            24.0,
        ),
        "comp_target_lufs": _as_float(
            _pick("comp_target_lufs", "compressor", "target_lufs", -18.0),
            -18.0,
            -40.0,
            -6.0,
        ),
        "comp_noise_reference_reliability": _as_float(
            _pick(
                "comp_noise_reference_reliability",
                "compressor",
                "noise_reference_reliability",
                0.0,
            ),
            0.0,
            0.0,
            1.0,
        ),
        # Warmth
        "warmth_enabled": _as_bool(
            _pick("warmth_enabled", "warmth", "enabled", False), False
        ),
        "warmth_drive_db": _as_float(
            _pick("warmth_drive_db", "warmth", "drive_db", 6.0), 6.0, 0.0, 24.0
        ),
        "warmth_character": _as_float(
            _pick("warmth_character", "warmth", "character", 0.35), 0.35, 0.0, 1.0
        ),
        "warmth_mix": _as_float(
            _pick("warmth_mix", "warmth", "mix", 0.5), 0.5, 0.0, 1.0
        ),
        # Limiter
        "limiter_enabled": _as_bool(
            _pick("limiter_enabled", "limiter", "enabled", True), True
        ),
        "limiter_careful_output_enabled": _as_bool(
            _pick(
                "limiter_careful_output_enabled",
                "limiter",
                "careful_output_enabled",
                True,
            ),
            True,
        ),
        "limiter_ceiling_db": _as_float(
            _pick("limiter_ceiling_db", "limiter", "ceiling_db", -0.5),
            -0.5,
            -24.0,
            0.0,
        ),
        "limiter_release_ms": _as_float(
            _pick("limiter_release_ms", "limiter", "release_ms", 50.0),
            50.0,
            5.0,
            500.0,
        ),
    }


def _run_elevated_windows(
    exe_path: Path,
    args: Sequence[str],
    *,
    timeout_s: float = 120.0,
) -> ApoActionResult:
    """Invoke a Windows executable with explicit UAC elevation via ``ShellExecuteExW``."""
    if sys.platform != "win32":
        return ApoActionResult(
            ok=False,
            message="Elevated APO operations are only supported on Windows.",
            exit_code=-1,
        )

    win_dll = getattr(ctypes, "WinDLL", None)
    if win_dll is None:
        return ApoActionResult(
            ok=False,
            message="Win32 ShellExecuteExW API is unavailable.",
            exit_code=-1,
        )

    try:
        shell32 = win_dll("shell32", use_last_error=True)
        kernel32 = win_dll("kernel32", use_last_error=True)
    except OSError as exc:
        return ApoActionResult(
            ok=False,
            message=f"Failed to load Win32 elevation APIs: {exc}",
            exit_code=-1,
        )

    sei = SHELLEXECUTEINFOW()
    sei.cbSize = ctypes.sizeof(SHELLEXECUTEINFOW)
    sei.fMask = SEE_MASK_NOCLOSEPROCESS | SEE_MASK_NOASYNC
    sei.lpVerb = "runas"
    sei.lpFile = str(exe_path)
    sei.lpParameters = subprocess.list2cmdline([str(a) for a in args])
    sei.lpDirectory = str(exe_path.parent)
    sei.nShow = SW_HIDE

    shell_exec = shell32.ShellExecuteExW
    shell_exec.argtypes = [ctypes.POINTER(SHELLEXECUTEINFOW)]
    shell_exec.restype = ctypes.wintypes.BOOL

    wait_for_single = kernel32.WaitForSingleObject
    wait_for_single.argtypes = [ctypes.wintypes.HANDLE, ctypes.wintypes.DWORD]
    wait_for_single.restype = ctypes.wintypes.DWORD

    get_exit_code = kernel32.GetExitCodeProcess
    get_exit_code.argtypes = [
        ctypes.wintypes.HANDLE,
        ctypes.POINTER(ctypes.wintypes.DWORD),
    ]
    get_exit_code.restype = ctypes.wintypes.BOOL

    close_handle = kernel32.CloseHandle
    close_handle.argtypes = [ctypes.wintypes.HANDLE]
    close_handle.restype = ctypes.wintypes.BOOL

    set_last_error = getattr(ctypes, "set_last_error", None)
    if callable(set_last_error):
        set_last_error(0)

    if not shell_exec(ctypes.byref(sei)):
        err = int(ctypes.get_last_error())
        if err == ERROR_CANCELLED:
            return ApoActionResult(
                ok=False,
                message="UAC elevation was cancelled by the user.",
                exit_code=err,
            )
        return ApoActionResult(
            ok=False,
            message=f"Failed to launch elevated command (Win32 error {err}).",
            exit_code=err or -1,
        )

    proc_handle = sei.hProcess
    if not proc_handle:
        return ApoActionResult(
            ok=False,
            message="Failed to obtain process handle for elevated command.",
            exit_code=-1,
        )

    try:
        timeout_ms = max(0, int(timeout_s * 1000))
        wait_rc = int(wait_for_single(proc_handle, timeout_ms))
        if wait_rc == WAIT_TIMEOUT:
            return ApoActionResult(
                ok=False,
                message=f"Elevated command timed out after {timeout_s:.0f}s.",
                exit_code=-1,
            )
        if wait_rc != WAIT_OBJECT_0:
            return ApoActionResult(
                ok=False,
                message=f"Waiting for elevated command failed (status {wait_rc}).",
                exit_code=-1,
            )

        exit_code = ctypes.wintypes.DWORD(0)
        if not get_exit_code(proc_handle, ctypes.byref(exit_code)):
            err = int(ctypes.get_last_error())
            return ApoActionResult(
                ok=False,
                message=f"Could not read elevated exit code (Win32 error {err}).",
                exit_code=-1,
            )
        child_code = int(exit_code.value)
    finally:
        close_handle(proc_handle)

    if child_code == 0:
        return ApoActionResult(
            ok=True,
            message=f"Elevated {exe_path.name} command completed.",
            exit_code=0,
        )
    return ApoActionResult(
        ok=False,
        message=f"Elevated {exe_path.name} exited with code {child_code}.",
        exit_code=child_code,
    )


class ApoTransportController:
    """High-level controller for Direct APO shared memory, CLI tools, and tray IPC."""

    _BINARY_CACHE_TTL_S = 30.0
    _BRIDGE_MISS_TTL_S = 5.0

    def __init__(
        self,
        *,
        bridge: Any | None = None,
        state_path: str | Path | None = None,
        create_if_missing: bool = False,
        search_roots: Sequence[Path] | None = None,
    ) -> None:
        self._bridge: Any | None = bridge
        self._state_path: Path | None = Path(state_path) if state_path is not None else None
        self._create_if_missing = create_if_missing
        self._search_roots: tuple[Path, ...] | None = (
            tuple(Path(root) for root in search_roots)
            if search_roots is not None
            else None
        )
        self._last_error: str = ""
        self._installed_from_ctl: bool | None = None
        self._binary_cache: tuple[float, bool, bool, bool] | None = None
        self._last_bridge_miss_at: float = 0.0

    @property
    def last_error(self) -> str:
        return self._last_error

    def invalidate_binary_cache(self) -> None:
        """Clear cached binary discovery and negative bridge-open state."""
        self._binary_cache = None
        self._last_bridge_miss_at = 0.0

    def _binary_availability(self) -> tuple[bool, bool, bool]:
        now = time.monotonic()
        cached = self._binary_cache
        if cached is not None and (now - cached[0]) < self._BINARY_CACHE_TTL_S:
            return cached[1], cached[2], cached[3]
        ctl_found = find_apo_binary(_CTL_BINARY_NAME, self._search_roots) is not None
        dll_found = find_apo_binary(_DLL_BINARY_NAME, self._search_roots) is not None
        tray_found = find_apo_binary(_TRAY_BINARY_NAME, self._search_roots) is not None
        self._binary_cache = (now, ctl_found, dll_found, tray_found)
        return ctl_found, dll_found, tray_found

    def ensure_bridge(self, *, create_if_missing: bool = True) -> Any | None:
        """Lazily open ``mic_eq_core.ApoStateBridge`` if not already attached."""
        if self._bridge is not None:
            return self._bridge
        allow_create = create_if_missing or self._create_if_missing
        if not allow_create and self._last_bridge_miss_at > 0.0:
            if (time.monotonic() - self._last_bridge_miss_at) < self._BRIDGE_MISS_TTL_S:
                return None
        try:
            from .. import mic_eq_core

            path_arg = str(self._state_path) if self._state_path is not None else None
            self._bridge = mic_eq_core.ApoStateBridge(
                path_arg,
                create_if_missing=allow_create,
            )
            self._last_error = ""
            self._last_bridge_miss_at = 0.0
            return self._bridge
        except (ImportError, OSError, RuntimeError, AttributeError) as exc:
            self._last_error = str(exc)
            if not allow_create:
                self._last_bridge_miss_at = time.monotonic()
            return None

    def is_alive(self) -> bool:
        bridge = self._bridge or self.ensure_bridge(create_if_missing=False)
        if bridge is None:
            return False
        try:
            return bool(bridge.is_alive())
        except (OSError, RuntimeError, AttributeError) as exc:
            self._last_error = str(exc)
            return False

    def read_status(self) -> ApoStatusSnapshot:
        """Return an immutable status snapshot without raising."""
        on_windows = sys.platform == "win32"
        ctl_found, dll_found, tray_found = self._binary_availability()

        telemetry: Mapping[str, Any] = {}
        error_msg = self._last_error
        bridge = self._bridge or self.ensure_bridge(create_if_missing=False)
        if bridge is not None:
            try:
                raw = bridge.read_telemetry()
                if isinstance(raw, Mapping):
                    telemetry = raw
                    error_msg = ""
                    self._last_error = ""
            except (OSError, RuntimeError, AttributeError) as exc:
                error_msg = str(exc)
                self._last_error = error_msg

        alive = bool(telemetry.get("alive", False))
        status_code = _as_int(telemetry.get("apo_status", 0), 0, 0, 255)
        active_slot_code = _as_int(telemetry.get("active_slot", 0), 0, 0, 255)
        processed_blocks = _as_int(telemetry.get("processed_blocks", 0), 0, 0, 2**63 - 1)
        fault_count = _as_int(telemetry.get("fault_count", 0), 0, 0, 2**63 - 1)
        non_finite_count = _as_int(telemetry.get("non_finite_count", 0), 0, 0, 2**63 - 1)

        raw_hb_age = telemetry.get("heartbeat_age_ms")
        if raw_hb_age is None:
            heartbeat_age_ms = 0 if alive else -1
        else:
            heartbeat_age_ms = _as_int(raw_hb_age, -1, -1, 2**63 - 1)

        installed = bool(
            self._installed_from_ctl
            or alive
            or status_code != 0
            or processed_blocks > 0
        )

        return ApoStatusSnapshot(
            available_on_platform=on_windows,
            ctl_found=ctl_found,
            dll_found=dll_found,
            tray_found=tray_found,
            installed=installed,
            alive=alive,
            status_code=status_code,
            status_label=APO_STATUS_NAMES.get(status_code, f"Unknown ({status_code})"),
            active_slot_code=active_slot_code,
            active_slot_label=APO_SLOT_NAMES.get(
                active_slot_code, f"Unknown ({active_slot_code})"
            ),
            heartbeat_age_ms=heartbeat_age_ms,
            processed_blocks=processed_blocks,
            fault_count=fault_count,
            non_finite_count=non_finite_count,
            aec_active=bool(telemetry.get("aec_active", False)),
            aec_erle_db=_as_float(telemetry.get("aec_erle_db", 0.0), 0.0, -60.0, 120.0),
            aec_delay_ms=_as_float(telemetry.get("aec_delay_ms", 0.0), 0.0, 0.0, 5000.0),
            aec_aux_underruns=_as_int(
                telemetry.get("aec_aux_underruns", 0), 0, 0, 2**63 - 1
            ),
            df_voice_hold_restores=_as_int(
                telemetry.get("df_voice_hold_restores", 0), 0, 0, 2**63 - 1
            ),
            df_adaptive_tier=_as_int(telemetry.get("df_adaptive_tier", 0), 0, 0, 255),
            df_adaptive_stepdowns=_as_int(
                telemetry.get("df_adaptive_stepdowns", 0), 0, 0, 2**63 - 1
            ),
            vg_click_reduction_db=_as_float(
                telemetry.get("vg_click_reduction_db", 0.0), 0.0, -60.0, 60.0
            ),
            vg_pop_hpf_hz=_as_float(
                telemetry.get("vg_pop_hpf_hz", 0.0), 0.0, 0.0, 20_000.0
            ),
            vg_speech_blend_ratio=_as_float(
                telemetry.get("vg_speech_blend_ratio", 0.0), 0.0, 0.0, 1.0
            ),
            input_peak_db=_linear_to_dbfs(telemetry.get("input_peak", 0.0)),
            input_rms_db=_linear_to_dbfs(telemetry.get("input_rms", 0.0)),
            output_peak_db=_linear_to_dbfs(telemetry.get("output_peak", 0.0)),
            output_rms_db=_linear_to_dbfs(telemetry.get("output_rms", 0.0)),
            last_error=error_msg,
        )

    def sync_params(
        self,
        config: object,
        processing_settings: Mapping[str, Any] | None = None,
        *,
        bypass: bool = False,
        raw_monitor: bool = False,
        output_muted: bool = False,
    ) -> bool:
        bridge = self.ensure_bridge(create_if_missing=True)
        if bridge is None:
            return False
        try:
            params = build_apo_params_from_state(
                config,
                processing_settings,
                bypass=bypass,
                raw_monitor=raw_monitor,
                output_muted=output_muted,
            )
            bridge.write_params(params)
            self._last_error = ""
            return True
        except (OSError, RuntimeError, TypeError, ValueError) as exc:
            self._last_error = str(exc)
            return False

    def set_output_muted(self, muted: bool) -> bool:
        bridge = self.ensure_bridge(create_if_missing=True)
        if bridge is None:
            return False
        try:
            bridge.set_output_muted(bool(muted))
            self._last_error = ""
            return True
        except (OSError, RuntimeError) as exc:
            self._last_error = str(exc)
            return False

    def toggle_output_muted(self) -> bool | None:
        bridge = self.ensure_bridge(create_if_missing=True)
        if bridge is None:
            return None
        try:
            state = bool(bridge.toggle_output_muted())
            self._last_error = ""
            return state
        except (OSError, RuntimeError) as exc:
            self._last_error = str(exc)
            return None

    def set_bypass(self, bypass: bool) -> bool:
        bridge = self.ensure_bridge(create_if_missing=True)
        if bridge is None:
            return False
        try:
            bridge.set_bypass(bool(bypass))
            self._last_error = ""
            return True
        except (OSError, RuntimeError) as exc:
            self._last_error = str(exc)
            return False

    def reset_fault_latch(self) -> bool:
        bridge = self.ensure_bridge(create_if_missing=True)
        if bridge is None:
            return False
        try:
            bridge.reset_fault_latch()
            self._last_error = ""
            return True
        except (OSError, RuntimeError) as exc:
            self._last_error = str(exc)
            return False

    def _run_ctl_non_elevated(
        self,
        args: Sequence[str],
        *,
        timeout_s: float = 5.0,
    ) -> ApoActionResult:
        if sys.platform != "win32":
            return ApoActionResult(
                ok=False,
                message="Direct APO control CLI is only supported on Windows.",
                exit_code=-1,
            )
        ctl_path = find_apo_binary(_CTL_BINARY_NAME, self._search_roots)
        if ctl_path is None:
            return ApoActionResult(
                ok=False,
                message=f"Could not find {_CTL_BINARY_NAME}.",
                exit_code=-1,
            )
        try:
            completed = subprocess.run(
                [str(ctl_path), *args],
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
                creationflags=_creation_flags(detached=False),
            )
        except subprocess.TimeoutExpired:
            return ApoActionResult(
                ok=False,
                message=f"{_CTL_BINARY_NAME} timed out after {timeout_s:.1f}s.",
                exit_code=-1,
            )
        except OSError as exc:
            return ApoActionResult(
                ok=False,
                message=f"Failed to run {_CTL_BINARY_NAME}: {exc}",
                exit_code=-1,
            )

        payload = _parse_json_object(completed.stdout)
        ok = completed.returncode == 0
        message = (
            str(payload.get("reason") or payload.get("summary") or "")
            or (completed.stdout.strip() if ok else completed.stderr.strip())
            or ("ok" if ok else f"{_CTL_BINARY_NAME} exited with code {completed.returncode}")
        )
        return ApoActionResult(
            ok=ok,
            message=message,
            exit_code=completed.returncode,
            payload=payload,
        )

    def query_ctl_status(self, *, dry_run: bool = False) -> ApoActionResult:
        args = ["status", "--json"]
        if dry_run:
            args.insert(1, "--dry-run")
        result = self._run_ctl_non_elevated(args, timeout_s=5.0)
        if not dry_run and result.ok and "endpoints" in result.payload:
            endpoints = result.payload.get("endpoints")
            self._installed_from_ctl = bool(isinstance(endpoints, list) and endpoints)
        return result

    def run_canary_probe(
        self,
        endpoint_id: str,
        *,
        timeout_ms: int = 2500,
    ) -> ApoActionResult:
        cleaned = endpoint_id.strip()
        if not cleaned:
            return ApoActionResult(
                ok=False,
                message="endpoint_id must not be empty.",
                exit_code=-1,
            )
        clamped_ms = max(100, int(timeout_ms))
        args = [
            "canary",
            "--endpoint",
            cleaned,
            "--timeout-ms",
            str(clamped_ms),
            "--json",
        ]
        if self._state_path is not None:
            args.extend(["--state-path", str(self._state_path)])
        timeout_s = max(5.0, clamped_ms / 1000.0 + 3.0)
        result = self._run_ctl_non_elevated(args, timeout_s=timeout_s)
        if "passed" in result.payload:
            passed = bool(result.payload.get("passed"))
            return ApoActionResult(
                ok=passed and result.exit_code == 0,
                message=result.message,
                exit_code=result.exit_code,
                payload=result.payload,
            )
        return result

    def install_apo_elevated(
        self,
        endpoint_id: str,
        *,
        slot: str = "auto",
        aec: bool = False,
        disable_raw: bool = False,
        verify: bool = True,
        canary_timeout_ms: int = 2500,
    ) -> ApoActionResult:
        if sys.platform != "win32":
            return ApoActionResult(
                ok=False,
                message="APO installation is only supported on Windows.",
                exit_code=-1,
            )
        ctl_path = find_apo_binary(_CTL_BINARY_NAME, self._search_roots)
        if ctl_path is None:
            return ApoActionResult(
                ok=False,
                message=f"Could not find {_CTL_BINARY_NAME}.",
                exit_code=-1,
            )
        dll_path = find_apo_binary(_DLL_BINARY_NAME, self._search_roots)
        source_dir = dll_path.parent if dll_path is not None else None
        try:
            args = build_install_args(
                endpoint_id,
                slot=slot,
                aec=aec,
                disable_raw=disable_raw,
                verify=verify,
                canary_timeout_ms=canary_timeout_ms,
                dll_path=None,
                source_dir=source_dir,
                state_path=self._state_path,
            )
        except ValueError as exc:
            return ApoActionResult(ok=False, message=str(exc), exit_code=-1)
        result = _run_elevated_windows(ctl_path, args)
        self.invalidate_binary_cache()
        if result.ok:
            self._installed_from_ctl = True
        return result

    def uninstall_apo_elevated(
        self,
        endpoint_id: str | None = None,
    ) -> ApoActionResult:
        """Run ``audioforge-apo-ctl.exe uninstall`` elevated.

        Note: the CLI uninstalls all journaled endpoints and accepts no
        ``--endpoint`` flag; ``endpoint_id`` is kept for caller compatibility.
        """
        _ = endpoint_id
        if sys.platform != "win32":
            return ApoActionResult(
                ok=False,
                message="APO uninstallation is only supported on Windows.",
                exit_code=-1,
            )
        ctl_path = find_apo_binary(_CTL_BINARY_NAME, self._search_roots)
        if ctl_path is None:
            return ApoActionResult(
                ok=False,
                message=f"Could not find {_CTL_BINARY_NAME}.",
                exit_code=-1,
            )
        result = _run_elevated_windows(ctl_path, ["uninstall"])
        self.invalidate_binary_cache()
        if result.ok:
            self._installed_from_ctl = False
        return result

    def reconcile_apo_elevated(self) -> ApoActionResult:
        if sys.platform != "win32":
            return ApoActionResult(
                ok=False,
                message="APO reconciliation is only supported on Windows.",
                exit_code=-1,
            )
        ctl_path = find_apo_binary(_CTL_BINARY_NAME, self._search_roots)
        if ctl_path is None:
            return ApoActionResult(
                ok=False,
                message=f"Could not find {_CTL_BINARY_NAME}.",
                exit_code=-1,
            )
        return _run_elevated_windows(ctl_path, ["reconcile"])

    def _probe_tray_ready(self, *, timeout_ms: int = 250) -> bool:
        """Probe whether the resident tray IPC pipe responds to ``status``."""
        try:
            from .desktop_integration import SingleInstanceCoordinator

            client = SingleInstanceCoordinator()
            reply = client.send_json_command({"cmd": "status"}, timeout_ms=timeout_ms)
            return isinstance(reply, dict) and reply.get("ok") is not False
        except Exception:
            return False

    def wait_for_tray_ready(
        self,
        proc: Any,
        timeout_s: float = 1.2,
    ) -> bool:
        """Wait briefly for a spawned native tray process to stay alive and bind IPC."""
        deadline = time.monotonic() + max(0.0, float(timeout_s))
        while True:
            poll = getattr(proc, "poll", None)
            if callable(poll) and poll() is not None:
                return False
            if self._probe_tray_ready(timeout_ms=250):
                return True
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                return False
            time.sleep(min(0.05, remaining))

    def launch_native_tray(
        self,
        *,
        hotkey: str = "",
        hotkey_mode: str = "toggle",
        lock_mutes: bool = False,
        wait_ready_timeout_s: float = 0.0,
        extra_args: Sequence[str] = (),
    ) -> ApoActionResult:
        if sys.platform != "win32":
            return ApoActionResult(
                ok=False,
                message="Native tray host is only supported on Windows.",
                exit_code=-1,
            )
        tray_path = find_apo_binary(_TRAY_BINARY_NAME, self._search_roots)
        if tray_path is None:
            return ApoActionResult(
                ok=False,
                message=f"Could not find {_TRAY_BINARY_NAME}.",
                exit_code=-1,
            )

        cmd = [str(tray_path)]
        if self._state_path is not None:
            cmd.extend(["--state-path", str(self._state_path)])
        cleaned_hotkey = hotkey.strip()
        if cleaned_hotkey:
            cmd.extend(["--hotkey", cleaned_hotkey])
        mode = hotkey_mode.strip().lower()
        if mode in {"toggle", "hold"}:
            cmd.extend(["--hotkey-mode", mode])
        if lock_mutes:
            cmd.append("--lock-mutes")
        cmd.extend(str(arg) for arg in extra_args)

        try:
            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                close_fds=True,
                creationflags=_creation_flags(detached=True),
            )
            ready = True
            if wait_ready_timeout_s > 0.0:
                ready = self.wait_for_tray_ready(proc, timeout_s=wait_ready_timeout_s)
                if not ready:
                    exit_code: Any = proc.poll()
                    if exit_code is None:
                        try:
                            proc.terminate()
                        except Exception:
                            pass
                        return ApoActionResult(
                            ok=False,
                            message=(
                                f"{_TRAY_BINARY_NAME} did not bind its IPC pipe "
                                f"within {wait_ready_timeout_s:.1f}s."
                            ),
                            exit_code=-1,
                            payload={"pid": proc.pid, "ready": False},
                        )
                    return ApoActionResult(
                        ok=False,
                        message=f"{_TRAY_BINARY_NAME} exited prematurely (code {exit_code}).",
                        exit_code=int(exit_code),
                        payload={"pid": proc.pid, "ready": False},
                    )
            return ApoActionResult(
                ok=True,
                message=f"Launched {_TRAY_BINARY_NAME} (pid={proc.pid}).",
                exit_code=0,
                payload={"pid": proc.pid, "ready": ready},
            )
        except OSError as exc:
            return ApoActionResult(
                ok=False,
                message=f"Failed to launch {_TRAY_BINARY_NAME}: {exc}",
                exit_code=-1,
            )

    def send_tray_command(
        self,
        args: Sequence[str],
        *,
        timeout_s: float = 3.0,
    ) -> ApoActionResult:
        if sys.platform != "win32":
            return ApoActionResult(
                ok=False,
                message="Native tray IPC is only supported on Windows.",
                exit_code=-1,
            )
        tray_path = find_apo_binary(_TRAY_BINARY_NAME, self._search_roots)
        if tray_path is None:
            return ApoActionResult(
                ok=False,
                message=f"Could not find {_TRAY_BINARY_NAME}.",
                exit_code=-1,
            )
        try:
            completed = subprocess.run(
                [str(tray_path), *(str(arg) for arg in args)],
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
                creationflags=_creation_flags(detached=False),
            )
        except subprocess.TimeoutExpired:
            return ApoActionResult(
                ok=False,
                message=f"{_TRAY_BINARY_NAME} timed out after {timeout_s:.1f}s.",
                exit_code=-1,
            )
        except OSError as exc:
            return ApoActionResult(
                ok=False,
                message=f"Failed to run {_TRAY_BINARY_NAME}: {exc}",
                exit_code=-1,
            )

        payload = _parse_json_object(completed.stdout)
        payload_ok = payload.get("ok")
        ok = completed.returncode == 0 and (payload_ok is not False)
        message = (
            str(payload.get("error") or payload.get("message") or "")
            or (completed.stdout.strip() if ok else completed.stderr.strip())
            or ("ok" if ok else f"{_TRAY_BINARY_NAME} exited with code {completed.returncode}")
        )
        return ApoActionResult(
            ok=ok,
            message=message,
            exit_code=completed.returncode,
            payload=payload,
        )

    def close(self) -> None:
        self._bridge = None
