"""Qt presentation bridge for AudioForge v1.30 controls and live telemetry.

Wraps ``MainWindow`` defensively so tests or partial stubs lacking optional
controllers never crash. Blocking subprocess and 2-second self-test calls run
on daemon worker threads and marshal progress/completion back onto the Qt UI
thread via signals.
"""

from __future__ import annotations

import logging
import math
import threading
from typing import Any

from PySide6.QtCore import Property, QObject, Signal, Slot

from ..config_parts.app_config import (
    AEC_SUPPRESSION_MODES,
    PROCESSING_TRANSPORTS,
    STATUS_PILL_CORNERS,
    AppPresetRule,
)
from . import platform_text
from .apo_transport import normalize_endpoint_guid

_LOG = logging.getLogger(__name__)
_MAX_APP_PRESET_RULES = 64
_DEFAULT_EVENT_TRACE_TEXT = "No recent stream events."
_SLOT_ACTIVE_LABELS = frozenset({"EFX", "MFX", "SFX"})


class _RangeProxy(QObject):
    """Minimal ``Fader.qml``-compatible proxy backed by a setter callback."""

    changed = Signal()

    def __init__(
        self,
        parent: QObject,
        *,
        name: str,
        tool_tip: str,
        minimum: float,
        maximum: float,
        step: float,
        initial: float,
        setter,
        enabled: bool = True,
    ) -> None:
        super().__init__(parent)
        self._name = name
        self._tool_tip = tool_tip
        self._minimum = float(minimum)
        self._maximum = float(maximum)
        self._step = float(step)
        self._value = max(self._minimum, min(self._maximum, float(initial)))
        self._enabled = bool(enabled)
        self._setter = setter

    def sync(self, value: float, *, enabled: bool = True) -> None:
        clamped = max(self._minimum, min(self._maximum, _safe_float(value, self._value)))
        next_enabled = bool(enabled)
        if abs(clamped - self._value) > 1e-6 or next_enabled != self._enabled:
            self._value = clamped
            self._enabled = next_enabled
            self.changed.emit()

    name = Property(str, lambda self: self._name, constant=True)
    toolTip = Property(str, lambda self: self._tool_tip, constant=True)
    minimum = Property(float, lambda self: self._minimum, constant=True)
    maximum = Property(float, lambda self: self._maximum, constant=True)
    step = Property(float, lambda self: self._step, constant=True)
    value = Property(float, lambda self: self._value, notify=changed)
    enabled = Property(bool, lambda self: self._enabled, notify=changed)

    @Slot(float)
    def setValue(self, value: float) -> None:
        clamped = max(self._minimum, min(self._maximum, _safe_float(value, self._value)))
        if abs(clamped - self._value) <= 1e-6:
            return
        self._value = clamped
        self.changed.emit()
        try:
            self._setter(clamped)
        except Exception:
            _LOG.warning("v1.30 range proxy %s setter failed", self._name, exc_info=True)

    @Slot()
    def released(self) -> None:
        return None


def _safe_float(value: Any, default: float = 0.0) -> float:
    if isinstance(value, bool):
        return default
    try:
        parsed = float(value)
    except (TypeError, ValueError, OverflowError):
        return default
    return parsed if math.isfinite(parsed) else default


def _safe_int(value: Any, default: int = 0) -> int:
    if isinstance(value, bool):
        return default
    try:
        return int(value)
    except (TypeError, ValueError, OverflowError):
        return default


def _serialize_rule(rule: object) -> dict[str, Any] | None:
    if isinstance(rule, dict):
        process = str(rule.get("process_name", "") or "").strip().lower()
        preset_id = str(rule.get("preset_id", "") or "").strip()
        priority = _safe_int(rule.get("priority", 0), 0)
        enabled = bool(rule.get("enabled", True))
    else:
        process = str(getattr(rule, "process_name", "") or "").strip().lower()
        preset_id = str(getattr(rule, "preset_id", "") or "").strip()
        priority = _safe_int(getattr(rule, "priority", 0), 0)
        enabled = bool(getattr(rule, "enabled", True))
    if not process or not preset_id:
        return None
    return {
        "process_name": process,
        "preset_id": preset_id,
        "priority": max(-1000, min(1000, priority)),
        "enabled": enabled,
    }


def _rules_from_config(config: object) -> list[dict[str, Any]]:
    raw = getattr(config, "app_preset_rules", ()) if config is not None else ()
    if not isinstance(raw, (list, tuple)):
        return []
    out: list[dict[str, Any]] = []
    for entry in raw:
        serialized = _serialize_rule(entry)
        if serialized is not None:
            out.append(serialized)
    return out


def _rule_objects_from_dicts(items: list[dict[str, Any]]) -> list[AppPresetRule]:
    out: list[AppPresetRule] = []
    for item in items:
        parsed = AppPresetRule.from_value(item)
        if parsed is not None:
            out.append(parsed)
    return out[:_MAX_APP_PRESET_RULES]


def _format_apo_evidence(status_label: str, slot_label: str, fault_count: int, available: bool) -> str:
    if not available:
        return "Direct APO is available on Windows only."
    slot = slot_label if slot_label and slot_label != "None" else "—"
    fault_word = "fault" if fault_count == 1 else "faults"
    return f"Status: {status_label} · Slot: {slot} · {fault_count} {fault_word}"


def _format_aec_evidence(
    enabled: bool,
    active: bool,
    erle_db: float,
    delay_ms: float,
    underruns: int,
) -> str:
    if not enabled:
        return "Off · speaker echo cancellation is paused."
    if not active:
        return "Waiting for speaker reference audio."
    parts = [f"ERLE {erle_db:.1f} dB", f"delay {delay_ms:.1f} ms"]
    if underruns > 0:
        parts.append(f"{underruns} underruns")
    return "Active · " + " · ".join(parts)


def _format_df_evidence(
    voice_hold: bool,
    adaptive_ladder: bool,
    restores: int,
    tier: int,
    stepdowns: int,
) -> str:
    parts: list[str] = []
    if voice_hold:
        parts.append(f"Voice Hold: {restores} restores")
    else:
        parts.append("Voice Hold: off")
    if adaptive_ladder:
        parts.append(f"Ladder tier {tier} ({stepdowns} step-downs)")
    else:
        parts.append("Ladder: off")
    return " · ".join(parts)


def _format_vg_evidence(
    click_on: bool,
    pop_on: bool,
    speech_on: bool,
) -> str:
    active = []
    if click_on:
        active.append("Click ducking")
    if pop_on:
        active.append("Pop guard")
    if speech_on:
        active.append("Speech protection")
    if not active:
        return "All VoiceGuard guards are off."
    return "Active: " + ", ".join(active)


def _format_active_route_summary(
    transport: str,
    slot_label: str,
    aec_enabled: bool,
    aec_active: bool,
    aec_erle_db: float,
) -> str:
    parts: list[str] = []
    if transport == "direct_apo":
        if slot_label in _SLOT_ACTIVE_LABELS:
            parts.append(f"Direct APO · {slot_label}")
        else:
            parts.append("Direct APO")
    if aec_enabled:
        if aec_active and aec_erle_db > 0.0:
            parts.append(f"Echo cancel · {aec_erle_db:.1f} dB ERLE")
        else:
            parts.append("Echo cancel")
    return " · ".join(parts)


def _format_breaker_summary(tripped: bool, failures: int) -> str:
    if tripped:
        return f"Paused after {failures} rapid restarts."
    if failures > 0:
        word = "restart" if failures == 1 else "restarts"
        return f"Healthy ({failures} recent {word})."
    return "Healthy"


class V130ControlsState(QObject):
    """Reactive state and guarded command surface for v1.30 QML controls."""

    changed = Signal()
    _apoActionDone = Signal(bool, str)
    _verifyProgress = Signal(float, str)
    _verifyDone = Signal(object, str)

    def __init__(self, parent: QObject | None, window: Any) -> None:
        super().__init__(parent)
        self._window = window
        self._is_windows = bool(platform_text.IS_WINDOWS)

        # Transient action / self-test state (never persisted in config).
        self._apo_action_busy = False
        self._apo_action_message = ""
        self._apo_action_ok = True
        self._apo_raw_policy_pending = False
        self._apo_clear_raw_policy_on_ok = False
        self._app_rule_error = ""
        self._verify_busy = False
        self._verify_progress = 0.0
        self._verify_status_text = ""
        self._verify_passed = False
        self._verify_has_result = False
        self._verify_has_recording = False
        self._verify_summary = ""
        self._verify_details = ""
        self._verify_erle_text = ""
        self._verify_delay_text = ""

        # Current cached values.
        self._processing_transport = "virtual_cable"
        self._apo_endpoint_id = ""
        self._apo_disable_raw_bypass = False
        self._apo_available = self._is_windows
        self._apo_installed = False
        self._apo_alive = False
        self._apo_status_label = "Unloaded"
        self._apo_slot_label = "None"
        self._apo_fault_count = 0

        self._aec_enabled = False
        self._aec_suppression_mode = "moderate"
        self._aec_fixed_delay_ms = 0.0
        self._aec_reference_device = ""
        self._aec_active = False
        self._aec_erle_db = 0.0
        self._aec_delay_ms = 0.0
        self._aec_aux_underruns = 0

        self._df_voice_hold_enabled = False
        self._df_adaptive_ladder_enabled = False
        self._df_voice_hold_restores = 0
        self._df_adaptive_tier = 0
        self._df_adaptive_stepdowns = 0

        self._vg_click_ducking_enabled = False
        self._vg_pop_guard_enabled = False
        self._vg_speech_protection_enabled = False
        self._vg_click_max_attenuation_db = 12.0
        self._vg_pop_max_hpf_hz = 150.0
        self._vg_max_speech_attenuation_db = 15.0

        self._mic_volume_lock_enabled = False
        self._mic_volume_lock_percent = 80.0
        self._mic_volume_lock_active = False
        self._mic_volume_lock_error = ""
        self._mic_volume_lock_restores = 0
        self._auto_mute_on_screen_lock = False
        self._power_release_on_lock = True
        self._game_mode_pause_ui = True
        self._game_mode_active = False
        self._status_pill_enabled = False
        self._status_pill_corner = "top_right"
        self._app_preset_restore_on_exit = True
        self._app_preset_rules: list[dict[str, Any]] = []

        self._used_by_text = ""
        self._breaker_tripped = False
        self._breaker_failures = 0
        self._event_trace_summary = _DEFAULT_EVENT_TRACE_TEXT

        # Range proxies for AudioForge's native Fader.qml component.
        self._aec_delay_proxy = _RangeProxy(
            self,
            name="Fixed echo delay",
            tool_tip="Optional manual speaker-to-microphone delay in milliseconds (0 for automatic).",
            minimum=0.0,
            maximum=500.0,
            step=1.0,
            initial=self._aec_fixed_delay_ms,
            setter=self.setAecFixedDelayMs,
        )
        self._vg_click_proxy = _RangeProxy(
            self,
            name="Click ducking limit",
            tool_tip="Maximum attenuation in dB when softening keyboard or mouse clicks.",
            minimum=0.0,
            maximum=18.0,
            step=0.5,
            initial=self._vg_click_max_attenuation_db,
            setter=self.setVgClickMaxAttenuationDb,
        )
        self._vg_pop_proxy = _RangeProxy(
            self,
            name="Pop guard high-pass limit",
            tool_tip="Maximum temporary high-pass frequency in Hz when softening plosives.",
            minimum=80.0,
            maximum=220.0,
            step=5.0,
            initial=self._vg_pop_max_hpf_hz,
            setter=self.setVgPopMaxHpfHz,
        )
        self._vg_speech_proxy = _RangeProxy(
            self,
            name="Speech protection ceiling",
            tool_tip="Maximum suppression attenuation allowed on speech before blending dry signal back.",
            minimum=3.0,
            maximum=30.0,
            step=0.5,
            initial=self._vg_max_speech_attenuation_db,
            setter=self.setVgMaxSpeechAttenuationDb,
        )
        self._mic_lock_proxy = _RangeProxy(
            self,
            name="Microphone volume lock target",
            tool_tip="Target Windows capture endpoint level to restore when another app moves it.",
            minimum=1.0,
            maximum=100.0,
            step=1.0,
            initial=self._mic_volume_lock_percent,
            setter=self.setMicVolumeLockPercent,
            enabled=self._is_windows,
        )

        self._snapshot: tuple[Any, ...] | None = None
        self._apoActionDone.connect(self._on_apo_action_done)
        self._verifyProgress.connect(self._on_verify_progress)
        self._verifyDone.connect(self._on_verify_done)
        self.refresh()

    # -- Internal helpers -------------------------------------------------

    def _window_attr(self, name: str, default: Any = None) -> Any:
        win = self._window
        if win is None:
            return default
        if hasattr(win, "__dict__") and name in win.__dict__:
            return win.__dict__[name]
        return getattr(win, name, default)

    def _config(self) -> Any:
        return self._window_attr("config", None)

    def _telemetry(self) -> dict[str, Any]:
        raw = self._window_attr("_v130_telemetry", None)
        return raw if isinstance(raw, dict) else {}

    def _apo_transport(self) -> Any:
        return self._window_attr("apo_transport", None)

    def _verify_service(self) -> Any:
        return self._window_attr("verify_self_test", None)

    def _platform_services(self) -> Any:
        return self._window_attr("platform_services", None)

    def _call_window(self, method_name: str, *args: Any, **kwargs: Any) -> bool:
        fn = getattr(self._window, method_name, None)
        if not callable(fn):
            return False
        try:
            fn(*args, **kwargs)
            return True
        except Exception:
            _LOG.warning("Window call %s failed", method_name, exc_info=True)
            return False

    def _resolve_endpoint_id(self) -> str:
        configured = str(self._apo_endpoint_id or "").strip()
        if configured:
            return normalize_endpoint_guid(configured)
        cfg = self._config()
        cfg_endpoint = str(getattr(cfg, "apo_endpoint_id", "") or "").strip() if cfg is not None else ""
        if cfg_endpoint:
            return normalize_endpoint_guid(cfg_endpoint)
        input_choice = self._window_attr("input_choice", None)
        combo_fn = getattr(self._window, "_combo_device_identity", None)
        if input_choice is not None and callable(combo_fn):
            try:
                identity = combo_fn(input_choice)
                if identity is not None:
                    for attr in ("endpoint_id", "device_id", "id"):
                        val = str(getattr(identity, attr, "") or "").strip()
                        if val:
                            return normalize_endpoint_guid(val)
            except Exception:
                _LOG.debug("Could not resolve input endpoint id", exc_info=True)
        return ""

    def _resolve_playback_device_id(self) -> str | None:
        cfg = self._config()
        val = str(getattr(cfg, "preview_playback_device_id", "") or "").strip() if cfg is not None else ""
        return val or None

    def _read_snapshot(self) -> dict[str, Any]:
        cfg = self._config()
        tel = self._telemetry()
        apo = self._apo_transport()
        services = self._platform_services()

        apo_status = None
        if apo is not None and callable(getattr(apo, "read_status", None)):
            try:
                apo_status = apo.read_status()
            except Exception:
                _LOG.debug("apo_transport.read_status failed", exc_info=True)

        plat_snap = None
        if services is not None and callable(getattr(services, "status_snapshot", None)):
            try:
                plat_snap = services.status_snapshot()
            except Exception:
                _LOG.debug("platform_services.status_snapshot failed", exc_info=True)

        transport = str(getattr(cfg, "processing_transport", "virtual_cable") or "virtual_cable").strip().lower()
        if transport not in PROCESSING_TRANSPORTS:
            transport = "virtual_cable"

        aec_mode = str(getattr(cfg, "aec_suppression_mode", "moderate") or "moderate").strip().lower()
        if aec_mode not in AEC_SUPPRESSION_MODES:
            aec_mode = "moderate"

        pill_corner = str(getattr(cfg, "status_pill_corner", "top_right") or "top_right").strip().lower()
        if pill_corner not in STATUS_PILL_CORNERS:
            pill_corner = "top_right"

        apo_available = bool(
            tel.get(
                "apo_available",
                getattr(apo_status, "available_on_platform", self._is_windows),
            )
        )
        apo_installed = bool(tel.get("apo_installed", getattr(apo_status, "installed", False)))
        apo_alive = bool(tel.get("apo_alive", getattr(apo_status, "alive", False)))
        apo_status_label = str(
            tel.get("apo_status_label", tel.get("apo_status", getattr(apo_status, "status_label", "Unloaded")))
            or "Unloaded"
        )
        if apo_status_label.lower() == "unknown":
            apo_status_label = "Unloaded"
        apo_slot_label = str(
            tel.get("apo_slot_label", getattr(apo_status, "active_slot_label", "None")) or "None"
        )
        apo_fault_count = max(
            0, _safe_int(tel.get("apo_fault_count", getattr(apo_status, "fault_count", 0)), 0)
        )

        aec_active = bool(tel.get("aec_active", getattr(apo_status, "aec_active", False)))
        aec_erle_db = _safe_float(tel.get("aec_erle_db", getattr(apo_status, "aec_erle_db", 0.0)), 0.0)
        aec_delay_ms = max(
            0.0,
            _safe_float(tel.get("aec_delay_ms", getattr(apo_status, "aec_delay_ms", 0.0)), 0.0),
        )
        aec_aux_underruns = max(
            0,
            _safe_int(tel.get("aec_aux_underruns", getattr(apo_status, "aec_aux_underruns", 0)), 0),
        )

        df_voice_hold_restores = max(
            0,
            _safe_int(
                tel.get("df_voice_hold_restores", getattr(apo_status, "df_voice_hold_restores", 0)),
                0,
            ),
        )
        df_adaptive_tier = max(
            0,
            _safe_int(tel.get("df_adaptive_tier", getattr(apo_status, "df_adaptive_tier", 0)), 0),
        )
        df_adaptive_stepdowns = max(
            0,
            _safe_int(
                tel.get("df_adaptive_stepdowns", getattr(apo_status, "df_adaptive_stepdowns", 0)),
                0,
            ),
        )

        used_by_text = str(
            tel.get("used_by_text")
            or getattr(plat_snap, "used_by_text", "")
            or self._window_attr("_used_by_text", "")
            or ""
        ).strip()

        game_mode_active = bool(
            tel.get("game_mode_active", getattr(plat_snap, "game_mode_active", False))
        )
        vol_status: Any = None
        if services is not None and callable(getattr(services, "volume_lock_status", None)):
            try:
                vol_status = services.volume_lock_status()
            except Exception:
                _LOG.debug("platform_services.volume_lock_status failed", exc_info=True)

        if "mic_volume_lock_active" in tel:
            mic_volume_lock_active = bool(tel.get("mic_volume_lock_active"))
        elif isinstance(vol_status, dict) and "active" in vol_status:
            mic_volume_lock_active = bool(vol_status.get("active"))
        elif vol_status is not None and hasattr(vol_status, "active"):
            mic_volume_lock_active = bool(getattr(vol_status, "active"))
        else:
            mic_volume_lock_active = bool(getattr(plat_snap, "volume_lock_active", False))

        raw_lock_error: Any = ""
        if "mic_volume_lock_error" in tel:
            raw_lock_error = tel.get("mic_volume_lock_error")
        elif isinstance(vol_status, dict) and "error" in vol_status:
            raw_lock_error = vol_status.get("error")
        elif vol_status is not None and hasattr(vol_status, "error"):
            raw_lock_error = getattr(vol_status, "error")
        else:
            raw_lock_error = getattr(plat_snap, "volume_lock_error", "")
        mic_volume_lock_error = str(raw_lock_error or "").strip()

        mic_volume_lock_restores = max(
            0,
            _safe_int(
                tel.get(
                    "mic_volume_lock_restores",
                    getattr(plat_snap, "volume_lock_restores", 0),
                ),
                0,
            ),
        )
        breaker_tripped = bool(
            tel.get("breaker_tripped", getattr(plat_snap, "breaker_tripped", False))
        )
        breaker_failures = max(
            0,
            _safe_int(
                tel.get(
                    "breaker_failures_in_window",
                    getattr(plat_snap, "breaker_failures_in_window", 0),
                ),
                0,
            ),
        )

        event_trace_summary = ""
        if "event_trace_summary" in tel:
            event_trace_summary = str(tel.get("event_trace_summary") or "").strip()
        elif services is not None and callable(getattr(services, "export_event_trace_summary", None)):
            try:
                event_trace_summary = str(services.export_event_trace_summary() or "").strip()
            except Exception:
                _LOG.debug("platform_services.export_event_trace_summary failed", exc_info=True)
        if not event_trace_summary:
            event_trace_summary = _DEFAULT_EVENT_TRACE_TEXT

        return {
            "processing_transport": transport,
            "apo_endpoint_id": str(getattr(cfg, "apo_endpoint_id", "") or "") if cfg is not None else "",
            "apo_disable_raw_bypass": bool(getattr(cfg, "apo_disable_raw_bypass", False)),
            "apo_available": apo_available,
            "apo_installed": apo_installed,
            "apo_alive": apo_alive,
            "apo_status_label": apo_status_label,
            "apo_slot_label": apo_slot_label,
            "apo_fault_count": apo_fault_count,
            "aec_enabled": bool(getattr(cfg, "aec_enabled", False)),
            "aec_suppression_mode": aec_mode,
            "aec_fixed_delay_ms": max(0.0, min(500.0, _safe_float(getattr(cfg, "aec_fixed_delay_ms", 0.0), 0.0))),
            "aec_reference_device": str(getattr(cfg, "aec_reference_device", "") or ""),
            "aec_active": aec_active,
            "aec_erle_db": aec_erle_db,
            "aec_delay_ms": aec_delay_ms,
            "aec_aux_underruns": aec_aux_underruns,
            "df_voice_hold_enabled": bool(getattr(cfg, "df_voice_hold_enabled", False)),
            "df_adaptive_ladder_enabled": bool(getattr(cfg, "df_adaptive_ladder_enabled", False)),
            "df_voice_hold_restores": df_voice_hold_restores,
            "df_adaptive_tier": df_adaptive_tier,
            "df_adaptive_stepdowns": df_adaptive_stepdowns,
            "vg_click_ducking_enabled": bool(getattr(cfg, "vg_click_ducking_enabled", False)),
            "vg_pop_guard_enabled": bool(getattr(cfg, "vg_pop_guard_enabled", False)),
            "vg_speech_protection_enabled": bool(getattr(cfg, "vg_speech_protection_enabled", False)),
            "vg_click_max_attenuation_db": max(
                0.0, min(18.0, _safe_float(getattr(cfg, "vg_click_max_attenuation_db", 12.0), 12.0))
            ),
            "vg_pop_max_hpf_hz": max(
                80.0, min(220.0, _safe_float(getattr(cfg, "vg_pop_max_hpf_hz", 150.0), 150.0))
            ),
            "vg_max_speech_attenuation_db": max(
                3.0, min(30.0, _safe_float(getattr(cfg, "vg_max_speech_attenuation_db", 15.0), 15.0))
            ),
            "mic_volume_lock_enabled": bool(getattr(cfg, "mic_volume_lock_enabled", False)),
            "mic_volume_lock_percent": max(
                1.0, min(100.0, _safe_float(getattr(cfg, "mic_volume_lock_percent", 80.0), 80.0))
            ),
            "mic_volume_lock_active": mic_volume_lock_active,
            "mic_volume_lock_error": mic_volume_lock_error,
            "mic_volume_lock_restores": mic_volume_lock_restores,
            "auto_mute_on_screen_lock": bool(getattr(cfg, "auto_mute_on_screen_lock", False)),
            "power_release_on_lock": bool(getattr(cfg, "power_release_on_lock", True)),
            "game_mode_pause_ui": bool(getattr(cfg, "game_mode_pause_ui", True)),
            "game_mode_active": game_mode_active,
            "status_pill_enabled": bool(getattr(cfg, "status_pill_enabled", False)),
            "status_pill_corner": pill_corner,
            "app_preset_restore_on_exit": bool(getattr(cfg, "app_preset_restore_on_exit", True)),
            "app_preset_rules": _rules_from_config(cfg),
            "used_by_text": used_by_text,
            "breaker_tripped": breaker_tripped,
            "breaker_failures": breaker_failures,
            "event_trace_summary": event_trace_summary,
        }

    def _state_key(self, data: dict[str, Any]) -> tuple[Any, ...]:
        rules_key = tuple(
            (r["process_name"], r["preset_id"], r["priority"], r["enabled"])
            for r in data["app_preset_rules"]
        )
        return (
            data["processing_transport"],
            data["apo_endpoint_id"],
            data["apo_disable_raw_bypass"],
            data["apo_available"],
            data["apo_installed"],
            data["apo_alive"],
            data["apo_status_label"],
            data["apo_slot_label"],
            data["apo_fault_count"],
            data["aec_enabled"],
            data["aec_suppression_mode"],
            round(data["aec_fixed_delay_ms"], 1),
            data["aec_reference_device"],
            data["aec_active"],
            round(data["aec_erle_db"], 1),
            round(data["aec_delay_ms"], 1),
            data["aec_aux_underruns"],
            data["df_voice_hold_enabled"],
            data["df_adaptive_ladder_enabled"],
            data["df_voice_hold_restores"],
            data["df_adaptive_tier"],
            data["df_adaptive_stepdowns"],
            data["vg_click_ducking_enabled"],
            data["vg_pop_guard_enabled"],
            data["vg_speech_protection_enabled"],
            round(data["vg_click_max_attenuation_db"], 1),
            round(data["vg_pop_max_hpf_hz"], 1),
            round(data["vg_max_speech_attenuation_db"], 1),
            data["mic_volume_lock_enabled"],
            round(data["mic_volume_lock_percent"], 1),
            data["mic_volume_lock_active"],
            data["mic_volume_lock_error"],
            data["mic_volume_lock_restores"],
            data["auto_mute_on_screen_lock"],
            data["power_release_on_lock"],
            data["game_mode_pause_ui"],
            data["game_mode_active"],
            data["status_pill_enabled"],
            data["status_pill_corner"],
            data["app_preset_restore_on_exit"],
            rules_key,
            data["used_by_text"],
            data["breaker_tripped"],
            data["breaker_failures"],
            data["event_trace_summary"],
            self._apo_action_busy,
            self._apo_action_message,
            self._apo_action_ok,
            self._apo_raw_policy_pending,
            self._app_rule_error,
            self._verify_busy,
            round(self._verify_progress, 2),
            self._verify_status_text,
            self._verify_passed,
            self._verify_has_result,
            self._verify_has_recording,
            self._verify_summary,
            self._verify_details,
            self._verify_erle_text,
            self._verify_delay_text,
        )

    def _sync_proxies(self) -> None:
        self._aec_delay_proxy.sync(self._aec_fixed_delay_ms, enabled=True)
        self._vg_click_proxy.sync(self._vg_click_max_attenuation_db, enabled=True)
        self._vg_pop_proxy.sync(self._vg_pop_max_hpf_hz, enabled=True)
        self._vg_speech_proxy.sync(self._vg_max_speech_attenuation_db, enabled=True)
        self._mic_lock_proxy.sync(self._mic_volume_lock_percent, enabled=self._is_windows)

    @Slot()
    def refresh(self) -> None:
        data = self._read_snapshot()
        key = self._state_key(data)
        if key == self._snapshot:
            return
        self._snapshot = key
        for field_name, value in data.items():
            setattr(self, "_" + field_name, value)
        self._sync_proxies()
        self.changed.emit()

    # -- Properties -------------------------------------------------------

    isWindows = Property(bool, lambda self: self._is_windows, constant=True)

    processingTransport = Property(str, lambda self: self._processing_transport, notify=changed)
    apoEndpointId = Property(str, lambda self: self._apo_endpoint_id, notify=changed)
    apoDisableRawBypass = Property(bool, lambda self: self._apo_disable_raw_bypass, notify=changed)
    apoAvailable = Property(bool, lambda self: self._apo_available, notify=changed)
    apoInstalled = Property(bool, lambda self: self._apo_installed, notify=changed)
    apoAlive = Property(bool, lambda self: self._apo_alive, notify=changed)
    apoStatusLabel = Property(str, lambda self: self._apo_status_label, notify=changed)
    apoSlotLabel = Property(str, lambda self: self._apo_slot_label, notify=changed)
    apoFaultCount = Property(int, lambda self: self._apo_fault_count, notify=changed)
    apoActionBusy = Property(bool, lambda self: self._apo_action_busy, notify=changed)
    apoActionMessage = Property(str, lambda self: self._apo_action_message, notify=changed)
    apoActionOk = Property(bool, lambda self: self._apo_action_ok, notify=changed)
    apoRawPolicyPending = Property(bool, lambda self: self._apo_raw_policy_pending, notify=changed)
    apoRawPolicyHint = Property(
        str,
        lambda self: (
            "Pending — click Reinstall / Apply to update Windows RAW policy (requires admin)."
            if self._apo_raw_policy_pending
            else ""
        ),
        notify=changed,
    )
    apoEvidenceText = Property(
        str,
        lambda self: _format_apo_evidence(
            self._apo_status_label,
            self._apo_slot_label,
            self._apo_fault_count,
            self._apo_available,
        ),
        notify=changed,
    )

    verifyBusy = Property(bool, lambda self: self._verify_busy, notify=changed)
    verifyProgress = Property(float, lambda self: self._verify_progress, notify=changed)
    verifyStatusText = Property(str, lambda self: self._verify_status_text, notify=changed)
    verifyPassed = Property(bool, lambda self: self._verify_passed, notify=changed)
    verifyHasResult = Property(bool, lambda self: self._verify_has_result, notify=changed)
    verifyHasRecording = Property(bool, lambda self: self._verify_has_recording, notify=changed)
    verifySummary = Property(str, lambda self: self._verify_summary, notify=changed)
    verifyDetails = Property(str, lambda self: self._verify_details, notify=changed)
    verifyErleText = Property(str, lambda self: self._verify_erle_text, notify=changed)
    verifyDelayText = Property(str, lambda self: self._verify_delay_text, notify=changed)

    aecEnabled = Property(bool, lambda self: self._aec_enabled, notify=changed)
    aecSuppressionMode = Property(str, lambda self: self._aec_suppression_mode, notify=changed)
    aecFixedDelayMs = Property(float, lambda self: self._aec_fixed_delay_ms, notify=changed)
    aecReferenceDevice = Property(str, lambda self: self._aec_reference_device, notify=changed)
    aecActive = Property(bool, lambda self: self._aec_active, notify=changed)
    aecErleDb = Property(float, lambda self: self._aec_erle_db, notify=changed)
    aecDelayMs = Property(float, lambda self: self._aec_delay_ms, notify=changed)
    aecAuxUnderruns = Property(int, lambda self: self._aec_aux_underruns, notify=changed)
    aecEvidenceText = Property(
        str,
        lambda self: _format_aec_evidence(
            self._aec_enabled,
            self._aec_active,
            self._aec_erle_db,
            self._aec_delay_ms,
            self._aec_aux_underruns,
        ),
        notify=changed,
    )

    dfVoiceHoldEnabled = Property(bool, lambda self: self._df_voice_hold_enabled, notify=changed)
    dfAdaptiveLadderEnabled = Property(bool, lambda self: self._df_adaptive_ladder_enabled, notify=changed)
    dfVoiceHoldRestores = Property(int, lambda self: self._df_voice_hold_restores, notify=changed)
    dfAdaptiveTier = Property(int, lambda self: self._df_adaptive_tier, notify=changed)
    dfAdaptiveStepdowns = Property(int, lambda self: self._df_adaptive_stepdowns, notify=changed)
    dfEvidenceText = Property(
        str,
        lambda self: _format_df_evidence(
            self._df_voice_hold_enabled,
            self._df_adaptive_ladder_enabled,
            self._df_voice_hold_restores,
            self._df_adaptive_tier,
            self._df_adaptive_stepdowns,
        ),
        notify=changed,
    )

    vgClickDuckingEnabled = Property(bool, lambda self: self._vg_click_ducking_enabled, notify=changed)
    vgPopGuardEnabled = Property(bool, lambda self: self._vg_pop_guard_enabled, notify=changed)
    vgSpeechProtectionEnabled = Property(bool, lambda self: self._vg_speech_protection_enabled, notify=changed)
    vgClickMaxAttenuationDb = Property(float, lambda self: self._vg_click_max_attenuation_db, notify=changed)
    vgPopMaxHpfHz = Property(float, lambda self: self._vg_pop_max_hpf_hz, notify=changed)
    vgMaxSpeechAttenuationDb = Property(float, lambda self: self._vg_max_speech_attenuation_db, notify=changed)
    vgEvidenceText = Property(
        str,
        lambda self: _format_vg_evidence(
            self._vg_click_ducking_enabled,
            self._vg_pop_guard_enabled,
            self._vg_speech_protection_enabled,
        ),
        notify=changed,
    )

    micVolumeLockEnabled = Property(bool, lambda self: self._mic_volume_lock_enabled, notify=changed)
    micVolumeLockPercent = Property(float, lambda self: self._mic_volume_lock_percent, notify=changed)
    micVolumeLockActive = Property(bool, lambda self: self._mic_volume_lock_active, notify=changed)
    micVolumeLockError = Property(str, lambda self: self._mic_volume_lock_error, notify=changed)
    micVolumeLockRestores = Property(int, lambda self: self._mic_volume_lock_restores, notify=changed)
    autoMuteOnScreenLock = Property(bool, lambda self: self._auto_mute_on_screen_lock, notify=changed)
    powerReleaseOnLock = Property(bool, lambda self: self._power_release_on_lock, notify=changed)
    gameModePauseUi = Property(bool, lambda self: self._game_mode_pause_ui, notify=changed)
    gameModeActive = Property(bool, lambda self: self._game_mode_active, notify=changed)
    statusPillEnabled = Property(bool, lambda self: self._status_pill_enabled, notify=changed)
    statusPillCorner = Property(str, lambda self: self._status_pill_corner, notify=changed)
    appPresetRestoreOnExit = Property(bool, lambda self: self._app_preset_restore_on_exit, notify=changed)
    appPresetRules = Property(list, lambda self: [dict(r) for r in self._app_preset_rules], notify=changed)
    appRuleError = Property(str, lambda self: self._app_rule_error, notify=changed)

    usedByText = Property(str, lambda self: self._used_by_text, notify=changed)
    activeRouteSummary = Property(
        str,
        lambda self: _format_active_route_summary(
            self._processing_transport,
            self._apo_slot_label,
            self._aec_enabled,
            self._aec_active,
            self._aec_erle_db,
        ),
        notify=changed,
    )
    breakerTripped = Property(bool, lambda self: self._breaker_tripped, notify=changed)
    breakerSummary = Property(
        str,
        lambda self: _format_breaker_summary(self._breaker_tripped, self._breaker_failures),
        notify=changed,
    )
    eventTraceSummary = Property(str, lambda self: self._event_trace_summary, notify=changed)

    # Native Fader proxies
    aecFixedDelayProxy = Property(QObject, lambda self: self._aec_delay_proxy, constant=True)
    vgClickMaxProxy = Property(QObject, lambda self: self._vg_click_proxy, constant=True)
    vgPopMaxProxy = Property(QObject, lambda self: self._vg_pop_proxy, constant=True)
    vgMaxSpeechProxy = Property(QObject, lambda self: self._vg_speech_proxy, constant=True)
    micVolumeLockProxy = Property(QObject, lambda self: self._mic_lock_proxy, constant=True)

    # -- Transport & Direct APO slots -------------------------------------

    @Slot(str)
    def setProcessingTransport(self, transport: str) -> None:
        normalized = str(transport or "").strip().lower()
        if normalized not in PROCESSING_TRANSPORTS:
            return
        if normalized == "direct_apo" and not self._is_windows:
            return
        self._call_window("set_processing_transport", normalized)
        self.refresh()

    @Slot(bool)
    def setApoDisableRawBypass(self, enabled: bool) -> None:
        next_val = bool(enabled)
        changed = next_val != self._apo_disable_raw_bypass
        apo_in_use = (
            self._processing_transport == "direct_apo"
            or self._apo_installed
            or self._apo_alive
        )
        if changed and apo_in_use:
            self._apo_raw_policy_pending = True
            self._snapshot = None
        self._call_window(
            "set_processing_transport",
            self._processing_transport,
            apo_disable_raw_bypass=next_val,
        )
        self.refresh()

    def _run_apo_worker(
        self,
        busy_message: str,
        worker,
        *,
        clear_raw_policy_on_ok: bool = False,
    ) -> None:
        if self._apo_action_busy:
            return
        self._apo_action_busy = True
        self._apo_action_message = busy_message
        self._apo_action_ok = True
        self._apo_clear_raw_policy_on_ok = bool(clear_raw_policy_on_ok)
        self._snapshot = None
        self.refresh()

        def _task() -> None:
            try:
                result = worker()
                ok = bool(getattr(result, "ok", bool(result)))
                message = str(getattr(result, "message", "") or ("Done." if ok else "Action failed."))
            except Exception as exc:
                ok = False
                message = str(exc) or "Direct APO action failed."
            try:
                self._apoActionDone.emit(ok, message)
            except RuntimeError:
                pass

        threading.Thread(target=_task, name="audioforge-apo-action", daemon=True).start()

    @Slot(bool, str)
    def _on_apo_action_done(self, ok: bool, message: str) -> None:
        self._apo_action_busy = False
        self._apo_action_ok = bool(ok)
        self._apo_action_message = str(message or "")
        if self._apo_action_ok and self._apo_clear_raw_policy_on_ok:
            self._apo_raw_policy_pending = False
        self._apo_clear_raw_policy_on_ok = False
        self._snapshot = None
        self.refresh()

    @Slot()
    def installDirectApo(self) -> None:
        if not self._is_windows:
            self._on_apo_action_done(False, "Direct APO is only supported on Windows.")
            return
        apo = self._apo_transport()
        if apo is None or not callable(getattr(apo, "install_apo_elevated", None)):
            self._on_apo_action_done(False, "Direct APO controller is unavailable.")
            return
        endpoint_id = self._resolve_endpoint_id()
        if not endpoint_id:
            self._on_apo_action_done(False, "Select a microphone before installing Direct APO.")
            return
        aec = self._aec_enabled
        disable_raw = self._apo_disable_raw_bypass
        self._run_apo_worker(
            "Installing Direct APO (approve the Windows prompt)...",
            lambda: apo.install_apo_elevated(
                endpoint_id,
                slot="auto",
                aec=aec,
                disable_raw=disable_raw,
                verify=True,
            ),
            clear_raw_policy_on_ok=True,
        )

    @Slot()
    def uninstallDirectApo(self) -> None:
        if not self._is_windows:
            self._on_apo_action_done(False, "Direct APO is only supported on Windows.")
            return
        apo = self._apo_transport()
        if apo is None or not callable(getattr(apo, "uninstall_apo_elevated", None)):
            self._on_apo_action_done(False, "Direct APO controller is unavailable.")
            return
        endpoint_id = self._resolve_endpoint_id() or None
        self._run_apo_worker(
            "Uninstalling Direct APO (approve the Windows prompt)...",
            lambda: apo.uninstall_apo_elevated(endpoint_id),
            clear_raw_policy_on_ok=True,
        )

    @Slot()
    def reconcileDirectApo(self) -> None:
        if not self._is_windows:
            self._on_apo_action_done(False, "Direct APO is only supported on Windows.")
            return
        apo = self._apo_transport()
        if apo is None or not callable(getattr(apo, "reconcile_apo_elevated", None)):
            self._on_apo_action_done(False, "Direct APO controller is unavailable.")
            return
        self._run_apo_worker(
            "Reconciling Direct APO registration...",
            apo.reconcile_apo_elevated,
        )

    @Slot()
    def runApoCanary(self) -> None:
        if not self._is_windows:
            self._on_apo_action_done(False, "Direct APO is only supported on Windows.")
            return
        apo = self._apo_transport()
        if apo is None or not callable(getattr(apo, "run_canary_probe", None)):
            self._on_apo_action_done(False, "Direct APO controller is unavailable.")
            return
        endpoint_id = self._resolve_endpoint_id()
        if not endpoint_id:
            self._on_apo_action_done(False, "Select a microphone before verifying Direct APO.")
            return
        self._run_apo_worker(
            "Verifying Direct APO health...",
            lambda: apo.run_canary_probe(endpoint_id),
        )

    @Slot()
    def resetApoFaultLatch(self) -> None:
        apo = self._apo_transport()
        if apo is None or not callable(getattr(apo, "reset_fault_latch", None)):
            self._on_apo_action_done(False, "Direct APO controller is unavailable.")
            return
        try:
            ok = bool(apo.reset_fault_latch())
        except Exception as exc:
            self._on_apo_action_done(False, str(exc) or "Could not reset fault latch.")
            return
        message = "APO fault latch cleared." if ok else "Could not clear APO fault latch."
        self._on_apo_action_done(ok, message)

    # -- 2-second Verify Self-Test slots ----------------------------------

    def _run_verify_worker(self, start_label: str, worker) -> None:
        if self._verify_busy:
            return
        self._verify_busy = True
        self._verify_progress = 0.0
        self._verify_has_recording = False
        self._verify_status_text = start_label
        self._snapshot = None
        self.refresh()

        def _task() -> None:
            def _emit_progress(progress: float, label: str) -> None:
                try:
                    self._verifyProgress.emit(float(progress), str(label))
                except RuntimeError:
                    pass

            try:
                report = worker(_emit_progress)
                err = ""
            except Exception as exc:
                report = None
                err = str(exc) or "Self-test failed."
            try:
                self._verifyDone.emit(report, err)
            except RuntimeError:
                pass

        threading.Thread(target=_task, name="audioforge-verify-self-test", daemon=True).start()

    @Slot(float, str)
    def _on_verify_progress(self, progress: float, label: str) -> None:
        self._verify_progress = max(0.0, min(1.0, _safe_float(progress, 0.0)))
        self._verify_status_text = str(label or "")
        self._snapshot = None
        self.refresh()

    @Slot(object, str)
    def _on_verify_done(self, report: Any, error: str) -> None:
        self._verify_busy = False
        self._verify_progress = 1.0 if report is not None else 0.0
        if report is None:
            self._verify_has_result = True
            self._verify_passed = False
            self._verify_has_recording = False
            self._verify_status_text = "Failed"
            self._verify_summary = error or "Self-test could not complete."
            self._verify_details = ""
            self._verify_erle_text = ""
            self._verify_delay_text = ""
        else:
            self._verify_has_result = True
            self._verify_passed = bool(getattr(report, "passed", False))
            self._verify_status_text = "Passed" if self._verify_passed else "Needs attention"
            self._verify_summary = str(getattr(report, "summary", "") or "")
            raw_details = getattr(report, "details", ()) or ()
            self._verify_details = " ".join(str(item) for item in raw_details if item)
            recorded = getattr(report, "recorded_samples", ()) or ()
            self._verify_has_recording = len(recorded) > 0
            erle = _safe_float(getattr(report, "measured_erle_db", 0.0), 0.0)
            delay = _safe_float(getattr(report, "measured_delay_ms", 0.0), 0.0)
            mode = str(getattr(report, "mode", "") or "")
            if mode == "aec_probe" or erle > 0.0:
                self._verify_erle_text = f"ERLE {erle:.1f} dB"
                self._verify_delay_text = f"Delay {delay:.1f} ms" if delay > 0.0 else ""
            else:
                self._verify_erle_text = ""
                self._verify_delay_text = ""
        self._snapshot = None
        self.refresh()

    @Slot()
    def runApoVoiceCheck(self) -> None:
        service = self._verify_service()
        if service is None or not callable(getattr(service, "run_apo_voice_check", None)):
            self._on_verify_done(None, "Self-test service is unavailable.")
            return
        self._run_verify_worker(
            "Speak normally for 2 seconds...",
            lambda progress_cb: service.run_apo_voice_check(progress_cb=progress_cb),
        )

    @Slot()
    def runAecEchoProbe(self) -> None:
        service = self._verify_service()
        if service is None or not callable(getattr(service, "run_aec_echo_probe", None)):
            self._on_verify_done(None, "Self-test service is unavailable.")
            return
        playback_id = self._resolve_playback_device_id()
        self._run_verify_worker(
            "Playing echo probe (2 s)...",
            lambda progress_cb: service.run_aec_echo_probe(
                playback_device_id=playback_id,
                progress_cb=progress_cb,
            ),
        )

    @Slot()
    def playVerifyRecording(self) -> None:
        service = self._verify_service()
        if service is None or not callable(getattr(service, "play_last_recording", None)):
            return
        try:
            service.play_last_recording(playback_device_id=self._resolve_playback_device_id())
        except Exception:
            _LOG.warning("Could not play back verify recording", exc_info=True)

    @Slot()
    def stopVerifyPlayback(self) -> None:
        service = self._verify_service()
        if service is None or not callable(getattr(service, "stop_playback", None)):
            return
        try:
            service.stop_playback()
        except Exception:
            _LOG.debug("Could not stop verify playback", exc_info=True)

    # -- AEC3 slots -------------------------------------------------------

    @Slot(bool)
    def setAecEnabled(self, enabled: bool) -> None:
        self._call_window("set_aec_settings", enabled=bool(enabled))
        self.refresh()

    @Slot(str)
    def setAecSuppressionMode(self, mode: str) -> None:
        normalized = str(mode or "").strip().lower()
        if normalized not in AEC_SUPPRESSION_MODES:
            return
        self._call_window("set_aec_settings", suppression_mode=normalized)
        self.refresh()

    @Slot(float)
    def setAecFixedDelayMs(self, delay_ms: float) -> None:
        clamped = max(0.0, min(500.0, _safe_float(delay_ms, 0.0)))
        self._call_window("set_aec_settings", fixed_delay_ms=clamped)
        self.refresh()

    @Slot(str)
    def setAecReferenceDevice(self, device: str) -> None:
        self._call_window("set_aec_settings", reference_device=str(device or ""))
        self.refresh()

    # -- DeepFilter v1.30 slots -------------------------------------------

    @Slot(bool)
    def setDfVoiceHoldEnabled(self, enabled: bool) -> None:
        self._call_window("set_deepfilter_v130_settings", voice_hold_enabled=bool(enabled))
        self.refresh()

    @Slot(bool)
    def setDfAdaptiveLadderEnabled(self, enabled: bool) -> None:
        self._call_window("set_deepfilter_v130_settings", adaptive_ladder_enabled=bool(enabled))
        self.refresh()

    # -- VoiceGuard slots -------------------------------------------------

    @Slot(bool)
    def setVgClickDuckingEnabled(self, enabled: bool) -> None:
        self._call_window("set_voice_guard_settings", click_ducking_enabled=bool(enabled))
        self.refresh()

    @Slot(bool)
    def setVgPopGuardEnabled(self, enabled: bool) -> None:
        self._call_window("set_voice_guard_settings", pop_guard_enabled=bool(enabled))
        self.refresh()

    @Slot(bool)
    def setVgSpeechProtectionEnabled(self, enabled: bool) -> None:
        self._call_window("set_voice_guard_settings", speech_protection_enabled=bool(enabled))
        self.refresh()

    @Slot(float)
    def setVgClickMaxAttenuationDb(self, value: float) -> None:
        clamped = max(0.0, min(18.0, _safe_float(value, 12.0)))
        self._call_window("set_voice_guard_settings", click_max_attenuation_db=clamped)
        self.refresh()

    @Slot(float)
    def setVgPopMaxHpfHz(self, value: float) -> None:
        clamped = max(80.0, min(220.0, _safe_float(value, 150.0)))
        self._call_window("set_voice_guard_settings", pop_max_hpf_hz=clamped)
        self.refresh()

    @Slot(float)
    def setVgMaxSpeechAttenuationDb(self, value: float) -> None:
        clamped = max(3.0, min(30.0, _safe_float(value, 15.0)))
        self._call_window("set_voice_guard_settings", max_speech_attenuation_db=clamped)
        self.refresh()

    # -- Automation & desktop slots ---------------------------------------

    @Slot(bool)
    def setMicVolumeLockEnabled(self, enabled: bool) -> None:
        self._call_window("set_mic_volume_lock", enabled=bool(enabled))
        self.refresh()

    @Slot(float)
    def setMicVolumeLockPercent(self, percent: float) -> None:
        clamped = max(1.0, min(100.0, _safe_float(percent, 80.0)))
        self._call_window("set_mic_volume_lock", percent=clamped)
        self.refresh()

    @Slot(bool)
    def setAutoMuteOnScreenLock(self, enabled: bool) -> None:
        self._call_window("set_power_and_lock_settings", auto_mute_on_screen_lock=bool(enabled))
        self.refresh()

    @Slot(bool)
    def setPowerReleaseOnLock(self, enabled: bool) -> None:
        self._call_window("set_power_and_lock_settings", power_release_on_lock=bool(enabled))
        self.refresh()

    @Slot(bool)
    def setGameModePauseUi(self, enabled: bool) -> None:
        self._call_window("set_power_and_lock_settings", game_mode_pause_ui=bool(enabled))
        self.refresh()

    @Slot(bool)
    def setStatusPillEnabled(self, enabled: bool) -> None:
        self._call_window("set_status_pill_settings", enabled=bool(enabled))
        self.refresh()

    @Slot(str)
    def setStatusPillCorner(self, corner: str) -> None:
        normalized = str(corner or "").strip().lower()
        if normalized not in STATUS_PILL_CORNERS:
            return
        self._call_window("set_status_pill_settings", corner=normalized)
        self.refresh()

    @Slot(bool)
    def setAppPresetRestoreOnExit(self, enabled: bool) -> None:
        rules = _rule_objects_from_dicts(self._app_preset_rules)
        self._call_window("set_app_preset_rules", rules, restore_on_exit=bool(enabled))
        self.refresh()

    def _set_app_rule_error(self, message: str) -> None:
        self._app_rule_error = message
        self._snapshot = None
        self.refresh()

    @Slot(str, str, result=bool)
    @Slot(str, str, int, result=bool)
    def addAppPresetRule(self, process_name: str, preset_id: str, priority: int = 0) -> bool:
        raw_process = str(process_name or "")
        stripped_process = raw_process.strip()
        if not stripped_process:
            self._set_app_rule_error("Enter a process name such as discord.exe.")
            return False
        if (
            "\0" in stripped_process
            or "/" in stripped_process
            or "\\" in stripped_process
            or len(stripped_process) > 128
        ):
            self._set_app_rule_error(
                "Process name cannot include path separators or exceed 128 characters."
            )
            return False
        raw_preset = str(preset_id or "")
        stripped_preset = raw_preset.strip()
        if not stripped_preset:
            self._set_app_rule_error("Enter a preset identifier such as builtin:broadcast.")
            return False
        if "\0" in stripped_preset or len(stripped_preset) > 256:
            self._set_app_rule_error("Preset identifier is invalid or too long.")
            return False
        new_rule = AppPresetRule.from_value(
            {
                "process_name": raw_process,
                "preset_id": raw_preset,
                "priority": _safe_int(priority, 0),
                "enabled": True,
            }
        )
        if new_rule is None:
            self._set_app_rule_error(
                "Rule could not be added. Check the process name and preset identifier."
            )
            return False
        existing = _rule_objects_from_dicts(self._app_preset_rules)
        if any(rule.process_name == new_rule.process_name for rule in existing):
            self._set_app_rule_error(
                f"A rule for {new_rule.process_name} already exists."
            )
            return False
        if len(existing) >= _MAX_APP_PRESET_RULES:
            self._set_app_rule_error(
                f"Maximum of {_MAX_APP_PRESET_RULES} app preset rules reached."
            )
            return False
        existing.append(new_rule)
        self._app_rule_error = ""
        self._snapshot = None
        self._call_window(
            "set_app_preset_rules",
            existing,
            restore_on_exit=self._app_preset_restore_on_exit,
        )
        self.refresh()
        return True

    @Slot(int)
    def removeAppPresetRule(self, index: int) -> None:
        rules = _rule_objects_from_dicts(self._app_preset_rules)
        idx = _safe_int(index, -1)
        if idx < 0 or idx >= len(rules):
            return
        rules.pop(idx)
        self._app_rule_error = ""
        self._snapshot = None
        self._call_window(
            "set_app_preset_rules",
            rules,
            restore_on_exit=self._app_preset_restore_on_exit,
        )
        self.refresh()

    @Slot(int, bool)
    def toggleAppPresetRule(self, index: int, enabled: bool) -> None:
        rules = _rule_objects_from_dicts(self._app_preset_rules)
        idx = _safe_int(index, -1)
        if idx < 0 or idx >= len(rules):
            return
        current = rules[idx]
        rules[idx] = AppPresetRule(
            process_name=current.process_name,
            preset_id=current.preset_id,
            priority=current.priority,
            enabled=bool(enabled),
        )
        self._call_window(
            "set_app_preset_rules",
            rules,
            restore_on_exit=self._app_preset_restore_on_exit,
        )
        self.refresh()

    # -- Runtime breaker slot ---------------------------------------------

    @Slot()
    def resetRestartBreaker(self) -> None:
        services = self._platform_services()
        if services is not None and callable(getattr(services, "reset_restart_breaker", None)):
            try:
                services.reset_restart_breaker()
            except Exception:
                _LOG.warning("Could not reset restart circuit breaker", exc_info=True)
        tel = self._window_attr("_v130_telemetry", None)
        if isinstance(tel, dict):
            tel["breaker_tripped"] = False
            tel["breaker_failures_in_window"] = 0
        self.refresh()


__all__ = ["V130ControlsState"]
