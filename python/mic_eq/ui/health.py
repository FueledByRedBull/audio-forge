"""Health decisions: which chip says what, from a runtime snapshot and the live readings.

Nothing here touches Qt. All decision logic, event-window tracking, advice
generation, and formatting live in ``mic_eq_core``; this module provides the
typed dataclasses, engine-reading helper, and thin adapters.
"""

from __future__ import annotations

import math
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Protocol

from .. import mic_eq_core
from ..runtime_snapshot import RuntimeSnapshot
from .platform_text import SOUND_SETTINGS
from .shell_specs import (
    DROPPED_DIAGNOSTICS_TOOLTIP,
    LATENCY_LOWER_BOUND_NOTE,
    LATENCY_LOWER_BOUND_NOTE_NO_BUFFER,
    TEXT_SPECS,
)

# How far back the meter's peaks and clips count towards the Health lines.
HEALTH_PEAK_WINDOW_SECONDS = float(mic_eq_core.HEALTH_PEAK_WINDOW_SECONDS)
# The engine reports this age until a device has made its first callback.
NO_CALLBACK_YET = int(mic_eq_core.NO_CALLBACK_YET)
DEVICE_STARTUP_GRACE_SECONDS = float(mic_eq_core.DEVICE_STARTUP_GRACE_SECONDS)
NOISE_SELECTION_DROPPED_WARNING = str(mic_eq_core.NOISE_SELECTION_DROPPED_WARNING)
DEFAULT_GATE_RANGE_DB = float(mic_eq_core.DEFAULT_GATE_RANGE_DB)
DEFAULT_SAMPLE_RATE = int(mic_eq_core.DEFAULT_SAMPLE_RATE)
GATE_HOLD_SECONDS = float(mic_eq_core.GATE_HOLD_SECONDS)
GATE_HOLD_GRACE_SECONDS = float(mic_eq_core.GATE_HOLD_GRACE_SECONDS)


def gate_hold_attenuation_db(gate_range_db: float = DEFAULT_GATE_RANGE_DB) -> float:
    """Attenuation threshold above which the gate is considered holding the mic down."""
    return float(mic_eq_core.gate_hold_attenuation_db(float(gate_range_db)))


def _buffer_chip(pipeline_buf: int, sample_rate: int = DEFAULT_SAMPLE_RATE) -> Chip:
    text, state = mic_eq_core.health_buffer_chip(int(pipeline_buf), int(sample_rate))
    return Chip(text, state)


class RecentStreamHealth:
    """Keep a five-second warning window without changing cumulative evidence."""

    def __init__(self) -> None:
        self._core = mic_eq_core.RecentStreamHealth()

    @property
    def recent_events(self) -> frozenset[str]:
        return self._core.recent_events

    @property
    def _counts(self) -> dict[str, int]:
        return self._core._counts

    @property
    def _last_events(self) -> dict[str, float]:
        return self._core._last_events

    def observe(self, snapshot: RuntimeSnapshot, *, now: float | None = None) -> frozenset[str]:
        current = time.monotonic() if now is None else float(now)
        return self._core.observe_snapshot(snapshot, current)


def input_health_state(
    *,
    rms_db: float | None,
    peak_db: float | None = None,
    full_scale_samples: int = 0,
    phase_rescue_active: bool = False,
    cleanup_rumble_detected: bool = False,
    cleanup_hum_detected: bool = False,
    cleanup_mode: str = "off",
    crest_factor_db: float | None = None,
) -> tuple[str, str]:
    """Return compact input health text/state."""
    return mic_eq_core.input_health_state(
        rms_db=rms_db,
        peak_db=peak_db,
        full_scale_samples=int(full_scale_samples),
        phase_rescue_active=bool(phase_rescue_active),
        cleanup_rumble_detected=bool(cleanup_rumble_detected),
        cleanup_hum_detected=bool(cleanup_hum_detected),
        cleanup_mode=cleanup_mode,
        crest_factor_db=crest_factor_db,
    )


def output_health_state(
    *,
    rms_db: float | None,
    at_full_scale: bool = False,
    limiter_enabled: bool = True,
    peak_db: float | None = None,
    true_peak_delta: bool = False,
    true_peak_db: Any = None,
    true_peak_headroom_db: Any = None,
    short_term_lufs: Any = None,
    limiter_history_db: float = 0.0,
    true_peak_limiter_history_db: float = 0.0,
    muted: bool = False,
) -> tuple[str, str]:
    """Return compact output health text/state."""
    return mic_eq_core.output_health_state(
        rms_db=rms_db,
        at_full_scale=bool(at_full_scale),
        limiter_enabled=bool(limiter_enabled),
        peak_db=peak_db,
        true_peak_delta=bool(true_peak_delta),
        true_peak_db=true_peak_db,
        true_peak_headroom_db=true_peak_headroom_db,
        short_term_lufs=short_term_lufs,
        limiter_history_db=limiter_history_db,
        true_peak_limiter_history_db=true_peak_limiter_history_db,
        muted=bool(muted),
    )


def advice_for(chip_text: str) -> str:
    """Return plain-language advice for a warning chip, or an empty string."""
    return str(mic_eq_core.advice_for(chip_text, SOUND_SETTINGS))


@dataclass(frozen=True, slots=True)
class Chip:
    """One Health row: its text, its state (ok, info, warn, bad or idle) and its tooltip, if it sets one."""

    text: str
    state: str
    tip: str | None = None


@dataclass(frozen=True, slots=True)
class HealthReadings:
    """The live readings a diagnostics tick brings besides the runtime snapshot."""

    latency_ms: float
    dsp_time_ms: float
    input_buf: int
    rnnoise_buf: int
    input_rms_db: float | None = None
    output_rms_db: float | None = None
    input_callback_age_ms: int | None = None
    output_callback_age_ms: int | None = None
    input_peak_db: float | None = None
    input_full_scale_samples: int = 0
    output_peak_db: float | None = None
    output_at_full_scale: bool = False
    limiter_enabled: bool = True
    output_muted: bool = False
    recovery_pending: bool = False
    processing: bool = False
    sample_rate: int = DEFAULT_SAMPLE_RATE
    gate_range_db: float = DEFAULT_GATE_RANGE_DB


@dataclass(frozen=True, slots=True)
class HealthMemory:
    """What one tick hands the next: the counts it saw, when a device began waiting, what it announced."""

    output_underrun_total: int = 0
    input_phase_warning_count: int = 0
    output_true_peak_event_count: int = 0
    device_wait_since: float | None = None
    noise_drops_seen: int = 0
    backend_warning: str | None = None
    gate_hold_since: float | None = None
    gate_hold_loud_at: float | None = None


@dataclass(frozen=True, slots=True)
class HealthReport:
    """The chips one tick sets, keyed by their text-state name, and the status messages to show, in order."""

    chips: dict[str, Chip]
    messages: tuple[tuple[str, int], ...]
    memory: HealthMemory


def diagnostic_tokens(snapshot: RuntimeSnapshot, keys: Sequence[tuple[str, str]]) -> list[str]:
    """``LABEL:value`` for each key the engine sent a value for: Y/N, one decimal, or as sent."""
    return list(mic_eq_core.diagnostic_tokens(snapshot, list(keys)))


def runtime_health(
    snapshot: RuntimeSnapshot,
    readings: HealthReadings,
    *,
    recent_events: frozenset[str],
    memory: HealthMemory,
    now: float,
    gate_range_db: float | None = None,
    sample_rate: int | None = None,
) -> HealthReport:
    """The Health chips for one diagnostics tick."""
    result = mic_eq_core.runtime_health(
        snapshot,
        readings,
        recent_events,
        memory,
        float(now),
        gate_range_db=gate_range_db,
        sample_rate=sample_rate,
        latency_tip_base=TEXT_SPECS["latency_label"].tip,
        latency_lower_bound_note=LATENCY_LOWER_BOUND_NOTE,
        latency_lower_bound_note_no_buffer=LATENCY_LOWER_BOUND_NOTE_NO_BUFFER,
        dropped_tooltip_base=DROPPED_DIAGNOSTICS_TOOLTIP,
    )
    chips = {
        key: Chip(text, state, tip) for key, (text, state, tip) in result["chips"].items()
    }
    messages = tuple((str(text), int(timeout)) for text, timeout in result["messages"])
    out_memory = result["memory"]
    return HealthReport(
        chips=chips,
        messages=messages,
        memory=HealthMemory(
            output_underrun_total=int(out_memory["output_underrun_total"]),
            input_phase_warning_count=int(out_memory["input_phase_warning_count"]),
            output_true_peak_event_count=int(out_memory["output_true_peak_event_count"]),
            device_wait_since=out_memory["device_wait_since"],
            noise_drops_seen=int(out_memory["noise_drops_seen"]),
            backend_warning=out_memory["backend_warning"],
            gate_hold_since=out_memory["gate_hold_since"],
            gate_hold_loud_at=out_memory["gate_hold_loud_at"],
        ),
    )


def health_summary(rows: Sequence[Chip], *, mute_error: bool = False) -> Chip:
    """The summary chip for ``rows``, given in reporting order; its tip is the advice line."""
    text, state, advice = mic_eq_core.health_summary(
        [(row.text, row.state) for row in rows],
        mute_error=bool(mute_error),
        idle_advice=TEXT_SPECS["health_advice_label"].text,
        sound_settings=SOUND_SETTINGS,
    )
    return Chip(text, state, advice)


# The native getters the meters and Health read; an older extension module lacks them.
METER_GETTERS = (
    "take_input_peak_since_read",
    "take_output_pre_limiter_peak_since_read",
    "take_output_peak_since_read",
    "get_input_full_scale_count",
    "get_output_full_scale_count",
)


class PeakMeter(Protocol):
    """The held peaks and clips of a level meter, which the Health lines read."""

    def recent_peak_db(self, seconds: float) -> float | None: ...

    def full_scale_samples_within(self, seconds: float) -> int: ...

    def clipped_within(self, seconds: float) -> bool: ...


@dataclass(frozen=True, slots=True)
class HealthView:
    """What the Health page shows for one tick."""

    chips: Mapping[str, Chip]
    messages: tuple[tuple[str, int], ...] = ()
    advice: str | None = None
    reset: bool = False


READINGS_UNAVAILABLE = HealthView(
    chips=MappingProxyType({"health_summary_label": Chip("Health: readings unavailable", "warn")}),
    advice=(
        "AudioForge could not read the audio engine's status, so Health cannot be checked. "
        "Stop and start processing; if this keeps happening, restart AudioForge."
    ),
    reset=True,
)
_COUNTERS_UNREADABLE = HealthView(
    chips=MappingProxyType({"recovery_diag_label": Chip("Recovery: counters could not be read", "warn")}),
    reset=True,
)


@dataclass(slots=True)
class HealthMonitor:
    """Reads the engine once per diagnostics tick and judges it, carrying what the next tick compares against."""

    stream_health: RecentStreamHealth = field(default_factory=RecentStreamHealth)
    memory: HealthMemory = field(default_factory=HealthMemory)

    @staticmethod
    def read(
        processor: Any,
        input_meter: PeakMeter,
        output_meter: PeakMeter,
        *,
        limiter_enabled: bool,
        output_muted: bool,
        processing: bool,
        gate_range_db: float = DEFAULT_GATE_RANGE_DB,
        sample_rate: int | None = None,
    ) -> tuple[dict[str, Any], HealthReadings] | None:
        """The runtime diagnostics and live readings for one tick, or None when the engine cannot be read."""
        try:
            for name in METER_GETTERS:
                getattr(processor, name)
            diagnostics = processor.get_runtime_diagnostics()
            input_rms = processor.get_input_rms_db()
            output_rms = processor.get_output_rms_db()
            output_buf = processor.get_output_buffer_samples()
            latency_ms = processor.get_latency_ms()
            dsp_time_ms = processor.get_dsp_time_smoothed_ms()
            input_buf = processor.get_input_buffer_smoothed_samples()
            rnnoise_buf = processor.get_buffer_smoothed_samples()
            input_callback_age_ms = processor.get_input_callback_age_ms()
            output_callback_age_ms = processor.get_output_callback_age_ms()
            if not isinstance(diagnostics, dict) or not all(
                math.isfinite(value)
                for value in (
                    input_rms,
                    output_rms,
                    output_buf,
                    latency_ms,
                    dsp_time_ms,
                    input_buf,
                    rnnoise_buf,
                    input_callback_age_ms,
                    output_callback_age_ms,
                )
            ):
                return None
        except (AttributeError, OSError, RuntimeError, TypeError, ValueError, OverflowError):
            return None
        recovery_pending = False
        for name in ("is_recovering", "is_recovery_requested"):
            getter = getattr(processor, name, None)
            if callable(getter):
                try:
                    recovery_pending = recovery_pending or bool(getter())
                except (OSError, RuntimeError, TypeError, ValueError):
                    recovery_pending = True
        resolved_sample_rate = sample_rate
        if resolved_sample_rate is None:
            sr_getter = getattr(processor, "get_sample_rate", None)
            if callable(sr_getter):
                try:
                    raw_val = sr_getter()
                    if isinstance(raw_val, (int, float)) and not isinstance(raw_val, bool):
                        raw_sr = int(raw_val)
                        if raw_sr > 0:
                            resolved_sample_rate = raw_sr
                except (OSError, RuntimeError, TypeError, ValueError):
                    pass
        if not resolved_sample_rate or resolved_sample_rate <= 0:
            resolved_sample_rate = DEFAULT_SAMPLE_RATE
        return diagnostics, HealthReadings(
            latency_ms=latency_ms,
            dsp_time_ms=dsp_time_ms,
            input_buf=input_buf,
            rnnoise_buf=rnnoise_buf,
            input_rms_db=input_rms,
            output_rms_db=output_rms,
            input_callback_age_ms=input_callback_age_ms,
            output_callback_age_ms=output_callback_age_ms,
            input_peak_db=input_meter.recent_peak_db(HEALTH_PEAK_WINDOW_SECONDS),
            input_full_scale_samples=input_meter.full_scale_samples_within(HEALTH_PEAK_WINDOW_SECONDS),
            output_peak_db=output_meter.recent_peak_db(HEALTH_PEAK_WINDOW_SECONDS),
            output_at_full_scale=output_meter.clipped_within(HEALTH_PEAK_WINDOW_SECONDS),
            limiter_enabled=limiter_enabled,
            output_muted=output_muted,
            recovery_pending=recovery_pending,
            processing=processing,
            sample_rate=int(resolved_sample_rate),
            gate_range_db=float(gate_range_db),
        )

    def judge(self, diagnostics: dict[str, Any], readings: HealthReadings, *, now: float) -> HealthView:
        """The Health view for one tick; ``now`` is its monotonic time."""
        snapshot = RuntimeSnapshot.parse(diagnostics)
        try:
            recent_events = self.stream_health.observe(snapshot, now=now)
        except ValueError:
            return _COUNTERS_UNREADABLE
        report = runtime_health(snapshot, readings, recent_events=recent_events, memory=self.memory, now=now)
        self.memory = report.memory
        return HealthView(chips=report.chips, messages=report.messages)
