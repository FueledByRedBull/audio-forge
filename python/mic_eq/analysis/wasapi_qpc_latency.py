"""Built-in Windows WASAPI QPC live route latency meter.

Thin Python wrapper around the native implementation in ``mic_eq_core``
(``rust-core/src/analysis/qpc_latency.rs``).

Captures the selected microphone (Stream A) and the live AudioForge output
(Stream B) simultaneously on the shared Windows QPC clock while AudioForge
runs unmuted. No physical loopback cable or speaker playback is required:

- When the output endpoint is a virtual cable with a paired active capture
  endpoint (such as VB-Audio Virtual Cable or VoiceMeeter), Stream B captures
  that paired endpoint directly so the measured delay includes the virtual
  cable's own buffer.
- Otherwise, Stream B captures the render endpoint in WASAPI loopback mode,
  measuring microphone -> AudioForge -> Windows shared-mode mix point.

The signal analysis functions (:class:`QpcStream`,
:func:`find_paired_virtual_cable_capture_endpoint`,
:func:`analyze_qpc_streams`, :func:`qpc_analysis_to_result`) work on every
platform for unit testing.
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Mapping, Sequence
from array import array
from dataclasses import dataclass
from typing import Any

from ..array_utils import FloatBuffer, FloatInput, as_f32_array, as_f64_array, as_i64_array
from ..mic_eq_core import (
    QPC_DEFAULT_DURATION_S as DEFAULT_DURATION_S,
    QPC_DEFAULT_MAX_DELAY_MS as DEFAULT_MAX_DELAY_MS,
    QPC_DEFAULT_MIN_DELAY_MS as DEFAULT_MIN_DELAY_MS,
    QPC_DEFAULT_MIN_GAP_MS as DEFAULT_MIN_GAP_MS,
    QPC_DEFAULT_MIN_LEVEL_DBFS as DEFAULT_MIN_LEVEL_DBFS,
    QPC_DEFAULT_MIN_NCC as DEFAULT_MIN_NCC,
    QPC_DEFAULT_THRESHOLD_DB as DEFAULT_THRESHOLD_DB,
    QPC_DEFAULT_WINDOW_MS as DEFAULT_WINDOW_MS,
    QPC_DEVICE_IN_USE_MESSAGE as DEVICE_IN_USE_MESSAGE,
    QPC_INSUFFICIENT_EVENTS_MESSAGE as INSUFFICIENT_EVENTS_MESSAGE,
    QPC_MIN_ACCEPTED_EVENTS as MIN_ACCEPTED_EVENTS,
    QPC_RAW_MODE_ACCEPTED as RAW_MODE_ACCEPTED,
    QPC_RAW_MODE_FAILED as RAW_MODE_FAILED,
    QPC_RAW_MODE_INTERFACE_UNAVAILABLE as RAW_MODE_INTERFACE_UNAVAILABLE,
    QPC_RAW_MODE_NOT_REQUESTED as RAW_MODE_NOT_REQUESTED,
    QPC_RAW_MODE_REJECTED_FALLBACK as RAW_MODE_REJECTED_FALLBACK,
    qpc_analysis_to_result_dict as _native_analysis_to_result_dict,
    qpc_analyze_streams as _native_analyze_streams,
    qpc_detect_onset_events as _native_detect_onset_events,
    qpc_envelope as _native_envelope,
    qpc_find_paired_virtual_cable_capture_endpoint as _native_find_paired_capture,
    qpc_format_com_error as _native_format_com_error,
    qpc_measure_live_route as _native_measure_live_route,
    qpc_normalized_xcorr as _native_normalized_xcorr,
    qpc_stream_index_at as _native_stream_index_at,
    qpc_stream_time_at as _native_stream_time_at,
)
from .latency_calibration import LatencyCalibrationResult


def find_paired_virtual_cable_capture_endpoint(
    output_name: str,
    capture_endpoints: Sequence[Mapping[str, Any]],
) -> dict[str, Any] | None:
    """Return the active capture endpoint paired with a virtual cable render endpoint.

    Returns ``None`` for physical devices (speakers, headphones) or when no
    matching capture endpoint is currently active.
    """
    return _native_find_paired_capture(output_name, capture_endpoints)


@dataclass(init=False)
class QpcStream:
    """Mono float32 audio paired with a per-packet QPC timestamp table (seconds)."""

    label: str
    rate: int
    samples: array[float]
    pkt_index: array[int]
    pkt_time: array[float]

    def __init__(
        self,
        label: str,
        rate: int,
        samples: FloatInput,
        pkt_index: FloatInput,
        pkt_time: FloatInput,
    ) -> None:
        self.label = label
        self.rate = rate
        self.samples = as_f32_array(samples)
        self.pkt_index = as_i64_array(pkt_index)
        self.pkt_time = as_f64_array(pkt_time)
        self.__post_init__()

    def __post_init__(self) -> None:
        self.samples = as_f32_array(self.samples)
        self.pkt_index = as_i64_array(self.pkt_index)
        self.pkt_time = as_f64_array(self.pkt_time)
        if self.rate <= 0:
            raise ValueError("QpcStream rate must be positive")
        if len(self.pkt_index) == 0 or len(self.pkt_index) != len(self.pkt_time):
            raise ValueError("QpcStream packet tables must be non-empty and aligned")

    def time_at(self, index: int) -> float:
        return float(_native_stream_time_at(self.rate, self.pkt_index, self.pkt_time, index))

    def index_at(self, t_sec: float) -> int:
        return int(_native_stream_index_at(self.rate, self.pkt_index, self.pkt_time, t_sec))

    def t_start(self) -> float:
        return self.time_at(0)

    def t_end(self) -> float:
        if len(self.samples) == 0:
            return self.t_start()
        return self.time_at(len(self.samples) - 1)


def detect_onset_events(
    samples: Any,
    rate: int,
    threshold_db: float = DEFAULT_THRESHOLD_DB,
    min_level_dbfs: float = DEFAULT_MIN_LEVEL_DBFS,
    min_gap_ms: float = DEFAULT_MIN_GAP_MS,
) -> list[int]:
    """Return sample indices of 1 ms blocks where RMS rises through the threshold."""
    return list(
        _native_detect_onset_events(
            samples,
            rate,
            threshold_db,
            min_level_dbfs,
            min_gap_ms,
        )
    )


def envelope(samples: Any, rate: int) -> FloatBuffer:
    """Compute a zero-mean rectified envelope smoothed over 2 ms."""
    return _native_envelope(samples, rate)


def normalized_xcorr(template: Any, region: Any) -> FloatBuffer:
    """Sliding-window Pearson normalized cross-correlation of ``template`` over ``region``."""
    return _native_normalized_xcorr(template, region)


def analyze_qpc_streams(
    stream_a: QpcStream,
    stream_b: QpcStream,
    *,
    min_delay_ms: float = DEFAULT_MIN_DELAY_MS,
    max_delay_ms: float = DEFAULT_MAX_DELAY_MS,
    window_ms: float = DEFAULT_WINDOW_MS,
    threshold_db: float = DEFAULT_THRESHOLD_DB,
    min_level_dbfs: float = DEFAULT_MIN_LEVEL_DBFS,
    min_gap_ms: float = DEFAULT_MIN_GAP_MS,
    min_ncc: float = DEFAULT_MIN_NCC,
    min_events: int = MIN_ACCEPTED_EVENTS,
    route_kind: str = "live_qpc_loopback",
) -> dict[str, Any]:
    """Match onset events from ``stream_a`` in ``stream_b`` using envelope NCC.

    Returns a dictionary containing ``success``, ``total_latency_ms``,
    ``agreement_ms`` (MAD), composite ``confidence``, ``ambiguity_score``,
    ``repetition_count``, per-event diagnostics, ``route_kind``, and ``message``.
    """
    return _native_analyze_streams(
        stream_a.label,
        stream_a.rate,
        stream_a.samples,
        stream_a.pkt_index,
        stream_a.pkt_time,
        stream_b.label,
        stream_b.rate,
        stream_b.samples,
        stream_b.pkt_index,
        stream_b.pkt_time,
        min_delay_ms=min_delay_ms,
        max_delay_ms=max_delay_ms,
        window_ms=window_ms,
        threshold_db=threshold_db,
        min_level_dbfs=min_level_dbfs,
        min_gap_ms=min_gap_ms,
        min_ncc=min_ncc,
        min_events=min_events,
        route_kind=route_kind,
    )


def qpc_analysis_to_result(
    analysis: Mapping[str, Any],
    engine_latency_ms: float = 0.0,
    *,
    route_kind: str | None = None,
) -> LatencyCalibrationResult:
    """Convert :func:`analyze_qpc_streams` output to :class:`LatencyCalibrationResult`.

    Because QPC live-route measurement spans the full path from microphone input
    through AudioForge to the output tap, ``route_latency_ms`` and
    ``applied_compensation_ms`` hold ``max(0.0, total_latency_ms - engine_latency_ms)``
    so that ``engine_latency_ms + route_latency_ms`` equals the measured total
    whenever ``total_latency_ms >= engine_latency_ms``.
    """
    return LatencyCalibrationResult(
        **_native_analysis_to_result_dict(
            analysis,
            engine_latency_ms=engine_latency_ms,
            route_kind=route_kind,
        )
    )


def measure_live_route_qpc(
    *,
    input_endpoint_id: str | None = None,
    input_name: str | None = None,
    output_endpoint_id: str | None = None,
    output_name: str | None = None,
    duration_s: float = DEFAULT_DURATION_S,
    min_delay_ms: float = DEFAULT_MIN_DELAY_MS,
    max_delay_ms: float = DEFAULT_MAX_DELAY_MS,
    engine_latency_ms: float = 0.0,
    sample_engine_latency: Callable[[], float] | None = None,
    cancel_event: threading.Event | None = None,
    on_progress: Callable[[float], None] | None = None,
    on_level_db: Callable[[float], None] | None = None,
) -> tuple[dict[str, Any], LatencyCalibrationResult]:
    """Capture live mic and output on Windows QPC clocks and measure route delay.

    Returns ``(analysis_dict, LatencyCalibrationResult)``. Raises ``RuntimeError``
    when called on a non-Windows platform, and ``OSError`` if an endpoint cannot
    be opened or no audio packets arrive.
    """
    analysis, fields = _native_measure_live_route(
        input_endpoint_id=input_endpoint_id,
        input_name=input_name,
        output_endpoint_id=output_endpoint_id,
        output_name=output_name,
        duration_s=duration_s,
        min_delay_ms=min_delay_ms,
        max_delay_ms=max_delay_ms,
        engine_latency_ms=engine_latency_ms,
        sample_engine_latency=sample_engine_latency,
        cancel_event=cancel_event,
        on_progress=on_progress,
        on_level_db=on_level_db,
    )
    return analysis, LatencyCalibrationResult(**fields)


def _format_com_error(what: str, hr: int) -> str:
    return _native_format_com_error(what, hr)


__all__ = [
    "DEFAULT_DURATION_S",
    "DEFAULT_MAX_DELAY_MS",
    "DEFAULT_MIN_DELAY_MS",
    "DEVICE_IN_USE_MESSAGE",
    "INSUFFICIENT_EVENTS_MESSAGE",
    "RAW_MODE_ACCEPTED",
    "RAW_MODE_FAILED",
    "RAW_MODE_INTERFACE_UNAVAILABLE",
    "RAW_MODE_NOT_REQUESTED",
    "RAW_MODE_REJECTED_FALLBACK",
    "QpcStream",
    "analyze_qpc_streams",
    "detect_onset_events",
    "envelope",
    "find_paired_virtual_cable_capture_endpoint",
    "measure_live_route_qpc",
    "normalized_xcorr",
    "qpc_analysis_to_result",
]
