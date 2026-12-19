"""Built-in Windows WASAPI QPC live route latency meter.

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
:func:`analyze_qpc_streams`, :func:`qpc_analysis_to_result`) are pure NumPy
and work on every platform for unit testing.
"""

from __future__ import annotations

import ctypes
import math
import re
import statistics
import sys
import threading
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from .latency_calibration import LatencyCalibrationResult

DEFAULT_DURATION_S = 7.0
DEFAULT_MIN_DELAY_MS = 5.0
DEFAULT_MAX_DELAY_MS = 500.0
DEFAULT_WINDOW_MS = 40.0
DEFAULT_THRESHOLD_DB = 15.0
DEFAULT_MIN_LEVEL_DBFS = -50.0
DEFAULT_MIN_GAP_MS = 300.0
DEFAULT_MIN_NCC = 0.5
MIN_ACCEPTED_EVENTS = 2

INSUFFICIENT_EVENTS_MESSAGE = (
    "Not enough clear claps or spoken words were heard. "
    "Clap or say short words 4-5 times."
)
DEVICE_IN_USE_MESSAGE = (
    "The microphone or output device is currently held in Exclusive mode by "
    "another application (such as Windows Sound Settings). Close that app and try again."
)


# --- Virtual cable pairing ------------------------------------------------

_NORMALIZE_WS = re.compile(r"\s+")
_PAREN_SUFFIX = re.compile(r"\(([^)]*)\)")


def _norm(text: str) -> str:
    return _NORMALIZE_WS.sub(" ", text.strip().casefold())


def _split_device_and_driver(name: str) -> tuple[str, str]:
    match = _PAREN_SUFFIX.search(name)
    if match:
        base = name[: match.start()].strip()
        suffix = match.group(1).strip()
        return _norm(base), _norm(suffix)
    return _norm(name), ""


def _candidate_capture_bases(output_base: str) -> list[str]:
    """Return ordered capture endpoint base names paired with ``output_base``."""
    candidates: list[str] = []

    def add(value: str) -> None:
        normalized = _norm(value)
        if normalized and normalized not in candidates:
            candidates.append(normalized)

    # VB-Audio Virtual Cable: "cable input", "cable in 16ch", "cable-a input", etc.
    if output_base.startswith("cable"):
        if " input" in output_base:
            add(output_base.replace(" input", " output", 1))
        if re.search(r"\bin\b", output_base):
            add(re.sub(r"\bin\b", "out", output_base, count=1))
            add(re.sub(r"\bin\b.*$", "output", output_base, count=1))
        if output_base.startswith("cable-"):
            prefix = output_base.split(" ", 1)[0]
            add(f"{prefix} output")
        else:
            add("cable output")
    # VoiceMeeter: "voicemeeter input", "voicemeeter aux input", "voicemeeter vaio3 input", etc.
    elif "voicemeeter" in output_base and " input" in output_base:
        add(output_base.replace(" input", " output", 1))

    return candidates


def find_paired_virtual_cable_capture_endpoint(
    output_name: str,
    capture_endpoints: Sequence[Mapping[str, Any]],
) -> dict[str, Any] | None:
    """Return the active capture endpoint paired with a virtual cable render endpoint.

    Returns ``None`` for physical devices (speakers, headphones) or when no
    matching capture endpoint is currently active.
    """
    if not output_name or not capture_endpoints:
        return None
    out_base, out_suffix = _split_device_and_driver(output_name)
    if not out_base:
        return None
    is_known_virtual = out_base.startswith("cable") or "voicemeeter" in out_base
    if not is_known_virtual:
        return None

    candidate_bases = _candidate_capture_bases(out_base)
    if not candidate_bases:
        return None

    indexed: list[tuple[str, str, Mapping[str, Any]]] = []
    for ep in capture_endpoints:
        name = str(ep.get("name", "") or "")
        if not name:
            continue
        cap_base, cap_suffix = _split_device_and_driver(name)
        indexed.append((cap_base, cap_suffix, ep))

    # First pass: exact base + matching driver suffix (handles multiple VB-Cable instances).
    if out_suffix:
        for cand in candidate_bases:
            for cap_base, cap_suffix, ep in indexed:
                if cap_base == cand and cap_suffix == out_suffix:
                    return dict(ep)

    # Second pass: exact base match regardless of suffix formatting.
    for cand in candidate_bases:
        for cap_base, _cap_suffix, ep in indexed:
            if cap_base == cand:
                return dict(ep)

    return None


# --- Pure-math stream representation & analysis ---------------------------


@dataclass
class QpcStream:
    """Mono float32 audio paired with a per-packet QPC timestamp table (seconds)."""

    label: str
    rate: int
    samples: np.ndarray
    pkt_index: np.ndarray
    pkt_time: np.ndarray

    def __post_init__(self) -> None:
        self.samples = np.asarray(self.samples, dtype=np.float32).reshape(-1)
        self.pkt_index = np.asarray(self.pkt_index, dtype=np.int64).reshape(-1)
        self.pkt_time = np.asarray(self.pkt_time, dtype=np.float64).reshape(-1)
        if self.rate <= 0:
            raise ValueError("QpcStream rate must be positive")
        if len(self.pkt_index) == 0 or len(self.pkt_index) != len(self.pkt_time):
            raise ValueError("QpcStream packet tables must be non-empty and aligned")

    def time_at(self, index: int) -> float:
        k = max(int(np.searchsorted(self.pkt_index, index, side="right")) - 1, 0)
        return float(self.pkt_time[k] + (index - int(self.pkt_index[k])) / self.rate)

    def index_at(self, t_sec: float) -> int:
        k = max(int(np.searchsorted(self.pkt_time, t_sec, side="right")) - 1, 0)
        return int(int(self.pkt_index[k]) + round((t_sec - float(self.pkt_time[k])) * self.rate))

    def t_start(self) -> float:
        return self.time_at(0)

    def t_end(self) -> float:
        if len(self.samples) == 0:
            return self.t_start()
        return self.time_at(len(self.samples) - 1)


def detect_onset_events(
    samples: np.ndarray,
    rate: int,
    threshold_db: float = DEFAULT_THRESHOLD_DB,
    min_level_dbfs: float = DEFAULT_MIN_LEVEL_DBFS,
    min_gap_ms: float = DEFAULT_MIN_GAP_MS,
) -> list[int]:
    """Return sample indices of 1 ms blocks where RMS rises through the threshold."""
    hop = max(1, int(rate) // 1000)
    blocks = len(samples) // hop
    if blocks < 3:
        return []
    frames = samples[: blocks * hop].astype(np.float64, copy=False).reshape(blocks, hop)
    env = np.sqrt(np.mean(frames * frames, axis=1))
    threshold = max(
        float(np.median(env)) * (10.0 ** (threshold_db / 20.0)),
        10.0 ** (min_level_dbfs / 20.0),
    )
    above = env >= threshold
    rising = np.flatnonzero(above[1:] & ~above[:-1]) + 1
    gap = max(1, int(min_gap_ms))
    kept: list[int] = []
    for block_idx in rising:
        idx = int(block_idx)
        if not kept or idx - kept[-1] >= gap:
            kept.append(idx)
    return [block_idx * hop for block_idx in kept]


def _resample_linear(segment: np.ndarray, rate: int, target_rate: int) -> np.ndarray:
    seg = segment.astype(np.float64, copy=False)
    if rate == target_rate:
        return seg
    n_out = max(1, int(round(len(seg) * target_rate / rate)))
    return np.interp(
        np.arange(n_out, dtype=np.float64) * (rate / target_rate),
        np.arange(len(seg), dtype=np.float64),
        seg,
    )


def envelope(samples: np.ndarray, rate: int) -> np.ndarray:
    """Compute a zero-mean rectified envelope smoothed over 2 ms."""
    width = max(1, int(0.002 * rate))
    kernel = np.ones(width, dtype=np.float64) / float(width)
    smooth = np.convolve(np.abs(samples.astype(np.float64, copy=False)), kernel, mode="same")
    return smooth - np.mean(smooth)


def normalized_xcorr(template: np.ndarray, region: np.ndarray) -> np.ndarray:
    """Sliding-window Pearson normalized cross-correlation of ``template`` over ``region``."""
    n = len(template)
    m = len(region)
    if n <= 0 or m <= n:
        return np.zeros(0, dtype=np.float64)
    tpl = template - float(np.mean(template))
    tpl_energy = float(np.sum(tpl * tpl))
    if tpl_energy <= 1e-30:
        return np.zeros(m - n + 1, dtype=np.float64)
    reg = region.astype(np.float64, copy=False)
    size = 1 << (n + m).bit_length()
    full = np.fft.irfft(np.fft.rfft(tpl[::-1], size) * np.fft.rfft(reg, size), size)
    corr = full[n - 1 : m]
    csum1 = np.concatenate(([0.0], np.cumsum(reg)))
    csum2 = np.concatenate(([0.0], np.cumsum(reg * reg)))
    win_sum = csum1[n : m + 1] - csum1[: m - n + 1]
    win_sum_sq = csum2[n : m + 1] - csum2[: m - n + 1]
    energy = win_sum_sq - (win_sum * win_sum) / float(n)
    denom = np.sqrt(np.maximum(energy, 1e-30) * tpl_energy)
    out = corr / denom
    # Suppress degenerate near-constant windows where rounding could spike NCC.
    out = np.where(energy > 1e-18, out, 0.0)
    return out


def _failure_analysis(
    *,
    route_kind: str,
    message: str,
    events: list[dict[str, Any]],
) -> dict[str, Any]:
    return {
        "success": False,
        "total_latency_ms": 0.0,
        "agreement_ms": 0.0,
        "confidence": 0.0,
        "ambiguity_score": 0.0,
        "repetition_count": 0,
        "events_found": len(events),
        "events": events,
        "route_kind": route_kind,
        "message": message,
    }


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
    if len(stream_a.samples) == 0 or len(stream_b.samples) == 0:
        return _failure_analysis(
            route_kind=route_kind,
            message=INSUFFICIENT_EVENTS_MESSAGE,
            events=[],
        )

    fs = max(stream_a.rate, stream_b.rate)
    win_a = max(4, int(window_ms / 1e3 * stream_a.rate))
    pre_a = int(0.005 * stream_a.rate)
    b_start = stream_b.t_start()
    b_end = stream_b.t_end()
    t_ref = min(stream_a.t_start(), b_start)

    onsets = detect_onset_events(
        stream_a.samples,
        stream_a.rate,
        threshold_db=threshold_db,
        min_level_dbfs=min_level_dbfs,
        min_gap_ms=min_gap_ms,
    )
    events: list[dict[str, Any]] = []
    for n, onset in enumerate(onsets):
        a0 = max(0, onset - pre_a)
        a1 = a0 + win_a
        ev: dict[str, Any] = {"index": n, "accepted": False, "reject_reason": None}
        events.append(ev)
        if a1 > len(stream_a.samples):
            ev["reject_reason"] = "event window runs past end of stream A"
            continue

        ta0 = stream_a.time_at(a0)
        ev["a_time_s"] = ta0 - t_ref
        lo = ta0 + min_delay_ms / 1e3
        hi = ta0 + max_delay_ms / 1e3 + window_ms / 1e3
        if lo < b_start or hi > b_end:
            ev["reject_reason"] = "search window not covered by stream B"
            continue

        b0 = max(0, stream_b.index_at(lo))
        b1 = min(len(stream_b.samples), stream_b.index_at(hi))
        template = envelope(_resample_linear(stream_a.samples[a0:a1], stream_a.rate, fs), fs)
        region = envelope(_resample_linear(stream_b.samples[b0:b1], stream_b.rate, fs), fs)
        if len(region) <= len(template):
            ev["reject_reason"] = "search window shorter than template"
            continue
        if float(np.sum(template * template)) < 1e-18:
            ev["reject_reason"] = "template envelope is flat"
            continue

        corr = normalized_xcorr(template, region)
        if corr.size == 0 or not np.all(np.isfinite(corr)):
            ev["reject_reason"] = "correlation failed"
            continue

        peak = int(np.argmax(corr))
        frac = 0.0
        if 0 < peak < len(corr) - 1:
            y0, y1, y2 = float(corr[peak - 1]), float(corr[peak]), float(corr[peak + 1])
            denom = y0 - 2.0 * y1 + y2
            if abs(denom) > 1e-12:
                frac = max(-0.5, min(0.5, 0.5 * (y0 - y2) / denom))
        lag = peak + frac
        ncc = float(corr[peak])
        guard = max(1, int(round(0.015 * fs)))
        lo_guard = max(0, peak - guard)
        hi_guard = min(len(corr), peak + guard + 1)
        if lo_guard > 0 or hi_guard < len(corr):
            masked = np.concatenate((corr[:lo_guard], corr[hi_guard:]))
            sidelobe_ncc = float(np.max(masked))
        else:
            sidelobe_ncc = 0.0
        peak_margin = max(0.0, ncc - max(0.0, sidelobe_ncc))
        ambiguity = max(0.0, min(1.0, max(0.0, sidelobe_ncc) / max(ncc, 1e-6)))
        match_pos = b0 + lag * (stream_b.rate / fs)
        match_idx = max(0, min(len(stream_b.samples) - 1, int(match_pos)))
        delay_ms = float(
            (stream_b.time_at(match_idx) + (match_pos - match_idx) / stream_b.rate - ta0) * 1e3
        )
        ev["ncc"] = ncc
        ev["delay_ms"] = delay_ms
        ev["sidelobe_ncc"] = sidelobe_ncc
        ev["peak_margin"] = peak_margin
        ev["ambiguity"] = ambiguity

        if ncc < min_ncc:
            ev["reject_reason"] = f"correlation {ncc:.2f} below threshold {min_ncc:.2f}"
            continue
        if not (min_delay_ms <= delay_ms <= max_delay_ms):
            ev["reject_reason"] = f"delay {delay_ms:.2f} ms outside search range"
            continue
        if sidelobe_ncc >= 0.70 and peak_margin < 0.08:
            ev["reject_reason"] = f"ambiguous correlation peak (margin {peak_margin:.2f})"
            continue

        ev["accepted"] = True

    required_events = max(1, int(min_events))
    accepted = [ev for ev in events if ev["accepted"]]
    if len(accepted) < required_events:
        return _failure_analysis(
            route_kind=route_kind,
            message=INSUFFICIENT_EVENTS_MESSAGE,
            events=events,
        )

    if len(accepted) >= 3:
        raw_delays = [float(ev["delay_ms"]) for ev in accepted]
        raw_median = float(statistics.median(raw_delays))
        raw_mad = float(statistics.median(abs(d - raw_median) for d in raw_delays))
        outlier_tol_ms = max(3.5 * 1.4826 * raw_mad, 8.0)
        for ev in accepted:
            delay_ms = float(ev["delay_ms"])
            if abs(delay_ms - raw_median) > outlier_tol_ms:
                ev["accepted"] = False
                ev["reject_reason"] = (
                    f"outlier delay {delay_ms:.2f} ms vs median {raw_median:.2f} ms"
                )
        accepted = [ev for ev in accepted if ev["accepted"]]
        if len(accepted) < required_events:
            return _failure_analysis(
                route_kind=route_kind,
                message=(
                    "Measured events did not agree consistently enough to estimate latency. "
                    "Clap or say short words 4-5 times."
                ),
                events=events,
            )

    delays = [float(ev["delay_ms"]) for ev in accepted]
    nccs = [float(ev["ncc"]) for ev in accepted]
    ambiguities = [float(ev.get("ambiguity", 0.0)) for ev in accepted]
    total_ms = float(statistics.median(delays))
    agreement_ms = float(statistics.median(abs(d - total_ms) for d in delays))
    median_ncc = float(statistics.median(nccs))
    ambiguity_score = max(0.0, min(1.0, float(statistics.median(ambiguities))))
    corr_term = max(0.0, min(1.0, median_ncc))
    agreement_term = math.exp(-agreement_ms / 20.0)
    count_term = min(1.0, 0.85 + 0.05 * max(0, len(accepted) - 1))
    sharpness_term = max(0.4, 1.0 - 0.5 * max(0.0, ambiguity_score - 0.5))
    confidence = max(
        0.0, min(1.0, corr_term * agreement_term * count_term * sharpness_term)
    )
    return {
        "success": True,
        "total_latency_ms": total_ms,
        "agreement_ms": agreement_ms,
        "confidence": confidence,
        "ambiguity_score": ambiguity_score,
        "repetition_count": len(accepted),
        "events_found": len(events),
        "events": events,
        "route_kind": route_kind,
        "message": (
            f"Measured {total_ms:.1f} ms across {len(accepted)} events "
            f"(agreement {agreement_ms:.2f} ms, confidence {confidence:.2f})."
        ),
    }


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
    resolved_route_kind = str(
        route_kind or analysis.get("route_kind") or "live_qpc_loopback"
    )
    if not analysis.get("success"):
        return LatencyCalibrationResult(
            success=False,
            measured_round_trip_ms=0.0,
            estimated_one_way_ms=0.0,
            applied_compensation_ms=0.0,
            confidence=0.0,
            peak_sample_offset=0,
            message=str(analysis.get("message") or INSUFFICIENT_EVENTS_MESSAGE),
            repetition_count=int(analysis.get("repetition_count", 0) or 0),
            agreement_ms=0.0,
            ambiguity_score=0.0,
            sub_sample_offset=0.0,
            route_latency_ms=0.0,
            directional_latency_ms=None,
            route_kind=resolved_route_kind,
            compensation_basis="measured_live_qpc_route",
        )

    total_ms = max(0.0, float(analysis.get("total_latency_ms", 0.0) or 0.0))
    eng_ms = max(0.0, float(engine_latency_ms))
    route_ms = max(0.0, total_ms - eng_ms)
    return LatencyCalibrationResult(
        success=True,
        measured_round_trip_ms=total_ms,
        estimated_one_way_ms=total_ms,
        applied_compensation_ms=route_ms,
        confidence=max(0.0, min(1.0, float(analysis.get("confidence", 0.0) or 0.0))),
        peak_sample_offset=0,
        message=str(analysis.get("message") or ""),
        repetition_count=int(analysis.get("repetition_count", 0) or 0),
        agreement_ms=max(0.0, float(analysis.get("agreement_ms", 0.0) or 0.0)),
        ambiguity_score=max(0.0, min(1.0, float(analysis.get("ambiguity_score", 0.0) or 0.0))),
        sub_sample_offset=0.0,
        route_latency_ms=route_ms,
        directional_latency_ms=total_ms,
        route_kind=resolved_route_kind,
        compensation_basis="measured_live_qpc_route",
    )


# --- Windows WASAPI QPC capture backend -----------------------------------

_COINIT_MULTITHREADED = 0
_S_OK = 0
_S_FALSE = 1
_AUDCLNT_E_DEVICE_IN_USE = 0x8889000A
_CLSCTX_ALL = 0x17
_E_RENDER = 0
_E_CAPTURE = 1
_E_CONSOLE = 0
_DEVICE_STATE_ACTIVE = 1
_STGM_READ = 0
_AUDCLNT_SHAREMODE_SHARED = 0
_AUDCLNT_STREAMFLAGS_EVENTCALLBACK = 0x00040000
_AUDCLNT_STREAMFLAGS_LOOPBACK = 0x00020000
_AUDCLNT_STREAMOPTIONS_RAW = 1
_AUDIO_CATEGORY_OTHER = 0
_AUDCLNT_BUFFERFLAGS_DATA_DISCONTINUITY = 0x1
_AUDCLNT_BUFFERFLAGS_SILENT = 0x2
_AUDCLNT_BUFFERFLAGS_TIMESTAMP_ERROR = 0x4
_BUFFER_100NS = 1_000_000  # 100 ms shared-mode buffer
_VT_LPWSTR = 31
_FORMAT_PCM = 1
_FORMAT_FLOAT = 3
_FORMAT_EXTENSIBLE = 0xFFFE

RAW_MODE_ACCEPTED = "raw_accepted"
RAW_MODE_REJECTED_FALLBACK = "raw_rejected_fallback"
RAW_MODE_INTERFACE_UNAVAILABLE = "raw_interface_unavailable"
RAW_MODE_NOT_REQUESTED = "not_requested"
RAW_MODE_FAILED = "failed"


class _GUID(ctypes.Structure):
    _fields_ = [
        ("Data1", ctypes.c_uint32),
        ("Data2", ctypes.c_uint16),
        ("Data3", ctypes.c_uint16),
        ("Data4", ctypes.c_ubyte * 8),
    ]


class _PROPERTYKEY(ctypes.Structure):
    _fields_ = [("fmtid", _GUID), ("pid", ctypes.c_uint32)]


class _PROPVARIANT(ctypes.Structure):
    _fields_ = [
        ("vt", ctypes.c_uint16),
        ("r1", ctypes.c_uint16),
        ("r2", ctypes.c_uint16),
        ("r3", ctypes.c_uint16),
        ("ptr", ctypes.c_void_p),
        ("pad", ctypes.c_void_p),
    ]


class _WAVEFORMATEX(ctypes.Structure):
    _pack_ = 2
    _fields_ = [
        ("wFormatTag", ctypes.c_uint16),
        ("nChannels", ctypes.c_uint16),
        ("nSamplesPerSec", ctypes.c_uint32),
        ("nAvgBytesPerSec", ctypes.c_uint32),
        ("nBlockAlign", ctypes.c_uint16),
        ("wBitsPerSample", ctypes.c_uint16),
        ("cbSize", ctypes.c_uint16),
    ]


class _WAVEFORMATEXTENSIBLE(ctypes.Structure):
    _pack_ = 2
    _fields_ = [
        ("Format", _WAVEFORMATEX),
        ("wValidBitsPerSample", ctypes.c_uint16),
        ("dwChannelMask", ctypes.c_uint32),
        ("SubFormat", _GUID),
    ]


class _AudioClientProperties(ctypes.Structure):
    """Matches Windows ``AudioClientProperties`` passed to ``IAudioClient2::SetClientProperties``."""

    _fields_ = [
        ("cbSize", ctypes.c_uint32),
        ("bIsOffload", ctypes.c_int32),
        ("eCategory", ctypes.c_uint32),
        ("Options", ctypes.c_uint32),
    ]


def _make_guid(text: str) -> _GUID:
    return _GUID.from_buffer_copy(uuid.UUID(text).bytes_le)


_CLSID_MMDeviceEnumerator = _make_guid("BCDE0395-E52F-467C-8E3D-C4579291692E")
_IID_IMMDeviceEnumerator = _make_guid("A95664D2-9614-4F35-A746-DE8DB63617E6")
_IID_IAudioClient = _make_guid("1CB9AD4C-DBFA-4C32-B178-C2F568A703B2")
_IID_IAudioClient2 = _make_guid("726778CD-F60A-4EDA-82DE-E47610CD78AA")
_IID_IAudioCaptureClient = _make_guid("C8ADBD64-E71E-48A0-A4DE-185C395CD317")
_PKEY_Device_FriendlyName = _PROPERTYKEY(
    _make_guid("A45C254E-DF1C-4EFD-8020-67D146A850E0"), 14
)


class _ComError(OSError):
    def __init__(self, what: str, hr: int):
        code = hr & 0xFFFFFFFF
        if code == _AUDCLNT_E_DEVICE_IN_USE:
            super().__init__(DEVICE_IN_USE_MESSAGE)
        else:
            super().__init__(f"{what} failed: HRESULT 0x{code:08X}")
        self.hr = hr


class _Com:
    """Thin COM interface wrapper calling methods by vtable index."""

    def __init__(self, address: int | None):
        if not address:
            raise OSError("null COM interface pointer")
        self.address = address

    def raw(self, index: int, argtypes: list[Any], *args: Any) -> int:
        vtbl = ctypes.cast(ctypes.c_void_p(self.address), ctypes.POINTER(ctypes.c_void_p))[0]
        fn = ctypes.cast(ctypes.c_void_p(vtbl), ctypes.POINTER(ctypes.c_void_p))[index]
        proto = ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p, *argtypes)
        return int(proto(fn)(self.address, *args))

    def call(self, index: int, what: str, argtypes: list[Any], *args: Any) -> int:
        hr = self.raw(index, argtypes, *args)
        if hr < 0:
            raise _ComError(what, hr)
        return hr

    def out(self, index: int, what: str, argtypes: list[Any], *args: Any) -> "_Com":
        ptr = ctypes.c_void_p()
        self.call(index, what, argtypes, *args, ctypes.byref(ptr))
        return _Com(ptr.value)

    def release(self) -> None:
        if self.address:
            self.raw(2, [])
            self.address = 0


_WIN_LIBS: tuple[Any, Any] | None = None


def _win32_libs() -> tuple[Any, Any]:
    global _WIN_LIBS
    if sys.platform != "win32":
        raise RuntimeError("Live route QPC measurement is only supported on Windows.")
    if _WIN_LIBS is None:
        kernel32 = ctypes.WinDLL("kernel32")  # type: ignore[attr-defined]
        ole32 = ctypes.WinDLL("ole32")  # type: ignore[attr-defined]
        kernel32.CreateEventW.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
        kernel32.CreateEventW.restype = ctypes.c_void_p
        kernel32.WaitForSingleObject.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        kernel32.WaitForSingleObject.restype = ctypes.c_uint32
        kernel32.CloseHandle.argtypes = [ctypes.c_void_p]
        kernel32.CloseHandle.restype = ctypes.c_int
        kernel32.QueryPerformanceCounter.argtypes = [ctypes.c_void_p]
        kernel32.QueryPerformanceCounter.restype = ctypes.c_int
        kernel32.QueryPerformanceFrequency.argtypes = [ctypes.c_void_p]
        kernel32.QueryPerformanceFrequency.restype = ctypes.c_int
        ole32.CoInitializeEx.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        ole32.CoInitializeEx.restype = ctypes.c_long
        ole32.CoUninitialize.argtypes = []
        ole32.CoUninitialize.restype = None
        ole32.CoCreateInstance.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p
        ]
        ole32.CoCreateInstance.restype = ctypes.c_long
        ole32.CoTaskMemFree.argtypes = [ctypes.c_void_p]
        ole32.CoTaskMemFree.restype = None
        ole32.PropVariantClear.argtypes = [ctypes.c_void_p]
        ole32.PropVariantClear.restype = ctypes.c_long
        _WIN_LIBS = (kernel32, ole32)
    return _WIN_LIBS


def _qpc_100ns(kernel32: Any) -> float:
    counter = ctypes.c_int64()
    freq = ctypes.c_int64()
    kernel32.QueryPerformanceCounter(ctypes.byref(counter))
    kernel32.QueryPerformanceFrequency(ctypes.byref(freq))
    return float(counter.value * 1e7 / freq.value)


def _create_enumerator(ole32: Any) -> _Com:
    ptr = ctypes.c_void_p()
    hr = ole32.CoCreateInstance(
        ctypes.byref(_CLSID_MMDeviceEnumerator),
        None,
        _CLSCTX_ALL,
        ctypes.byref(_IID_IMMDeviceEnumerator),
        ctypes.byref(ptr),
    )
    if hr < 0:
        raise _ComError("CoCreateInstance(MMDeviceEnumerator)", hr)
    return _Com(ptr.value)


def _device_id(dev: _Com, ole32: Any) -> str:
    ptr = ctypes.c_void_p()
    dev.call(5, "IMMDevice::GetId", [ctypes.c_void_p], ctypes.byref(ptr))
    try:
        return ctypes.wstring_at(ptr.value or 0)
    finally:
        ole32.CoTaskMemFree(ptr)


def _device_name(dev: _Com, ole32: Any) -> str:
    store = dev.out(4, "IMMDevice::OpenPropertyStore", [ctypes.c_uint32, ctypes.c_void_p], _STGM_READ)
    pv = _PROPVARIANT()
    try:
        store.call(
            5,
            "IPropertyStore::GetValue",
            [ctypes.c_void_p, ctypes.c_void_p],
            ctypes.byref(_PKEY_Device_FriendlyName),
            ctypes.byref(pv),
        )
        if pv.vt != _VT_LPWSTR:
            raise OSError(f"friendly name has property type {pv.vt}, expected VT_LPWSTR")
        return ctypes.wstring_at(pv.ptr or 0)
    finally:
        ole32.PropVariantClear(ctypes.byref(pv))
        store.release()


def _list_endpoints(enum: _Com, ole32: Any, flow: int) -> list[dict[str, Any]]:
    coll = enum.out(
        3,
        "EnumAudioEndpoints",
        [ctypes.c_int, ctypes.c_uint32, ctypes.c_void_p],
        flow,
        _DEVICE_STATE_ACTIVE,
    )
    found: list[dict[str, Any]] = []
    try:
        count = ctypes.c_uint32()
        coll.call(3, "IMMDeviceCollection::GetCount", [ctypes.c_void_p], ctypes.byref(count))
        for i in range(count.value):
            dev = coll.out(4, "IMMDeviceCollection::Item", [ctypes.c_uint32, ctypes.c_void_p], i)
            try:
                found.append(
                    {
                        "id": _device_id(dev, ole32),
                        "name": _device_name(dev, ole32),
                        "flow": flow,
                    }
                )
            finally:
                dev.release()
    finally:
        coll.release()
    return found


def _default_endpoint(enum: _Com, ole32: Any, flow: int) -> dict[str, Any]:
    dev = enum.out(
        4,
        "GetDefaultAudioEndpoint",
        [ctypes.c_int, ctypes.c_int, ctypes.c_void_p],
        flow,
        _E_CONSOLE,
    )
    try:
        return {"id": _device_id(dev, ole32), "name": _device_name(dev, ole32), "flow": flow}
    finally:
        dev.release()


def _resolve_endpoint(
    enum: _Com,
    ole32: Any,
    endpoints: Sequence[dict[str, Any]],
    flow: int,
    *,
    endpoint_id: str | None,
    name: str | None,
    kind: str,
) -> dict[str, Any]:
    if endpoint_id:
        needle_id = endpoint_id.casefold()
        for ep in endpoints:
            if str(ep["id"]).casefold() == needle_id:
                return ep
    if name:
        needle = _norm(name)
        exact = [ep for ep in endpoints if _norm(ep["name"]) == needle]
        if len(exact) == 1:
            return exact[0]
        hits = [ep for ep in endpoints if needle in _norm(ep["name"])]
        if len(hits) == 1:
            return hits[0]
        if len(hits) > 1:
            raise OSError(f"Multiple {kind} endpoints match {name!r}.")
    if not endpoint_id and not name:
        return _default_endpoint(enum, ole32, flow)
    raise OSError(f"Could not find active {kind} endpoint for {name or endpoint_id!r}.")


class _MixFormat:
    def __init__(self, address: int, ole32: Any):
        self.address = address
        self._ole32 = ole32
        wfx = _WAVEFORMATEX.from_address(address)
        self.channels = int(wfx.nChannels)
        self.rate = int(wfx.nSamplesPerSec)
        self.bits = int(wfx.wBitsPerSample)
        self.block_align = int(wfx.nBlockAlign)
        tag = int(wfx.wFormatTag)
        if tag == _FORMAT_EXTENSIBLE:
            tag = int(_WAVEFORMATEXTENSIBLE.from_address(address).SubFormat.Data1)
        self.is_float = tag == _FORMAT_FLOAT
        if tag not in (_FORMAT_PCM, _FORMAT_FLOAT):
            raise OSError(f"Unsupported WASAPI mix format tag {tag}")

    def free(self) -> None:
        if self.address:
            self._ole32.CoTaskMemFree(self.address)
            self.address = 0


def _decode_mono(raw: bytes, fmt: _MixFormat) -> np.ndarray:
    if fmt.is_float and fmt.bits == 32:
        data = np.frombuffer(raw, "<f4")
    elif not fmt.is_float and fmt.bits == 16:
        data = np.frombuffer(raw, "<i2").astype(np.float32) / 32768.0
    elif not fmt.is_float and fmt.bits == 32:
        data = np.frombuffer(raw, "<i4").astype(np.float32) / 2147483648.0
    elif not fmt.is_float and fmt.bits == 24:
        b = np.frombuffer(raw, np.uint8).reshape(-1, 3).astype(np.uint32)
        packed = (b[:, 0] << 8) | (b[:, 1] << 16) | (b[:, 2] << 24)
        data = packed.view(np.int32).astype(np.float32) / 2147483648.0
    else:
        raise OSError(f"Cannot decode {fmt.rate} Hz {fmt.channels}ch {fmt.bits}-bit audio")
    return data.reshape(-1, fmt.channels).mean(axis=1, dtype=np.float32)


def _try_enable_raw_mode(client: _Com) -> tuple[str, int]:
    """Best-effort opt into ``AUDCLNT_STREAMOPTIONS_RAW`` before ``GetMixFormat``/``Initialize``.

    Mirrors ``rust-core/src/audio/wasapi_render.rs::try_enable_raw_mode`` so the
    calibration microphone reference stream matches the engine's capture path
    when Windows endpoint APOs are active. Returns ``(status, hresult)``.
    """
    client2_ptr = ctypes.c_void_p()
    hr_qi = client.raw(
        0,
        [ctypes.c_void_p, ctypes.c_void_p],
        ctypes.byref(_IID_IAudioClient2),
        ctypes.byref(client2_ptr),
    )
    if hr_qi < 0 or not client2_ptr.value:
        return RAW_MODE_INTERFACE_UNAVAILABLE, hr_qi

    client2 = _Com(client2_ptr.value)
    try:
        props = _AudioClientProperties(
            cbSize=ctypes.sizeof(_AudioClientProperties),
            bIsOffload=0,
            eCategory=_AUDIO_CATEGORY_OTHER,
            Options=_AUDCLNT_STREAMOPTIONS_RAW,
        )
        # IAudioClient2::SetClientProperties is vtable slot 16 (IUnknown 0..2,
        # IAudioClient 3..14, IsOffloadCapable 15, SetClientProperties 16).
        hr_props = client2.raw(16, [ctypes.c_void_p], ctypes.byref(props))
    finally:
        client2.release()

    if hr_props >= 0:
        return RAW_MODE_ACCEPTED, hr_props
    return RAW_MODE_REJECTED_FALLBACK, hr_props


class _CaptureWorker(threading.Thread):
    def __init__(
        self,
        label: str,
        dev_id: str,
        *,
        loopback: bool,
        request_raw: bool = False,
    ):
        super().__init__(name=f"qpc-capture-{label}", daemon=True)
        self.label = label
        self.dev_id = dev_id
        self.loopback = loopback
        self.request_raw = bool(request_raw and not loopback)
        self.raw_mode_status = RAW_MODE_NOT_REQUESTED
        self.raw_mode_hresult: int | None = None
        self.capture_format: dict[str, Any] | None = None
        self.ready = threading.Event()
        self.stop_event = threading.Event()
        self.error: BaseException | None = None
        self.chunks: list[np.ndarray] = []
        self.pkt_index: list[int] = []
        self.pkt_time: list[float] = []
        self.total = 0
        self.rate = 0
        self.latest_rms_db = -120.0

    def run(self) -> None:
        kernel32, ole32 = _win32_libs()
        hr = ole32.CoInitializeEx(None, _COINIT_MULTITHREADED)
        uninit = hr in (_S_OK, _S_FALSE)
        try:
            self._capture(kernel32, ole32)
        except BaseException as exc:
            if self.request_raw and not self.ready.is_set():
                self.raw_mode_status = RAW_MODE_FAILED
            self.error = exc
            self.ready.set()
        finally:
            if uninit:
                ole32.CoUninitialize()

    def _capture(self, kernel32: Any, ole32: Any) -> None:
        enum = _create_enumerator(ole32)
        dev = None
        client = None
        fmt = None
        capture = None
        event = None
        started = False
        try:
            dev = enum.out(
                5,
                "IMMDeviceEnumerator::GetDevice",
                [ctypes.c_wchar_p, ctypes.c_void_p],
                self.dev_id,
            )
            client = dev.out(
                3,
                "IMMDevice::Activate",
                [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p],
                ctypes.byref(_IID_IAudioClient),
                _CLSCTX_ALL,
                None,
            )
            if self.request_raw:
                self.raw_mode_status, self.raw_mode_hresult = _try_enable_raw_mode(client)
            fmt_ptr = ctypes.c_void_p()
            client.call(8, "IAudioClient::GetMixFormat", [ctypes.c_void_p], ctypes.byref(fmt_ptr))
            fmt = _MixFormat(int(fmt_ptr.value or 0), ole32)
            self.rate = fmt.rate
            self.capture_format = {
                "sample_rate_hz": fmt.rate,
                "channels": fmt.channels,
                "bits_per_sample": fmt.bits,
                "is_float": fmt.is_float,
            }
            event = kernel32.CreateEventW(None, 0, 0, None)
            if not event:
                raise OSError("CreateEventW failed for WASAPI capture")
            flags = _AUDCLNT_STREAMFLAGS_EVENTCALLBACK | (
                _AUDCLNT_STREAMFLAGS_LOOPBACK if self.loopback else 0
            )
            client.call(
                3,
                "IAudioClient::Initialize",
                [
                    ctypes.c_int,
                    ctypes.c_uint32,
                    ctypes.c_int64,
                    ctypes.c_int64,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                ],
                _AUDCLNT_SHAREMODE_SHARED,
                flags,
                _BUFFER_100NS,
                0,
                fmt.address,
                None,
            )
            client.call(13, "IAudioClient::SetEventHandle", [ctypes.c_void_p], event)
            capture = client.out(
                14,
                "IAudioClient::GetService",
                [ctypes.c_void_p, ctypes.c_void_p],
                ctypes.byref(_IID_IAudioCaptureClient),
            )
            client.call(10, "IAudioClient::Start", [])
            started = True
            self.ready.set()
            while not self.stop_event.is_set():
                kernel32.WaitForSingleObject(event, 100)
                self._drain(capture, fmt, kernel32)
            self._drain(capture, fmt, kernel32)
        finally:
            if started and client is not None:
                client.raw(11, [])
            if capture is not None:
                capture.release()
            if event:
                kernel32.CloseHandle(event)
            if fmt is not None:
                fmt.free()
            if client is not None:
                client.release()
            if dev is not None:
                dev.release()
            enum.release()

    def _drain(self, capture: _Com, fmt: _MixFormat, kernel32: Any) -> None:
        total = self.total
        while True:
            nxt = ctypes.c_uint32()
            capture.call(
                5,
                "IAudioCaptureClient::GetNextPacketSize",
                [ctypes.c_void_p],
                ctypes.byref(nxt),
            )
            if nxt.value == 0:
                return
            data = ctypes.c_void_p()
            frames = ctypes.c_uint32()
            flags = ctypes.c_uint32()
            dev_pos = ctypes.c_uint64()
            qpc = ctypes.c_uint64()
            hr = capture.call(
                3,
                "IAudioCaptureClient::GetBuffer",
                [
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                ],
                ctypes.byref(data),
                ctypes.byref(frames),
                ctypes.byref(flags),
                ctypes.byref(dev_pos),
                ctypes.byref(qpc),
            )
            if hr != 0 and frames.value == 0:
                return
            try:
                n = int(frames.value)
                if flags.value & _AUDCLNT_BUFFERFLAGS_SILENT:
                    mono = np.zeros(n, np.float32)
                else:
                    mono = _decode_mono(
                        ctypes.string_at(data.value or 0, n * fmt.block_align), fmt
                    )
            finally:
                capture.call(4, "IAudioCaptureClient::ReleaseBuffer", [ctypes.c_uint32], frames)
            if n == 0:
                continue
            if flags.value & _AUDCLNT_BUFFERFLAGS_TIMESTAMP_ERROR:
                if self.pkt_time:
                    stamp = self.pkt_time[-1] + (total - self.pkt_index[-1]) / fmt.rate
                else:
                    stamp = _qpc_100ns(kernel32) / 1e7 - n / fmt.rate
            else:
                stamp = float(qpc.value) / 1e7
            self.pkt_index.append(total)
            self.pkt_time.append(stamp)
            self.chunks.append(mono)
            rms = float(np.sqrt(np.mean(mono.astype(np.float64) ** 2)))
            self.latest_rms_db = max(-120.0, min(0.0, 20.0 * math.log10(max(rms, 1e-6))))
            total += n
            self.total = total

    def finish(self) -> QpcStream:
        if not self.chunks:
            raise OSError(f"Stream {self.label} captured no audio packets.")
        return QpcStream(
            label=self.label,
            rate=self.rate,
            samples=np.concatenate(self.chunks),
            pkt_index=np.array(self.pkt_index, dtype=np.int64),
            pkt_time=np.array(self.pkt_time, dtype=np.float64),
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
    _kernel32, ole32 = _win32_libs()
    if duration_s <= 0.0:
        raise ValueError("duration_s must be positive")

    hr = ole32.CoInitializeEx(None, _COINIT_MULTITHREADED)
    uninit = hr in (_S_OK, _S_FALSE)
    enum: _Com | None = None
    try:
        enum = _create_enumerator(ole32)
        captures = _list_endpoints(enum, ole32, _E_CAPTURE)
        renders = _list_endpoints(enum, ole32, _E_RENDER)
        ep_a = _resolve_endpoint(
            enum,
            ole32,
            captures,
            _E_CAPTURE,
            endpoint_id=input_endpoint_id,
            name=input_name,
            kind="capture",
        )
        resolved_out_name = output_name or ""
        if not resolved_out_name and output_endpoint_id:
            needle = output_endpoint_id.casefold()
            for ep in renders:
                if str(ep["id"]).casefold() == needle:
                    resolved_out_name = str(ep["name"])
                    break
        paired_capture = find_paired_virtual_cable_capture_endpoint(
            resolved_out_name, captures
        )
        if paired_capture is not None:
            ep_b = paired_capture
            loopback = False
            route_kind = "live_qpc_virtual_cable"
        else:
            ep_b = _resolve_endpoint(
                enum,
                ole32,
                renders,
                _E_RENDER,
                endpoint_id=output_endpoint_id,
                name=output_name,
                kind="render",
            )
            loopback = True
            route_kind = "live_qpc_loopback"
    finally:
        if enum is not None:
            enum.release()
        if uninit:
            ole32.CoUninitialize()

    worker_a = _CaptureWorker("a", str(ep_a["id"]), loopback=False, request_raw=True)
    worker_b = _CaptureWorker("b", str(ep_b["id"]), loopback=loopback, request_raw=False)
    engine_samples: list[float] = []
    if math.isfinite(engine_latency_ms) and engine_latency_ms >= 0.0:
        engine_samples.append(float(engine_latency_ms))

    try:
        worker_a.start()
        worker_b.start()
        for worker in (worker_a, worker_b):
            worker.ready.wait(10.0)
            if worker.error is not None:
                raise worker.error
            if not worker.ready.is_set():
                raise OSError(f"WASAPI capture stream {worker.label} did not start.")

        started = time.monotonic()
        while True:
            if cancel_event is not None and cancel_event.is_set():
                cancelled = _failure_analysis(
                    route_kind=route_kind,
                    message="Live route measurement cancelled.",
                    events=[],
                )
                return cancelled, qpc_analysis_to_result(cancelled, route_kind=route_kind)
            elapsed = time.monotonic() - started
            if sample_engine_latency is not None:
                try:
                    value = float(sample_engine_latency())
                    if math.isfinite(value) and value >= 0.0:
                        engine_samples.append(value)
                except Exception:
                    pass
            if on_level_db is not None:
                on_level_db(worker_a.latest_rms_db)
            if on_progress is not None:
                on_progress(min(1.0, max(0.0, elapsed / duration_s)))
            if elapsed >= duration_s:
                break
            time.sleep(0.05)
    finally:
        worker_a.stop_event.set()
        worker_b.stop_event.set()
        worker_a.join(5.0)
        worker_b.join(5.0)

    for worker in (worker_a, worker_b):
        if worker.error is not None:
            raise worker.error

    stream_a = worker_a.finish()
    stream_b = worker_b.finish()
    analysis = analyze_qpc_streams(
        stream_a,
        stream_b,
        min_delay_ms=min_delay_ms,
        max_delay_ms=max_delay_ms,
        route_kind=route_kind,
    )
    analysis["input_raw_mode_status"] = worker_a.raw_mode_status
    analysis["input_raw_mode_hresult"] = worker_a.raw_mode_hresult
    analysis["input_capture_format"] = worker_a.capture_format
    analysis["output_capture_format"] = worker_b.capture_format
    resolved_engine_ms = (
        float(statistics.median(engine_samples)) if engine_samples else max(0.0, float(engine_latency_ms))
    )
    result = qpc_analysis_to_result(
        analysis,
        engine_latency_ms=resolved_engine_ms,
        route_kind=route_kind,
    )
    return analysis, result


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
