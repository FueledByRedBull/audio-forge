"""Built-in 2-second Verify APO & Echo Cancel self-test backend."""

from __future__ import annotations

import math
import random
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from .apo_transport import APO_STATUS_NAMES, ApoTransportController

PROBE_SAMPLE_RATE = 48_000
DEFAULT_DURATION_SECONDS = 2.0

_DB_FLOOR = -120.0
_CLIP_THRESHOLD = 0.999
_MAX_PROBE_ABS = 0.85
_FADE_SECONDS = 0.040
_MULTITONE_FREQS_HZ: tuple[float, ...] = (
    260.0,
    390.0,
    560.0,
    780.0,
    1080.0,
    1490.0,
    2050.0,
    2680.0,
    3320.0,
)
_MIN_AEC_ACTIVE_SAMPLES = 3
_MIN_HEALTHY_ERLE_DB = 6.0


@dataclass(frozen=True, slots=True)
class VerifySelfTestReport:
    """Structured result from an APO voice check or AEC echo probe."""

    mode: str
    passed: bool
    apo_verified: bool
    apo_blocks_delta: int
    apo_faults_delta: int
    measured_erle_db: float
    measured_delay_ms: float
    aec_active_samples: int
    input_peak_db: float
    input_rms_db: float
    clipped: bool
    summary: str
    details: tuple[str, ...] = ()
    recorded_samples: tuple[float, ...] = ()
    sample_rate: int = PROBE_SAMPLE_RATE


def _linear_to_dbfs(value: float) -> float:
    if not math.isfinite(value) or value <= 0.0:
        return _DB_FLOOR
    return max(_DB_FLOOR, 20.0 * math.log10(value))


def _percentile(sorted_values: Sequence[float], fraction: float) -> float:
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    pos = max(0.0, min(1.0, fraction)) * (len(sorted_values) - 1)
    lo = int(math.floor(pos))
    hi = min(len(sorted_values) - 1, lo + 1)
    weight = pos - lo
    return float(sorted_values[lo] * (1.0 - weight) + sorted_values[hi] * weight)


def generate_aec_probe_burst(
    duration_s: float = DEFAULT_DURATION_SECONDS,
    sample_rate: int = PROBE_SAMPLE_RATE,
    target_rms_dbfs: float = -16.0,
) -> list[float]:
    """Generate a deterministic speech-band probe burst for WebRTC AEC3 testing.

    Combines speech-band multitones (260 Hz..3320 Hz) with a softly filtered,
    amplitude-modulated pseudo-random noise component and 40 ms raised-cosine
    fade-in/fade-out edges. Output is strictly finite and clamped to
    ``[-0.85, 0.85]``.
    """
    if sample_rate <= 0:
        raise ValueError("sample_rate must be positive")
    if not math.isfinite(duration_s) or duration_s <= 0.0:
        raise ValueError("duration_s must be positive and finite")
    if not math.isfinite(target_rms_dbfs):
        raise ValueError("target_rms_dbfs must be finite")

    count = max(1, int(round(duration_s * sample_rate)))
    rng = random.Random(0xAEC32026)
    phases = tuple(rng.uniform(0.0, 2.0 * math.pi) for _ in _MULTITONE_FREQS_HZ)

    # First-order low-pass / high-pass pair to keep pseudo-random energy in speech band.
    lp_alpha = 1.0 - math.exp(-2.0 * math.pi * 3400.0 / sample_rate)
    hp_alpha = math.exp(-2.0 * math.pi * 250.0 / sample_rate)
    lp_state = 0.0
    hp_prev_in = 0.0
    hp_prev_out = 0.0

    tone_scale = 0.65 / math.sqrt(len(_MULTITONE_FREQS_HZ))
    two_pi_over_sr = 2.0 * math.pi / sample_rate
    raw: list[float] = []
    sum_sq = 0.0

    for i in range(count):
        t_phase = i * two_pi_over_sr
        tone = 0.0
        for freq, phase in zip(_MULTITONE_FREQS_HZ, phases):
            tone += math.sin(freq * t_phase + phase)
        tone *= tone_scale

        white = rng.uniform(-1.0, 1.0)
        lp_state += lp_alpha * (white - lp_state)
        band_noise = hp_alpha * (hp_prev_out + lp_state - hp_prev_in)
        hp_prev_in = lp_state
        hp_prev_out = band_noise

        envelope = 0.60 + 0.40 * math.sin(3.5 * t_phase)
        sample = envelope * (tone + 0.45 * band_noise)
        raw.append(sample)
        sum_sq += sample * sample

    rms = math.sqrt(sum_sq / count) if count > 0 else 0.0
    target_rms = 10.0 ** (max(-60.0, min(-3.0, target_rms_dbfs)) / 20.0)
    gain = target_rms / rms if rms > 1e-12 else 0.0

    fade_len = min(count // 2, max(1, int(round(_FADE_SECONDS * sample_rate))))
    out: list[float] = []
    for i, sample in enumerate(raw):
        window = 1.0
        if fade_len > 1:
            if i < fade_len:
                window = 0.5 * (1.0 - math.cos(math.pi * i / (fade_len - 1)))
            elif i >= count - fade_len:
                rem = count - 1 - i
                window = 0.5 * (1.0 - math.cos(math.pi * rem / (fade_len - 1)))
        elif i == 0 or i == count - 1:
            window = 0.0

        scaled = sample * gain * window
        if not math.isfinite(scaled):
            scaled = 0.0
        if scaled > _MAX_PROBE_ABS:
            scaled = _MAX_PROBE_ABS
        elif scaled < -_MAX_PROBE_ABS:
            scaled = -_MAX_PROBE_ABS
        out.append(scaled)

    if out:
        out[0] = 0.0
        out[-1] = 0.0
    return out


def compute_level_stats_db(samples: Sequence[float]) -> tuple[float, float, bool]:
    """Return ``(peak_db, rms_db, clipped)`` safely for empty or non-finite input."""
    peak = 0.0
    sum_sq = 0.0
    valid_count = 0
    for raw in samples:
        try:
            val = float(raw)
        except (TypeError, ValueError, OverflowError):
            continue
        if not math.isfinite(val):
            continue
        abs_val = abs(val)
        if abs_val > peak:
            peak = abs_val
        sum_sq += val * val
        valid_count += 1

    if valid_count == 0:
        return (_DB_FLOOR, _DB_FLOOR, False)

    rms = math.sqrt(sum_sq / valid_count)
    return (_linear_to_dbfs(peak), _linear_to_dbfs(rms), peak >= _CLIP_THRESHOLD)


def _snapshot_samples(samples: Sequence[float]) -> tuple[float, ...]:
    out: list[float] = []
    for raw in samples:
        try:
            val = float(raw)
        except (TypeError, ValueError, OverflowError):
            continue
        if math.isfinite(val):
            out.append(val)
    return tuple(out)


def evaluate_apo_verify_result(
    *,
    before_blocks: int,
    after_blocks: int,
    before_faults: int,
    after_faults: int,
    alive_after: bool,
    status_code: int,
    samples: Sequence[float],
) -> VerifySelfTestReport:
    """Evaluate a 2-second Direct APO voice verification capture."""
    blocks_delta = max(0, int(after_blocks) - int(before_blocks))
    faults_delta = max(0, int(after_faults) - int(before_faults))
    peak_db, rms_db, clipped = compute_level_stats_db(samples)
    details: list[str] = []
    status_name = APO_STATUS_NAMES.get(status_code, f"Unknown ({status_code})")

    if faults_delta > 0 or status_code == 3:
        apo_verified = False
        passed = False
        summary = (
            f"APO fault detected during verification (faults +{faults_delta}, status={status_name})."
        )
        details.append("Reset the APO fault latch or reinstall into a fallback slot.")
    elif not alive_after:
        apo_verified = False
        passed = False
        summary = "APO heartbeat was stale or missing after the 2-second check."
        details.append("Confirm your microphone is selected and not bypassed in Windows.")
    elif blocks_delta <= 0:
        apo_verified = False
        passed = False
        summary = "APO did not process any audio blocks during the 2-second check."
        details.append("Verify the APO is registered on the active capture endpoint.")
    elif status_code != 1:
        apo_verified = False
        passed = False
        summary = f"APO status is {status_name}; expected Active."
        details.append("Disable bypass mode and try again.")
    else:
        apo_verified = True
        passed = True
        if rms_db <= -65.0 and peak_db <= -55.0:
            summary = (
                f"APO verified ({blocks_delta} blocks), but microphone input was very quiet."
            )
            details.append("Speak closer to the microphone or raise input gain.")
        elif clipped:
            summary = (
                f"APO verified ({blocks_delta} blocks), but input clipped (peak {peak_db:.1f} dBFS)."
            )
            details.append("Lower microphone gain slightly to avoid distortion.")
        else:
            summary = (
                f"APO verified: {blocks_delta} blocks processed with zero faults "
                f"(peak {peak_db:.1f} dBFS, RMS {rms_db:.1f} dBFS)."
            )

    return VerifySelfTestReport(
        mode="apo_voice",
        passed=passed,
        apo_verified=apo_verified,
        apo_blocks_delta=blocks_delta,
        apo_faults_delta=faults_delta,
        measured_erle_db=0.0,
        measured_delay_ms=0.0,
        aec_active_samples=0,
        input_peak_db=peak_db,
        input_rms_db=rms_db,
        clipped=clipped,
        summary=summary,
        details=tuple(details),
        recorded_samples=_snapshot_samples(samples),
        sample_rate=PROBE_SAMPLE_RATE,
    )


def evaluate_aec_probe_result(
    *,
    erle_samples_db: Sequence[float],
    delay_samples_ms: Sequence[float],
    aec_active_flags: Sequence[bool],
    samples: Sequence[float],
    apo_blocks_delta: int = 0,
    apo_faults_delta: int = 0,
    apo_verified: bool = True,
    apo_alive: bool | None = None,
    blocks_delta: int | None = None,
    faults_delta: int = 0,
    require_live_apo: bool = False,
) -> VerifySelfTestReport:
    """Evaluate a 2-second speaker-to-mic AEC3 echo cancellation probe."""
    peak_db, rms_db, clipped = compute_level_stats_db(samples)
    effective_blocks_delta = (
        max(0, int(blocks_delta))
        if blocks_delta is not None
        else max(0, int(apo_blocks_delta))
    )
    effective_faults_delta = max(0, int(apo_faults_delta), int(faults_delta))
    resolved_apo_verified = bool(apo_verified)
    has_capture_energy = rms_db > -80.0 or peak_db > -70.0

    active_indices = [idx for idx, active in enumerate(aec_active_flags) if bool(active)]
    aec_active_samples = len(active_indices)

    active_erle: list[float] = []
    for idx in active_indices:
        if idx >= len(erle_samples_db):
            continue
        try:
            val = float(erle_samples_db[idx])
        except (TypeError, ValueError, OverflowError):
            continue
        if math.isfinite(val):
            active_erle.append(val)

    # Drop the initial convergence window so steady-state ERLE represents AEC3 performance.
    if len(active_erle) >= 8:
        skip = max(1, len(active_erle) // 4)
        steady_erle = active_erle[skip:]
    elif len(active_erle) >= 4:
        steady_erle = active_erle[1:]
    else:
        steady_erle = active_erle

    measured_erle_db = _percentile(sorted(steady_erle), 0.75)

    positive_delays: list[float] = []
    for raw_delay in delay_samples_ms:
        try:
            val = float(raw_delay)
        except (TypeError, ValueError, OverflowError):
            continue
        if math.isfinite(val) and val > 0.0:
            positive_delays.append(val)
    measured_delay_ms = _percentile(sorted(positive_delays), 0.5)

    details: list[str] = []
    if require_live_apo and apo_alive is not True:
        resolved_apo_verified = False
        passed = False
        summary = (
            "AEC probe failed: APO heartbeat was inactive or stale "
            "(cannot certify echo telemetry)."
        )
        details.append(
            "Confirm Direct APO is active on your microphone before running the echo probe."
        )
    elif require_live_apo and (blocks_delta is None or int(blocks_delta) <= 0):
        resolved_apo_verified = False
        passed = False
        summary = (
            "AEC probe failed: stale APO telemetry "
            "(zero new audio blocks processed during probe)."
        )
        details.append(
            "No new blocks passed through the APO during the probe, "
            "so cached ERLE metrics cannot be trusted."
        )
    elif not resolved_apo_verified or effective_faults_delta > 0:
        resolved_apo_verified = False
        passed = False
        summary = (
            f"AEC probe failed because the APO reported an unhealthy state "
            f"(faults +{effective_faults_delta})."
        )
        details.append("Verify the APO first before running the echo cancellation probe.")
    elif require_live_apo and not has_capture_energy:
        passed = False
        summary = (
            f"AEC probe failed: microphone capture was silent "
            f"(peak {peak_db:.1f} dBFS, RMS {rms_db:.1f} dBFS)."
        )
        details.append(
            "Confirm the microphone is unmuted and speakers can be heard during the echo probe."
        )
    elif aec_active_samples < _MIN_AEC_ACTIVE_SAMPLES:
        passed = False
        summary = "AEC did not detect speaker reference audio during the probe."
        details.append(
            "Confirm AEC is enabled on the MFX slot and speakers are unmuted during the test."
        )
    elif measured_erle_db < _MIN_HEALTHY_ERLE_DB:
        passed = False
        summary = (
            f"Weak echo cancellation detected (ERLE {measured_erle_db:.1f} dB; "
            f"expected >= {_MIN_HEALTHY_ERLE_DB:.1f} dB)."
        )
        details.append(
            "Raise speaker volume slightly, reduce room reflections, or try Aggressive AEC mode."
        )
    else:
        passed = True
        delay_note = (
            f", delay {measured_delay_ms:.1f} ms" if measured_delay_ms > 0.0 else ""
        )
        summary = (
            f"Echo cancellation healthy: ERLE {measured_erle_db:.1f} dB{delay_note}."
        )
        if clipped:
            details.append("Input clipped during the probe; lower speaker or mic gain.")

    return VerifySelfTestReport(
        mode="aec_probe",
        passed=passed,
        apo_verified=resolved_apo_verified,
        apo_blocks_delta=effective_blocks_delta,
        apo_faults_delta=effective_faults_delta,
        measured_erle_db=measured_erle_db,
        measured_delay_ms=measured_delay_ms,
        aec_active_samples=aec_active_samples,
        input_peak_db=peak_db,
        input_rms_db=rms_db,
        clipped=clipped,
        summary=summary,
        details=tuple(details),
        recorded_samples=_snapshot_samples(samples),
        sample_rate=PROBE_SAMPLE_RATE,
    )


class VerifySelfTestService:
    """Orchestrates 2-second APO verification, AEC echo probes, and clip playback."""

    def __init__(
        self,
        *,
        processor: Any | None = None,
        apo_transport: ApoTransportController | None = None,
        preview_player_factory: Callable[[], Any] | None = None,
        input_device_getter: Callable[[], str | None] | None = None,
        direct_capture_fn: Callable[[str | None, float], tuple[Sequence[float], int]] | None = None,
    ) -> None:
        self._processor = processor
        self._apo_transport = apo_transport
        self._preview_player_factory = preview_player_factory
        self._input_device_getter = input_device_getter
        self._direct_capture_fn = direct_capture_fn
        self._player: Any | None = None
        self._last_samples: tuple[float, ...] = ()
        self._last_sample_rate: int = PROBE_SAMPLE_RATE

    def _create_preview_player(self) -> Any:
        if self._preview_player_factory is not None:
            return self._preview_player_factory()
        from .. import mic_eq_core

        return mic_eq_core.PreviewPlayer()

    def _read_apo_status(self) -> Any | None:
        if self._apo_transport is None:
            return None
        try:
            return self._apo_transport.read_status()
        except Exception:
            return None

    def _capture_direct_input(
        self,
        duration_s: float,
        *,
        telemetry_cb: Callable[[], Any] | None = None,
        progress_cb: Callable[[float, str], None] | None = None,
        label: str = "Recording...",
    ) -> tuple[list[float], int]:
        resolved_capture: Callable[[str | None, float], tuple[Sequence[float], int]]
        if self._direct_capture_fn is not None:
            resolved_capture = self._direct_capture_fn
        else:
            from .. import mic_eq_core

            native_capture = getattr(mic_eq_core, "capture_input_samples", None)
            if not callable(native_capture):
                raise RuntimeError(
                    "Direct input capture is unavailable while audio processing is stopped."
                )
            resolved_capture = native_capture  # type: ignore[assignment]

        device_name: str | None = None
        if self._input_device_getter is not None:
            try:
                raw_name = self._input_device_getter()
                device_name = str(raw_name).strip() or None if raw_name is not None else None
            except Exception:
                device_name = None

        dur = max(0.05, float(duration_s))
        result_box: list[tuple[Sequence[float], int]] = []
        error_box: list[BaseException] = []
        done = threading.Event()

        def _worker() -> None:
            try:
                result_box.append(resolved_capture(device_name, dur))
            except BaseException as exc:
                error_box.append(exc)
            finally:
                done.set()

        worker = threading.Thread(
            target=_worker,
            name="audioforge-direct-apo-capture",
            daemon=True,
        )
        started = time.monotonic()
        worker.start()

        while not done.is_set():
            if telemetry_cb is not None:
                telemetry_cb()
            if progress_cb is not None:
                elapsed = time.monotonic() - started
                progress_cb(max(0.0, min(1.0, elapsed / dur)), label)
            done.wait(0.05)

        worker.join(timeout=1.0)
        if error_box:
            raise error_box[0]
        if not result_box:
            raise RuntimeError("Direct input capture did not return samples.")
        raw_samples, raw_rate = result_box[0]
        try:
            rate = int(raw_rate)
        except (TypeError, ValueError, OverflowError):
            rate = PROBE_SAMPLE_RATE
        return ([float(s) for s in raw_samples], rate if rate > 0 else PROBE_SAMPLE_RATE)

    def _capture_via_processor(
        self,
        duration_s: float,
        *,
        telemetry_cb: Callable[[], Any] | None = None,
        progress_cb: Callable[[float, str], None] | None = None,
        label: str = "Recording...",
    ) -> tuple[list[float], int]:
        proc = self._processor
        proc_running = False
        if proc is not None:
            is_running_fn = getattr(proc, "is_running", None)
            if callable(is_running_fn):
                try:
                    proc_running = bool(is_running_fn())
                except Exception:
                    proc_running = False
            else:
                # Preserve compatibility with test fakes lacking is_running.
                proc_running = True
        if proc is None or not proc_running:
            return self._capture_direct_input(
                duration_s,
                telemetry_cb=telemetry_cb,
                progress_cb=progress_cb,
                label=label,
            )
        proc.start_raw_recording(float(duration_s), before_cleanup=False)
        deadline = time.monotonic() + max(0.5, float(duration_s) + 2.0)
        while not proc.is_recording_complete():
            if telemetry_cb is not None:
                telemetry_cb()
            if progress_cb is not None:
                try:
                    progress = float(proc.recording_progress())
                except Exception:
                    progress = 0.0
                progress_cb(max(0.0, min(1.0, progress)), label)
            if time.monotonic() >= deadline:
                break
            time.sleep(0.05)
        raw = proc.stop_raw_recording()
        try:
            rate = int(proc.sample_rate())
        except Exception:
            rate = PROBE_SAMPLE_RATE
        return ([float(s) for s in raw], rate if rate > 0 else PROBE_SAMPLE_RATE)

    def run_apo_voice_check(
        self,
        *,
        duration_s: float = DEFAULT_DURATION_SECONDS,
        capture_fn: Callable[[float], Sequence[float]] | None = None,
        progress_cb: Callable[[float, str], None] | None = None,
    ) -> VerifySelfTestReport:
        """Run a 2-second voice capture and verify APO heartbeat, blocks, and faults."""
        before = self._read_apo_status()
        if progress_cb is not None:
            progress_cb(0.0, "Speak normally for 2 seconds...")

        if capture_fn is not None:
            samples = [float(s) for s in capture_fn(duration_s)]
            sample_rate = PROBE_SAMPLE_RATE
        else:
            samples, sample_rate = self._capture_via_processor(
                duration_s,
                progress_cb=progress_cb,
                label="Checking APO processing...",
            )

        after = self._read_apo_status()
        if progress_cb is not None:
            progress_cb(1.0, "Evaluating APO health...")

        before_blocks = int(before.processed_blocks) if before is not None else 0
        after_blocks = int(after.processed_blocks) if after is not None else 0
        before_faults = int(before.fault_count) if before is not None else 0
        after_faults = int(after.fault_count) if after is not None else 0
        alive_after = bool(after.alive) if after is not None else False
        status_code = int(after.status_code) if after is not None else 0

        report = evaluate_apo_verify_result(
            before_blocks=before_blocks,
            after_blocks=after_blocks,
            before_faults=before_faults,
            after_faults=after_faults,
            alive_after=alive_after,
            status_code=status_code,
            samples=samples,
        )
        self._last_samples = report.recorded_samples
        self._last_sample_rate = sample_rate
        if sample_rate != report.sample_rate:
            report = VerifySelfTestReport(
                mode=report.mode,
                passed=report.passed,
                apo_verified=report.apo_verified,
                apo_blocks_delta=report.apo_blocks_delta,
                apo_faults_delta=report.apo_faults_delta,
                measured_erle_db=report.measured_erle_db,
                measured_delay_ms=report.measured_delay_ms,
                aec_active_samples=report.aec_active_samples,
                input_peak_db=report.input_peak_db,
                input_rms_db=report.input_rms_db,
                clipped=report.clipped,
                summary=report.summary,
                details=report.details,
                recorded_samples=report.recorded_samples,
                sample_rate=sample_rate,
            )
        return report

    def run_aec_echo_probe(
        self,
        *,
        duration_s: float = DEFAULT_DURATION_SECONDS,
        playback_device_id: str | None = None,
        capture_fn: Callable[[float], Sequence[float]] | None = None,
        telemetry_fn: Callable[[], Mapping[str, Any]] | None = None,
        progress_cb: Callable[[float, str], None] | None = None,
    ) -> VerifySelfTestReport:
        """Play a 2-second probe burst and evaluate AEC3 ERLE & delay telemetry."""
        probe_burst = generate_aec_probe_burst(
            duration_s=duration_s,
            sample_rate=PROBE_SAMPLE_RATE,
        )
        before = self._read_apo_status()

        erle_samples: list[float] = []
        delay_samples: list[float] = []
        active_flags: list[bool] = []

        def _poll_once() -> bool:
            snap: Mapping[str, Any] | None = None
            if telemetry_fn is not None:
                try:
                    raw = telemetry_fn()
                except (StopIteration, IndexError):
                    return False
                except Exception:
                    return True
                if not isinstance(raw, Mapping) or not raw:
                    return False
                snap = raw
            elif self._apo_transport is not None:
                status = self._read_apo_status()
                if status is not None:
                    snap = {
                        "aec_active": status.aec_active,
                        "aec_erle_db": status.aec_erle_db,
                        "aec_delay_ms": status.aec_delay_ms,
                    }
            if snap is None:
                return False
            active_flags.append(bool(snap.get("aec_active", False)))
            try:
                erle_samples.append(float(snap.get("aec_erle_db", 0.0)))
            except (TypeError, ValueError, OverflowError):
                erle_samples.append(0.0)
            try:
                delay_samples.append(float(snap.get("aec_delay_ms", 0.0)))
            except (TypeError, ValueError, OverflowError):
                delay_samples.append(0.0)
            return True

        if progress_cb is not None:
            progress_cb(0.0, "Playing echo probe...")

        player: Any | None = None
        sample_rate = PROBE_SAMPLE_RATE
        try:
            if capture_fn is None:
                player = self._create_preview_player()
                if player is None:
                    raise RuntimeError("PreviewPlayer is unavailable for echo probe playback.")
                player.load_clips({"aec_probe": probe_burst}, PROBE_SAMPLE_RATE)
                player.open_device(
                    endpoint_id=playback_device_id or None,
                    fallback_to_default=not bool(playback_device_id),
                )
                player.play("aec_probe", 0.0)
                samples, sample_rate = self._capture_via_processor(
                    duration_s,
                    telemetry_cb=_poll_once,
                    progress_cb=progress_cb,
                    label="Measuring echo cancellation...",
                )
            else:
                samples = [float(s) for s in capture_fn(duration_s)]
                # Sample telemetry deterministically even when capture_fn is a fast stub.
                for _ in range(12):
                    if not _poll_once():
                        break
        finally:
            if player is not None:
                try:
                    player.stop()
                except Exception:
                    pass
                try:
                    player.close()
                except Exception:
                    pass

        after = self._read_apo_status()
        if progress_cb is not None:
            progress_cb(1.0, "Evaluating echo cancellation...")

        before_blocks = int(before.processed_blocks) if before is not None else 0
        after_blocks = int(after.processed_blocks) if after is not None else 0
        before_faults = int(before.fault_count) if before is not None else 0
        after_faults = int(after.fault_count) if after is not None else 0
        blocks_delta = max(0, after_blocks - before_blocks)
        faults_delta = max(0, after_faults - before_faults)
        alive_after = bool(after.alive) if after is not None else False
        require_live_apo = telemetry_fn is None and self._apo_transport is not None
        apo_verified = True
        if after is not None:
            apo_verified = faults_delta == 0 and int(after.status_code) != 3

        report = evaluate_aec_probe_result(
            erle_samples_db=erle_samples,
            delay_samples_ms=delay_samples,
            aec_active_flags=active_flags,
            samples=samples,
            apo_blocks_delta=blocks_delta,
            apo_faults_delta=faults_delta,
            apo_verified=apo_verified,
            apo_alive=alive_after if after is not None else (False if require_live_apo else None),
            blocks_delta=blocks_delta,
            faults_delta=faults_delta,
            require_live_apo=require_live_apo,
        )
        self._last_samples = report.recorded_samples
        self._last_sample_rate = sample_rate
        if sample_rate != report.sample_rate:
            report = VerifySelfTestReport(
                mode=report.mode,
                passed=report.passed,
                apo_verified=report.apo_verified,
                apo_blocks_delta=report.apo_blocks_delta,
                apo_faults_delta=report.apo_faults_delta,
                measured_erle_db=report.measured_erle_db,
                measured_delay_ms=report.measured_delay_ms,
                aec_active_samples=report.aec_active_samples,
                input_peak_db=report.input_peak_db,
                input_rms_db=report.input_rms_db,
                clipped=report.clipped,
                summary=report.summary,
                details=report.details,
                recorded_samples=report.recorded_samples,
                sample_rate=sample_rate,
            )
        return report

    def play_last_recording(
        self,
        *,
        playback_device_id: str | None = None,
    ) -> bool:
        """Play back the last captured 2-second clip via ``PreviewPlayer``."""
        if not self._last_samples:
            return False
        self.stop_playback()
        try:
            player = self._create_preview_player()
            player.load_clips(
                {"verify": list(self._last_samples)},
                self._last_sample_rate,
            )
            player.open_device(
                endpoint_id=playback_device_id or None,
                fallback_to_default=not bool(playback_device_id),
            )
            player.play("verify", 0.0)
            self._player = player
            return True
        except Exception:
            self._player = None
            return False

    def stop_playback(self) -> None:
        player = self._player
        self._player = None
        if player is None:
            return
        try:
            player.stop()
        except Exception:
            pass
        try:
            player.close()
        except Exception:
            pass
