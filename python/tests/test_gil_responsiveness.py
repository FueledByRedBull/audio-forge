"""Real-pipeline GIL responsiveness and CancelToken cancellation tests."""

from __future__ import annotations

import threading
import time
from typing import Any

import numpy as np
import pytest

from mic_eq.analysis.auto_eq import analyze_auto_eq
from mic_eq.analysis.cancellation import AnalysisCancelled
from mic_eq.analysis.voice_setup import VoiceSetupRequest, analyze_voice_setup
from mic_eq.mic_eq_core import CancelToken

SAMPLE_RATE = 48_000
MAX_HEARTBEAT_DT_SECONDS = 0.050


def _make_harmonic_speech(sample_rate: int = SAMPLE_RATE, seconds: float = 3.0) -> np.ndarray:
    t = np.arange(int(sample_rate * seconds), dtype=np.float64) / sample_rate
    audio = sum(0.1 / harmonic * np.sin(2.0 * np.pi * 150.0 * harmonic * t) for harmonic in range(1, 26))
    return np.asarray(audio, dtype=np.float32)


def _make_noise(sample_rate: int = SAMPLE_RATE, seconds: float = 2.0, amplitude: float = 0.0012) -> np.ndarray:
    rng = np.random.default_rng(1200)
    return (amplitude * rng.normal(size=int(sample_rate * seconds))).astype(np.float32)


def _make_voice(
    sample_rate: int = SAMPLE_RATE,
    *,
    seconds: float = 6.0,
    level: float = 1.0,
    noise_amplitude: float = 0.0025,
) -> np.ndarray:
    rng = np.random.default_rng(2401)
    t = np.arange(int(sample_rate * seconds), dtype=np.float64) / sample_rate
    gate = ((np.floor(t * 3.0) % 4.0) != 3.0).astype(np.float64)
    envelope = gate * (0.55 + 0.25 * np.sin(2.0 * np.pi * 2.1 * t) ** 2)
    voiced = (
        0.11 * np.sin(2.0 * np.pi * 140.0 * t)
        + 0.07 * np.sin(2.0 * np.pi * 220.0 * t)
        + 0.05 * np.sin(2.0 * np.pi * 440.0 * t)
        + 0.004 * np.sin(2.0 * np.pi * 6500.0 * t)
    )
    noise = noise_amplitude * rng.normal(size=t.size)
    return (level * envelope * voiced + noise).astype(np.float32)


def _run_with_gil_heartbeat(fn: Any) -> tuple[Any, BaseException | None, float, int]:
    result_box: dict[str, Any] = {"value": None, "error": None}

    def runner() -> None:
        try:
            result_box["value"] = fn()
        except BaseException as exc:  # noqa: BLE001 - re-checked on main thread
            result_box["error"] = exc

    worker = threading.Thread(target=runner, name="gil-heartbeat-worker", daemon=True)
    worker.start()

    max_dt = 0.0
    samples = 0
    while worker.is_alive():
        t0 = time.perf_counter()
        time.sleep(0.002)
        dt = time.perf_counter() - t0
        if dt > max_dt:
            max_dt = dt
        samples += 1

    worker.join(timeout=5.0)
    assert not worker.is_alive()
    return result_box["value"], result_box["error"], max_dt, samples


def test_analyze_auto_eq_releases_gil_for_main_thread_heartbeats() -> None:
    audio = _make_harmonic_speech(seconds=3.0)
    token = CancelToken()

    result, error, max_dt, samples = _run_with_gil_heartbeat(
        lambda: analyze_auto_eq(
            audio,
            SAMPLE_RATE,
            "broadcast",
            chain_settings={"compressor_enabled": False, "limiter_enabled": False},
            cancel_token=token,
        )
    )

    assert error is None
    assert result is not None
    _eq_settings, validation = result
    assert validation.passed
    assert samples >= 1
    assert max_dt < MAX_HEARTBEAT_DT_SECONDS, f"GIL heartbeat stalled for {max_dt * 1000:.1f} ms"


def test_analyze_voice_setup_releases_gil_for_main_thread_heartbeats() -> None:
    noise = _make_noise(seconds=2.0)
    voice = _make_voice(seconds=6.0)
    request = VoiceSetupRequest(
        noise,
        voice,
        SAMPLE_RATE,
        "broadcast",
        vad_available=False,
        raw_noise_audio=noise,
        raw_speech_audio=voice,
    )
    token = CancelToken()

    result, error, max_dt, samples = _run_with_gil_heartbeat(
        lambda: analyze_voice_setup(request, cancel_token=token)
    )

    assert error is None
    assert isinstance(result, dict)
    assert samples >= 1
    assert max_dt < MAX_HEARTBEAT_DT_SECONDS, f"GIL heartbeat stalled for {max_dt * 1000:.1f} ms"


def test_analyze_auto_eq_cancel_token_raises_analysis_cancelled_promptly() -> None:
    audio = _make_harmonic_speech(seconds=3.0)
    pre_cancelled = CancelToken()
    pre_cancelled.cancel()
    with pytest.raises(AnalysisCancelled):
        analyze_auto_eq(
            audio,
            SAMPLE_RATE,
            "broadcast",
            chain_settings={"compressor_enabled": False, "limiter_enabled": False},
            cancel_token=pre_cancelled,
        )


def test_analyze_voice_setup_cancel_token_cancels_mid_run_promptly() -> None:
    noise = _make_noise(seconds=2.0)
    voice = _make_voice(seconds=6.0)
    request = VoiceSetupRequest(
        noise,
        voice,
        SAMPLE_RATE,
        "broadcast",
        vad_available=False,
        raw_noise_audio=noise,
        raw_speech_audio=voice,
    )
    token = CancelToken()
    progress_seen = threading.Event()
    result_box: dict[str, BaseException | None] = {"error": None}

    def on_progress(_stage: str, _percent: int) -> None:
        progress_seen.set()

    def runner() -> None:
        try:
            analyze_voice_setup(request, cancel_token=token, progress_callback=on_progress)
        except BaseException as exc:  # noqa: BLE001 - asserted below
            result_box["error"] = exc

    worker = threading.Thread(target=runner, name="voice-setup-cancel-worker", daemon=True)
    worker.start()

    assert progress_seen.wait(timeout=10.0), "voice setup did not report progress before timeout"
    cancelled_at = time.perf_counter()
    token.cancel()
    worker.join(timeout=5.0)
    cancel_elapsed = time.perf_counter() - cancelled_at

    assert not worker.is_alive(), "voice setup did not stop within 5 s of cancel()"
    assert isinstance(result_box["error"], AnalysisCancelled)
    assert cancel_elapsed < 3.0, f"cancellation took {cancel_elapsed:.2f} s"
