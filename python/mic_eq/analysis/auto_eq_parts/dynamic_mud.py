"""Conservative low-mid dynamic mud detector and proposer for Auto-EQ.

Delegates filtering, envelope estimation, FFT autocorrelation F0 detection,
and mud band proposal to the native Rust core (``mic_eq_core``).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from ...array_utils import FloatBuffer
from ...mic_eq_core import (
    detector_envelope_db as _native_detector_envelope_db,
    filter_biquad as _native_filter_biquad,
    propose_dynamic_mud_band as _native_propose_dynamic_mud_band,
    rbj_bandpass_coeffs as _native_rbj_bandpass_coeffs,
)


def _rbj_bandpass_coeffs(
    frequency_hz: float,
    q: float,
    sample_rate: float,
) -> tuple[FloatBuffer, FloatBuffer]:
    """Return constant-0-dB-peak RBJ BandPass coefficients matching ``eq.rs``/``biquad.rs``."""
    return _native_rbj_bandpass_coeffs(frequency_hz, q, sample_rate)


def _filter_biquad(
    audio: Any,
    b: Any,
    a: Any,
) -> FloatBuffer:
    """Filter 1-D audio with a second-order DF2T IIR section in the native Rust core."""
    return _native_filter_biquad(audio, b, a)


def _detector_envelope_db(
    audio: Any,
    sample_rate: float,
    frequency_hz: float,
    q: float,
    attack_ms: float,
    release_ms: float,
    frame_ends: Any,
    frame_size: int | None = None,
) -> FloatBuffer:
    """Estimate the ``eq.rs`` dynamic sidechain envelope level (dBFS) per frame."""
    return _native_detector_envelope_db(
        audio,
        sample_rate,
        frequency_hz,
        q,
        attack_ms,
        release_ms,
        frame_ends,
        frame_size=frame_size,
    )


def propose_dynamic_mud_band(
    audio_data: Any,
    sample_rate: float,
    freqs: Any,
    measured_db: Any,
    target_db: Any,
    eq_settings: Mapping[str, Any],
    vad_probabilities: Any | None = None,
) -> dict[str, Any] | None:
    """Propose a conservative dynamic cut for bursty low-mid proximity boom/mud.

    Returns a JSON-serializable proposal dict targeting tone band 1, or ``None``
    when static Auto-EQ abstains, capture confidence/SNR is insufficient, or the
    recording lacks clear low-mid excess plus bursty surges.
    """
    return _native_propose_dynamic_mud_band(
        audio_data,
        sample_rate,
        freqs,
        measured_db,
        target_db,
        eq_settings,
        vad_probabilities=vad_probabilities,
    )


__all__ = ["propose_dynamic_mud_band"]
