"""Room-noise reference quality and cross-capture consistency analysis.

Computations run in the native Rust core (``mic_eq_core``); this module
preserves the Python dataclasses and wrapper signatures expected by callers
and tests.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Mapping

from .. import mic_eq_core as _core
from ..array_utils import FloatBuffer, as_f64_array, clip_scalar

MIN_NOISE_DURATION_S = 1.5
OCTAVE_CENTERS_HZ = as_f64_array(
    [125.0, 250.0, 500.0, 1000.0, 2000.0, 4000.0, 8000.0]
)
SILENT_REFERENCE_REASON = "room-noise capture is silent"
SILENT_REFERENCE_GUIDANCE = (
    "No background noise came through. That is normal when a headset or its "
    "software mutes the microphone between words; otherwise check the microphone."
)


@dataclass(frozen=True)
class CaptureMetadata:
    """Identity and timing attached to one calibration capture."""

    captured_at_unix_s: float | None = None
    input_device: str | None = None
    sample_rate: int | None = None
    channel_mode: str | None = None
    channel_count: int | None = None

    @classmethod
    def coerce(
        cls,
        value: CaptureMetadata | Mapping[str, Any] | None,
    ) -> CaptureMetadata:
        if value is None:
            return cls()
        if isinstance(value, cls):
            return value
        if not isinstance(value, Mapping):
            raise TypeError("capture metadata must be a mapping or CaptureMetadata")

        timestamp = value.get("captured_at_unix_s")
        sample_rate = value.get("sample_rate")
        channel_count = value.get("channel_count")
        return cls(
            captured_at_unix_s=(
                float(timestamp)
                if timestamp is not None and math.isfinite(float(timestamp))
                else None
            ),
            input_device=_clean_optional_text(value.get("input_device")),
            sample_rate=int(sample_rate) if sample_rate is not None else None,
            channel_mode=_clean_optional_text(value.get("channel_mode")),
            channel_count=int(channel_count) if channel_count is not None else None,
        )


@dataclass
class NoiseReferenceAnalysis:
    """Quality decision plus spectra used by downstream reliability logic."""

    status: str
    quality_score: float
    usable: bool
    conservative: bool
    reasons: list[str]
    guidance: list[str]
    metrics: dict[str, Any]
    frequencies: FloatBuffer
    explicit_spectrum_db: FloatBuffer
    conservative_spectrum_db: FloatBuffer
    in_capture_spectrum_db: FloatBuffer | None = None
    conservative_noise_rms_db: float = -120.0
    must_recapture: bool = False

    def diagnostics(self) -> dict[str, Any]:
        """Return a serialization-friendly quality report."""
        return {
            "status": self.status,
            "quality_score": self.quality_score,
            "usable": self.usable,
            "conservative": self.conservative,
            "reasons": list(self.reasons),
            "guidance": list(self.guidance),
            "metrics": dict(self.metrics),
        }


@dataclass
class _FrameAnalysis:
    frequencies: FloatBuffer
    spectra_db: Any
    median_spectrum_db: FloatBuffer
    frame_rms_db: FloatBuffer
    band_levels_db: Any
    rms_spread_db: float
    octave_stability_db: float
    spectral_flux_db: float
    frame_starts: FloatBuffer
    frame_size: int


def _clean_optional_text(value: object) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def capture_is_silent(audio: Any) -> bool:
    """Whether a capture holds no measurable signal, as a muted or self-gating input gives."""
    return _core.capture_is_silent(audio)


def _frame_analysis(
    audio: Any,
    sample_rate: int,
    *,
    frame_size: int | None = None,
    hamming_window: bool = False,
) -> _FrameAnalysis | None:
    raw = _core.noise_frame_analysis(
        audio,
        int(sample_rate),
        frame_size=int(frame_size) if frame_size is not None else None,
        hamming_window=bool(hamming_window),
    )
    if raw is None:
        return None
    return _FrameAnalysis(**raw)


def _interpolate_vad(
    probabilities: Any | None,
    frame_starts: Any,
    frame_size: int,
    sample_rate: int,
) -> FloatBuffer | None:
    """Map 32 ms Silero posteriors onto analysis-frame centres in samples."""
    return _core.noise_interpolate_vad(
        probabilities,
        frame_starts,
        int(frame_size),
        int(sample_rate),
    )


def _quality_mean(components: list[tuple[float, float]]) -> float:
    return _core.noise_quality_mean(components)


_DEFAULT_QUALITY_MEAN = _quality_mean


def _metadata_mismatches(
    noise: CaptureMetadata,
    speech: CaptureMetadata,
    sample_rate: int,
) -> tuple[list[str], float | None]:
    return _core.noise_metadata_mismatches(noise, speech, int(sample_rate))


def analyze_noise_reference(
    noise_audio: Any,
    speech_audio: Any | None,
    sample_rate: int,
    *,
    noise_metadata: CaptureMetadata | Mapping[str, Any] | None = None,
    speech_metadata: CaptureMetadata | Mapping[str, Any] | None = None,
    noise_vad_probabilities: Any | None = None,
    speech_vad_probabilities: Any | None = None,
) -> NoiseReferenceAnalysis:
    """Assess a room-noise capture and derive a conservative noise spectrum."""
    noise_meta = CaptureMetadata.coerce(noise_metadata)
    speech_meta = CaptureMetadata.coerce(speech_metadata)
    result = _core.analyze_noise_reference(
        noise_audio,
        speech_audio,
        int(sample_rate),
        noise_metadata=noise_meta,
        speech_metadata=speech_meta,
        noise_vad_probabilities=noise_vad_probabilities,
        speech_vad_probabilities=speech_vad_probabilities,
    )
    components = result.pop("quality_components")
    if _quality_mean is not _DEFAULT_QUALITY_MEAN:
        score = float(_quality_mean(components))
        status = result["status"]
        if status == "invalid":
            score = min(score, 0.20)
        elif status == "questionable":
            score = min(score, 0.64)
        result["quality_score"] = float(clip_scalar(score, 0.0, 1.0))
    return NoiseReferenceAnalysis(**result)
