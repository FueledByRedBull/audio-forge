"""Deterministic, source-generated labeled corpus for de-esser evaluation.

The waveforms are generated from mathematical signals and seeded noise. No
recorded voice, biometric material, or third-party audio is redistributed.
Corpus specifications and generated samples are dedicated to the public
domain under CC0-1.0; project code remains under the repository license.

This corpus is a reproducible engineering fixture. It does not substitute for
human listening tests or prove perceptual quality on real speakers.
"""

from __future__ import annotations

from array import array
from dataclasses import dataclass
from functools import lru_cache
import math
import random

from ..array_utils import FloatBuffer, as_f64_array, clip_scalar

CORPUS_VERSION = "audioforge-generated-deesser-corpus-v1"
CORPUS_LICENSE = "CC0-1.0"
EVENT_INTERVALS_S = (
    (0.62, 0.84),
    (1.43, 1.67),
    (2.31, 2.55),
    (3.22, 3.47),
    (4.13, 4.38),
)


@dataclass(frozen=True)
class DeEsserCorpusCase:
    """One generated clip and its clip/frame label specification."""

    name: str
    sample_rate: int
    voice_hz: float
    distance_scale: float
    condition: str
    sibilant_kind: str | None
    needs_deesser: bool
    seed: int


@dataclass
class GeneratedDeEsserCase:
    """Generated samples, VAD evidence, and event intervals."""

    specification: DeEsserCorpusCase
    noise_audio: FloatBuffer
    speech_audio: FloatBuffer
    vad_probabilities: FloatBuffer
    event_intervals_s: tuple[tuple[float, float], ...]


def _case_matrix() -> tuple[DeEsserCorpusCase, ...]:
    cases: list[DeEsserCorpusCase] = []
    seed = 5200
    for sample_rate in (44_100, 48_000):
        for voice_label, voice_hz in (("low", 105.0), ("mid", 155.0), ("high", 220.0)):
            for distance_label, distance_scale in (("near", 1.0), ("far", 0.55)):
                for kind in ("s", "sh"):
                    cases.append(
                        DeEsserCorpusCase(
                            name=(
                                f"{voice_label}-{distance_label}-{kind}-{sample_rate}"
                            ),
                            sample_rate=sample_rate,
                            voice_hz=voice_hz,
                            distance_scale=distance_scale,
                            condition="clean",
                            sibilant_kind=kind,
                            needs_deesser=True,
                            seed=seed,
                        )
                    )
                    seed += 1

                negative_conditions = (
                    ("clean", None),
                    ("bright", None),
                    ("hiss", None),
                    ("hvac", None),
                    ("transient", None),
                    ("fricative_f", "f"),
                )
                for condition, kind in negative_conditions:
                    cases.append(
                        DeEsserCorpusCase(
                            name=(
                                f"{voice_label}-{distance_label}-{condition}-"
                                f"{sample_rate}"
                            ),
                            sample_rate=sample_rate,
                            voice_hz=voice_hz,
                            distance_scale=distance_scale,
                            condition=condition,
                            sibilant_kind=kind,
                            needs_deesser=False,
                            seed=seed,
                        )
                    )
                    seed += 1
    return tuple(cases)


CORPUS_CASES = _case_matrix()


_STFT_BLOCK_SIZE = 4096
_STFT_HOP = _STFT_BLOCK_SIZE // 2


@lru_cache(maxsize=4)
def _fft_plan(
    size: int,
) -> tuple[tuple[int, ...], tuple[tuple[float, ...], ...], tuple[tuple[float, ...], ...]]:
    bits = size.bit_length() - 1
    bit_rev = [0] * size
    for i in range(size):
        rev = 0
        x = i
        for _ in range(bits):
            rev = (rev << 1) | (x & 1)
            x >>= 1
        bit_rev[i] = rev
    stage_cos: list[tuple[float, ...]] = []
    stage_sin: list[tuple[float, ...]] = []
    length = 2
    while length <= size:
        half = length >> 1
        step = -2.0 * math.pi / length
        stage_cos.append(tuple(math.cos(step * j) for j in range(half)))
        stage_sin.append(tuple(math.sin(step * j) for j in range(half)))
        length <<= 1
    return tuple(bit_rev), tuple(stage_cos), tuple(stage_sin)


@lru_cache(maxsize=4)
def _sqrt_hann_window(size: int) -> tuple[float, ...]:
    return tuple(math.sin(math.pi * (i + 0.5) / size) for i in range(size))


def _fft_inplace(re: list[float], im: list[float], *, inverse: bool) -> None:
    size = len(re)
    bit_rev, stage_cos, stage_sin = _fft_plan(size)
    for i in range(size):
        j = bit_rev[i]
        if j > i:
            re[i], re[j] = re[j], re[i]
            im[i], im[j] = im[j], im[i]
    length = 2
    stage_idx = 0
    while length <= size:
        half = length >> 1
        cos_tbl = stage_cos[stage_idx]
        sin_tbl = stage_sin[stage_idx]
        for start in range(0, size, length):
            for offset in range(half):
                idx1 = start + offset
                idx2 = idx1 + half
                wr = cos_tbl[offset]
                wi = -sin_tbl[offset] if inverse else sin_tbl[offset]
                xr = re[idx2]
                xi = im[idx2]
                tr = wr * xr - wi * xi
                ti = wr * xi + wi * xr
                ur = re[idx1]
                ui = im[idx1]
                re[idx1] = ur + tr
                im[idx1] = ui + ti
                re[idx2] = ur - tr
                im[idx2] = ui - ti
        length <<= 1
        stage_idx += 1
    if inverse:
        inv_size = 1.0 / size
        for i in range(size):
            re[i] *= inv_size
            im[i] *= inv_size


def _hanning(length: int) -> list[float]:
    if length <= 0:
        return []
    if length == 1:
        return [1.0]
    denom = float(length - 1)
    return [0.5 - 0.5 * math.cos(2.0 * math.pi * i / denom) for i in range(length)]


def _band_limited_noise(
    rng: random.Random,
    sample_count: int,
    sample_rate: int,
    low_hz: float,
    high_hz: float,
) -> list[float]:
    if sample_count <= 0:
        return []
    block_size = _STFT_BLOCK_SIZE
    hop = _STFT_HOP
    half = block_size >> 1
    transition_hz = max(150.0, 0.08 * (high_hz - low_hz))
    taper = [0.0] * block_size
    bin_hz = sample_rate / float(block_size)
    for k in range(half + 1):
        freq = k * bin_hz
        lower = clip_scalar((freq - low_hz) / transition_hz, 0.0, 1.0)
        upper = clip_scalar((high_hz - freq) / transition_hz, 0.0, 1.0)
        gain = math.sin(0.5 * math.pi * lower) * math.sin(0.5 * math.pi * upper)
        taper[k] = gain
        if 0 < k < half:
            taper[block_size - k] = gain

    window = _sqrt_hann_window(block_size)
    n_frames = (sample_count + hop - 1) // hop + 1
    padded_len = (n_frames - 1) * hop + block_size
    padded = [0.0] * hop
    padded.extend(rng.gauss(0.0, 1.0) for _ in range(sample_count))
    padded.extend([0.0] * (padded_len - hop - sample_count))
    out = [0.0] * padded_len
    re = [0.0] * block_size
    im = [0.0] * block_size
    for frame_idx in range(n_frames):
        start = frame_idx * hop
        for i in range(block_size):
            re[i] = padded[start + i] * window[i]
            im[i] = 0.0
        _fft_inplace(re, im, inverse=False)
        for k in range(block_size):
            gain = taper[k]
            re[k] *= gain
            im[k] *= gain
        _fft_inplace(re, im, inverse=True)
        for i in range(block_size):
            out[start + i] += re[i] * window[i]

    filtered = out[hop : hop + sample_count]
    rms = math.sqrt(sum(v * v for v in filtered) / sample_count)
    scale = 1.0 / max(rms, 1e-9)
    return [v * scale for v in filtered]


def _event_mask(
    time_s: list[float],
    intervals: tuple[tuple[float, float], ...],
) -> list[float]:
    mask = [0.0] * len(time_s)
    for start_s, end_s in intervals:
        indices = [i for i, t in enumerate(time_s) if start_s <= t < end_s]
        count = len(indices)
        if count == 0:
            continue
        win = _hanning(max(3, count))
        for offset, idx in enumerate(indices):
            mask[idx] = win[offset]
    return mask


def generate_deesser_case(
    specification: DeEsserCorpusCase,
    *,
    duration_s: float = 5.0,
) -> GeneratedDeEsserCase:
    """Generate one deterministic corpus case."""
    sample_rate = specification.sample_rate
    sample_count = int(round(duration_s * sample_rate))
    inv_sr = 1.0 / float(sample_rate)
    time_s = [i * inv_sr for i in range(sample_count)]
    rng = random.Random(specification.seed)

    voice_envelope = [
        (1.0 if (t % 0.55) < 0.40 else 0.025)
        * (0.72 + 0.28 * math.sin(2.0 * math.pi * 1.7 * t) ** 2)
        for t in time_s
    ]
    fundamental = specification.voice_hz
    harmonics: list[tuple[float, float, float]] = []
    for harmonic in range(1, 10):
        harmonic_hz = fundamental * harmonic
        if harmonic_hz >= sample_rate * 0.45:
            break
        formant_weight = (
            1.0
            / harmonic
            * (
                1.0
                + 1.8 * math.exp(-0.5 * ((harmonic_hz - 700.0) / 260.0) ** 2)
                + 1.2 * math.exp(-0.5 * ((harmonic_hz - 2200.0) / 520.0) ** 2)
            )
        )
        harmonics.append((formant_weight, 2.0 * math.pi * harmonic_hz, 0.17 * harmonic))

    voice = [
        sum(weight * math.sin(omega * t + phase) for weight, omega, phase in harmonics)
        for t in time_s
    ]
    max_abs_voice = max((abs(v) for v in voice), default=0.0)
    voice_scale = 0.095 * specification.distance_scale / max(max_abs_voice, 1e-9)
    speech = [voice_scale * env * v for env, v in zip(voice_envelope, voice, strict=True)]

    event_intervals = EVENT_INTERVALS_S if specification.sibilant_kind in {"s", "sh"} else ()
    event_envelope = _event_mask(time_s, EVENT_INTERVALS_S)
    if specification.sibilant_kind == "s":
        event_noise = _band_limited_noise(
            rng,
            sample_count,
            sample_rate,
            5200.0,
            min(10_500.0, sample_rate * 0.46),
        )
        gain = 0.10 * specification.distance_scale
        for i in range(sample_count):
            speech[i] += gain * event_envelope[i] * event_noise[i]
    elif specification.sibilant_kind == "sh":
        event_noise = _band_limited_noise(
            rng,
            sample_count,
            sample_rate,
            3600.0,
            min(8200.0, sample_rate * 0.46),
        )
        gain = 0.085 * specification.distance_scale
        for i in range(sample_count):
            speech[i] += gain * event_envelope[i] * event_noise[i]
    elif specification.sibilant_kind == "f":
        event_noise = _band_limited_noise(
            rng,
            sample_count,
            sample_rate,
            1800.0,
            min(6500.0, sample_rate * 0.44),
        )
        gain = 0.028 * specification.distance_scale
        for i in range(sample_count):
            speech[i] += gain * event_envelope[i] * event_noise[i]

    if specification.condition == "bright":
        brightness = _band_limited_noise(
            rng,
            sample_count,
            sample_rate,
            4800.0,
            min(10_500.0, sample_rate * 0.46),
        )
        gain = 0.018 * specification.distance_scale
        for i in range(sample_count):
            speech[i] += gain * voice_envelope[i] * brightness[i]
    elif specification.condition == "hiss":
        hiss = _band_limited_noise(
            rng,
            sample_count,
            sample_rate,
            4300.0,
            min(11_000.0, sample_rate * 0.46),
        )
        for i in range(sample_count):
            speech[i] += 0.012 * hiss[i]
    elif specification.condition == "hvac":
        hvac_noise = _band_limited_noise(
            rng,
            sample_count,
            sample_rate,
            80.0,
            650.0,
        )
        omega_120 = 2.0 * math.pi * 120.0
        for i in range(sample_count):
            speech[i] += 0.018 * math.sin(omega_120 * time_s[i]) + 0.010 * hvac_noise[i]
    elif specification.condition == "transient":
        for event_s in (0.78, 1.91, 3.04, 4.17):
            start = int(event_s * sample_rate)
            length = min(int(0.018 * sample_rate), sample_count - start)
            if length > 0:
                win = _hanning(length)
                for offset in range(length):
                    speech[start + offset] += 0.13 * win[offset] * rng.gauss(0.0, 1.0)

    for i in range(sample_count):
        speech[i] += 0.0018 * rng.gauss(0.0, 1.0)
    noise_audio = array(
        "f", (0.0018 * rng.gauss(0.0, 1.0) for _ in range(int(3.0 * sample_rate)))
    )

    vad_window_samples = max(1, int(math.ceil(sample_rate * 512 / 16_000)))
    vad_count = int(math.ceil(sample_count / vad_window_samples))
    vad_times = [(i + 0.5) * vad_window_samples * inv_sr for i in range(vad_count)]
    max_time = (sample_count - 1) * inv_sr if sample_count > 0 else -1.0
    vad_probs: list[float] = []
    for t in vad_times:
        if sample_count == 0 or t < 0.0 or t > max_time:
            vad_voice = 0.0
        else:
            pos = t * sample_rate
            idx = int(pos)
            if idx >= sample_count - 1:
                vad_voice = voice_envelope[-1]
            else:
                frac = pos - idx
                vad_voice = voice_envelope[idx] * (1.0 - frac) + voice_envelope[idx + 1] * frac
        vad_probs.append(0.82 if vad_voice >= 0.20 else 0.06)
    if event_intervals:
        event_at_vad = _event_mask(vad_times, event_intervals)
        vad_probs = [
            0.18 if ev > 0.05 else prob
            for ev, prob in zip(event_at_vad, vad_probs, strict=True)
        ]

    return GeneratedDeEsserCase(
        specification=specification,
        noise_audio=noise_audio,
        speech_audio=array("f", (clip_scalar(v, -0.98, 0.98) for v in speech)),
        vad_probabilities=array("d", vad_probs),
        event_intervals_s=event_intervals,
    )


def labels_for_analysis_frames(
    generated: GeneratedDeEsserCase,
    frame_indices: object,
    *,
    hop_ms: float = 20.0,
    frame_ms: float = 40.0,
) -> array[int]:
    """Return binary labels at analysis-frame centres."""
    indices = as_f64_array(frame_indices)
    half_frame_s = frame_ms / 2000.0
    hop_s = hop_ms / 1000.0
    labels = array("q", [0] * len(indices))
    for i, idx in enumerate(indices):
        centre_s = idx * hop_s + half_frame_s
        for start_s, end_s in generated.event_intervals_s:
            if start_s <= centre_s < end_s:
                labels[i] = 1
                break
    return labels


__all__ = [
    "CORPUS_CASES",
    "CORPUS_LICENSE",
    "CORPUS_VERSION",
    "generate_deesser_case",
    "labels_for_analysis_frames",
]
