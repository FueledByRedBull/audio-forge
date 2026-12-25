"""PyO3 boundary contracts for typed native EQ filters and asset-backed simulators.

Pure Rust EQ filter-type, slope, offline-chain, and RNNoise gate/suppressor
tests live in ``rust-core/src/dsp/migrated_eq_tests.rs`` and
``rust-core/src/dsp/eq.rs``.
"""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from mic_eq import (
    AudioProcessor,
    eq_magnitude_response_v2,
)
from mic_eq.config import EQSettings
from mic_eq.mic_eq_core import (
    configure_deepfilter_runtime_paths,
    simulate_auto_eq_chain,
    simulate_eq_v2,
    simulate_gate_suppressor_order,
)


def _typed_default_bands() -> list[tuple[str, float, float, float, int, bool]]:
    return [
        (
            band.filter_type,
            band.frequency_hz,
            band.gain_db,
            band.q,
            band.slope_db_per_octave,
            band.enabled,
        )
        for band in EQSettings().bands
    ]


def _call_typed_eq_boundary(entrypoint, bands):
    audio = np.zeros(480, dtype=np.float32)
    if entrypoint == "response":
        return eq_magnitude_response_v2([1000.0], bands, 48_000.0)
    if entrypoint == "render":
        return simulate_eq_v2(audio, 48_000.0, bands)
    if entrypoint in {"chain", "chain_layers"}:
        settings = {"eq_bands_v2": bands} if entrypoint == "chain" else {
            "eq_correction_bands_v2": _typed_default_bands(), "eq_tone_bands_v2": bands,
        }
        legacy = [(b.frequency_hz, b.gain_db, b.q) for b in EQSettings().bands]
        return simulate_auto_eq_chain(audio, 48_000.0, legacy, settings)
    processor = AudioProcessor()
    before = [processor.get_eq_band_config(i) for i in range(10)]
    try:
        if entrypoint == "live":
            processor.apply_eq_settings_v2(bands)
        else:
            processor.apply_eq_layers(_typed_default_bands(), bands)
        return [processor.get_eq_band_config(i) for i in range(10)]
    except (ValueError, TypeError):
        assert [processor.get_eq_band_config(i) for i in range(10)] == before
        raise
    finally:
        del processor


# Every entrypoint validates through the one native parse_eq_v2_bands: each kind runs on the
# cheapest entrypoint, and one kind on each of the others proves it reaches that parser.
@pytest.mark.parametrize(
    ("invalid", "entrypoint"),
    [
        *((kind, "response") for kind in ("type", "slope", "nan", "infinite_gain", "q", "nyquist", "length")),
        *(("type", entrypoint) for entrypoint in ("render", "chain", "chain_layers", "live", "live_layers")),
    ],
)
def test_typed_eq_entrypoints_share_rejection_contract(entrypoint, invalid):
    bands = _typed_default_bands()
    band = ["bell", 1000.0, 0.0, 1.0, 12, False]
    if invalid == "type":
        band[0] = "unknown"
    elif invalid == "slope":
        band[4] = 18
    elif invalid == "nan":
        band[1] = float("nan")
    elif invalid == "infinite_gain":
        band[2] = float("inf")
    elif invalid == "q":
        band[3] = 0.0
    elif invalid == "nyquist":
        band[1] = 24_000.0
    bands[4] = tuple(band)
    if invalid == "length":
        bands.pop()
    with pytest.raises(ValueError):
        _call_typed_eq_boundary(entrypoint, bands)


# Every filter type through the response (pass types: see the cutoff test below) and the live
# round trip; the silent renders only prove each entrypoint accepts a typed band, so bell is enough.
@pytest.mark.parametrize(
    ("filter_type", "entrypoint"),
    [
        *((filter_type, "response") for filter_type in ("bell", "notch", "high_shelf", "low_shelf")),
        *((filter_type, "live") for filter_type in ("bell", "notch", "high_pass", "low_pass", "high_shelf", "low_shelf")),
        *(("bell", entrypoint) for entrypoint in ("render", "chain", "chain_layers", "live_layers")),
    ],
)
def test_typed_eq_entrypoints_accept_every_filter(entrypoint, filter_type):
    bands = _typed_default_bands()
    bands[4] = (filter_type, 1000.0, 0.0, 1.0, 12, True)
    result: Any = _call_typed_eq_boundary(entrypoint, bands)
    if entrypoint == "response":
        # A notch nulls its centre, the others are flat at zero gain.
        expected = {"notch": -200.0}.get(filter_type, 0.0)
        assert result == [pytest.approx(expected, abs=1e-3)]
    elif entrypoint == "render":
        assert result["sample_count"] == 480
        assert result["non_finite_output"] is False
    elif entrypoint in {"chain", "chain_layers"}:
        assert result["processed_samples"] == 480
        assert result["non_finite_output"] is False
    else:
        assert result[4] == bands[4]


def test_typed_native_eq_api_round_trips_every_runtime_field() -> None:
    processor = AudioProcessor()
    bands = _typed_default_bands()
    bands[0] = ("high_pass", 70.0, 0.0, 1.41, 36, True)
    bands[4] = ("notch", 2100.0, 0.0, 7.5, 12, True)
    bands[9] = ("high_shelf", 16_000.0, 3.0, 0.8, 12, False)

    processor.apply_eq_settings_v2(bands)

    for index, expected in enumerate(bands):
        assert processor.get_eq_band_config(index) == expected


def test_typed_native_eq_api_rejects_unknown_type_and_odd_slope() -> None:
    processor = AudioProcessor()
    bands = _typed_default_bands()
    bands[4] = ("magic", 1000.0, 0.0, 1.0, 12, True)
    with pytest.raises(ValueError, match="unsupported EQ filter type"):
        processor.apply_eq_settings_v2(bands)

    bands[4] = ("high_pass", 1000.0, 0.0, 1.0, 18, True)
    with pytest.raises(ValueError, match="expected one of"):
        processor.apply_eq_settings_v2(bands)


def test_native_typed_eq_simulator_rejects_non_finite_audio() -> None:
    audio = np.asarray([0.0, np.nan], dtype=np.float32)

    with pytest.raises(ValueError, match="finite samples"):
        simulate_eq_v2(audio, 48_000.0, _typed_default_bands())


def test_yell_pause_speech_recovers_for_every_gate_and_suppressor(monkeypatch) -> None:
    root = Path(__file__).resolve().parents[2]
    model_dir = root / "models"
    if not (model_dir / "DeepFilterNet3_ort.afdf").exists():
        pytest.skip("local DeepFilter runtime assets are unavailable")

    dll_handle = None
    runtime_dir = root / "target" / "release"
    if os.name == "nt" and runtime_dir.exists():
        dll_handle = os.add_dll_directory(str(runtime_dir))
    monkeypatch.setenv("AUDIOFORGE_ENABLE_DEEPFILTER", "1")
    configure_deepfilter_runtime_paths(None, str(model_dir))

    sample_rate = 48_000
    time = np.arange(sample_rate, dtype=np.float32) / sample_rate
    normal = (
        0.07 * np.sin(2.0 * np.pi * 180.0 * time)
        + 0.025 * np.sin(2.0 * np.pi * 720.0 * time)
    ).astype(np.float32)
    yell = np.clip(normal[: sample_rate // 2] * 12.0, -0.98, 0.98)
    audio = np.concatenate((yell, np.zeros(sample_rate * 2, np.float32), normal))
    block_count = math.ceil(audio.size / 480)
    vad = [0.01] * block_count
    for index in range(math.ceil(yell.size / 480)):
        vad[index] = 0.99
    normal_start = yell.size + sample_rate * 2
    for index in range(normal_start // 480, block_count):
        vad[index] = 0.99

    for model, latency in (
        ("rnnoise", 480),
        ("deepfilter-ll", 480),
        ("deepfilter", 1440),
    ):
        for gate_mode in range(3):
            try:
                result = simulate_gate_suppressor_order(
                    audio,
                    vad,
                    False,
                    1.0,
                    {
                        "noise_model": model,
                        "gate_mode": gate_mode,
                        "gate_threshold_db": -45.0,
                    },
                )
            except RuntimeError as error:
                pytest.skip(f"{model} runtime unavailable: {error}")
            output = np.asarray(result["output_audio"], dtype=np.float32)
            resumed = output[-sample_rate // 2 :]
            assert output.size == audio.size
            assert np.all(np.isfinite(output))
            assert np.sqrt(np.mean(resumed.astype(np.float64) ** 2)) > 1.0e-4
            assert len(result["gate_gain"]) == block_count
            assert result["suppressor_latency_samples"] == latency
            assert result["noise_model"] == model
            assert result["gate_mode"] == gate_mode

    if dll_handle is not None:
        dll_handle.close()
