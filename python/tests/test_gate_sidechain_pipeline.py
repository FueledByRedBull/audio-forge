"""Native contracts for the retained gated-input suppressor ordering."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

from mic_eq.mic_eq_core import (
    configure_deepfilter_runtime_paths,
    simulate_gate_suppressor_order,
)

MODELS_DIR = Path(__file__).resolve().parents[2] / "models"


@pytest.fixture(autouse=True)
def _bundled_deepfilter_models():
    """Register the repo's bundled DeepFilter models when present and clear on teardown."""
    has_models = (
        (MODELS_DIR / "DeepFilterNet3_ll_ort.afdf").is_file()
        and (MODELS_DIR / "DeepFilterNet3_ort.afdf").is_file()
    )
    if not has_models:
        yield
        return
    configure_deepfilter_runtime_paths(None, str(MODELS_DIR))
    try:
        yield
    finally:
        configure_deepfilter_runtime_paths(None, None)

MODELS = [
    "rnnoise",
    *[pytest.param(model, marks=pytest.mark.skipif(
        os.environ.get("AUDIOFORGE_ENABLE_DEEPFILTER", "").strip().lower() not in {"1", "true", "yes", "on"},
        reason="DeepFilter runtime must be explicitly enabled",
    )) for model in ("deepfilter-ll", "deepfilter")],
]


def _capture() -> np.ndarray:
    time = np.arange(28_800) / 48_000.0
    level = np.where((time >= 0.12) & (time < 0.37), 0.08, 0.001)
    return (0.00001 + level * np.sin(2.0 * np.pi * 257.0 * time)).astype(np.float32)


def _render(audio: np.ndarray, *, enabled: bool, strength: float,
            mode: int = 0, available: bool = False, suppressor_first: bool = False,
            model: str = "rnnoise") -> dict:
    return simulate_gate_suppressor_order(
        audio, [0.9 if 12 <= frame < 37 else 0.1 for frame in range((audio.size + 479) // 480)],
        suppressor_first, strength,
        {"noise_model": model, "gate_enabled": enabled, "gate_mode": mode,
         "gate_threshold_db": -40.0, "gate_attack_ms": 10.0, "gate_release_ms": 100.0,
         "vad_available": available, "return_dry_audio": not suppressor_first},
    )


# Threshold-only mode (0) never reads the VAD availability flag, so `True` repeats `False` there.
AVAILABLE_AND_MODE = [(False, 0), (False, 1), (False, 2), (True, 1), (True, 2)]


@pytest.mark.parametrize(("available", "mode"), AVAILABLE_AND_MODE)
@pytest.mark.parametrize("strength", [0.0, 0.37, 1.0])
@pytest.mark.parametrize("model", MODELS)
def test_gated_neural_input_preserves_incumbent_order(mode, available, strength, model):
    result = _render(_capture(), enabled=True, strength=strength, mode=mode,
                     available=available, model=model)
    gated_input = np.asarray(result["dry_audio"], dtype=np.float32)
    original_order = _render(gated_input, enabled=False, strength=strength, model=model)
    expected_latency = 1440 if model == "deepfilter" else 480
    assert result["suppressor_latency_samples"] == original_order["suppressor_latency_samples"] == expected_latency
    if model == "deepfilter" or strength == 0.0:
        np.testing.assert_array_equal(result["output_audio"], original_order["output_audio"])
    else:
        # The Rust simulator regression independently renders the original
        # public gate/suppressor path and checks the exact compensation in all
        # modes, including partial EOF. This boundary also retains the exact
        # gated dry input and checks the wet-only amplification bound.
        dry = _render(_capture(), enabled=True, strength=0.0, mode=mode,
                      available=available, model=model)
        np.testing.assert_array_equal(gated_input, dry["output_audio"])
        wet = _render(gated_input, enabled=False, strength=1.0, model=model)
        original_wet = np.asarray(wet["output_audio"], dtype=np.float32)
        maximum_wet = original_wet / np.float32(10.0 ** (-36.0 / 20.0))
        dry_mix = np.float32(1.0 - strength) * gated_input
        low = np.float32(strength) * np.minimum(original_wet, maximum_wet) + dry_mix
        high = np.float32(strength) * np.maximum(original_wet, maximum_wet) + dry_mix
        actual = np.asarray(result["output_audio"], dtype=np.float32)
        tolerance = 8.0 * np.finfo(np.float32).eps * np.maximum(np.abs(low), np.abs(high))
        assert np.all(actual >= low - tolerance)
        assert np.all(actual <= high + tolerance)


# Plain deepfilter only: for the other models the incumbent-order test makes the same
# dry-audio equality check at strengths 0.37 and 1.0.
@pytest.mark.parametrize(("available", "mode"), AVAILABLE_AND_MODE)
@pytest.mark.parametrize("model", MODELS[-1:])
def test_strength_zero_retains_exact_original_gate_output(mode, available, model):
    result = _render(_capture(), enabled=True, strength=0.0, mode=mode, available=available, model=model)
    np.testing.assert_array_equal(result["output_audio"], result["dry_audio"])


@pytest.mark.parametrize("strength", [0.0, 0.37, 1.0])
@pytest.mark.parametrize("model", MODELS)
def test_gate_off_keeps_plain_suppressor_identity(strength, model):
    audio = _capture()[:-137]
    reference = _render(audio, enabled=False, strength=strength, suppressor_first=True, model=model)
    result = _render(audio, enabled=False, strength=strength, model=model)
    np.testing.assert_array_equal(result["output_audio"], reference["output_audio"])
    expected_latency = 1440 if model == "deepfilter" else 480
    assert result["suppressor_latency_samples"] == reference["suppressor_latency_samples"] == expected_latency
