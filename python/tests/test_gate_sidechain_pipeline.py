"""PyO3 boundary contracts for `simulate_gate_suppressor_order`.

The full gated neural-input ordering/compensation matrix across RNNoise,
DeepFilterNetLL, and DeepFilterNet (plus strength=0 equality and partial-EOF
gate-off identity) lives in Rust
(`rust-core/src/dsp/migrated_dsp_tests.rs::gate_sidechain_tests`).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from mic_eq.mic_eq_core import (
    configure_deepfilter_runtime_paths,
    simulate_gate_suppressor_order,
)

MODELS_DIR = Path(__file__).resolve().parents[2] / "models"


def _short_capture(length: int) -> np.ndarray:
    time = np.arange(length, dtype=np.float64) / 48_000.0
    level = np.where((time >= 0.01) & (time < 0.03), 0.08, 0.001)
    return (0.00001 + level * np.sin(2.0 * np.pi * 257.0 * time)).astype(np.float32)


def _probabilities_for(audio: np.ndarray) -> list[float]:
    return [
        0.9 if 1 <= frame < 3 else 0.1
        for frame in range((audio.size + 479) // 480)
    ]


def test_simulate_gate_suppressor_order_boundary_contract() -> None:
    audio = _short_capture(480 * 4 + 137)
    probs = _probabilities_for(audio)

    # Dry-mix identity (strength=0.0) and returned dict schema.
    result = simulate_gate_suppressor_order(
        audio,
        probs,
        False,
        0.0,
        {
            "noise_model": "rnnoise",
            "gate_enabled": True,
            "gate_mode": 1,
            "gate_threshold_db": -40.0,
            "gate_attack_ms": 10.0,
            "gate_release_ms": 100.0,
            "vad_available": True,
            "return_dry_audio": True,
        },
    )
    assert {
        "output_audio",
        "dry_audio",
        "gate_gain",
        "gate_chatter_event_count",
        "gate_noise_floor_db",
        "gate_noise_floor_reliability",
        "noise_model",
        "gate_mode",
        "suppressor_latency_samples",
        "runtime_ms",
    }.issubset(result)
    assert result["noise_model"] == "rnnoise"
    assert result["gate_mode"] == 1
    assert result["suppressor_latency_samples"] == 480
    out = np.asarray(result["output_audio"])
    dry = np.asarray(result["dry_audio"])
    assert out.dtype == np.float32
    assert dry.dtype == np.float32
    assert out.shape == audio.shape
    np.testing.assert_array_equal(out, dry)

    # Gate-off order identity across the PyO3 boundary on a partial EOF clip.
    ref = simulate_gate_suppressor_order(
        audio,
        probs,
        True,
        0.5,
        {"noise_model": "rnnoise", "gate_enabled": False, "return_dry_audio": False},
    )
    cand = simulate_gate_suppressor_order(
        audio,
        probs,
        False,
        0.5,
        {"noise_model": "rnnoise", "gate_enabled": False, "return_dry_audio": False},
    )
    assert "dry_audio" not in ref
    assert ref["suppressor_latency_samples"] == cand["suppressor_latency_samples"] == 480
    np.testing.assert_array_equal(cand["output_audio"], ref["output_audio"])


@pytest.mark.parametrize(
    ("audio", "probs", "suppressor_first", "strength", "settings", "match"),
    [
        (
            np.zeros(480, dtype=np.float32),
            [0.5],
            False,
            -0.1,
            {"noise_model": "rnnoise"},
            "suppressor_strength",
        ),
        (
            np.zeros(480, dtype=np.float32),
            [0.5],
            False,
            1.1,
            {"noise_model": "rnnoise"},
            "suppressor_strength",
        ),
        (
            np.zeros(480, dtype=np.float32),
            [0.5],
            False,
            float("nan"),
            {"noise_model": "rnnoise"},
            "suppressor_strength",
        ),
        (
            np.asarray([0.0, float("nan")], dtype=np.float32),
            [0.5],
            False,
            0.5,
            {"noise_model": "rnnoise"},
            "finite samples",
        ),
        (
            np.zeros(480, dtype=np.float32),
            [0.5, 0.5],
            False,
            0.5,
            {"noise_model": "rnnoise"},
            "expected 1 finite VAD probabilities",
        ),
        (
            np.zeros(480, dtype=np.float32),
            [0.5],
            False,
            0.5,
            {"noise_model": "rnnoise", "gate_mode": 9},
            "unknown gate mode",
        ),
        (
            np.zeros(480, dtype=np.float32),
            [0.5],
            False,
            0.5,
            {"noise_model": "unknown-model"},
            "unknown noise model",
        ),
        (
            np.zeros(480, dtype=np.float32),
            [0.5],
            True,
            0.5,
            {"noise_model": "rnnoise", "return_dry_audio": True},
            "return_dry_audio requires suppressor_before_gate=false",
        ),
    ],
)
def test_simulate_gate_suppressor_order_validation_errors(
    audio: np.ndarray,
    probs: list[float],
    suppressor_first: bool,
    strength: float,
    settings: dict,
    match: str,
) -> None:
    with pytest.raises(ValueError, match=match):
        simulate_gate_suppressor_order(
            audio,
            probs,
            suppressor_first,
            strength,
            settings,
        )


def test_deepfilter_runtime_path_configuration_contract() -> None:
    has_models = (
        (MODELS_DIR / "DeepFilterNet3_ll_ort.afdf").is_file()
        and (MODELS_DIR / "DeepFilterNet3_ort.afdf").is_file()
    )
    if not has_models:
        pytest.skip("bundled DeepFilter models are not present")
    try:
        assert configure_deepfilter_runtime_paths(None, str(MODELS_DIR)) is None
    finally:
        assert configure_deepfilter_runtime_paths(None, None) is None
