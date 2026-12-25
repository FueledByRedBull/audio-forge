"""Focused contract tests for the native headroom helpers."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest

from mic_eq import mic_eq_core as native
from mic_eq.analysis import voice_setup
from mic_eq.config import Preset

NAN = float("nan")
INF = float("inf")


def test_flatten_chain_settings_defaults_and_key_order() -> None:
    flat = native.flatten_chain_settings(None)
    assert next(iter(flat)) == "return_output_audio"
    assert flat["return_output_audio"] is False
    assert flat["limiter_enabled"] is True
    assert flat["compressor_enabled"] is True
    assert flat["noise_model"] == "rnnoise"


def test_flatten_chain_settings_handles_shipped_preset_and_nested_overrides() -> None:
    chain: dict[str, Any] = {
        key: value
        for key, value in Preset().to_dict().items()
        if key in ("deesser", "compressor", "limiter", "gate", "suppressor")
    }
    chain.update(full_chain=True, input_pre_filtered=False, processing_mode="normal")
    flat = native.flatten_chain_settings(chain)
    assert flat["full_chain"] is True
    assert flat["input_pre_filtered"] is False
    assert flat["processing_mode"] == "normal"

    overridden = native.flatten_chain_settings(
        {
            "gate_mode": 2,
            "gate": {"gate_mode": 1},
            "limiter_enabled": False,
            "limiter": {"enabled": True},
        }
    )
    assert overridden["gate_mode"] == 2
    assert overridden["limiter_enabled"] is False


def test_flatten_chain_settings_copies_override_lists_and_rejects_bad_sections() -> None:
    probabilities = [0.5, 0.25]
    flat = native.flatten_chain_settings({"vad_probabilities": probabilities})
    assert flat["vad_probabilities"] == probabilities
    assert flat["vad_probabilities"] is not probabilities

    # Non-mapping sections are ignored safely; malformed scalar values raise cleanly.
    safe = native.flatten_chain_settings({"gate": 0, "gate_settings": {"gate_mode": 2}})
    assert safe["gate_mode"] == 2
    with pytest.raises((TypeError, ValueError)):
        native.flatten_chain_settings({"deesser": {"auto_amount": "x"}})
    with pytest.raises((TypeError, ValueError)):
        native.flatten_chain_settings({"limiter": {"ceiling_db": NAN}})


def test_band_array_eq_inputs_valid_and_invalid_cases() -> None:
    freqs = [80.0, 160.0, 320.0, 640.0, 1280.0, 2500.0, 5000.0, 8000.0, 12000.0, 16000.0]
    base = {"band_freqs": freqs, "band_gains": [1.0] * 10, "band_qs": [1.41] * 10}

    bands, enabled = native.band_array_eq_inputs(base)
    assert enabled is True
    assert len(bands) == 10

    _, disabled = native.band_array_eq_inputs({**base, "enabled": False})
    assert disabled is False
    _, disabled_alias = native.band_array_eq_inputs({**base, "eq_enabled": False})
    assert disabled_alias is False
    _, none_enabled = native.band_array_eq_inputs({**base, "enabled": None, "eq_enabled": False})
    assert none_enabled is True

    with pytest.raises(ValueError, match="10"):
        native.band_array_eq_inputs(
            {"band_freqs": freqs[:9], "band_gains": [0.0] * 10, "band_qs": [1.0] * 10}
        )

    with pytest.raises((TypeError, ValueError)):
        native.band_array_eq_inputs({**base, "band_freqs": ["bad", *freqs[1:]]})


def test_headroom_verdicts_thresholds_and_released_excess() -> None:
    names = native.NATIVE_SAFETY_METRICS
    assert isinstance(names, tuple) and len(names) == 3
    assert math.isfinite(native.HEADROOM_TARGET_DB)
    assert math.isfinite(native.LIMITER_GAIN_REDUCTION_WARN_DB)
    assert math.isfinite(native.TRUE_PEAK_GAIN_REDUCTION_WARN_DB)

    safe_reading = {names[0]: 2.5, names[1]: 0.0, names[2]: 0.0}
    assert native.is_headroom_safe(safe_reading) is True
    expected_safe_excess = max(
        native.HEADROOM_TARGET_DB - 2.5,
        0.0 - native.LIMITER_GAIN_REDUCTION_WARN_DB,
        0.0 - native.TRUE_PEAK_GAIN_REDUCTION_WARN_DB,
    )
    assert native.headroom_excess_db(safe_reading) == pytest.approx(expected_safe_excess)
    assert native.safety_metric_problems(safe_reading) == []
    assert voice_setup._released_excess_db(safe_reading) == pytest.approx(expected_safe_excess)

    unsafe_reading = {names[0]: 0.5, names[1]: 1.5, names[2]: 1.0}
    assert native.is_headroom_safe(unsafe_reading) is False
    assert native.headroom_excess_db(unsafe_reading) > 0.0
    assert native.safety_metric_problems(unsafe_reading) == []
    assert voice_setup._released_excess_db(unsafe_reading) > 0.0

    with pytest.raises(AttributeError):
        native.is_headroom_safe(None)  # type: ignore[arg-type]

    bad_readings: tuple[dict[str, Any], ...] = (
        {},
        {names[0]: NAN, names[1]: 0.0, names[2]: 0.0},
        {names[0]: 2.0, names[1]: INF, names[2]: 0.0},
        {names[0]: 2.0, names[1]: np.float32("nan"), names[2]: 0.0},
        {names[0]: True, names[1]: 0.0, names[2]: 0.0},
    )
    for bad_reading in bad_readings:
        assert native.is_headroom_safe(bad_reading) is False
        assert native.headroom_excess_db(bad_reading) == math.inf
        assert native.safety_metric_problems(bad_reading)
