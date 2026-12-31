from __future__ import annotations

import math
import re
from pathlib import Path

import pytest

import health_check as HC


def _valid_deepfilter_diagnostics(**overrides: object) -> dict[str, object]:
    diagnostics: dict[str, object] = {
        "noise_model": "deepfilter",
        "suppressor_latency_samples": 1_499,
        "suppressor_successful_inference_frames": 100,
        "output_true_peak_db": -6.0,
    }
    diagnostics.update(overrides)
    return diagnostics


def test_latency_constants_match_rust_worker() -> None:
    worker_rs = (
        Path(__file__).resolve().parents[2]
        / "crates"
        / "audioforge-dsp"
        / "src"
        / "deepfilter_ffi"
        / "worker.rs"
    )
    source = worker_rs.read_text(encoding="utf-8")

    min_match = re.search(
        r"const\s+MIN_TRANSIT_EWMA_SAMPLES\s*:\s*u32\s*=\s*([0-9_]+)\s*;",
        source,
    )
    seed_match = re.search(
        r"pub(?:\(crate\))?\s+const\s+WORKER_TRANSIT_SAMPLES\s*:\s*usize\s*=\s*([0-9_]+)\s*;",
        source,
    )

    assert min_match is not None
    assert seed_match is not None
    assert HC.MIN_TRANSIT_EWMA_SAMPLES == int(min_match.group(1).replace("_", ""))
    assert HC.DEEPFILTER_WORKER_TRANSIT_SAMPLES == int(
        seed_match.group(1).replace("_", "")
    )


def test_suppressor_latency_bounds_by_model() -> None:
    assert HC.SUPPRESSOR_MODEL_LATENCY_SAMPLES == {
        "rnnoise": 480,
        "deepfilter-ll": 480,
        "deepfilter": 1_440,
    }
    assert HC.SUPPRESSOR_MIN_LATENCY_SAMPLES == {
        "rnnoise": 480,
        "deepfilter-ll": 528,
        "deepfilter": 1_488,
    }
    assert HC.SUPPRESSOR_PUBLISHED_LATENCY_SAMPLES == {
        "rnnoise": 480,
        "deepfilter-ll": 720,
        "deepfilter": 1_680,
    }


@pytest.mark.parametrize("value", [1_488, 1_499, 1_499.5, 1_680, 2_159])
def test_deepfilter_latency_valid_ewma_range(value: int | float) -> None:
    assert HC._suppressor_latency_is_valid(
        value,
        HC.SUPPRESSOR_PUBLISHED_LATENCY_SAMPLES["deepfilter"],
        min_samples=HC.SUPPRESSOR_MIN_LATENCY_SAMPLES["deepfilter"],
    )


@pytest.mark.parametrize("value", [1_487, 1_440, 0, -1, 2_160, 2_400])
def test_deepfilter_latency_rejects_out_of_range(value: int) -> None:
    assert not HC._suppressor_latency_is_valid(
        value,
        HC.SUPPRESSOR_PUBLISHED_LATENCY_SAMPLES["deepfilter"],
        min_samples=HC.SUPPRESSOR_MIN_LATENCY_SAMPLES["deepfilter"],
    )


@pytest.mark.parametrize("value", [528, 539, 720, 1_199])
def test_deepfilter_ll_latency_valid_ewma_range(value: int) -> None:
    assert HC._suppressor_latency_is_valid(
        value,
        HC.SUPPRESSOR_PUBLISHED_LATENCY_SAMPLES["deepfilter-ll"],
        min_samples=HC.SUPPRESSOR_MIN_LATENCY_SAMPLES["deepfilter-ll"],
    )


@pytest.mark.parametrize("value", [527, 480, 0, -1, 1_200, 1_680])
def test_deepfilter_ll_latency_rejects_out_of_range(value: int) -> None:
    assert not HC._suppressor_latency_is_valid(
        value,
        HC.SUPPRESSOR_PUBLISHED_LATENCY_SAMPLES["deepfilter-ll"],
        min_samples=HC.SUPPRESSOR_MIN_LATENCY_SAMPLES["deepfilter-ll"],
    )


@pytest.mark.parametrize("value", [480, 600, 959])
def test_rnnoise_latency_valid_inline_range(value: int) -> None:
    assert HC._suppressor_latency_is_valid(
        value,
        HC.SUPPRESSOR_PUBLISHED_LATENCY_SAMPLES["rnnoise"],
        min_samples=HC.SUPPRESSOR_MIN_LATENCY_SAMPLES["rnnoise"],
    )


@pytest.mark.parametrize("value", [479, 0, -1, 960])
def test_rnnoise_latency_rejects_out_of_range(value: int) -> None:
    assert not HC._suppressor_latency_is_valid(
        value,
        HC.SUPPRESSOR_PUBLISHED_LATENCY_SAMPLES["rnnoise"],
        min_samples=HC.SUPPRESSOR_MIN_LATENCY_SAMPLES["rnnoise"],
    )


def test_suppressor_latency_defaults_lower_bound_to_base_samples() -> None:
    assert not HC._suppressor_latency_is_valid(1_679, 1_680)
    assert HC._suppressor_latency_is_valid(1_680, 1_680)
    assert HC._suppressor_latency_is_valid(2_159, 1_680)
    assert not HC._suppressor_latency_is_valid(2_160, 1_680)


@pytest.mark.parametrize(
    "value",
    [True, False, None, math.nan, math.inf, -math.inf, "1499"],
)
def test_suppressor_latency_rejects_invalid_types_and_non_finite(
    value: object,
) -> None:
    assert not HC._suppressor_latency_is_valid(
        value,
        HC.SUPPRESSOR_PUBLISHED_LATENCY_SAMPLES["deepfilter"],
        min_samples=HC.SUPPRESSOR_MIN_LATENCY_SAMPLES["deepfilter"],
    )


def test_selected_noise_model_failures_deepfilter_passes_ewma_latency() -> None:
    for latency in (1_488, 1_499, 1_680, 2_159):
        failures = HC._selected_noise_model_failures(
            _valid_deepfilter_diagnostics(suppressor_latency_samples=latency),
            expected_model="deepfilter",
        )
        assert failures == []


@pytest.mark.parametrize("latency", [1_487, 1_440, 0, -1, 2_160, 2_400, None, True])
def test_selected_noise_model_failures_deepfilter_rejects_bad_latency(
    latency: object,
) -> None:
    failures = HC._selected_noise_model_failures(
        _valid_deepfilter_diagnostics(suppressor_latency_samples=latency),
        expected_model="deepfilter",
    )
    assert failures == [f"suppressor_latency_samples={latency!r}"]


def test_selected_noise_model_failures_deepfilter_rejects_inference_and_peak() -> None:
    failures = HC._selected_noise_model_failures(
        _valid_deepfilter_diagnostics(
            suppressor_successful_inference_frames=0,
            output_true_peak_db=math.nan,
        ),
        expected_model="deepfilter",
    )
    assert failures == [
        "suppressor_successful_inference_frames=0",
        "output_true_peak_db=nan",
    ]


def test_selected_noise_model_failures_deepfilter_rejects_wrong_model() -> None:
    failures = HC._selected_noise_model_failures(
        _valid_deepfilter_diagnostics(noise_model="rnnoise"),
        expected_model="deepfilter",
    )
    assert failures == ["noise_model='rnnoise'"]


def test_selected_noise_model_failures_rnnoise_and_none() -> None:
    assert (
        HC._selected_noise_model_failures(
            {"noise_model": "rnnoise"}, expected_model="rnnoise"
        )
        == []
    )
    assert HC._selected_noise_model_failures(
        {"noise_model": "deepfilter"}, expected_model="rnnoise"
    ) == ["noise_model='deepfilter'"]
    assert HC._selected_noise_model_failures({}, expected_model=None) == []
