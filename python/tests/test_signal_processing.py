"""Numerical accuracy and contract checks for the analysis primitives."""

from __future__ import annotations

from array import array
import math

import numpy as np
import pytest
from scipy.signal import find_peaks as scipy_find_peaks
from scipy.signal import resample_poly as scipy_resample_poly
from scipy.signal import welch as scipy_welch

from mic_eq.analysis.signal_processing import (
    band_mean,
    clamp,
    find_peaks_distance_prominence,
    resample_poly,
    welch_hamming_density,
)
from mic_eq.analysis.spectrum import compute_voice_spectrum
from mic_eq.analysis.vad import analyze_offline_vad, map_causal_vad_probabilities


@pytest.mark.parametrize(
    ("length", "rates"),
    [
        (0, (1, 3)),
        (1, (1, 3)),
        (5, (3, 2)),
        (31, (160, 147)),
        (1024, (160, 147)),
        (4410, (147, 160)),
    ],
)
def test_resample_poly_matches_scipy_length_alignment_and_short_inputs(length, rates):
    rng = np.random.default_rng(1937 + length)
    samples = rng.standard_normal(length)

    actual = resample_poly(samples, *rates)
    expected = scipy_resample_poly(samples, *rates)

    assert (len(actual),) == expected.shape
    assert len(actual) == len(expected)
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=2e-12)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_resample_poly_preserves_audio_precision_and_matches_scipy(dtype):
    samples = np.random.default_rng(412).standard_normal(2048).astype(dtype)

    actual = resample_poly(samples, 160, 147)
    expected = scipy_resample_poly(samples, 160, 147)

    assert isinstance(actual, array)
    assert actual.typecode == ("f" if dtype is np.float32 else "d")
    tolerance = 2e-6 if dtype is np.float32 else 2e-12
    np.testing.assert_allclose(actual, expected, rtol=tolerance, atol=tolerance)


def test_resample_poly_preserves_dc_and_rejects_above_nyquist_energy():
    dc = resample_poly(np.ones(48_000), 1, 3)
    np.testing.assert_allclose(dc[100:-100], 1.0, rtol=0, atol=1e-12)

    sample = np.arange(48_000)
    out_of_band = np.sin(2 * np.pi * 0.42 * sample)
    filtered = resample_poly(out_of_band, 1, 4)
    assert np.sqrt(np.mean(np.asarray(filtered[100:-100]) ** 2)) < 1e-4


def test_resample_poly_rejects_invalid_inputs_and_preserves_identity_copy():
    with pytest.raises(ValueError, match="positive integers"):
        resample_poly(np.ones(8), 0, 1)
    with pytest.raises(ValueError, match="one-dimensional"):
        resample_poly(np.ones((2, 8)), 1, 2)
    with pytest.raises(TypeError):
        resample_poly(np.array(["1", "2", "3"]), 1, 3)
    with pytest.raises(TypeError, match="unsupported buffer format"):
        resample_poly((np.arange(16) * (1 + 0.5j)).astype(np.complex64), 1, 3)
    with pytest.raises(TypeError, match="unsupported buffer format"):
        resample_poly((np.arange(16) * (1 + 0.5j)).astype(np.complex128), 1, 3)
    with pytest.raises(TypeError):
        resample_poly(np.array([1.0, 2.0], dtype=object), 1, 3)
    with pytest.raises(TypeError, match="unsupported buffer format"):
        resample_poly((np.arange(64) * (1 + 0.5j)).astype(">c8"), 1, 3)

    samples = np.arange(12, dtype=np.float32)
    actual = resample_poly(samples, 2, 2)
    np.testing.assert_array_equal(actual, samples)
    assert isinstance(actual, array)
    assert actual.typecode == "f"
    assert actual.buffer_info()[0] != samples.ctypes.data


@pytest.mark.parametrize("length", [4096, 4097, 8192, 10_003])
def test_hamming_welch_matches_scipy_density(length):
    samples = np.random.default_rng(length).standard_normal(length)

    freqs, actual = welch_hamming_density(samples, 48_000, 4096, 2048)
    expected_freqs, expected = scipy_welch(
        samples,
        fs=48_000,
        window="hamming",
        nperseg=4096,
        noverlap=2048,
        detrend="constant",
    )

    np.testing.assert_array_equal(freqs, expected_freqs)
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-18)


def test_voice_spectrum_and_short_input_validation_match_scipy_reference():
    fs = 48_000
    nperseg = 1024
    samples = np.random.default_rng(123).standard_normal(8192)
    freqs, spectrum_db = compute_voice_spectrum(samples, fs=fs, nperseg=nperseg)
    expected_freqs, expected_psd = scipy_welch(
        samples,
        fs=fs,
        window="hamming",
        nperseg=nperseg,
        noverlap=nperseg // 2,
        detrend="constant",
    )

    np.testing.assert_array_equal(freqs, expected_freqs)
    np.testing.assert_allclose(
        spectrum_db,
        10 * np.log10(expected_psd + 1e-12),
        rtol=0,
        atol=1e-10,
    )
    with pytest.raises(ValueError, match="Audio too short for FFT"):
        compute_voice_spectrum(np.zeros(nperseg - 1), fs=fs, nperseg=nperseg)


_PEAK_SAMPLES = (
    np.array([0, 1, 0, 2, 2, 2, 0, 1, 0, 3, 0.0]),
    np.array([0, 3, 2, 3, 0.0]),
    np.random.default_rng(772).standard_normal(257),
)


@pytest.mark.parametrize(
    ("samples", "distance"),
    [
        pytest.param(_PEAK_SAMPLES[index], distance, id=f"{distance}-samples{index}")
        for distance, index in [
            (1, 1),
            (2, 0),
            (2, 1),
            (2, 2),
            (3, 0),
            (3, 1),
            (3, 2),
            (8, 0),
            (8, 2),
        ]
    ],
)
def test_peak_detection_matches_scipy_distance_and_prominence(samples, distance):
    actual = find_peaks_distance_prominence(samples, distance=distance, prominence=0.75)
    expected, _ = scipy_find_peaks(samples, distance=distance, prominence=0.75)
    np.testing.assert_array_equal(actual, expected)


def test_peak_detection_edge_cases():
    assert len(find_peaks_distance_prominence(np.zeros(0), distance=1, prominence=0.0)) == 0
    assert len(find_peaks_distance_prominence(np.array([1.0]), distance=1, prominence=0.0)) == 0
    assert np.array_equal(
        find_peaks_distance_prominence(np.array([0.0, 2.0, 2.0, 2.0, 0.0]), distance=1, prominence=0.5),
        np.array([2]),
    )
    with pytest.raises(ValueError):
        find_peaks_distance_prominence(np.zeros((2, 4)), distance=1, prominence=0.0)
    with pytest.raises(ValueError):
        find_peaks_distance_prominence(np.array([0.0, 1.0, 0.0]), distance=0, prominence=0.0)


def test_clamp_and_band_mean_are_the_helpers_every_analysis_module_shares():
    from mic_eq.analysis import compressor_calibration, joint_tuning, voice_setup
    from mic_eq.analysis.auto_eq_parts import target

    assert clamp(5.0, 0.0, 3.0) == 3.0 and clamp(-1.0, 0.0, 3.0) == 0.0 and clamp(2.0, 0.0, 3.0) == 2.0
    assert clamp(-math.inf, 0.0, 3.0) == 0.0
    assert clamp(math.inf, 0.0, 3.0) == 3.0
    freqs = np.array([100.0, 200.0, 400.0, 800.0])
    values = np.array([1.0, 2.0, 4.0, 8.0])
    assert band_mean(freqs, values, 150.0, 500.0) == 3.0
    assert band_mean(freqs, values, 1000.0, 2000.0) == 3.75  # no bin inside: the whole spectrum
    for module, name, shared in (
        (compressor_calibration, "_clamp", clamp),
        (joint_tuning, "_clamp", clamp),
        (voice_setup, "_clamp", clamp),
        (voice_setup, "_band_mean", band_mean),
        (target, "_band_mean", band_mean),
    ):
        assert getattr(module, name) is shared


def test_failure_detection_logs_through_the_shared_debug_switch(monkeypatch, capsys):
    from mic_eq.analysis import failure_detection
    from mic_eq.analysis.auto_eq_parts import constants

    assert failure_detection.debug_log is constants.debug_log
    monkeypatch.setattr(constants, "DEBUG", True)
    failure_detection.debug_log("[VALIDATION] shared")
    assert capsys.readouterr().out == "[VALIDATION] shared\n"


def test_causal_vad_mapping_and_offline_vad_contracts():
    probs = np.array([0.2, 0.8, 1.5, -0.3], dtype=np.float32)
    positions = np.array([0, 512, 1536, 3072, 6000, 100_000], dtype=np.int64)
    mapped = map_causal_vad_probabilities(probs, positions, 48_000)
    assert mapped is not None
    assert isinstance(mapped, array)
    assert mapped.typecode == "f"
    assert (len(mapped),) == positions.shape
    assert float(mapped[0]) == 0.0
    assert float(mapped[2]) == pytest.approx(0.2)
    assert float(mapped[3]) == pytest.approx(0.8)
    assert float(mapped[-1]) == 0.0  # clipped from -0.3

    assert map_causal_vad_probabilities(None, positions, 48_000) is None
    assert map_causal_vad_probabilities(np.zeros(0), positions, 48_000) is None
    assert map_causal_vad_probabilities(np.array([0.2, np.nan]), positions, 48_000) is None
    assert map_causal_vad_probabilities(probs, positions, 0) is None

    # Offline VAD falls back cleanly on invalid inputs and succeeds or falls back gracefully on speech.
    assert analyze_offline_vad(np.zeros(0, dtype=np.float32), 48_000) == (None, "energy_fallback")
    assert analyze_offline_vad(np.ones(100, dtype=np.float32), 0) == (None, "energy_fallback")
    assert analyze_offline_vad(np.ones(4800, dtype=np.float32), 48_000, pre_gain=0.0) == (
        None,
        "energy_fallback",
    )
    assert analyze_offline_vad(np.ones(4800, dtype=np.float32), 48_000, pre_gain=math.nan) == (
        None,
        "energy_fallback",
    )

    t = np.arange(48_000) / 48_000
    voice = (np.sin(2 * np.pi * 180.0 * t) * 0.3).astype(np.float32)
    out, backend = analyze_offline_vad(voice, 48_000)
    assert backend in ("silero", "energy_fallback")
    if backend == "silero":
        assert out is not None and len(out) > 0
        assert all(math.isfinite(v) for v in out) and min(out) >= 0.0 and max(out) <= 1.0
