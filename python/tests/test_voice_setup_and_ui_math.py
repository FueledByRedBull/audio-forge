"""Unit tests for Wave 1C Python/UI drift fixes and math upgrades."""

from __future__ import annotations

import numpy as np
import pytest

from mic_eq.analysis import compressor_calibration, spectrum
from mic_eq.analysis.auto_eq_parts.dynamic_bands import (
    _estimate_q_from_residual,
    _high_shelf_range_hz,
    _snr_aware_gain_upper_bounds,
)
from mic_eq.analysis.auto_eq_parts.optimizer import _gain_only_residuals
from mic_eq.analysis.eq_quality import (
    MAX_BOOST_WARNING_DB,
    max_boost_warning_severity,
)
from mic_eq.analysis.failure_detection import (
    calculate_spectral_contrast,
    calculate_spectral_flatness,
)
from mic_eq.analysis.joint_tuning import _candidate_settings
from mic_eq.analysis.signal_processing import (
    log_freq_quadrature_weights,
    snr_reliability_weight,
    weighted_quantile,
)
from mic_eq.analysis.voice_setup import (
    _measure_sibilance_band_hz,
    _recommend_compressor_settings,
    _recommend_gate_settings,
    reduce_for_verification,
)
from mic_eq.config_parts.settings import q_from_bandwidth_octaves
from mic_eq.ui.control_specs import control_spec
from mic_eq.ui.health import (
    _buffer_chip,
    gate_hold_attenuation_db,
)
from mic_eq.ui.level_check import LEVEL_HOLD_SECONDS, TimedLevelWindow
from mic_eq.ui.level_meter import GateLevelMeter, LevelMeter, level_ramp
from mic_eq.ui.quick_shell import (
    RIBBON_DURATION_S,
    RIBBON_POINTS,
    TRACE_DURATION_S,
    TRACE_INTERVAL_MS,
    TRACE_POINTS,
    _level_share,
)


# --- Part 2A ---


def test_dynamic_gate_hold_attenuation_scales_with_range():
    assert gate_hold_attenuation_db(36.0) == pytest.approx(30.6)
    assert gate_hold_attenuation_db(12.0) == pytest.approx(10.2)
    assert gate_hold_attenuation_db(2.0) == pytest.approx(4.0)


def test_buffer_chip_scales_thresholds_with_sample_rate():
    # 960 samples = 20 ms at 48 kHz (warn), but only 10 ms at 96 kHz (ok).
    assert _buffer_chip(959, 48_000).state == "ok"
    assert _buffer_chip(960, 48_000).state == "warn"
    assert _buffer_chip(1920, 48_000).state == "bad"
    assert _buffer_chip(960, 96_000).state == "ok"
    assert _buffer_chip(1920, 96_000).state == "warn"
    assert _buffer_chip(3840, 96_000).state == "bad"


def test_timed_level_window_uses_monotonic_seconds_not_tick_count():
    now = [0.0]
    window = TimedLevelWindow(LEVEL_HOLD_SECONDS, clock=lambda: now[0])
    # 100 rapid ticks inside 0.5 s do not fill the 1.5 s window.
    for i in range(100):
        now[0] = i * 0.005
        window.append(-70.0)
    assert not window.is_full()

    now[0] = 1.5
    window.append(-70.0)
    assert window.is_full()

    # After 2.0 s more, older samples are pruned cleanly.
    now[0] = 3.5
    window.append(-20.0)
    assert window.values() == (-20.0,)


def test_quick_shell_durations_and_level_share():
    assert TRACE_POINTS == round(TRACE_DURATION_S * 1000 / TRACE_INTERVAL_MS)
    assert RIBBON_POINTS == round(RIBBON_DURATION_S * 1000 / TRACE_INTERVAL_MS)
    assert _level_share(LevelMeter.DB_MIN) == pytest.approx(0.0)
    assert _level_share(LevelMeter.DB_MAX) == pytest.approx(1.0)
    assert _level_share(-30.0) == pytest.approx(0.5)


def test_level_ramp_places_caution_and_danger_stops_at_true_db(qapp):
    main_stops = [pos for pos, _ in level_ramp(0, 0, 100, 0, db_min=LevelMeter.DB_MIN, db_max=LevelMeter.DB_MAX).stops()]
    assert main_stops[1] == pytest.approx((-20.0 - LevelMeter.DB_MIN) / 60.0)
    assert main_stops[2] == pytest.approx((-6.0 - LevelMeter.DB_MIN) / 60.0)

    gate_stops = [pos for pos, _ in level_ramp(0, 0, 100, 0, db_min=GateLevelMeter.DB_MIN, db_max=GateLevelMeter.DB_MAX).stops()]
    assert gate_stops[1] == pytest.approx((-20.0 - GateLevelMeter.DB_MIN) / 80.0)
    assert gate_stops[2] == pytest.approx((-6.0 - GateLevelMeter.DB_MIN) / 80.0)


def test_adaptive_release_tooltip_matches_rust_scaling():
    tip = control_spec("compressor", "adaptive_release").tooltip
    assert "50ms to 400ms" not in tip
    assert "8x" in tip
    assert "1000ms" in tip


def test_eq_boost_warning_helpers_shared():
    assert MAX_BOOST_WARNING_DB == 10.5
    assert max_boost_warning_severity(10.5) == pytest.approx(0.0)
    assert max_boost_warning_severity(13.5) == pytest.approx(0.5)
    assert max_boost_warning_severity(20.0) == pytest.approx(1.0)


def test_joint_tuning_clamps_gate_to_rust_config_ranges():
    _, sim = _candidate_settings(
        {
            "enabled": True,
            "gate_mode": 1,
            "auto_threshold_enabled": False,
            "threshold_db": -40.0,
            "release_ms": 1.0,
            "attack_ms": 0.01,
            "vad_threshold": 0.99,
            "range_db": 36.0,
        },
        noise_floor_db=-60.0,
        threshold_delta_db=0.0,
        release_delta_ms=0.0,
    )
    assert sim["gate_release_ms"] >= 10.0
    assert sim["gate_attack_ms"] >= 0.1
    assert 0.3 <= sim["gate_vad_threshold"] <= 0.7


# --- Part 2C ---


def test_analytical_compressor_threshold_seed_formula():
    # L95 = -20, target = 4, ratio = 5 -> slope = 0.8 -> T0 = -20 - 5 = -25.
    seed = compressor_calibration.analytical_threshold_seed_db(
        l95_db=-20.0, target_p95_db=4.0, ratio=5.0, fallback_db=-18.0
    )
    assert seed == pytest.approx(-25.0)
    # Near-unity ratio falls back safely.
    assert compressor_calibration.analytical_threshold_seed_db(
        l95_db=-20.0, target_p95_db=4.0, ratio=1.0, fallback_db=-18.0
    ) == pytest.approx(-18.0)


def test_dynamic_eq_q_prior_uses_bilinear_prewarping_and_nyquist_cap():
    freqs = np.geomspace(20.0, 20_000.0, 512)
    center = 10_000.0
    # Synthetic bell-shaped residual with known 1.0-octave half-amplitude bandwidth.
    log_dist = np.log2(freqs / center)
    residual = 6.0 * np.exp(-np.log(2.0) * (log_dist / 0.5) ** 2)
    q_48 = _estimate_q_from_residual(freqs, residual, center, 0.3, 6.0, 1.4, sample_rate=48_000.0)
    expected_q = q_from_bandwidth_octaves(center, 1.0, 48_000.0)
    assert q_48 == pytest.approx(expected_q, rel=0.05)

    # High-shelf upper range clamped to 0.42 * sample_rate.
    _, hi_24k = _high_shelf_range_hz(24_000.0)
    assert hi_24k == pytest.approx(0.42 * 24_000.0)
    _, hi_48k = _high_shelf_range_hz(48_000.0)
    assert hi_48k == pytest.approx(18_000.0)


def test_perceptual_smoothing_crossfade_continuity_and_nperseg_scaling():
    assert spectrum.default_nperseg(48_000) == 4096
    assert spectrum.default_nperseg(96_000) == 8192

    # Dense grid across the 3500 Hz transition: no step jump relative to pure 1/12-oct.
    freqs = np.geomspace(100.0, 16_000.0, 2000)
    spec = -40.0 + 12.0 * np.sin(np.log2(freqs / 100.0) * 8.0)
    smoothed = spectrum.smooth_spectrum_perceptual(freqs, spec, strength="balanced")
    fine = spectrum.smooth_spectrum_octave(freqs, spec, fraction=12)
    cross_mask = (freqs >= 2900.0) & (freqs <= 4200.0)
    max_step = float(np.max(np.abs(np.diff(np.asarray(smoothed)[cross_mask]))))
    fine_step = float(np.max(np.abs(np.diff(np.asarray(fine)[cross_mask]))))
    assert max_step <= fine_step + 0.15


def test_measured_sibilance_band_crossings_and_constant_q_fallback():
    freqs = np.geomspace(1000.0, 16_000.0, 512)
    peak_hz = 6000.0
    # Sharp peak with -4.5 dB crossings ~±0.3 oct around 6000 Hz.
    log_dist = np.log2(freqs / peak_hz)
    spec = -20.0 - 4.5 * (log_dist / 0.3) ** 2
    lo, hi = _measure_sibilance_band_hz(freqs, spec, peak_hz)
    assert lo == pytest.approx(peak_hz * 2.0 ** -0.3, rel=0.05)
    assert hi == pytest.approx(peak_hz * 2.0 ** 0.3, rel=0.05)

    # Flat spectrum has no crossings -> constant-Q B=0.9 oct fallback.
    flat = np.full_like(freqs, -20.0)
    f_lo, f_hi = _measure_sibilance_band_hz(freqs, flat, peak_hz)
    assert f_lo == pytest.approx(peak_hz * 2.0 ** -0.45, rel=0.02)
    assert f_hi == pytest.approx(peak_hz * 2.0 ** 0.45, rel=0.02)


def test_reduce_for_verification_uses_analytical_steps():
    comp = {"threshold_db": -24.0, "ratio": 5.0, "target_p95_reduction_db": 3.5, "auto_makeup_enabled": True, "target_lufs": -18.0}
    # (7.5 - 3.5) / (1 - 1/5) = 5.0 dB threshold step.
    res = reduce_for_verification(
        comp,
        {"auto_amount": 0.5},
        ["compressor", "limiter"],
        verification_metrics={"compressor_gain_reduction_p95_db": 7.5, "excess_limiter_gr_db": 2.5},
    )
    assert res.compressor["threshold_db"] == pytest.approx(-19.0)
    assert res.compressor["target_lufs"] == pytest.approx(-20.5)


def test_log_freq_weights_snr_reliability_and_grid_invariance():
    freqs = np.geomspace(100.0, 10_000.0, 129)
    w = log_freq_quadrature_weights(freqs)
    assert float(np.sum(w)) == pytest.approx(1.0)
    assert np.allclose(w[1:-1], w[1], rtol=1e-6)
    assert weighted_quantile(np.array([1.0, 2.0, 3.0]), np.array([0.0, 1.0, 0.0]), 0.5) == pytest.approx(2.0)

    # Wiener SNR reliability: low SNR suppressed, high SNR approaches 1.0.
    assert float(snr_reliability_weight(-10.0)) < 0.02
    assert float(snr_reliability_weight(0.0)) == pytest.approx(0.25)
    assert float(snr_reliability_weight(15.0)) > 0.93
    assert float(snr_reliability_weight(float("nan"))) == 0.0

    # Low SNR boost cap strictly <= 1.5 dB at or below 3 dB.
    caps = _snr_aware_gain_upper_bounds(np.array([-5.0, 0.0, 3.0, 12.0, 24.0]))
    assert np.allclose(caps[:3], 1.5)
    assert caps[3] > 1.5 and caps[4] > caps[3]

    # Log-freq-aware failure metrics run cleanly.
    flat = np.full_like(freqs, -30.0)
    assert calculate_spectral_flatness(flat, freqs=freqs) == pytest.approx(1.0)
    assert calculate_spectral_contrast(freqs, flat) == pytest.approx(0.0)

    # Grid-density invariance: residual norm matches at N=256 and N=512.
    gains = np.zeros(10)
    qs = np.full(10, 1.41)
    centers = [float(v) for v in np.geomspace(80.0, 12_000.0, 10)]
    f256 = np.geomspace(20.0, 20_000.0, 256)
    f512 = np.geomspace(20.0, 20_000.0, 512)
    r256 = np.asarray(_gain_only_residuals(gains, f256, np.zeros_like(f256), np.ones_like(f256), centers, qs, np.ones_like(f256)))
    r512 = np.asarray(_gain_only_residuals(gains, f512, np.zeros_like(f512), np.ones_like(f512), centers, qs, np.ones_like(f512)))
    assert float(np.sum(r256 ** 2)) == pytest.approx(float(np.sum(r512 ** 2)), rel=1e-6)
    # Exact equivalence at N=256 (scale == 1.0).
    assert np.allclose(r256, np.ones_like(f256))


def test_cfar_gate_margin_empirical_hold_and_crest_aware_compressor():
    gate_cfar = _recommend_gate_settings(
        vad_available=True,
        noise_rms_db=-60.0,
        speech_floor_db=-35.0,
        speech_body_db=-20.0,
        speech_snr_db=40.0,
        speech_dynamic_range_db=6.0,
        noise_p95_db=-52.0,
        noise_rms_spread_db=4.0,
        intra_phrase_gaps_ms=[100.0, 160.0, 200.0, 220.0],
    )
    # cfar = max(-50, -52) = -50 -> margin = 10 dB.
    assert gate_cfar["gate_margin_db"] == pytest.approx(10.0)
    # P80([100, 160, 200, 220]) = 208 -> +20 = 228 ms.
    assert gate_cfar["vad_hold_time_ms"] == pytest.approx(228.0)

    # Sharp transient crest (> 14 dB) -> fast attack (4-6 ms).
    sharp, _ = _recommend_compressor_settings(
        speech_body_db=-20.0,
        speech_loudness_lufs=-20.0,
        loudness_range_db=2.0,
        speech_snr_db=25.0,
        capture_confidence=0.9,
        dynamics_intensity="balanced",
        custom_target_p95_db=3.5,
        custom_peak_cap_db=8.0,
        speech_peak_db=-2.0,  # crest = 18 dB
    )
    assert 4.0 <= sharp["attack_ms"] <= 6.0

    # Squashed mic (crest < 5 dB) -> gentle attack (9-12 ms) and ratio tapered toward 1.8.
    squashed, _ = _recommend_compressor_settings(
        speech_body_db=-20.0,
        speech_loudness_lufs=-20.0,
        loudness_range_db=10.0,
        speech_snr_db=25.0,
        capture_confidence=0.9,
        dynamics_intensity="balanced",
        custom_target_p95_db=3.5,
        custom_peak_cap_db=8.0,
        speech_peak_db=-17.0,  # crest = 3 dB
    )
    assert 9.0 <= squashed["attack_ms"] <= 12.0
    assert squashed["ratio"] < 3.5


# --- Wave 2B ---


def test_adaptive_auto_eq_centers_on_ltass_and_avoids_saturation():
    from mic_eq.analysis.auto_eq_parts.target import (
        LTASS_BODY_PRESENCE_DB,
        LTASS_SIBILANCE_PRESENCE_DB,
        LTASS_TILT_DB_PER_OCTAVE,
        _adaptive_voice_offsets,
        get_target_curve,
    )

    freqs = np.geomspace(20.0, 20_000.0, 512)
    idx_350 = int(np.argmin(np.abs(freqs - 350.0)))
    idx_2200 = int(np.argmin(np.abs(freqs - 2200.0)))
    idx_7000 = int(np.argmin(np.abs(freqs - 7000.0)))

    # Pure LTASS-like speech: -6.0 dB/oct roll-off (matches +14.6 dB body-presence,
    # ~-10.4 dB sibilance-presence, exact -6.0 dB/oct tilt).
    ltass = LTASS_TILT_DB_PER_OCTAVE * np.log2(freqs / 1000.0)
    # Nudge sibilance band slightly down to hit the exact documented median (-11.3 dB).
    ltass -= 0.9 * np.exp(-((np.log2(freqs / 6800.0)) ** 2) / (2.0 * 0.45**2))
    neutral_offsets = _adaptive_voice_offsets(freqs, ltass)
    assert np.max(np.abs(neutral_offsets)) < 0.25

    # Boomy/muddy voice (+8 dB body excess) -> warmth cut at 350 Hz, presence lift at 2200 Hz.
    boomy = ltass + 8.0 * np.exp(-((np.log2(freqs / 350.0)) ** 2) / (2.0 * 0.6**2))
    boomy_offsets = _adaptive_voice_offsets(freqs, boomy)
    assert boomy_offsets[idx_350] < -0.25
    assert boomy_offsets[idx_2200] > 0.25

    # Thin voice (-8 dB body deficit) -> warmth lift at 350 Hz (opposite sign to boomy).
    thin = ltass - 8.0 * np.exp(-((np.log2(freqs / 350.0)) ** 2) / (2.0 * 0.6**2))
    thin_offsets = _adaptive_voice_offsets(freqs, thin)
    assert thin_offsets[idx_350] > 0.25
    assert np.sign(thin_offsets[idx_350]) == -np.sign(boomy_offsets[idx_350])

    # Harsh/sibilant voice (+8 dB excess at 7 kHz) -> genuine 7 kHz CUT (not a +1.2 dB boost!).
    harsh = ltass + 8.0 * np.exp(-((np.log2(freqs / 7000.0)) ** 2) / (2.0 * 0.45**2))
    harsh_offsets = _adaptive_voice_offsets(freqs, harsh)
    assert harsh_offsets[idx_7000] < -0.4

    # Muffled/dull voice (-8 dB deficit at 7 kHz) -> gentle 7 kHz lift.
    dull = ltass - 8.0 * np.exp(-((np.log2(freqs / 7000.0)) ** 2) / (2.0 * 0.45**2))
    dull_offsets = _adaptive_voice_offsets(freqs, dull)
    assert dull_offsets[idx_7000] > 0.4

    # Smooth compression stays strictly bounded inside [-2.0, 2.0] and avoids hard saturation.
    assert LTASS_BODY_PRESENCE_DB == pytest.approx(14.5)
    assert LTASS_SIBILANCE_PRESENCE_DB == pytest.approx(-11.3)
    for curve in (neutral_offsets, boomy_offsets, thin_offsets, harsh_offsets, dull_offsets):
        assert np.all(np.isfinite(curve))
        assert np.max(np.abs(curve)) <= 2.0

    # `flat` and `warm` remain excluded from adaptive voice offsets.
    flat_adaptive = get_target_curve(freqs, "flat", measured_db=harsh, target_mode="adaptive")
    assert np.allclose(flat_adaptive, 0.0)
    warm_static = get_target_curve(freqs, "warm", target_mode="static")
    warm_adaptive = get_target_curve(freqs, "warm", measured_db=harsh, target_mode="adaptive")
    assert np.allclose(warm_adaptive, np.clip(np.asarray(warm_static) * 0.4, -2.0, 2.0))

    # Sparse frequency grid (< 2 bins in bands/voice range) falls back cleanly.
    sparse_freqs = np.array([100.0, 500.0, 2000.0, 7000.0])
    sparse_db = np.array([-10.0, -20.0, -34.5, -45.8])
    sparse_offsets = _adaptive_voice_offsets(sparse_freqs, sparse_db)
    assert (len(sparse_offsets),) == sparse_freqs.shape
    assert np.all(np.isfinite(sparse_offsets))


def test_shape_error_db_log_weighted_equal_octave_sensitivity():
    from mic_eq.analysis.auto_eq_parts.target import get_target_curve
    from mic_eq.analysis.voice_setup import _shape_error_db

    # Linear 48 kHz FFT grid: previously < 8% of weight sat below 1 kHz.
    freqs = np.fft.rfftfreq(4096, 1.0 / 48_000.0)
    reference = -6.0 * np.log2(np.clip(freqs, 20.0, None) / 1000.0)
    target = get_target_curve(freqs, "broadcast", measured_db=reference, target_mode="adaptive")

    # Constant dB shift around the exact target still scores 0.0.
    exact_err = _shape_error_db(
        freqs,
        reference + target + 3.5,
        "broadcast",
        reference_db=reference,
    )
    assert exact_err == pytest.approx(0.0, abs=1.0e-9)

    # Identical 9 dB constant-Q bell error at 200 Hz vs 2700 Hz should have
    # comparable magnitude (within 2x) instead of being suppressed ~12x.
    bell_200 = 9.0 * np.exp(-((np.log2(np.clip(freqs, 1.0, None) / 200.0)) ** 2) / (2.0 * 0.35**2))
    bell_2700 = 9.0 * np.exp(-((np.log2(np.clip(freqs, 1.0, None) / 2700.0)) ** 2) / (2.0 * 0.35**2))

    err_200 = _shape_error_db(
        freqs,
        reference + target + bell_200,
        "broadcast",
        reference_db=reference,
    )
    err_2700 = _shape_error_db(
        freqs,
        reference + target + bell_2700,
        "broadcast",
        reference_db=reference,
    )
    assert err_200 > 1.0
    assert err_2700 > 1.0
    ratio = err_200 / err_2700
    assert 0.5 <= ratio <= 2.0


def test_settings_native_eq_readers_prefer_processing_constants(monkeypatch):
    from mic_eq import mic_eq_core
    from mic_eq.config_parts import settings

    fake_eq = {
        "frequency_hz": (25.0, 19_000.0),
        "gain_db": (-10.0, 10.0),
        "q": (0.2, 9.0),
        "bandwidth_octaves": (0.2, 6.0),
        "default_q": 1.41,
        "num_bands": 10,
        "default_frequencies": [90.0, 180.0, 360.0, 720.0, 1400.0, 2600.0, 5200.0, 8200.0, 12500.0, 16500.0],
        "supported_pass_slopes_db_per_octave": [12, 24],
    }
    monkeypatch.setattr(
        mic_eq_core,
        "processing_constants",
        lambda: {"eq": fake_eq},
        raising=False,
    )

    assert settings._native_eq_bounds() == {
        "frequency_hz": (25.0, 19_000.0),
        "gain_db": (-10.0, 10.0),
        "q": (0.2, 9.0),
        "bandwidth_octaves": (0.2, 6.0),
    }
    assert settings._native_eq_default_q() == pytest.approx(1.41)
    assert settings.EQ_DEFAULT_Q == pytest.approx(1.41)
    assert settings.AUTO_EQ_DEFAULT_Q == pytest.approx(4.33)
    assert settings.AUTO_EQ_DEFAULT_Q != settings.EQ_DEFAULT_Q
    assert settings._native_eq_band_count() == 10
    assert settings._native_eq_frequencies(10) == fake_eq["default_frequencies"]
    assert settings._native_eq_slopes() == frozenset({12, 24})
