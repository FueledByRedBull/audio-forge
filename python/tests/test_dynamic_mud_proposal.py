"""Tests for conservative dynamic EQ mud proposals and faithful dynamic simulation."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.signal import lfilter

from mic_eq.analysis.auto_eq_parts.dynamic_mud import (
    _detector_envelope_db,
    _filter_biquad,
    _rbj_bandpass_coeffs,
    propose_dynamic_mud_band,
)
from mic_eq.analysis.auto_eq_parts.headroom import simulate_candidate_chain
from mic_eq.config_parts.settings import (
    EQ_BAND_COUNT,
    EQ_DYNAMIC_BOUNDS,
    EQ_FREQUENCIES,
    EQBandSettings,
    EQSettings,
    build_eq_candidate_settings,
)
from mic_eq.ui.auto_eq_explanation import explain_auto_eq

SAMPLE_RATE = 48_000


def _make_speech_like_signal(
    *,
    duration_s: float = 3.0,
    mud_freq_hz: float = 170.0,
    mud_amp: float = 0.05,
    mud_burst_amp: float = 0.0,
    mid_amp: float = 0.08,
    seed: int = 7,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.arange(int(duration_s * SAMPLE_RATE), dtype=np.float64) / SAMPLE_RATE
    # Speech-like voiced mid body with gentle syllable modulation
    body_env = 0.55 + 0.45 * np.clip(np.sin(2.0 * np.pi * 2.5 * t), -0.2, 1.0)
    mid = (
        mid_amp
        * body_env
        * (
            0.55 * np.sin(2.0 * np.pi * 650.0 * t)
            + 0.30 * np.sin(2.0 * np.pi * 1150.0 * t)
            + 0.15 * np.sin(2.0 * np.pi * 1700.0 * t)
        )
    )
    # Periodic low-mid proximity swells (every ~1.0s, lasting ~250 ms)
    burst_gate = ((t % 1.0) < 0.25).astype(np.float64)
    # Smooth edges to avoid clicks
    mud_env = mud_amp + mud_burst_amp * burst_gate
    mud = mud_env * np.sin(2.0 * np.pi * mud_freq_hz * t)
    noise = rng.normal(0.0, 1e-4, size=t.shape)
    return np.asarray(mid + mud + noise, dtype=np.float32)


def _base_eq_settings(
    *,
    apply_recommended: bool = True,
    capture_confidence: float = 0.82,
    snr_db: float | None = 22.0,
) -> dict[str, object]:
    payload: dict[str, object] = {
        "apply_recommended": apply_recommended,
        "capture_confidence": capture_confidence,
        "band_freqs": list(EQ_FREQUENCIES),
        "band_gains": [0.0] * EQ_BAND_COUNT,
        "band_qs": [1.41] * EQ_BAND_COUNT,
    }
    if snr_db is not None:
        payload["noise_referenced_snr_db"] = snr_db
    return payload


def _flat_spectrum() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    freqs = np.linspace(20.0, 20_000.0, 1024, dtype=np.float64)
    target_db = np.full_like(freqs, -24.0)
    measured_db = target_db.copy()
    return freqs, measured_db, target_db


def _make_voiced_speech_signal(
    f0_hz: float,
    *,
    duration_s: float = 3.0,
    mud_freq_hz: float = 175.0,
    mud_amp: float = 0.02,
    mud_burst_amp: float = 0.10,
    voice_amp: float = 0.04,
    seed: int = 7,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.arange(int(duration_s * SAMPLE_RATE), dtype=np.float64) / SAMPLE_RATE
    body_env = 0.55 + 0.45 * np.clip(np.sin(2.0 * np.pi * 2.5 * t), -0.2, 1.0)
    voice = np.zeros_like(t)
    for harmonic in range(1, 18):
        freq = harmonic * f0_hz
        if freq > 4000.0:
            break
        voice += (1.0 / (harmonic ** 0.7)) * np.sin(2.0 * np.pi * freq * t + 0.3 * harmonic)
    voice = voice_amp * body_env * voice
    burst_gate = ((t % 1.0) < 0.25).astype(np.float64)
    mud = (mud_amp + mud_burst_amp * burst_gate) * np.sin(2.0 * np.pi * mud_freq_hz * t)
    noise = rng.normal(0.0, 1e-4, size=t.shape)
    return np.asarray(voice + mud + noise, dtype=np.float32)


def _sample_by_sample_detector_p75_db(
    audio: np.ndarray,
    sample_rate: float,
    frequency_hz: float,
    q: float,
    attack_ms: float,
    release_ms: float,
    frame_ends: np.ndarray,
    frame_size: int,
) -> float:
    b, a = _rbj_bandpass_coeffs(frequency_hz, q, sample_rate)
    sc = np.asarray(lfilter(b, a, np.asarray(audio, dtype=np.float64)), dtype=np.float64)
    # Match eq.rs power_envelope_time_constant_to_coeff (tau_power = 0.5 * tau_amp).
    atk = float(np.exp(-1.0 / ((0.5 * attack_ms / 1000.0) * sample_rate)))
    rel = float(np.exp(-1.0 / ((0.5 * release_ms / 1000.0) * sample_rate)))
    env_sq = 0.0
    env = np.empty(sc.size, dtype=np.float64)
    for idx, val in enumerate(sc * sc):
        coeff = atk if val > env_sq else rel
        env_sq = coeff * env_sq + (1.0 - coeff) * val
        env[idx] = env_sq
    centers = np.clip(frame_ends - frame_size // 2, 0, env.size - 1)
    levels_db = 10.0 * np.log10(np.maximum(env[centers], 1e-12))
    return float(np.percentile(levels_db, 75.0))


def _muddy_spectrum(
    peak_hz: float = 170.0,
    excess_db: float = 4.2,
    *,
    sigma_oct: float = 0.35,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    freqs, measured_db, target_db = _flat_spectrum()
    # Smooth Gaussian bump in the low-mid region around peak_hz
    oct_dist = np.log2(np.maximum(freqs, 1.0) / peak_hz)
    measured_db = target_db + excess_db * np.exp(-0.5 * (oct_dist / sigma_oct) ** 2)
    return freqs, measured_db, target_db


def test_clean_flat_speech_returns_none() -> None:
    audio = _make_speech_like_signal(mud_amp=0.05, mud_burst_amp=0.0)
    freqs, measured_db, target_db = _flat_spectrum()
    proposal = propose_dynamic_mud_band(
        audio,
        SAMPLE_RATE,
        freqs,
        measured_db,
        target_db,
        _base_eq_settings(),
    )
    assert proposal is None


def test_low_snr_or_hum_capture_returns_none() -> None:
    audio = _make_speech_like_signal(mud_freq_hz=170.0, mud_amp=0.03, mud_burst_amp=0.14)
    freqs, measured_db, target_db = _muddy_spectrum(peak_hz=170.0, excess_db=4.5)
    proposal = propose_dynamic_mud_band(
        audio,
        SAMPLE_RATE,
        freqs,
        measured_db,
        target_db,
        _base_eq_settings(snr_db=7.5),
    )
    assert proposal is None


def test_abstention_and_low_confidence_return_none() -> None:
    audio = _make_speech_like_signal(mud_freq_hz=170.0, mud_amp=0.03, mud_burst_amp=0.14)
    freqs, measured_db, target_db = _muddy_spectrum(peak_hz=170.0, excess_db=4.5)
    assert (
        propose_dynamic_mud_band(
            audio,
            SAMPLE_RATE,
            freqs,
            measured_db,
            target_db,
            _base_eq_settings(apply_recommended=False),
        )
        is None
    )
    assert (
        propose_dynamic_mud_band(
            audio,
            SAMPLE_RATE,
            freqs,
            measured_db,
            target_db,
            _base_eq_settings(capture_confidence=0.45),
        )
        is None
    )


def test_bursty_proximity_mud_returns_conservative_bounded_proposal() -> None:
    audio = _make_voiced_speech_signal(
        105.0,
        mud_freq_hz=170.0,
        mud_amp=0.02,
        mud_burst_amp=0.10,
    )
    freqs, measured_db, target_db = _muddy_spectrum(peak_hz=170.0, excess_db=4.0)
    proposal = propose_dynamic_mud_band(
        audio,
        SAMPLE_RATE,
        freqs,
        measured_db,
        target_db,
        _base_eq_settings(snr_db=24.0),
    )
    assert proposal is not None
    assert proposal["enabled"] is True
    assert proposal["band_index"] == 1
    assert 130.0 <= proposal["frequency_hz"] <= 260.0
    assert proposal["frequency_hz"] % 5.0 == pytest.approx(0.0)
    assert 1.3 <= proposal["q"] <= 2.0
    assert -34.0 <= proposal["threshold_db"] <= -14.0
    assert -3.5 <= proposal["range_db"] <= -1.5
    assert proposal["attack_ms"] == 18.0
    assert proposal["release_ms"] == 130.0
    assert proposal["peak_excess_db"] >= 3.5
    assert proposal["mud_burst_db"] >= 3.0
    assert proposal["reason"] == "low-mid proximity boom detected"
    assert abs(proposal["estimated_f0_hz"] - 105.0) <= 5.0

    for key, val in (
        ("dynamic_threshold_db", proposal["threshold_db"]),
        ("dynamic_range_db", proposal["range_db"]),
        ("dynamic_attack_ms", proposal["attack_ms"]),
        ("dynamic_release_ms", proposal["release_ms"]),
    ):
        lo, hi = EQ_DYNAMIC_BOUNDS[key]
        assert lo <= val <= hi


def test_rbj_bandpass_coeffs_peak_gain_and_bandwidth() -> None:
    for freq_hz in (130.0, 170.0, 260.0):
        for q in (0.5, 1.6, 2.0, 6.0):
            b, a = _rbj_bandpass_coeffs(freq_hz, q, SAMPLE_RATE)
            assert a[0] == pytest.approx(1.0)
            # Evaluate |H(e^{j*omega})| on a fine frequency grid around freq_hz.
            grid_hz = np.linspace(max(1.0, freq_hz / 4.0), freq_hz * 4.0, 20_000)
            omega = 2.0 * np.pi * grid_hz / SAMPLE_RATE
            z_inv = np.exp(-1j * omega)
            h = (b[0] + b[1] * z_inv + b[2] * z_inv * z_inv) / (
                a[0] + a[1] * z_inv + a[2] * z_inv * z_inv
            )
            mag_db = 20.0 * np.log10(np.maximum(np.abs(h), 1e-12))

            # Peak gain at center frequency is 0 dB.
            omega_c = 2.0 * np.pi * freq_hz / SAMPLE_RATE
            zc = np.exp(-1j * omega_c)
            hc = (b[0] + b[1] * zc + b[2] * zc * zc) / (
                a[0] + a[1] * zc + a[2] * zc * zc
            )
            assert 20.0 * np.log10(abs(hc)) == pytest.approx(0.0, abs=1e-9)

            # -3 dB bandwidth matches f0 / Q.
            passband = grid_hz[mag_db >= -3.0103]
            measured_bw = float(passband[-1] - passband[0])
            expected_bw = freq_hz / q
            assert measured_bw == pytest.approx(expected_bw, rel=0.03)

    # Verify Q clamping to [0.5, 6.0] matching eq.rs.
    b_lo, a_lo = _rbj_bandpass_coeffs(170.0, 0.1, SAMPLE_RATE)
    b_05, a_05 = _rbj_bandpass_coeffs(170.0, 0.5, SAMPLE_RATE)
    assert np.allclose(b_lo, b_05)
    assert np.allclose(a_lo, a_05)

    b_hi, a_hi = _rbj_bandpass_coeffs(170.0, 12.0, SAMPLE_RATE)
    b_60, a_60 = _rbj_bandpass_coeffs(170.0, 6.0, SAMPLE_RATE)
    assert np.allclose(b_hi, b_60)
    assert np.allclose(a_hi, a_60)


def test_detector_envelope_matches_sample_reference_and_tracks_q() -> None:
    audio = _make_speech_like_signal(
        duration_s=3.0,
        mud_freq_hz=170.0,
        mud_amp=0.03,
        mud_burst_amp=0.14,
        mid_amp=0.08,
    )
    frame_size = int(round(SAMPLE_RATE * 0.040))
    hop_size = int(round(SAMPLE_RATE * 0.020))
    num_frames = (audio.size - frame_size) // hop_size + 1
    frame_ends = np.arange(num_frames, dtype=int) * hop_size + frame_size

    # Pure-NumPy biquad filter matches scipy.signal.lfilter tightly.
    b, a = _rbj_bandpass_coeffs(170.0, 1.6, SAMPLE_RATE)
    filtered_np = _filter_biquad(audio, b, a)
    filtered_sp = np.asarray(lfilter(b, a, np.asarray(audio, dtype=np.float64)), dtype=np.float64)
    assert float(np.max(np.abs(filtered_np - filtered_sp))) < 1e-4

    # Block envelope p75 stays within 1.0 dB of exact sample-by-sample eq.rs envelope.
    for q in (1.6, 2.0):
        fast_env = _detector_envelope_db(
            audio,
            SAMPLE_RATE,
            170.0,
            q,
            18.0,
            130.0,
            frame_ends,
            frame_size=frame_size,
        )
        fast_p75 = float(np.percentile(fast_env, 75.0))
        ref_p75 = _sample_by_sample_detector_p75_db(
            audio,
            SAMPLE_RATE,
            170.0,
            q,
            18.0,
            130.0,
            frame_ends,
            frame_size,
        )
        assert abs(fast_p75 - ref_p75) <= 1.0

    # Changing Q from broadband (0.5) to narrowband (6.0) markedly reduces off-center energy.
    t = np.arange(int(3.0 * SAMPLE_RATE), dtype=np.float64) / SAMPLE_RATE
    off_center = (0.12 * np.sin(2.0 * np.pi * 260.0 * t) + 0.02 * np.sin(2.0 * np.pi * 170.0 * t)).astype(np.float32)
    env_wide = _detector_envelope_db(
        off_center, SAMPLE_RATE, 170.0, 0.5, 18.0, 130.0, frame_ends, frame_size=frame_size
    )
    env_narrow = _detector_envelope_db(
        off_center, SAMPLE_RATE, 170.0, 6.0, 18.0, 130.0, frame_ends, frame_size=frame_size
    )
    assert float(np.percentile(env_wide, 75.0)) - float(np.percentile(env_narrow, 75.0)) > 6.0


def test_pitch_aware_abstains_on_high_f0_fundamental() -> None:
    audio = _make_voiced_speech_signal(
        210.0,
        mud_freq_hz=210.0,
        mud_amp=0.02,
        mud_burst_amp=0.10,
    )
    # Spectral excess tightly centered on the speaker's 210 Hz fundamental.
    freqs, measured_db, target_db = _muddy_spectrum(peak_hz=210.0, excess_db=4.0, sigma_oct=0.12)
    proposal = propose_dynamic_mud_band(
        audio,
        SAMPLE_RATE,
        freqs,
        measured_db,
        target_db,
        _base_eq_settings(snr_db=24.0),
    )
    assert proposal is None


def test_pitch_aware_proposes_mud_above_low_f0() -> None:
    audio = _make_voiced_speech_signal(
        105.0,
        mud_freq_hz=175.0,
        mud_amp=0.02,
        mud_burst_amp=0.10,
    )
    freqs, measured_db, target_db = _muddy_spectrum(peak_hz=175.0, excess_db=4.0)
    proposal = propose_dynamic_mud_band(
        audio,
        SAMPLE_RATE,
        freqs,
        measured_db,
        target_db,
        _base_eq_settings(snr_db=24.0),
    )
    assert proposal is not None
    assert 165.0 <= proposal["frequency_hz"] <= 185.0
    assert abs(proposal["estimated_f0_hz"] - 105.0) <= 5.0
    assert -34.0 <= proposal["threshold_db"] <= -14.0
    assert -3.5 <= proposal["range_db"] <= -1.5


def test_pitch_aware_uses_secondary_peak_outside_f0_guard() -> None:
    audio = _make_voiced_speech_signal(
        210.0,
        mud_freq_hz=145.0,
        mud_amp=0.015,
        mud_burst_amp=0.08,
        voice_amp=0.05,
    )
    freqs, _, target_db = _flat_spectrum()
    oct_f0 = np.log2(np.maximum(freqs, 1.0) / 210.0)
    oct_mud = np.log2(np.maximum(freqs, 1.0) / 145.0)
    measured_db = (
        target_db
        + 4.2 * np.exp(-0.5 * (oct_f0 / 0.10) ** 2)
        + 3.6 * np.exp(-0.5 * (oct_mud / 0.12) ** 2)
    )
    proposal = propose_dynamic_mud_band(
        audio,
        SAMPLE_RATE,
        freqs,
        measured_db,
        target_db,
        _base_eq_settings(snr_db=24.0),
    )
    assert proposal is not None
    assert 135.0 <= proposal["frequency_hz"] <= 155.0
    assert abs(proposal["estimated_f0_hz"] - 210.0) <= 5.0


def test_build_eq_candidate_settings_applies_and_preserves_user_edits() -> None:
    proposal = {
        "enabled": True,
        "band_index": 1,
        "frequency_hz": 175.0,
        "q": 1.7,
        "threshold_db": -22.5,
        "range_db": -2.5,
        "attack_ms": 18.0,
        "release_ms": 130.0,
        "peak_excess_db": 3.8,
        "mud_burst_db": 5.2,
        "reason": "low-mid proximity boom detected",
    }
    zeros = [0.0] * EQ_BAND_COUNT
    qs = [1.41] * EQ_BAND_COUNT

    # 1. Unedited tone band 1 receives the proposal; other 9 tone bands untouched.
    base_eq = EQSettings()
    candidate = build_eq_candidate_settings(
        base_eq,
        EQ_FREQUENCIES,
        zeros,
        qs,
        layer="correction",
        dynamic_mud_proposal=proposal,
    )
    assert candidate.tone_bands is not None
    mud_band = candidate.tone_bands[1]
    assert mud_band.dynamic_enabled is True
    assert mud_band.enabled is True
    assert mud_band.gain_db == 0.0
    assert mud_band.frequency_hz == 175.0
    assert mud_band.q == 1.7
    assert mud_band.dynamic_threshold_db == -22.5
    assert mud_band.dynamic_range_db == -2.5
    assert mud_band.dynamic_attack_ms == 18.0
    assert mud_band.dynamic_release_ms == 130.0
    for idx in range(EQ_BAND_COUNT):
        if idx != 1:
            assert candidate.tone_bands[idx] == base_eq.bands[idx]

    # 2. User-edited gain on band 1 preserves tone band 1 untouched.
    edited_gain_bands = list(base_eq.bands)
    edited_gain_bands[1] = EQBandSettings(
        filter_type="bell",
        frequency_hz=160.0,
        gain_db=2.0,
        q=1.41,
    )
    edited_eq = EQSettings(bands=edited_gain_bands)
    preserved_gain = build_eq_candidate_settings(
        edited_eq,
        EQ_FREQUENCIES,
        zeros,
        qs,
        layer="correction",
        dynamic_mud_proposal=proposal,
    )
    assert preserved_gain.tone_bands == tuple(edited_gain_bands)

    # 3. Non-bell filter on band 1 preserves tone band 1 untouched.
    notch_bands = list(base_eq.bands)
    notch_bands[1] = EQBandSettings(
        filter_type="notch",
        frequency_hz=160.0,
        gain_db=0.0,
        q=4.0,
    )
    notch_eq = EQSettings(bands=notch_bands)
    preserved_notch = build_eq_candidate_settings(
        notch_eq,
        EQ_FREQUENCIES,
        zeros,
        qs,
        layer="correction",
        dynamic_mud_proposal=proposal,
    )
    assert preserved_notch.tone_bands == tuple(notch_bands)

    # 4. Already-dynamic EQ on ANY other band preserves the entire tone layer untouched.
    dyn_other_bands = list(base_eq.bands)
    dyn_other_bands[4] = EQBandSettings(
        filter_type="bell",
        frequency_hz=1280.0,
        gain_db=0.0,
        q=2.0,
        dynamic_enabled=True,
        dynamic_threshold_db=-24.0,
        dynamic_range_db=-3.0,
        dynamic_attack_ms=15.0,
        dynamic_release_ms=120.0,
    )
    dyn_other_eq = EQSettings(bands=dyn_other_bands)
    preserved_dyn = build_eq_candidate_settings(
        dyn_other_eq,
        EQ_FREQUENCIES,
        zeros,
        qs,
        layer="correction",
        dynamic_mud_proposal=proposal,
    )
    assert preserved_dyn.tone_bands == tuple(dyn_other_bands)


def test_simulate_candidate_chain_applies_dynamic_tone_band() -> None:
    audio = _make_speech_like_signal(
        duration_s=1.0,
        mud_freq_hz=170.0,
        mud_amp=0.02,
        mud_burst_amp=0.35,
        mid_amp=0.05,
    )
    chain_off = {
        "gate": {"enabled": False},
        "rnnoise": {"enabled": False},
        "deesser": {"enabled": False},
        "compressor": {"enabled": False},
        "limiter": {"enabled": False},
        "return_output_audio": True,
    }
    zeros = [0.0] * EQ_BAND_COUNT
    qs = [1.41] * EQ_BAND_COUNT

    static_eq = build_eq_candidate_settings(
        EQSettings(),
        EQ_FREQUENCIES,
        zeros,
        qs,
        layer="correction",
    )
    dynamic_eq = build_eq_candidate_settings(
        EQSettings(),
        EQ_FREQUENCIES,
        zeros,
        qs,
        layer="correction",
        dynamic_mud_proposal={
            "enabled": True,
            "band_index": 1,
            "frequency_hz": 170.0,
            "q": 1.6,
            "threshold_db": -28.0,
            "range_db": -3.5,
            "attack_ms": 18.0,
            "release_ms": 130.0,
        },
    )

    static_res = simulate_candidate_chain(audio, SAMPLE_RATE, static_eq.to_dict(), chain_off)
    dynamic_res = simulate_candidate_chain(audio, SAMPLE_RATE, dynamic_eq.to_dict(), chain_off)
    static_repeat = simulate_candidate_chain(audio, SAMPLE_RATE, static_eq.to_dict(), chain_off)

    static_out = np.asarray(static_res["output_audio"], dtype=np.float64)
    dynamic_out = np.asarray(dynamic_res["output_audio"], dtype=np.float64)
    static_repeat_out = np.asarray(static_repeat["output_audio"], dtype=np.float64)

    # Static-only path stays bit-exact.
    assert np.array_equal(static_out, static_repeat_out)
    # Dynamic mud band measurably reduces the loud 170 Hz burst.
    burst_rms_static = float(np.sqrt(np.mean(static_out[2000:12000] ** 2)))
    burst_rms_dynamic = float(np.sqrt(np.mean(dynamic_out[2000:12000] ** 2)))
    assert burst_rms_dynamic < burst_rms_static * 0.96


def test_auto_eq_explanation_includes_dynamic_mud_detail() -> None:
    proposal = {
        "enabled": True,
        "band_index": 1,
        "frequency_hz": 180.0,
        "q": 1.6,
        "threshold_db": -22.0,
        "range_db": -2.5,
        "attack_ms": 18.0,
        "release_ms": 130.0,
    }
    expected_line = "Dynamic mud control: up to -2.5 dB around 180 Hz when low-mid boom builds up."

    applied = explain_auto_eq(
        {
            "recommendation_status": "apply",
            "dynamic_mud_proposal": proposal,
        }
    )
    assert expected_line in applied.details

    reduced = explain_auto_eq(
        {
            "recommendation_status": "reduced",
            "recommendation_reasons": ["overall confidence is below full-strength threshold"],
            "dynamic_mud_proposal": proposal,
        }
    )
    assert expected_line in reduced.details

    abstained = explain_auto_eq(
        {
            "recommendation_status": "abstain",
            "abstention_reasons": ["capture quality score is too low"],
            "dynamic_mud_proposal": proposal,
        }
    )
    assert expected_line not in abstained.details


def test_voice_setup_candidate_eq_forwards_dynamic_mud_proposal() -> None:
    from mic_eq.ui.voice_setup_flow import _candidate_eq

    proposal = {
        "enabled": True,
        "band_index": 1,
        "frequency_hz": 175.0,
        "q": 1.65,
        "threshold_db": -21.0,
        "range_db": -2.0,
        "attack_ms": 18.0,
        "release_ms": 130.0,
    }
    eq_candidate = {
        "enabled": True,
        "apply_recommended": True,
        "band_freqs": list(EQ_FREQUENCIES),
        "band_gains": [0.0] * EQ_BAND_COUNT,
        "band_qs": [1.41] * EQ_BAND_COUNT,
        "dynamic_mud_proposal": proposal,
    }
    base_eq = EQSettings()
    result = _candidate_eq(base_eq, eq_candidate)
    assert result.tone_bands is not None
    assert result.tone_bands[1].dynamic_enabled is True
    assert result.tone_bands[1].frequency_hz == 175.0
    assert result.tone_bands[1].dynamic_range_db == -2.0

    # Abstaining setup result must not apply the dynamic mud band.
    abstain_result = _candidate_eq(
        base_eq,
        {**eq_candidate, "apply_recommended": False},
    )
    assert abstain_result == base_eq
