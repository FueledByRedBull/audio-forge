//! Pure-Rust EQ, Vicanek, filter-type, offline chain, and dynamic-EQ validation
//! tests migrated from Python (`test_eq_vicanek_parity.py`, `test_eq_filter_types.py`,
//! `test_eq_native_response.py`, and validation coverage mirroring
//! `test_dynamic_eq_and_atten_limit.py`).

use std::f64::consts::{FRAC_1_SQRT_2, PI};

use crate::analysis::eq_response::{
    predict_eq_response, rbj_biquad_coefficients, vicanek_biquad_coefficients,
};
use crate::audio::processor::python_api::{run_simulate_auto_eq_chain, OfflineChainParams};
use crate::dsp::eq::{
    validate_eq_dynamic_attack_ms, validate_eq_dynamic_range_db, validate_eq_dynamic_release_ms,
    validate_eq_dynamic_threshold_db, EqBandConfig, EqFilterType, ParametricEQ, NUM_BANDS,
};
use crate::dsp::svf::biquad_to_svf;
use crate::dsp::true_peak::TruePeakDetector;

fn default_typed_bands() -> [EqBandConfig; NUM_BANDS] {
    std::array::from_fn(EqBandConfig::default_for_index)
}

fn analog_prototype_mag_db(
    filter_type: EqFilterType,
    fc: f64,
    gain_db: f64,
    q: f64,
    freq_hz: f64,
) -> f64 {
    let u = freq_hz / fc;
    let u2 = u * u;
    let amp = 10.0_f64.powf(gain_db / 40.0);
    let mag_sq = match filter_type {
        EqFilterType::Bell => {
            let re = 1.0 - u2;
            let num_im = amp * u / q;
            let den_im = u / (amp * q);
            (re * re + num_im * num_im) / (re * re + den_im * den_im)
        }
        EqFilterType::LowShelf => {
            let num_re = amp - u2;
            let den_re = 1.0 - amp * u2;
            let im = amp.sqrt() * u / q;
            amp * amp * (num_re * num_re + im * im) / (den_re * den_re + im * im)
        }
        EqFilterType::HighShelf => {
            let num_re = 1.0 - amp * u2;
            let den_re = amp - u2;
            let im = amp.sqrt() * u / q;
            amp * amp * (num_re * num_re + im * im) / (den_re * den_re + im * im)
        }
        EqFilterType::LowPass => {
            let re = 1.0 - u2;
            let im = u / q;
            1.0 / (re * re + im * im)
        }
        EqFilterType::HighPass => {
            let re = 1.0 - u2;
            let im = u / q;
            (u2 * u2) / (re * re + im * im)
        }
        EqFilterType::Notch => {
            let re = 1.0 - u2;
            let im = u / q;
            (re * re) / (re * re + im * im)
        }
    };
    20.0 * mag_sq.max(0.0).sqrt().max(1.0e-10).log10()
}

fn eval_biquad_db(
    coeffs: (f64, f64, f64, f64, f64, f64),
    freqs: &[f64],
    sample_rate: f64,
) -> Vec<f64> {
    let (mut b0, mut b1, mut b2, a0, mut a1, mut a2) = coeffs;
    b0 /= a0;
    b1 /= a0;
    b2 /= a0;
    a1 /= a0;
    a2 /= a0;
    freqs
        .iter()
        .map(|&freq_hz| {
            let w = 2.0 * PI * freq_hz / sample_rate;
            let cos_w = w.cos();
            let sin_w = w.sin();
            let cos_2w = (2.0 * w).cos();
            let sin_2w = (2.0 * w).sin();
            let num_re = b0 + b1 * cos_w + b2 * cos_2w;
            let num_im = -b1 * sin_w - b2 * sin_2w;
            let den_re = 1.0 + a1 * cos_w + a2 * cos_2w;
            let den_im = -a1 * sin_w - a2 * sin_2w;
            let mag = ((num_re * num_re + num_im * num_im)
                / (den_re * den_re + den_im * den_im).max(1.0e-30))
            .sqrt();
            20.0 * mag.max(1.0e-10).log10()
        })
        .collect()
}

fn biquad_to_svf_mag_db(
    coeffs: (f64, f64, f64, f64, f64, f64),
    freqs: &[f64],
    sample_rate: f64,
) -> Vec<f64> {
    let (mut b0, mut b1, mut b2, a0, mut a1, mut a2) = coeffs;
    b0 /= a0;
    b1 /= a0;
    b2 /= a0;
    a1 /= a0;
    a2 /= a0;
    let s_plus = 1.0 + a1 + a2;
    let s_minus = 1.0 - a1 + a2;
    let g = (s_plus / s_minus).sqrt();
    let denom_prod = (s_plus * s_minus).sqrt();
    let k = 2.0 * (1.0 - a2) / denom_prod;
    let m0 = (b0 - b1 + b2) / s_minus;
    let h_dc = (b0 + b1 + b2) / s_plus;
    let m2 = h_dc - m0;
    let m1 = 2.0 * (b0 - b2) / denom_prod - m0 * k;

    freqs
        .iter()
        .map(|&f| {
            let mag = if f <= 0.0 {
                (m0 + m2).abs()
            } else if f >= 0.5 * sample_rate {
                m0.abs()
            } else {
                let w = (PI * f / sample_rate).tan();
                let g2 = g * g;
                let w2 = w * w;
                let den_re = g2 - w2;
                let den_im = k * g * w;
                let num_re = m0 * den_re + m2 * g2;
                let num_im = (m0 * k + m1) * g * w;
                ((num_re * num_re + num_im * num_im)
                    / (den_re * den_re + den_im * den_im).max(1.0e-300))
                .sqrt()
            };
            20.0 * mag.max(1.0e-10).log10()
        })
        .collect()
}

fn geomspace(start: f64, end: f64, count: usize) -> Vec<f64> {
    assert!(count >= 2 && start > 0.0 && end > 0.0);
    let ratio = end / start;
    (0..count)
        .map(|i| start * ratio.powf(i as f64 / (count - 1) as f64))
        .collect()
}

fn linspace(start: f64, end: f64, count: usize) -> Vec<f64> {
    assert!(count >= 2);
    let span = end - start;
    (0..count)
        .map(|i| start + span * (i as f64 / (count - 1) as f64))
        .collect()
}

fn assert_all_close(actual: &[f64], expected: &[f64], atol: f64, context: &str) {
    assert_eq!(actual.len(), expected.len(), "{context}: length mismatch");
    for (idx, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
        assert!(
            (a - e).abs() <= atol,
            "{context}[{idx}]: actual={a}, expected={e}, diff={} > {atol}",
            (a - e).abs()
        );
    }
}

#[test]
fn vicanek_biquad_matches_svf_transfer_function() {
    let cases = [
        (EqFilterType::Bell, 1_000.0, 6.0, 1.4),
        (EqFilterType::Bell, 12_000.0, -9.0, 2.0),
        (EqFilterType::Bell, 16_000.0, 12.0, 1.2),
        (EqFilterType::LowShelf, 120.0, 6.0, 0.707),
        (EqFilterType::LowShelf, 12_000.0, -6.0, 0.8),
        (EqFilterType::HighShelf, 12_000.0, 6.0, 0.707),
        (EqFilterType::HighShelf, 16_000.0, -9.0, 0.9),
        (EqFilterType::LowPass, 12_000.0, 0.0, 0.707),
        (EqFilterType::HighPass, 12_000.0, 0.0, 0.707),
        (EqFilterType::Notch, 12_000.0, 0.0, 4.0),
    ];

    for sample_rate in [44_100.0, 48_000.0, 96_000.0] {
        let mut freqs = Vec::with_capacity(66);
        freqs.push(0.0);
        freqs.extend(geomspace(20.0, sample_rate * 0.49, 64));
        freqs.push(sample_rate * 0.5);

        for (filter_type, fc, gain_db, q) in cases {
            let coeffs = vicanek_biquad_coefficients(gain_db, q, fc, filter_type, sample_rate);
            assert_eq!(
                coeffs.3, 1.0,
                "expected normalized a0=1.0 for {filter_type:?} sr={sample_rate}"
            );

            let predicted = predict_eq_response(
                &freqs,
                &[gain_db],
                &[q],
                &[fc],
                Some(&[filter_type]),
                Some(&[12]),
                Some(&[true]),
                sample_rate,
            )
            .expect("valid single-band prediction");

            let svf_coeffs = if filter_type.is_pass() {
                // 12 dB/oct Butterworth pass filter overrides Q to 1/sqrt(2).
                vicanek_biquad_coefficients(0.0, FRAC_1_SQRT_2, fc, filter_type, sample_rate)
            } else {
                coeffs
            };
            let svf_db = biquad_to_svf_mag_db(svf_coeffs, &freqs, sample_rate);
            assert_all_close(
                &predicted,
                &svf_db,
                1.0e-9,
                &format!("svf transfer mismatch {filter_type:?} sr={sample_rate} fc={fc}"),
            );

            let mapped = biquad_to_svf(
                svf_coeffs.0,
                svf_coeffs.1,
                svf_coeffs.2,
                svf_coeffs.4,
                svf_coeffs.5,
            )
            .expect("biquad_to_svf must succeed");
            let mapped_db: Vec<f64> = freqs
                .iter()
                .map(|&f| mapped.magnitude_response_db(filter_type.biquad_type(), f, sample_rate))
                .collect();
            assert_all_close(
                &predicted,
                &mapped_db,
                1.0e-9,
                &format!("SvfParams mismatch {filter_type:?} sr={sample_rate} fc={fc}"),
            );
        }
    }
}

#[test]
fn vicanek_boost_cut_symmetry_is_exact() {
    let sample_rate = 48_000.0;
    let freqs = [
        0.0, 20.0, 100.0, 1_000.0, 4_000.0, 8_000.0, 12_000.0, 16_000.0, 20_000.0, 24_000.0,
    ];
    for filter_type in [
        EqFilterType::Bell,
        EqFilterType::LowShelf,
        EqFilterType::HighShelf,
    ] {
        for fc in [80.0, 1_000.0, 8_000.0, 12_000.0, 16_000.0, 20_000.0] {
            for gain_db in [3.0, 6.0, 12.0] {
                for q in [0.5, FRAC_1_SQRT_2, 1.4, 4.0] {
                    let boost = predict_eq_response(
                        &freqs,
                        &[gain_db],
                        &[q],
                        &[fc],
                        Some(&[filter_type]),
                        None,
                        None,
                        sample_rate,
                    )
                    .expect("boost response");
                    let cut = predict_eq_response(
                        &freqs,
                        &[-gain_db],
                        &[q],
                        &[fc],
                        Some(&[filter_type]),
                        None,
                        None,
                        sample_rate,
                    )
                    .expect("cut response");
                    let sum: Vec<f64> = boost.iter().zip(cut.iter()).map(|(b, c)| b + c).collect();
                    assert_all_close(
                        &sum,
                        &[0.0; 10],
                        1.0e-9,
                        &format!("symmetry {filter_type:?} fc={fc} g={gain_db} q={q}"),
                    );
                }
            }
        }
    }
}

#[test]
fn vicanek_decramps_near_nyquist_versus_rbj() {
    let sample_rate = 48_000.0;
    let nyquist = sample_rate * 0.5;
    let all_probes = geomspace(20.0, 22_000.0, 120);

    let cases = [
        (EqFilterType::Bell, 12_000.0, 9.0, 1.4),
        (EqFilterType::Bell, 16_000.0, -9.0, 2.0),
        (EqFilterType::HighShelf, 12_000.0, 6.0, 0.707),
        (EqFilterType::HighShelf, 16_000.0, -6.0, 0.8),
        (EqFilterType::LowShelf, 12_000.0, 6.0, 0.707),
        (EqFilterType::LowPass, 12_000.0, 0.0, 0.707),
        (EqFilterType::LowPass, 16_000.0, 0.0, 0.707),
        (EqFilterType::HighPass, 12_000.0, 0.0, 0.707),
        (EqFilterType::Notch, 12_000.0, 0.0, 2.0),
    ];

    for (filter_type, fc, gain_db, q) in cases {
        let probes: Vec<f64> = if filter_type == EqFilterType::Notch {
            all_probes
                .iter()
                .copied()
                .filter(|&f| (f - fc).abs() >= 0.05 * fc)
                .collect()
        } else {
            all_probes.clone()
        };
        let vicanek_coeffs = vicanek_biquad_coefficients(gain_db, q, fc, filter_type, sample_rate);
        let rbj_coeffs = rbj_biquad_coefficients(gain_db, q, fc, filter_type, sample_rate);
        let vicanek_db = eval_biquad_db(vicanek_coeffs, &probes, sample_rate);
        let rbj_db = eval_biquad_db(rbj_coeffs, &probes, sample_rate);

        let mut vicanek_err = 0.0_f64;
        let mut rbj_err = 0.0_f64;
        for ((&v, &r), &f) in vicanek_db.iter().zip(rbj_db.iter()).zip(probes.iter()) {
            let analog = analog_prototype_mag_db(filter_type, fc, gain_db, q, f);
            vicanek_err = vicanek_err.max((v - analog).abs());
            rbj_err = rbj_err.max((r - analog).abs());
        }
        let max_allowed = if filter_type == EqFilterType::LowPass {
            2.5
        } else {
            1.5
        };
        assert!(
            vicanek_err < rbj_err && vicanek_err < max_allowed,
            "{filter_type:?} fc={fc}: vicanek_err={vicanek_err}, rbj_err={rbj_err}"
        );

        if matches!(
            filter_type,
            EqFilterType::Bell | EqFilterType::LowShelf | EqFilterType::HighShelf
        ) {
            let nyq_db = eval_biquad_db(vicanek_coeffs, &[nyquist], sample_rate)[0];
            let expected_nyq = analog_prototype_mag_db(filter_type, fc, gain_db, q, nyquist);
            assert!(
                (nyq_db - expected_nyq).abs() < 1.0e-9,
                "{filter_type:?} fc={fc}: nyq_db={nyq_db} vs expected={expected_nyq}"
            );
        } else if filter_type == EqFilterType::LowPass {
            let fc_db = eval_biquad_db(vicanek_coeffs, &[fc], sample_rate)[0];
            let expected_fc = 20.0 * q.log10();
            assert!(
                (fc_db - expected_fc).abs() < 1.0e-8,
                "LowPass fc={fc}: fc_db={fc_db} vs expected={expected_fc}"
            );
        }
    }
}

#[test]
fn vicanek_extreme_boundary_fallback_is_finite() {
    let sample_rate = 48_000.0;
    let freqs = [0.0, 20.0, 1_000.0, 20_000.0, 24_000.0];
    for filter_type in [
        EqFilterType::Bell,
        EqFilterType::LowShelf,
        EqFilterType::HighShelf,
        EqFilterType::LowPass,
        EqFilterType::HighPass,
        EqFilterType::Notch,
    ] {
        let coeffs = vicanek_biquad_coefficients(6.0, 1.0, 0.01, filter_type, sample_rate);
        let values = [coeffs.0, coeffs.1, coeffs.2, coeffs.3, coeffs.4, coeffs.5];
        assert!(
            values.iter().all(|v| v.is_finite()),
            "non-finite coefficients for {filter_type:?}"
        );
        let mag_db = eval_biquad_db(coeffs, &freqs, sample_rate);
        assert!(
            mag_db.iter().all(|v| v.is_finite()),
            "non-finite magnitude response for {filter_type:?}"
        );
    }
}

#[test]
fn vicanek_near_nyquist_lowpass_and_shelves_stay_bounded() {
    let but4_qs = [
        0.509_795_579_104_159_2,
        0.601_344_886_935_045_3,
        0.899_976_223_136_415_6,
        2.562_915_447_741_506,
    ];
    for (sr, fc) in [
        (44_100.0, 20_000.0),
        (48_000.0, 20_000.0),
        (48_000.0, 23_999.0),
    ] {
        let probes = linspace(0.0, 0.5 * sr, 401);
        let single = predict_eq_response(
            &probes,
            &[0.0],
            &[FRAC_1_SQRT_2],
            &[fc],
            Some(&[EqFilterType::LowPass]),
            None,
            None,
            sr,
        )
        .expect("single lowpass");
        assert!(single.iter().copied().fold(f64::NEG_INFINITY, f64::max) <= 1.0e-6);

        let mut cascade = vec![0.0_f64; probes.len()];
        for q in but4_qs {
            let section = predict_eq_response(
                &probes,
                &[0.0],
                &[q],
                &[fc],
                Some(&[EqFilterType::LowPass]),
                None,
                None,
                sr,
            )
            .expect("cascade lowpass section");
            for (slot, val) in cascade.iter_mut().zip(section.iter()) {
                *slot += val;
            }
        }
        assert!(cascade.iter().copied().fold(f64::NEG_INFINITY, f64::max) <= 1.0e-5);
    }

    for filter_type in [EqFilterType::LowShelf, EqFilterType::HighShelf] {
        for (sr, fc, gain_db, q) in [
            (44_100.0, 20_000.0, 12.0, FRAC_1_SQRT_2),
            (48_000.0, 23_999.0, 6.0, FRAC_1_SQRT_2),
            (48_000.0, 23_999.0, 12.0, FRAC_1_SQRT_2),
            (192_000.0, 95_999.0, 0.0001, 10.0),
        ] {
            let probes = linspace(0.0, 0.5 * sr, 401);
            let boost = predict_eq_response(
                &probes,
                &[gain_db],
                &[q],
                &[fc],
                Some(&[filter_type]),
                None,
                None,
                sr,
            )
            .expect("shelf boost");
            let cut = predict_eq_response(
                &probes,
                &[-gain_db],
                &[q],
                &[fc],
                Some(&[filter_type]),
                None,
                None,
                sr,
            )
            .expect("shelf cut");
            for (idx, (&b, (&c, &f))) in boost.iter().zip(cut.iter().zip(probes.iter())).enumerate()
            {
                assert!(
                    (b + c).abs() <= 1.0e-9,
                    "{filter_type:?} sr={sr} fc={fc} idx={idx}: boost+cut={}",
                    b + c
                );
                let analog = analog_prototype_mag_db(filter_type, fc, gain_db, q, f);
                assert!(
                    (b - analog).abs() < 1.0,
                    "{filter_type:?} sr={sr} fc={fc} f={f}: b={b} analog={analog}"
                );
            }
        }
    }
}

#[test]
fn peaking_response_reaches_configured_center_gain() {
    for (band_index, frequency_hz, gain_db, q) in [
        (1, 160.0, -12.0, 0.1),
        (4, 1_000.0, 6.0, 2.0),
        (7, 8_000.0, 12.0, 10.0),
    ] {
        let mut eq = ParametricEQ::new(48_000.0);
        let mut cfg = eq.get_band_config(band_index).expect("valid band");
        cfg.filter_type = EqFilterType::Bell;
        cfg.frequency_hz = frequency_hz;
        cfg.gain_db = gain_db;
        cfg.q = q;
        cfg.enabled = true;
        eq.set_band_config(band_index, cfg);

        let response = eq.magnitude_response_db(&[frequency_hz]);
        assert!(
            (response[0] - gain_db).abs() < 1.0e-8,
            "band {band_index}: got {}, expected {gain_db}",
            response[0]
        );
    }
}

#[test]
fn notch_band_ignores_gain_and_preserves_skirts() {
    let mut eq = ParametricEQ::new(48_000.0);
    let mut cfg = eq.get_band_config(4).expect("valid band");
    cfg.filter_type = EqFilterType::Notch;
    cfg.frequency_hz = 1_000.0;
    cfg.gain_db = 12.0;
    cfg.q = 8.0;
    cfg.slope_db_per_octave = 12;
    cfg.enabled = true;
    eq.set_band_config(4, cfg);

    let response = eq.magnitude_response_db(&[100.0, 1_000.0, 10_000.0]);
    assert!(response[1] < -150.0, "notch center was {}", response[1]);
    assert!(response[0].abs() < 0.1, "low skirt was {}", response[0]);
    assert!(response[2].abs() < 0.1, "high skirt was {}", response[2]);
}

#[test]
fn disabled_high_pass_band_is_flat_and_finite() {
    let mut eq = ParametricEQ::new(48_000.0);
    let mut cfg = eq.get_band_config(4).expect("valid band");
    cfg.filter_type = EqFilterType::HighPass;
    cfg.frequency_hz = 20_000.0;
    cfg.gain_db = 12.0;
    cfg.q = 10.0;
    cfg.slope_db_per_octave = 48;
    cfg.enabled = false;
    eq.set_band_config(4, cfg);

    let freqs = geomspace(20.0, 20_000.0, 100);
    let response = eq.magnitude_response_db(&freqs);
    assert_all_close(&response, &vec![0.0; 100], 1.0e-12, "disabled high_pass");
}

#[test]
fn default_eq_preserves_audio_bit_exact_with_zero_max_response() {
    let sample_rate = 48_000.0;
    let audio: Vec<f32> = (0..48_000)
        .map(|n| 0.2 * (n as f32 * (2.0 * std::f32::consts::PI * 997.0 / 48_000.0)).sin())
        .collect();
    let mut output = audio.clone();

    let mut eq = ParametricEQ::new(sample_rate);
    eq.reset();
    eq.process_block_inplace(&mut output);

    assert_eq!(output, audio);
    let response_freqs = geomspace(20.0, 20_000.0, 512);
    let max_response_db = eq
        .magnitude_response_db(&response_freqs)
        .into_iter()
        .fold(f64::NEG_INFINITY, f64::max);
    assert!(max_response_db.abs() < 1.0e-12);
}

#[test]
fn steep_48db_high_pass_noise_stays_finite_with_finite_true_peak() {
    let mut state = 0x000A_0D10_u32;
    let audio: Vec<f32> = (0..48_000)
        .map(|_| {
            // Deterministic pseudo-random signal bounded in [-0.2, 0.2].
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            let unit = (state as f32 / u32::MAX as f32) * 2.0 - 1.0;
            unit * 0.2
        })
        .collect();
    let mut output = audio;

    let mut eq = ParametricEQ::new(48_000.0);
    let mut cfg = eq.get_band_config(0).expect("valid band");
    cfg.filter_type = EqFilterType::HighPass;
    cfg.frequency_hz = 80.0;
    cfg.gain_db = 0.0;
    cfg.q = 1.41;
    cfg.slope_db_per_octave = 48;
    cfg.enabled = true;
    eq.set_band_config(0, cfg);
    eq.reset();
    eq.process_block_inplace(&mut output);

    assert!(output.iter().all(|s| s.is_finite()));
    let mut detector = TruePeakDetector::new();
    let peak = detector.process_block(&output);
    assert!(peak.is_finite(), "true peak was not finite: {peak}");
}

#[test]
fn raw_preview_measures_intersample_peak() {
    let audio: Vec<f32> = (0..4_800)
        .map(|n| (0.8 * (2.0 * PI * 0.25 * n as f64 + PI / 4.0).sin()) as f32)
        .collect();
    let params = OfflineChainParams {
        full_chain: true,
        processing_mode: "raw".to_string(),
        limiter_enabled: false,
        return_output_audio: true,
        ..OfflineChainParams::default()
    };

    let result = run_simulate_auto_eq_chain(&audio, 48_000.0, &params).expect("raw chain");
    assert!(
        result.output_true_peak_db > result.output_sample_peak_db + 2.0,
        "true_peak_db={} vs sample_peak_db={}",
        result.output_true_peak_db,
        result.output_sample_peak_db
    );
    assert_eq!(result.output_audio.expect("output audio"), audio);
}

#[test]
fn eq_enabled_switch_bypasses_typed_eq_in_offline_chain() {
    let sample_rate = 48_000.0;
    let audio: Vec<f32> = (0..48_000)
        .map(|n| (0.05 * (2.0 * PI * 1_000.0 * n as f64 / sample_rate).sin()) as f32)
        .collect();
    let mut typed = default_typed_bands();
    typed[4] = EqBandConfig {
        filter_type: EqFilterType::Bell,
        frequency_hz: 1_000.0,
        gain_db: 9.0,
        q: 8.0,
        slope_db_per_octave: 12,
        enabled: true,
        ..EqBandConfig::default_for_index(4)
    };

    let base = OfflineChainParams {
        tone_bands: Some(typed),
        compressor_enabled: false,
        limiter_enabled: false,
        deesser_enabled: false,
        return_output_audio: true,
        ..OfflineChainParams::default()
    };
    let disabled = run_simulate_auto_eq_chain(
        &audio,
        sample_rate,
        &OfflineChainParams {
            eq_enabled: false,
            ..base.clone()
        },
    )
    .expect("eq disabled");
    let enabled = run_simulate_auto_eq_chain(
        &audio,
        sample_rate,
        &OfflineChainParams {
            eq_enabled: true,
            ..base
        },
    )
    .expect("eq enabled");

    let disabled_audio = disabled.output_audio.expect("disabled output");
    let enabled_audio = enabled.output_audio.expect("enabled output");
    assert!(disabled_audio
        .iter()
        .zip(audio.iter())
        .all(|(a, b)| (a - b).abs() <= 1.0e-6));
    assert!(enabled_audio
        .iter()
        .zip(audio.iter())
        .any(|(a, b)| (a - b).abs() > 1.0e-4));
}

#[test]
fn bypass_respects_already_prefiltered_capture() {
    let audio = vec![0.1_f32; 4_800];
    let common = OfflineChainParams {
        full_chain: true,
        processing_mode: "bypass".to_string(),
        limiter_enabled: false,
        return_output_audio: true,
        ..OfflineChainParams::default()
    };

    let filtered = run_simulate_auto_eq_chain(
        &audio,
        48_000.0,
        &OfflineChainParams {
            input_pre_filtered: false,
            ..common.clone()
        },
    )
    .expect("unfiltered bypass");
    let already_filtered = run_simulate_auto_eq_chain(
        &audio,
        48_000.0,
        &OfflineChainParams {
            input_pre_filtered: true,
            ..common
        },
    )
    .expect("prefiltered bypass");

    let already_out = already_filtered.output_audio.expect("prefiltered audio");
    let filtered_out = filtered.output_audio.expect("filtered audio");
    assert!(already_out
        .iter()
        .zip(audio.iter())
        .all(|(a, b)| (a - b).abs() <= 1.0e-6));
    assert!(filtered_out
        .iter()
        .zip(audio.iter())
        .any(|(a, b)| (a - b).abs() > 1.0e-4));
}

#[test]
fn typed_eq_full_chain_engages_limiter_and_respects_true_peak_ceiling() {
    let sample_rate = 48_000.0;
    let audio: Vec<f32> = (0..(48_000 * 2))
        .map(|n| (0.5 * (2.0 * PI * 1_000.0 * n as f64 / sample_rate).sin()) as f32)
        .collect();
    let typed: [EqBandConfig; NUM_BANDS] = std::array::from_fn(|index| EqBandConfig {
        filter_type: EqFilterType::Bell,
        frequency_hz: 1_000.0 + index as f64 * 10.0,
        gain_db: 12.0,
        q: 10.0,
        slope_db_per_octave: 12,
        enabled: true,
        ..EqBandConfig::default_for_index(index)
    });
    let params = OfflineChainParams {
        tone_bands: Some(typed),
        deesser_enabled: false,
        compressor_enabled: false,
        limiter_enabled: true,
        limiter_careful_output_enabled: true,
        ..OfflineChainParams::default()
    };

    let result = run_simulate_auto_eq_chain(&audio, sample_rate, &params).expect("limited chain");
    assert!(!result.non_finite_output);
    assert!(
        result.limiter_gain_reduction_db > 1.0,
        "expected limiter GR > 1 dB, got {}",
        result.limiter_gain_reduction_db
    );
    assert!(
        result.output_true_peak_db <= result.limiter_effective_ceiling_db + 0.05,
        "output_true_peak_db={} exceeded ceiling={} + 0.05",
        result.output_true_peak_db,
        result.limiter_effective_ceiling_db
    );
}

#[test]
fn full_chain_flushes_latency_and_returns_source_aligned_audio() {
    let mut audio = vec![0.0_f32; 4_096];
    audio[0] = 0.25;
    let params = OfflineChainParams {
        deesser_enabled: false,
        compressor_enabled: false,
        limiter_enabled: true,
        return_output_audio: true,
        ..OfflineChainParams::default()
    };

    let result = run_simulate_auto_eq_chain(&audio, 48_000.0, &params).expect("flushed chain");
    let output = result.output_audio.expect("output audio");
    assert_eq!(output.len(), audio.len());
    assert_eq!(result.processed_samples, audio.len());
    assert!(result.chain_latency_samples > 0);
    assert!(result.tail_flush_samples > result.chain_latency_samples);
    let (peak_idx, _) = output
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.abs().total_cmp(&b.abs()))
        .expect("non-empty output");
    assert_eq!(peak_idx, 0);
    assert!((output[0] - audio[0]).abs() <= 1.0e-6);
}

#[test]
fn eq_band_dynamic_validation_rejects_invalid_values() {
    let base = EqBandConfig::default_for_index(1);
    assert!(base.validate(1, 48_000.0).is_ok());

    for bad_threshold in [-61.0, 1.0, f64::NAN, f64::INFINITY] {
        assert!(validate_eq_dynamic_threshold_db(bad_threshold).is_err());
        let mut cfg = base;
        cfg.dynamic_threshold_db = bad_threshold;
        assert!(cfg.validate(1, 48_000.0).is_err());
    }
    for bad_range in [-19.0, 19.0, f64::NAN, f64::NEG_INFINITY] {
        assert!(validate_eq_dynamic_range_db(bad_range).is_err());
        let mut cfg = base;
        cfg.dynamic_range_db = bad_range;
        assert!(cfg.validate(1, 48_000.0).is_err());
    }
    for bad_attack in [0.5, 101.0, f64::NAN, f64::INFINITY] {
        assert!(validate_eq_dynamic_attack_ms(bad_attack).is_err());
        let mut cfg = base;
        cfg.dynamic_attack_ms = bad_attack;
        assert!(cfg.validate(1, 48_000.0).is_err());
    }
    for bad_release in [9.0, 501.0, f64::NAN, f64::INFINITY] {
        assert!(validate_eq_dynamic_release_ms(bad_release).is_err());
        let mut cfg = base;
        cfg.dynamic_release_ms = bad_release;
        assert!(cfg.validate(1, 48_000.0).is_err());
    }
}

#[cfg(feature = "vad")]
mod vad_tests {
    use crate::audio::processor::python_api::{
        run_simulate_gate_suppressor_order, GateSuppressorOrderParams,
    };
    use crate::config_ranges;
    use crate::dsp::noise_suppressor::NoiseModel;
    use crate::dsp::rnnoise::RNNOISE_FRAME_SIZE;
    use crate::dsp::vad::GateMode;

    fn default_gate_params(
        suppressor_before_gate: bool,
        suppressor_strength: f32,
        gate_mode: GateMode,
        gate_threshold_db: f64,
    ) -> GateSuppressorOrderParams {
        GateSuppressorOrderParams {
            suppressor_before_gate,
            suppressor_strength,
            noise_model: NoiseModel::RNNoise,
            attenuation_limit_db: config_ranges::DEEPFILTER_ATTENUATION_LIMIT_DEFAULT_DB as f32,
            vad_available: true,
            return_dry_audio: false,
            return_auto_makeup_activity: false,
            gate_enabled: config_ranges::GATE_ENABLED_DEFAULT,
            gate_mode,
            gate_threshold_db,
            gate_attack_ms: config_ranges::GATE_ATTACK_DEFAULT_MS,
            gate_release_ms: config_ranges::GATE_RELEASE_DEFAULT_MS,
            gate_range_db: config_ranges::GATE_RANGE_DEFAULT_DB,
            gate_vad_threshold: config_ranges::VAD_THRESHOLD_DEFAULT as f32,
            gate_vad_hold_time_ms: config_ranges::VAD_HOLD_DEFAULT_MS as f32,
            gate_vad_pre_gain: config_ranges::VAD_PRE_GAIN_DEFAULT as f32,
            gate_auto_threshold_enabled: config_ranges::GATE_AUTO_THRESHOLD_DEFAULT,
            gate_margin_db: config_ranges::GATE_MARGIN_DEFAULT_DB as f32,
        }
    }

    #[test]
    fn gate_suppressor_simulator_preserves_source_alignment() {
        let mut audio = vec![0.0_f32; 4 * RNNOISE_FRAME_SIZE + 123];
        audio[500..700].fill(0.1);
        let block_count = audio.len().div_ceil(RNNOISE_FRAME_SIZE);
        let vad_probabilities = vec![0.9_f32; block_count];

        for suppressor_before_gate in [false, true] {
            let params =
                default_gate_params(suppressor_before_gate, 0.0, GateMode::VadAssisted, -80.0);
            let result = run_simulate_gate_suppressor_order(&audio, &vad_probabilities, &params)
                .expect("gate suppressor simulation");
            assert_eq!(result.output_audio.len(), audio.len());
            assert_eq!(result.gate_gain.len(), block_count);
            assert_eq!(result.suppressor_latency_samples, RNNOISE_FRAME_SIZE);
        }
    }

    #[test]
    fn yell_pause_speech_recovers_for_every_gate_mode_rnnoise() {
        let sample_rate = 48_000_usize;
        let normal: Vec<f32> = (0..sample_rate)
            .map(|n| {
                let t = n as f32 / sample_rate as f32;
                0.07 * (2.0 * std::f32::consts::PI * 180.0 * t).sin()
                    + 0.025 * (2.0 * std::f32::consts::PI * 720.0 * t).sin()
            })
            .collect();
        let yell_len = sample_rate / 2;
        let pause_len = sample_rate * 2;
        let mut audio = Vec::with_capacity(yell_len + pause_len + normal.len());
        audio.extend(
            normal[..yell_len]
                .iter()
                .map(|&s| (s * 12.0).clamp(-0.98, 0.98)),
        );
        audio.resize(yell_len + pause_len, 0.0);
        audio.extend_from_slice(&normal);

        let block_count = audio.len().div_ceil(RNNOISE_FRAME_SIZE);
        let mut vad = vec![0.01_f32; block_count];
        let yell_blocks = yell_len.div_ceil(RNNOISE_FRAME_SIZE);
        vad[..yell_blocks].fill(0.99);
        let normal_start_block = (yell_len + pause_len) / RNNOISE_FRAME_SIZE;
        vad[normal_start_block..].fill(0.99);

        for mode_id in 0..3_u8 {
            let gate_mode = GateMode::from_u8(mode_id).expect("valid gate mode");
            let params = default_gate_params(false, 1.0, gate_mode, -45.0);
            let result = run_simulate_gate_suppressor_order(&audio, &vad, &params)
                .expect("rnnoise yell-pause-speech");
            assert_eq!(result.output_audio.len(), audio.len());
            assert!(result.output_audio.iter().all(|s| s.is_finite()));
            let resumed = &result.output_audio[result.output_audio.len() - sample_rate / 2..];
            let rms = (resumed
                .iter()
                .map(|&s| f64::from(s) * f64::from(s))
                .sum::<f64>()
                / resumed.len() as f64)
                .sqrt();
            assert!(rms > 1.0e-4, "gate_mode={mode_id} resumed rms={rms}");
            assert_eq!(result.gate_gain.len(), block_count);
            assert_eq!(result.suppressor_latency_samples, RNNOISE_FRAME_SIZE);
            assert_eq!(result.noise_model, "rnnoise");
            assert_eq!(result.gate_mode, mode_id);
        }
    }
}
