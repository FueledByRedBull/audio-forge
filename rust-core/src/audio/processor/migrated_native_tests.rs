//! Pure-Rust regression, offline render, headroom-rule, and config-range tests
//! migrated from the Python test suite so they execute directly against the
//! native core without Python/PyO3 overhead.

use super::python_api::{run_simulate_auto_eq_chain, OfflineChainMetrics, OfflineChainParams};
#[cfg(feature = "vad")]
use super::python_api::{
    run_simulate_gate_suppressor_order, silero_offline_probabilities, GateSuppressorOrderParams,
    OfflineVadError,
};
use crate::analysis::headroom::{
    headroom_excess_db, HEADROOM_TARGET_DB, LIMITER_GAIN_REDUCTION_WARN_DB, NATIVE_SAFETY_METRICS,
    TRUE_PEAK_GAIN_REDUCTION_WARN_DB,
};
use crate::config_ranges;
use crate::dsp::eq::NUM_BANDS;
#[cfg(feature = "vad")]
use crate::dsp::noise_suppressor::NoiseModel;
use crate::dsp::noise_suppressor::NOISE_MODEL_IDS;
#[cfg(feature = "vad")]
use crate::dsp::vad::GateMode;
use crate::dsp::AutoMakeupActivityInput;

const SAMPLE_RATE: f64 = 48_000.0;
const EQ_BANDS: [(f64, f64, f64); NUM_BANDS] = [
    (32.0, 0.0, 0.707),
    (64.0, 0.0, 0.707),
    (125.0, 0.0, 0.707),
    (250.0, 0.0, 0.707),
    (500.0, 0.0, 0.707),
    (1_000.0, 0.0, 0.707),
    (2_000.0, 0.0, 0.707),
    (4_000.0, 0.0, 0.707),
    (8_000.0, 0.0, 0.707),
    (16_000.0, 0.0, 0.707),
];

fn is_headroom_safe_metrics(metrics: &OfflineChainMetrics) -> bool {
    let pre_limiter = f64::from(metrics.pre_limiter_true_peak_headroom_db);
    let limiter_gr = f64::from(metrics.limiter_gain_reduction_db);
    let true_peak_gr = f64::from(metrics.true_peak_limiter_gain_reduction_db);
    pre_limiter.is_finite()
        && limiter_gr.is_finite()
        && true_peak_gr.is_finite()
        && headroom_excess_db(pre_limiter, limiter_gr, true_peak_gr) <= 0.0
}

fn sine_wave(len: usize, freq_hz: f64, amplitude: f64, sample_rate: f64) -> Vec<f32> {
    (0..len)
        .map(|i| {
            let t = i as f32 / sample_rate as f32;
            (amplitude * (2.0 * std::f64::consts::PI * freq_hz * f64::from(t)).sin()) as f32
        })
        .collect()
}

/// Independent polyphase Blackman-windowed sinc FIR matching
/// `16 * scipy.signal.firwin(taps, 1 / 16, window="blackman")`.
fn reference_blackman_fir(factor: usize, taps: usize) -> Vec<Vec<f64>> {
    let center = (taps - 1) as f64 / 2.0;
    let cutoff = 1.0 / (2.0 * factor as f64);
    let mut impulse = Vec::with_capacity(taps);
    for index in 0..taps {
        let offset = index as f64 - center;
        let sinc = if offset.abs() < f64::EPSILON {
            2.0 * cutoff
        } else {
            (2.0 * std::f64::consts::PI * cutoff * offset).sin() / (std::f64::consts::PI * offset)
        };
        let phase = 2.0 * std::f64::consts::PI * index as f64 / (taps - 1) as f64;
        let blackman = 0.42 - 0.5 * phase.cos() + 0.08 * (2.0 * phase).cos();
        impulse.push(sinc * blackman);
    }
    let scale = factor as f64 / impulse.iter().sum::<f64>();
    (0..factor)
        .map(|phase| {
            (0..taps.div_ceil(factor))
                .map(|tap| impulse.get(phase + factor * tap).copied().unwrap_or(0.0) * scale)
                .collect()
        })
        .collect()
}

/// Tail-inclusive oversampled peak matching `np.max(np.abs(upfirdn(h, x, up=factor)))`.
fn reference_true_peak_tail_inclusive(samples: &[f32], coefficients: &[Vec<f64>]) -> f64 {
    let factor = coefficients.len();
    let taps_per_phase = coefficients[0].len();
    let mut history = vec![0.0_f64; taps_per_phase];
    let mut peak = 0.0_f64;
    let mut nonzero_remaining = 0_usize;

    for sample in samples
        .iter()
        .copied()
        .chain(std::iter::repeat_n(0.0_f32, taps_per_phase))
    {
        if sample != 0.0 {
            nonzero_remaining = taps_per_phase;
        } else if nonzero_remaining == 0 {
            continue;
        } else {
            nonzero_remaining -= 1;
        }

        history.copy_within(..taps_per_phase - 1, 1);
        history[0] = f64::from(sample);
        for phase_coefficients in coefficients.iter().take(factor) {
            let interpolated = phase_coefficients
                .iter()
                .zip(history.iter())
                .map(|(coefficient, delayed)| coefficient * delayed)
                .sum::<f64>()
                .abs();
            if interpolated > peak {
                peak = interpolated;
            }
        }
    }

    peak
}

#[test]
fn full_chain_final_output_is_bounded() {
    for mode in ["normal", "bypass", "raw"] {
        for limiter_enabled in [false, true] {
            let mut audio = vec![1.5_f32; 960];
            if mode == "normal" {
                // Match `simulate_input_frontend_with_activity` input clamping
                // when gate/suppressor/pre-filter are all disabled.
                for sample in &mut audio {
                    *sample = sample.clamp(-1.0, 1.0);
                }
            }
            let params = OfflineChainParams {
                full_chain: true,
                processing_mode: mode.to_string(),
                input_pre_filtered: true,
                eq_enabled: false,
                bands: EQ_BANDS,
                compressor_enabled: false,
                deesser_enabled: false,
                limiter_enabled,
                limiter_ceiling_db: -6.0,
                limiter_careful_output_enabled: false,
                return_output_audio: true,
                ..OfflineChainParams::default()
            };
            let result =
                run_simulate_auto_eq_chain(&audio, SAMPLE_RATE, &params).expect("simulation ok");
            let output = result.output_audio.as_ref().expect("output_audio present");
            let ceiling = if limiter_enabled {
                10.0_f32.powf(-6.0 / 20.0)
            } else {
                1.0_f32
            };
            let max_abs = output.iter().copied().map(f32::abs).fold(0.0_f32, f32::max);
            assert!(
                max_abs <= ceiling + 1.0e-6,
                "mode={mode} limiter_enabled={limiter_enabled} max_abs={max_abs} ceiling={ceiling}"
            );
            let expected_ceiling_db = if limiter_enabled { -6.0_f32 } else { 0.0_f32 };
            assert!(
                (result.limiter_effective_ceiling_db - expected_ceiling_db).abs() <= 1.0e-6,
                "mode={mode} limiter_enabled={limiter_enabled} got={}",
                result.limiter_effective_ceiling_db
            );
            if mode == "raw" {
                // Raw skips the normal limiter; the true-peak stage keeps its 2 ms
                // (96-sample at 48 kHz) lookahead whether or not limiting is enabled.
                assert_eq!(result.chain_latency_samples, 96);
                assert_eq!(result.limiter_gain_reduction_db, 0.0);
            }
        }
    }
}

#[test]
fn pre_limiter_headroom_is_measured_before_any_protection() {
    let audio = sine_wave(4_800, 1_000.0, 0.4, SAMPLE_RATE);
    for (gain_db, expected_safe) in [(12.0_f64, false), (0.0_f64, true)] {
        let results: Vec<OfflineChainMetrics> = [false, true]
            .into_iter()
            .map(|enabled| {
                let params = OfflineChainParams {
                    eq_enabled: false,
                    bands: EQ_BANDS,
                    compressor_enabled: true,
                    compressor_ratio: 1.0,
                    compressor_makeup_gain_db: gain_db,
                    compressor_auto_makeup_enabled: false,
                    deesser_enabled: false,
                    limiter_enabled: enabled,
                    limiter_ceiling_db: -1.5,
                    limiter_careful_output_enabled: false,
                    return_output_audio: true,
                    ..OfflineChainParams::default()
                };
                run_simulate_auto_eq_chain(&audio, SAMPLE_RATE, &params).expect("simulation ok")
            })
            .collect();
        let expected_peak_db = 20.0 * 0.4_f64.log10() + gain_db;
        for (enabled, result) in [false, true].into_iter().zip(results.iter()) {
            assert!(
                (f64::from(result.pre_limiter_true_peak_db) - expected_peak_db).abs() <= 0.02,
                "gain_db={gain_db} enabled={enabled} got={} expected={expected_peak_db}",
                result.pre_limiter_true_peak_db
            );
            assert_eq!(is_headroom_safe_metrics(result), expected_safe);
            let output = result.output_audio.as_ref().expect("output_audio present");
            let max_abs = output.iter().copied().map(f32::abs).fold(0.0_f32, f32::max);
            assert!(max_abs <= 1.0);
            assert_eq!(result.true_peak_limiter_input_db.is_none(), !enabled);
        }
        assert!(
            (results[0].pre_limiter_true_peak_db - results[1].pre_limiter_true_peak_db).abs()
                <= 1.0e-5
        );
        if !expected_safe {
            assert!(results[1].output_true_peak_db < results[0].output_true_peak_db);
        }
    }
}

#[test]
fn hot_eq_candidate_cannot_pass_headroom_with_limiter_disabled() {
    let audio = sine_wave(4_800, 1_000.0, 0.4, SAMPLE_RATE);
    let mut bands = EQ_BANDS;
    bands[5] = (1_000.0, 12.0, 0.707);
    let params = OfflineChainParams {
        eq_enabled: true,
        bands,
        compressor_enabled: false,
        deesser_enabled: false,
        limiter_enabled: false,
        return_output_audio: true,
        ..OfflineChainParams::default()
    };
    let result = run_simulate_auto_eq_chain(&audio, SAMPLE_RATE, &params).expect("simulation ok");
    let output = result.output_audio.as_ref().expect("output_audio present");
    let max_sample = output.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    assert!(result.pre_limiter_true_peak_db > 3.9);
    assert_eq!(max_sample, 1.0);
    assert!(!is_headroom_safe_metrics(&result));
}

#[test]
fn raw_bounded_hot_signal_preserves_only_output_safety() {
    let audio = vec![0.95_f32; 480];
    for enabled in [false, true] {
        let params = OfflineChainParams {
            full_chain: true,
            processing_mode: "raw".to_string(),
            eq_enabled: true,
            bands: EQ_BANDS,
            deesser_enabled: true,
            compressor_enabled: true,
            limiter_enabled: enabled,
            limiter_ceiling_db: -1.5,
            limiter_careful_output_enabled: false,
            return_output_audio: true,
            ..OfflineChainParams::default()
        };
        let result =
            run_simulate_auto_eq_chain(&audio, SAMPLE_RATE, &params).expect("simulation ok");
        assert_eq!(result.compressor_gain_reduction_db, 0.0);
        assert_eq!(result.deesser_gain_reduction_db, 0.0);
        let output = result.output_audio.as_ref().expect("output_audio present");
        if enabled {
            let max_sample = output.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            assert!(max_sample <= 10.0_f32.powf(-1.5 / 20.0) + 1.0e-6);
            assert!(result.true_peak_limiter_gain_reduction_db > 0.0);
        } else {
            assert_eq!(output.as_slice(), audio.as_slice());
        }
    }
}

#[test]
fn native_limiter_pair_bounds_short_burst_on_independent_references() {
    let mut audio = vec![0.0_f32; 4_096];
    // A bounded near-Nyquist burst straddles a 480-sample block boundary.
    // This exposed a multi-dB overrun hidden by the original native detector.
    for (offset, sample) in audio[479..527].iter_mut().enumerate() {
        *sample = (2.0 * std::f64::consts::PI * 0.49 * offset as f64 + 0.7).sin() as f32;
    }
    let bands: [(f64, f64, f64); NUM_BANDS] =
        std::array::from_fn(|index| (100.0 * (index + 1) as f64, 0.0, 1.0));
    let references: [(usize, Vec<Vec<f64>>); 2] = [
        (2_047, reference_blackman_fir(16, 2_047)),
        (4_095, reference_blackman_fir(16, 4_095)),
    ];

    for sample_rate in [16_000.0, 44_100.0, 48_000.0, 96_000.0, 192_000.0] {
        for release_ms in [5.0, 80.0, 500.0] {
            let params = OfflineChainParams {
                eq_enabled: false,
                bands,
                compressor_enabled: false,
                deesser_enabled: false,
                limiter_enabled: true,
                limiter_ceiling_db: -1.5,
                limiter_release_ms: release_ms,
                limiter_careful_output_enabled: false,
                return_output_audio: true,
                ..OfflineChainParams::default()
            };
            let result =
                run_simulate_auto_eq_chain(&audio, sample_rate, &params).expect("simulation ok");
            let output = result.output_audio.as_ref().expect("output_audio present");
            assert_eq!(output.len(), audio.len());
            assert!(output.iter().all(|sample| sample.is_finite()));
            let max_abs = output.iter().copied().map(f32::abs).fold(0.0_f32, f32::max);
            assert!(max_abs > 0.1, "reject silent or unflushed result");
            for (taps, coefficients) in &references {
                let peak = reference_true_peak_tail_inclusive(output, coefficients);
                let peak_db = 20.0 * peak.log10();
                assert!(
                    peak_db <= -1.4,
                    "sample_rate={sample_rate} release_ms={release_ms} taps={taps} peak_db={peak_db}"
                );
            }
        }
    }
}

#[test]
fn offline_native_simulators_reject_nonfinite_audio_and_unsafe_rates() {
    let audio = vec![0.0_f32; 48_000];
    let invalid_audio = [f32::NAN];
    let params = OfflineChainParams {
        bands: EQ_BANDS,
        ..OfflineChainParams::default()
    };

    let err = run_simulate_auto_eq_chain(&invalid_audio, SAMPLE_RATE, &params)
        .expect_err("non-finite audio must fail");
    assert!(err.contains("finite samples"), "unexpected error: {err}");

    let err = run_simulate_auto_eq_chain(&audio, 40.0, &params)
        .expect_err("unsafe sample rate must fail");
    assert!(
        err.contains("finite and between"),
        "unexpected error: {err}"
    );

    #[cfg(feature = "vad")]
    {
        let gate_params = GateSuppressorOrderParams {
            suppressor_before_gate: false,
            suppressor_strength: 1.0,
            noise_model: NoiseModel::RNNoise,
            attenuation_limit_db: config_ranges::DEEPFILTER_ATTENUATION_LIMIT_DEFAULT_DB as f32,
            vad_available: true,
            return_dry_audio: false,
            return_auto_makeup_activity: false,
            gate_enabled: config_ranges::GATE_ENABLED_DEFAULT,
            gate_mode: GateMode::VadAssisted,
            gate_threshold_db: config_ranges::GATE_THRESHOLD_DEFAULT_DB,
            gate_attack_ms: config_ranges::GATE_ATTACK_DEFAULT_MS,
            gate_release_ms: config_ranges::GATE_RELEASE_DEFAULT_MS,
            gate_range_db: config_ranges::GATE_RANGE_DEFAULT_DB,
            gate_vad_threshold: config_ranges::VAD_THRESHOLD_DEFAULT as f32,
            gate_vad_hold_time_ms: config_ranges::VAD_HOLD_DEFAULT_MS as f32,
            gate_vad_pre_gain: config_ranges::VAD_PRE_GAIN_DEFAULT as f32,
            gate_auto_threshold_enabled: config_ranges::GATE_AUTO_THRESHOLD_DEFAULT,
            gate_margin_db: config_ranges::GATE_MARGIN_DEFAULT_DB as f32,
        };
        let err = run_simulate_gate_suppressor_order(&invalid_audio, &[], &gate_params)
            .expect_err("non-finite audio must fail");
        assert!(err.contains("finite samples"), "unexpected error: {err}");

        match silero_offline_probabilities(&audio, 48_000, f32::NAN) {
            Err(OfflineVadError::Input(message)) => {
                assert!(
                    message.contains("threshold must be finite"),
                    "unexpected error: {message}"
                );
            }
            other => panic!("expected OfflineVadError::Input, got {other:?}"),
        }
    }
}

#[test]
fn native_silence_delta_reports_actual_boost_or_unavailable() {
    let voice: Vec<f32> = (0..24_000)
        .map(|i| {
            let t = i as f64 / SAMPLE_RATE;
            (0.1 * (2.0 * std::f64::consts::PI * 1_000.0 * t).sin()) as f32
        })
        .collect();

    for quiet_amplitude in [Some(0.0_f64), None, Some(1.0e-3_f64)] {
        let mut audio: Vec<f32> = match quiet_amplitude {
            None => voice.clone(),
            Some(amplitude) => (0..24_000)
                .map(|i| {
                    let t = i as f64 / SAMPLE_RATE;
                    (amplitude * (2.0 * std::f64::consts::PI * 1_000.0 * t).sin()) as f32
                })
                .collect(),
        };
        audio.extend_from_slice(&voice);

        let results: Vec<OfflineChainMetrics> = [0.0_f64, 6.0_f64]
            .into_iter()
            .map(|gain| {
                let params = OfflineChainParams {
                    compressor_enabled: true,
                    compressor_ratio: 1.0,
                    compressor_makeup_gain_db: gain,
                    compressor_auto_makeup_enabled: false,
                    limiter_enabled: false,
                    deesser_enabled: false,
                    ..OfflineChainParams::default()
                };
                run_simulate_auto_eq_chain(&audio, SAMPLE_RATE, &params).expect("simulation ok")
            })
            .collect();

        if matches!(quiet_amplitude, Some(0.0) | None) {
            assert!(results
                .iter()
                .all(|result| result.silence_level_delta_db.is_none()));
            assert!(results
                .iter()
                .all(|result| result.silence_analysis_block_count == 0));
        } else {
            assert!(results
                .iter()
                .all(|result| result.silence_analysis_block_count > 0));
            let delta_0 = results[0]
                .silence_level_delta_db
                .expect("silence delta available");
            let delta_6 = results[1]
                .silence_level_delta_db
                .expect("silence delta available");
            assert!(delta_0.abs() <= 0.1, "delta_0={delta_0}");
            assert!((delta_6 - 6.0).abs() <= 0.3, "delta_6={delta_6}");
        }
    }
}

#[test]
fn offline_compressor_release_uses_the_selected_mode() {
    let audio: Vec<f32> = (0..24_000)
        .map(|i| {
            let t = i as f64 / SAMPLE_RATE;
            let amplitude = if t < 0.15 { 0.5 } else { 0.01 };
            (amplitude * (2.0 * std::f64::consts::PI * 1_000.0 * t).sin()) as f32
        })
        .collect();

    for adaptive in [false, true] {
        let outputs: Vec<Vec<f32>> = [40.0_f64, 300.0_f64]
            .into_iter()
            .map(|base| {
                let params = OfflineChainParams {
                    compressor_enabled: true,
                    compressor_threshold_db: -30.0,
                    compressor_ratio: 4.0,
                    compressor_attack_ms: 1.0,
                    compressor_release_ms: 200.0,
                    compressor_base_release_ms: base,
                    compressor_adaptive_release: adaptive,
                    compressor_auto_makeup_enabled: false,
                    limiter_enabled: false,
                    deesser_enabled: false,
                    return_output_audio: true,
                    ..OfflineChainParams::default()
                };
                run_simulate_auto_eq_chain(&audio, SAMPLE_RATE, &params)
                    .expect("simulation ok")
                    .output_audio
                    .expect("output_audio present")
            })
            .collect();

        if adaptive {
            let max_diff = outputs[0]
                .iter()
                .zip(outputs[1].iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            assert!(max_diff > 0.001, "adaptive max_diff={max_diff}");
        } else {
            assert_eq!(outputs[0], outputs[1]);
        }
    }
}

#[test]
fn pumping_metric_excludes_partial_trace_block() {
    let mut audio = vec![0.0_f32; 480];
    audio.extend(std::iter::repeat_n(0.1_f32, 480));
    audio.push(0.9_f32);
    let activity = vec![
        AutoMakeupActivityInput {
            vad_probability: 0.8,
            vad_reliability: 1.0,
            noise_floor_db: -60.0,
            live_noise_reliability: 1.0,
        };
        3
    ];
    let params = OfflineChainParams {
        frontend_activity_evidence: Some(activity),
        compressor_enabled: true,
        compressor_auto_makeup_enabled: false,
        limiter_enabled: false,
        deesser_enabled: false,
        ..OfflineChainParams::default()
    };
    let result = run_simulate_auto_eq_chain(&audio, SAMPLE_RATE, &params).expect("simulation ok");
    assert_eq!(result.analysis_block_ms, 10.0);
    // The estimator needs three uniformly spaced trace samples, but only two
    // complete blocks exist. The one-sample tail must not manufacture a third.
    assert_eq!(result.compressor_pumping_score_db, 0.0);
}

#[test]
fn headroom_constants_and_safe_unsafe_readings() {
    assert_eq!(NATIVE_SAFETY_METRICS.len(), 3);
    assert!(HEADROOM_TARGET_DB.is_finite());
    assert!(LIMITER_GAIN_REDUCTION_WARN_DB.is_finite());
    assert!(TRUE_PEAK_GAIN_REDUCTION_WARN_DB.is_finite());

    let expected_safe_excess = (HEADROOM_TARGET_DB - 2.5)
        .max(0.0 - LIMITER_GAIN_REDUCTION_WARN_DB)
        .max(0.0 - TRUE_PEAK_GAIN_REDUCTION_WARN_DB);
    let safe_excess = headroom_excess_db(2.5, 0.0, 0.0);
    assert_eq!(safe_excess.to_bits(), expected_safe_excess.to_bits());
    assert!(safe_excess <= 0.0);

    let unsafe_excess = headroom_excess_db(0.5, 1.5, 1.0);
    assert!(unsafe_excess > 0.0);
}

#[test]
fn config_ranges_hold_every_pinned_bound_and_noise_model_id() {
    let pinned: &[(&str, f64, f64, f64, f64)] = &[
        (
            "gate.threshold_db",
            config_ranges::GATE_THRESHOLD_MIN_DB,
            config_ranges::GATE_THRESHOLD_MAX_DB,
            -80.0,
            -10.0,
        ),
        (
            "gate.range_db",
            config_ranges::GATE_RANGE_MIN_DB,
            config_ranges::GATE_RANGE_MAX_DB,
            6.0,
            36.0,
        ),
        (
            "gate.attack_ms",
            config_ranges::GATE_ATTACK_MIN_MS,
            config_ranges::GATE_ATTACK_MAX_MS,
            0.1,
            100.0,
        ),
        (
            "gate.release_ms",
            config_ranges::GATE_RELEASE_MIN_MS,
            config_ranges::GATE_RELEASE_MAX_MS,
            10.0,
            1000.0,
        ),
        (
            "gate.gate_mode",
            config_ranges::GATE_MODE_MIN,
            config_ranges::GATE_MODE_MAX,
            0.0,
            2.0,
        ),
        (
            "gate.vad_threshold",
            config_ranges::VAD_THRESHOLD_MIN,
            config_ranges::VAD_THRESHOLD_MAX,
            0.3,
            0.7,
        ),
        (
            "gate.vad_hold_time_ms",
            config_ranges::VAD_HOLD_MIN_MS,
            config_ranges::VAD_HOLD_MAX_MS,
            0.0,
            500.0,
        ),
        (
            "gate.vad_pre_gain",
            config_ranges::VAD_PRE_GAIN_MIN,
            config_ranges::VAD_PRE_GAIN_MAX,
            1.0,
            10.0,
        ),
        (
            "gate.gate_margin_db",
            config_ranges::GATE_MARGIN_MIN_DB,
            config_ranges::GATE_MARGIN_MAX_DB,
            0.0,
            20.0,
        ),
        (
            "rnnoise.strength",
            config_ranges::RNNOISE_STRENGTH_MIN,
            config_ranges::RNNOISE_STRENGTH_MAX,
            0.0,
            1.0,
        ),
        (
            "rnnoise.attenuation_limit_db",
            config_ranges::DEEPFILTER_ATTENUATION_LIMIT_MIN_DB,
            config_ranges::DEEPFILTER_ATTENUATION_LIMIT_MAX_DB,
            6.0,
            30.0,
        ),
        (
            "deesser.auto_amount",
            config_ranges::DEESSER_AUTO_AMOUNT_MIN,
            config_ranges::DEESSER_AUTO_AMOUNT_MAX,
            0.0,
            1.0,
        ),
        (
            "deesser.low_cut_hz",
            config_ranges::DEESSER_LOW_CUT_MIN_HZ,
            config_ranges::DEESSER_LOW_CUT_MAX_HZ,
            2000.0,
            12000.0,
        ),
        (
            "deesser.high_cut_hz",
            config_ranges::DEESSER_HIGH_CUT_MIN_HZ,
            config_ranges::DEESSER_HIGH_CUT_MAX_HZ,
            2200.0,
            16000.0,
        ),
        (
            "deesser.threshold_db",
            config_ranges::DEESSER_THRESHOLD_MIN_DB,
            config_ranges::DEESSER_THRESHOLD_MAX_DB,
            -60.0,
            -6.0,
        ),
        (
            "deesser.ratio",
            config_ranges::DEESSER_RATIO_MIN,
            config_ranges::DEESSER_RATIO_MAX,
            1.0,
            20.0,
        ),
        (
            "deesser.attack_ms",
            config_ranges::DEESSER_ATTACK_MIN_MS,
            config_ranges::DEESSER_ATTACK_MAX_MS,
            0.1,
            50.0,
        ),
        (
            "deesser.release_ms",
            config_ranges::DEESSER_RELEASE_MIN_MS,
            config_ranges::DEESSER_RELEASE_MAX_MS,
            5.0,
            500.0,
        ),
        (
            "deesser.max_reduction_db",
            config_ranges::DEESSER_MAX_REDUCTION_MIN_DB,
            config_ranges::DEESSER_MAX_REDUCTION_MAX_DB,
            0.0,
            24.0,
        ),
        (
            "compressor.threshold_db",
            config_ranges::COMPRESSOR_THRESHOLD_MIN_DB,
            config_ranges::COMPRESSOR_THRESHOLD_MAX_DB,
            -60.0,
            0.0,
        ),
        (
            "compressor.ratio",
            config_ranges::COMPRESSOR_RATIO_MIN,
            config_ranges::COMPRESSOR_RATIO_MAX,
            1.0,
            20.0,
        ),
        (
            "compressor.attack_ms",
            config_ranges::COMPRESSOR_ATTACK_MIN_MS,
            config_ranges::COMPRESSOR_ATTACK_MAX_MS,
            0.1,
            100.0,
        ),
        (
            "compressor.release_ms",
            config_ranges::COMPRESSOR_RELEASE_MIN_MS,
            config_ranges::COMPRESSOR_RELEASE_MAX_MS,
            10.0,
            1000.0,
        ),
        (
            "compressor.makeup_gain_db",
            config_ranges::COMPRESSOR_MAKEUP_MIN_DB,
            config_ranges::COMPRESSOR_MAKEUP_MAX_DB,
            0.0,
            24.0,
        ),
        (
            "compressor.base_release_ms",
            config_ranges::COMPRESSOR_BASE_RELEASE_MIN_MS,
            config_ranges::COMPRESSOR_BASE_RELEASE_MAX_MS,
            20.0,
            200.0,
        ),
        (
            "compressor.target_lufs",
            config_ranges::COMPRESSOR_TARGET_LUFS_MIN,
            config_ranges::COMPRESSOR_TARGET_LUFS_MAX,
            -24.0,
            -12.0,
        ),
        (
            "warmth.drive_db",
            config_ranges::WARMTH_DRIVE_MIN_DB,
            config_ranges::WARMTH_DRIVE_MAX_DB,
            0.0,
            18.0,
        ),
        (
            "warmth.character",
            config_ranges::WARMTH_CHARACTER_MIN,
            config_ranges::WARMTH_CHARACTER_MAX,
            0.0,
            1.0,
        ),
        (
            "warmth.mix",
            config_ranges::WARMTH_MIX_MIN,
            config_ranges::WARMTH_MIX_MAX,
            0.0,
            1.0,
        ),
        (
            "limiter.ceiling_db",
            config_ranges::LIMITER_CEILING_MIN_DB,
            config_ranges::LIMITER_CEILING_MAX_DB,
            -12.0,
            0.0,
        ),
        (
            "limiter.release_ms",
            config_ranges::LIMITER_RELEASE_MIN_MS,
            config_ranges::LIMITER_RELEASE_MAX_MS,
            10.0,
            500.0,
        ),
    ];

    for &(name, min, max, expected_min, expected_max) in pinned {
        assert_eq!(min.to_bits(), expected_min.to_bits(), "{name} min");
        assert_eq!(max.to_bits(), expected_max.to_bits(), "{name} max");
    }
    assert_eq!(NOISE_MODEL_IDS, ["rnnoise", "deepfilter-ll", "deepfilter"]);
}
