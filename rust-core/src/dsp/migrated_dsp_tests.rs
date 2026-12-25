//! Pure-Rust DSP unit and parity tests migrated from the Python test suite.
//!
//! Sources covered:
//! - `python/tests/test_warmth.py` (supplemental pure-Rust warmth coverage;
//!   all config/preset/Qt/QML/analysis integration tests stay in Python)
//! - `python/tests/test_k_weighting.py` (all 11 signal cases including 60 s
//!   noise, statelessness, non-finite propagation, and ITU-R BS.1770-4
//!   frequency-response verification)
//! - `python/tests/test_input_spectrum.py` (log-spacing ratio across sample
//!   rates and pre-filled buffer overwrite before the first frame)
//! - `python/tests/test_gate_sidechain_pipeline.py` (full gated neural-input
//!   order/compensation matrix, strength=0 exact dry equality, and gate-off
//!   partial-EOF identity across RNNoise and optional DeepFilterNet models)
//!
//! Wiring required by the orchestrator:
//! 1. `rust-core/src/dsp/mod.rs`:
//!    ```rust
//!    #[cfg(test)]
//!    mod migrated_dsp_tests;
//!    ```
//! 2. `rust-core/src/audio/processor.rs`:
//!    Widen `mod input_spectrum;` to `pub(crate) mod input_spectrum;`.

mod warmth_tests {
    use crate::audio::processor::python_api::{run_simulate_auto_eq_chain, OfflineChainParams};
    use crate::config_ranges::{
        WARMTH_CHARACTER_DEFAULT, WARMTH_CHARACTER_MAX, WARMTH_CHARACTER_MIN,
        WARMTH_DRIVE_DEFAULT_DB, WARMTH_DRIVE_MAX_DB, WARMTH_DRIVE_MIN_DB, WARMTH_ENABLED_DEFAULT,
        WARMTH_MIX_DEFAULT, WARMTH_MIX_MAX, WARMTH_MIX_MIN,
    };
    use crate::dsp::warmth::WarmthProcessor;
    use std::f64::consts::TAU;

    fn tone_peak_amplitude(samples: &[f64], freq_hz: f64, sample_rate: f64) -> f64 {
        let mut re = 0.0_f64;
        let mut im = 0.0_f64;
        let omega = TAU * freq_hz / sample_rate;
        for (i, &s) in samples.iter().enumerate() {
            let phase = omega * i as f64;
            re += s * phase.cos();
            im -= s * phase.sin();
        }
        2.0 * (re * re + im * im).sqrt() / samples.len() as f64
    }

    fn db(ratio: f64) -> f64 {
        20.0 * ratio.max(1e-15).log10()
    }

    #[test]
    fn warmth_defaults_match_config_ranges() {
        let proc = WarmthProcessor::new(48_000.0);
        assert_eq!(proc.is_enabled(), WARMTH_ENABLED_DEFAULT);
        assert_eq!(proc.drive_db(), WARMTH_DRIVE_DEFAULT_DB);
        assert_eq!(proc.character(), WARMTH_CHARACTER_DEFAULT);
        assert_eq!(proc.mix(), WARMTH_MIX_DEFAULT);
        assert!((WARMTH_DRIVE_MIN_DB..=WARMTH_DRIVE_MAX_DB).contains(&proc.drive_db()));
        assert!((WARMTH_CHARACTER_MIN..=WARMTH_CHARACTER_MAX).contains(&proc.character()));
        assert!((WARMTH_MIX_MIN..=WARMTH_MIX_MAX).contains(&proc.mix()));
    }

    #[test]
    fn warmth_multi_sample_rate_unity_gain_dc_block_harmonics_and_bypass() {
        // `warmth.rs` tests cover 48 kHz thoroughly; verify the same invariants
        // at 44.1 kHz, 96 kHz, and 192 kHz as well.
        for &fs in &[44_100.0_f64, 96_000.0, 192_000.0] {
            let settle = (fs * 0.5).round() as usize;
            let measure = (fs * 0.1).round() as usize; // Exact cycles for 1 kHz.

            // 1. mix == 0.0 is bit-exact passthrough even when enabled.
            let mut bypass = WarmthProcessor::new(fs);
            bypass.set_parameters_immediate(true, 18.0, 1.0, 0.0);
            for &sample in &[0.0_f32, -0.0, 0.35, -0.42, 1.0, -1.0] {
                assert_eq!(
                    bypass.process_sample(sample).to_bits(),
                    sample.to_bits(),
                    "fs={fs}: mix=0.0 must be bit-exact passthrough"
                );
            }

            // 2. Small-signal 1 kHz unity gain within +/-0.05 dB.
            let amp_small = 1e-3_f64;
            let mut linear = WarmthProcessor::new(fs);
            linear.set_parameters_immediate(true, 12.0, 0.7, 1.0);
            let mut linear_out = Vec::with_capacity(measure);
            for n in 0..(settle + measure) {
                let x = (amp_small * (TAU * 1_000.0 * n as f64 / fs).sin()) as f32;
                let y = f64::from(linear.process_sample(x));
                if n >= settle {
                    linear_out.push(y);
                }
            }
            let gain_db = db(tone_peak_amplitude(&linear_out, 1_000.0, fs) / amp_small);
            assert!(
                gain_db.abs() < 0.05,
                "fs={fs}: small-signal 1 kHz gain={gain_db:.4} dB"
            );

            // 3. Driven asymmetric tone generates H2/H3 while DC blocker strips offset.
            let amp_driven = 0.25_f64;
            let mut driven = WarmthProcessor::new(fs);
            driven.set_parameters_immediate(true, 12.0, 0.5, 1.0);
            let mut driven_out = Vec::with_capacity(measure);
            let mut sum = 0.0_f64;
            let mut sum_sq = 0.0_f64;
            for n in 0..(settle + measure) {
                let x = (amp_driven * (TAU * 1_000.0 * n as f64 / fs).sin()) as f32;
                let y = f64::from(driven.process_sample(x));
                if n >= settle {
                    driven_out.push(y);
                    sum += y;
                    sum_sq += y * y;
                }
            }
            let h1 = tone_peak_amplitude(&driven_out, 1_000.0, fs);
            let h2_db = db(tone_peak_amplitude(&driven_out, 2_000.0, fs) / h1);
            let h3_db = db(tone_peak_amplitude(&driven_out, 3_000.0, fs) / h1);
            let dc_rel_db = db((sum / measure as f64).abs() / (sum_sq / measure as f64).sqrt());
            assert!(
                h2_db > -25.0,
                "fs={fs}: expected strong H2, got {h2_db:.2} dB"
            );
            assert!(
                h3_db > -30.0,
                "fs={fs}: expected strong H3, got {h3_db:.2} dB"
            );
            assert!(
                dc_rel_db < -55.0,
                "fs={fs}: residual DC too high: {dc_rel_db:.2} dB"
            );
        }
    }

    #[test]
    fn warmth_offline_chain_orders_before_limiter_and_matches_disabled() {
        let sample_rate = 48_000.0;
        let audio: Vec<f32> = (0..9_600)
            .map(|n| (0.35 * (TAU * 1_000.0 * n as f64 / sample_rate).sin()) as f32)
            .collect();

        let base = OfflineChainParams {
            eq_enabled: false,
            deesser_enabled: false,
            compressor_enabled: false,
            limiter_enabled: true,
            limiter_ceiling_db: -6.0,
            limiter_careful_output_enabled: false,
            return_output_audio: true,
            ..OfflineChainParams::default()
        };

        let disabled_params = OfflineChainParams {
            warmth_enabled: false,
            warmth_drive_db: 15.0,
            warmth_character: 0.8,
            warmth_mix: 1.0,
            ..base.clone()
        };

        let enabled_params = OfflineChainParams {
            warmth_enabled: true,
            warmth_drive_db: 15.0,
            warmth_character: 0.8,
            warmth_mix: 1.0,
            ..base.clone()
        };

        let default_res = run_simulate_auto_eq_chain(&audio, sample_rate, &base).unwrap();
        let disabled_res =
            run_simulate_auto_eq_chain(&audio, sample_rate, &disabled_params).unwrap();
        let enabled_res = run_simulate_auto_eq_chain(&audio, sample_rate, &enabled_params).unwrap();

        let default_audio = default_res.output_audio.unwrap();
        let disabled_audio = disabled_res.output_audio.unwrap();
        let enabled_audio = enabled_res.output_audio.unwrap();

        assert!(!default_res.non_finite_output);
        assert!(!disabled_res.non_finite_output);
        assert!(!enabled_res.non_finite_output);
        assert_eq!(default_audio.len(), audio.len());
        assert!(default_audio
            .iter()
            .zip(&disabled_audio)
            .all(|(a, b)| a.to_bits() == b.to_bits()));

        let max_diff = default_audio
            .iter()
            .zip(&enabled_audio)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_diff > 0.02,
            "expected warmth to alter offline chain output, max_diff={max_diff}"
        );

        let ceiling_linear = 10.0_f32.powf(-6.0 / 20.0);
        let peak = enabled_audio
            .iter()
            .map(|s| s.abs())
            .fold(0.0_f32, f32::max);
        assert!(
            peak <= ceiling_linear * 1.01,
            "warmth must run before limiter: peak={peak} exceeded ceiling={ceiling_linear}"
        );
    }
}

mod k_weighting_tests {
    use crate::dsp::loudness::k_weighted_48k_inplace;
    use std::f64::consts::TAU;

    /// ITU-R BS.1770-4 Table 1 & Table 2 coefficients at 48 kHz:
    /// stage 0 is the acoustic head-effect high-shelf pre-filter;
    /// stage 1 is the RLB weighting high-pass filter.
    const BS1770_4_STAGES: [([f64; 3], [f64; 3]); 2] = [
        (
            [1.53512485958697, -2.69169618940638, 1.19839281085285],
            [1.0, -1.69065929318241, 0.73248077421585],
        ),
        ([1.0, -2.0, 1.0], [1.0, -1.99004745483398, 0.99007225036621]),
    ];

    /// Matches `scipy.signal.lfilter` (Direct Form II transposed).
    fn bs1770_4_df2t(input: &[f64]) -> Vec<f64> {
        let mut buf = input.to_vec();
        for (b, a) in BS1770_4_STAGES {
            let mut d0 = 0.0_f64;
            let mut d1 = 0.0_f64;
            for sample in &mut buf {
                let x = *sample;
                let y = b[0] * x + d0;
                d0 = b[1] * x - a[1] * y + d1;
                d1 = b[2] * x - a[2] * y;
                *sample = y;
            }
        }
        buf
    }

    /// Independent algebraic topology (Direct Form I) so DF-II-T state bugs
    /// cannot mask themselves.
    fn bs1770_4_df1(input: &[f64]) -> Vec<f64> {
        let mut buf = input.to_vec();
        for (b, a) in BS1770_4_STAGES {
            let (mut x1, mut x2) = (0.0_f64, 0.0_f64);
            let (mut y1, mut y2) = (0.0_f64, 0.0_f64);
            for sample in &mut buf {
                let x0 = *sample;
                let y0 = b[0] * x0 + b[1] * x1 + b[2] * x2 - a[1] * y1 - a[2] * y2;
                x2 = x1;
                x1 = x0;
                y2 = y1;
                y1 = y0;
                *sample = y0;
            }
        }
        buf
    }

    fn bs1770_4_stage_mag(b: [f64; 3], a: [f64; 3], freq_hz: f64, sample_rate: f64) -> f64 {
        let w = TAU * freq_hz / sample_rate;
        let (sin_w, cos_w) = w.sin_cos();
        let (sin_2w, cos_2w) = (2.0 * w).sin_cos();
        let num_re = b[0] + b[1] * cos_w + b[2] * cos_2w;
        let num_im = -(b[1] * sin_w + b[2] * sin_2w);
        let den_re = a[0] + a[1] * cos_w + a[2] * cos_2w;
        let den_im = -(a[1] * sin_w + a[2] * sin_2w);
        ((num_re * num_re + num_im * num_im) / (den_re * den_re + den_im * den_im)).sqrt()
    }

    fn bs1770_4_mag(freq_hz: f64, sample_rate: f64) -> f64 {
        let (b0, a0) = BS1770_4_STAGES[0];
        let (b1, a1) = BS1770_4_STAGES[1];
        bs1770_4_stage_mag(b0, a0, freq_hz, sample_rate)
            * bs1770_4_stage_mag(b1, a1, freq_hz, sample_rate)
    }

    /// Deterministic SplitMix64 Box-Muller normal generator for noise test vectors.
    fn deterministic_normal(seed: u64, std_dev: f64, len: usize) -> Vec<f64> {
        let mut state = seed;
        let mut next_u01 = || -> f64 {
            state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^= z >> 31;
            // Strictly in (0, 1] so `ln()` never returns -inf.
            ((z >> 11) as f64 + 0.5) * (1.0 / ((1_u64 << 53) as f64))
        };
        let mut out = Vec::with_capacity(len);
        while out.len() < len {
            let u1 = next_u01();
            let u2 = next_u01();
            let radius = (-2.0 * u1.ln()).sqrt() * std_dev;
            let theta = TAU * u2;
            out.push(radius * theta.cos());
            if out.len() < len {
                out.push(radius * theta.sin());
            }
        }
        out
    }

    fn signal_case(name: &str) -> Vec<f64> {
        match name {
            "empty" => Vec::new(),
            "singleton" => vec![0.5],
            "short" => vec![0.25, -0.7, 0.01, 0.0, 0.8, -0.001, 0.0],
            "impulse" => {
                let mut v = vec![0.0; 48_000];
                v[0] = 1.0;
                v
            }
            "dc" => vec![0.3; 96_000],
            "quiet" => deterministic_normal(4983, 1e-9, 96_000),
            "long_noise" => deterministic_normal(735, 0.15, 60 * 48_000),
            "noise" => deterministic_normal(3837, 0.15, 96_000),
            "low_sine" | "voice_sine" | "high_sine" => {
                let freq = match name {
                    "low_sine" => 4.0,
                    "voice_sine" => 197.0,
                    _ => 20_000.0,
                };
                (0..96_000)
                    .map(|i| 0.4 * (TAU * freq * i as f64 / 48_000.0).sin())
                    .collect()
            }
            other => panic!("unknown signal case: {other}"),
        }
    }

    fn assert_close(actual: &[f64], expected: &[f64], atol_scale: f64, label: &str) {
        assert_eq!(actual.len(), expected.len(), "{label}: length mismatch");
        let peak = expected.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
        let atol = atol_scale * peak.max(1.0);
        let mut max_err = 0.0_f64;
        for (&a, &e) in actual.iter().zip(expected) {
            max_err = max_err.max((a - e).abs());
        }
        assert!(
            max_err <= atol,
            "{label}: max_abs_err={max_err:.3e} exceeded atol={atol:.3e}"
        );
    }

    #[test]
    fn k_weighting_matches_bs1770_4_reference_all_11_cases() {
        for case in [
            "empty",
            "singleton",
            "short",
            "impulse",
            "dc",
            "low_sine",
            "voice_sine",
            "high_sine",
            "noise",
            "quiet",
            "long_noise",
        ] {
            let source = signal_case(case);
            let mut actual = source.clone();
            k_weighted_48k_inplace(&mut actual);

            let df2t_ref = bs1770_4_df2t(&source);
            assert_close(&actual, &df2t_ref, 1e-11, &format!("{case} vs df2t"));

            let df1_ref = bs1770_4_df1(&source);
            assert_close(&actual, &df1_ref, 1e-9, &format!("{case} vs df1"));
        }
    }

    #[test]
    fn k_weighting_starts_from_zero_on_every_call() {
        let source = signal_case("short");
        let mut first = source.clone();
        k_weighted_48k_inplace(&mut first);

        let mut dc = signal_case("dc");
        k_weighted_48k_inplace(&mut dc);

        let mut repeated = source.clone();
        k_weighted_48k_inplace(&mut repeated);

        assert_eq!(repeated.len(), first.len());
        for (&a, &b) in repeated.iter().zip(&first) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
        assert_close(&repeated, &bs1770_4_df2t(&source), 1e-11, "repeated short");
    }

    #[test]
    fn k_weighting_preserves_nonfinite_propagation() {
        for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let source = vec![0.25, value, -0.5, 0.0];
            let expected = bs1770_4_df2t(&source);
            let mut actual = source;
            k_weighted_48k_inplace(&mut actual);
            assert_eq!(actual.len(), expected.len());
            for (i, (&a, &e)) in actual.iter().zip(&expected).enumerate() {
                assert_eq!(
                    a.is_nan(),
                    e.is_nan(),
                    "value={value}, index={i}: NaN mismatch"
                );
                assert_eq!(
                    a.is_infinite() && a.is_sign_positive(),
                    e.is_infinite() && e.is_sign_positive(),
                    "value={value}, index={i}: +inf mismatch"
                );
                assert_eq!(
                    a.is_infinite() && a.is_sign_negative(),
                    e.is_infinite() && e.is_sign_negative(),
                    "value={value}, index={i}: -inf mismatch"
                );
                if e.is_finite() {
                    assert!(
                        (a - e).abs() <= 1e-11 * e.abs().max(1.0),
                        "value={value}, index={i}: finite mismatch actual={a} expected={e}"
                    );
                }
            }
        }
    }

    #[test]
    fn k_weighting_frequency_response_matches_itu_r_bs1770_4() {
        let fs = 48_000.0;
        let to_db = |mag: f64| 20.0 * mag.max(1e-15).log10();

        // Stage 0 (high-shelf): 0 dB at DC, +4.0 dB at Nyquist.
        let (b0, a0) = BS1770_4_STAGES[0];
        let shelf_dc_db = to_db(bs1770_4_stage_mag(b0, a0, 0.0, fs));
        let shelf_nyq_db = to_db(bs1770_4_stage_mag(b0, a0, fs * 0.5, fs));
        assert!(shelf_dc_db.abs() < 1e-4, "shelf DC={shelf_dc_db:.4} dB");
        assert!(
            (shelf_nyq_db - 4.0).abs() < 0.05,
            "shelf Nyquist={shelf_nyq_db:.4} dB"
        );

        // Stage 1 (RLB high-pass): exact zero at DC.
        let (b1, a1) = BS1770_4_STAGES[1];
        assert!(bs1770_4_stage_mag(b1, a1, 0.0, fs) < 1e-12);

        // Cascade sanity envelope.
        assert!(to_db(bs1770_4_mag(20.0, fs)) < -10.0);
        assert!(to_db(bs1770_4_mag(1_000.0, fs)) > -1.0);
        assert!(to_db(bs1770_4_mag(1_000.0, fs)) < 1.5);
        assert!(to_db(bs1770_4_mag(4_000.0, fs)) > 2.8);
        assert!(to_db(bs1770_4_mag(4_000.0, fs)) < 4.5);

        // Steady-state sine measurements match analytical |H(e^{jw})|.
        let settle = 24_000_usize;
        let measure = 24_000_usize;
        for &freq in &[100.0, 1_000.0, 4_000.0, 10_000.0] {
            let amp = 0.25_f64;
            let mut signal: Vec<f64> = (0..(settle + measure))
                .map(|n| amp * (TAU * freq * n as f64 / fs).sin())
                .collect();
            k_weighted_48k_inplace(&mut signal);
            let tail = &signal[settle..];
            let rms = (tail.iter().map(|s| s * s).sum::<f64>() / tail.len() as f64).sqrt();
            let measured_gain = rms * 2.0_f64.sqrt() / amp;
            let measured_db = to_db(measured_gain);
            let expected_db = to_db(bs1770_4_mag(freq, fs));
            assert!(
                (measured_db - expected_db).abs() < 0.05,
                "freq={freq} Hz: measured={measured_db:.4} dB expected={expected_db:.4} dB"
            );
        }
    }
}

mod input_spectrum_tests {
    use crate::audio::processor::input_spectrum::{
        input_spectrum_bin_frequencies, input_spectrum_bin_frequencies_for_rate,
        INPUT_SPECTRUM_BIN_COUNT,
    };
    use crate::audio::processor::AudioProcessor;

    #[test]
    fn input_spectrum_bin_frequencies_are_log_spaced_across_rates() {
        let default_freqs = input_spectrum_bin_frequencies();
        assert_eq!(default_freqs.len(), INPUT_SPECTRUM_BIN_COUNT);
        assert_eq!(
            default_freqs,
            input_spectrum_bin_frequencies_for_rate(48_000)
        );
        assert!(
            (20.0..22.0).contains(&default_freqs[0]),
            "first={}",
            default_freqs[0]
        );
        let last = default_freqs[INPUT_SPECTRUM_BIN_COUNT - 1];
        assert!((18_000.0..=20_000.0).contains(&last), "last={last}");

        for sample_rate in [16_000_u32, 44_100, 48_000, 96_000] {
            let freqs = input_spectrum_bin_frequencies_for_rate(sample_rate);
            assert!(
                freqs.windows(2).all(|pair| pair[0] < pair[1]),
                "rate={sample_rate}: frequencies must strictly ascend"
            );
            assert!(
                (20.0..22.0).contains(&freqs[0]),
                "rate={sample_rate}: first={}",
                freqs[0]
            );
            let top = (f64::from(sample_rate) * 0.48).min(20_000.0) as f32;
            let last_rate = freqs[INPUT_SPECTRUM_BIN_COUNT - 1];
            assert!(
                last_rate <= top,
                "rate={sample_rate}: last={last_rate} exceeded top={top}"
            );
            let first_ratio = freqs[1] / freqs[0];
            for (i, pair) in freqs.windows(2).enumerate() {
                let ratio = pair[1] / pair[0];
                assert!(
                    (ratio - first_ratio).abs() <= first_ratio * 1e-4,
                    "rate={sample_rate}, band={i}: ratio={ratio} vs first_ratio={first_ratio}"
                );
            }
        }
    }

    #[test]
    fn read_input_spectrum_overwrites_prefilled_buffer_before_first_frame() {
        let processor = AudioProcessor::new();
        let mut out = [5.0_f32; INPUT_SPECTRUM_BIN_COUNT];
        assert_eq!(processor.read_input_spectrum(&mut out), 0);
        assert!(out.iter().all(|&value| value == -120.0));
    }
}

#[cfg(feature = "vad")]
mod gate_sidechain_tests {
    use crate::audio::processor::python_api::{
        run_simulate_gate_suppressor_order, GateSuppressorOrderMetrics, GateSuppressorOrderParams,
    };
    use crate::config_ranges as defaults;
    use crate::dsp::noise_suppressor::NoiseModel;
    use crate::dsp::vad::GateMode;
    use std::f64::consts::TAU;

    #[cfg(feature = "deepfilter")]
    struct DeepFilterModelDirGuard {
        _lock: std::sync::MutexGuard<'static, ()>,
        configured: bool,
    }

    #[cfg(feature = "deepfilter")]
    impl DeepFilterModelDirGuard {
        fn enter() -> Self {
            static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
            let lock = LOCK.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
            let models_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .parent()
                .expect("rust-core has a repository parent")
                .join("models");
            let has_models = models_dir.join("DeepFilterNet3_ll_ort.afdf").is_file()
                && models_dir.join("DeepFilterNet3_ort.afdf").is_file();
            let configured = if has_models {
                if let Some(dir_str) = models_dir.to_str() {
                    crate::dsp::deepfilter_ffi::configure_app_owned_paths(None, Some(dir_str))
                        .is_ok()
                } else {
                    false
                }
            } else {
                false
            };
            Self {
                _lock: lock,
                configured,
            }
        }
    }

    #[cfg(feature = "deepfilter")]
    impl Drop for DeepFilterModelDirGuard {
        fn drop(&mut self) {
            if self.configured {
                let _ = crate::dsp::deepfilter_ffi::configure_app_owned_paths(None, None);
            }
        }
    }

    fn enabled_models() -> Vec<NoiseModel> {
        #[allow(unused_mut)]
        let mut models = vec![NoiseModel::RNNoise];
        #[cfg(feature = "deepfilter")]
        if crate::dsp::noise_suppressor::deepfilter_experimental_enabled() {
            models.push(NoiseModel::DeepFilterNetLL);
            models.push(NoiseModel::DeepFilterNet);
        }
        models
    }

    fn expected_latency_for(model: NoiseModel) -> usize {
        #[cfg(feature = "deepfilter")]
        if matches!(model, NoiseModel::DeepFilterNet) {
            return 1_440;
        }
        let _ = model;
        480
    }

    fn is_deepfilter_standard(model: NoiseModel) -> bool {
        #[cfg(feature = "deepfilter")]
        {
            matches!(model, NoiseModel::DeepFilterNet)
        }
        #[cfg(not(feature = "deepfilter"))]
        {
            let _ = model;
            false
        }
    }

    fn capture() -> Vec<f32> {
        (0..28_800)
            .map(|i| {
                let time = i as f64 / 48_000.0;
                let level = if (0.12..0.37).contains(&time) {
                    0.08
                } else {
                    0.001
                };
                (0.00001 + level * (TAU * 257.0 * time).sin()) as f32
            })
            .collect()
    }

    fn vad_probabilities_for(len: usize) -> Vec<f32> {
        let frames = len.div_ceil(480);
        (0..frames)
            .map(|frame| if (12..37).contains(&frame) { 0.9 } else { 0.1 })
            .collect()
    }

    fn render(
        audio: &[f32],
        enabled: bool,
        strength: f32,
        mode: GateMode,
        available: bool,
        suppressor_first: bool,
        model: NoiseModel,
    ) -> GateSuppressorOrderMetrics {
        let probs = vad_probabilities_for(audio.len());
        let params = GateSuppressorOrderParams {
            suppressor_before_gate: suppressor_first,
            suppressor_strength: strength,
            noise_model: model,
            attenuation_limit_db: defaults::DEEPFILTER_ATTENUATION_LIMIT_DEFAULT_DB as f32,
            vad_available: available,
            return_dry_audio: !suppressor_first,
            return_auto_makeup_activity: false,
            gate_enabled: enabled,
            gate_mode: mode,
            gate_threshold_db: -40.0,
            gate_attack_ms: 10.0,
            gate_release_ms: 100.0,
            gate_range_db: defaults::GATE_RANGE_DEFAULT_DB,
            gate_vad_threshold: defaults::VAD_THRESHOLD_DEFAULT as f32,
            gate_vad_hold_time_ms: defaults::VAD_HOLD_DEFAULT_MS as f32,
            gate_vad_pre_gain: defaults::VAD_PRE_GAIN_DEFAULT as f32,
            gate_auto_threshold_enabled: defaults::GATE_AUTO_THRESHOLD_DEFAULT,
            gate_margin_db: defaults::GATE_MARGIN_DEFAULT_DB as f32,
        };
        run_simulate_gate_suppressor_order(audio, &probs, &params)
            .expect("gate/suppressor simulation should succeed")
    }

    /// Threshold-only mode (0) never reads the VAD availability flag, so `true`
    /// repeats `false` there.
    const AVAILABLE_AND_MODE: [(bool, GateMode); 5] = [
        (false, GateMode::ThresholdOnly),
        (false, GateMode::VadAssisted),
        (false, GateMode::VadOnly),
        (true, GateMode::VadAssisted),
        (true, GateMode::VadOnly),
    ];

    const STRENGTHS: [f32; 3] = [0.0, 0.37, 1.0];

    #[test]
    fn gated_neural_input_preserves_incumbent_order() {
        #[cfg(feature = "deepfilter")]
        let _guard = DeepFilterModelDirGuard::enter();

        let audio = capture();
        let max_wet_scale = 10.0_f32.powf(-36.0 / 20.0);

        for model in enabled_models() {
            let expected_latency = expected_latency_for(model);
            for strength in STRENGTHS {
                for &(available, mode) in &AVAILABLE_AND_MODE {
                    let result = render(&audio, true, strength, mode, available, false, model);
                    let gated_input = result
                        .dry_audio
                        .as_deref()
                        .expect("return_dry_audio=true must return dry_audio");
                    let original_order = render(
                        gated_input,
                        false,
                        strength,
                        GateMode::ThresholdOnly,
                        false,
                        false,
                        model,
                    );

                    assert_eq!(result.suppressor_latency_samples, expected_latency);
                    assert_eq!(original_order.suppressor_latency_samples, expected_latency);

                    if is_deepfilter_standard(model) || strength == 0.0 {
                        assert_eq!(
                            result.output_audio, original_order.output_audio,
                            "model={model:?} strength={strength} mode={mode:?} available={available}"
                        );
                    } else {
                        let dry = render(&audio, true, 0.0, mode, available, false, model);
                        assert_eq!(
                            gated_input,
                            dry.output_audio.as_slice(),
                            "model={model:?} strength={strength} mode={mode:?} available={available}"
                        );
                        let wet = render(
                            gated_input,
                            false,
                            1.0,
                            GateMode::ThresholdOnly,
                            false,
                            false,
                            model,
                        );
                        for (i, (&actual, (&original_wet, &dry_sample))) in result
                            .output_audio
                            .iter()
                            .zip(wet.output_audio.iter().zip(gated_input.iter()))
                            .enumerate()
                        {
                            let maximum_wet = original_wet / max_wet_scale;
                            let dry_mix = (1.0_f32 - strength) * dry_sample;
                            let low = strength * original_wet.min(maximum_wet) + dry_mix;
                            let high = strength * original_wet.max(maximum_wet) + dry_mix;
                            let tolerance = 8.0 * f32::EPSILON * low.abs().max(high.abs());
                            assert!(
                                actual >= low - tolerance && actual <= high + tolerance,
                                "model={model:?} strength={strength} mode={mode:?} available={available} sample={i}: actual={actual} outside [{low}, {high}] +/- {tolerance}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn strength_zero_retains_exact_original_gate_output() {
        #[cfg(feature = "deepfilter")]
        let _guard = DeepFilterModelDirGuard::enter();

        let audio = capture();
        for model in enabled_models() {
            for &(available, mode) in &AVAILABLE_AND_MODE {
                let result = render(&audio, true, 0.0, mode, available, false, model);
                let dry_audio = result
                    .dry_audio
                    .as_deref()
                    .expect("return_dry_audio=true must return dry_audio");
                assert_eq!(
                    result.output_audio.as_slice(),
                    dry_audio,
                    "model={model:?} mode={mode:?} available={available}"
                );
            }
        }
    }

    #[test]
    fn gate_off_keeps_plain_suppressor_identity() {
        #[cfg(feature = "deepfilter")]
        let _guard = DeepFilterModelDirGuard::enter();

        let full = capture();
        let partial = &full[..full.len() - 137];
        for model in enabled_models() {
            let expected_latency = expected_latency_for(model);
            for strength in STRENGTHS {
                let reference = render(
                    partial,
                    false,
                    strength,
                    GateMode::ThresholdOnly,
                    false,
                    true,
                    model,
                );
                let result = render(
                    partial,
                    false,
                    strength,
                    GateMode::ThresholdOnly,
                    false,
                    false,
                    model,
                );
                assert_eq!(
                    result.output_audio, reference.output_audio,
                    "model={model:?} strength={strength}"
                );
                assert_eq!(result.suppressor_latency_samples, expected_latency);
                assert_eq!(reference.suppressor_latency_samples, expected_latency);
            }
        }
    }
}
