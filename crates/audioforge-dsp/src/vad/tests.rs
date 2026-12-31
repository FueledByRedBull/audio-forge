#[cfg(test)]
mod tests {
    #![allow(clippy::excessive_precision)] // SciPy golden vectors are copied verbatim.

    use super::*;
    use std::process::Command;

    #[test]
    fn test_rms_computation() {
        let silence = vec![0.0; 1000];
        assert!(compute_rms_db(&silence) < -100.0);

        let signal = vec![1.0; 1000];
        assert!((compute_rms_db(&signal) - 0.0).abs() < 0.1);
    }

    #[test]
    fn test_gate_mode_enum() {
        assert_ne!(GateMode::ThresholdOnly, GateMode::VadAssisted);
        assert_ne!(GateMode::VadAssisted, GateMode::VadOnly);
    }

    #[cfg(windows)]
    #[test]
    fn test_uses_pinned_cpu_onnx_runtime_release() {
        assert_eq!(ort::MINOR_VERSION, 23);
        let build_info = ort::info();
        assert!(
            build_info.contains("1.23.2") || build_info.contains("a83fc4d"),
            "unexpected ONNX Runtime build info: {build_info}"
        );
    }

    #[test]
    fn test_vad_commits_telemetry_opt_out_before_first_session() {
        if std::env::var_os("AUDIOFORGE_VAD_TELEMETRY_CHILD").is_some() {
            let _ = SileroVAD::new(SILERO_SAMPLE_RATE, 0.5);
            assert!(matches!(ORT_TELEMETRY_POLICY.get(), Some(Ok(_))));
            return;
        }

        // The test re-runs its own binary in a child process to get a fresh process state.
        // nosemgrep: rust.lang.security.current-exe.current-exe
        let output = Command::new(std::env::current_exe().expect("test executable path"))
            .arg("test_vad_commits_telemetry_opt_out_before_first_session")
            .arg("--nocapture")
            .env("AUDIOFORGE_VAD_TELEMETRY_CHILD", "opt_out")
            .output()
            .expect("run telemetry opt-out regression in a fresh process");

        assert!(
            output.status.success(),
            "fresh-process telemetry opt-out regression failed: {}{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
    }

    #[test]
    fn test_vad_rejects_preconfigured_ort_environment() {
        if std::env::var_os("AUDIOFORGE_VAD_TELEMETRY_CHILD").is_some() {
            let _env = ort::init()
                .build()
                .expect("test must own the first ORT configuration");

            let error = match SileroVAD::new(SILERO_SAMPLE_RATE, 0.5) {
                Ok(_) => {
                    panic!("VAD must reject an environment configured before telemetry opt-out")
                }
                Err(error) => error,
            };
            assert!(matches!(
                error,
                VadError::ModelLoadError(message)
                    if message.contains(ORT_TELEMETRY_INIT_ERROR)
            ));
            return;
        }

        // The test re-runs its own binary in a child process to get a fresh process state.
        // nosemgrep: rust.lang.security.current-exe.current-exe
        let output = Command::new(std::env::current_exe().expect("test executable path"))
            .arg("test_vad_rejects_preconfigured_ort_environment")
            .arg("--nocapture")
            .env("AUDIOFORGE_VAD_TELEMETRY_CHILD", "preconfigured")
            .output()
            .expect("run preconfigured-environment regression in a fresh process");

        assert!(
            output.status.success(),
            "fresh-process preconfigured-environment regression failed: {}{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
    }

    #[test]
    fn test_hold_time_persists_gate_after_speech_drop() {
        let mut gate = VadAutoGate::without_backend(48000, 0.5);
        gate.set_gate_mode(GateMode::VadOnly);
        gate.set_hold_time(100.0);

        let frame = vec![0.01f32; 480]; // 10ms at 48kHz

        // Open gate with strong speech probability.
        let (open, _) = gate.process_with_probability(&frame, 0.9);
        assert!(open);

        // Hold keeps exactly ten complete 10ms closed frames open.
        for _ in 0..10 {
            let (held_open, _) = gate.process_with_probability(&frame, 0.0);
            assert!(held_open);
        }
        assert!(!gate.process_with_probability(&frame, 0.0).0);
    }

    #[test]
    fn test_debounce_blocks_short_reopen_glitch() {
        let mut gate = VadAutoGate::without_backend(48000, 0.5);
        gate.set_gate_mode(GateMode::VadOnly);
        gate.set_hold_time(0.0); // isolate debounce behavior

        let frame = vec![0.01f32; 480]; // 10ms

        // Open, then close.
        assert!(gate.process_with_probability(&frame, 0.9).0);
        assert!(!gate.process_with_probability(&frame, 0.0).0);

        // Short reopen should be blocked by 50ms debounce.
        assert!(!gate.process_with_probability(&frame, 0.9).0);

        // After enough closed time, reopen should be allowed.
        for _ in 0..5 {
            let _ = gate.process_with_probability(&frame, 0.0);
        }
        assert!(gate.process_with_probability(&frame, 0.9).0);
    }

    #[test]
    fn test_auto_threshold_adapts_toward_background_level() {
        let mut gate = VadAutoGate::without_backend(48000, 0.5);
        gate.set_gate_mode(GateMode::VadAssisted);
        gate.set_auto_threshold(true);

        let initial_floor = gate.noise_floor();

        // Constant background around -45 dBFS.
        let amp = 10f32.powf(-45.0 / 20.0);
        let frame = vec![amp; 480]; // 10ms

        for _ in 0..250 {
            let _ = gate.process_with_probability(&frame, 0.1);
        }

        assert!(gate.noise_floor() > initial_floor + 4.0);
        assert!(gate.noise_floor() < -40.0);
    }

    #[test]
    fn test_noise_floor_stays_in_its_clamp_range_and_survives_a_threshold_toggle() {
        let mut gate = VadAutoGate::without_backend(48_000, 0.5);
        gate.set_gate_mode(GateMode::VadAssisted);
        gate.set_auto_threshold(true);

        // Just above the update's RMS cut-off, far below the floor's -80 dB limit.
        let frame = vec![3.0e-5_f32; 480];
        for _ in 0..3_000 {
            let _ = gate.process_with_probability(&frame, 0.0);
            assert!((-80.0..=-20.0).contains(&gate.noise_floor()));
        }

        let floor = gate.noise_floor();
        gate.set_auto_threshold(false);
        gate.set_auto_threshold(true);
        assert_eq!(gate.noise_floor().to_bits(), floor.to_bits());
    }

    #[test]
    fn test_auto_threshold_ignores_high_confidence_speech_frames() {
        let mut gate = VadAutoGate::without_backend(48_000, 0.5);
        gate.set_gate_mode(GateMode::VadAssisted);
        gate.set_auto_threshold(true);
        let initial_floor = gate.noise_floor();

        // Loud speech-like frames should be ignored for floor adaptation.
        let amp = 10f32.powf(-25.0 / 20.0);
        let frame = vec![amp; 480];
        for _ in 0..300 {
            let _ = gate.process_with_probability(&frame, 0.9);
        }

        assert!(
            (gate.noise_floor() - initial_floor).abs() < 0.25,
            "high-confidence speech should not pollute noise floor"
        );
    }

    #[test]
    fn test_auto_threshold_slew_limits_per_frame() {
        let mut gate = VadAutoGate::without_backend(48_000, 0.5);
        gate.set_gate_mode(GateMode::VadAssisted);
        gate.set_auto_threshold(true);

        let quiet_amp = 10f32.powf(-70.0 / 20.0);
        let loud_amp = 10f32.powf(-35.0 / 20.0);
        let quiet = vec![quiet_amp; 480];
        let loud = vec![loud_amp; 480];

        // Warm history with quiet non-speech.
        for _ in 0..NOISE_FLOOR_HISTORY_FRAMES {
            let _ = gate.process_with_probability(&quiet, 0.1);
        }
        let before_rise = gate.noise_floor();
        let _ = gate.process_with_probability(&loud, 0.1);
        let after_rise = gate.noise_floor();
        assert!(
            after_rise - before_rise <= NOISE_FLOOR_UP_SLEW_DB_PER_UPDATE + 1e-6,
            "rise slew exceeded per-frame limit"
        );

        // Warm history with louder non-speech, then check downward slew.
        gate.reset();
        gate.set_auto_threshold(true);
        for _ in 0..NOISE_FLOOR_HISTORY_FRAMES {
            let _ = gate.process_with_probability(&loud, 0.1);
        }
        let before_fall = gate.noise_floor();
        let _ = gate.process_with_probability(&quiet, 0.1);
        let after_fall = gate.noise_floor();
        assert!(
            before_fall - after_fall <= NOISE_FLOOR_DOWN_SLEW_DB_PER_UPDATE + 1e-6,
            "fall slew exceeded per-frame limit"
        );
    }

    #[test]
    fn test_unknown_external_probability_does_not_train_noise_floor() {
        let mut gate = VadAutoGate::without_backend(48_000, 0.5);
        gate.set_auto_threshold(true);
        let frame = vec![10f32.powf(-45.0 / 20.0); 480];

        for _ in 0..10 {
            let _ = gate.process_with_external_probability(&frame, Some(0.1));
        }
        let trained_floor = gate.noise_floor();

        for _ in 0..100 {
            let (open, probability) = gate.process_with_external_probability(&frame, None);
            assert!(!open);
            assert_eq!(probability, 0.0);
        }

        assert_eq!(gate.noise_floor(), trained_floor);
        assert!(!gate.is_available());
        gate.process_with_external_probability(&frame, Some(0.9));
        assert!(gate.is_available());
        gate.reset();
        assert!(!gate.is_available());
    }

    #[test]
    fn test_noise_floor_cadence_is_independent_of_block_size() {
        let mut ten_ms = VadAutoGate::without_backend(48_000, 0.5);
        let mut one_second = VadAutoGate::without_backend(48_000, 0.5);
        let ten_ms_frame = vec![10f32.powf(-45.0 / 20.0); 480];
        let one_second_frame = vec![10f32.powf(-45.0 / 20.0); 48_000];

        for _ in 0..100 {
            let _ = ten_ms.process_with_probability(&ten_ms_frame, 0.1);
        }
        let _ = one_second.process_with_probability(&one_second_frame, 0.1);

        assert!((ten_ms.noise_floor() - one_second.noise_floor()).abs() < 0.1);
    }

    #[test]
    fn test_vad_rejects_unsupported_sample_rates_before_loading_model() {
        assert!(matches!(
            SileroVAD::new(0, 0.5),
            Err(VadError::InvalidSampleRate(0))
        ));
        assert!(matches!(
            SileroVAD::new(192_001, 0.5),
            Err(VadError::InvalidSampleRate(192_001))
        ));
        assert!(matches!(
            SileroVAD::new(44_100, 0.5),
            Err(VadError::InvalidSampleRate(44_100))
        ));
    }

    #[test]
    fn test_anti_aliased_resample_into_identity_preserves_samples() {
        let input = vec![0.0, 0.25, -0.5, 1.0];
        let mut output = Vec::new();

        anti_aliased_resample_into(&input, 1.0, &mut output);

        assert_eq!(output, input);
    }

    #[test]
    fn test_precomputed_resampler_matches_reference_samples_at_supported_rates() {
        for sample_rate in [48_000_u32, 96_000, 192_000] {
            let input_len = ((SILERO_WINDOW_SIZE as f32 * sample_rate as f32)
                / SILERO_SAMPLE_RATE as f32)
                .ceil() as usize;
            let input: Vec<f32> = (0..input_len)
                .map(|index| {
                    let time = index as f32 / sample_rate as f32;
                    let body = 0.3 * (2.0 * std::f32::consts::PI * 233.0 * time).sin()
                        + 0.1 * (2.0 * std::f32::consts::PI * 3_100.0 * time).sin();
                    body + if index == 0 || index + 1 == input_len {
                        0.25
                    } else {
                        0.0
                    }
                })
                .collect();
            let ratio = SILERO_SAMPLE_RATE as f32 / sample_rate as f32;
            let kernel = ResampleKernel::new(input.len(), ratio);
            let mut expected = Vec::new();
            let mut actual = Vec::new();

            anti_aliased_resample_into(&input, ratio, &mut expected);
            anti_aliased_resample_into_with_kernel(&input, ratio, Some(&kernel), &mut actual);

            assert_eq!(actual, expected, "sample_rate={sample_rate}");
        }
    }

    /// The resampler as it was before its weight math was shared with
    /// `ResampleKernel`, kept here as the reference both paths must match bit
    /// for bit. Comparing on the running platform (not against recorded
    /// hashes) keeps the test independent of the platform's `sin`/`cos`.
    fn reference_resample(input: &[f32], ratio: f32) -> Vec<f32> {
        let output_len = (input.len() as f32 * ratio).ceil() as usize;
        let mut output = vec![0.0; output_len];
        let cutoff = (0.5 * ratio.min(1.0)).clamp(0.01, 0.49);
        let taps = resample_taps_for_ratio(ratio);
        let half_taps = taps / 2;
        for (out_idx, sample) in output.iter_mut().enumerate() {
            let center = out_idx as f32 / ratio;
            let center_idx = center.floor() as i32;
            let mut acc = 0.0_f32;
            let mut weight_sum = 0.0_f32;
            for tap in -half_taps..=half_taps {
                let input_idx = center_idx + tap;
                if !(0..input.len() as i32).contains(&input_idx) {
                    continue;
                }
                let distance = center - input_idx as f32;
                let sinc_arg = 2.0 * cutoff * distance;
                let sinc = if sinc_arg.abs() < 1e-6 {
                    1.0
                } else {
                    let x = std::f32::consts::PI * sinc_arg;
                    x.sin() / x
                };
                let window_pos = (tap + half_taps) as f32 / (taps - 1) as f32;
                let window = 0.5 - 0.5 * (2.0 * std::f32::consts::PI * window_pos).cos();
                let weight = 2.0 * cutoff * sinc * window;
                acc += input[input_idx as usize] * weight;
                weight_sum += weight;
            }
            *sample = if weight_sum.abs() > 1e-6 {
                acc / weight_sum
            } else {
                0.0
            };
        }
        output
    }

    #[test]
    fn both_resampler_paths_match_the_reference_bit_for_bit() {
        for sample_rate in [48_000_u32, 96_000, 192_000] {
            let input_len = ((SILERO_WINDOW_SIZE as f32 * sample_rate as f32)
                / SILERO_SAMPLE_RATE as f32)
                .ceil() as usize;
            let mut seed = 0x2545_f491_u32;
            let input: Vec<f32> = (0..input_len)
                .map(|index| {
                    seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    let noise = (seed >> 8) as f32 / (1 << 24) as f32 - 0.5;
                    let time = index as f32 / sample_rate as f32;
                    0.3 * (2.0 * std::f32::consts::PI * 233.0 * time).sin() + 0.2 * noise
                })
                .collect();
            let ratio = SILERO_SAMPLE_RATE as f32 / sample_rate as f32;
            let expected: Vec<u32> = reference_resample(&input, ratio)
                .iter()
                .map(|sample| sample.to_bits())
                .collect();
            let kernel = ResampleKernel::new(input.len(), ratio);
            let mut plain = Vec::new();
            let mut with_kernel = Vec::new();
            anti_aliased_resample_into(&input, ratio, &mut plain);
            anti_aliased_resample_into_with_kernel(&input, ratio, Some(&kernel), &mut with_kernel);
            let bits = |samples: &[f32]| samples.iter().map(|s| s.to_bits()).collect::<Vec<_>>();
            assert_eq!(bits(&plain), expected, "plain path at {sample_rate} Hz");
            assert_eq!(
                bits(&with_kernel),
                expected,
                "kernel path at {sample_rate} Hz"
            );
        }
    }

    #[test]
    #[ignore = "release-mode VAD resampler hot-path cost measurement"]
    fn benchmark_vad_resampler_cost() {
        const REPEATS: usize = 400;
        for sample_rate in [48_000_u32, 96_000, 192_000] {
            let input_len = ((SILERO_WINDOW_SIZE as f32 * sample_rate as f32)
                / SILERO_SAMPLE_RATE as f32)
                .ceil() as usize;
            let input: Vec<f32> = (0..input_len)
                .map(|index| {
                    let time = index as f32 / sample_rate as f32;
                    (0.3 * (2.0 * std::f32::consts::PI * 233.0 * time).sin())
                        + (0.1 * (2.0 * std::f32::consts::PI * 3_100.0 * time).sin())
                })
                .collect();
            let ratio = SILERO_SAMPLE_RATE as f32 / sample_rate as f32;
            let kernel = ResampleKernel::new(input.len(), ratio);
            let mut output = Vec::with_capacity(SILERO_WINDOW_SIZE);
            for _ in 0..5 {
                anti_aliased_resample_into_with_kernel(&input, ratio, Some(&kernel), &mut output);
            }
            let started = std::time::Instant::now();
            for _ in 0..REPEATS {
                anti_aliased_resample_into_with_kernel(&input, ratio, Some(&kernel), &mut output);
                std::hint::black_box(&output);
            }
            let elapsed = started.elapsed();
            println!(
                "VAD resampler {sample_rate} Hz: {:.2} ns/output sample",
                elapsed.as_nanos() as f64 / (REPEATS * output.len()) as f64
            );
        }
    }

    #[test]
    fn test_silero_model_input_prepends_context_and_applies_gain() {
        let mut context = [0.0_f32; SILERO_CONTEXT_SIZE];
        for (index, sample) in context.iter_mut().enumerate() {
            *sample = index as f32;
        }
        let frame = std::array::from_fn(|index| 1000.0 + index as f32);
        let mut model_input = [0.0_f32; SILERO_MODEL_INPUT_SIZE];

        prepare_silero_model_input(&context, &frame, 0.5, &mut model_input);

        assert_eq!(model_input.len(), SILERO_MODEL_INPUT_SIZE);
        assert_eq!(model_input[0], 0.0);
        assert_eq!(
            model_input[SILERO_CONTEXT_SIZE - 1],
            (SILERO_CONTEXT_SIZE - 1) as f32 * 0.5
        );
        assert_eq!(model_input[SILERO_CONTEXT_SIZE], 500.0);
        assert_eq!(
            model_input[SILERO_MODEL_INPUT_SIZE - 1],
            (1000.0 + (SILERO_WINDOW_SIZE - 1) as f32) * 0.5
        );
    }

    #[test]
    fn test_silero_probability_calibration_is_finite_monotonic_and_bounded() {
        let inputs = [f32::NEG_INFINITY, f32::NAN, 0.0, 0.1, 0.5, 0.9, 1.0];
        let outputs = inputs.map(calibrate_silero_probability);

        assert!(outputs.iter().all(|value| value.is_finite()));
        assert!(outputs.iter().all(|value| (0.0..=1.0).contains(value)));
        assert_eq!(outputs[0], 0.0);
        assert_eq!(outputs[1], 0.0);
        assert!(outputs[2] < outputs[3]);
        assert!(outputs[3] < outputs[4]);
        assert!(outputs[4] < outputs[5]);
        assert!(outputs[5] < outputs[6]);
        assert!((outputs[4] - 0.521_517_7).abs() < 1e-5);
    }

    #[test]
    fn test_anti_aliased_resample_into_downsamples_to_expected_length() {
        let input = vec![1.0f32; 1536];
        let mut output = Vec::new();

        anti_aliased_resample_into(&input, SILERO_SAMPLE_RATE as f32 / 48_000.0, &mut output);

        assert_eq!(output.len(), SILERO_WINDOW_SIZE);
        assert!(output.iter().all(|sample| (*sample - 1.0).abs() < 1e-6));
    }

    #[test]
    fn test_anti_aliased_resample_rejects_high_frequency_aliasing() {
        let sample_rate = 48_000.0_f32;
        let ratio = SILERO_SAMPLE_RATE as f32 / sample_rate;
        let mut high = vec![0.0_f32; 1536];
        let mut voice = vec![0.0_f32; 1536];
        for idx in 0..1536 {
            let t = idx as f32 / sample_rate;
            high[idx] = (2.0 * std::f32::consts::PI * 12_000.0 * t).sin();
            voice[idx] = (2.0 * std::f32::consts::PI * 1_000.0 * t).sin();
        }

        let mut high_out = Vec::new();
        let mut voice_out = Vec::new();
        anti_aliased_resample_into(&high, ratio, &mut high_out);
        anti_aliased_resample_into(&voice, ratio, &mut voice_out);

        let rms = |samples: &[f32]| -> f32 {
            (samples.iter().map(|sample| sample * sample).sum::<f32>() / samples.len() as f32)
                .sqrt()
        };
        let high_rms = rms(&high_out[32..high_out.len() - 32]);
        let voice_rms = rms(&voice_out[32..voice_out.len() - 32]);

        assert_eq!(high_out.len(), SILERO_WINDOW_SIZE);
        assert_eq!(voice_out.len(), SILERO_WINDOW_SIZE);
        assert!(
            high_rms < voice_rms * 0.08,
            "high_rms={high_rms} voice_rms={voice_rms}"
        );
    }

    const GOLDEN_INDICES: [usize; 15] = [
        32, 64, 96, 128, 160, 192, 224, 256, 288, 320, 352, 384, 416, 448, 480,
    ];
    // Generated with scipy.signal.resample_poly(input, 16000, input_rate,
    // window=("kaiser", 5.0)). The sparse vectors stay reviewable while
    // covering the complete 32 ms Silero window.
    const SCIPY_SPEECH_48K: [f32; 15] = [
        0.230655119,
        -0.130217150,
        0.222004876,
        -0.501845241,
        0.438263059,
        -0.354755819,
        0.575726748,
        -0.572377145,
        0.344859362,
        -0.422269702,
        0.480481923,
        -0.196243078,
        0.101228043,
        -0.199756607,
        -0.031403121,
    ];
    const SCIPY_SPEECH_44K1: [f32; 15] = [
        0.230644554,
        -0.130219638,
        0.222025439,
        -0.501842320,
        0.438263506,
        -0.354771644,
        0.575753927,
        -0.572403729,
        0.344874859,
        -0.422270089,
        0.480479032,
        -0.196262598,
        0.101228848,
        -0.199745625,
        -0.031403158,
    ];
    const SCIPY_NOISE_48K: [f32; 15] = [
        -0.071705781,
        -0.088858202,
        -0.167572007,
        -0.222385511,
        0.008212528,
        -0.007762028,
        -0.401018500,
        -0.032284141,
        0.061968692,
        -0.021019392,
        0.256368130,
        0.136872485,
        0.286439091,
        0.330785215,
        -0.129022315,
    ];
    const SCIPY_NOISE_44K1: [f32; 15] = [
        -0.306934148,
        -0.399872720,
        0.231722042,
        0.042804722,
        -0.146513596,
        0.042475406,
        0.043586224,
        -0.038887408,
        0.097171865,
        -0.206554338,
        0.337191194,
        0.286520392,
        -0.111895755,
        0.178830177,
        -0.271840066,
    ];

    fn scipy_fixture(sample_rate: u32, high_frequency_noise: bool) -> Vec<f32> {
        let input_len = (SILERO_WINDOW_SIZE as f64 * sample_rate as f64 / SILERO_SAMPLE_RATE as f64)
            .ceil() as usize;
        if high_frequency_noise {
            let mut state = 0xA17D_5EED_u32;
            return (0..input_len)
                .map(|_| {
                    state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    if state & 0x8000_0000 != 0 {
                        0.4
                    } else {
                        -0.4
                    }
                })
                .collect();
        }

        (0..input_len)
            .map(|index| {
                let time = index as f64 / sample_rate as f64;
                (0.5 * (2.0 * std::f64::consts::PI * 233.0 * time).sin()
                    + 0.2 * (2.0 * std::f64::consts::PI * 3100.0 * time).sin()
                    + 0.07 * (2.0 * std::f64::consts::PI * 6900.0 * time).sin())
                    as f32
            })
            .collect()
    }

    fn assert_matches_scipy_golden(
        sample_rate: u32,
        high_frequency_noise: bool,
        expected: &[f32; 15],
        max_error: f32,
    ) {
        let input = scipy_fixture(sample_rate, high_frequency_noise);
        let mut output = Vec::new();
        anti_aliased_resample_into(
            &input,
            SILERO_SAMPLE_RATE as f32 / sample_rate as f32,
            &mut output,
        );
        assert!(output.len() >= SILERO_WINDOW_SIZE);
        for (index, expected) in GOLDEN_INDICES.iter().zip(expected.iter()) {
            let error = (output[*index] - expected).abs();
            assert!(
                error <= max_error,
                "sample_rate={sample_rate} noise={high_frequency_noise} index={index} actual={} expected={expected} error={error}",
                output[*index]
            );
        }
    }

    #[test]
    fn test_resampler_matches_scipy_polyphase_speech_golden_vectors() {
        assert_matches_scipy_golden(48_000, false, &SCIPY_SPEECH_48K, 0.013);
        assert_matches_scipy_golden(44_100, false, &SCIPY_SPEECH_44K1, 0.013);
    }

    #[test]
    fn test_resampler_matches_scipy_polyphase_noise_golden_vectors() {
        assert_matches_scipy_golden(48_000, true, &SCIPY_NOISE_48K, 0.06);
        assert_matches_scipy_golden(44_100, true, &SCIPY_NOISE_44K1, 0.06);
    }

    #[test]
    fn test_model_optional_vad_buffer_compacts_after_threshold() {
        let Some(mut vad) = optional_silero_vad(48_000, 0.5) else {
            return;
        };

        let frame = vec![0.0f32; 480];
        for _ in 0..20 {
            let _ = vad.process(&frame);
        }

        assert!(vad.buffer_read_pos < VAD_INPUT_COMPACT_THRESHOLD);
        assert!(vad.buffer.len() >= vad.buffer_read_pos);
        assert!(vad.buffer.len() < vad.window_size() * 4);
    }

    #[test]
    fn test_model_optional_vad_resampled_path_reuses_fixed_output_window() {
        let Some(mut vad) = optional_silero_vad(48_000, 0.5) else {
            return;
        };

        let frame = vec![0.0f32; vad.window_size()];
        let scratch_capacity = vad.resample_scratch.capacity();
        let _ = vad.process(&frame);

        assert_eq!(vad.audio_512.len(), SILERO_WINDOW_SIZE);
        assert_eq!(vad.gained_audio.len(), SILERO_MODEL_INPUT_SIZE);
        assert_eq!(vad.resample_scratch.len(), SILERO_WINDOW_SIZE);
        assert_eq!(vad.resample_scratch.capacity(), scratch_capacity);
    }

    #[test]
    fn test_model_optional_vad_decisions_match_reference_resampling() {
        let Some(mut optimized) = optional_silero_vad(48_000, 0.5) else {
            return;
        };
        let Some(mut reference) = optional_silero_vad(48_000, 0.5) else {
            return;
        };
        reference.resample_kernel = None;
        let window_size = optimized.window_size();

        for frame_index in 0..12 {
            let amplitude = if frame_index < 6 { 0.22 } else { 0.006 };
            let frame: Vec<f32> = (0..window_size)
                .map(|sample_index| {
                    let sample = frame_index * window_size + sample_index;
                    let time = sample as f32 / 48_000.0;
                    amplitude
                        * ((2.0 * std::f32::consts::PI * 223.0 * time).sin()
                            + 0.3 * (2.0 * std::f32::consts::PI * 1_970.0 * time).sin())
                })
                .collect();
            let optimized_probability = optimized.process_latest(&frame).unwrap();
            let reference_probability = reference.process_latest(&frame).unwrap();
            assert_eq!(
                optimized_probability.map(f32::to_bits),
                reference_probability.map(f32::to_bits),
                "frame_index={frame_index}"
            );
        }
    }

    #[test]
    fn test_model_optional_vad_updates_and_resets_v621_context() {
        let Some(mut vad) = optional_silero_vad(SILERO_SAMPLE_RATE, 0.5) else {
            return;
        };

        let frame = (0..SILERO_WINDOW_SIZE)
            .map(|index| index as f32 / SILERO_WINDOW_SIZE as f32)
            .collect::<Vec<_>>();
        let _ = vad.process(&frame).unwrap();

        assert_eq!(
            vad.context_audio.as_slice(),
            &frame[SILERO_WINDOW_SIZE - SILERO_CONTEXT_SIZE..]
        );

        vad.reset();
        assert!(vad.context_audio.iter().all(|sample| *sample == 0.0));
    }

    #[test]
    fn test_pinned_silero_model_contract_runs_context_and_recurrent_state() {
        let mut vad = SileroVAD::new(SILERO_SAMPLE_RATE, 0.5)
            .expect("the pinned release model must satisfy the Silero contract");
        let initial_state = vad.state.clone();
        let frame = (0..SILERO_WINDOW_SIZE)
            .map(|index| {
                let time = index as f32 / SILERO_SAMPLE_RATE as f32;
                0.2 * (2.0 * std::f32::consts::PI * 220.0 * time).sin()
            })
            .collect::<Vec<_>>();

        let probability = vad.process(&frame).expect(
            "576-sample context/frame input and mandatory stateN output must run successfully",
        );

        assert!(probability.is_finite());
        assert_ne!(
            vad.state, initial_state,
            "stateN must update the recurrent state"
        );
        assert_eq!(
            vad.context_audio.as_slice(),
            &frame[SILERO_WINDOW_SIZE - SILERO_CONTEXT_SIZE..]
        );

        vad.reset();
        assert!(vad.state.iter().all(|sample| *sample == 0.0));
        assert!(vad.context_audio.iter().all(|sample| *sample == 0.0));
    }

    #[test]
    fn test_pinned_silero_process_latest_drains_complete_backlog() {
        let mut vad = SileroVAD::new(SILERO_SAMPLE_RATE, 0.5)
            .expect("the pinned release model must satisfy the Silero contract");
        let window_size = vad.window_size();
        let samples = vec![0.0_f32; window_size * 3 + window_size / 2];

        let probability = vad.process_latest(&samples).unwrap().unwrap();

        assert!(probability.is_finite());
        assert_eq!(vad.available_samples(), window_size / 2);
    }

    #[test]
    fn test_pinned_silero_process_latest_does_not_publish_partial_window() {
        let mut vad = SileroVAD::new(SILERO_SAMPLE_RATE, 0.5)
            .expect("the pinned release model must satisfy the Silero contract");
        let samples = vec![0.0_f32; vad.window_size() - 1];

        assert_eq!(vad.process_latest(&samples).unwrap(), None);
    }

    #[test]
    fn test_pinned_silero_severe_run_requires_eight_complete_windows() {
        let mut vad = SileroVAD::new(SILERO_SAMPLE_RATE, 0.35)
            .expect("the pinned release model must satisfy the Silero contract");
        let window_size = vad.window_size();
        let loud = vec![1.0_f32; window_size];
        let normal = vec![0.25_f32; window_size];
        let quiet = vec![0.01_f32; window_size];

        for _ in 0..VAD_SEVERE_MIN_FRAMES * 2 {
            let _ = vad.process(&normal).unwrap();
        }
        assert_eq!(vad.severe_rms_frames, 0);
        assert!(!vad.severe_rms_armed);

        for _ in 0..VAD_SEVERE_MIN_FRAMES - 1 {
            let _ = vad.process(&loud).unwrap();
        }
        assert_eq!(vad.severe_rms_frames, VAD_SEVERE_MIN_FRAMES - 1);
        assert!(!vad.severe_rms_armed);

        let _ = vad.process(&quiet).unwrap();
        assert_eq!(vad.severe_rms_frames, 0);
        assert!(!vad.severe_rms_armed);

        vad.set_pre_gain(2.5);
        let normal_with_gain = vec![0.06_f32; window_size];
        for _ in 0..VAD_SEVERE_MIN_FRAMES * 2 {
            let _ = vad.process(&normal_with_gain).unwrap();
        }
        assert_eq!(vad.severe_rms_frames, 0);
        assert!(!vad.severe_rms_armed);

        vad.set_pre_gain(1.0);
        for _ in 0..VAD_SEVERE_MIN_FRAMES {
            let _ = vad.process(&loud).unwrap();
        }
        assert!(vad.severe_rms_armed);
        vad.reset();
        assert_eq!(vad.severe_rms_frames, 0);
        assert!(!vad.severe_rms_armed);
        assert_eq!(vad.processed_input_samples(), 0);
    }

    #[test]
    fn test_pinned_silero_severe_recovery_preserves_clock_and_matches_fresh_state() {
        let mut vad = SileroVAD::new(SILERO_SAMPLE_RATE, 0.35)
            .expect("the pinned release model must satisfy the Silero contract");
        let mut fresh = SileroVAD::new(SILERO_SAMPLE_RATE, 0.35)
            .expect("the pinned release model must satisfy the Silero contract");
        let window_size = vad.window_size();
        let loud = vec![1.0_f32; window_size];
        let partial = vec![0.0_f32; window_size / 2];
        let quiet_tail = vec![0.01_f32; window_size / 2];
        let mut quiet_window = partial.clone();
        quiet_window.extend_from_slice(&quiet_tail);

        for _ in 0..VAD_SEVERE_MIN_FRAMES {
            let _ = vad.process(&loud).unwrap();
        }
        assert!(vad.severe_rms_armed);
        assert_eq!(vad.processed_input_samples(), (window_size * 8) as u64);

        // The recovery frame is split across calls to prove that only the
        // recurrent state is cleared; the input buffer and source clock stay.
        let _ = vad.process(&partial).unwrap();
        assert_eq!(vad.available_samples(), window_size / 2);
        let actual = vad.process(&quiet_tail).unwrap();
        let expected = fresh.process(&quiet_window).unwrap();

        assert!((actual - expected).abs() < 1.0e-6);
        assert_eq!(vad.processed_input_samples(), (window_size * 9) as u64);
        assert_eq!(vad.available_samples(), 0);
        assert_eq!(vad.severe_rms_frames, 0);
        assert!(!vad.severe_rms_armed);
    }

    #[test]
    fn test_pinned_silero_speech_end_reset_requires_relative_drop_and_eight_frames() {
        let mut vad = SileroVAD::new(SILERO_SAMPLE_RATE, 0.35)
            .expect("the pinned release model must satisfy the Silero contract");
        let anchor_level = 10.0_f32.powf(-10.0 / 20.0);
        let near_anchor_level = 10.0_f32.powf(-20.0 / 20.0);
        let low_level = 10.0_f32.powf(-23.0 / 20.0);

        vad.state.fill(1.0);
        vad.context_audio.fill(1.0);
        vad.has_inference = true;

        // Low levels without a confident speech anchor cannot reset history.
        vad.audio_512.fill(low_level);
        for _ in 0..VAD_SPEECH_END_MIN_FRAMES * 2 {
            vad.update_speech_end_state(0.1);
        }
        assert!(vad.speech_end_anchor_db.is_none());
        assert_eq!(vad.speech_end_low_frames, 0);
        assert!(vad.has_inference);

        vad.audio_512.fill(anchor_level);
        vad.update_speech_end_state(0.9);
        assert!(vad.speech_end_anchor_db.is_some());

        // A smaller level drop must not trigger a recurrent-state reset.
        vad.audio_512.fill(near_anchor_level);
        for _ in 0..VAD_SPEECH_END_MIN_FRAMES * 2 {
            vad.update_speech_end_state(0.1);
        }
        assert_eq!(vad.speech_end_low_frames, 0);
        assert!(vad.speech_end_anchor_db.is_some());
        assert!(vad.has_inference);
        assert!(vad.state.iter().all(|sample| *sample == 1.0));

        // The required relative drop resets only recurrent state after eight
        // complete low-confidence windows.
        vad.audio_512.fill(low_level);
        for _ in 0..VAD_SPEECH_END_MIN_FRAMES - 1 {
            vad.update_speech_end_state(0.1);
        }
        assert_eq!(vad.speech_end_low_frames, VAD_SPEECH_END_MIN_FRAMES - 1);
        assert!(vad.has_inference);

        vad.update_speech_end_state(0.1);
        assert_eq!(vad.speech_end_low_frames, VAD_SPEECH_END_MIN_FRAMES);
        assert!(vad.speech_end_anchor_db.is_some());
        assert!(vad.has_inference);

        // A partial input call must keep the triggering probability and clock
        // until the next complete model window reaches the reset boundary.
        vad.smoothed_prob = 0.73;
        let cached_probability = vad.probability();
        let partial = vec![0.0_f32; SILERO_WINDOW_SIZE / 2];
        assert!((vad.process(&partial).unwrap() - cached_probability).abs() < 1.0e-6);
        assert_eq!(vad.processed_input_samples(), 0);
        assert_eq!(vad.speech_end_low_frames, VAD_SPEECH_END_MIN_FRAMES);

        let mut fresh = SileroVAD::new(SILERO_SAMPLE_RATE, 0.35)
            .expect("the pinned release model must satisfy the Silero contract");
        let quiet_tail = vec![0.0_f32; SILERO_WINDOW_SIZE / 2];
        let mut complete_window = partial.clone();
        complete_window.extend_from_slice(&quiet_tail);
        let expected = fresh.process(&complete_window).unwrap();
        let actual = vad.process(&quiet_tail).unwrap();

        assert!((actual - expected).abs() < 1.0e-6);
        assert_eq!(vad.processed_input_samples(), SILERO_WINDOW_SIZE as u64);
        assert_eq!(vad.available_samples(), 0);
        assert!(vad.speech_end_anchor_db.is_none());
        assert_eq!(vad.speech_end_low_frames, 0);
        assert!(vad.has_inference);
        assert_eq!(vad.state, fresh.state);
    }

    #[test]
    fn test_model_optional_vad_returns_neutral_probability_before_first_inference() {
        let Some(mut vad) = optional_silero_vad(48_000, 0.42) else {
            return;
        };

        let partial = vec![0.0_f32; vad.window_size().saturating_sub(1)];
        let prob = vad.process(&partial).unwrap();

        assert!((prob - 0.42).abs() < 1e-6);
        assert!((vad.probability() - 0.42).abs() < 1e-6);
    }

    #[test]
    fn test_noise_floor_reliability_requires_mature_history() {
        let mut gate = VadAutoGate::without_backend(48_000, 0.4);
        for _ in 0..NOISE_FLOOR_HISTORY_FRAMES / 4 {
            gate.push_noise_floor_sample(-52.0);
        }

        let expected = (NOISE_FLOOR_HISTORY_FRAMES / 4) as f32 / NOISE_FLOOR_HISTORY_FRAMES as f32;
        assert!((gate.noise_floor_reliability() - expected).abs() < 1.0e-6);
    }

    #[test]
    fn test_noise_floor_reliability_rejects_nonstationary_history() {
        let mut stationary = VadAutoGate::without_backend(48_000, 0.4);
        let mut varying = VadAutoGate::without_backend(48_000, 0.4);
        for index in 0..NOISE_FLOOR_HISTORY_FRAMES {
            stationary.push_noise_floor_sample(-52.0 + (index % 2) as f32);
            varying.push_noise_floor_sample(-72.0 + (index % 30) as f32);
        }

        assert!(stationary.noise_floor_reliability() > 0.95);
        assert!(varying.noise_floor_reliability() < 0.10);
    }

    fn optional_silero_vad(sample_rate: u32, threshold: f32) -> Option<SileroVAD> {
        match SileroVAD::new(sample_rate, threshold) {
            Ok(vad) => Some(vad),
            Err(error) => {
                eprintln!("Skipping model-optional Silero VAD coverage: {error}");
                None
            }
        }
    }

    #[test]
    fn test_nan_vad_gate_settings_keep_previous_values() {
        let mut gate = VadAutoGate::without_backend(48_000, 0.4);
        gate.set_auto_threshold(false);
        let manual = gate.effective_threshold_db();
        let (hold, margin) = (gate.hold_time(), gate.margin());

        gate.set_vad_threshold(f32::NAN);
        gate.set_manual_threshold(f32::NAN);
        gate.set_hold_time(f32::NAN);
        gate.set_margin(f32::NAN);

        assert_eq!(gate.vad_threshold(), 0.4);
        assert_eq!(gate.effective_threshold_db(), manual);
        assert_eq!((gate.hold_time(), gate.margin()), (hold, margin));
        assert!(VadAutoGate::without_backend(48_000, f32::NAN)
            .vad_threshold()
            .is_finite());
    }

    #[test]
    fn test_nan_external_probability_counts_as_unknown() {
        let mut gate = VadAutoGate::without_backend(48_000, 0.5);
        let frame = vec![0.01_f32; 480];
        assert_eq!(
            gate.process_with_external_probability(&frame, Some(f32::NAN)),
            (false, 0.0)
        );
        assert!(!gate.is_available());
    }

    #[test]
    fn test_release_manifest_pins_a_silero_sha256() {
        let hash = expected_silero_sha256().expect("manifest lists models/silero_vad.onnx");
        assert_eq!(hash.len(), 64);
        assert!(hash.bytes().all(|byte| byte.is_ascii_hexdigit()));
    }

    #[test]
    fn test_unpinned_model_file_is_rejected() {
        let suffix = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        // Test fixture only; uniqueness prevents parallel-test collisions.
        // nosemgrep: rust.lang.security.temp-dir.temp-dir
        let path = std::env::temp_dir().join(format!("audioforge-vad-{suffix}.onnx"));
        std::fs::write(&path, b"a different Silero release").unwrap();

        let result = read_pinned_silero_model(&path);
        let _ = std::fs::remove_file(&path);

        assert!(matches!(
            result,
            Err(VadError::ModelLoadError(message)) if message.contains("SHA-256")
        ));
    }

    #[test]
    fn test_pinned_model_file_is_accepted() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .join("models/silero_vad.onnx");
        if !path.exists() {
            eprintln!("Skipping model-optional pinned Silero hash coverage");
            return;
        }
        assert!(read_pinned_silero_model(&path).is_ok());
    }

    #[test]
    fn test_a_model_replaced_at_the_same_path_is_verified_again() {
        let model = Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .join("models/silero_vad.onnx");
        if !model.exists() {
            eprintln!("Skipping model-optional pinned Silero cache coverage");
            return;
        }
        // Test fixture only; the process id keeps parallel runs apart.
        // nosemgrep: rust.lang.security.temp-dir.temp-dir
        let path = std::env::temp_dir().join(format!(
            "audioforge-vad-replaced-{}.onnx",
            std::process::id()
        ));
        std::fs::copy(&model, &path).unwrap();
        let first = cached_pinned_silero_model(&path);

        // Same size, other bytes, later modification time.
        let size = std::fs::metadata(&path).unwrap().len() as usize;
        std::fs::write(&path, vec![0_u8; size]).unwrap();
        std::fs::OpenOptions::new()
            .write(true)
            .open(&path)
            .unwrap()
            .set_modified(std::time::SystemTime::now() + std::time::Duration::from_secs(5))
            .unwrap();
        let second = cached_pinned_silero_model(&path);
        let _ = std::fs::remove_file(&path);

        assert!(first.is_ok());
        assert!(matches!(
            second,
            Err(VadError::ModelLoadError(message)) if message.contains("SHA-256")
        ));
    }

    #[test]
    fn test_missing_explicit_model_path_does_not_fall_back_to_cwd_models() {
        let result = SileroVAD::find_model_path(Some("missing-dir/silero_vad.onnx".to_string()));
        assert!(matches!(
            result,
            Err(VadError::ModelNotFound(message)) if message.contains("VAD_MODEL_PATH")
        ));
    }

    #[test]
    fn resampler_taps_and_smoothing_alpha_follow_documented_formulas() {
        assert_eq!(resample_taps_for_ratio(16_000.0 / 48_000.0), 31);
        assert_eq!(resample_taps_for_ratio(16_000.0 / 96_000.0), 61);
        assert_eq!(resample_taps_for_ratio(16_000.0 / 192_000.0), 121);
        let alpha = 1.0 - (-SILERO_FRAME_MS / VAD_SMOOTHING_TAU_MS).exp();
        assert!((alpha - 0.5).abs() < 1e-6, "alpha={alpha}");
        assert_eq!(
            DEFAULT_VAD_THRESHOLD,
            crate::ranges::VAD_THRESHOLD_DEFAULT as f32
        );
    }
}
