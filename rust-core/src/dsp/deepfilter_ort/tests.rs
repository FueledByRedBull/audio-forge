use realfft::num_complex::Complex32;

use super::stft::{
    apply_deep_filter, erb_fb, post_filter, DfStft, FFT_SIZE, HOP_SIZE, MIN_NB_ERB_FREQS, NB_DF,
    NB_ERB, N_FREQS, SAMPLE_RATE,
};
use super::{
    apply_stages, apply_stages_with_hysteresis, parse_afdf, StageState, AFDF_MAGIC,
    DEFAULT_LSNR_HYSTERESIS_DB, DEFAULT_MAX_DB_DF_THRESH, DEFAULT_MAX_DB_ERB_THRESH,
    DEFAULT_MIN_DB_THRESH,
};

fn build_synthetic_afdf(meta_json: &str, enc: &[u8], erb_dec: &[u8], df_dec: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(AFDF_MAGIC);
    out.extend_from_slice(&(meta_json.len() as u32).to_le_bytes());
    out.extend_from_slice(meta_json.as_bytes());
    for chunk in [enc, erb_dec, df_dec] {
        out.extend_from_slice(&(chunk.len() as u32).to_le_bytes());
        out.extend_from_slice(chunk);
    }
    out
}

fn valid_metadata_json() -> &'static str {
    r#"{
        "conv_lookahead": 2,
        "df_lookahead": 2,
        "df_order": 5,
        "enc_states": [{"in": "enc_s0_in", "out": "enc_s0_out", "shape": [1, 2, 16]}],
        "erb_dec_states": [{"in": "erb_s0_in", "out": "erb_s0_out", "shape": [1, 256]}],
        "df_dec_states": [{"in": "df_s0_in", "out": "df_s0_out", "shape": [2, 1, 256]}],
        "fft_size": 960,
        "format_version": 1,
        "hop_size": 480,
        "min_nb_erb_freqs": 2,
        "nb_df": 96,
        "nb_erb": 32,
        "norm_alpha": 0.99,
        "precision": "fp32",
        "sr": 48000,
        "variant": "standard"
    }"#
}

#[test]
fn stft_vorbis_perfect_reconstruction_after_one_frame_delay() {
    let mut stft = DfStft::default();
    let num_frames = 20;
    let total_samples = num_frames * HOP_SIZE;
    let mut input = vec![0.0f32; total_samples];
    for (i, sample) in input.iter_mut().enumerate() {
        let t = i as f32 / SAMPLE_RATE as f32;
        *sample = 0.4 * (2.0 * std::f32::consts::PI * 440.0 * t).sin()
            + 0.25 * (2.0 * std::f32::consts::PI * 1730.0 * t).cos()
            + 0.1 * (2.0 * std::f32::consts::PI * 6310.0 * t).sin();
    }

    let mut spec = vec![Complex32::new(0.0, 0.0); N_FREQS];
    let mut output = vec![0.0f32; total_samples];
    for f in 0..num_frames {
        let start = f * HOP_SIZE;
        let end = start + HOP_SIZE;
        stft.analysis(&input[start..end], &mut spec).unwrap();
        stft.synthesis(&spec, &mut output[start..end]).unwrap();
    }

    // Compare output[HOP_SIZE..] against input[..total_samples - HOP_SIZE].
    let mut max_abs = 0.0f32;
    for i in HOP_SIZE..total_samples {
        let err = (output[i] - input[i - HOP_SIZE]).abs();
        if err > max_abs {
            max_abs = err;
        }
    }
    assert!(
        max_abs < 1e-5,
        "Expected STFT reconstruction error < 1e-5, got {max_abs}"
    );
}

#[test]
fn erb_fb_48k_matches_libdf_sum_and_min_width() {
    let erb = erb_fb(SAMPLE_RATE, FFT_SIZE, NB_ERB, MIN_NB_ERB_FREQS);
    assert_eq!(erb.len(), NB_ERB);
    assert_eq!(erb.iter().sum::<usize>(), N_FREQS);
    assert!(
        erb.iter().all(|&w| w >= MIN_NB_ERB_FREQS),
        "Every ERB band must have at least {MIN_NB_ERB_FREQS} bins: {erb:?}"
    );

    // Exact band widths computed from libDF::erb_fb(48000, 960, 32, 2).
    let expected = [
        2usize, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 5, 5, 7, 7, 8, 10, 12, 13, 15, 18, 20, 24, 28,
        31, 37, 42, 50, 56, 67,
    ];
    assert_eq!(erb.as_slice(), expected.as_slice());
}

#[test]
fn features_stay_finite_on_silence_and_subnormals() {
    let mut stft = DfStft::default();
    let mut spec = vec![Complex32::new(0.0, 0.0); N_FREQS];
    let mut feat_erb = [0.0f32; NB_ERB];
    let mut feat_re = [0.0f32; NB_DF];
    let mut feat_im = [0.0f32; NB_DF];

    let zeros = [0.0f32; HOP_SIZE];
    for _ in 0..10_000 {
        stft.analysis(&zeros, &mut spec).unwrap();
        stft.feat_erb(&spec, 0.99, &mut feat_erb);
        stft.feat_cplx_t(&spec[..NB_DF], 0.99, &mut feat_re, &mut feat_im);
    }
    assert!(feat_erb.iter().all(|v| v.is_finite()));
    assert!(feat_re.iter().all(|v| v.is_finite()));
    assert!(feat_im.iter().all(|v| v.is_finite()));
    assert!(
        stft.unit_norm_state()
            .iter()
            .all(|&s| s >= f32::MIN_POSITIVE),
        "Unit norm state must stay floored at f32::MIN_POSITIVE"
    );

    // -120 dBFS ~= 1e-6 amplitude, plus tiny subnormal samples.
    stft.reset();
    let mut quiet = [0.0f32; HOP_SIZE];
    for (i, sample) in quiet.iter_mut().enumerate() {
        *sample = if i % 2 == 0 {
            1e-6
        } else {
            f32::MIN_POSITIVE * 0.25
        };
    }
    for _ in 0..10_000 {
        stft.analysis(&quiet, &mut spec).unwrap();
        stft.feat_erb(&spec, 0.99, &mut feat_erb);
        stft.feat_cplx_t(&spec[..NB_DF], 0.99, &mut feat_re, &mut feat_im);
    }
    assert!(feat_erb.iter().all(|v| v.is_finite()));
    assert!(feat_re.iter().all(|v| v.is_finite()));
    assert!(feat_im.iter().all(|v| v.is_finite()));
    assert!(stft
        .unit_norm_state()
        .iter()
        .all(|&s| s >= f32::MIN_POSITIVE));
}

#[test]
fn apply_deep_filter_impulse_reproduces_delayed_spectrum() {
    let df_order = 5usize;
    let mut rolling_x: Vec<Vec<Complex32>> = (0..df_order)
        .map(|t| {
            (0..N_FREQS)
                .map(|f| Complex32::new((t * 1000 + f) as f32, -((t * 100 + f) as f32)))
                .collect()
        })
        .collect();
    // Test wrap-around indexing with non-zero ring_head.
    let ring_head = 3usize;
    rolling_x.rotate_right(df_order - ring_head);

    // Impulse coefficient [0, 0, 1, 0, 0] selects logical tap index 2.
    let mut coefs = vec![0.0f32; NB_DF * df_order * 2];
    for f in 0..NB_DF {
        let base = (f * df_order + 2) * 2;
        coefs[base] = 1.0;
        coefs[base + 1] = 0.0;
    }

    let sentinel = Complex32::new(123.0, -456.0);
    let mut spec_enh = vec![sentinel; N_FREQS];
    apply_deep_filter(
        &rolling_x,
        ring_head,
        &coefs,
        NB_DF,
        df_order,
        &mut spec_enh,
    );

    let expected_frame = &rolling_x[(ring_head + 2) % df_order];
    for f in 0..NB_DF {
        assert_eq!(spec_enh[f], expected_frame[f], "Mismatch at DF bin {f}");
    }
    for (f, &bin) in spec_enh.iter().enumerate().skip(NB_DF) {
        assert_eq!(bin, sentinel, "Non-DF bin {f} must remain untouched");
    }
}

#[test]
fn post_filter_stays_finite_on_zero_and_unity_ratios() {
    let noisy = vec![Complex32::new(0.0, 0.0); N_FREQS];
    let mut enh = vec![Complex32::new(0.0, 0.0); N_FREQS];
    post_filter(&noisy, &mut enh, 0.02);
    assert!(enh.iter().all(|c| c.re.is_finite() && c.im.is_finite()));

    let noisy_unit = vec![Complex32::new(1.0, 0.0); N_FREQS];
    let mut enh_unit = vec![Complex32::new(0.5, 0.0); N_FREQS];
    post_filter(&noisy_unit, &mut enh_unit, 0.02);
    assert!(enh_unit
        .iter()
        .all(|c| c.re.is_finite() && c.im.is_finite()));
}

#[test]
fn parse_afdf_valid_and_error_cases() {
    let valid = build_synthetic_afdf(valid_metadata_json(), b"ENC!", b"ERB!", b"DF!!");
    let pkg = parse_afdf(&valid).expect("valid AFDF must parse");
    assert_eq!(pkg.metadata.format_version, 1);
    assert_eq!(pkg.metadata.sr, 48_000);
    assert_eq!(pkg.metadata.fft_size, 960);
    assert_eq!(pkg.metadata.hop_size, 480);
    assert_eq!(pkg.metadata.df_order, 5);
    assert_eq!(pkg.metadata.lookahead(), 2);
    assert_eq!(pkg.metadata.precision, "fp32");
    assert_eq!(pkg.metadata.variant, "standard");
    assert_eq!(pkg.metadata.enc_states.len(), 1);
    assert_eq!(pkg.metadata.erb_dec_states.len(), 1);
    assert_eq!(pkg.metadata.df_dec_states.len(), 1);
    assert_eq!(pkg.enc_onnx, b"ENC!");
    assert_eq!(pkg.erb_dec_onnx, b"ERB!");
    assert_eq!(pkg.df_dec_onnx, b"DF!!");

    // Bad magic.
    let mut bad_magic = valid.clone();
    bad_magic[0] = b'X';
    assert!(parse_afdf(&bad_magic).is_err());

    // Bad header version byte.
    let mut bad_hdr_ver = valid.clone();
    bad_hdr_ver[5] = 2;
    assert!(parse_afdf(&bad_hdr_ver).is_err());

    // Bad format_version inside JSON.
    let bad_ver_json =
        valid_metadata_json().replace("\"format_version\": 1", "\"format_version\": 2");
    let bad_ver = build_synthetic_afdf(&bad_ver_json, b"ENC!", b"ERB!", b"DF!!");
    assert!(parse_afdf(&bad_ver).is_err());

    // Truncated payload.
    assert!(parse_afdf(&valid[..valid.len() - 1]).is_err());

    // Trailing bytes.
    let mut trailing = valid.clone();
    trailing.push(0);
    assert!(parse_afdf(&trailing).is_err());

    // Hybrid QInt8 precision is accepted.
    let qint8_json =
        valid_metadata_json().replace("\"precision\": \"fp32\"", "\"precision\": \"hybrid_qint8\"");
    let qint8 = build_synthetic_afdf(&qint8_json, b"ENC!", b"ERB!", b"DF!!");
    let qint8_pkg = parse_afdf(&qint8).expect("hybrid_qint8 AFDF must parse");
    assert_eq!(qint8_pkg.metadata.precision, "hybrid_qint8");

    // Unsupported precision is rejected.
    let bad_prec_json =
        valid_metadata_json().replace("\"precision\": \"fp32\"", "\"precision\": \"int4\"");
    let bad_prec = build_synthetic_afdf(&bad_prec_json, b"ENC!", b"ERB!", b"DF!!");
    assert!(parse_afdf(&bad_prec).is_err());

    // Malformed JSON.
    let bad_json = build_synthetic_afdf("{not json", b"ENC!", b"ERB!", b"DF!!");
    assert!(parse_afdf(&bad_json).is_err());
}

#[test]
fn apply_stages_covers_all_four_threshold_regions() {
    // Default thresholds: min=-15, max_erb=35, max_df=20 (distinct to test all 4 regions).
    assert_eq!(apply_stages(-16.0, -15.0, 35.0, 20.0), (false, true, false));
    assert_eq!(apply_stages(-15.0, -15.0, 35.0, 20.0), (true, false, true));
    assert_eq!(apply_stages(20.0, -15.0, 35.0, 20.0), (true, false, true));
    assert_eq!(apply_stages(20.1, -15.0, 35.0, 20.0), (true, false, false));
    assert_eq!(apply_stages(35.0, -15.0, 35.0, 20.0), (true, false, false));
    assert_eq!(apply_stages(35.1, -15.0, 35.0, 20.0), (false, false, false));
}

#[test]
fn apply_stages_with_hysteresis_matches_steady_state_and_prevents_chatter() {
    let min_db = DEFAULT_MIN_DB_THRESH;
    let max_erb = DEFAULT_MAX_DB_ERB_THRESH;
    let max_df = DEFAULT_MAX_DB_DF_THRESH;
    let hyst = DEFAULT_LSNR_HYSTERESIS_DB;

    // Steady-state values well outside the hysteresis margins match apply_stages
    // regardless of the previous state.
    for start in [
        StageState::default(),
        StageState {
            in_gain_zeros: true,
            erb_bypassed: false,
            df_bypassed: false,
        },
        StageState {
            in_gain_zeros: false,
            erb_bypassed: true,
            df_bypassed: true,
        },
        StageState {
            in_gain_zeros: false,
            erb_bypassed: false,
            df_bypassed: true,
        },
    ] {
        for lsnr in [-30.0, -20.0, -10.0, 0.0, 20.0, 30.0, 40.0, 50.0] {
            let (_, decision) =
                apply_stages_with_hysteresis(lsnr, min_db, max_erb, max_df, hyst, start);
            assert_eq!(
                decision,
                apply_stages(lsnr, min_db, max_erb, max_df),
                "mismatch at lsnr={lsnr} from {start:?}"
            );
        }
    }

    // Oscillating around min_db_thresh (-15.0 +/- 0.5 dB) stays latched in gain_zeros
    // until lsnr reaches min_db_thresh + 1.5 dB (-13.5 dB).
    let (mut state, decision) =
        apply_stages_with_hysteresis(-15.5, min_db, max_erb, max_df, hyst, StageState::default());
    assert_eq!(decision, (false, true, false));
    assert!(state.in_gain_zeros);
    for lsnr in [-14.5, -15.5, -14.5, -13.6, -14.0] {
        let (next, d) = apply_stages_with_hysteresis(lsnr, min_db, max_erb, max_df, hyst, state);
        state = next;
        assert_eq!(d, (false, true, false), "chattered at lsnr={lsnr}");
        assert!(state.in_gain_zeros);
    }
    let (state, decision) =
        apply_stages_with_hysteresis(-13.5, min_db, max_erb, max_df, hyst, state);
    assert_eq!(decision, (true, false, true));
    assert!(!state.in_gain_zeros);

    // Oscillating around max_db_erb_thresh / max_db_df_thresh (+35.0 +/- 0.5 dB)
    // stays latched in clean-speech bypass until lsnr drops to 33.5 dB.
    let (mut state, decision) =
        apply_stages_with_hysteresis(35.5, min_db, max_erb, max_df, hyst, StageState::default());
    assert_eq!(decision, (false, false, false));
    assert!(state.erb_bypassed && state.df_bypassed);
    for lsnr in [34.5, 35.5, 34.5, 33.6, 34.0] {
        let (next, d) = apply_stages_with_hysteresis(lsnr, min_db, max_erb, max_df, hyst, state);
        state = next;
        assert_eq!(d, (false, false, false), "chattered at lsnr={lsnr}");
        assert!(state.erb_bypassed && state.df_bypassed);
    }
    let (state, decision) =
        apply_stages_with_hysteresis(33.5, min_db, max_erb, max_df, hyst, state);
    assert_eq!(decision, (true, false, true));
    assert!(!state.erb_bypassed && !state.df_bypassed);

    // Distinct DF (20.0) and ERB (35.0) thresholds latch independently.
    let (mut state, decision) =
        apply_stages_with_hysteresis(20.5, min_db, 35.0, 20.0, hyst, StageState::default());
    assert_eq!(decision, (true, false, false));
    assert!(state.df_bypassed && !state.erb_bypassed);
    for lsnr in [19.5, 20.5, 18.6] {
        let (next, d) = apply_stages_with_hysteresis(lsnr, min_db, 35.0, 20.0, hyst, state);
        state = next;
        assert_eq!(d, (true, false, false), "DF chattered at lsnr={lsnr}");
    }
    let (state, decision) = apply_stages_with_hysteresis(18.5, min_db, 35.0, 20.0, hyst, state);
    assert_eq!(decision, (true, false, true));
    assert!(!state.df_bypassed);

    // Crossing down from >35 dB to 33.5 dB exits ERB bypass while keeping DF bypassed.
    let (state, _) =
        apply_stages_with_hysteresis(36.0, min_db, 35.0, 20.0, hyst, StageState::default());
    let (state, decision) = apply_stages_with_hysteresis(33.5, min_db, 35.0, 20.0, hyst, state);
    assert_eq!(decision, (true, false, false));
    assert!(!state.erb_bypassed && state.df_bypassed);

    // Non-positive or non-finite hysteresis falls back cleanly to 0.0 (stateless).
    for bad_hyst in [0.0, -1.0, f32::NAN, f32::INFINITY] {
        let (_, decision) = apply_stages_with_hysteresis(
            -14.9,
            min_db,
            max_erb,
            max_df,
            bad_hyst,
            StageState {
                in_gain_zeros: true,
                erb_bypassed: false,
                df_bypassed: false,
            },
        );
        assert_eq!(decision, (true, false, true));
    }
}

#[test]
fn deepfilter_ort_reset_clears_stage_hysteresis_state() {
    let Some(model_path) = find_ll_afdf_model() else {
        eprintln!("SKIPPED: DeepFilterNet3_ll_ort.afdf not found");
        return;
    };
    let mut engine =
        super::DeepFilterOrt::from_file(&model_path).expect("DeepFilterNet3_ll_ort.afdf must load");
    assert_eq!(engine.stage_state, StageState::default());

    engine.stage_state = StageState {
        in_gain_zeros: true,
        erb_bypassed: true,
        df_bypassed: true,
    };
    engine.reset();
    assert_eq!(engine.stage_state, StageState::default());
}

fn find_ll_afdf_model() -> Option<std::path::PathBuf> {
    let repo_root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).parent()?;
    let primary = repo_root.join("models").join("DeepFilterNet3_ll_ort.afdf");
    primary.is_file().then_some(primary)
}

#[test]
fn quiet_50_dbfs_sine_is_not_gated_to_silence() {
    let Some(model_path) = find_ll_afdf_model() else {
        eprintln!("SKIPPED: DeepFilterNet3_ll_ort.afdf not found");
        return;
    };
    let mut engine =
        super::DeepFilterOrt::from_file(&model_path).expect("DeepFilterNet3_ll_ort.afdf must load");
    assert_eq!(engine.precision(), "hybrid_qint8");

    // -50 dBFS RMS sine wave => peak amplitude ~= 0.00447, mean power = 1e-5.
    let amp = 10.0_f32.powf(-50.0 / 20.0) * std::f32::consts::SQRT_2;
    let freq_hz = 1000.0_f32;
    let num_frames = 30usize;
    let mut input = [0.0_f32; HOP_SIZE];
    let mut output = [0.0_f32; HOP_SIZE];

    // 1. Default thresholds: DeepFilterNet3 classifies a pure stationary 1 kHz
    //    sine as non-speech noise (lsnr ~= -15 dB) and attenuates it, so verify
    //    the quiet-mic silence gate itself never triggers (skip_counter == 0)
    //    and output stays finite and non-zero.
    let mut steady_out_sq = 0.0_f64;
    let mut steady_count = 0usize;
    for frame in 0..num_frames {
        for (i, sample) in input.iter_mut().enumerate() {
            let n = (frame * HOP_SIZE + i) as f32;
            *sample = amp * (2.0 * std::f32::consts::PI * freq_hz * n / SAMPLE_RATE as f32).sin();
        }
        let lsnr = engine
            .process_frame(&input, &mut output)
            .expect("process_frame must succeed on -50 dBFS sine");
        assert!(lsnr.is_finite());
        assert!(output.iter().all(|s| s.is_finite()));
        assert_eq!(
            engine.skip_counter, 0,
            "quiet-mic silence gate must not trigger on -50 dBFS frame {frame}"
        );
        if frame >= num_frames - 10 {
            for &y in &output {
                steady_out_sq += (y as f64) * (y as f64);
                steady_count += 1;
            }
        }
    }
    let default_out_rms = (steady_out_sq / steady_count as f64).sqrt();
    assert!(
        default_out_rms > 0.0,
        "output must not be zeroed by silence gate under default thresholds"
    );

    // 2. Regression for the `has_gains == false` clean-speech bypass trap:
    //    force `apply_stages` into the clean-speech bypass region (lsnr >
    //    max_db_erb_thresh) on every frame. Before the fix, `skip_counter`
    //    incremented on every bypassed frame and muted the output to exact 0.0
    //    after `SILENCE_SKIP_FRAMES` (5) frames.
    engine.reset();
    engine.set_lsnr_thresholds(-20.0, -30.0, -30.0);
    let mut bypass_in_sq = 0.0_f64;
    let mut bypass_out_sq = 0.0_f64;
    let mut bypass_count = 0usize;
    for frame in 0..num_frames {
        for (i, sample) in input.iter_mut().enumerate() {
            let n = (frame * HOP_SIZE + i) as f32;
            *sample = amp * (2.0 * std::f32::consts::PI * freq_hz * n / SAMPLE_RATE as f32).sin();
        }
        let lsnr = engine
            .process_frame(&input, &mut output)
            .expect("process_frame must succeed on bypassed -50 dBFS sine");
        assert!(lsnr.is_finite());
        assert!(output.iter().all(|s| s.is_finite()));
        assert_eq!(
            engine.skip_counter, 0,
            "bypassed clean-speech frame {frame} must not advance skip_counter"
        );
        if frame >= num_frames - 10 {
            for (&x, &y) in input.iter().zip(output.iter()) {
                bypass_in_sq += (x as f64) * (x as f64);
                bypass_out_sq += (y as f64) * (y as f64);
                bypass_count += 1;
            }
        }
    }
    let in_rms = (bypass_in_sq / bypass_count as f64).sqrt();
    let out_rms = (bypass_out_sq / bypass_count as f64).sqrt();
    assert!(
        out_rms > in_rms * 0.5,
        "-50 dBFS sine in clean-speech bypass was muted: out_rms={out_rms:.6}, in_rms={in_rms:.6}"
    );
}

#[cfg(feature = "vad")]
#[test]
fn deepfilter_ort_and_silero_vad_share_init_in_either_order() {
    const ORDER_ENV: &str = "AUDIOFORGE_TEST_ORT_INIT_ORDER";
    if let Some(order) = std::env::var_os(ORDER_ENV) {
        let Some(df_path) = find_ll_afdf_model() else {
            return;
        };
        let init_df = || {
            let _ = super::DeepFilterOrt::from_file(&df_path)
                .expect("DeepFilterOrt must load without ORT init conflict");
        };
        let init_vad = || {
            if let Err(err) = crate::dsp::vad::SileroVAD::new(16_000, 0.5) {
                let msg = err.to_string();
                assert!(
                    !msg.contains(crate::dsp::ort_init::ORT_TELEMETRY_INIT_ERROR),
                    "unexpected ORT telemetry conflict: {msg}"
                );
            }
        };
        match order.to_str() {
            Some("df_then_vad") => {
                init_df();
                init_vad();
            }
            Some("vad_then_df") => {
                init_vad();
                init_df();
            }
            other => panic!("unexpected order {other:?}"),
        }
        return;
    }

    if find_ll_afdf_model().is_none() {
        eprintln!("SKIPPED: DeepFilterNet3_ll_ort.afdf not found");
        return;
    }

    for order in ["df_then_vad", "vad_then_df"] {
        // Fresh process per order so each owns the first ORT environment commit.
        // nosemgrep: rust.lang.security.current-exe.current-exe
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "--nocapture",
                "dsp::deepfilter_ort::tests::deepfilter_ort_and_silero_vad_share_init_in_either_order",
            ])
            .env(ORDER_ENV, order)
            .output()
            .expect("spawn ORT init order child");
        assert!(
            output.status.success(),
            "order={order} failed:\nstdout: {}\nstderr: {}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
    }
}
