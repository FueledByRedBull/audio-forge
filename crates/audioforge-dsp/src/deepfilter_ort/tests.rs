use realfft::num_complex::Complex32;

use super::stft::{
    apply_deep_filter, erb_fb, post_filter, DfStft, FFT_SIZE, HOP_SIZE, MIN_NB_ERB_FREQS, NB_DF,
    NB_ERB, N_FREQS, SAMPLE_RATE,
};
use super::{
    apply_stages, apply_stages_with_hysteresis, parse_afdf, StageState, AFDF_MAGIC,
    DEFAULT_LSNR_HYSTERESIS_DB, DEFAULT_MAX_DB_DF_THRESH, DEFAULT_MAX_DB_ERB_THRESH,
    DEFAULT_MIN_DB_THRESH, SILENCE_SKIP_FRAMES,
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
    let Some(model_path) = require_afdf_model(LOW_LATENCY_AFDF) else {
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

const STANDARD_AFDF: &str = "DeepFilterNet3_ort.afdf";
const LOW_LATENCY_AFDF: &str = "DeepFilterNet3_ll_ort.afdf";

/// (file name, expected precision, expected variant) for both shipped models.
const REAL_AFDF_MODELS: [(&str, &str, &str); 2] = [
    (STANDARD_AFDF, "fp32", "standard"),
    (LOW_LATENCY_AFDF, "hybrid_qint8", "ll"),
];

fn afdf_model_path(file_name: &str) -> Option<std::path::PathBuf> {
    let repo_root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()?
        .parent()?;
    let primary = repo_root.join("models").join(file_name);
    primary.is_file().then_some(primary)
}

fn find_ll_afdf_model() -> Option<std::path::PathBuf> {
    afdf_model_path(LOW_LATENCY_AFDF)
}

fn running_in_ci() -> bool {
    matches!(std::env::var("CI").as_deref(), Ok(v) if !v.is_empty() && v != "false" && v != "0")
}

/// Locate a real AFDF model for a qualification test.
///
/// Locally a missing model skips the test; under CI it fails, so DeepFilter
/// qualification can never silently skip because asset hydration regressed.
fn require_afdf_model(file_name: &str) -> Option<std::path::PathBuf> {
    if let Some(path) = afdf_model_path(file_name) {
        return Some(path);
    }
    assert!(
        !running_in_ci(),
        "models/{file_name} is missing under CI; hydrate it with \
         `python python/tools/fetch_release_assets.py --only-deepfilter-models` \
         so real-model DeepFilter tests cannot silently skip"
    );
    eprintln!("SKIPPED: models/{file_name} not found");
    None
}

/// Deterministic speech-like source: a gliding harmonic voice (f0 ~140 Hz,
/// 1/k harmonic roll-off below 5 kHz) with 5 Hz syllabic amplitude modulation,
/// plus a seeded broadband noise generator.
struct TestSignal {
    sample_index: usize,
    phase: f32,
    lcg: u32,
}

impl TestSignal {
    const VOICE_PEAK: f32 = 0.25;

    fn new(seed: u32) -> Self {
        Self {
            sample_index: 0,
            phase: 0.0,
            lcg: seed,
        }
    }

    fn noise_sample(&mut self) -> f32 {
        self.lcg = self.lcg.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        ((self.lcg >> 8) as f32 / (1u32 << 24) as f32) * 2.0 - 1.0
    }

    fn voiced_sample(&mut self) -> f32 {
        use std::f32::consts::TAU;
        let t = self.sample_index as f32 / SAMPLE_RATE as f32;
        let f0 = 140.0 + 20.0 * (TAU * 2.5 * t).sin();
        self.phase = (self.phase + TAU * f0 / SAMPLE_RATE as f32) % TAU;
        let mut voice = 0.0f32;
        let mut k = 1usize;
        while (k as f32) * f0 < 5_000.0 {
            voice += (k as f32 * self.phase).sin() / k as f32;
            k += 1;
        }
        let envelope = 0.6 + 0.4 * (TAU * 5.0 * t).sin();
        // The 1/k series peaks near pi/2 (sawtooth); normalize to VOICE_PEAK.
        voice * envelope * Self::VOICE_PEAK / std::f32::consts::FRAC_PI_2
    }

    /// Fill one hop with `voice_gain * voice + noise_gain * noise`. Time keeps
    /// advancing through silent hops so windows stay phase-aligned to the AM.
    fn fill(&mut self, frame: &mut [f32; HOP_SIZE], voice_gain: f32, noise_gain: f32) {
        for sample in frame.iter_mut() {
            let voice = self.voiced_sample();
            let noise = self.noise_sample();
            *sample = voice_gain * voice + noise_gain * noise;
            self.sample_index += 1;
        }
    }
}

fn frame_energy(frame: &[f32]) -> f64 {
    frame.iter().map(|&s| f64::from(s) * f64::from(s)).sum()
}

fn frame_peak(frame: &[f32]) -> f32 {
    frame.iter().fold(0.0f32, |peak, &s| peak.max(s.abs()))
}

#[test]
fn quiet_50_dbfs_sine_is_not_gated_to_silence() {
    let Some(model_path) = require_afdf_model(LOW_LATENCY_AFDF) else {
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
            if let Err(err) = crate::vad::SileroVAD::new(16_000, 0.5) {
                let msg = err.to_string();
                assert!(
                    !msg.contains(crate::ort_init::ORT_TELEMETRY_INIT_ERROR),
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

    if require_afdf_model(LOW_LATENCY_AFDF).is_none() {
        return;
    }

    for order in ["df_then_vad", "vad_then_df"] {
        // Fresh process per order so each owns the first ORT environment commit.
        // nosemgrep: rust.lang.security.current-exe.current-exe
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "--nocapture",
                "deepfilter_ort::tests::deepfilter_ort_and_silero_vad_share_init_in_either_order",
            ])
            .env(ORDER_ENV, order)
            .output()
            .expect("spawn ORT init order child");
        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            output.status.success() && stdout.contains("1 passed"),
            "order={order} failed:\nstdout: {stdout}\nstderr: {stderr}"
        );
    }
}

/// Noise floor under the synthetic voice (-60 dBFS peak), so the input is
/// never digitally clean.
const VOICE_NOISE_FLOOR: f32 = 0.001;

fn load_real_engine(
    file_name: &str,
    precision: &str,
    variant: &str,
) -> Option<super::DeepFilterOrt> {
    let path = require_afdf_model(file_name)?;
    let engine = super::DeepFilterOrt::from_file(&path)
        .unwrap_or_else(|err| panic!("{file_name} must load: {err}"));
    assert_eq!(engine.precision(), precision, "{file_name} precision");
    assert_eq!(engine.variant(), variant, "{file_name} variant");
    Some(engine)
}

fn process_checked(
    engine: &mut super::DeepFilterOrt,
    label: &str,
    frame: usize,
    input: &[f32; HOP_SIZE],
    output: &mut [f32; HOP_SIZE],
) -> f32 {
    let lsnr = engine
        .process_frame(input, output)
        .unwrap_or_else(|err| panic!("{label}: process_frame failed on frame {frame}: {err}"));
    assert!(
        lsnr.is_finite(),
        "{label}: non-finite lsnr on frame {frame}"
    );
    assert!(
        output.iter().all(|s| s.is_finite()),
        "{label}: non-finite output on frame {frame}"
    );
    lsnr
}

fn assert_post_silence_reentry_is_stable(file_name: &str, precision: &str, variant: &str) {
    // Lead-in spans 1.2 s so DeepFilterNet3's norm_alpha = 0.99 running-mean
    // feature normalizer (tau ~= 100 frames = 1.0 s) converges before silence.
    const VOICED_FRAMES: usize = 120;
    const SILENCE_FRAMES: usize = 80;
    const RETURN_FRAMES: usize = 40;
    /// One full 5 Hz syllabic AM period at 10 ms hops.
    const STEADY_FRAMES: usize = 20;
    const ONSET_FRAMES: usize = 10;

    let Some(mut engine) = load_real_engine(file_name, precision, variant) else {
        return;
    };
    let mut signal = TestSignal::new(0x5EED_0001);
    let mut input = [0.0f32; HOP_SIZE];
    let mut output = [0.0f32; HOP_SIZE];

    // 1. Voiced lead-in.
    let (mut pre_in, mut pre_out) = (0.0f64, 0.0f64);
    let mut steady_peak = 0.0f32;
    for frame in 0..VOICED_FRAMES {
        signal.fill(&mut input, 1.0, VOICE_NOISE_FLOOR);
        process_checked(&mut engine, file_name, frame, &input, &mut output);
        if frame >= VOICED_FRAMES - STEADY_FRAMES {
            pre_in += frame_energy(&input);
            pre_out += frame_energy(&output);
            steady_peak = steady_peak.max(frame_peak(&output));
        }
    }

    // 2. Long digital silence, well past SILENCE_SKIP_FRAMES.
    for frame in 0..SILENCE_FRAMES {
        signal.fill(&mut input, 0.0, 0.0);
        let lsnr = process_checked(
            &mut engine,
            file_name,
            VOICED_FRAMES + frame,
            &input,
            &mut output,
        );
        if frame >= SILENCE_SKIP_FRAMES {
            assert!(
                engine.skip_counter > SILENCE_SKIP_FRAMES,
                "{file_name}: silence skip must be active on silent frame {frame}"
            );
            assert!(
                output.iter().all(|&s| s == 0.0),
                "{file_name}: skipped silent frame {frame} must output digital silence"
            );
            assert_eq!(lsnr, engine.min_db_thresh);
        }
    }
    assert_eq!(engine.skip_counter, SILENCE_FRAMES);

    // 3. Sudden return of the same voice; keep the inputs for a cold-start reference.
    let mut return_inputs = Vec::with_capacity(RETURN_FRAMES);
    let (mut post_in, mut post_out) = (0.0f64, 0.0f64);
    let mut reentry_peak = 0.0f32;
    let mut input_peak = 0.0f32;
    for frame in 0..RETURN_FRAMES {
        signal.fill(&mut input, 1.0, VOICE_NOISE_FLOOR);
        return_inputs.push(input);
        input_peak = input_peak.max(frame_peak(&input));
        let global = VOICED_FRAMES + SILENCE_FRAMES + frame;
        process_checked(&mut engine, file_name, global, &input, &mut output);
        assert_eq!(
            engine.skip_counter, 0,
            "{file_name}: skip must release on frame {frame}"
        );
        if frame < ONSET_FRAMES {
            reentry_peak = reentry_peak.max(frame_peak(&output));
        }
        if frame >= RETURN_FRAMES - STEADY_FRAMES {
            post_in += frame_energy(&input);
            post_out += frame_energy(&output);
            steady_peak = steady_peak.max(frame_peak(&output));
        }
    }

    // Mode B (continuous inference through silence): disable silence-skip so
    // the recurrent state keeps advancing on digital zero frames.
    let Some(mut continuous) = load_real_engine(file_name, precision, variant) else {
        return;
    };
    continuous.set_silence_skip_power_floor(0.0);
    let mut cont_signal = TestSignal::new(0x5EED_0001);
    for frame in 0..VOICED_FRAMES {
        cont_signal.fill(&mut input, 1.0, VOICE_NOISE_FLOOR);
        process_checked(&mut continuous, file_name, frame, &input, &mut output);
    }
    for frame in 0..SILENCE_FRAMES {
        cont_signal.fill(&mut input, 0.0, 0.0);
        process_checked(
            &mut continuous,
            file_name,
            VOICED_FRAMES + frame,
            &input,
            &mut output,
        );
        assert_eq!(
            continuous.skip_counter, 0,
            "{file_name}: continuous reference must not silence-skip on frame {frame}"
        );
    }
    let (mut cont_in, mut cont_out) = (0.0f64, 0.0f64);
    let mut cont_onset_peak = 0.0f32;
    for (frame, ret_input) in return_inputs.iter().enumerate() {
        process_checked(
            &mut continuous,
            file_name,
            VOICED_FRAMES + SILENCE_FRAMES + frame,
            ret_input,
            &mut output,
        );
        if frame < ONSET_FRAMES {
            cont_onset_peak = cont_onset_peak.max(frame_peak(&output));
        }
        if frame >= RETURN_FRAMES - STEADY_FRAMES {
            cont_in += frame_energy(ret_input);
            cont_out += frame_energy(&output);
        }
    }

    // Mode C (paused with recurrent state reset before resuming): a fresh
    // engine fed only the return segment.
    let Some(mut cold) = load_real_engine(file_name, precision, variant) else {
        return;
    };
    let (mut cold_in, mut cold_out) = (0.0f64, 0.0f64);
    let mut cold_onset_peak = 0.0f32;
    for (frame, cold_input) in return_inputs.iter().enumerate() {
        process_checked(&mut cold, file_name, frame, cold_input, &mut output);
        if frame < ONSET_FRAMES {
            cold_onset_peak = cold_onset_peak.max(frame_peak(&output));
        }
        if frame >= RETURN_FRAMES - STEADY_FRAMES {
            cold_in += frame_energy(cold_input);
            cold_out += frame_energy(&output);
        }
    }

    let pre_gain_db = 10.0 * (pre_out / pre_in).log10();
    let post_gain_db = 10.0 * (post_out / post_in).log10();
    let cont_gain_db = 10.0 * (cont_out / cont_in).log10();
    let cold_gain_db = 10.0 * (cold_out / cold_in).log10();
    eprintln!(
        "{file_name}: 3-way silence re-entry: pre={pre_gain_db:.2} dB \
         paused_frozen={post_gain_db:.2} dB (onset={reentry_peak:.4}) \
         continuous={cont_gain_db:.2} dB (onset={cont_onset_peak:.4}) \
         paused_reset={cold_gain_db:.2} dB (onset={cold_onset_peak:.4}) \
         steady_peak={steady_peak:.4} input_peak={input_peak:.4}"
    );

    assert!(
        pre_out > 0.0 && post_out > 0.0 && cont_out > 0.0 && cold_out > 0.0,
        "{file_name}: voice must not be muted in any re-entry mode"
    );
    // Freezing state during digital silence must neither collapse/mute below
    // pre-silence gain nor amplify the signal, and must settle close to a
    // clean-reset re-entry without an onset spike exceeding the input peak.
    assert!(
        post_gain_db >= pre_gain_db - 3.0 && post_gain_db <= 3.0,
        "{file_name}: voice gain after silence re-entry ({post_gain_db:.2} dB) must stay \
         >= pre-silence - 3 dB ({:.2} dB) and <= +3 dB",
        pre_gain_db - 3.0
    );
    assert!(
        (post_gain_db - cold_gain_db).abs() <= 4.0,
        "{file_name}: paused-frozen re-entry gain ({post_gain_db:.2} dB) diverged > 4 dB from \
         paused-reset reference ({cold_gain_db:.2} dB)"
    );
    let onset_reference = steady_peak.max(cold_onset_peak).max(cont_onset_peak);
    assert!(
        reentry_peak <= 1.5 * onset_reference,
        "{file_name}: re-entry transient peak {reentry_peak:.4} exceeds 1.5x the steady/cold/cont \
         reference {onset_reference:.4}"
    );
    assert!(
        reentry_peak <= input_peak,
        "{file_name}: re-entry peak {reentry_peak:.4} exceeds input peak {input_peak:.4}"
    );
    assert!(
        cont_onset_peak <= 2.0 * input_peak && cold_onset_peak <= 2.0 * input_peak,
        "{file_name}: reference onset peaks must stay bounded (cont={cont_onset_peak:.4}, cold={cold_onset_peak:.4})"
    );
}

#[test]
fn real_models_recover_cleanly_after_silence_skip() {
    for (file_name, precision, variant) in REAL_AFDF_MODELS {
        assert_post_silence_reentry_is_stable(file_name, precision, variant);
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Segment {
    Voiced,
    Noise,
    Mixed,
    Quiet,
    Silence,
}

impl Segment {
    /// (voice gain, noise gain). Uniform noise at 0.05 peak is about -31 dBFS RMS.
    fn gains(self) -> (f32, f32) {
        match self {
            Segment::Voiced => (1.0, VOICE_NOISE_FLOOR),
            Segment::Noise => (0.0, 0.05),
            Segment::Mixed => (1.0, 0.05),
            Segment::Quiet => (0.01, VOICE_NOISE_FLOOR * 0.1),
            Segment::Silence => (0.0, 0.0),
        }
    }
}

#[derive(Default, Clone, Copy)]
struct SegmentStats {
    input_energy: f64,
    output_energy: f64,
    lsnr_sum: f64,
    frames: usize,
}

fn assert_multi_second_streaming_is_stable(file_name: &str, precision: &str, variant: &str) {
    use Segment::{Mixed, Noise, Quiet, Silence, Voiced};
    const SEGMENT_FRAMES: usize = 25;
    /// Frames at the start of every segment excluded from steady-state stats.
    const SETTLE_FRAMES: usize = 5;
    const WARMUP_FRAMES: usize = 10;
    const SCHEDULE: [Segment; 12] = [
        Voiced, Noise, Mixed, Quiet, Silence, Voiced, Noise, Silence, Quiet, Mixed, Noise, Voiced,
    ];
    const TOTAL_FRAMES: usize = SEGMENT_FRAMES * SCHEDULE.len();

    let Some(mut engine) = load_real_engine(file_name, precision, variant) else {
        return;
    };
    let mut signal = TestSignal::new(0xD1F7_0002);
    let mut inputs = Vec::with_capacity(TOTAL_FRAMES);
    for segment in SCHEDULE {
        let (voice_gain, noise_gain) = segment.gains();
        for _ in 0..SEGMENT_FRAMES {
            let mut frame = [0.0f32; HOP_SIZE];
            signal.fill(&mut frame, voice_gain, noise_gain);
            inputs.push(frame);
        }
    }
    let input_peak = inputs.iter().fold(0.0f32, |p, f| p.max(frame_peak(f)));

    let mut output = [0.0f32; HOP_SIZE];
    let mut outputs = Vec::with_capacity(TOTAL_FRAMES);
    let mut stats = [SegmentStats::default(); SCHEDULE.len()];
    let mut inference_times = Vec::with_capacity(TOTAL_FRAMES);
    let mut output_peak = 0.0f32;
    for (frame, input) in inputs.iter().enumerate() {
        let segment_index = frame / SEGMENT_FRAMES;
        let in_segment = frame % SEGMENT_FRAMES;
        let segment = SCHEDULE[segment_index];
        let started = std::time::Instant::now();
        let lsnr = process_checked(&mut engine, file_name, frame, input, &mut output);
        let elapsed = started.elapsed();
        let skipped = engine.skip_counter > SILENCE_SKIP_FRAMES;
        if !skipped && frame >= WARMUP_FRAMES {
            inference_times.push(elapsed.as_secs_f64());
        }
        assert!(
            (-15.5..=35.5).contains(&lsnr),
            "{file_name}: lsnr {lsnr} outside the model's [-15, 35] dB range on frame {frame}"
        );
        if segment == Silence && in_segment >= SILENCE_SKIP_FRAMES {
            assert!(
                skipped,
                "{file_name}: silence skip must engage on frame {frame}"
            );
            assert!(output.iter().all(|&s| s == 0.0));
        }
        output_peak = output_peak.max(frame_peak(&output));
        if in_segment >= SETTLE_FRAMES {
            let entry = &mut stats[segment_index];
            entry.input_energy += frame_energy(input);
            entry.output_energy += frame_energy(&output);
            entry.lsnr_sum += f64::from(lsnr);
            entry.frames += 1;
        }
        outputs.push(output);
    }

    let gain_db = |s: &SegmentStats| 10.0 * (s.output_energy / s.input_energy).log10();
    let mean_lsnr = |kind: Segment| {
        let (sum, n) = SCHEDULE
            .iter()
            .zip(stats.iter())
            .filter(|(seg, _)| **seg == kind)
            .fold((0.0, 0usize), |(sum, n), (_, s)| {
                (sum + s.lsnr_sum, n + s.frames)
            });
        sum / n as f64
    };
    for (segment, s) in SCHEDULE.iter().zip(stats.iter()) {
        if *segment != Silence {
            eprintln!(
                "{file_name}: {segment:?} gain={:.2} dB mean_lsnr={:.2}",
                gain_db(s),
                s.lsnr_sum / s.frames as f64
            );
        }
    }

    // Bounded output: never louder than twice the loudest input sample.
    assert!(
        output_peak <= 2.0 * input_peak,
        "{file_name}: output peak {output_peak:.4} exceeds 2x input peak {input_peak:.4}"
    );
    // Stage behaviour: broadband noise is attenuated, never amplified.
    for (segment, s) in SCHEDULE.iter().zip(stats.iter()) {
        if *segment == Noise {
            assert!(
                gain_db(s) <= 0.0,
                "{file_name}: noise-only segment gain {:.2} dB must not amplify",
                gain_db(s)
            );
        }
    }
    assert!(
        mean_lsnr(Voiced) > mean_lsnr(Noise),
        "{file_name}: voiced segments must score a higher lsnr than noise-only segments"
    );
    // No state degradation/collapse across the 3-second mixed stream: after
    // the cold-start normalizer (tau ~= 1.0 s) warms up, later voiced segments
    // must not collapse below earlier ones and must stay non-explosive.
    let first_voiced = gain_db(&stats[0]);
    let mid_voiced = gain_db(&stats[5]);
    let last_voiced = gain_db(&stats[SCHEDULE.len() - 1]);
    assert!(
        last_voiced >= first_voiced - 3.0 && last_voiced <= 3.0,
        "{file_name}: voiced gain out of steady bounds (first={first_voiced:.2} dB, \
         mid={mid_voiced:.2} dB, last={last_voiced:.2} dB)"
    );

    // reset() must restore the exact initial state: a replay reproduces the run.
    engine.reset();
    let mut max_replay_diff = 0.0f32;
    for (frame, (input, expected)) in inputs.iter().zip(outputs.iter()).enumerate() {
        process_checked(&mut engine, file_name, frame, input, &mut output);
        for (&a, &b) in output.iter().zip(expected.iter()) {
            max_replay_diff = max_replay_diff.max((a - b).abs());
        }
    }
    eprintln!("{file_name}: max_replay_diff={max_replay_diff:e}");
    assert!(
        max_replay_diff <= 1e-4,
        "{file_name}: replay after reset() diverged by {max_replay_diff:e}"
    );

    // Real-time factor sanity check on inference frames (median is robust to
    // scheduler preemption on shared CI runners).
    inference_times.sort_by(f64::total_cmp);
    let median = inference_times[inference_times.len() / 2];
    let hop_seconds = HOP_SIZE as f64 / SAMPLE_RATE as f64;
    let median_rtf = median / hop_seconds;
    eprintln!(
        "{file_name}: median frame {:.3} ms, median RTF {median_rtf:.3} over {} frames",
        median * 1e3,
        inference_times.len()
    );
    // Generous regression bounds so variable shared CI runners never flake while
    // catastrophic slowdowns still fail; exact median ms/RTF is logged above.
    let max_median_rtf = if cfg!(debug_assertions) { 10.0 } else { 2.0 };
    assert!(
        median_rtf < max_median_rtf,
        "{file_name}: median RTF {median_rtf:.3} must stay below {max_median_rtf}"
    );
}

#[test]
fn real_models_stream_multi_second_mixed_content_stably() {
    for (file_name, precision, variant) in REAL_AFDF_MODELS {
        assert_multi_second_streaming_is_stable(file_name, precision, variant);
    }
}

fn synthetic_voice_hold_specs() -> (
    Vec<super::StateSpec>,
    Vec<super::StateSpec>,
    Vec<super::StateSpec>,
) {
    (
        vec![super::StateSpec {
            input_name: "enc_s0_in".to_string(),
            output_name: "enc_s0_out".to_string(),
            shape: vec![1, 2, 4],
        }],
        vec![super::StateSpec {
            input_name: "erb_s0_in".to_string(),
            output_name: "erb_s0_out".to_string(),
            shape: vec![1, 4],
        }],
        vec![super::StateSpec {
            input_name: "df_s0_in".to_string(),
            output_name: "df_s0_out".to_string(),
            shape: vec![2, 1, 4],
        }],
    )
}

fn fill_state_group(states: &mut [ndarray::ArrayD<f32>], value: f32) {
    for (idx, state) in states.iter_mut().enumerate() {
        for (elem_idx, elem) in state.iter_mut().enumerate() {
            *elem = value + idx as f32 * 0.1 + elem_idx as f32 * 0.01;
        }
    }
}

#[test]
fn voice_hold_state_disabled_is_a_no_op_and_preserves_state() {
    let (enc_specs, erb_specs, df_specs) = synthetic_voice_hold_specs();
    let mut vh = super::VoiceHoldState::new(&enc_specs, &erb_specs, &df_specs);
    assert!(!vh.is_enabled());
    assert!(!vh.has_snapshot());
    assert_eq!(vh.restore_count(), 0);

    let mut enc = super::alloc_states(&enc_specs);
    let mut erb = super::alloc_states(&erb_specs);
    let mut df = super::alloc_states(&df_specs);
    fill_state_group(&mut enc, 1.0);
    fill_state_group(&mut erb, 2.0);
    fill_state_group(&mut df, 3.0);

    for _ in 0..50 {
        assert_eq!(vh.observe_frame(true), super::VoiceHoldAction::None);
    }
    for _ in 0..500 {
        assert_eq!(vh.observe_frame(false), super::VoiceHoldAction::None);
    }
    assert!(!vh.has_snapshot());
    assert!(!vh.restore_into(&mut enc, &mut erb, &mut df));
    assert_eq!(vh.restore_count(), 0);
}

#[test]
fn voice_hold_state_snapshots_after_15_active_and_restores_every_200_silent_frames() {
    let (enc_specs, erb_specs, df_specs) = synthetic_voice_hold_specs();
    let mut vh = super::VoiceHoldState::new(&enc_specs, &erb_specs, &df_specs);
    vh.set_enabled(true);

    let mut enc = super::alloc_states(&enc_specs);
    let mut erb = super::alloc_states(&erb_specs);
    let mut df = super::alloc_states(&df_specs);

    // Silence before any snapshot never restores.
    for _ in 0..super::VOICE_HOLD_RESTORE_INTERVAL_FRAMES * 2 {
        assert_eq!(vh.observe_frame(false), super::VoiceHoldAction::None);
    }
    assert!(!vh.has_snapshot());
    assert_eq!(vh.restore_count(), 0);

    // 14 consecutive active frames do not trigger a snapshot yet; the 15th does.
    for _ in 0..(super::VOICE_HOLD_SNAPSHOT_FRAMES - 1) {
        assert_eq!(vh.observe_frame(true), super::VoiceHoldAction::None);
    }
    assert_eq!(vh.observe_frame(true), super::VoiceHoldAction::Snapshot);
    fill_state_group(&mut enc, 10.0);
    fill_state_group(&mut erb, 20.0);
    fill_state_group(&mut df, 30.0);
    let expected_enc = enc.clone();
    let expected_erb = erb.clone();
    let expected_df = df.clone();
    assert!(vh.snapshot_from(&enc, &erb, &df));
    assert!(vh.has_snapshot());

    // Simulate drift onto background TV during a long pause.
    fill_state_group(&mut enc, -9.0);
    fill_state_group(&mut erb, -8.0);
    fill_state_group(&mut df, -7.0);

    for _ in 0..(super::VOICE_HOLD_RESTORE_INTERVAL_FRAMES - 1) {
        assert_eq!(vh.observe_frame(false), super::VoiceHoldAction::None);
    }
    assert_eq!(vh.observe_frame(false), super::VoiceHoldAction::Restore);
    assert!(vh.restore_into(&mut enc, &mut erb, &mut df));
    assert_eq!(enc, expected_enc);
    assert_eq!(erb, expected_erb);
    assert_eq!(df, expected_df);
    assert_eq!(vh.restore_count(), 1);

    // Second consecutive 200-frame silence interval triggers a second restore.
    fill_state_group(&mut enc, 99.0);
    for _ in 0..(super::VOICE_HOLD_RESTORE_INTERVAL_FRAMES - 1) {
        assert_eq!(vh.observe_frame(false), super::VoiceHoldAction::None);
    }
    assert_eq!(vh.observe_frame(false), super::VoiceHoldAction::Restore);
    assert!(vh.restore_into(&mut enc, &mut erb, &mut df));
    assert_eq!(enc, expected_enc);
    assert_eq!(vh.restore_count(), 2);

    // Speech resume resets the silence counter without immediately overwriting
    // the clean snapshot on a brief burst (< 15 frames).
    for _ in 0..50 {
        assert_eq!(vh.observe_frame(false), super::VoiceHoldAction::None);
    }
    assert_eq!(vh.observe_frame(true), super::VoiceHoldAction::None);
    for _ in 0..(super::VOICE_HOLD_RESTORE_INTERVAL_FRAMES - 1) {
        assert_eq!(vh.observe_frame(false), super::VoiceHoldAction::None);
    }
    assert_eq!(vh.observe_frame(false), super::VoiceHoldAction::Restore);
}

#[test]
fn voice_hold_state_clear_snapshot_resets_snapshot_and_counters() {
    let (enc_specs, erb_specs, df_specs) = synthetic_voice_hold_specs();
    let mut vh = super::VoiceHoldState::new(&enc_specs, &erb_specs, &df_specs);
    vh.set_enabled(true);

    let mut enc = super::alloc_states(&enc_specs);
    let mut erb = super::alloc_states(&erb_specs);
    let mut df = super::alloc_states(&df_specs);
    fill_state_group(&mut enc, 5.0);
    fill_state_group(&mut erb, 6.0);
    fill_state_group(&mut df, 7.0);

    for _ in 0..super::VOICE_HOLD_SNAPSHOT_FRAMES {
        let _ = vh.observe_frame(true);
    }
    assert!(vh.snapshot_from(&enc, &erb, &df));
    assert!(vh.has_snapshot());

    vh.clear_snapshot();
    assert!(!vh.has_snapshot());
    assert!(vh.is_enabled());
    assert!(!vh.restore_into(&mut enc, &mut erb, &mut df));
    for _ in 0..super::VOICE_HOLD_RESTORE_INTERVAL_FRAMES * 2 {
        assert_eq!(vh.observe_frame(false), super::VoiceHoldAction::None);
    }
}

#[test]
fn voice_hold_state_snapshot_and_restore_do_not_allocate() {
    let (enc_specs, erb_specs, df_specs) = synthetic_voice_hold_specs();
    let mut vh = super::VoiceHoldState::new(&enc_specs, &erb_specs, &df_specs);
    vh.set_enabled(true);

    let mut enc = super::alloc_states(&enc_specs);
    let mut erb = super::alloc_states(&erb_specs);
    let mut df = super::alloc_states(&df_specs);
    fill_state_group(&mut enc, 1.5);
    fill_state_group(&mut erb, 2.5);
    fill_state_group(&mut df, 3.5);

    crate::test_alloc::assert_no_allocations("voice hold snapshot/restore", || {
        for _ in 0..super::VOICE_HOLD_SNAPSHOT_FRAMES {
            let _ = vh.observe_frame(true);
        }
        assert!(vh.snapshot_from(&enc, &erb, &df));
        for _ in 0..super::VOICE_HOLD_RESTORE_INTERVAL_FRAMES {
            if vh.observe_frame(false) == super::VoiceHoldAction::Restore {
                assert!(vh.restore_into(&mut enc, &mut erb, &mut df));
            }
        }
        vh.clear_snapshot();
    });
}

#[test]
fn deepfilter_ort_voice_hold_disabled_is_bit_exact_and_reset_clears_snapshot() {
    let Some(model_path) = require_afdf_model(LOW_LATENCY_AFDF) else {
        return;
    };
    let mut baseline =
        super::DeepFilterOrt::from_file(&model_path).expect("DeepFilterNet3_ll_ort.afdf must load");
    let mut candidate =
        super::DeepFilterOrt::from_file(&model_path).expect("DeepFilterNet3_ll_ort.afdf must load");
    assert!(!candidate.voice_hold_enabled());
    assert_eq!(candidate.voice_hold_restore_count(), 0);

    let mut signal = TestSignal::new(0xC0DE_1234);
    let mut input = [0.0f32; HOP_SIZE];
    let mut out_a = [0.0f32; HOP_SIZE];
    let mut out_b = [0.0f32; HOP_SIZE];
    for frame in 0..30 {
        signal.fill(&mut input, 1.0, VOICE_NOISE_FLOOR);
        let lsnr_a = baseline
            .process_frame(&input, &mut out_a)
            .expect("baseline process_frame");
        let lsnr_b = candidate
            .process_frame_with_speech(&input, &mut out_b, Some(false))
            .expect("candidate process_frame_with_speech");
        assert_eq!(
            lsnr_a.to_bits(),
            lsnr_b.to_bits(),
            "lsnr mismatch frame {frame}"
        );
        for (i, (&a, &b)) in out_a.iter().zip(out_b.iter()).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "sample mismatch frame {frame} idx {i}"
            );
        }
    }

    // Enabling Voice Hold snapshots after 15 active frames and reset() clears it.
    candidate.set_voice_hold_enabled(true);
    assert!(candidate.voice_hold_enabled());
    for _ in 0..super::VOICE_HOLD_SNAPSHOT_FRAMES {
        signal.fill(&mut input, 1.0, VOICE_NOISE_FLOOR);
        candidate
            .process_frame_with_speech(&input, &mut out_b, Some(true))
            .expect("voice hold active frame");
    }
    assert!(candidate.voice_hold.has_snapshot());
    candidate.reset();
    assert!(!candidate.voice_hold.has_snapshot());
    assert!(candidate.voice_hold_enabled());
}
