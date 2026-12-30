//! Pure-Rust numeric ranges and defaults of the processing settings.
//!
//! `rust-core/src/config_ranges.rs` re-exports these constants and publishes
//! them to Python for preset validation and UI parity tests.

use crate::noise_suppressor::NoiseModel;

pub const GATE_THRESHOLD_MIN_DB: f64 = -80.0;
pub const GATE_THRESHOLD_MAX_DB: f64 = -10.0;
pub const GATE_RANGE_MIN_DB: f64 = 6.0;
pub const GATE_RANGE_MAX_DB: f64 = 36.0;
pub const GATE_ATTACK_MIN_MS: f64 = 0.1;
pub const GATE_ATTACK_MAX_MS: f64 = 100.0;
pub const GATE_RELEASE_MIN_MS: f64 = 10.0;
pub const GATE_RELEASE_MAX_MS: f64 = 1000.0;
/// The wire values of `GateMode`: 0 threshold only, 1 VAD assisted, 2 VAD only.
pub const GATE_MODE_MIN: f64 = 0.0;
pub const GATE_MODE_MAX: f64 = 2.0;
pub const VAD_THRESHOLD_MIN: f64 = 0.3;
pub const VAD_THRESHOLD_MAX: f64 = 0.7;
pub const VAD_HOLD_MIN_MS: f64 = 0.0;
pub const VAD_HOLD_MAX_MS: f64 = 500.0;
pub const VAD_PRE_GAIN_MIN: f64 = 1.0;
pub const VAD_PRE_GAIN_MAX: f64 = 10.0;
pub const GATE_MARGIN_MIN_DB: f64 = 0.0;
pub const GATE_MARGIN_MAX_DB: f64 = 20.0;
pub const RNNOISE_STRENGTH_MIN: f64 = 0.0;
pub const RNNOISE_STRENGTH_MAX: f64 = 1.0;
pub const DEEPFILTER_ATTENUATION_LIMIT_MIN_DB: f64 = 6.0;
pub const DEEPFILTER_ATTENUATION_LIMIT_MAX_DB: f64 = 30.0;
pub const DEEPFILTER_ATTENUATION_LIMIT_DEFAULT_DB: f64 = 30.0;
pub const DEESSER_AUTO_AMOUNT_MIN: f64 = 0.0;
pub const DEESSER_AUTO_AMOUNT_MAX: f64 = 1.0;
pub const DEESSER_LOW_CUT_MIN_HZ: f64 = 2000.0;
pub const DEESSER_LOW_CUT_MAX_HZ: f64 = 12000.0;
pub const DEESSER_HIGH_CUT_MIN_HZ: f64 = 2200.0;
pub const DEESSER_HIGH_CUT_MAX_HZ: f64 = 16000.0;
pub const DEESSER_THRESHOLD_MIN_DB: f64 = -60.0;
pub const DEESSER_THRESHOLD_MAX_DB: f64 = -6.0;
pub const DEESSER_RATIO_MIN: f64 = 1.0;
pub const DEESSER_RATIO_MAX: f64 = 20.0;
pub const DEESSER_ATTACK_MIN_MS: f64 = 0.1;
pub const DEESSER_ATTACK_MAX_MS: f64 = 50.0;
pub const DEESSER_RELEASE_MIN_MS: f64 = 5.0;
pub const DEESSER_RELEASE_MAX_MS: f64 = 500.0;
pub const DEESSER_MAX_REDUCTION_MIN_DB: f64 = 0.0;
pub const DEESSER_MAX_REDUCTION_MAX_DB: f64 = 24.0;
pub const COMPRESSOR_THRESHOLD_MIN_DB: f64 = -60.0;
pub const COMPRESSOR_THRESHOLD_MAX_DB: f64 = 0.0;
pub const COMPRESSOR_RATIO_MIN: f64 = 1.0;
pub const COMPRESSOR_RATIO_MAX: f64 = 20.0;
pub const COMPRESSOR_ATTACK_MIN_MS: f64 = 0.1;
pub const COMPRESSOR_ATTACK_MAX_MS: f64 = 100.0;
pub const COMPRESSOR_RELEASE_MIN_MS: f64 = 10.0;
pub const COMPRESSOR_RELEASE_MAX_MS: f64 = 1000.0;
pub const COMPRESSOR_BASE_RELEASE_MIN_MS: f64 = 20.0;
pub const COMPRESSOR_BASE_RELEASE_MAX_MS: f64 = 200.0;
pub const COMPRESSOR_MAKEUP_MIN_DB: f64 = 0.0;
pub const COMPRESSOR_MAKEUP_MAX_DB: f64 = 24.0;
pub const COMPRESSOR_TARGET_LUFS_MIN: f64 = -24.0;
pub const COMPRESSOR_TARGET_LUFS_MAX: f64 = -12.0;
pub const WARMTH_DRIVE_MIN_DB: f64 = 0.0;
pub const WARMTH_DRIVE_MAX_DB: f64 = 18.0;
pub const WARMTH_CHARACTER_MIN: f64 = 0.0;
pub const WARMTH_CHARACTER_MAX: f64 = 1.0;
pub const WARMTH_MIX_MIN: f64 = 0.0;
pub const WARMTH_MIX_MAX: f64 = 1.0;
pub const LIMITER_CEILING_MIN_DB: f64 = -12.0;
pub const LIMITER_CEILING_MAX_DB: f64 = 0.0;
pub const LIMITER_RELEASE_MIN_MS: f64 = 10.0;
pub const LIMITER_RELEASE_MAX_MS: f64 = 500.0;

pub const GATE_ENABLED_DEFAULT: bool = true;
pub const GATE_THRESHOLD_DEFAULT_DB: f64 = -40.0;
pub const GATE_RANGE_DEFAULT_DB: f64 = 36.0;
pub const GATE_ATTACK_DEFAULT_MS: f64 = 10.0;
pub const GATE_RELEASE_DEFAULT_MS: f64 = 100.0;
/// The wire value of `GateMode::ThresholdOnly`.
pub const GATE_MODE_DEFAULT: u8 = 0;
pub const VAD_THRESHOLD_DEFAULT: f64 = 0.48;
pub const VAD_HOLD_DEFAULT_MS: f64 = 200.0;
pub const VAD_PRE_GAIN_DEFAULT: f64 = 1.0;
pub const GATE_AUTO_THRESHOLD_DEFAULT: bool = true;
pub const GATE_MARGIN_DEFAULT_DB: f64 = 10.0;
pub const EQ_ENABLED_DEFAULT: bool = true;
pub const RNNOISE_ENABLED_DEFAULT: bool = true;
pub const RNNOISE_STRENGTH_DEFAULT: f64 = 1.0;
pub const NOISE_MODEL_DEFAULT: NoiseModel = NoiseModel::RNNoise;
pub const DEESSER_ENABLED_DEFAULT: bool = false;
pub const DEESSER_AUTO_ENABLED_DEFAULT: bool = true;
pub const DEESSER_AUTO_AMOUNT_DEFAULT: f64 = 0.5;
pub const DEESSER_LOW_CUT_DEFAULT_HZ: f64 = 4000.0;
pub const DEESSER_HIGH_CUT_DEFAULT_HZ: f64 = 11_000.0;
pub const DEESSER_THRESHOLD_DEFAULT_DB: f64 = -28.0;
pub const DEESSER_RATIO_DEFAULT: f64 = 4.0;
pub const DEESSER_ATTACK_DEFAULT_MS: f64 = 2.0;
pub const DEESSER_RELEASE_DEFAULT_MS: f64 = 80.0;
pub const DEESSER_MAX_REDUCTION_DEFAULT_DB: f64 = 6.0;
pub const COMPRESSOR_ENABLED_DEFAULT: bool = true;
pub const COMPRESSOR_THRESHOLD_DEFAULT_DB: f64 = -20.0;
pub const COMPRESSOR_RATIO_DEFAULT: f64 = 4.0;
pub const COMPRESSOR_ATTACK_DEFAULT_MS: f64 = 10.0;
/// The manual release. The live control holds it as its release, since
/// adaptive release starts off.
pub const COMPRESSOR_RELEASE_DEFAULT_MS: f64 = 200.0;
pub const COMPRESSOR_MAKEUP_DEFAULT_DB: f64 = 0.0;
pub const COMPRESSOR_ADAPTIVE_RELEASE_DEFAULT: bool = false;
/// The adaptive release's base, used only while adaptive release is on.
pub const COMPRESSOR_BASE_RELEASE_DEFAULT_MS: f64 = 50.0;
pub const COMPRESSOR_AUTO_MAKEUP_DEFAULT: bool = false;
pub const COMPRESSOR_TARGET_LUFS_DEFAULT: f64 = -18.0;
pub const COMPRESSOR_SIDECHAIN_HIGHPASS_DEFAULT: bool = true;
/// Not a preset setting: the live control and the offline parsers start from it.
pub const COMPRESSOR_NOISE_REFERENCE_RELIABILITY_DEFAULT: f64 = 0.0;
pub const WARMTH_ENABLED_DEFAULT: bool = false;
pub const WARMTH_DRIVE_DEFAULT_DB: f64 = 6.0;
pub const WARMTH_CHARACTER_DEFAULT: f64 = 0.35;
pub const WARMTH_MIX_DEFAULT: f64 = 0.50;
pub const LIMITER_ENABLED_DEFAULT: bool = true;
pub const LIMITER_CEILING_DEFAULT_DB: f64 = -0.5;
pub const LIMITER_RELEASE_DEFAULT_MS: f64 = 50.0;
pub const LIMITER_CAREFUL_OUTPUT_DEFAULT: bool = true;

/// Canonical DSP constants outside the persisted preset range/default tables.
pub const DEESSER_MIN_BANDWIDTH_HZ: f64 = 200.0;
pub const INPUT_PREFILTER_HZ: f64 = 80.0;
pub const CAREFUL_OUTPUT_CEILING_DB: f64 = -1.5;

pub const EQ_NUM_BANDS: usize = 10;
pub const EQ_GAIN_MIN_DB: f64 = -12.0;
pub const EQ_GAIN_MAX_DB: f64 = 12.0;
pub const EQ_Q_MIN: f64 = 0.1;
pub const EQ_Q_MAX: f64 = 10.0;
pub const EQ_FREQ_MIN_HZ: f64 = 20.0;
pub const EQ_FREQ_MAX_HZ: f64 = 20_000.0;
pub const EQ_DEFAULT_Q: f64 = 1.41;
pub const EQ_DEFAULT_FREQUENCIES: [f64; EQ_NUM_BANDS] = [
    80.0,    // Band 0: Low shelf
    160.0,   // Band 1: Peaking
    320.0,   // Band 2: Peaking
    640.0,   // Band 3: Peaking
    1280.0,  // Band 4: Peaking
    2500.0,  // Band 5: Peaking
    5000.0,  // Band 6: Peaking
    8000.0,  // Band 7: Peaking
    12000.0, // Band 8: Peaking
    16000.0, // Band 9: High shelf
];
pub const EQ_SUPPORTED_PASS_SLOPES_DB_PER_OCTAVE: [u8; 4] = [12, 24, 36, 48];
pub const EQ_DYNAMIC_ENABLED_DEFAULT: bool = false;
pub const EQ_DYNAMIC_THRESHOLD_MIN_DB: f64 = -60.0;
pub const EQ_DYNAMIC_THRESHOLD_MAX_DB: f64 = 0.0;
pub const EQ_DYNAMIC_THRESHOLD_DEFAULT_DB: f64 = -24.0;
pub const EQ_DYNAMIC_RANGE_MIN_DB: f64 = -18.0;
pub const EQ_DYNAMIC_RANGE_MAX_DB: f64 = 18.0;
pub const EQ_DYNAMIC_RANGE_DEFAULT_DB: f64 = 0.0;
pub const EQ_DYNAMIC_ATTACK_MIN_MS: f64 = 1.0;
pub const EQ_DYNAMIC_ATTACK_MAX_MS: f64 = 100.0;
pub const EQ_DYNAMIC_ATTACK_DEFAULT_MS: f64 = 15.0;
pub const EQ_DYNAMIC_RELEASE_MIN_MS: f64 = 10.0;
pub const EQ_DYNAMIC_RELEASE_MAX_MS: f64 = 500.0;
pub const EQ_DYNAMIC_RELEASE_DEFAULT_MS: f64 = 120.0;

/// Nominal algorithmic latency of each noise suppression model at 48 kHz,
/// derived from the model implementations.
#[cfg_attr(not(feature = "deepfilter"), allow(dead_code))]
pub fn noise_model_nominal_latency_samples(model: NoiseModel) -> usize {
    match model {
        NoiseModel::RNNoise => crate::rnnoise::RNNOISE_FRAME_SIZE,
        #[cfg(feature = "deepfilter")]
        NoiseModel::DeepFilterNetLL => {
            crate::deepfilter_ffi::DeepFilterModel::LowLatency.latency_samples()
        }
        #[cfg(feature = "deepfilter")]
        NoiseModel::DeepFilterNet => {
            crate::deepfilter_ffi::DeepFilterModel::Standard.latency_samples()
        }
    }
}

/// Live nominal latency of each noise suppression model at 48 kHz, matching
/// the initial value returned by `reported_latency_samples()`.
pub fn noise_model_live_latency_samples(model: NoiseModel) -> usize {
    match model {
        NoiseModel::RNNoise => crate::rnnoise::RNNOISE_FRAME_SIZE,
        #[cfg(feature = "deepfilter")]
        NoiseModel::DeepFilterNetLL | NoiseModel::DeepFilterNet => {
            noise_model_nominal_latency_samples(model)
                + crate::deepfilter_ffi::WORKER_TRANSIT_SAMPLES
        }
    }
}
