//! The numeric ranges and the defaults of the processing settings.
//!
//! The live setters clamp to these constants, and
//! Python reads the same table through [`processing_ranges`] to validate saved
//! presets and to bound the controls, so a range exists in one place. The live
//! controls and the offline parsers start from the defaults below, and
//! [`processing_defaults`] publishes them for Python's parity test.

use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::dsp::noise_suppressor::{NoiseModel, NOISE_MODEL_IDS};

pub(crate) const GATE_THRESHOLD_MIN_DB: f64 = -80.0;
pub(crate) const GATE_THRESHOLD_MAX_DB: f64 = -10.0;
pub(crate) const GATE_RANGE_MIN_DB: f64 = 6.0;
pub(crate) const GATE_RANGE_MAX_DB: f64 = 36.0;
pub(crate) const GATE_ATTACK_MIN_MS: f64 = 0.1;
pub(crate) const GATE_ATTACK_MAX_MS: f64 = 100.0;
pub(crate) const GATE_RELEASE_MIN_MS: f64 = 10.0;
pub(crate) const GATE_RELEASE_MAX_MS: f64 = 1000.0;
/// The wire values of `GateMode`: 0 threshold only, 1 VAD assisted, 2 VAD only.
pub(crate) const GATE_MODE_MIN: f64 = 0.0;
pub(crate) const GATE_MODE_MAX: f64 = 2.0;
pub(crate) const VAD_THRESHOLD_MIN: f64 = 0.3;
pub(crate) const VAD_THRESHOLD_MAX: f64 = 0.7;
pub(crate) const VAD_HOLD_MIN_MS: f64 = 0.0;
pub(crate) const VAD_HOLD_MAX_MS: f64 = 500.0;
pub(crate) const VAD_PRE_GAIN_MIN: f64 = 1.0;
pub(crate) const VAD_PRE_GAIN_MAX: f64 = 10.0;
pub(crate) const GATE_MARGIN_MIN_DB: f64 = 0.0;
pub(crate) const GATE_MARGIN_MAX_DB: f64 = 20.0;
pub(crate) const RNNOISE_STRENGTH_MIN: f64 = 0.0;
pub(crate) const RNNOISE_STRENGTH_MAX: f64 = 1.0;
pub(crate) const DEEPFILTER_ATTENUATION_LIMIT_MIN_DB: f64 = 6.0;
pub(crate) const DEEPFILTER_ATTENUATION_LIMIT_MAX_DB: f64 = 30.0;
pub(crate) const DEEPFILTER_ATTENUATION_LIMIT_DEFAULT_DB: f64 = 30.0;
pub(crate) const DEESSER_AUTO_AMOUNT_MIN: f64 = 0.0;
pub(crate) const DEESSER_AUTO_AMOUNT_MAX: f64 = 1.0;
pub(crate) const DEESSER_LOW_CUT_MIN_HZ: f64 = 2000.0;
pub(crate) const DEESSER_LOW_CUT_MAX_HZ: f64 = 12000.0;
pub(crate) const DEESSER_HIGH_CUT_MIN_HZ: f64 = 2200.0;
pub(crate) const DEESSER_HIGH_CUT_MAX_HZ: f64 = 16000.0;
pub(crate) const DEESSER_THRESHOLD_MIN_DB: f64 = -60.0;
pub(crate) const DEESSER_THRESHOLD_MAX_DB: f64 = -6.0;
pub(crate) const DEESSER_RATIO_MIN: f64 = 1.0;
pub(crate) const DEESSER_RATIO_MAX: f64 = 20.0;
pub(crate) const DEESSER_ATTACK_MIN_MS: f64 = 0.1;
pub(crate) const DEESSER_ATTACK_MAX_MS: f64 = 50.0;
pub(crate) const DEESSER_RELEASE_MIN_MS: f64 = 5.0;
pub(crate) const DEESSER_RELEASE_MAX_MS: f64 = 500.0;
pub(crate) const DEESSER_MAX_REDUCTION_MIN_DB: f64 = 0.0;
pub(crate) const DEESSER_MAX_REDUCTION_MAX_DB: f64 = 24.0;
pub(crate) const COMPRESSOR_THRESHOLD_MIN_DB: f64 = -60.0;
pub(crate) const COMPRESSOR_THRESHOLD_MAX_DB: f64 = 0.0;
pub(crate) const COMPRESSOR_RATIO_MIN: f64 = 1.0;
pub(crate) const COMPRESSOR_RATIO_MAX: f64 = 20.0;
pub(crate) const COMPRESSOR_ATTACK_MIN_MS: f64 = 0.1;
pub(crate) const COMPRESSOR_ATTACK_MAX_MS: f64 = 100.0;
pub(crate) const COMPRESSOR_RELEASE_MIN_MS: f64 = 10.0;
pub(crate) const COMPRESSOR_RELEASE_MAX_MS: f64 = 1000.0;
pub(crate) const COMPRESSOR_BASE_RELEASE_MIN_MS: f64 = 20.0;
pub(crate) const COMPRESSOR_BASE_RELEASE_MAX_MS: f64 = 200.0;
pub(crate) const COMPRESSOR_MAKEUP_MIN_DB: f64 = 0.0;
pub(crate) const COMPRESSOR_MAKEUP_MAX_DB: f64 = 24.0;
pub(crate) const COMPRESSOR_TARGET_LUFS_MIN: f64 = -24.0;
pub(crate) const COMPRESSOR_TARGET_LUFS_MAX: f64 = -12.0;
pub(crate) const WARMTH_DRIVE_MIN_DB: f64 = 0.0;
pub(crate) const WARMTH_DRIVE_MAX_DB: f64 = 18.0;
pub(crate) const WARMTH_CHARACTER_MIN: f64 = 0.0;
pub(crate) const WARMTH_CHARACTER_MAX: f64 = 1.0;
pub(crate) const WARMTH_MIX_MIN: f64 = 0.0;
pub(crate) const WARMTH_MIX_MAX: f64 = 1.0;
pub(crate) const LIMITER_CEILING_MIN_DB: f64 = -12.0;
pub(crate) const LIMITER_CEILING_MAX_DB: f64 = 0.0;
pub(crate) const LIMITER_RELEASE_MIN_MS: f64 = 10.0;
pub(crate) const LIMITER_RELEASE_MAX_MS: f64 = 500.0;

pub(crate) const GATE_ENABLED_DEFAULT: bool = true;
pub(crate) const GATE_THRESHOLD_DEFAULT_DB: f64 = -40.0;
pub(crate) const GATE_RANGE_DEFAULT_DB: f64 = 36.0;
pub(crate) const GATE_ATTACK_DEFAULT_MS: f64 = 10.0;
pub(crate) const GATE_RELEASE_DEFAULT_MS: f64 = 100.0;
/// The wire value of `GateMode::ThresholdOnly`.
pub(crate) const GATE_MODE_DEFAULT: u8 = 0;
pub(crate) const VAD_THRESHOLD_DEFAULT: f64 = 0.48;
pub(crate) const VAD_HOLD_DEFAULT_MS: f64 = 200.0;
pub(crate) const VAD_PRE_GAIN_DEFAULT: f64 = 1.0;
pub(crate) const GATE_AUTO_THRESHOLD_DEFAULT: bool = true;
pub(crate) const GATE_MARGIN_DEFAULT_DB: f64 = 10.0;
pub(crate) const EQ_ENABLED_DEFAULT: bool = true;
pub(crate) const RNNOISE_ENABLED_DEFAULT: bool = true;
pub(crate) const RNNOISE_STRENGTH_DEFAULT: f64 = 1.0;
pub(crate) const NOISE_MODEL_DEFAULT: NoiseModel = NoiseModel::RNNoise;
pub(crate) const DEESSER_ENABLED_DEFAULT: bool = false;
pub(crate) const DEESSER_AUTO_ENABLED_DEFAULT: bool = true;
pub(crate) const DEESSER_AUTO_AMOUNT_DEFAULT: f64 = 0.5;
pub(crate) const DEESSER_LOW_CUT_DEFAULT_HZ: f64 = 4000.0;
pub(crate) const DEESSER_HIGH_CUT_DEFAULT_HZ: f64 = 11_000.0;
pub(crate) const DEESSER_THRESHOLD_DEFAULT_DB: f64 = -28.0;
pub(crate) const DEESSER_RATIO_DEFAULT: f64 = 4.0;
pub(crate) const DEESSER_ATTACK_DEFAULT_MS: f64 = 2.0;
pub(crate) const DEESSER_RELEASE_DEFAULT_MS: f64 = 80.0;
pub(crate) const DEESSER_MAX_REDUCTION_DEFAULT_DB: f64 = 6.0;
pub(crate) const COMPRESSOR_ENABLED_DEFAULT: bool = true;
pub(crate) const COMPRESSOR_THRESHOLD_DEFAULT_DB: f64 = -20.0;
pub(crate) const COMPRESSOR_RATIO_DEFAULT: f64 = 4.0;
pub(crate) const COMPRESSOR_ATTACK_DEFAULT_MS: f64 = 10.0;
/// The manual release. The live control holds it as its release, since
/// adaptive release starts off.
pub(crate) const COMPRESSOR_RELEASE_DEFAULT_MS: f64 = 200.0;
pub(crate) const COMPRESSOR_MAKEUP_DEFAULT_DB: f64 = 0.0;
pub(crate) const COMPRESSOR_ADAPTIVE_RELEASE_DEFAULT: bool = false;
/// The adaptive release's base, used only while adaptive release is on.
pub(crate) const COMPRESSOR_BASE_RELEASE_DEFAULT_MS: f64 = 50.0;
pub(crate) const COMPRESSOR_AUTO_MAKEUP_DEFAULT: bool = false;
pub(crate) const COMPRESSOR_TARGET_LUFS_DEFAULT: f64 = -18.0;
pub(crate) const COMPRESSOR_SIDECHAIN_HIGHPASS_DEFAULT: bool = true;
/// Not a preset setting: the live control and the offline parsers start from it.
pub(crate) const COMPRESSOR_NOISE_REFERENCE_RELIABILITY_DEFAULT: f64 = 0.0;
pub(crate) const WARMTH_ENABLED_DEFAULT: bool = false;
pub(crate) const WARMTH_DRIVE_DEFAULT_DB: f64 = 6.0;
pub(crate) const WARMTH_CHARACTER_DEFAULT: f64 = 0.35;
pub(crate) const WARMTH_MIX_DEFAULT: f64 = 0.50;
pub(crate) const LIMITER_ENABLED_DEFAULT: bool = true;
pub(crate) const LIMITER_CEILING_DEFAULT_DB: f64 = -0.5;
pub(crate) const LIMITER_RELEASE_DEFAULT_MS: f64 = 50.0;
pub(crate) const LIMITER_CAREFUL_OUTPUT_DEFAULT: bool = true;

/// Canonical DSP constants outside the persisted preset range/default tables.
/// Kept separate from `PROCESSING_RANGES` / `PROCESSING_DEFAULTS` so Python's
/// exact-key parity tests remain untouched.
pub(crate) const DEESSER_MIN_BANDWIDTH_HZ: f64 = 200.0;
pub(crate) const INPUT_PREFILTER_HZ: f64 = 80.0;
pub(crate) const CAREFUL_OUTPUT_CEILING_DB: f64 = -1.5;

pub(crate) const EQ_NUM_BANDS: usize = 10;
pub(crate) const EQ_GAIN_MIN_DB: f64 = -12.0;
pub(crate) const EQ_GAIN_MAX_DB: f64 = 12.0;
pub(crate) const EQ_Q_MIN: f64 = 0.1;
pub(crate) const EQ_Q_MAX: f64 = 10.0;
pub(crate) const EQ_FREQ_MIN_HZ: f64 = 20.0;
pub(crate) const EQ_FREQ_MAX_HZ: f64 = 20_000.0;
pub(crate) const EQ_DEFAULT_Q: f64 = 1.41;
pub(crate) const EQ_DEFAULT_FREQUENCIES: [f64; EQ_NUM_BANDS] = [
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
pub(crate) const EQ_SUPPORTED_PASS_SLOPES_DB_PER_OCTAVE: [u8; 4] = [12, 24, 36, 48];
pub(crate) const EQ_DYNAMIC_ENABLED_DEFAULT: bool = false;
pub(crate) const EQ_DYNAMIC_THRESHOLD_MIN_DB: f64 = -60.0;
pub(crate) const EQ_DYNAMIC_THRESHOLD_MAX_DB: f64 = 0.0;
pub(crate) const EQ_DYNAMIC_THRESHOLD_DEFAULT_DB: f64 = -24.0;
pub(crate) const EQ_DYNAMIC_RANGE_MIN_DB: f64 = -18.0;
pub(crate) const EQ_DYNAMIC_RANGE_MAX_DB: f64 = 18.0;
pub(crate) const EQ_DYNAMIC_RANGE_DEFAULT_DB: f64 = 0.0;
pub(crate) const EQ_DYNAMIC_ATTACK_MIN_MS: f64 = 1.0;
pub(crate) const EQ_DYNAMIC_ATTACK_MAX_MS: f64 = 100.0;
pub(crate) const EQ_DYNAMIC_ATTACK_DEFAULT_MS: f64 = 15.0;
pub(crate) const EQ_DYNAMIC_RELEASE_MIN_MS: f64 = 10.0;
pub(crate) const EQ_DYNAMIC_RELEASE_MAX_MS: f64 = 500.0;
pub(crate) const EQ_DYNAMIC_RELEASE_DEFAULT_MS: f64 = 120.0;

/// Nominal algorithmic latency of each noise suppression model at 48 kHz,
/// derived from the model implementations.
#[cfg_attr(not(feature = "deepfilter"), allow(dead_code))]
pub(crate) fn noise_model_nominal_latency_samples(model: NoiseModel) -> usize {
    match model {
        NoiseModel::RNNoise => crate::dsp::rnnoise::RNNOISE_FRAME_SIZE,
        #[cfg(feature = "deepfilter")]
        NoiseModel::DeepFilterNetLL => {
            crate::dsp::deepfilter_ffi::DeepFilterModel::LowLatency.latency_samples()
        }
        #[cfg(feature = "deepfilter")]
        NoiseModel::DeepFilterNet => {
            crate::dsp::deepfilter_ffi::DeepFilterModel::Standard.latency_samples()
        }
    }
}

/// Live nominal latency of each noise suppression model at 48 kHz, matching
/// the initial value returned by `reported_latency_samples()`.
pub(crate) fn noise_model_live_latency_samples(model: NoiseModel) -> usize {
    match model {
        NoiseModel::RNNoise => crate::dsp::rnnoise::RNNOISE_FRAME_SIZE,
        #[cfg(feature = "deepfilter")]
        NoiseModel::DeepFilterNetLL | NoiseModel::DeepFilterNet => {
            noise_model_nominal_latency_samples(model)
                + crate::dsp::deepfilter_ffi::WORKER_TRANSIT_SAMPLES
        }
    }
}

/// One section's settings as `(name, min, max)`, named as in a saved preset.
type SectionRanges = &'static [(&'static str, f64, f64)];

const PROCESSING_RANGES: &[(&str, SectionRanges)] = &[
    (
        "gate",
        &[
            ("threshold_db", GATE_THRESHOLD_MIN_DB, GATE_THRESHOLD_MAX_DB),
            ("range_db", GATE_RANGE_MIN_DB, GATE_RANGE_MAX_DB),
            ("attack_ms", GATE_ATTACK_MIN_MS, GATE_ATTACK_MAX_MS),
            ("release_ms", GATE_RELEASE_MIN_MS, GATE_RELEASE_MAX_MS),
            ("gate_mode", GATE_MODE_MIN, GATE_MODE_MAX),
            ("vad_threshold", VAD_THRESHOLD_MIN, VAD_THRESHOLD_MAX),
            ("vad_hold_time_ms", VAD_HOLD_MIN_MS, VAD_HOLD_MAX_MS),
            ("vad_pre_gain", VAD_PRE_GAIN_MIN, VAD_PRE_GAIN_MAX),
            ("gate_margin_db", GATE_MARGIN_MIN_DB, GATE_MARGIN_MAX_DB),
        ],
    ),
    (
        "rnnoise",
        &[
            ("strength", RNNOISE_STRENGTH_MIN, RNNOISE_STRENGTH_MAX),
            (
                "attenuation_limit_db",
                DEEPFILTER_ATTENUATION_LIMIT_MIN_DB,
                DEEPFILTER_ATTENUATION_LIMIT_MAX_DB,
            ),
        ],
    ),
    (
        "deesser",
        &[
            (
                "auto_amount",
                DEESSER_AUTO_AMOUNT_MIN,
                DEESSER_AUTO_AMOUNT_MAX,
            ),
            ("low_cut_hz", DEESSER_LOW_CUT_MIN_HZ, DEESSER_LOW_CUT_MAX_HZ),
            (
                "high_cut_hz",
                DEESSER_HIGH_CUT_MIN_HZ,
                DEESSER_HIGH_CUT_MAX_HZ,
            ),
            (
                "threshold_db",
                DEESSER_THRESHOLD_MIN_DB,
                DEESSER_THRESHOLD_MAX_DB,
            ),
            ("ratio", DEESSER_RATIO_MIN, DEESSER_RATIO_MAX),
            ("attack_ms", DEESSER_ATTACK_MIN_MS, DEESSER_ATTACK_MAX_MS),
            ("release_ms", DEESSER_RELEASE_MIN_MS, DEESSER_RELEASE_MAX_MS),
            (
                "max_reduction_db",
                DEESSER_MAX_REDUCTION_MIN_DB,
                DEESSER_MAX_REDUCTION_MAX_DB,
            ),
        ],
    ),
    (
        "compressor",
        &[
            (
                "threshold_db",
                COMPRESSOR_THRESHOLD_MIN_DB,
                COMPRESSOR_THRESHOLD_MAX_DB,
            ),
            ("ratio", COMPRESSOR_RATIO_MIN, COMPRESSOR_RATIO_MAX),
            (
                "attack_ms",
                COMPRESSOR_ATTACK_MIN_MS,
                COMPRESSOR_ATTACK_MAX_MS,
            ),
            (
                "release_ms",
                COMPRESSOR_RELEASE_MIN_MS,
                COMPRESSOR_RELEASE_MAX_MS,
            ),
            (
                "makeup_gain_db",
                COMPRESSOR_MAKEUP_MIN_DB,
                COMPRESSOR_MAKEUP_MAX_DB,
            ),
            (
                "base_release_ms",
                COMPRESSOR_BASE_RELEASE_MIN_MS,
                COMPRESSOR_BASE_RELEASE_MAX_MS,
            ),
            (
                "target_lufs",
                COMPRESSOR_TARGET_LUFS_MIN,
                COMPRESSOR_TARGET_LUFS_MAX,
            ),
        ],
    ),
    (
        "warmth",
        &[
            ("drive_db", WARMTH_DRIVE_MIN_DB, WARMTH_DRIVE_MAX_DB),
            ("character", WARMTH_CHARACTER_MIN, WARMTH_CHARACTER_MAX),
            ("mix", WARMTH_MIX_MIN, WARMTH_MIX_MAX),
        ],
    ),
    (
        "limiter",
        &[
            ("ceiling_db", LIMITER_CEILING_MIN_DB, LIMITER_CEILING_MAX_DB),
            ("release_ms", LIMITER_RELEASE_MIN_MS, LIMITER_RELEASE_MAX_MS),
        ],
    ),
];

#[derive(Clone, Copy)]
enum DefaultValue {
    Bool(bool),
    Number(f64),
    /// A gate mode's wire value, published as an integer.
    GateMode(u8),
    Model(NoiseModel),
}

/// One section's defaults as `(name, value)`, named as in a saved preset.
type SectionDefaults = &'static [(&'static str, DefaultValue)];

const PROCESSING_DEFAULTS: &[(&str, SectionDefaults)] = &[
    (
        "gate",
        &[
            ("enabled", DefaultValue::Bool(GATE_ENABLED_DEFAULT)),
            (
                "threshold_db",
                DefaultValue::Number(GATE_THRESHOLD_DEFAULT_DB),
            ),
            ("range_db", DefaultValue::Number(GATE_RANGE_DEFAULT_DB)),
            ("attack_ms", DefaultValue::Number(GATE_ATTACK_DEFAULT_MS)),
            ("release_ms", DefaultValue::Number(GATE_RELEASE_DEFAULT_MS)),
            ("gate_mode", DefaultValue::GateMode(GATE_MODE_DEFAULT)),
            ("vad_threshold", DefaultValue::Number(VAD_THRESHOLD_DEFAULT)),
            (
                "vad_hold_time_ms",
                DefaultValue::Number(VAD_HOLD_DEFAULT_MS),
            ),
            ("vad_pre_gain", DefaultValue::Number(VAD_PRE_GAIN_DEFAULT)),
            (
                "auto_threshold_enabled",
                DefaultValue::Bool(GATE_AUTO_THRESHOLD_DEFAULT),
            ),
            (
                "gate_margin_db",
                DefaultValue::Number(GATE_MARGIN_DEFAULT_DB),
            ),
        ],
    ),
    ("eq", &[("enabled", DefaultValue::Bool(EQ_ENABLED_DEFAULT))]),
    (
        "rnnoise",
        &[
            ("enabled", DefaultValue::Bool(RNNOISE_ENABLED_DEFAULT)),
            ("strength", DefaultValue::Number(RNNOISE_STRENGTH_DEFAULT)),
            ("model", DefaultValue::Model(NOISE_MODEL_DEFAULT)),
            (
                "attenuation_limit_db",
                DefaultValue::Number(DEEPFILTER_ATTENUATION_LIMIT_DEFAULT_DB),
            ),
        ],
    ),
    (
        "deesser",
        &[
            ("enabled", DefaultValue::Bool(DEESSER_ENABLED_DEFAULT)),
            (
                "auto_enabled",
                DefaultValue::Bool(DEESSER_AUTO_ENABLED_DEFAULT),
            ),
            (
                "auto_amount",
                DefaultValue::Number(DEESSER_AUTO_AMOUNT_DEFAULT),
            ),
            (
                "low_cut_hz",
                DefaultValue::Number(DEESSER_LOW_CUT_DEFAULT_HZ),
            ),
            (
                "high_cut_hz",
                DefaultValue::Number(DEESSER_HIGH_CUT_DEFAULT_HZ),
            ),
            (
                "threshold_db",
                DefaultValue::Number(DEESSER_THRESHOLD_DEFAULT_DB),
            ),
            ("ratio", DefaultValue::Number(DEESSER_RATIO_DEFAULT)),
            ("attack_ms", DefaultValue::Number(DEESSER_ATTACK_DEFAULT_MS)),
            (
                "release_ms",
                DefaultValue::Number(DEESSER_RELEASE_DEFAULT_MS),
            ),
            (
                "max_reduction_db",
                DefaultValue::Number(DEESSER_MAX_REDUCTION_DEFAULT_DB),
            ),
        ],
    ),
    (
        "compressor",
        &[
            ("enabled", DefaultValue::Bool(COMPRESSOR_ENABLED_DEFAULT)),
            (
                "threshold_db",
                DefaultValue::Number(COMPRESSOR_THRESHOLD_DEFAULT_DB),
            ),
            ("ratio", DefaultValue::Number(COMPRESSOR_RATIO_DEFAULT)),
            (
                "attack_ms",
                DefaultValue::Number(COMPRESSOR_ATTACK_DEFAULT_MS),
            ),
            (
                "release_ms",
                DefaultValue::Number(COMPRESSOR_RELEASE_DEFAULT_MS),
            ),
            (
                "makeup_gain_db",
                DefaultValue::Number(COMPRESSOR_MAKEUP_DEFAULT_DB),
            ),
            (
                "adaptive_release",
                DefaultValue::Bool(COMPRESSOR_ADAPTIVE_RELEASE_DEFAULT),
            ),
            (
                "base_release_ms",
                DefaultValue::Number(COMPRESSOR_BASE_RELEASE_DEFAULT_MS),
            ),
            (
                "auto_makeup_enabled",
                DefaultValue::Bool(COMPRESSOR_AUTO_MAKEUP_DEFAULT),
            ),
            (
                "target_lufs",
                DefaultValue::Number(COMPRESSOR_TARGET_LUFS_DEFAULT),
            ),
            (
                "sidechain_highpass_enabled",
                DefaultValue::Bool(COMPRESSOR_SIDECHAIN_HIGHPASS_DEFAULT),
            ),
        ],
    ),
    (
        "warmth",
        &[
            ("enabled", DefaultValue::Bool(WARMTH_ENABLED_DEFAULT)),
            ("drive_db", DefaultValue::Number(WARMTH_DRIVE_DEFAULT_DB)),
            ("character", DefaultValue::Number(WARMTH_CHARACTER_DEFAULT)),
            ("mix", DefaultValue::Number(WARMTH_MIX_DEFAULT)),
        ],
    ),
    (
        "limiter",
        &[
            ("enabled", DefaultValue::Bool(LIMITER_ENABLED_DEFAULT)),
            (
                "ceiling_db",
                DefaultValue::Number(LIMITER_CEILING_DEFAULT_DB),
            ),
            (
                "release_ms",
                DefaultValue::Number(LIMITER_RELEASE_DEFAULT_MS),
            ),
            (
                "careful_output_enabled",
                DefaultValue::Bool(LIMITER_CAREFUL_OUTPUT_DEFAULT),
            ),
        ],
    ),
];

/// `{section: {setting: (min, max)}}` for every numeric processing setting.
#[pyfunction]
pub(crate) fn processing_ranges(py: Python<'_>) -> PyResult<Bound<'_, PyDict>> {
    let sections = PyDict::new(py);
    for &(section, ranges) in PROCESSING_RANGES {
        let settings = PyDict::new(py);
        for &(name, min, max) in ranges {
            settings.set_item(name, (min, max))?;
        }
        sections.set_item(section, settings)?;
    }
    Ok(sections)
}

/// `{section: {setting: default}}` for every persisted stage setting outside
/// the EQ bands, which carry their own per-band defaults.
#[pyfunction]
pub(crate) fn processing_defaults(py: Python<'_>) -> PyResult<Bound<'_, PyDict>> {
    let sections = PyDict::new(py);
    for &(section, defaults) in PROCESSING_DEFAULTS {
        let settings = PyDict::new(py);
        for &(name, value) in defaults {
            match value {
                DefaultValue::Bool(value) => settings.set_item(name, value)?,
                DefaultValue::Number(value) => settings.set_item(name, value)?,
                DefaultValue::GateMode(value) => settings.set_item(name, value)?,
                DefaultValue::Model(model) => settings.set_item(name, model.id())?,
            }
        }
        sections.set_item(section, settings)?;
    }
    Ok(sections)
}

/// Canonical DSP constants outside the persisted preset range/default tables.
#[pyfunction]
pub fn processing_constants(py: Python<'_>) -> PyResult<Py<PyDict>> {
    let constants = PyDict::new(py);
    constants.set_item("deesser_min_bandwidth_hz", DEESSER_MIN_BANDWIDTH_HZ)?;
    constants.set_item("prefilter_hz", INPUT_PREFILTER_HZ)?;
    constants.set_item("careful_output_ceiling_db", CAREFUL_OUTPUT_CEILING_DB)?;

    let latencies = PyDict::new(py);
    latencies.set_item(
        NoiseModel::RNNoise.id(),
        noise_model_live_latency_samples(NoiseModel::RNNoise) as f64 / 48.0,
    )?;
    #[cfg(feature = "deepfilter")]
    {
        latencies.set_item(
            NoiseModel::DeepFilterNetLL.id(),
            noise_model_live_latency_samples(NoiseModel::DeepFilterNetLL) as f64 / 48.0,
        )?;
        latencies.set_item(
            NoiseModel::DeepFilterNet.id(),
            noise_model_live_latency_samples(NoiseModel::DeepFilterNet) as f64 / 48.0,
        )?;
    }
    constants.set_item("suppressor_latencies_ms", latencies)?;

    let eq = PyDict::new(py);
    eq.set_item("band_count", EQ_NUM_BANDS)?;
    eq.set_item("frequency_hz", (EQ_FREQ_MIN_HZ, EQ_FREQ_MAX_HZ))?;
    eq.set_item("gain_db", (EQ_GAIN_MIN_DB, EQ_GAIN_MAX_DB))?;
    eq.set_item("q", (EQ_Q_MIN, EQ_Q_MAX))?;
    eq.set_item("default_q", EQ_DEFAULT_Q)?;
    eq.set_item("default_frequencies", EQ_DEFAULT_FREQUENCIES.to_vec())?;
    eq.set_item(
        "supported_pass_slopes_db_per_octave",
        EQ_SUPPORTED_PASS_SLOPES_DB_PER_OCTAVE
            .iter()
            .map(|&v| u32::from(v))
            .collect::<Vec<u32>>(),
    )?;
    eq.set_item(
        "dynamic_threshold_db",
        (EQ_DYNAMIC_THRESHOLD_MIN_DB, EQ_DYNAMIC_THRESHOLD_MAX_DB),
    )?;
    eq.set_item(
        "dynamic_range_db",
        (EQ_DYNAMIC_RANGE_MIN_DB, EQ_DYNAMIC_RANGE_MAX_DB),
    )?;
    eq.set_item(
        "dynamic_attack_ms",
        (EQ_DYNAMIC_ATTACK_MIN_MS, EQ_DYNAMIC_ATTACK_MAX_MS),
    )?;
    eq.set_item(
        "dynamic_release_ms",
        (EQ_DYNAMIC_RELEASE_MIN_MS, EQ_DYNAMIC_RELEASE_MAX_MS),
    )?;
    let dynamic_defaults = PyDict::new(py);
    dynamic_defaults.set_item("enabled", EQ_DYNAMIC_ENABLED_DEFAULT)?;
    dynamic_defaults.set_item("threshold_db", EQ_DYNAMIC_THRESHOLD_DEFAULT_DB)?;
    dynamic_defaults.set_item("range_db", EQ_DYNAMIC_RANGE_DEFAULT_DB)?;
    dynamic_defaults.set_item("attack_ms", EQ_DYNAMIC_ATTACK_DEFAULT_MS)?;
    dynamic_defaults.set_item("release_ms", EQ_DYNAMIC_RELEASE_DEFAULT_MS)?;
    eq.set_item("dynamic_defaults", dynamic_defaults)?;
    constants.set_item("eq", eq)?;

    Ok(constants.unbind())
}

/// The noise model ids a saved preset may name, in the order the UI lists them.
#[pyfunction]
pub(crate) fn noise_model_ids() -> Vec<&'static str> {
    NOISE_MODEL_IDS.to_vec()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(feature = "vad")]
    fn range(section: &str, name: &str) -> (f64, f64) {
        PROCESSING_RANGES
            .iter()
            .find(|(candidate, _)| *candidate == section)
            .and_then(|(_, ranges)| ranges.iter().find(|(candidate, ..)| *candidate == name))
            .map(|&(_, min, max)| (min, max))
            .unwrap_or_else(|| panic!("no range for {section}.{name}"))
    }

    #[test]
    fn every_range_is_finite_and_ordered() {
        for (section, ranges) in PROCESSING_RANGES {
            for (name, min, max) in *ranges {
                assert!(min.is_finite() && max.is_finite(), "{section}.{name}");
                assert!(min < max, "{section}.{name}");
            }
        }
    }

    #[test]
    fn setting_names_are_unique_within_a_section() {
        for (section, ranges) in PROCESSING_RANGES {
            let mut names: Vec<_> = ranges.iter().map(|(name, ..)| *name).collect();
            names.sort_unstable();
            names.dedup();
            assert_eq!(names.len(), ranges.len(), "{section}");
        }
    }

    fn default(section: &str, name: &str) -> DefaultValue {
        PROCESSING_DEFAULTS
            .iter()
            .find(|(candidate, _)| *candidate == section)
            .and_then(|(_, defaults)| defaults.iter().find(|(candidate, _)| *candidate == name))
            .map(|&(_, value)| value)
            .unwrap_or_else(|| panic!("no default for {section}.{name}"))
    }

    #[test]
    fn every_ranged_setting_has_a_default_inside_its_range() {
        for (section, ranges) in PROCESSING_RANGES {
            for &(name, min, max) in *ranges {
                let value = match default(section, name) {
                    DefaultValue::Number(value) => value,
                    DefaultValue::GateMode(value) => f64::from(value),
                    DefaultValue::Bool(_) | DefaultValue::Model(_) => {
                        panic!("{section}.{name} is ranged but its default is not a number")
                    }
                };
                assert!((min..=max).contains(&value), "{section}.{name}");
            }
        }
    }

    #[test]
    fn default_names_are_unique_within_a_section() {
        let mut sections: Vec<_> = PROCESSING_DEFAULTS
            .iter()
            .map(|(section, _)| *section)
            .collect();
        sections.sort_unstable();
        sections.dedup();
        assert_eq!(sections.len(), PROCESSING_DEFAULTS.len());
        for (section, defaults) in PROCESSING_DEFAULTS {
            let mut names: Vec<_> = defaults.iter().map(|(name, _)| *name).collect();
            names.sort_unstable();
            names.dedup();
            assert_eq!(names.len(), defaults.len(), "{section}");
        }
    }

    #[test]
    fn the_default_noise_model_is_a_listed_id() {
        assert!(NOISE_MODEL_IDS.contains(&NOISE_MODEL_DEFAULT.id()));
    }

    #[test]
    fn the_single_precision_clamps_equal_their_literals() {
        // Values published in single precision must be the rounding of the
        // shipped decimal, or a clamp and the table would disagree.
        assert_eq!(VAD_THRESHOLD_MIN as f32, 0.3_f32);
        assert_eq!(VAD_THRESHOLD_MAX as f32, 0.7_f32);
        assert_eq!(VAD_HOLD_MAX_MS as f32, 500.0_f32);
        assert_eq!(VAD_PRE_GAIN_MAX as f32, 10.0_f32);
        assert_eq!(GATE_MARGIN_MAX_DB as f32, 20.0_f32);
        assert_eq!(RNNOISE_STRENGTH_MAX as f32, 1.0_f32);
        assert_eq!(VAD_HOLD_MIN_MS as f32, 0.0_f32);
        assert_eq!(VAD_PRE_GAIN_MIN as f32, 1.0_f32);
        assert_eq!(GATE_MARGIN_MIN_DB as f32, 0.0_f32);
        assert_eq!(RNNOISE_STRENGTH_MIN as f32, 0.0_f32);
        assert_eq!(VAD_THRESHOLD_DEFAULT as f32, 0.48_f32);
        assert_eq!(VAD_HOLD_DEFAULT_MS as f32, 200.0_f32);
        assert_eq!(VAD_PRE_GAIN_DEFAULT as f32, 1.0_f32);
        assert_eq!(GATE_MARGIN_DEFAULT_DB as f32, 10.0_f32);
    }

    #[cfg(feature = "vad")]
    #[test]
    fn the_gate_mode_range_is_the_modes_that_exist() {
        use crate::dsp::vad::GateMode;

        let (min, max) = range("gate", "gate_mode");
        for wire in 0..=u8::MAX {
            let in_range = (min..=max).contains(&f64::from(wire));
            assert_eq!(GateMode::from_u8(wire).is_some(), in_range, "mode {wire}");
        }
    }

    #[cfg(feature = "vad")]
    #[test]
    fn the_default_gate_mode_is_threshold_only() {
        use crate::dsp::vad::GateMode;

        assert_eq!(
            GateMode::from_u8(GATE_MODE_DEFAULT),
            Some(GateMode::ThresholdOnly)
        );
    }

    #[test]
    fn processing_constants_matches_canonical_values() {
        Python::initialize();
        Python::attach(|py| {
            let constants = processing_constants(py).expect("processing_constants");
            let dict = constants.bind(py);
            assert_eq!(
                dict.get_item("deesser_min_bandwidth_hz")
                    .unwrap()
                    .unwrap()
                    .extract::<f64>()
                    .unwrap(),
                DEESSER_MIN_BANDWIDTH_HZ
            );
            assert_eq!(
                dict.get_item("prefilter_hz")
                    .unwrap()
                    .unwrap()
                    .extract::<f64>()
                    .unwrap(),
                INPUT_PREFILTER_HZ
            );
            assert_eq!(
                dict.get_item("careful_output_ceiling_db")
                    .unwrap()
                    .unwrap()
                    .extract::<f64>()
                    .unwrap(),
                CAREFUL_OUTPUT_CEILING_DB
            );

            let latencies_any = dict.get_item("suppressor_latencies_ms").unwrap().unwrap();
            let latencies = latencies_any.cast::<PyDict>().unwrap();
            assert_eq!(
                latencies
                    .get_item(NoiseModel::RNNoise.id())
                    .unwrap()
                    .unwrap()
                    .extract::<f64>()
                    .unwrap(),
                noise_model_live_latency_samples(NoiseModel::RNNoise) as f64 / 48.0
            );
            #[cfg(feature = "deepfilter")]
            {
                assert_eq!(
                    latencies
                        .get_item(NoiseModel::DeepFilterNetLL.id())
                        .unwrap()
                        .unwrap()
                        .extract::<f64>()
                        .unwrap(),
                    noise_model_live_latency_samples(NoiseModel::DeepFilterNetLL) as f64 / 48.0
                );
                assert_eq!(
                    latencies
                        .get_item(NoiseModel::DeepFilterNet.id())
                        .unwrap()
                        .unwrap()
                        .extract::<f64>()
                        .unwrap(),
                    noise_model_live_latency_samples(NoiseModel::DeepFilterNet) as f64 / 48.0
                );
            }

            let eq_any = dict.get_item("eq").unwrap().unwrap();
            let eq = eq_any.cast::<PyDict>().unwrap();
            assert_eq!(
                eq.get_item("band_count")
                    .unwrap()
                    .unwrap()
                    .extract::<usize>()
                    .unwrap(),
                EQ_NUM_BANDS
            );
            assert_eq!(
                eq.get_item("frequency_hz")
                    .unwrap()
                    .unwrap()
                    .extract::<(f64, f64)>()
                    .unwrap(),
                (EQ_FREQ_MIN_HZ, EQ_FREQ_MAX_HZ)
            );
            assert_eq!(
                eq.get_item("gain_db")
                    .unwrap()
                    .unwrap()
                    .extract::<(f64, f64)>()
                    .unwrap(),
                (EQ_GAIN_MIN_DB, EQ_GAIN_MAX_DB)
            );
            assert_eq!(
                eq.get_item("q")
                    .unwrap()
                    .unwrap()
                    .extract::<(f64, f64)>()
                    .unwrap(),
                (EQ_Q_MIN, EQ_Q_MAX)
            );
            assert_eq!(
                eq.get_item("default_q")
                    .unwrap()
                    .unwrap()
                    .extract::<f64>()
                    .unwrap(),
                EQ_DEFAULT_Q
            );
            assert_eq!(
                eq.get_item("default_frequencies")
                    .unwrap()
                    .unwrap()
                    .extract::<Vec<f64>>()
                    .unwrap(),
                EQ_DEFAULT_FREQUENCIES.to_vec()
            );
            assert_eq!(
                eq.get_item("supported_pass_slopes_db_per_octave")
                    .unwrap()
                    .unwrap()
                    .extract::<Vec<u32>>()
                    .unwrap(),
                EQ_SUPPORTED_PASS_SLOPES_DB_PER_OCTAVE
                    .iter()
                    .map(|&v| u32::from(v))
                    .collect::<Vec<u32>>()
            );
            assert_eq!(
                eq.get_item("dynamic_threshold_db")
                    .unwrap()
                    .unwrap()
                    .extract::<(f64, f64)>()
                    .unwrap(),
                (EQ_DYNAMIC_THRESHOLD_MIN_DB, EQ_DYNAMIC_THRESHOLD_MAX_DB)
            );
            assert_eq!(
                eq.get_item("dynamic_range_db")
                    .unwrap()
                    .unwrap()
                    .extract::<(f64, f64)>()
                    .unwrap(),
                (EQ_DYNAMIC_RANGE_MIN_DB, EQ_DYNAMIC_RANGE_MAX_DB)
            );
            assert_eq!(
                eq.get_item("dynamic_attack_ms")
                    .unwrap()
                    .unwrap()
                    .extract::<(f64, f64)>()
                    .unwrap(),
                (EQ_DYNAMIC_ATTACK_MIN_MS, EQ_DYNAMIC_ATTACK_MAX_MS)
            );
            assert_eq!(
                eq.get_item("dynamic_release_ms")
                    .unwrap()
                    .unwrap()
                    .extract::<(f64, f64)>()
                    .unwrap(),
                (EQ_DYNAMIC_RELEASE_MIN_MS, EQ_DYNAMIC_RELEASE_MAX_MS)
            );
            let dyn_defaults_any = eq.get_item("dynamic_defaults").unwrap().unwrap();
            let dyn_defaults = dyn_defaults_any.cast::<PyDict>().unwrap();
            assert_eq!(
                dyn_defaults
                    .get_item("enabled")
                    .unwrap()
                    .unwrap()
                    .extract::<bool>()
                    .unwrap(),
                EQ_DYNAMIC_ENABLED_DEFAULT
            );
            assert_eq!(
                dyn_defaults
                    .get_item("threshold_db")
                    .unwrap()
                    .unwrap()
                    .extract::<f64>()
                    .unwrap(),
                EQ_DYNAMIC_THRESHOLD_DEFAULT_DB
            );
            assert_eq!(
                dyn_defaults
                    .get_item("range_db")
                    .unwrap()
                    .unwrap()
                    .extract::<f64>()
                    .unwrap(),
                EQ_DYNAMIC_RANGE_DEFAULT_DB
            );
            assert_eq!(
                dyn_defaults
                    .get_item("attack_ms")
                    .unwrap()
                    .unwrap()
                    .extract::<f64>()
                    .unwrap(),
                EQ_DYNAMIC_ATTACK_DEFAULT_MS
            );
            assert_eq!(
                dyn_defaults
                    .get_item("release_ms")
                    .unwrap()
                    .unwrap()
                    .extract::<f64>()
                    .unwrap(),
                EQ_DYNAMIC_RELEASE_DEFAULT_MS
            );
        });
    }
}
