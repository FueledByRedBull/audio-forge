//! 10-Band Parametric Equalizer
//!
//! Default band layout (each band's filter type, frequency, gain, Q and
//! pass-filter slope can be reconfigured; see `EqBandConfig`):
//! - Band 0: Low shelf (80 Hz)
//! - Bands 1-8: Peaking (160 Hz - 12 kHz)
//! - Band 9: High shelf (16 kHz)

use super::biquad::{coefficient_crossfade_samples, Biquad, BiquadType};
use super::svf::{SvfEvalConstants, SvfParams, SvfSection, UNITY_GAIN_EPS_DB};
use super::util;
use std::f64::consts::{FRAC_1_SQRT_2, PI};

/// Default EQ band frequencies (Hz)
pub const DEFAULT_FREQUENCIES: [f64; 10] = crate::config_ranges::EQ_DEFAULT_FREQUENCIES;

/// Default Q factor for peaking bands (~1 octave bandwidth)
pub const DEFAULT_Q: f64 = crate::config_ranges::EQ_DEFAULT_Q;

/// Number of EQ bands
pub const NUM_BANDS: usize = crate::config_ranges::EQ_NUM_BANDS;

/// Maximum number of second-order sections in one selectable pass filter.
pub const MAX_PASS_SECTIONS: usize = 4;

/// Supported pass-filter slopes. Each biquad contributes 12 dB/octave.
pub const SUPPORTED_PASS_SLOPES_DB_PER_OCTAVE: [u8; 4] =
    crate::config_ranges::EQ_SUPPORTED_PASS_SLOPES_DB_PER_OCTAVE;
pub const EQ_GAIN_MIN_DB: f64 = crate::config_ranges::EQ_GAIN_MIN_DB;
pub const EQ_GAIN_MAX_DB: f64 = crate::config_ranges::EQ_GAIN_MAX_DB;
pub const EQ_Q_MIN: f64 = crate::config_ranges::EQ_Q_MIN;
pub const EQ_Q_MAX: f64 = crate::config_ranges::EQ_Q_MAX;
pub const EQ_FREQ_MIN_HZ: f64 = crate::config_ranges::EQ_FREQ_MIN_HZ;
pub const EQ_NYQUIST_MARGIN_HZ: f64 = 1.0;
pub const EQ_DYNAMIC_THRESHOLD_MIN_DB: f64 = crate::config_ranges::EQ_DYNAMIC_THRESHOLD_MIN_DB;
pub const EQ_DYNAMIC_THRESHOLD_MAX_DB: f64 = crate::config_ranges::EQ_DYNAMIC_THRESHOLD_MAX_DB;
pub const EQ_DYNAMIC_THRESHOLD_DEFAULT_DB: f64 =
    crate::config_ranges::EQ_DYNAMIC_THRESHOLD_DEFAULT_DB;
pub const EQ_DYNAMIC_RANGE_MIN_DB: f64 = crate::config_ranges::EQ_DYNAMIC_RANGE_MIN_DB;
pub const EQ_DYNAMIC_RANGE_MAX_DB: f64 = crate::config_ranges::EQ_DYNAMIC_RANGE_MAX_DB;
pub const EQ_DYNAMIC_RANGE_DEFAULT_DB: f64 = crate::config_ranges::EQ_DYNAMIC_RANGE_DEFAULT_DB;
pub const EQ_DYNAMIC_ATTACK_MIN_MS: f64 = crate::config_ranges::EQ_DYNAMIC_ATTACK_MIN_MS;
pub const EQ_DYNAMIC_ATTACK_MAX_MS: f64 = crate::config_ranges::EQ_DYNAMIC_ATTACK_MAX_MS;
pub const EQ_DYNAMIC_ATTACK_DEFAULT_MS: f64 = crate::config_ranges::EQ_DYNAMIC_ATTACK_DEFAULT_MS;
pub const EQ_DYNAMIC_RELEASE_MIN_MS: f64 = crate::config_ranges::EQ_DYNAMIC_RELEASE_MIN_MS;
pub const EQ_DYNAMIC_RELEASE_MAX_MS: f64 = crate::config_ranges::EQ_DYNAMIC_RELEASE_MAX_MS;
pub const EQ_DYNAMIC_RELEASE_DEFAULT_MS: f64 = crate::config_ranges::EQ_DYNAMIC_RELEASE_DEFAULT_MS;
const DYNAMIC_UPDATE_INTERVAL: u8 = 16;
const DYNAMIC_KNEE_DB: f64 = 6.0;
const DYNAMIC_RANGE_EPS_DB: f64 = 1.0e-4;
const DYNAMIC_EFFECTIVE_GAIN_MIN_DB: f64 = -24.0;
const DYNAMIC_EFFECTIVE_GAIN_MAX_DB: f64 = 24.0;
const DYNAMIC_GAIN_UPDATE_EPS_DB: f64 = 0.01;
const DYNAMIC_ENV_FLOOR_SQ: f64 = 1.0e-30;
const DYNAMIC_LEVEL_FLOOR_SQ: f64 = 1.0e-12;

/// Stable public filter identifiers shared with Python and persisted presets.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum EqFilterType {
    LowShelf = 0,
    Bell = 1,
    HighShelf = 2,
    Notch = 3,
    HighPass = 4,
    LowPass = 5,
}

impl EqFilterType {
    /// Parse a stable public filter identifier.
    pub fn from_id(value: u8) -> Option<Self> {
        match value {
            0 => Some(Self::LowShelf),
            1 => Some(Self::Bell),
            2 => Some(Self::HighShelf),
            3 => Some(Self::Notch),
            4 => Some(Self::HighPass),
            5 => Some(Self::LowPass),
            _ => None,
        }
    }

    /// Parse the persisted schema name.
    pub fn from_name(value: &str) -> Option<Self> {
        match value {
            "low_shelf" => Some(Self::LowShelf),
            "bell" => Some(Self::Bell),
            "high_shelf" => Some(Self::HighShelf),
            "notch" => Some(Self::Notch),
            "high_pass" => Some(Self::HighPass),
            "low_pass" => Some(Self::LowPass),
            _ => None,
        }
    }

    /// Return the persisted schema name.
    pub fn name(self) -> &'static str {
        match self {
            Self::LowShelf => "low_shelf",
            Self::Bell => "bell",
            Self::HighShelf => "high_shelf",
            Self::Notch => "notch",
            Self::HighPass => "high_pass",
            Self::LowPass => "low_pass",
        }
    }

    /// Whether this type is an even-order Butterworth pass filter.
    pub fn is_pass(self) -> bool {
        matches!(self, Self::HighPass | Self::LowPass)
    }

    pub(crate) fn biquad_type(self) -> BiquadType {
        match self {
            Self::LowShelf => BiquadType::LowShelf,
            Self::Bell => BiquadType::Peaking,
            Self::HighShelf => BiquadType::HighShelf,
            Self::Notch => BiquadType::Notch,
            Self::HighPass => BiquadType::HighPass,
            Self::LowPass => BiquadType::LowPass,
        }
    }
}

/// Complete realtime configuration for one EQ band.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EqBandConfig {
    pub filter_type: EqFilterType,
    pub frequency_hz: f64,
    pub gain_db: f64,
    pub q: f64,
    pub slope_db_per_octave: u8,
    pub enabled: bool,
    pub dynamic_enabled: bool,
    pub dynamic_threshold_db: f64,
    pub dynamic_range_db: f64,
    pub dynamic_attack_ms: f64,
    pub dynamic_release_ms: f64,
}

impl EqBandConfig {
    /// Default band configuration preserving the historical 10-band layout.
    pub fn default_for_index(index: usize) -> Self {
        let filter_type = match index {
            0 => EqFilterType::LowShelf,
            9 => EqFilterType::HighShelf,
            _ => EqFilterType::Bell,
        };
        Self {
            filter_type,
            frequency_hz: DEFAULT_FREQUENCIES[index],
            gain_db: 0.0,
            q: DEFAULT_Q,
            slope_db_per_octave: 12,
            enabled: true,
            dynamic_enabled: crate::config_ranges::EQ_DYNAMIC_ENABLED_DEFAULT,
            dynamic_threshold_db: EQ_DYNAMIC_THRESHOLD_DEFAULT_DB,
            dynamic_range_db: EQ_DYNAMIC_RANGE_DEFAULT_DB,
            dynamic_attack_ms: EQ_DYNAMIC_ATTACK_DEFAULT_MS,
            dynamic_release_ms: EQ_DYNAMIC_RELEASE_DEFAULT_MS,
        }
    }

    /// Copy the dynamic EQ parameters from `other` onto `self`.
    pub fn with_dynamic_from(mut self, other: Self) -> Self {
        self.dynamic_enabled = other.dynamic_enabled;
        self.dynamic_threshold_db = other.dynamic_threshold_db;
        self.dynamic_range_db = other.dynamic_range_db;
        self.dynamic_attack_ms = other.dynamic_attack_ms;
        self.dynamic_release_ms = other.dynamic_release_ms;
        self
    }

    /// Validate the complete public runtime contract for one band.
    pub fn validate(self, index: usize, sample_rate: f64) -> Result<(), String> {
        validate_eq_frequency_hz(self.frequency_hz, sample_rate)
            .map_err(|message| format!("Band {index}: {message}"))?;
        validate_eq_gain_db(self.gain_db).map_err(|message| format!("Band {index}: {message}"))?;
        validate_eq_q(self.q).map_err(|message| format!("Band {index}: {message}"))?;
        validate_eq_slope(self.slope_db_per_octave)
            .map_err(|message| format!("Band {index}: {message}"))?;
        validate_eq_dynamic_threshold_db(self.dynamic_threshold_db)
            .map_err(|message| format!("Band {index}: {message}"))?;
        validate_eq_dynamic_range_db(self.dynamic_range_db)
            .map_err(|message| format!("Band {index}: {message}"))?;
        validate_eq_dynamic_attack_ms(self.dynamic_attack_ms)
            .map_err(|message| format!("Band {index}: {message}"))?;
        validate_eq_dynamic_release_ms(self.dynamic_release_ms)
            .map_err(|message| format!("Band {index}: {message}"))
    }
}

pub fn eq_max_frequency_hz(sample_rate: f64) -> Result<f64, String> {
    if !sample_rate.is_finite() || sample_rate <= 2.0 * EQ_FREQ_MIN_HZ {
        return Err("sample rate must be finite and support the EQ frequency range".to_string());
    }
    Ok((sample_rate / 2.0 - EQ_NYQUIST_MARGIN_HZ).max(EQ_FREQ_MIN_HZ))
}

pub fn validate_eq_frequency_hz(frequency_hz: f64, sample_rate: f64) -> Result<(), String> {
    if !frequency_hz.is_finite() {
        return Err("frequency must be finite".to_string());
    }
    let max_frequency = eq_max_frequency_hz(sample_rate)?;
    if !(EQ_FREQ_MIN_HZ..=max_frequency).contains(&frequency_hz) {
        return Err(format!(
            "frequency {frequency_hz} Hz out of range [{EQ_FREQ_MIN_HZ}, {max_frequency}]"
        ));
    }
    Ok(())
}

pub fn validate_eq_gain_db(gain_db: f64) -> Result<(), String> {
    if !gain_db.is_finite() {
        return Err("gain must be finite".to_string());
    }
    if !(EQ_GAIN_MIN_DB..=EQ_GAIN_MAX_DB).contains(&gain_db) {
        return Err(format!(
            "gain {gain_db} dB out of range [{EQ_GAIN_MIN_DB}, {EQ_GAIN_MAX_DB}]"
        ));
    }
    Ok(())
}

pub fn validate_eq_q(q: f64) -> Result<(), String> {
    if !q.is_finite() {
        return Err("Q must be finite".to_string());
    }
    if !(EQ_Q_MIN..=EQ_Q_MAX).contains(&q) {
        return Err(format!("Q {q} out of range [{EQ_Q_MIN}, {EQ_Q_MAX}]"));
    }
    Ok(())
}

pub fn validate_eq_slope(slope_db_per_octave: u8) -> Result<(), String> {
    if !SUPPORTED_PASS_SLOPES_DB_PER_OCTAVE.contains(&slope_db_per_octave) {
        return Err(format!(
            "slope {slope_db_per_octave} dB/octave is unsupported; expected one of {:?}",
            SUPPORTED_PASS_SLOPES_DB_PER_OCTAVE
        ));
    }
    Ok(())
}

pub fn validate_eq_dynamic_threshold_db(threshold_db: f64) -> Result<(), String> {
    if !threshold_db.is_finite() {
        return Err("dynamic threshold must be finite".to_string());
    }
    if !(EQ_DYNAMIC_THRESHOLD_MIN_DB..=EQ_DYNAMIC_THRESHOLD_MAX_DB).contains(&threshold_db) {
        return Err(format!(
            "dynamic threshold {threshold_db} dB out of range [{EQ_DYNAMIC_THRESHOLD_MIN_DB}, {EQ_DYNAMIC_THRESHOLD_MAX_DB}]"
        ));
    }
    Ok(())
}

pub fn validate_eq_dynamic_range_db(range_db: f64) -> Result<(), String> {
    if !range_db.is_finite() {
        return Err("dynamic range must be finite".to_string());
    }
    if !(EQ_DYNAMIC_RANGE_MIN_DB..=EQ_DYNAMIC_RANGE_MAX_DB).contains(&range_db) {
        return Err(format!(
            "dynamic range {range_db} dB out of range [{EQ_DYNAMIC_RANGE_MIN_DB}, {EQ_DYNAMIC_RANGE_MAX_DB}]"
        ));
    }
    Ok(())
}

pub fn validate_eq_dynamic_attack_ms(attack_ms: f64) -> Result<(), String> {
    if !attack_ms.is_finite() {
        return Err("dynamic attack must be finite".to_string());
    }
    if !(EQ_DYNAMIC_ATTACK_MIN_MS..=EQ_DYNAMIC_ATTACK_MAX_MS).contains(&attack_ms) {
        return Err(format!(
            "dynamic attack {attack_ms} ms out of range [{EQ_DYNAMIC_ATTACK_MIN_MS}, {EQ_DYNAMIC_ATTACK_MAX_MS}]"
        ));
    }
    Ok(())
}

pub fn validate_eq_dynamic_release_ms(release_ms: f64) -> Result<(), String> {
    if !release_ms.is_finite() {
        return Err("dynamic release must be finite".to_string());
    }
    if !(EQ_DYNAMIC_RELEASE_MIN_MS..=EQ_DYNAMIC_RELEASE_MAX_MS).contains(&release_ms) {
        return Err(format!(
            "dynamic release {release_ms} ms out of range [{EQ_DYNAMIC_RELEASE_MIN_MS}, {EQ_DYNAMIC_RELEASE_MAX_MS}]"
        ));
    }
    Ok(())
}

pub(crate) fn butterworth_section_q(section_index: usize, section_count: usize) -> f64 {
    let order = 2 * section_count;
    let angle = (2 * section_index + 1) as f64 * PI / (2 * order) as f64;
    1.0 / (2.0 * angle.cos())
}

fn pass_section_count(slope_db_per_octave: u8) -> Option<usize> {
    SUPPORTED_PASS_SLOPES_DB_PER_OCTAVE
        .contains(&slope_db_per_octave)
        .then_some(slope_db_per_octave as usize / 12)
}

/// Convert an amplitude-domain envelope time constant (ms) into the matching
/// power-domain (`x²`) single-pole smoothing coefficient.
///
/// Because `env_sq` tracks squared amplitude `P(t) = E(t)² = E0² * exp(-2t / τ)`,
/// using `τ_power = τ / 2` makes `10 * log10(env_sq)` decay at the exact
/// textbook `-20 / ln(10) ≈ -8.6859 dB` per `time_ms` (and matches true RMS
/// for equal attack/release).
#[inline]
pub(crate) fn power_envelope_time_constant_to_coeff(time_ms: f64, sample_rate: f64) -> f64 {
    util::time_constant_to_coeff(0.5 * time_ms, sample_rate)
}

struct EqBand {
    sections: [SvfSection; MAX_PASS_SECTIONS],
    detector: Biquad,
    config: EqBandConfig,
    processing_sections: usize,
    target_sections: usize,
    env_sq: f64,
    attack_coeff: f64,
    release_coeff: f64,
    dynamic_gain_db: f64,
    applied_dynamic_gain_db: f64,
    dynamic_update_counter: u8,
    sample_rate: f64,
}

impl EqBand {
    #[inline]
    fn is_dynamic_active(config: EqBandConfig) -> bool {
        config.enabled
            && config.dynamic_enabled
            && config.dynamic_range_db.abs() >= DYNAMIC_RANGE_EPS_DB
            && matches!(
                config.filter_type,
                EqFilterType::Bell | EqFilterType::LowShelf | EqFilterType::HighShelf
            )
    }

    fn detector_parameters(config: EqBandConfig) -> (BiquadType, f64, f64) {
        match config.filter_type {
            EqFilterType::Bell => (
                BiquadType::BandPass,
                config.frequency_hz,
                config.q.clamp(0.5, 6.0),
            ),
            EqFilterType::LowShelf => (BiquadType::LowPass, config.frequency_hz, FRAC_1_SQRT_2),
            EqFilterType::HighShelf => (BiquadType::HighPass, config.frequency_hz, FRAC_1_SQRT_2),
            _ => (BiquadType::Bypass, config.frequency_hz, DEFAULT_Q),
        }
    }

    #[inline]
    fn compute_dynamic_delta_db(level_db: f64, threshold_db: f64, range_db: f64) -> f64 {
        let abs_range = range_db.abs();
        if abs_range < 1.0e-9
            || !level_db.is_finite()
            || !threshold_db.is_finite()
            || !range_db.is_finite()
        {
            return 0.0;
        }
        let w = DYNAMIC_KNEE_DB.min(abs_range);
        let h = 0.5 * w;
        let over = level_db - threshold_db;
        let mag = if over <= -h {
            0.0
        } else if over < h {
            let u = (over + h) / w;
            w * u * u * u * (1.0 - 0.5 * u)
        } else if over <= abs_range - h {
            over
        } else if over < abs_range + h {
            let u = (abs_range + h - over) / w;
            abs_range - w * u * u * u * (1.0 - 0.5 * u)
        } else {
            abs_range
        };
        range_db.signum() * mag.clamp(0.0, abs_range)
    }

    fn new(config: EqBandConfig, sample_rate: f64) -> Self {
        let target_sections = Self::required_sections(config);
        let sections = std::array::from_fn(|section_index| {
            if section_index < target_sections {
                let (filter_type, gain_db, q) =
                    Self::section_parameters(config, section_index, target_sections);
                SvfSection::new(filter_type, config.frequency_hz, gain_db, q, sample_rate)
            } else {
                SvfSection::new(
                    BiquadType::Bypass,
                    config.frequency_hz,
                    0.0,
                    DEFAULT_Q,
                    sample_rate,
                )
            }
        });
        let (det_type, det_freq, det_q) = Self::detector_parameters(config);
        let detector = Biquad::new(det_type, det_freq, 0.0, det_q, sample_rate);
        Self {
            sections,
            detector,
            config,
            processing_sections: target_sections,
            target_sections,
            env_sq: 0.0,
            attack_coeff: power_envelope_time_constant_to_coeff(
                config.dynamic_attack_ms,
                sample_rate,
            ),
            release_coeff: power_envelope_time_constant_to_coeff(
                config.dynamic_release_ms,
                sample_rate,
            ),
            dynamic_gain_db: 0.0,
            applied_dynamic_gain_db: 0.0,
            dynamic_update_counter: 0,
            sample_rate,
        }
    }

    fn required_sections(config: EqBandConfig) -> usize {
        if !config.enabled {
            0
        } else if config.filter_type.is_pass() {
            pass_section_count(config.slope_db_per_octave).unwrap_or(1)
        } else {
            1
        }
    }

    fn section_parameters(
        config: EqBandConfig,
        section_index: usize,
        section_count: usize,
    ) -> (BiquadType, f64, f64) {
        if config.filter_type.is_pass() {
            (
                config.filter_type.biquad_type(),
                0.0,
                butterworth_section_q(section_index, section_count),
            )
        } else {
            let gain_db = if config.filter_type == EqFilterType::Notch {
                0.0
            } else {
                config.gain_db
            };
            (config.filter_type.biquad_type(), gain_db, config.q)
        }
    }

    fn set_config(&mut self, config: EqBandConfig) {
        let prev = self.config;
        let was_dynamic = Self::is_dynamic_active(prev);
        let now_dynamic = Self::is_dynamic_active(config);
        self.config = config;
        self.attack_coeff =
            power_envelope_time_constant_to_coeff(config.dynamic_attack_ms, self.sample_rate);
        self.release_coeff =
            power_envelope_time_constant_to_coeff(config.dynamic_release_ms, self.sample_rate);

        let detector_changed = prev.filter_type != config.filter_type
            || (prev.frequency_hz - config.frequency_hz).abs() > 1.0e-9
            || (prev.q - config.q).abs() > 1.0e-9
            || was_dynamic != now_dynamic;
        if detector_changed {
            let (det_type, det_freq, det_q) = Self::detector_parameters(config);
            if !was_dynamic && now_dynamic {
                self.detector
                    .set_parameters_immediate(det_type, det_freq, 0.0, det_q);
                self.detector.clear_state();
            } else {
                self.detector.set_parameters(det_type, det_freq, 0.0, det_q);
            }
        }

        if !now_dynamic {
            self.env_sq = 0.0;
            self.dynamic_gain_db = 0.0;
            self.applied_dynamic_gain_db = 0.0;
            self.dynamic_update_counter = 0;
        }

        let target_sections = Self::required_sections(config);
        let processing_sections = self.processing_sections.max(target_sections);
        for section_index in 0..processing_sections {
            let (filter_type, mut gain_db, q) = if section_index < target_sections {
                Self::section_parameters(config, section_index, target_sections)
            } else {
                (BiquadType::Bypass, 0.0, DEFAULT_Q)
            };
            if now_dynamic && section_index == 0 {
                gain_db = (gain_db + self.dynamic_gain_db)
                    .clamp(DYNAMIC_EFFECTIVE_GAIN_MIN_DB, DYNAMIC_EFFECTIVE_GAIN_MAX_DB);
                self.applied_dynamic_gain_db = self.dynamic_gain_db;
            }
            self.sections[section_index].set_parameters(
                filter_type,
                config.frequency_hz,
                gain_db,
                q,
            );
        }
        self.processing_sections = processing_sections;
        self.target_sections = target_sections;
    }

    fn finish_retired_sections(&mut self) {
        while self.processing_sections > self.target_sections
            && !self.sections[self.processing_sections - 1].is_crossfading()
        {
            self.processing_sections -= 1;
        }
    }

    #[inline]
    fn update_dynamic_detector(&mut self, input: f32) {
        let sc = f64::from(self.detector.process_sample(input));
        let inst_sq = sc * sc;
        let coeff = if inst_sq > self.env_sq {
            self.attack_coeff
        } else {
            self.release_coeff
        };
        self.env_sq = coeff * self.env_sq + (1.0 - coeff) * inst_sq;
        if self.env_sq < DYNAMIC_ENV_FLOOR_SQ || !self.env_sq.is_finite() {
            self.env_sq = 0.0;
        }
        self.dynamic_update_counter = self.dynamic_update_counter.wrapping_add(1);
        if self.dynamic_update_counter >= DYNAMIC_UPDATE_INTERVAL {
            self.dynamic_update_counter = 0;
            let level_db = 10.0 * self.env_sq.max(DYNAMIC_LEVEL_FLOOR_SQ).log10();
            let delta_db = Self::compute_dynamic_delta_db(
                level_db,
                self.config.dynamic_threshold_db,
                self.config.dynamic_range_db,
            );
            self.dynamic_gain_db = delta_db;
            if (delta_db - self.applied_dynamic_gain_db).abs() >= DYNAMIC_GAIN_UPDATE_EPS_DB {
                let effective_gain_db = (self.config.gain_db + delta_db)
                    .clamp(DYNAMIC_EFFECTIVE_GAIN_MIN_DB, DYNAMIC_EFFECTIVE_GAIN_MAX_DB);
                self.sections[0]
                    .ramp_gain_db_over(effective_gain_db, DYNAMIC_UPDATE_INTERVAL as usize);
                self.applied_dynamic_gain_db = delta_db;
            }
        }
    }

    #[inline]
    fn process_sample(&mut self, mut sample: f32) -> f32 {
        if Self::is_dynamic_active(self.config) {
            self.update_dynamic_detector(sample);
        }
        for section in &mut self.sections[..self.processing_sections] {
            sample = section.process_sample(sample);
        }
        self.finish_retired_sections();
        sample
    }

    fn process_block_inplace(&mut self, buffer: &mut [f32]) {
        if !Self::is_dynamic_active(self.config) {
            for section in &mut self.sections[..self.processing_sections] {
                section.process_block_inplace(buffer);
            }
            self.finish_retired_sections();
            return;
        }
        for sample in buffer.iter_mut() {
            self.update_dynamic_detector(*sample);
            let mut value = *sample;
            for section in &mut self.sections[..self.processing_sections] {
                value = section.process_sample(value);
            }
            *sample = value;
        }
        self.finish_retired_sections();
    }

    fn reset(&mut self) {
        let target_sections = Self::required_sections(self.config);
        for (section_index, section) in self.sections.iter_mut().enumerate() {
            let (filter_type, gain_db, q) = if section_index < target_sections {
                Self::section_parameters(self.config, section_index, target_sections)
            } else {
                (BiquadType::Bypass, 0.0, DEFAULT_Q)
            };
            section.set_parameters_immediate(filter_type, self.config.frequency_hz, gain_db, q);
            // Also drop the filter memory, so a NaN cannot survive the reset.
            section.clear_state();
        }
        let (det_type, det_freq, det_q) = Self::detector_parameters(self.config);
        self.detector
            .set_parameters_immediate(det_type, det_freq, 0.0, det_q);
        self.detector.clear_state();
        self.env_sq = 0.0;
        self.dynamic_gain_db = 0.0;
        self.applied_dynamic_gain_db = 0.0;
        self.dynamic_update_counter = 0;
        self.processing_sections = target_sections;
        self.target_sections = target_sections;
    }

    fn target_magnitude_response_db(&self, frequency_hz: f64) -> f64 {
        self.sections[..self.target_sections]
            .iter()
            .map(|section| section.target_magnitude_response_db(frequency_hz))
            .sum()
    }
}

/// Precomputed stack-only SVF section evaluator for one `EqBandConfig`.
///
/// Zero heap allocation and zero `rt_scan`-forbidden tokens.
#[derive(Clone, Copy)]
pub(crate) struct EqBandResponseEvaluator {
    sections: [SvfEvalConstants; MAX_PASS_SECTIONS],
    section_count: usize,
}

impl EqBandResponseEvaluator {
    /// Build an evaluator for `config` at `sample_rate`.
    ///
    /// Disabled bands and gain filters within `UNITY_GAIN_EPS_DB` of 0 dB
    /// produce an empty evaluator (`is_unity() == true`).
    #[inline]
    pub(crate) fn from_config(config: &EqBandConfig, sample_rate: f64) -> Self {
        let empty = Self {
            sections: [SvfEvalConstants::UNITY; MAX_PASS_SECTIONS],
            section_count: 0,
        };
        if !config.enabled {
            return empty;
        }
        if matches!(
            config.filter_type,
            EqFilterType::Bell | EqFilterType::LowShelf | EqFilterType::HighShelf
        ) && config.gain_db.abs() < UNITY_GAIN_EPS_DB
        {
            return empty;
        }
        let count = EqBand::required_sections(*config);
        if count == 0 {
            return empty;
        }
        let mut sections = [SvfEvalConstants::UNITY; MAX_PASS_SECTIONS];
        for (section_index, slot) in sections.iter_mut().take(count).enumerate() {
            let (sec_type, gain_db, q) = EqBand::section_parameters(*config, section_index, count);
            let params = SvfParams::compute_sanitized(
                sec_type,
                config.frequency_hz,
                gain_db,
                q,
                sample_rate,
            );
            *slot = params.eval_constants();
        }
        Self {
            sections,
            section_count: count,
        }
    }

    #[inline]
    pub(crate) fn is_unity(&self) -> bool {
        self.section_count == 0
    }

    /// Evaluate this band's magnitude response (dB) at a single frequency.
    #[inline]
    pub(crate) fn response_db_at(&self, freq: f64, sample_rate: f64) -> f64 {
        if self.section_count == 0 {
            return 0.0;
        }
        let (freq_kind, w_tan, w2) = if freq <= 0.0 {
            (1, 0.0, 0.0)
        } else if freq >= 0.5 * sample_rate {
            (2, 0.0, 0.0)
        } else {
            let wt = (PI * freq / sample_rate).tan();
            (0, wt, wt * wt)
        };
        let mut pow_prod = 1.0_f64;
        for section in &self.sections[..self.section_count] {
            pow_prod *= section.eval_pow(freq_kind, w_tan, w2);
        }
        10.0 * pow_prod.log10()
    }

    /// Write this band's magnitude response (dB) across precomputed frequencies
    /// directly into `out`.
    #[inline]
    pub(crate) fn write_response_db_precomputed(
        &self,
        freq_kind: &[u8],
        w_tan: &[f64],
        w2: &[f64],
        out: &mut [f64],
    ) {
        if self.section_count == 0 {
            out.fill(0.0);
            return;
        }
        match self.section_count {
            1 => {
                let s0 = self.sections[0];
                for ((out_db, &kind), (&wt, &w_sq)) in out
                    .iter_mut()
                    .zip(freq_kind.iter())
                    .zip(w_tan.iter().zip(w2.iter()))
                {
                    *out_db = 10.0 * s0.eval_pow(kind, wt, w_sq).log10();
                }
            }
            2 => {
                let s0 = self.sections[0];
                let s1 = self.sections[1];
                for ((out_db, &kind), (&wt, &w_sq)) in out
                    .iter_mut()
                    .zip(freq_kind.iter())
                    .zip(w_tan.iter().zip(w2.iter()))
                {
                    *out_db =
                        10.0 * (s0.eval_pow(kind, wt, w_sq) * s1.eval_pow(kind, wt, w_sq)).log10();
                }
            }
            _ => {
                let active = &self.sections[..self.section_count];
                for ((out_db, &kind), (&wt, &w_sq)) in out
                    .iter_mut()
                    .zip(freq_kind.iter())
                    .zip(w_tan.iter().zip(w2.iter()))
                {
                    let mut pow_prod = 1.0_f64;
                    for section in active {
                        pow_prod *= section.eval_pow(kind, wt, w_sq);
                    }
                    *out_db = 10.0 * pow_prod.log10();
                }
            }
        }
    }

    /// Multiply this band's squared magnitude response into `pow_acc`, flushing
    /// entries outside `[1e-200, 1e200]` into `db_acc` so stacked extreme
    /// bands cannot overflow or underflow `f64`.
    #[inline]
    pub(crate) fn mul_response_pow_precomputed(
        &self,
        freq_kind: &[u8],
        w_tan: &[f64],
        w2: &[f64],
        pow_acc: &mut [f64],
        db_acc: &mut [f64],
    ) {
        if self.section_count == 0 {
            return;
        }
        let active = &self.sections[..self.section_count];
        for (((pow_slot, db_slot), &kind), (&wt, &w_sq)) in pow_acc
            .iter_mut()
            .zip(db_acc.iter_mut())
            .zip(freq_kind.iter())
            .zip(w_tan.iter().zip(w2.iter()))
        {
            let mut p = *pow_slot;
            for section in active {
                p *= section.eval_pow(kind, wt, w_sq);
            }
            if !(1.0e-200..=1.0e200).contains(&p) {
                *db_slot += 10.0 * p.log10();
                p = 1.0;
            }
            *pow_slot = p;
        }
    }
}

/// Evaluate a single `EqBandConfig`'s target magnitude response in dB at `freq`
/// Hz without allocating a `ParametricEQ`.
pub(crate) fn config_magnitude_response_db_at(
    config: &EqBandConfig,
    freq: f64,
    sample_rate: f64,
) -> f64 {
    if !config.enabled {
        return 0.0;
    }
    if matches!(
        config.filter_type,
        EqFilterType::Bell | EqFilterType::LowShelf | EqFilterType::HighShelf
    ) && config.gain_db.abs() < UNITY_GAIN_EPS_DB
    {
        return 0.0;
    }
    let count = EqBand::required_sections(*config);
    if count == 0 {
        return 0.0;
    }
    let (freq_kind, w_tan, w2) = if freq <= 0.0 {
        (1, 0.0, 0.0)
    } else if freq >= 0.5 * sample_rate {
        (2, 0.0, 0.0)
    } else {
        let wt = (PI * freq / sample_rate).tan();
        (0, wt, wt * wt)
    };
    let mut total_db = 0.0_f64;
    for section_index in 0..count {
        let (sec_type, gain_db, q) = EqBand::section_parameters(*config, section_index, count);
        let params =
            SvfParams::compute_sanitized(sec_type, config.frequency_hz, gain_db, q, sample_rate);
        total_db += params.magnitude_response_db_precomputed(sec_type, freq_kind, w_tan, w2);
    }
    total_db
}

/// 10-Band Parametric Equalizer
///
/// Provides professional-quality equalization with configurable
/// frequency, gain, and Q for each band.
pub struct ParametricEQ {
    bands: [EqBand; NUM_BANDS],
    enabled: bool,
    sample_rate: f64,
    wet_mix: f64,
    transition_start_mix: f64,
    transition_total: usize,
    transition_remaining: usize,
}

impl ParametricEQ {
    /// Create a new 10-band parametric EQ
    pub fn new(sample_rate: f64) -> Self {
        let bands = std::array::from_fn(|index| {
            EqBand::new(EqBandConfig::default_for_index(index), sample_rate)
        });

        Self {
            bands,
            enabled: true,
            sample_rate,
            wet_mix: 1.0,
            transition_start_mix: 1.0,
            transition_total: 0,
            transition_remaining: 0,
        }
    }

    /// Process a block of samples in-place
    pub fn process_block_inplace(&mut self, buffer: &mut [f32]) {
        if !self.enabled && self.transition_remaining == 0 {
            return;
        }
        if self.enabled && self.transition_remaining == 0 {
            for band in &mut self.bands {
                band.process_block_inplace(buffer);
            }
            return;
        }
        for sample in buffer.iter_mut() {
            *sample = self.process_sample(*sample);
        }
    }

    /// Process a single sample through all bands
    #[inline]
    pub fn process_sample(&mut self, mut sample: f32) -> f32 {
        if !self.enabled && self.transition_remaining == 0 {
            return sample;
        }

        let dry = sample;
        for band in &mut self.bands {
            sample = band.process_sample(sample);
        }

        if self.transition_remaining > 0 {
            let fade_position = self.transition_total - self.transition_remaining + 1;
            let target_mix = if self.enabled { 1.0 } else { 0.0 };
            self.wet_mix = self.transition_start_mix
                + (target_mix - self.transition_start_mix) * fade_position as f64
                    / self.transition_total as f64;
            self.transition_remaining -= 1;
            if self.transition_remaining == 0 {
                self.wet_mix = target_mix;
            }
        }

        (dry as f64 * (1.0 - self.wet_mix) + sample as f64 * self.wet_mix) as f32
    }

    /// Reset all filter states and clear filter memory
    pub fn reset(&mut self) {
        for band in &mut self.bands {
            band.reset();
        }
        self.wet_mix = if self.enabled { 1.0 } else { 0.0 };
        self.transition_start_mix = self.wet_mix;
        self.transition_total = 0;
        self.transition_remaining = 0;
    }

    /// Set gain for a specific band (0-9); a non-finite value is ignored.
    ///
    /// # Arguments
    /// * `band_index` - Band index (0-9)
    /// * `gain_db` - Gain in dB (typically -12 to +12)
    pub fn set_band_gain(&mut self, band_index: usize, gain_db: f64) {
        if band_index < NUM_BANDS && gain_db.is_finite() {
            let mut config = self.bands[band_index].config;
            config.gain_db = gain_db;
            self.bands[band_index].set_config(config);
        }
    }

    /// Set frequency for a specific band
    ///
    /// # Arguments
    /// * `band_index` - Band index (0-9)
    /// * `frequency` - Center frequency in Hz
    pub fn set_band_frequency(&mut self, band_index: usize, frequency: f64) {
        if band_index < NUM_BANDS && frequency.is_finite() {
            let mut config = self.bands[band_index].config;
            config.frequency_hz = frequency;
            self.bands[band_index].set_config(config);
        }
    }

    /// Set Q factor for a specific band
    ///
    /// # Arguments
    /// * `band_index` - Band index (0-9)
    /// * `q` - Q factor (higher = narrower bandwidth)
    pub fn set_band_q(&mut self, band_index: usize, q: f64) {
        if band_index < NUM_BANDS && q.is_finite() {
            let mut config = self.bands[band_index].config;
            config.q = q;
            self.bands[band_index].set_config(config);
        }
    }

    /// Enable or disable a specific band
    pub fn set_band_enabled(&mut self, band_index: usize, enabled: bool) {
        if band_index < NUM_BANDS {
            let mut config = self.bands[band_index].config;
            config.enabled = enabled;
            self.bands[band_index].set_config(config);
        }
    }

    /// Apply one complete band configuration in one coefficient transition.
    pub fn set_band_config(&mut self, band_index: usize, config: EqBandConfig) {
        let finite = config.frequency_hz.is_finite()
            && config.gain_db.is_finite()
            && config.q.is_finite()
            && config.dynamic_threshold_db.is_finite()
            && config.dynamic_range_db.is_finite()
            && config.dynamic_attack_ms.is_finite()
            && config.dynamic_release_ms.is_finite();
        if band_index < NUM_BANDS && finite {
            self.bands[band_index].set_config(config);
        }
    }

    /// Return the live dynamic gain offset (dB) currently applied to each band.
    #[inline]
    pub fn dynamic_gains_db(&self) -> [f32; NUM_BANDS] {
        std::array::from_fn(|index| self.bands[index].dynamic_gain_db as f32)
    }

    /// Enable or disable the entire EQ
    pub fn set_enabled(&mut self, enabled: bool) {
        if self.enabled == enabled {
            return;
        }
        if enabled && self.transition_remaining == 0 {
            // Resume from full bypass with cleared filter memory and dynamic
            // detector/envelope state, not the state frozen when bypassed.
            for band in &mut self.bands {
                band.reset();
            }
        }
        self.enabled = enabled;
        self.transition_start_mix = self.wet_mix;
        self.transition_total = coefficient_crossfade_samples(self.sample_rate);
        self.transition_remaining = self.transition_total;
    }

    /// Check if EQ is enabled
    pub fn is_enabled(&self) -> bool {
        self.enabled
    }

    /// Get the complete configuration for one band.
    pub fn get_band_config(&self, band_index: usize) -> Option<EqBandConfig> {
        self.bands.get(band_index).map(|band| band.config)
    }

    /// Get the sample rate
    pub fn sample_rate(&self) -> f64 {
        self.sample_rate
    }

    /// Get default frequency for a band
    pub fn default_frequency(band_index: usize) -> Option<f64> {
        if band_index < NUM_BANDS {
            Some(DEFAULT_FREQUENCIES[band_index])
        } else {
            None
        }
    }

    /// Calculate the exact cascaded response used by the runtime EQ.
    pub fn magnitude_response_db(&self, frequencies_hz: &[f64]) -> Vec<f64> {
        if !self.enabled {
            return vec![0.0; frequencies_hz.len()];
        }
        frequencies_hz
            .iter()
            .map(|frequency_hz| {
                self.bands
                    .iter()
                    .map(|band| band.target_magnitude_response_db(*frequency_hz))
                    .sum()
            })
            .collect()
    }

    /// Calculate one band's target magnitude response in dB at `freq` Hz.
    ///
    /// Returns `0.0` if the EQ is bypassed, the band is disabled, or
    /// `band_index` is out of bounds.
    pub fn band_magnitude_response_db_at(&self, band_index: usize, freq: f64) -> f64 {
        if !self.enabled {
            return 0.0;
        }
        self.bands
            .get(band_index)
            .map_or(0.0, |band| band.target_magnitude_response_db(freq))
    }

    /// Calculate one band's target magnitude response in dB across `freqs`.
    ///
    /// Returns all zeros if the EQ is bypassed, the band is disabled, or
    /// `band_index` is out of bounds.
    pub fn band_magnitude_response_db(&self, band_index: usize, freqs: &[f64]) -> Vec<f64> {
        if !self.enabled {
            return vec![0.0; freqs.len()];
        }
        let Some(band) = self.bands.get(band_index) else {
            return vec![0.0; freqs.len()];
        };
        freqs
            .iter()
            .map(|&freq| band.target_magnitude_response_db(freq))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_eq_flat_response() {
        let mut eq = ParametricEQ::new(48000.0);

        // With all gains at 0 dB, EQ should be nearly transparent
        let input = 0.5f32;
        let output = eq.process_sample(input);

        assert!((output - input).abs() < 1e-5);
    }

    fn sine_gain_db(eq: &mut ParametricEQ, freq_hz: f64) -> f64 {
        let sample_rate = 48_000.0;
        let samples = 16_384;
        let settle = 4096;
        let mut in_sum = 0.0_f64;
        let mut out_sum = 0.0_f64;
        for n in 0..samples {
            let t = n as f64 / sample_rate;
            let input = (2.0 * std::f64::consts::PI * freq_hz * t).sin() as f32 * 0.25;
            let output = eq.process_sample(input);
            if n >= settle {
                in_sum += (input as f64) * (input as f64);
                out_sum += (output as f64) * (output as f64);
            }
        }
        let input_rms = (in_sum / (samples - settle) as f64).sqrt();
        let output_rms = (out_sum / (samples - settle) as f64).sqrt();
        20.0 * (output_rms / input_rms).log10()
    }

    #[test]
    fn test_eq_peaking_band_reaches_center_gain() {
        let mut eq = ParametricEQ::new(48_000.0);
        eq.set_band_frequency(4, 1000.0);
        eq.set_band_q(4, 2.0);
        eq.set_band_gain(4, 6.0);

        let gain = sine_gain_db(&mut eq, 1000.0);

        assert!((gain - 6.0).abs() < 0.8, "center gain was {gain:.2} dB");
    }

    #[test]
    fn test_eq_shelves_affect_expected_probe_frequencies() {
        let mut low = ParametricEQ::new(48_000.0);
        low.set_band_gain(0, 6.0);
        let low_probe = sine_gain_db(&mut low, 80.0);
        let high_probe_after_low_shelf = sine_gain_db(&mut low, 5000.0);
        assert!(low_probe > high_probe_after_low_shelf + 2.0);

        let mut high = ParametricEQ::new(48_000.0);
        high.set_band_gain(9, 6.0);
        let high_probe = sine_gain_db(&mut high, 20_000.0);
        let low_probe_after_high_shelf = sine_gain_db(&mut high, 1000.0);
        assert!(
            high_probe > low_probe_after_high_shelf + 2.0,
            "high shelf probe was {high_probe:.2} dB vs low probe {low_probe_after_high_shelf:.2} dB"
        );
    }

    #[test]
    fn test_eq_extreme_valid_settings_remain_finite() {
        let mut eq = ParametricEQ::new(48_000.0);
        for band in 0..NUM_BANDS {
            eq.set_band_gain(band, if band % 2 == 0 { 12.0 } else { -12.0 });
            eq.set_band_q(band, if band % 2 == 0 { 0.1 } else { 10.0 });
        }

        for n in 0..4096 {
            let input = if n % 2 == 0 { 0.9 } else { -0.9 };
            let output = eq.process_sample(input);
            assert!(output.is_finite());
            assert!(output.abs() < 64.0);
        }
    }

    #[test]
    fn test_eq_disabled() {
        let mut eq = ParametricEQ::new(48000.0);
        eq.set_band_gain(0, 12.0); // Boost low shelf
        eq.set_enabled(false);

        let input = 0.5f32;
        for _ in 0..coefficient_crossfade_samples(48_000.0) {
            eq.process_sample(input);
        }
        let output = eq.process_sample(input);

        assert_eq!(output, input);
    }

    #[test]
    fn test_eq_reenable_after_bypassed_silence_does_not_revive_old_signal() {
        let sample_rate = 48_000.0;
        let mut eq = ParametricEQ::new(sample_rate);
        let mut config = eq.get_band_config(1).unwrap();
        config.frequency_hz = 100.0;
        config.gain_db = 12.0;
        config.q = 10.0;
        eq.set_band_config(1, config);
        eq.reset();

        let mut loud = [0.0_f32; 4_800];
        for (n, sample) in loud.iter_mut().enumerate() {
            *sample = (0.8 * (2.0 * PI * 100.0 * n as f64 / sample_rate).sin()) as f32;
        }
        eq.process_block_inplace(&mut loud);
        eq.set_enabled(false);
        let mut silence = [0.0_f32; 48_000];
        eq.process_block_inplace(&mut silence);

        eq.set_enabled(true);
        let mut after = [0.0_f32; 4_800];
        eq.process_block_inplace(&mut after);
        let revived = after
            .iter()
            .fold(0.0_f32, |peak, sample| peak.max(sample.abs()));
        assert!(revived < 1e-6, "re-enable revived {revived}");
    }

    #[test]
    fn test_eq_enabled_block_path_matches_sample_path() {
        let sample_rate = 48_000.0;
        let mut block_eq = ParametricEQ::new(sample_rate);
        let mut sample_eq = ParametricEQ::new(sample_rate);
        for (index, filter_type, frequency_hz, gain_db, q) in [
            (0, EqFilterType::LowShelf, 80.0, 4.0, 0.7),
            (4, EqFilterType::Bell, 1_000.0, -3.0, 1.4),
            (9, EqFilterType::HighShelf, 12_000.0, 2.0, 0.9),
        ] {
            let mut config = block_eq.get_band_config(index).unwrap();
            config.filter_type = filter_type;
            config.frequency_hz = frequency_hz;
            config.gain_db = gain_db;
            config.q = q;
            block_eq.set_band_config(index, config);
            sample_eq.set_band_config(index, config);
        }
        block_eq.reset();
        sample_eq.reset();

        let mut block = [0.0_f32; 1024];
        for (index, sample) in block.iter_mut().enumerate() {
            let t = index as f64 / sample_rate;
            *sample = (0.31 * (2.0 * PI * 80.0 * t).sin()
                + 0.17 * (2.0 * PI * 1_000.0 * t).sin()
                + 0.09 * (2.0 * PI * 12_000.0 * t).sin()) as f32;
        }
        let mut sample = block;
        block_eq.process_block_inplace(&mut block);
        for value in &mut sample {
            *value = sample_eq.process_sample(*value);
        }

        for (block_value, sample_value) in block.iter().zip(sample.iter()) {
            assert!((block_value - sample_value).abs() < 1.0e-6);
        }
    }

    #[test]
    fn test_eq_band_params() {
        let mut eq = ParametricEQ::new(48000.0);

        // Set custom parameters
        eq.set_band_frequency(5, 3000.0);
        eq.set_band_gain(5, 6.0);
        eq.set_band_q(5, 2.0);

        let config = eq.get_band_config(5).unwrap();
        assert!((config.frequency_hz - 3000.0).abs() < 0.001);
        assert!((config.gain_db - 6.0).abs() < 0.001);
        assert!((config.q - 2.0).abs() < 0.001);
    }

    #[test]
    fn test_eq_default_frequencies() {
        assert_eq!(ParametricEQ::default_frequency(0), Some(80.0));
        assert_eq!(ParametricEQ::default_frequency(9), Some(16000.0));
        assert_eq!(ParametricEQ::default_frequency(10), None);
    }

    #[test]
    fn test_eq_magnitude_response_is_flat_at_zero_gain() {
        let eq = ParametricEQ::new(48_000.0);
        let response = eq.magnitude_response_db(&[20.0, 80.0, 1_000.0, 20_000.0]);
        assert!(response.iter().all(|value| value.abs() < 1.0e-10));
    }

    #[test]
    fn test_eq_magnitude_response_sums_cascaded_bands() {
        let mut eq = ParametricEQ::new(48_000.0);
        eq.set_band_frequency(4, 1_000.0);
        eq.set_band_q(4, 2.0);
        eq.set_band_gain(4, 6.0);
        eq.set_band_frequency(5, 1_000.0);
        eq.set_band_q(5, 2.0);
        eq.set_band_gain(5, -3.0);

        let response = eq.magnitude_response_db(&[1_000.0]);
        assert!((response[0] - 3.0).abs() < 1.0e-8);
    }

    #[test]
    fn test_public_filter_type_ids_and_names_are_stable() {
        let expected = [
            (0, EqFilterType::LowShelf, "low_shelf"),
            (1, EqFilterType::Bell, "bell"),
            (2, EqFilterType::HighShelf, "high_shelf"),
            (3, EqFilterType::Notch, "notch"),
            (4, EqFilterType::HighPass, "high_pass"),
            (5, EqFilterType::LowPass, "low_pass"),
        ];
        for (id, filter_type, name) in expected {
            assert_eq!(EqFilterType::from_id(id), Some(filter_type));
            assert_eq!(EqFilterType::from_name(name), Some(filter_type));
            assert_eq!(filter_type.name(), name);
        }
        assert_eq!(EqFilterType::from_id(6), None);
        assert_eq!(EqFilterType::from_name("bypass"), None);
    }

    #[test]
    fn test_notch_band_nulls_center_without_using_gain() {
        let mut eq = ParametricEQ::new(48_000.0);
        let mut config = eq.get_band_config(4).unwrap();
        config.filter_type = EqFilterType::Notch;
        config.frequency_hz = 1_000.0;
        config.gain_db = 12.0;
        config.q = 4.0;
        eq.set_band_config(4, config);

        assert!(eq.magnitude_response_db(&[1_000.0])[0] < -150.0);
    }

    #[test]
    fn test_even_order_butterworth_slopes_are_minus_three_db_at_cutoff() {
        for slope in SUPPORTED_PASS_SLOPES_DB_PER_OCTAVE {
            for filter_type in [EqFilterType::HighPass, EqFilterType::LowPass] {
                let mut eq = ParametricEQ::new(48_000.0);
                let mut config = eq.get_band_config(4).unwrap();
                config.filter_type = filter_type;
                config.frequency_hz = 2_000.0;
                config.slope_db_per_octave = slope;
                eq.set_band_config(4, config);
                let cutoff_db = eq.magnitude_response_db(&[2_000.0])[0];
                assert!(
                    (cutoff_db + 3.010_299_956_64).abs() < 1.0e-8,
                    "type={filter_type:?} slope={slope} cutoff={cutoff_db}"
                );
            }
        }
    }

    #[test]
    fn test_pass_filter_stopband_matches_selected_asymptotic_slope() {
        for slope in SUPPORTED_PASS_SLOPES_DB_PER_OCTAVE {
            let mut high_pass = ParametricEQ::new(48_000.0);
            let mut config = high_pass.get_band_config(4).unwrap();
            config.filter_type = EqFilterType::HighPass;
            config.frequency_hz = 2_000.0;
            config.slope_db_per_octave = slope;
            high_pass.set_band_config(4, config);
            let response = high_pass.magnitude_response_db(&[125.0, 250.0]);
            let measured_per_octave = response[1] - response[0];
            assert!(
                (measured_per_octave - f64::from(slope)).abs() < 0.35,
                "high-pass slope={slope} measured={measured_per_octave}"
            );

            // Keep the stopband probes far below Nyquist so this measures the
            // selected asymptotic slope rather than bilinear-transform warping.
            let mut low_pass = ParametricEQ::new(768_000.0);
            let mut config = low_pass.get_band_config(4).unwrap();
            config.filter_type = EqFilterType::LowPass;
            config.frequency_hz = 2_000.0;
            config.slope_db_per_octave = slope;
            low_pass.set_band_config(4, config);
            let response = low_pass.magnitude_response_db(&[16_000.0, 32_000.0]);
            let measured_per_octave = response[0] - response[1];
            assert!(
                (measured_per_octave - f64::from(slope)).abs() < 1.0,
                "low-pass slope={slope} measured={measured_per_octave}"
            );
        }
    }

    #[test]
    fn test_every_filter_type_and_extreme_setting_stays_finite() {
        for filter_type in [
            EqFilterType::LowShelf,
            EqFilterType::Bell,
            EqFilterType::HighShelf,
            EqFilterType::Notch,
            EqFilterType::HighPass,
            EqFilterType::LowPass,
        ] {
            for frequency_hz in [20.0, 23_900.0] {
                let mut eq = ParametricEQ::new(48_000.0);
                let mut config = eq.get_band_config(4).unwrap();
                config.filter_type = filter_type;
                config.frequency_hz = frequency_hz;
                config.gain_db = 12.0;
                config.q = 10.0;
                config.slope_db_per_octave = 48;
                eq.set_band_config(4, config);
                assert!(eq
                    .magnitude_response_db(&[20.0, 1_000.0, 20_000.0])
                    .iter()
                    .all(|value| value.is_finite()));
                for sample_index in 0..4096 {
                    let input = if sample_index & 1 == 0 { 0.5 } else { -0.5 };
                    assert!(eq.process_sample(input).is_finite());
                }
            }
        }
    }

    #[test]
    fn test_live_type_slope_and_enable_changes_are_click_bounded() {
        let sample_rate = 48_000.0;
        let mut eq = ParametricEQ::new(sample_rate);
        let mut previous = 0.0_f32;
        let mut max_step = 0.0_f32;
        for sample_index in 0..24_000 {
            if sample_index == 4_000 {
                let mut config = eq.get_band_config(4).unwrap();
                config.filter_type = EqFilterType::HighPass;
                config.frequency_hz = 600.0;
                config.slope_db_per_octave = 48;
                eq.set_band_config(4, config);
            } else if sample_index == 10_000 {
                let mut config = eq.get_band_config(4).unwrap();
                config.filter_type = EqFilterType::Notch;
                config.frequency_hz = 1_000.0;
                config.q = 8.0;
                eq.set_band_config(4, config);
            } else if sample_index == 16_000 {
                eq.set_band_enabled(4, false);
            } else if sample_index == 20_000 {
                eq.set_band_enabled(4, true);
            }
            let phase = 2.0 * PI * 1_000.0 * sample_index as f64 / sample_rate;
            let output = eq.process_sample((0.25 * phase.sin()) as f32);
            assert!(output.is_finite());
            max_step = max_step.max((output - previous).abs());
            previous = output;
        }
        assert!(max_step < 0.2, "live EQ edit max step was {max_step}");
    }

    #[test]
    fn test_eq_enable_transition_crossfades_stale_filter_state() {
        let sample_rate = 48_000.0;
        let mut eq = ParametricEQ::new(sample_rate);
        eq.set_band_gain(0, 12.0);

        let input = |sample_index: usize| {
            (0.01 * (2.0 * PI * 80.0 * sample_index as f64 / sample_rate).sin()) as f32
        };
        for sample_index in 0..4096 {
            let _ = eq.process_sample(input(sample_index));
        }

        eq.set_enabled(false);
        for sample_index in 4096..4224 {
            let _ = eq.process_sample(input(sample_index));
        }
        let before_enable = eq.process_sample(input(4224));
        eq.set_enabled(true);
        let first_enabled = eq.process_sample(input(4225));

        assert!(
            (first_enabled - before_enable).abs() < 0.002,
            "EQ re-enable boundary jump was {:.6}",
            (first_enabled - before_enable).abs()
        );
        let mut filtered = first_enabled;
        for sample_index in 4226..4300 {
            filtered = eq.process_sample(input(sample_index));
        }
        assert!((filtered - input(4299)).abs() > 0.0001);
    }

    #[test]
    fn test_reset_commits_target_configuration_without_old_stream_state() {
        let mut eq = ParametricEQ::new(48_000.0);
        let mut config = eq.get_band_config(4).unwrap();
        config.filter_type = EqFilterType::HighPass;
        config.frequency_hz = 1_000.0;
        config.slope_db_per_octave = 48;
        eq.set_band_config(4, config);
        eq.reset();

        assert_eq!(eq.bands[4].processing_sections, 4);
        assert_eq!(eq.bands[4].target_sections, 4);
        assert!(eq.bands[4]
            .sections
            .iter()
            .all(|section| !section.is_crossfading()));
    }

    fn multi_band_eq(sample_rate: f64) -> ParametricEQ {
        let mut eq = ParametricEQ::new(sample_rate);
        for (index, filter_type, frequency_hz, gain_db, q, slope) in [
            (0, EqFilterType::HighPass, 80.0, 0.0, 0.7, 24),
            (1, EqFilterType::LowShelf, 120.0, 3.0, 0.7, 12),
            (3, EqFilterType::Bell, 400.0, -4.0, 1.2, 12),
            (4, EqFilterType::Bell, 1_000.0, 6.0, 2.0, 12),
            (6, EqFilterType::Notch, 3_200.0, 0.0, 4.0, 12),
            (8, EqFilterType::HighShelf, 9_000.0, -2.5, 0.8, 12),
            (9, EqFilterType::LowPass, 16_000.0, 0.0, 0.7, 48),
        ] {
            let mut config = eq.get_band_config(index).unwrap();
            config.filter_type = filter_type;
            config.frequency_hz = frequency_hz;
            config.gain_db = gain_db;
            config.q = q;
            config.slope_db_per_octave = slope;
            eq.set_band_config(index, config);
        }
        eq.reset();
        eq
    }

    fn tone_and_noise(samples: usize, sample_rate: f64) -> Vec<f32> {
        let mut seed = 0x1234_5678_u32;
        (0..samples)
            .map(|n| {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let noise = (seed >> 8) as f32 / (1 << 24) as f32 - 0.5;
                let t = n as f64 / sample_rate;
                0.2 * noise + (0.3 * (2.0 * PI * 440.0 * t).sin()) as f32
            })
            .collect()
    }

    /// FNV-1a over the output bits of a fixed multi-band run on a fresh EQ. The
    /// constant was recorded before `reset` started clearing filter memory. A
    /// fresh EQ holds no memory to clear, so this proves only that construction,
    /// configuration and a first reset still give the same output.
    #[test]
    fn test_fresh_eq_output_for_fixed_finite_input_is_bit_identical_across_the_reset_fix() {
        let sample_rate = 48_000.0;
        let mut eq = multi_band_eq(sample_rate);
        let input = tone_and_noise(4096, sample_rate);
        let mut block = input.clone();
        eq.process_block_inplace(&mut block[..2048]);
        let sample_path: Vec<f32> = input[2048..]
            .iter()
            .map(|sample| eq.process_sample(*sample))
            .collect();
        block[2048..].copy_from_slice(&sample_path);

        let hash = block
            .iter()
            .fold(0xcbf2_9ce4_8422_2325_u64, |hash, sample| {
                (hash ^ u64::from(sample.to_bits())).wrapping_mul(0x0000_0100_0000_01b3)
            });
        // Updated for Vicanek (2016) Nyquist-matched 9 kHz HighShelf and
        // Section 4.1 16 kHz LowPass (zero near-Nyquist passband overshoot)
        // in `SvfSection` (previously RBJ 1_257_022_541_975_953_709).
        assert_eq!(hash, 5_890_703_985_159_237_605);
    }

    /// Before the fix a reset with unchanged settings left the filters running,
    /// so it was the same as not resetting. After it, the first samples restart
    /// from silence while the settled output is unchanged.
    #[test]
    fn test_reset_after_audio_restarts_the_filters_and_keeps_the_settled_output() {
        let sample_rate = 48_000.0;
        let warm = tone_and_noise(4096, sample_rate);
        let next: Vec<f32> = tone_and_noise(12_288, sample_rate)[4096..].to_vec();

        let mut reset_eq = multi_band_eq(sample_rate);
        let mut continuing = multi_band_eq(sample_rate); // the pre-fix reset behaviour
        let mut fresh = multi_band_eq(sample_rate);
        reset_eq.process_block_inplace(&mut warm.clone());
        continuing.process_block_inplace(&mut warm.clone());
        reset_eq.reset();

        let (mut after_reset, mut after_continuing, mut after_fresh) =
            (next.clone(), next.clone(), next.clone());
        reset_eq.process_block_inplace(&mut after_reset);
        continuing.process_block_inplace(&mut after_continuing);
        fresh.process_block_inplace(&mut after_fresh);

        // Reset means "as new": the same bits as an EQ that never saw the warm-up.
        assert_eq!(after_reset, after_fresh);
        // The start-up differs from the stale-memory run, so the clear is real.
        assert!(after_reset[..64]
            .iter()
            .zip(&after_continuing[..64])
            .any(|(a, b)| (a - b).abs() > 1.0e-4));
        // The settled tail agrees with the pre-fix behaviour.
        let tail = after_reset.len() - 4096..;
        let worst = after_reset[tail.clone()]
            .iter()
            .zip(&after_continuing[tail])
            .fold(0.0_f32, |worst, (a, b)| worst.max((a - b).abs()));
        assert!(worst < 1.0e-4, "settled output moved by {worst}");
    }

    #[test]
    fn test_reset_clears_filter_memory_so_a_nan_does_not_survive() {
        let mut eq = ParametricEQ::new(48_000.0);
        eq.set_band_gain(4, 6.0);
        let mut poisoned = [0.1_f32; 64];
        poisoned[10] = f32::NAN;
        eq.process_block_inplace(&mut poisoned);
        let mut latched = [0.1_f32; 64];
        eq.process_block_inplace(&mut latched);
        assert!(
            latched.iter().any(|s| !s.is_finite()),
            "premise: NaN latches"
        );

        // The DSP thread calls this when it contains a NaN, so it must not allocate.
        crate::test_alloc::assert_no_allocations("ParametricEQ::reset", || eq.reset());

        let mut after = [0.1_f32; 64];
        eq.process_block_inplace(&mut after);
        assert!(after.iter().all(|s| s.is_finite()));
        assert!(eq.is_enabled());
    }

    #[test]
    #[ignore = "release-mode EQ cost measurement"]
    fn benchmark_parametric_eq_filter_types() {
        use std::hint::black_box;
        use std::time::Instant;

        const SAMPLES: usize = 2_000_000;
        fn elapsed(mut eq: ParametricEQ) -> std::time::Duration {
            let started = Instant::now();
            for index in 0..SAMPLES {
                black_box(eq.process_sample(black_box((index as f32 * 0.013).sin())));
            }
            started.elapsed()
        }

        let default_elapsed = elapsed(ParametricEQ::new(48_000.0));
        let mut steep = ParametricEQ::new(48_000.0);
        let mut config = steep.get_band_config(0).unwrap();
        config.filter_type = EqFilterType::HighPass;
        config.slope_db_per_octave = 48;
        steep.set_band_config(0, config);
        steep.reset();
        let steep_elapsed = elapsed(steep);
        println!(
            "eq default={:.2} ns/sample one-48dB-pass={:.2} ns/sample ratio={:.2}",
            default_elapsed.as_nanos() as f64 / SAMPLES as f64,
            steep_elapsed.as_nanos() as f64 / SAMPLES as f64,
            steep_elapsed.as_secs_f64() / default_elapsed.as_secs_f64()
        );
    }

    #[test]
    fn non_finite_band_edits_are_ignored() {
        let mut eq = ParametricEQ::new(48_000.0);
        let before = eq.get_band_config(3).unwrap();
        eq.set_band_gain(3, f64::NAN);
        eq.set_band_frequency(3, f64::INFINITY);
        eq.set_band_q(3, f64::NAN);
        let mut config = before;
        config.gain_db = f64::NAN;
        eq.set_band_config(3, config);
        assert_eq!(eq.get_band_config(3).unwrap(), before);

        let mut block = vec![0.1_f32; 4_800];
        eq.process_block_inplace(&mut block);
        assert!(block.iter().all(|sample| sample.is_finite()));
    }

    #[test]
    fn dynamic_eq_disabled_or_zero_range_is_bit_exact_with_static() {
        let sample_rate = 48_000.0;
        let input = tone_and_noise(4_096, sample_rate);

        let mut static_eq = ParametricEQ::new(sample_rate);
        static_eq.set_band_frequency(2, 200.0);
        static_eq.set_band_gain(2, -3.0);
        static_eq.set_band_q(2, 1.5);
        static_eq.set_band_gain(0, 2.0);
        static_eq.set_band_gain(9, -1.5);
        static_eq.reset();

        let mut dyn_disabled = ParametricEQ::new(sample_rate);
        for band in 0..NUM_BANDS {
            dyn_disabled.set_band_config(band, static_eq.get_band_config(band).unwrap());
        }
        let mut cfg = dyn_disabled.get_band_config(2).unwrap();
        cfg.dynamic_enabled = false;
        cfg.dynamic_threshold_db = -40.0;
        cfg.dynamic_range_db = -12.0;
        dyn_disabled.set_band_config(2, cfg);
        dyn_disabled.reset();

        let mut dyn_zero_range = ParametricEQ::new(sample_rate);
        for band in 0..NUM_BANDS {
            dyn_zero_range.set_band_config(band, static_eq.get_band_config(band).unwrap());
        }
        let mut cfg_zero = dyn_zero_range.get_band_config(2).unwrap();
        cfg_zero.dynamic_enabled = true;
        cfg_zero.dynamic_threshold_db = -40.0;
        cfg_zero.dynamic_range_db = 0.0;
        dyn_zero_range.set_band_config(2, cfg_zero);
        dyn_zero_range.reset();

        let mut a = input.clone();
        let mut b = input.clone();
        let mut c = input;
        static_eq.process_block_inplace(&mut a);
        dyn_disabled.process_block_inplace(&mut b);
        dyn_zero_range.process_block_inplace(&mut c);

        for i in 0..a.len() {
            assert_eq!(a[i].to_bits(), b[i].to_bits(), "disabled mismatch at {i}");
            assert_eq!(a[i].to_bits(), c[i].to_bits(), "zero-range mismatch at {i}");
        }
        assert_eq!(dyn_disabled.dynamic_gains_db(), [0.0; NUM_BANDS]);
        assert_eq!(dyn_zero_range.dynamic_gains_db(), [0.0; NUM_BANDS]);
    }

    #[test]
    fn dynamic_eq_mud_tamer_attenuates_loud_200hz_only() {
        let sample_rate = 48_000.0;
        let make_eq = || {
            let mut eq = ParametricEQ::new(sample_rate);
            let mut cfg = eq.get_band_config(1).unwrap();
            cfg.filter_type = EqFilterType::Bell;
            cfg.frequency_hz = 200.0;
            cfg.gain_db = 0.0;
            cfg.q = 2.0;
            cfg.dynamic_enabled = true;
            cfg.dynamic_threshold_db = -24.0;
            cfg.dynamic_range_db = -6.0;
            cfg.dynamic_attack_ms = 5.0;
            cfg.dynamic_release_ms = 50.0;
            eq.set_band_config(1, cfg);
            eq.reset();
            eq
        };

        let measure_rms_db = |freq_hz: f64, amplitude: f32| -> (f64, f32) {
            let mut eq = make_eq();
            let total = 24_000;
            let settle = 12_000;
            let mut in_sq = 0.0_f64;
            let mut out_sq = 0.0_f64;
            let mut block = Vec::with_capacity(total);
            for n in 0..total {
                let s = (2.0 * PI * freq_hz * n as f64 / sample_rate).sin() as f32 * amplitude;
                block.push(s);
            }
            let input = block.clone();
            eq.process_block_inplace(&mut block);
            for n in settle..total {
                in_sq += f64::from(input[n]) * f64::from(input[n]);
                out_sq += f64::from(block[n]) * f64::from(block[n]);
            }
            let gain_db = 10.0 * (out_sq / in_sq.max(1.0e-30)).log10();
            (gain_db, eq.dynamic_gains_db()[1])
        };

        // Loud 200 Hz (~ -9 dBFS RMS, well above -24 dB threshold) -> cut ~ -6 dB.
        let (loud_200_gain, loud_200_meter) = measure_rms_db(200.0, 0.5);
        assert!(
            (loud_200_gain + 6.0).abs() < 0.75,
            "expected ~-6 dB cut on loud 200 Hz, got {loud_200_gain:.2} dB"
        );
        assert!(
            (loud_200_meter + 6.0).abs() < 0.2,
            "expected meter near -6 dB, got {loud_200_meter:.2} dB"
        );

        // Quiet 200 Hz (~ -43 dBFS RMS, well below -24 dB threshold) -> untouched.
        let (quiet_200_gain, quiet_200_meter) = measure_rms_db(200.0, 0.01);
        assert!(
            quiet_200_gain.abs() < 0.1,
            "expected quiet 200 Hz untouched, got {quiet_200_gain:.3} dB"
        );
        assert!(quiet_200_meter.abs() < 1.0e-3);

        // Loud 3 kHz tone is far from the 200 Hz sidechain bandpass -> unaffected.
        let (loud_3k_gain, loud_3k_meter) = measure_rms_db(3_000.0, 0.5);
        assert!(
            loud_3k_gain.abs() < 0.2,
            "expected loud 3 kHz unaffected, got {loud_3k_gain:.3} dB"
        );
        assert!(loud_3k_meter.abs() < 0.1);
    }

    #[test]
    fn dynamic_eq_supports_positive_boost_and_shelves() {
        let sample_rate = 48_000.0;
        for (band, filter_type, freq_hz, range_db) in [
            (0, EqFilterType::LowShelf, 150.0, -6.0),
            (9, EqFilterType::HighShelf, 6_000.0, 6.0),
        ] {
            let mut eq = ParametricEQ::new(sample_rate);
            let mut cfg = eq.get_band_config(band).unwrap();
            cfg.filter_type = filter_type;
            cfg.frequency_hz = freq_hz;
            cfg.dynamic_enabled = true;
            cfg.dynamic_threshold_db = -24.0;
            cfg.dynamic_range_db = range_db;
            cfg.dynamic_attack_ms = 5.0;
            cfg.dynamic_release_ms = 50.0;
            eq.set_band_config(band, cfg);
            eq.reset();

            let probe_hz = if filter_type == EqFilterType::LowShelf {
                80.0
            } else {
                10_000.0
            };
            let mut block: Vec<f32> = (0..16_000)
                .map(|n| (2.0 * PI * probe_hz * n as f64 / sample_rate).sin() as f32 * 0.4)
                .collect();
            eq.process_block_inplace(&mut block);
            let meter = eq.dynamic_gains_db()[band];
            assert!(
                (meter - range_db as f32).abs() < 0.5,
                "band={band} type={filter_type:?} expected meter near {range_db}, got {meter}"
            );
        }
    }

    #[test]
    fn dynamic_eq_threshold_crossing_is_click_free_and_subnormals_stay_finite() {
        let sample_rate = 48_000.0;
        let mut eq = ParametricEQ::new(sample_rate);
        let mut cfg = eq.get_band_config(1).unwrap();
        cfg.filter_type = EqFilterType::Bell;
        cfg.frequency_hz = 200.0;
        cfg.q = 2.0;
        cfg.dynamic_enabled = true;
        cfg.dynamic_threshold_db = -24.0;
        cfg.dynamic_range_db = -12.0;
        cfg.dynamic_attack_ms = 10.0;
        cfg.dynamic_release_ms = 80.0;
        eq.set_band_config(1, cfg);
        eq.reset();

        let mut output = Vec::with_capacity(24_000);
        let mut prev = 0.0_f32;
        let mut max_step = 0.0_f32;
        for n in 0..24_000 {
            let amp = if (4_800..14_400).contains(&n) {
                0.5_f32
            } else {
                0.02_f32
            };
            let input = (2.0 * PI * 200.0 * n as f64 / sample_rate).sin() as f32 * amp;
            let sample = eq.process_sample(input);
            assert!(sample.is_finite());
            if n != 4_800 && n != 14_400 {
                max_step = max_step.max((sample - prev).abs());
            }
            prev = sample;
            output.push(sample);
        }
        assert!(
            max_step < 0.08,
            "unexpected dynamic EQ zipper step {max_step}"
        );

        // 10,000 samples of silence and subnormals must stay finite and return meter to 0.
        for n in 0..10_000 {
            let tiny = if n % 2 == 0 {
                0.0
            } else {
                f32::MIN_POSITIVE * 0.5
            };
            let out = eq.process_sample(tiny);
            assert!(out.is_finite());
        }
        assert!(eq.dynamic_gains_db()[1].abs() < 0.5);
    }

    #[test]
    fn dynamic_eq_processing_does_not_allocate() {
        let sample_rate = 48_000.0;
        let mut eq = ParametricEQ::new(sample_rate);
        let mut cfg = eq.get_band_config(1).unwrap();
        cfg.filter_type = EqFilterType::Bell;
        cfg.frequency_hz = 200.0;
        cfg.dynamic_enabled = true;
        cfg.dynamic_threshold_db = -24.0;
        cfg.dynamic_range_db = -6.0;
        eq.set_band_config(1, cfg);
        eq.reset();

        let mut block = [0.25_f32; 480];
        crate::test_alloc::assert_no_allocations("dynamic EQ process_block_inplace", || {
            for _ in 0..10 {
                eq.process_block_inplace(&mut block);
            }
            let _ = eq.dynamic_gains_db();
        });
    }

    #[test]
    fn dynamic_delta_db_soft_knee_is_c2_smooth() {
        let threshold_db = -20.0;
        let step = 0.01;

        assert_eq!(
            EqBand::compute_dynamic_delta_db(0.0, threshold_db, 0.0),
            0.0
        );
        assert_eq!(
            EqBand::compute_dynamic_delta_db(f64::NAN, threshold_db, -6.0),
            0.0
        );
        assert_eq!(
            EqBand::compute_dynamic_delta_db(f64::INFINITY, threshold_db, -6.0),
            0.0
        );

        for range_db in [-1.5_f64, -3.0, -6.0, 9.0] {
            let abs_range = range_db.abs();
            let w = DYNAMIC_KNEE_DB.min(abs_range);
            let sign = range_db.signum();

            // Far below threshold => 0.0, far above threshold => range_db.
            assert_eq!(
                EqBand::compute_dynamic_delta_db(threshold_db - 20.0, threshold_db, range_db),
                0.0
            );
            assert_eq!(
                EqBand::compute_dynamic_delta_db(threshold_db + 25.0, threshold_db, range_db),
                range_db
            );

            let start_over = -10.0;
            let steps = 3_000;
            let mut prev_mag = sign
                * EqBand::compute_dynamic_delta_db(
                    threshold_db + start_over,
                    threshold_db,
                    range_db,
                );
            let mut prev_slope: Option<f64> = None;
            let mut prev_curv: Option<f64> = None;

            for i in 1..=steps {
                let over = start_over + i as f64 * step;
                let delta =
                    EqBand::compute_dynamic_delta_db(threshold_db + over, threshold_db, range_db);
                let mag = sign * delta;
                assert!(
                    (-1.0e-12..=abs_range + 1.0e-12).contains(&mag),
                    "range={range_db} over={over}: mag={mag} out of [0, {abs_range}]"
                );
                let slope = (mag - prev_mag) / step;
                assert!(
                    (-1.0e-6..=1.0 + 1.0e-6).contains(&slope),
                    "range={range_db} over={over}: slope={slope} out of [0, 1]"
                );
                if let Some(ps) = prev_slope {
                    let curv = (slope - ps) / step;
                    let max_curv = 1.5 / w + 1.0e-4;
                    assert!(
                        curv.abs() <= max_curv,
                        "range={range_db} over={over}: curvature |{curv}| > {max_curv}"
                    );
                    if let Some(pc) = prev_curv {
                        let curv_jump = (curv - pc).abs();
                        let max_curv_jump = 6.0 * step / (w * w) + 1.0e-4;
                        assert!(
                            curv_jump <= max_curv_jump,
                            "range={range_db} over={over}: C2 discontinuity curv_jump={curv_jump} > {max_curv_jump}"
                        );
                    }
                    let mid_over = over - 0.5 * step;
                    if mid_over < 0.5 * abs_range - step {
                        assert!(
                            slope >= ps - 1.0e-6,
                            "range={range_db} over={over}: rising knee slope not monotonic ({ps} -> {slope})"
                        );
                    } else if mid_over > 0.5 * abs_range + step {
                        assert!(
                            slope <= ps + 1.0e-6,
                            "range={range_db} over={over}: falling knee slope not monotonic ({ps} -> {slope})"
                        );
                    }
                    prev_curv = Some(curv);
                }
                prev_mag = mag;
                prev_slope = Some(slope);
            }
        }
    }

    #[test]
    fn dynamic_eq_fast_attack_large_range_step_is_smooth_and_converges() {
        let sample_rate = 48_000.0;
        let mut eq = ParametricEQ::new(sample_rate);
        let mut cfg = eq.get_band_config(1).unwrap();
        cfg.filter_type = EqFilterType::Bell;
        cfg.frequency_hz = 200.0;
        cfg.q = 2.0;
        cfg.dynamic_enabled = true;
        cfg.dynamic_threshold_db = -30.0;
        cfg.dynamic_range_db = -12.0;
        cfg.dynamic_attack_ms = 2.0;
        cfg.dynamic_release_ms = 50.0;
        eq.set_band_config(1, cfg);
        eq.reset();

        let mut prev = [0.0_f32; 2];
        let mut max_d2 = 0.0_f32;
        let mut max_abs = 0.0_f32;
        for n in 0..19_200 {
            let amp = if n >= 2_400 { 0.5_f32 } else { 0.005_f32 };
            let input = (2.0 * PI * 200.0 * n as f64 / sample_rate).sin() as f32 * amp;
            let out = eq.process_sample(input);
            assert!(out.is_finite(), "non-finite output at sample {n}");
            max_abs = max_abs.max(out.abs());
            if n > 2_402 {
                let d2 = (out - 2.0 * prev[0] + prev[1]).abs();
                max_d2 = max_d2.max(d2);
            }
            prev = [out, prev[0]];
        }
        assert!(max_abs < 1.0, "output exceeded bound: {max_abs}");
        assert!(
            max_d2 < 0.03,
            "fast-attack dynamic EQ max 2nd-diff too large: {max_d2}"
        );
        let settled_gain = eq.dynamic_gains_db()[1];
        assert!(
            (settled_gain + 12.0).abs() < 0.25,
            "expected dynamic meter near -12 dB, got {settled_gain}"
        );
        // Active filter coefficients converge to the configured target response.
        let active_db = eq.bands[1].sections[0].magnitude_response_db(200.0);
        let target_db = eq.bands[1].sections[0].target_magnitude_response_db(200.0);
        assert!(
            (active_db - target_db).abs() < 1.0e-9,
            "expected active response {active_db} dB to match target {target_db} dB"
        );
    }

    #[test]
    fn dynamic_eq_power_envelope_decays_at_exact_amplitude_time_constant() {
        let sample_rate = 48_000.0;
        let release_ms = 50.0;
        let mut eq = ParametricEQ::new(sample_rate);
        let mut cfg = eq.get_band_config(1).unwrap();
        cfg.filter_type = EqFilterType::Bell;
        cfg.frequency_hz = 1_000.0;
        cfg.q = 1.5;
        cfg.dynamic_enabled = true;
        cfg.dynamic_threshold_db = -30.0;
        cfg.dynamic_range_db = -6.0;
        cfg.dynamic_attack_ms = 10.0;
        cfg.dynamic_release_ms = release_ms;
        eq.set_band_config(1, cfg);
        eq.reset();

        // Charge detector envelope directly and feed exact silence so the
        // BandPass ring-down does not confound pure exponential release timing.
        let initial_power = 0.25_f64;
        eq.bands[1].env_sq = initial_power;
        let initial_db = 10.0 * initial_power.log10();

        let tau_samples = (release_ms / 1000.0 * sample_rate).round() as usize;
        for _ in 0..tau_samples {
            eq.bands[1].update_dynamic_detector(0.0);
        }
        let after_1_tau_db = 10.0 * eq.bands[1].env_sq.max(DYNAMIC_LEVEL_FLOOR_SQ).log10();
        let expected_1_tau_drop_db = 20.0 / std::f64::consts::LN_10; // 8.6858896 dB
        assert!(
            ((initial_db - after_1_tau_db) - expected_1_tau_drop_db).abs() < 0.05,
            "1-tau drop was {} dB (expected ~{expected_1_tau_drop_db} dB)",
            initial_db - after_1_tau_db
        );

        for _ in 0..tau_samples {
            eq.bands[1].update_dynamic_detector(0.0);
        }
        let after_2_tau_db = 10.0 * eq.bands[1].env_sq.max(DYNAMIC_LEVEL_FLOOR_SQ).log10();
        assert!(
            ((initial_db - after_2_tau_db) - 2.0 * expected_1_tau_drop_db).abs() < 0.05,
            "2-tau drop was {} dB (expected ~{} dB)",
            initial_db - after_2_tau_db,
            2.0 * expected_1_tau_drop_db
        );
    }

    #[test]
    fn dynamic_eq_full_eq_reenable_clears_stale_dynamic_gain_and_detector() {
        let sample_rate = 48_000.0;
        let mut eq = ParametricEQ::new(sample_rate);
        let mut cfg = eq.get_band_config(1).unwrap();
        cfg.filter_type = EqFilterType::Bell;
        cfg.frequency_hz = 200.0;
        cfg.q = 2.0;
        cfg.dynamic_enabled = true;
        cfg.dynamic_threshold_db = -30.0;
        cfg.dynamic_range_db = -6.0;
        cfg.dynamic_attack_ms = 5.0;
        cfg.dynamic_release_ms = 200.0;
        eq.set_band_config(1, cfg);
        eq.reset();

        // Drive strong dynamic attenuation on band 1.
        for n in 0..4_800 {
            let x = (2.0 * PI * 200.0 * n as f64 / sample_rate).sin() as f32 * 0.4;
            let _ = eq.process_sample(x);
        }
        assert!(eq.dynamic_gains_db()[1] < -3.0);

        // Full bypass and let disable fade finish.
        eq.set_enabled(false);
        for _ in 0..256 {
            let _ = eq.process_sample(0.0);
        }

        // Re-enable from full bypass: stale dynamic gain and envelope must be cleared.
        eq.set_enabled(true);
        assert_eq!(eq.dynamic_gains_db()[1], 0.0);
        assert_eq!(eq.bands[1].env_sq, 0.0);
        assert!(eq.bands[1].sections[0].magnitude_response_db(200.0).abs() < 1e-9);
    }

    #[test]
    fn dynamic_eq_low_frequency_voiced_transient_bursts_are_click_free() {
        let sample_rate = 48_000.0;
        let total_samples = 24_000_usize; // 0.5 s

        // Build a 120 Hz voiced fundamental combined with sharp periodic
        // low-frequency transient bursts (2 ms raised-cosine rise/fall edges).
        let input: Vec<f32> = (0..total_samples)
            .map(|n| {
                let t = n as f64 / sample_rate;
                let voiced_120 = 0.12 * (2.0 * PI * 120.0 * t).sin();
                let phase_in_cycle = n % 4_000;
                let burst_env = if (600..1_800).contains(&phase_in_cycle) {
                    let local = phase_in_cycle - 600;
                    if local < 96 {
                        0.5 * (1.0 - (PI * local as f64 / 96.0).cos())
                    } else if local >= 1_200 - 96 {
                        let tail = 1_200 - local;
                        0.5 * (1.0 - (PI * tail as f64 / 96.0).cos())
                    } else {
                        1.0
                    }
                } else {
                    0.0
                };
                let burst = burst_env
                    * (0.50 * (2.0 * PI * 120.0 * t).sin() + 0.12 * (2.0 * PI * 240.0 * t).sin());
                (voiced_120 + burst) as f32
            })
            .collect();

        let max_input_step = input
            .windows(2)
            .map(|w| (w[1] - w[0]).abs())
            .fold(0.0_f32, f32::max);

        for (band_index, filter_type, freq_hz, q, range_db, min_expected_cut_db) in [
            (1, EqFilterType::Bell, 120.0, 1.8, -12.0, -8.0),
            (0, EqFilterType::LowShelf, 150.0, 0.707, -9.0, -6.5),
        ] {
            let mut eq = ParametricEQ::new(sample_rate);
            let mut cfg = eq.get_band_config(band_index).unwrap();
            cfg.filter_type = filter_type;
            cfg.frequency_hz = freq_hz;
            cfg.gain_db = 0.0;
            cfg.q = q;
            cfg.dynamic_enabled = true;
            cfg.dynamic_threshold_db = -18.0;
            cfg.dynamic_range_db = range_db;
            cfg.dynamic_attack_ms = 2.0;
            cfg.dynamic_release_ms = 25.0;
            eq.set_band_config(band_index, cfg);
            eq.reset();

            let mut prev = [0.0_f32; 2];
            let mut max_abs = 0.0_f32;
            let mut max_output_step = 0.0_f32;
            let mut max_boundary_step = 0.0_f32;
            let mut max_interior_step = 0.0_f32;
            let mut max_boundary_d2 = 0.0_f32;
            let mut max_interior_d2 = 0.0_f32;
            let mut deepest_cut_db = 0.0_f32;
            let mut highest_released_db = f32::NEG_INFINITY;

            for (n, &x) in input.iter().enumerate() {
                let y = eq.process_sample(x);
                assert!(
                    y.is_finite(),
                    "non-finite output for {filter_type:?} at sample {n}"
                );
                max_abs = max_abs.max(y.abs());

                let dyn_db = eq.dynamic_gains_db()[band_index];
                deepest_cut_db = deepest_cut_db.min(dyn_db);
                if n >= 3_800 && n % 4_000 == 3_800 {
                    highest_released_db = highest_released_db.max(dyn_db);
                }

                if n >= 1 {
                    let step = (y - prev[0]).abs();
                    max_output_step = max_output_step.max(step);
                    let is_update_boundary = n % DYNAMIC_UPDATE_INTERVAL as usize <= 1;
                    if is_update_boundary {
                        max_boundary_step = max_boundary_step.max(step);
                    } else {
                        max_interior_step = max_interior_step.max(step);
                    }
                    if n >= 2 {
                        let d2 = (y - 2.0 * prev[0] + prev[1]).abs();
                        if is_update_boundary {
                            max_boundary_d2 = max_boundary_d2.max(d2);
                        } else {
                            max_interior_d2 = max_interior_d2.max(d2);
                        }
                    }
                }
                prev = [y, prev[0]];
            }

            assert!(
                deepest_cut_db < min_expected_cut_db,
                "{filter_type:?}: expected deep dynamic cut < {min_expected_cut_db} dB, got {deepest_cut_db:.2} dB"
            );
            assert!(
                highest_released_db > -3.5,
                "{filter_type:?}: expected dynamic cut to release between bursts, got {highest_released_db:.2} dB"
            );
            assert!(
                max_abs < 1.0,
                "{filter_type:?}: output exceeded bound: {max_abs}"
            );
            assert!(
                max_output_step <= max_input_step * 1.5 + 0.005,
                "{filter_type:?}: output step {max_output_step} exceeded input slope bound (max_input_step={max_input_step})"
            );
            assert!(
                max_boundary_step <= max_interior_step * 1.25 + 0.002,
                "{filter_type:?}: 16-sample boundary stair-step detected: boundary={max_boundary_step}, interior={max_interior_step}"
            );
            assert!(
                max_boundary_d2 < 0.015 && max_boundary_d2 <= max_interior_d2 * 4.0 + 1.0e-3,
                "{filter_type:?}: 16-sample boundary curvature click detected: boundary_d2={max_boundary_d2}, interior_d2={max_interior_d2}"
            );
        }
    }
}
