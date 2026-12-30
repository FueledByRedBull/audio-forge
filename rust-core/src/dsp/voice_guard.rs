//! Opt-in realtime transient and speech-preservation guard stage.
//!
//! Provides three independent, default-off DSP safeguards designed to complement
//! neural noise suppressors (such as RNNoise) without changing existing behavior
//! when disabled:
//!
//! 1. **Click ducking**: High-frequency transient detector (>1 kHz) paired with a
//!    fixed 2.0 ms preallocated lookahead delay line. When disabled, audio skips
//!    the delay line entirely for zero added latency and bit-exact passthrough.
//! 2. **Pop guard**: Low-frequency (<120 Hz) plosive-to-mid-band ratio detector
//!    driving a smooth 2nd-order Cytomic ZDF SVF high-pass filter toward
//!    `pop_max_hpf_hz` (fast ~2 ms attack, smooth ~60 ms release).
//! 3. **Speech-protection dry blend**: During confirmed speech, caps suppressor
//!    over-attenuation relative to the dry RMS envelope by blending in a small
//!    amount of pause-cleaned dry signal (4-band fixed-coefficient noise-floor
//!    cleaner learned during confirmed silence `speech_confidence < 0.15`).
//!
//! All processing methods are strictly realtime-safe: zero heap allocation,
//! zero locks, zero logging, denormal-flushed, and finite-sanitized.

use super::util::{time_constant_to_coeff, unit_or, AUDIO_FLOOR_LINEAR, AUDIO_FLOOR_POWER};
use std::f64::consts::{PI, SQRT_2};

const DEFAULT_SAMPLE_RATE: f64 = 48_000.0;
const DENORMAL_FLOOR_F64: f64 = 1e-100;
const DENORMAL_FLOOR_F32: f32 = 1e-30;
const MAX_FILTER_NYQUIST_FRACTION: f64 = 0.45;
const MIN_FILTER_HZ: f64 = 10.0;

/// Fixed click-ducking lookahead window in milliseconds.
pub const CLICK_LOOKAHEAD_MS: f64 = 2.0;
/// Maximum preallocated lookahead buffer length (2.0 ms at 192 kHz = 384 samples).
/// Sample rates above 192 kHz are gracefully capped at this length.
const MAX_CLICK_LOOKAHEAD_SAMPLES: usize = 384;

const CLICK_MAX_ATTENUATION_DEFAULT_DB: f32 = 12.0;
const CLICK_MAX_ATTENUATION_MIN_DB: f32 = 0.0;
const CLICK_MAX_ATTENUATION_MAX_DB: f32 = 18.0;
const CLICK_HP_DEFAULT_HZ: f32 = 1500.0;
const CLICK_HP_MIN_HZ: f32 = 1000.0;
const CLICK_HP_MAX_HZ: f32 = 4000.0;

const CLICK_FAST_ATTACK_MS: f64 = 0.1;
const CLICK_FAST_RELEASE_MS: f64 = 4.0;
const CLICK_SLOW_ATTACK_MS: f64 = 60.0;
const CLICK_SLOW_RELEASE_MS: f64 = 120.0;
const CLICK_GAIN_ATTACK_MS: f64 = 0.3;
const CLICK_GAIN_RELEASE_MS: f64 = 12.0;
const CLICK_HOLD_MS: f64 = 1.5;
const CLICK_BASELINE_FLOOR: f64 = 0.003;
const CLICK_MIN_TRIGGER_LINEAR: f64 = 0.015;
const CLICK_RATIO_THRESHOLD_DB: f64 = 8.0;
const CLICK_RATIO_SLOPE: f64 = 1.2;

const POP_BASE_HPF_DEFAULT_HZ: f32 = 65.0;
const POP_BASE_HPF_MIN_HZ: f32 = 20.0;
const POP_BASE_HPF_MAX_HZ: f32 = 100.0;
const POP_MAX_HPF_DEFAULT_HZ: f32 = 150.0;
const POP_MAX_HPF_MIN_HZ: f32 = 80.0;
const POP_MAX_HPF_MAX_HZ: f32 = 220.0;

const POP_DETECT_LP_HZ: f64 = 120.0;
const POP_DETECT_MID_HZ: f64 = 790.0;
const POP_DETECT_MID_Q: f64 = 0.5;
const POP_ENV_ATTACK_MS: f64 = 1.5;
const POP_ENV_RELEASE_MS: f64 = 25.0;
const POP_ATTACK_MS: f64 = 2.0;
const POP_RELEASE_MS: f64 = 60.0;
const POP_MID_FLOOR: f64 = 0.005;
const POP_MIN_LOW_LINEAR: f64 = 0.02;
const POP_RATIO_START: f64 = 1.2;
const POP_RATIO_FULL: f64 = 4.0;
const POP_CUTOFF_RECALC_EPS_HZ: f64 = 0.02;

const SPEECH_MAX_ATTENUATION_DEFAULT_DB: f32 = 15.0;
const SPEECH_MAX_ATTENUATION_MIN_DB: f32 = 3.0;
const SPEECH_MAX_ATTENUATION_MAX_DB: f32 = 30.0;
const SPEECH_CONF_THRESHOLD_DEFAULT: f32 = 0.5;
const SPEECH_CONF_THRESHOLD_MIN: f32 = 0.1;
const SPEECH_CONF_THRESHOLD_MAX: f32 = 0.95;
const SPEECH_SILENCE_LEARN_MAX_CONF: f32 = 0.15;

const SPEECH_SPLIT_HZ: [f64; 3] = [200.0, 800.0, 3000.0];
const SPEECH_NOISE_LEARN_MS: f64 = 120.0;
const SPEECH_RMS_ATTACK_MS: f64 = 5.0;
const SPEECH_RMS_RELEASE_MS: f64 = 40.0;
const SPEECH_BAND_GAIN_SMOOTH_MS: f64 = 5.0;
const SPEECH_GATE_ATTACK_MS: f64 = 8.0;
const SPEECH_GATE_RELEASE_MS: f64 = 35.0;
const SPEECH_BLEND_ATTACK_MS: f64 = 4.0;
const SPEECH_BLEND_RELEASE_MS: f64 = 25.0;
const SPEECH_NOISE_OVERSUB: f64 = 2.5;
const SPEECH_BAND_GAIN_FLOOR: f64 = 0.05;
const SPEECH_BLEND_FLUSH_EPS: f64 = 1e-5;
const SPEECH_GATE_FLUSH_EPS: f64 = 1e-5;

const AUDIO_FLOOR_LINEAR_F64: f64 = AUDIO_FLOOR_LINEAR as f64;
const AUDIO_FLOOR_POWER_F64: f64 = AUDIO_FLOOR_POWER as f64;

#[inline]
fn sanitized_sample_rate(sample_rate: f64) -> f64 {
    if sample_rate.is_finite() && sample_rate > 0.0 {
        sample_rate
    } else {
        DEFAULT_SAMPLE_RATE
    }
}

#[inline]
fn clamp_or(value: f32, fallback: f32, min: f32, max: f32) -> f32 {
    if value.is_finite() {
        value.clamp(min, max)
    } else {
        fallback
    }
}

#[inline]
fn sanitize_f32(x: f32) -> f32 {
    if x.is_finite() && x.abs() >= DENORMAL_FLOOR_F32 {
        x
    } else {
        0.0
    }
}

#[inline]
fn flush_denormal_f64(x: f64) -> f64 {
    if x.is_finite() && x.abs() >= DENORMAL_FLOOR_F64 {
        x
    } else {
        0.0
    }
}

#[inline]
fn smooth_one_pole(current: f64, target: f64, coeff: f64) -> f64 {
    flush_denormal_f64(coeff * current + (1.0 - coeff) * target)
}

#[inline]
fn db_to_linear_f64(db: f64) -> f64 {
    10.0_f64.powf(db / 20.0)
}

#[inline]
fn lowpass_one_pole_alpha(cutoff_hz: f64, sample_rate: f64) -> f64 {
    let clamped = cutoff_hz.clamp(MIN_FILTER_HZ, (0.4 * sample_rate).max(MIN_FILTER_HZ));
    1.0 - (-2.0 * PI * clamped / sample_rate).exp()
}

/// Lightweight 2nd-order Cytomic ZDF State Variable Filter with passive
/// energy-preserving state variables (`ic1eq`, `ic2eq`) for click-free
/// per-sample cutoff modulation.
#[derive(Clone, Copy, Debug)]
struct ZdfSvf2 {
    a1: f64,
    a2: f64,
    a3: f64,
    k: f64,
    cutoff_hz: f64,
    sample_rate: f64,
    ic1eq: f64,
    ic2eq: f64,
}

impl ZdfSvf2 {
    fn new(cutoff_hz: f64, q: f64, sample_rate: f64) -> Self {
        let mut filter = Self {
            a1: 1.0,
            a2: 0.0,
            a3: 0.0,
            k: 1.0 / q.max(1e-4),
            cutoff_hz: 0.0,
            sample_rate,
            ic1eq: 0.0,
            ic2eq: 0.0,
        };
        filter.set_cutoff(cutoff_hz);
        filter
    }

    #[inline]
    fn set_cutoff(&mut self, cutoff_hz: f64) {
        let max_hz = (self.sample_rate * MAX_FILTER_NYQUIST_FRACTION).max(MIN_FILTER_HZ);
        let clamped = if cutoff_hz.is_finite() {
            cutoff_hz.clamp(MIN_FILTER_HZ, max_hz)
        } else {
            self.cutoff_hz.clamp(MIN_FILTER_HZ, max_hz)
        };
        if (clamped - self.cutoff_hz).abs() <= POP_CUTOFF_RECALC_EPS_HZ && self.cutoff_hz > 0.0 {
            return;
        }
        let g = (PI * clamped / self.sample_rate).tan();
        let a1 = 1.0 / (1.0 + g * (g + self.k));
        let a2 = g * a1;
        let a3 = g * a2;
        self.a1 = a1;
        self.a2 = a2;
        self.a3 = a3;
        self.cutoff_hz = clamped;
    }

    #[inline]
    fn reset(&mut self) {
        self.ic1eq = 0.0;
        self.ic2eq = 0.0;
    }

    #[inline]
    fn tick(&mut self, input: f64) -> (f64, f64) {
        let v3 = input - self.ic2eq;
        let v1 = self.a1 * self.ic1eq + self.a2 * v3;
        let v2 = self.ic2eq + self.a2 * self.ic1eq + self.a3 * v3;
        self.ic1eq = flush_denormal_f64(2.0 * v1 - self.ic1eq);
        self.ic2eq = flush_denormal_f64(2.0 * v2 - self.ic2eq);
        (v1, v2)
    }

    #[inline]
    fn process_lp(&mut self, input: f64) -> f64 {
        let (_, v2) = self.tick(input);
        v2
    }

    #[inline]
    fn process_hp(&mut self, input: f64) -> f64 {
        let (v1, v2) = self.tick(input);
        input - self.k * v1 - v2
    }

    #[inline]
    fn process_bp_0db(&mut self, input: f64) -> f64 {
        let (v1, _) = self.tick(input);
        self.k * v1
    }
}

/// Configuration for [`VoiceGuard`].
///
/// Every feature defaults to `false`, yielding zero added latency and bit-exact
/// passthrough until explicitly opted in.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VoiceGuardConfig {
    /// Enable high-frequency click/transient ducking (adds 2.0 ms lookahead latency).
    pub click_ducking_enabled: bool,
    /// Maximum click ducking attenuation in dB (clamped to `0.0..=18.0`).
    pub click_max_attenuation_db: f32,
    /// High-pass sidechain frequency for click detection in Hz (clamped to `1000.0..=4000.0`).
    pub click_hp_hz: f32,
    /// Enable dynamic low-frequency plosive high-pass guard (zero added latency).
    pub pop_guard_enabled: bool,
    /// Maximum high-pass cutoff reached during a plosive in Hz (clamped to `80.0..=220.0`).
    pub pop_max_hpf_hz: f32,
    /// Resting high-pass cutoff during normal speech in Hz (clamped to `20.0..=100.0`).
    pub pop_base_hpf_hz: f32,
    /// Enable pause-cleaned dry blend capping suppressor attenuation during speech.
    pub speech_protection_enabled: bool,
    /// Maximum allowed suppressor attenuation during confirmed speech in dB (clamped to `3.0..=30.0`).
    pub max_speech_attenuation_db: f32,
    /// Speech confidence threshold enabling protection blend (clamped to `0.1..=0.95`).
    pub speech_confidence_threshold: f32,
}

impl Default for VoiceGuardConfig {
    fn default() -> Self {
        Self {
            click_ducking_enabled: false,
            click_max_attenuation_db: CLICK_MAX_ATTENUATION_DEFAULT_DB,
            click_hp_hz: CLICK_HP_DEFAULT_HZ,
            pop_guard_enabled: false,
            pop_max_hpf_hz: POP_MAX_HPF_DEFAULT_HZ,
            pop_base_hpf_hz: POP_BASE_HPF_DEFAULT_HZ,
            speech_protection_enabled: false,
            max_speech_attenuation_db: SPEECH_MAX_ATTENUATION_DEFAULT_DB,
            speech_confidence_threshold: SPEECH_CONF_THRESHOLD_DEFAULT,
        }
    }
}

impl VoiceGuardConfig {
    /// Return a copy with all numeric fields finite-sanitized and clamped to
    /// their documented operating ranges, with `pop_base_hpf_hz <= pop_max_hpf_hz`.
    pub fn sanitized(self) -> Self {
        let pop_max_hpf_hz = clamp_or(
            self.pop_max_hpf_hz,
            POP_MAX_HPF_DEFAULT_HZ,
            POP_MAX_HPF_MIN_HZ,
            POP_MAX_HPF_MAX_HZ,
        );
        let pop_base_hpf_hz = clamp_or(
            self.pop_base_hpf_hz,
            POP_BASE_HPF_DEFAULT_HZ,
            POP_BASE_HPF_MIN_HZ,
            POP_BASE_HPF_MAX_HZ,
        )
        .min(pop_max_hpf_hz);

        Self {
            click_ducking_enabled: self.click_ducking_enabled,
            click_max_attenuation_db: clamp_or(
                self.click_max_attenuation_db,
                CLICK_MAX_ATTENUATION_DEFAULT_DB,
                CLICK_MAX_ATTENUATION_MIN_DB,
                CLICK_MAX_ATTENUATION_MAX_DB,
            ),
            click_hp_hz: clamp_or(
                self.click_hp_hz,
                CLICK_HP_DEFAULT_HZ,
                CLICK_HP_MIN_HZ,
                CLICK_HP_MAX_HZ,
            ),
            pop_guard_enabled: self.pop_guard_enabled,
            pop_max_hpf_hz,
            pop_base_hpf_hz,
            speech_protection_enabled: self.speech_protection_enabled,
            max_speech_attenuation_db: clamp_or(
                self.max_speech_attenuation_db,
                SPEECH_MAX_ATTENUATION_DEFAULT_DB,
                SPEECH_MAX_ATTENUATION_MIN_DB,
                SPEECH_MAX_ATTENUATION_MAX_DB,
            ),
            speech_confidence_threshold: clamp_or(
                self.speech_confidence_threshold,
                SPEECH_CONF_THRESHOLD_DEFAULT,
                SPEECH_CONF_THRESHOLD_MIN,
                SPEECH_CONF_THRESHOLD_MAX,
            ),
        }
    }
}

/// Realtime-safe, zero-allocation click ducking, plosive pop guard, and
/// speech-protection dry-blend processor.
pub struct VoiceGuard {
    sample_rate: f64,
    config: VoiceGuardConfig,

    // Click ducking state (fixed preallocated 2.0 ms ring up to 192 kHz).
    lookahead_samples: usize,
    delay_buf: [f32; MAX_CLICK_LOOKAHEAD_SAMPLES],
    delay_idx: usize,
    click_hp: ZdfSvf2,
    click_fast_env: f64,
    click_slow_env: f64,
    click_reduction_db: f64,
    click_hold_samples: usize,
    click_hold_remaining: usize,
    click_fast_atk_coeff: f64,
    click_fast_rel_coeff: f64,
    click_slow_atk_coeff: f64,
    click_slow_rel_coeff: f64,
    click_gain_atk_coeff: f64,
    click_gain_rel_coeff: f64,
    last_click_reduction_db: f32,

    // Pop guard state.
    pop_low_det: ZdfSvf2,
    pop_mid_det: ZdfSvf2,
    pop_hpf: ZdfSvf2,
    pop_low_env: f64,
    pop_mid_env: f64,
    pop_current_hpf_hz: f64,
    pop_env_atk_coeff: f64,
    pop_env_rel_coeff: f64,
    pop_atk_coeff: f64,
    pop_rel_coeff: f64,
    last_pop_hpf_hz: f32,

    // Speech-protection dry-blend state (4-band fixed-coefficient cleaner).
    split_alpha: [f64; 3],
    split_lp: [f64; 3],
    band_pow: [f64; 4],
    noise_floor_pow: [f64; 4],
    band_gain: [f64; 4],
    dry_pow: f64,
    wet_pow: f64,
    speech_gate: f64,
    blend_ratio: f64,
    speech_floor_linear: f64,
    speech_noise_learn_coeff: f64,
    speech_rms_atk_coeff: f64,
    speech_rms_rel_coeff: f64,
    speech_band_gain_coeff: f64,
    speech_gate_atk_coeff: f64,
    speech_gate_rel_coeff: f64,
    speech_blend_atk_coeff: f64,
    speech_blend_rel_coeff: f64,
    last_speech_blend_ratio: f32,
}

impl VoiceGuard {
    /// Create a new `VoiceGuard` with all features disabled (zero latency,
    /// bit-exact passthrough).
    pub fn new(sample_rate: f64) -> Self {
        Self::with_config(sample_rate, VoiceGuardConfig::default())
    }

    /// Create a new `VoiceGuard` with a sanitized initial configuration.
    pub fn with_config(sample_rate: f64, config: VoiceGuardConfig) -> Self {
        let sr = sanitized_sample_rate(sample_rate);
        let cfg = config.sanitized();
        let lookahead_samples = ((sr * CLICK_LOOKAHEAD_MS / 1000.0).round() as usize)
            .clamp(1, MAX_CLICK_LOOKAHEAD_SAMPLES);
        let click_hold_samples = (sr * CLICK_HOLD_MS / 1000.0).round().max(0.0) as usize;
        let pop_base_hz = f64::from(cfg.pop_base_hpf_hz);

        Self {
            sample_rate: sr,
            config: cfg,
            lookahead_samples,
            delay_buf: [0.0; MAX_CLICK_LOOKAHEAD_SAMPLES],
            delay_idx: 0,
            click_hp: ZdfSvf2::new(f64::from(cfg.click_hp_hz), SQRT_2, sr),
            click_fast_env: 0.0,
            click_slow_env: 0.0,
            click_reduction_db: 0.0,
            click_hold_samples,
            click_hold_remaining: 0,
            click_fast_atk_coeff: time_constant_to_coeff(CLICK_FAST_ATTACK_MS, sr),
            click_fast_rel_coeff: time_constant_to_coeff(CLICK_FAST_RELEASE_MS, sr),
            click_slow_atk_coeff: time_constant_to_coeff(CLICK_SLOW_ATTACK_MS, sr),
            click_slow_rel_coeff: time_constant_to_coeff(CLICK_SLOW_RELEASE_MS, sr),
            click_gain_atk_coeff: time_constant_to_coeff(CLICK_GAIN_ATTACK_MS, sr),
            click_gain_rel_coeff: time_constant_to_coeff(CLICK_GAIN_RELEASE_MS, sr),
            last_click_reduction_db: 0.0,
            pop_low_det: ZdfSvf2::new(POP_DETECT_LP_HZ, SQRT_2, sr),
            pop_mid_det: ZdfSvf2::new(POP_DETECT_MID_HZ, POP_DETECT_MID_Q, sr),
            pop_hpf: ZdfSvf2::new(pop_base_hz, SQRT_2, sr),
            pop_low_env: 0.0,
            pop_mid_env: 0.0,
            pop_current_hpf_hz: pop_base_hz,
            pop_env_atk_coeff: time_constant_to_coeff(POP_ENV_ATTACK_MS, sr),
            pop_env_rel_coeff: time_constant_to_coeff(POP_ENV_RELEASE_MS, sr),
            pop_atk_coeff: time_constant_to_coeff(POP_ATTACK_MS, sr),
            pop_rel_coeff: time_constant_to_coeff(POP_RELEASE_MS, sr),
            last_pop_hpf_hz: 0.0,
            split_alpha: [
                lowpass_one_pole_alpha(SPEECH_SPLIT_HZ[0], sr),
                lowpass_one_pole_alpha(SPEECH_SPLIT_HZ[1], sr),
                lowpass_one_pole_alpha(SPEECH_SPLIT_HZ[2], sr),
            ],
            split_lp: [0.0; 3],
            band_pow: [0.0; 4],
            noise_floor_pow: [0.0; 4],
            band_gain: [1.0; 4],
            dry_pow: 0.0,
            wet_pow: 0.0,
            speech_gate: 0.0,
            blend_ratio: 0.0,
            speech_floor_linear: db_to_linear_f64(-f64::from(cfg.max_speech_attenuation_db)),
            speech_noise_learn_coeff: time_constant_to_coeff(SPEECH_NOISE_LEARN_MS, sr),
            speech_rms_atk_coeff: time_constant_to_coeff(SPEECH_RMS_ATTACK_MS, sr),
            speech_rms_rel_coeff: time_constant_to_coeff(SPEECH_RMS_RELEASE_MS, sr),
            speech_band_gain_coeff: time_constant_to_coeff(SPEECH_BAND_GAIN_SMOOTH_MS, sr),
            speech_gate_atk_coeff: time_constant_to_coeff(SPEECH_GATE_ATTACK_MS, sr),
            speech_gate_rel_coeff: time_constant_to_coeff(SPEECH_GATE_RELEASE_MS, sr),
            speech_blend_atk_coeff: time_constant_to_coeff(SPEECH_BLEND_ATTACK_MS, sr),
            speech_blend_rel_coeff: time_constant_to_coeff(SPEECH_BLEND_RELEASE_MS, sr),
            last_speech_blend_ratio: 0.0,
        }
    }

    /// Return the active sanitized configuration.
    pub fn config(&self) -> VoiceGuardConfig {
        self.config
    }

    /// Update configuration without allocating. Toggling a sub-stage resets
    /// only that sub-stage's transient state so stale audio is never emitted.
    pub fn set_config(&mut self, config: VoiceGuardConfig) {
        let prev = self.config;
        let next = config.sanitized();
        self.config = next;

        self.click_hp.set_cutoff(f64::from(next.click_hp_hz));
        if next.click_ducking_enabled != prev.click_ducking_enabled {
            self.reset_click();
        }

        if next.pop_guard_enabled != prev.pop_guard_enabled {
            self.reset_pop();
        } else if next.pop_guard_enabled {
            let base = f64::from(next.pop_base_hpf_hz);
            let max = f64::from(next.pop_max_hpf_hz);
            self.pop_current_hpf_hz = self.pop_current_hpf_hz.clamp(base, max);
            self.pop_hpf.set_cutoff(self.pop_current_hpf_hz);
        }

        self.speech_floor_linear = db_to_linear_f64(-f64::from(next.max_speech_attenuation_db));
        if next.speech_protection_enabled != prev.speech_protection_enabled {
            self.reset_speech_protection();
        }
    }

    /// Processing latency in samples.
    ///
    /// Returns `0` when `click_ducking_enabled` is `false`, or the fixed
    /// 2.0 ms lookahead length (clamped to `1..=384` samples) when enabled.
    pub fn latency_samples(&self) -> usize {
        if self.config.click_ducking_enabled {
            self.lookahead_samples
        } else {
            0
        }
    }

    /// Clear all delay lines, filter memories, envelopes, and telemetry.
    pub fn reset(&mut self) {
        self.reset_click();
        self.reset_pop();
        self.reset_speech_protection();
    }

    fn reset_click(&mut self) {
        self.delay_buf.fill(0.0);
        self.delay_idx = 0;
        self.click_hp.reset();
        self.click_fast_env = 0.0;
        self.click_slow_env = 0.0;
        self.click_reduction_db = 0.0;
        self.click_hold_remaining = 0;
        self.last_click_reduction_db = 0.0;
    }

    fn reset_pop(&mut self) {
        let base_hz = f64::from(self.config.pop_base_hpf_hz);
        self.pop_low_det.reset();
        self.pop_mid_det.reset();
        self.pop_hpf.reset();
        self.pop_hpf.set_cutoff(base_hz);
        self.pop_low_env = 0.0;
        self.pop_mid_env = 0.0;
        self.pop_current_hpf_hz = base_hz;
        self.last_pop_hpf_hz = 0.0;
    }

    fn reset_speech_protection(&mut self) {
        self.split_lp = [0.0; 3];
        self.band_pow = [0.0; 4];
        self.noise_floor_pow = [0.0; 4];
        self.band_gain = [1.0; 4];
        self.dry_pow = 0.0;
        self.wet_pow = 0.0;
        self.speech_gate = 0.0;
        self.blend_ratio = 0.0;
        self.last_speech_blend_ratio = 0.0;
    }

    /// Most recent click-ducking attenuation applied, in dB (`>= 0.0`).
    #[inline]
    pub fn last_click_reduction_db(&self) -> f32 {
        self.last_click_reduction_db
    }

    /// Most recent pop-guard high-pass cutoff in Hz (`0.0` when disabled).
    #[inline]
    pub fn last_pop_hpf_hz(&self) -> f32 {
        self.last_pop_hpf_hz
    }

    /// Most recent speech-protection dry-blend ratio (`0.0..=1.0`).
    #[inline]
    pub fn last_speech_blend_ratio(&self) -> f32 {
        self.last_speech_blend_ratio
    }

    /// Process a single sample through the enabled inline stages (click ducking
    /// and pop guard). When both are disabled, returns `input` bit-for-bit.
    #[inline]
    pub fn process_sample(&mut self, input: f32) -> f32 {
        if !self.config.click_ducking_enabled && !self.config.pop_guard_enabled {
            return input;
        }
        let mut sample = sanitize_f32(input);
        if self.config.click_ducking_enabled {
            sample = self.process_click_sample(sample);
        } else {
            self.last_click_reduction_db = 0.0;
        }
        if self.config.pop_guard_enabled {
            sample = self.process_pop_sample(sample);
        } else {
            self.last_pop_hpf_hz = 0.0;
        }
        sanitize_f32(sample)
    }

    /// Process a block of samples in-place through the enabled inline stages.
    /// When both click ducking and pop guard are disabled, returns immediately
    /// leaving `buffer` bit-exact.
    pub fn process_block_inplace(&mut self, buffer: &mut [f32]) {
        if !self.config.click_ducking_enabled && !self.config.pop_guard_enabled {
            return;
        }
        for sample in buffer.iter_mut() {
            *sample = self.process_sample(*sample);
        }
    }

    #[inline]
    fn process_click_sample(&mut self, input: f32) -> f32 {
        let x = f64::from(input);
        let hp = self.click_hp.process_hp(x).abs();

        let fast_coeff = if hp > self.click_fast_env {
            self.click_fast_atk_coeff
        } else {
            self.click_fast_rel_coeff
        };
        self.click_fast_env = smooth_one_pole(self.click_fast_env, hp, fast_coeff);

        // Drive slow baseline from the fast envelope so sustained tonal voice
        // content converges to ratio ~= 1.0 regardless of waveform crest factor.
        let slow_coeff = if self.click_fast_env > self.click_slow_env {
            self.click_slow_atk_coeff
        } else {
            self.click_slow_rel_coeff
        };
        self.click_slow_env = smooth_one_pole(self.click_slow_env, self.click_fast_env, slow_coeff);

        let max_red_db = f64::from(self.config.click_max_attenuation_db);
        let mut target_red_db = 0.0;
        if max_red_db > 0.0 && self.click_fast_env > CLICK_MIN_TRIGGER_LINEAR {
            let ratio = self.click_fast_env / (self.click_slow_env + CLICK_BASELINE_FLOOR);
            let excess_db = 20.0 * ratio.max(1e-6).log10();
            if excess_db > CLICK_RATIO_THRESHOLD_DB {
                target_red_db = ((excess_db - CLICK_RATIO_THRESHOLD_DB) * CLICK_RATIO_SLOPE)
                    .clamp(0.0, max_red_db);
                self.click_hold_remaining = self.click_hold_samples;
            }
        }

        if target_red_db == 0.0 && self.click_hold_remaining > 0 {
            self.click_hold_remaining -= 1;
            target_red_db = self.click_reduction_db;
        }

        let gain_coeff = if target_red_db > self.click_reduction_db {
            self.click_gain_atk_coeff
        } else {
            self.click_gain_rel_coeff
        };
        self.click_reduction_db =
            smooth_one_pole(self.click_reduction_db, target_red_db, gain_coeff)
                .clamp(0.0, max_red_db);
        let reduction_db = self.click_reduction_db;
        let gain = if reduction_db > 0.0 {
            db_to_linear_f64(-reduction_db)
        } else {
            1.0
        };
        self.last_click_reduction_db = reduction_db as f32;

        // Read/write fixed lookahead ring; index is always within 0..lookahead_samples.
        let delayed = self.delay_buf[self.delay_idx];
        self.delay_buf[self.delay_idx] = input;
        self.delay_idx += 1;
        if self.delay_idx >= self.lookahead_samples {
            self.delay_idx = 0;
        }

        (f64::from(delayed) * gain) as f32
    }

    #[inline]
    fn process_pop_sample(&mut self, input: f32) -> f32 {
        let x = f64::from(input);
        let low_mag = self.pop_low_det.process_lp(x).abs();
        let mid_mag = self.pop_mid_det.process_bp_0db(x).abs();

        let low_coeff = if low_mag > self.pop_low_env {
            self.pop_env_atk_coeff
        } else {
            self.pop_env_rel_coeff
        };
        self.pop_low_env = smooth_one_pole(self.pop_low_env, low_mag, low_coeff);

        let mid_coeff = if mid_mag > self.pop_mid_env {
            self.pop_env_atk_coeff
        } else {
            self.pop_env_rel_coeff
        };
        self.pop_mid_env = smooth_one_pole(self.pop_mid_env, mid_mag, mid_coeff);

        let base_hz = f64::from(self.config.pop_base_hpf_hz);
        let max_hz = f64::from(self.config.pop_max_hpf_hz).max(base_hz);
        let modulation = if self.pop_low_env > POP_MIN_LOW_LINEAR {
            let ratio = self.pop_low_env / (self.pop_mid_env + POP_MID_FLOOR);
            ((ratio - POP_RATIO_START) / (POP_RATIO_FULL - POP_RATIO_START)).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let target_hz = base_hz + modulation * (max_hz - base_hz);
        let hpf_coeff = if target_hz > self.pop_current_hpf_hz {
            self.pop_atk_coeff
        } else {
            self.pop_rel_coeff
        };
        self.pop_current_hpf_hz =
            smooth_one_pole(self.pop_current_hpf_hz, target_hz, hpf_coeff).clamp(base_hz, max_hz);
        self.pop_hpf.set_cutoff(self.pop_current_hpf_hz);
        self.last_pop_hpf_hz = self.pop_current_hpf_hz as f32;

        self.pop_hpf.process_hp(x) as f32
    }

    /// Cap suppressor over-attenuation during confirmed speech by blending in a
    /// small amount of dry signal cleaned through a 4-band pause-learned noise
    /// floor filter.
    ///
    /// When `speech_protection_enabled` is `false`, leaves `wet` bit-exact and
    /// sets `last_speech_blend_ratio()` to `0.0`.
    pub fn apply_speech_protection_blend(
        &mut self,
        dry: &[f32],
        wet: &mut [f32],
        speech_confidence: f32,
    ) {
        if !self.config.speech_protection_enabled {
            self.last_speech_blend_ratio = 0.0;
            return;
        }
        let len = dry.len().min(wet.len());
        if len == 0 {
            return;
        }

        let conf = unit_or(speech_confidence, 0.0);
        let learn_noise = conf < SPEECH_SILENCE_LEARN_MAX_CONF;
        let gate_target = if conf >= self.config.speech_confidence_threshold {
            1.0
        } else {
            0.0
        };
        let gate_coeff = if gate_target > self.speech_gate {
            self.speech_gate_atk_coeff
        } else {
            self.speech_gate_rel_coeff
        };

        for index in 0..len {
            let d = f64::from(sanitize_f32(dry[index]));
            let w = f64::from(sanitize_f32(wet[index]));

            // Exact-reconstruction 4-band split (b0 + b1 + b2 + b3 == d).
            let lp0 =
                flush_denormal_f64(self.split_lp[0] + self.split_alpha[0] * (d - self.split_lp[0]));
            self.split_lp[0] = lp0;
            let b0 = lp0;
            let rem0 = d - lp0;

            let lp1 = flush_denormal_f64(
                self.split_lp[1] + self.split_alpha[1] * (rem0 - self.split_lp[1]),
            );
            self.split_lp[1] = lp1;
            let b1 = lp1;
            let rem1 = rem0 - lp1;

            let lp2 = flush_denormal_f64(
                self.split_lp[2] + self.split_alpha[2] * (rem1 - self.split_lp[2]),
            );
            self.split_lp[2] = lp2;
            let b2 = lp2;
            let b3 = rem1 - lp2;

            let bands = [b0, b1, b2, b3];
            let mut cleaned_dry = 0.0;
            for (band, &band_val) in bands.iter().enumerate() {
                let p = band_val * band_val;
                let p_coeff = if p > self.band_pow[band] {
                    self.speech_rms_atk_coeff
                } else {
                    self.speech_rms_rel_coeff
                };
                self.band_pow[band] = smooth_one_pole(self.band_pow[band], p, p_coeff);
                if learn_noise {
                    self.noise_floor_pow[band] = smooth_one_pole(
                        self.noise_floor_pow[band],
                        p,
                        self.speech_noise_learn_coeff,
                    );
                }

                let sig_p = self.band_pow[band];
                let noi_p = self.noise_floor_pow[band] * SPEECH_NOISE_OVERSUB;
                let target_gain = if sig_p > AUDIO_FLOOR_POWER_F64 {
                    ((sig_p - noi_p).max(0.0) / sig_p).clamp(SPEECH_BAND_GAIN_FLOOR, 1.0)
                } else {
                    1.0
                };
                let g = smooth_one_pole(
                    self.band_gain[band],
                    target_gain,
                    self.speech_band_gain_coeff,
                );
                self.band_gain[band] = g;
                cleaned_dry += band_val * g;
            }

            let d_pow = d * d;
            let dry_coeff = if d_pow > self.dry_pow {
                self.speech_rms_atk_coeff
            } else {
                self.speech_rms_rel_coeff
            };
            self.dry_pow = smooth_one_pole(self.dry_pow, d_pow, dry_coeff);

            let w_pow = w * w;
            let wet_coeff = if w_pow > self.wet_pow {
                self.speech_rms_atk_coeff
            } else {
                self.speech_rms_rel_coeff
            };
            self.wet_pow = smooth_one_pole(self.wet_pow, w_pow, wet_coeff);

            self.speech_gate = smooth_one_pole(self.speech_gate, gate_target, gate_coeff);
            if gate_target == 0.0 && self.speech_gate < SPEECH_GATE_FLUSH_EPS {
                self.speech_gate = 0.0;
            }

            let dry_rms = self.dry_pow.sqrt();
            let wet_rms = self.wet_pow.sqrt();
            let target_rms = dry_rms * self.speech_floor_linear;
            let needed = if dry_rms > AUDIO_FLOOR_LINEAR_F64 && wet_rms < target_rms {
                ((target_rms - wet_rms) / dry_rms).clamp(0.0, self.speech_floor_linear)
            } else {
                0.0
            };
            let target_blend = needed * self.speech_gate;
            let blend_coeff = if target_blend > self.blend_ratio {
                self.speech_blend_atk_coeff
            } else {
                self.speech_blend_rel_coeff
            };
            self.blend_ratio = smooth_one_pole(self.blend_ratio, target_blend, blend_coeff);
            if target_blend == 0.0 && self.blend_ratio < SPEECH_BLEND_FLUSH_EPS {
                self.blend_ratio = 0.0;
            }

            let blend = self.blend_ratio;
            let out = if blend > 0.0 {
                (1.0 - blend) * w + blend * cleaned_dry
            } else {
                w
            };
            wet[index] = sanitize_f32(out as f32);
        }

        self.last_speech_blend_ratio = self.blend_ratio as f32;
    }

    /// Configured sample rate in Hz.
    #[allow(dead_code)]
    pub(crate) fn sample_rate(&self) -> f64 {
        self.sample_rate
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rms(samples: &[f32]) -> f64 {
        if samples.is_empty() {
            return 0.0;
        }
        let sum_sq: f64 = samples.iter().map(|&s| f64::from(s) * f64::from(s)).sum();
        (sum_sq / samples.len() as f64).sqrt()
    }

    #[test]
    fn disabled_is_bit_exact_and_zero_latency() {
        let mut guard = VoiceGuard::new(48_000.0);
        assert_eq!(guard.latency_samples(), 0);
        assert!(!guard.config().click_ducking_enabled);
        assert!(!guard.config().pop_guard_enabled);
        assert!(!guard.config().speech_protection_enabled);

        let input = [0.0_f32, -0.0, 0.123_456_7, -0.987_654_3, 0.5, -0.25];
        let mut buf = input;
        guard.process_block_inplace(&mut buf);
        for (actual, expected) in buf.iter().zip(&input) {
            assert_eq!(actual.to_bits(), expected.to_bits());
        }

        let dry = [0.3_f32; 64];
        let mut wet = [0.01_f32; 64];
        let wet_expected = wet;
        guard.apply_speech_protection_blend(&dry, &mut wet, 1.0);
        for (actual, expected) in wet.iter().zip(&wet_expected) {
            assert_eq!(actual.to_bits(), expected.to_bits());
        }

        assert_eq!(guard.last_click_reduction_db(), 0.0);
        assert_eq!(guard.last_pop_hpf_hz(), 0.0);
        assert_eq!(guard.last_speech_blend_ratio(), 0.0);
    }

    #[test]
    fn click_ducking_attenuates_high_freq_transient_without_crushing_voice() {
        let sr = 48_000.0;
        let cfg = VoiceGuardConfig {
            click_ducking_enabled: true,
            click_max_attenuation_db: 12.0,
            click_hp_hz: 1500.0,
            ..VoiceGuardConfig::default()
        };
        let mut guard = VoiceGuard::with_config(sr, cfg);
        let latency = guard.latency_samples();
        assert_eq!(latency, 96);

        let total = 19_200; // 400 ms
        let click_start = 9_600; // 200 ms
        let click_len = 96; // 2 ms burst
        let input: Vec<f32> = (0..total)
            .map(|i| {
                let t = i as f64 / sr;
                let voice = 0.2 * (2.0 * PI * 350.0 * t).sin();
                let click = if (click_start..click_start + click_len).contains(&i) {
                    0.65 * (2.0 * PI * 4500.0 * t).sin()
                } else {
                    0.0
                };
                (voice + click) as f32
            })
            .collect();

        let mut output = input.clone();
        let mut max_click_reduction_db = 0.0_f32;
        for sample in &mut output {
            *sample = guard.process_sample(*sample);
            max_click_reduction_db = max_click_reduction_db.max(guard.last_click_reduction_db());
        }

        // Steady voice segment well before the click should remain nearly untouched.
        let voice_in_rms = rms(&input[4_800..9_500]);
        let voice_out_rms = rms(&output[4_800 + latency..9_500 + latency]);
        let voice_diff_db = 20.0 * (voice_out_rms / voice_in_rms).log10();
        assert!(
            voice_diff_db.abs() < 0.5,
            "voice was disturbed: diff = {voice_diff_db:.2} dB"
        );

        // Delayed click window should be significantly attenuated.
        let click_in_rms = rms(&input[click_start..click_start + click_len]);
        let click_out_rms = rms(&output[click_start + latency..click_start + click_len + latency]);
        let click_atten_db = 20.0 * (click_in_rms / click_out_rms.max(1e-9)).log10();
        assert!(
            click_atten_db > 6.0,
            "expected > 6 dB click attenuation, got {click_atten_db:.2} dB"
        );
        assert!(
            max_click_reduction_db > 6.0,
            "expected telemetry > 6 dB, got {max_click_reduction_db:.2} dB"
        );
    }

    #[test]
    fn pop_guard_attenuates_low_freq_plosive_burst_and_releases() {
        let sr = 48_000.0;
        let cfg = VoiceGuardConfig {
            pop_guard_enabled: true,
            pop_base_hpf_hz: 65.0,
            pop_max_hpf_hz: 150.0,
            ..VoiceGuardConfig::default()
        };
        let mut guard = VoiceGuard::with_config(sr, cfg);
        assert_eq!(guard.latency_samples(), 0);

        // 1. Steady mid-band voice: cutoff should stay near base HPF.
        let voice_len = 7_200; // 150 ms
        let mut voice: Vec<f32> = (0..voice_len)
            .map(|i| (0.25 * (2.0 * PI * 500.0 * i as f64 / sr).sin()) as f32)
            .collect();
        let voice_in_rms = rms(&voice[2_400..]);
        guard.process_block_inplace(&mut voice);
        let voice_out_rms = rms(&voice[2_400..]);
        assert!(
            guard.last_pop_hpf_hz() < 75.0,
            "expected resting cutoff near 65 Hz during mid voice, got {}",
            guard.last_pop_hpf_hz()
        );
        assert!(
            20.0 * (voice_out_rms / voice_in_rms).log10() > -0.5,
            "mid voice attenuated excessively"
        );

        // 2. Low-frequency plosive burst (55 Hz): cutoff should sweep up and attenuate.
        let burst_len = 3_840; // 80 ms
        let burst_in: Vec<f32> = (0..burst_len)
            .map(|i| (0.6 * (2.0 * PI * 55.0 * i as f64 / sr).sin()) as f32)
            .collect();
        let mut burst_out = burst_in.clone();
        let mut peak_hpf_hz = 0.0_f32;
        for sample in &mut burst_out {
            *sample = guard.process_sample(*sample);
            peak_hpf_hz = peak_hpf_hz.max(guard.last_pop_hpf_hz());
        }
        assert!(
            peak_hpf_hz > 130.0,
            "expected pop HPF to sweep near 150 Hz, peaked at {peak_hpf_hz:.1} Hz"
        );
        let burst_atten_db =
            20.0 * (rms(&burst_in[1_920..]) / rms(&burst_out[1_920..]).max(1e-9)).log10();
        assert!(
            burst_atten_db > 12.0,
            "expected > 12 dB plosive attenuation, got {burst_atten_db:.2} dB"
        );

        // 3. Return to normal voice for 400 ms: cutoff should release back toward 65 Hz.
        let mut tail: Vec<f32> = (0..19_200)
            .map(|i| (0.25 * (2.0 * PI * 500.0 * i as f64 / sr).sin()) as f32)
            .collect();
        guard.process_block_inplace(&mut tail);
        assert!(
            guard.last_pop_hpf_hz() < 75.0,
            "expected pop HPF to release near 65 Hz, got {:.1} Hz",
            guard.last_pop_hpf_hz()
        );
    }

    #[test]
    fn speech_protection_caps_over_attenuation_during_speech_and_stays_silent_in_pause() {
        let sr = 48_000.0;
        let cfg = VoiceGuardConfig {
            speech_protection_enabled: true,
            max_speech_attenuation_db: 15.0,
            speech_confidence_threshold: 0.5,
            ..VoiceGuardConfig::default()
        };
        let mut guard = VoiceGuard::with_config(sr, cfg);
        assert_eq!(guard.latency_samples(), 0);

        // Phase A: confirmed pause with quiet broadband noise (learns noise floor).
        let mut state: u32 = 0x1234_5678;
        let mut next_hiss = || {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let unit = (state as f32 / u32::MAX as f32) * 2.0 - 1.0;
            unit * 0.03
        };
        let pause_dry: Vec<f32> = (0..14_400).map(|_| next_hiss()).collect();
        let mut pause_wet = vec![0.0_f32; pause_dry.len()];
        guard.apply_speech_protection_blend(&pause_dry, &mut pause_wet, 0.0);
        assert!(pause_wet.iter().all(|&s| s == 0.0));
        assert_eq!(guard.last_speech_blend_ratio(), 0.0);

        // Phase B: confirmed speech completely crushed by suppressor (wet = 0.0).
        let speech_dry: Vec<f32> = (0..9_600)
            .map(|i| (0.25 * (2.0 * PI * 440.0 * i as f64 / sr).sin()) as f32)
            .collect();
        let mut speech_wet = vec![0.0_f32; speech_dry.len()];
        guard.apply_speech_protection_blend(&speech_dry, &mut speech_wet, 0.9);
        let speech_in_rms = rms(&speech_dry[4_800..]);
        let speech_out_rms = rms(&speech_wet[4_800..]);
        let atten_db = 20.0 * (speech_out_rms / speech_in_rms).log10();
        assert!(
            (-20.0..=-12.0).contains(&atten_db),
            "expected protective floor near -15 dB, got {atten_db:.2} dB"
        );
        assert!(guard.last_speech_blend_ratio() > 0.1);

        // Phase C: back to confirmed pause for 400 ms -> blend decays back to silence.
        let tail_dry: Vec<f32> = (0..19_200).map(|_| next_hiss()).collect();
        let mut tail_wet = vec![0.0_f32; tail_dry.len()];
        guard.apply_speech_protection_blend(&tail_dry, &mut tail_wet, 0.0);
        assert!(
            rms(&tail_wet[14_400..]) < 1e-5,
            "expected pause silence after release, got rms = {}",
            rms(&tail_wet[14_400..])
        );
        assert!(guard.last_speech_blend_ratio() < 1e-4);
    }

    #[test]
    fn non_finite_inputs_produce_finite_outputs() {
        let cfg = VoiceGuardConfig {
            click_ducking_enabled: true,
            pop_guard_enabled: true,
            speech_protection_enabled: true,
            ..VoiceGuardConfig::default()
        };
        let mut guard = VoiceGuard::with_config(48_000.0, cfg);

        let mut buf = [
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            1e30,
            -1e30,
            0.5,
            -0.5,
            0.0,
        ];
        guard.process_block_inplace(&mut buf);
        assert!(buf.iter().all(|sample| sample.is_finite()));

        let dry = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 0.4];
        for conf in [f32::NAN, f32::INFINITY, -5.0, 0.9] {
            let mut wet = [f32::NAN, f32::NEG_INFINITY, 0.0, f32::INFINITY];
            guard.apply_speech_protection_blend(&dry, &mut wet, conf);
            assert!(wet.iter().all(|sample| sample.is_finite()));
        }

        assert!(guard.last_click_reduction_db().is_finite());
        assert!(guard.last_pop_hpf_hz().is_finite());
        assert!(guard.last_speech_blend_ratio().is_finite());
    }

    #[test]
    fn rt_clean_and_zero_allocations() {
        crate::rt_scan::assert_functions_rt_clean(
            "dsp/voice_guard.rs",
            include_str!("voice_guard.rs"),
            &[],
        );

        let cfg = VoiceGuardConfig {
            click_ducking_enabled: true,
            pop_guard_enabled: true,
            speech_protection_enabled: true,
            ..VoiceGuardConfig::default()
        };
        let mut guard = VoiceGuard::with_config(48_000.0, cfg);
        let dry = [0.15_f32; 480];
        let mut wet = [0.01_f32; 480];

        crate::test_alloc::assert_no_allocations("VoiceGuard RT path", || {
            guard.process_block_inplace(&mut wet);
            guard.apply_speech_protection_blend(&dry, &mut wet, 0.85);
            let _ = guard.latency_samples();
            let _ = guard.last_click_reduction_db();
            let _ = guard.last_pop_hpf_hz();
            let _ = guard.last_speech_blend_ratio();
            guard.set_config(cfg);
            guard.reset();
        });
    }
}
