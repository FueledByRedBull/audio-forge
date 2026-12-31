//! Canonical microphone input pre-filtering (38.3 Hz DC blocker + 80 Hz HPF)
//! and adaptive hum/rumble cleanup shared between `rust-core` (`DspLoop`) and
//! `audioforge-apo` (`ApoEngine`).
//!
//! Strictly pure-Rust and zero-allocation in all processing paths.

use crate::biquad::{Biquad, BiquadType};
use crate::ranges;
use crate::util::time_constant_to_coeff;

/// Corner frequency of the bilinear 1st-order DC blocker (matches legacy pole
/// `0.995` at 48 kHz while keeping consistent corner and unity Nyquist gain
/// across all sample rates).
pub const INPUT_DC_BLOCK_CUTOFF_HZ: f64 = 38.29;

/// Canonical fixed 80 Hz input high-pass cutoff.
pub const INPUT_PREFILTER_HZ: f64 = ranges::INPUT_PREFILTER_HZ;

/// Canonical Butterworth Q for the input high-pass pre-filter.
pub const INPUT_PREFILTER_Q: f64 = std::f64::consts::FRAC_1_SQRT_2;

/// Exact bilinear 1st-order DC blocker coefficients `(a, g)` for
/// `y[n] = g * (x[n] - x[n-1]) + a * y[n-1]` at `sample_rate`.
#[inline]
pub fn dc_block_coeffs(sample_rate: f64) -> (f64, f64) {
    let sr = sample_rate.max(1.0);
    let k = (std::f64::consts::PI * INPUT_DC_BLOCK_CUTOFF_HZ / sr).tan();
    let a = (1.0 - k) / (1.0 + k);
    let g = 0.5 * (1.0 + a);
    (a, g)
}

pub struct InputPreFilterState {
    dc_x1: f32,
    dc_y1: f32,
    dc_a: f32,
    dc_g: f32,
}

impl InputPreFilterState {
    pub fn new(sample_rate: f64) -> Self {
        let (a, g) = dc_block_coeffs(sample_rate);
        Self {
            dc_x1: 0.0,
            dc_y1: 0.0,
            dc_a: a as f32,
            dc_g: g as f32,
        }
    }

    pub fn reset(&mut self) {
        self.dc_x1 = 0.0;
        self.dc_y1 = 0.0;
    }
}

impl Default for InputPreFilterState {
    fn default() -> Self {
        Self::new(48_000.0)
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum InputCleanupMode {
    #[default]
    Off = 0,
    Gentle = 1,
    Strong = 2,
}

impl InputCleanupMode {
    pub fn from_u8(value: u8) -> Option<Self> {
        match value {
            0 => Some(Self::Off),
            1 => Some(Self::Gentle),
            2 => Some(Self::Strong),
            _ => None,
        }
    }

    pub fn from_id(value: &str) -> Option<Self> {
        match value.trim().to_ascii_lowercase().as_str() {
            "off" => Some(Self::Off),
            "gentle" => Some(Self::Gentle),
            "strong" => Some(Self::Strong),
            _ => None,
        }
    }

    pub fn id(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Gentle => "gentle",
            Self::Strong => "strong",
        }
    }

    pub fn is_enabled(self) -> bool {
        !matches!(self, Self::Off)
    }
}

#[derive(Clone, Copy)]
struct HumBin {
    cos_phase: f32,
    sin_phase: f32,
    cos_step: f32,
    sin_step: f32,
    i_acc: f32,
    q_acc: f32,
}

impl HumBin {
    fn new(frequency_hz: f32, sample_rate: f32) -> Self {
        let omega = 2.0 * std::f32::consts::PI * frequency_hz / sample_rate.max(1.0);
        Self {
            cos_phase: 1.0,
            sin_phase: 0.0,
            cos_step: omega.cos(),
            sin_step: omega.sin(),
            i_acc: 0.0,
            q_acc: 0.0,
        }
    }

    #[inline]
    fn analyze_sample(&mut self, sample: f32) {
        self.i_acc += sample * self.cos_phase;
        self.q_acc += sample * self.sin_phase;

        let next_cos = self.cos_phase * self.cos_step - self.sin_phase * self.sin_step;
        let next_sin = self.sin_phase * self.cos_step + self.cos_phase * self.sin_step;
        self.cos_phase = next_cos;
        self.sin_phase = next_sin;
    }

    fn reset(&mut self) {
        self.cos_phase = 1.0;
        self.sin_phase = 0.0;
        self.i_acc = 0.0;
        self.q_acc = 0.0;
    }

    fn power_and_reset(&mut self, window_samples: usize) -> f32 {
        self.power_phase_and_reset(window_samples).0
    }

    fn power_phase_and_reset(&mut self, window_samples: usize) -> (f32, f32) {
        let n = window_samples.max(1) as f32;
        let power = (self.i_acc * self.i_acc + self.q_acc * self.q_acc) * (2.0 / (n * n));
        let phase = self.q_acc.atan2(self.i_acc);
        self.i_acc = 0.0;
        self.q_acc = 0.0;
        let phase_norm = (self.cos_phase * self.cos_phase + self.sin_phase * self.sin_phase).sqrt();
        if phase_norm > 1.0e-6 {
            self.cos_phase /= phase_norm;
            self.sin_phase /= phase_norm;
        }
        (power, phase)
    }
}

const HUM_MIN_HZ: f32 = 49.0;
const HUM_MAX_HZ: f32 = 61.0;
const HUM_TRACK_STEP_HZ: f32 = 1.0;
const HUM_TRACK_BINS: usize = 13;

#[derive(Clone, Copy)]
struct NotchFilter {
    b0: f32,
    b1: f32,
    b2: f32,
    a1: f32,
    a2: f32,
    z1: f32,
    z2: f32,
}

impl NotchFilter {
    fn new(frequency_hz: f32, q: f32, sample_rate: f32) -> Self {
        let omega = 2.0 * std::f32::consts::PI * frequency_hz / sample_rate.max(1.0);
        let sin_omega = omega.sin();
        let cos_omega = omega.cos();
        let alpha = sin_omega / (2.0 * q.max(1.0));
        let a0 = 1.0 + alpha;

        Self {
            b0: 1.0 / a0,
            b1: -2.0 * cos_omega / a0,
            b2: 1.0 / a0,
            a1: -2.0 * cos_omega / a0,
            a2: (1.0 - alpha) / a0,
            z1: 0.0,
            z2: 0.0,
        }
    }

    #[inline]
    fn process_sample(&mut self, input: f32) -> f32 {
        let output = self.b0 * input + self.z1;
        self.z1 = self.b1 * input - self.a1 * output + self.z2;
        self.z2 = self.b2 * input - self.a2 * output;
        output
    }

    fn reset(&mut self) {
        self.z1 = 0.0;
        self.z2 = 0.0;
    }
}

/// A notch that retunes by crossfading parallel old/new filter states for 20 ms.
struct SmoothNotch {
    active: NotchFilter,
    pending: NotchFilter,
    frequency_hz: f32,
    pending_frequency_hz: f32,
    fade_total: usize,
    fade_remaining: usize,
    sample_rate: f32,
    q: f32,
}

impl SmoothNotch {
    fn new(frequency_hz: f32, q: f32, sample_rate: f32) -> Self {
        let filter = NotchFilter::new(frequency_hz, q, sample_rate);
        Self {
            active: filter,
            pending: filter,
            frequency_hz,
            pending_frequency_hz: frequency_hz,
            fade_total: (sample_rate * 0.020).round().max(1.0) as usize,
            fade_remaining: 0,
            sample_rate,
            q,
        }
    }

    fn retune(&mut self, frequency_hz: f32) {
        let frequency_hz = frequency_hz.clamp(20.0, self.sample_rate * 0.45);
        if (frequency_hz - self.pending_frequency_hz).abs() < 0.15 {
            return;
        }
        self.pending = NotchFilter::new(frequency_hz, self.q, self.sample_rate);
        if (frequency_hz - self.frequency_hz).abs() <= 0.5 * frequency_hz / self.q {
            self.pending.z1 = self.active.z1;
            self.pending.z2 = self.active.z2;
        }
        self.pending_frequency_hz = frequency_hz;
        self.fade_remaining = self.fade_total;
    }

    #[inline]
    fn process_sample(&mut self, input: f32) -> f32 {
        let active = self.active.process_sample(input);
        if self.fade_remaining == 0 {
            return active;
        }
        let pending = self.pending.process_sample(input);
        let fade = (self.fade_total - self.fade_remaining + 1) as f32 / self.fade_total as f32;
        let output = active + (pending - active) * fade;
        self.fade_remaining -= 1;
        if self.fade_remaining == 0 {
            self.active = self.pending;
            self.frequency_hz = self.pending_frequency_hz;
        }
        output
    }

    fn reset(&mut self) {
        self.active.reset();
        self.pending.reset();
        self.fade_remaining = 0;
    }
}

/// Tracks off-nominal 49-61 Hz hum plus its harmonic and owns the selected HP.
///
/// When enabled, this state replaces the fixed 80 Hz filter so cleanup never
/// cascades two independent high-pass responses.
pub struct AdaptiveInputCleanupState {
    sample_rate: f32,
    mode: InputCleanupMode,
    lowpass_coeff: f32,
    fast_attack_coeff: f32,
    fast_release_coeff: f32,
    slow_coeff: f32,
    broadband_coeff: f32,
    lowpass_state: f32,
    low_env: f32,
    slow_low_env: f32,
    broadband_env: f32,
    rumble_hold_samples: u32,
    hum_bins: [HumBin; HUM_TRACK_BINS],
    hum_harmonic_bins: [HumBin; HUM_TRACK_BINS],
    pub hum_window_samples: usize,
    hum_window_pos: usize,
    pub hum_windows_observed: u64,
    hum_candidate_windows: u8,
    hum_total_energy: f32,
    hum_hold_samples: u32,
    pub hum_line_hz: f32,
    hum_previous_absolute_phase: f32,
    pub hum_phase_valid: bool,
    hum_strength: f32,
    harmonic_strength: f32,
    pub adaptive_highpass: Biquad,
    adaptive_highpass_hz: f32,
    filters_dirty: bool,
    hum_notch: SmoothNotch,
    harmonic_notch: SmoothNotch,
    pub hum_detected: bool,
    pub rumble_detected: bool,
    pub selected_high_pass_hz: f32,
}

impl AdaptiveInputCleanupState {
    pub fn new(sample_rate: f32) -> Self {
        let notch_q = 36.0;
        let sr = f64::from(sample_rate.max(1.0));
        let one_pole_alpha = |tau_ms: f64| (1.0 - time_constant_to_coeff(tau_ms, sr)) as f32;
        let lowpass_coeff = (1.0 - (-2.0 * std::f64::consts::PI * 150.0 / sr).exp()) as f32;
        Self {
            sample_rate,
            mode: InputCleanupMode::Off,
            lowpass_coeff,
            fast_attack_coeff: one_pole_alpha(0.250_0),
            fast_release_coeff: one_pole_alpha(3.461_8),
            slow_coeff: one_pole_alpha(17.350_7),
            broadband_coeff: one_pole_alpha(1.031_1),
            lowpass_state: 0.0,
            low_env: 0.0,
            slow_low_env: 0.0,
            broadband_env: 0.0,
            rumble_hold_samples: 0,
            hum_bins: std::array::from_fn(|index| {
                HumBin::new(HUM_MIN_HZ + index as f32 * HUM_TRACK_STEP_HZ, sample_rate)
            }),
            hum_harmonic_bins: std::array::from_fn(|index| {
                HumBin::new(
                    2.0 * (HUM_MIN_HZ + index as f32 * HUM_TRACK_STEP_HZ),
                    sample_rate,
                )
            }),
            hum_window_samples: (sample_rate * 0.25).round().max(1.0) as usize,
            hum_window_pos: 0,
            hum_windows_observed: 0,
            hum_candidate_windows: 0,
            hum_total_energy: 0.0,
            hum_hold_samples: 0,
            hum_line_hz: 0.0,
            hum_previous_absolute_phase: 0.0,
            hum_phase_valid: false,
            hum_strength: 0.0,
            harmonic_strength: 0.0,
            adaptive_highpass: new_input_pre_filter(sample_rate as f64),
            adaptive_highpass_hz: INPUT_PREFILTER_HZ as f32,
            filters_dirty: false,
            hum_notch: SmoothNotch::new(55.0, notch_q, sample_rate),
            harmonic_notch: SmoothNotch::new(110.0, notch_q, sample_rate),
            hum_detected: false,
            rumble_detected: false,
            selected_high_pass_hz: INPUT_PREFILTER_HZ as f32,
        }
    }

    pub fn mode(&self) -> InputCleanupMode {
        self.mode
    }

    pub fn set_mode(&mut self, mode: InputCleanupMode) {
        if self.mode == mode {
            return;
        }
        self.mode = mode;
        if !mode.is_enabled() {
            self.reset_dynamic_state();
        }
    }

    pub fn reset_dynamic_state(&mut self) {
        self.lowpass_state = 0.0;
        self.low_env = 0.0;
        self.slow_low_env = 0.0;
        self.broadband_env = 0.0;
        self.rumble_hold_samples = 0;
        self.hum_window_pos = 0;
        self.hum_windows_observed = 0;
        self.hum_candidate_windows = 0;
        self.hum_total_energy = 0.0;
        self.hum_hold_samples = 0;
        self.hum_line_hz = 0.0;
        self.hum_previous_absolute_phase = 0.0;
        self.hum_phase_valid = false;
        self.hum_strength = 0.0;
        self.harmonic_strength = 0.0;
        for bin in self
            .hum_bins
            .iter_mut()
            .chain(self.hum_harmonic_bins.iter_mut())
        {
            bin.reset();
        }
        if self.filters_dirty || self.adaptive_highpass_hz != INPUT_PREFILTER_HZ as f32 {
            self.adaptive_highpass.set_frequency(INPUT_PREFILTER_HZ);
            self.adaptive_highpass.reset();
            self.adaptive_highpass_hz = INPUT_PREFILTER_HZ as f32;
            self.hum_notch.reset();
            self.harmonic_notch.reset();
            self.filters_dirty = false;
        }
        self.hum_detected = false;
        self.rumble_detected = false;
        self.selected_high_pass_hz = INPUT_PREFILTER_HZ as f32;
    }

    pub fn analyze_input(&mut self, buffer: &[f32]) {
        if !self.mode.is_enabled() {
            return;
        }

        let lowpass_coeff = self.lowpass_coeff;
        let fast_attack = self.fast_attack_coeff;
        let fast_release = self.fast_release_coeff;
        let slow_coeff = self.slow_coeff;
        let broadband_coeff = self.broadband_coeff;

        for &sample in buffer {
            self.hum_total_energy += sample * sample;
            for bin in self.hum_bins.iter_mut() {
                bin.analyze_sample(sample);
            }
            for bin in self.hum_harmonic_bins.iter_mut() {
                bin.analyze_sample(sample);
            }
            self.hum_window_pos += 1;
            if self.hum_window_pos >= self.hum_window_samples {
                self.finish_hum_window();
            }

            self.lowpass_state += lowpass_coeff * (sample - self.lowpass_state);
            let low_abs = self.lowpass_state.abs();
            let low_coeff = if low_abs > self.low_env {
                fast_attack
            } else {
                fast_release
            };
            self.low_env += low_coeff * (low_abs - self.low_env);
            self.slow_low_env += slow_coeff * (low_abs - self.slow_low_env);
            self.broadband_env += broadband_coeff * (sample.abs() - self.broadband_env);

            let burst_ratio = self.low_env / self.slow_low_env.max(0.006);
            let low_dominance = self.low_env / self.broadband_env.max(0.01);
            let threshold = match self.mode {
                InputCleanupMode::Off => f32::INFINITY,
                InputCleanupMode::Gentle => 0.055,
                InputCleanupMode::Strong => 0.035,
            };
            let ratio_threshold = match self.mode {
                InputCleanupMode::Off => f32::INFINITY,
                InputCleanupMode::Gentle => 2.8,
                InputCleanupMode::Strong => 2.1,
            };
            let startup_burst = self.hum_windows_observed == 0 && self.low_env > 0.45;
            let established_floor = self.hum_windows_observed > 0 && self.slow_low_env > 0.012;
            if (startup_burst || established_floor)
                && self.hum_hold_samples == 0
                && self.hum_candidate_windows == 0
                && self.low_env > threshold
                && burst_ratio > ratio_threshold
                && low_dominance > 0.62
            {
                self.rumble_hold_samples = match self.mode {
                    InputCleanupMode::Off => 0,
                    InputCleanupMode::Gentle => (self.sample_rate * 0.18).round() as u32,
                    InputCleanupMode::Strong => (self.sample_rate * 0.30).round() as u32,
                };
            } else {
                self.rumble_hold_samples = self.rumble_hold_samples.saturating_sub(1);
            }
            self.hum_hold_samples = self.hum_hold_samples.saturating_sub(1);
        }
    }

    fn finish_hum_window(&mut self) {
        let mut best_frequency_hz = 0.0_f32;
        let mut best_primary_power = 0.0_f32;
        let mut best_harmonic_power = 0.0_f32;
        let mut best_score = 0.0_f32;
        let mut best_primary_phase = 0.0_f32;
        let mut primary_powers = [0.0_f32; HUM_TRACK_BINS];
        for (index, primary_power_slot) in primary_powers.iter_mut().enumerate() {
            let (primary_power, primary_phase) =
                self.hum_bins[index].power_phase_and_reset(self.hum_window_samples);
            let harmonic_power =
                self.hum_harmonic_bins[index].power_and_reset(self.hum_window_samples);
            *primary_power_slot = primary_power;
            let score = primary_power + harmonic_power * 0.65;
            if score > best_score {
                best_score = score;
                best_primary_power = primary_power;
                best_harmonic_power = harmonic_power;
                best_frequency_hz = HUM_MIN_HZ + index as f32 * HUM_TRACK_STEP_HZ;
                best_primary_phase = primary_phase;
            }
        }
        let total_power = self.hum_total_energy / self.hum_window_samples.max(1) as f32 + 1.0e-9;
        self.hum_window_pos = 0;
        self.hum_windows_observed = self.hum_windows_observed.saturating_add(1);
        self.hum_total_energy = 0.0;

        let primary_ratio = best_primary_power / total_power;
        let harmonic_ratio = best_harmonic_power / total_power;
        let (ratio_threshold, power_threshold) = match self.mode {
            InputCleanupMode::Off => (f32::INFINITY, f32::INFINITY),
            InputCleanupMode::Gentle => (0.075, 1.8e-5),
            InputCleanupMode::Strong => (0.040, 8.0e-6),
        };

        let candidate = (best_primary_power > power_threshold
            || best_harmonic_power > power_threshold * 0.70)
            && (primary_ratio > ratio_threshold || harmonic_ratio > ratio_threshold * 0.85)
            && best_frequency_hz > 0.0;
        if candidate {
            self.hum_candidate_windows = self.hum_candidate_windows.saturating_add(1).min(3);
        } else {
            self.hum_candidate_windows = 0;
            self.hum_phase_valid = false;
        }
        if self.hum_candidate_windows >= 2 {
            self.hum_hold_samples = (self.sample_rate * 0.75).round() as u32;

            let best_index = ((best_frequency_hz - HUM_MIN_HZ) / HUM_TRACK_STEP_HZ)
                .round()
                .clamp(0.0, (HUM_TRACK_BINS - 1) as f32) as usize;
            let spectral_offset = if best_index > 0 && best_index + 1 < HUM_TRACK_BINS {
                let left = primary_powers[best_index - 1].max(1.0e-12).ln();
                let center = primary_powers[best_index].max(1.0e-12).ln();
                let right = primary_powers[best_index + 1].max(1.0e-12).ln();
                let denominator = left - 2.0 * center + right;
                if denominator.abs() > 1.0e-6 {
                    (0.5 * (left - right) / denominator).clamp(-0.5, 0.5)
                } else {
                    0.0
                }
            } else {
                0.0
            };
            let spectral_frequency = (best_frequency_hz + spectral_offset * HUM_TRACK_STEP_HZ)
                .clamp(HUM_MIN_HZ, HUM_MAX_HZ);

            let window_seconds = self.hum_window_samples as f32 / self.sample_rate.max(1.0);
            let center_turns = ((self.hum_windows_observed as f64 + 0.5)
                * best_frequency_hz as f64
                * self.hum_window_samples as f64
                / self.sample_rate.max(1.0) as f64)
                .rem_euclid(1.0);
            let absolute_phase =
                wrap_phase(-best_primary_phase + (std::f64::consts::TAU * center_turns) as f32);
            let phase_frequency = if self.hum_phase_valid && window_seconds > 0.0 {
                let phase_delta = wrap_phase(absolute_phase - self.hum_previous_absolute_phase);
                let base_frequency = phase_delta / (2.0 * std::f32::consts::PI * window_seconds);
                let alias_spacing = 1.0 / window_seconds;
                let mut best_alias = base_frequency;
                let mut best_alias_error = f32::INFINITY;
                for alias_index in -32..=32 {
                    let candidate = base_frequency + alias_index as f32 * alias_spacing;
                    let error = (candidate - spectral_frequency).abs();
                    if error < best_alias_error {
                        best_alias = candidate;
                        best_alias_error = error;
                    }
                }
                Some(best_alias.clamp(HUM_MIN_HZ, HUM_MAX_HZ))
            } else {
                None
            };
            let measured_frequency = phase_frequency
                .map(|phase_hz| 0.75 * spectral_frequency + 0.25 * phase_hz)
                .unwrap_or(spectral_frequency);

            self.hum_line_hz = if self.hum_line_hz <= 0.0 {
                measured_frequency
            } else {
                self.hum_line_hz + 0.35 * (measured_frequency - self.hum_line_hz)
            }
            .clamp(HUM_MIN_HZ, HUM_MAX_HZ);
            self.hum_previous_absolute_phase = absolute_phase;
            self.hum_phase_valid = true;
        }
    }

    pub fn process_block(&mut self, buffer: &mut [f32]) {
        if !self.mode.is_enabled() {
            return;
        }

        self.hum_detected = self.hum_hold_samples > 0;
        self.rumble_detected = self.rumble_hold_samples > 0;
        self.selected_high_pass_hz = match (self.mode, self.rumble_detected) {
            (InputCleanupMode::Off, _) => INPUT_PREFILTER_HZ as f32,
            (InputCleanupMode::Gentle, true) => 100.0,
            (InputCleanupMode::Strong, true) => 120.0,
            (InputCleanupMode::Gentle, false) | (InputCleanupMode::Strong, false) => {
                INPUT_PREFILTER_HZ as f32
            }
        };

        if (self.selected_high_pass_hz - self.adaptive_highpass_hz).abs() > 0.5 {
            self.adaptive_highpass
                .set_frequency(self.selected_high_pass_hz as f64);
            self.adaptive_highpass_hz = self.selected_high_pass_hz;
        }

        let hum_attack_per_10ms = match self.mode {
            InputCleanupMode::Off => 0.0,
            InputCleanupMode::Gentle => 0.22,
            InputCleanupMode::Strong => 0.34,
        };
        let hum_release_per_10ms = 0.035;
        let hum_attack =
            smoothing_amount_for_samples(hum_attack_per_10ms, buffer.len(), self.sample_rate);
        let hum_release =
            smoothing_amount_for_samples(hum_release_per_10ms, buffer.len(), self.sample_rate);
        let target_hum = if self.hum_detected {
            match self.mode {
                InputCleanupMode::Off => 0.0,
                InputCleanupMode::Gentle => 0.55,
                InputCleanupMode::Strong => 0.85,
            }
        } else {
            0.0
        };
        let target_harmonic = if self.hum_detected {
            match self.mode {
                InputCleanupMode::Off | InputCleanupMode::Gentle => 0.0,
                InputCleanupMode::Strong => 0.60,
            }
        } else {
            0.0
        };
        self.hum_strength = smooth_toward(self.hum_strength, target_hum, hum_attack, hum_release);
        self.harmonic_strength = smooth_toward(
            self.harmonic_strength,
            target_harmonic,
            hum_attack,
            hum_release,
        );
        if self.hum_line_hz > 0.0 {
            self.hum_notch.retune(self.hum_line_hz);
            self.harmonic_notch.retune(self.hum_line_hz * 2.0);
        }

        self.filters_dirty = true;
        for sample in buffer.iter_mut() {
            let mut y = *sample;
            let primary_notched = self.hum_notch.process_sample(y);
            y += (primary_notched - y) * self.hum_strength.clamp(0.0, 1.0);
            let harmonic_notched = self.harmonic_notch.process_sample(y);
            y += (harmonic_notched - y) * self.harmonic_strength.clamp(0.0, 1.0);
            y = self.adaptive_highpass.process_sample(y);
            *sample = y;
        }
    }
}

#[inline]
fn wrap_phase(phase: f32) -> f32 {
    let two_pi = 2.0 * std::f32::consts::PI;
    let wrapped = phase.rem_euclid(two_pi);
    if wrapped > std::f32::consts::PI {
        wrapped - two_pi
    } else if wrapped == std::f32::consts::PI && phase.is_sign_negative() {
        -std::f32::consts::PI
    } else {
        wrapped
    }
}

#[inline]
fn smooth_toward(current: f32, target: f32, attack: f32, release: f32) -> f32 {
    let coeff = if target > current { attack } else { release };
    current + coeff * (target - current)
}

#[inline]
fn smoothing_amount_for_samples(amount_per_10ms: f32, samples: usize, sample_rate: f32) -> f32 {
    if samples == 0 || amount_per_10ms <= 0.0 {
        return 0.0;
    }
    let clamped = f64::from(amount_per_10ms.clamp(0.0, 1.0));
    if clamped >= 1.0 {
        return 1.0;
    }
    let tau_ms = -10.0 / (1.0 - clamped).ln();
    let block_rate = f64::from(sample_rate.max(1.0)) / samples as f64;
    (1.0 - time_constant_to_coeff(tau_ms, block_rate)) as f32
}

/// The fixed 80 Hz high-pass of the input pre-filter.
pub fn new_input_pre_filter(sample_rate: f64) -> Biquad {
    Biquad::new(
        BiquadType::HighPass,
        INPUT_PREFILTER_HZ,
        0.0,
        INPUT_PREFILTER_Q,
        sample_rate,
    )
}

/// Run the canonical 38.3 Hz DC blocker and optional fixed 80 Hz high-pass.
#[inline]
pub fn apply_input_pre_filter(
    buffer: &mut [f32],
    dc_state: &mut InputPreFilterState,
    pre_filter: &mut Biquad,
    apply_fixed_highpass: bool,
) {
    let a = dc_state.dc_a;
    let g = dc_state.dc_g;
    for sample in buffer.iter_mut() {
        let input = *sample;
        let output = g * (input - dc_state.dc_x1) + a * dc_state.dc_y1;
        dc_state.dc_x1 = input;
        dc_state.dc_y1 = output;
        *sample = if apply_fixed_highpass {
            pre_filter.process_sample(output)
        } else {
            output
        };
    }
}

/// Magnitude response, in dB, of the bilinear DC blocker.
pub fn dc_block_response_db(frequency_hz: f64, sample_rate: f64) -> f64 {
    let omega = 2.0 * std::f64::consts::PI * frequency_hz / sample_rate;
    let (a, g) = dc_block_coeffs(sample_rate);
    let numerator = g * g * (2.0 - 2.0 * omega.cos());
    let denominator = 1.0 - 2.0 * a * omega.cos() + a * a;
    20.0 * (numerator / denominator).sqrt().max(1.0e-10).log10()
}

/// Static input conditioning magnitude response in dB across `frequencies_hz`.
pub fn static_input_pre_filter_response_db(
    frequencies_hz: &[f64],
    mode: InputCleanupMode,
    sample_rate: f64,
) -> Vec<f64> {
    let fixed_high_pass = new_input_pre_filter(sample_rate);
    let cleanup = AdaptiveInputCleanupState::new(sample_rate as f32);
    let high_pass = if mode.is_enabled() {
        &cleanup.adaptive_highpass
    } else {
        &fixed_high_pass
    };
    frequencies_hz
        .iter()
        .map(|&frequency_hz| {
            dc_block_response_db(frequency_hz, sample_rate)
                + high_pass.magnitude_response_db(frequency_hz)
        })
        .collect()
}
