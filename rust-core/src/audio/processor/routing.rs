use super::resampling::{total_reported_latency_us, LatencyComponents};
use super::{INPUT_DC_BLOCK_CUTOFF_HZ, INPUT_PREFILTER_HZ, INPUT_PREFILTER_Q};
use crate::dsp::biquad::{Biquad, BiquadType};
use crate::dsp::util::time_constant_to_coeff;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ProcessingPath {
    RawMonitor,
    Bypass,
    Full,
}

/// Exact bilinear 1st-order DC blocker coefficients `(a, g)` for
/// `y[n] = g * (x[n] - x[n-1]) + a * y[n-1]` at `sample_rate`.
/// Matches legacy pole `0.995` at 48 kHz while keeping the corner at
/// `INPUT_DC_BLOCK_CUTOFF_HZ` (38.29 Hz) and unity Nyquist gain across all rates.
#[inline]
pub(super) fn dc_block_coeffs(sample_rate: f64) -> (f64, f64) {
    let sr = sample_rate.max(1.0);
    let k = (std::f64::consts::PI * INPUT_DC_BLOCK_CUTOFF_HZ / sr).tan();
    let a = (1.0 - k) / (1.0 + k);
    let g = 0.5 * (1.0 + a);
    (a, g)
}

pub(super) struct InputPreFilterState {
    dc_x1: f32,
    dc_y1: f32,
    dc_a: f32,
    dc_g: f32,
}

impl InputPreFilterState {
    pub(super) fn new(sample_rate: f64) -> Self {
        let (a, g) = dc_block_coeffs(sample_rate);
        Self {
            dc_x1: 0.0,
            dc_y1: 0.0,
            dc_a: a as f32,
            dc_g: g as f32,
        }
    }

    pub(super) fn reset(&mut self) {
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
    pub(super) fn from_u8(value: u8) -> Option<Self> {
        match value {
            0 => Some(Self::Off),
            1 => Some(Self::Gentle),
            2 => Some(Self::Strong),
            _ => None,
        }
    }

    pub(super) fn from_id(value: &str) -> Option<Self> {
        match value.trim().to_ascii_lowercase().as_str() {
            "off" => Some(Self::Off),
            "gentle" => Some(Self::Gentle),
            "strong" => Some(Self::Strong),
            _ => None,
        }
    }

    pub(super) fn id(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Gentle => "gentle",
            Self::Strong => "strong",
        }
    }

    pub(super) fn is_enabled(self) -> bool {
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

    /// Back to the start of a window: no accumulated energy, oscillator at phase 0.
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
        // A Q-36 notch rebuilt from zero state needs about 0.2 s to cancel hum
        // again. Within half its bandwidth (f / 2Q) the active state is closer
        // to the retuned notch's steady state than zero is even when the move
        // crosses the hum line (that worst case breaks even near 1.15x). The
        // threshold is conservative: moves on one side of the line still gain
        // up to about 3x it. Wider moves restart, as before. The copied state is
        // the active filter's, so the move is measured from its frequency.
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
pub(super) struct AdaptiveInputCleanupState {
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
    pub(super) hum_window_samples: usize,
    hum_window_pos: usize,
    pub(super) hum_windows_observed: u64,
    hum_candidate_windows: u8,
    hum_total_energy: f32,
    hum_hold_samples: u32,
    pub(super) hum_line_hz: f32,
    /// Phase of the selected hum component in the last completed window.
    /// It is retained so frequency updates can use phase continuity rather
    /// than relying only on the 1 Hz analysis bank.
    hum_previous_absolute_phase: f32,
    pub(super) hum_phase_valid: bool,
    hum_strength: f32,
    harmonic_strength: f32,
    adaptive_highpass: Biquad,
    adaptive_highpass_hz: f32,
    /// `process_block` has run the high-pass and notches since they were last reset.
    filters_dirty: bool,
    hum_notch: SmoothNotch,
    harmonic_notch: SmoothNotch,
    pub(super) hum_detected: bool,
    pub(super) rumble_detected: bool,
    pub(super) selected_high_pass_hz: f32,
}

impl AdaptiveInputCleanupState {
    pub(super) fn new(sample_rate: f32) -> Self {
        let notch_q = 36.0;
        let sr = f64::from(sample_rate.max(1.0));
        // Time constants matched to the legacy 48 kHz per-sample alphas
        // (0.08, 0.006, 0.0012, 0.02) so 48 kHz tuning is preserved while
        // scaling accurately across 16/44.1/96/192 kHz.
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

    pub(super) fn set_mode(&mut self, mode: InputCleanupMode) {
        if self.mode == mode {
            return;
        }
        self.mode = mode;
        if !mode.is_enabled() {
            self.reset_dynamic_state();
        }
    }

    pub(super) fn reset_dynamic_state(&mut self) {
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
        // Bypass, Raw monitor and recording reset every block; the filters only
        // need it after `process_block` has run them or moved the high-pass.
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

    pub(super) fn analyze_input(&mut self, buffer: &[f32]) {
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
            // Phase aliasing is only well-defined across consecutive valid
            // windows. A missed candidate can make the next phase delta span
            // multiple windows, while the alias spacing below is for one
            // window, so restart phase continuity after a detection gap.
        } else {
            self.hum_candidate_windows = 0;
            self.hum_phase_valid = false;
        }
        if self.hum_candidate_windows >= 2 {
            self.hum_hold_samples = (self.sample_rate * 0.75).round() as u32;

            // First refine the coarse 1 Hz bank with a log-power parabolic
            // interpolation. For powers P[-1], P[0], P[+1], the vertex of
            // the parabola in log-power space is
            //   delta = 0.5 * (log(P[-1]) - log(P[+1])) /
            //                    (log(P[-1]) - 2log(P[0]) + log(P[+1])).
            // Log power is used because the sinusoid response is multiplicative
            // in amplitude and this gives a stable local frequency estimate.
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

            // The bank phase is measured relative to each bin's oscillator.
            // Convert it to an absolute phase at the window centre, then use
            // phase continuity to obtain a frequency estimate. A 250 ms
            // window aliases frequency by 4 Hz, so select the phase-derived
            // alias closest to the power-derived spectral estimate. This is
            // the important disambiguation step: phase is used for fractional
            // tracking without ever allowing a wrapped phase jump to retune
            // the notch by tens of hertz.
            let window_seconds = self.hum_window_samples as f32 / self.sample_rate.max(1.0);
            // Reduce cycles in f64 before converting to radians so the window
            // counter never creates an imprecise, unbounded f32 phase.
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

    pub(super) fn process_block(&mut self, buffer: &mut [f32]) {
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

#[cfg(test)]
mod adaptive_cleanup_tests {
    use super::*;

    fn hum_tone(frequency_hz: f32, samples: usize) -> Vec<f32> {
        (0..samples)
            .map(|index| {
                0.08 * (2.0 * std::f32::consts::PI * frequency_hz * index as f32 / 48_000.0).sin()
            })
            .collect()
    }

    #[test]
    fn a_reset_empties_the_hum_bins_so_the_first_window_starts_clean() {
        let mut state = AdaptiveInputCleanupState::new(48_000.0);
        state.set_mode(InputCleanupMode::Gentle);
        // Half a window of 60 Hz leaves energy in the bins; the reset starts a
        // new window, which then sees only silence.
        state.analyze_input(&hum_tone(60.0, state.hum_window_samples / 2));
        state.reset_dynamic_state();
        state.analyze_input(&vec![0.0; state.hum_window_samples]);

        assert_eq!(state.hum_windows_observed, 1);
        assert_eq!(
            state.hum_candidate_windows, 0,
            "the old window's energy made a hum candidate"
        );
    }

    #[test]
    fn resetting_a_reset_state_changes_nothing() {
        // Bypass and recording reset on every block; once is as good as many.
        let run = |resets_between_blocks: usize| {
            let mut state = AdaptiveInputCleanupState::new(48_000.0);
            state.set_mode(InputCleanupMode::Strong);
            let mut output = Vec::new();
            for block in 0..6 {
                let mut samples = hum_tone(55.0, 480);
                state.analyze_input(&samples);
                state.process_block(&mut samples);
                output.extend_from_slice(&samples);
                if block % 2 == 1 {
                    for _ in 0..resets_between_blocks {
                        state.reset_dynamic_state();
                    }
                }
            }
            output
        };
        assert_eq!(run(1), run(5));
    }

    #[test]
    fn input_clipping_is_counted_once_per_block_with_the_loudest_peak() {
        let mut block = vec![0.5_f32, 1.5, -2.0, f32::NAN, 1.0, 1.25, -0.25];
        let count = AtomicU64::new(3);
        let peak_db = AtomicU32::new((-120.0_f32).to_bits());
        sanitize_and_clamp_input_inplace(&mut block, &count, &peak_db);

        assert_eq!(block, [0.5, 1.0, -1.0, 0.0, 1.0, 1.0, -0.25]);
        assert_eq!(count.load(Ordering::Relaxed), 3 + 3);
        assert_eq!(
            f32::from_bits(peak_db.load(Ordering::Relaxed)),
            20.0 * 2.0_f32.log10()
        );

        // A quieter block leaves the recorded peak alone.
        let mut quieter = vec![1.1_f32];
        sanitize_and_clamp_input_inplace(&mut quieter, &count, &peak_db);
        assert_eq!(count.load(Ordering::Relaxed), 7);
        assert_eq!(
            f32::from_bits(peak_db.load(Ordering::Relaxed)),
            20.0 * 2.0_f32.log10()
        );
    }

    #[test]
    fn fractional_hum_tracker_uses_power_and_phase_continuity() {
        let sample_rate = 48_000.0_f32;
        let mut state = AdaptiveInputCleanupState::new(sample_rate);
        state.set_mode(InputCleanupMode::Gentle);
        let frequency_hz = 50.37_f32;
        let sample_count = state.hum_window_samples * 3;
        let mut input = Vec::with_capacity(sample_count);
        for index in 0..sample_count {
            let time = index as f32 / sample_rate;
            input.push(
                0.08 * (2.0 * std::f32::consts::PI * frequency_hz * time).sin()
                    + 0.025 * (2.0 * std::f32::consts::PI * 2.0 * frequency_hz * time).sin(),
            );
        }

        state.analyze_input(&input);

        assert!(state.hum_phase_valid);
        assert!(state.hum_detected || state.hum_hold_samples > 0);
        assert!(
            (state.hum_line_hz - frequency_hz).abs() < 0.8,
            "tracked={} expected={frequency_hz}",
            state.hum_line_hz
        );
    }

    #[test]
    fn hum_tracker_preserves_fractional_frequency_after_five_simulated_days() {
        const SAMPLE_RATE: f32 = 48_000.0;
        const SIGNAL_HZ: f64 = 50.37;
        const BIN_HZ: f64 = 50.0;
        const WINDOWS_PER_DAY: u64 = 4 * 60 * 60 * 24;
        const ELAPSED_WINDOWS: u64 = WINDOWS_PER_DAY * 5;

        let (sender, receiver) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let mut state = AdaptiveInputCleanupState::new(SAMPLE_RATE);
            state.set_mode(InputCleanupMode::Gentle);
            state.hum_windows_observed = ELAPSED_WINDOWS - 1;
            state.hum_candidate_windows = 2;
            state.hum_phase_valid = true;

            let phase_at_center = |frequency_hz: f64, window_index: u64| {
                let turns =
                    ((window_index as f64 + 0.5) * state.hum_window_samples as f64 * frequency_hz
                        / SAMPLE_RATE as f64)
                        .rem_euclid(1.0);
                (std::f64::consts::TAU * turns) as f32
            };
            state.hum_previous_absolute_phase = phase_at_center(SIGNAL_HZ, ELAPSED_WINDOWS - 1);

            let window_index = ELAPSED_WINDOWS;
            let bin_phase = wrap_phase(
                phase_at_center(BIN_HZ, window_index) - phase_at_center(SIGNAL_HZ, window_index),
            );
            let window_samples = state.hum_window_samples as f32;
            for (index, bin) in state.hum_bins.iter_mut().enumerate() {
                let power = match index {
                    0 | 2 => 1.0e-3,
                    1 => 4.0e-3,
                    _ => 0.0,
                };
                let magnitude = (power * window_samples * window_samples * 0.5).sqrt();
                let phase = if index == 1 { bin_phase } else { 0.0 };
                bin.i_acc = magnitude * phase.cos();
                bin.q_acc = magnitude * phase.sin();
            }
            state.hum_total_energy = 4.0e-3 * window_samples;

            state.finish_hum_window();
            let _ = sender.send(state.hum_line_hz);
        });

        let tracked_hz = receiver
            .recv_timeout(std::time::Duration::from_secs(1))
            .expect("hum phase tracking must stay bounded after five simulated days");
        assert!(
            (tracked_hz - 50.0925).abs() < 0.01,
            "tracked={tracked_hz}, expected fractional phase update near 50.0925 Hz"
        );
    }

    #[test]
    fn hum_window_counter_advances_past_u32_limit() {
        let mut state = AdaptiveInputCleanupState::new(48_000.0);
        state.set_mode(InputCleanupMode::Gentle);
        state.hum_windows_observed = u64::from(u32::MAX);

        state.finish_hum_window();

        assert_eq!(state.hum_windows_observed, u64::from(u32::MAX) + 1);
    }

    #[test]
    fn hum_strength_smoothing_is_chunk_invariant() {
        let sample_rate = 48_000.0_f32;
        let mut one_block = AdaptiveInputCleanupState::new(sample_rate);
        let mut split_blocks = AdaptiveInputCleanupState::new(sample_rate);
        one_block.set_mode(InputCleanupMode::Gentle);
        split_blocks.set_mode(InputCleanupMode::Gentle);
        one_block.hum_hold_samples = 48_000;
        split_blocks.hum_hold_samples = 48_000;

        one_block.process_block(&mut [0.0; 480]);
        for _ in 0..4 {
            split_blocks.process_block(&mut [0.0; 120]);
        }

        assert!((one_block.hum_strength - split_blocks.hum_strength).abs() < 1.0e-6);
    }

    #[test]
    fn cleanup_reset_restores_highpass_and_allows_future_retuning() {
        let mut state = AdaptiveInputCleanupState::new(48_000.0);
        state.set_mode(InputCleanupMode::Gentle);
        state.adaptive_highpass.set_frequency(100.0);
        state.adaptive_highpass.reset();
        state.adaptive_highpass_hz = 100.0;

        state.reset_dynamic_state();

        assert_eq!(state.adaptive_highpass_hz, INPUT_PREFILTER_HZ as f32);
        assert!(
            (state
                .adaptive_highpass
                .magnitude_response_db(INPUT_PREFILTER_HZ)
                + 3.0)
                .abs()
                < 0.1
        );

        state.rumble_hold_samples = 480;
        state.process_block(&mut [0.0; 480]);
        assert_eq!(state.adaptive_highpass_hz, 100.0);
    }

    /// A 50.0 Hz notch (Q 36) settled on `hum_hz` hum and retuned to `to_hz`
    /// at 3 s. `restart` clears the retuned state, as every retune did before.
    fn render_notch_retune(to_hz: Option<f32>, hum_hz: f64, restart: bool) -> Vec<f32> {
        use crate::test_signal::sine;
        let mut notch = SmoothNotch::new(50.0, 36.0, 48_000.0);
        (0..384_000)
            .map(|n| {
                if let (Some(to_hz), 144_000) = (to_hz, n) {
                    notch.retune(to_hz);
                    if restart {
                        notch.pending.reset();
                    }
                }
                notch.process_sample(sine(hum_hz, 0.1, 48_000.0, n))
            })
            .collect()
    }

    fn rms(signal: &[f32]) -> f64 {
        (signal.iter().map(|&s| f64::from(s).powi(2)).sum::<f64>() / signal.len() as f64).sqrt()
    }

    #[test]
    fn retuned_notch_keeps_cancelling_hum() {
        // Hum at 50.15 Hz, inside the notch at both tunings. From zero state
        // the hum came back: 0.0328 RMS over the 0.5 s after the retune
        // against 0.0171 settled on either tuning; now 0.0094.
        let retuned = render_notch_retune(Some(50.3), 50.15, false);
        let restarted = render_notch_retune(Some(50.3), 50.15, true);
        let after = rms(&retuned[144_000..168_000]);
        let settled = rms(&retuned[120_000..144_000]);
        assert!(
            after < settled,
            "residual hum {after} after the retune, {settled} settled"
        );
        assert!((rms(&restarted[144_000..168_000]) - 0.0328).abs() < 5e-4);

        // A move across the hum line (0.6 Hz, just under f / 2Q) still beats
        // a restart.
        let crossing = rms(&render_notch_retune(Some(50.6), 50.3, false)[144_000..168_000]);
        let crossing_restart = rms(&render_notch_retune(Some(50.6), 50.3, true)[144_000..168_000]);
        assert!(
            crossing < crossing_restart,
            "{crossing} vs restart {crossing_restart}"
        );

        // Steady state: identical before the retune; from 4 s after it within
        // 5e-4 (0.5% of the hum) of a notch tuned to 50.3 Hz from the start.
        // f32 rounding in the Q-36 resonator alone leaves about 1.2e-4 here
        // (1.3e-4 with the restart).
        assert_eq!(
            retuned[..144_000],
            render_notch_retune(None, 50.15, false)[..144_000]
        );
        let mut target = SmoothNotch::new(50.3, 36.0, 48_000.0);
        for (n, &actual) in retuned.iter().enumerate() {
            let expected = target.process_sample(crate::test_signal::sine(50.15, 0.1, 48_000.0, n));
            if n >= 336_000 {
                assert!((actual - expected).abs() < 5e-4, "sample {n}");
            }
        }
    }

    /// 50.15 Hz hum through a settled 50.0 Hz notch that a spurious reading
    /// retunes to 51.1 Hz at 3 s and, 5 ms into that fade, back to 50.3 Hz.
    /// `restart` forces the old rule, which measured the second move from the
    /// pending 51.1 Hz (0.8 Hz, beyond f / 2Q) and so restarted from zero
    /// state, although the copied state is the active 50.0 Hz notch's, 0.3 Hz away.
    fn render_double_retune(restart: bool) -> Vec<f32> {
        use crate::test_signal::sine;
        let mut notch = SmoothNotch::new(50.0, 36.0, 48_000.0);
        (0..384_000)
            .map(|n| {
                if n == 144_000 {
                    notch.retune(51.1);
                }
                if n == 144_240 {
                    notch.retune(50.3);
                    if restart {
                        notch.pending.reset();
                    }
                }
                notch.process_sample(sine(50.15, 0.1, 48_000.0, n))
            })
            .collect()
    }

    #[test]
    fn retune_mid_fade_measures_the_move_from_the_active_notch() {
        let fixed = render_double_retune(false);
        let restarted = render_double_retune(true);
        let after = 144_240..168_240;
        let residual = rms(&fixed[after.clone()]);
        let restarted_residual = rms(&restarted[after]);
        // Measured 0.0093 RMS; the restart left 0.0325.
        assert!(
            residual < restarted_residual,
            "residual hum {residual}, restarted {restarted_residual}"
        );

        // Steady state: identical up to the second retune; from 4 s after it
        // within 5e-4 of a notch tuned to 50.3 Hz from the start.
        assert_eq!(fixed[..144_240], restarted[..144_240]);
        let mut target = SmoothNotch::new(50.3, 36.0, 48_000.0);
        for (n, &actual) in fixed.iter().enumerate() {
            let expected = target.process_sample(crate::test_signal::sine(50.15, 0.1, 48_000.0, n));
            if n >= 336_240 {
                assert!((actual - expected).abs() < 5e-4, "sample {n}");
            }
        }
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

#[inline]
pub(super) fn update_decaying_peak_db(
    value_db: f32,
    history: &AtomicU32,
    decay_db_per_update: f32,
) {
    let previous = f32::from_bits(history.load(Ordering::Relaxed)).max(0.0);
    let decayed = (previous - decay_db_per_update.max(0.0)).max(0.0);
    history.store(value_db.max(decayed).to_bits(), Ordering::Relaxed);
}

#[inline]
pub(super) fn publish_input_cleanup_diagnostics(
    state: &AdaptiveInputCleanupState,
    hum_detected: &AtomicBool,
    rumble_detected: &AtomicBool,
    selected_high_pass_hz: &AtomicU32,
) {
    hum_detected.store(state.hum_detected, Ordering::Relaxed);
    rumble_detected.store(state.rumble_detected, Ordering::Relaxed);
    selected_high_pass_hz.store(state.selected_high_pass_hz.to_bits(), Ordering::Relaxed);
}

#[inline]
pub(super) fn publish_input_cleanup_bypassed(
    hum_detected: &AtomicBool,
    rumble_detected: &AtomicBool,
    selected_high_pass_hz: &AtomicU32,
) {
    hum_detected.store(false, Ordering::Relaxed);
    rumble_detected.store(false, Ordering::Relaxed);
    selected_high_pass_hz.store((INPUT_PREFILTER_HZ as f32).to_bits(), Ordering::Relaxed);
}

#[inline]
pub(super) fn select_processing_path(
    raw_monitor_enabled: bool,
    bypass_enabled: bool,
) -> ProcessingPath {
    if raw_monitor_enabled {
        ProcessingPath::RawMonitor
    } else if bypass_enabled {
        ProcessingPath::Bypass
    } else {
        ProcessingPath::Full
    }
}

/// Publish the reported latency. The DSP loop and the tests share this. Bypass
/// and Raw monitor never run the suppressor or lookahead limiters, so only the
/// full path counts their delays.
#[inline]
pub(super) fn publish_reported_latency(
    latency_us: &AtomicU64,
    mut components: LatencyComponents,
    path: ProcessingPath,
) {
    if path != ProcessingPath::Full {
        components.suppressor_latency_samples = 0;
        components.limiter_lookahead_samples = 0;
        components.true_peak_lookahead_samples = 0;
    }
    latency_us.store(total_reported_latency_us(components), Ordering::Relaxed);
}

#[inline]
pub(super) fn uses_clean_write_path(path: ProcessingPath) -> bool {
    matches!(path, ProcessingPath::RawMonitor)
}

/// Zero non-finite samples. Returns whether any were found.
#[inline]
pub(super) fn sanitize_non_finite_inplace(buffer: &mut [f32]) -> bool {
    let mut found = false;
    for sample in buffer.iter_mut() {
        if !sample.is_finite() {
            *sample = 0.0;
            found = true;
        }
    }
    found
}

#[derive(Debug, Clone, Copy)]
pub(super) struct MeterBlockStats {
    pub(super) peak_db: f32,
    pub(super) rms_db: f32,
    pub(super) crest_factor_db: f32,
    #[allow(dead_code)]
    pub(super) mean_power: f32,
}

/// Per-sample IIR meter state; both fields are mean-square domain.
#[derive(Debug, Default, Clone, Copy)]
pub(super) struct MeterState {
    pub(super) rms_acc: f32,
    peak_sq_acc: f32,
}

#[inline]
pub(super) fn update_meter_block_stats(
    buffer: &[f32],
    state: &mut MeterState,
    meter_coeff: f32,
) -> MeterBlockStats {
    let mut peak: f32 = 0.0;
    let mut block_power: f32 = 0.0;
    for &sample in buffer.iter() {
        let abs = sample.abs();
        if abs > peak {
            peak = abs;
        }
        let power = sample * sample;
        block_power += power;
        state.rms_acc = meter_coeff * state.rms_acc + (1.0 - meter_coeff) * power;
        // Squared domain so the peak envelope decays exactly like the RMS window.
        state.peak_sq_acc = power.max(meter_coeff * state.peak_sq_acc);
    }

    let peak_db = 20.0 * peak.max(1.0e-6).log10();
    let rms_db = 10.0 * state.rms_acc.max(1.0e-12).log10();
    let crest_factor_db = if state.rms_acc > 0.0 {
        // The block's own peak keeps the reading from dipping below a plain block-peak crest.
        let peak_sq = state.peak_sq_acc.max(peak * peak);
        (10.0 * (peak_sq / state.rms_acc).log10()).clamp(0.0, 80.0)
    } else {
        0.0
    };
    let mean_power = if buffer.is_empty() {
        0.0
    } else {
        block_power / buffer.len() as f32
    };
    MeterBlockStats {
        peak_db,
        rms_db,
        crest_factor_db,
        mean_power,
    }
}

/// Linear amplitude (-0.009 dBFS) at and above which a sample counts as full
/// scale. A saturated converter delivers exactly 1.0 (or 32767/32768), which a
/// strict `> 1.0` test misses. This is the same level as `CLIP_LEVEL` in
/// `raw_capture_is_clipped`, but that check calls a capture clipped only when
/// a run of samples holds it (a flat top) or many separate runs occur; one
/// touch is not clipping. The count rises by one per sample and cannot tell
/// a run from separate touches, so the meter shows a clip once the count has
/// risen by a flat top's worth of samples within its hold window.
pub(super) const FULL_SCALE_LINEAR: f32 = 0.999;

/// Folds one block into a "peak since last read" atomic (f32 bits of a linear
/// amplitude, 0.0 = nothing seen) and, when given, a cumulative count of
/// full-scale samples. Non-finite samples are skipped: the sanitizers replace
/// them with silence, so they are neither a peak nor a clip. Non-negative f32
/// bits order like the values, so `fetch_max` on the bits is a float max.
#[inline]
pub(super) fn record_level_extremes(
    buffer: &[f32],
    peak_hold: &AtomicU32,
    full_scale_count: Option<&AtomicU64>,
) {
    let mut peak = 0.0_f32;
    let mut full_scale_samples = 0_u64;
    for &sample in buffer.iter() {
        let amplitude = sample.abs();
        if !amplitude.is_finite() {
            continue;
        }
        peak = peak.max(amplitude);
        if amplitude >= FULL_SCALE_LINEAR {
            full_scale_samples += 1;
        }
    }
    if peak > 0.0 {
        peak_hold.fetch_max(peak.to_bits(), Ordering::Relaxed);
    }
    if let Some(count) = full_scale_count {
        if full_scale_samples > 0 {
            count.fetch_add(full_scale_samples, Ordering::Relaxed);
        }
    }
}

#[inline]
pub(super) fn sanitize_and_clamp_output_inplace(buffer: &mut [f32], ceiling_linear: f32) {
    let ceiling = ceiling_linear.clamp(0.0, 1.0);
    for sample in buffer.iter_mut() {
        if !sample.is_finite() {
            *sample = 0.0;
        } else {
            *sample = sample.clamp(-ceiling, ceiling);
        }
    }
}

#[inline]
pub(super) fn sanitize_and_clamp_output_inplace_with_metrics(
    buffer: &mut [f32],
    ceiling_linear: f32,
    output_clip_event_count: &AtomicU64,
    output_clip_peak_db: &AtomicU32,
) {
    let ceiling = ceiling_linear.clamp(0.0, 1.0);
    let mut clipped_samples = 0_u64;
    let mut max_clipped_amplitude = 0.0_f32;

    for sample in buffer.iter_mut() {
        if !sample.is_finite() {
            *sample = 0.0;
            continue;
        }
        let amplitude = sample.abs();
        if amplitude > ceiling {
            clipped_samples = clipped_samples.saturating_add(1);
            max_clipped_amplitude = max_clipped_amplitude.max(amplitude);
        }
        *sample = sample.clamp(-ceiling, ceiling);
    }

    if clipped_samples > 0 {
        output_clip_event_count.fetch_add(clipped_samples, Ordering::Relaxed);
        let peak_db = 20.0 * max_clipped_amplitude.log10();
        let current_peak = f32::from_bits(output_clip_peak_db.load(Ordering::Relaxed));
        if peak_db > current_peak {
            output_clip_peak_db.store(peak_db.to_bits(), Ordering::Relaxed);
        }
    }
}

#[inline]
pub(super) fn sanitize_and_clamp_input_inplace(
    buffer: &mut [f32],
    clip_event_count: &AtomicU64,
    clip_peak_db: &AtomicU32,
) {
    let mut clipped_samples = 0_u64;
    let mut max_clipped_amplitude = 0.0_f32;
    for sample in buffer.iter_mut() {
        if !sample.is_finite() {
            *sample = 0.0;
            continue;
        }
        let amplitude = sample.abs();
        if amplitude > 1.0 {
            clipped_samples = clipped_samples.saturating_add(1);
            max_clipped_amplitude = max_clipped_amplitude.max(amplitude);
        }
        *sample = sample.clamp(-1.0, 1.0);
    }

    if clipped_samples > 0 {
        clip_event_count.fetch_add(clipped_samples, Ordering::Relaxed);
        let peak_db = 20.0 * max_clipped_amplitude.log10();
        let current_peak = f32::from_bits(clip_peak_db.load(Ordering::Relaxed));
        if peak_db > current_peak {
            clip_peak_db.store(peak_db.to_bits(), Ordering::Relaxed);
        }
    }
}

/// The fixed 80 Hz high-pass of the input pre-filter. Every place that runs it,
/// and the response reported to the UI, builds it here.
pub(super) fn new_input_pre_filter(sample_rate: f64) -> Biquad {
    Biquad::new(
        BiquadType::HighPass,
        INPUT_PREFILTER_HZ,
        0.0,
        INPUT_PREFILTER_Q,
        sample_rate,
    )
}

#[inline]
pub(super) fn apply_input_pre_filter(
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

/// Magnitude response, in dB, of the bilinear DC blocker `apply_input_pre_filter`
/// runs: `y[n] = g * (x[n] - x[n-1]) + a * y[n-1]`, using the same `(a, g)`.
pub(super) fn dc_block_response_db(frequency_hz: f64, sample_rate: f64) -> f64 {
    let omega = 2.0 * std::f64::consts::PI * frequency_hz / sample_rate;
    let (a, g) = dc_block_coeffs(sample_rate);
    let numerator = g * g * (2.0 - 2.0 * omega.cos());
    let denominator = 1.0 - 2.0 * a * omega.cos() + a * a;
    20.0 * (numerator / denominator).sqrt().max(1.0e-10).log10()
}

/// The part of the input conditioning that does not depend on the signal, in dB.
///
/// Raw monitor skips the conditioning. Every other path applies the DC blocker
/// and a high-pass. With cleanup off the high-pass is the fixed 80 Hz one. With
/// cleanup on it is `AdaptiveInputCleanupState`'s, which starts at the same
/// 80 Hz and rises to 100 Hz (Gentle) or 120 Hz (Strong) while rumble is
/// detected; the response is that default. The hum notches, which appear only
/// while hum is detected, are not included.
pub(super) fn static_input_pre_filter_response_db(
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
