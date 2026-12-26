//! Lookahead hard limiter with transparent post safety clamping.
//!
//! Uses a fixed lookahead window (~0.5ms) computed from runtime sample rate.

use crate::dsp::util;

const MAX_LIMITER_LOOKAHEAD_SAMPLES: usize = 1024;
const DEFAULT_CEILING_DB: f64 = crate::config_ranges::LIMITER_CEILING_DEFAULT_DB;

/// Split a lookahead window `n` into two cascaded moving-average lengths
/// `(n1, n2)` whose combined FIR support `n1 + n2 - 1` equals `n` (or `n + 1`
/// for `n == 1`, where both are 1). Cascading two boxcars yields a triangular
/// kernel (-26.5 dB sidelobes vs -13.3 dB) with zero extra delay.
#[inline]
fn triangular_stage_lengths(lookahead_samples: usize) -> (usize, usize) {
    let n = lookahead_samples.max(1);
    if n == 1 {
        return (1, 1);
    }
    let n1 = n.div_ceil(2);
    let n2 = n + 1 - n1;
    (n1, n2)
}

struct FixedMonoQueue {
    data: [(u64, f64); MAX_LIMITER_LOOKAHEAD_SAMPLES],
    head: usize,
    len: usize,
}

impl FixedMonoQueue {
    fn new() -> Self {
        Self {
            data: [(0, 0.0); MAX_LIMITER_LOOKAHEAD_SAMPLES],
            head: 0,
            len: 0,
        }
    }

    fn clear(&mut self) {
        self.head = 0;
        self.len = 0;
    }

    fn front(&self) -> Option<(u64, f64)> {
        (self.len > 0).then_some(self.data[self.head])
    }

    fn back(&self) -> Option<(u64, f64)> {
        if self.len == 0 {
            None
        } else {
            let mut idx = self.head + self.len - 1;
            if idx >= MAX_LIMITER_LOOKAHEAD_SAMPLES {
                idx -= MAX_LIMITER_LOOKAHEAD_SAMPLES;
            }
            Some(self.data[idx])
        }
    }

    fn pop_front(&mut self) {
        if self.len > 0 {
            self.head += 1;
            if self.head == MAX_LIMITER_LOOKAHEAD_SAMPLES {
                self.head = 0;
            }
            self.len -= 1;
            if self.len == 0 {
                self.head = 0;
            }
        }
    }

    fn pop_back(&mut self) {
        if self.len > 0 {
            self.len -= 1;
            if self.len == 0 {
                self.head = 0;
            }
        }
    }

    fn push_back(&mut self, value: (u64, f64)) {
        if self.len == MAX_LIMITER_LOOKAHEAD_SAMPLES {
            self.pop_front();
        }
        let mut idx = self.head + self.len;
        if idx >= MAX_LIMITER_LOOKAHEAD_SAMPLES {
            idx -= MAX_LIMITER_LOOKAHEAD_SAMPLES;
        }
        self.data[idx] = value;
        self.len += 1;
    }
}

/// Hard limiter with lookahead ceiling control
pub struct Limiter {
    /// Ceiling in dB (e.g., -0.5 dB)
    ceiling_db: f64,
    /// Ceiling as linear amplitude (cached)
    ceiling_linear: f64,
    /// Release time constant (exponential smoothing coefficient)
    release_coeff: f64,
    /// Current gain reduction (linear, 0.0 to 1.0)
    gain_reduction: f64,
    /// Immediate ceiling envelope, smoothed by a cascaded 2-stage moving average
    /// (triangular kernel) across the available lookahead window.
    instant_gain: f64,
    gain_stage1: Vec<f64>,
    gain_stage1_sum: f64,
    gain_stage1_idx: usize,
    gain_stage2: Vec<f64>,
    gain_stage2_sum: f64,
    gain_stage2_idx: usize,
    /// Peak hold for metering
    peak_gain_reduction_db: f64,
    /// Sample rate
    sample_rate: f64,
    /// Lookahead delay in samples (computed from sample rate).
    lookahead_samples: usize,
    /// Shared future window and delay line storage.
    delay_buffer: Vec<f32>,
    /// Monotonic max queue for the lookahead window.
    lookahead_max_queue: FixedMonoQueue,
    /// Absolute sample index for window maintenance.
    next_input_index: u64,
    /// Ring write index.
    write_idx: usize,
    /// Whether limiter is enabled
    enabled: bool,
}

impl Limiter {
    /// Create a new limiter
    pub fn new(ceiling_db: f64, release_ms: f64, sample_rate: f64) -> Self {
        Self::new_with_lookahead_ms(ceiling_db, release_ms, sample_rate, 0.5)
    }

    /// Create a limiter with an explicit lookahead for offline evaluation.
    pub fn new_with_lookahead_ms(
        ceiling_db: f64,
        release_ms: f64,
        sample_rate: f64,
        lookahead_ms: f64,
    ) -> Self {
        let ceiling_db = if ceiling_db.is_finite() {
            ceiling_db
        } else {
            DEFAULT_CEILING_DB
        };
        let release_coeff = util::time_constant_to_coeff(release_ms, sample_rate);
        let lookahead_samples = ((lookahead_ms.clamp(0.1, 10.0) / 1000.0 * sample_rate).round()
            as usize)
            .clamp(1, MAX_LIMITER_LOOKAHEAD_SAMPLES);
        let (stage1_len, stage2_len) = triangular_stage_lengths(lookahead_samples);

        Self {
            ceiling_db,
            ceiling_linear: util::db_to_linear(ceiling_db),
            release_coeff,
            gain_reduction: 1.0,
            instant_gain: 1.0,
            gain_stage1: vec![1.0; stage1_len],
            gain_stage1_sum: stage1_len as f64,
            gain_stage1_idx: 0,
            gain_stage2: vec![1.0; stage2_len],
            gain_stage2_sum: stage2_len as f64,
            gain_stage2_idx: 0,
            peak_gain_reduction_db: 0.0,
            sample_rate,
            lookahead_samples,
            delay_buffer: vec![0.0; lookahead_samples],
            lookahead_max_queue: FixedMonoQueue::new(),
            next_input_index: 0,
            write_idx: 0,
            enabled: true,
        }
    }

    /// Create with default parameters (-0.5 dB ceiling, 50ms release)
    pub fn default_settings(sample_rate: f64) -> Self {
        Self::new(
            DEFAULT_CEILING_DB,
            crate::config_ranges::LIMITER_RELEASE_DEFAULT_MS,
            sample_rate,
        )
    }

    /// Set ceiling in dB
    pub fn set_ceiling(&mut self, ceiling_db: f64) {
        if !ceiling_db.is_finite() {
            return;
        }
        let previous_ceiling = self.ceiling_linear;
        self.ceiling_db = ceiling_db.min(0.0);
        self.ceiling_linear = util::db_to_linear(self.ceiling_db);
        if self.enabled && self.ceiling_linear < previous_ceiling {
            self.replan_pending_audio();
        }
    }

    /// Apply the current ceiling to audio already queued in the delay line.
    ///
    /// A stricter limit (tighter ceiling or re-enable) must take effect
    /// immediately, even for audio planned under the old one. Reduce its gain
    /// instead of clipping queued peaks while the lookahead history catches up.
    fn replan_pending_audio(&mut self) {
        let pending_peak = self.lookahead_peak_abs();
        if pending_peak <= self.ceiling_linear {
            return;
        }
        let gain_cap = self.ceiling_linear / pending_peak;
        self.instant_gain = self.instant_gain.min(gain_cap);
        self.gain_stage1_sum = 0.0;
        for gain in &mut self.gain_stage1 {
            *gain = gain.min(gain_cap);
            self.gain_stage1_sum += *gain;
        }
        self.gain_stage2_sum = 0.0;
        for gain in &mut self.gain_stage2 {
            *gain = gain.min(gain_cap);
            self.gain_stage2_sum += *gain;
        }
        self.gain_reduction =
            (self.gain_stage2_sum / self.gain_stage2.len() as f64).clamp(0.0, 1.0);
    }

    /// Get current ceiling in dB
    pub fn ceiling_db(&self) -> f64 {
        self.ceiling_db
    }

    /// Set release time in ms
    pub fn set_release_time(&mut self, release_ms: f64) {
        self.release_coeff = util::time_constant_to_coeff(release_ms, self.sample_rate);
    }

    /// Change lookahead before processing starts.
    ///
    /// This resizes internal storage and is not safe on a realtime callback.
    pub fn set_lookahead_ms(&mut self, lookahead_ms: f64) {
        let samples = ((lookahead_ms.clamp(0.1, 10.0) / 1000.0 * self.sample_rate).round()
            as usize)
            .clamp(1, MAX_LIMITER_LOOKAHEAD_SAMPLES);
        if samples != self.lookahead_samples {
            self.lookahead_samples = samples;
            let (stage1_len, stage2_len) = triangular_stage_lengths(samples);
            self.delay_buffer.resize(samples, 0.0);
            self.gain_stage1.resize(stage1_len, 1.0);
            self.gain_stage2.resize(stage2_len, 1.0);
            self.reset();
        }
    }

    /// Get configured lookahead in samples.
    pub fn lookahead_samples(&self) -> usize {
        self.lookahead_samples
    }

    /// Get lookahead in milliseconds.
    pub fn lookahead_ms(&self) -> f64 {
        self.lookahead_samples as f64 / self.sample_rate * 1000.0
    }

    /// Enable or disable limiting.
    ///
    /// The delay line keeps running while disabled so toggling never shifts
    /// the output timeline; disabling releases the gain toward unity.
    pub fn set_enabled(&mut self, enabled: bool) {
        let enabling = enabled && !self.enabled;
        self.enabled = enabled;
        if enabling {
            self.replan_pending_audio();
        }
    }

    /// Check if limiter is enabled
    pub fn is_enabled(&self) -> bool {
        self.enabled
    }

    /// Get current gain reduction in dB (for metering)
    pub fn current_gain_reduction(&self) -> f64 {
        if self.gain_reduction >= 1.0 {
            0.0
        } else {
            util::linear_to_db(self.gain_reduction, 1e-10)
        }
    }

    /// Get peak gain reduction since last query (for metering)
    pub fn peak_gain_reduction_and_reset(&mut self) -> f64 {
        let peak = self.peak_gain_reduction_db;
        self.peak_gain_reduction_db = 0.0;
        peak
    }

    #[inline]
    fn lookahead_peak_abs(&self) -> f64 {
        self.lookahead_max_queue
            .front()
            .map(|(_, peak)| peak)
            .unwrap_or(0.0)
    }

    #[inline]
    fn push_lookahead_sample(&mut self, sample_abs: f64) {
        let sample_index = self.next_input_index;
        while let Some((_, tail_peak)) = self.lookahead_max_queue.back() {
            if tail_peak > sample_abs {
                break;
            }
            self.lookahead_max_queue.pop_back();
        }
        self.lookahead_max_queue
            .push_back((sample_index, sample_abs));

        self.next_input_index = self.next_input_index.saturating_add(1);
        let oldest_kept_index = self
            .next_input_index
            .saturating_sub(self.lookahead_samples as u64);
        while let Some((front_index, _)) = self.lookahead_max_queue.front() {
            if front_index >= oldest_kept_index {
                break;
            }
            self.lookahead_max_queue.pop_front();
        }
    }

    #[inline]
    fn apply_ceiling(&self, sample: f64) -> f64 {
        sample.clamp(-self.ceiling_linear, self.ceiling_linear)
    }

    #[inline]
    fn process_sample_no_meter(&mut self, input: f32) -> f32 {
        // Sanitize non-finite input before queue comparisons so NaN cannot
        // evict the monotonic max queue and drop protection for queued peaks.
        let input = if input.is_finite() { input } else { 0.0 };
        let input_abs = (input as f64).abs();

        // Compute planning peak before overwriting the slot so the delayed
        // sample being output now remains part of the decision window.
        let delayed = self.delay_buffer[self.write_idx] as f64;
        let peak = self.lookahead_peak_abs().max(input_abs);

        // Current sample is then written into the future side of the ring.
        self.delay_buffer[self.write_idx] = input;
        self.push_lookahead_sample(input_abs);
        let target_gain = if self.enabled && peak > self.ceiling_linear {
            self.ceiling_linear / peak
        } else {
            1.0
        };

        if target_gain < self.instant_gain {
            self.instant_gain = target_gain;
        } else {
            self.instant_gain =
                self.release_coeff * self.instant_gain + (1.0 - self.release_coeff) * target_gain;
        }

        // Cascaded 2-stage boxcar (triangular kernel) with total support
        // n1 + n2 - 1 == lookahead_samples. Every envelope value in both
        // stages already includes the delayed sample's peak, so the S-shaped
        // attack reaches ceiling gain before that sample exits the delay.
        let stage1_len = self.gain_stage1.len();
        let old_stage1 = self.gain_stage1[self.gain_stage1_idx];
        self.gain_stage1[self.gain_stage1_idx] = self.instant_gain;
        self.gain_stage1_sum += self.instant_gain - old_stage1;
        self.gain_stage1_idx += 1;
        if self.gain_stage1_idx == stage1_len {
            self.gain_stage1_idx = 0;
        }
        let stage1_avg = self.gain_stage1_sum / stage1_len as f64;

        let stage2_len = self.gain_stage2.len();
        let old_stage2 = self.gain_stage2[self.gain_stage2_idx];
        self.gain_stage2[self.gain_stage2_idx] = stage1_avg;
        self.gain_stage2_sum += stage1_avg - old_stage2;
        self.gain_stage2_idx += 1;
        if self.gain_stage2_idx == stage2_len {
            self.gain_stage2_idx = 0;
        }
        self.gain_reduction = (self.gain_stage2_sum / stage2_len as f64).clamp(0.0, 1.0);
        self.write_idx += 1;
        if self.write_idx == self.lookahead_samples {
            self.write_idx = 0;
        }

        let limited = delayed * self.gain_reduction;
        if self.enabled {
            self.apply_ceiling(limited) as f32
        } else {
            limited as f32
        }
    }

    /// Process a single sample
    #[inline]
    pub fn process_sample(&mut self, input: f32) -> f32 {
        let output = self.process_sample_no_meter(input);
        let reduction_db = if self.gain_reduction < 1.0 {
            -util::linear_to_db(self.gain_reduction, 1e-10)
        } else {
            0.0
        };
        if reduction_db > self.peak_gain_reduction_db {
            self.peak_gain_reduction_db = reduction_db;
        }
        output
    }

    /// Process a block of samples in-place
    pub fn process_block_inplace(&mut self, buffer: &mut [f32]) {
        let mut min_gain_reduction = 1.0_f64;
        for sample in buffer.iter_mut() {
            *sample = self.process_sample_no_meter(*sample);
            if self.gain_reduction < min_gain_reduction {
                min_gain_reduction = self.gain_reduction;
            }
        }
        if min_gain_reduction < 1.0 {
            let reduction_db = -util::linear_to_db(min_gain_reduction, 1e-10);
            if reduction_db > self.peak_gain_reduction_db {
                self.peak_gain_reduction_db = reduction_db;
            }
        }
    }

    /// Reset limiter state
    pub fn reset(&mut self) {
        self.gain_reduction = 1.0;
        self.instant_gain = 1.0;
        self.gain_stage1.fill(1.0);
        self.gain_stage1_sum = self.gain_stage1.len() as f64;
        self.gain_stage1_idx = 0;
        self.gain_stage2.fill(1.0);
        self.gain_stage2_sum = self.gain_stage2.len() as f64;
        self.gain_stage2_idx = 0;
        self.peak_gain_reduction_db = 0.0;
        self.next_input_index = 0;
        self.write_idx = 0;
        self.delay_buffer.fill(0.0);
        self.lookahead_max_queue.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lowering_ceiling_replans_pending_audio_before_the_safety_clamp() {
        let mut limiter = Limiter::new(-0.5, 50.0, 48_000.0);
        for index in 0..96 {
            limiter.process_sample(if index % 2 == 0 { 0.9 } else { 0.1 });
        }
        limiter.set_ceiling(-6.0);
        for index in 0..96 {
            let delayed = limiter.delay_buffer[limiter.write_idx] as f64;
            let output = limiter.process_sample(if index % 2 == 0 { 0.9 } else { 0.1 });
            let unclamped = delayed * limiter.gain_reduction;
            assert!(
                unclamped.abs() <= limiter.ceiling_linear + 1e-7,
                "old gain history exceeded the new ceiling before clamp: {unclamped}"
            );
            assert!((output as f64 - unclamped).abs() < 1e-7);
        }
    }

    #[test]
    fn lookahead_spreads_attack_before_the_peak_without_relying_on_clipping() {
        for rate in [44_100.0, 48_000.0, 96_000.0] {
            let mut limiter = Limiter::new(-6.0, 50.0, rate);
            let delay = limiter.lookahead_samples();
            for _ in 0..delay * 2 {
                limiter.process_sample(0.25);
            }
            let target = limiter.ceiling_linear;
            let before = limiter.gain_reduction;
            let first = limiter.process_sample(1.0);
            let attack_step = before - limiter.gain_reduction;
            assert!(attack_step <= (1.0 - target) / delay as f64 + 1e-10);
            assert!(limiter.gain_reduction > target + 0.1);
            assert!((first as f64 - 0.25 * limiter.gain_reduction).abs() < 1e-7);
            for _ in 1..delay {
                limiter.process_sample(0.25);
            }
            let peak_output = limiter.process_sample(0.25);
            assert!((peak_output as f64 - target).abs() < 1e-7);
        }
    }

    #[test]
    fn lookahead_gain_bounds_delayed_peaks_before_the_safety_clamp() {
        let mut limiter = Limiter::new(-3.0, 50.0, 48_000.0);
        let mut state = 0x9e3779b9_u32;
        for _ in 0..20_000 {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            let input = (state as f64 / u32::MAX as f64 * 4.0 - 2.0) as f32;
            let delayed = limiter.delay_buffer[limiter.write_idx] as f64;
            let output = limiter.process_sample(input);
            let unclamped = delayed * limiter.gain_reduction;
            assert!(unclamped.abs() <= limiter.ceiling_linear + 1e-10);
            assert!((output as f64 - unclamped).abs() < 1e-7);
        }
    }

    #[test]
    fn test_lookahead_scales_with_sample_rate() {
        let lim_44 = Limiter::new(-0.5, 50.0, 44_100.0);
        let lim_48 = Limiter::new(-0.5, 50.0, 48_000.0);
        let lim_96 = Limiter::new(-0.5, 50.0, 96_000.0);
        let lim_192 = Limiter::new(-0.5, 50.0, 192_000.0);
        let lim_384 = Limiter::new(-0.5, 50.0, 384_000.0);

        assert_eq!(lim_44.lookahead_samples(), 22);
        assert_eq!(lim_48.lookahead_samples(), 24);
        assert_eq!(lim_96.lookahead_samples(), 48);
        assert_eq!(lim_192.lookahead_samples(), 96);
        assert_eq!(lim_384.lookahead_samples(), 192);
    }

    #[test]
    fn test_limiter_no_reduction_below_ceiling() {
        let mut lim = Limiter::new(-0.5, 50.0, 48_000.0);
        let input = 0.5f32;
        let mut output = 0.0f32;
        for _ in 0..(lim.lookahead_samples() + 8) {
            output = lim.process_sample(input);
        }
        assert!((output - input).abs() < 0.02);
    }

    #[test]
    fn test_limiter_reduces_above_ceiling() {
        let mut lim = Limiter::new(-6.0, 50.0, 48_000.0);
        let mut peak = 0.0f32;
        for _ in 0..(lim.lookahead_samples() + 64) {
            let output = lim.process_sample(0.9);
            peak = peak.max(output.abs());
        }
        assert!(peak <= 0.51);
    }

    #[test]
    fn test_limiter_disabled_is_unity_gain_through_the_same_delay() {
        let mut lim = Limiter::new(-6.0, 50.0, 48_000.0);
        lim.set_enabled(false);
        let delay = lim.lookahead_samples();

        let input: Vec<f32> = (0..delay + 64)
            .map(|n| 0.9 * (n as f32 * 0.05).sin())
            .collect();
        let output: Vec<f32> = input.iter().map(|&x| lim.process_sample(x)).collect();

        assert!(output[..delay].iter().all(|&y| y == 0.0));
        assert_eq!(&output[delay..], &input[..64]);
    }

    #[test]
    fn test_limiter_toggle_below_ceiling_never_shifts_the_timeline() {
        let mut lim = Limiter::new(-6.0, 50.0, 48_000.0);
        let delay = lim.lookahead_samples();
        let signal = |n: usize| 0.3 * (n as f32 * 0.021).sin();

        for n in 0..4_000 {
            match n {
                1_000 => lim.set_enabled(false),
                2_500 => lim.set_enabled(true),
                _ => {}
            }
            let output = lim.process_sample(signal(n));
            let expected = if n >= delay { signal(n - delay) } else { 0.0 };
            assert!(
                (output - expected).abs() < 1e-6,
                "sample {n}: {output} != {expected}"
            );
        }
    }

    #[test]
    fn test_limiter_disable_while_limiting_releases_smoothly() {
        let sample_rate = 48_000.0;
        let mut lim = Limiter::new(-6.0, 50.0, sample_rate);
        let signal = |n: usize| {
            (0.9 * (2.0 * std::f64::consts::PI * 220.0 * n as f64 / sample_rate).sin()) as f32
        };
        // Largest per-sample change of the unprocessed sine.
        let sine_slope = (0.9 * 2.0 * std::f64::consts::PI * 220.0 / sample_rate) as f32;

        let mut previous = 0.0_f32;
        let mut max_step = 0.0_f32;
        for n in 0..24_000 {
            if n == 12_000 {
                assert!(lim.current_gain_reduction() < -3.0);
                lim.set_enabled(false);
            }
            let output = lim.process_sample(signal(n));
            if n > 6_000 {
                max_step = max_step.max((output - previous).abs());
            }
            previous = output;
        }

        assert!(max_step < sine_slope * 1.05, "max step {max_step}");
        assert!(lim.current_gain_reduction() > -0.1);
    }

    #[test]
    fn test_limiter_enable_with_queued_overs_still_holds_the_ceiling() {
        let mut lim = Limiter::new(-6.0, 50.0, 48_000.0);
        let ceiling = 10.0_f32.powf(-6.0 / 20.0);
        lim.set_enabled(false);
        for _ in 0..lim.lookahead_samples() {
            lim.process_sample(0.9);
        }

        lim.set_enabled(true);
        for _ in 0..(lim.lookahead_samples() * 4) {
            assert!(lim.process_sample(0.9).abs() <= ceiling + 1e-6);
        }
    }

    #[test]
    fn test_limiter_release() {
        let mut lim = Limiter::new(-6.0, 10.0, 48_000.0);
        for _ in 0..(lim.lookahead_samples() + 100) {
            lim.process_sample(0.9);
        }

        let initial_reduction = lim.gain_reduction;
        for _ in 0..1000 {
            lim.process_sample(0.1);
        }
        assert!(lim.gain_reduction > initial_reduction);
    }

    #[test]
    fn test_limiter_process_block_inplace_respects_ceiling() {
        let mut lim = Limiter::new(-3.0, 50.0, 48_000.0);
        let ceiling_linear = 10.0_f64.powf(-3.0 / 20.0) as f32;
        let mut block = vec![1.2f32; 256];
        lim.process_block_inplace(&mut block);

        for sample in block.iter().skip(lim.lookahead_samples()) {
            assert!(sample.abs() <= ceiling_linear + 0.002);
        }
    }

    #[test]
    fn test_limiter_ceiling_clamp_is_transparent_below_ceiling() {
        let lim = Limiter::new(-6.0, 50.0, 48_000.0);
        let sample = lim.ceiling_linear * 0.5;

        assert_eq!(lim.apply_ceiling(sample), sample);
        assert_eq!(lim.apply_ceiling(-sample), -sample);
    }

    #[test]
    fn test_limiter_ceiling_clamp_caps_both_polarities() {
        let lim = Limiter::new(-6.0, 50.0, 48_000.0);

        assert_eq!(
            lim.apply_ceiling(lim.ceiling_linear * 2.0),
            lim.ceiling_linear
        );
        assert_eq!(
            lim.apply_ceiling(-lim.ceiling_linear * 2.0),
            -lim.ceiling_linear
        );
    }

    #[test]
    fn test_limiter_includes_delayed_sample_in_peak_planning() {
        let mut lim = Limiter::new(-6.0, 50.0, 48_000.0);
        lim.process_sample(0.9);
        let mut delayed_output = 0.0f32;
        for _ in 0..lim.lookahead_samples() {
            delayed_output = lim.process_sample(0.0);
        }

        assert!(lim.gain_reduction < 0.95);
        assert!(delayed_output.abs() <= 0.51);
    }

    #[test]
    fn test_peak_gain_reduction_and_reset_reports_and_clears_peak() {
        let mut lim = Limiter::new(-6.0, 50.0, 48_000.0);
        for _ in 0..(lim.lookahead_samples() + 8) {
            lim.process_sample(0.95);
        }
        let peak = lim.peak_gain_reduction_and_reset();
        assert!(peak > 0.0);
        assert_eq!(lim.peak_gain_reduction_and_reset(), 0.0);
    }

    #[test]
    fn test_set_ceiling_clamps_to_zero_db_max() {
        let mut lim = Limiter::new(-6.0, 50.0, 48_000.0);
        lim.set_ceiling(3.0);
        assert_eq!(lim.ceiling_db(), 0.0);
    }

    #[test]
    fn test_lookahead_peak_expires_when_sample_leaves_window() {
        let mut lim = Limiter::new(-6.0, 50.0, 48_000.0);

        lim.process_sample(0.95);
        assert!(lim.lookahead_peak_abs() > 0.94);

        for _ in 0..lim.lookahead_samples() {
            lim.process_sample(0.0);
        }

        assert_eq!(lim.lookahead_peak_abs(), 0.0);
    }

    #[test]
    fn test_non_finite_ceiling_is_ignored() {
        let mut lim = Limiter::new(-6.0, 50.0, 48_000.0);
        for ceiling in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            lim.set_ceiling(ceiling);
            assert_eq!(lim.ceiling_db(), -6.0, "{ceiling}");
        }
    }

    #[test]
    fn test_constructors_sanitize_non_finite_ceiling() {
        let default_linear = util::db_to_linear(-0.5);
        for ceiling in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut lim = Limiter::new(ceiling, 50.0, 48_000.0);
            assert_eq!(lim.ceiling_db(), -0.5, "{ceiling}");
            let mut lookahead = Limiter::new_with_lookahead_ms(ceiling, 50.0, 48_000.0, 1.0);
            assert_eq!(lookahead.ceiling_db(), -0.5, "{ceiling}");
            for sample in [&mut lim, &mut lookahead] {
                for _ in 0..2_000 {
                    assert!(f64::from(sample.process_sample(1.5)).abs() <= default_linear);
                }
            }
        }
    }

    #[test]
    fn triangular_window_matches_lookahead_and_smooths_attack_onset() {
        let mut lim = Limiter::new(-6.0, 50.0, 48_000.0);
        let delay = lim.lookahead_samples();
        let (n1, n2) = triangular_stage_lengths(delay);
        assert_eq!(n1 + n2 - 1, delay);
        for _ in 0..delay * 2 {
            lim.process_sample(0.25);
        }
        let target = lim.ceiling_linear;
        let before = lim.gain_reduction;
        lim.process_sample(1.0);
        let first_step = before - lim.gain_reduction;
        // Cascaded 2-stage moving average initial step is ~1/(n1*n2) vs 1/n for boxcar.
        let boxcar_step = (1.0 - target) / delay as f64;
        assert!(
            first_step < boxcar_step * 0.25,
            "first_step={first_step} boxcar_step={boxcar_step}"
        );
    }

    #[test]
    fn nan_input_does_not_evict_queued_peak_protection() {
        let mut lim = Limiter::new(-6.0, 50.0, 48_000.0);
        let delay = lim.lookahead_samples();
        lim.process_sample(0.95);
        assert!(lim.lookahead_peak_abs() > 0.94);

        // Inject non-finite samples while 0.95 is still inside the delay line.
        lim.process_sample(f32::NAN);
        lim.process_sample(f32::INFINITY);
        lim.process_sample(f32::NEG_INFINITY);
        assert!(
            lim.lookahead_peak_abs() > 0.94,
            "non-finite input evicted queued peak protection: {}",
            lim.lookahead_peak_abs()
        );

        let mut delayed_output = 0.0_f32;
        for _ in 3..delay {
            delayed_output = lim.process_sample(0.0);
        }
        assert!(delayed_output.is_finite());
        assert!(
            delayed_output.abs() <= lim.ceiling_linear as f32 + 1e-6,
            "delayed peak leaked past ceiling after NaN: {delayed_output}"
        );
        assert!(lim.gain_reduction < 0.95);
    }
}
