//! 2x Oversampled ADAA1 Tube / Console Warmth Saturator.
//!
//! Combines three textbook building blocks in `f64` precision with zero heap
//! allocations and zero realtime-unsafe operations:
//!
//! 1. **HIIR 2x Polyphase Half-Band Allpass IIR Oversampler** (order 17,
//!    8 elliptic coefficients, transition band `tb = 0.05`, `-106.59 dB`
//!    stopband / image rejection, exact allpass cascade in linear limit).
//! 2. **Biased Triode / Console Soft-Clipper with Exact 1st-Order ADAA**
//!    (Parker et al., DAFx-16):
//!    `f_b(x) = tanh(x + b) - tanh(b)`, normalized for exact small-signal
//!    unity gain `inv_lin_gain = 1 / (drive * sech^2(b))`, evaluated via the
//!    overflow-proof first antiderivative `F_1(x, b) = ln(cosh(x + b)) -
//!    ln(cosh(b)) - x * tanh(b)` on the current and previous 2x un-driven
//!    samples so live `drive`/`character` sweeps never spike.
//!    Dry/wet blending occurs in the 2x domain against the exact half-sample
//!    delayed dry signal `0.5 * (u_n + u_{n-1})` for zero comb filtering.
//! 3. **1st-Order 10 Hz DC Blocker** (post-downsampler, 1x rate) to strip
//!    asymmetric even-harmonic rectification offset, followed by a 5 ms linear
//!    bypass crossfade with true bit-exact passthrough when idle (disabled or
//!    `mix == 0.0`).

use crate::config_ranges::{
    WARMTH_CHARACTER_DEFAULT as DEFAULT_CHARACTER, WARMTH_CHARACTER_MAX as CHARACTER_MAX,
    WARMTH_CHARACTER_MIN as CHARACTER_MIN, WARMTH_DRIVE_DEFAULT_DB as DEFAULT_DRIVE_DB,
    WARMTH_DRIVE_MAX_DB as DRIVE_MAX_DB, WARMTH_DRIVE_MIN_DB as DRIVE_MIN_DB,
    WARMTH_MIX_DEFAULT as DEFAULT_MIX, WARMTH_MIX_MAX as MIX_MAX, WARMTH_MIX_MIN as MIX_MIN,
};
use std::f64::consts::{LN_2, PI};

const DEFAULT_SAMPLE_RATE: f64 = 48_000.0;
/// Flush recursive state registers well above `f64::MIN_POSITIVE` (~2.2e-308)
/// so offline callers without hardware FTZ/DAZ never hit x86 subnormal stalls.
const DENORMAL_FLOOR: f64 = 1e-100;

const BIAS_SCALE: f64 = 0.5;
const ADAA_DX_EPS: f64 = 1e-5;
const ADAA_REL_DX_EPS: f64 = 1e-9;

const DC_BLOCKER_CUTOFF_HZ: f64 = 10.0;
const PARAM_SMOOTH_TIME_S: f64 = 0.010;
const PARAM_SETTLE_EPS: f64 = 1e-12;
const BYPASS_CROSSFADE_TIME_S: f64 = 0.005;

/// Verified elliptic half-band allpass coefficients (HIIR, order 17, `tb = 0.05`).
#[allow(clippy::excessive_precision)]
const BRANCH0_COEFFS: [f64; 4] = [
    0.035832787460102371,
    0.27204013745758349,
    0.57205718923775395,
    0.82712475714336098,
];

#[allow(clippy::excessive_precision)]
const BRANCH1_COEFFS: [f64; 4] = [
    0.13409013859305352,
    0.42432486361534966,
    0.70629213515734091,
    0.9415030923437967,
];

#[inline]
fn flush_denormal(value: f64) -> f64 {
    if value.abs() < DENORMAL_FLOOR {
        0.0
    } else {
        value
    }
}

#[inline]
fn sanitize_sample_rate(sample_rate: f64) -> f64 {
    if sample_rate.is_finite() && sample_rate > 0.0 {
        sample_rate
    } else {
        DEFAULT_SAMPLE_RATE
    }
}

#[inline]
fn sanitize_clamped(value: f64, fallback: f64, min: f64, max: f64) -> f64 {
    if value.is_finite() {
        value.clamp(min, max)
    } else {
        fallback
    }
}

/// Overflow-proof `ln(cosh(z))`, exact to `f64` machine precision across the
/// full floating-point range (including `|z| = 1e6+`).
#[inline]
fn ln_cosh(z: f64) -> f64 {
    let abs_z = z.abs();
    if abs_z > 19.0 {
        return abs_z - LN_2;
    }
    abs_z + (-2.0 * abs_z).exp().ln_1p() - LN_2
}

#[inline]
fn f_b(x: f64, b: f64, tanh_b: f64) -> f64 {
    (x + b).tanh() - tanh_b
}

#[inline]
fn f1(x: f64, b: f64, tanh_b: f64, ln_cosh_b: f64) -> f64 {
    ln_cosh(x + b) - ln_cosh_b - x * tanh_b
}

#[derive(Clone, Copy, Debug)]
struct AllpassBranch {
    coeffs: [f64; 4],
    z1: [f64; 4],
}

impl AllpassBranch {
    const fn new(coeffs: [f64; 4]) -> Self {
        Self {
            coeffs,
            z1: [0.0; 4],
        }
    }

    #[inline]
    fn reset(&mut self) {
        self.z1 = [0.0; 4];
    }

    /// Cascade of four 1st-order allpass sections `A(z; c) = (c + z^-1) / (1 + c * z^-1)`
    /// in canonical 1-state DF-II transposed form.
    #[inline]
    fn process(&mut self, mut x: f64) -> f64 {
        for i in 0..4 {
            let c = self.coeffs[i];
            let y = c * x + self.z1[i];
            self.z1[i] = flush_denormal(x - c * y);
            x = y;
        }
        x
    }
}

#[derive(Clone, Copy, Debug)]
struct HalfBandUpsampler2x {
    branch0: AllpassBranch,
    branch1: AllpassBranch,
}

impl HalfBandUpsampler2x {
    const fn new() -> Self {
        Self {
            branch0: AllpassBranch::new(BRANCH0_COEFFS),
            branch1: AllpassBranch::new(BRANCH1_COEFFS),
        }
    }

    #[inline]
    fn reset(&mut self) {
        self.branch0.reset();
        self.branch1.reset();
    }

    /// Upsample one 1x sample into an `(even, odd)` 2x sample pair.
    #[inline]
    fn process(&mut self, x: f64) -> (f64, f64) {
        (self.branch0.process(x), self.branch1.process(x))
    }
}

#[derive(Clone, Copy, Debug)]
struct HalfBandDownsampler2x {
    branch0: AllpassBranch,
    branch1: AllpassBranch,
}

impl HalfBandDownsampler2x {
    const fn new() -> Self {
        Self {
            branch0: AllpassBranch::new(BRANCH0_COEFFS),
            branch1: AllpassBranch::new(BRANCH1_COEFFS),
        }
    }

    #[inline]
    fn reset(&mut self) {
        self.branch0.reset();
        self.branch1.reset();
    }

    /// Downsample an `(even, odd)` 2x sample pair `(y[2n], y[2n+1])` to 1x.
    #[inline]
    fn process(&mut self, y0: f64, y1: f64) -> f64 {
        0.5 * (self.branch0.process(y1) + self.branch1.process(y0))
    }
}

#[derive(Clone, Copy, Debug)]
struct NonlinearCache {
    drive: f64,
    bias: f64,
    tanh_b: f64,
    ln_cosh_b: f64,
    inv_lin_gain: f64,
}

impl NonlinearCache {
    #[inline]
    fn compute(drive_db: f64, character: f64) -> Self {
        let drive = 10.0_f64.powf(drive_db / 20.0);
        let bias = BIAS_SCALE * character;
        let tanh_b = bias.tanh();
        let ln_cosh_b = ln_cosh(bias);
        let sech2_b = 1.0 - tanh_b * tanh_b;
        let inv_lin_gain = 1.0 / (drive * sech2_b);
        Self {
            drive,
            bias,
            tanh_b,
            ln_cosh_b,
            inv_lin_gain,
        }
    }
}

/// RT-safe 2x oversampled ADAA1 Tube / Console Warmth processor.
#[derive(Clone, Debug)]
pub struct WarmthProcessor {
    // Configuration targets
    enabled: bool,
    drive_db_target: f64,
    character_target: f64,
    mix_target: f64,

    // Smoothed 1x parameters and cached nonlinear coefficients
    smooth_coeff: f64,
    drive_db_smooth: f64,
    character_smooth: f64,
    mix_smooth: f64,
    nl: NonlinearCache,

    // 2x oversampling + ADAA1 state
    upsampler: HalfBandUpsampler2x,
    downsampler: HalfBandDownsampler2x,
    prev_u_2x: f64,
    prev_f1: f64,

    // 1x 10 Hz DC blocker state
    dc_r: f64,
    dc_x1: f64,
    dc_y1: f64,

    // 5 ms linear bypass crossfade state (`0` = idle bypass, `fade_samples` = fully active)
    fade_samples: usize,
    fade_pos: usize,
}

impl WarmthProcessor {
    /// Create a new warmth processor at `sample_rate` Hz.
    ///
    /// Starts disabled (`enabled = false`) with `drive_db = 6.0`,
    /// `character = 0.35`, and `mix = 0.50`.
    pub fn new(sample_rate: f64) -> Self {
        let sr = sanitize_sample_rate(sample_rate);
        let smooth_coeff = 1.0 - (-1.0 / (PARAM_SMOOTH_TIME_S * sr)).exp();
        let dc_r = (-2.0 * PI * DC_BLOCKER_CUTOFF_HZ / sr).exp();
        let fade_samples = (BYPASS_CROSSFADE_TIME_S * sr).round().max(1.0) as usize;
        let nl = NonlinearCache::compute(DEFAULT_DRIVE_DB, DEFAULT_CHARACTER);

        Self {
            enabled: false,
            drive_db_target: DEFAULT_DRIVE_DB,
            character_target: DEFAULT_CHARACTER,
            mix_target: DEFAULT_MIX,
            smooth_coeff,
            drive_db_smooth: DEFAULT_DRIVE_DB,
            character_smooth: DEFAULT_CHARACTER,
            mix_smooth: DEFAULT_MIX,
            nl,
            upsampler: HalfBandUpsampler2x::new(),
            downsampler: HalfBandDownsampler2x::new(),
            prev_u_2x: 0.0,
            prev_f1: 0.0,
            dc_r,
            dc_x1: 0.0,
            dc_y1: 0.0,
            fade_samples,
            fade_pos: 0,
        }
    }

    #[inline]
    fn is_active(&self) -> bool {
        self.enabled && self.mix_target > 0.0
    }

    #[inline]
    fn reset_dsp_state(&mut self) {
        self.upsampler.reset();
        self.downsampler.reset();
        self.prev_u_2x = 0.0;
        self.prev_f1 = 0.0;
        self.dc_x1 = 0.0;
        self.dc_y1 = 0.0;
    }

    #[inline]
    fn snap_smoothers(&mut self) {
        self.drive_db_smooth = self.drive_db_target;
        self.character_smooth = self.character_target;
        self.mix_smooth = self.mix_target;
        self.nl = NonlinearCache::compute(self.drive_db_smooth, self.character_smooth);
        self.prev_f1 = f1(
            self.nl.drive * self.prev_u_2x,
            self.nl.bias,
            self.nl.tanh_b,
            self.nl.ln_cosh_b,
        );
    }

    /// Enable or disable warmth processing with a click-free 5 ms crossfade.
    pub fn set_enabled(&mut self, enabled: bool) {
        let was_active = self.is_active();
        self.enabled = enabled;
        if self.is_active() && !was_active && self.fade_pos == 0 {
            self.reset_dsp_state();
            self.snap_smoothers();
        }
    }

    /// Whether warmth processing is enabled.
    #[inline]
    pub fn is_enabled(&self) -> bool {
        self.enabled
    }

    /// Set input drive in dB (`0.0..=18.0`). Non-finite values are ignored.
    pub fn set_drive_db(&mut self, drive_db: f64) {
        self.drive_db_target =
            sanitize_clamped(drive_db, self.drive_db_target, DRIVE_MIN_DB, DRIVE_MAX_DB);
    }

    /// Current target drive in dB.
    #[inline]
    pub fn drive_db(&self) -> f64 {
        self.drive_db_target
    }

    /// Set asymmetric triode bias character (`0.0..=1.0`). Non-finite values are ignored.
    pub fn set_character(&mut self, character: f64) {
        self.character_target = sanitize_clamped(
            character,
            self.character_target,
            CHARACTER_MIN,
            CHARACTER_MAX,
        );
    }

    /// Current target character (`0.0..=1.0`).
    #[inline]
    pub fn character(&self) -> f64 {
        self.character_target
    }

    /// Set wet/dry mix (`0.0..=1.0`). Non-finite values are ignored.
    ///
    /// When `mix == 0.0`, processing crossfades out over 5 ms to bit-exact dry
    /// passthrough with zero DSP overhead once settled.
    pub fn set_mix(&mut self, mix: f64) {
        let was_active = self.is_active();
        self.mix_target = sanitize_clamped(mix, self.mix_target, MIX_MIN, MIX_MAX);
        if self.is_active() && !was_active && self.fade_pos == 0 {
            self.reset_dsp_state();
            self.snap_smoothers();
        }
    }

    /// Current target mix (`0.0..=1.0`).
    #[inline]
    pub fn mix(&self) -> f64 {
        self.mix_target
    }

    /// Update all parameters in one click-safe call.
    pub fn set_parameters(&mut self, enabled: bool, drive_db: f64, character: f64, mix: f64) {
        let was_active = self.is_active();
        self.drive_db_target =
            sanitize_clamped(drive_db, self.drive_db_target, DRIVE_MIN_DB, DRIVE_MAX_DB);
        self.character_target = sanitize_clamped(
            character,
            self.character_target,
            CHARACTER_MIN,
            CHARACTER_MAX,
        );
        self.mix_target = sanitize_clamped(mix, self.mix_target, MIX_MIN, MIX_MAX);
        self.enabled = enabled;
        if self.is_active() && !was_active && self.fade_pos == 0 {
            self.reset_dsp_state();
            self.snap_smoothers();
        }
    }

    /// Update all parameters immediately without smoothing or bypass crossfade.
    pub fn set_parameters_immediate(
        &mut self,
        enabled: bool,
        drive_db: f64,
        character: f64,
        mix: f64,
    ) {
        let was_active = self.is_active();
        self.drive_db_target =
            sanitize_clamped(drive_db, self.drive_db_target, DRIVE_MIN_DB, DRIVE_MAX_DB);
        self.character_target = sanitize_clamped(
            character,
            self.character_target,
            CHARACTER_MIN,
            CHARACTER_MAX,
        );
        self.mix_target = sanitize_clamped(mix, self.mix_target, MIX_MIN, MIX_MAX);
        self.enabled = enabled;
        if self.is_active() && !was_active && self.fade_pos == 0 {
            self.reset_dsp_state();
        }
        self.snap_smoothers();
        self.fade_pos = if self.is_active() {
            self.fade_samples
        } else {
            0
        };
    }

    /// Clear all filter, ADAA, and DC blocker states, snap parameter smoothers
    /// to targets, and snap the bypass crossfade to the current active state
    /// (`enabled && mix > 0.0`).
    pub fn reset(&mut self) {
        self.reset_dsp_state();
        self.snap_smoothers();
        self.fade_pos = if self.is_active() {
            self.fade_samples
        } else {
            0
        };
    }

    #[inline]
    fn advance_smoothers(&mut self) {
        let mut nl_dirty = false;

        let drive_diff = self.drive_db_target - self.drive_db_smooth;
        if drive_diff != 0.0 {
            if drive_diff.abs() < PARAM_SETTLE_EPS {
                self.drive_db_smooth = self.drive_db_target;
            } else {
                self.drive_db_smooth += self.smooth_coeff * drive_diff;
            }
            nl_dirty = true;
        }

        let char_diff = self.character_target - self.character_smooth;
        if char_diff != 0.0 {
            if char_diff.abs() < PARAM_SETTLE_EPS {
                self.character_smooth = self.character_target;
            } else {
                self.character_smooth += self.smooth_coeff * char_diff;
            }
            nl_dirty = true;
        }

        let mix_diff = self.mix_target - self.mix_smooth;
        if mix_diff != 0.0 {
            if mix_diff.abs() < PARAM_SETTLE_EPS {
                self.mix_smooth = self.mix_target;
            } else {
                self.mix_smooth += self.smooth_coeff * mix_diff;
            }
        }

        if nl_dirty {
            self.nl = NonlinearCache::compute(self.drive_db_smooth, self.character_smooth);
            self.prev_f1 = f1(
                self.nl.drive * self.prev_u_2x,
                self.nl.bias,
                self.nl.tanh_b,
                self.nl.ln_cosh_b,
            );
        }
    }

    #[inline]
    fn process_2x_sample(&mut self, u_n: f64) -> f64 {
        let nl = self.nl;
        let x_n = nl.drive * u_n;
        let x_prev = nl.drive * self.prev_u_2x;
        let f1_n = f1(x_n, nl.bias, nl.tanh_b, nl.ln_cosh_b);
        let dx = x_n - x_prev;
        let dx_tol = ADAA_DX_EPS.max(ADAA_REL_DX_EPS * x_n.abs().max(x_prev.abs()));

        let raw = if dx.abs() > dx_tol {
            (f1_n - self.prev_f1) / dx
        } else {
            f_b(0.5 * (x_n + x_prev), nl.bias, nl.tanh_b)
        };

        let wet_2x = raw * nl.inv_lin_gain;
        let dry_2x = 0.5 * (u_n + self.prev_u_2x);
        self.prev_u_2x = u_n;
        self.prev_f1 = f1_n;
        dry_2x + self.mix_smooth * (wet_2x - dry_2x)
    }

    #[inline]
    fn dc_block(&mut self, x: f64) -> f64 {
        let y = x - self.dc_x1 + self.dc_r * self.dc_y1;
        self.dc_x1 = flush_denormal(x);
        self.dc_y1 = flush_denormal(y);
        y
    }

    /// Process one audio sample.
    ///
    /// When disabled (or `mix == 0.0`) and the bypass crossfade has finished,
    /// returns `input` bit-for-bit with zero DSP overhead.
    #[inline]
    pub fn process_sample(&mut self, input: f32) -> f32 {
        let active = self.is_active();
        if !active && self.fade_pos == 0 {
            return input;
        }

        let dry_1x = if input.is_finite() {
            f64::from(input)
        } else {
            0.0
        };

        self.advance_smoothers();

        let (u0, u1) = self.upsampler.process(dry_1x);
        let y0 = self.process_2x_sample(u0);
        let y1 = self.process_2x_sample(u1);
        let down = self.downsampler.process(y0, y1);
        let wet_1x = self.dc_block(down);

        let out_1x = if active {
            if self.fade_pos < self.fade_samples {
                self.fade_pos += 1;
                let alpha = self.fade_pos as f64 / self.fade_samples as f64;
                dry_1x + alpha * (wet_1x - dry_1x)
            } else {
                wet_1x
            }
        } else {
            self.fade_pos = self.fade_pos.saturating_sub(1);
            if self.fade_pos == 0 {
                dry_1x
            } else {
                let alpha = self.fade_pos as f64 / self.fade_samples as f64;
                dry_1x + alpha * (wet_1x - dry_1x)
            }
        };

        let out_f32 = out_1x as f32;
        if out_f32.is_finite() {
            out_f32
        } else {
            0.0
        }
    }

    /// Process an audio block in-place.
    pub fn process_block_inplace(&mut self, buffer: &mut [f32]) {
        if !self.is_active() && self.fade_pos == 0 {
            return;
        }
        for sample in buffer.iter_mut() {
            *sample = self.process_sample(*sample);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Single-frequency complex DFT peak amplitude over `samples` at `freq_hz`
    /// and `sample_rate`. Exact (zero spectral leakage) whenever
    /// `samples.len() * freq_hz / sample_rate` is an integer.
    fn tone_peak_amplitude(samples: &[f64], freq_hz: f64, sample_rate: f64) -> f64 {
        let mut re = 0.0_f64;
        let mut im = 0.0_f64;
        let omega = 2.0 * PI * freq_hz / sample_rate;
        for (i, &s) in samples.iter().enumerate() {
            let phase = omega * i as f64;
            re += s * phase.cos();
            im -= s * phase.sin();
        }
        2.0 * (re * re + im * im).sqrt() / samples.len() as f64
    }

    fn db(ratio: f64) -> f64 {
        20.0 * ratio.max(1e-15).log10()
    }

    fn dc_blocker_mag(freq_hz: f64, sample_rate: f64) -> f64 {
        let r = (-2.0 * PI * DC_BLOCKER_CUTOFF_HZ / sample_rate).exp();
        let w = 2.0 * PI * freq_hz / sample_rate;
        let num_re = 1.0 - w.cos();
        let num_im = w.sin();
        let den_re = 1.0 - r * w.cos();
        let den_im = r * w.sin();
        ((num_re * num_re + num_im * num_im) / (den_re * den_re + den_im * den_im)).sqrt()
    }

    #[test]
    fn disabled_passthrough_is_bit_exact() {
        let mut proc = WarmthProcessor::new(48_000.0);
        assert!(!proc.is_enabled());
        assert_eq!(proc.drive_db(), DEFAULT_DRIVE_DB);
        assert_eq!(proc.character(), DEFAULT_CHARACTER);
        assert_eq!(proc.mix(), DEFAULT_MIX);

        let inputs = [
            0.0_f32,
            -0.0_f32,
            1e-40_f32,
            f32::MIN_POSITIVE,
            -0.123_456_7,
            0.789_012_3,
            1.0_f32,
            -1.0_f32,
        ];
        for &x in &inputs {
            let y = proc.process_sample(x);
            assert_eq!(y.to_bits(), x.to_bits());
        }

        let mut block = inputs.to_vec();
        proc.process_block_inplace(&mut block);
        for (&expected, &actual) in inputs.iter().zip(block.iter()) {
            assert_eq!(actual.to_bits(), expected.to_bits());
        }
    }

    #[test]
    fn hiir_upsampler_and_downsampler_passband_flatness_and_100db_image_rejection() {
        let fs_1x = 48_000.0;
        let fs_2x = 96_000.0;
        let settle_1x = 1_024_usize;
        let measure_1x = 4_800_usize;

        // 1. Upsampler -> identity -> downsampler must be flat across passband (up to 20 kHz).
        for &freq in &[1_000.0, 12_000.0, 20_000.0] {
            let mut up = HalfBandUpsampler2x::new();
            let mut down = HalfBandDownsampler2x::new();
            let mut out = Vec::with_capacity(measure_1x);
            for n in 0..(settle_1x + measure_1x) {
                let x = (2.0 * PI * freq * n as f64 / fs_1x).cos();
                let (u0, u1) = up.process(x);
                let y = down.process(u0, u1);
                if n >= settle_1x {
                    out.push(y);
                }
            }
            let gain = tone_peak_amplitude(&out, freq, fs_1x);
            assert!(
                (gain - 1.0).abs() < 1e-4,
                "HIIR roundtrip gain at {freq} Hz = {gain}"
            );
        }

        // 2. Upsampler: 12 kHz input -> 36 kHz image in 2x stream must be < -100 dB.
        {
            let mut up = HalfBandUpsampler2x::new();
            let mut stream_2x = Vec::with_capacity(measure_1x * 2);
            for n in 0..(settle_1x + measure_1x) {
                let x = (2.0 * PI * 12_000.0 * n as f64 / fs_1x).cos();
                let (u0, u1) = up.process(x);
                if n >= settle_1x {
                    stream_2x.push(u0);
                    stream_2x.push(u1);
                }
            }
            let sig = tone_peak_amplitude(&stream_2x, 12_000.0, fs_2x);
            let img = tone_peak_amplitude(&stream_2x, 36_000.0, fs_2x);
            assert!((sig - 1.0).abs() < 1e-4, "upsampler passband gain = {sig}");
            let img_rel_db = db(img / sig);
            assert!(
                img_rel_db < -100.0,
                "upsampler 36 kHz image rejection = {img_rel_db:.2} dB (expected < -100 dB)"
            );
        }

        // 3. Downsampler: 36 kHz cosine at 2x (aliases to 12 kHz at 1x) must be < -100 dB.
        {
            let mut down = HalfBandDownsampler2x::new();
            let mut out_1x = Vec::with_capacity(measure_1x);
            for n in 0..(settle_1x + measure_1x) {
                let m0 = (2 * n) as f64;
                let m1 = (2 * n + 1) as f64;
                let y0 = (2.0 * PI * 36_000.0 * m0 / fs_2x).cos();
                let y1 = (2.0 * PI * 36_000.0 * m1 / fs_2x).cos();
                let d = down.process(y0, y1);
                if n >= settle_1x {
                    out_1x.push(d);
                }
            }
            let aliased = tone_peak_amplitude(&out_1x, 12_000.0, fs_1x);
            let rej_db = db(aliased);
            assert!(
                rej_db < -100.0,
                "downsampler 36 kHz stopband rejection = {rej_db:.2} dB (expected < -100 dB)"
            );
        }
    }

    #[test]
    fn small_signal_unity_gain_and_flat_frequency_response() {
        let fs = 48_000.0;
        let amp = 1e-3_f64;
        let settle = 4_800_usize;
        let measure = 4_800_usize;

        // Verify small-signal unity gain across extreme drive/character combos at 1 kHz.
        for &(drive_db, character) in &[(0.0, 0.0), (6.0, 0.35), (12.0, 0.7), (18.0, 1.0)] {
            let mut proc = WarmthProcessor::new(fs);
            proc.set_parameters_immediate(true, drive_db, character, 1.0);
            let mut out = Vec::with_capacity(measure);
            for n in 0..(settle + measure) {
                let x = (amp * (2.0 * PI * 1_000.0 * n as f64 / fs).sin()) as f32;
                let y = f64::from(proc.process_sample(x));
                if n >= settle {
                    out.push(y);
                }
            }
            let gain_db = db(tone_peak_amplitude(&out, 1_000.0, fs) / amp);
            assert!(
                gain_db.abs() < 0.05,
                "small-signal unity gain failed for drive={drive_db} char={character}: {gain_db:.4} dB"
            );
        }

        // Sweep 80 Hz .. 16 kHz and verify:
        // - Core band (80 Hz .. 4 kHz) is within +/-0.15 dB of 0 dB.
        // - Full band (80 Hz .. 16 kHz) matches the exact analytical 2x ADAA1 + 10 Hz DC
        //   blocker response `|H_dc(f)| * cos(pi * f / (2 * fs))` within +/-0.02 dB
        //   (ADAA1 2x midpoint droop is inherently -0.68 dB at 12 kHz, -1.24 dB at 16 kHz).
        let mut proc = WarmthProcessor::new(fs);
        proc.set_parameters_immediate(true, 12.0, 0.7, 1.0);
        for &freq in &[80.0, 200.0, 1_000.0, 4_000.0, 8_000.0, 12_000.0, 16_000.0] {
            proc.reset();
            let mut out = Vec::with_capacity(measure);
            for n in 0..(settle + measure) {
                let x = (amp * (2.0 * PI * freq * n as f64 / fs).sin()) as f32;
                let y = f64::from(proc.process_sample(x));
                if n >= settle {
                    out.push(y);
                }
            }
            let measured_db = db(tone_peak_amplitude(&out, freq, fs) / amp);
            let expected_db = db(dc_blocker_mag(freq, fs) * (PI * freq / (2.0 * fs)).cos());
            assert!(
                (measured_db - expected_db).abs() < 0.02,
                "freq={freq} Hz: measured={measured_db:.4} dB, expected={expected_db:.4} dB"
            );
            if freq <= 4_000.0 {
                assert!(
                    measured_db.abs() < 0.15,
                    "freq={freq} Hz exceeded +/-0.15 dB unity band: {measured_db:.4} dB"
                );
            }
        }
    }

    #[test]
    fn symmetric_vs_asymmetric_harmonic_spectrum() {
        let fs = 48_000.0;
        let f0 = 1_000.0;
        let amp = 0.25_f64;
        let settle = 4_800_usize;
        let measure = 4_800_usize;

        let measure_harmonics = |character: f64| -> (f64, f64) {
            let mut proc = WarmthProcessor::new(fs);
            proc.set_parameters_immediate(true, 12.0, character, 1.0);
            let mut out = Vec::with_capacity(measure);
            for n in 0..(settle + measure) {
                let x = (amp * (2.0 * PI * f0 * n as f64 / fs).sin()) as f32;
                let y = f64::from(proc.process_sample(x));
                if n >= settle {
                    out.push(y);
                }
            }
            let h1 = tone_peak_amplitude(&out, f0, fs);
            let h2 = tone_peak_amplitude(&out, 2.0 * f0, fs);
            let h3 = tone_peak_amplitude(&out, 3.0 * f0, fs);
            (db(h2 / h1), db(h3 / h1))
        };

        let (sym_h2, sym_h3) = measure_harmonics(0.0);
        assert!(
            sym_h2 < -80.0,
            "symmetric mode (character=0.0) should suppress H2 < -80 dB, got {sym_h2:.2} dB"
        );
        assert!(
            sym_h3 > -30.0,
            "symmetric mode should produce strong H3, got {sym_h3:.2} dB"
        );

        let (asym_h2, asym_h3) = measure_harmonics(0.5);
        assert!(
            asym_h2 > -25.0,
            "asymmetric mode (character=0.5) should produce strong H2, got {asym_h2:.2} dB"
        );
        assert!(
            asym_h3 > -30.0,
            "asymmetric mode should also produce H3, got {asym_h3:.2} dB"
        );
    }

    #[test]
    fn adaa1_2x_oversampling_suppresses_aliasing_vs_naive_tanh() {
        let fs = 48_000.0;
        let f0 = 5_000.0;
        let amp = 0.5_f64;
        let drive_db = 18.0;
        let character = 0.5;
        let settle = 4_800_usize;
        let measure = 4_800_usize; // 100 ms: exact cycles for every 1 kHz bin.

        let nl = NonlinearCache::compute(drive_db, character);
        let mut proc = WarmthProcessor::new(fs);
        proc.set_parameters_immediate(true, drive_db, character, 1.0);

        let mut adaa_out = Vec::with_capacity(measure);
        let mut naive_out = Vec::with_capacity(measure);
        for n in 0..(settle + measure) {
            let x = (amp * (2.0 * PI * f0 * n as f64 / fs).sin()) as f32;
            let y_adaa = f64::from(proc.process_sample(x));
            let y_naive = f_b(nl.drive * f64::from(x), nl.bias, nl.tanh_b) * nl.inv_lin_gain;
            if n >= settle {
                adaa_out.push(y_adaa);
                naive_out.push(y_naive);
            }
        }

        // For f0 = 5 kHz at fs = 48 kHz, gcd(5000, 48000) = 1000 Hz.
        // True harmonics in-band: 5, 10, 15, 20 kHz.
        // Every other 1 kHz multiple in 1..20 kHz is pure aliased foldback.
        let alias_freqs = [
            1_000.0, 2_000.0, 3_000.0, 4_000.0, 6_000.0, 7_000.0, 8_000.0, 9_000.0, 11_000.0,
            12_000.0, 13_000.0, 14_000.0, 16_000.0, 17_000.0, 18_000.0, 19_000.0,
        ];

        let alias_rms_db = |signal: &[f64]| -> (f64, f64) {
            let fund = tone_peak_amplitude(signal, f0, fs);
            let mut sum_sq = 0.0_f64;
            let mut max_spur = 0.0_f64;
            for &f in &alias_freqs {
                let mag = tone_peak_amplitude(signal, f, fs);
                sum_sq += mag * mag;
                max_spur = max_spur.max(mag);
            }
            (db(sum_sq.sqrt() / fund), db(max_spur / fund))
        };

        let (adaa_rms, adaa_peak) = alias_rms_db(&adaa_out);
        let (naive_rms, naive_peak) = alias_rms_db(&naive_out);
        let rms_improvement_db = naive_rms - adaa_rms;
        let peak_improvement_db = naive_peak - adaa_peak;

        assert!(
            rms_improvement_db >= 30.0,
            "expected >= 30 dB lower aliased RMS floor: naive={naive_rms:.2} dB, adaa={adaa_rms:.2} dB (diff={rms_improvement_db:.2} dB)"
        );
        assert!(
            peak_improvement_db >= 30.0,
            "expected >= 30 dB lower peak aliased spur: naive={naive_peak:.2} dB, adaa={adaa_peak:.2} dB (diff={peak_improvement_db:.2} dB)"
        );
    }

    #[test]
    fn dc_blocker_removes_asymmetric_rectification_offset() {
        let fs = 48_000.0;
        let f0 = 1_000.0;
        let amp = 0.5_f64;
        // 0.5 s > 31 time constants of the 10 Hz DC blocker (tau ~ 15.9 ms).
        let settle = 24_000_usize;
        let measure = 4_800_usize;

        let mut proc = WarmthProcessor::new(fs);
        proc.set_parameters_immediate(true, 18.0, 1.0, 1.0);

        let mut sum = 0.0_f64;
        let mut sum_sq = 0.0_f64;
        for n in 0..(settle + measure) {
            let x = (amp * (2.0 * PI * f0 * n as f64 / fs).sin()) as f32;
            let y = f64::from(proc.process_sample(x));
            if n >= settle {
                sum += y;
                sum_sq += y * y;
            }
        }
        let dc_offset = (sum / measure as f64).abs();
        let rms = (sum_sq / measure as f64).sqrt();
        let dc_rel_db = db(dc_offset / rms);
        assert!(
            dc_rel_db < -60.0,
            "residual DC offset too high: dc={dc_offset:.3e}, rms={rms:.4}, rel={dc_rel_db:.2} dB"
        );
    }

    #[test]
    fn mix_blend_has_zero_comb_filtering() {
        let fs = 48_000.0;
        let settle = 4_800_usize;
        let measure = 4_800_usize;
        let freqs = [
            80.0, 200.0, 500.0, 1_000.0, 2_000.0, 4_000.0, 8_000.0, 12_000.0, 16_000.0,
        ];
        // `mix == 0.0` bypasses the 2x path completely for bit-exact dry
        // passthrough; use a tiny positive mix to measure the 2x dry branch
        // reference without triggering bypass.
        const DRY_2X_REF_MIX: f64 = 1e-6;

        // 1. Small signal: mix=0.5 must match the 2x dry reference and mix=1.0
        //    within < 0.05 dB across 80 Hz .. 16 kHz (proves exact phase
        //    alignment in the 2x domain, zero comb notches).
        let amp_small = 1e-3_f64;
        for &freq in &freqs {
            let measure_mix = |mix: f64| -> f64 {
                let mut proc = WarmthProcessor::new(fs);
                proc.set_parameters_immediate(true, 12.0, 0.5, mix);
                let mut out = Vec::with_capacity(measure);
                for n in 0..(settle + measure) {
                    let x = (amp_small * (2.0 * PI * freq * n as f64 / fs).sin()) as f32;
                    let y = f64::from(proc.process_sample(x));
                    if n >= settle {
                        out.push(y);
                    }
                }
                db(tone_peak_amplitude(&out, freq, fs) / amp_small)
            };

            let g0 = measure_mix(DRY_2X_REF_MIX);
            let g50 = measure_mix(0.5);
            let g100 = measure_mix(1.0);
            assert!(
                (g50 - g0).abs() < 0.05 && (g50 - g100).abs() < 0.05,
                "comb filtering detected at {freq} Hz: g0={g0:.4}, g50={g50:.4}, g100={g100:.4} dB"
            );
        }

        // 2. Driven signal: mix=0.5 must remain smoothly in-phase between the
        //    2x dry reference and mix=1.0 across 80 Hz .. 16 kHz (within
        //    0.25 dB of linear average of dry & wet magnitudes).
        let amp_driven = 0.2_f64;
        for &freq in &freqs {
            let measure_linear = |mix: f64| -> f64 {
                let mut proc = WarmthProcessor::new(fs);
                proc.set_parameters_immediate(true, 9.0, 0.4, mix);
                let mut out = Vec::with_capacity(measure);
                for n in 0..(settle + measure) {
                    let x = (amp_driven * (2.0 * PI * freq * n as f64 / fs).sin()) as f32;
                    let y = f64::from(proc.process_sample(x));
                    if n >= settle {
                        out.push(y);
                    }
                }
                tone_peak_amplitude(&out, freq, fs)
            };

            let m0 = measure_linear(DRY_2X_REF_MIX);
            let m50 = measure_linear(0.5);
            let m100 = measure_linear(1.0);
            let expected_mid = 0.5 * (m0 + m100);
            let err_db = db(m50 / expected_mid).abs();
            assert!(
                err_db < 0.25,
                "phase cancellation / comb error at {freq} Hz: err={err_db:.4} dB"
            );
        }
    }

    #[test]
    fn mix_zero_is_bit_exact_transparent_passthrough() {
        let fs = 48_000.0;

        // 1. Immediate enabled=true, mix=0.0 must bypass 2x HIIR and 10 Hz DC
        //    blocker completely, returning bit-exact dry samples even on a DC
        //    offset + sub-10 Hz sine + high-frequency sine + special float bits.
        let mut proc = WarmthProcessor::new(fs);
        proc.set_parameters_immediate(true, 18.0, 1.0, 0.0);
        assert!(proc.is_enabled());
        assert_eq!(proc.mix(), 0.0);
        assert_eq!(proc.fade_pos, 0);

        let special_inputs = [
            0.0_f32,
            -0.0_f32,
            1e-40_f32,
            f32::MIN_POSITIVE,
            0.35_f32,
            -0.42_f32,
            1.0_f32,
            -1.0_f32,
        ];
        for &x in &special_inputs {
            assert_eq!(proc.process_sample(x).to_bits(), x.to_bits());
        }

        let dc_plus_low_and_high: Vec<f32> = (0..1_024)
            .map(|n| {
                let t = n as f64 / fs;
                let s = 0.35
                    + 0.25 * (2.0 * PI * 5.0 * t).sin()
                    + 0.20 * (2.0 * PI * 16_000.0 * t).sin();
                s as f32
            })
            .collect();
        for &x in &dc_plus_low_and_high {
            assert_eq!(
                proc.process_sample(x).to_bits(),
                x.to_bits(),
                "mix=0.0 must not apply DC blocker or allpass phase shift"
            );
        }
        let mut block = dc_plus_low_and_high.clone();
        proc.process_block_inplace(&mut block);
        for (&expected, &actual) in dc_plus_low_and_high.iter().zip(block.iter()) {
            assert_eq!(actual.to_bits(), expected.to_bits());
        }

        // 2. reset() while enabled=true, mix=0.0 keeps fade_pos == 0 (bit-exact).
        proc.set_parameters_immediate(true, 15.0, 0.8, 0.75);
        assert_eq!(proc.fade_pos, proc.fade_samples);
        proc.set_mix(0.0);
        proc.reset();
        assert_eq!(proc.fade_pos, 0);
        for &x in &dc_plus_low_and_high[..128] {
            assert_eq!(proc.process_sample(x).to_bits(), x.to_bits());
        }

        // 3. Settling from active (mix=0.5) to mix=0.0 via set_mix(0.0) reaches
        //    bit-exact dry passthrough after the 5 ms crossfade completes.
        proc.set_parameters_immediate(true, 15.0, 0.8, 0.5);
        for &x in &dc_plus_low_and_high[..256] {
            let _ = proc.process_sample(x);
        }
        proc.set_mix(0.0);
        for &x in &dc_plus_low_and_high[..proc.fade_samples] {
            let y = proc.process_sample(x);
            assert!(y.is_finite());
        }
        assert_eq!(proc.fade_pos, 0);
        for &x in &dc_plus_low_and_high {
            assert_eq!(
                proc.process_sample(x).to_bits(),
                x.to_bits(),
                "settled mix=0.0 must be bit-exact passthrough"
            );
        }
    }

    #[test]
    fn mix_zero_transitions_and_mid_fade_toggles_are_click_free() {
        let fs = 48_000.0;
        let f0 = 440.0;
        let amp = 0.25_f64;
        let natural_step = (amp * 2.0 * PI * f0 / fs) as f32;

        // 1. Clean mix 0.0 -> 0.5 -> 0.0 transitions while enabled=true.
        let mut proc = WarmthProcessor::new(fs);
        proc.set_parameters_immediate(true, 15.0, 0.75, 0.0);

        let mut prev = 0.0_f32;
        let mut max_step = 0.0_f32;
        for n in 0..4_800 {
            match n {
                480 => proc.set_mix(0.5),   // idle -> active crossfade
                1_920 => proc.set_mix(0.0), // active -> idle crossfade
                3_000 => proc.set_parameters(true, 18.0, 1.0, 0.6),
                3_900 => proc.set_parameters(true, 18.0, 1.0, 0.0),
                _ => {}
            }
            let x = (amp * (2.0 * PI * f0 * n as f64 / fs).sin()) as f32;
            let y = proc.process_sample(x);
            assert!(y.is_finite(), "non-finite output at sample {n}");
            if n > 0 {
                max_step = max_step.max((y - prev).abs());
            }
            prev = y;
        }
        assert!(
            max_step < natural_step * 3.0 + 0.02,
            "click detected during mix 0.0 <-> 0.5 transition: max_step={max_step} (natural_step={natural_step})"
        );
        // Settled back at mix=0.0 (3900 + 240 < 4800): must be bit-exact dry.
        assert_eq!(proc.fade_pos, 0);
        let probe = -0.271_828_18_f32;
        assert_eq!(proc.process_sample(probe).to_bits(), probe.to_bits());

        // 2. Rapid mid-crossfade toggles between mix=0.0 and mix=0.5 (shorter
        //    than the 240-sample fade) plus DC offset + 120 Hz stimulus.
        let mut rapid = WarmthProcessor::new(fs);
        rapid.set_parameters_immediate(true, 14.0, 0.6, 0.0);
        let mut prev_rapid = 0.0_f32;
        let mut max_rapid_step = 0.0_f32;
        for n in 0..4_800 {
            if (240..3_600).contains(&n) && n % 55 == 0 {
                let target_mix = if (n / 55) % 2 == 0 { 0.5 } else { 0.0 };
                rapid.set_mix(target_mix);
            } else if n == 3_600 {
                rapid.set_mix(0.0);
            }
            let x = (0.15 + 0.25 * (2.0 * PI * 120.0 * n as f64 / fs).sin()) as f32;
            let y = rapid.process_sample(x);
            assert!(
                y.is_finite(),
                "non-finite output during rapid mix toggle at {n}"
            );
            assert!(y.abs() < 2.0, "output blew up during rapid mix toggle: {y}");
            if n > 0 {
                max_rapid_step = max_rapid_step.max((y - prev_rapid).abs());
            }
            prev_rapid = y;
        }
        assert!(
            max_rapid_step < 0.03,
            "click detected during rapid mid-crossfade mix toggles: max_rapid_step={max_rapid_step}"
        );
        assert_eq!(rapid.fade_pos, 0);
        let dc_probe = 0.35_f32;
        assert_eq!(rapid.process_sample(dc_probe).to_bits(), dc_probe.to_bits());
    }

    #[test]
    fn enable_disable_and_live_parameter_ramps_are_click_bounded_and_finite() {
        let fs = 48_000.0;
        let f0 = 440.0;
        let amp = 0.25_f64;
        let natural_step = (amp * 2.0 * PI * f0 / fs) as f32;

        // 1. Live enable/disable toggles and rapid sweeps on a 440 Hz tone.
        let mut proc = WarmthProcessor::new(fs);
        let mut prev = 0.0_f32;
        let mut max_step = 0.0_f32;
        for n in 0..9_600 {
            match n {
                480 => proc.set_enabled(true),
                1_500 => proc.set_parameters(true, 18.0, 1.0, 1.0),
                2_500 => proc.set_parameters(true, 0.0, 0.0, 0.5),
                3_500 => proc.set_parameters(true, 12.0, 0.8, 1.0),
                4_500 => proc.set_enabled(false),
                // Mid-fade re-enable reversal
                4_560 => proc.set_enabled(true),
                5_500 => proc.set_enabled(false),
                _ => {}
            }
            // Also sweep parameters every sample in 2000..2400.
            if (2_000..2_400).contains(&n) {
                let t = (n - 2_000) as f64 / 400.0;
                proc.set_drive_db(18.0 * (1.0 - t));
                proc.set_character(1.0 - t);
                proc.set_mix(0.2 + 0.8 * t);
            }
            let x = (amp * (2.0 * PI * f0 * n as f64 / fs).sin()) as f32;
            let y = proc.process_sample(x);
            assert!(y.is_finite(), "non-finite output at sample {n}");
            if n > 0 {
                max_step = max_step.max((y - prev).abs());
            }
            prev = y;
        }
        assert!(
            max_step < natural_step * 4.0 + 0.05,
            "click detected during toggle/ramp: max_step={max_step} (natural_step={natural_step})"
        );
        // After disable has settled well past 5 ms (5500 -> 9600), output must be bit-exact passthrough.
        let probe = 0.314_159_27_f32;
        assert_eq!(proc.process_sample(probe).to_bits(), probe.to_bits());

        // 2. Rapid character + drive sweeps across dx == 0 (constant plateau) and
        //    dx ~ 1e-6..1e-4 (continuous slow sine crossing the ADAA_DX_EPS threshold).
        for &(label, slow_freq_hz) in &[("constant_dc", 0.0_f64), ("slow_1hz", 1.0_f64)] {
            let mut slow_proc = WarmthProcessor::new(fs);
            slow_proc.set_parameters_immediate(true, 0.0, 0.0, 1.0);
            // Settle initial HIIR/DC state on the stimulus before sweeping.
            let sample_at = |n: usize| -> f32 {
                if slow_freq_hz == 0.0 {
                    0.2_f32
                } else {
                    (0.2 * (2.0 * PI * slow_freq_hz * n as f64 / fs).sin()) as f32
                }
            };
            let settle = 256_usize;
            for n in 0..settle {
                let _ = slow_proc.process_sample(sample_at(n));
            }
            let mut prev_slow = slow_proc.process_sample(sample_at(settle));
            let mut max_slow_step = 0.0_f32;
            for n in (settle + 1)..(settle + 4_800) {
                let phase = (n - settle) as f64 / 4_800.0;
                slow_proc.set_drive_db(18.0 * (0.5 + 0.5 * (2.0 * PI * 7.0 * phase).sin()));
                slow_proc.set_character(0.5 + 0.5 * (2.0 * PI * 11.0 * phase).cos());
                let y = slow_proc.process_sample(sample_at(n));
                assert!(y.is_finite(), "non-finite output on {label} sweep at {n}");
                max_slow_step = max_slow_step.max((y - prev_slow).abs());
                prev_slow = y;
            }
            assert!(
                max_slow_step < 0.005,
                "ADAA parameter-ramp spike near dx~0 ({label}): max_slow_step={max_slow_step}"
            );
        }
    }

    #[test]
    fn extreme_inputs_and_non_finite_values_stay_finite() {
        // Non-finite / non-positive sample rates fall back cleanly.
        for &sr in &[0.0, -48_000.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut proc = WarmthProcessor::new(sr);
            proc.set_parameters_immediate(true, 6.0, 0.35, 0.5);
            let y = proc.process_sample(0.25);
            assert!(y.is_finite(), "non-finite output for sr={sr}");
        }

        // Parameter sanitization: finite clamped, non-finite preserved.
        let mut proc = WarmthProcessor::new(48_000.0);
        proc.set_drive_db(100.0);
        assert_eq!(proc.drive_db(), 18.0);
        proc.set_drive_db(-5.0);
        assert_eq!(proc.drive_db(), 0.0);
        proc.set_drive_db(9.5);
        proc.set_drive_db(f64::NAN);
        proc.set_drive_db(f64::INFINITY);
        proc.set_drive_db(f64::NEG_INFINITY);
        assert_eq!(proc.drive_db(), 9.5);

        proc.set_character(2.0);
        assert_eq!(proc.character(), 1.0);
        proc.set_character(-1.0);
        assert_eq!(proc.character(), 0.0);
        proc.set_character(0.42);
        proc.set_character(f64::NAN);
        proc.set_character(f64::INFINITY);
        assert_eq!(proc.character(), 0.42);

        proc.set_mix(5.0);
        assert_eq!(proc.mix(), 1.0);
        proc.set_mix(-2.0);
        assert_eq!(proc.mix(), 0.0);
        proc.set_mix(0.75);
        proc.set_mix(f64::NAN);
        proc.set_mix(f64::NEG_INFINITY);
        assert_eq!(proc.mix(), 0.75);

        // Extreme and non-finite audio inputs must yield finite outputs and never poison state.
        proc.set_parameters_immediate(true, 18.0, 1.0, 1.0);
        let extremes = [
            1e6_f32,
            -1e6_f32,
            1e12_f32,
            -1e12_f32,
            f32::MAX,
            f32::MIN,
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            0.0_f32,
        ];
        for &x in &extremes {
            let y = proc.process_sample(x);
            assert!(y.is_finite(), "non-finite output for extreme input {x}");
        }
        // Flush and verify normal signal recovery.
        for n in 0..4_800 {
            let x = (0.1 * (2.0 * PI * 1_000.0 * n as f64 / 48_000.0).sin()) as f32;
            let y = proc.process_sample(x);
            assert!(
                y.is_finite(),
                "state poisoned after extreme inputs at sample {n}"
            );
        }
    }

    #[test]
    fn process_block_inplace_makes_zero_heap_allocations() {
        let mut proc = WarmthProcessor::new(48_000.0);
        let mut buffer = [0.0_f32; 512];
        for (i, sample) in buffer.iter_mut().enumerate() {
            *sample = (0.2 * (2.0 * PI * 440.0 * i as f64 / 48_000.0).sin()) as f32;
        }

        crate::test_alloc::assert_no_allocations("WarmthProcessor::process_block_inplace", || {
            // Disabled passthrough
            proc.process_block_inplace(&mut buffer);

            // Fade-in + steady state
            proc.set_enabled(true);
            proc.process_block_inplace(&mut buffer);

            // Live parameter ramps including mix -> 0.0 fade-out and back
            proc.set_parameters(true, 14.0, 0.8, 0.75);
            proc.process_block_inplace(&mut buffer);
            proc.set_mix(0.0);
            proc.process_block_inplace(&mut buffer);
            proc.set_mix(0.5);
            proc.process_block_inplace(&mut buffer);

            // Fade-out + reset
            proc.set_enabled(false);
            proc.process_block_inplace(&mut buffer);
            proc.reset();
        });
    }
}
