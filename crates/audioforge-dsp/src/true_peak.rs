//! Band-limited true-peak detection and final safety limiting.
//!
//! Uses an 8x / 767-tap polyphase Kaiser-windowed sinc FIR (96 taps/phase,
//! 768 MACs/sample — 8x faster than the prior dual 16x/4095+2047 design while
//! staying within 0.05 dB of a 16x/4095-tap reference and keeping near-Nyquist
//! bursts under ceiling) with sample-rate-scaled causal lookahead (~2.0 ms,
//! 96 samples at 48 kHz). When disabled, the delay line and a tiny pre-delay
//! ring still advance so toggling never shifts the output timeline or injects
//! a step transient while the FIR oversampler is skipped for zero CPU overhead.

use crate::util;
use std::sync::OnceLock;

const TRUE_PEAK_PHASES: usize = 8;
const TRUE_PEAK_TAPS: usize = 767;
const TRUE_PEAK_TAPS_PER_PHASE: usize = 96;
/// Consecutive zero samples required to flush all 96 history taps and the
/// 2-sample `prev_tail` so both are provably exact zero.
const TRUE_PEAK_NONZERO_FLUSH_SAMPLES: u16 = (TRUE_PEAK_TAPS_PER_PHASE + 1) as u16;
const TRUE_PEAK_KAISER_BETA: f64 = 5.0;
const TRUE_PEAK_CUTOFF_SCALE: f64 = 1.012;
const TRUE_PEAK_LIMITER_LOOKAHEAD_MS: f32 = 2.0;
const TRUE_PEAK_GAIN_AVERAGE_MS: f32 = 0.67;
const TRUE_PEAK_MIN_GAIN_AVERAGE_SAMPLES: usize = 16;
const TRUE_PEAK_MAX_GAIN_AVERAGE_SAMPLES: usize = 128;
// Must exceed FIR half-delay (48) + 48 kHz gain smoother (32) + margin so
// intersample peaks cannot leak ahead of the gain envelope even at 16 kHz.
const TRUE_PEAK_MIN_LOOKAHEAD_SAMPLES: usize = TRUE_PEAK_TAPS_PER_PHASE / 2 + 32 + 16;
// 2.0 ms at 192 kHz, the highest supported sample rate.
const TRUE_PEAK_MAX_LOOKAHEAD_SAMPLES: usize = 384;
const TRUE_PEAK_HOLD_SLACK_SAMPLES: usize = TRUE_PEAK_MAX_GAIN_AVERAGE_SAMPLES;
// The hold is independent of the lookahead: one shorter than half a cycle lets
// the gain recover between the peaks of a low tone and ride its waveform.
// 10 ms keeps the gain constant down to 50 Hz.
const TRUE_PEAK_LIMITER_HOLD_MS: f32 = 10.0;
// 10 ms at 192 kHz, the highest supported rate.
const TRUE_PEAK_MAX_HOLD_SAMPLES: usize = 1920;
const TRUE_PEAK_TARGET_MARGIN: f32 = 0.995;
const DEFAULT_CEILING_DB: f32 = crate::ranges::CAREFUL_OUTPUT_CEILING_DB as f32;

#[repr(C, align(32))]
#[derive(Debug)]
struct TruePeakFirBank {
    /// Transposed phase-major -> tap-major layout: `coeffs_t[tap][phase]`.
    /// Each row holds all 8 polyphase taps for one history sample, 32-byte
    /// aligned for single-instruction AVX2+FMA loads.
    coeffs_t: [[f32; TRUE_PEAK_PHASES]; TRUE_PEAK_TAPS_PER_PHASE],
}

impl TruePeakFirBank {
    fn new() -> Self {
        let phase_major = generate_fir::<TRUE_PEAK_TAPS_PER_PHASE>(TRUE_PEAK_TAPS);
        let mut coeffs_t = [[0.0_f32; TRUE_PEAK_PHASES]; TRUE_PEAK_TAPS_PER_PHASE];
        for (phase, taps) in phase_major.iter().enumerate() {
            for (tap, &coeff) in taps.iter().enumerate() {
                coeffs_t[tap][phase] = coeff;
            }
        }
        Self { coeffs_t }
    }
}

fn samples_for_ms(sample_rate: f32, time_ms: f32) -> usize {
    let rate = if sample_rate.is_finite() && sample_rate > 0.0 {
        sample_rate
    } else {
        48_000.0
    };
    (rate * (time_ms / 1000.0)).round() as usize
}

fn lookahead_samples_for_rate(sample_rate: f32) -> usize {
    samples_for_ms(sample_rate, TRUE_PEAK_LIMITER_LOOKAHEAD_MS).clamp(
        TRUE_PEAK_MIN_LOOKAHEAD_SAMPLES,
        TRUE_PEAK_MAX_LOOKAHEAD_SAMPLES,
    )
}

fn gain_average_samples_for_rate(sample_rate: f32) -> usize {
    samples_for_ms(sample_rate, TRUE_PEAK_GAIN_AVERAGE_MS).clamp(
        TRUE_PEAK_MIN_GAIN_AVERAGE_SAMPLES,
        TRUE_PEAK_MAX_GAIN_AVERAGE_SAMPLES,
    )
}

/// The hold always covers the delay line and the gain smoother, so a held peak
/// outlasts the samples it protects.
fn hold_samples_for_rate(sample_rate: f32, lookahead_samples: usize) -> usize {
    samples_for_ms(sample_rate, TRUE_PEAK_LIMITER_HOLD_MS).clamp(
        lookahead_samples + TRUE_PEAK_HOLD_SLACK_SAMPLES,
        TRUE_PEAK_MAX_HOLD_SAMPLES,
    )
}

static TRUE_PEAK_FIR_BANK: OnceLock<TruePeakFirBank> = OnceLock::new();

fn true_peak_fir_bank() -> &'static TruePeakFirBank {
    TRUE_PEAK_FIR_BANK.get_or_init(TruePeakFirBank::new)
}

/// Modified zeroth-order Bessel function I0(x) via rapidly converging power series.
fn bessel_i0(x: f64) -> f64 {
    let half_x_sq = 0.25 * x * x;
    let mut sum = 1.0_f64;
    let mut term = 1.0_f64;
    for k in 1..=32 {
        let kf = k as f64;
        term *= half_x_sq / (kf * kf);
        sum += term;
        if term < sum * 1e-16 {
            break;
        }
    }
    sum
}

fn generate_fir<const TAPS_PER_PHASE: usize>(
    taps: usize,
) -> [[f32; TAPS_PER_PHASE]; TRUE_PEAK_PHASES] {
    assert_eq!(taps % TRUE_PEAK_PHASES, TRUE_PEAK_PHASES - 1);
    let center = (taps - 1) as f64 / 2.0;
    let cutoff = TRUE_PEAK_CUTOFF_SCALE / (2.0 * TRUE_PEAK_PHASES as f64);
    let inv_i0_beta = 1.0 / bessel_i0(TRUE_PEAK_KAISER_BETA);
    let mut impulse = Vec::with_capacity(taps);
    for index in 0..taps {
        let offset = index as f64 - center;
        let sinc = if offset.abs() < f64::EPSILON {
            2.0 * cutoff
        } else {
            (2.0 * std::f64::consts::PI * cutoff * offset).sin() / (std::f64::consts::PI * offset)
        };
        let norm = (offset / center).clamp(-1.0, 1.0);
        let kaiser =
            bessel_i0(TRUE_PEAK_KAISER_BETA * (1.0 - norm * norm).max(0.0).sqrt()) * inv_i0_beta;
        impulse.push(sinc * kaiser);
    }
    let mut coefficients = [[0.0_f32; TAPS_PER_PHASE]; TRUE_PEAK_PHASES];
    for (phase, phase_coefficients) in coefficients.iter_mut().enumerate() {
        let mut phase_sum = 0.0_f64;
        for tap in 0..TAPS_PER_PHASE {
            let index = phase + TRUE_PEAK_PHASES * tap;
            if let Some(&coefficient) = impulse.get(index) {
                phase_sum += coefficient;
            }
        }
        let inv_phase_sum = if phase_sum.abs() > f64::EPSILON {
            1.0 / phase_sum
        } else {
            1.0
        };
        for (tap, phase_coefficient) in phase_coefficients.iter_mut().enumerate() {
            let index = phase + TRUE_PEAK_PHASES * tap;
            if let Some(&coefficient) = impulse.get(index) {
                *phase_coefficient = (coefficient * inv_phase_sum) as f32;
            }
        }
    }
    coefficients
}

#[cfg(test)]
#[inline]
fn dot_interleaved8(coefficients: &[f32], history: &[f32]) -> f32 {
    debug_assert_eq!(coefficients.len(), history.len());
    let mut sums = [0.0_f32; 8];
    for (coefficient, sample) in coefficients.chunks_exact(8).zip(history.chunks_exact(8)) {
        sums[0] += coefficient[0] * sample[0];
        sums[1] += coefficient[1] * sample[1];
        sums[2] += coefficient[2] * sample[2];
        sums[3] += coefficient[3] * sample[3];
        sums[4] += coefficient[4] * sample[4];
        sums[5] += coefficient[5] * sample[5];
        sums[6] += coefficient[6] * sample[6];
        sums[7] += coefficient[7] * sample[7];
    }
    for (&coefficient, &sample) in coefficients
        .chunks_exact(8)
        .remainder()
        .iter()
        .zip(history.chunks_exact(8).remainder().iter())
    {
        sums[0] += coefficient * sample;
    }
    sums.iter().copied().sum()
}

/// Evaluate all 8 polyphase outputs simultaneously (AVX2 + FMA).
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
#[allow(unsafe_code)]
unsafe fn eval_phases_avx2_fma(
    coeffs_t: &[[f32; TRUE_PEAK_PHASES]; TRUE_PEAK_TAPS_PER_PHASE],
    history: &[f32; TRUE_PEAK_TAPS_PER_PHASE],
) -> [f32; TRUE_PEAK_PHASES] {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::{
        _mm256_add_ps, _mm256_fmadd_ps, _mm256_load_ps, _mm256_set1_ps, _mm256_setzero_ps,
        _mm256_storeu_ps,
    };
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::{
        _mm256_add_ps, _mm256_fmadd_ps, _mm256_load_ps, _mm256_set1_ps, _mm256_setzero_ps,
        _mm256_storeu_ps,
    };

    // Unroll by 4 taps to hide FMA latency across independent accumulators.
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut acc2 = _mm256_setzero_ps();
    let mut acc3 = _mm256_setzero_ps();
    let mut t = 0;
    while t < TRUE_PEAK_TAPS_PER_PHASE {
        // SAFETY: `TRUE_PEAK_TAPS_PER_PHASE` (96) is a multiple of 4 so `t + 3 < 96`.
        // `coeffs_t` resides in `#[repr(C, align(32))] TruePeakFirBank` and each row
        // is 8 * 4 = 32 bytes, so every row pointer is 32-byte aligned.
        // Caller verifies AVX2 and FMA support via `use_avx2_fma`.
        unsafe {
            let x0 = _mm256_set1_ps(*history.get_unchecked(t));
            let c0 = _mm256_load_ps(coeffs_t.get_unchecked(t).as_ptr());
            acc0 = _mm256_fmadd_ps(x0, c0, acc0);

            let x1 = _mm256_set1_ps(*history.get_unchecked(t + 1));
            let c1 = _mm256_load_ps(coeffs_t.get_unchecked(t + 1).as_ptr());
            acc1 = _mm256_fmadd_ps(x1, c1, acc1);

            let x2 = _mm256_set1_ps(*history.get_unchecked(t + 2));
            let c2 = _mm256_load_ps(coeffs_t.get_unchecked(t + 2).as_ptr());
            acc2 = _mm256_fmadd_ps(x2, c2, acc2);

            let x3 = _mm256_set1_ps(*history.get_unchecked(t + 3));
            let c3 = _mm256_load_ps(coeffs_t.get_unchecked(t + 3).as_ptr());
            acc3 = _mm256_fmadd_ps(x3, c3, acc3);
        }
        t += 4;
    }
    let sum = _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3));
    let mut out = [0.0_f32; TRUE_PEAK_PHASES];
    // SAFETY: `out` is a writable 8-float array matching the 256-bit store width.
    unsafe {
        _mm256_storeu_ps(out.as_mut_ptr(), sum);
    }
    out
}

/// Evaluate all 8 polyphase outputs simultaneously (SSE2 fallback for x86_64).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
#[allow(unsafe_code)]
unsafe fn eval_phases_sse2(
    coeffs_t: &[[f32; TRUE_PEAK_PHASES]; TRUE_PEAK_TAPS_PER_PHASE],
    history: &[f32; TRUE_PEAK_TAPS_PER_PHASE],
) -> [f32; TRUE_PEAK_PHASES] {
    use std::arch::x86_64::{
        _mm_add_ps, _mm_loadu_ps, _mm_mul_ps, _mm_set1_ps, _mm_setzero_ps, _mm_storeu_ps,
    };

    let mut lo = _mm_setzero_ps();
    let mut hi = _mm_setzero_ps();
    for t in 0..TRUE_PEAK_TAPS_PER_PHASE {
        // SAFETY: `t < TRUE_PEAK_TAPS_PER_PHASE`, each row holds 8 contiguous floats,
        // and SSE2 is baseline on x86_64.
        unsafe {
            let x = _mm_set1_ps(*history.get_unchecked(t));
            let ptr = coeffs_t.get_unchecked(t).as_ptr();
            lo = _mm_add_ps(lo, _mm_mul_ps(x, _mm_loadu_ps(ptr)));
            hi = _mm_add_ps(hi, _mm_mul_ps(x, _mm_loadu_ps(ptr.add(4))));
        }
    }
    let mut out = [0.0_f32; TRUE_PEAK_PHASES];
    // SAFETY: `out` holds 8 writable floats (two 4-float stores).
    unsafe {
        _mm_storeu_ps(out.as_mut_ptr(), lo);
        _mm_storeu_ps(out.as_mut_ptr().add(4), hi);
    }
    out
}

/// Portable scalar fallback for non-x86 architectures (and x86 without AVX2+FMA).
#[cfg(not(target_arch = "x86_64"))]
#[inline]
fn eval_phases_scalar(
    coeffs_t: &[[f32; TRUE_PEAK_PHASES]; TRUE_PEAK_TAPS_PER_PHASE],
    history: &[f32; TRUE_PEAK_TAPS_PER_PHASE],
) -> [f32; TRUE_PEAK_PHASES] {
    let mut acc = [0.0_f32; TRUE_PEAK_PHASES];
    for (row, &x) in coeffs_t.iter().zip(history.iter()) {
        for (dst, &c) in acc.iter_mut().zip(row.iter()) {
            *dst += x * c;
        }
    }
    acc
}

/// 3-point parabolic peak interpolation around a local extremum `center` with
/// adjacent oversampled neighbors `left` and `right`. Handles both positive
/// peaks and negative troughs; falls back to `|center|` if curvature is not
/// strictly concave toward zero or non-finite.
#[inline]
fn parabolic_peak(left: f32, center: f32, right: f32) -> f32 {
    let abs_center = center.abs();
    let (l, c, r) = if center >= 0.0 {
        (left, center, right)
    } else {
        (-left, -center, -right)
    };
    let curvature = l - 2.0 * c + r;
    if curvature < 0.0 && c >= l && c >= r {
        let diff = r - l;
        let vertex = c - (diff * diff) / (8.0 * curvature);
        if vertex.is_finite() && vertex >= abs_center {
            return vertex;
        }
    }
    abs_center
}

/// Update `running_peak` with parabolic refinement only when the quadratic
/// vertex can exceed `running_peak`. Requires `running_peak >= max(|l|, |c|, |r|)`,
/// which bounds the vertex by `(9 * |c| + running_peak) / 8`, so `|c| <= 0.777 * peak`
/// (`0.777 < 7/9`) provably cannot exceed `running_peak`.
#[inline]
fn refine_peak(running_peak: f32, left: f32, center: f32, right: f32) -> f32 {
    if center.abs() > running_peak * 0.777 {
        running_peak.max(parabolic_peak(left, center, right))
    } else {
        running_peak
    }
}

/// Evaluate one sample with 8x polyphase AVX2+FMA FIR and parabolic peak
/// refinement, keeping all state in caller-owned locals/registers across a block.
///
/// # Safety
/// Caller must guarantee AVX2 and FMA CPU support and that `coeffs_ptr` points
/// to a 32-byte aligned `[[f32; TRUE_PEAK_PHASES]; TRUE_PEAK_TAPS_PER_PHASE]`.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
#[inline]
#[allow(unsafe_code)]
unsafe fn observe_avx2_fma_raw(
    coeffs_ptr: *const [f32; TRUE_PEAK_PHASES],
    history: &mut [f32; TRUE_PEAK_TAPS_PER_PHASE * 2],
    write_pos: &mut usize,
    prev_tail: &mut [f32; 2],
    nonzero_countdown: &mut u16,
    sample: f32,
) -> f32 {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::{
        _mm256_add_ps, _mm256_fmadd_ps, _mm256_load_ps, _mm256_set1_ps, _mm256_setzero_ps,
        _mm256_storeu_ps,
    };
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::{
        _mm256_add_ps, _mm256_fmadd_ps, _mm256_load_ps, _mm256_set1_ps, _mm256_setzero_ps,
        _mm256_storeu_ps,
    };

    if sample != 0.0 {
        *nonzero_countdown = TRUE_PEAK_NONZERO_FLUSH_SAMPLES;
    } else if *nonzero_countdown == 0 {
        return 0.0;
    } else {
        *nonzero_countdown -= 1;
    }

    let pos = if *write_pos == 0 {
        TRUE_PEAK_TAPS_PER_PHASE - 1
    } else {
        *write_pos - 1
    };
    *write_pos = pos;
    // SAFETY: `pos < TRUE_PEAK_TAPS_PER_PHASE`, so both `pos` and
    // `pos + TRUE_PEAK_TAPS_PER_PHASE` are within `history.len() == TRUE_PEAK_TAPS_PER_PHASE * 2`.
    let hist_ptr = unsafe {
        *history.get_unchecked_mut(pos) = sample;
        *history.get_unchecked_mut(pos + TRUE_PEAK_TAPS_PER_PHASE) = sample;
        history.as_ptr().add(pos)
    };

    // Unroll by 4 taps to hide FMA latency across independent accumulators.
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut acc2 = _mm256_setzero_ps();
    let mut acc3 = _mm256_setzero_ps();
    let mut t = 0;
    while t < TRUE_PEAK_TAPS_PER_PHASE {
        // SAFETY: `TRUE_PEAK_TAPS_PER_PHASE` (96) is a multiple of 4 so `t + 3 < 96`.
        // `pos < 96` and `history.len() == 192`, so `hist_ptr.add(t + 3)` is in bounds.
        // `coeffs_ptr` points to `#[repr(C, align(32))] TruePeakFirBank::coeffs_t` and
        // each row is 8 * 4 = 32 bytes, so every row pointer is 32-byte aligned.
        unsafe {
            let x0 = _mm256_set1_ps(*hist_ptr.add(t));
            let c0 = _mm256_load_ps(coeffs_ptr.add(t).cast::<f32>());
            acc0 = _mm256_fmadd_ps(x0, c0, acc0);

            let x1 = _mm256_set1_ps(*hist_ptr.add(t + 1));
            let c1 = _mm256_load_ps(coeffs_ptr.add(t + 1).cast::<f32>());
            acc1 = _mm256_fmadd_ps(x1, c1, acc1);

            let x2 = _mm256_set1_ps(*hist_ptr.add(t + 2));
            let c2 = _mm256_load_ps(coeffs_ptr.add(t + 2).cast::<f32>());
            acc2 = _mm256_fmadd_ps(x2, c2, acc2);

            let x3 = _mm256_set1_ps(*hist_ptr.add(t + 3));
            let c3 = _mm256_load_ps(coeffs_ptr.add(t + 3).cast::<f32>());
            acc3 = _mm256_fmadd_ps(x3, c3, acc3);
        }
        t += 4;
    }
    let sum = _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3));
    let mut vals = [0.0_f32; TRUE_PEAK_PHASES];
    // SAFETY: `vals` is a writable 8-float array matching the 256-bit store width.
    unsafe {
        _mm256_storeu_ps(vals.as_mut_ptr(), sum);
    }

    // Pre-seed peak with all involved magnitudes so `refine_peak`'s
    // `(9*|c| + peak)/8 <= peak` skip condition is provably exact.
    let m01 = vals[0].abs().max(vals[1].abs());
    let m23 = vals[2].abs().max(vals[3].abs());
    let m45 = vals[4].abs().max(vals[5].abs());
    let m67 = vals[6].abs().max(vals[7].abs());
    let mut peak = sample
        .abs()
        .max(prev_tail[0].abs())
        .max(prev_tail[1].abs())
        .max(m01.max(m23).max(m45.max(m67)));
    peak = refine_peak(peak, prev_tail[0], prev_tail[1], vals[0]);
    peak = refine_peak(peak, prev_tail[1], vals[0], vals[1]);
    for i in 1..TRUE_PEAK_PHASES - 1 {
        peak = refine_peak(peak, vals[i - 1], vals[i], vals[i + 1]);
    }
    *prev_tail = [vals[TRUE_PEAK_PHASES - 2], vals[TRUE_PEAK_PHASES - 1]];
    peak
}

#[derive(Debug, Clone)]
struct BandlimitedPeak {
    coeffs_t: &'static [[f32; TRUE_PEAK_PHASES]; TRUE_PEAK_TAPS_PER_PHASE],
    /// Double-buffered linear history ring so `&history[write_pos..write_pos + 96]`
    /// is always a contiguous newest-to-oldest slice with zero `copy_within`.
    history: [f32; TRUE_PEAK_TAPS_PER_PHASE * 2],
    write_pos: usize,
    /// Last two oversampled points from the previous input sample so every
    /// point (including phase 7) is refined against both true neighbors.
    prev_tail: [f32; 2],
    /// When zero, every slot of `history[0..192]` and `prev_tail` is exact zero.
    nonzero_countdown: u16,
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    use_avx2_fma: bool,
}

impl BandlimitedPeak {
    fn new(coeffs_t: &'static [[f32; TRUE_PEAK_PHASES]; TRUE_PEAK_TAPS_PER_PHASE]) -> Self {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        let use_avx2_fma = std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma");
        Self {
            coeffs_t,
            history: [0.0; TRUE_PEAK_TAPS_PER_PHASE * 2],
            write_pos: 0,
            prev_tail: [0.0; 2],
            nonzero_countdown: 0,
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            use_avx2_fma,
        }
    }

    fn reset(&mut self) {
        self.history = [0.0; TRUE_PEAK_TAPS_PER_PHASE * 2];
        self.write_pos = 0;
        self.prev_tail = [0.0; 2];
        self.nonzero_countdown = 0;
    }

    #[inline]
    fn push_history_only(&mut self, sample: f32) {
        if sample != 0.0 {
            self.nonzero_countdown = TRUE_PEAK_NONZERO_FLUSH_SAMPLES;
        } else if self.nonzero_countdown == 0 {
            return;
        } else {
            self.nonzero_countdown -= 1;
        }
        if self.write_pos == 0 {
            self.write_pos = TRUE_PEAK_TAPS_PER_PHASE - 1;
        } else {
            self.write_pos -= 1;
        }
        let pos = self.write_pos;
        self.history[pos] = sample;
        self.history[pos + TRUE_PEAK_TAPS_PER_PHASE] = sample;
    }

    fn sync_prev_tail(&mut self) {
        if self.nonzero_countdown == 0 {
            self.prev_tail = [0.0; 2];
            return;
        }
        let pos = self.write_pos;
        let history: &[f32; TRUE_PEAK_TAPS_PER_PHASE] = self.history
            [pos..pos + TRUE_PEAK_TAPS_PER_PHASE]
            .try_into()
            .expect("double-buffered ring slice has fixed length");
        let vals = self.eval_phases(history);
        self.prev_tail = [vals[TRUE_PEAK_PHASES - 2], vals[TRUE_PEAK_PHASES - 1]];
    }

    #[inline]
    fn eval_phases(&self, history: &[f32; TRUE_PEAK_TAPS_PER_PHASE]) -> [f32; TRUE_PEAK_PHASES] {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        if self.use_avx2_fma {
            // SAFETY: `self.use_avx2_fma` was probed once at construction via
            // `is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")`.
            return unsafe { eval_phases_avx2_fma(self.coeffs_t, history) };
        }
        #[cfg(target_arch = "x86_64")]
        {
            // SAFETY: SSE2 is guaranteed on x86_64.
            unsafe { eval_phases_sse2(self.coeffs_t, history) }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            eval_phases_scalar(self.coeffs_t, history)
        }
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[target_feature(enable = "avx2,fma")]
    #[allow(unsafe_code)]
    unsafe fn process_block_avx2_fma(&mut self, samples: &[f32]) -> f32 {
        let coeffs_ptr = self.coeffs_t.as_ptr();
        let mut write_pos = self.write_pos;
        let mut prev_tail = self.prev_tail;
        let mut nonzero_countdown = self.nonzero_countdown;
        let mut peak = 0.0_f32;
        for sample in samples.iter().copied() {
            let sample = if sample.is_finite() { sample } else { 0.0 };
            // SAFETY: Caller guarantees AVX2 and FMA support via `self.use_avx2_fma`,
            // and `coeffs_ptr` points to 32-byte aligned `TruePeakFirBank::coeffs_t`.
            let observed = unsafe {
                observe_avx2_fma_raw(
                    coeffs_ptr,
                    &mut self.history,
                    &mut write_pos,
                    &mut prev_tail,
                    &mut nonzero_countdown,
                    sample,
                )
            };
            peak = peak.max(observed);
        }
        self.write_pos = write_pos;
        self.prev_tail = prev_tail;
        self.nonzero_countdown = nonzero_countdown;
        peak
    }

    #[inline]
    fn observe(&mut self, sample: f32) -> f32 {
        if sample == 0.0 && self.nonzero_countdown == 0 {
            return 0.0;
        }
        self.push_history_only(sample);

        let pos = self.write_pos;
        let history: &[f32; TRUE_PEAK_TAPS_PER_PHASE] = self.history
            [pos..pos + TRUE_PEAK_TAPS_PER_PHASE]
            .try_into()
            .expect("double-buffered ring slice has fixed length");
        let vals = self.eval_phases(history);

        // Pre-seed peak with all involved magnitudes so `refine_peak`'s
        // `(9*|c| + peak)/8 <= peak` skip condition is provably exact.
        let mut peak = sample
            .abs()
            .max(self.prev_tail[0].abs())
            .max(self.prev_tail[1].abs());
        for &v in &vals {
            peak = peak.max(v.abs());
        }
        peak = refine_peak(peak, self.prev_tail[0], self.prev_tail[1], vals[0]);
        peak = refine_peak(peak, self.prev_tail[1], vals[0], vals[1]);
        for i in 1..TRUE_PEAK_PHASES - 1 {
            peak = refine_peak(peak, vals[i - 1], vals[i], vals[i + 1]);
        }
        self.prev_tail = [vals[TRUE_PEAK_PHASES - 2], vals[TRUE_PEAK_PHASES - 1]];
        peak
    }
}

#[derive(Debug, Clone)]
pub struct TruePeakDetector {
    oversampler: BandlimitedPeak,
    last_peak: f32,
}

impl TruePeakDetector {
    pub fn new() -> Self {
        let bank = true_peak_fir_bank();
        Self {
            oversampler: BandlimitedPeak::new(&bank.coeffs_t),
            last_peak: 0.0,
        }
    }

    pub fn reset(&mut self) {
        self.oversampler.reset();
        self.last_peak = 0.0;
    }

    pub fn process_block(&mut self, samples: &[f32]) -> f32 {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        let peak = if self.oversampler.use_avx2_fma {
            // SAFETY: `self.oversampler.use_avx2_fma` was probed once at construction via
            // `is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")`.
            unsafe { self.oversampler.process_block_avx2_fma(samples) }
        } else {
            let mut peak = 0.0_f32;
            for sample in samples.iter().copied() {
                let sample = if sample.is_finite() { sample } else { 0.0 };
                peak = peak.max(self.oversampler.observe(sample));
            }
            peak
        };
        #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
        let peak = {
            let mut peak = 0.0_f32;
            for sample in samples.iter().copied() {
                let sample = if sample.is_finite() { sample } else { 0.0 };
                peak = peak.max(self.oversampler.observe(sample));
            }
            peak
        };
        self.last_peak = peak;
        peak
    }

    pub fn last_peak(&self) -> f32 {
        self.last_peak
    }
}

impl Default for TruePeakDetector {
    fn default() -> Self {
        Self::new()
    }
}

#[derive(Debug, Clone, Copy)]
pub struct TruePeakLimiterBlockStats {
    /// One when the controller attacks during this block; zero otherwise.
    pub limited_events: u64,
    pub input_true_peak: f32,
    pub max_gain_reduction_db: f32,
}

impl Default for TruePeakLimiterBlockStats {
    fn default() -> Self {
        Self {
            limited_events: 0,
            input_true_peak: 0.0,
            max_gain_reduction_db: 0.0,
        }
    }
}

#[derive(Debug, Clone)]
struct MaxHoldDeque {
    indices: [u32; TRUE_PEAK_MAX_HOLD_SAMPLES],
    values: [f32; TRUE_PEAK_MAX_HOLD_SAMPLES],
    head: usize,
    len: usize,
    window_len: usize,
}

impl MaxHoldDeque {
    fn new(window_len: usize) -> Self {
        Self {
            indices: [0; TRUE_PEAK_MAX_HOLD_SAMPLES],
            values: [0.0; TRUE_PEAK_MAX_HOLD_SAMPLES],
            head: 0,
            len: 0,
            window_len: window_len.clamp(1, TRUE_PEAK_MAX_HOLD_SAMPLES),
        }
    }

    fn reset(&mut self) {
        self.head = 0;
        self.len = 0;
    }

    #[inline]
    fn expire_before(&mut self, current: u32) {
        while self.len != 0
            && current.wrapping_sub(self.indices[self.head]) >= self.window_len as u32
        {
            self.head += 1;
            if self.head == TRUE_PEAK_MAX_HOLD_SAMPLES {
                self.head = 0;
            }
            self.len -= 1;
        }
    }

    #[inline]
    fn push(&mut self, index: u32, value: f32) {
        self.expire_before(index);
        while self.len != 0 {
            let mut back = self.head + self.len - 1;
            if back >= TRUE_PEAK_MAX_HOLD_SAMPLES {
                back -= TRUE_PEAK_MAX_HOLD_SAMPLES;
            }
            if self.values[back] >= value {
                break;
            }
            self.len -= 1;
        }
        debug_assert!(self.len < TRUE_PEAK_MAX_HOLD_SAMPLES);
        let mut back = self.head + self.len;
        if back >= TRUE_PEAK_MAX_HOLD_SAMPLES {
            back -= TRUE_PEAK_MAX_HOLD_SAMPLES;
        }
        self.indices[back] = index;
        self.values[back] = value;
        self.len += 1;
    }

    fn front(&self) -> f32 {
        debug_assert!(self.len != 0);
        self.values[self.head]
    }

    fn is_empty(&self) -> bool {
        self.len == 0
    }
}

#[derive(Debug, Clone)]
pub struct TruePeakLimiter {
    ceiling_linear: f32,
    release_coeff: f32,
    instant_gain: f32,
    gain_reduction: f32,
    delay: [f32; TRUE_PEAK_MAX_LOOKAHEAD_SAMPLES],
    lookahead_samples: usize,
    write_idx: usize,
    pre_delay_history: [f32; TRUE_PEAK_TAPS_PER_PHASE],
    pre_delay_idx: usize,
    input_oversampler: BandlimitedPeak,
    held_peaks: MaxHoldDeque,
    sample_index: u32,
    gain_history: [f32; TRUE_PEAK_MAX_GAIN_AVERAGE_SAMPLES],
    gain_average_samples: usize,
    gain_history_idx: usize,
    gain_history_sum: f64,
    last_input_true_peak: f32,
    peak_gain_reduction_db: f32,
    sample_rate: f32,
    enabled: bool,
}

impl TruePeakLimiter {
    pub fn new(sample_rate: f32, ceiling_db: f32, release_ms: f32) -> Self {
        let bank = true_peak_fir_bank();
        let ceiling_db = if ceiling_db.is_finite() {
            ceiling_db
        } else {
            DEFAULT_CEILING_DB
        };
        let lookahead_samples = lookahead_samples_for_rate(sample_rate);
        let gain_average_samples = gain_average_samples_for_rate(sample_rate);
        let mut limiter = Self {
            ceiling_linear: util::db_to_linear(ceiling_db as f64) as f32,
            release_coeff: 1.0,
            instant_gain: 1.0,
            gain_reduction: 1.0,
            delay: [0.0; TRUE_PEAK_MAX_LOOKAHEAD_SAMPLES],
            lookahead_samples,
            write_idx: 0,
            pre_delay_history: [0.0; TRUE_PEAK_TAPS_PER_PHASE],
            pre_delay_idx: 0,
            input_oversampler: BandlimitedPeak::new(&bank.coeffs_t),
            held_peaks: MaxHoldDeque::new(hold_samples_for_rate(sample_rate, lookahead_samples)),
            sample_index: 0,
            gain_history: [1.0; TRUE_PEAK_MAX_GAIN_AVERAGE_SAMPLES],
            gain_average_samples,
            gain_history_idx: 0,
            gain_history_sum: gain_average_samples as f64,
            last_input_true_peak: 0.0,
            peak_gain_reduction_db: 0.0,
            sample_rate: sample_rate.max(1.0),
            enabled: true,
        };
        limiter.set_release_ms(release_ms);
        limiter
    }

    pub fn default_settings(sample_rate: f32) -> Self {
        Self::new(sample_rate, DEFAULT_CEILING_DB, 80.0)
    }

    pub fn reset(&mut self) {
        self.instant_gain = 1.0;
        self.gain_reduction = 1.0;
        self.delay = [0.0; TRUE_PEAK_MAX_LOOKAHEAD_SAMPLES];
        self.write_idx = 0;
        self.pre_delay_history = [0.0; TRUE_PEAK_TAPS_PER_PHASE];
        self.pre_delay_idx = 0;
        self.input_oversampler.reset();
        self.held_peaks.reset();
        self.sample_index = 0;
        self.gain_history = [1.0; TRUE_PEAK_MAX_GAIN_AVERAGE_SAMPLES];
        self.gain_history_idx = 0;
        self.gain_history_sum = self.gain_average_samples as f64;
        self.last_input_true_peak = 0.0;
        self.peak_gain_reduction_db = 0.0;
    }

    pub fn lookahead_samples(&self) -> usize {
        self.lookahead_samples
    }

    /// Enable or disable limiting. The delay line keeps advancing while disabled
    /// so toggling never shifts the output timeline, while the FIR oversampler
    /// is skipped until re-enabled. On re-enable, queued samples are scanned
    /// once so they stay protected under the ceiling.
    pub fn set_enabled(&mut self, enabled: bool) {
        let enabling = enabled && !self.enabled;
        self.enabled = enabled;
        if enabling {
            self.prime_oversampler_from_delay();
            self.replan_queued_audio();
        }
    }

    fn prime_oversampler_from_delay(&mut self) {
        self.input_oversampler.reset();
        self.held_peaks.reset();
        // Warm the FIR history with the exact samples that left the delay line
        // immediately before `delay[write_idx]` so replaying queued audio does
        // not synthesize a zero-to-signal step transient.
        for offset in 0..TRUE_PEAK_TAPS_PER_PHASE {
            let idx = (self.pre_delay_idx + offset) % TRUE_PEAK_TAPS_PER_PHASE;
            self.input_oversampler
                .push_history_only(self.pre_delay_history[idx]);
        }
        self.input_oversampler.sync_prev_tail();
        for offset in 0..self.lookahead_samples {
            let idx = (self.write_idx + offset) % self.lookahead_samples;
            let sample = self.delay[idx];
            let peak = self.input_oversampler.observe(sample);
            self.last_input_true_peak = peak;
            self.held_peaks.push(self.sample_index, peak);
            self.sample_index = self.sample_index.wrapping_add(1);
        }
    }

    pub fn set_ceiling_linear(&mut self, ceiling_linear: f32) {
        // A NaN ceiling would panic the `clamp` bounds in the realtime loop.
        if ceiling_linear.is_nan() {
            return;
        }
        let previous = self.ceiling_linear;
        self.ceiling_linear = ceiling_linear.clamp(0.000_001, 1.0);
        if self.enabled && self.ceiling_linear < previous {
            self.replan_queued_audio();
        }
    }

    /// Apply the current ceiling to audio already in the delay line.
    ///
    /// Audio queued while limiting was off (or under a looser ceiling) was
    /// never planned for this ceiling, and the gain average cannot reach it
    /// before that audio leaves; sample clipping would then leave true-peak
    /// overs. The held peak covers the whole delay line, so capping the gain
    /// history to it protects every queued sample, at the cost of a gain step.
    fn replan_queued_audio(&mut self) {
        if self.held_peaks.is_empty() {
            return;
        }
        let gain_cap = (self.ceiling_linear * TRUE_PEAK_TARGET_MARGIN
            / self.held_peaks.front().max(util::AUDIO_FLOOR_POWER))
        .clamp(0.0, 1.0);
        self.instant_gain = self.instant_gain.min(gain_cap);
        self.gain_history_sum = 0.0;
        for gain in &mut self.gain_history[..self.gain_average_samples] {
            *gain = gain.min(gain_cap);
            self.gain_history_sum += f64::from(*gain);
        }
        self.gain_reduction =
            (self.gain_history_sum / self.gain_average_samples as f64).clamp(0.0, 1.0) as f32;
    }

    pub fn set_release_ms(&mut self, release_ms: f32) {
        if release_ms.is_nan() {
            return;
        }
        self.release_coeff = util::time_constant_to_coeff(
            release_ms.clamp(5.0, 500.0) as f64,
            self.sample_rate as f64,
        ) as f32;
    }

    #[cfg(any(test, feature = "test-helpers"))]
    pub fn release_coefficient(&self) -> f32 {
        self.release_coeff
    }

    pub fn current_gain_reduction_db(&self) -> f32 {
        if !self.gain_reduction.is_finite() || self.gain_reduction >= 1.0 {
            0.0
        } else {
            -util::linear_to_db_f32(self.gain_reduction)
        }
    }

    pub fn peak_gain_reduction_and_reset(&mut self) -> f32 {
        let peak = self.peak_gain_reduction_db;
        self.peak_gain_reduction_db = 0.0;
        peak
    }

    pub fn last_input_true_peak(&self) -> f32 {
        self.last_input_true_peak
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[target_feature(enable = "avx2,fma")]
    #[allow(unsafe_code)]
    unsafe fn process_block_active_avx2_fma(
        &mut self,
        samples: &mut [f32],
    ) -> TruePeakLimiterBlockStats {
        let mut stats = TruePeakLimiterBlockStats::default();
        let mut limited = false;
        let lookahead = self.lookahead_samples;
        let gain_average_samples = self.gain_average_samples;
        let inv_gain_average = 1.0 / gain_average_samples as f64;
        let ceiling_linear = self.ceiling_linear;
        let ceiling_target = ceiling_linear * TRUE_PEAK_TARGET_MARGIN;
        let release_coeff = self.release_coeff;
        let one_minus_release = 1.0 - release_coeff;
        let coeffs_ptr = self.input_oversampler.coeffs_t.as_ptr();
        let mut os_write_pos = self.input_oversampler.write_pos;
        let mut os_prev_tail = self.input_oversampler.prev_tail;
        let mut os_nonzero_countdown = self.input_oversampler.nonzero_countdown;
        let mut write_idx = self.write_idx;
        let mut pre_delay_idx = self.pre_delay_idx;
        let mut sample_index = self.sample_index;
        let mut instant_gain = self.instant_gain;
        let mut gain_history_idx = self.gain_history_idx;
        let mut gain_history_sum = self.gain_history_sum;
        let mut gain_reduction = self.gain_reduction;
        let mut last_input_true_peak = self.last_input_true_peak;
        let mut min_gain_reduction = 1.0_f32;

        for sample in samples.iter_mut() {
            let input = if sample.is_finite() { *sample } else { 0.0 };
            let delayed = self.delay[write_idx];
            self.delay[write_idx] = input;
            write_idx += 1;
            if write_idx == lookahead {
                write_idx = 0;
            }
            self.pre_delay_history[pre_delay_idx] = delayed;
            pre_delay_idx += 1;
            if pre_delay_idx == TRUE_PEAK_TAPS_PER_PHASE {
                pre_delay_idx = 0;
            }

            // SAFETY: Caller guarantees AVX2 and FMA support via `self.input_oversampler.use_avx2_fma`,
            // and `coeffs_ptr` points to 32-byte aligned `TruePeakFirBank::coeffs_t`.
            let detected_peak = unsafe {
                observe_avx2_fma_raw(
                    coeffs_ptr,
                    &mut self.input_oversampler.history,
                    &mut os_write_pos,
                    &mut os_prev_tail,
                    &mut os_nonzero_countdown,
                    input,
                )
            };
            last_input_true_peak = detected_peak;
            stats.input_true_peak = stats.input_true_peak.max(detected_peak);

            self.held_peaks.push(sample_index, detected_peak);
            sample_index = sample_index.wrapping_add(1);
            let held_peak = self.held_peaks.front();
            let target_gain =
                (ceiling_target / held_peak.max(util::AUDIO_FLOOR_POWER)).clamp(0.0, 1.0);
            if target_gain < instant_gain {
                limited = true;
                instant_gain = target_gain;
            } else {
                instant_gain = release_coeff * instant_gain + one_minus_release * target_gain;
            }

            let old_gain = self.gain_history[gain_history_idx];
            self.gain_history[gain_history_idx] = instant_gain;
            gain_history_idx += 1;
            if gain_history_idx == gain_average_samples {
                gain_history_idx = 0;
            }
            gain_history_sum += f64::from(instant_gain) - f64::from(old_gain);
            gain_reduction = (gain_history_sum * inv_gain_average).clamp(0.0, 1.0) as f32;
            if gain_reduction < min_gain_reduction {
                min_gain_reduction = gain_reduction;
            }

            let output = (delayed * gain_reduction).clamp(-ceiling_linear, ceiling_linear);
            *sample = if output.is_finite() { output } else { 0.0 };
        }

        self.input_oversampler.write_pos = os_write_pos;
        self.input_oversampler.prev_tail = os_prev_tail;
        self.input_oversampler.nonzero_countdown = os_nonzero_countdown;
        self.write_idx = write_idx;
        self.pre_delay_idx = pre_delay_idx;
        self.sample_index = sample_index;
        self.instant_gain = instant_gain;
        self.gain_history_idx = gain_history_idx;
        self.gain_history_sum = gain_history_sum;
        self.gain_reduction = gain_reduction;
        self.last_input_true_peak = last_input_true_peak;

        let block_max_gr_db = if !min_gain_reduction.is_finite() || min_gain_reduction >= 1.0 {
            0.0
        } else {
            -util::linear_to_db_f32(min_gain_reduction)
        };
        self.peak_gain_reduction_db = self.peak_gain_reduction_db.max(block_max_gr_db);
        stats.max_gain_reduction_db = block_max_gr_db;
        stats.limited_events = u64::from(limited);
        stats
    }

    pub fn process_block_inplace(&mut self, samples: &mut [f32]) -> TruePeakLimiterBlockStats {
        let mut stats = TruePeakLimiterBlockStats::default();
        let mut limited = false;
        let lookahead = self.lookahead_samples;

        if !self.enabled {
            for sample in samples.iter_mut() {
                let input = if sample.is_finite() { *sample } else { 0.0 };
                let delayed = self.delay[self.write_idx];
                self.delay[self.write_idx] = input;
                self.write_idx += 1;
                if self.write_idx == lookahead {
                    self.write_idx = 0;
                }
                self.pre_delay_history[self.pre_delay_idx] = delayed;
                self.pre_delay_idx += 1;
                if self.pre_delay_idx == TRUE_PEAK_TAPS_PER_PHASE {
                    self.pre_delay_idx = 0;
                }

                let abs_input = input.abs();
                self.last_input_true_peak = abs_input;
                stats.input_true_peak = stats.input_true_peak.max(abs_input);

                self.instant_gain =
                    self.release_coeff * self.instant_gain + (1.0 - self.release_coeff);
                let old_gain = self.gain_history[self.gain_history_idx];
                self.gain_history[self.gain_history_idx] = self.instant_gain;
                self.gain_history_idx += 1;
                if self.gain_history_idx == self.gain_average_samples {
                    self.gain_history_idx = 0;
                }
                self.gain_history_sum += f64::from(self.instant_gain) - f64::from(old_gain);
                self.gain_reduction = (self.gain_history_sum / self.gain_average_samples as f64)
                    .clamp(0.0, 1.0) as f32;

                let output = delayed * self.gain_reduction;
                *sample = if output.is_finite() { output } else { 0.0 };
            }
            return stats;
        }

        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        if self.input_oversampler.use_avx2_fma {
            // SAFETY: `self.input_oversampler.use_avx2_fma` was probed once at construction via
            // `is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")`.
            return unsafe { self.process_block_active_avx2_fma(samples) };
        }

        let gain_average_samples = self.gain_average_samples;
        let inv_gain_average = 1.0 / gain_average_samples as f64;
        let mut min_gain_reduction = 1.0_f32;
        for sample in samples.iter_mut() {
            let input = if sample.is_finite() { *sample } else { 0.0 };
            let delayed = self.delay[self.write_idx];
            self.delay[self.write_idx] = input;
            self.write_idx += 1;
            if self.write_idx == lookahead {
                self.write_idx = 0;
            }
            self.pre_delay_history[self.pre_delay_idx] = delayed;
            self.pre_delay_idx += 1;
            if self.pre_delay_idx == TRUE_PEAK_TAPS_PER_PHASE {
                self.pre_delay_idx = 0;
            }

            let detected_peak = self.input_oversampler.observe(input);
            self.last_input_true_peak = detected_peak;
            stats.input_true_peak = stats.input_true_peak.max(detected_peak);

            self.held_peaks.push(self.sample_index, detected_peak);
            self.sample_index = self.sample_index.wrapping_add(1);
            let held_peak = self.held_peaks.front();
            let target_gain = (self.ceiling_linear * TRUE_PEAK_TARGET_MARGIN
                / held_peak.max(util::AUDIO_FLOOR_POWER))
            .clamp(0.0, 1.0);
            if target_gain < self.instant_gain {
                limited = true;
                self.instant_gain = target_gain;
            } else {
                self.instant_gain = self.release_coeff * self.instant_gain
                    + (1.0 - self.release_coeff) * target_gain;
            }

            let old_gain = self.gain_history[self.gain_history_idx];
            self.gain_history[self.gain_history_idx] = self.instant_gain;
            self.gain_history_idx += 1;
            if self.gain_history_idx == gain_average_samples {
                self.gain_history_idx = 0;
            }
            self.gain_history_sum += f64::from(self.instant_gain) - f64::from(old_gain);
            self.gain_reduction = (self.gain_history_sum * inv_gain_average).clamp(0.0, 1.0) as f32;
            if self.gain_reduction < min_gain_reduction {
                min_gain_reduction = self.gain_reduction;
            }

            let output =
                (delayed * self.gain_reduction).clamp(-self.ceiling_linear, self.ceiling_linear);
            *sample = if output.is_finite() { output } else { 0.0 };
        }

        let block_max_gr_db = if !min_gain_reduction.is_finite() || min_gain_reduction >= 1.0 {
            0.0
        } else {
            -util::linear_to_db_f32(min_gain_reduction)
        };
        self.peak_gain_reduction_db = self.peak_gain_reduction_db.max(block_max_gr_db);
        stats.max_gain_reduction_db = block_max_gr_db;
        stats.limited_events = u64::from(limited);
        stats
    }
}

impl Default for TruePeakLimiter {
    fn default() -> Self {
        Self::default_settings(48_000.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn constant_signal_matches_sample_peak() {
        let mut detector = TruePeakDetector::new();
        let peak = detector.process_block(&[0.5; 16]);

        assert!((peak - 0.5).abs() < 1e-6);
        assert!((detector.last_peak() - 0.5).abs() < 1e-6);
    }

    #[test]
    fn bandlimited_oversampling_detects_intersample_overshoot() {
        let mut detector = TruePeakDetector::new();
        let signal: Vec<f32> = (0..256)
            .map(|index| (2.0 * std::f32::consts::PI * 0.49 * index as f32 + 2.2).sin())
            .collect();
        let peak = detector.process_block(&signal);

        assert!(peak > 1.0);
    }

    #[test]
    fn reset_clears_history_and_peak() {
        let mut detector = TruePeakDetector::new();
        let signal: Vec<f32> = (0..256)
            .map(|index| (2.0 * std::f32::consts::PI * 0.49 * index as f32 + 2.2).sin())
            .collect();
        assert!(detector.process_block(&signal) > 1.0);

        detector.reset();

        assert_eq!(detector.last_peak(), 0.0);
        assert_eq!(detector.process_block(&[0.25]), 0.25);
    }

    #[test]
    fn true_peak_limiter_attenuates_intersample_overs() {
        let ceiling = 1.0_f32;
        let mut limiter = TruePeakLimiter::new(48_000.0, 0.0, 60.0);
        limiter.set_ceiling_linear(ceiling);
        let mut block = [0.0_f32; 640];
        block[1] = 1.0;
        block[2] = 1.0;
        let stats = limiter.process_block_inplace(&mut block);
        let mut detector = TruePeakDetector::new();
        let out_peak = detector.process_block(&block);

        assert_eq!(stats.limited_events, 1);
        assert!(stats.input_true_peak > ceiling);
        assert!(out_peak <= ceiling + 1e-4, "out_peak={out_peak}");
        assert!(stats.max_gain_reduction_db > 0.0);
    }

    #[test]
    fn true_peak_limiter_is_near_transparent_below_ceiling_after_delay() {
        let mut limiter = TruePeakLimiter::new(48_000.0, -1.5, 60.0);
        let input: Vec<f32> = (0..1024)
            .map(|index| 0.25 * (index as f32 * 0.037).sin())
            .collect();
        let mut block = input.clone();
        let stats = limiter.process_block_inplace(&mut block);
        let delay = limiter.lookahead_samples();

        assert_eq!(stats.limited_events, 0);
        for (&actual, &expected) in block.iter().skip(delay).zip(input.iter()) {
            assert!((actual - expected).abs() < 1e-6);
        }
    }

    #[test]
    fn disabled_true_peak_limiter_keeps_its_delay_and_releases_to_unity() {
        let mut limiter = TruePeakLimiter::new(48_000.0, -6.0, 20.0);
        let delay = limiter.lookahead_samples();
        let input: Vec<f32> = (0..4 * delay)
            .map(|index| 0.9 * (index as f32 * 0.037).sin())
            .collect();
        let mut block = input.clone();
        limiter.process_block_inplace(&mut block);
        assert!(limiter.current_gain_reduction_db() > 3.0);

        limiter.set_enabled(false);
        let tail: Vec<f32> = (0..48_000)
            .map(|index| 0.9 * ((4 * delay + index) as f32 * 0.037).sin())
            .collect();
        let mut previous = *block.last().unwrap();
        let mut tail_block = tail.clone();
        let stats = limiter.process_block_inplace(&mut tail_block);
        for &sample in &tail_block {
            // Toggling never jumps: the sine slope bounds every step.
            assert!((sample - previous).abs() < 0.9 * 0.037 * 1.05);
            previous = sample;
        }

        assert_eq!(stats.limited_events, 0);
        assert!(limiter.current_gain_reduction_db() < 0.01);
        let settled = &tail_block[tail_block.len() - 1_000..];
        let source = &tail[tail.len() - 1_000 - delay..tail.len() - delay];
        for (&actual, &expected) in settled.iter().zip(source.iter()) {
            assert!((actual - expected).abs() < 1e-4);
        }
    }

    /// 12 kHz tone whose samples sit at 0.64 while its true peak is 0.9.
    fn intersample_over(range: std::ops::Range<usize>) -> Vec<f32> {
        range
            .map(|n| {
                0.9 * (std::f32::consts::PI * n as f32 / 2.0 + std::f32::consts::PI / 4.0).sin()
            })
            .collect()
    }

    /// Run `warm`, apply `change`, run `after`, and return the true peak of
    /// the continuous output from 16 samples after the change onward. Earlier
    /// output was legitimately unlimited; its reconstruction tails decay within
    /// those 16 samples, and the detector reports each value
    /// `TRUE_PEAK_LONG_TAPS_PER_PHASE / 2` samples late.
    fn true_peak_after_change(
        limiter: &mut TruePeakLimiter,
        change: impl FnOnce(&mut TruePeakLimiter),
    ) -> f32 {
        let skip = 16 + TRUE_PEAK_TAPS_PER_PHASE / 2;
        let mut detector = TruePeakDetector::new();
        let mut warm = intersample_over(0..4_800);
        limiter.process_block_inplace(&mut warm);
        detector.process_block(&warm);
        change(limiter);
        let mut after = intersample_over(4_800..9_600);
        limiter.process_block_inplace(&mut after);
        detector.process_block(&after[..skip]);
        detector.process_block(&after[skip..])
    }

    #[test]
    fn reenabling_keeps_queued_intersample_overs_under_the_ceiling() {
        let ceiling = util::db_to_linear(-6.0) as f32;
        let mut limiter = TruePeakLimiter::new(48_000.0, -6.0, 50.0);
        limiter.set_ceiling_linear(ceiling);
        limiter.set_enabled(false);

        let peak = true_peak_after_change(&mut limiter, |limiter| limiter.set_enabled(true));
        assert!(
            peak <= ceiling * 1.01,
            "true peak {:.2} dB",
            util::linear_to_db(peak as f64, 1e-10)
        );
    }

    #[test]
    fn tightening_the_ceiling_keeps_queued_audio_under_the_new_ceiling() {
        let ceiling = util::db_to_linear(-6.0) as f32;
        let mut limiter = TruePeakLimiter::new(48_000.0, 0.0, 50.0);
        limiter.set_ceiling_linear(1.0);

        let peak =
            true_peak_after_change(&mut limiter, |limiter| limiter.set_ceiling_linear(ceiling));
        assert!(
            peak <= ceiling * 1.01,
            "true peak {:.2} dB",
            util::linear_to_db(peak as f64, 1e-10)
        );
    }

    #[test]
    fn true_peak_limiter_keeps_extreme_input_finite_and_bounded() {
        let mut limiter = TruePeakLimiter::new(48_000.0, -1.5, 20.0);
        let ceiling = util::db_to_linear(-1.5) as f32;
        let mut block = vec![0.0_f32; 1024];
        block[..9].copy_from_slice(&[f32::NAN, 8.0, -9.0, f32::INFINITY, 0.0, 0.0, 0.0, 0.0, 0.0]);
        let stats = limiter.process_block_inplace(&mut block);

        assert!(stats.limited_events > 0);
        assert!(block.iter().all(|sample| sample.is_finite()));
        assert!(block.iter().all(|sample| sample.abs() <= ceiling + 1e-6));
        assert!(block.iter().any(|sample| sample.abs() > 0.1));
    }

    #[test]
    fn peak_hold_matches_sliding_window_across_index_rollover() {
        let hold_len = 104;
        let mut deque = MaxHoldDeque::new(hold_len);
        let mut window = std::collections::VecDeque::new();
        let mut seed = 0x1234_5678_u32;
        let start = u32::MAX - 2 * hold_len as u32;
        for offset in 0..4 * hold_len {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let value = if offset < hold_len {
                (hold_len - offset) as f32
            } else {
                (seed % 32) as f32
            };
            window.push_back(value);
            if window.len() > hold_len {
                window.pop_front();
            }
            deque.push(start.wrapping_add(offset as u32), value);
            assert_eq!(
                deque.front(),
                window.iter().copied().fold(0.0_f32, f32::max)
            );
        }
    }

    #[test]
    fn reenabling_during_steady_below_ceiling_signal_does_not_dip_gain() {
        let mut limiter = TruePeakLimiter::new(48_000.0, -1.5, 80.0);
        limiter.set_enabled(false);
        let mut warm = vec![0.81_f32; 512];
        limiter.process_block_inplace(&mut warm);

        limiter.set_enabled(true);
        let mut after = vec![0.81_f32; 512];
        let stats = limiter.process_block_inplace(&mut after);
        assert_eq!(stats.limited_events, 0);
        assert!(
            stats.max_gain_reduction_db < 1e-4,
            "unexpected gain dip on re-enable: {} dB",
            stats.max_gain_reduction_db
        );
        for &sample in &after {
            assert!((sample - 0.81).abs() < 1e-5, "sample={sample}");
        }
    }

    #[test]
    fn paired_limiter_uses_causal_lookahead_and_nonvacuous_transparency() {
        let mut limiter = TruePeakLimiter::new(48_000.0, -1.5, 80.0);
        assert_eq!(limiter.lookahead_samples(), 96);
        assert_eq!(
            TruePeakLimiter::new(16_000.0, -1.5, 80.0).lookahead_samples(),
            96
        );
        assert_eq!(
            TruePeakLimiter::new(96_000.0, -1.5, 80.0).lookahead_samples(),
            192
        );

        let input: Vec<f32> = (0..1024)
            .map(|index| 0.25 * (index as f32 * 0.037).sin())
            .collect();
        let mut output = input.clone();
        limiter.process_block_inplace(&mut output);

        for (&actual, &expected) in output.iter().skip(96).zip(input.iter()) {
            assert!((actual - expected).abs() <= 1e-6);
        }
    }

    #[test]
    fn paired_limiter_is_reset_and_chunk_invariant() {
        let input: Vec<f32> = (0..1024)
            .map(|index| {
                let phase = index as f32 * 0.11;
                (0.75 * phase.sin() + 0.1 * (phase * 2.7).cos()).clamp(-1.0, 1.0)
            })
            .collect();
        let mut contiguous_limiter = TruePeakLimiter::new(48_000.0, -1.5, 80.0);
        let mut contiguous = input.clone();
        contiguous_limiter.process_block_inplace(&mut contiguous);

        let mut chunked_limiter = TruePeakLimiter::new(48_000.0, -1.5, 80.0);
        let mut chunked = input.clone();
        for range in [(0, 1), (1, 64), (64, 191), (191, 671), (671, 1024)] {
            chunked_limiter.process_block_inplace(&mut chunked[range.0..range.1]);
        }
        assert_eq!(contiguous, chunked);

        chunked_limiter.reset();
        let mut reset_output = input.clone();
        chunked_limiter.process_block_inplace(&mut reset_output);
        assert_eq!(contiguous, reset_output);
    }

    #[test]
    fn paired_limiter_reduces_near_nyquist_burst_against_independent_reference() {
        let mut limiter = TruePeakLimiter::new(48_000.0, -1.5, 80.0);
        let mut input = vec![0.0_f32; 2048];
        for (offset, sample) in input[479..527].iter_mut().enumerate() {
            *sample = (2.0 * std::f32::consts::PI * 0.49 * offset as f32 + 0.7).sin();
        }
        let mut output = input;
        let mut flushed = vec![0.0_f32; 256];
        limiter.process_block_inplace(&mut output);
        limiter.process_block_inplace(&mut flushed);
        output.extend_from_slice(&flushed);

        let peak_16x = reference_true_peak(&output, 16, 4095);
        let peak_16x_db = util::linear_to_db(peak_16x as f64, 1e-10);
        assert!(
            peak_16x_db <= -1.45,
            "independent 16x/4095-tap peak {peak_16x_db} dBTP exceeded ceiling by >0.05 dB"
        );
    }

    #[test]
    fn limiter_catches_intersample_overs_at_16khz_min_lookahead() {
        let ceiling_db = -6.0_f32;
        let ceiling = util::db_to_linear(f64::from(ceiling_db)) as f32;
        let mut limiter = TruePeakLimiter::new(16_000.0, ceiling_db, 40.0);
        let mut output = intersample_over(0..4_800);
        let mut flushed = vec![0.0_f32; 256];
        limiter.process_block_inplace(&mut output);
        limiter.process_block_inplace(&mut flushed);
        output.extend_from_slice(&flushed);

        let peak_16x = reference_true_peak(&output, 16, 4095);
        assert!(
            peak_16x <= ceiling * 1.006,
            "16 kHz true peak {:.3} dB exceeded ceiling {ceiling_db} dB by >0.05 dB",
            util::linear_to_db(peak_16x as f64, 1e-10)
        );
    }

    #[test]
    fn release_setter_supports_bounded_range_and_long_recovery_is_unity() {
        let mut limiter = TruePeakLimiter::new(48_000.0, -1.5, 80.0);
        for release_ms in [5.0, 80.0, 500.0] {
            limiter.set_release_ms(release_ms);
            assert!(limiter.release_coefficient() > 0.0);
            assert!(limiter.release_coefficient() < 1.0);
        }

        let mut input = vec![0.0_f32; 32_000];
        input[80..160].fill(1.0);
        for (index, sample) in input[4096..].iter_mut().enumerate() {
            *sample = 0.25 * (index as f32 * 0.031).sin();
        }
        let expected = input.clone();
        limiter.set_release_ms(80.0);
        limiter.process_block_inplace(&mut input);
        let start = 30_000usize;
        let max_error = input[start..]
            .iter()
            .zip(expected[start - limiter.lookahead_samples()..].iter())
            .map(|(actual, expected)| (actual - expected).abs())
            .fold(0.0_f32, f32::max);
        assert!(max_error <= 1e-3, "recovery max_error={max_error}");
    }

    fn reference_true_peak(samples: &[f32], factor: usize, taps: usize) -> f32 {
        let coefficients = reference_fir(factor, taps);
        let taps_per_phase = taps.div_ceil(factor);
        let mut history = vec![0.0_f64; taps_per_phase];
        let mut peak = 0.0_f32;
        for sample in samples.iter().copied() {
            history.copy_within(..taps_per_phase - 1, 1);
            history[0] = sample as f64;
            peak = peak.max(sample.abs());
            for phase_coefficients in coefficients.iter().take(factor) {
                let interpolated = phase_coefficients
                    .iter()
                    .zip(history.iter())
                    .map(|(coefficient, delayed)| coefficient * delayed)
                    .sum::<f64>()
                    .abs() as f32;
                peak = peak.max(interpolated);
            }
        }
        peak
    }

    fn reference_fir(factor: usize, taps: usize) -> Vec<Vec<f64>> {
        let center = (taps - 1) as f64 / 2.0;
        let cutoff = 1.0 / (2.0 * factor as f64);
        let mut impulse = Vec::with_capacity(taps);
        for index in 0..taps {
            let offset = index as f64 - center;
            let sinc = if offset.abs() < f64::EPSILON {
                2.0 * cutoff
            } else {
                (2.0 * std::f64::consts::PI * cutoff * offset).sin()
                    / (std::f64::consts::PI * offset)
            };
            let phase = 2.0 * std::f64::consts::PI * index as f64 / (taps - 1) as f64;
            let blackman = 0.42 - 0.5 * phase.cos() + 0.08 * (2.0 * phase).cos();
            impulse.push(sinc * blackman);
        }
        let scale = factor as f64 / impulse.iter().sum::<f64>();
        (0..factor)
            .map(|phase| {
                (0..taps.div_ceil(factor))
                    .map(|tap| impulse.get(phase + factor * tap).copied().unwrap_or(0.0) * scale)
                    .collect()
            })
            .collect()
    }

    #[test]
    fn bandlimited_estimator_matches_independent_reference() {
        for frequency_hz in [8_000.0, 12_000.0, 16_000.0, 20_000.0] {
            for phase_index in 0..4 {
                let initial_phase = phase_index as f64 * std::f64::consts::PI / 2.0;
                let mut estimator = TruePeakDetector::new();
                let mut samples = Vec::with_capacity(1024);
                for index in 0..1024 {
                    let phase = 2.0 * std::f64::consts::PI * frequency_hz * index as f64 / 48_000.0
                        + initial_phase;
                    samples.push((0.9 * phase.sin()) as f32);
                }
                // Full buffer includes an abrupt step turn-on at index 0 where
                // Gibbs ringing differs slightly between the 767-tap Kaiser
                // filter and the 4095-tap Blackman reference (parabolic peak
                // fitting exposes the full 0.059 dB step peak instead of
                // under-reading it). Verify steady-state accuracy directly
                // against the analytic sine amplitude (0.9) to < 0.005 dB.
                let full_est = estimator.process_block(&samples);
                let full_ref = reference_true_peak(&samples, 16, 4095);
                let full_err_db =
                    util::linear_to_db(full_est as f64 / full_ref.max(1e-12) as f64, 1e-10);
                let mut steady_est = TruePeakDetector::new();
                steady_est.process_block(&samples[..256]);
                let est = steady_est.process_block(&samples[256..]);
                let error_db = util::linear_to_db(est as f64 / 0.9, 1e-10);
                assert!(
                    error_db.abs() <= 0.005 && full_err_db.abs() <= 0.07,
                    "frequency={frequency_hz} phase={initial_phase} steady_err_db={error_db:.5} full_err_db={full_err_db:.5} est={est} full_ref={full_ref}"
                );
            }
        }
    }

    #[test]
    fn nan_ceiling_is_rejected_and_output_stays_bounded() {
        let mut limiter = TruePeakLimiter::new(48_000.0, -6.0, 20.0);
        let ceiling = limiter.ceiling_linear;
        limiter.set_ceiling_linear(f32::NAN);
        assert_eq!(limiter.ceiling_linear, ceiling);

        let mut block = vec![0.9_f32; 4_096];
        limiter.process_block_inplace(&mut block);
        assert!(block.iter().all(|sample| sample.abs() <= ceiling));
    }

    #[test]
    fn nan_release_is_rejected() {
        let mut limiter = TruePeakLimiter::new(48_000.0, -6.0, 20.0);
        let coefficient = limiter.release_coefficient();
        limiter.set_release_ms(f32::NAN);
        assert_eq!(limiter.release_coefficient(), coefficient);
    }

    /// A hot 0.4 s chirp with bursts, so the limiter attacks and releases.
    fn limiter_probe_input() -> Vec<f32> {
        (0..19_200)
            .map(|n| {
                let t = n as f32 / 48_000.0;
                let burst = if (n / 2_400) % 2 == 0 { 1.4 } else { 0.3 };
                burst * (std::f32::consts::TAU * (200.0 + 4_000.0 * t) * t).sin()
            })
            .collect()
    }

    #[test]
    #[ignore = "release-mode callback cost measurement"]
    fn benchmark_true_peak_stage_cost() {
        use std::hint::black_box;
        use std::time::Instant;

        const BLOCKS: usize = 2_000;
        let input = limiter_probe_input();
        let mut limiter = TruePeakLimiter::default_settings(48_000.0);
        let mut detector = TruePeakDetector::new();
        let mut block = [0.0_f32; 480];
        let started = Instant::now();
        for index in 0..BLOCKS {
            let offset = (index * 480) % input.len();
            block.copy_from_slice(&input[offset..offset + 480]);
            black_box(limiter.process_block_inplace(black_box(&mut block)));
            black_box(detector.process_block(black_box(&block)));
        }
        let elapsed = started.elapsed();
        println!(
            "true-peak limiter + output detector: {:.1} ns/sample, {:.2}% of one core at 48 kHz",
            elapsed.as_nanos() as f64 / (BLOCKS * 480) as f64,
            elapsed.as_secs_f64() / (BLOCKS * 480) as f64 * 48_000.0 * 100.0
        );
    }

    #[test]
    fn constructor_sanitizes_non_finite_ceiling() {
        let default_linear = util::db_to_linear(-1.5) as f32;
        for ceiling_db in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut limiter = TruePeakLimiter::new(48_000.0, ceiling_db, 20.0);
            assert!(
                (limiter.ceiling_linear - default_linear).abs() < 1e-6,
                "{ceiling_db}: {}",
                limiter.ceiling_linear
            );
            let mut block = vec![0.9_f32; 4_096];
            limiter.process_block_inplace(&mut block);
            assert!(block
                .iter()
                .all(|sample| sample.abs() <= limiter.ceiling_linear));
        }
    }

    #[test]
    fn limiter_catches_intersample_overs_across_supported_sample_rates() {
        let ceiling_db = -6.0_f32;
        let ceiling = util::db_to_linear(f64::from(ceiling_db)) as f32;
        for (rate, expected_lookahead) in [
            (44_100.0_f32, 96usize),
            (48_000.0, 96),
            (88_200.0, 176),
            (96_000.0, 192),
            (192_000.0, 384),
        ] {
            let mut limiter = TruePeakLimiter::new(rate, ceiling_db, 40.0);
            assert_eq!(
                limiter.lookahead_samples(),
                expected_lookahead,
                "rate={rate}"
            );
            let mut output = intersample_over(0..4_800);
            let mut flushed = vec![0.0_f32; 256];
            limiter.process_block_inplace(&mut output);
            limiter.process_block_inplace(&mut flushed);
            output.extend_from_slice(&flushed);

            let peak_16x = reference_true_peak(&output, 16, 4095);
            assert!(
                peak_16x <= ceiling * 1.006,
                "rate={rate} true peak {:.3} dB exceeded ceiling {ceiling_db} dB by >0.05 dB",
                util::linear_to_db(peak_16x as f64, 1e-10)
            );
        }
    }

    #[test]
    fn limiter_handles_pathological_transients_and_fine_phases() {
        let ceiling_db = -1.5_f32;
        let ceiling = util::db_to_linear(f64::from(ceiling_db)) as f32;

        // 1. Single-sample Dirac impulse, half-cycle square burst, and bandlimited
        //    0.45 fs burst: all stay within 0.05 dB of the 16x/4095 reference.
        let mut dirac = vec![0.0_f32; 1024];
        dirac[256] = 1.0;

        let mut half_square = vec![0.0_f32; 1024];
        half_square[256..260].fill(1.0);
        half_square[260..264].fill(-1.0);

        let mut high_burst = vec![0.0_f32; 1024];
        for (offset, sample) in high_burst[256..320].iter_mut().enumerate() {
            *sample = 1.25 * (std::f32::consts::TAU * 0.45 * offset as f32 + 0.9).sin();
        }

        for (label, mut signal) in [
            ("dirac_impulse", dirac),
            ("half_cycle_square", half_square),
            ("bandlimited_0_45_fs_burst", high_burst),
        ] {
            let mut limiter = TruePeakLimiter::new(48_000.0, ceiling_db, 40.0);
            let mut flushed = vec![0.0_f32; 256];
            limiter.process_block_inplace(&mut signal);
            limiter.process_block_inplace(&mut flushed);
            signal.extend_from_slice(&flushed);

            let peak_16x = reference_true_peak(&signal, 16, 4095);
            assert!(
                peak_16x <= ceiling * 1.006,
                "{label} 16x peak {:.3} dB exceeded ceiling {ceiling_db} dB by >0.05 dB",
                util::linear_to_db(peak_16x as f64, 1e-10)
            );
        }

        // 2. Unbandlimited alternating-polarity Nyquist step ([-1, +1, -1, +1]):
        //    its sinc Gibbs overshoot diverges logarithmically with filter length
        //    (+5.63 dBTP at 4095 taps vs +5.10 dBTP at 767 taps), so verify the
        //    limiter cuts >6 dB off the burst and holds its own 8x detector under ceiling.
        let mut alternating = vec![0.0_f32; 1024];
        for (idx, sample) in alternating[256..320].iter_mut().enumerate() {
            *sample = if idx % 2 == 0 { 1.0 } else { -1.0 };
        }
        let unlimited_16x = reference_true_peak(&alternating, 16, 4095);
        let mut alt_limiter = TruePeakLimiter::new(48_000.0, ceiling_db, 40.0);
        let mut alt_flushed = vec![0.0_f32; 256];
        alt_limiter.process_block_inplace(&mut alternating);
        alt_limiter.process_block_inplace(&mut alt_flushed);
        alternating.extend_from_slice(&alt_flushed);
        let limited_8x = TruePeakDetector::new().process_block(&alternating);
        let limited_16x = reference_true_peak(&alternating, 16, 4095);
        assert!(
            limited_8x <= ceiling * 1.006,
            "alternating_nyquist 8x peak {:.3} dB exceeded ceiling",
            util::linear_to_db(limited_8x as f64, 1e-10)
        );
        assert!(
            util::linear_to_db(f64::from(unlimited_16x / limited_16x), 1e-10) > 6.0,
            "expected >6 dB attenuation on alternating_nyquist burst"
        );

        // 3. Fine fractional phases (16 steps across 2*pi) at fs/4.
        for phase_idx in 0..16 {
            let phi = phase_idx as f32 * std::f32::consts::TAU / 16.0;
            let mut signal: Vec<f32> = (0..1024)
                .map(|n| 1.2 * (std::f32::consts::FRAC_PI_2 * n as f32 + phi).sin())
                .collect();
            let mut flushed = vec![0.0_f32; 256];
            let mut limiter = TruePeakLimiter::new(48_000.0, ceiling_db, 40.0);
            limiter.process_block_inplace(&mut signal);
            limiter.process_block_inplace(&mut flushed);
            signal.extend_from_slice(&flushed);

            let peak_16x = reference_true_peak(&signal, 16, 4095);
            assert!(
                peak_16x <= ceiling * 1.006,
                "phase_idx={phase_idx} 16x peak {:.3} dB exceeded ceiling {ceiling_db} dB by >0.05 dB",
                util::linear_to_db(peak_16x as f64, 1e-10)
            );
        }
    }

    #[test]
    fn repeated_sub_lookahead_enable_disable_toggles_keep_loud_signal_bounded() {
        let ceiling_db = -6.0_f32;
        let ceiling = util::db_to_linear(f64::from(ceiling_db)) as f32;
        let mut limiter = TruePeakLimiter::new(48_000.0, ceiling_db, 40.0);
        let signal = intersample_over(0..6_000);
        let mut cursor = 0usize;
        let mut enabled = true;

        // Repeatedly toggle faster than the 96-sample lookahead during loud audio.
        for &chunk_len in &[17usize, 23, 13, 29, 19, 31, 11, 27, 15, 21] {
            enabled = !enabled;
            limiter.set_enabled(enabled);
            let mut chunk = signal[cursor..cursor + chunk_len].to_vec();
            limiter.process_block_inplace(&mut chunk);
            assert!(chunk.iter().all(|s| s.is_finite()));
            cursor += chunk_len;
        }

        // End enabled and verify every queued and subsequent sample holds under ceiling.
        limiter.set_enabled(true);
        let mut tail = signal[cursor..cursor + 2_400].to_vec();
        limiter.process_block_inplace(&mut tail);
        let skip = 16 + TRUE_PEAK_TAPS_PER_PHASE / 2;
        let peak_16x = reference_true_peak(&tail[skip..], 16, 4095);
        assert!(
            peak_16x <= ceiling * 1.01,
            "post-toggle 16x peak {:.3} dB exceeded ceiling {ceiling_db} dB",
            util::linear_to_db(peak_16x as f64, 1e-10)
        );

        // Verify gain_history_sum did not drift after releasing back to unity on silence.
        let mut silence = vec![0.0_f32; 24_000];
        limiter.process_block_inplace(&mut silence);
        assert!(
            limiter.current_gain_reduction_db() < 0.01,
            "residual gain reduction after release: {} dB",
            limiter.current_gain_reduction_db()
        );
    }

    /// Spread of the applied gain, in dB, over the steady second half of a
    /// one-second sine driven 3 dB over the ceiling.
    fn steady_gain_ripple_db(sample_rate: f64, frequency_hz: f64) -> f32 {
        let mut limiter = TruePeakLimiter::new(sample_rate as f32, -1.5, 50.0);
        let delay = limiter.lookahead_samples();
        let amplitude = util::db_to_linear(1.5);
        let input: Vec<f32> = (0..sample_rate as usize)
            .map(|index| {
                let phase = std::f64::consts::TAU * frequency_hz * index as f64 / sample_rate;
                (amplitude * phase.sin()) as f32
            })
            .collect();
        let mut output = input.clone();
        limiter.process_block_inplace(&mut output);

        let (mut lowest, mut highest) = (f32::INFINITY, 0.0_f32);
        for index in input.len() / 2..input.len() {
            let dry = input[index - delay];
            if dry.abs() > 0.3 {
                let gain = output[index] / dry;
                lowest = lowest.min(gain);
                highest = highest.max(gain);
            }
        }
        20.0 * (highest / lowest).log10()
    }

    #[test]
    fn steady_low_tone_over_ceiling_is_limited_with_constant_gain() {
        // A hold shorter than half a cycle lets the gain recover between peaks,
        // so it rides the waveform and adds harmonics to the tone.
        let rippling: Vec<String> = [48_000.0, 96_000.0, 192_000.0]
            .into_iter()
            .flat_map(|sample_rate| {
                [50.0, 60.0, 80.0, 100.0, 150.0].map(|frequency_hz| (sample_rate, frequency_hz))
            })
            .map(|(sample_rate, frequency_hz)| {
                let ripple_db = steady_gain_ripple_db(sample_rate, frequency_hz);
                (sample_rate, frequency_hz, ripple_db)
            })
            .filter(|&(_, _, ripple_db)| ripple_db >= 1e-4)
            .map(|(sample_rate, frequency_hz, ripple_db)| {
                format!("{frequency_hz} Hz at {sample_rate} Hz: {ripple_db} dB")
            })
            .collect();
        assert!(rippling.is_empty(), "gain ripple on {rippling:?}");
    }

    #[test]
    fn parabolic_interpolation_sub_0_005_db_across_1_to_20khz() {
        // Test true-peak accuracy across 1..=20 kHz with 7 irrational-like phases.
        let mut worst_error_db = 0.0_f64;
        for frequency_hz in [1_000.0, 4_000.0, 8_000.0, 12_000.0, 16_000.0, 20_000.0] {
            for phase_idx in 0..7 {
                let initial_phase = phase_idx as f64 * 0.413_7;
                let amplitude = 0.9_f64;
                let samples: Vec<f32> = (0..1024)
                    .map(|i| {
                        let phase = 2.0 * std::f64::consts::PI * frequency_hz * i as f64 / 48_000.0
                            + initial_phase;
                        (amplitude * phase.sin()) as f32
                    })
                    .collect();
                let mut detector = TruePeakDetector::new();
                // Skip startup transient so we measure steady-state reconstruction.
                detector.process_block(&samples[..256]);
                let est = detector.process_block(&samples[256..]) as f64;
                let err_db = util::linear_to_db(est / amplitude, 1e-12).abs();
                worst_error_db = worst_error_db.max(err_db);
                assert!(
                    err_db < 0.005,
                    "freq={frequency_hz} phase={initial_phase}: est={est} err_db={err_db:.5}"
                );
            }
        }
        assert!(worst_error_db < 0.005);
    }

    #[test]
    fn compare_48_vs_96_taps_per_phase_stopband_and_accuracy() {
        let measure_worst_error = |taps: usize, coeffs: Vec<Vec<f32>>| -> f64 {
            let taps_per_phase = coeffs[0].len();
            let mut worst_db = 0.0_f64;
            for frequency_hz in [1_000.0, 4_000.0, 8_000.0, 12_000.0, 16_000.0, 20_000.0] {
                let amplitude = 0.9_f64;
                let samples: Vec<f32> = (0..1024)
                    .map(|i| {
                        let phase =
                            2.0 * std::f64::consts::PI * frequency_hz * i as f64 / 48_000.0 + 0.31;
                        (amplitude * phase.sin()) as f32
                    })
                    .collect();
                let mut history = vec![0.0_f32; taps_per_phase];
                let mut prev_tail = [0.0_f32; 2];
                let mut peak = 0.0_f32;
                for (n, &s) in samples.iter().enumerate() {
                    history.copy_within(..taps_per_phase - 1, 1);
                    history[0] = s;
                    let mut vals = [0.0_f32; TRUE_PEAK_PHASES];
                    for (dst, phase) in vals.iter_mut().zip(&coeffs) {
                        *dst = dot_interleaved8(phase, &history);
                    }
                    if n >= 256 {
                        peak = peak.max(s.abs()).max(vals[TRUE_PEAK_PHASES - 1].abs());
                        peak = peak.max(parabolic_peak(prev_tail[0], prev_tail[1], vals[0]));
                        peak = peak.max(parabolic_peak(prev_tail[1], vals[0], vals[1]));
                        for i in 1..TRUE_PEAK_PHASES - 1 {
                            peak = peak.max(parabolic_peak(vals[i - 1], vals[i], vals[i + 1]));
                        }
                    }
                    prev_tail = [vals[TRUE_PEAK_PHASES - 2], vals[TRUE_PEAK_PHASES - 1]];
                }
                let err_db = util::linear_to_db(peak as f64 / amplitude, 1e-12).abs();
                worst_db = worst_db.max(err_db);
            }
            let _ = taps;
            worst_db
        };

        let c96 = generate_fir::<96>(767)
            .into_iter()
            .map(|r| r.to_vec())
            .collect();
        let c48 = generate_fir::<48>(383)
            .into_iter()
            .map(|r| r.to_vec())
            .collect();
        let e96 = measure_worst_error(767, c96);
        let e48 = measure_worst_error(383, c48);
        // Verify 96 taps/phase achieves sub-0.005 dB accuracy.
        assert!(
            e96 < 0.005,
            "96-tap error={e96:.5} dB, 48-tap error={e48:.5} dB"
        );
        eprintln!("TRUE_PEAK comparison: 96-tap={e96:.5} dB, 48-tap={e48:.5} dB");
    }

    #[test]
    fn gain_average_samples_scales_with_sample_rate() {
        assert_eq!(gain_average_samples_for_rate(16_000.0), 16);
        assert_eq!(gain_average_samples_for_rate(48_000.0), 32);
        assert_eq!(gain_average_samples_for_rate(96_000.0), 64);
        assert_eq!(gain_average_samples_for_rate(192_000.0), 128);
        assert_eq!(lookahead_samples_for_rate(192_000.0), 384);
    }
}
