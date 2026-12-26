//! Linear Trapezoidal Integrated State Variable Filter (Cytomic ZDF SVF)
//! with Vicanek (2016) Nyquist-matched 2nd-order filter design.
//!
//! Implements Andy Simper's (Cytomic) zero-delay-feedback SVF in `f64` for
//! unconditional stability and energy-preserving state variables (`ic1eq`,
//! `ic2eq`) under fast gain, frequency, and Q modulation:
//!
//! - Exact algebraic mapping of Vicanek's (2016) Nyquist-matched digital
//!   biquads (impulse-invariant poles + matched DC, center, and Nyquist
//!   magnitude response with exact boost/cut duality) into Cytomic SVF
//!   parameters `(g, k, m0, m1, m2)` with zero extra per-sample FLOPs in
//!   `SvfSection::tick`. Falls back cleanly to exact bilinear RBJ parameters
//!   only at extreme DC/Nyquist (`phi2 < 1e-10`) or degenerate boundaries.
//! - Continuous parameter edits (same `BiquadType`) smoothly ramp the SVF
//!   parameters `(g, k, m0, m1, m2)` directly inside the single integrator
//!   state while recomputing passive `a1 = 1 / (1 + g * (g + k))`,
//!   `a2 = g * a1`, `a3 = g * a2` per sample — zero pole warping and zero
//!   transcendental calls per sample.
//! - Discrete structural switches (changing `BiquadType`, e.g., Bell <-> HPF
//!   or active <-> Bypass) use a 1.5 ms parallel-state crossfade so output
//!   waveforms remain click-bounded.

use super::biquad::{coefficient_crossfade_samples, BiquadType};
use std::f64::consts::PI;

pub(crate) const MIN_SVF_Q: f64 = 1e-6;
const MAX_SVF_Q: f64 = 1e3;
const MIN_SVF_FREQUENCY_HZ: f64 = 1e-3;
/// Keep `tan(pi * fc / fs)` strictly well-conditioned in `f64` while still
/// covering `fs / 2 - 1 Hz` up through 768 kHz (`383_999.62 Hz > 383_999 Hz`).
const SVF_NYQUIST_FRACTION_MAX: f64 = 0.5 * (1.0 - 1e-6);
const MAX_SVF_GAIN_DB: f64 = 120.0;
const PARAM_EPS: f64 = 1e-12;
const VICANEK_PHI2_MIN: f64 = 1.0e-10;
const VICANEK_DISC_TOL: f64 = 1.0e-12;
pub(crate) const UNITY_GAIN_EPS_DB: f64 = 1.0e-12;
const DEFAULT_SAMPLE_RATE: f64 = 48_000.0;
/// Flush integrator states well above `f64::MIN_POSITIVE` (~2.2e-308) so
/// offline callers without hardware FTZ/DAZ never hit x86 subnormal penalties
/// while staying 2000 dB below full scale.
const SVF_STATE_DENORMAL_FLOOR: f64 = 1e-100;

fn sanitized_sample_rate(sample_rate: f64) -> f64 {
    if sample_rate.is_finite() && sample_rate > 0.0 {
        sample_rate
    } else {
        DEFAULT_SAMPLE_RATE
    }
}

fn sanitized_parameters(
    sample_rate: f64,
    frequency: f64,
    gain_db: f64,
    q: f64,
    previous: (f64, f64, f64),
) -> (f64, f64, f64) {
    let sr = sanitized_sample_rate(sample_rate);
    let bounded = |value: f64, fallback: f64, low: f64, high: f64| {
        let candidate = if value.is_nan() { fallback } else { value };
        candidate.clamp(low, high)
    };
    let max_freq = (sr * SVF_NYQUIST_FRACTION_MAX).max(MIN_SVF_FREQUENCY_HZ);
    (
        bounded(frequency, previous.0, MIN_SVF_FREQUENCY_HZ, max_freq),
        bounded(gain_db, previous.1, -MAX_SVF_GAIN_DB, MAX_SVF_GAIN_DB),
        if q.is_finite() {
            q.clamp(MIN_SVF_Q, MAX_SVF_Q)
        } else {
            previous.2.clamp(MIN_SVF_Q, MAX_SVF_Q)
        },
    )
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct SvfParams {
    g: f64,
    k: f64,
    m0: f64,
    m1: f64,
    m2: f64,
}

/// Frequency-independent scalars extracted from `SvfParams` so evaluating a
/// section across many frequency points avoids redundant multiplications.
#[derive(Clone, Copy, Debug)]
pub(crate) struct SvfEvalConstants {
    g2: f64,
    kg: f64,
    m0: f64,
    m0k_m1_g: f64,
    m2_g2: f64,
    dc_pow: f64,
    nyq_pow: f64,
}

impl SvfEvalConstants {
    pub(crate) const UNITY: Self = Self {
        g2: 0.0,
        kg: 0.0,
        m0: 1.0,
        m0k_m1_g: 0.0,
        m2_g2: 0.0,
        dc_pow: 1.0,
        nyq_pow: 1.0,
    };

    #[inline]
    pub(crate) fn from_params(params: SvfParams) -> Self {
        let g2 = params.g * params.g;
        let dc = params.m0 + params.m2;
        Self {
            g2,
            kg: params.k * params.g,
            m0: params.m0,
            m0k_m1_g: (params.m0 * params.k + params.m1) * params.g,
            m2_g2: params.m2 * g2,
            dc_pow: dc * dc,
            nyq_pow: params.m0 * params.m0,
        }
    }

    /// Evaluate squared magnitude response `|H(jw)|^2` clamped to `>= 1e-20`
    /// using precomputed `freq_kind` (`0` = interior, `1` = DC `<= 0`,
    /// `2` = Nyquist `>= fs/2`), `w_tan = tan(pi*f/fs)`, and `w2 = w_tan * w_tan`.
    #[inline]
    pub(crate) fn eval_pow(self, freq_kind: u8, w_tan: f64, w2: f64) -> f64 {
        let mag_pow = match freq_kind {
            1 => self.dc_pow,
            2 => self.nyq_pow,
            _ => {
                let denom_re = self.g2 - w2;
                let denom_im = self.kg * w_tan;
                let num_re = self.m0 * denom_re + self.m2_g2;
                let num_im = self.m0k_m1_g * w_tan;
                let num_pow = num_re * num_re + num_im * num_im;
                let denom_pow = denom_re * denom_re + denom_im * denom_im;
                num_pow / denom_pow.max(f64::MIN_POSITIVE)
            }
        };
        mag_pow.max(1.0e-20)
    }
}

#[derive(Clone, Copy, Debug)]
struct SvfCoeffs {
    a1: f64,
    a2: f64,
    a3: f64,
    m0: f64,
    m1: f64,
    m2: f64,
}

/// Cancellation-free impulse-invariant poles `(a1, a2, 1 + a1 + a2)` for
/// Vicanek's (2016) matched 2nd-order digital filter design.
///
/// Returning `s_plus = 1 + a1 + a2` directly avoids 10+ digit low-frequency
/// cancellation when evaluating `A0` and `|D(e^{jw})|^2` at small `fc / fs`.
#[inline]
fn vicanek_poles(w0: f64, q: f64) -> (f64, f64, f64) {
    let q_inv = 1.0 / (2.0 * q);
    if q_inv <= 1.0 {
        let e = (-q_inv * w0).exp();
        let theta = w0 * (1.0 - q_inv * q_inv).max(0.0).sqrt();
        let a2 = e * e;
        let a1 = -2.0 * e * theta.cos();
        let one_minus_e = -(-q_inv * w0).exp_m1();
        let sin_half_theta = (0.5 * theta).sin();
        let s_plus = one_minus_e * one_minus_e + 4.0 * e * sin_half_theta * sin_half_theta;
        (a1, a2, s_plus)
    } else {
        let s = (q_inv * q_inv - 1.0).sqrt();
        let r_plus = q_inv + s;
        let r_minus = 1.0 / r_plus;
        let p1 = (-w0 * r_minus).exp();
        let p2 = (-w0 * r_plus).exp();
        let one_minus_p1 = -(-w0 * r_minus).exp_m1();
        let one_minus_p2 = -(-w0 * r_plus).exp_m1();
        (-(p1 + p2), p1 * p2, one_minus_p1 * one_minus_p2)
    }
}

/// Cancellation-free squared denominator magnitude `|1 + a1 e^{-jw} + a2 e^{-2jw}|^2`.
#[inline]
fn vicanek_denom_sq_at(a2: f64, s_plus: f64, w: f64) -> f64 {
    let sin_half = (0.5 * w).sin();
    let phi1 = sin_half * sin_half;
    let re = s_plus - 2.0 * (1.0 + a2) * phi1;
    let im = (1.0 - a2) * w.sin();
    re * re + im * im
}

/// Reconstruct minimum-phase numerator `(b0, b1, b2)` from Vicanek's
/// `phi`-basis coefficients `(B0, B1, B2)`.
///
/// Returns `None` when the target `phi`-basis has no real minimum-phase
/// realization (`W^2 + B2 < -tol`), so callers fall back symmetrically to RBJ.
#[inline]
fn solve_b_from_phi_basis(big_b0: f64, big_b1: f64, big_b2: f64) -> Option<(f64, f64, f64)> {
    if !(big_b0.is_finite() && big_b1.is_finite() && big_b2.is_finite()) {
        return None;
    }
    if big_b0 < 0.0 || big_b1 < 0.0 {
        return None;
    }
    let r0 = big_b0.sqrt();
    let r1 = big_b1.sqrt();
    let w = 0.5 * (r0 + r1);
    let b1 = 0.5 * (r0 - r1);
    let w_sq = w * w;
    let disc = w_sq + big_b2;
    if disc < -VICANEK_DISC_TOL * w_sq.max(1.0e-30) {
        return None;
    }
    let sdisc = disc.max(0.0).sqrt();
    let b0 = 0.5 * (w + sdisc);
    let b2 = 0.5 * (w - sdisc);
    Some((b0, b1, b2))
}

/// Invert a normalized digital biquad `(b0, b1, b2) / (1 + a1 z^-1 + a2 z^-2)`
/// into its exact reciprocal `(1/b0, a1/b0, a2/b0) / (1 + (b1/b0) z^-1 + (b2/b0) z^-2)`.
#[inline]
fn invert_biquad(b0: f64, b1: f64, b2: f64, a1: f64, a2: f64) -> Option<(f64, f64, f64, f64, f64)> {
    if !b0.is_finite() || b0.abs() <= f64::MIN_POSITIVE {
        return None;
    }
    let inv_b0 = 1.0 / b0;
    if !inv_b0.is_finite() {
        return None;
    }
    Some((inv_b0, a1 * inv_b0, a2 * inv_b0, b1 * inv_b0, b2 * inv_b0))
}

/// Map strictly stable normalized digital poles `(a1, a2)` to unity-gain
/// Cytomic SVF parameters `(g, k, m0 = 1, m1 = 0, m2 = 0)` so ramping gain
/// across 0 dB starts from the exact continuous pole geometry.
#[inline]
fn poles_to_unity_svf(a1: f64, a2: f64) -> Option<SvfParams> {
    if !(a1.is_finite() && a2.is_finite()) {
        return None;
    }
    let s_plus = 1.0 + a1 + a2;
    let s_minus = 1.0 - a1 + a2;
    let one_minus_a2 = 1.0 - a2;
    if !(s_plus > 0.0 && s_minus > 0.0 && one_minus_a2 > 0.0) {
        return None;
    }
    let g = (s_plus / s_minus).sqrt();
    let denom_prod = (s_plus * s_minus).sqrt();
    if !(denom_prod > 0.0 && denom_prod.is_finite()) {
        return None;
    }
    let k = 2.0 * one_minus_a2 / denom_prod;
    if g.is_finite() && g > 0.0 && k.is_finite() && k > 0.0 {
        Some(SvfParams {
            g,
            k,
            m0: 1.0,
            m1: 0.0,
            m2: 0.0,
        })
    } else {
        None
    }
}

/// Exact algebraic mapping from a strictly stable normalized digital biquad
/// `(b0 + b1 z^-1 + b2 z^-2) / (1 + a1 z^-1 + a2 z^-2)` to passive Cytomic
/// ZDF SVF parameters `(g, k, m0, m1, m2)`.
#[inline]
pub(crate) fn biquad_to_svf(b0: f64, b1: f64, b2: f64, a1: f64, a2: f64) -> Option<SvfParams> {
    if !(b0.is_finite() && b1.is_finite() && b2.is_finite() && a1.is_finite() && a2.is_finite()) {
        return None;
    }
    let s_plus = 1.0 + a1 + a2;
    let s_minus = 1.0 - a1 + a2;
    let one_minus_a2 = 1.0 - a2;
    if !(s_plus > 0.0 && s_minus > 0.0 && one_minus_a2 > 0.0) {
        return None;
    }
    let g = (s_plus / s_minus).sqrt();
    let denom_prod = (s_plus * s_minus).sqrt();
    if !(denom_prod > 0.0 && denom_prod.is_finite()) {
        return None;
    }
    let k = 2.0 * one_minus_a2 / denom_prod;
    let m0 = (b0 - b1 + b2) / s_minus;
    let h_dc = (b0 + b1 + b2) / s_plus;
    let m2 = h_dc - m0;
    let m1 = 2.0 * (b0 - b2) / denom_prod - m0 * k;
    if g.is_finite()
        && g > 0.0
        && k.is_finite()
        && k > 0.0
        && m0.is_finite()
        && m1.is_finite()
        && m2.is_finite()
    {
        Some(SvfParams { g, k, m0, m1, m2 })
    } else {
        None
    }
}

/// Compute normalized Vicanek (2016) Nyquist-matched biquad coefficients
/// `(b0, b1, b2, a1, a2)` with `a0 = 1.0`.
///
/// Returns `None` when the design falls outside the valid Vicanek/SVF domain
/// (`phi2 < 1e-10`, negative discriminant, or non-finite/unstable SVF mapping).
pub(crate) fn vicanek_biquad_coeffs(
    filter_type: BiquadType,
    frequency: f64,
    gain_db: f64,
    q: f64,
    sample_rate: f64,
) -> Option<(f64, f64, f64, f64, f64)> {
    let q = q.max(MIN_SVF_Q);
    let w0 = 2.0 * PI * frequency / sample_rate;
    let f0 = 2.0 * frequency / sample_rate;
    let f0_sq = f0 * f0;
    let sh = (0.5 * w0).sin();
    let phi1 = sh * sh;
    let phi0 = 1.0 - phi1;
    let phi2 = 4.0 * phi0 * phi1;
    if !phi2.is_finite() || phi2 < VICANEK_PHI2_MIN {
        return None;
    }

    let (b0, b1, b2, a1, a2) = match filter_type {
        BiquadType::Peaking => {
            if gain_db.abs() < UNITY_GAIN_EPS_DB {
                return Some((1.0, 0.0, 0.0, 0.0, 0.0));
            }
            let g_lin = 10.0_f64.powf(gain_db.abs() / 20.0);
            let a = g_lin.sqrt();
            let (a1, a2, s_plus) = vicanek_poles(w0, a * q);
            let big_a0 = s_plus * s_plus;
            let big_a1 = (1.0 - a1 + a2).powi(2);
            let one_minus_f0_sq = 1.0 - f0_sq;
            let term_sq = one_minus_f0_sq * one_minus_f0_sq;
            let num_term = a * f0 / q;
            let den_term = f0 / (a * q);
            let h_nyq_sq = (term_sq + num_term * num_term) / (term_sq + den_term * den_term);
            let g_sq = g_lin * g_lin;
            let big_b0 = big_a0;
            let big_b1 = big_a1 * h_nyq_sq;
            let denom_at_w0 = vicanek_denom_sq_at(a2, s_plus, w0);
            let big_b2 = (g_sq * denom_at_w0 - big_b0 * phi0 - big_b1 * phi1) / phi2;
            let (b0, b1, b2) = solve_b_from_phi_basis(big_b0, big_b1, big_b2)?;
            if gain_db < 0.0 {
                invert_biquad(b0, b1, b2, a1, a2)?
            } else {
                (b0, b1, b2, a1, a2)
            }
        }
        BiquadType::LowShelf => {
            if gain_db.abs() < UNITY_GAIN_EPS_DB {
                return Some((1.0, 0.0, 0.0, 0.0, 0.0));
            }
            let a = 10.0_f64.powf(gain_db.abs() / 40.0);
            let sa = a.sqrt();
            let (a1, a2, s_plus) = vicanek_poles(w0 / sa, q);
            let big_a0 = s_plus * s_plus;
            let big_a1 = (1.0 - a1 + a2).powi(2);
            let a_sq = a * a;
            let cross = sa * f0 / q;
            let cross_sq = cross * cross;
            let num_real = a * f0_sq - 1.0;
            let den_real = f0_sq - a;
            let h_nyq_sq =
                a_sq * (num_real * num_real + cross_sq) / (den_real * den_real + cross_sq);
            let big_b0 = a_sq * a_sq * big_a0;
            let big_b1 = h_nyq_sq * big_a1;
            // Anchor the 3rd constraint at wm = min(w0, pi/2) so non-zero slope at
            // w0 -> pi cannot blow up B2 / phi2 into a resonant midband peak.
            let wm = w0.min(0.5 * PI);
            let u_sq = (wm / w0).powi(2);
            let num_m = (a - u_sq).powi(2) + (a / (q * q)) * u_sq;
            let den_m = (1.0 - a * u_sq).powi(2) + (a / (q * q)) * u_sq;
            let h_m_sq = a_sq * (num_m / den_m);
            let shm = (0.5 * wm).sin();
            let phi1_m = shm * shm;
            let phi0_m = 1.0 - phi1_m;
            let phi2_m = 4.0 * phi0_m * phi1_m;
            let denom_at_wm = vicanek_denom_sq_at(a2, s_plus, wm);
            let big_b2 = (h_m_sq * denom_at_wm - big_b0 * phi0_m - big_b1 * phi1_m) / phi2_m;
            let (b0, b1, b2) = solve_b_from_phi_basis(big_b0, big_b1, big_b2)?;
            if gain_db < 0.0 {
                invert_biquad(b0, b1, b2, a1, a2)?
            } else {
                (b0, b1, b2, a1, a2)
            }
        }
        BiquadType::HighShelf => {
            if gain_db.abs() < UNITY_GAIN_EPS_DB {
                return Some((1.0, 0.0, 0.0, 0.0, 0.0));
            }
            // Cut-first duality keeps pole frequency w0 / sqrt(a) strictly below Nyquist.
            let a = 10.0_f64.powf(gain_db.abs() / 40.0);
            let sa = a.sqrt();
            let (a1, a2, s_plus) = vicanek_poles(w0 / sa, q);
            let big_a0 = s_plus * s_plus;
            let big_a1 = (1.0 - a1 + a2).powi(2);
            let inv_a_sq = 1.0 / (a * a);
            let cross = sa * f0 / q;
            let cross_sq = cross * cross;
            let num_real = a * f0_sq - 1.0;
            let den_real = f0_sq - a;
            let h_nyq_sq =
                inv_a_sq * (num_real * num_real + cross_sq) / (den_real * den_real + cross_sq);
            let big_b0 = big_a0;
            let big_b1 = h_nyq_sq * big_a1;
            // Anchor the 3rd constraint at wm = min(w0, pi/2) to match LowShelf duality
            // and prevent midband blowup as w0 -> pi.
            let wm = w0.min(0.5 * PI);
            let u_sq = (wm / w0).powi(2);
            let num_m = (a - u_sq).powi(2) + (a / (q * q)) * u_sq;
            let den_m = (1.0 - a * u_sq).powi(2) + (a / (q * q)) * u_sq;
            let h_m_sq = inv_a_sq * (num_m / den_m);
            let shm = (0.5 * wm).sin();
            let phi1_m = shm * shm;
            let phi0_m = 1.0 - phi1_m;
            let phi2_m = 4.0 * phi0_m * phi1_m;
            let denom_at_wm = vicanek_denom_sq_at(a2, s_plus, wm);
            let big_b2 = (h_m_sq * denom_at_wm - big_b0 * phi0_m - big_b1 * phi1_m) / phi2_m;
            let (b0, b1, b2) = solve_b_from_phi_basis(big_b0, big_b1, big_b2)?;
            if gain_db > 0.0 {
                invert_biquad(b0, b1, b2, a1, a2)?
            } else {
                (b0, b1, b2, a1, a2)
            }
        }
        BiquadType::LowPass => {
            // Vicanek (2016) Section 4.1: 1st-order numerator (b2 = 0) matching
            // exact unity at DC and exact |H(w0)| = Q without near-Nyquist passband boost.
            let (a1, a2, s_plus) = vicanek_poles(w0, q);
            let big_a0 = s_plus * s_plus;
            let denom_at_w0 = vicanek_denom_sq_at(a2, s_plus, w0);
            let r1_sq = (q * q * denom_at_w0 - big_a0 * phi0) / phi1;
            if !r1_sq.is_finite() || r1_sq < -VICANEK_DISC_TOL * big_a0.max(1.0e-30) {
                return None;
            }
            let r0 = s_plus;
            let r1 = r1_sq.max(0.0).sqrt();
            let b0 = 0.5 * (r0 + r1);
            let b1 = 0.5 * (r0 - r1);
            (b0, b1, 0.0, a1, a2)
        }
        BiquadType::HighPass => {
            let (a1, a2, s_plus) = vicanek_poles(w0, q);
            let denom_at_w0 = vicanek_denom_sq_at(a2, s_plus, w0);
            let b0 = denom_at_w0.sqrt() * q / (4.0 * phi1);
            (b0, -2.0 * b0, b0, a1, a2)
        }
        BiquadType::BandPass => {
            let (a1, a2, s_plus) = vicanek_poles(w0, q);
            let big_a1 = (1.0 - a1 + a2).powi(2);
            let one_minus_f0_sq = 1.0 - f0_sq;
            let f0_over_q = f0 / q;
            let f0_over_q_sq = f0_over_q * f0_over_q;
            let h_nyq_sq = f0_over_q_sq / (one_minus_f0_sq * one_minus_f0_sq + f0_over_q_sq);
            let big_b0 = 0.0;
            let big_b1 = big_a1 * h_nyq_sq;
            let denom_at_w0 = vicanek_denom_sq_at(a2, s_plus, w0);
            let big_b2 = (denom_at_w0 - big_b1 * phi1) / phi2;
            let (b0, b1, b2) = solve_b_from_phi_basis(big_b0, big_b1, big_b2)?;
            (b0, b1, b2, a1, a2)
        }
        BiquadType::Notch => {
            let (a1, a2, s_plus) = vicanek_poles(w0, q);
            let g_scale = s_plus / (4.0 * phi1);
            (g_scale, -2.0 * w0.cos() * g_scale, g_scale, a1, a2)
        }
        BiquadType::Bypass => (1.0, 0.0, 0.0, 0.0, 0.0),
    };

    biquad_to_svf(b0, b1, b2, a1, a2)?;
    Some((b0, b1, b2, a1, a2))
}

impl SvfParams {
    const BYPASS: Self = Self {
        g: 0.0,
        k: 1.0,
        m0: 1.0,
        m1: 0.0,
        m2: 0.0,
    };

    #[inline]
    fn to_coeffs(self) -> SvfCoeffs {
        let g = self.g.max(0.0);
        let k = self.k.max(0.0);
        let a1 = 1.0 / (1.0 + g * (g + k));
        let a2 = g * a1;
        let a3 = g * a2;
        SvfCoeffs {
            a1,
            a2,
            a3,
            m0: self.m0,
            m1: self.m1,
            m2: self.m2,
        }
    }

    fn compute_rbj(
        filter_type: BiquadType,
        frequency: f64,
        gain_db: f64,
        q: f64,
        sample_rate: f64,
    ) -> Self {
        if filter_type == BiquadType::Bypass {
            return Self::BYPASS;
        }
        let g0 = (PI * frequency / sample_rate).tan();
        let k0 = 1.0 / q.max(MIN_SVF_Q);
        let a = 10.0_f64.powf(gain_db / 40.0);

        match filter_type {
            BiquadType::Peaking => {
                let k = k0 / a;
                Self {
                    g: g0,
                    k,
                    m0: 1.0,
                    m1: k * (a * a - 1.0),
                    m2: 0.0,
                }
            }
            BiquadType::LowShelf => Self {
                g: g0 / a.sqrt(),
                k: k0,
                m0: 1.0,
                m1: k0 * (a - 1.0),
                m2: a * a - 1.0,
            },
            BiquadType::HighShelf => Self {
                g: g0 * a.sqrt(),
                k: k0,
                m0: a * a,
                m1: k0 * (1.0 - a) * a,
                m2: 1.0 - a * a,
            },
            BiquadType::LowPass => Self {
                g: g0,
                k: k0,
                m0: 0.0,
                m1: 0.0,
                m2: 1.0,
            },
            BiquadType::HighPass => Self {
                g: g0,
                k: k0,
                m0: 1.0,
                m1: -k0,
                m2: -1.0,
            },
            BiquadType::BandPass => Self {
                g: g0,
                k: k0,
                m0: 0.0,
                m1: k0,
                m2: 0.0,
            },
            BiquadType::Notch => Self {
                g: g0,
                k: k0,
                m0: 1.0,
                m1: -k0,
                m2: 0.0,
            },
            BiquadType::Bypass => Self::BYPASS,
        }
    }

    fn compute_vicanek(
        filter_type: BiquadType,
        frequency: f64,
        gain_db: f64,
        q: f64,
        sample_rate: f64,
    ) -> Option<Self> {
        let q = q.max(MIN_SVF_Q);
        let w0 = 2.0 * PI * frequency / sample_rate;
        let sh = (0.5 * w0).sin();
        let phi1 = sh * sh;
        let phi0 = 1.0 - phi1;
        let phi2 = 4.0 * phi0 * phi1;
        if !phi2.is_finite() || phi2 < VICANEK_PHI2_MIN {
            return None;
        }
        if matches!(
            filter_type,
            BiquadType::Peaking | BiquadType::LowShelf | BiquadType::HighShelf
        ) && gain_db.abs() < UNITY_GAIN_EPS_DB
        {
            let (a1, a2, _) = vicanek_poles(w0, q);
            return poles_to_unity_svf(a1, a2);
        }
        if filter_type == BiquadType::Bypass {
            return Some(Self::BYPASS);
        }
        let (b0, b1, b2, a1, a2) =
            vicanek_biquad_coeffs(filter_type, frequency, gain_db, q, sample_rate)?;
        biquad_to_svf(b0, b1, b2, a1, a2)
    }

    pub(crate) fn compute(
        filter_type: BiquadType,
        frequency: f64,
        gain_db: f64,
        q: f64,
        sample_rate: f64,
    ) -> Self {
        if filter_type == BiquadType::Bypass {
            return Self::BYPASS;
        }
        Self::compute_vicanek(filter_type, frequency, gain_db, q, sample_rate)
            .unwrap_or_else(|| Self::compute_rbj(filter_type, frequency, gain_db, q, sample_rate))
    }

    /// Compute SVF parameters after applying the exact same sample-rate and
    /// parameter sanitization as `SvfSection::new`.
    pub(crate) fn compute_sanitized(
        filter_type: BiquadType,
        frequency: f64,
        gain_db: f64,
        q: f64,
        sample_rate: f64,
    ) -> Self {
        let sample_rate = sanitized_sample_rate(sample_rate);
        let (frequency, gain_db, q) =
            sanitized_parameters(sample_rate, frequency, gain_db, q, (1_000.0, 0.0, 1.0));
        Self::compute(filter_type, frequency, gain_db, q, sample_rate)
    }

    /// Precompute frequency-independent scalars for repeated response evaluation.
    #[inline]
    pub(crate) fn eval_constants(self) -> SvfEvalConstants {
        SvfEvalConstants::from_params(self)
    }

    /// Evaluate squared magnitude response `|H(jw)|^2` clamped to `>= 1e-20`
    /// using precomputed `freq_kind` (`0` = interior, `1` = DC `<= 0`,
    /// `2` = Nyquist `>= fs/2`), `w_tan = tan(pi*f/fs)`, and `w2 = w_tan * w_tan`.
    #[inline]
    pub(crate) fn magnitude_response_pow_precomputed(
        self,
        filter_type: BiquadType,
        freq_kind: u8,
        w_tan: f64,
        w2: f64,
    ) -> f64 {
        if filter_type == BiquadType::Bypass {
            return 1.0;
        }
        self.eval_constants().eval_pow(freq_kind, w_tan, w2)
    }

    /// Evaluate magnitude response in dB using precomputed `freq_kind`
    /// (`0` = interior, `1` = DC `<= 0`, `2` = Nyquist `>= fs/2`),
    /// `w_tan = tan(pi*f/fs)`, and `w2 = w_tan * w_tan`.
    /// Avoids repeated `tan()` and `sqrt()` across bands.
    #[inline]
    pub(crate) fn magnitude_response_db_precomputed(
        self,
        filter_type: BiquadType,
        freq_kind: u8,
        w_tan: f64,
        w2: f64,
    ) -> f64 {
        if filter_type == BiquadType::Bypass {
            return 0.0;
        }
        10.0 * self
            .magnitude_response_pow_precomputed(filter_type, freq_kind, w_tan, w2)
            .log10()
    }

    /// Exact closed-form magnitude response (dB) at `frequency_hz`.
    pub(crate) fn magnitude_response_db(
        self,
        filter_type: BiquadType,
        frequency_hz: f64,
        sample_rate: f64,
    ) -> f64 {
        if filter_type == BiquadType::Bypass {
            return 0.0;
        }
        let mag = if frequency_hz <= 0.0 {
            (self.m0 + self.m2).abs()
        } else if frequency_hz >= 0.5 * sample_rate {
            self.m0.abs()
        } else {
            let w = (PI * frequency_hz / sample_rate).tan();
            let g2 = self.g * self.g;
            let w2 = w * w;
            let denom_re = g2 - w2;
            let denom_im = self.k * self.g * w;
            let num_re = self.m0 * denom_re + self.m2 * g2;
            let num_im = (self.m0 * self.k + self.m1) * self.g * w;
            let num_pow = num_re * num_re + num_im * num_im;
            let denom_pow = denom_re * denom_re + denom_im * denom_im;
            (num_pow / denom_pow.max(f64::MIN_POSITIVE)).sqrt()
        };
        20.0 * mag.max(1.0e-10).log10()
    }
}

/// Second-order Cytomic ZDF State Variable Filter section.
#[derive(Clone, Debug)]
pub struct SvfSection {
    active_type: BiquadType,
    active_params: SvfParams,
    active_coeffs: SvfCoeffs,
    ic1eq: f64,
    ic2eq: f64,

    // Smooth single-state parameter ramp for continuous gain/freq/Q edits
    // and dynamic EQ modulation.
    ramp_remaining: usize,
    ramp_target: SvfParams,
    ramp_target_coeffs: SvfCoeffs,
    ramp_step_g: f64,
    ramp_step_k: f64,
    ramp_step_m0: f64,
    ramp_step_m1: f64,
    ramp_step_m2: f64,

    // Parallel-state crossfade used only when `filter_type` changes discretely.
    pending_type: BiquadType,
    pending_params: SvfParams,
    pending_coeffs: SvfCoeffs,
    pending_ic1eq: f64,
    pending_ic2eq: f64,
    crossfade_total: usize,
    crossfade_remaining: usize,
    retarget_queued: bool,

    // Target parameters
    filter_type: BiquadType,
    frequency: f64,
    gain_db: f64,
    q: f64,
    sample_rate: f64,
}

impl SvfSection {
    pub fn new(
        filter_type: BiquadType,
        frequency: f64,
        gain_db: f64,
        q: f64,
        sample_rate: f64,
    ) -> Self {
        let sample_rate = sanitized_sample_rate(sample_rate);
        let (frequency, gain_db, q) =
            sanitized_parameters(sample_rate, frequency, gain_db, q, (1_000.0, 0.0, 1.0));
        let params = SvfParams::compute(filter_type, frequency, gain_db, q, sample_rate);
        let coeffs = params.to_coeffs();
        Self {
            active_type: filter_type,
            active_params: params,
            active_coeffs: coeffs,
            ic1eq: 0.0,
            ic2eq: 0.0,
            ramp_remaining: 0,
            ramp_target: params,
            ramp_target_coeffs: coeffs,
            ramp_step_g: 0.0,
            ramp_step_k: 0.0,
            ramp_step_m0: 0.0,
            ramp_step_m1: 0.0,
            ramp_step_m2: 0.0,
            pending_type: filter_type,
            pending_params: params,
            pending_coeffs: coeffs,
            pending_ic1eq: 0.0,
            pending_ic2eq: 0.0,
            crossfade_total: 0,
            crossfade_remaining: 0,
            retarget_queued: false,
            filter_type,
            frequency,
            gain_db,
            q,
            sample_rate,
        }
    }

    fn sanitized(&self, frequency: f64, gain_db: f64, q: f64) -> (f64, f64, f64) {
        sanitized_parameters(
            self.sample_rate,
            frequency,
            gain_db,
            q,
            (self.frequency, self.gain_db, self.q),
        )
    }

    fn target_params(&self) -> SvfParams {
        SvfParams::compute(
            self.filter_type,
            self.frequency,
            self.gain_db,
            self.q,
            self.sample_rate,
        )
    }

    fn apply_immediate(&mut self, filter_type: BiquadType, params: SvfParams) {
        let coeffs = params.to_coeffs();
        self.active_type = filter_type;
        self.active_params = params;
        self.active_coeffs = coeffs;
        self.ramp_remaining = 0;
        self.ramp_target = params;
        self.ramp_target_coeffs = coeffs;
        self.pending_type = filter_type;
        self.pending_params = params;
        self.pending_coeffs = coeffs;
        self.pending_ic1eq = 0.0;
        self.pending_ic2eq = 0.0;
        self.crossfade_total = 0;
        self.crossfade_remaining = 0;
        self.retarget_queued = false;
    }

    fn start_param_ramp(&mut self, target: SvfParams, ramp_samples: usize) {
        if ramp_samples <= 1 {
            let coeffs = target.to_coeffs();
            self.active_params = target;
            self.active_coeffs = coeffs;
            self.ramp_remaining = 0;
            self.ramp_target = target;
            self.ramp_target_coeffs = coeffs;
            return;
        }
        let inv = 1.0 / ramp_samples as f64;
        self.ramp_target = target;
        self.ramp_target_coeffs = target.to_coeffs();
        self.ramp_step_g = (target.g - self.active_params.g) * inv;
        self.ramp_step_k = (target.k - self.active_params.k) * inv;
        self.ramp_step_m0 = (target.m0 - self.active_params.m0) * inv;
        self.ramp_step_m1 = (target.m1 - self.active_params.m1) * inv;
        self.ramp_step_m2 = (target.m2 - self.active_params.m2) * inv;
        self.ramp_remaining = ramp_samples;
    }

    fn schedule_type_crossfade(&mut self) {
        let target = self.target_params();
        if self.crossfade_remaining != 0 && self.crossfade_remaining != self.crossfade_total {
            self.retarget_queued = true;
            return;
        }
        let fade_samples = coefficient_crossfade_samples(self.sample_rate);
        self.pending_type = self.filter_type;
        self.pending_params = target;
        self.pending_coeffs = target.to_coeffs();
        self.pending_ic1eq = 0.0;
        self.pending_ic2eq = 0.0;
        self.crossfade_total = fade_samples;
        self.crossfade_remaining = fade_samples;
    }

    fn promote_pending(&mut self) {
        self.active_type = self.pending_type;
        self.active_params = self.pending_params;
        self.active_coeffs = self.pending_coeffs;
        self.ic1eq = self.pending_ic1eq;
        self.ic2eq = self.pending_ic2eq;
        self.ramp_remaining = 0;
        self.crossfade_total = 0;
        self.crossfade_remaining = 0;
    }

    #[inline]
    fn tick(
        input: f64,
        filter_type: BiquadType,
        c: SvfCoeffs,
        ic1eq: &mut f64,
        ic2eq: &mut f64,
    ) -> f64 {
        if filter_type == BiquadType::Bypass {
            return input;
        }
        let v3 = input - *ic2eq;
        let v1 = c.a1 * *ic1eq + c.a2 * v3;
        let v2 = *ic2eq + c.a2 * *ic1eq + c.a3 * v3;
        let next_ic1 = 2.0 * v1 - *ic1eq;
        let next_ic2 = 2.0 * v2 - *ic2eq;
        *ic1eq = if next_ic1.abs() < SVF_STATE_DENORMAL_FLOOR {
            0.0
        } else {
            next_ic1
        };
        *ic2eq = if next_ic2.abs() < SVF_STATE_DENORMAL_FLOOR {
            0.0
        } else {
            next_ic2
        };
        c.m0 * input + c.m1 * v1 + c.m2 * v2
    }

    /// Process a single audio sample.
    #[inline]
    pub fn process_sample(&mut self, input: f32) -> f32 {
        if self.ramp_remaining > 0 {
            self.ramp_remaining -= 1;
            if self.ramp_remaining == 0 {
                self.active_params = self.ramp_target;
                self.active_coeffs = self.ramp_target_coeffs;
            } else {
                self.active_params.g += self.ramp_step_g;
                self.active_params.k += self.ramp_step_k;
                self.active_params.m0 += self.ramp_step_m0;
                self.active_params.m1 += self.ramp_step_m1;
                self.active_params.m2 += self.ramp_step_m2;
                self.active_coeffs = self.active_params.to_coeffs();
            }
        }

        let input_f64 = f64::from(input);
        let active_output = Self::tick(
            input_f64,
            self.active_type,
            self.active_coeffs,
            &mut self.ic1eq,
            &mut self.ic2eq,
        );

        if self.crossfade_remaining == 0 {
            return active_output as f32;
        }

        let pending_output = Self::tick(
            input_f64,
            self.pending_type,
            self.pending_coeffs,
            &mut self.pending_ic1eq,
            &mut self.pending_ic2eq,
        );
        let fade_pos = self.crossfade_total - self.crossfade_remaining + 1;
        let fade = fade_pos as f64 / self.crossfade_total as f64;
        let output = active_output * (1.0 - fade) + pending_output * fade;
        self.crossfade_remaining -= 1;
        if self.crossfade_remaining == 0 {
            self.promote_pending();
            if self.retarget_queued {
                self.retarget_queued = false;
                let target = self.target_params();
                if self.filter_type == self.active_type {
                    let ramp_samples = coefficient_crossfade_samples(self.sample_rate);
                    self.start_param_ramp(target, ramp_samples);
                } else {
                    self.schedule_type_crossfade();
                }
            }
        }
        output as f32
    }

    /// Process a block of samples in-place.
    pub fn process_block_inplace(&mut self, buffer: &mut [f32]) {
        if self.crossfade_remaining == 0 && self.ramp_remaining == 0 {
            if self.active_type == BiquadType::Bypass
                || (matches!(
                    self.active_type,
                    BiquadType::Peaking | BiquadType::LowShelf | BiquadType::HighShelf
                ) && self.active_coeffs.m0 == 1.0
                    && self.active_coeffs.m1 == 0.0
                    && self.active_coeffs.m2 == 0.0)
            {
                return;
            }
            let c = self.active_coeffs;
            let a1 = c.a1;
            let a2 = c.a2;
            let a3 = c.a3;
            let m0 = c.m0;
            let m1 = c.m1;
            let m2 = c.m2;
            let mut ic1eq = self.ic1eq;
            let mut ic2eq = self.ic2eq;
            for sample in buffer.iter_mut() {
                let input = f64::from(*sample);
                let v3 = input - ic2eq;
                let v1 = a1 * ic1eq + a2 * v3;
                let v2 = ic2eq + a2 * ic1eq + a3 * v3;
                let next_ic1 = 2.0 * v1 - ic1eq;
                let next_ic2 = 2.0 * v2 - ic2eq;
                ic1eq = if next_ic1.abs() < SVF_STATE_DENORMAL_FLOOR {
                    0.0
                } else {
                    next_ic1
                };
                ic2eq = if next_ic2.abs() < SVF_STATE_DENORMAL_FLOOR {
                    0.0
                } else {
                    next_ic2
                };
                *sample = (m0 * input + m1 * v1 + m2 * v2) as f32;
            }
            self.ic1eq = ic1eq;
            self.ic2eq = ic2eq;
            return;
        }
        for sample in buffer.iter_mut() {
            *sample = self.process_sample(*sample);
        }
    }

    /// Smoothly ramp gain via passive SVF parameter interpolation over at least
    /// `ramp_samples` samples.
    ///
    /// Never shortens an already-running static frequency/Q/gain ramp, and
    /// never hard-steps a pending section mid-crossfade.
    pub fn ramp_gain_db_over(&mut self, gain_db: f64, ramp_samples: usize) {
        self.gain_db = self.sanitized(self.frequency, gain_db, self.q).1;
        let target = self.target_params();
        if self.crossfade_remaining > 0 {
            if self.crossfade_remaining == self.crossfade_total && !self.retarget_queued {
                self.pending_params = target;
                self.pending_coeffs = target.to_coeffs();
            } else {
                self.retarget_queued = true;
            }
            return;
        }
        let effective_samples = ramp_samples.max(self.ramp_remaining);
        self.start_param_ramp(target, effective_samples);
    }

    /// Set every filter parameter in one click-safe update.
    ///
    /// Continuous edits (same `filter_type`) ramp SVF parameters smoothly inside
    /// the existing energy-preserving integrator state; discrete `filter_type`
    /// changes crossfade cleanly into a fresh parallel section.
    pub fn set_parameters(
        &mut self,
        filter_type: BiquadType,
        frequency: f64,
        gain_db: f64,
        q: f64,
    ) {
        let (frequency, gain_db, q) = self.sanitized(frequency, gain_db, q);
        if self.filter_type == BiquadType::Bypass
            && filter_type == BiquadType::Bypass
            && self.active_type == BiquadType::Bypass
            && self.crossfade_remaining == 0
        {
            self.frequency = frequency;
            self.gain_db = gain_db;
            self.q = q;
            return;
        }
        let unchanged = self.filter_type == filter_type
            && (self.frequency - frequency).abs() <= PARAM_EPS
            && (self.gain_db - gain_db).abs() <= PARAM_EPS
            && (self.q - q).abs() <= PARAM_EPS;
        if unchanged {
            return;
        }

        let same_type = self.filter_type == filter_type && self.active_type == filter_type;
        self.filter_type = filter_type;
        self.frequency = frequency;
        self.gain_db = gain_db;
        self.q = q;

        if same_type && self.crossfade_remaining == 0 {
            let target = self.target_params();
            let ramp_samples = coefficient_crossfade_samples(self.sample_rate);
            self.start_param_ramp(target, ramp_samples);
        } else {
            self.schedule_type_crossfade();
        }
    }

    /// Set every parameter immediately without any ramp or crossfade.
    pub fn set_parameters_immediate(
        &mut self,
        filter_type: BiquadType,
        frequency: f64,
        gain_db: f64,
        q: f64,
    ) {
        let (frequency, gain_db, q) = self.sanitized(frequency, gain_db, q);
        self.filter_type = filter_type;
        self.frequency = frequency;
        self.gain_db = gain_db;
        self.q = q;
        let params = self.target_params();
        self.apply_immediate(filter_type, params);
    }

    /// Zero all integrator state variables.
    pub fn clear_state(&mut self) {
        self.ic1eq = 0.0;
        self.ic2eq = 0.0;
        self.pending_ic1eq = 0.0;
        self.pending_ic2eq = 0.0;
    }

    /// Commit configured target parameters immediately and clear integrator state.
    pub fn reset(&mut self) {
        let params = self.target_params();
        self.apply_immediate(self.filter_type, params);
        self.clear_state();
    }

    /// Whether a discrete type-change crossfade is in progress.
    pub fn is_crossfading(&self) -> bool {
        self.crossfade_remaining != 0
    }

    /// Exact steady-state active magnitude response (dB) at `frequency_hz`.
    pub fn magnitude_response_db(&self, frequency_hz: f64) -> f64 {
        self.active_params
            .magnitude_response_db(self.active_type, frequency_hz, self.sample_rate)
    }

    /// Exact steady-state target magnitude response (dB) at `frequency_hz`.
    pub fn target_magnitude_response_db(&self, frequency_hz: f64) -> f64 {
        self.target_params()
            .magnitude_response_db(self.filter_type, frequency_hz, self.sample_rate)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dsp::biquad::Biquad;

    /// Continuous-time analog prototype magnitude response `20 * log10(|H_a(j * w)|)`.
    fn analog_prototype_mag_db(
        filter_type: BiquadType,
        fc: f64,
        gain_db: f64,
        q: f64,
        freq_hz: f64,
    ) -> f64 {
        let u = freq_hz / fc;
        let u2 = u * u;
        let a = 10.0_f64.powf(gain_db / 40.0);
        let mag_sq = match filter_type {
            BiquadType::Peaking => {
                let re = 1.0 - u2;
                let num_im = a * u / q;
                let den_im = u / (a * q);
                (re * re + num_im * num_im) / (re * re + den_im * den_im)
            }
            BiquadType::LowShelf => {
                let num_re = a - u2;
                let den_re = 1.0 - a * u2;
                let im = a.sqrt() * u / q;
                a * a * (num_re * num_re + im * im) / (den_re * den_re + im * im)
            }
            BiquadType::HighShelf => {
                let num_re = 1.0 - a * u2;
                let den_re = a - u2;
                let im = a.sqrt() * u / q;
                a * a * (num_re * num_re + im * im) / (den_re * den_re + im * im)
            }
            BiquadType::LowPass => {
                let re = 1.0 - u2;
                let im = u / q;
                1.0 / (re * re + im * im)
            }
            BiquadType::HighPass => {
                let re = 1.0 - u2;
                let im = u / q;
                (u2 * u2) / (re * re + im * im)
            }
            BiquadType::BandPass => {
                let re = 1.0 - u2;
                let im = u / q;
                (im * im) / (re * re + im * im)
            }
            BiquadType::Notch => {
                let re = 1.0 - u2;
                let im = u / q;
                (re * re) / (re * re + im * im)
            }
            BiquadType::Bypass => 1.0,
        };
        20.0 * mag_sq.max(0.0).sqrt().max(1.0e-10).log10()
    }

    #[test]
    fn svf_agrees_with_rbj_biquad_at_low_frequencies() {
        let sample_rate = 48_000.0;
        let types = [
            BiquadType::LowShelf,
            BiquadType::HighShelf,
            BiquadType::Peaking,
            BiquadType::Notch,
            BiquadType::BandPass,
            BiquadType::HighPass,
            BiquadType::LowPass,
            BiquadType::Bypass,
        ];
        let freqs = [80.0, 250.0, 500.0];
        let gains = [-12.0, -6.0, 0.0, 6.0, 12.0];
        let qs = [0.5, std::f64::consts::FRAC_1_SQRT_2, 1.4, 4.0];
        let probes = [20.0, 80.0, 250.0, 500.0, 1_000.0];

        for filter_type in types {
            for &fc in &freqs {
                for &gain in &gains {
                    for &q in &qs {
                        let bq = Biquad::new(filter_type, fc, gain, q, sample_rate);
                        let svf = SvfSection::new(filter_type, fc, gain, q, sample_rate);
                        for &probe in &probes {
                            let bq_db = bq.target_magnitude_response_db(probe);
                            let svf_db = svf.target_magnitude_response_db(probe);
                            assert!(
                                (bq_db - svf_db).abs() < 0.05,
                                "type={filter_type:?} fc={fc} gain={gain} q={q} probe={probe}: bq={bq_db} svf={svf_db}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn svf_vicanek_decramps_near_nyquist_against_analog_prototype() {
        let sample_rate = 48_000.0;
        let probes: Vec<f64> = (0..110)
            .map(|i| 20.0 * (22_000.0 / 20.0_f64).powf(i as f64 / 109.0))
            .collect();
        let cases = [
            (BiquadType::Peaking, 12_000.0, 9.0, 1.4),
            (BiquadType::Peaking, 16_000.0, -9.0, 2.0),
            (BiquadType::HighShelf, 12_000.0, 6.0, 0.707),
            (BiquadType::HighShelf, 16_000.0, -6.0, 0.8),
            (BiquadType::LowShelf, 12_000.0, 6.0, 0.707),
            (BiquadType::LowShelf, 16_000.0, -6.0, 0.8),
            (BiquadType::LowPass, 12_000.0, 0.0, 0.707),
            (BiquadType::LowPass, 16_000.0, 0.0, 0.707),
            (BiquadType::HighPass, 12_000.0, 0.0, 0.707),
            (BiquadType::HighPass, 16_000.0, 0.0, 0.707),
            (BiquadType::BandPass, 12_000.0, 0.0, 1.5),
            (BiquadType::BandPass, 16_000.0, 0.0, 1.5),
            (BiquadType::Notch, 12_000.0, 0.0, 2.0),
            (BiquadType::Notch, 16_000.0, 0.0, 2.0),
        ];

        for (filter_type, fc, gain, q) in cases {
            let bq = Biquad::new(filter_type, fc, gain, q, sample_rate);
            let svf = SvfSection::new(filter_type, fc, gain, q, sample_rate);
            let mut max_err_vicanek = 0.0_f64;
            let mut max_err_rbj = 0.0_f64;
            for &probe in &probes {
                // Skip the immediate singularity around the notch zero where dB diverges.
                if filter_type == BiquadType::Notch && (probe - fc).abs() < 0.05 * fc {
                    continue;
                }
                let analog_db = analog_prototype_mag_db(filter_type, fc, gain, q, probe);
                let svf_db = svf.target_magnitude_response_db(probe);
                let rbj_db = bq.target_magnitude_response_db(probe);
                max_err_vicanek = max_err_vicanek.max((svf_db - analog_db).abs());
                max_err_rbj = max_err_rbj.max((rbj_db - analog_db).abs());
            }
            assert!(
                max_err_vicanek < max_err_rbj * 0.5,
                "expected Vicanek to beat RBJ by >2x for {filter_type:?} fc={fc} gain={gain} q={q}: \
                 vicanek_err={max_err_vicanek:.4} dB vs rbj_err={max_err_rbj:.4} dB"
            );
            assert!(
                max_err_vicanek < 2.0,
                "unexpectedly large Vicanek analog error for {filter_type:?} fc={fc} gain={gain} q={q}: \
                 {max_err_vicanek:.4} dB (rbj={max_err_rbj:.4} dB)"
            );
        }
    }

    #[test]
    fn svf_vicanek_boost_cut_symmetry_is_exact() {
        let sample_rate = 48_000.0;
        let probes = [
            0.0, 20.0, 100.0, 500.0, 1_000.0, 4_000.0, 8_000.0, 12_000.0, 16_000.0, 20_000.0,
            23_500.0, 24_000.0,
        ];
        for filter_type in [
            BiquadType::Peaking,
            BiquadType::LowShelf,
            BiquadType::HighShelf,
        ] {
            for &fc in &[80.0, 1_000.0, 8_000.0, 12_000.0, 16_000.0, 20_000.0] {
                for &gain in &[3.0, 6.0, 12.0, 18.0] {
                    for &q in &[0.5, std::f64::consts::FRAC_1_SQRT_2, 1.4, 4.0] {
                        let boost = SvfSection::new(filter_type, fc, gain, q, sample_rate);
                        let cut = SvfSection::new(filter_type, fc, -gain, q, sample_rate);
                        for &probe in &probes {
                            let sum_db = boost.target_magnitude_response_db(probe)
                                + cut.target_magnitude_response_db(probe);
                            assert!(
                                sum_db.abs() < 1.0e-9,
                                "boost/cut asymmetry for {filter_type:?} fc={fc} gain={gain} q={q} probe={probe}: sum={sum_db}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn svf_vicanek_exact_center_and_nyquist_gains() {
        let sample_rate = 48_000.0;
        let nyquist = 0.5 * sample_rate;
        let freqs = [80.0, 1_000.0, 8_000.0, 12_000.0, 16_000.0, 20_000.0];
        let qs = [0.5, std::f64::consts::FRAC_1_SQRT_2, 1.4, 4.0];

        for &fc in &freqs {
            for &q in &qs {
                for &gain in &[-12.0, -6.0, 6.0, 12.0] {
                    for filter_type in [
                        BiquadType::Peaking,
                        BiquadType::LowShelf,
                        BiquadType::HighShelf,
                    ] {
                        let svf = SvfSection::new(filter_type, fc, gain, q, sample_rate);
                        let anchor_hz = if filter_type == BiquadType::Peaking {
                            fc
                        } else {
                            fc.min(0.25 * sample_rate)
                        };
                        let expected_anchor =
                            analog_prototype_mag_db(filter_type, fc, gain, q, anchor_hz);
                        let measured_anchor = svf.target_magnitude_response_db(anchor_hz);
                        assert!(
                            (measured_anchor - expected_anchor).abs() < 1.0e-8,
                            "{filter_type:?} fc={fc} gain={gain} q={q}: @{anchor_hz}={measured_anchor} expected={expected_anchor}"
                        );
                        let expected_nyq =
                            analog_prototype_mag_db(filter_type, fc, gain, q, nyquist);
                        let measured_nyq = svf.target_magnitude_response_db(nyquist);
                        assert!(
                            (measured_nyq - expected_nyq).abs() < 1.0e-9,
                            "{filter_type:?} fc={fc} gain={gain} q={q}: @nyq={measured_nyq} expected={expected_nyq}"
                        );
                    }
                }

                // LowPass (Vicanek Section 4.1): exact @DC (0 dB), exact @fc (20*log10(Q)),
                // and finite decramped roll-off at Nyquist.
                let lp = SvfSection::new(BiquadType::LowPass, fc, 0.0, q, sample_rate);
                assert!(lp.target_magnitude_response_db(0.0).abs() < 1.0e-9);
                assert!((lp.target_magnitude_response_db(fc) - 20.0 * q.log10()).abs() < 1.0e-8);
                assert!(lp.target_magnitude_response_db(nyquist).is_finite());

                // BandPass: exact @fc (0 dB) and @Nyquist (analog)
                let bp = SvfSection::new(BiquadType::BandPass, fc, 0.0, q, sample_rate);
                assert!(bp.target_magnitude_response_db(fc).abs() < 1.0e-8);
                assert!(
                    (bp.target_magnitude_response_db(nyquist)
                        - analog_prototype_mag_db(BiquadType::BandPass, fc, 0.0, q, nyquist))
                    .abs()
                        < 1.0e-9
                );

                // HighPass: exact DC zero and exact @fc (20*log10(Q))
                let hp = SvfSection::new(BiquadType::HighPass, fc, 0.0, q, sample_rate);
                assert!(hp.target_magnitude_response_db(0.0) <= -199.0);
                assert!((hp.target_magnitude_response_db(fc) - 20.0 * q.log10()).abs() < 1.0e-8);

                // Notch: exact DC unity and exact @fc null
                let notch = SvfSection::new(BiquadType::Notch, fc, 0.0, q, sample_rate);
                assert!(notch.target_magnitude_response_db(0.0).abs() < 1.0e-9);
                assert!(notch.target_magnitude_response_db(fc) < -150.0);
            }
        }
    }

    #[test]
    fn svf_time_domain_sine_response_matches_analytical_across_all_types() {
        let sample_rate = 48_000.0;
        let cases = [
            (BiquadType::Peaking, 200.0, -6.0, 2.0, 200.0),
            (BiquadType::Peaking, 12_000.0, 9.0, 1.4, 12_000.0),
            (BiquadType::Peaking, 16_000.0, -6.0, 2.0, 16_000.0),
            (BiquadType::LowShelf, 120.0, 6.0, 0.707, 120.0),
            (BiquadType::HighShelf, 12_000.0, 6.0, 0.8, 16_000.0),
            (BiquadType::HighShelf, 16_000.0, -9.0, 0.8, 16_000.0),
            (BiquadType::HighPass, 12_000.0, 0.0, 0.707, 16_000.0),
            (BiquadType::LowPass, 12_000.0, 0.0, 0.707, 16_000.0),
            (BiquadType::Notch, 12_000.0, 0.0, 4.0, 8_000.0),
            (BiquadType::BandPass, 16_000.0, 0.0, 1.5, 16_000.0),
        ];

        for (filter_type, fc, gain, q, probe_hz) in cases {
            let mut svf = SvfSection::new(filter_type, fc, gain, q, sample_rate);
            let expected_db = svf.target_magnitude_response_db(probe_hz);
            let total = 16_384;
            let settle = 4_096;
            let mut in_sq = 0.0_f64;
            let mut out_sq = 0.0_f64;
            for i in 0..total {
                let x = (0.25 * (2.0 * PI * probe_hz * i as f64 / sample_rate).sin()) as f32;
                let y = svf.process_sample(x);
                if i >= settle {
                    in_sq += f64::from(x) * f64::from(x);
                    out_sq += f64::from(y) * f64::from(y);
                }
            }
            let measured_db = 10.0 * (out_sq / in_sq).log10();
            assert!(
                (measured_db - expected_db).abs() < 0.02,
                "time-domain mismatch for {filter_type:?} fc={fc} gain={gain} q={q} probe={probe_hz}: \
                 measured={measured_db:.4} dB vs expected={expected_db:.4} dB"
            );
        }
    }

    #[test]
    fn svf_zero_gain_preserves_unity_and_continuous_poles() {
        let sample_rate = 48_000.0;
        let probes = [0.0, 80.0, 1_000.0, 12_000.0, 20_000.0, 24_000.0];
        for filter_type in [
            BiquadType::Peaking,
            BiquadType::LowShelf,
            BiquadType::HighShelf,
        ] {
            for &fc in &[80.0, 1_000.0, 12_000.0, 16_000.0] {
                for &q in &[0.5, std::f64::consts::FRAC_1_SQRT_2, 2.0] {
                    let zero = SvfParams::compute(filter_type, fc, 0.0, q, sample_rate);
                    assert_eq!(zero.m0, 1.0);
                    assert_eq!(zero.m1, 0.0);
                    assert_eq!(zero.m2, 0.0);
                    assert!(zero.g > 0.0 && zero.k > 0.0);

                    let svf = SvfSection::new(filter_type, fc, 0.0, q, sample_rate);
                    for &probe in &probes {
                        assert_eq!(svf.target_magnitude_response_db(probe), 0.0);
                    }

                    // Crossing 0 dB must keep (g, k, m0, m1, m2) continuous (no jump from g=0).
                    let pos = SvfParams::compute(filter_type, fc, 1.0e-4, q, sample_rate);
                    let neg = SvfParams::compute(filter_type, fc, -1.0e-4, q, sample_rate);
                    for neighbor in [pos, neg] {
                        assert!(
                            (neighbor.g - zero.g).abs() < 1.0e-4 * (1.0 + zero.g),
                            "{filter_type:?} fc={fc} q={q}: g jump {} -> {}",
                            zero.g,
                            neighbor.g
                        );
                        assert!(
                            (neighbor.k - zero.k).abs() < 1.0e-4 * (1.0 + zero.k),
                            "{filter_type:?} fc={fc} q={q}: k jump {} -> {}",
                            zero.k,
                            neighbor.k
                        );
                        assert!((neighbor.m0 - zero.m0).abs() < 1.0e-4);
                        assert!((neighbor.m1 - zero.m1).abs() < 1.0e-3);
                        assert!((neighbor.m2 - zero.m2).abs() < 1.0e-4);
                    }
                }
            }
        }
    }

    #[test]
    fn svf_stays_stable_and_bounded_under_fast_high_q_modulation() {
        let sample_rate = 48_000.0;
        let mut svf = SvfSection::new(BiquadType::Peaking, 400.0, 0.0, 10.0, sample_rate);
        let mut max_abs = 0.0_f32;
        let mut max_step = 0.0_f32;
        let mut prev = 0.0_f32;
        for i in 0..4800 {
            if i % 16 == 0 {
                let phase = (i as f64) * 0.02;
                let gain_db = -18.0 * phase.sin();
                svf.ramp_gain_db_over(gain_db, 16);
            }
            let x = (0.4 * (2.0 * PI * 400.0 * i as f64 / sample_rate).sin()) as f32;
            let y = svf.process_sample(x);
            assert!(y.is_finite(), "non-finite sample at {i}");
            max_abs = max_abs.max(y.abs());
            if i > 0 {
                max_step = max_step.max((y - prev).abs());
            }
            prev = y;
        }
        assert!(max_abs < 4.0, "high-Q gain modulation blew up: {max_abs}");
        assert!(max_step < 0.5, "high-Q gain modulation clicked: {max_step}");
    }

    #[test]
    fn svf_extreme_near_nyquist_and_gain_settings_stay_finite() {
        let sample_rate = 48_000.0;
        for filter_type in [
            BiquadType::LowShelf,
            BiquadType::HighShelf,
            BiquadType::Peaking,
            BiquadType::HighPass,
            BiquadType::LowPass,
            BiquadType::Notch,
        ] {
            for &gain in &[-120.0, 0.0, 120.0] {
                for &q in &[1e-6, 0.707, 1e3] {
                    let mut svf =
                        SvfSection::new(filter_type, sample_rate * 0.5 - 1.0, gain, q, sample_rate);
                    for i in 0..128 {
                        let x = if i == 0 { 0.5 } else { 0.0 };
                        let y = svf.process_sample(x);
                        assert!(
                            y.is_finite(),
                            "non-finite output for {filter_type:?} gain={gain} q={q}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn svf_ramp_gain_does_not_truncate_in_progress_frequency_ramp() {
        let sample_rate = 48_000.0;
        let mut svf = SvfSection::new(BiquadType::Peaking, 200.0, 0.0, 2.0, sample_rate);
        svf.set_parameters(BiquadType::Peaking, 2_000.0, 0.0, 2.0);
        let initial_remaining = svf.ramp_remaining;
        assert!(initial_remaining >= 64);

        // Advance 4 samples, then issue a 16-sample dynamic gain update.
        for _ in 0..4 {
            let _ = svf.process_sample(0.1);
        }
        let before_gain_update = svf.ramp_remaining;
        svf.ramp_gain_db_over(-6.0, 16);
        assert_eq!(
            svf.ramp_remaining, before_gain_update,
            "dynamic gain update must not truncate an active static frequency/Q ramp"
        );
        // Even ramp_samples <= 1 must not snap an active static ramp.
        svf.ramp_gain_db_over(-4.0, 1);
        assert_eq!(svf.ramp_remaining, before_gain_update);
    }

    #[test]
    fn svf_ramp_gain_mid_crossfade_defers_instead_of_stepping_pending() {
        let sample_rate = 48_000.0;
        let mut svf = SvfSection::new(BiquadType::Bypass, 200.0, 0.0, 2.0, sample_rate);
        svf.set_parameters(BiquadType::Peaking, 200.0, 0.0, 2.0);
        assert!(svf.is_crossfading());

        // Advance partway through the type crossfade.
        for _ in 0..16 {
            let _ = svf.process_sample(0.2);
        }
        let pending_before = svf.pending_params.m1;
        svf.ramp_gain_db_over(-9.0, 16);
        assert_eq!(
            svf.pending_params.m1, pending_before,
            "mid-crossfade dynamic gain update must not hard-step pending coefficients"
        );
        assert!(svf.retarget_queued);

        // Finish crossfade + subsequent smooth ramp; filter must settle at -9 dB.
        for _ in 0..256 {
            let _ = svf.process_sample(0.0);
        }
        assert!(!svf.is_crossfading());
        assert!((svf.magnitude_response_db(200.0) + 9.0).abs() < 1e-6);
    }

    #[test]
    fn svf_vicanek_near_nyquist_lowpass_and_shelves_have_no_midband_blowup() {
        // 48 dB/oct Butterworth LowPass cascade at 44.1 kHz / 20 kHz and 48 kHz / 23,999 Hz
        // must remain maximally flat (<= 0 dB) with exact -3.01 dB per section at fc.
        let but4_qs = [
            0.509_795_579_104_159_2,
            0.601_344_886_935_045_3,
            0.899_976_223_136_415_6,
            2.562_915_447_741_506,
        ];
        for (sr, fc) in [
            (44_100.0, 20_000.0),
            (48_000.0, 20_000.0),
            (48_000.0, 23_999.0),
        ] {
            let single = SvfSection::new(
                BiquadType::LowPass,
                fc,
                0.0,
                std::f64::consts::FRAC_1_SQRT_2,
                sr,
            );
            let cascade: Vec<SvfSection> = but4_qs
                .iter()
                .map(|&q| SvfSection::new(BiquadType::LowPass, fc, 0.0, q, sr))
                .collect();
            for step in 0..=400 {
                let probe = (sr * 0.5) * (step as f64 / 400.0);
                let single_db = single.target_magnitude_response_db(probe);
                assert!(
                    single_db <= 1.0e-6,
                    "12 dB/oct LP overshoot sr={sr} fc={fc} probe={probe}: {single_db} dB"
                );
                let cascade_db: f64 = cascade
                    .iter()
                    .map(|s| s.target_magnitude_response_db(probe))
                    .sum();
                assert!(
                    cascade_db <= 1.0e-5,
                    "48 dB/oct LP overshoot sr={sr} fc={fc} probe={probe}: {cascade_db} dB"
                );
            }
        }

        // LowShelf and HighShelf up to fs/2 - 1 Hz must stay tightly bounded to the
        // analog prototype with exact boost/cut symmetry and continuous zero-gain limit.
        for filter_type in [BiquadType::LowShelf, BiquadType::HighShelf] {
            for &(sr, fc, gain, q) in &[
                (44_100.0, 20_000.0, 12.0, std::f64::consts::FRAC_1_SQRT_2),
                (48_000.0, 23_999.0, 6.0, std::f64::consts::FRAC_1_SQRT_2),
                (48_000.0, 23_999.0, 12.0, std::f64::consts::FRAC_1_SQRT_2),
                (192_000.0, 95_999.0, 0.0001, 10.0),
            ] {
                let boost = SvfSection::new(filter_type, fc, gain, q, sr);
                let cut = SvfSection::new(filter_type, fc, -gain, q, sr);
                for step in 0..=400 {
                    let probe = (sr * 0.5) * (step as f64 / 400.0);
                    let b_db = boost.target_magnitude_response_db(probe);
                    let c_db = cut.target_magnitude_response_db(probe);
                    let analog_db = analog_prototype_mag_db(filter_type, fc, gain, q, probe);
                    assert!(
                        (b_db + c_db).abs() < 1.0e-9,
                        "{filter_type:?} sr={sr} fc={fc} gain={gain} probe={probe}: asym={}",
                        b_db + c_db
                    );
                    assert!(
                        (b_db - analog_db).abs() < 1.0,
                        "{filter_type:?} sr={sr} fc={fc} gain={gain} probe={probe}: digital={b_db} analog={analog_db}"
                    );
                }
            }
        }

        // Extreme low-fc high-Q Peaking/LowPass must fall back symmetrically rather than
        // clamping a negative discriminant on one polarity only.
        for &gain in &[12.0, 120.0] {
            let pos = SvfSection::new(BiquadType::Peaking, 20.0, gain, 100.0, 192_000.0);
            let neg = SvfSection::new(BiquadType::Peaking, 20.0, -gain, 100.0, 192_000.0);
            for &probe in &[20.0, 100.0, 1_000.0, 48_000.0] {
                let sum = pos.target_magnitude_response_db(probe)
                    + neg.target_magnitude_response_db(probe);
                assert!(
                    sum.abs() < 1.0e-6,
                    "high-Q low-fc Peaking asymmetry at gain={gain} probe={probe}: {sum}"
                );
            }
        }
    }

    /// Broad bounded-stability stress sweep across all 4 sample rates and 7 filter types
    /// under extreme 16-sample parameter jumps up to `fs/2 - 1 Hz`.
    /// (Click-free transition smoothness is verified by the targeted transition tests above.)
    #[test]
    fn svf_vicanek_aggressive_per_block_modulation_across_sample_rates_and_types() {
        let sample_rates: [f64; 4] = [44_100.0, 48_000.0, 96_000.0, 192_000.0];
        let types = [
            BiquadType::Peaking,
            BiquadType::LowShelf,
            BiquadType::HighShelf,
            BiquadType::LowPass,
            BiquadType::HighPass,
            BiquadType::BandPass,
            BiquadType::Notch,
        ];
        const BLOCK_SIZE: usize = 16;
        const TOTAL_SAMPLES: usize = 4_096;

        for &sr in &sample_rates {
            let max_freq = sr * 0.5 - 1.0;
            let log_min = 20.0_f64.ln();
            let log_max = max_freq.ln();

            for &filter_type in &types {
                let mut svf = SvfSection::new(filter_type, 1_000.0, 0.0, 1.0, sr);
                let mut max_abs = 0.0_f32;
                let mut max_step = 0.0_f32;
                let mut prev = 0.0_f32;

                for i in 0..TOTAL_SAMPLES {
                    if i % BLOCK_SIZE == 0 {
                        let block = (i / BLOCK_SIZE) as f64;
                        // Sweep frequency log-space all the way to fs/2 - 1 Hz,
                        // hitting both endpoints explicitly on alternating blocks.
                        let freq_t = if (i / BLOCK_SIZE) % 16 == 15 {
                            1.0
                        } else if (i / BLOCK_SIZE) % 16 == 7 {
                            0.0
                        } else {
                            0.5 + 0.5 * (block * 0.37).sin()
                        };
                        let freq = (log_min + freq_t * (log_max - log_min)).exp().min(max_freq);
                        let gain_db = 18.0 * (block * 0.53).cos();
                        let q = 0.5 + 9.5 * (0.5 + 0.5 * (block * 0.71).sin());
                        svf.set_parameters(filter_type, freq, gain_db, q);
                    }

                    let t = i as f64 / sr;
                    let x = (0.15 * (2.0 * PI * 150.0 * t).sin()
                        + 0.12 * (2.0 * PI * 1_800.0 * t).sin()
                        + 0.10 * (2.0 * PI * (0.35 * sr) * t).sin())
                        as f32;
                    let y = svf.process_sample(x);
                    assert!(
                        y.is_finite(),
                        "non-finite output for {filter_type:?} at sr={sr} sample={i}"
                    );
                    max_abs = max_abs.max(y.abs());
                    if i > 0 {
                        max_step = max_step.max((y - prev).abs());
                    }
                    prev = y;
                }

                assert!(
                    max_abs < 20.0,
                    "amplitude blowup for {filter_type:?} at sr={sr}: max_abs={max_abs}"
                );
                assert!(
                    max_step < 12.0,
                    "step blowup for {filter_type:?} at sr={sr}: max_step={max_step}"
                );
            }
        }
    }

    /// Broad stability qualification for continuous near-Nyquist sweeps and fast
    /// Dynamic-EQ-style gain swings across all 4 sample rates and 7 filter types.
    /// (Click-free transition bounds are covered by the targeted transition tests above.)
    #[test]
    fn svf_vicanek_continuous_near_nyquist_ramps_and_fast_gain_mod_are_step_bounded() {
        let sample_rates: [f64; 4] = [44_100.0, 48_000.0, 96_000.0, 192_000.0];
        let all_types = [
            BiquadType::Peaking,
            BiquadType::LowShelf,
            BiquadType::HighShelf,
            BiquadType::LowPass,
            BiquadType::HighPass,
            BiquadType::BandPass,
            BiquadType::Notch,
        ];

        // 1. Continuous parameter sweeps (freq 80 Hz <-> fs/2 - 1 Hz, gain -18 <-> +18 dB,
        //    Q 0.5 <-> 10.0) on a 400 Hz tone across all sample rates and filter types.
        for &sr in &sample_rates {
            let max_freq = sr * 0.5 - 1.0;
            let log_min = 80.0_f64.ln();
            let log_max = max_freq.ln();

            for &filter_type in &all_types {
                let mut svf = SvfSection::new(filter_type, 80.0, -18.0, 0.5, sr);
                let mut max_abs = 0.0_f32;
                let mut max_step = 0.0_f32;
                let mut prev = 0.0_f32;
                let total = 3_200_usize;

                for i in 0..total {
                    if i % 32 == 0 {
                        let phase = i as f64 / total as f64;
                        let tri = 1.0 - (2.0 * phase - 1.0).abs();
                        let freq = (log_min + tri * (log_max - log_min)).exp().min(max_freq);
                        let gain_db = -18.0 + 36.0 * tri;
                        let q = 0.5 + 9.5 * tri;
                        svf.set_parameters(filter_type, freq, gain_db, q);
                    }
                    let x = (0.25 * (2.0 * PI * 400.0 * i as f64 / sr).sin()) as f32;
                    let y = svf.process_sample(x);
                    assert!(
                        y.is_finite(),
                        "non-finite output on continuous sweep for {filter_type:?} sr={sr} i={i}"
                    );
                    max_abs = max_abs.max(y.abs());
                    if i > 0 {
                        max_step = max_step.max((y - prev).abs());
                    }
                    prev = y;
                }

                assert!(
                    max_abs < 12.0,
                    "continuous sweep blowup for {filter_type:?} sr={sr}: max_abs={max_abs}"
                );
                assert!(
                    max_step < 1.5,
                    "continuous sweep step discontinuity for {filter_type:?} sr={sr}: max_step={max_step}"
                );
            }
        }

        // 2. Fast 16-sample dynamic gain modulation (-18 dB <-> +18 dB) at Q=10.0
        //    including near-Nyquist center frequencies across all sample rates.
        for &sr in &sample_rates {
            for filter_type in [
                BiquadType::Peaking,
                BiquadType::LowShelf,
                BiquadType::HighShelf,
            ] {
                for &fc in &[400.0, sr * 0.4, sr * 0.5 - 1.0] {
                    let mut svf = SvfSection::new(filter_type, fc, 0.0, 10.0, sr);
                    let mut max_abs = 0.0_f32;
                    let mut max_step = 0.0_f32;
                    let mut prev = 0.0_f32;
                    let tone_hz = fc.min(4_000.0);

                    for i in 0..4_800 {
                        if i % 16 == 0 {
                            let gain_db = 18.0 * (i as f64 * 0.015).sin();
                            svf.ramp_gain_db_over(gain_db, 16);
                        }
                        let x = (0.2 * (2.0 * PI * tone_hz * i as f64 / sr).sin()) as f32;
                        let y = svf.process_sample(x);
                        assert!(
                            y.is_finite(),
                            "non-finite fast gain mod {filter_type:?} sr={sr} fc={fc} i={i}"
                        );
                        max_abs = max_abs.max(y.abs());
                        if i > 0 {
                            max_step = max_step.max((y - prev).abs());
                        }
                        prev = y;
                    }

                    // For a Q=10, +18 dB resonant shelf the static analog corner peak
                    // reaches ~32x (~6.4 for 0.2 input), so 12.0 bounds true resonance
                    // with margin while still catching any filter instability/blowup.
                    assert!(
                        max_abs < 12.0,
                        "fast gain mod blowup {filter_type:?} sr={sr} fc={fc}: max_abs={max_abs}"
                    );
                    assert!(
                        max_step < 1.5,
                        "fast gain mod click {filter_type:?} sr={sr} fc={fc}: max_step={max_step}"
                    );
                }
            }
        }
    }
}
