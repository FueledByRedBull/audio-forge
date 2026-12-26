//! Generalized Vicanek (2016) Nyquist-matched SVF + RBJ fallback EQ response
//! prediction for arbitrary band counts, sharing coefficient and magnitude math
//! directly with [`crate::dsp::svf`] and [`crate::dsp::biquad`].

use std::f64::consts::PI;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyInt};

use crate::catch_panic;
use crate::config_ranges::{
    EQ_FREQ_MIN_HZ, EQ_GAIN_MAX_DB, EQ_GAIN_MIN_DB, EQ_Q_MAX, EQ_Q_MIN,
    EQ_SUPPORTED_PASS_SLOPES_DB_PER_OCTAVE,
};
use crate::dsp::biquad::{rbj_biquad_coeffs_raw, BiquadType};
use crate::dsp::eq::{butterworth_section_q, EqFilterType, EQ_NYQUIST_MARGIN_HZ};
use crate::dsp::svf::{biquad_to_svf, vicanek_biquad_coeffs, MIN_SVF_Q, UNITY_GAIN_EPS_DB};
use crate::py_buffer;

pub const FILTER_PEAK: &str = "peak";
pub const FILTER_LOW_SHELF: &str = "low_shelf";
pub const FILTER_HIGH_SHELF: &str = "high_shelf";
pub const FILTER_NOTCH: &str = "notch";
pub const FILTER_HIGH_PASS: &str = "high_pass";
pub const FILTER_LOW_PASS: &str = "low_pass";
pub const DEFAULT_SAMPLE_RATE: f64 = 48_000.0;

/// Parse a persisted or legacy Auto-EQ filter type name.
///
/// Accepts `"peak"`, `"bell"`, and `"peaking"` as [`EqFilterType::Bell`].
pub fn parse_filter_type(name: &str) -> Result<EqFilterType, String> {
    match name {
        FILTER_PEAK | "bell" | "peaking" => Ok(EqFilterType::Bell),
        _ => EqFilterType::from_name(name)
            .ok_or_else(|| format!("unsupported EQ filter type: {name}")),
    }
}

/// Canonical legacy untyped band layout: low shelf on band 0, high shelf on the
/// last band, peaking filters in between.
pub fn default_filter_types(num_bands: usize) -> Vec<EqFilterType> {
    (0..num_bands)
        .map(|index| {
            if index == 0 {
                EqFilterType::LowShelf
            } else if index + 1 == num_bands {
                EqFilterType::HighShelf
            } else {
                EqFilterType::Bell
            }
        })
        .collect()
}

fn is_gain_filter(filter_type: EqFilterType) -> bool {
    matches!(
        filter_type,
        EqFilterType::Bell | EqFilterType::LowShelf | EqFilterType::HighShelf
    )
}

fn pass_section_count(slope_db_per_octave: u8) -> Result<usize, String> {
    if !EQ_SUPPORTED_PASS_SLOPES_DB_PER_OCTAVE.contains(&slope_db_per_octave) {
        return Err(format!(
            "pass filter slope must be one of {:?} dB/octave",
            EQ_SUPPORTED_PASS_SLOPES_DB_PER_OCTAVE
        ));
    }
    Ok(slope_db_per_octave as usize / 12)
}

/// Compute unnormalized RBJ bilinear biquad coefficients `(b0, b1, b2, a0, a1, a2)`.
pub fn rbj_biquad_coefficients(
    gain_db: f64,
    q: f64,
    fc: f64,
    filter_type: EqFilterType,
    sample_rate: f64,
) -> (f64, f64, f64, f64, f64, f64) {
    let q_safe = q.max(MIN_SVF_Q);
    rbj_biquad_coeffs_raw(filter_type.biquad_type(), fc, gain_db, q_safe, sample_rate)
}

/// Compute Vicanek (2016) Nyquist-matched biquad coefficients matching the live
/// Cytomic SVF, falling back to exact bilinear RBJ coefficients at extreme
/// DC/Nyquist (`phi2 < 1e-10`) or degenerate boundaries.
///
/// Returns `(b0, b1, b2, a0, a1, a2)` with `a0 == 1.0` on the Vicanek path.
pub fn vicanek_biquad_coefficients(
    gain_db: f64,
    q: f64,
    fc: f64,
    filter_type: EqFilterType,
    sample_rate: f64,
) -> (f64, f64, f64, f64, f64, f64) {
    let q_safe = q.max(MIN_SVF_Q);
    let biquad_type = filter_type.biquad_type();
    if is_gain_filter(filter_type) && gain_db.abs() < UNITY_GAIN_EPS_DB {
        return (1.0, 0.0, 0.0, 1.0, 0.0, 0.0);
    }
    if let Some((b0, b1, b2, a1, a2)) =
        vicanek_biquad_coeffs(biquad_type, fc, gain_db, q_safe, sample_rate)
    {
        if biquad_to_svf(b0, b1, b2, a1, a2).is_some() {
            return (b0, b1, b2, 1.0, a1, a2);
        }
    }
    rbj_biquad_coeffs_raw(biquad_type, fc, gain_db, q_safe, sample_rate)
}

const MIN_SVF_FREQUENCY_HZ: f64 = 1e-3;
const SVF_NYQUIST_FRACTION_MAX: f64 = 0.5 * (1.0 - 1e-6);
const MAX_SVF_GAIN_DB: f64 = 120.0;
const VICANEK_PHI2_MIN: f64 = 1.0e-10;
const MIN_MAG_POW: f64 = 1.0e-20;

/// Mirror of [`crate::dsp::svf::SvfParams`] for offline frequency-response
/// evaluation without `sqrt()` or repeated `tan()` calls.
#[derive(Clone, Copy, Debug)]
pub(crate) struct FastSvfParams {
    g: f64,
    k: f64,
    m0: f64,
    m1: f64,
    m2: f64,
}

impl FastSvfParams {
    const BYPASS: Self = Self {
        g: 0.0,
        k: 1.0,
        m0: 1.0,
        m1: 0.0,
        m2: 0.0,
    };

    #[inline]
    fn sanitize(sample_rate: f64, frequency: f64, gain_db: f64, q: f64) -> (f64, f64, f64) {
        let max_freq = (sample_rate * SVF_NYQUIST_FRACTION_MAX).max(MIN_SVF_FREQUENCY_HZ);
        let freq = if frequency.is_nan() {
            1_000.0
        } else {
            frequency
        }
        .clamp(MIN_SVF_FREQUENCY_HZ, max_freq);
        let gain =
            if gain_db.is_nan() { 0.0 } else { gain_db }.clamp(-MAX_SVF_GAIN_DB, MAX_SVF_GAIN_DB);
        let q_safe = if q.is_finite() {
            q.clamp(MIN_SVF_Q, 1e3)
        } else {
            1.0
        };
        (freq, gain, q_safe)
    }

    #[inline]
    fn from_normalized_biquad(b0: f64, b1: f64, b2: f64, a1: f64, a2: f64) -> Option<Self> {
        if !(b0.is_finite() && b1.is_finite() && b2.is_finite() && a1.is_finite() && a2.is_finite())
        {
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
            Some(Self { g, k, m0, m1, m2 })
        } else {
            None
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
        let (fc, gain, q_safe) = Self::sanitize(sample_rate, frequency, gain_db, q);
        if matches!(
            filter_type,
            BiquadType::Peaking | BiquadType::LowShelf | BiquadType::HighShelf
        ) && gain.abs() < UNITY_GAIN_EPS_DB
        {
            return Self::BYPASS;
        }
        let w0 = 2.0 * PI * fc / sample_rate;
        let sh = (0.5 * w0).sin();
        let phi1 = sh * sh;
        let phi2 = 4.0 * (1.0 - phi1) * phi1;
        if phi2.is_finite() && phi2 >= VICANEK_PHI2_MIN {
            if let Some((b0, b1, b2, a1, a2)) =
                vicanek_biquad_coeffs(filter_type, fc, gain, q_safe, sample_rate)
            {
                if let Some(params) = Self::from_normalized_biquad(b0, b1, b2, a1, a2) {
                    return params;
                }
            }
        }
        Self::compute_rbj(filter_type, fc, gain, q_safe, sample_rate)
    }

    #[inline]
    pub(crate) fn magnitude_response_pow_fast(self, w_tan: f64, w2: f64) -> f64 {
        let g2 = self.g * self.g;
        let denom_re = g2 - w2;
        let denom_im = self.k * self.g * w_tan;
        let num_re = self.m0 * denom_re + self.m2 * g2;
        let num_im = (self.m0 * self.k + self.m1) * self.g * w_tan;
        let num_pow = num_re * num_re + num_im * num_im;
        let denom_pow = denom_re * denom_re + denom_im * denom_im;
        num_pow / denom_pow.max(f64::MIN_POSITIVE)
    }

    #[inline]
    pub(crate) fn band_response_db_precomputed(
        self,
        biquad_type: BiquadType,
        freq_kind: u8,
        w_tan: f64,
        w2: f64,
    ) -> f64 {
        if biquad_type == BiquadType::Bypass {
            return 0.0;
        }
        match freq_kind {
            1 => 20.0 * (self.m0 + self.m2).abs().max(1.0e-10).log10(),
            2 => 20.0 * self.m0.abs().max(1.0e-10).log10(),
            _ => {
                10.0 * self
                    .magnitude_response_pow_fast(w_tan, w2)
                    .max(MIN_MAG_POW)
                    .log10()
            }
        }
    }
}

/// Precomputed frequency-grid workspace for fast multi-band and incremental
/// single-band EQ response evaluation inside the Auto-EQ optimizer.
pub(crate) struct EqResponseWorkspace {
    sample_rate: f64,
    num_bands: usize,
    band_types: Vec<BiquadType>,
    freq_kind: Vec<u8>,
    w_tan: Vec<f64>,
    w2: Vec<f64>,
    band_db: Vec<Vec<f64>>,
    total_db: Vec<f64>,
    band_params: Vec<FastSvfParams>,
    band_active: Vec<bool>,
}

impl EqResponseWorkspace {
    pub(crate) fn new(freqs: &[f64], sample_rate: f64, num_bands: usize) -> Self {
        let nyquist = 0.5 * sample_rate;
        let n_freqs = freqs.len();
        let mut freq_kind = Vec::with_capacity(n_freqs);
        let mut w_tan = Vec::with_capacity(n_freqs);
        let mut w2 = Vec::with_capacity(n_freqs);
        for &f in freqs {
            if f <= 0.0 {
                freq_kind.push(1);
                w_tan.push(0.0);
                w2.push(0.0);
            } else if f >= nyquist {
                freq_kind.push(2);
                w_tan.push(0.0);
                w2.push(0.0);
            } else {
                let wt = (PI * f / sample_rate).tan();
                freq_kind.push(0);
                w_tan.push(wt);
                w2.push(wt * wt);
            }
        }
        let band_types = default_filter_types(num_bands)
            .into_iter()
            .map(EqFilterType::biquad_type)
            .collect();
        let band_db = (0..num_bands).map(|_| vec![0.0_f64; n_freqs]).collect();
        Self {
            sample_rate,
            num_bands,
            band_types,
            freq_kind,
            w_tan,
            w2,
            band_db,
            total_db: vec![0.0_f64; n_freqs],
            band_params: vec![FastSvfParams::BYPASS; num_bands],
            band_active: vec![false; num_bands],
        }
    }

    #[inline]
    pub(crate) fn freq_len(&self) -> usize {
        self.freq_kind.len()
    }

    /// Evaluate the full legacy multi-band cascade into `out`, accumulating the
    /// product of power ratios so `log10()` runs once per interior frequency.
    pub(crate) fn eval_legacy_full_into(
        &mut self,
        gains: &[f64],
        qs: &[f64],
        centers: &[f64],
        out: &mut [f64],
    ) {
        let nb = self.num_bands;
        let nf = self.freq_kind.len();
        debug_assert_eq!(out.len(), nf);
        debug_assert_eq!(gains.len(), nb);
        debug_assert_eq!(qs.len(), nb);
        debug_assert_eq!(centers.len(), nb);

        let mut active_count = 0usize;
        for b in 0..nb {
            let g = gains[b];
            if g == 0.0 || g.abs() < UNITY_GAIN_EPS_DB {
                self.band_active[b] = false;
                self.band_params[b] = FastSvfParams::BYPASS;
            } else {
                self.band_active[b] = true;
                self.band_params[b] = FastSvfParams::compute(
                    self.band_types[b],
                    centers[b],
                    g,
                    qs[b],
                    self.sample_rate,
                );
                active_count += 1;
            }
        }
        if active_count == 0 {
            out.fill(0.0);
            return;
        }

        for (f, out_slot) in out.iter_mut().enumerate().take(nf) {
            let fk = self.freq_kind[f];
            if fk == 0 {
                let wt = self.w_tan[f];
                let wt2 = self.w2[f];
                let mut prod = 1.0_f64;
                let mut log_sum = 0.0_f64;
                for b in 0..nb {
                    if !self.band_active[b] {
                        continue;
                    }
                    let p = self.band_params[b].magnitude_response_pow_fast(wt, wt2);
                    if !p.is_finite() || p < MIN_MAG_POW {
                        log_sum += 10.0 * p.max(MIN_MAG_POW).log10();
                    } else {
                        let next = prod * p;
                        if !(1.0e-100..=1.0e100).contains(&next) {
                            log_sum += 10.0 * prod.log10();
                            prod = p;
                        } else {
                            prod = next;
                        }
                    }
                }
                *out_slot = log_sum + 10.0 * prod.log10();
            } else {
                let mut sum = 0.0_f64;
                for b in 0..nb {
                    if !self.band_active[b] {
                        continue;
                    }
                    sum += self.band_params[b].band_response_db_precomputed(
                        self.band_types[b],
                        fk,
                        0.0,
                        0.0,
                    );
                }
                *out_slot = sum;
            }
        }
    }

    /// Cache per-band and total dB responses at an accepted parameter point for
    /// drift-free single-band incremental Jacobian probes.
    pub(crate) fn set_baseline_legacy(&mut self, gains: &[f64], qs: &[f64], centers: &[f64]) {
        let nb = self.num_bands;
        let nf = self.freq_kind.len();
        self.total_db.fill(0.0);
        for b in 0..nb {
            let g = gains[b];
            let bt = self.band_types[b];
            let row = &mut self.band_db[b];
            if g == 0.0 || g.abs() < UNITY_GAIN_EPS_DB {
                row.fill(0.0);
                continue;
            }
            let params = FastSvfParams::compute(bt, centers[b], g, qs[b], self.sample_rate);
            for (f, row_slot) in row.iter_mut().enumerate().take(nf) {
                let db = params.band_response_db_precomputed(
                    bt,
                    self.freq_kind[f],
                    self.w_tan[f],
                    self.w2[f],
                );
                *row_slot = db;
                self.total_db[f] += db;
            }
        }
    }

    /// Evaluate the total response when ONLY band `band_idx` is perturbed from
    /// the cached baseline, without mutating the baseline cache.
    pub(crate) fn eval_single_band_perturbed(
        &self,
        band_idx: usize,
        gain: f64,
        q: f64,
        center: f64,
        out: &mut [f64],
    ) {
        let nf = self.freq_kind.len();
        let bt = self.band_types[band_idx];
        let cached_row = &self.band_db[band_idx];
        if gain == 0.0 || gain.abs() < UNITY_GAIN_EPS_DB {
            for f in 0..nf {
                out[f] = self.total_db[f] - cached_row[f];
            }
            return;
        }
        let params = FastSvfParams::compute(bt, center, gain, q, self.sample_rate);
        for f in 0..nf {
            let new_db = params.band_response_db_precomputed(
                bt,
                self.freq_kind[f],
                self.w_tan[f],
                self.w2[f],
            );
            out[f] = self.total_db[f] + (new_db - cached_row[f]);
        }
    }
}

/// Predict the cascaded EQ magnitude response in dB for arbitrary band counts.
///
/// Shares coefficient and magnitude math directly with [`crate::dsp::svf`]
/// while precomputing `tan(pi * f / fs)` once per frequency and avoiding
/// `sqrt()` calls across every band.
#[allow(clippy::too_many_arguments)]
pub fn predict_eq_response(
    freqs: &[f64],
    gains: &[f64],
    qs: &[f64],
    center_freqs: &[f64],
    filter_types: Option<&[EqFilterType]>,
    slopes_db_per_octave: Option<&[u8]>,
    enabled: Option<&[bool]>,
    sample_rate: f64,
) -> Result<Vec<f64>, String> {
    if !sample_rate.is_finite() || sample_rate <= 0.0 {
        return Err("EQ response sample rate must be finite and positive".to_string());
    }
    let nyquist = sample_rate / 2.0;
    if freqs.iter().any(|f| !f.is_finite()) {
        return Err("EQ response frequencies must be finite and one-dimensional".to_string());
    }
    if freqs.iter().any(|&f| f < 0.0 || f > nyquist) {
        return Err("EQ response frequencies must be between zero and Nyquist".to_string());
    }

    let num_bands = gains.len();
    if qs.len() != num_bands || center_freqs.len() != num_bands {
        return Err("gain, Q, and center frequency arrays must have the same length".to_string());
    }
    if gains.iter().any(|g| !g.is_finite())
        || qs.iter().any(|&q| !q.is_finite() || q <= 0.0)
        || center_freqs.iter().any(|c| !c.is_finite())
    {
        return Err("EQ gains, Q values, and center frequencies must be finite".to_string());
    }

    let typed = filter_types.is_some();
    let owned_types;
    let types = match filter_types {
        Some(slice) => {
            if slice.len() != num_bands {
                return Err("filter_types length must match gains".to_string());
            }
            slice
        }
        None => {
            owned_types = default_filter_types(num_bands);
            &owned_types
        }
    };

    let owned_slopes;
    let slopes = match slopes_db_per_octave {
        Some(slice) => {
            if slice.len() != num_bands {
                return Err("slope length must match gains".to_string());
            }
            slice
        }
        None => {
            owned_slopes = vec![12_u8; num_bands];
            &owned_slopes
        }
    };

    let owned_enabled;
    let enabled_flags = match enabled {
        Some(slice) => {
            if slice.len() != num_bands {
                return Err("enabled flags must match gains and contain booleans".to_string());
            }
            slice
        }
        None => {
            owned_enabled = vec![true; num_bands];
            &owned_enabled
        }
    };

    if typed {
        let max_center = nyquist - EQ_NYQUIST_MARGIN_HZ;
        if center_freqs
            .iter()
            .any(|&c| c < EQ_FREQ_MIN_HZ || c > max_center)
        {
            return Err(
                "typed EQ centers must be at least 20 Hz and below Nyquist by 1 Hz".to_string(),
            );
        }
        if gains
            .iter()
            .any(|&g| !(EQ_GAIN_MIN_DB..=EQ_GAIN_MAX_DB).contains(&g))
        {
            return Err("typed EQ gains must be between -12 and 12 dB".to_string());
        }
        if qs.iter().any(|&q| !(EQ_Q_MIN..=EQ_Q_MAX).contains(&q)) {
            return Err("typed EQ Q values must be between 0.1 and 10".to_string());
        }
        if slopes
            .iter()
            .any(|slope| !EQ_SUPPORTED_PASS_SLOPES_DB_PER_OCTAVE.contains(slope))
        {
            return Err(format!(
                "typed EQ slopes must be one of {:?} dB/octave",
                EQ_SUPPORTED_PASS_SLOPES_DB_PER_OCTAVE
            ));
        }
    } else if center_freqs.iter().any(|&c| c <= 0.0 || c >= nyquist) {
        return Err("legacy EQ centers must be between zero and Nyquist".to_string());
    }

    let n_freqs = freqs.len();
    let mut response_db = vec![0.0_f64; n_freqs];
    if n_freqs == 0 || num_bands == 0 {
        return Ok(response_db);
    }

    let mut freq_kind = Vec::with_capacity(n_freqs);
    let mut w_tan = Vec::with_capacity(n_freqs);
    let mut w2 = Vec::with_capacity(n_freqs);
    for &f in freqs {
        if f <= 0.0 {
            freq_kind.push(1_u8);
            w_tan.push(0.0);
            w2.push(0.0);
        } else if f >= nyquist {
            freq_kind.push(2_u8);
            w_tan.push(0.0);
            w2.push(0.0);
        } else {
            let wt = (PI * f / sample_rate).tan();
            freq_kind.push(0_u8);
            w_tan.push(wt);
            w2.push(wt * wt);
        }
    }

    for band_idx in 0..num_bands {
        if !enabled_flags[band_idx] {
            continue;
        }
        let filter_type = types[band_idx];
        let gain_db = gains[band_idx];
        let q = qs[band_idx];
        let fc = center_freqs[band_idx];
        let is_pass = filter_type.is_pass();
        if !is_pass && is_gain_filter(filter_type) && gain_db == 0.0 {
            continue;
        }
        let sections = if is_pass {
            pass_section_count(slopes[band_idx])?
        } else {
            1
        };
        let biquad_type: BiquadType = filter_type.biquad_type();
        for section_index in 0..sections {
            let (section_gain, section_q) = if is_pass {
                (0.0, butterworth_section_q(section_index, sections))
            } else if filter_type == EqFilterType::Notch {
                (0.0, q)
            } else {
                (gain_db, q)
            };
            let params =
                FastSvfParams::compute(biquad_type, fc, section_gain, section_q, sample_rate);
            for i in 0..n_freqs {
                let db = if biquad_type == BiquadType::Bypass {
                    0.0
                } else {
                    match freq_kind[i] {
                        1 => 20.0 * (params.m0 + params.m2).abs().max(1.0e-10).log10(),
                        2 => 20.0 * params.m0.abs().max(1.0e-10).log10(),
                        _ => {
                            20.0 * params
                                .magnitude_response_pow_fast(w_tan[i], w2[i])
                                .sqrt()
                                .max(1.0e-10)
                                .log10()
                        }
                    }
                };
                response_db[i] += db;
            }
        }
    }

    Ok(response_db)
}

fn is_numpy_bool(value: &Bound<'_, PyAny>) -> bool {
    let ty = value.get_type();
    if let Ok(module) = ty.getattr("__module__") {
        if matches!(module.extract::<String>().as_deref(), Ok("numpy")) {
            if let Ok(name) = ty.name() {
                let s = name.to_string();
                return s == "bool_" || s == "bool";
            }
        }
    }
    false
}

fn read_1d_f64(value: &Bound<'_, PyAny>, message: &str) -> PyResult<Vec<f64>> {
    let (shape, values) = py_buffer::flattened_f64(value)?;
    if shape.len() != 1 {
        return Err(PyValueError::new_err(message.to_string()));
    }
    Ok(values)
}

fn parse_sample_rate(value: &Bound<'_, PyAny>) -> PyResult<f64> {
    let sr: f64 = value
        .py()
        .get_type::<pyo3::types::PyFloat>()
        .call1((value,))
        .map_err(|_| PyValueError::new_err("EQ response sample rate must be finite and positive"))?
        .extract()?;
    if !sr.is_finite() || sr <= 0.0 {
        return Err(PyValueError::new_err(
            "EQ response sample rate must be finite and positive",
        ));
    }
    Ok(sr)
}

fn parse_slopes(value: &Bound<'_, PyAny>, expected_len: usize) -> PyResult<Vec<u8>> {
    let items: Vec<Bound<'_, PyAny>> = value.try_iter()?.collect::<PyResult<_>>()?;
    if items.len() != expected_len {
        return Err(PyValueError::new_err("slope length must match gains"));
    }
    let integral_abc = value.py().import("numbers")?.getattr("Integral")?;
    let mut slopes = Vec::with_capacity(items.len());
    for item in items {
        if item.is_instance_of::<PyBool>() || is_numpy_bool(&item) {
            return Err(PyValueError::new_err("typed EQ slopes must be integers"));
        }
        let is_int = item.is_instance_of::<PyInt>() || item.is_instance(&integral_abc)?;
        if !is_int {
            return Err(PyValueError::new_err("typed EQ slopes must be integers"));
        }
        let slope: i64 = item.extract()?;
        slopes.push(u8::try_from(slope).unwrap_or(0));
    }
    Ok(slopes)
}

fn parse_enabled(value: &Bound<'_, PyAny>, expected_len: usize) -> PyResult<Vec<bool>> {
    let items: Vec<Bound<'_, PyAny>> = value.try_iter()?.collect::<PyResult<_>>()?;
    if items.len() != expected_len {
        return Err(PyValueError::new_err(
            "enabled flags must match gains and contain booleans",
        ));
    }
    let mut flags = Vec::with_capacity(items.len());
    for item in items {
        let is_bool = item.is_instance_of::<PyBool>() || is_numpy_bool(&item);
        if !is_bool {
            return Err(PyValueError::new_err(
                "enabled flags must match gains and contain booleans",
            ));
        }
        flags.push(item.is_truthy()?);
    }
    Ok(flags)
}

fn parse_filter_types(value: &Bound<'_, PyAny>) -> PyResult<Vec<EqFilterType>> {
    let items: Vec<Bound<'_, PyAny>> = value.try_iter()?.collect::<PyResult<_>>()?;
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        let text: String = item.str()?.extract()?;
        out.push(parse_filter_type(&text).map_err(PyValueError::new_err)?);
    }
    Ok(out)
}

#[pyfunction]
#[pyo3(signature = (
    freqs,
    gains,
    qs,
    center_freqs,
    filter_types = None,
    *,
    slopes_db_per_octave = None,
    enabled = None,
    sample_rate = None,
))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn predict_eq_response_native<'py>(
    py: Python<'py>,
    freqs: &Bound<'py, PyAny>,
    gains: &Bound<'py, PyAny>,
    qs: &Bound<'py, PyAny>,
    center_freqs: &Bound<'py, PyAny>,
    filter_types: Option<&Bound<'py, PyAny>>,
    slopes_db_per_octave: Option<&Bound<'py, PyAny>>,
    enabled: Option<&Bound<'py, PyAny>>,
    sample_rate: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    catch_panic(|| {
        let sr = match sample_rate {
            Some(value) => parse_sample_rate(value)?,
            None => DEFAULT_SAMPLE_RATE,
        };
        let freqs = read_1d_f64(
            freqs,
            "EQ response frequencies must be finite and one-dimensional",
        )?;
        let gains = read_1d_f64(
            gains,
            "gain, Q, and center frequency arrays must have the same length",
        )?;
        let qs = read_1d_f64(
            qs,
            "gain, Q, and center frequency arrays must have the same length",
        )?;
        let center_freqs = read_1d_f64(
            center_freqs,
            "gain, Q, and center frequency arrays must have the same length",
        )?;

        if gains.len() != qs.len() || gains.len() != center_freqs.len() {
            return Err(PyValueError::new_err(
                "gain, Q, and center frequency arrays must have the same length",
            ));
        }

        let parsed_types = filter_types.map(parse_filter_types).transpose()?;
        if let Some(ref types) = parsed_types {
            if types.len() != gains.len() {
                return Err(PyValueError::new_err(
                    "filter_types length must match gains",
                ));
            }
        }
        let parsed_slopes = slopes_db_per_octave
            .map(|value| parse_slopes(value, gains.len()))
            .transpose()?;
        let parsed_enabled = enabled
            .map(|value| parse_enabled(value, gains.len()))
            .transpose()?;

        let response = predict_eq_response(
            &freqs,
            &gains,
            &qs,
            &center_freqs,
            parsed_types.as_deref(),
            parsed_slopes.as_deref(),
            parsed_enabled.as_deref(),
            sr,
        )
        .map_err(PyValueError::new_err)?;
        py_buffer::to_py_f64_array(py, &response)
    })
}

#[pyfunction(name = "vicanek_biquad_coefficients")]
#[pyo3(signature = (gain_db, q, fc, filter_type, sample_rate = DEFAULT_SAMPLE_RATE))]
pub(crate) fn py_vicanek_biquad_coefficients(
    gain_db: f64,
    q: f64,
    fc: f64,
    filter_type: &str,
    sample_rate: f64,
) -> PyResult<(f64, f64, f64, f64, f64, f64)> {
    catch_panic(|| {
        let parsed = parse_filter_type(filter_type).map_err(PyValueError::new_err)?;
        Ok(vicanek_biquad_coefficients(
            gain_db,
            q,
            fc,
            parsed,
            sample_rate,
        ))
    })
}

#[pyfunction(name = "rbj_biquad_coefficients")]
#[pyo3(signature = (gain_db, q, fc, filter_type, sample_rate = DEFAULT_SAMPLE_RATE))]
pub(crate) fn py_rbj_biquad_coefficients(
    gain_db: f64,
    q: f64,
    fc: f64,
    filter_type: &str,
    sample_rate: f64,
) -> PyResult<(f64, f64, f64, f64, f64, f64)> {
    catch_panic(|| {
        let parsed = parse_filter_type(filter_type).map_err(PyValueError::new_err)?;
        Ok(rbj_biquad_coefficients(gain_db, q, fc, parsed, sample_rate))
    })
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(predict_eq_response_native, m)?)?;
    m.add_function(wrap_pyfunction!(py_vicanek_biquad_coefficients, m)?)?;
    m.add_function(wrap_pyfunction!(py_rbj_biquad_coefficients, m)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dsp::{EqBandConfig, ParametricEQ};

    type BandLayout = (Vec<EqFilterType>, Vec<f64>, Vec<f64>, Vec<f64>, Vec<u8>);

    fn default_10_band_layout() -> BandLayout {
        let types = vec![
            EqFilterType::HighPass,
            EqFilterType::LowShelf,
            EqFilterType::Bell,
            EqFilterType::Bell,
            EqFilterType::Notch,
            EqFilterType::Bell,
            EqFilterType::Bell,
            EqFilterType::Bell,
            EqFilterType::HighShelf,
            EqFilterType::LowPass,
        ];
        let centers = vec![
            80.0, 120.0, 320.0, 1_000.0, 2_800.0, 6_000.0, 12_000.0, 16_000.0, 14_000.0, 18_000.0,
        ];
        let gains = vec![0.0, 3.5, -4.0, 5.0, 0.0, -3.0, 7.5, -5.5, 4.5, 0.0];
        let qs = vec![0.707, 0.8, 1.5, 2.0, 6.0, 1.2, 1.4, 1.8, 0.75, 0.707];
        let slopes = vec![24, 12, 12, 12, 12, 12, 12, 12, 12, 48];
        (types, centers, gains, qs, slopes)
    }

    #[test]
    fn typed_response_matches_parametric_eq_exactly() {
        let (types, centers, gains, qs, slopes) = default_10_band_layout();
        let enabled = vec![true; 10];
        for sr in [44_100.0, 48_000.0, 96_000.0] {
            let freqs: Vec<f64> = (0..128)
                .map(|i| {
                    if i == 0 {
                        0.0
                    } else if i == 127 {
                        0.5 * sr
                    } else {
                        20.0 * ((sr * 0.49) / 20.0_f64).powf((i - 1) as f64 / 125.0)
                    }
                })
                .collect();
            let predicted = predict_eq_response(
                &freqs,
                &gains,
                &qs,
                &centers,
                Some(&types),
                Some(&slopes),
                Some(&enabled),
                sr,
            )
            .expect("valid typed prediction");

            let mut eq = ParametricEQ::new(sr);
            for i in 0..10 {
                eq.set_band_config(
                    i,
                    EqBandConfig {
                        filter_type: types[i],
                        frequency_hz: centers[i],
                        gain_db: gains[i],
                        q: qs[i],
                        slope_db_per_octave: slopes[i],
                        enabled: enabled[i],
                        ..EqBandConfig::default_for_index(i)
                    },
                );
            }
            let live = eq.magnitude_response_db(&freqs);
            for (&a, &b) in predicted.iter().zip(live.iter()) {
                assert!((a - b).abs() < 1.0e-12, "mismatch: {a} vs {b}");
            }
        }
    }

    #[test]
    fn supports_arbitrary_band_counts_and_legacy_layout() {
        let freqs = vec![0.0, 80.0, 500.0, 1_000.0, 10_000.0, 24_000.0];
        // Zero bands -> flat 0 dB
        let empty = predict_eq_response(&freqs, &[], &[], &[], None, None, None, 48_000.0)
            .expect("0 bands");
        assert!(empty.iter().all(|&v| v == 0.0));

        // Single band legacy -> low_shelf
        let single_legacy = predict_eq_response(
            &freqs,
            &[6.0],
            &[0.707],
            &[120.0],
            None,
            None,
            None,
            48_000.0,
        )
        .expect("1 band legacy");
        let single_typed = predict_eq_response(
            &freqs,
            &[6.0],
            &[0.707],
            &[120.0],
            Some(&[EqFilterType::LowShelf]),
            None,
            None,
            48_000.0,
        )
        .expect("1 band typed");
        for (&a, &b) in single_legacy.iter().zip(single_typed.iter()) {
            assert!((a - b).abs() < 1.0e-12);
        }

        // 12 bands -> arbitrary > 10 count
        let gains = vec![1.0; 12];
        let qs = vec![1.4; 12];
        let centers: Vec<f64> = (0..12)
            .map(|i| 60.0 * (200.0_f64).powf(i as f64 / 11.0))
            .collect();
        let twelve = predict_eq_response(&freqs, &gains, &qs, &centers, None, None, None, 48_000.0)
            .expect("12 bands");
        assert_eq!(twelve.len(), freqs.len());
        assert!(twelve.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn boost_cut_symmetry_and_zero_gain_unity() {
        let freqs = vec![0.0, 20.0, 1_000.0, 12_000.0, 20_000.0, 24_000.0];
        for ft in [
            EqFilterType::Bell,
            EqFilterType::LowShelf,
            EqFilterType::HighShelf,
        ] {
            let zero = vicanek_biquad_coefficients(0.0, 1.4, 12_000.0, ft, 48_000.0);
            assert_eq!(zero, (1.0, 0.0, 0.0, 1.0, 0.0, 0.0));

            let boost = predict_eq_response(
                &freqs,
                &[6.0],
                &[1.2],
                &[12_000.0],
                Some(&[ft]),
                None,
                None,
                48_000.0,
            )
            .unwrap();
            let cut = predict_eq_response(
                &freqs,
                &[-6.0],
                &[1.2],
                &[12_000.0],
                Some(&[ft]),
                None,
                None,
                48_000.0,
            )
            .unwrap();
            for (&b, &c) in boost.iter().zip(cut.iter()) {
                assert!((b + c).abs() < 1.0e-11, "asymmetry for {ft:?}: {b} + {c}");
            }
        }
    }

    #[test]
    fn validation_rejects_invalid_inputs() {
        let f = [1_000.0];
        assert!(predict_eq_response(&f, &[0.0], &[1.0], &[500.0], None, None, None, 0.0).is_err());
        assert!(predict_eq_response(
            &[24_001.0],
            &[0.0],
            &[1.0],
            &[500.0],
            None,
            None,
            None,
            48_000.0
        )
        .is_err());
        assert!(predict_eq_response(
            &f,
            &[13.0],
            &[1.0],
            &[500.0],
            Some(&[EqFilterType::Bell]),
            None,
            None,
            48_000.0
        )
        .is_err());
        assert!(predict_eq_response(
            &f,
            &[0.0],
            &[1.0],
            &[10.0],
            Some(&[EqFilterType::Bell]),
            None,
            None,
            48_000.0
        )
        .is_err());
        assert!(predict_eq_response(
            &f,
            &[0.0],
            &[1.0],
            &[500.0],
            Some(&[EqFilterType::Bell]),
            Some(&[18]),
            None,
            48_000.0
        )
        .is_err());
        assert!(parse_filter_type("band_pass").is_err());
        assert_eq!(parse_filter_type("peak").unwrap(), EqFilterType::Bell);
        assert_eq!(parse_filter_type("peaking").unwrap(), EqFilterType::Bell);
        assert_eq!(parse_filter_type("bell").unwrap(), EqFilterType::Bell);
    }

    #[test]
    fn extreme_boundary_rbj_fallback_is_finite() {
        for ft in [
            EqFilterType::Bell,
            EqFilterType::LowShelf,
            EqFilterType::HighShelf,
            EqFilterType::Notch,
            EqFilterType::HighPass,
            EqFilterType::LowPass,
        ] {
            let (b0, b1, b2, a0, a1, a2) =
                vicanek_biquad_coefficients(6.0, 1.0, 0.01, ft, 48_000.0);
            assert!(
                [b0, b1, b2, a0, a1, a2].iter().all(|v| v.is_finite()),
                "non-finite fallback coeffs for {ft:?}"
            );
        }
    }

    #[test]
    fn workspace_full_and_single_band_match_predict_eq_response() {
        let sr = 48_000.0;
        let freqs: Vec<f64> = (0..128)
            .map(|i| {
                if i == 0 {
                    0.0
                } else if i == 127 {
                    0.5 * sr
                } else {
                    20.0 * ((sr * 0.49) / 20.0_f64).powf((i - 1) as f64 / 125.0)
                }
            })
            .collect();
        let centers = [
            80.0, 160.0, 320.0, 640.0, 1_280.0, 2_560.0, 5_120.0, 8_000.0, 12_000.0, 16_000.0,
        ];
        let gains = [2.5, -3.0, 1.8, -0.5, 0.0, 4.2, -2.1, 1.1, -1.7, 3.3];
        let qs = [0.75, 1.2, 1.8, 2.5, 1.0, 2.2, 1.4, 3.0, 1.6, 0.8];

        let mut ws = EqResponseWorkspace::new(&freqs, sr, gains.len());
        let mut out = vec![0.0_f64; freqs.len()];
        ws.eval_legacy_full_into(&gains, &qs, &centers, &mut out);
        let expected =
            predict_eq_response(&freqs, &gains, &qs, &centers, None, None, None, sr).unwrap();
        for (&a, &b) in out.iter().zip(expected.iter()) {
            assert!((a - b).abs() < 1.0e-12, "workspace mismatch: {a} vs {b}");
        }

        ws.set_baseline_legacy(&gains, &qs, &centers);
        let mut pert_gains = gains;
        pert_gains[3] = 3.7;
        ws.eval_single_band_perturbed(3, pert_gains[3], qs[3], centers[3], &mut out);
        let expected_pert =
            predict_eq_response(&freqs, &pert_gains, &qs, &centers, None, None, None, sr).unwrap();
        for (&a, &b) in out.iter().zip(expected_pert.iter()) {
            assert!((a - b).abs() < 1.0e-12, "single-band mismatch: {a} vs {b}");
        }
    }
}
