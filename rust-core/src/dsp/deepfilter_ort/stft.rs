//! Allocation-free DeepFilterNet3 STFT, ERB filterbank, feature normalization,
//! deep filtering, and post-filter primitives.
//!
//! Ported from upstream `libDF/src/lib.rs` (commit `d375b2d8309e0935d165700c91da9de862a99c31`)
//! for mono 48 kHz processing with pre-allocated scratch buffers so steady-state
//! frame processing performs zero heap allocations.

use std::sync::Arc;

use realfft::num_complex::Complex32;
use realfft::{ComplexToReal, RealFftPlanner, RealToComplex};

pub const SAMPLE_RATE: usize = 48_000;
pub const FFT_SIZE: usize = 960;
pub const HOP_SIZE: usize = 480;
pub const N_FREQS: usize = FFT_SIZE / 2 + 1;
pub const NB_ERB: usize = 32;
pub const MIN_NB_ERB_FREQS: usize = 2;
pub const NB_DF: usize = 96;

pub const MEAN_NORM_INIT: [f32; 2] = [-60.0, -90.0];
pub const UNIT_NORM_INIT: [f32; 2] = [0.001, 0.0001];

#[inline]
pub(crate) fn freq2erb(freq_hz: f32) -> f32 {
    9.265 * (freq_hz / (24.7 * 9.265)).ln_1p()
}

#[inline]
pub(crate) fn erb2freq(n_erb: f32) -> f32 {
    24.7 * 9.265 * ((n_erb / 9.265).exp() - 1.0)
}

/// Compute the number of FFT frequency bins belonging to each ERB band.
///
/// Matches upstream `libDF::erb_fb` and guarantees the band widths sum to
/// `fft_size / 2 + 1`.
pub fn erb_fb(sr: usize, fft_size: usize, nb_bands: usize, min_nb_freqs: usize) -> Vec<usize> {
    assert!(nb_bands > 0, "nb_bands must be positive");
    let n_freqs = fft_size / 2 + 1;
    let nyq_freq = sr / 2;
    let freq_width = sr as f32 / fft_size as f32;
    let erb_low = freq2erb(0.0);
    let erb_high = freq2erb(nyq_freq as f32);
    let mut erb = vec![0usize; nb_bands];
    let step = (erb_high - erb_low) / nb_bands as f32;
    let min_nb_freqs = min_nb_freqs as i32;
    let mut prev_freq = 0usize;
    let mut freq_over = 0i32;
    for (i, band) in erb.iter_mut().enumerate() {
        let f = erb2freq(erb_low + (i + 1) as f32 * step);
        let fb = (f / freq_width).round() as usize;
        let mut nb_freqs = fb as i32 - prev_freq as i32 - freq_over;
        if nb_freqs < min_nb_freqs {
            freq_over = min_nb_freqs - nb_freqs;
            nb_freqs = min_nb_freqs;
        } else {
            freq_over = 0;
        }
        *band = nb_freqs.max(0) as usize;
        prev_freq = fb;
    }
    erb[nb_bands - 1] += 1; // Include Nyquist bin for fft_size / 2 + 1 bins.
    let total = erb.iter().sum::<usize>();
    if total > n_freqs {
        erb[nb_bands - 1] -= total - n_freqs;
    } else if total < n_freqs {
        erb[nb_bands - 1] += n_freqs - total;
    }
    debug_assert_eq!(erb.iter().sum::<usize>(), n_freqs);
    erb
}

/// Compute average complex band correlation (power when `x` and `p` alias).
pub fn compute_band_corr(out: &mut [f32], x: &[Complex32], p: &[Complex32], erb_fb: &[usize]) {
    debug_assert_eq!(erb_fb.len(), out.len());
    out.fill(0.0);
    let mut bcsum = 0usize;
    for (&band_size, out_b) in erb_fb.iter().zip(out.iter_mut()) {
        if band_size == 0 {
            continue;
        }
        let k = 1.0 / band_size as f32;
        let mut acc = 0.0f32;
        for j in 0..band_size {
            let idx = bcsum + j;
            acc += (x[idx].re * p[idx].re + x[idx].im * p[idx].im) * k;
        }
        *out_b = acc;
        bcsum += band_size;
    }
}

/// Exponential ERB mean normalization matching `libDF::band_mean_norm_erb`.
pub fn band_mean_norm_erb(xs: &mut [f32], state: &mut [f32], alpha: f32) {
    debug_assert_eq!(xs.len(), state.len());
    let one_minus_alpha = 1.0 - alpha;
    for (x, s) in xs.iter_mut().zip(state.iter_mut()) {
        *s = *x * one_minus_alpha + *s * alpha;
        *x = (*x - *s) / 40.0;
    }
}

/// Exponential complex unit normalization with AudioForge's `f32::MIN_POSITIVE`
/// floor so sustained digital silence under FTZ/DAZ never divides by zero.
pub fn band_unit_norm(xs: &mut [Complex32], state: &mut [f32], alpha: f32) {
    debug_assert_eq!(xs.len(), state.len());
    let one_minus_alpha = 1.0 - alpha;
    for (x, s) in xs.iter_mut().zip(state.iter_mut()) {
        *s = (x.norm() * one_minus_alpha + *s * alpha).max(f32::MIN_POSITIVE);
        let denom = s.sqrt();
        *x /= denom;
    }
}

/// Transposed complex unit normalization writing real bins into `out_re` and
/// imaginary bins into `out_im` directly (matching encoder `feat_spec` layout
/// `[1, 2, 1, nb_df]`).
///
/// Includes AudioForge's `f32::MIN_POSITIVE` floor so sustained digital silence
/// under FTZ/DAZ never produces `0 / sqrt(0)` NaNs.
pub fn band_unit_norm_t(
    xs: &[Complex32],
    state: &mut [f32],
    alpha: f32,
    out_re: &mut [f32],
    out_im: &mut [f32],
) {
    debug_assert_eq!(xs.len(), state.len());
    debug_assert_eq!(xs.len(), out_re.len());
    debug_assert_eq!(xs.len(), out_im.len());
    let one_minus_alpha = 1.0 - alpha;
    for (((x, s), o_re), o_im) in xs
        .iter()
        .zip(state.iter_mut())
        .zip(out_re.iter_mut())
        .zip(out_im.iter_mut())
    {
        *s = (x.norm() * one_minus_alpha + *s * alpha).max(f32::MIN_POSITIVE);
        let denom = s.sqrt();
        let inv = 1.0 / denom;
        *o_re = x.re * inv;
        *o_im = x.im * inv;
    }
}

/// Apply piecewise-constant ERB band gains across the full complex spectrum.
pub fn apply_interp_band_gain(out: &mut [Complex32], band_e: &[f32], erb_fb: &[usize]) {
    debug_assert_eq!(erb_fb.len(), band_e.len());
    let mut bcsum = 0usize;
    for (&band_size, &gain) in erb_fb.iter().zip(band_e.iter()) {
        for j in 0..band_size {
            out[bcsum + j] *= gain;
        }
        bcsum += band_size;
    }
}

/// Apply the complex deep-filter FIR over the rolling noisy spectrum ring.
///
/// `rolling_x` holds `cap_x >= df_order` frames in circular order where
/// `ring_head` points to the oldest frame (`n = 0`) and `(ring_head + n) % cap_x`
/// yields the `n`-th tap frame (`n = 0..df_order`).
/// `coefs` has C-contiguous layout `[1, nb_df, df_order, 2]` (re, im).
/// Bins `0..nb_df` of `spec_enh` are overwritten; bins `nb_df..` remain unchanged.
pub fn apply_deep_filter(
    rolling_x: &[Vec<Complex32>],
    ring_head: usize,
    coefs: &[f32],
    nb_df: usize,
    df_order: usize,
    spec_enh: &mut [Complex32],
) {
    let cap_x = rolling_x.len();
    debug_assert!(cap_x >= df_order);
    debug_assert!(spec_enh.len() >= nb_df);
    debug_assert_eq!(coefs.len(), nb_df * df_order * 2);

    let base_head = ring_head % cap_x;
    let mut tap_slots = [0usize; 16];
    let use_stack = df_order <= tap_slots.len();
    if use_stack {
        let mut idx = base_head;
        for slot in tap_slots[..df_order].iter_mut() {
            *slot = idx;
            idx += 1;
            if idx == cap_x {
                idx = 0;
            }
        }
    }

    for (f, out) in spec_enh[..nb_df].iter_mut().enumerate() {
        let mut acc = Complex32::new(0.0, 0.0);
        let f_coefs = &coefs[f * df_order * 2..(f + 1) * df_order * 2];
        if use_stack {
            for (n, &slot) in tap_slots[..df_order].iter().enumerate() {
                let base = n * 2;
                let c = Complex32::new(f_coefs[base], f_coefs[base + 1]);
                acc += rolling_x[slot][f] * c;
            }
        } else {
            let mut idx = base_head;
            for n in 0..df_order {
                let base = n * 2;
                let c = Complex32::new(f_coefs[base], f_coefs[base + 1]);
                acc += rolling_x[idx][f] * c;
                idx += 1;
                if idx == cap_x {
                    idx = 0;
                }
            }
        }
        *out = acc;
    }
}

/// Exact `libDF::post_filter` implementation (processes bins in groups of 4,
/// leaving any trailing Nyquist bin unchanged).
pub fn post_filter(noisy: &[Complex32], enh: &mut [Complex32], beta: f32) {
    let beta_p1 = beta + 1.0;
    let eps = 1e-12_f32;
    let half_pi = std::f32::consts::FRAC_PI_2;
    for (n, e) in noisy.chunks_exact(4).zip(enh.chunks_exact_mut(4)) {
        for i in 0..4 {
            let g = (e[i].norm() / (n[i].norm() + eps)).clamp(eps, 1.0);
            let inv_sin = 1.0 / (g * half_pi).sin();
            let pf = beta_p1 / (1.0 + beta * inv_sin * inv_sin);
            e[i] *= pf;
        }
    }
}

/// Pre-allocated mono STFT / ERB / feature state matching `libDF::DFState`.
#[derive(Clone)]
pub struct DfStft {
    pub sr: usize,
    pub frame_size: usize,
    pub window_size: usize,
    pub freq_size: usize,
    pub nb_df: usize,
    fft_forward: Arc<dyn RealToComplex<f32>>,
    fft_inverse: Arc<dyn ComplexToReal<f32>>,
    pub window: Vec<f32>,
    pub wnorm: f32,
    pub erb: Vec<usize>,
    analysis_mem: Vec<f32>,
    synthesis_mem: Vec<f32>,
    analysis_input_buf: Vec<f32>,
    synthesis_output_buf: Vec<f32>,
    synthesis_freq_buf: Vec<Complex32>,
    analysis_scratch: Vec<Complex32>,
    synthesis_scratch: Vec<Complex32>,
    mean_norm_state: Vec<f32>,
    unit_norm_state: Vec<f32>,
}

impl DfStft {
    pub fn new(
        sr: usize,
        fft_size: usize,
        hop_size: usize,
        nb_bands: usize,
        min_nb_freqs: usize,
        nb_df: usize,
    ) -> Self {
        assert!(hop_size > 0 && hop_size * 2 <= fft_size);
        assert!(nb_bands > 0);
        assert!(nb_df > 0 && nb_df <= fft_size / 2 + 1);

        let mut planner = RealFftPlanner::<f32>::new();
        let freq_size = fft_size / 2 + 1;
        let window_size_h = fft_size / 2;
        let fft_forward = planner.plan_fft_forward(fft_size);
        let fft_inverse = planner.plan_fft_inverse(fft_size);

        let analysis_input_buf = fft_forward.make_input_vec();
        let synthesis_output_buf = fft_inverse.make_output_vec();
        let synthesis_freq_buf = vec![Complex32::new(0.0, 0.0); freq_size];
        let analysis_scratch = fft_forward.make_scratch_vec();
        let synthesis_scratch = fft_inverse.make_scratch_vec();
        let analysis_mem = vec![0.0; fft_size - hop_size];
        let synthesis_mem = vec![0.0; fft_size - hop_size];

        let erb = erb_fb(sr, fft_size, nb_bands, min_nb_freqs);

        // Vorbis window: sin(pi/2 * sin^2(pi * (i + 0.5) / fft_size)), written
        // identically to libDF using window_size_h = fft_size / 2.
        let pi = std::f64::consts::PI;
        let mut window = vec![0.0f32; fft_size];
        for (i, w) in window.iter_mut().enumerate() {
            let sin = (0.5 * pi * (i as f64 + 0.5) / window_size_h as f64).sin();
            *w = (0.5 * pi * sin * sin).sin() as f32;
        }
        let wnorm = 1.0 / ((fft_size * fft_size) as f32 / (2 * hop_size) as f32);

        let mean_norm_state = init_ramp(MEAN_NORM_INIT[0], MEAN_NORM_INIT[1], nb_bands);
        let unit_norm_state = init_ramp(UNIT_NORM_INIT[0], UNIT_NORM_INIT[1], nb_df);

        Self {
            sr,
            frame_size: hop_size,
            window_size: fft_size,
            freq_size,
            nb_df,
            fft_forward,
            fft_inverse,
            window,
            wnorm,
            erb,
            analysis_mem,
            synthesis_mem,
            analysis_input_buf,
            synthesis_output_buf,
            synthesis_freq_buf,
            analysis_scratch,
            synthesis_scratch,
            mean_norm_state,
            unit_norm_state,
        }
    }

    pub(crate) fn clear_overlap_mem(&mut self) {
        self.analysis_mem.fill(0.0);
        self.synthesis_mem.fill(0.0);
    }

    pub fn reset(&mut self) {
        self.analysis_mem.fill(0.0);
        self.synthesis_mem.fill(0.0);
        self.analysis_input_buf.fill(0.0);
        self.synthesis_output_buf.fill(0.0);
        self.synthesis_freq_buf.fill(Complex32::new(0.0, 0.0));
        fill_ramp(
            &mut self.mean_norm_state,
            MEAN_NORM_INIT[0],
            MEAN_NORM_INIT[1],
        );
        fill_ramp(
            &mut self.unit_norm_state,
            UNIT_NORM_INIT[0],
            UNIT_NORM_INIT[1],
        );
    }

    /// Forward windowed STFT analysis into `output` (zero allocations).
    pub fn analysis(&mut self, input: &[f32], output: &mut [Complex32]) -> Result<(), String> {
        debug_assert_eq!(input.len(), self.frame_size);
        debug_assert_eq!(output.len(), self.freq_size);

        let mem_len = self.window_size - self.frame_size;
        let (buf_first, buf_second) = self.analysis_input_buf.split_at_mut(mem_len);
        let (win_first, win_second) = self.window.split_at(mem_len);
        for ((&y, &w), x) in self
            .analysis_mem
            .iter()
            .zip(win_first.iter())
            .zip(buf_first.iter_mut())
        {
            *x = y * w;
        }
        for ((&y, &w), x) in input
            .iter()
            .zip(win_second.iter())
            .zip(buf_second.iter_mut())
        {
            *x = y * w;
        }

        let analysis_split = self.analysis_mem.len() - self.frame_size;
        if analysis_split > 0 {
            self.analysis_mem.rotate_left(self.frame_size);
        }
        self.analysis_mem[analysis_split..].copy_from_slice(input);

        self.fft_forward
            .process_with_scratch(
                &mut self.analysis_input_buf,
                output,
                &mut self.analysis_scratch,
            )
            .map_err(|e| format!("DeepFilter forward FFT failed: {e:?}"))?;

        let norm = self.wnorm;
        for bin in output.iter_mut() {
            *bin *= norm;
        }
        Ok(())
    }

    /// Inverse windowed overlap-add STFT synthesis into `output` (zero allocations).
    ///
    /// Copies `input` into an internal frequency buffer so the caller's slice is
    /// never mutated. Matches `libDF` by ignoring `realfft::FftError::InputValues`
    /// (which realfft returns after finishing the transform when DC/Nyquist have
    /// a non-zero imaginary part).
    pub fn synthesis(&mut self, input: &[Complex32], output: &mut [f32]) -> Result<(), String> {
        debug_assert_eq!(input.len(), self.freq_size);
        debug_assert_eq!(output.len(), self.frame_size);

        self.synthesis_freq_buf.copy_from_slice(input);
        match self.fft_inverse.process_with_scratch(
            &mut self.synthesis_freq_buf,
            &mut self.synthesis_output_buf,
            &mut self.synthesis_scratch,
        ) {
            Ok(()) | Err(realfft::FftError::InputValues(_, _)) => {}
            Err(e) => return Err(format!("DeepFilter inverse FFT failed: {e:?}")),
        }

        for (x, &w) in self.synthesis_output_buf.iter_mut().zip(self.window.iter()) {
            *x *= w;
        }
        let (x_first, x_second) = self.synthesis_output_buf.split_at(self.frame_size);
        for ((&xi, &mem), out) in x_first
            .iter()
            .zip(self.synthesis_mem.iter())
            .zip(output.iter_mut())
        {
            *out = xi + mem;
        }

        let split = self.synthesis_mem.len() - self.frame_size;
        if split > 0 {
            self.synthesis_mem.rotate_left(self.frame_size);
        }
        let (s_first, s_second) = self.synthesis_mem.split_at_mut(split);
        let (xs_first, xs_second) = x_second.split_at(split);
        for (&xi, mem) in xs_first.iter().zip(s_first.iter_mut()) {
            *mem += xi;
        }
        s_second.copy_from_slice(xs_second);
        Ok(())
    }

    pub fn feat_erb(&mut self, input: &[Complex32], alpha: f32, output: &mut [f32]) {
        compute_band_corr(output, input, input, &self.erb);
        for o in output.iter_mut() {
            *o = (*o + 1e-10).log10() * 10.0;
        }
        band_mean_norm_erb(output, &mut self.mean_norm_state, alpha);
    }

    pub fn feat_cplx_t(
        &mut self,
        input: &[Complex32],
        alpha: f32,
        out_re: &mut [f32],
        out_im: &mut [f32],
    ) {
        band_unit_norm_t(input, &mut self.unit_norm_state, alpha, out_re, out_im);
    }

    pub fn apply_mask(&self, output: &mut [Complex32], gains: &[f32]) {
        apply_interp_band_gain(output, gains, &self.erb);
    }

    #[cfg(test)]
    pub fn mean_norm_state(&self) -> &[f32] {
        &self.mean_norm_state
    }

    #[cfg(test)]
    pub fn unit_norm_state(&self) -> &[f32] {
        &self.unit_norm_state
    }
}

impl Default for DfStft {
    fn default() -> Self {
        Self::new(
            SAMPLE_RATE,
            FFT_SIZE,
            HOP_SIZE,
            NB_ERB,
            MIN_NB_ERB_FREQS,
            NB_DF,
        )
    }
}

fn init_ramp(start: f32, end: f32, len: usize) -> Vec<f32> {
    let mut out = vec![0.0; len];
    fill_ramp(&mut out, start, end);
    out
}

fn fill_ramp(out: &mut [f32], start: f32, end: f32) {
    if out.is_empty() {
        return;
    }
    if out.len() == 1 {
        out[0] = start;
        return;
    }
    let step = (end - start) / (out.len() - 1) as f32;
    for (i, slot) in out.iter_mut().enumerate() {
        *slot = start + i as f32 * step;
    }
}
