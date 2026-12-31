//! Zero-allocation real-time mono sinc resampler built on `rubato::Async`.
//!
//! Uses AudioForge's verified product resampler profile (128-tap Blackman window,
//! cubic interpolation, 256x oversampling, 128-frame chunks) so 44.1 kHz, 96 kHz,
//! and other non-48 kHz capture endpoints run the full 48 kHz neural & AEC3 DSP
//! chain with flat passband response and zero heap allocations in RT callbacks.

use rubato::audioadapter_buffers::direct::SequentialSlice;
use rubato::{
    calculate_cutoff, Async, FixedAsync, Resampler, SincInterpolationParameters,
    SincInterpolationType, WindowFunction,
};

/// Canonical resampler chunk size matching `rust-core` (`RESAMPLER_CHUNK_SIZE`).
pub const RESAMPLER_CHUNK_SIZE: usize = 128;

/// Canonical sinc filter length matching `rust-core` (`PRODUCT_RESAMPLER_SINC_LEN`).
pub const PRODUCT_RESAMPLER_SINC_LEN: usize = 128;

/// Preallocated mono `f32 -> f32` streaming sinc resampler.
///
/// All buffers are allocated once in [`Self::new`] (setup only). Every runtime
/// call (`push_and_process`, `pop_into`, `prime_output_silence`, `reset`) is
/// strictly lock-free and zero-allocation.
pub struct MonoSincResampler {
    resampler: Async<f64>,
    in_ring: Vec<f64>,
    in_head: usize,
    in_len: usize,
    in_chunk: [f64; RESAMPLER_CHUNK_SIZE],
    out_buf: Vec<f64>,
    out_ring: Vec<f32>,
    out_head: usize,
    out_len: usize,
    output_delay: usize,
}

impl MonoSincResampler {
    /// Allocate and configure a streaming mono resampler from `input_rate` to `output_rate`.
    pub fn new(input_rate: u32, output_rate: u32, max_block_frames: usize) -> Result<Self, String> {
        let in_rate = input_rate.max(8_000);
        let out_rate = output_rate.max(8_000);
        let ratio = f64::from(out_rate) / f64::from(in_rate);
        let window = WindowFunction::Blackman;
        let params = SincInterpolationParameters {
            sinc_len: PRODUCT_RESAMPLER_SINC_LEN,
            f_cutoff: Some(calculate_cutoff(PRODUCT_RESAMPLER_SINC_LEN, window)),
            interpolation: SincInterpolationType::Cubic,
            oversampling_factor: 256,
            window,
        };
        let resampler = Async::<f64>::new_sinc(
            ratio,
            1.2,
            &params,
            RESAMPLER_CHUNK_SIZE,
            1,
            FixedAsync::Input,
        )
        .map_err(|e| e.to_string())?;
        let output_delay = resampler.output_delay();
        let max_out_per_chunk = resampler.output_frames_max().max(1);
        let out_buf = vec![0.0_f64; max_out_per_chunk];

        let block = max_block_frames.max(RESAMPLER_CHUNK_SIZE);
        let in_cap = block.saturating_add(RESAMPLER_CHUNK_SIZE * 4).max(2_048);
        let scaled_block = ((block as u64).saturating_mul(u64::from(out_rate)))
            .div_ceil(u64::from(in_rate)) as usize;
        let out_cap = scaled_block
            .saturating_mul(2)
            .saturating_add(max_out_per_chunk * 4)
            .max(4_096);

        Ok(Self {
            resampler,
            in_ring: vec![0.0_f64; in_cap],
            in_head: 0,
            in_len: 0,
            in_chunk: [0.0_f64; RESAMPLER_CHUNK_SIZE],
            out_buf,
            out_ring: vec![0.0_f32; out_cap],
            out_head: 0,
            out_len: 0,
            output_delay,
        })
    }

    /// Compute the exact host-rate output silence cushion needed for a
    /// `host_rate -> engine_rate -> host_rate` streaming pair so that EVERY
    /// host block (including block 0) has zero underruns across chunk and
    /// initial FIR delay-line fill boundaries.
    pub fn roundtrip_cushion_samples(
        in_resampler: &Self,
        out_resampler: &Self,
        host_rate: u32,
        engine_rate: u32,
    ) -> usize {
        let host = u64::from(host_rate.max(8_000));
        let eng = u64::from(engine_rate.max(8_000));
        let in_chunk_host = RESAMPLER_CHUNK_SIZE;
        let out_chunk_host = (RESAMPLER_CHUNK_SIZE as u64 * host).div_ceil(eng) as usize;
        let in_delay_host =
            (in_resampler.output_delay_samples() as u64 * host).div_ceil(eng) as usize;
        let out_delay_host = out_resampler.output_delay_samples();
        in_chunk_host + out_chunk_host + in_delay_host + out_delay_host + 16
    }

    /// Algorithmic filter delay in output-rate samples.
    #[inline]
    pub fn output_delay_samples(&self) -> usize {
        self.output_delay
    }

    /// Number of resampled output samples currently available to pop.
    #[inline]
    pub fn available(&self) -> usize {
        self.out_len
    }

    /// Clear internal filter history and FIFO rings without reallocating.
    pub fn reset(&mut self) {
        self.resampler.reset();
        self.in_head = 0;
        self.in_len = 0;
        self.out_head = 0;
        self.out_len = 0;
    }

    /// Pre-seed `samples` zeros into the output ring to guarantee zero mid-stream
    /// underruns across chunk-size boundaries.
    #[inline]
    pub fn prime_output_silence(&mut self, samples: usize) {
        let cap = self.out_ring.len();
        let count = samples.min(cap.saturating_sub(self.out_len));
        for i in 0..count {
            let idx = (self.out_head + self.out_len + i) % cap;
            self.out_ring[idx] = 0.0;
        }
        self.out_len += count;
    }

    /// Push input samples and process all complete 128-sample chunks (zero allocation).
    #[inline]
    pub fn push_and_process(&mut self, samples: &[f32]) {
        let in_cap = self.in_ring.len();
        let out_cap = self.out_ring.len();
        let mut cursor = 0;

        while cursor < samples.len() {
            let free_in = in_cap.saturating_sub(self.in_len);
            if free_in == 0 {
                // Prevent infinite loop if output ring is also saturated.
                if !self.step_one_chunk(out_cap) {
                    break;
                }
                continue;
            }
            let take = (samples.len() - cursor).min(free_in);
            for (i, &s) in samples[cursor..cursor + take].iter().enumerate() {
                let idx = (self.in_head + self.in_len + i) % in_cap;
                self.in_ring[idx] = if s.is_finite() { f64::from(s) } else { 0.0 };
            }
            self.in_len += take;
            cursor += take;

            while self.in_len >= RESAMPLER_CHUNK_SIZE {
                if !self.step_one_chunk(out_cap) {
                    break;
                }
            }
        }
    }

    #[inline]
    fn step_one_chunk(&mut self, out_cap: usize) -> bool {
        let max_out = self.out_buf.len();
        if out_cap.saturating_sub(self.out_len) < max_out {
            return false;
        }
        let in_cap = self.in_ring.len();
        for (i, dst) in self.in_chunk.iter_mut().enumerate() {
            let idx = (self.in_head + i) % in_cap;
            *dst = self.in_ring[idx];
        }
        self.in_head = (self.in_head + RESAMPLER_CHUNK_SIZE) % in_cap;
        self.in_len -= RESAMPLER_CHUNK_SIZE;
        if self.in_len == 0 {
            self.in_head = 0;
        }

        let Ok(in_adapter) = SequentialSlice::new(&self.in_chunk[..], 1, RESAMPLER_CHUNK_SIZE)
        else {
            return false;
        };
        let Ok(mut out_adapter) = SequentialSlice::new_mut(&mut self.out_buf[..], 1, max_out)
        else {
            return false;
        };
        let Ok((_used_in, produced_out)) =
            self.resampler
                .process_into_buffer(&in_adapter, &mut out_adapter, None)
        else {
            return false;
        };
        let count = produced_out
            .min(self.out_buf.len())
            .min(out_cap.saturating_sub(self.out_len));
        for (i, &s) in self.out_buf.iter().take(count).enumerate() {
            let idx = (self.out_head + self.out_len + i) % out_cap;
            self.out_ring[idx] = if s.is_finite() { s as f32 } else { 0.0 };
        }
        self.out_len += count;
        true
    }

    /// Pop up to `out.len()` resampled output samples (zero allocation).
    #[inline]
    pub fn pop_into(&mut self, out: &mut [f32]) -> usize {
        let cap = self.out_ring.len();
        let count = out.len().min(self.out_len);
        for (i, dst) in out.iter_mut().take(count).enumerate() {
            let idx = (self.out_head + i) % cap;
            *dst = self.out_ring[idx];
        }
        self.out_head = (self.out_head + count) % cap;
        self.out_len -= count;
        if self.out_len == 0 {
            self.out_head = 0;
        }
        count
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_alloc::assert_no_allocations;

    #[test]
    fn roundtrip_44100_to_48000_is_zero_alloc_and_preserves_tone() {
        for (rate, block_size) in [
            (44_100_u32, 441_usize),
            (44_100, 256),
            (96_000, 480),
            (16_000, 160),
        ] {
            let mut up = MonoSincResampler::new(rate, 48_000, block_size).unwrap();
            let mut down = MonoSincResampler::new(48_000, rate, block_size * 4).unwrap();
            let cushion = MonoSincResampler::roundtrip_cushion_samples(&up, &down, rate, 48_000);
            down.prime_output_silence(cushion);

            let mut input = vec![0.0_f32; block_size];
            let mut mid = vec![0.0_f32; (block_size * 4).max(1024)];
            let mut output = vec![0.0_f32; block_size];
            let mut total_energy = 0.0_f64;

            assert_no_allocations("MonoSincResampler roundtrip RT loop", || {
                for block in 0..40 {
                    for (i, s) in input.iter_mut().enumerate() {
                        let n = block * block_size + i;
                        *s = 0.5
                            * (2.0 * std::f32::consts::PI * 1000.0 * n as f32 / rate as f32).sin();
                    }
                    up.push_and_process(&input);
                    let n_mid = up.pop_into(&mut mid);
                    down.push_and_process(&mid[..n_mid]);
                    let popped = down.pop_into(&mut output);
                    assert_eq!(
                        popped, block_size,
                        "rate={rate} block_size={block_size} block={block} underran"
                    );
                    if block >= 10 {
                        for &s in &output {
                            assert!(s.is_finite());
                            total_energy += f64::from(s) * f64::from(s);
                        }
                    }
                }
            });

            let rms = (total_energy / (30.0 * block_size as f64)).sqrt();
            let expected_rms = 0.5 / std::f64::consts::SQRT_2;
            assert!(
                (rms - expected_rms).abs() < 0.02,
                "rate={rate} expected rms ~{expected_rms:.4}, got {rms:.4}"
            );
        }
    }
}
