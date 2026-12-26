//! ITU-R BS.1770-4 / EBU R128 loudness measurement
//!
//! Implements momentary loudness integration (400 ms) for real-time control
//! with a zero-allocation, O(1) sliding window over 40 x 10 ms energy slots.
//!
//! # Usage
//!
//! ```
//! use mic_eq_core::dsp::loudness::LoudnessMeter;
//!
//! let mut meter = LoudnessMeter::new(48000).unwrap();
//! let audio_samples = vec![0.0f32; 480]; // 10ms at 48kHz
//! meter.process(&audio_samples);
//! let lufs = meter.loudness_momentary();
//! ```

use std::f64::consts::PI;
use thiserror::Error;

const MOMENTARY_SLOTS: usize = 40;
/// Flush recursive filter state well above `f64::MIN_POSITIVE` so callers
/// without hardware FTZ/DAZ never hit x86 subnormal stalls.
const DENORMAL_FLOOR: f64 = 1e-100;

/// Errors related to loudness measurement
#[derive(Debug, Error)]
pub enum LoudnessError {
    #[error("Failed to initialize loudness meter: {0}")]
    InitError(String),

    #[error("Invalid sample rate: {0}")]
    InvalidSampleRate(u32),
}

fn validate_sample_rate(sample_rate: u32) -> Result<(), LoudnessError> {
    if ![
        8000, 16000, 32000, 44100, 48000, 88200, 96000, 176400, 192000,
    ]
    .contains(&sample_rate)
    {
        return Err(LoudnessError::InvalidSampleRate(sample_rate));
    }
    Ok(())
}

/// Apply the fixed 48 kHz analysis K-weighting filters to an offline mono capture.
pub(crate) fn k_weighted_48k_inplace(samples: &mut [f64]) {
    // These normalized coefficients are shared by every analysis caller. Keep
    // the zero-state, DF-II-transposed arithmetic order of the SciPy reference.
    const STAGES: [([f64; 3], [f64; 3]); 2] = [
        (
            [1.53512485958697, -2.69169618940638, 1.19839281085285],
            [1.0, -1.69065929318241, 0.73248077421585],
        ),
        ([1.0, -2.0, 1.0], [1.0, -1.99004745483398, 0.99007225036621]),
    ];
    for (b, a) in STAGES {
        let mut delay = [0.0_f64; 2];
        for sample in samples.iter_mut() {
            let input = *sample;
            let output = delay[0] + b[0] * input;
            delay[0] = delay[1] + input * b[1] - output * a[1];
            delay[1] = input * b[2] - output * a[2];
            *sample = output;
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct KWeightStage {
    b0: f64,
    b1: f64,
    b2: f64,
    a1: f64,
    a2: f64,
    z1: f64,
    z2: f64,
}

impl KWeightStage {
    #[inline]
    fn process(&mut self, input: f64) -> f64 {
        let output = self.z1 + self.b0 * input;
        let next_z1 = self.z2 + self.b1 * input - self.a1 * output;
        let next_z2 = self.b2 * input - self.a2 * output;
        self.z1 = if next_z1.abs() < DENORMAL_FLOOR {
            0.0
        } else {
            next_z1
        };
        self.z2 = if next_z2.abs() < DENORMAL_FLOOR {
            0.0
        } else {
            next_z2
        };
        output
    }

    #[inline]
    fn reset(&mut self) {
        self.z1 = 0.0;
        self.z2 = 0.0;
    }
}

/// Compute ITU-R BS.1770-4 / `ebur128`-exact K-weighting biquad stages for any
/// positive sample rate.
#[allow(non_snake_case)]
fn k_weight_stages_for_rate(sample_rate: u32) -> (KWeightStage, KWeightStage) {
    let rate = sample_rate as f64;

    // Stage 1: +4 dB high-shelf head-model pre-filter.
    let f0 = 1_681.974_450_955_533;
    let G = 3.999_843_853_973_347;
    let Q = 0.707_175_236_955_419_6;
    let K = (PI * f0 / rate).tan();
    let Vh = 10.0_f64.powf(G / 20.0);
    let Vb = Vh.powf(0.499_666_774_154_541_6);
    let a0 = 1.0 + K / Q + K * K;
    let stage1 = KWeightStage {
        b0: (Vh + Vb * K / Q + K * K) / a0,
        b1: 2.0 * (K * K - Vh) / a0,
        b2: (Vh - Vb * K / Q + K * K) / a0,
        a1: 2.0 * (K * K - 1.0) / a0,
        a2: (1.0 - K / Q + K * K) / a0,
        z1: 0.0,
        z2: 0.0,
    };

    // Stage 2: RLB high-pass weighting filter.
    let f0 = 38.135_470_876_024_44;
    let Q = 0.500_327_037_323_877_3;
    let K = (PI * f0 / rate).tan();
    let a0 = 1.0 + K / Q + K * K;
    let stage2 = KWeightStage {
        b0: 1.0,
        b1: -2.0,
        b2: 1.0,
        a1: 2.0 * (K * K - 1.0) / a0,
        a2: (1.0 - K / Q + K * K) / a0,
        z1: 0.0,
        z2: 0.0,
    };

    (stage1, stage2)
}

/// EBU R128 loudness meter
///
/// Measures momentary loudness (400 ms sliding window) with ITU-R BS.1770-4
/// K-weighting in O(1) time per sample and zero heap allocations.
pub struct LoudnessMeter {
    stage1: KWeightStage,
    stage2: KWeightStage,
    /// Mean-free energy (sum of squares) for each completed 10 ms slot.
    slot_energies: [f64; MOMENTARY_SLOTS],
    /// Index of the oldest slot (next to be overwritten).
    slot_idx: usize,
    /// Samples accumulated in the current partial 10 ms slot.
    slot_samples: usize,
    /// Sum of squared K-weighted samples in the current partial 10 ms slot.
    slot_energy: f64,
    /// Samples per 10 ms slot (`40 * slot_len == 400 ms`).
    slot_len: usize,
    /// Total samples in the 400 ms integration window (`40 * slot_len`).
    window_frames: usize,
    /// Sample rate
    sample_rate: u32,
    /// Current momentary loudness (LUFS)
    current_lufs: f32,
    /// Blocks the underlying meter rejected; reported instead of printed
    /// because `process` runs inside the realtime chain.
    processing_failures: u64,
}

impl LoudnessMeter {
    /// Create a new loudness meter
    ///
    /// # Arguments
    /// * `sample_rate` - Audio sample rate in Hz
    ///
    /// # Returns
    /// * `Ok(LoudnessMeter)` - Loudness meter ready for use
    /// * `Err(LoudnessError)` - If initialization fails
    pub fn new(sample_rate: u32) -> Result<Self, LoudnessError> {
        validate_sample_rate(sample_rate)?;

        let (stage1, stage2) = k_weight_stages_for_rate(sample_rate);
        let slot_len = ((sample_rate as usize + 50) / 100).max(1);
        let window_frames = slot_len * MOMENTARY_SLOTS;

        Ok(Self {
            stage1,
            stage2,
            slot_energies: [0.0; MOMENTARY_SLOTS],
            slot_idx: 0,
            slot_samples: 0,
            slot_energy: 0.0,
            slot_len,
            window_frames,
            sample_rate,
            current_lufs: -100.0, // Start with very low loudness
            processing_failures: 0,
        })
    }

    /// Process audio samples and update loudness measurement
    ///
    /// # Arguments
    /// * `samples` - Audio samples (interleaved mono)
    pub fn process(&mut self, samples: &[f32]) {
        if samples.is_empty() {
            return;
        }

        let slot_len = self.slot_len;
        let mut slot_energy = self.slot_energy;
        let mut slot_samples = self.slot_samples;
        let mut slot_idx = self.slot_idx;

        for &sample in samples {
            let input = if sample.is_finite() {
                f64::from(sample)
            } else {
                0.0
            };
            let weighted = self.stage2.process(self.stage1.process(input));
            slot_energy += weighted * weighted;
            slot_samples += 1;
            if slot_samples == slot_len {
                self.slot_energies[slot_idx] = slot_energy;
                slot_idx += 1;
                if slot_idx == MOMENTARY_SLOTS {
                    slot_idx = 0;
                }
                slot_energy = 0.0;
                slot_samples = 0;
            }
        }

        self.slot_energy = slot_energy;
        self.slot_samples = slot_samples;
        self.slot_idx = slot_idx;

        // Re-sum 40 fixed f64 slots once per block to stay drift-free and O(1).
        let mut total_energy = slot_energy;
        for (idx, &energy) in self.slot_energies.iter().enumerate() {
            if idx == slot_idx {
                if slot_samples > 0 {
                    // Fraction of the oldest slot still inside the 400 ms window.
                    let remaining_frac = (slot_len - slot_samples) as f64 / slot_len as f64;
                    total_energy += energy * remaining_frac;
                } else {
                    total_energy += energy;
                }
            } else {
                total_energy += energy;
            }
        }

        let mean_sq = total_energy / self.window_frames as f64;
        self.current_lufs = if mean_sq <= 0.0 {
            f32::NEG_INFINITY
        } else {
            (10.0 * mean_sq.log10() - 0.691) as f32
        };
    }

    /// Get current momentary loudness in LUFS
    ///
    /// Returns the loudness measured over the last 400ms.
    pub fn loudness_momentary(&self) -> f32 {
        self.current_lufs
    }

    /// Number of audio blocks the meter rejected since creation.
    pub fn processing_failures(&self) -> u64 {
        self.processing_failures
    }

    /// Get sample rate
    pub fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    /// Reset loudness meter state in place; the DSP loop calls this on a
    /// processing-path change, so it must not allocate.
    pub fn reset(&mut self) {
        self.stage1.reset();
        self.stage2.reset();
        self.slot_energies = [0.0; MOMENTARY_SLOTS];
        self.slot_idx = 0;
        self.slot_samples = 0;
        self.slot_energy = 0.0;
        self.current_lufs = -100.0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_loudness_meter_creation() {
        let meter = LoudnessMeter::new(48000);
        assert!(meter.is_ok());
    }

    #[test]
    fn test_loudness_meter_invalid_sample_rate() {
        let meter = LoudnessMeter::new(12345);
        assert!(meter.is_err());
    }

    #[test]
    fn test_loudness_meter_silence() {
        let mut meter = LoudnessMeter::new(48000).unwrap();
        let silence = vec![0.0f32; 48000]; // 1 second of silence
        meter.process(&silence);

        // Silence should have very low loudness
        let lufs = meter.loudness_momentary();
        assert!(lufs < -50.0, "Silence loudness too high: {}", lufs);
    }

    #[test]
    fn test_loudness_meter_tone() {
        let mut meter = LoudnessMeter::new(48000).unwrap();

        // Generate 1kHz tone at -20 dBFS
        let tone: Vec<f32> = (0..48000)
            .map(|i| {
                let phase = 2.0 * std::f32::consts::PI * 1000.0 * (i as f32 / 48000.0);
                0.1 * phase.sin() // -20 dBFS
            })
            .collect();

        meter.process(&tone);

        // -20 dBFS tone should be around -20 to -25 LUFS
        let lufs = meter.loudness_momentary();
        assert!(
            lufs > -30.0 && lufs < -10.0,
            "Tone loudness out of range: {}",
            lufs
        );
    }

    #[test]
    fn test_loudness_meter_reset_restores_idle_state() {
        let mut meter = LoudnessMeter::new(48_000).unwrap();
        let tone = vec![0.1_f32; 48_000];
        meter.process(&tone);

        meter.reset();

        assert_eq!(meter.loudness_momentary(), -100.0);
    }

    #[test]
    fn reset_clears_the_measurement_state_like_a_new_meter() {
        let loud = vec![0.5_f32; 48_000];
        let tone: Vec<f32> = (0..9_600)
            .map(|i| 0.1 * (2.0 * std::f32::consts::PI * 1_000.0 * i as f32 / 48_000.0).sin())
            .collect();
        let mut reused = LoudnessMeter::new(48_000).unwrap();
        reused.process(&loud);
        reused.reset();
        let mut fresh = LoudnessMeter::new(48_000).unwrap();
        for block in tone.chunks(480) {
            reused.process(block);
            fresh.process(block);
            assert_eq!(reused.loudness_momentary(), fresh.loudness_momentary());
        }
        assert!(fresh.loudness_momentary() > -30.0);
    }

    #[test]
    fn supports_176_4khz_and_192khz_sample_rates() {
        for sample_rate in [176_400_u32, 192_000] {
            let mut meter =
                LoudnessMeter::new(sample_rate).expect("meter should accept high sample rates");
            let tone: Vec<f32> = (0..sample_rate as usize)
                .map(|i| {
                    let phase =
                        2.0 * std::f32::consts::PI * 1000.0 * (i as f32 / sample_rate as f32);
                    0.1 * phase.sin() // -20 dBFS peak
                })
                .collect();
            meter.process(&tone);
            let lufs = meter.loudness_momentary();
            assert!(
                lufs > -30.0 && lufs < -10.0,
                "rate={sample_rate} unexpected LUFS: {lufs}"
            );
            assert_eq!(meter.processing_failures(), 0);
        }
    }

    #[test]
    fn matches_ebur128_momentary_across_supported_sample_rates() {
        for sample_rate in [
            8_000_u32, 16_000, 32_000, 44_100, 48_000, 88_200, 96_000, 176_400, 192_000,
        ] {
            let mut meter = LoudnessMeter::new(sample_rate).unwrap();
            let mut reference = ebur128::EbuR128::new(1, sample_rate, ebur128::Mode::M).unwrap();
            let len = sample_rate as usize; // 1.0 s (> 400 ms window)
            let tone: Vec<f32> = (0..len)
                .map(|i| {
                    let t = i as f64 / f64::from(sample_rate);
                    (0.18 * (2.0 * PI * 300.0 * t).sin() + 0.12 * (2.0 * PI * 1_500.0 * t).sin())
                        as f32
                })
                .collect();
            let block_len = (sample_rate as usize / 100).max(1);
            crate::test_alloc::assert_no_allocations("LoudnessMeter::process", || {
                for chunk in tone.chunks(block_len) {
                    meter.process(chunk);
                }
            });
            reference.add_frames_f32(&tone).unwrap();
            let expected = reference.loudness_momentary().unwrap() as f32;
            let actual = meter.loudness_momentary();
            assert!(
                (actual - expected).abs() < 0.05,
                "rate={sample_rate}: actual={actual} expected={expected}"
            );
        }
    }
}
