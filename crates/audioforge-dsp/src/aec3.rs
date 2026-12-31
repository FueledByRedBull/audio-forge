//! OS-agnostic, realtime-safe WebRTC AEC3 wrapper built on `sonora`.
//!
//! Only `echo_canceller` is enabled inside `sonora::AudioProcessing`; high-pass
//! filtering, noise suppression, AGC2, and level adjustment are all disabled so
//! AudioForge's own calibrated DSP chain remains untouched.
//!
//! All three suppression-mode instances (`Conservative`, `Moderate`,
//! `Aggressive`) and fixed 10 ms scratch buffers are allocated once in
//! [`Aec3Processor::new`]. Switching suppression modes, setting fixed delay
//! hints, resetting local state, analyzing render frames, and processing
//! capture frames perform zero heap allocations on the realtime path.

use sonora::config::{EchoCanceller, EchoCanceller3Config, MaxProcessingRate, Pipeline};
use sonora::{AudioProcessing, Config, StreamConfig};

/// Required sample rate for AEC3 processing (Hz).
pub const AEC3_SAMPLE_RATE: u32 = 48_000;

/// Fixed 10 ms frame length at [`AEC3_SAMPLE_RATE`].
pub const AEC3_FRAME_SIZE: usize = 480;

const MIN_FIXED_DELAY_MS: f32 = 1.0;
const MAX_FIXED_DELAY_MS: f32 = 500.0;
const NUM_MODES: usize = 3;

/// Suppression aggressiveness preset for WebRTC AEC3.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum AecSuppressionMode {
    Conservative = 0,
    Moderate = 1,
    Aggressive = 2,
}

impl AecSuppressionMode {
    /// Decode a suppression mode from its wire/config integer representation.
    pub fn from_u8(value: u8) -> Option<Self> {
        match value {
            0 => Some(Self::Conservative),
            1 => Some(Self::Moderate),
            2 => Some(Self::Aggressive),
            _ => None,
        }
    }

    const fn as_index(self) -> usize {
        self as usize
    }
}

/// Snapshot of runtime AEC3 metrics reported after each capture frame.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Aec3Metrics {
    /// Estimated Echo Return Loss Enhancement in dB (>= 0.0).
    pub erle_db: f32,
    /// Current effective delay estimate in milliseconds (>= 0.0).
    pub delay_ms: f32,
    /// Whether AEC3 actively processed the latest capture frame with render reference.
    pub active: bool,
}

struct Aec3Scratch {
    render_in: [f32; AEC3_FRAME_SIZE],
    render_out: [f32; AEC3_FRAME_SIZE],
    capture_in: [f32; AEC3_FRAME_SIZE],
    capture_out: [f32; AEC3_FRAME_SIZE],
}

impl Aec3Scratch {
    fn new_boxed() -> Box<Self> {
        Box::new(Self {
            render_in: [0.0; AEC3_FRAME_SIZE],
            render_out: [0.0; AEC3_FRAME_SIZE],
            capture_in: [0.0; AEC3_FRAME_SIZE],
            capture_out: [0.0; AEC3_FRAME_SIZE],
        })
    }

    fn clear(&mut self) {
        self.render_in.fill(0.0);
        self.render_out.fill(0.0);
        self.capture_in.fill(0.0);
        self.capture_out.fill(0.0);
    }
}

/// Pre-allocated, zero-allocation-after-init WebRTC AEC3 processor.
pub struct Aec3Processor {
    apms: [Box<AudioProcessing>; NUM_MODES],
    mode: AecSuppressionMode,
    enabled: bool,
    fixed_delay_ms: f32,
    applied_delay_ms: Option<i32>,
    render_seen: [bool; NUM_MODES],
    scratch: Box<Aec3Scratch>,
    metrics: Aec3Metrics,
}

#[inline]
fn sanitize_unit_f32(sample: f32) -> f32 {
    if sample.is_finite() {
        sample.clamp(-1.0, 1.0)
    } else {
        0.0
    }
}

fn mode_config(mode: AecSuppressionMode) -> EchoCanceller3Config {
    let mut cfg = EchoCanceller3Config::default();
    // Streams are fixed mono 48 kHz; disable stereo detection to guarantee no
    // mid-stream rebuilds or comfort-noise frees on the realtime path.
    cfg.multi_channel.detect_stereo_content = false;

    match mode {
        AecSuppressionMode::Conservative => {
            cfg.suppressor.normal_tuning.mask_lf.enr_transparent = 0.6;
            cfg.suppressor.normal_tuning.mask_lf.enr_suppress = 0.8;
            cfg.suppressor.normal_tuning.mask_lf.emr_transparent = 0.5;
            cfg.suppressor.normal_tuning.mask_hf.enr_transparent = 0.15;
            cfg.suppressor.normal_tuning.mask_hf.enr_suppress = 0.25;
            cfg.suppressor.normal_tuning.mask_hf.emr_transparent = 0.5;
            cfg.suppressor.normal_tuning.max_dec_factor_lf = 0.35;
            cfg.suppressor.normal_tuning.max_inc_factor = 2.5;
            cfg.suppressor.nearend_tuning.mask_lf.enr_transparent = 1.5;
            cfg.suppressor.nearend_tuning.mask_lf.enr_suppress = 1.8;
            cfg.suppressor.nearend_tuning.mask_lf.emr_transparent = 0.5;
            cfg.suppressor.nearend_tuning.mask_hf.enr_transparent = 0.2;
            cfg.suppressor.nearend_tuning.mask_hf.enr_suppress = 0.5;
            cfg.suppressor.nearend_tuning.mask_hf.emr_transparent = 0.5;
            cfg.suppressor.high_bands_suppression.enr_threshold = 2.0;
            cfg.ep_strength.default_gain = 0.8;
        }
        AecSuppressionMode::Moderate => {
            // Keep upstream WebRTC AEC3 defaults.
        }
        AecSuppressionMode::Aggressive => {
            cfg.suppressor.normal_tuning.mask_lf.enr_transparent = 0.15;
            cfg.suppressor.normal_tuning.mask_lf.enr_suppress = 0.25;
            cfg.suppressor.normal_tuning.mask_lf.emr_transparent = 0.15;
            cfg.suppressor.normal_tuning.mask_hf.enr_transparent = 0.04;
            cfg.suppressor.normal_tuning.mask_hf.enr_suppress = 0.06;
            cfg.suppressor.normal_tuning.mask_hf.emr_transparent = 0.15;
            cfg.suppressor.normal_tuning.max_dec_factor_lf = 0.15;
            cfg.suppressor.normal_tuning.max_inc_factor = 1.5;
            cfg.suppressor.nearend_tuning.mask_lf.enr_transparent = 0.6;
            cfg.suppressor.nearend_tuning.mask_lf.enr_suppress = 0.7;
            cfg.suppressor.nearend_tuning.mask_lf.emr_transparent = 0.2;
            cfg.suppressor.nearend_tuning.mask_hf.enr_transparent = 0.06;
            cfg.suppressor.nearend_tuning.mask_hf.enr_suppress = 0.15;
            cfg.suppressor.nearend_tuning.mask_hf.emr_transparent = 0.2;
            cfg.suppressor.high_bands_suppression.enr_threshold = 0.5;
            cfg.suppressor.high_bands_suppression.max_gain_during_echo = 0.25;
            cfg.ep_strength.default_gain = 1.5;
        }
    }

    let _ = cfg.validate();
    cfg
}

#[inline(never)]
fn build_apm(mode: AecSuppressionMode) -> Box<AudioProcessing> {
    let stream = StreamConfig::new(AEC3_SAMPLE_RATE, 1);
    let config = Config {
        pipeline: Pipeline {
            maximum_internal_processing_rate: MaxProcessingRate::Rate48kHz,
            multi_channel_render: false,
            multi_channel_capture: false,
            ..Pipeline::default()
        },
        // Disable high-pass filter, NS, AGC2, pre-amp, and level adjustment so
        // only AEC3 modifies audio.
        echo_canceller: Some(EchoCanceller {
            enforce_high_pass_filtering: false,
            ..EchoCanceller::default()
        }),
        high_pass_filter: None,
        noise_suppression: None,
        gain_controller2: None,
        pre_amplifier: None,
        capture_level_adjustment: None,
    };

    Box::new(
        AudioProcessing::builder()
            .config(config)
            .capture_config(stream)
            .render_config(stream)
            .echo_canceller3_config(mode_config(mode))
            .build(),
    )
}

impl Aec3Processor {
    /// Construct a new AEC3 processor operating at 48 kHz mono with 10 ms frames.
    ///
    /// Allocates all mode instances and fixed scratch buffers upfront so
    /// subsequent realtime calls never allocate.
    pub fn new(sample_rate: u32) -> Result<Self, String> {
        if sample_rate != AEC3_SAMPLE_RATE {
            return Err(format!(
                "AEC3 requires {AEC3_SAMPLE_RATE} Hz sample rate, got {sample_rate} Hz"
            ));
        }

        let apms = [
            build_apm(AecSuppressionMode::Conservative),
            build_apm(AecSuppressionMode::Moderate),
            build_apm(AecSuppressionMode::Aggressive),
        ];

        Ok(Self {
            apms,
            mode: AecSuppressionMode::Moderate,
            enabled: false,
            fixed_delay_ms: 0.0,
            applied_delay_ms: None,
            render_seen: [false; NUM_MODES],
            scratch: Aec3Scratch::new_boxed(),
            metrics: Aec3Metrics::default(),
        })
    }

    /// Enable or disable echo cancellation. When disabled, capture frames pass
    /// through bit-exact.
    pub fn set_enabled(&mut self, enabled: bool) {
        self.enabled = enabled;
        if !enabled {
            self.metrics.active = false;
        }
    }

    /// Returns whether echo cancellation is currently enabled.
    pub fn is_enabled(&self) -> bool {
        self.enabled
    }

    /// Select the active AEC3 suppression preset without allocating.
    pub fn set_suppression_mode(&mut self, mode: AecSuppressionMode) {
        if self.mode == mode {
            return;
        }
        self.mode = mode;
        if let Some(delay_ms) = self.applied_delay_ms {
            let _ = self.apms[mode.as_index()].set_stream_delay_ms(delay_ms);
        }
    }

    /// Configure the external stream delay hint in milliseconds.
    ///
    /// Values `<= 0.0` (or non-finite) revert to automatic delay estimation.
    /// Values `> 0.0` are clamped to `[1.0, 500.0]` ms.
    pub fn set_fixed_delay_ms(&mut self, delay_ms: f32) {
        if !delay_ms.is_finite() || delay_ms <= 0.0 {
            self.fixed_delay_ms = 0.0;
            if self.applied_delay_ms.is_some() {
                self.applied_delay_ms = None;
                for apm in &mut self.apms {
                    let _ = apm.set_stream_delay_ms(0);
                }
            }
            return;
        }

        let clamped = delay_ms.clamp(MIN_FIXED_DELAY_MS, MAX_FIXED_DELAY_MS);
        let delay_i32 = clamped.round() as i32;
        self.fixed_delay_ms = clamped;
        if self.applied_delay_ms != Some(delay_i32) {
            self.applied_delay_ms = Some(delay_i32);
            for apm in &mut self.apms {
                let _ = apm.set_stream_delay_ms(delay_i32);
            }
        }
    }

    /// Reset local scratch buffers, metrics, and render-tracking flags without
    /// allocating or rebuilding `AudioProcessing`.
    pub fn reset(&mut self) {
        self.scratch.clear();
        self.render_seen = [false; NUM_MODES];
        self.metrics = Aec3Metrics::default();
        if self.fixed_delay_ms <= 0.0 {
            self.applied_delay_ms = None;
            for apm in &mut self.apms {
                let _ = apm.set_stream_delay_ms(0);
            }
        }
    }

    /// Feed one 10 ms far-end (render/playback) reference frame into AEC3.
    pub fn analyze_render_frame(&mut self, render_480: &[f32; AEC3_FRAME_SIZE]) {
        if !self.enabled {
            return;
        }

        for (dst, &src) in self.scratch.render_in.iter_mut().zip(render_480.iter()) {
            *dst = sanitize_unit_f32(src);
        }

        let idx = self.mode.as_index();
        let src_refs: [&[f32]; 1] = [&self.scratch.render_in[..]];
        let mut dst_refs: [&mut [f32]; 1] = [&mut self.scratch.render_out[..]];
        if self.apms[idx]
            .process_render_f32(&src_refs, &mut dst_refs)
            .is_ok()
        {
            self.render_seen[idx] = true;
        }
    }

    /// Process one 10 ms near-end (capture/microphone) frame in place.
    ///
    /// When disabled, `capture_480` is left bit-exact untouched and
    /// `Aec3Metrics { active: false, .. }` is returned. When enabled without
    /// render reference (`!has_render`), non-finite samples are sanitized to
    /// `0.0` while preserving finite audio and reporting `active: false`.
    pub fn process_capture_frame(
        &mut self,
        capture_480: &mut [f32; AEC3_FRAME_SIZE],
        has_render: bool,
    ) -> Aec3Metrics {
        if !self.enabled {
            self.metrics = Aec3Metrics::default();
            return self.metrics;
        }

        if !has_render {
            for sample in capture_480.iter_mut() {
                if !sample.is_finite() {
                    *sample = 0.0;
                }
            }
            self.metrics.active = false;
            return self.metrics;
        }

        for (dst, &src) in self.scratch.capture_in.iter_mut().zip(capture_480.iter()) {
            *dst = sanitize_unit_f32(src);
        }

        let idx = self.mode.as_index();
        let src_refs: [&[f32]; 1] = [&self.scratch.capture_in[..]];
        let mut dst_refs: [&mut [f32]; 1] = [&mut self.scratch.capture_out[..]];
        if self.apms[idx]
            .process_capture_f32(&src_refs, &mut dst_refs)
            .is_err()
        {
            capture_480.copy_from_slice(&self.scratch.capture_in);
            self.metrics.active = false;
            return self.metrics;
        }

        for (dst, &src) in capture_480.iter_mut().zip(self.scratch.capture_out.iter()) {
            *dst = sanitize_unit_f32(src);
        }

        let stats = self.apms[idx].statistics();
        let erle_db = stats
            .echo_return_loss_enhancement
            .map(|v| {
                let f = v as f32;
                if f.is_finite() {
                    f.max(0.0)
                } else {
                    0.0
                }
            })
            .unwrap_or(0.0);
        let delay_ms = stats
            .delay_ms
            .map(|d| d.max(0) as f32)
            .unwrap_or(self.fixed_delay_ms);

        self.metrics = Aec3Metrics {
            erle_db,
            delay_ms,
            active: self.render_seen[idx],
        };
        self.metrics
    }

    /// Return the latest cached metrics snapshot.
    pub fn metrics(&self) -> Aec3Metrics {
        self.metrics
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::TAU;

    struct LcgNoise(u64);

    impl LcgNoise {
        fn next_f32(&mut self) -> f32 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            ((self.0 >> 40) as f32 / (1_u64 << 23) as f32) - 1.0
        }
    }

    fn rms(samples: &[f32]) -> f32 {
        if samples.is_empty() {
            return 0.0;
        }
        let energy: f64 = samples
            .iter()
            .map(|&s| {
                let v = f64::from(s);
                v * v
            })
            .sum();
        (energy / samples.len() as f64).sqrt() as f32
    }

    fn generate_far_end(len: usize) -> Vec<f32> {
        let mut rng = LcgNoise(0xA3C3_0001_5EED_CAFE);
        (0..len)
            .map(|n| {
                let t = n as f32 / AEC3_SAMPLE_RATE as f32;
                let envelope = if (t * 3.1).sin() > -0.4 { 1.0 } else { 0.05 };
                let tone = 0.25 * (TAU * 320.0 * t).sin() + 0.15 * (TAU * 1150.0 * t).sin();
                (envelope * (0.25 * rng.next_f32() + 0.35 * tone)).clamp(-0.9, 0.9)
            })
            .collect()
    }

    #[test]
    fn rejects_unsupported_sample_rate() {
        assert!(Aec3Processor::new(44_100).is_err());
        assert!(Aec3Processor::new(16_000).is_err());
        assert!(Aec3Processor::new(AEC3_SAMPLE_RATE).is_ok());
    }

    #[test]
    fn mode_from_u8_round_trips() {
        assert_eq!(
            AecSuppressionMode::from_u8(0),
            Some(AecSuppressionMode::Conservative)
        );
        assert_eq!(
            AecSuppressionMode::from_u8(1),
            Some(AecSuppressionMode::Moderate)
        );
        assert_eq!(
            AecSuppressionMode::from_u8(2),
            Some(AecSuppressionMode::Aggressive)
        );
        assert_eq!(AecSuppressionMode::from_u8(3), None);
    }

    #[test]
    fn disabled_is_bit_exact_passthrough() {
        let mut aec = Aec3Processor::new(AEC3_SAMPLE_RATE).expect("48 kHz AEC3 init");
        assert!(!aec.is_enabled());

        let original: [f32; AEC3_FRAME_SIZE] = std::array::from_fn(|i| {
            let phase = i as f32 * 0.037;
            phase.sin() * 0.42
        });
        let mut frame = original;
        let render = [0.5_f32; AEC3_FRAME_SIZE];
        aec.analyze_render_frame(&render);
        let metrics = aec.process_capture_frame(&mut frame, true);

        assert!(!metrics.active);
        assert_eq!(frame.map(f32::to_bits), original.map(f32::to_bits));
    }

    #[test]
    fn suppresses_simulated_speaker_echo_deterministically() {
        let total_frames = 250; // 2.5 seconds at 48 kHz
        let total_samples = total_frames * AEC3_FRAME_SIZE;
        let delay_samples = 1152; // 24 ms at 48 kHz
        let echo_gain = 0.45_f32;

        let far = generate_far_end(total_samples);
        let mut aec = Aec3Processor::new(AEC3_SAMPLE_RATE).expect("48 kHz AEC3 init");
        aec.set_enabled(true);

        let tail_start_frame = total_frames - 100; // last 1.0 s
        let mut raw_tail = Vec::with_capacity(100 * AEC3_FRAME_SIZE);
        let mut out_tail = Vec::with_capacity(100 * AEC3_FRAME_SIZE);
        let mut last_metrics = Aec3Metrics::default();

        for frame_idx in 0..total_frames {
            let start = frame_idx * AEC3_FRAME_SIZE;
            let render: [f32; AEC3_FRAME_SIZE] =
                far[start..start + AEC3_FRAME_SIZE].try_into().unwrap();
            let mut capture: [f32; AEC3_FRAME_SIZE] = std::array::from_fn(|i| {
                let sample_idx = start + i;
                if sample_idx >= delay_samples {
                    echo_gain * far[sample_idx - delay_samples]
                } else {
                    0.0
                }
            });

            if frame_idx >= tail_start_frame {
                raw_tail.extend_from_slice(&capture);
            }

            aec.analyze_render_frame(&render);
            last_metrics = aec.process_capture_frame(&mut capture, true);

            if frame_idx >= tail_start_frame {
                out_tail.extend_from_slice(&capture);
            }
        }

        let in_rms = rms(&raw_tail);
        let out_rms = rms(&out_tail).max(1e-9);
        let reduction_db = 20.0 * (in_rms / out_rms).log10();

        assert!(
            reduction_db >= 8.0,
            "expected >= 8.0 dB echo RMS reduction, got {reduction_db:.2} dB (in={in_rms:.5}, out={out_rms:.5})"
        );
        assert!(
            last_metrics.active,
            "expected active metrics when render is present"
        );
        assert!(
            last_metrics.erle_db > 0.0,
            "expected positive erle_db, got {:.2}",
            last_metrics.erle_db
        );
    }

    #[test]
    fn preserves_near_end_speech_during_quiet_render() {
        let total_frames = 100; // 1.0 s
        let mut aec = Aec3Processor::new(AEC3_SAMPLE_RATE).expect("48 kHz AEC3 init");
        aec.set_enabled(true);

        let silent_render = [0.0_f32; AEC3_FRAME_SIZE];
        let mut input_tail = Vec::new();
        let mut output_tail = Vec::new();

        for frame_idx in 0..total_frames {
            let start = frame_idx * AEC3_FRAME_SIZE;
            let mut capture: [f32; AEC3_FRAME_SIZE] = std::array::from_fn(|i| {
                let t = (start + i) as f32 / AEC3_SAMPLE_RATE as f32;
                0.22 * (TAU * 220.0 * t).sin()
                    + 0.14 * (TAU * 440.0 * t).sin()
                    + 0.08 * (TAU * 880.0 * t).sin()
            });

            if frame_idx >= 50 {
                input_tail.extend_from_slice(&capture);
            }
            aec.analyze_render_frame(&silent_render);
            let _ = aec.process_capture_frame(&mut capture, true);
            if frame_idx >= 50 {
                output_tail.extend_from_slice(&capture);
            }
        }

        let in_rms = rms(&input_tail);
        let out_rms = rms(&output_tail);
        assert!(
            out_rms >= in_rms * 0.7,
            "near-end speech collapsed during quiet render: in={in_rms:.5}, out={out_rms:.5}"
        );
    }

    #[test]
    fn rt_hot_path_zero_allocations() {
        let mut aec = Aec3Processor::new(AEC3_SAMPLE_RATE).expect("48 kHz AEC3 init");
        aec.set_enabled(true);

        let render: [f32; AEC3_FRAME_SIZE] = std::array::from_fn(|i| {
            0.25 * (TAU * 500.0 * i as f32 / AEC3_SAMPLE_RATE as f32).sin()
        });
        let mut capture: [f32; AEC3_FRAME_SIZE] = std::array::from_fn(|i| {
            0.15 * (TAU * 500.0 * i as f32 / AEC3_SAMPLE_RATE as f32).sin()
        });

        // Warm up all three pre-allocated modes before counting allocations.
        for mode in [
            AecSuppressionMode::Conservative,
            AecSuppressionMode::Moderate,
            AecSuppressionMode::Aggressive,
        ] {
            aec.set_suppression_mode(mode);
            for _ in 0..5 {
                aec.analyze_render_frame(&render);
                let _ = aec.process_capture_frame(&mut capture, true);
            }
        }

        crate::test_alloc::assert_no_allocations("Aec3Processor RT hot path", || {
            aec.set_enabled(true);
            aec.set_fixed_delay_ms(24.0);
            aec.set_suppression_mode(AecSuppressionMode::Conservative);
            aec.analyze_render_frame(&render);
            let _ = aec.process_capture_frame(&mut capture, true);
            aec.set_suppression_mode(AecSuppressionMode::Aggressive);
            aec.analyze_render_frame(&render);
            let _ = aec.process_capture_frame(&mut capture, true);
            aec.set_fixed_delay_ms(0.0);
            aec.set_suppression_mode(AecSuppressionMode::Moderate);
            let _ = aec.process_capture_frame(&mut capture, false);
            let _ = aec.metrics();
        });
    }

    #[test]
    fn non_finite_inputs_produce_finite_outputs() {
        let mut aec = Aec3Processor::new(AEC3_SAMPLE_RATE).expect("48 kHz AEC3 init");
        aec.set_enabled(true);

        let mut render = [0.0_f32; AEC3_FRAME_SIZE];
        render[0] = f32::NAN;
        render[1] = f32::INFINITY;
        render[2] = f32::NEG_INFINITY;
        render[3] = 4.5;

        let mut capture = [0.1_f32; AEC3_FRAME_SIZE];
        capture[0] = f32::NAN;
        capture[1] = f32::INFINITY;
        capture[2] = f32::NEG_INFINITY;
        capture[3] = -9.0;

        aec.analyze_render_frame(&render);
        let metrics = aec.process_capture_frame(&mut capture, true);
        assert!(capture
            .iter()
            .all(|s| s.is_finite() && (-1.0..=1.0).contains(s)));
        assert!(metrics.erle_db.is_finite());
        assert!(metrics.delay_ms.is_finite());

        // Also sanitize non-finite inputs when render is absent.
        capture[4] = f32::NAN;
        let metrics_no_render = aec.process_capture_frame(&mut capture, false);
        assert!(!metrics_no_render.active);
        assert!(capture.iter().all(|s| s.is_finite()));
    }
}
