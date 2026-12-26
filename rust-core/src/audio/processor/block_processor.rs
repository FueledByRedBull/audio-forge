use super::downstream_stages::{
    process_downstream_stages, DownstreamStageConfig, DownstreamStages,
};
use super::routing::{sanitize_and_clamp_output_inplace, sanitize_non_finite_inplace};
use crate::audio::rt::FixedAudioBuffer;
use crate::dsp::eq::{EqBandConfig, NUM_BANDS};
use crate::dsp::{
    AutoMakeupActivityInput, Compressor, DeEsser, Limiter, ParametricEQ, TruePeakDetector,
    TruePeakLimiter, WarmthProcessor,
};

#[derive(Debug, Clone, Copy)]
pub struct OfflineDspBlockStats {
    pub input_sample_peak: f32,
    pub output_sample_peak: f32,
    pub pre_limiter_true_peak: f32,
    pub true_peak_limiter_input_peak: f32,
    pub output_true_peak: f32,
    pub limiter_peak_gain_reduction_db: f32,
    pub true_peak_limiter_gain_reduction_db: f32,
    pub true_peak_limited_events: u64,
    pub compressor_gain_reduction_db: f32,
    pub deesser_gain_reduction_db: f32,
}

impl Default for OfflineDspBlockStats {
    fn default() -> Self {
        Self {
            input_sample_peak: 0.0,
            output_sample_peak: 0.0,
            pre_limiter_true_peak: 0.0,
            true_peak_limiter_input_peak: 0.0,
            output_true_peak: 0.0,
            limiter_peak_gain_reduction_db: 0.0,
            true_peak_limiter_gain_reduction_db: 0.0,
            true_peak_limited_events: 0,
            compressor_gain_reduction_db: 0.0,
            deesser_gain_reduction_db: 0.0,
        }
    }
}

/// Offline DSP chain that does not depend on CPAL streams or live ring buffers.
pub struct OfflineDspBlockProcessor {
    deesser: DeEsser,
    correction_eq: ParametricEQ,
    tone_eq: ParametricEQ,
    compressor: Compressor,
    warmth: WarmthProcessor,
    limiter: Limiter,
    true_peak_limiter: TruePeakLimiter,
    true_peak_detector: TruePeakDetector,
    pre_limiter_true_peak_detector: TruePeakDetector,
    /// Whether any block has been processed; enable changes before the first
    /// block apply instantly, later ones ramp like the live path.
    started: bool,
    /// The normal lookahead limiter is separate from the final output safety
    /// limiter so bypass can match the live path.
    normal_limiter_enabled: bool,
    output_protection_enabled: bool,
    previous_true_peak_limiter_gain_reduction_db: f64,
}

impl OfflineDspBlockProcessor {
    pub fn new(sample_rate: f64) -> Self {
        let limiter = Limiter::default_settings(sample_rate);
        let mut compressor = Compressor::new(-18.0, 3.0, 5.0, 100.0, 0.0, 6.0, sample_rate);
        compressor.set_enabled(false);
        compressor.finish_enable_transition();
        super::control::sync_compressor_limiter_ceiling(&mut compressor, limiter.ceiling_db());
        Self {
            deesser: DeEsser::new(sample_rate),
            correction_eq: ParametricEQ::new(sample_rate),
            tone_eq: ParametricEQ::new(sample_rate),
            compressor,
            warmth: WarmthProcessor::new(sample_rate),
            limiter,
            true_peak_limiter: TruePeakLimiter::default_settings(sample_rate as f32),
            true_peak_detector: TruePeakDetector::new(),
            pre_limiter_true_peak_detector: TruePeakDetector::new(),
            started: false,
            normal_limiter_enabled: true,
            output_protection_enabled: true,
            previous_true_peak_limiter_gain_reduction_db: 0.0,
        }
    }

    pub fn set_deesser_enabled(&mut self, enabled: bool) {
        self.deesser.set_enabled(enabled);
        if !self.started {
            self.deesser.finish_enable_transition();
        }
    }

    pub fn set_eq_enabled(&mut self, enabled: bool) {
        self.correction_eq.set_enabled(enabled);
        self.tone_eq.set_enabled(enabled);
    }

    pub fn set_compressor_enabled(&mut self, enabled: bool) {
        self.compressor.set_enabled(enabled);
        if !self.started {
            self.compressor.finish_enable_transition();
        }
    }

    pub fn set_warmth_enabled(&mut self, enabled: bool) {
        self.warmth.set_enabled(enabled);
        if !self.started {
            self.warmth.reset();
        }
    }

    /// Match the live limiter toggle: both stages stay in the path (and keep
    /// their delay) while limiting is disabled.
    pub fn set_limiter_enabled(&mut self, enabled: bool) {
        self.normal_limiter_enabled = true;
        self.output_protection_enabled = enabled;
        if !enabled {
            self.previous_true_peak_limiter_gain_reduction_db = 0.0;
        }
        self.limiter.set_enabled(enabled);
    }

    /// Include or skip the configured lookahead limiter stage, as the live
    /// Raw and Bypass paths do. Output safety remains controlled by
    /// `set_limiter_enabled`.
    pub fn set_normal_limiter_enabled(&mut self, enabled: bool) {
        self.normal_limiter_enabled = enabled;
    }

    pub fn eq_mut(&mut self) -> &mut ParametricEQ {
        &mut self.tone_eq
    }

    /// Access the independent microphone-correction EQ stage.
    pub fn correction_eq_mut(&mut self) -> &mut ParametricEQ {
        &mut self.correction_eq
    }

    /// Apply both EQ layers before the next block is rendered. After audio has
    /// started the bands crossfade like the live path instead of restarting.
    pub fn set_eq_layers(
        &mut self,
        correction_bands: &[EqBandConfig; NUM_BANDS],
        tone_bands: &[EqBandConfig; NUM_BANDS],
    ) {
        for index in 0..NUM_BANDS {
            self.correction_eq
                .set_band_config(index, correction_bands[index]);
            self.tone_eq.set_band_config(index, tone_bands[index]);
        }
        if !self.started {
            self.correction_eq.reset();
            self.tone_eq.reset();
        }
    }

    pub fn deesser_mut(&mut self) -> &mut DeEsser {
        &mut self.deesser
    }

    pub fn compressor_mut(&mut self) -> &mut Compressor {
        &mut self.compressor
    }

    pub fn warmth_mut(&mut self) -> &mut WarmthProcessor {
        &mut self.warmth
    }

    pub fn limiter_mut(&mut self) -> &mut Limiter {
        &mut self.limiter
    }

    pub fn true_peak_limiter_mut(&mut self) -> &mut TruePeakLimiter {
        &mut self.true_peak_limiter
    }

    pub fn latency_samples(&self) -> usize {
        let normal_latency = if self.normal_limiter_enabled {
            self.limiter.lookahead_samples()
        } else {
            0
        };
        normal_latency + self.true_peak_limiter.lookahead_samples()
    }

    pub fn process_block_with_stats<const N: usize>(
        &mut self,
        input: &mut [f32],
        output: &mut FixedAudioBuffer<f32, N>,
    ) -> OfflineDspBlockStats {
        self.process_block_with_stats_and_activity_control(input, output, None)
    }

    /// Process a block with the causal frontend evidence used by live
    /// auto-makeup control. `None` preserves the downstream-only simulator's
    /// historical RMS fallback and limiter behavior.
    pub(super) fn process_block_with_stats_and_activity_control<const N: usize>(
        &mut self,
        input: &mut [f32],
        output: &mut FixedAudioBuffer<f32, N>,
        activity: Option<AutoMakeupActivityInput>,
    ) -> OfflineDspBlockStats {
        let mut stats = OfflineDspBlockStats {
            input_sample_peak: input
                .iter()
                .map(|sample| sample.abs())
                .fold(0.0_f32, f32::max),
            ..OfflineDspBlockStats::default()
        };
        self.started = true;

        output.clear();
        let count = input.len().min(output.capacity());
        if output.extend_from_slice(&input[..count]) < count {
            return stats;
        }
        let block = output.as_mut_slice();
        sanitize_non_finite_inplace(block);

        let deesser_active = self.deesser.is_active();
        let compressor_active = self.compressor.is_active();
        let limiter_feedback_db = if compressor_active && activity.is_some() {
            let limiter_feedback = if self.normal_limiter_enabled {
                self.limiter.current_gain_reduction().abs()
            } else {
                0.0
            };
            let true_peak_feedback = if self.output_protection_enabled {
                self.previous_true_peak_limiter_gain_reduction_db
            } else {
                0.0
            };
            Some(limiter_feedback.max(true_peak_feedback))
        } else {
            None
        };
        let limiter_ceiling_db = if self.normal_limiter_enabled || self.output_protection_enabled {
            self.limiter.ceiling_db()
        } else {
            crate::config_ranges::LIMITER_CEILING_MAX_DB
        };
        super::control::sync_compressor_limiter_ceiling(&mut self.compressor, limiter_ceiling_db);
        let pre_limiter_detector = &mut self.pre_limiter_true_peak_detector;
        let pre_limiter_true_peak = &mut stats.pre_limiter_true_peak;
        process_downstream_stages(
            DownstreamStages {
                deesser: &mut self.deesser,
                correction_eq: &mut self.correction_eq,
                tone_eq: &mut self.tone_eq,
                compressor: &mut self.compressor,
                warmth: &mut self.warmth,
                limiter: &mut self.limiter,
            },
            DownstreamStageConfig {
                deesser_active,
                compressor_active,
                limiter_enabled: self.normal_limiter_enabled,
                limiter_feedback_db,
                compressor_activity: activity,
            },
            block,
            |buf| {
                *pre_limiter_true_peak = pre_limiter_detector.process_block(buf);
            },
        );
        if deesser_active {
            stats.deesser_gain_reduction_db = self.deesser.current_gain_reduction_db();
        }
        if compressor_active {
            stats.compressor_gain_reduction_db = self.compressor.block_peak_gain_reduction() as f32;
        }
        if self.normal_limiter_enabled {
            stats.limiter_peak_gain_reduction_db =
                self.limiter.peak_gain_reduction_and_reset() as f32;
        }
        if sanitize_non_finite_inplace(block) {
            self.deesser.reset();
            self.correction_eq.reset();
            self.tone_eq.reset();
            self.compressor.reset_detector_state();
            self.warmth.reset();
        }
        let output_ceiling = if self.output_protection_enabled {
            10.0_f32.powf(self.limiter.ceiling_db() as f32 / 20.0)
        } else {
            1.0
        };
        // Same order as the live output writer: ceiling first, so a re-enable
        // plans queued audio against the configured ceiling.
        if self.output_protection_enabled {
            self.true_peak_limiter.set_ceiling_linear(output_ceiling);
        }
        self.true_peak_limiter
            .set_enabled(self.output_protection_enabled);
        let true_peak_stats = self.true_peak_limiter.process_block_inplace(block);
        if self.output_protection_enabled {
            stats.true_peak_limiter_input_peak = true_peak_stats.input_true_peak;
            stats.true_peak_limiter_gain_reduction_db = true_peak_stats.max_gain_reduction_db;
            stats.true_peak_limited_events = true_peak_stats.limited_events;
            self.previous_true_peak_limiter_gain_reduction_db =
                f64::from(true_peak_stats.max_gain_reduction_db);
        } else {
            self.previous_true_peak_limiter_gain_reduction_db = 0.0;
        }

        sanitize_and_clamp_output_inplace(block, output_ceiling);

        stats.output_sample_peak = block
            .iter()
            .map(|sample| sample.abs())
            .fold(0.0_f32, f32::max);
        stats.output_true_peak = self.true_peak_detector.process_block(block);
        stats
    }

    pub fn process_block<const N: usize>(
        &mut self,
        input: &mut [f32],
        output: &mut FixedAudioBuffer<f32, N>,
    ) {
        let _stats = self.process_block_with_stats(input, output);
    }
}

#[cfg(test)]
mod block_processor_tests {
    use super::*;

    #[test]
    fn limiter_toggle_keeps_delayed_audio_in_the_timeline() {
        let mut processor = OfflineDspBlockProcessor::new(48_000.0);
        processor.set_eq_enabled(false);
        processor.eq_mut().reset();
        processor.correction_eq_mut().reset();
        let latency = processor.latency_samples();
        let level = 0.25_f32;
        let mut output = FixedAudioBuffer::<f32, 256>::new();
        let mut emitted = Vec::new();

        for enabled in [true, false, true, false] {
            processor.set_limiter_enabled(enabled);
            assert_eq!(processor.latency_samples(), latency);
            let mut block = [level; 256];
            processor.process_block_with_stats(&mut block, &mut output);
            emitted.extend_from_slice(output.as_slice());
        }

        assert!(emitted[..latency].iter().all(|sample| *sample == 0.0));
        assert!(emitted[latency..]
            .iter()
            .all(|sample| (*sample - level).abs() < 1e-5));
    }

    #[test]
    fn limiter_reenable_keeps_queued_intersample_overs_under_the_ceiling() {
        use crate::dsp::TruePeakDetector;

        let mut processor = OfflineDspBlockProcessor::new(48_000.0);
        processor.set_eq_enabled(false);
        processor.eq_mut().reset();
        processor.correction_eq_mut().reset();
        processor.limiter_mut().set_ceiling(-6.0);
        let ceiling = 10.0_f32.powf(-6.0 / 20.0);
        // 12 kHz tone: samples at 0.64, true peak 0.9.
        let block_at = |start: usize| -> Vec<f32> {
            (start..start + 480)
                .map(|n| {
                    0.9 * (std::f32::consts::PI * n as f32 / 2.0 + std::f32::consts::PI / 4.0).sin()
                })
                .collect()
        };
        let mut detector = TruePeakDetector::new();
        let mut output = FixedAudioBuffer::<f32, 480>::new();

        processor.set_limiter_enabled(false);
        for index in 0..10 {
            let mut block = block_at(index * 480);
            processor.process_block_with_stats(&mut block, &mut output);
            detector.process_block(output.as_slice());
        }
        processor.set_limiter_enabled(true);
        let mut peak = 0.0_f32;
        for index in 10..20 {
            let mut block = block_at(index * 480);
            processor.process_block_with_stats(&mut block, &mut output);
            if index == 10 {
                // The first block carries the queued audio. Skip only the
                // unlimited audio's 16-sample reconstruction tail plus the
                // detector's 128-sample latency.
                detector.process_block(&output.as_slice()[..144]);
                peak = peak.max(detector.process_block(&output.as_slice()[144..]));
            } else {
                peak = peak.max(detector.process_block(output.as_slice()));
            }
        }
        assert!(
            peak <= ceiling * 1.01,
            "true peak {peak} over ceiling {ceiling}"
        );
    }

    #[test]
    fn offline_compressor_toggle_fades_like_live_after_audio_starts() {
        let mut processor = OfflineDspBlockProcessor::new(48_000.0);
        processor.set_eq_enabled(false);
        processor.eq_mut().reset();
        processor.correction_eq_mut().reset();
        processor.set_limiter_enabled(false);
        processor.set_compressor_enabled(true);
        processor.compressor_mut().set_makeup_gain(9.0);
        let mut output = FixedAudioBuffer::<f32, 480>::new();
        for _ in 0..100 {
            let mut block = [0.3_f32; 480];
            processor.process_block_with_stats(&mut block, &mut output);
        }
        let compressed = *output.as_slice().last().unwrap();
        assert!((compressed - 0.3).abs() > 0.05, "compressed={compressed}");

        processor.set_compressor_enabled(false);
        let mut emitted = vec![compressed];
        for _ in 0..3 {
            let mut block = [0.3_f32; 480];
            processor.process_block_with_stats(&mut block, &mut output);
            emitted.extend_from_slice(output.as_slice());
        }
        let max_step = emitted
            .windows(2)
            .map(|pair| (pair[1] - pair[0]).abs())
            .fold(0.0_f32, f32::max);
        // A ramp moves a small fraction of the processed/dry difference per
        // sample; skipping the compressor would step by all of it.
        assert!(
            max_step < (compressed - 0.3).abs() / 20.0,
            "max_step={max_step}"
        );
        assert!((emitted.last().unwrap() - 0.3).abs() < 1e-4);
    }

    /// A tone at the tone EQ's band-4 frequency through the offline chain, with
    /// that band at +6 dB; at block 50 it moves to -6 dB. `reset_after_edit`
    /// reproduces the old filter-memory reset.
    fn render_offline_eq_edit(reset_after_edit: bool) -> Vec<f32> {
        use crate::test_signal::sine;
        let flat: [EqBandConfig; NUM_BANDS] = std::array::from_fn(EqBandConfig::default_for_index);
        let mut boosted = flat;
        boosted[4].gain_db = 6.0;
        let mut cut = flat;
        cut[4].gain_db = -6.0;
        let tone_hz = flat[4].frequency_hz;

        let mut processor = OfflineDspBlockProcessor::new(48_000.0);
        processor.set_limiter_enabled(false);
        processor.set_eq_enabled(true);
        processor.set_eq_layers(&flat, &boosted);
        let mut output = FixedAudioBuffer::<f32, 480>::new();
        let mut emitted = Vec::new();
        for block_index in 0..100 {
            if block_index == 50 {
                processor.set_eq_layers(&flat, &cut);
                if reset_after_edit {
                    processor.eq_mut().reset();
                    processor.correction_eq_mut().reset();
                }
            }
            let mut block: [f32; 480] =
                std::array::from_fn(|i| sine(tone_hz, 0.2, 48_000.0, block_index * 480 + i));
            processor.process_block_with_stats(&mut block, &mut output);
            emitted.extend_from_slice(output.as_slice());
        }
        emitted
    }

    #[test]
    fn offline_eq_edit_after_audio_starts_crossfades_like_live() {
        use crate::test_signal::max_residual;
        let tones = [EqBandConfig::default_for_index(4).frequency_hz];
        let crossfaded = render_offline_eq_edit(false);
        let restarted = render_offline_eq_edit(true);
        let edit = 50 * 480;
        let window = (edit, edit + 9_600);
        let click = max_residual(&crossfaded, &tones, 48_000.0, window.0, window.1);
        let restart = max_residual(&restarted, &tones, 48_000.0, window.0, window.1);
        // Measured 0.0031; the reset left 0.0345.
        assert!(
            click < 0.25 * restart,
            "EQ edit residual {click}, reset restart {restart}"
        );

        // Steady state: identical before the edit, and 0.25 s after it within
        // 1e-5 of the restarted render, whose filters settled on the same target.
        assert_eq!(crossfaded[..edit], restarted[..edit]);
        for n in edit + 12_000..crossfaded.len() {
            assert!(
                (crossfaded[n] - restarted[n]).abs() < 1e-5,
                "sample {n}: {} vs {}",
                crossfaded[n],
                restarted[n]
            );
        }
    }

    #[test]
    fn activity_control_reaches_offline_compressor() {
        let mut with_evidence = OfflineDspBlockProcessor::new(48_000.0);
        with_evidence.set_eq_enabled(false);
        with_evidence.set_compressor_enabled(true);
        with_evidence.set_limiter_enabled(false);
        with_evidence.compressor_mut().set_auto_makeup_enabled(true);
        with_evidence.compressor_mut().set_target_lufs(-12.0);

        let mut without_evidence = OfflineDspBlockProcessor::new(48_000.0);
        without_evidence.set_eq_enabled(false);
        without_evidence.set_compressor_enabled(true);
        without_evidence.set_limiter_enabled(false);
        without_evidence
            .compressor_mut()
            .set_auto_makeup_enabled(true);
        without_evidence.compressor_mut().set_target_lufs(-12.0);

        let evidence = AutoMakeupActivityInput {
            vad_probability: 0.95,
            vad_reliability: 1.0,
            noise_floor_db: -60.0,
            live_noise_reliability: 1.0,
        };
        let mut input_with_evidence = [0.001_f32; 480];
        let mut input_without_evidence = input_with_evidence;
        let mut output_with_evidence = FixedAudioBuffer::<f32, 480>::new();
        let mut output_without_evidence = FixedAudioBuffer::<f32, 480>::new();

        for _ in 0..60 {
            with_evidence.process_block_with_stats_and_activity_control(
                &mut input_with_evidence,
                &mut output_with_evidence,
                Some(evidence),
            );
            without_evidence.process_block_with_stats(
                &mut input_without_evidence,
                &mut output_without_evidence,
            );
        }

        assert!(
            with_evidence.compressor.current_makeup_gain()
                > without_evidence.compressor.current_makeup_gain() + 0.1
        );
    }

    #[test]
    fn offline_processor_syncs_limiter_ceiling_into_compressor_auto_makeup() {
        let run = |ceiling_db: f64| {
            let mut processor = OfflineDspBlockProcessor::new(48_000.0);
            processor.set_eq_enabled(false);
            processor.set_compressor_enabled(true);
            processor.set_limiter_enabled(true);
            processor.compressor_mut().set_threshold(-20.0);
            processor.compressor_mut().set_ratio(2.0);
            processor.compressor_mut().set_auto_makeup_enabled(true);
            processor.compressor_mut().set_target_lufs(-12.0);
            processor.limiter_mut().set_ceiling(ceiling_db);

            let mut output = FixedAudioBuffer::<f32, 480>::new();
            for _ in 0..80 {
                let mut block = [0.02_f32; 480];
                processor.process_block_with_stats(&mut block, &mut output);
            }
            processor.compressor.current_makeup_gain()
        };

        let open_gain = run(0.0);
        let careful_gain = run(crate::config_ranges::CAREFUL_OUTPUT_CEILING_DB);
        let low_gain = run(-6.0);
        assert!(
            careful_gain < open_gain,
            "expected careful ceiling to lower offline auto-makeup: careful={careful_gain}, open={open_gain}"
        );
        assert!(
            low_gain < careful_gain,
            "expected -6 dB ceiling to lower offline auto-makeup: low={low_gain}, careful={careful_gain}"
        );
    }
}
