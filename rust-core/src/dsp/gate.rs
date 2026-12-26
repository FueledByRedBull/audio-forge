//! Downward expander with optional VAD gating.
//!
//! Reduces low-level background noise during pauses while preserving natural
//! decay. VAD modes can force closure when speech is not detected.

use crate::dsp::util;
#[cfg(feature = "vad")]
use crate::dsp::vad::{GateMode, VadAutoGate};

const MIN_LEVEL_LINEAR: f64 = util::AUDIO_FLOOR_LINEAR as f64;
const MIN_LEVEL_POWER: f64 = MIN_LEVEL_LINEAR * MIN_LEVEL_LINEAR;
// A 1.75:1 downward expander applies `slope = ratio - 1.0 = 0.75` dB of gain
// reduction per dB below threshold (NOT a 4:1 compressor). Keeping 0.75
// preserves the gentle vocal downward-expander contract.
const EXPANDER_RATIO: f64 = 1.75;
const EXPANDER_GAIN_REDUCTION_SLOPE: f64 = EXPANDER_RATIO - 1.0;
const EXPANDER_RANGE_DB: f64 = crate::config_ranges::GATE_RANGE_DEFAULT_DB;
const DETECTOR_RMS_MS: f64 = 8.0;
const DETECTOR_HYSTERESIS_DB: f64 = 4.0;
const DETECTOR_HOLD_MS: f64 = 50.0;
const CHATTER_WINDOW_MS: f64 = 500.0;
const CHATTER_COOLDOWN_MS: f64 = 1_000.0;
const CHATTER_TRANSITION_THRESHOLD: u32 = 4;
// Range-relative attenuation fractions for VAD gate state hysteresis.
// At the default 36 dB range these map to ~0.355 (-9.0 dB), ~0.199 (-14.0 dB),
// and ~0.121 (-18.4 dB), while remaining meaningful for shallow ranges (e.g. 12 dB).
#[cfg(feature = "vad")]
const RECENT_OPEN_GAIN_ATTEN_FRACTION: f64 = 0.25;
#[cfg(feature = "vad")]
const SPEECH_CANDIDATE_GAIN_ATTEN_FRACTION: f64 = 0.39;
#[cfg(feature = "vad")]
const LEVEL_UNCERTAIN_GAIN_ATTEN_FRACTION: f64 = 0.51;
#[cfg(feature = "vad")]
const CHATTER_AUTO_RELAX_MS: f64 = 700.0;
#[cfg(feature = "vad")]
const AUTO_RELAX_CLOSE_MARGIN: f32 = 0.20;
#[cfg(feature = "vad")]
const NORMAL_CLOSE_MARGIN: f32 = 0.12;
#[cfg(feature = "vad")]
const VAD_ONSET_VELOCITY: f32 = 0.08;
#[cfg(feature = "vad")]
const UNCERTAIN_LEVEL_SCORE: f32 = 0.22;
#[cfg(feature = "vad")]
const AUTO_RELAX_RANGE_DB: f64 = 24.0;
#[cfg(feature = "vad")]
const FUSED_GATE_OPEN_SCORE: f32 = 0.55;
#[cfg(feature = "vad")]
const FUSED_GATE_CLOSE_SCORE: f32 = 0.35;
#[cfg(feature = "vad")]
const LEVEL_FAILSAFE_MAX_CREST_DB: f64 = 18.0;
/// Time constant used to turn the worker's frame-rate VAD posterior into a
/// sample-rate control signal. The state machine still uses the raw frame
/// posterior for onset decisions; this path only shapes the gain target.
#[cfg(feature = "vad")]
const VAD_CONTINUOUS_SMOOTH_MS: f64 = 35.0;
/// Probability interval below the configured opening threshold that is
/// treated as an uncertain transition region for continuous attenuation.
#[cfg(feature = "vad")]
const VAD_CONTINUOUS_CLOSE_MARGIN: f32 = 0.20;
/// Keep VAD-assisted mode conservative: level evidence remains the primary
/// opener, while posterior-derived attenuation can reject loud non-speech.
#[cfg(feature = "vad")]
const VAD_ASSISTED_CONTINUOUS_SCALE: f64 = 0.30;
#[cfg(feature = "vad")]
const VAD_ONLY_CONTINUOUS_SCALE: f64 = 0.45;

#[cfg(feature = "vad")]
#[derive(Clone, Copy)]
struct VadRangeThresholds {
    recent_open: f64,
    speech_candidate: f64,
    level_uncertain: f64,
}

#[cfg(feature = "vad")]
impl VadRangeThresholds {
    #[inline]
    fn from_range_db(range_db: f64) -> Self {
        Self {
            recent_open: util::db_to_linear(-RECENT_OPEN_GAIN_ATTEN_FRACTION * range_db),
            speech_candidate: util::db_to_linear(-SPEECH_CANDIDATE_GAIN_ATTEN_FRACTION * range_db),
            level_uncertain: util::db_to_linear(-LEVEL_UNCERTAIN_GAIN_ATTEN_FRACTION * range_db),
        }
    }
}

/// Noise gate processor implemented as a downward expander.
pub struct NoiseGate {
    /// Threshold in dB (e.g., -40.0)
    threshold_db: f64,
    /// Maximum attenuation depth in dB when closed (e.g., 12–18 dB for a gentle
    /// downward expander, 36 dB for a tight gate).
    range_db: f64,
    /// Attack time constant (exponential smoothing coefficient)
    attack_coeff: f64,
    /// Release time constant (exponential smoothing coefficient)
    release_coeff: f64,
    /// Short RMS detector envelope (squared amplitude).
    rms_envelope_sq: f64,
    /// RMS detector time constant.
    rms_coeff: f64,
    /// Current detector level (dBFS) used for expander decisions.
    detector_level_db: f64,
    /// Hold time after the detector drops below threshold, in samples.
    detector_hold_samples: usize,
    /// Remaining hold time after the detector drops below threshold.
    hold_remaining_samples: usize,
    /// Current linear gain applied to the signal.
    current_gain: f64,
    /// Sample rate
    sample_rate: f64,
    /// Whether gate is currently open (threshold-only detector state).
    is_open: bool,
    /// Whether gate is enabled
    enabled: bool,
    /// Last final gate-open state used for chatter detection.
    effective_gate_open: bool,
    /// Whether `effective_gate_open` has been initialized.
    has_effective_gate_state: bool,
    /// Remaining samples in the current chatter transition window.
    chatter_window_remaining_samples: usize,
    /// Gate state transitions seen inside the current chatter window.
    chatter_transition_count: u32,
    /// Cooldown before another chatter event is counted.
    chatter_cooldown_samples: usize,
    /// Lifetime count of detected gate chatter events.
    chatter_event_count: u64,
    /// Gate operating mode (VAD feature only)
    #[cfg(feature = "vad")]
    gate_mode: GateMode,
    /// VAD auto-gate controller (VAD feature only)
    #[cfg(feature = "vad")]
    vad_auto_gate: Option<VadAutoGate>,
    /// Latest non-realtime VAD probability published by processor worker.
    #[cfg(feature = "vad")]
    vad_external_probability: f32,
    /// Whether latest non-realtime VAD probability is fresh enough to use.
    #[cfg(feature = "vad")]
    vad_external_available: bool,
    /// Fused level/VAD open score exposed for diagnostics.
    #[cfg(feature = "vad")]
    fused_gate_score: f32,
    /// Hysteretic fused open state.
    #[cfg(feature = "vad")]
    fused_gate_open: bool,
    /// Sustained block-level activity that may reopen a failed VAD path.
    #[cfg(feature = "vad")]
    level_failsafe_active: bool,
    /// Hysteretic permission to open after level/VAD score fusion. Actual
    /// attenuation remains continuous and is smoothed by `apply_gain`.
    #[cfg(feature = "vad")]
    probability_gate_open: bool,
    /// Previous external/model VAD probability for onset/release velocity.
    #[cfg(feature = "vad")]
    previous_vad_probability: f32,
    /// Sample-rate-smoothed VAD posterior used for continuous gain control.
    #[cfg(feature = "vad")]
    vad_smoothed_probability: f32,
    /// One-pole coefficient for `vad_smoothed_probability`.
    #[cfg(feature = "vad")]
    vad_probability_smoothing_coeff: f64,
    /// Remaining samples of temporary chatter relax behavior.
    #[cfg(feature = "vad")]
    auto_relax_remaining_samples: usize,
    /// Precomputed range-relative gain thresholds for normal and auto-relax ranges.
    #[cfg(feature = "vad")]
    vad_thresholds: VadRangeThresholds,
    #[cfg(feature = "vad")]
    vad_thresholds_relax: VadRangeThresholds,
}

impl NoiseGate {
    /// Create a new expander-style noise gate.
    pub fn new(threshold_db: f64, attack_ms: f64, release_ms: f64, sample_rate: f64) -> Self {
        let attack_coeff = util::time_constant_to_coeff(attack_ms, sample_rate);
        let release_coeff = util::time_constant_to_coeff(release_ms, sample_rate);
        let rms_coeff = util::time_constant_to_coeff(DETECTOR_RMS_MS, sample_rate);

        Self {
            threshold_db,
            range_db: EXPANDER_RANGE_DB,
            attack_coeff,
            release_coeff,
            rms_envelope_sq: 0.0,
            rms_coeff,
            detector_level_db: util::AUDIO_FLOOR_DB as f64,
            detector_hold_samples: (sample_rate * DETECTOR_HOLD_MS / 1000.0).round() as usize,
            hold_remaining_samples: 0,
            current_gain: 0.0,
            sample_rate,
            is_open: false,
            enabled: true,
            effective_gate_open: false,
            has_effective_gate_state: false,
            chatter_window_remaining_samples: 0,
            chatter_transition_count: 0,
            chatter_cooldown_samples: 0,
            chatter_event_count: 0,
            #[cfg(feature = "vad")]
            gate_mode: GateMode::ThresholdOnly,
            #[cfg(feature = "vad")]
            vad_auto_gate: None,
            #[cfg(feature = "vad")]
            vad_external_probability: 0.0,
            #[cfg(feature = "vad")]
            vad_external_available: false,
            #[cfg(feature = "vad")]
            fused_gate_score: 0.0,
            #[cfg(feature = "vad")]
            fused_gate_open: false,
            #[cfg(feature = "vad")]
            level_failsafe_active: false,
            #[cfg(feature = "vad")]
            probability_gate_open: false,
            #[cfg(feature = "vad")]
            previous_vad_probability: 0.0,
            #[cfg(feature = "vad")]
            vad_smoothed_probability: 0.0,
            #[cfg(feature = "vad")]
            vad_probability_smoothing_coeff: util::time_constant_to_coeff(
                VAD_CONTINUOUS_SMOOTH_MS,
                sample_rate,
            ),
            #[cfg(feature = "vad")]
            auto_relax_remaining_samples: 0,
            #[cfg(feature = "vad")]
            vad_thresholds: VadRangeThresholds::from_range_db(EXPANDER_RANGE_DB),
            #[cfg(feature = "vad")]
            vad_thresholds_relax: VadRangeThresholds::from_range_db(
                AUTO_RELAX_RANGE_DB.min(EXPANDER_RANGE_DB),
            ),
        }
    }

    /// Update gate parameters
    pub fn set_threshold(&mut self, threshold_db: f64) {
        if !threshold_db.is_finite() {
            return;
        }
        self.threshold_db = threshold_db;
        #[cfg(feature = "vad")]
        if let Some(vad) = &mut self.vad_auto_gate {
            vad.set_manual_threshold(threshold_db as f32);
        }
    }

    /// Get current threshold in dB
    pub fn threshold_db(&self) -> f64 {
        self.threshold_db
    }

    /// Exact live level threshold in dB currently used by the gate.
    ///
    /// Returns `f32::NAN` when in `GateMode::VadOnly` with active/available VAD
    /// (voice detection alone decides). Returns the auto-tracked threshold in
    /// `GateMode::VadAssisted` when auto-threshold is enabled and VAD is fresh,
    /// otherwise returns the manual `threshold_db`.
    pub fn effective_threshold_db(&self) -> f32 {
        #[cfg(feature = "vad")]
        {
            if self
                .vad_auto_gate
                .as_ref()
                .is_some_and(VadAutoGate::is_enabled)
            {
                let vad_available = self.vad_external_available;
                if self.gate_mode == GateMode::VadOnly && vad_available {
                    return f32::NAN;
                }
                return self.effective_level_threshold_db(self.gate_mode, vad_available) as f32;
            }
            self.threshold_db as f32
        }
        #[cfg(not(feature = "vad"))]
        {
            self.threshold_db as f32
        }
    }

    /// Set maximum attenuation range in dB (clamped to the supported expander range).
    pub fn set_range_db(&mut self, range_db: f64) {
        if !range_db.is_finite() {
            return;
        }
        self.range_db = range_db.clamp(
            crate::config_ranges::GATE_RANGE_MIN_DB,
            crate::config_ranges::GATE_RANGE_MAX_DB,
        );
        #[cfg(feature = "vad")]
        {
            self.vad_thresholds = VadRangeThresholds::from_range_db(self.range_db);
            self.vad_thresholds_relax =
                VadRangeThresholds::from_range_db(AUTO_RELAX_RANGE_DB.min(self.range_db));
        }
    }

    /// Get configured maximum attenuation range in dB.
    pub fn range_db(&self) -> f64 {
        self.range_db
    }

    /// Set attack time
    pub fn set_attack_time(&mut self, attack_ms: f64) {
        self.attack_coeff = util::time_constant_to_coeff(attack_ms, self.sample_rate);
    }

    /// Set release time
    pub fn set_release_time(&mut self, release_ms: f64) {
        self.release_coeff = util::time_constant_to_coeff(release_ms, self.sample_rate);
    }

    /// Enable or disable the gate
    pub fn set_enabled(&mut self, enabled: bool) {
        self.enabled = enabled;
    }

    /// Check if gate is enabled
    pub fn is_enabled(&self) -> bool {
        self.enabled
    }

    /// Check if gate is currently open based on detector threshold.
    pub fn is_open(&self) -> bool {
        self.is_open
    }

    #[inline]
    fn update_detector(&mut self, input: f64, threshold_db: f64) {
        let input = if input.is_finite() { input } else { 0.0 };
        self.rms_envelope_sq =
            self.rms_coeff * self.rms_envelope_sq + (1.0 - self.rms_coeff) * input * input;
        self.detector_level_db = 10.0 * self.rms_envelope_sq.max(MIN_LEVEL_POWER).log10();

        if self.detector_level_db >= threshold_db {
            self.is_open = true;
            self.hold_remaining_samples = self.detector_hold_samples;
        } else if self.hold_remaining_samples > 0 {
            self.hold_remaining_samples -= 1;
            self.is_open = true;
        } else if self.detector_level_db <= threshold_db - DETECTOR_HYSTERESIS_DB {
            self.is_open = false;
        }
    }

    #[inline]
    fn expander_range_db(&self) -> f64 {
        #[cfg(feature = "vad")]
        if self.auto_relax_active() {
            return AUTO_RELAX_RANGE_DB.min(self.range_db);
        }

        self.range_db
    }

    #[inline]
    fn detector_gain_reduction_db(&self, threshold_db: f64) -> f64 {
        if self.is_open {
            0.0
        } else {
            ((threshold_db - self.detector_level_db) * EXPANDER_GAIN_REDUCTION_SLOPE)
                .clamp(0.0, self.expander_range_db())
        }
    }

    #[cfg(feature = "vad")]
    #[inline]
    fn level_open_score(&self, threshold_db: f64) -> f32 {
        let closed_db = threshold_db - DETECTOR_HYSTERESIS_DB;
        let score = (self.detector_level_db - closed_db) / (threshold_db - closed_db);
        score.clamp(0.0, 1.0) as f32
    }

    #[cfg(feature = "vad")]
    #[inline]
    fn active_vad_thresholds(&self) -> VadRangeThresholds {
        if self.auto_relax_active() {
            self.vad_thresholds_relax
        } else {
            self.vad_thresholds
        }
    }

    #[cfg(all(test, feature = "vad"))]
    #[inline]
    fn range_gain_threshold(&self, attenuation_fraction: f64) -> f64 {
        util::db_to_linear(-attenuation_fraction * self.expander_range_db())
    }

    #[cfg(feature = "vad")]
    #[inline]
    fn update_fused_gate_score(
        &mut self,
        mode: GateMode,
        vad_probability: f32,
        vad_available: bool,
        vad_held_open: bool,
    ) -> bool {
        let level_score =
            self.level_open_score(self.effective_level_threshold_db(mode, vad_available));
        let vad_score = vad_probability.clamp(0.0, 1.0);
        let recent_open_gain = self.active_vad_thresholds().recent_open;
        let recent_score = if self.fused_gate_open || self.current_gain > recent_open_gain {
            1.0
        } else {
            0.0
        };

        self.fused_gate_score = match mode {
            GateMode::ThresholdOnly => level_score,
            GateMode::VadAssisted => {
                if vad_available {
                    let blended_score =
                        (0.55 * level_score + 0.45 * vad_score + 0.10 * recent_score)
                            .clamp(0.0, 1.0);
                    level_score.max(vad_score).max(blended_score)
                } else {
                    0.85 * level_score + 0.15 * recent_score
                }
            }
            GateMode::VadOnly => {
                if vad_available {
                    if vad_held_open {
                        vad_score.max(FUSED_GATE_OPEN_SCORE)
                    } else {
                        vad_score
                    }
                } else if vad_held_open {
                    FUSED_GATE_OPEN_SCORE
                } else if self.level_failsafe_active {
                    level_score
                } else {
                    0.0
                }
            }
        };

        if self.fused_gate_score >= FUSED_GATE_OPEN_SCORE {
            self.fused_gate_open = true;
        } else if self.fused_gate_score <= FUSED_GATE_CLOSE_SCORE {
            self.fused_gate_open = false;
        }

        self.fused_gate_open
    }

    #[cfg(feature = "vad")]
    #[inline]
    fn auto_relax_samples(&self) -> usize {
        (self.sample_rate * CHATTER_AUTO_RELAX_MS / 1000.0).round() as usize
    }

    #[cfg(feature = "vad")]
    #[inline]
    fn update_probabilistic_gate_state(
        &mut self,
        mode: GateMode,
        vad_probability: f32,
        vad_available: bool,
        vad_held_open: bool,
        vad_threshold: f32,
        probability_delta: f32,
    ) -> bool {
        let level_score =
            self.level_open_score(self.effective_level_threshold_db(mode, vad_available));
        let auto_relax = self.auto_relax_active();
        let close_margin = if auto_relax {
            AUTO_RELAX_CLOSE_MARGIN
        } else {
            NORMAL_CLOSE_MARGIN
        };
        let open_threshold = vad_threshold.clamp(0.05, 0.95);
        let close_threshold = (open_threshold - close_margin).clamp(0.02, open_threshold);

        let vad_open = vad_available
            && (vad_probability >= open_threshold
                || (probability_delta >= VAD_ONSET_VELOCITY && vad_probability >= close_threshold));
        let vad_uncertain = vad_available && vad_probability >= close_threshold;
        let level_open = self.is_open || level_score >= FUSED_GATE_OPEN_SCORE;
        let level_failsafe = self.level_failsafe_active;
        let thresholds = self.active_vad_thresholds();
        let speech_candidate_gain = thresholds.speech_candidate;
        let level_uncertain_gain = thresholds.level_uncertain;
        let level_uncertain =
            level_score >= UNCERTAIN_LEVEL_SCORE || self.current_gain > level_uncertain_gain;
        let level_speech_candidate = level_open
            && (!vad_available
                || vad_uncertain
                || self.current_gain > speech_candidate_gain
                || level_failsafe);
        let fused_speech_candidate = self.fused_gate_open
            && (!vad_available || vad_uncertain || self.current_gain > speech_candidate_gain);
        let vad_hold_candidate = vad_held_open
            && (!vad_available || vad_uncertain || self.current_gain > speech_candidate_gain);

        let strong_open = match mode {
            GateMode::ThresholdOnly => level_open,
            GateMode::VadAssisted => {
                level_speech_candidate || fused_speech_candidate || vad_hold_candidate || vad_open
            }
            GateMode::VadOnly => vad_held_open || vad_open || (!vad_available && level_failsafe),
        };
        let sustain = match mode {
            GateMode::ThresholdOnly => level_open,
            GateMode::VadAssisted => {
                strong_open
                    || vad_uncertain
                    || level_uncertain
                    || (auto_relax && level_score > 0.08)
            }
            GateMode::VadOnly => {
                strong_open
                    || vad_uncertain
                    || (auto_relax && self.current_gain > level_uncertain_gain)
            }
        };
        self.probability_gate_open = strong_open || (self.probability_gate_open && sustain);
        self.probability_gate_open
    }

    #[cfg(feature = "vad")]
    #[inline]
    fn probability_speech_confidence(&self, probability: f32, vad_threshold: f32) -> f64 {
        let open_threshold = vad_threshold.clamp(0.05, 0.95);
        let close_threshold = (open_threshold - VAD_CONTINUOUS_CLOSE_MARGIN)
            .clamp(0.02, (open_threshold - 0.02).max(0.02));
        let span = (open_threshold - close_threshold).max(1.0e-3);
        let normalized = ((probability - close_threshold) / span).clamp(0.0, 1.0) as f64;
        // Cubic smoothstep has zero slope at both ends, so the posterior does
        // not create a gain kink while crossing either threshold.
        normalized * normalized * (3.0 - 2.0 * normalized)
    }

    #[cfg(feature = "vad")]
    #[inline]
    fn continuous_vad_gain_reduction_db(
        &self,
        mode: GateMode,
        probability: f32,
        vad_available: bool,
        vad_held_open: bool,
        vad_threshold: f32,
    ) -> f64 {
        if !vad_available {
            return 0.0;
        }

        if mode == GateMode::VadOnly && vad_held_open {
            // A live VAD hold is the tail grace period after recognized
            // speech. Preserve that tail at unity; it does not open a closed
            // gate because the probabilistic state machine owns the hold.
            return 0.0;
        }

        let speech_confidence = self.probability_speech_confidence(probability, vad_threshold);
        let mut closure = 1.0 - speech_confidence;
        // Hold time is a speech-tail grace period. It must not defeat a
        // genuinely low posterior, but it prevents an uncertain tail from
        // being attenuated as aggressively as stationary noise.
        if vad_held_open && probability >= (vad_threshold - VAD_CONTINUOUS_CLOSE_MARGIN) {
            closure = closure.min(0.80);
        }

        let scale = match mode {
            GateMode::VadAssisted => VAD_ASSISTED_CONTINUOUS_SCALE,
            GateMode::VadOnly => VAD_ONLY_CONTINUOUS_SCALE,
            GateMode::ThresholdOnly => 0.0,
        };
        self.expander_range_db() * closure * scale
    }

    #[cfg(feature = "vad")]
    #[inline]
    fn compute_vad_target_gr_db(
        &self,
        mode: GateMode,
        probability: f32,
        vad_available: bool,
        vad_held_open: bool,
        vad_threshold: f32,
        force_close: bool,
    ) -> f64 {
        if force_close {
            return self.expander_range_db();
        }

        let level_reduction =
            self.detector_gain_reduction_db(self.effective_level_threshold_db(mode, vad_available));
        if mode == GateMode::VadAssisted && self.level_failsafe_active {
            return level_reduction;
        }
        let posterior_reduction = self.continuous_vad_gain_reduction_db(
            mode,
            probability,
            vad_available,
            vad_held_open,
            vad_threshold,
        );
        if mode == GateMode::VadOnly && vad_available {
            posterior_reduction
        } else {
            level_reduction.max(posterior_reduction)
        }
    }

    #[inline]
    fn compute_target_gr_db(&self, force_close: bool) -> f64 {
        if force_close {
            return self.expander_range_db();
        }
        self.detector_gain_reduction_db(self.threshold_db)
    }

    #[inline]
    fn chatter_window_samples(&self) -> usize {
        (self.sample_rate * CHATTER_WINDOW_MS / 1000.0).round() as usize
    }

    #[inline]
    fn chatter_cooldown_samples(&self) -> usize {
        (self.sample_rate * CHATTER_COOLDOWN_MS / 1000.0).round() as usize
    }

    #[inline]
    fn advance_chatter_timers(&mut self) {
        #[cfg(feature = "vad")]
        if self.auto_relax_remaining_samples > 0 {
            self.auto_relax_remaining_samples -= 1;
        }
        if self.chatter_window_remaining_samples > 0 {
            self.chatter_window_remaining_samples -= 1;
            if self.chatter_window_remaining_samples == 0 {
                self.chatter_transition_count = 0;
            }
        }
        if self.chatter_cooldown_samples > 0 {
            self.chatter_cooldown_samples -= 1;
        }
    }

    #[inline]
    fn track_gate_transition(&mut self, effective_open: bool) {
        if !self.has_effective_gate_state {
            self.effective_gate_open = effective_open;
            self.has_effective_gate_state = true;
            self.advance_chatter_timers();
            return;
        }

        if effective_open != self.effective_gate_open {
            self.effective_gate_open = effective_open;
            if self.chatter_window_remaining_samples == 0 {
                self.chatter_window_remaining_samples = self.chatter_window_samples();
                self.chatter_transition_count = 1;
            } else {
                self.chatter_transition_count = self.chatter_transition_count.saturating_add(1);
            }

            if self.chatter_transition_count >= CHATTER_TRANSITION_THRESHOLD
                && self.chatter_cooldown_samples == 0
            {
                self.chatter_event_count = self.chatter_event_count.saturating_add(1);
                self.chatter_cooldown_samples = self.chatter_cooldown_samples();
                #[cfg(feature = "vad")]
                if self.gate_mode != GateMode::ThresholdOnly {
                    self.auto_relax_remaining_samples = self.auto_relax_samples();
                }
                self.chatter_window_remaining_samples = 0;
                self.chatter_transition_count = 0;
            }
        }

        self.advance_chatter_timers();
    }

    #[inline]
    fn apply_gain(&mut self, input: f64, target_gr_db: f64) -> f32 {
        let target_gain = if target_gr_db == 0.0 {
            1.0
        } else {
            util::db_to_linear(-target_gr_db)
        };
        let coeff = if target_gain > self.current_gain {
            self.attack_coeff
        } else {
            self.release_coeff
        };
        self.current_gain = coeff * self.current_gain + (1.0 - coeff) * target_gain;
        (input * self.current_gain) as f32
    }

    /// Process a single sample in threshold-only mode.
    #[inline]
    pub fn process_sample(&mut self, input: f32) -> f32 {
        if !self.enabled {
            return input;
        }

        let input_f64 = if input.is_finite() { input as f64 } else { 0.0 };
        self.update_detector(input_f64, self.threshold_db);
        let target_gr_db = self.compute_target_gr_db(false);
        self.track_gate_transition(self.is_open);
        self.apply_gain(input_f64, target_gr_db)
    }

    #[cfg(feature = "vad")]
    #[inline]
    fn effective_level_threshold_db(&self, mode: GateMode, vad_available: bool) -> f64 {
        if mode == GateMode::VadAssisted && vad_available {
            if let Some(vad) = &self.vad_auto_gate {
                return f64::from(vad.effective_threshold_db());
            }
        }
        // VAD Assisted keeps the explicit threshold as its level fallback
        // when the worker is stale/unavailable. VAD Only also uses that
        // explicit fallback only for its unavailable-worker recovery path.
        self.threshold_db
    }

    /// Process a block of samples in-place.
    pub fn process_block_inplace(&mut self, buffer: &mut [f32]) {
        self.process_block_with_controls(buffer, None);
    }

    pub(crate) fn process_block_with_gate_control(
        &mut self,
        buffer: &mut [f32],
        controls: &mut [super::noise_suppressor::GateControl],
    ) {
        self.process_block_with_controls(buffer, Some(controls));
    }

    fn process_block_with_controls(
        &mut self,
        buffer: &mut [f32],
        mut controls: Option<&mut [super::noise_suppressor::GateControl]>,
    ) {
        if !self.enabled {
            if let Some(controls) = controls {
                controls.fill(super::noise_suppressor::GateControl::BYPASS);
            }
            return;
        }

        #[cfg(feature = "vad")]
        {
            if self.gate_mode != GateMode::ThresholdOnly {
                let (sum_sq, peak) = buffer.iter().fold((0.0_f64, 0.0_f64), |acc, &sample| {
                    let sample = sample as f64;
                    (acc.0 + sample * sample, acc.1.max(sample.abs()))
                });
                let rms = if buffer.is_empty() {
                    0.0
                } else {
                    (sum_sq / buffer.len() as f64).sqrt()
                };
                let level_db = 20.0 * rms.max(MIN_LEVEL_LINEAR).log10();
                let crest_db = 20.0 * (peak / rms.max(MIN_LEVEL_LINEAR)).max(1.0).log10();

                if let Some(vad) = &mut self.vad_auto_gate {
                    if vad.is_enabled() {
                        let (vad_gate_open, probability) = vad.process_with_external_probability(
                            buffer,
                            self.vad_external_available
                                .then_some(self.vad_external_probability),
                        );
                        let vad_threshold = vad.vad_threshold();
                        let vad_probability_available = self.vad_external_available;
                        let level_threshold_db = self.effective_level_threshold_db(
                            self.gate_mode,
                            vad_probability_available,
                        );
                        self.level_failsafe_active = level_db >= level_threshold_db
                            && crest_db <= LEVEL_FAILSAFE_MAX_CREST_DB;
                        let probability_delta = probability - self.previous_vad_probability;

                        for (index, sample) in buffer.iter_mut().enumerate() {
                            let input_f64 = if sample.is_finite() {
                                *sample as f64
                            } else {
                                0.0
                            };
                            self.vad_smoothed_probability = (self.vad_probability_smoothing_coeff
                                * self.vad_smoothed_probability as f64
                                + (1.0 - self.vad_probability_smoothing_coeff) * probability as f64)
                                .clamp(0.0, 1.0)
                                as f32;
                            // Detector tracks continuously even when VAD blocks.
                            self.update_detector(input_f64, level_threshold_db);
                            self.update_fused_gate_score(
                                self.gate_mode,
                                probability,
                                vad_probability_available,
                                vad_gate_open,
                            );
                            let probabilistic_open = self.update_probabilistic_gate_state(
                                self.gate_mode,
                                probability,
                                vad_probability_available,
                                vad_gate_open,
                                vad_threshold,
                                probability_delta,
                            );
                            let force_close =
                                self.gate_mode != GateMode::ThresholdOnly && !probabilistic_open;
                            let target_gr_db = self.compute_vad_target_gr_db(
                                self.gate_mode,
                                self.vad_smoothed_probability,
                                vad_probability_available,
                                vad_gate_open,
                                vad_threshold,
                                force_close,
                            );
                            let effective_open = !force_close && probabilistic_open;
                            self.track_gate_transition(effective_open);
                            *sample = self.apply_gain(input_f64, target_gr_db);
                            if let Some(control) = controls
                                .as_deref_mut()
                                .and_then(|controls| controls.get_mut(index))
                            {
                                *control = super::noise_suppressor::GateControl {
                                    gain: self.current_gain(),
                                    open: effective_open,
                                };
                            }
                        }
                        self.previous_vad_probability = probability;
                        return;
                    }
                }
            }
        }

        for (index, sample) in buffer.iter_mut().enumerate() {
            *sample = self.process_sample(*sample);
            if let Some(control) = controls
                .as_deref_mut()
                .and_then(|controls| controls.get_mut(index))
            {
                *control = super::noise_suppressor::GateControl {
                    gain: self.current_gain(),
                    open: self.effective_gate_open,
                };
            }
        }
    }

    /// Reset the signal state (after an input gap or a processing-path change);
    /// the lifetime chatter count survives, so earlier chatter stays visible in
    /// diagnostics. Only `reset` starts the count over.
    pub fn reset_signal_state(&mut self) {
        let chatter_event_count = self.chatter_event_count;
        self.reset();
        self.chatter_event_count = chatter_event_count;
    }

    /// Reset gate state
    pub fn reset(&mut self) {
        self.current_gain = 0.0;
        self.rms_envelope_sq = 0.0;
        self.detector_level_db = -120.0;
        self.hold_remaining_samples = 0;
        self.is_open = false;
        self.effective_gate_open = false;
        self.has_effective_gate_state = false;
        self.chatter_window_remaining_samples = 0;
        self.chatter_transition_count = 0;
        self.chatter_cooldown_samples = 0;
        self.chatter_event_count = 0;
        #[cfg(feature = "vad")]
        {
            self.vad_external_probability = 0.0;
            self.vad_external_available = false;
            self.fused_gate_score = 0.0;
            self.fused_gate_open = false;
            self.level_failsafe_active = false;
            self.probability_gate_open = false;
            self.previous_vad_probability = 0.0;
            self.vad_smoothed_probability = 0.0;
            self.auto_relax_remaining_samples = 0;
            if let Some(vad) = &mut self.vad_auto_gate {
                vad.reset();
            }
        }
    }

    /// Get current gain applied by the gate.
    pub fn current_gain(&self) -> f32 {
        self.current_gain as f32
    }

    /// Level the gate's detector measures (short RMS, dBFS); -120 after a reset.
    pub fn detector_level_db(&self) -> f32 {
        self.detector_level_db as f32
    }

    /// Lifetime count of detected rapid gate open/close chatter events.
    pub fn chatter_event_count(&self) -> u64 {
        self.chatter_event_count
    }

    /// Whether VAD-mode chatter mitigation is temporarily relaxing the gate.
    pub fn auto_relax_active(&self) -> bool {
        #[cfg(feature = "vad")]
        {
            self.auto_relax_remaining_samples > 0
        }
        #[cfg(not(feature = "vad"))]
        {
            false
        }
    }

    // === VAD Integration Methods ===

    #[cfg(feature = "vad")]
    /// Set gate mode
    pub fn set_gate_mode(&mut self, mode: GateMode) {
        self.gate_mode = mode;
        if mode == GateMode::ThresholdOnly {
            self.probability_gate_open = false;
            self.auto_relax_remaining_samples = 0;
        }
        if let Some(vad) = &mut self.vad_auto_gate {
            vad.set_gate_mode(mode);
        }
    }

    #[cfg(feature = "vad")]
    /// Get current gate mode
    pub fn gate_mode(&self) -> GateMode {
        self.gate_mode
    }

    #[cfg(feature = "vad")]
    /// Set VAD auto-gate controller
    pub fn set_vad_auto_gate(&mut self, vad: Option<VadAutoGate>) {
        self.vad_auto_gate = vad;
        if let Some(vad) = &mut self.vad_auto_gate {
            vad.set_manual_threshold(self.threshold_db as f32);
        }
    }

    #[cfg(feature = "vad")]
    /// Publish a probability computed by the non-realtime VAD worker.
    pub fn set_external_vad_probability(&mut self, probability: f32, available: bool) {
        // A non-finite posterior is unknown, not silence.
        let finite = probability.is_finite();
        self.vad_external_probability = if finite {
            probability.clamp(0.0, 1.0)
        } else {
            0.0
        };
        self.vad_external_available = available && finite;
    }

    #[cfg(feature = "vad")]
    /// Check if VAD backend is available (model loaded and runtime initialized)
    pub fn is_vad_available(&self) -> bool {
        self.vad_auto_gate
            .as_ref()
            .map(|v| v.is_available())
            .unwrap_or(false)
    }

    #[cfg(feature = "vad")]
    /// Get VAD probability (for metering)
    pub fn get_vad_probability(&self) -> f32 {
        self.vad_smoothed_probability
    }

    #[cfg(feature = "vad")]
    /// Get fused gate open score (0.0-1.0) for diagnostics.
    pub fn fused_gate_score(&self) -> f32 {
        self.fused_gate_score
    }

    #[cfg(feature = "vad")]
    /// Set VAD probability threshold
    pub fn set_vad_threshold(&mut self, threshold: f32) {
        if let Some(vad) = &mut self.vad_auto_gate {
            vad.set_vad_threshold(threshold);
        }
    }

    #[cfg(feature = "vad")]
    /// Set VAD hold time in milliseconds
    pub fn set_hold_time(&mut self, hold_ms: f32) {
        if let Some(vad) = &mut self.vad_auto_gate {
            vad.set_hold_time(hold_ms);
        }
    }

    #[cfg(feature = "vad")]
    /// Enable/disable auto-threshold mode
    pub fn set_auto_threshold(&mut self, enabled: bool) {
        if let Some(vad) = &mut self.vad_auto_gate {
            vad.set_auto_threshold(enabled);
        }
    }

    #[cfg(feature = "vad")]
    /// Set margin above noise floor for auto-threshold (in dB)
    pub fn set_margin(&mut self, margin_db: f32) {
        if let Some(vad) = &mut self.vad_auto_gate {
            vad.set_margin(margin_db);
        }
    }

    #[cfg(feature = "vad")]
    /// Get current margin above noise floor (in dB)
    pub fn margin(&self) -> f32 {
        self.vad_auto_gate
            .as_ref()
            .map(|v| v.margin())
            .unwrap_or(10.0)
    }

    #[cfg(feature = "vad")]
    /// Check if auto-threshold is enabled
    pub fn auto_threshold_enabled(&self) -> bool {
        self.vad_auto_gate
            .as_ref()
            .map(|v| v.auto_threshold_enabled())
            .unwrap_or(false)
    }

    #[cfg(feature = "vad")]
    /// Get current noise floor estimate (for UI display)
    pub fn noise_floor(&self) -> f32 {
        self.vad_auto_gate
            .as_ref()
            .map(|v| v.noise_floor())
            .unwrap_or(-60.0)
    }

    #[cfg(feature = "vad")]
    /// Return maturity/stationarity confidence for the live noise-floor estimate.
    pub fn noise_floor_reliability(&self) -> f32 {
        self.vad_auto_gate
            .as_ref()
            .map(|v| v.noise_floor_reliability())
            .unwrap_or(0.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn controlled_threshold_tape_matches_the_sample_api() {
        let mut block_gate = NoiseGate::new(-40.0, 10.0, 100.0, 48_000.0);
        let mut sample_gate = NoiseGate::new(-40.0, 10.0, 100.0, 48_000.0);
        let mut block: Vec<_> = (0..2903)
            .map(|index| (index as f32 * 0.073).sin() * if index < 1700 { 0.2 } else { 0.001 })
            .collect();
        let raw = block.clone();
        let mut controls = vec![super::super::noise_suppressor::GateControl::BYPASS; block.len()];
        block_gate.process_block_with_gate_control(&mut block, &mut controls);
        for ((raw, output), control) in raw.into_iter().zip(block).zip(controls) {
            assert_eq!(output, sample_gate.process_sample(raw));
            assert_eq!(control.gain, sample_gate.current_gain());
            assert_eq!(control.open, sample_gate.effective_gate_open);
        }
    }

    #[cfg(feature = "vad")]
    #[test]
    fn control_capture_preserves_each_modes_existing_block_cadence() {
        use super::super::noise_suppressor::GateControl;
        for mode in [
            GateMode::ThresholdOnly,
            GateMode::VadAssisted,
            GateMode::VadOnly,
        ] {
            for partition in [1, 127, 480, 997] {
                let make_gate = || {
                    let mut gate = NoiseGate::new(-40.0, 10.0, 100.0, 48_000.0);
                    gate.set_vad_auto_gate(Some(VadAutoGate::without_backend(48_000, 0.48)));
                    gate.set_gate_mode(mode);
                    gate
                };
                let mut ordinary = make_gate();
                let mut controlled = make_gate();
                let raw: Vec<_> = (0..6007)
                    .map(|index| (index as f32 * 0.031).sin() * 0.07)
                    .collect();
                for (index, chunk) in raw.chunks(partition).enumerate() {
                    let probability = if index % 7 < 4 { 0.9 } else { 0.05 };
                    let enabled = index % 11 != 3;
                    ordinary.set_enabled(enabled);
                    controlled.set_enabled(enabled);
                    ordinary.set_external_vad_probability(probability, index % 5 != 0);
                    controlled.set_external_vad_probability(probability, index % 5 != 0);
                    let mut expected = chunk.to_vec();
                    let mut actual = chunk.to_vec();
                    let mut controls = vec![GateControl::BYPASS; chunk.len()];
                    ordinary.process_block_inplace(&mut expected);
                    controlled.process_block_with_gate_control(&mut actual, &mut controls);
                    assert_eq!(actual, expected);
                    assert_eq!(controlled.current_gain(), ordinary.current_gain());
                    assert_eq!(
                        controlled.chatter_event_count(),
                        ordinary.chatter_event_count()
                    );
                    if enabled {
                        let last = controls.last().unwrap();
                        assert_eq!(last.gain, ordinary.current_gain());
                        assert_eq!(last.open, ordinary.effective_gate_open);
                    } else {
                        assert!(controls
                            .iter()
                            .all(|control| *control == GateControl::BYPASS));
                    }
                }
            }
        }
    }

    #[cfg(feature = "vad")]
    fn render_assisted_noise(
        auto_threshold: bool,
        manual_threshold_db: f64,
        probe_level_db: f32,
    ) -> (f32, f32) {
        let mut gate = NoiseGate::new(manual_threshold_db, 1.0, 20.0, 48_000.0);
        gate.set_vad_auto_gate(Some(VadAutoGate::without_backend(48_000, 0.35)));
        gate.set_gate_mode(GateMode::VadAssisted);
        gate.set_hold_time(0.0);
        gate.set_margin(6.0);
        gate.set_auto_threshold(auto_threshold);
        gate.set_external_vad_probability(0.0, true);

        let amplitude = 10.0_f32.powf(-30.5 / 20.0);
        for _ in 0..500 {
            let mut block = vec![amplitude; 480];
            gate.process_block_inplace(&mut block);
        }

        let floor = gate.noise_floor();
        let probe_amplitude = 10.0_f32.powf(probe_level_db / 20.0);
        let mut probe = vec![probe_amplitude; 4_800];
        gate.process_block_inplace(&mut probe);
        let rms =
            (probe.iter().map(|sample| sample * sample).sum::<f32>() / probe.len() as f32).sqrt();
        let output_db = 20.0 * rms.max(1.0e-10).log10();
        (floor, output_db)
    }

    #[test]
    fn test_noise_gate_opens_above_threshold() {
        let mut gate = NoiseGate::new(-40.0, 10.0, 100.0, 48_000.0);
        let strong_signal = vec![0.1f32; 3_000];
        for sample in &strong_signal {
            gate.process_sample(*sample);
        }
        assert!(gate.current_gain() > 0.8);
    }

    #[test]
    fn test_noise_gate_closes_below_threshold() {
        let mut gate = NoiseGate::new(-40.0, 10.0, 100.0, 48_000.0);
        for _ in 0..3_000 {
            gate.process_sample(0.1);
        }
        let open_gain = gate.current_gain();
        for _ in 0..10_000 {
            gate.process_sample(0.0001);
        }
        assert!(gate.current_gain() < open_gain * 0.7);
        assert!(gate.current_gain() < 0.5);
    }

    #[test]
    fn test_noise_gate_expander_monotonic_gain() {
        let mut gate = NoiseGate::new(-40.0, 1.0, 1.0, 48_000.0);
        for _ in 0..2_000 {
            gate.process_sample(0.1);
        }
        let high_gain = gate.current_gain();

        gate.reset();
        for _ in 0..2_000 {
            gate.process_sample(0.0005);
        }
        let low_gain = gate.current_gain();

        assert!(high_gain > low_gain);
    }

    #[test]
    fn test_noise_gate_range_cap() {
        let mut gate = NoiseGate::new(-40.0, 1.0, 1.0, 48_000.0);
        for _ in 0..4_000 {
            gate.process_sample(0.0);
        }
        let floor_gain = util::db_to_linear(-EXPANDER_RANGE_DB) as f32;
        assert!((gate.current_gain() - floor_gain).abs() < 0.02);
    }

    #[test]
    fn test_noise_gate_force_close_transitions_are_smoothed() {
        let mut gate = NoiseGate::new(-40.0, 10.0, 100.0, 48_000.0);
        gate.current_gain = 1.0;
        let floor_gain = util::db_to_linear(-EXPANDER_RANGE_DB);

        let _ = gate.apply_gain(0.5, EXPANDER_RANGE_DB);
        assert!(gate.current_gain > floor_gain + 1e-3);
    }

    #[test]
    fn test_noise_gate_rms_detector_rejects_short_click() {
        let mut gate = NoiseGate::new(-40.0, 1.0, 20.0, 48_000.0);

        gate.process_sample(0.1);

        assert!(!gate.is_open());
    }

    #[test]
    fn test_noise_gate_hold_prevents_immediate_close() {
        let mut gate = NoiseGate::new(-40.0, 1.0, 20.0, 48_000.0);

        for _ in 0..2_000 {
            gate.process_sample(0.1);
        }
        assert!(gate.is_open());

        for _ in 0..1_000 {
            gate.process_sample(0.0);
        }
        assert!(gate.is_open());

        for _ in 0..4_000 {
            gate.process_sample(0.0);
        }
        assert!(!gate.is_open());
    }

    #[test]
    fn test_noise_gate_detects_rapid_chatter() {
        let mut gate = NoiseGate::new(-40.0, 1.0, 10.0, 48_000.0);

        for _ in 0..5 {
            for _ in 0..2_000 {
                gate.process_sample(0.1);
            }
            for _ in 0..4_500 {
                gate.process_sample(0.0);
            }
        }

        assert!(
            gate.chatter_event_count() > 0,
            "events={} transitions={} window={} open={} detector={:.1}",
            gate.chatter_event_count(),
            gate.chatter_transition_count,
            gate.chatter_window_remaining_samples,
            gate.is_open(),
            gate.detector_level_db
        );
    }

    #[test]
    fn test_noise_gate_reset_clears_chatter_detection() {
        let mut gate = NoiseGate::new(-40.0, 1.0, 10.0, 48_000.0);

        for _ in 0..5 {
            for _ in 0..2_000 {
                gate.process_sample(0.1);
            }
            for _ in 0..4_500 {
                gate.process_sample(0.0);
            }
        }

        assert!(
            gate.chatter_event_count() > 0,
            "events={} transitions={} window={} open={} detector={:.1}",
            gate.chatter_event_count(),
            gate.chatter_transition_count,
            gate.chatter_window_remaining_samples,
            gate.is_open(),
            gate.detector_level_db
        );
        gate.reset();
        assert_eq!(gate.chatter_event_count(), 0);
    }

    #[test]
    fn test_input_gap_reset_keeps_lifetime_chatter_count() {
        let mut gate = NoiseGate::new(-40.0, 1.0, 10.0, 48_000.0);

        for _ in 0..5 {
            for _ in 0..2_000 {
                gate.process_sample(0.1);
            }
            for _ in 0..4_500 {
                gate.process_sample(0.0);
            }
        }
        let events = gate.chatter_event_count();
        assert!(events > 0, "events={events}");

        gate.reset_signal_state();

        assert_eq!(gate.chatter_event_count(), events);
        assert_eq!(gate.chatter_transition_count, 0);
        assert_eq!(gate.chatter_window_remaining_samples, 0);
        assert_eq!(gate.chatter_cooldown_samples, 0);
        assert_eq!(gate.current_gain(), 0.0);
        assert!(!gate.is_open());
    }

    #[test]
    fn test_noise_gate_disabled() {
        let mut gate = NoiseGate::new(-40.0, 10.0, 100.0, 48_000.0);
        gate.set_enabled(false);

        let input = 0.0001f32;
        let output = gate.process_sample(input);

        assert_eq!(output, input);
    }

    #[cfg(feature = "vad")]
    #[test]
    fn test_vad_assisted_uses_level_when_external_probability_unavailable() {
        let mut gate = NoiseGate::new(-40.0, 1.0, 20.0, 48_000.0);
        gate.set_vad_auto_gate(Some(VadAutoGate::without_backend(48_000, 0.5)));
        gate.set_gate_mode(GateMode::VadAssisted);
        gate.set_external_vad_probability(0.0, false);

        let mut buffer = vec![0.1_f32; 3_000];
        gate.process_block_inplace(&mut buffer);

        assert!(gate.current_gain() > 0.5);
        assert!(!gate.is_vad_available());
    }

    #[cfg(feature = "vad")]
    #[test]
    fn test_vad_assisted_auto_threshold_drives_level_detector() {
        let (floor_at_low_manual, low_manual_auto_below_db) =
            render_assisted_noise(true, -40.0, -30.5);
        let (floor_at_high_manual, high_manual_auto_below_db) =
            render_assisted_noise(true, -20.0, -30.5);

        assert!((floor_at_low_manual + 30.5).abs() < 1.5);
        assert!((floor_at_high_manual - floor_at_low_manual).abs() < 0.5);
        assert!(
            (low_manual_auto_below_db - high_manual_auto_below_db).abs() < 1.0,
            "auto floor must control Assisted level detection below its threshold: low={low_manual_auto_below_db:.2} dB high={high_manual_auto_below_db:.2} dB"
        );

        let (_, low_manual_auto_above_db) = render_assisted_noise(true, -40.0, -24.0);
        let (_, high_manual_auto_above_db) = render_assisted_noise(true, -20.0, -24.0);
        assert!(
            (low_manual_auto_above_db - high_manual_auto_above_db).abs() < 1.0,
            "auto floor must control Assisted level detection above its threshold: low={low_manual_auto_above_db:.2} dB high={high_manual_auto_above_db:.2} dB"
        );

        let (_, low_manual_db) = render_assisted_noise(false, -40.0, -30.5);
        let (_, high_manual_db) = render_assisted_noise(false, -20.0, -30.5);
        assert!(
            low_manual_db - high_manual_db > 10.0,
            "explicit manual thresholds must remain distinct: low={low_manual_db:.2} dB high={high_manual_db:.2} dB"
        );
    }

    #[cfg(feature = "vad")]
    #[test]
    fn test_vad_only_uses_clear_level_when_external_probability_unavailable() {
        let mut gate = NoiseGate::new(-40.0, 1.0, 20.0, 48_000.0);
        gate.set_vad_auto_gate(Some(VadAutoGate::without_backend(48_000, 0.5)));
        gate.set_gate_mode(GateMode::VadOnly);
        gate.set_external_vad_probability(0.0, false);

        let mut buffer = vec![0.1_f32; 3_000];
        gate.process_block_inplace(&mut buffer);

        assert!(gate.current_gain() > 0.5);
        assert!(!gate.is_vad_available());
    }

    #[cfg(feature = "vad")]
    #[test]
    fn test_vad_assisted_clear_level_recovers_from_low_fresh_probability() {
        let mut gate = NoiseGate::new(-40.0, 1.0, 20.0, 48_000.0);
        gate.set_vad_auto_gate(Some(VadAutoGate::without_backend(48_000, 0.5)));
        gate.set_gate_mode(GateMode::VadAssisted);
        gate.set_external_vad_probability(0.0, true);

        let mut buffer = vec![0.1_f32; 3_000];
        gate.process_block_inplace(&mut buffer);

        assert!(gate.current_gain() > 0.5);
    }

    #[cfg(feature = "vad")]
    #[test]
    fn test_vad_assisted_fused_score_opens_for_strong_evidence() {
        let mut gate = NoiseGate::new(-40.0, 1.0, 20.0, 48_000.0);
        gate.set_vad_auto_gate(Some(VadAutoGate::without_backend(48_000, 0.5)));
        gate.set_gate_mode(GateMode::VadAssisted);
        gate.set_external_vad_probability(0.9, true);

        let mut buffer = vec![0.1_f32; 3_000];
        gate.process_block_inplace(&mut buffer);

        assert!(gate.fused_gate_score() >= FUSED_GATE_OPEN_SCORE);
        assert!(gate.current_gain() > 0.5);
    }

    #[cfg(feature = "vad")]
    #[test]
    fn test_vad_assisted_uses_vad_open_decision_below_level_threshold() {
        let mut gate = NoiseGate::new(-40.0, 1.0, 20.0, 48_000.0);
        gate.set_vad_auto_gate(Some(VadAutoGate::without_backend(48_000, 0.4)));
        gate.set_gate_mode(GateMode::VadAssisted);
        gate.set_external_vad_probability(0.45, true);

        let amp = 10f32.powf(-42.0 / 20.0);
        let mut buffer = vec![amp; 3_000];
        gate.process_block_inplace(&mut buffer);

        assert!(gate.current_gain() > 0.35);
    }

    #[cfg(feature = "vad")]
    #[test]
    fn test_vad_only_honors_configured_vad_threshold() {
        let mut gate = NoiseGate::new(-40.0, 1.0, 20.0, 48_000.0);
        gate.set_vad_auto_gate(Some(VadAutoGate::without_backend(48_000, 0.4)));
        gate.set_gate_mode(GateMode::VadOnly);
        gate.set_external_vad_probability(0.45, true);

        let mut buffer = vec![0.1_f32; 3_000];
        gate.process_block_inplace(&mut buffer);

        assert!(gate.current_gain() > 0.5);
    }

    /// Feed 1 kHz tone bursts at -7.5 dBFS peak (500 ms on, 500 ms off) in
    /// 10 ms blocks and return the detector level and gate gain (dB) at the
    /// end of the last burst.
    fn tone_burst_reading(gate: &mut NoiseGate) -> (f32, f32) {
        let amplitude = 10f32.powf(-7.5 / 20.0);
        let mut phase = 0usize;
        let mut reading = (f32::NAN, f32::NAN);
        for _ in 0..3 {
            for burst in [true, false] {
                for _ in 0..50 {
                    let mut block = [0.0_f32; 480];
                    if burst {
                        for sample in &mut block {
                            *sample = amplitude
                                * (2.0 * std::f32::consts::PI * 1_000.0 * phase as f32 / 48_000.0)
                                    .sin();
                            phase = (phase + 1) % 48;
                        }
                    }
                    gate.process_block_inplace(&mut block);
                }
                if burst {
                    reading = (
                        gate.detector_level_db(),
                        20.0 * gate.current_gain().max(1e-6).log10(),
                    );
                }
            }
        }
        reading
    }

    #[test]
    fn test_detector_level_tracks_input_rms() {
        let mut gate = NoiseGate::new(-40.0, 1.0, 20.0, 48_000.0);
        assert_eq!(gate.detector_level_db(), -120.0);
        let (detector_db, gain_db) = tone_burst_reading(&mut gate);
        // A sine 7.5 dB below full scale has an RMS 3 dB lower.
        assert!(
            (detector_db + 10.5).abs() < 0.5,
            "detector={detector_db:.2}"
        );
        assert!(
            gain_db > -0.5,
            "level mode opens for the tone: gain={gain_db:.2}"
        );
        gate.reset();
        assert_eq!(gate.detector_level_db(), -120.0);
    }

    /// The case Health's "holding the mic down" notice is for: speech-only
    /// mode with VAD not hearing speech holds a loud tone down by the full
    /// range, while the detector reads it well above the threshold.
    #[cfg(feature = "vad")]
    #[test]
    fn test_speech_only_gate_holds_loud_tone_down_by_full_range() {
        let mut gate = NoiseGate::new(-40.0, 1.0, 20.0, 48_000.0);
        gate.set_vad_auto_gate(Some(VadAutoGate::without_backend(48_000, 0.4)));
        gate.set_gate_mode(GateMode::VadOnly);
        gate.set_external_vad_probability(0.0, true);

        let (detector_db, gain_db) = tone_burst_reading(&mut gate);

        assert!(
            (detector_db + 10.5).abs() < 0.5,
            "detector={detector_db:.2}"
        );
        assert!(
            (gain_db + EXPANDER_RANGE_DB as f32).abs() < 0.5,
            "gain={gain_db:.2}"
        );
    }

    #[cfg(feature = "vad")]
    #[test]
    fn test_vad_assisted_fused_score_resists_weak_noise() {
        let mut gate = NoiseGate::new(-40.0, 1.0, 20.0, 48_000.0);
        gate.set_vad_auto_gate(Some(VadAutoGate::without_backend(48_000, 0.5)));
        gate.set_gate_mode(GateMode::VadAssisted);
        gate.set_external_vad_probability(0.1, true);

        let mut buffer = vec![0.0005_f32; 3_000];
        gate.process_block_inplace(&mut buffer);

        assert!(gate.fused_gate_score() <= FUSED_GATE_CLOSE_SCORE);
        assert!(gate.current_gain() < 0.3);
    }

    #[cfg(feature = "vad")]
    #[test]
    fn test_vad_hysteresis_opens_on_rising_probability() {
        let mut gate = NoiseGate::new(-40.0, 1.0, 20.0, 48_000.0);
        gate.set_vad_auto_gate(Some(VadAutoGate::without_backend(48_000, 0.5)));
        gate.set_gate_mode(GateMode::VadAssisted);
        gate.set_hold_time(0.0);

        gate.set_external_vad_probability(0.42, true);
        let amp = 10f32.powf(-46.0 / 20.0);
        let mut buffer = vec![amp; 2_000];
        gate.process_block_inplace(&mut buffer);

        assert!(gate.probability_gate_open);
        assert!(gate.current_gain() > 0.25);
    }

    #[cfg(feature = "vad")]
    #[test]
    fn test_vad_hysteresis_preserves_ambiguous_trailing_speech() {
        let mut gate = NoiseGate::new(-40.0, 1.0, 20.0, 48_000.0);
        gate.set_vad_auto_gate(Some(VadAutoGate::without_backend(48_000, 0.5)));
        gate.set_gate_mode(GateMode::VadAssisted);
        gate.set_hold_time(0.0);

        gate.set_external_vad_probability(0.90, true);
        let mut voiced = vec![0.08_f32; 2_000];
        gate.process_block_inplace(&mut voiced);
        let open_gain = gate.current_gain();

        gate.set_external_vad_probability(0.41, true);
        let tail_amp = 10f32.powf(-45.0 / 20.0);
        let mut tail = vec![tail_amp; 2_000];
        gate.process_block_inplace(&mut tail);

        assert!(gate.probability_gate_open);
        assert!(
            gate.current_gain() > open_gain * 0.45,
            "open_gain={} tail_gain={}",
            open_gain,
            gate.current_gain()
        );
    }

    #[cfg(feature = "vad")]
    #[test]
    fn test_vad_hysteresis_rejects_short_click_with_low_probability() {
        let mut gate = NoiseGate::new(-40.0, 1.0, 20.0, 48_000.0);
        gate.set_vad_auto_gate(Some(VadAutoGate::without_backend(48_000, 0.5)));
        gate.set_gate_mode(GateMode::VadAssisted);
        gate.set_hold_time(0.0);
        gate.set_external_vad_probability(0.05, true);

        let mut click = vec![0.0_f32; 512];
        click[0] = 0.8;
        gate.process_block_inplace(&mut click);

        assert!(!gate.probability_gate_open);
        assert!(gate.current_gain() < 0.2);
    }

    #[cfg(feature = "vad")]
    #[test]
    fn test_vad_chatter_triggers_auto_relax() {
        let mut gate = NoiseGate::new(-40.0, 1.0, 5.0, 48_000.0);
        gate.set_vad_auto_gate(Some(VadAutoGate::without_backend(48_000, 0.5)));
        gate.set_gate_mode(GateMode::VadOnly);
        gate.set_hold_time(0.0);

        for _ in 0..5 {
            gate.set_external_vad_probability(0.95, true);
            let mut speech = vec![0.1_f32; 256];
            gate.process_block_inplace(&mut speech);
            gate.set_external_vad_probability(0.0, true);
            let mut silence = vec![0.0_f32; 256];
            gate.process_block_inplace(&mut silence);
        }

        assert!(gate.chatter_event_count() > 0);
        assert!(gate.auto_relax_active());
    }

    #[cfg(feature = "vad")]
    #[test]
    fn test_continuous_vad_reduction_is_monotone_and_flat_at_speech_endpoints() {
        let gate = NoiseGate::new(-40.0, 1.0, 20.0, 48_000.0);
        let low_probability =
            gate.continuous_vad_gain_reduction_db(GateMode::VadOnly, 0.10, true, false, 0.50);
        let uncertain_probability =
            gate.continuous_vad_gain_reduction_db(GateMode::VadOnly, 0.40, true, false, 0.50);
        let high_probability =
            gate.continuous_vad_gain_reduction_db(GateMode::VadOnly, 0.90, true, false, 0.50);

        assert!(low_probability > uncertain_probability);
        assert!(uncertain_probability > high_probability);
        assert!(high_probability.abs() < 1.0e-9);
        assert!(low_probability <= EXPANDER_RANGE_DB * VAD_ONLY_CONTINUOUS_SCALE);
        let held_tail =
            gate.continuous_vad_gain_reduction_db(GateMode::VadOnly, 0.10, true, true, 0.50);
        assert!(held_tail.abs() < 1.0e-9);
    }

    #[cfg(feature = "vad")]
    #[test]
    fn test_vad_only_quiet_speech_ignores_level_with_pipeline_matrix() {
        for sample_rate in [16_000_u32, 44_100, 48_000] {
            let vad_noise = render_vad_case(sample_rate, GateMode::VadOnly, -50.0, 0.0, true);
            let vad_fallback = render_vad_case(sample_rate, GateMode::VadOnly, -20.0, 1.0, false);

            for speech_level_db in [-50.0, -60.0] {
                let threshold_speech = render_vad_case(
                    sample_rate,
                    GateMode::ThresholdOnly,
                    speech_level_db,
                    1.0,
                    true,
                );
                let assisted_speech = render_vad_case(
                    sample_rate,
                    GateMode::VadAssisted,
                    speech_level_db,
                    1.0,
                    true,
                );
                let vad_speech =
                    render_vad_case(sample_rate, GateMode::VadOnly, speech_level_db, 1.0, true);

                println!(
                    "sr={sample_rate} level={speech_level_db:.0}dB threshold_speech={threshold_speech:.2}dB assisted_speech={assisted_speech:.2}dB vad_speech={vad_speech:.2}dB vad_noise={vad_noise:.2}dB vad_fallback={vad_fallback:.2}dB"
                );

                assert!(threshold_speech < -3.0);
                assert!(assisted_speech < -3.0);
                assert!(vad_speech > -1.0);
            }
            assert!(vad_noise < -25.0);
            assert!(vad_fallback > -1.0);
        }
    }

    #[cfg(feature = "vad")]
    fn render_vad_case(
        sample_rate: u32,
        mode: GateMode,
        level_db: f64,
        probability: f32,
        available: bool,
    ) -> f64 {
        let mut gate = NoiseGate::new(-40.0, 1.0, 20.0, sample_rate as f64);
        gate.set_vad_auto_gate(Some(VadAutoGate::without_backend(sample_rate, 0.5)));
        gate.set_gate_mode(mode);
        if mode == GateMode::VadAssisted {
            // Keep this mode matrix focused on the explicit level/VAD
            // interaction; auto-floor behavior has its own regression above.
            gate.set_auto_threshold(false);
        }
        let block_len = (sample_rate as usize / 100).max(1);
        gate.set_external_vad_probability(0.0, false);
        let mut warmup = vec![0.1_f32; sample_rate as usize / 10];
        for block in warmup.chunks_mut(block_len) {
            gate.process_block_inplace(block);
        }
        gate.reset();
        gate.set_external_vad_probability(probability, available);

        let amplitude = util::db_to_linear(level_db) as f32;
        let mut buffer = vec![amplitude; (sample_rate as usize) / 2];
        for block in buffer.chunks_mut(block_len) {
            gate.process_block_inplace(block);
        }
        let tail = &buffer[buffer.len() - (sample_rate as usize / 10)..];
        let output_rms = (tail
            .iter()
            .map(|sample| (*sample as f64).powi(2))
            .sum::<f64>()
            / tail.len() as f64)
            .sqrt();
        20.0 * (output_rms / amplitude as f64).log10()
    }

    #[test]
    fn test_nan_threshold_is_rejected() {
        let mut gate = NoiseGate::new(-40.0, 10.0, 100.0, 48_000.0);
        gate.set_threshold(f64::NAN);
        assert_eq!(gate.threshold_db(), -40.0);
    }

    #[cfg(feature = "vad")]
    #[test]
    fn test_nan_vad_settings_cannot_panic_the_gate() {
        let mut gate = NoiseGate::new(-40.0, 1.0, 20.0, 48_000.0);
        gate.set_vad_auto_gate(Some(VadAutoGate::without_backend(48_000, 0.5)));
        gate.set_gate_mode(GateMode::VadOnly);
        gate.set_vad_threshold(f32::NAN);
        gate.set_external_vad_probability(f32::NAN, true);
        assert!(!gate.is_vad_available());

        let mut buffer = vec![0.1_f32; 3_000];
        gate.process_block_inplace(&mut buffer);
        assert!(buffer.iter().all(|sample| sample.is_finite()));
        assert!(gate.current_gain().is_finite());
    }

    /// FNV-1a over the output bits of a gate run on bursts separated by pauses
    /// shorter and longer than the hold time, at each of three sample rates.
    fn burst_run_hash(sample_rate: f64) -> u64 {
        let mut gate = NoiseGate::new(-40.0, 2.0, 60.0, sample_rate);
        let mut seed = 0x0bad_cafe_u32;
        let len = (sample_rate * 1.5) as usize;
        let mut buffer: Vec<f32> = (0..len)
            .map(|index| {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let noise = (seed >> 8) as f32 / (1 << 24) as f32 - 0.5;
                let second = index as f64 / sample_rate;
                let burst = matches!(second, s if s < 0.2 || (0.25..0.4).contains(&s) || (0.8..0.9).contains(&s));
                (if burst { 0.3 } else { 0.002 }) * noise
            })
            .collect();
        for block in buffer.chunks_mut(480) {
            gate.process_block_inplace(block);
        }
        buffer
            .iter()
            .fold(0xcbf2_9ce4_8422_2325_u64, |hash, sample| {
                (hash ^ u64::from(sample.to_bits())).wrapping_mul(0x0100_0000_01b3)
            })
    }

    #[test]
    fn precomputed_hold_keeps_the_gate_output_as_recorded() {
        for (rate, hash) in [
            (16_000.0, 3_584_068_488_446_927_478_u64),
            (44_100.0, 13_517_489_480_684_409_456),
            (48_000.0, 5_016_598_169_052_868_533),
        ] {
            assert_eq!(burst_run_hash(rate), hash, "{rate} Hz");
        }
    }

    #[test]
    fn mismatched_control_length_neither_panics_nor_changes_the_audio() {
        use super::super::noise_suppressor::GateControl;
        let marker = GateControl {
            gain: 0.5,
            open: true,
        };
        let input: Vec<f32> = (0..960)
            .map(|index| (index as f32 * 0.07).sin() * if index < 500 { 0.3 } else { 0.001 })
            .collect();
        let mut plain_gate = NoiseGate::new(-40.0, 5.0, 60.0, 48_000.0);
        let mut plain = input.clone();
        plain_gate.process_block_inplace(&mut plain);
        let mut full_controls = vec![marker; input.len()];
        let mut full_gate = NoiseGate::new(-40.0, 5.0, 60.0, 48_000.0);
        let mut full = input.clone();
        full_gate.process_block_with_gate_control(&mut full, &mut full_controls);

        for controls_len in [300, 1_200] {
            let mut gate = NoiseGate::new(-40.0, 5.0, 60.0, 48_000.0);
            let mut audio = input.clone();
            let mut controls = vec![marker; controls_len];
            gate.process_block_with_gate_control(&mut audio, &mut controls);

            assert_eq!(audio, plain, "controls_len={controls_len}");
            let written = controls_len.min(input.len());
            for (index, control) in controls.iter().take(written).enumerate() {
                assert_eq!(control.gain, full_controls[index].gain, "{index}");
                assert_eq!(control.open, full_controls[index].open, "{index}");
            }
            for control in &controls[written..] {
                assert_eq!((control.gain, control.open), (marker.gain, marker.open));
            }
        }
    }

    #[test]
    fn configurable_range_db_caps_closed_attenuation_and_sanitizes_input() {
        let mut gate = NoiseGate::new(-30.0, 2.0, 20.0, 48_000.0);
        gate.set_range_db(f64::NAN);
        assert_eq!(gate.range_db(), EXPANDER_RANGE_DB);
        gate.set_range_db(1.0);
        assert_eq!(gate.range_db(), crate::config_ranges::GATE_RANGE_MIN_DB);
        gate.set_range_db(90.0);
        assert_eq!(gate.range_db(), crate::config_ranges::GATE_RANGE_MAX_DB);

        gate.set_range_db(12.0);
        assert_eq!(gate.range_db(), 12.0);
        let mut quiet = vec![0.0001_f32; 4_800];
        gate.process_block_inplace(&mut quiet);
        let gain_db = util::linear_to_db(f64::from(gate.current_gain()), 1e-10);
        assert!(
            (gain_db + 12.0).abs() < 0.5,
            "expected ~-12 dB attenuation, got {gain_db:.2} dB"
        );
    }

    #[cfg(feature = "vad")]
    #[test]
    fn range_relative_thresholds_scale_with_shallow_range_db() {
        let mut gate = NoiseGate::new(-30.0, 2.0, 20.0, 48_000.0);
        // At default 36 dB range, thresholds closely match legacy 0.35 / 0.20 / 0.12.
        assert!((gate.range_gain_threshold(RECENT_OPEN_GAIN_ATTEN_FRACTION) - 0.3548).abs() < 0.01);
        assert!(
            (gate.range_gain_threshold(SPEECH_CANDIDATE_GAIN_ATTEN_FRACTION) - 0.1986).abs() < 0.01
        );
        assert!(
            (gate.range_gain_threshold(LEVEL_UNCERTAIN_GAIN_ATTEN_FRACTION) - 0.1208).abs() < 0.01
        );

        // At 12 dB range (closed floor ~0.251), all thresholds stay strictly above floor.
        gate.set_range_db(12.0);
        let floor = util::db_to_linear(-12.0);
        assert!(gate.range_gain_threshold(LEVEL_UNCERTAIN_GAIN_ATTEN_FRACTION) > floor + 0.2);
        assert!(
            gate.range_gain_threshold(SPEECH_CANDIDATE_GAIN_ATTEN_FRACTION)
                > gate.range_gain_threshold(LEVEL_UNCERTAIN_GAIN_ATTEN_FRACTION)
        );
        assert!(
            gate.range_gain_threshold(RECENT_OPEN_GAIN_ATTEN_FRACTION)
                > gate.range_gain_threshold(SPEECH_CANDIDATE_GAIN_ATTEN_FRACTION)
        );
    }

    #[test]
    fn effective_threshold_db_tracks_manual_mode() {
        let mut gate = NoiseGate::new(-42.5, 5.0, 50.0, 48_000.0);
        assert_eq!(gate.effective_threshold_db(), -42.5);
        gate.set_threshold(-28.0);
        assert_eq!(gate.effective_threshold_db(), -28.0);
    }

    #[cfg(feature = "vad")]
    #[test]
    fn effective_threshold_db_tracks_auto_and_vad_only_modes() {
        let mut gate = NoiseGate::new(-40.0, 1.0, 20.0, 48_000.0);
        gate.set_vad_auto_gate(Some(VadAutoGate::without_backend(48_000, 0.45)));

        // ThresholdOnly always returns manual threshold.
        gate.set_gate_mode(GateMode::ThresholdOnly);
        gate.set_external_vad_probability(0.9, true);
        assert_eq!(gate.effective_threshold_db(), -40.0);

        // VadAssisted with auto-threshold disabled returns manual threshold.
        gate.set_gate_mode(GateMode::VadAssisted);
        gate.set_auto_threshold(false);
        gate.set_external_vad_probability(0.0, true);
        assert_eq!(gate.effective_threshold_db(), -40.0);

        // VadAssisted with auto-threshold enabled and stale VAD falls back to manual.
        gate.set_auto_threshold(true);
        gate.set_external_vad_probability(0.0, false);
        assert_eq!(gate.effective_threshold_db(), -40.0);

        // VadAssisted with auto-threshold enabled and fresh VAD tracks noise floor + margin.
        gate.set_margin(8.0);
        gate.set_external_vad_probability(0.0, true);
        let noise_amp = 10.0_f32.powf(-32.0 / 20.0);
        for _ in 0..400 {
            let mut block = vec![noise_amp; 480];
            gate.process_block_inplace(&mut block);
        }
        let expected_auto = gate
            .vad_auto_gate
            .as_ref()
            .unwrap()
            .effective_threshold_db();
        assert_eq!(gate.effective_threshold_db(), expected_auto);
        assert!(
            (expected_auto - (-32.0 + 8.0)).abs() < 2.0,
            "expected auto threshold near -24 dB, got {expected_auto}"
        );

        // VadOnly with fresh/available VAD returns NaN (voice detection alone decides).
        gate.set_gate_mode(GateMode::VadOnly);
        gate.set_external_vad_probability(0.8, true);
        assert!(gate.effective_threshold_db().is_nan());

        // VadOnly when VAD is unavailable falls back to manual threshold.
        gate.set_external_vad_probability(0.0, false);
        assert_eq!(gate.effective_threshold_db(), -40.0);
    }
}
