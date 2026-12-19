use super::control::{AtomicGateControlState, GateControlState};
use super::{
    AudioProcessor, GATE_ATTACK_MAX_MS, GATE_ATTACK_MIN_MS, GATE_RANGE_MAX_DB, GATE_RANGE_MIN_DB,
    GATE_RELEASE_MAX_MS, GATE_RELEASE_MIN_MS, GATE_THRESHOLD_MAX_DB, GATE_THRESHOLD_MIN_DB,
};
#[cfg(feature = "vad")]
use super::{
    GATE_MARGIN_MAX_DB, GATE_MARGIN_MIN_DB, VAD_HOLD_MAX_MS, VAD_HOLD_MIN_MS, VAD_PRE_GAIN_MAX,
    VAD_PRE_GAIN_MIN, VAD_THRESHOLD_MAX, VAD_THRESHOLD_MIN,
};
use std::sync::atomic::Ordering;

impl AudioProcessor {
    // === Noise Gate Controls ===

    /// Set noise gate threshold
    pub fn set_gate_threshold(&self, threshold_db: f64) {
        let Some(threshold_db) =
            self.clamp_live_control(threshold_db, GATE_THRESHOLD_MIN_DB, GATE_THRESHOLD_MAX_DB)
        else {
            return;
        };
        if let Ok(mut control) = self.shared.gate.control.lock() {
            control.threshold_db = threshold_db;
        }
        self.shared.gate.rt_control.set_threshold_db(threshold_db);
        self.shared.gate.dirty.store(true, Ordering::Release);
    }

    /// Number of rapid gate open/close chatter events since processing start.
    pub fn get_gate_chatter_event_count(&self) -> u64 {
        self.shared.gate.chatter_event_count.load(Ordering::Relaxed)
    }

    /// Whether VAD chatter mitigation is temporarily relaxing the gate.
    pub fn is_gate_auto_relax_active(&self) -> bool {
        self.shared.gate.auto_relax_active.load(Ordering::Relaxed)
    }

    /// Gain the gate applies, in dB (0 when open or off; -120 floor).
    pub fn get_gate_gain_db(&self) -> f32 {
        let gain = f32::from_bits(self.shared.gate.gain_meter.load(Ordering::Relaxed));
        (crate::dsp::util::linear_to_db(f64::from(gain), 1e-6) as f32).clamp(-120.0, 0.0)
    }

    /// Level the gate's detector measures, in dBFS (-120 while no run publishes it).
    pub fn get_gate_detector_db(&self) -> f32 {
        f32::from_bits(self.shared.gate.detector_db.load(Ordering::Relaxed))
    }

    /// Exact live level threshold in dB currently used by the gate, or `None`
    /// when not applicable (VAD-only mode with active VAD, gate disabled, or idle).
    pub fn get_gate_effective_threshold_db(&self) -> Option<f32> {
        let value = f32::from_bits(
            self.shared
                .gate
                .effective_threshold_db
                .load(Ordering::Relaxed),
        );
        value.is_finite().then_some(value)
    }

    // === VAD Gate Controls (VAD feature only) ===

    #[cfg(feature = "vad")]
    /// Get VAD speech probability (0.0-1.0)
    pub fn get_vad_probability(&self) -> f32 {
        f32::from_bits(self.shared.vad.meter_probability.load(Ordering::Relaxed))
    }

    #[cfg(feature = "vad")]
    /// Get fused gate open score (0.0-1.0)
    pub fn get_gate_fused_score(&self) -> f32 {
        f32::from_bits(self.shared.gate.fused_score.load(Ordering::Relaxed))
    }

    #[cfg(feature = "vad")]
    /// Check whether a fresh VAD probability result is available to the realtime gate
    pub fn is_vad_available(&self) -> bool {
        self.shared.vad.available.load(Ordering::Relaxed)
    }

    #[cfg(feature = "vad")]
    /// Check whether the VAD backend (model/runtime) is loaded and healthy,
    /// independent of whether inference is currently paused or warming up
    pub fn is_vad_backend_available(&self) -> bool {
        self.shared.vad.backend_available.load(Ordering::Acquire)
    }

    #[cfg(feature = "vad")]
    /// Set VAD pre-gain to boost weak signals for better speech detection
    /// Default is 1.0 (no gain). Values > 1.0 boost the signal.
    /// This helps with quiet microphones where VAD can't detect speech.
    pub fn set_vad_pre_gain(&self, gain: f32) {
        let Some(gain) = self.clamp_live_control_f32(gain, VAD_PRE_GAIN_MIN, VAD_PRE_GAIN_MAX)
        else {
            return;
        };
        if let Ok(mut control) = self.shared.gate.control.lock() {
            control.pre_gain = gain;
        }
        self.shared.gate.rt_control.set_pre_gain(gain);
        self.shared.gate.dirty.store(true, Ordering::Release);
    }

    #[cfg(feature = "vad")]
    /// Get current VAD pre-gain
    pub fn vad_pre_gain(&self) -> f32 {
        self.shared
            .gate
            .control
            .lock()
            .map(|control| control.pre_gain)
            .unwrap_or(1.0)
    }

    #[cfg(feature = "vad")]
    /// Enable/disable auto-threshold mode (automatically adjusts gate threshold based on noise floor)
    pub fn set_auto_threshold(&self, enabled: bool) {
        if let Ok(mut control) = self.shared.gate.control.lock() {
            control.auto_threshold = enabled;
        }
        self.shared.gate.rt_control.set_auto_threshold(enabled);
        self.shared.gate.dirty.store(true, Ordering::Release);
    }

    #[cfg(feature = "vad")]
    /// Get current noise floor estimate (in dB)
    pub fn get_noise_floor(&self) -> f32 {
        f32::from_bits(self.shared.gate.noise_floor_db.load(Ordering::Relaxed))
    }

    #[cfg(feature = "vad")]
    /// Check if auto-threshold is enabled
    pub fn auto_threshold_enabled(&self) -> bool {
        self.shared
            .gate
            .control
            .lock()
            .map(|control| control.auto_threshold)
            .unwrap_or(false)
    }
}

impl AtomicGateControlState {
    /// Publish every field in one seqlock update (see the de-esser version).
    fn publish(&self, state: &GateControlState) {
        self.update(|atomic| {
            atomic.enabled.store(state.enabled, Ordering::Relaxed);
            atomic
                .threshold_db_bits
                .store(state.threshold_db.to_bits(), Ordering::Relaxed);
            atomic
                .range_db_bits
                .store(state.range_db.to_bits(), Ordering::Relaxed);
            atomic
                .attack_ms_bits
                .store(state.attack_ms.to_bits(), Ordering::Relaxed);
            atomic
                .release_ms_bits
                .store(state.release_ms.to_bits(), Ordering::Relaxed);
            #[cfg(feature = "vad")]
            {
                atomic
                    .gate_mode
                    .store(state.gate_mode as u8, Ordering::Relaxed);
                atomic
                    .vad_threshold_bits
                    .store(state.vad_threshold.to_bits(), Ordering::Relaxed);
                atomic
                    .hold_ms_bits
                    .store(state.hold_ms.to_bits(), Ordering::Relaxed);
                atomic
                    .pre_gain_bits
                    .store(state.pre_gain.to_bits(), Ordering::Relaxed);
                atomic
                    .auto_threshold
                    .store(state.auto_threshold, Ordering::Relaxed);
                atomic
                    .margin_db_bits
                    .store(state.margin_db.to_bits(), Ordering::Relaxed);
            }
        });
    }
}

impl AudioProcessor {
    /// Apply a complete gate configuration as one published snapshot.
    ///
    /// Each value is clamped like its single setter and a non-finite value
    /// keeps the current one.
    pub(super) fn apply_gate_settings(&self, requested: &GateControlState) {
        let mut state = self
            .shared
            .gate
            .control
            .lock()
            .map(|control| control.clone())
            .unwrap_or_else(|_| GateControlState::new());
        state.enabled = requested.enabled;
        self.clamp_into(
            &mut state.threshold_db,
            requested.threshold_db,
            GATE_THRESHOLD_MIN_DB,
            GATE_THRESHOLD_MAX_DB,
        );
        self.clamp_into(
            &mut state.range_db,
            requested.range_db,
            GATE_RANGE_MIN_DB,
            GATE_RANGE_MAX_DB,
        );
        self.clamp_into(
            &mut state.attack_ms,
            requested.attack_ms,
            GATE_ATTACK_MIN_MS,
            GATE_ATTACK_MAX_MS,
        );
        self.clamp_into(
            &mut state.release_ms,
            requested.release_ms,
            GATE_RELEASE_MIN_MS,
            GATE_RELEASE_MAX_MS,
        );
        #[cfg(feature = "vad")]
        {
            state.gate_mode = requested.gate_mode;
            state.auto_threshold = requested.auto_threshold;
            self.clamp_into_f32(
                &mut state.vad_threshold,
                requested.vad_threshold,
                VAD_THRESHOLD_MIN,
                VAD_THRESHOLD_MAX,
            );
            self.clamp_into_f32(
                &mut state.hold_ms,
                requested.hold_ms,
                VAD_HOLD_MIN_MS,
                VAD_HOLD_MAX_MS,
            );
            self.clamp_into_f32(
                &mut state.pre_gain,
                requested.pre_gain,
                VAD_PRE_GAIN_MIN,
                VAD_PRE_GAIN_MAX,
            );
            self.clamp_into_f32(
                &mut state.margin_db,
                requested.margin_db,
                GATE_MARGIN_MIN_DB,
                GATE_MARGIN_MAX_DB,
            );
        }

        #[cfg(feature = "vad")]
        let wake_vad = state.enabled && state.gate_mode != crate::dsp::GateMode::ThresholdOnly;
        self.shared
            .gate
            .enabled
            .store(state.enabled, Ordering::Release);
        self.shared.gate.rt_control.publish(&state);
        if let Ok(mut control) = self.shared.gate.control.lock() {
            *control = state;
        }
        self.shared.gate.dirty.store(true, Ordering::Release);
        #[cfg(feature = "vad")]
        if wake_vad {
            self.wake_vad_worker();
        }
    }
}
