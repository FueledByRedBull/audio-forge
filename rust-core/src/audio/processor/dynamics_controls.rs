use super::control::{
    clamp_control_value, clamp_control_value_f32, effective_limiter_ceiling_db,
    AtomicCompressorControlState, AtomicDeesserControlState, CompressorControlState,
    DeesserControlState, WarmthControlState,
};
use super::{
    AudioProcessor, COMPRESSOR_ATTACK_MAX_MS, COMPRESSOR_ATTACK_MIN_MS,
    COMPRESSOR_BASE_RELEASE_MAX_MS, COMPRESSOR_BASE_RELEASE_MIN_MS, COMPRESSOR_MAKEUP_MAX_DB,
    COMPRESSOR_MAKEUP_MIN_DB, COMPRESSOR_RATIO_MAX, COMPRESSOR_RATIO_MIN,
    COMPRESSOR_RELEASE_MAX_MS, COMPRESSOR_RELEASE_MIN_MS, COMPRESSOR_TARGET_LUFS_MAX,
    COMPRESSOR_TARGET_LUFS_MIN, COMPRESSOR_THRESHOLD_MAX_DB, COMPRESSOR_THRESHOLD_MIN_DB,
    DEESSER_ATTACK_MAX_MS, DEESSER_ATTACK_MIN_MS, DEESSER_AUTO_AMOUNT_MAX, DEESSER_AUTO_AMOUNT_MIN,
    DEESSER_HIGH_CUT_MAX_HZ, DEESSER_HIGH_CUT_MIN_HZ, DEESSER_LOW_CUT_MAX_HZ,
    DEESSER_LOW_CUT_MIN_HZ, DEESSER_MAX_REDUCTION_MAX_DB, DEESSER_MAX_REDUCTION_MIN_DB,
    DEESSER_MIN_BANDWIDTH_HZ, DEESSER_RATIO_MAX, DEESSER_RATIO_MIN, DEESSER_RELEASE_MAX_MS,
    DEESSER_RELEASE_MIN_MS, DEESSER_THRESHOLD_MAX_DB, DEESSER_THRESHOLD_MIN_DB,
    LIMITER_CEILING_MAX_DB, LIMITER_CEILING_MIN_DB, LIMITER_RELEASE_MAX_MS, LIMITER_RELEASE_MIN_MS,
};
use crate::config_ranges::{
    COMPRESSOR_AUTO_MAKEUP_DEFAULT, COMPRESSOR_RELEASE_DEFAULT_MS,
    COMPRESSOR_SIDECHAIN_HIGHPASS_DEFAULT, DEESSER_AUTO_AMOUNT_DEFAULT,
    DEESSER_HIGH_CUT_DEFAULT_HZ, DEESSER_LOW_CUT_DEFAULT_HZ, DEESSER_MAX_REDUCTION_DEFAULT_DB,
    DEESSER_RATIO_DEFAULT, DEESSER_THRESHOLD_DEFAULT_DB, LIMITER_CEILING_DEFAULT_DB,
    WARMTH_CHARACTER_DEFAULT, WARMTH_CHARACTER_MAX, WARMTH_CHARACTER_MIN, WARMTH_DRIVE_DEFAULT_DB,
    WARMTH_DRIVE_MAX_DB, WARMTH_DRIVE_MIN_DB, WARMTH_MIX_DEFAULT, WARMTH_MIX_MAX, WARMTH_MIX_MIN,
};
use std::sync::atomic::Ordering;

impl AudioProcessor {
    /// `clamp_control_value` that counts the non-finite values it drops.
    pub(super) fn clamp_live_control(
        &self,
        value: f64,
        min_value: f64,
        max_value: f64,
    ) -> Option<f64> {
        let clamped = clamp_control_value(value, min_value, max_value);
        if clamped.is_none() {
            self.shared
                .dsp
                .rejected_control_value_count
                .fetch_add(1, Ordering::Relaxed);
        }
        clamped
    }

    /// `clamp_control_value_f32` that counts the non-finite values it drops.
    pub(super) fn clamp_live_control_f32(
        &self,
        value: f32,
        min_value: f32,
        max_value: f32,
    ) -> Option<f32> {
        let clamped = clamp_control_value_f32(value, min_value, max_value);
        if clamped.is_none() {
            self.shared
                .dsp
                .rejected_control_value_count
                .fetch_add(1, Ordering::Relaxed);
        }
        clamped
    }

    /// Clamp `value` into `slot`; a non-finite value keeps the slot (and is counted).
    pub(super) fn clamp_into(&self, slot: &mut f64, value: f64, min_value: f64, max_value: f64) {
        if let Some(clamped) = self.clamp_live_control(value, min_value, max_value) {
            *slot = clamped;
        }
    }

    /// `clamp_into` for the f32 (VAD gate) controls.
    #[cfg(feature = "vad")]
    pub(super) fn clamp_into_f32(
        &self,
        slot: &mut f32,
        value: f32,
        min_value: f32,
        max_value: f32,
    ) {
        if let Some(clamped) = self.clamp_live_control_f32(value, min_value, max_value) {
            *slot = clamped;
        }
    }

    /// Non-finite values that clamping live setters ignored since creation.
    pub fn get_rejected_control_value_count(&self) -> u64 {
        self.shared
            .dsp
            .rejected_control_value_count
            .load(Ordering::Relaxed)
    }

    // === De-Esser Controls ===

    pub fn get_deesser_auto_amount(&self) -> f64 {
        if let Ok(d) = self.shared.deesser.shadow.lock() {
            d.auto_amount()
        } else {
            DEESSER_AUTO_AMOUNT_DEFAULT
        }
    }

    pub fn get_deesser_low_cut_hz(&self) -> f64 {
        if let Ok(d) = self.shared.deesser.shadow.lock() {
            d.low_cut_hz()
        } else {
            DEESSER_LOW_CUT_DEFAULT_HZ
        }
    }

    pub fn get_deesser_high_cut_hz(&self) -> f64 {
        if let Ok(d) = self.shared.deesser.shadow.lock() {
            d.high_cut_hz()
        } else {
            DEESSER_HIGH_CUT_DEFAULT_HZ
        }
    }

    pub fn get_deesser_threshold_db(&self) -> f64 {
        if let Ok(d) = self.shared.deesser.shadow.lock() {
            d.threshold_db()
        } else {
            DEESSER_THRESHOLD_DEFAULT_DB
        }
    }

    pub fn get_deesser_ratio(&self) -> f64 {
        if let Ok(d) = self.shared.deesser.shadow.lock() {
            d.ratio()
        } else {
            DEESSER_RATIO_DEFAULT
        }
    }

    pub fn get_deesser_max_reduction_db(&self) -> f64 {
        if let Ok(d) = self.shared.deesser.shadow.lock() {
            d.max_reduction_db()
        } else {
            DEESSER_MAX_REDUCTION_DEFAULT_DB
        }
    }

    pub fn get_deesser_gain_reduction_db(&self) -> f32 {
        f32::from_bits(self.shared.deesser.gain_reduction.load(Ordering::Relaxed))
    }

    pub fn get_deesser_detector_confidence(&self) -> f32 {
        f32::from_bits(
            self.shared
                .deesser
                .detector_confidence
                .load(Ordering::Relaxed),
        )
    }

    // === Compressor Controls ===

    /// Check if compressor is enabled
    pub fn is_compressor_enabled(&self) -> bool {
        self.shared.compressor.enabled.load(Ordering::Acquire)
    }

    /// Set compressor threshold in dB
    pub fn set_compressor_threshold(&self, threshold_db: f64) {
        let Some(threshold_db) = self.clamp_live_control(
            threshold_db,
            COMPRESSOR_THRESHOLD_MIN_DB,
            COMPRESSOR_THRESHOLD_MAX_DB,
        ) else {
            return;
        };
        if let Ok(mut c) = self.shared.compressor.shadow.lock() {
            c.set_threshold(threshold_db);
        }
        if let Ok(mut control) = self.shared.compressor.control.lock() {
            control.threshold_db = threshold_db;
        }
        self.shared
            .compressor
            .rt_control
            .set_threshold_db(threshold_db);
        self.shared.compressor.dirty.store(true, Ordering::Release);
    }

    /// Get compressor release time.
    ///
    /// Note: When adaptive release is enabled, this returns the base release time.
    /// Use get_compressor_current_release() for the actual adaptive release time.
    pub fn get_compressor_release(&self) -> f64 {
        if let Ok(c) = self.shared.compressor.shadow.lock() {
            if c.adaptive_release() {
                // Return base release when adaptive mode is active
                c.base_release_ms()
            } else {
                // Return current release when in manual mode
                c.current_release_time()
            }
        } else {
            COMPRESSOR_RELEASE_DEFAULT_MS
        }
    }

    /// Check whether the detector sidechain high-pass is enabled.
    pub fn get_compressor_sidechain_highpass_enabled(&self) -> bool {
        if let Ok(c) = self.shared.compressor.shadow.lock() {
            c.sidechain_highpass_enabled()
        } else {
            COMPRESSOR_SIDECHAIN_HIGHPASS_DEFAULT
        }
    }

    // === Warmth Controls ===

    /// Enable/disable warmth saturator.
    pub fn set_warmth_enabled(&self, enabled: bool) {
        self.shared.warmth.enabled.store(enabled, Ordering::Release);
        if let Ok(mut w) = self.shared.warmth.shadow.lock() {
            w.set_enabled(enabled);
        }
        if let Ok(mut control) = self.shared.warmth.control.lock() {
            control.enabled = enabled;
        }
        self.shared.warmth.rt_control.set_enabled(enabled);
        self.shared.warmth.dirty.store(true, Ordering::Release);
    }

    /// Check if warmth saturator is enabled.
    pub fn is_warmth_enabled(&self) -> bool {
        self.shared.warmth.enabled.load(Ordering::Acquire)
    }

    /// Set warmth drive in dB.
    pub fn set_warmth_drive_db(&self, drive_db: f64) {
        let Some(drive_db) =
            self.clamp_live_control(drive_db, WARMTH_DRIVE_MIN_DB, WARMTH_DRIVE_MAX_DB)
        else {
            return;
        };
        if let Ok(mut w) = self.shared.warmth.shadow.lock() {
            w.set_drive_db(drive_db);
        }
        if let Ok(mut control) = self.shared.warmth.control.lock() {
            control.drive_db = drive_db;
        }
        self.shared.warmth.rt_control.set_drive_db(drive_db);
        self.shared.warmth.dirty.store(true, Ordering::Release);
    }

    /// Get warmth drive in dB.
    pub fn get_warmth_drive_db(&self) -> f64 {
        if let Ok(w) = self.shared.warmth.shadow.lock() {
            w.drive_db()
        } else {
            WARMTH_DRIVE_DEFAULT_DB
        }
    }

    /// Set warmth triode bias character (`0.0..=1.0`).
    pub fn set_warmth_character(&self, character: f64) {
        let Some(character) =
            self.clamp_live_control(character, WARMTH_CHARACTER_MIN, WARMTH_CHARACTER_MAX)
        else {
            return;
        };
        if let Ok(mut w) = self.shared.warmth.shadow.lock() {
            w.set_character(character);
        }
        if let Ok(mut control) = self.shared.warmth.control.lock() {
            control.character = character;
        }
        self.shared.warmth.rt_control.set_character(character);
        self.shared.warmth.dirty.store(true, Ordering::Release);
    }

    /// Get warmth triode bias character (`0.0..=1.0`).
    pub fn get_warmth_character(&self) -> f64 {
        if let Ok(w) = self.shared.warmth.shadow.lock() {
            w.character()
        } else {
            WARMTH_CHARACTER_DEFAULT
        }
    }

    /// Set warmth wet/dry mix (`0.0..=1.0`).
    pub fn set_warmth_mix(&self, mix: f64) {
        let Some(mix) = self.clamp_live_control(mix, WARMTH_MIX_MIN, WARMTH_MIX_MAX) else {
            return;
        };
        if let Ok(mut w) = self.shared.warmth.shadow.lock() {
            w.set_mix(mix);
        }
        if let Ok(mut control) = self.shared.warmth.control.lock() {
            control.mix = mix;
        }
        self.shared.warmth.rt_control.set_mix(mix);
        self.shared.warmth.dirty.store(true, Ordering::Release);
    }

    /// Get warmth wet/dry mix (`0.0..=1.0`).
    pub fn get_warmth_mix(&self) -> f64 {
        if let Ok(w) = self.shared.warmth.shadow.lock() {
            w.mix()
        } else {
            WARMTH_MIX_DEFAULT
        }
    }

    /// Apply all warmth settings atomically in a single RT seqlock publication.
    pub fn apply_warmth_settings(&self, enabled: bool, drive_db: f64, character: f64, mix: f64) {
        let mut state = self
            .shared
            .warmth
            .control
            .lock()
            .map(|control| control.clone())
            .unwrap_or_else(|_| WarmthControlState::new());
        state.enabled = enabled;
        self.clamp_into(
            &mut state.drive_db,
            drive_db,
            WARMTH_DRIVE_MIN_DB,
            WARMTH_DRIVE_MAX_DB,
        );
        self.clamp_into(
            &mut state.character,
            character,
            WARMTH_CHARACTER_MIN,
            WARMTH_CHARACTER_MAX,
        );
        self.clamp_into(&mut state.mix, mix, WARMTH_MIX_MIN, WARMTH_MIX_MAX);

        self.shared
            .warmth
            .enabled
            .store(state.enabled, Ordering::Release);
        if let Ok(mut w) = self.shared.warmth.shadow.lock() {
            w.set_parameters(state.enabled, state.drive_db, state.character, state.mix);
        }
        self.shared.warmth.rt_control.publish(&state);
        if let Ok(mut control) = self.shared.warmth.control.lock() {
            *control = state;
        }
        self.shared.warmth.dirty.store(true, Ordering::Release);
    }

    // === Limiter Controls ===

    /// Enable/disable limiter
    pub fn set_limiter_enabled(&self, enabled: bool) {
        self.shared
            .limiter
            .enabled
            .store(enabled, Ordering::Release);
        if let Ok(mut l) = self.shared.limiter.shadow.lock() {
            l.set_enabled(enabled);
        }
        if let Ok(mut control) = self.shared.limiter.control.lock() {
            control.enabled = enabled;
        }
        self.shared.limiter.rt_control.set_enabled(enabled);
        self.shared.limiter.dirty.store(true, Ordering::Release);
    }

    /// Check if limiter is enabled
    pub fn is_limiter_enabled(&self) -> bool {
        self.shared.limiter.enabled.load(Ordering::Acquire)
    }

    /// Set limiter ceiling in dB
    pub fn set_limiter_ceiling(&self, ceiling_db: f64) {
        let Some(ceiling_db) =
            self.clamp_live_control(ceiling_db, LIMITER_CEILING_MIN_DB, LIMITER_CEILING_MAX_DB)
        else {
            return;
        };
        let careful_output_enabled = self.is_limiter_careful_output_enabled();
        let effective_ceiling_db = effective_limiter_ceiling_db(ceiling_db, careful_output_enabled);
        if let Ok(mut l) = self.shared.limiter.shadow.lock() {
            l.set_ceiling(effective_ceiling_db);
        }
        if let Ok(mut control) = self.shared.limiter.control.lock() {
            control.ceiling_db = ceiling_db;
        }
        self.shared.limiter.rt_control.set_ceiling_db(ceiling_db);
        self.shared.limiter.dirty.store(true, Ordering::Release);
    }

    /// Enable or disable conservative limiter headroom.
    pub fn set_limiter_careful_output_enabled(&self, enabled: bool) {
        let mut requested_ceiling_db = LIMITER_CEILING_DEFAULT_DB;
        if let Ok(mut control) = self.shared.limiter.control.lock() {
            control.careful_output_enabled = enabled;
            requested_ceiling_db = control.ceiling_db;
        }
        let effective_ceiling_db = effective_limiter_ceiling_db(requested_ceiling_db, enabled);
        if let Ok(mut l) = self.shared.limiter.shadow.lock() {
            l.set_ceiling(effective_ceiling_db);
        }
        self.shared
            .limiter
            .rt_control
            .set_careful_output_enabled(enabled);
        self.shared.limiter.dirty.store(true, Ordering::Release);
    }

    /// Check whether conservative limiter headroom is enabled.
    pub fn is_limiter_careful_output_enabled(&self) -> bool {
        self.shared
            .limiter
            .rt_control
            .careful_output_enabled
            .load(Ordering::Acquire)
    }

    /// Effective runtime limiter ceiling after careful-output headroom.
    pub fn limiter_effective_ceiling_db(&self) -> f64 {
        if let Ok(control) = self.shared.limiter.control.lock() {
            effective_limiter_ceiling_db(control.ceiling_db, control.careful_output_enabled)
        } else {
            effective_limiter_ceiling_db(
                LIMITER_CEILING_DEFAULT_DB,
                self.is_limiter_careful_output_enabled(),
            )
        }
    }

    /// Set limiter release time in ms
    pub fn set_limiter_release(&self, release_ms: f64) {
        let Some(release_ms) =
            self.clamp_live_control(release_ms, LIMITER_RELEASE_MIN_MS, LIMITER_RELEASE_MAX_MS)
        else {
            return;
        };
        if let Ok(mut l) = self.shared.limiter.shadow.lock() {
            l.set_release_time(release_ms);
        }
        if let Ok(mut control) = self.shared.limiter.control.lock() {
            control.release_ms = release_ms;
        }
        self.shared.limiter.rt_control.set_release_ms(release_ms);
        self.shared.limiter.dirty.store(true, Ordering::Release);
    }

    // === Auto Makeup Gain Controls ===

    /// Get compressor auto makeup gain mode
    pub fn get_compressor_auto_makeup_enabled(&self) -> bool {
        if let Ok(c) = self.shared.compressor.shadow.lock() {
            c.auto_makeup_enabled()
        } else {
            COMPRESSOR_AUTO_MAKEUP_DEFAULT
        }
    }

    /// Get compressor current LUFS
    pub fn get_compressor_current_lufs(&self) -> f64 {
        f64::from_bits(self.shared.compressor.current_lufs.load(Ordering::Relaxed))
    }

    /// Get compressor current makeup gain
    pub fn get_compressor_current_makeup_gain(&self) -> f64 {
        f64::from_bits(
            self.shared
                .compressor
                .current_makeup_gain
                .load(Ordering::Relaxed),
        )
    }
}

impl AtomicDeesserControlState {
    /// Publish every field in one seqlock update so the DSP thread never
    /// snapshots a half-applied combination such as a new low cut with an old
    /// high cut.
    fn publish(&self, state: &DeesserControlState) {
        self.update(|atomic| {
            atomic.enabled.store(state.enabled, Ordering::Relaxed);
            atomic
                .auto_enabled
                .store(state.auto_enabled, Ordering::Relaxed);
            atomic
                .auto_amount_bits
                .store(state.auto_amount.to_bits(), Ordering::Relaxed);
            atomic
                .low_cut_hz_bits
                .store(state.low_cut_hz.to_bits(), Ordering::Relaxed);
            atomic
                .high_cut_hz_bits
                .store(state.high_cut_hz.to_bits(), Ordering::Relaxed);
            atomic
                .threshold_db_bits
                .store(state.threshold_db.to_bits(), Ordering::Relaxed);
            atomic
                .ratio_bits
                .store(state.ratio.to_bits(), Ordering::Relaxed);
            atomic
                .attack_ms_bits
                .store(state.attack_ms.to_bits(), Ordering::Relaxed);
            atomic
                .release_ms_bits
                .store(state.release_ms.to_bits(), Ordering::Relaxed);
            atomic
                .max_reduction_db_bits
                .store(state.max_reduction_db.to_bits(), Ordering::Relaxed);
        });
    }
}

impl AtomicCompressorControlState {
    /// Publish every field in one seqlock update (see the de-esser version).
    fn publish(&self, state: &CompressorControlState) {
        self.update(|atomic| {
            atomic.enabled.store(state.enabled, Ordering::Relaxed);
            atomic
                .threshold_db_bits
                .store(state.threshold_db.to_bits(), Ordering::Relaxed);
            atomic
                .ratio_bits
                .store(state.ratio.to_bits(), Ordering::Relaxed);
            atomic
                .attack_ms_bits
                .store(state.attack_ms.to_bits(), Ordering::Relaxed);
            atomic
                .base_release_ms_bits
                .store(state.base_release_ms.to_bits(), Ordering::Relaxed);
            atomic
                .makeup_gain_db_bits
                .store(state.makeup_gain_db.to_bits(), Ordering::Relaxed);
            atomic
                .adaptive_release
                .store(state.adaptive_release, Ordering::Relaxed);
            atomic
                .auto_makeup_enabled
                .store(state.auto_makeup_enabled, Ordering::Relaxed);
            atomic
                .target_lufs_bits
                .store(state.target_lufs.to_bits(), Ordering::Relaxed);
            atomic.noise_reference_reliability_bits.store(
                state.noise_reference_reliability.to_bits(),
                Ordering::Relaxed,
            );
            atomic
                .sidechain_highpass_enabled
                .store(state.sidechain_highpass_enabled, Ordering::Relaxed);
        });
    }
}

impl AudioProcessor {
    /// Apply a complete de-esser configuration as one published snapshot.
    ///
    /// Each value is clamped like its single setter and a non-finite value
    /// keeps the current one. A cut pair that violates the minimum bandwidth
    /// moves the low cut, so the published pair is always valid.
    pub(super) fn apply_deesser_settings(&self, requested: &DeesserControlState) {
        let mut state = self
            .shared
            .deesser
            .control
            .lock()
            .map(|control| control.clone())
            .unwrap_or_else(|_| DeesserControlState::new());
        state.enabled = requested.enabled;
        state.auto_enabled = requested.auto_enabled;
        self.clamp_into(
            &mut state.auto_amount,
            requested.auto_amount,
            DEESSER_AUTO_AMOUNT_MIN,
            DEESSER_AUTO_AMOUNT_MAX,
        );
        self.clamp_into(
            &mut state.low_cut_hz,
            requested.low_cut_hz,
            DEESSER_LOW_CUT_MIN_HZ,
            DEESSER_LOW_CUT_MAX_HZ,
        );
        self.clamp_into(
            &mut state.high_cut_hz,
            requested.high_cut_hz,
            DEESSER_HIGH_CUT_MIN_HZ,
            DEESSER_HIGH_CUT_MAX_HZ,
        );
        self.clamp_into(
            &mut state.threshold_db,
            requested.threshold_db,
            DEESSER_THRESHOLD_MIN_DB,
            DEESSER_THRESHOLD_MAX_DB,
        );
        self.clamp_into(
            &mut state.ratio,
            requested.ratio,
            DEESSER_RATIO_MIN,
            DEESSER_RATIO_MAX,
        );
        self.clamp_into(
            &mut state.attack_ms,
            requested.attack_ms,
            DEESSER_ATTACK_MIN_MS,
            DEESSER_ATTACK_MAX_MS,
        );
        self.clamp_into(
            &mut state.release_ms,
            requested.release_ms,
            DEESSER_RELEASE_MIN_MS,
            DEESSER_RELEASE_MAX_MS,
        );
        self.clamp_into(
            &mut state.max_reduction_db,
            requested.max_reduction_db,
            DEESSER_MAX_REDUCTION_MIN_DB,
            DEESSER_MAX_REDUCTION_MAX_DB,
        );
        if state.high_cut_hz <= state.low_cut_hz + DEESSER_MIN_BANDWIDTH_HZ {
            state.low_cut_hz = (state.high_cut_hz - DEESSER_MIN_BANDWIDTH_HZ)
                .clamp(DEESSER_LOW_CUT_MIN_HZ, DEESSER_LOW_CUT_MAX_HZ);
        }

        if let Ok(mut d) = self.shared.deesser.shadow.lock() {
            d.set_enabled(state.enabled);
            d.set_auto_enabled(state.auto_enabled);
            d.set_auto_amount(state.auto_amount);
            d.set_low_cut_hz(state.low_cut_hz);
            d.set_high_cut_hz(state.high_cut_hz);
            d.set_threshold_db(state.threshold_db);
            d.set_ratio(state.ratio);
            d.set_attack_ms(state.attack_ms);
            d.set_release_ms(state.release_ms);
            d.set_max_reduction_db(state.max_reduction_db);
        }
        self.shared.deesser.rt_control.publish(&state);
        if let Ok(mut control) = self.shared.deesser.control.lock() {
            *control = state;
        }
        self.shared.deesser.dirty.store(true, Ordering::Release);
    }

    /// Apply a complete compressor configuration as one published snapshot.
    ///
    /// `base_release_ms` is the release for the requested mode: the adaptive
    /// base (20-200 ms) when adaptive release is on, the manual release
    /// (10-1000 ms) otherwise.
    pub(super) fn apply_compressor_settings(&self, requested: &CompressorControlState) {
        let mut state = self
            .shared
            .compressor
            .control
            .lock()
            .map(|control| control.clone())
            .unwrap_or_else(|_| CompressorControlState::new());
        state.enabled = requested.enabled;
        state.adaptive_release = requested.adaptive_release;
        state.auto_makeup_enabled = requested.auto_makeup_enabled;
        state.sidechain_highpass_enabled = requested.sidechain_highpass_enabled;
        let (release_min, release_max) = if state.adaptive_release {
            (
                COMPRESSOR_BASE_RELEASE_MIN_MS,
                COMPRESSOR_BASE_RELEASE_MAX_MS,
            )
        } else {
            (COMPRESSOR_RELEASE_MIN_MS, COMPRESSOR_RELEASE_MAX_MS)
        };
        self.clamp_into(
            &mut state.threshold_db,
            requested.threshold_db,
            COMPRESSOR_THRESHOLD_MIN_DB,
            COMPRESSOR_THRESHOLD_MAX_DB,
        );
        self.clamp_into(
            &mut state.ratio,
            requested.ratio,
            COMPRESSOR_RATIO_MIN,
            COMPRESSOR_RATIO_MAX,
        );
        self.clamp_into(
            &mut state.attack_ms,
            requested.attack_ms,
            COMPRESSOR_ATTACK_MIN_MS,
            COMPRESSOR_ATTACK_MAX_MS,
        );
        self.clamp_into(
            &mut state.base_release_ms,
            requested.base_release_ms,
            release_min,
            release_max,
        );
        self.clamp_into(
            &mut state.makeup_gain_db,
            requested.makeup_gain_db,
            COMPRESSOR_MAKEUP_MIN_DB,
            COMPRESSOR_MAKEUP_MAX_DB,
        );
        self.clamp_into(
            &mut state.target_lufs,
            requested.target_lufs,
            COMPRESSOR_TARGET_LUFS_MIN,
            COMPRESSOR_TARGET_LUFS_MAX,
        );
        self.clamp_into(
            &mut state.noise_reference_reliability,
            requested.noise_reference_reliability,
            0.0,
            1.0,
        );

        self.shared
            .compressor
            .enabled
            .store(state.enabled, Ordering::Release);
        if let Ok(mut c) = self.shared.compressor.shadow.lock() {
            c.set_enabled(state.enabled);
            c.set_threshold(state.threshold_db);
            c.set_ratio(state.ratio);
            c.set_attack_time(state.attack_ms);
            c.set_adaptive_release(state.adaptive_release);
            c.set_base_release_time(state.base_release_ms);
            if !state.adaptive_release {
                c.set_release_time(state.base_release_ms);
            }
            c.set_makeup_gain(state.makeup_gain_db);
            c.set_sidechain_highpass_enabled(state.sidechain_highpass_enabled);
            c.set_auto_makeup_enabled(state.auto_makeup_enabled);
            c.set_target_lufs(state.target_lufs);
            c.set_noise_reference_reliability(state.noise_reference_reliability);
        }
        self.shared
            .compressor
            .current_makeup_gain
            .store(state.makeup_gain_db.to_bits(), Ordering::Relaxed);
        #[cfg(feature = "vad")]
        let wake_vad = state.enabled && state.auto_makeup_enabled;
        self.shared.compressor.rt_control.publish(&state);
        if let Ok(mut control) = self.shared.compressor.control.lock() {
            *control = state;
        }
        self.shared.compressor.dirty.store(true, Ordering::Release);
        #[cfg(feature = "vad")]
        if wake_vad {
            self.wake_vad_worker();
        }
    }
}
