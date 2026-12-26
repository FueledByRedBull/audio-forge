use super::diagnostics::{
    noise_backend_diagnostics, store_backend_diagnostics, update_backend_diagnostics,
};
use super::{AudioProcessor, RNNOISE_STRENGTH_MAX, RNNOISE_STRENGTH_MIN};
// Engines built only to ask whether a backend loads answer inline: they need
// no worker thread for that.
use crate::dsp::noise_suppressor::{
    new_controlled_noise_suppression_engine as new_noise_suppression_engine,
    new_realtime_noise_suppression_engine,
    ControlledNoiseSuppressionEngine as NoiseSuppressionEngine, NoiseModel,
};
use ringbuf::traits::Producer;
use std::sync::atomic::Ordering;
use std::sync::Arc;

/// What became of a selection settled against a started stream.
#[derive(Debug, PartialEq, Eq)]
pub(super) enum Settled {
    /// The loop runs the model, or an engine for it is queued.
    Applied,
    /// The engine did not load, and the selection went back to the model the
    /// loop runs.
    Dropped,
    /// The engine did not load, but a newer selection stands and was left alone.
    Superseded,
}

impl AudioProcessor {
    // === Noise Suppression Controls ===

    /// Enable/disable noise suppression
    pub fn set_rnnoise_enabled(&self, enabled: bool) {
        self.shared
            .suppressor
            .enabled
            .store(enabled, Ordering::Release);
        if let Ok(mut control) = self.shared.suppressor.control.lock() {
            control.enabled = enabled;
        }
        self.shared.suppressor.rt_control.set_enabled(enabled);
        if !enabled {
            self.shared
                .suppressor
                .reset_requested
                .store(true, Ordering::Release);
        }
        self.shared.suppressor.dirty.store(true, Ordering::Release);
    }

    /// Check if noise suppression is enabled
    pub fn is_rnnoise_enabled(&self) -> bool {
        self.shared.suppressor.enabled.load(Ordering::Acquire)
    }

    /// Set noise suppression wet/dry mix strength (0.0 = fully dry, 1.0 = fully wet)
    pub fn set_rnnoise_strength(&self, strength: f32) {
        let Some(clamped) =
            self.clamp_live_control_f32(strength, RNNOISE_STRENGTH_MIN, RNNOISE_STRENGTH_MAX)
        else {
            return;
        };
        let bits = clamped.to_bits();
        self.shared
            .suppressor
            .strength
            .store(bits, Ordering::Relaxed);
    }

    /// Get current noise suppression strength
    pub fn get_rnnoise_strength(&self) -> f32 {
        f32::from_bits(self.shared.suppressor.strength.load(Ordering::Relaxed))
    }

    /// Set DeepFilter attenuation limit in dB (clamped/validated to [6.0, 30.0]).
    pub fn set_noise_suppression_attenuation_limit_db(&self, limit_db: f32) -> Result<(), String> {
        let min_db = crate::config_ranges::DEEPFILTER_ATTENUATION_LIMIT_MIN_DB as f32;
        let max_db = crate::config_ranges::DEEPFILTER_ATTENUATION_LIMIT_MAX_DB as f32;
        if !limit_db.is_finite() || !(min_db..=max_db).contains(&limit_db) {
            return Err(format!(
                "attenuation_limit_db must be finite and between {min_db} and {max_db} dB"
            ));
        }
        self.shared
            .suppressor
            .attenuation_limit_db
            .store(limit_db.to_bits(), Ordering::Relaxed);
        if let Ok(mut control) = self.shared.suppressor.control.lock() {
            control.attenuation_limit_db = limit_db;
        }
        self.shared
            .suppressor
            .rt_control
            .set_attenuation_limit_db(limit_db);
        self.shared.suppressor.dirty.store(true, Ordering::Release);
        Ok(())
    }

    /// Get current DeepFilter attenuation limit in dB.
    pub fn get_noise_suppression_attenuation_limit_db(&self) -> f32 {
        f32::from_bits(
            self.shared
                .suppressor
                .attenuation_limit_db
                .load(Ordering::Relaxed),
        )
    }

    /// Set noise suppression model
    /// Returns true if successful
    pub fn set_noise_model(&self, model: NoiseModel) -> bool {
        self.drain_retired_suppressors();

        if self.get_noise_model() == model {
            return true;
        }

        #[cfg(feature = "deepfilter")]
        {
            if matches!(
                model,
                NoiseModel::DeepFilterNetLL | NoiseModel::DeepFilterNet
            ) && !crate::dsp::noise_suppressor::deepfilter_experimental_enabled()
            {
                return false;
            }
        }

        self.select_noise_model(model, self.engine_builder())
    }

    /// Builds the engines of this processor: `build(model, true)` for the live
    /// loop (inference at a worker), `build(model, false)` for one that only
    /// shows whether the backend loads, which a stopped processor needs and
    /// must not give a worker thread.
    pub(super) fn engine_builder(
        &self,
    ) -> impl Fn(NoiseModel, bool) -> NoiseSuppressionEngine + '_ {
        move |model, realtime| {
            let strength = Arc::clone(&self.shared.suppressor.strength);
            let engine = if realtime {
                let mut rt_engine = new_realtime_noise_suppression_engine(model, strength);
                rt_engine.set_done_wake(Arc::clone(&self.shared.dsp.wake_signal));
                rt_engine
            } else {
                new_noise_suppression_engine(model, strength)
            };
            engine.set_attenuation_limit_db(self.get_noise_suppression_attenuation_limit_db());
            engine
        }
    }

    pub(super) fn select_noise_model(
        &self,
        model: NoiseModel,
        build: impl Fn(NoiseModel, bool) -> NoiseSuppressionEngine,
    ) -> bool {
        let running = self.shared.stream.running.load(Ordering::Acquire);
        let previous = self.get_noise_model();
        let new_engine = build(model, running);
        let backend_diagnostics = noise_backend_diagnostics(&new_engine);

        if model != NoiseModel::RNNoise && !backend_diagnostics.available {
            // A neural backend can construct a dry fallback when an asset or
            // runtime fails. Reject selection so the UI does not mistake that
            // fallback for active suppression.
            store_backend_diagnostics(
                &self.shared.suppressor.backend_available,
                &self.shared.suppressor.backend_failed,
                &self.shared.suppressor.backend_error,
                backend_diagnostics,
            );
            return false;
        }

        if running {
            // The model is selected before its engine can be seen in the queue:
            // a loop pass that finds `dirty` set for another reason retires a
            // queued engine whose model is not the selected one.
            self.record_selected_model(model);
            let queued = if let Ok(mut tx_guard) = self.shared.suppressor.pending_tx.lock() {
                if let Some(tx) = tx_guard.as_mut() {
                    tx.try_push(new_engine).is_ok()
                } else {
                    false
                }
            } else {
                false
            };

            if !queued {
                self.replace_selection(Some(model), previous);
                return false;
            }
            store_backend_diagnostics(
                &self.shared.suppressor.backend_available,
                &self.shared.suppressor.backend_failed,
                &self.shared.suppressor.backend_error,
                backend_diagnostics,
            );
        } else {
            update_backend_diagnostics(
                &self.shared.suppressor.backend_available,
                &self.shared.suppressor.backend_failed,
                &self.shared.suppressor.backend_error,
                &new_engine,
            );
            self.record_selected_model(model);
        }

        self.shared
            .suppressor
            .reset_requested
            .store(true, Ordering::Release);
        self.shared.suppressor.dirty.store(true, Ordering::Release);
        // The stream can have started while the engine loaded (a model load
        // takes a few hundred milliseconds) or while the selection was being
        // recorded. `start` does not wait for this call.
        if !running && self.shared.stream.running.load(Ordering::Acquire) {
            // The caller hears the answer, so nothing is counted here.
            return self.settle_selection_with_started_stream(model, build) == Settled::Applied;
        }
        true
    }

    pub(super) fn record_selected_model(&self, model: NoiseModel) {
        self.replace_selection(None, model);
    }

    /// Record `model` as the selection; with `only_over`, only while that is
    /// still the selection. The control lock is held through all three writes,
    /// so a conditional replace never sees half of another recording. Returns
    /// whether it recorded.
    fn replace_selection(&self, only_over: Option<NoiseModel>, model: NoiseModel) -> bool {
        let suppressor = &self.shared.suppressor;
        let mut control = suppressor.control.lock();
        let current = suppressor.current_model.load(Ordering::Acquire);
        if only_over.is_some_and(|over| over as u8 != current) {
            return false;
        }
        if let Ok(control) = control.as_mut() {
            control.model = model;
        }
        suppressor.rt_control.set_model(model);
        suppressor
            .current_model
            .store(model as u8, Ordering::Release);
        true
    }

    /// The stream began on the model it found then, and only a queued engine
    /// moves it to another. When it found `model` already, nothing is needed.
    /// When the engine cannot be built the selection is undone, to the model the
    /// loop runs, so the control and the loop agree and nothing waits for an
    /// engine that will not come. A newer selection made while the engine was
    /// loading stays.
    pub(super) fn settle_selection_with_started_stream(
        &self,
        model: NoiseModel,
        build: impl Fn(NoiseModel, bool) -> NoiseSuppressionEngine,
    ) -> Settled {
        let live = self.shared.suppressor.engine_model.load(Ordering::Acquire);
        if live == model as u8 || self.rebuild_with(model, build) {
            Settled::Applied
        } else if self.replace_selection(Some(model), model_from_code(live)) {
            Settled::Dropped
        } else {
            Settled::Superseded
        }
    }

    /// `start`'s settle of a selection made while it was opening the stream.
    /// That selection's caller has long been told it worked, so a drop is
    /// counted for the diagnostics, where the window finds it.
    pub(super) fn settle_selection_after_start(
        &self,
        build: impl Fn(NoiseModel, bool) -> NoiseSuppressionEngine,
    ) {
        if self.settle_selection_with_started_stream(self.get_noise_model(), build)
            == Settled::Dropped
        {
            self.shared
                .suppressor
                .dropped_selection_count
                .fetch_add(1, Ordering::Relaxed);
        }
    }

    pub(super) fn rebuild_noise_suppressor(&self) -> bool {
        self.rebuild_with(self.get_noise_model(), self.engine_builder())
    }

    fn rebuild_with(
        &self,
        model: NoiseModel,
        build: impl Fn(NoiseModel, bool) -> NoiseSuppressionEngine,
    ) -> bool {
        self.drain_retired_suppressors();
        let engine = build(model, true);
        let diagnostics = noise_backend_diagnostics(&engine);
        if model != NoiseModel::RNNoise && !diagnostics.available {
            // A newer selection has its own status; a stale failure must not
            // overwrite it.
            if self.get_noise_model() == model {
                store_backend_diagnostics(
                    &self.shared.suppressor.backend_available,
                    &self.shared.suppressor.backend_failed,
                    &self.shared.suppressor.backend_error,
                    diagnostics,
                );
            }
            return false;
        }

        let queued = self
            .shared
            .suppressor
            .pending_tx
            .lock()
            .ok()
            .and_then(|mut tx| tx.as_mut().map(|tx| tx.try_push(engine).is_ok()))
            .unwrap_or(false);
        if !queued {
            return false;
        }

        store_backend_diagnostics(
            &self.shared.suppressor.backend_available,
            &self.shared.suppressor.backend_failed,
            &self.shared.suppressor.backend_error,
            diagnostics,
        );
        self.shared.suppressor.dirty.store(true, Ordering::Release);
        true
    }

    /// Get current noise suppression model
    pub fn get_noise_model(&self) -> NoiseModel {
        model_from_code(self.shared.suppressor.current_model.load(Ordering::Acquire))
    }

    /// Get list of available noise models
    pub fn list_noise_models(&self) -> Vec<(String, String)> {
        #[cfg_attr(not(feature = "deepfilter"), allow(unused_mut))]
        let mut models = vec![(
            NoiseModel::RNNoise.id().to_string(),
            NoiseModel::RNNoise.display_name().to_string(),
        )];

        #[cfg(feature = "deepfilter")]
        {
            if crate::dsp::noise_suppressor::deepfilter_experimental_enabled() {
                if crate::dsp::deepfilter_ffi::DeepFilterProcessor::is_model_available(
                    crate::dsp::deepfilter_ffi::DeepFilterModel::LowLatency,
                ) {
                    models.push((
                        NoiseModel::DeepFilterNetLL.id().to_string(),
                        NoiseModel::DeepFilterNetLL.display_name().to_string(),
                    ));
                }

                if crate::dsp::deepfilter_ffi::DeepFilterProcessor::is_model_available(
                    crate::dsp::deepfilter_ffi::DeepFilterModel::Standard,
                ) {
                    models.push((
                        NoiseModel::DeepFilterNet.id().to_string(),
                        NoiseModel::DeepFilterNet.display_name().to_string(),
                    ));
                }
            }
        }

        models
    }
}

fn model_from_code(code: u8) -> NoiseModel {
    match code {
        0 => NoiseModel::RNNoise,
        #[cfg(feature = "deepfilter")]
        1 => NoiseModel::DeepFilterNetLL,
        #[cfg(feature = "deepfilter")]
        2 => NoiseModel::DeepFilterNet,
        _ => NoiseModel::RNNoise,
    }
}
