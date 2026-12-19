use super::AudioProcessor;
use crate::dsp::eq::{EqBandConfig, NUM_BANDS};
use pyo3::prelude::*;
use std::sync::atomic::Ordering;

impl AudioProcessor {
    // === EQ Controls ===

    /// Enable/disable EQ
    pub fn set_eq_enabled(&self, enabled: bool) {
        self.shared.eq.enabled.store(enabled, Ordering::Release);
        if let Ok(mut e) = self.shared.eq.tone_shadow.lock() {
            e.set_enabled(enabled);
        }
        if let Ok(mut e) = self.shared.eq.correction_shadow.lock() {
            e.set_enabled(enabled);
        }
        self.shared.eq.control.set_enabled(enabled);
        self.shared.eq.dirty.store(true, Ordering::Release);
    }

    /// Check if EQ is enabled
    pub fn is_eq_enabled(&self) -> bool {
        self.shared.eq.enabled.load(Ordering::Acquire)
    }

    /// Get one complete typed EQ band configuration.
    pub fn get_eq_band_config(&self, band: usize) -> Option<EqBandConfig> {
        if let Ok(e) = self.shared.eq.tone_shadow.lock() {
            e.get_band_config(band)
        } else {
            None
        }
    }

    /// Get all 10 typed tone EQ band configurations.
    pub fn get_eq_band_configs(&self) -> Vec<EqBandConfig> {
        if let Ok(eq) = self.shared.eq.tone_shadow.lock() {
            (0..NUM_BANDS)
                .filter_map(|index| eq.get_band_config(index))
                .collect()
        } else {
            (0..NUM_BANDS)
                .map(EqBandConfig::default_for_index)
                .collect()
        }
    }

    /// Get dynamic EQ parameters for one tone band.
    pub fn get_eq_band_dynamic(&self, band: usize) -> Option<(bool, f64, f64, f64, f64)> {
        self.get_eq_band_config(band).map(|config| {
            (
                config.dynamic_enabled,
                config.dynamic_threshold_db,
                config.dynamic_range_db,
                config.dynamic_attack_ms,
                config.dynamic_release_ms,
            )
        })
    }

    /// Update dynamic EQ parameters for one tone band atomically.
    pub fn set_eq_band_dynamic(
        &self,
        band: usize,
        enabled: bool,
        threshold_db: f64,
        range_db: f64,
        attack_ms: f64,
        release_ms: f64,
    ) -> PyResult<()> {
        self.validate_eq_band_index(band)
            .map_err(PyErr::new::<pyo3::exceptions::PyValueError, _>)?;
        let snapshot = self.shared.eq.control.snapshot().ok_or_else(|| {
            PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(
                "EQ settings changed while reading current band config",
            )
        })?;
        let mut tone_bands = snapshot.tone_bands;
        let mut updated = tone_bands[band];
        updated.dynamic_enabled = enabled;
        updated.dynamic_threshold_db = threshold_db;
        updated.dynamic_range_db = range_db;
        updated.dynamic_attack_ms = attack_ms;
        updated.dynamic_release_ms = release_ms;
        self.validate_eq_band_config(band, updated)
            .map_err(PyErr::new::<pyo3::exceptions::PyValueError, _>)?;
        tone_bands[band] = updated;
        if let Ok(mut eq) = self.shared.eq.tone_shadow.lock() {
            eq.set_band_config(band, updated);
        }
        self.shared
            .eq
            .control
            .set_layers(&snapshot.correction_bands, &tone_bands);
        self.shared.eq.dirty.store(true, Ordering::Release);
        Ok(())
    }

    /// Get live per-band dynamic EQ gain offsets in dB.
    pub fn get_eq_dynamic_gains_db(&self) -> Vec<f32> {
        self.shared
            .eq
            .dynamic_gains_db
            .iter()
            .map(|slot| f32::from_bits(slot.load(Ordering::Relaxed)))
            .collect()
    }

    /// Preserve existing dynamic settings on the tone layer when called from
    /// legacy 6-tuple Python APIs.
    pub(super) fn apply_eq_settings_v2_preserving_dynamic(
        &self,
        mut bands: Vec<EqBandConfig>,
    ) -> PyResult<()> {
        if bands.len() != NUM_BANDS {
            return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(format!(
                "Expected {} bands, got {}",
                NUM_BANDS,
                bands.len()
            )));
        }
        if let Ok(eq) = self.shared.eq.tone_shadow.lock() {
            for (index, band) in bands.iter_mut().enumerate() {
                if let Some(existing) = eq.get_band_config(index) {
                    *band = band.with_dynamic_from(existing);
                }
            }
        }
        self.apply_eq_settings_v2(bands)
    }

    /// Preserve existing dynamic settings on both layers when called from
    /// legacy 6-tuple Python APIs.
    pub(super) fn apply_eq_layers_preserving_dynamic(
        &self,
        mut correction_bands: Vec<EqBandConfig>,
        mut tone_bands: Vec<EqBandConfig>,
    ) -> PyResult<()> {
        if correction_bands.len() != NUM_BANDS || tone_bands.len() != NUM_BANDS {
            return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(format!(
                "Expected {} correction and tone bands, got {} and {}",
                NUM_BANDS,
                correction_bands.len(),
                tone_bands.len()
            )));
        }
        if let Ok(correction_eq) = self.shared.eq.correction_shadow.lock() {
            for (index, band) in correction_bands.iter_mut().enumerate() {
                if let Some(existing) = correction_eq.get_band_config(index) {
                    *band = band.with_dynamic_from(existing);
                }
            }
        }
        if let Ok(tone_eq) = self.shared.eq.tone_shadow.lock() {
            for (index, band) in tone_bands.iter_mut().enumerate() {
                if let Some(existing) = tone_eq.get_band_config(index) {
                    *band = band.with_dynamic_from(existing);
                }
            }
        }
        self.apply_eq_layers(correction_bands, tone_bands)
    }

    /// Apply complete typed settings for all 10 bands atomically.
    pub fn apply_eq_settings_v2(&self, bands: Vec<EqBandConfig>) -> PyResult<()> {
        if bands.len() != NUM_BANDS {
            return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(format!(
                "Expected {} bands, got {}",
                NUM_BANDS,
                bands.len()
            )));
        }
        for (index, config) in bands.iter().copied().enumerate() {
            self.validate_eq_band_config(index, config)
                .map_err(PyErr::new::<pyo3::exceptions::PyValueError, _>)?;
        }

        let snapshot_bands = std::array::from_fn(|index| bands[index]);
        // This complete typed API is the tone-layer update. Preserve measured
        // correction settings published by apply_eq_layers.
        let correction_bands = self
            .shared
            .eq
            .control
            .snapshot()
            .ok_or_else(|| {
                PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(
                    "EQ settings changed while reading the correction layer",
                )
            })?
            .correction_bands;
        if let Ok(mut eq) = self.shared.eq.tone_shadow.lock() {
            for (index, config) in snapshot_bands.iter().copied().enumerate() {
                eq.set_band_config(index, config);
            }
        }
        self.shared
            .eq
            .control
            .set_layers(&correction_bands, &snapshot_bands);
        self.shared.eq.dirty.store(true, Ordering::Release);
        Ok(())
    }

    /// Apply independent measured correction and user tone EQ stages.
    pub fn apply_eq_layers(
        &self,
        correction_bands: Vec<EqBandConfig>,
        tone_bands: Vec<EqBandConfig>,
    ) -> PyResult<()> {
        if correction_bands.len() != NUM_BANDS || tone_bands.len() != NUM_BANDS {
            return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(format!(
                "Expected {} correction and tone bands, got {} and {}",
                NUM_BANDS,
                correction_bands.len(),
                tone_bands.len()
            )));
        }
        for (index, config) in correction_bands.iter().copied().enumerate() {
            self.validate_eq_band_config(index, config)
                .map_err(PyErr::new::<pyo3::exceptions::PyValueError, _>)?;
        }
        for (index, config) in tone_bands.iter().copied().enumerate() {
            self.validate_eq_band_config(index, config)
                .map_err(PyErr::new::<pyo3::exceptions::PyValueError, _>)?;
        }

        let correction_snapshot = std::array::from_fn(|index| correction_bands[index]);
        let tone_snapshot = std::array::from_fn(|index| tone_bands[index]);
        if let Ok(mut correction_eq) = self.shared.eq.correction_shadow.lock() {
            for (index, config) in correction_snapshot.iter().copied().enumerate() {
                correction_eq.set_band_config(index, config);
            }
        }
        if let Ok(mut eq) = self.shared.eq.tone_shadow.lock() {
            for (index, config) in tone_snapshot.iter().copied().enumerate() {
                eq.set_band_config(index, config);
            }
        }
        self.shared
            .eq
            .control
            .set_layers(&correction_snapshot, &tone_snapshot);
        self.shared.eq.dirty.store(true, Ordering::Release);
        Ok(())
    }
}
