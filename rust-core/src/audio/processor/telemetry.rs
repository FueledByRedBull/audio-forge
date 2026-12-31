//! Batched 60 Hz live telemetry snapshot, native level-meter peak/clip tracker,
//! and batched EQ graph curve evaluation.
//!
//! All reads on `AudioProcessor::get_live_telemetry` are strictly lock-free
//! atomic loads/swaps so GUI polling never contends with the DSP thread or the
//! lifecycle lock. `LevelMeterTracker` and `compute_eq_graph_curves` run solely
//! on the UI/control thread.

use super::routing::{static_input_pre_filter_response_db, InputCleanupMode};
use super::AudioProcessor;
use crate::dsp::eq::{
    config_magnitude_response_db_at, EqBandResponseEvaluator, EqFilterType, NUM_BANDS,
};
use pyo3::prelude::*;
use std::collections::VecDeque;
use std::sync::atomic::Ordering;

const METER_FLOOR_DB: f64 = -120.0;
const METER_CLIP_THRESHOLD_DB: f64 = -0.5;
const DYNAMIC_OFFSET_EPS_DB: f64 = 1.0e-6;
const DYNAMIC_EFFECTIVE_GAIN_CLAMP_DB: f64 = 30.0;
const DEFAULT_DB_MIN: f64 = -60.0;
const DEFAULT_DB_MAX: f64 = 0.0;
const DEFAULT_PEAK_HOLD_DWELL_S: f64 = 0.4;
const DEFAULT_PEAK_DECAY_RATE: f64 = 20.0;
const DEFAULT_CLIP_HOLD_SECONDS: f64 = 3.0;
const DEFAULT_CLIP_STRIP_SECONDS: f64 = 0.5;
const DEFAULT_CLIP_FLAT_TOP_SAMPLES: u64 = 6;
const DEFAULT_RECENT_PEAK_SECONDS: f64 = 10.0;

/// Single lock-free snapshot of every live 60 Hz UI telemetry value.
///
/// When `consume_peaks` is `false` (the default), the three `*_peak_since_read`
/// fields are `None` and the engine's held peaks are left intact. Only the single
/// authorized meter-tick caller should pass `consume_peaks = true`.
#[pyclass(frozen)]
#[derive(Clone, Debug)]
pub struct LiveTelemetrySnapshot {
    #[pyo3(get)]
    pub running: bool,
    #[pyo3(get)]
    pub bypass: bool,
    #[pyo3(get)]
    pub raw_monitor: bool,
    #[pyo3(get)]
    pub input_rms_db: f32,
    #[pyo3(get)]
    pub input_peak_db: f32,
    #[pyo3(get)]
    pub output_rms_db: f32,
    #[pyo3(get)]
    pub output_peak_db: f32,
    #[pyo3(get)]
    pub input_peak_since_read: Option<f32>,
    #[pyo3(get)]
    pub output_pre_limiter_peak_since_read: Option<f32>,
    #[pyo3(get)]
    pub output_peak_since_read: Option<f32>,
    #[pyo3(get)]
    pub input_full_scale_count: u64,
    #[pyo3(get)]
    pub output_full_scale_count: u64,
    #[pyo3(get)]
    pub compressor_enabled: bool,
    #[pyo3(get)]
    pub compressor_gain_reduction_db: f32,
    #[pyo3(get)]
    pub compressor_current_release_ms: f64,
    #[pyo3(get)]
    pub compressor_auto_makeup_enabled: bool,
    #[pyo3(get)]
    pub compressor_current_lufs: f64,
    #[pyo3(get)]
    pub compressor_current_makeup_gain: f64,
    #[pyo3(get)]
    pub deesser_gain_reduction_db: f32,
    #[pyo3(get)]
    pub limiter_gain_reduction_db: f32,
    #[pyo3(get)]
    pub vad_probability: f32,
    #[pyo3(get)]
    pub vad_backend_available: bool,
    #[pyo3(get)]
    pub vad_result_fresh: bool,
    #[pyo3(get)]
    pub noise_floor_db: f32,
    #[pyo3(get)]
    pub gate_gain_db: f32,
    #[pyo3(get)]
    pub gate_detector_db: f32,
    #[pyo3(get)]
    pub gate_effective_threshold_db: Option<f32>,
    #[pyo3(get)]
    pub eq_dynamic_gains_db: Vec<f32>,
    #[pyo3(get)]
    pub aec_active: bool,
    #[pyo3(get)]
    pub aec_erle_db: f32,
    #[pyo3(get)]
    pub aec_delay_ms: f32,
    #[pyo3(get)]
    pub aec_aux_underruns: u64,
    #[pyo3(get)]
    pub df_voice_hold_restores: u64,
    #[pyo3(get)]
    pub df_adaptive_tier: u8,
    #[pyo3(get)]
    pub df_adaptive_stepdowns: u64,
    #[pyo3(get)]
    pub vg_click_reduction_db: f32,
    #[pyo3(get)]
    pub vg_pop_hpf_hz: f32,
    #[pyo3(get)]
    pub vg_speech_blend_ratio: f32,
}

impl AudioProcessor {
    /// Capture all live 60 Hz UI telemetry values using only lock-free atomic loads/swaps.
    ///
    /// When `consume_peaks` is `true`, this atomically swaps and clears the three
    /// peak-since-read holds (`input`, `output_pre_limiter`, `output_final`).
    pub fn get_live_telemetry(&self, consume_peaks: bool) -> LiveTelemetrySnapshot {
        let running = self.is_running();
        let bypass = self.is_bypass();
        let raw_monitor = self.is_raw_monitor_enabled();

        let input_rms_db = self.get_input_rms_db();
        let input_peak_db = self.get_input_peak_db();
        let output_rms_db = self.get_output_rms_db();
        let output_peak_db = self.get_output_peak_db();

        let (input_peak_since_read, output_pre_limiter_peak_since_read, output_peak_since_read) =
            if consume_peaks {
                (
                    Some(self.take_input_peak_since_read()),
                    Some(self.take_output_pre_limiter_peak_since_read()),
                    Some(self.take_output_peak_since_read()),
                )
            } else {
                (None, None, None)
            };

        let input_full_scale_count = self.get_input_full_scale_count();
        let output_full_scale_count = self.get_output_full_scale_count();

        let compressor_enabled = self.is_compressor_enabled();
        let compressor_gain_reduction_db = self.get_compressor_gain_reduction_db();
        let compressor_current_release_ms = self
            .shared
            .compressor
            .current_release_ms
            .load(Ordering::Relaxed) as f64
            / 10.0;
        let compressor_auto_makeup_enabled = self
            .shared
            .compressor
            .rt_control
            .auto_makeup_enabled
            .load(Ordering::Relaxed);
        let compressor_current_lufs = self.get_compressor_current_lufs();
        let compressor_current_makeup_gain = self.get_compressor_current_makeup_gain();

        let deesser_gain_reduction_db = self.get_deesser_gain_reduction_db();
        let limiter_gain_reduction_db = f32::from_bits(
            self.shared
                .limiter
                .gain_reduction_db
                .load(Ordering::Relaxed),
        );

        #[cfg(feature = "vad")]
        let vad_probability = self.get_vad_probability();
        #[cfg(not(feature = "vad"))]
        let vad_probability =
            f32::from_bits(self.shared.vad.meter_probability.load(Ordering::Relaxed));

        #[cfg(feature = "vad")]
        let vad_backend_available = self.is_vad_backend_available();
        #[cfg(not(feature = "vad"))]
        let vad_backend_available = self.shared.vad.backend_available.load(Ordering::Acquire);

        #[cfg(feature = "vad")]
        let vad_result_fresh = self.is_vad_available();
        #[cfg(not(feature = "vad"))]
        let vad_result_fresh = self.shared.vad.available.load(Ordering::Relaxed);

        #[cfg(feature = "vad")]
        let noise_floor_db = self.get_noise_floor();
        #[cfg(not(feature = "vad"))]
        let noise_floor_db =
            f32::from_bits(self.shared.gate.noise_floor_db.load(Ordering::Relaxed));

        let gate_gain_db = self.get_gate_gain_db();
        let gate_detector_db = self.get_gate_detector_db();
        let gate_effective_threshold_db = self.get_gate_effective_threshold_db();
        let eq_dynamic_gains_db = self.get_eq_dynamic_gains_db();
        let aec_active = self.shared.aec.active.load(Ordering::Relaxed);
        let aec_erle_db = f32::from_bits(self.shared.aec.erle_db.load(Ordering::Relaxed));
        let aec_delay_ms = f32::from_bits(self.shared.aec.delay_ms.load(Ordering::Relaxed));
        let aec_aux_underruns = self.shared.aec.aux_underruns.load(Ordering::Relaxed);
        let df_voice_hold_restores = self
            .shared
            .suppressor
            .df_voice_hold_restores
            .load(Ordering::Relaxed);
        let df_adaptive_tier = self
            .shared
            .suppressor
            .df_adaptive_tier
            .load(Ordering::Relaxed);
        let df_adaptive_stepdowns = self
            .shared
            .suppressor
            .df_adaptive_stepdowns
            .load(Ordering::Relaxed);
        let vg_click_reduction_db = f32::from_bits(
            self.shared
                .voice_guard
                .click_reduction_db
                .load(Ordering::Relaxed),
        );
        let vg_pop_hpf_hz =
            f32::from_bits(self.shared.voice_guard.pop_hpf_hz.load(Ordering::Relaxed));
        let vg_speech_blend_ratio = f32::from_bits(
            self.shared
                .voice_guard
                .speech_blend_ratio
                .load(Ordering::Relaxed),
        );

        LiveTelemetrySnapshot {
            running,
            bypass,
            raw_monitor,
            input_rms_db,
            input_peak_db,
            output_rms_db,
            output_peak_db,
            input_peak_since_read,
            output_pre_limiter_peak_since_read,
            output_peak_since_read,
            input_full_scale_count,
            output_full_scale_count,
            compressor_enabled,
            compressor_gain_reduction_db,
            compressor_current_release_ms,
            compressor_auto_makeup_enabled,
            compressor_current_lufs,
            compressor_current_makeup_gain,
            deesser_gain_reduction_db,
            limiter_gain_reduction_db,
            vad_probability,
            vad_backend_available,
            vad_result_fresh,
            noise_floor_db,
            gate_gain_db,
            gate_detector_db,
            gate_effective_threshold_db,
            eq_dynamic_gains_db,
            aec_active,
            aec_erle_db,
            aec_delay_ms,
            aec_aux_underruns,
            df_voice_hold_restores,
            df_adaptive_tier,
            df_adaptive_stepdowns,
            vg_click_reduction_db,
            vg_pop_hpf_hz,
            vg_speech_blend_ratio,
        }
    }
}

fn linear_to_db(value: Option<f64>) -> Option<f64> {
    let value = value?;
    if !value.is_finite() || value <= 0.0 {
        return None;
    }
    Some(20.0 * value.log10())
}

/// Native state machine for `LevelMeter` peak-hold decay, recent-peak sliding
/// window, full-scale clip-count deltas, hold/strip timers, and dB/geometry math.
#[pyclass]
pub struct LevelMeterTracker {
    #[pyo3(get)]
    pub db_min: f64,
    #[pyo3(get)]
    pub db_max: f64,
    #[pyo3(get)]
    pub peak_hold_dwell_s: f64,
    #[pyo3(get, set)]
    pub peak_decay_rate: f64,
    #[pyo3(get)]
    pub clip_hold_seconds: f64,
    #[pyo3(get)]
    pub clip_strip_seconds: f64,
    #[pyo3(get)]
    pub clip_flat_top_samples: u64,
    #[pyo3(get)]
    pub recent_peak_seconds: f64,
    #[pyo3(get)]
    pub measurement_available: bool,
    #[pyo3(get)]
    pub peak_available: bool,
    #[pyo3(get)]
    pub rms_db: f64,
    #[pyo3(get)]
    pub peak_db: f64,
    #[pyo3(get)]
    pub peak_hold_db: f64,
    #[pyo3(get)]
    pub is_clipping: bool,
    #[pyo3(get)]
    pub clip_marker: bool,
    #[pyo3(get)]
    pub clip_peak_db: f64,
    #[pyo3(get)]
    pub clip_samples: u64,
    #[pyo3(get)]
    pub last_full_scale_count: Option<u64>,
    clip_strip_until: f64,
    peak_hold_until: f64,
    decayed_at: f64,
    clip_until: f64,
    last_clip_at: Option<f64>,
    full_scale_rises: VecDeque<(f64, u64)>,
    recent_peaks: VecDeque<(f64, f64)>,
}

impl LevelMeterTracker {
    fn clear_clip_internal(&mut self) {
        self.clip_marker = false;
        self.clip_peak_db = self.db_min;
        self.clip_samples = 0;
        self.last_clip_at = None;
        self.last_full_scale_count = None;
        self.full_scale_rises.clear();
        self.recent_peaks.clear();
    }

    fn set_rms_internal(&mut self, rms_db: f64) -> bool {
        if !rms_db.is_finite() {
            return self.set_unavailable_internal();
        }
        let previous = (self.rms_db, self.measurement_available, self.peak_available);
        self.measurement_available = true;
        self.peak_available = false;
        self.rms_db = rms_db.clamp(self.db_min, self.db_max);
        self.peak_db = self.db_min;
        self.peak_hold_db = self.db_min;
        self.peak_hold_until = 0.0;
        self.is_clipping = false;
        previous != (self.rms_db, true, false)
    }

    fn set_unavailable_internal(&mut self) -> bool {
        let changed = self.measurement_available;
        self.measurement_available = false;
        self.peak_available = false;
        self.rms_db = self.db_min;
        self.peak_db = self.db_min;
        self.peak_hold_db = self.db_min;
        self.peak_hold_until = 0.0;
        self.is_clipping = false;
        self.clear_clip_internal();
        changed
    }

    fn normalized_internal(&self, db: f64) -> f64 {
        let span = self.db_max - self.db_min;
        if !db.is_finite() || !span.is_finite() || span <= 0.0 {
            return 0.0;
        }
        ((db - self.db_min) / span).clamp(0.0, 1.0)
    }
}

#[pymethods]
impl LevelMeterTracker {
    #[new]
    #[pyo3(signature = (
        db_min = DEFAULT_DB_MIN,
        db_max = DEFAULT_DB_MAX,
        peak_hold_dwell_s = DEFAULT_PEAK_HOLD_DWELL_S,
        peak_decay_rate = DEFAULT_PEAK_DECAY_RATE,
        clip_hold_seconds = DEFAULT_CLIP_HOLD_SECONDS,
        clip_strip_seconds = DEFAULT_CLIP_STRIP_SECONDS,
        clip_flat_top_samples = DEFAULT_CLIP_FLAT_TOP_SAMPLES,
        recent_peak_seconds = DEFAULT_RECENT_PEAK_SECONDS,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        db_min: f64,
        db_max: f64,
        peak_hold_dwell_s: f64,
        peak_decay_rate: f64,
        clip_hold_seconds: f64,
        clip_strip_seconds: f64,
        clip_flat_top_samples: u64,
        recent_peak_seconds: f64,
    ) -> PyResult<Self> {
        crate::catch_panic(|| {
            if !db_min.is_finite() || !db_max.is_finite() || db_max <= db_min {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "db_min and db_max must be finite with db_max > db_min",
                ));
            }
            if !peak_hold_dwell_s.is_finite()
                || peak_hold_dwell_s < 0.0
                || !peak_decay_rate.is_finite()
                || peak_decay_rate < 0.0
                || !clip_hold_seconds.is_finite()
                || clip_hold_seconds < 0.0
                || !clip_strip_seconds.is_finite()
                || clip_strip_seconds < 0.0
                || !recent_peak_seconds.is_finite()
                || recent_peak_seconds < 0.0
            {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "timer and decay parameters must be finite and non-negative",
                ));
            }
            Ok(Self {
                db_min,
                db_max,
                peak_hold_dwell_s,
                peak_decay_rate,
                clip_hold_seconds,
                clip_strip_seconds,
                clip_flat_top_samples,
                recent_peak_seconds,
                measurement_available: false,
                peak_available: false,
                rms_db: METER_FLOOR_DB,
                peak_db: METER_FLOOR_DB,
                peak_hold_db: METER_FLOOR_DB,
                is_clipping: false,
                clip_marker: false,
                clip_peak_db: db_min,
                clip_samples: 0,
                last_full_scale_count: None,
                clip_strip_until: 0.0,
                peak_hold_until: 0.0,
                decayed_at: 0.0,
                clip_until: 0.0,
                last_clip_at: None,
                full_scale_rises: VecDeque::new(),
                recent_peaks: VecDeque::new(),
            })
        })
    }

    /// Update measured RMS and peak levels; returns `True` when visible state changed.
    fn set_levels(
        &mut self,
        rms_db: Option<f64>,
        peak_db: Option<f64>,
        now: f64,
    ) -> PyResult<bool> {
        crate::catch_panic(|| {
            let Some(rms_db) = rms_db.filter(|value| value.is_finite()) else {
                return Ok(self.set_unavailable_internal());
            };
            let Some(peak_db) = peak_db.filter(|value| value.is_finite()) else {
                return Ok(self.set_rms_internal(rms_db));
            };
            let previous = (
                self.rms_db,
                self.peak_db,
                self.measurement_available,
                self.peak_available,
            );
            self.measurement_available = true;
            self.peak_available = true;
            self.rms_db = rms_db.clamp(self.db_min, self.db_max);
            self.peak_db = peak_db.clamp(self.db_min, self.db_max);
            if self.peak_db >= self.peak_hold_db && self.peak_db > self.db_min {
                self.peak_hold_db = self.peak_db;
                self.peak_hold_until = now + self.peak_hold_dwell_s;
            }
            if peak_db >= METER_CLIP_THRESHOLD_DB {
                self.is_clipping = true;
                self.clip_strip_until = now + self.clip_strip_seconds;
            }
            Ok(previous != (self.rms_db, self.peak_db, true, true))
        })
    }

    /// Show RMS when no peak measurement is available; returns `True` when state changed.
    fn set_rms_level(&mut self, rms_db: f64) -> PyResult<bool> {
        crate::catch_panic(|| Ok(self.set_rms_internal(rms_db)))
    }

    /// Mark the meter unavailable and clear peak/clip history; returns `True` if it was available.
    fn set_unavailable(&mut self) -> PyResult<bool> {
        crate::catch_panic(|| Ok(self.set_unavailable_internal()))
    }

    /// Fold linear held peaks and cumulative full-scale count into hold line and clip marker.
    #[pyo3(signature = (peak, clip_peak, full_scale_count=None, now=0.0))]
    fn note_peak(
        &mut self,
        peak: Option<f64>,
        clip_peak: Option<f64>,
        full_scale_count: Option<u64>,
        now: f64,
    ) -> PyResult<bool> {
        crate::catch_panic(|| {
            if !self.measurement_available {
                return Ok(false);
            }
            let previous = (self.peak_hold_db, self.clip_marker, self.clip_samples);
            let hold_db = linear_to_db(peak);
            let final_db = linear_to_db(clip_peak);
            if let Some(hold_db) = hold_db {
                let clamped_hold = hold_db.min(self.db_max);
                if clamped_hold >= self.peak_hold_db && clamped_hold > self.db_min {
                    self.peak_hold_db = clamped_hold;
                    self.peak_hold_until = now + self.peak_hold_dwell_s;
                }
                self.recent_peaks.push_back((now, hold_db));
            }
            while let Some(&(at, _)) = self.recent_peaks.front() {
                if now - at >= self.recent_peak_seconds {
                    self.recent_peaks.pop_front();
                } else {
                    break;
                }
            }
            let mut rise = 0_u64;
            if let Some(count) = full_scale_count {
                if let Some(baseline) = self.last_full_scale_count {
                    rise = if count >= baseline {
                        count - baseline
                    } else {
                        count
                    };
                }
                self.last_full_scale_count = Some(count);
            }
            if rise > 0 {
                self.full_scale_rises.push_back((now, rise));
            }
            while let Some(&(at, _)) = self.full_scale_rises.front() {
                if now - at >= self.clip_hold_seconds {
                    self.full_scale_rises.pop_front();
                } else {
                    break;
                }
            }
            let recent_samples: u64 = self.full_scale_rises.iter().map(|&(_, count)| count).sum();
            if rise > 0 && recent_samples >= self.clip_flat_top_samples {
                if !self.clip_marker {
                    self.clip_peak_db = self.db_min;
                    self.clip_samples = 0;
                }
                self.clip_samples = self.clip_samples.max(recent_samples);
                self.clip_marker = true;
                self.clip_peak_db = self.clip_peak_db.max(final_db.unwrap_or(0.0));
                self.last_clip_at = Some(now);
                self.clip_until = now + self.clip_hold_seconds;
            }
            Ok(previous != (self.peak_hold_db, self.clip_marker, self.clip_samples))
        })
    }

    /// Loudest unclamped peak (dB) within the last `seconds`, or `None`.
    fn recent_peak_db(&self, seconds: f64, now: f64) -> PyResult<Option<f64>> {
        crate::catch_panic(|| {
            Ok(self
                .recent_peaks
                .iter()
                .filter(|&&(at, _)| now - at < seconds)
                .map(|&(_, db)| db)
                .reduce(f64::max))
        })
    }

    /// Whether the clip marker last lit less than `seconds` ago.
    fn clipped_within(&self, seconds: f64, now: f64) -> PyResult<bool> {
        crate::catch_panic(|| Ok(self.last_clip_at.is_some_and(|at| now - at < seconds)))
    }

    /// Full-scale count recorded for the clip that lit the marker if within `seconds`.
    fn full_scale_samples_within(&self, seconds: f64, now: f64) -> PyResult<u64> {
        crate::catch_panic(|| {
            Ok(if self.last_clip_at.is_some_and(|at| now - at < seconds) {
                self.clip_samples
            } else {
                0
            })
        })
    }

    /// Reset the full-scale baseline so elapsed samples are not reported as new clips.
    fn forget_full_scale_count(&mut self) -> PyResult<()> {
        crate::catch_panic(|| {
            self.last_full_scale_count = None;
            self.full_scale_rises.clear();
            Ok(())
        })
    }

    /// Clear the clip marker and its accumulated rises, preserving the count baseline.
    fn clear_clip_marker(&mut self) -> PyResult<bool> {
        crate::catch_panic(|| {
            let lit = self.clip_marker;
            self.clip_marker = false;
            self.clip_peak_db = self.db_min;
            self.clip_samples = 0;
            self.last_clip_at = None;
            self.full_scale_rises.clear();
            Ok(lit)
        })
    }

    /// Whether the decay timer should remain active.
    fn should_decay(&self) -> PyResult<bool> {
        crate::catch_panic(|| {
            Ok(self.measurement_available
                && (self.clip_marker
                    || (self.peak_available
                        && (self.peak_hold_db > self.db_min || self.is_clipping))))
        })
    }

    /// Record the clock timestamp at which the decay timer started.
    fn mark_decay_started(&mut self, now: f64) -> PyResult<()> {
        crate::catch_panic(|| {
            self.decayed_at = now;
            Ok(())
        })
    }

    /// Advance peak hold decay, clip strip, and clip marker timers; returns `True` if changed.
    #[pyo3(signature = (now, decay_rate=None))]
    fn decay(&mut self, now: f64, decay_rate: Option<f64>) -> PyResult<bool> {
        crate::catch_panic(|| {
            if let Some(rate) = decay_rate {
                if rate.is_finite() && rate >= 0.0 {
                    self.peak_decay_rate = rate;
                }
            }
            let previous = (self.peak_hold_db, self.is_clipping, self.clip_marker);
            if now > self.peak_hold_until {
                let decay_start = self.decayed_at.max(self.peak_hold_until);
                self.peak_hold_db = self
                    .db_min
                    .max(self.peak_hold_db - self.peak_decay_rate * (now - decay_start).max(0.0));
            }
            self.decayed_at = now;
            if self.is_clipping && now >= self.clip_strip_until {
                self.is_clipping = false;
            }
            if self.clip_marker && now >= self.clip_until {
                self.clip_marker = false;
                self.clip_peak_db = self.db_min;
            }
            Ok(previous != (self.peak_hold_db, self.is_clipping, self.clip_marker))
        })
    }

    /// Normalize a dB value onto `[0.0, 1.0]` for horizontal bar rendering.
    fn normalized_db(&self, db: f64) -> PyResult<f64> {
        crate::catch_panic(|| Ok(self.normalized_internal(db)))
    }

    /// Map a dB value to a vertical Y coordinate (`0` = top, `height` = bottom).
    fn db_to_y(&self, db: f64, height: f64) -> PyResult<f64> {
        crate::catch_panic(|| Ok(height * (1.0 - self.normalized_internal(db))))
    }

    /// Return `(rms_norm, peak_hold_norm, rms_y, peak_hold_y)` for current readings.
    fn bar_positions(&self, height: f64) -> PyResult<(f64, f64, f64, f64)> {
        crate::catch_panic(|| {
            let rms_norm = self.normalized_internal(self.rms_db);
            let peak_hold_norm = self.normalized_internal(self.peak_hold_db);
            Ok((
                rms_norm,
                peak_hold_norm,
                height * (1.0 - rms_norm),
                height * (1.0 - peak_hold_norm),
            ))
        })
    }
}

/// All curves computed in a single call for `EQGraphModel._update_response`.
#[pyclass(frozen)]
#[derive(Clone, Debug)]
pub struct EqGraphCurves {
    #[pyo3(get)]
    pub freq_points: Vec<f64>,
    #[pyo3(get)]
    pub static_tone_response_db: Vec<f64>,
    #[pyo3(get)]
    pub correction_response_db: Vec<f64>,
    #[pyo3(get)]
    pub static_band_curves_db: Vec<Vec<f64>>,
    #[pyo3(get)]
    pub band_curves_db: Vec<Vec<f64>>,
    #[pyo3(get)]
    pub tone_response_db: Vec<f64>,
    #[pyo3(get)]
    pub response_db: Vec<f64>,
    #[pyo3(get)]
    pub input_filter_db: Vec<f64>,
    #[pyo3(get)]
    pub static_total_response_db: Vec<f64>,
    #[pyo3(get)]
    pub total_response_db: Vec<f64>,
    #[pyo3(get)]
    pub handle_db: Vec<f64>,
}

fn is_gain_filter(filter_type: EqFilterType) -> bool {
    matches!(
        filter_type,
        EqFilterType::Bell | EqFilterType::LowShelf | EqFilterType::HighShelf
    )
}

/// Evaluate all EQ graph curves (per-band, handle heights, correction, tone,
/// input pre-filter, total, and optional dynamic-excursion curves) in one call.
#[pyfunction]
#[pyo3(signature = (
    base_frequencies_hz,
    bands,
    sample_rate,
    correction_bands=None,
    cleanup_mode="off",
    engine_mode="normal",
    eq_enabled=true,
    dynamic_gains_db=None,
    handle_min_db=-12.0,
    handle_max_db=12.0,
))]
#[allow(clippy::too_many_arguments)]
pub fn compute_eq_graph_curves(
    base_frequencies_hz: Vec<f64>,
    bands: Vec<crate::PyEqBandV2>,
    sample_rate: f64,
    correction_bands: Option<Vec<crate::PyEqBandV2>>,
    cleanup_mode: &str,
    engine_mode: &str,
    eq_enabled: bool,
    dynamic_gains_db: Option<Vec<f64>>,
    handle_min_db: f64,
    handle_max_db: f64,
) -> PyResult<EqGraphCurves> {
    crate::catch_panic(|| {
        let tone_configs = crate::parse_eq_v2_bands(&bands, sample_rate)?;
        let nyquist = sample_rate / 2.0;
        if base_frequencies_hz.iter().any(|frequency_hz| {
            !frequency_hz.is_finite() || *frequency_hz < 0.0 || *frequency_hz > nyquist
        }) {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "response frequencies must be finite and between 0 Hz and Nyquist",
            ));
        }
        if !handle_min_db.is_finite() || !handle_max_db.is_finite() || handle_max_db < handle_min_db
        {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "handle_min_db and handle_max_db must be finite with handle_max_db >= handle_min_db",
            ));
        }

        let correction_configs = match correction_bands {
            Some(ref corr) if !corr.is_empty() => {
                Some(crate::parse_eq_v2_bands(corr, sample_rate)?)
            }
            _ => None,
        };

        let cleanup = InputCleanupMode::from_id(cleanup_mode).ok_or_else(|| {
            pyo3::exceptions::PyValueError::new_err(format!(
                "unknown input cleanup mode: {cleanup_mode}"
            ))
        })?;
        match engine_mode {
            "normal" | "bypass" | "raw" => {}
            _ => {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "unknown processing mode: {engine_mode}"
                )));
            }
        }

        let mut freq_points = Vec::with_capacity(base_frequencies_hz.len() + NUM_BANDS * 2);
        freq_points.extend(base_frequencies_hz);
        for config in &tone_configs {
            if config.enabled {
                freq_points.push(config.frequency_hz);
            }
        }
        if let Some(ref corr_configs) = correction_configs {
            for config in corr_configs {
                if config.enabled {
                    freq_points.push(config.frequency_hz);
                }
            }
        }
        freq_points.sort_by(f64::total_cmp);
        freq_points.dedup_by(|a, b| *a == *b);

        let n_freqs = freq_points.len();
        let mut freq_kind = Vec::with_capacity(n_freqs);
        let mut w_tan = Vec::with_capacity(n_freqs);
        let mut w2 = Vec::with_capacity(n_freqs);
        for &f in &freq_points {
            if f <= 0.0 {
                freq_kind.push(1_u8);
                w_tan.push(0.0);
                w2.push(0.0);
            } else if f >= nyquist {
                freq_kind.push(2_u8);
                w_tan.push(0.0);
                w2.push(0.0);
            } else {
                let wt = (std::f64::consts::PI * f / sample_rate).tan();
                freq_kind.push(0_u8);
                w_tan.push(wt);
                w2.push(wt * wt);
            }
        }

        let correction_response_db = if let Some(ref corr_configs) = correction_configs {
            let mut out = vec![0.0_f64; n_freqs];
            let mut pow_acc: Option<Vec<f64>> = None;
            for config in corr_configs {
                let eval = EqBandResponseEvaluator::from_config(config, sample_rate);
                if eval.is_unity() {
                    continue;
                }
                let acc = pow_acc.get_or_insert_with(|| vec![1.0_f64; n_freqs]);
                eval.mul_response_pow_precomputed(&freq_kind, &w_tan, &w2, acc, &mut out);
            }
            if let Some(acc) = pow_acc {
                for (out_db, &p) in out.iter_mut().zip(acc.iter()) {
                    if p != 1.0 {
                        *out_db += 10.0 * p.log10();
                    }
                }
            }
            out
        } else {
            Vec::new()
        };

        let mut static_tone_response_db = vec![0.0_f64; n_freqs];
        let mut static_band_curves_db = Vec::with_capacity(NUM_BANDS);
        let mut handle_db = Vec::with_capacity(NUM_BANDS);
        for &config in &tone_configs {
            if config.enabled {
                let eval = EqBandResponseEvaluator::from_config(&config, sample_rate);
                if eval.is_unity() {
                    handle_db.push(0.0_f64.clamp(handle_min_db, handle_max_db));
                    static_band_curves_db.push(vec![0.0_f64; n_freqs]);
                } else {
                    let handle_val = eval
                        .response_db_at(config.frequency_hz, sample_rate)
                        .clamp(handle_min_db, handle_max_db);
                    handle_db.push(handle_val);
                    let mut curve = vec![0.0_f64; n_freqs];
                    eval.write_response_db_precomputed(&freq_kind, &w_tan, &w2, &mut curve);
                    for (total, &band_db) in static_tone_response_db.iter_mut().zip(curve.iter()) {
                        *total += band_db;
                    }
                    static_band_curves_db.push(curve);
                }
            } else {
                let mut active = config;
                active.enabled = true;
                let handle_val =
                    config_magnitude_response_db_at(&active, config.frequency_hz, sample_rate)
                        .clamp(handle_min_db, handle_max_db);
                handle_db.push(handle_val);
                static_band_curves_db.push(Vec::new());
            }
        }

        let static_response_db: Vec<f64> = if correction_response_db.is_empty() {
            static_tone_response_db.clone()
        } else {
            static_tone_response_db
                .iter()
                .zip(correction_response_db.iter())
                .map(|(tone, corr)| tone + corr)
                .collect()
        };

        let input_filter_db = if engine_mode == "raw" {
            vec![0.0; freq_points.len()]
        } else {
            let effective_cleanup = if engine_mode == "bypass" {
                InputCleanupMode::Off
            } else {
                cleanup
            };
            static_input_pre_filter_response_db(&freq_points, effective_cleanup, sample_rate)
        };

        let eq_running = eq_enabled && engine_mode == "normal";
        let static_total_response_db: Vec<f64> = input_filter_db
            .iter()
            .zip(static_response_db.iter())
            .map(|(conditioning, eq)| conditioning + if eq_running { *eq } else { 0.0 })
            .collect();

        let mut offsets = [0.0_f64; NUM_BANDS];
        let mut has_dynamic = false;
        if let Some(ref raw_offsets) = dynamic_gains_db {
            for (index, config) in tone_configs.iter().enumerate() {
                if !config.enabled || !is_gain_filter(config.filter_type) {
                    continue;
                }
                let raw = raw_offsets.get(index).copied().unwrap_or(0.0);
                if raw.is_finite() && raw.abs() >= DYNAMIC_OFFSET_EPS_DB {
                    offsets[index] = raw;
                    has_dynamic = true;
                }
            }
        }

        let (band_curves_db, tone_response_db, response_db, total_response_db) = if !has_dynamic {
            (
                static_band_curves_db.clone(),
                static_tone_response_db.clone(),
                static_response_db,
                static_total_response_db.clone(),
            )
        } else {
            let mut live_curves = Vec::with_capacity(NUM_BANDS);
            let mut delta_tone = vec![0.0_f64; freq_points.len()];
            for (index, (&config, static_curve)) in tone_configs
                .iter()
                .zip(static_band_curves_db.iter())
                .enumerate()
            {
                let offset = offsets[index];
                if config.enabled
                    && is_gain_filter(config.filter_type)
                    && offset.abs() >= DYNAMIC_OFFSET_EPS_DB
                    && !static_curve.is_empty()
                {
                    let mut live_cfg = config;
                    live_cfg.gain_db = (live_cfg.gain_db + offset).clamp(
                        -DYNAMIC_EFFECTIVE_GAIN_CLAMP_DB,
                        DYNAMIC_EFFECTIVE_GAIN_CLAMP_DB,
                    );
                    let live_eval = EqBandResponseEvaluator::from_config(&live_cfg, sample_rate);
                    let mut live_curve = vec![0.0_f64; n_freqs];
                    live_eval.write_response_db_precomputed(
                        &freq_kind,
                        &w_tan,
                        &w2,
                        &mut live_curve,
                    );
                    for (delta, (live_db, static_db)) in delta_tone
                        .iter_mut()
                        .zip(live_curve.iter().zip(static_curve.iter()))
                    {
                        *delta += live_db - static_db;
                    }
                    live_curves.push(live_curve);
                } else {
                    live_curves.push(static_curve.clone());
                }
            }
            let tone_response_db: Vec<f64> = static_tone_response_db
                .iter()
                .zip(delta_tone.iter())
                .map(|(static_db, diff)| static_db + diff)
                .collect();
            let response_db: Vec<f64> = if correction_response_db.is_empty() {
                tone_response_db.clone()
            } else {
                tone_response_db
                    .iter()
                    .zip(correction_response_db.iter())
                    .map(|(tone, corr)| tone + corr)
                    .collect()
            };
            let total_response_db: Vec<f64> = if eq_running {
                static_total_response_db
                    .iter()
                    .zip(delta_tone.iter())
                    .map(|(total_db, diff)| total_db + diff)
                    .collect()
            } else {
                static_total_response_db.clone()
            };
            (
                live_curves,
                tone_response_db,
                response_db,
                total_response_db,
            )
        };

        Ok(EqGraphCurves {
            freq_points,
            static_tone_response_db,
            correction_response_db,
            static_band_curves_db,
            band_curves_db,
            tone_response_db,
            response_db,
            input_filter_db,
            static_total_response_db,
            total_response_db,
            handle_db,
        })
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn get_live_telemetry_is_non_destructive_by_default_and_consumes_when_requested() {
        let processor = AudioProcessor::new();
        processor
            .shared
            .input
            .peak_hold
            .store(0.75_f32.to_bits(), Ordering::Relaxed);
        processor
            .shared
            .output
            .pre_limiter_peak_hold
            .store(1.25_f32.to_bits(), Ordering::Relaxed);
        processor
            .shared
            .output
            .final_peak_hold
            .store(0.95_f32.to_bits(), Ordering::Relaxed);
        processor
            .shared
            .input
            .full_scale_count
            .store(12, Ordering::Relaxed);
        processor
            .shared
            .output
            .full_scale_count
            .store(3, Ordering::Relaxed);
        processor
            .shared
            .limiter
            .gain_reduction_db
            .store(2.5_f32.to_bits(), Ordering::Relaxed);
        processor
            .shared
            .compressor
            .rt_control
            .auto_makeup_enabled
            .store(true, Ordering::Relaxed);
        processor
            .shared
            .vad
            .backend_available
            .store(true, Ordering::Release);
        processor
            .shared
            .vad
            .available
            .store(true, Ordering::Relaxed);
        processor
            .shared
            .gate
            .noise_floor_db
            .store((-52.5_f32).to_bits(), Ordering::Relaxed);
        processor
            .shared
            .gate
            .effective_threshold_db
            .store((-44.0_f32).to_bits(), Ordering::Relaxed);
        processor.shared.eq.dynamic_gains_db[1].store((-3.5_f32).to_bits(), Ordering::Relaxed);

        let peek = processor.get_live_telemetry(false);
        assert_eq!(peek.input_peak_since_read, None);
        assert_eq!(peek.output_pre_limiter_peak_since_read, None);
        assert_eq!(peek.output_peak_since_read, None);
        assert_eq!(peek.input_full_scale_count, 12);
        assert_eq!(peek.output_full_scale_count, 3);
        assert!((peek.limiter_gain_reduction_db - 2.5).abs() < 1e-6);
        assert!(peek.compressor_auto_makeup_enabled);
        assert!(peek.vad_backend_available);
        assert!(peek.vad_result_fresh);
        assert!((peek.noise_floor_db + 52.5).abs() < 1e-6);
        assert_eq!(peek.gate_effective_threshold_db, Some(-44.0));
        assert_eq!(peek.eq_dynamic_gains_db.len(), NUM_BANDS);
        assert!((peek.eq_dynamic_gains_db[1] + 3.5).abs() < 1e-6);

        let consumed = processor.get_live_telemetry(true);
        assert!((consumed.input_peak_since_read.unwrap() - 0.75).abs() < 1e-6);
        assert!((consumed.output_pre_limiter_peak_since_read.unwrap() - 1.25).abs() < 1e-6);
        assert!((consumed.output_peak_since_read.unwrap() - 0.95).abs() < 1e-6);

        let after = processor.get_live_telemetry(true);
        assert_eq!(after.input_peak_since_read, Some(0.0));
        assert_eq!(after.output_pre_limiter_peak_since_read, Some(0.0));
        assert_eq!(after.output_peak_since_read, Some(0.0));
    }

    #[test]
    fn level_meter_tracker_handles_hold_decay_clip_window_and_stream_restart() {
        let mut tracker = LevelMeterTracker::new(
            DEFAULT_DB_MIN,
            DEFAULT_DB_MAX,
            DEFAULT_PEAK_HOLD_DWELL_S,
            DEFAULT_PEAK_DECAY_RATE,
            DEFAULT_CLIP_HOLD_SECONDS,
            DEFAULT_CLIP_STRIP_SECONDS,
            DEFAULT_CLIP_FLAT_TOP_SAMPLES,
            DEFAULT_RECENT_PEAK_SECONDS,
        )
        .unwrap();
        assert!(tracker.set_levels(Some(-30.0), Some(-40.0), 100.0).unwrap());
        // First count sets baseline only.
        assert!(!tracker.note_peak(None, None, Some(500), 100.0).unwrap());
        assert!(!tracker.clip_marker);
        // Unchanged count adds nothing, though the higher peak updates the hold line.
        assert!(tracker
            .note_peak(Some(0.5), Some(0.5), Some(500), 100.1)
            .unwrap());
        assert!(!tracker.clip_marker);
        assert!((tracker.peak_hold_db - 20.0 * 0.5_f64.log10()).abs() < 1e-6);
        // Count reset after stream restart counts from zero.
        assert!(tracker
            .note_peak(Some(1.0), Some(1.0), Some(6), 100.2)
            .unwrap());
        assert!(tracker.clip_marker);
        assert_eq!(tracker.clip_samples, 6);
        assert!(tracker.clipped_within(1.0, 100.5).unwrap());
        assert!(tracker.recent_peak_db(1.0, 100.5).unwrap().unwrap().abs() < 1e-6);
        // Decay past dwell and clip hold.
        tracker.mark_decay_started(100.2).unwrap();
        tracker.decay(100.6, None).unwrap();
        assert_eq!(tracker.peak_hold_db, 0.0);
        tracker.decay(100.7, None).unwrap();
        assert!(tracker.peak_hold_db < 0.0);
        tracker.decay(103.3, None).unwrap();
        assert!(!tracker.clip_marker);
    }

    #[test]
    fn compute_eq_graph_curves_matches_static_and_dynamic_sums() {
        let mut bands: Vec<crate::PyEqBandV2> = (0..NUM_BANDS)
            .map(|_| ("bell".to_string(), 1000.0, 0.0, 1.0, 12, true))
            .collect();
        bands[1] = ("bell".to_string(), 200.0, 3.0, 1.2, 12, true);
        bands[3] = ("bell".to_string(), 600.0, 4.0, 1.0, 12, false);
        let base_freqs = vec![20.0, 100.0, 1000.0, 10_000.0, 20_000.0];
        let mut dyn_gains = vec![0.0; NUM_BANDS];
        dyn_gains[1] = -4.0;

        let curves = compute_eq_graph_curves(
            base_freqs,
            bands,
            48_000.0,
            None,
            "off",
            "normal",
            true,
            Some(dyn_gains),
            -12.0,
            12.0,
        )
        .unwrap();

        assert!(curves.freq_points.contains(&200.0));
        assert!(!curves.freq_points.contains(&600.0));
        assert!(curves.static_band_curves_db[3].is_empty());
        assert_eq!(curves.handle_db.len(), NUM_BANDS);
        assert!((curves.handle_db[1] - 3.0).abs() < 1e-6);
        assert!((curves.handle_db[3] - 4.0).abs() < 1e-6);

        let idx_200 = curves
            .freq_points
            .iter()
            .position(|&f| (f - 200.0).abs() < 1e-9)
            .unwrap();
        assert!((curves.static_tone_response_db[idx_200] - 3.0).abs() < 1e-3);
        assert!((curves.tone_response_db[idx_200] - (-1.0)).abs() < 1e-3);
        assert!(
            (curves.total_response_db[idx_200]
                - (curves.input_filter_db[idx_200] + curves.tone_response_db[idx_200]))
                .abs()
                < 1e-9
        );
    }

    #[test]
    fn compute_eq_graph_curves_matches_parametric_eq_across_types_slopes_and_edges() {
        use crate::dsp::ParametricEQ;

        let sample_rate = 48_000.0;
        let nyquist = 0.5 * sample_rate;
        let base_freqs = vec![
            0.0, 20.0, 55.0, 120.0, 350.0, 1_000.0, 3_500.0, 8_000.0, 16_000.0, 22_500.0, nyquist,
        ];
        let tone_bands: Vec<crate::PyEqBandV2> = vec![
            ("high_pass".to_string(), 80.0, 0.0, 0.707, 12, true),
            ("high_pass".to_string(), 110.0, 0.0, 0.707, 24, true),
            ("low_shelf".to_string(), 140.0, 4.5, 0.8, 12, true),
            ("bell".to_string(), 500.0, -6.0, 1.8, 12, true),
            ("bell".to_string(), 1_200.0, 0.0, 1.4, 12, true),
            ("bell".to_string(), 2_400.0, 5.0, 2.2, 12, false),
            ("notch".to_string(), 4_000.0, 6.0, 4.0, 12, true),
            ("high_shelf".to_string(), 9_000.0, -3.5, 0.7, 12, true),
            ("low_pass".to_string(), 15_000.0, 0.0, 0.707, 36, true),
            ("low_pass".to_string(), 18_000.0, 0.0, 0.707, 48, true),
        ];
        let corr_bands: Vec<crate::PyEqBandV2> = vec![
            ("high_pass".to_string(), 60.0, 0.0, 0.707, 48, true),
            ("high_pass".to_string(), 75.0, 0.0, 0.707, 48, true),
            ("high_pass".to_string(), 90.0, 0.0, 0.707, 48, true),
            ("low_shelf".to_string(), 200.0, -2.0, 0.9, 12, true),
            ("bell".to_string(), 800.0, 3.0, 1.5, 12, true),
            ("bell".to_string(), 2_000.0, 0.0, 1.0, 12, true),
            ("notch".to_string(), 6_000.0, 0.0, 5.0, 12, true),
            ("high_shelf".to_string(), 10_000.0, 2.5, 0.8, 12, true),
            ("low_pass".to_string(), 19_000.0, 0.0, 0.707, 48, true),
            ("low_pass".to_string(), 20_000.0, 0.0, 0.707, 48, true),
        ];
        let mut dyn_gains = vec![0.0; NUM_BANDS];
        dyn_gains[3] = 2.5;
        dyn_gains[7] = -4.0;

        let curves = compute_eq_graph_curves(
            base_freqs,
            tone_bands.clone(),
            sample_rate,
            Some(corr_bands.clone()),
            "off",
            "normal",
            true,
            Some(dyn_gains.clone()),
            -24.0,
            24.0,
        )
        .unwrap();

        let tone_configs = crate::parse_eq_v2_bands(&tone_bands, sample_rate).unwrap();
        let corr_configs = crate::parse_eq_v2_bands(&corr_bands, sample_rate).unwrap();
        let mut tone_eq = ParametricEQ::new(sample_rate);
        let mut corr_eq = ParametricEQ::new(sample_rate);
        for (i, &cfg) in tone_configs.iter().enumerate() {
            tone_eq.set_band_config(i, cfg);
        }
        for (i, &cfg) in corr_configs.iter().enumerate() {
            corr_eq.set_band_config(i, cfg);
        }

        let expected_tone = tone_eq.magnitude_response_db(&curves.freq_points);
        let expected_corr = corr_eq.magnitude_response_db(&curves.freq_points);
        let tol = 1.0e-11;

        for (i, (&got, &exp)) in curves
            .static_tone_response_db
            .iter()
            .zip(expected_tone.iter())
            .enumerate()
        {
            assert!(
                (got - exp).abs() < tol,
                "tone mismatch at idx={i} f={}: got={got} exp={exp}",
                curves.freq_points[i]
            );
        }
        for (i, (&got, &exp)) in curves
            .correction_response_db
            .iter()
            .zip(expected_corr.iter())
            .enumerate()
        {
            assert!(
                (got - exp).abs() < tol,
                "correction mismatch at idx={i} f={}: got={got} exp={exp}",
                curves.freq_points[i]
            );
        }

        for (band_idx, &cfg) in tone_configs.iter().enumerate() {
            if cfg.enabled {
                let expected_band =
                    tone_eq.band_magnitude_response_db(band_idx, &curves.freq_points);
                let expected_handle = tone_eq
                    .band_magnitude_response_db_at(band_idx, cfg.frequency_hz)
                    .clamp(-24.0, 24.0);
                assert!(
                    (curves.handle_db[band_idx] - expected_handle).abs() < tol,
                    "handle mismatch band={band_idx}: got={} exp={expected_handle}",
                    curves.handle_db[band_idx]
                );
                for (i, (&got, &exp)) in curves.static_band_curves_db[band_idx]
                    .iter()
                    .zip(expected_band.iter())
                    .enumerate()
                {
                    assert!(
                        (got - exp).abs() < tol,
                        "band={band_idx} mismatch at idx={i} f={}: got={got} exp={exp}",
                        curves.freq_points[i]
                    );
                }
            } else {
                let mut active = cfg;
                active.enabled = true;
                let mut single_eq = ParametricEQ::new(sample_rate);
                for (j, &cfg_j) in tone_configs.iter().enumerate() {
                    let mut off = cfg_j;
                    off.enabled = false;
                    single_eq.set_band_config(j, off);
                }
                single_eq.set_band_config(band_idx, active);
                let expected_handle = single_eq
                    .band_magnitude_response_db_at(band_idx, cfg.frequency_hz)
                    .clamp(-24.0, 24.0);
                assert!(curves.static_band_curves_db[band_idx].is_empty());
                assert!(
                    (curves.handle_db[band_idx] - expected_handle).abs() < tol,
                    "disabled handle mismatch band={band_idx}: got={} exp={expected_handle}",
                    curves.handle_db[band_idx]
                );
            }
        }

        for (band_idx, &offset) in dyn_gains.iter().enumerate() {
            if offset != 0.0 {
                let mut live_cfg = tone_configs[band_idx];
                live_cfg.gain_db = (live_cfg.gain_db + offset).clamp(
                    -DYNAMIC_EFFECTIVE_GAIN_CLAMP_DB,
                    DYNAMIC_EFFECTIVE_GAIN_CLAMP_DB,
                );
                tone_eq.set_band_config(band_idx, live_cfg);
            }
        }
        let expected_live_tone = tone_eq.magnitude_response_db(&curves.freq_points);
        for (i, (&got, &exp)) in curves
            .tone_response_db
            .iter()
            .zip(expected_live_tone.iter())
            .enumerate()
        {
            assert!(
                (got - exp).abs() < tol,
                "live tone mismatch at idx={i} f={}: got={got} exp={exp}",
                curves.freq_points[i]
            );
        }
    }

    #[test]
    fn compute_eq_graph_curves_rejects_bad_inputs() {
        let bands: Vec<crate::PyEqBandV2> = (0..NUM_BANDS)
            .map(|_| ("bell".to_string(), 1000.0, 0.0, 1.0, 12, true))
            .collect();
        assert!(compute_eq_graph_curves(
            vec![100.0],
            bands.clone(),
            48_000.0,
            None,
            "bogus",
            "normal",
            true,
            None,
            -12.0,
            12.0
        )
        .is_err());
        assert!(compute_eq_graph_curves(
            vec![100.0],
            bands,
            48_000.0,
            None,
            "off",
            "bogus",
            true,
            None,
            -12.0,
            12.0
        )
        .is_err());
    }
}
