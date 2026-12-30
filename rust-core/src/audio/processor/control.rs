use crate::config_ranges::{
    COMPRESSOR_ADAPTIVE_RELEASE_DEFAULT, COMPRESSOR_ATTACK_DEFAULT_MS,
    COMPRESSOR_AUTO_MAKEUP_DEFAULT, COMPRESSOR_ENABLED_DEFAULT, COMPRESSOR_MAKEUP_DEFAULT_DB,
    COMPRESSOR_NOISE_REFERENCE_RELIABILITY_DEFAULT, COMPRESSOR_RATIO_DEFAULT,
    COMPRESSOR_RELEASE_DEFAULT_MS, COMPRESSOR_SIDECHAIN_HIGHPASS_DEFAULT,
    COMPRESSOR_TARGET_LUFS_DEFAULT, COMPRESSOR_THRESHOLD_DEFAULT_DB,
    DEEPFILTER_ATTENUATION_LIMIT_DEFAULT_DB, DEESSER_ATTACK_DEFAULT_MS,
    DEESSER_AUTO_AMOUNT_DEFAULT, DEESSER_AUTO_ENABLED_DEFAULT, DEESSER_ENABLED_DEFAULT,
    DEESSER_HIGH_CUT_DEFAULT_HZ, DEESSER_LOW_CUT_DEFAULT_HZ, DEESSER_MAX_REDUCTION_DEFAULT_DB,
    DEESSER_RATIO_DEFAULT, DEESSER_RELEASE_DEFAULT_MS, DEESSER_THRESHOLD_DEFAULT_DB,
    EQ_ENABLED_DEFAULT, GATE_ATTACK_DEFAULT_MS, GATE_ENABLED_DEFAULT, GATE_RANGE_DEFAULT_DB,
    GATE_RELEASE_DEFAULT_MS, GATE_THRESHOLD_DEFAULT_DB, LIMITER_CAREFUL_OUTPUT_DEFAULT,
    LIMITER_CEILING_DEFAULT_DB, LIMITER_ENABLED_DEFAULT, LIMITER_RELEASE_DEFAULT_MS,
    NOISE_MODEL_DEFAULT, RNNOISE_ENABLED_DEFAULT, WARMTH_CHARACTER_DEFAULT,
    WARMTH_DRIVE_DEFAULT_DB, WARMTH_ENABLED_DEFAULT, WARMTH_MIX_DEFAULT,
};
#[cfg(feature = "vad")]
use crate::config_ranges::{
    GATE_AUTO_THRESHOLD_DEFAULT, GATE_MARGIN_DEFAULT_DB, GATE_MODE_DEFAULT, VAD_HOLD_DEFAULT_MS,
    VAD_PRE_GAIN_DEFAULT, VAD_THRESHOLD_DEFAULT,
};
use crate::dsp::eq::{EqBandConfig, EqFilterType, NUM_BANDS};
use crate::dsp::noise_suppressor::{
    ControlledNoiseSuppressionEngine as NoiseSuppressionEngine, NoiseModel,
};
#[cfg(feature = "vad")]
use crate::dsp::vad::GateMode;
use crate::dsp::{
    Compressor, DeEsser, Limiter, NoiseGate, ParametricEQ, TruePeakLimiter, VoiceGuard,
    VoiceGuardConfig, WarmthProcessor,
};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicU8, Ordering};
use std::sync::Mutex;

const CONTROL_SNAPSHOT_MAX_RETRIES: usize = 32;

pub(super) fn locked_control_update<F>(writer: &Mutex<()>, seq: &AtomicU64, apply: F)
where
    F: FnOnce(),
{
    let _writer = writer
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    seq.fetch_add(1, Ordering::Relaxed);
    // Orders the odd sequence before every data store that follows.
    std::sync::atomic::fence(Ordering::Release);
    apply();
    seq.fetch_add(1, Ordering::Release);
}

pub(super) fn stable_control_snapshot<T, F>(seq: &AtomicU64, mut read: F) -> Option<T>
where
    F: FnMut() -> T,
{
    for _ in 0..CONTROL_SNAPSHOT_MAX_RETRIES {
        let seq_before = seq.load(Ordering::Acquire);
        if (seq_before & 1) != 0 {
            std::hint::spin_loop();
            continue;
        }

        let state = read();
        // Keeps the relaxed data loads above from being satisfied after this check.
        std::sync::atomic::fence(Ordering::Acquire);
        let seq_after = seq.load(Ordering::Relaxed);
        if seq_before == seq_after {
            return Some(state);
        }
        std::hint::spin_loop();
    }

    None
}

#[inline]
pub(super) fn release_ms_to_tenth_ms(release_ms: f64) -> u64 {
    if !release_ms.is_finite() {
        return 0;
    }
    (release_ms.max(0.0) * 10.0).round() as u64
}

#[inline]
pub(super) fn clamp_control_value(value: f64, min_value: f64, max_value: f64) -> Option<f64> {
    value.is_finite().then(|| value.clamp(min_value, max_value))
}

#[inline]
pub(super) fn clamp_control_value_f32(value: f32, min_value: f32, max_value: f32) -> Option<f32> {
    value.is_finite().then(|| value.clamp(min_value, max_value))
}

#[derive(Clone)]
pub(super) struct GateControlState {
    pub(super) enabled: bool,
    pub(super) threshold_db: f64,
    pub(super) range_db: f64,
    pub(super) attack_ms: f64,
    pub(super) release_ms: f64,
    #[cfg(feature = "vad")]
    pub(super) gate_mode: GateMode,
    #[cfg(feature = "vad")]
    pub(super) vad_threshold: f32,
    #[cfg(feature = "vad")]
    pub(super) hold_ms: f32,
    #[cfg(feature = "vad")]
    pub(super) pre_gain: f32,
    #[cfg(feature = "vad")]
    pub(super) auto_threshold: bool,
    #[cfg(feature = "vad")]
    pub(super) margin_db: f32,
}

impl GateControlState {
    pub(super) fn new() -> Self {
        Self {
            enabled: GATE_ENABLED_DEFAULT,
            threshold_db: GATE_THRESHOLD_DEFAULT_DB,
            range_db: GATE_RANGE_DEFAULT_DB,
            attack_ms: GATE_ATTACK_DEFAULT_MS,
            release_ms: GATE_RELEASE_DEFAULT_MS,
            #[cfg(feature = "vad")]
            gate_mode: GateMode::from_u8(GATE_MODE_DEFAULT)
                .expect("GATE_MODE_DEFAULT is a valid wire value"),
            #[cfg(feature = "vad")]
            vad_threshold: VAD_THRESHOLD_DEFAULT as f32,
            #[cfg(feature = "vad")]
            hold_ms: VAD_HOLD_DEFAULT_MS as f32,
            #[cfg(feature = "vad")]
            pre_gain: VAD_PRE_GAIN_DEFAULT as f32,
            #[cfg(feature = "vad")]
            auto_threshold: GATE_AUTO_THRESHOLD_DEFAULT,
            #[cfg(feature = "vad")]
            margin_db: GATE_MARGIN_DEFAULT_DB as f32,
        }
    }
}

pub(super) struct AtomicGateControlState {
    writer: Mutex<()>,
    seq: AtomicU64,
    pub(super) enabled: AtomicBool,
    pub(super) threshold_db_bits: AtomicU64,
    pub(super) range_db_bits: AtomicU64,
    pub(super) attack_ms_bits: AtomicU64,
    pub(super) release_ms_bits: AtomicU64,
    #[cfg(feature = "vad")]
    pub(super) gate_mode: AtomicU8,
    #[cfg(feature = "vad")]
    pub(super) vad_threshold_bits: AtomicU32,
    #[cfg(feature = "vad")]
    pub(super) hold_ms_bits: AtomicU32,
    #[cfg(feature = "vad")]
    pub(super) pre_gain_bits: AtomicU32,
    #[cfg(feature = "vad")]
    pub(super) auto_threshold: AtomicBool,
    #[cfg(feature = "vad")]
    pub(super) margin_db_bits: AtomicU32,
}

impl AtomicGateControlState {
    pub(super) fn new() -> Self {
        let state = GateControlState::new();
        Self {
            writer: Mutex::new(()),
            seq: AtomicU64::new(0),
            enabled: AtomicBool::new(state.enabled),
            threshold_db_bits: AtomicU64::new(state.threshold_db.to_bits()),
            range_db_bits: AtomicU64::new(state.range_db.to_bits()),
            attack_ms_bits: AtomicU64::new(state.attack_ms.to_bits()),
            release_ms_bits: AtomicU64::new(state.release_ms.to_bits()),
            #[cfg(feature = "vad")]
            gate_mode: AtomicU8::new(state.gate_mode as u8),
            #[cfg(feature = "vad")]
            vad_threshold_bits: AtomicU32::new(state.vad_threshold.to_bits()),
            #[cfg(feature = "vad")]
            hold_ms_bits: AtomicU32::new(state.hold_ms.to_bits()),
            #[cfg(feature = "vad")]
            pre_gain_bits: AtomicU32::new(state.pre_gain.to_bits()),
            #[cfg(feature = "vad")]
            auto_threshold: AtomicBool::new(state.auto_threshold),
            #[cfg(feature = "vad")]
            margin_db_bits: AtomicU32::new(state.margin_db.to_bits()),
        }
    }

    pub(super) fn update<F>(&self, apply: F)
    where
        F: FnOnce(&Self),
    {
        locked_control_update(&self.writer, &self.seq, || apply(self));
    }

    pub(super) fn snapshot(&self) -> Option<GateControlState> {
        stable_control_snapshot(&self.seq, || GateControlState {
            enabled: self.enabled.load(Ordering::Relaxed),
            threshold_db: f64::from_bits(self.threshold_db_bits.load(Ordering::Relaxed)),
            range_db: f64::from_bits(self.range_db_bits.load(Ordering::Relaxed)),
            attack_ms: f64::from_bits(self.attack_ms_bits.load(Ordering::Relaxed)),
            release_ms: f64::from_bits(self.release_ms_bits.load(Ordering::Relaxed)),
            #[cfg(feature = "vad")]
            gate_mode: GateMode::from_u8(self.gate_mode.load(Ordering::Relaxed))
                .unwrap_or(GateMode::ThresholdOnly),
            #[cfg(feature = "vad")]
            vad_threshold: f32::from_bits(self.vad_threshold_bits.load(Ordering::Relaxed)),
            #[cfg(feature = "vad")]
            hold_ms: f32::from_bits(self.hold_ms_bits.load(Ordering::Relaxed)),
            #[cfg(feature = "vad")]
            pre_gain: f32::from_bits(self.pre_gain_bits.load(Ordering::Relaxed)),
            #[cfg(feature = "vad")]
            auto_threshold: self.auto_threshold.load(Ordering::Relaxed),
            #[cfg(feature = "vad")]
            margin_db: f32::from_bits(self.margin_db_bits.load(Ordering::Relaxed)),
        })
    }

    pub(super) fn set_threshold_db(&self, threshold_db: f64) {
        self.update(|state| {
            state
                .threshold_db_bits
                .store(threshold_db.to_bits(), Ordering::Relaxed);
        });
    }

    #[cfg(feature = "vad")]
    pub(super) fn set_pre_gain(&self, pre_gain: f32) {
        self.update(|state| {
            state
                .pre_gain_bits
                .store(pre_gain.to_bits(), Ordering::Relaxed);
        });
    }

    #[cfg(feature = "vad")]
    pub(super) fn set_auto_threshold(&self, enabled: bool) {
        self.update(|state| state.auto_threshold.store(enabled, Ordering::Relaxed));
    }
}

#[derive(Clone)]
pub(super) struct SuppressorControlState {
    pub(super) enabled: bool,
    pub(super) model: NoiseModel,
    pub(super) attenuation_limit_db: f32,
}

impl SuppressorControlState {
    pub(super) fn new() -> Self {
        Self {
            enabled: RNNOISE_ENABLED_DEFAULT,
            model: NOISE_MODEL_DEFAULT,
            attenuation_limit_db: DEEPFILTER_ATTENUATION_LIMIT_DEFAULT_DB as f32,
        }
    }
}

fn noise_model_from_u8(value: u8) -> NoiseModel {
    match value {
        #[cfg(feature = "deepfilter")]
        1 => NoiseModel::DeepFilterNetLL,
        #[cfg(feature = "deepfilter")]
        2 => NoiseModel::DeepFilterNet,
        _ => NoiseModel::RNNoise,
    }
}

pub(super) struct AtomicSuppressorControlState {
    writer: Mutex<()>,
    pub(super) seq: AtomicU64,
    enabled: AtomicBool,
    model: AtomicU8,
    attenuation_limit_db_bits: AtomicU32,
}

impl AtomicSuppressorControlState {
    pub(super) fn new() -> Self {
        let state = SuppressorControlState::new();
        Self {
            writer: Mutex::new(()),
            seq: AtomicU64::new(0),
            enabled: AtomicBool::new(state.enabled),
            model: AtomicU8::new(state.model as u8),
            attenuation_limit_db_bits: AtomicU32::new(state.attenuation_limit_db.to_bits()),
        }
    }

    fn update<F>(&self, apply: F)
    where
        F: FnOnce(&Self),
    {
        locked_control_update(&self.writer, &self.seq, || apply(self));
    }

    pub(super) fn snapshot(&self) -> Option<SuppressorControlState> {
        stable_control_snapshot(&self.seq, || SuppressorControlState {
            enabled: self.enabled.load(Ordering::Relaxed),
            model: noise_model_from_u8(self.model.load(Ordering::Relaxed)),
            attenuation_limit_db: f32::from_bits(
                self.attenuation_limit_db_bits.load(Ordering::Relaxed),
            ),
        })
    }

    pub(super) fn set_enabled(&self, enabled: bool) {
        self.update(|state| state.enabled.store(enabled, Ordering::Relaxed));
    }

    pub(super) fn set_model(&self, model: NoiseModel) {
        self.update(|state| state.model.store(model as u8, Ordering::Relaxed));
    }

    pub(super) fn set_attenuation_limit_db(&self, limit_db: f32) {
        self.update(|state| {
            state
                .attenuation_limit_db_bits
                .store(limit_db.to_bits(), Ordering::Relaxed);
        });
    }
}

#[derive(Clone, Copy)]
pub(super) struct EqControlSnapshot {
    enabled: bool,
    pub(super) correction_bands: [EqBandConfig; NUM_BANDS],
    pub(super) tone_bands: [EqBandConfig; NUM_BANDS],
}

impl EqControlSnapshot {
    pub(super) fn new() -> Self {
        Self {
            enabled: EQ_ENABLED_DEFAULT,
            correction_bands: std::array::from_fn(EqBandConfig::default_for_index),
            tone_bands: std::array::from_fn(EqBandConfig::default_for_index),
        }
    }
}

pub(super) struct EqControlState {
    writer: Mutex<()>,
    pub(super) seq: AtomicU64,
    enabled: AtomicBool,
    correction_frequency_bits: [AtomicU64; NUM_BANDS],
    correction_gain_bits: [AtomicU64; NUM_BANDS],
    correction_q_bits: [AtomicU64; NUM_BANDS],
    correction_filter_type: [AtomicU8; NUM_BANDS],
    correction_slope_db_per_octave: [AtomicU8; NUM_BANDS],
    correction_band_enabled: [AtomicBool; NUM_BANDS],
    correction_dynamic_enabled: [AtomicBool; NUM_BANDS],
    correction_dynamic_threshold_bits: [AtomicU64; NUM_BANDS],
    correction_dynamic_range_bits: [AtomicU64; NUM_BANDS],
    correction_dynamic_attack_bits: [AtomicU64; NUM_BANDS],
    correction_dynamic_release_bits: [AtomicU64; NUM_BANDS],
    frequency_bits: [AtomicU64; NUM_BANDS],
    gain_bits: [AtomicU64; NUM_BANDS],
    q_bits: [AtomicU64; NUM_BANDS],
    filter_type: [AtomicU8; NUM_BANDS],
    slope_db_per_octave: [AtomicU8; NUM_BANDS],
    band_enabled: [AtomicBool; NUM_BANDS],
    dynamic_enabled: [AtomicBool; NUM_BANDS],
    dynamic_threshold_bits: [AtomicU64; NUM_BANDS],
    dynamic_range_bits: [AtomicU64; NUM_BANDS],
    dynamic_attack_bits: [AtomicU64; NUM_BANDS],
    dynamic_release_bits: [AtomicU64; NUM_BANDS],
}

impl EqControlState {
    pub(super) fn new() -> Self {
        let snapshot = EqControlSnapshot::new();
        Self {
            writer: Mutex::new(()),
            seq: AtomicU64::new(0),
            enabled: AtomicBool::new(snapshot.enabled),
            correction_frequency_bits: std::array::from_fn(|index| {
                AtomicU64::new(snapshot.correction_bands[index].frequency_hz.to_bits())
            }),
            correction_gain_bits: std::array::from_fn(|index| {
                AtomicU64::new(snapshot.correction_bands[index].gain_db.to_bits())
            }),
            correction_q_bits: std::array::from_fn(|index| {
                AtomicU64::new(snapshot.correction_bands[index].q.to_bits())
            }),
            correction_filter_type: std::array::from_fn(|index| {
                AtomicU8::new(snapshot.correction_bands[index].filter_type as u8)
            }),
            correction_slope_db_per_octave: std::array::from_fn(|index| {
                AtomicU8::new(snapshot.correction_bands[index].slope_db_per_octave)
            }),
            correction_band_enabled: std::array::from_fn(|index| {
                AtomicBool::new(snapshot.correction_bands[index].enabled)
            }),
            correction_dynamic_enabled: std::array::from_fn(|index| {
                AtomicBool::new(snapshot.correction_bands[index].dynamic_enabled)
            }),
            correction_dynamic_threshold_bits: std::array::from_fn(|index| {
                AtomicU64::new(
                    snapshot.correction_bands[index]
                        .dynamic_threshold_db
                        .to_bits(),
                )
            }),
            correction_dynamic_range_bits: std::array::from_fn(|index| {
                AtomicU64::new(snapshot.correction_bands[index].dynamic_range_db.to_bits())
            }),
            correction_dynamic_attack_bits: std::array::from_fn(|index| {
                AtomicU64::new(snapshot.correction_bands[index].dynamic_attack_ms.to_bits())
            }),
            correction_dynamic_release_bits: std::array::from_fn(|index| {
                AtomicU64::new(
                    snapshot.correction_bands[index]
                        .dynamic_release_ms
                        .to_bits(),
                )
            }),
            frequency_bits: std::array::from_fn(|index| {
                AtomicU64::new(snapshot.tone_bands[index].frequency_hz.to_bits())
            }),
            gain_bits: std::array::from_fn(|index| {
                AtomicU64::new(snapshot.tone_bands[index].gain_db.to_bits())
            }),
            q_bits: std::array::from_fn(|index| {
                AtomicU64::new(snapshot.tone_bands[index].q.to_bits())
            }),
            filter_type: std::array::from_fn(|index| {
                AtomicU8::new(snapshot.tone_bands[index].filter_type as u8)
            }),
            slope_db_per_octave: std::array::from_fn(|index| {
                AtomicU8::new(snapshot.tone_bands[index].slope_db_per_octave)
            }),
            band_enabled: std::array::from_fn(|index| {
                AtomicBool::new(snapshot.tone_bands[index].enabled)
            }),
            dynamic_enabled: std::array::from_fn(|index| {
                AtomicBool::new(snapshot.tone_bands[index].dynamic_enabled)
            }),
            dynamic_threshold_bits: std::array::from_fn(|index| {
                AtomicU64::new(snapshot.tone_bands[index].dynamic_threshold_db.to_bits())
            }),
            dynamic_range_bits: std::array::from_fn(|index| {
                AtomicU64::new(snapshot.tone_bands[index].dynamic_range_db.to_bits())
            }),
            dynamic_attack_bits: std::array::from_fn(|index| {
                AtomicU64::new(snapshot.tone_bands[index].dynamic_attack_ms.to_bits())
            }),
            dynamic_release_bits: std::array::from_fn(|index| {
                AtomicU64::new(snapshot.tone_bands[index].dynamic_release_ms.to_bits())
            }),
        }
    }

    fn update<F>(&self, apply: F)
    where
        F: FnOnce(&Self),
    {
        locked_control_update(&self.writer, &self.seq, || apply(self));
    }

    pub(super) fn snapshot(&self) -> Option<EqControlSnapshot> {
        stable_control_snapshot(&self.seq, || {
            let enabled = self.enabled.load(Ordering::Relaxed);
            let read_bands =
                |frequency_bits: &[AtomicU64; NUM_BANDS],
                 gain_bits: &[AtomicU64; NUM_BANDS],
                 q_bits: &[AtomicU64; NUM_BANDS],
                 filter_type: &[AtomicU8; NUM_BANDS],
                 slope_db_per_octave: &[AtomicU8; NUM_BANDS],
                 band_enabled: &[AtomicBool; NUM_BANDS],
                 dynamic_enabled: &[AtomicBool; NUM_BANDS],
                 dynamic_threshold_bits: &[AtomicU64; NUM_BANDS],
                 dynamic_range_bits: &[AtomicU64; NUM_BANDS],
                 dynamic_attack_bits: &[AtomicU64; NUM_BANDS],
                 dynamic_release_bits: &[AtomicU64; NUM_BANDS]| {
                    std::array::from_fn(|index| {
                        let frequency =
                            f64::from_bits(frequency_bits[index].load(Ordering::Relaxed));
                        let gain = f64::from_bits(gain_bits[index].load(Ordering::Relaxed));
                        let q = f64::from_bits(q_bits[index].load(Ordering::Relaxed));
                        let filter_type =
                            EqFilterType::from_id(filter_type[index].load(Ordering::Relaxed))
                                .unwrap_or_else(|| {
                                    EqBandConfig::default_for_index(index).filter_type
                                });
                        EqBandConfig {
                            filter_type,
                            frequency_hz: frequency,
                            gain_db: gain,
                            q,
                            slope_db_per_octave: slope_db_per_octave[index].load(Ordering::Relaxed),
                            enabled: band_enabled[index].load(Ordering::Relaxed),
                            dynamic_enabled: dynamic_enabled[index].load(Ordering::Relaxed),
                            dynamic_threshold_db: f64::from_bits(
                                dynamic_threshold_bits[index].load(Ordering::Relaxed),
                            ),
                            dynamic_range_db: f64::from_bits(
                                dynamic_range_bits[index].load(Ordering::Relaxed),
                            ),
                            dynamic_attack_ms: f64::from_bits(
                                dynamic_attack_bits[index].load(Ordering::Relaxed),
                            ),
                            dynamic_release_ms: f64::from_bits(
                                dynamic_release_bits[index].load(Ordering::Relaxed),
                            ),
                        }
                    })
                };

            EqControlSnapshot {
                enabled,
                correction_bands: read_bands(
                    &self.correction_frequency_bits,
                    &self.correction_gain_bits,
                    &self.correction_q_bits,
                    &self.correction_filter_type,
                    &self.correction_slope_db_per_octave,
                    &self.correction_band_enabled,
                    &self.correction_dynamic_enabled,
                    &self.correction_dynamic_threshold_bits,
                    &self.correction_dynamic_range_bits,
                    &self.correction_dynamic_attack_bits,
                    &self.correction_dynamic_release_bits,
                ),
                tone_bands: read_bands(
                    &self.frequency_bits,
                    &self.gain_bits,
                    &self.q_bits,
                    &self.filter_type,
                    &self.slope_db_per_octave,
                    &self.band_enabled,
                    &self.dynamic_enabled,
                    &self.dynamic_threshold_bits,
                    &self.dynamic_range_bits,
                    &self.dynamic_attack_bits,
                    &self.dynamic_release_bits,
                ),
            }
        })
    }

    pub(super) fn set_enabled(&self, enabled: bool) {
        self.update(|state| {
            state.enabled.store(enabled, Ordering::Relaxed);
        });
    }

    pub(super) fn set_layers(
        &self,
        correction_bands: &[EqBandConfig; NUM_BANDS],
        tone_bands: &[EqBandConfig; NUM_BANDS],
    ) {
        self.update(|state| {
            for index in 0..NUM_BANDS {
                let correction = correction_bands[index];
                state.correction_frequency_bits[index]
                    .store(correction.frequency_hz.to_bits(), Ordering::Relaxed);
                state.correction_gain_bits[index]
                    .store(correction.gain_db.to_bits(), Ordering::Relaxed);
                state.correction_q_bits[index].store(correction.q.to_bits(), Ordering::Relaxed);
                state.correction_filter_type[index]
                    .store(correction.filter_type as u8, Ordering::Relaxed);
                state.correction_slope_db_per_octave[index]
                    .store(correction.slope_db_per_octave, Ordering::Relaxed);
                state.correction_band_enabled[index].store(correction.enabled, Ordering::Relaxed);
                state.correction_dynamic_enabled[index]
                    .store(correction.dynamic_enabled, Ordering::Relaxed);
                state.correction_dynamic_threshold_bits[index]
                    .store(correction.dynamic_threshold_db.to_bits(), Ordering::Relaxed);
                state.correction_dynamic_range_bits[index]
                    .store(correction.dynamic_range_db.to_bits(), Ordering::Relaxed);
                state.correction_dynamic_attack_bits[index]
                    .store(correction.dynamic_attack_ms.to_bits(), Ordering::Relaxed);
                state.correction_dynamic_release_bits[index]
                    .store(correction.dynamic_release_ms.to_bits(), Ordering::Relaxed);

                let tone = tone_bands[index];
                state.frequency_bits[index].store(tone.frequency_hz.to_bits(), Ordering::Relaxed);
                state.gain_bits[index].store(tone.gain_db.to_bits(), Ordering::Relaxed);
                state.q_bits[index].store(tone.q.to_bits(), Ordering::Relaxed);
                state.filter_type[index].store(tone.filter_type as u8, Ordering::Relaxed);
                state.slope_db_per_octave[index].store(tone.slope_db_per_octave, Ordering::Relaxed);
                state.band_enabled[index].store(tone.enabled, Ordering::Relaxed);
                state.dynamic_enabled[index].store(tone.dynamic_enabled, Ordering::Relaxed);
                state.dynamic_threshold_bits[index]
                    .store(tone.dynamic_threshold_db.to_bits(), Ordering::Relaxed);
                state.dynamic_range_bits[index]
                    .store(tone.dynamic_range_db.to_bits(), Ordering::Relaxed);
                state.dynamic_attack_bits[index]
                    .store(tone.dynamic_attack_ms.to_bits(), Ordering::Relaxed);
                state.dynamic_release_bits[index]
                    .store(tone.dynamic_release_ms.to_bits(), Ordering::Relaxed);
            }
        });
    }
}

#[derive(Clone)]
pub(super) struct DeesserControlState {
    pub(super) enabled: bool,
    pub(super) auto_enabled: bool,
    pub(super) auto_amount: f64,
    pub(super) low_cut_hz: f64,
    pub(super) high_cut_hz: f64,
    pub(super) threshold_db: f64,
    pub(super) ratio: f64,
    pub(super) attack_ms: f64,
    pub(super) release_ms: f64,
    pub(super) max_reduction_db: f64,
}

impl DeesserControlState {
    pub(super) fn new() -> Self {
        Self {
            enabled: DEESSER_ENABLED_DEFAULT,
            auto_enabled: DEESSER_AUTO_ENABLED_DEFAULT,
            auto_amount: DEESSER_AUTO_AMOUNT_DEFAULT,
            low_cut_hz: DEESSER_LOW_CUT_DEFAULT_HZ,
            high_cut_hz: DEESSER_HIGH_CUT_DEFAULT_HZ,
            threshold_db: DEESSER_THRESHOLD_DEFAULT_DB,
            ratio: DEESSER_RATIO_DEFAULT,
            attack_ms: DEESSER_ATTACK_DEFAULT_MS,
            release_ms: DEESSER_RELEASE_DEFAULT_MS,
            max_reduction_db: DEESSER_MAX_REDUCTION_DEFAULT_DB,
        }
    }
}

pub(super) struct AtomicDeesserControlState {
    writer: Mutex<()>,
    seq: AtomicU64,
    pub(super) enabled: AtomicBool,
    pub(super) auto_enabled: AtomicBool,
    pub(super) auto_amount_bits: AtomicU64,
    pub(super) low_cut_hz_bits: AtomicU64,
    pub(super) high_cut_hz_bits: AtomicU64,
    pub(super) threshold_db_bits: AtomicU64,
    pub(super) ratio_bits: AtomicU64,
    pub(super) attack_ms_bits: AtomicU64,
    pub(super) release_ms_bits: AtomicU64,
    pub(super) max_reduction_db_bits: AtomicU64,
}

impl AtomicDeesserControlState {
    pub(super) fn new() -> Self {
        let state = DeesserControlState::new();
        Self {
            writer: Mutex::new(()),
            seq: AtomicU64::new(0),
            enabled: AtomicBool::new(state.enabled),
            auto_enabled: AtomicBool::new(state.auto_enabled),
            auto_amount_bits: AtomicU64::new(state.auto_amount.to_bits()),
            low_cut_hz_bits: AtomicU64::new(state.low_cut_hz.to_bits()),
            high_cut_hz_bits: AtomicU64::new(state.high_cut_hz.to_bits()),
            threshold_db_bits: AtomicU64::new(state.threshold_db.to_bits()),
            ratio_bits: AtomicU64::new(state.ratio.to_bits()),
            attack_ms_bits: AtomicU64::new(state.attack_ms.to_bits()),
            release_ms_bits: AtomicU64::new(state.release_ms.to_bits()),
            max_reduction_db_bits: AtomicU64::new(state.max_reduction_db.to_bits()),
        }
    }

    pub(super) fn update<F>(&self, apply: F)
    where
        F: FnOnce(&Self),
    {
        locked_control_update(&self.writer, &self.seq, || apply(self));
    }

    pub(super) fn snapshot(&self) -> Option<DeesserControlState> {
        stable_control_snapshot(&self.seq, || DeesserControlState {
            enabled: self.enabled.load(Ordering::Relaxed),
            auto_enabled: self.auto_enabled.load(Ordering::Relaxed),
            auto_amount: f64::from_bits(self.auto_amount_bits.load(Ordering::Relaxed)),
            low_cut_hz: f64::from_bits(self.low_cut_hz_bits.load(Ordering::Relaxed)),
            high_cut_hz: f64::from_bits(self.high_cut_hz_bits.load(Ordering::Relaxed)),
            threshold_db: f64::from_bits(self.threshold_db_bits.load(Ordering::Relaxed)),
            ratio: f64::from_bits(self.ratio_bits.load(Ordering::Relaxed)),
            attack_ms: f64::from_bits(self.attack_ms_bits.load(Ordering::Relaxed)),
            release_ms: f64::from_bits(self.release_ms_bits.load(Ordering::Relaxed)),
            max_reduction_db: f64::from_bits(self.max_reduction_db_bits.load(Ordering::Relaxed)),
        })
    }
}

#[derive(Clone)]
pub(super) struct CompressorControlState {
    pub(super) enabled: bool,
    pub(super) threshold_db: f64,
    pub(super) ratio: f64,
    pub(super) attack_ms: f64,
    pub(super) base_release_ms: f64,
    pub(super) makeup_gain_db: f64,
    pub(super) adaptive_release: bool,
    pub(super) auto_makeup_enabled: bool,
    pub(super) target_lufs: f64,
    pub(super) noise_reference_reliability: f64,
    pub(super) sidechain_highpass_enabled: bool,
}

impl CompressorControlState {
    pub(super) fn new() -> Self {
        Self {
            enabled: COMPRESSOR_ENABLED_DEFAULT,
            threshold_db: COMPRESSOR_THRESHOLD_DEFAULT_DB,
            ratio: COMPRESSOR_RATIO_DEFAULT,
            attack_ms: COMPRESSOR_ATTACK_DEFAULT_MS,
            // The release for the starting mode, which is manual.
            base_release_ms: COMPRESSOR_RELEASE_DEFAULT_MS,
            makeup_gain_db: COMPRESSOR_MAKEUP_DEFAULT_DB,
            adaptive_release: COMPRESSOR_ADAPTIVE_RELEASE_DEFAULT,
            auto_makeup_enabled: COMPRESSOR_AUTO_MAKEUP_DEFAULT,
            target_lufs: COMPRESSOR_TARGET_LUFS_DEFAULT,
            noise_reference_reliability: COMPRESSOR_NOISE_REFERENCE_RELIABILITY_DEFAULT,
            sidechain_highpass_enabled: COMPRESSOR_SIDECHAIN_HIGHPASS_DEFAULT,
        }
    }
}

pub(super) struct AtomicCompressorControlState {
    writer: Mutex<()>,
    seq: AtomicU64,
    pub(super) enabled: AtomicBool,
    pub(super) threshold_db_bits: AtomicU64,
    pub(super) ratio_bits: AtomicU64,
    pub(super) attack_ms_bits: AtomicU64,
    pub(super) base_release_ms_bits: AtomicU64,
    pub(super) makeup_gain_db_bits: AtomicU64,
    pub(super) adaptive_release: AtomicBool,
    pub(super) auto_makeup_enabled: AtomicBool,
    pub(super) target_lufs_bits: AtomicU64,
    pub(super) noise_reference_reliability_bits: AtomicU64,
    pub(super) sidechain_highpass_enabled: AtomicBool,
}

impl AtomicCompressorControlState {
    pub(super) fn new() -> Self {
        let state = CompressorControlState::new();
        Self {
            writer: Mutex::new(()),
            seq: AtomicU64::new(0),
            enabled: AtomicBool::new(state.enabled),
            threshold_db_bits: AtomicU64::new(state.threshold_db.to_bits()),
            ratio_bits: AtomicU64::new(state.ratio.to_bits()),
            attack_ms_bits: AtomicU64::new(state.attack_ms.to_bits()),
            base_release_ms_bits: AtomicU64::new(state.base_release_ms.to_bits()),
            makeup_gain_db_bits: AtomicU64::new(state.makeup_gain_db.to_bits()),
            adaptive_release: AtomicBool::new(state.adaptive_release),
            auto_makeup_enabled: AtomicBool::new(state.auto_makeup_enabled),
            target_lufs_bits: AtomicU64::new(state.target_lufs.to_bits()),
            noise_reference_reliability_bits: AtomicU64::new(
                state.noise_reference_reliability.to_bits(),
            ),
            sidechain_highpass_enabled: AtomicBool::new(state.sidechain_highpass_enabled),
        }
    }

    pub(super) fn update<F>(&self, apply: F)
    where
        F: FnOnce(&Self),
    {
        locked_control_update(&self.writer, &self.seq, || apply(self));
    }

    pub(super) fn snapshot(&self) -> Option<CompressorControlState> {
        stable_control_snapshot(&self.seq, || CompressorControlState {
            enabled: self.enabled.load(Ordering::Relaxed),
            threshold_db: f64::from_bits(self.threshold_db_bits.load(Ordering::Relaxed)),
            ratio: f64::from_bits(self.ratio_bits.load(Ordering::Relaxed)),
            attack_ms: f64::from_bits(self.attack_ms_bits.load(Ordering::Relaxed)),
            base_release_ms: f64::from_bits(self.base_release_ms_bits.load(Ordering::Relaxed)),
            makeup_gain_db: f64::from_bits(self.makeup_gain_db_bits.load(Ordering::Relaxed)),
            adaptive_release: self.adaptive_release.load(Ordering::Relaxed),
            auto_makeup_enabled: self.auto_makeup_enabled.load(Ordering::Relaxed),
            target_lufs: f64::from_bits(self.target_lufs_bits.load(Ordering::Relaxed)),
            noise_reference_reliability: f64::from_bits(
                self.noise_reference_reliability_bits
                    .load(Ordering::Relaxed),
            ),
            sidechain_highpass_enabled: self.sidechain_highpass_enabled.load(Ordering::Relaxed),
        })
    }

    pub(super) fn set_threshold_db(&self, value: f64) {
        self.update(|state| {
            state
                .threshold_db_bits
                .store(value.to_bits(), Ordering::Relaxed)
        });
    }
}

#[derive(Clone)]
pub(super) struct WarmthControlState {
    pub(super) enabled: bool,
    pub(super) drive_db: f64,
    pub(super) character: f64,
    pub(super) mix: f64,
}

impl WarmthControlState {
    pub(super) fn new() -> Self {
        Self {
            enabled: WARMTH_ENABLED_DEFAULT,
            drive_db: WARMTH_DRIVE_DEFAULT_DB,
            character: WARMTH_CHARACTER_DEFAULT,
            mix: WARMTH_MIX_DEFAULT,
        }
    }
}

pub(super) struct AtomicWarmthControlState {
    writer: Mutex<()>,
    pub(super) seq: AtomicU64,
    enabled: AtomicBool,
    drive_db_bits: AtomicU64,
    character_bits: AtomicU64,
    mix_bits: AtomicU64,
}

impl AtomicWarmthControlState {
    pub(super) fn new() -> Self {
        let state = WarmthControlState::new();
        Self {
            writer: Mutex::new(()),
            seq: AtomicU64::new(0),
            enabled: AtomicBool::new(state.enabled),
            drive_db_bits: AtomicU64::new(state.drive_db.to_bits()),
            character_bits: AtomicU64::new(state.character.to_bits()),
            mix_bits: AtomicU64::new(state.mix.to_bits()),
        }
    }

    fn update<F>(&self, apply: F)
    where
        F: FnOnce(&Self),
    {
        locked_control_update(&self.writer, &self.seq, || apply(self));
    }

    pub(super) fn snapshot(&self) -> Option<WarmthControlState> {
        stable_control_snapshot(&self.seq, || WarmthControlState {
            enabled: self.enabled.load(Ordering::Relaxed),
            drive_db: f64::from_bits(self.drive_db_bits.load(Ordering::Relaxed)),
            character: f64::from_bits(self.character_bits.load(Ordering::Relaxed)),
            mix: f64::from_bits(self.mix_bits.load(Ordering::Relaxed)),
        })
    }

    pub(super) fn set_enabled(&self, enabled: bool) {
        self.update(|state| state.enabled.store(enabled, Ordering::Relaxed));
    }

    pub(super) fn set_drive_db(&self, value: f64) {
        self.update(|state| {
            state
                .drive_db_bits
                .store(value.to_bits(), Ordering::Relaxed)
        });
    }

    pub(super) fn set_character(&self, value: f64) {
        self.update(|state| {
            state
                .character_bits
                .store(value.to_bits(), Ordering::Relaxed)
        });
    }

    pub(super) fn set_mix(&self, value: f64) {
        self.update(|state| state.mix_bits.store(value.to_bits(), Ordering::Relaxed));
    }

    pub(super) fn publish(&self, control: &WarmthControlState) {
        self.update(|state| {
            state.enabled.store(control.enabled, Ordering::Relaxed);
            state
                .drive_db_bits
                .store(control.drive_db.to_bits(), Ordering::Relaxed);
            state
                .character_bits
                .store(control.character.to_bits(), Ordering::Relaxed);
            state
                .mix_bits
                .store(control.mix.to_bits(), Ordering::Relaxed);
        });
    }
}

#[derive(Clone)]
pub(super) struct LimiterControlState {
    pub(super) enabled: bool,
    pub(super) ceiling_db: f64,
    pub(super) release_ms: f64,
    pub(super) careful_output_enabled: bool,
}

pub(super) use crate::config_ranges::CAREFUL_OUTPUT_CEILING_DB;

impl LimiterControlState {
    pub(super) fn new() -> Self {
        Self {
            enabled: LIMITER_ENABLED_DEFAULT,
            ceiling_db: LIMITER_CEILING_DEFAULT_DB,
            release_ms: LIMITER_RELEASE_DEFAULT_MS,
            careful_output_enabled: LIMITER_CAREFUL_OUTPUT_DEFAULT,
        }
    }
}

pub(super) struct AtomicLimiterControlState {
    writer: Mutex<()>,
    pub(super) seq: AtomicU64,
    enabled: AtomicBool,
    ceiling_db_bits: AtomicU64,
    release_ms_bits: AtomicU64,
    pub(super) careful_output_enabled: AtomicBool,
}

impl AtomicLimiterControlState {
    pub(super) fn new() -> Self {
        let state = LimiterControlState::new();
        Self {
            writer: Mutex::new(()),
            seq: AtomicU64::new(0),
            enabled: AtomicBool::new(state.enabled),
            ceiling_db_bits: AtomicU64::new(state.ceiling_db.to_bits()),
            release_ms_bits: AtomicU64::new(state.release_ms.to_bits()),
            careful_output_enabled: AtomicBool::new(state.careful_output_enabled),
        }
    }

    fn update<F>(&self, apply: F)
    where
        F: FnOnce(&Self),
    {
        locked_control_update(&self.writer, &self.seq, || apply(self));
    }

    pub(super) fn snapshot(&self) -> Option<LimiterControlState> {
        stable_control_snapshot(&self.seq, || LimiterControlState {
            enabled: self.enabled.load(Ordering::Relaxed),
            ceiling_db: f64::from_bits(self.ceiling_db_bits.load(Ordering::Relaxed)),
            release_ms: f64::from_bits(self.release_ms_bits.load(Ordering::Relaxed)),
            careful_output_enabled: self.careful_output_enabled.load(Ordering::Relaxed),
        })
    }

    pub(super) fn set_enabled(&self, enabled: bool) {
        self.update(|state| state.enabled.store(enabled, Ordering::Relaxed));
    }

    pub(super) fn set_ceiling_db(&self, value: f64) {
        self.update(|state| {
            state
                .ceiling_db_bits
                .store(value.to_bits(), Ordering::Relaxed)
        });
    }

    pub(super) fn set_release_ms(&self, value: f64) {
        self.update(|state| {
            state
                .release_ms_bits
                .store(value.to_bits(), Ordering::Relaxed)
        });
    }

    pub(super) fn set_careful_output_enabled(&self, enabled: bool) {
        self.update(|state| {
            state
                .careful_output_enabled
                .store(enabled, Ordering::Relaxed);
        });
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct VoiceGuardControlState {
    pub(super) click_ducking_enabled: bool,
    pub(super) pop_guard_enabled: bool,
    pub(super) speech_protection_enabled: bool,
    pub(super) click_max_attenuation_db: f32,
    pub(super) pop_max_hpf_hz: f32,
    pub(super) max_speech_attenuation_db: f32,
}

impl VoiceGuardControlState {
    pub(super) fn new() -> Self {
        let defaults = VoiceGuardConfig::default();
        Self {
            click_ducking_enabled: false,
            pop_guard_enabled: false,
            speech_protection_enabled: false,
            click_max_attenuation_db: defaults.click_max_attenuation_db,
            pop_max_hpf_hz: defaults.pop_max_hpf_hz,
            max_speech_attenuation_db: defaults.max_speech_attenuation_db,
        }
    }

    pub(super) fn any_enabled(&self) -> bool {
        self.click_ducking_enabled || self.pop_guard_enabled || self.speech_protection_enabled
    }

    pub(super) fn to_config(self) -> VoiceGuardConfig {
        VoiceGuardConfig {
            click_ducking_enabled: self.click_ducking_enabled,
            pop_guard_enabled: self.pop_guard_enabled,
            speech_protection_enabled: self.speech_protection_enabled,
            click_max_attenuation_db: self.click_max_attenuation_db,
            pop_max_hpf_hz: self.pop_max_hpf_hz,
            max_speech_attenuation_db: self.max_speech_attenuation_db,
            ..VoiceGuardConfig::default()
        }
        .sanitized()
    }
}

pub(super) struct AtomicVoiceGuardControlState {
    writer: Mutex<()>,
    seq: AtomicU64,
    pub(super) click_ducking_enabled: AtomicBool,
    pub(super) pop_guard_enabled: AtomicBool,
    pub(super) speech_protection_enabled: AtomicBool,
    pub(super) click_max_attenuation_db_bits: AtomicU32,
    pub(super) pop_max_hpf_hz_bits: AtomicU32,
    pub(super) max_speech_attenuation_db_bits: AtomicU32,
}

impl AtomicVoiceGuardControlState {
    pub(super) fn new() -> Self {
        let state = VoiceGuardControlState::new();
        Self {
            writer: Mutex::new(()),
            seq: AtomicU64::new(0),
            click_ducking_enabled: AtomicBool::new(state.click_ducking_enabled),
            pop_guard_enabled: AtomicBool::new(state.pop_guard_enabled),
            speech_protection_enabled: AtomicBool::new(state.speech_protection_enabled),
            click_max_attenuation_db_bits: AtomicU32::new(state.click_max_attenuation_db.to_bits()),
            pop_max_hpf_hz_bits: AtomicU32::new(state.pop_max_hpf_hz.to_bits()),
            max_speech_attenuation_db_bits: AtomicU32::new(
                state.max_speech_attenuation_db.to_bits(),
            ),
        }
    }

    pub(super) fn publish(&self, control: VoiceGuardControlState) {
        let cfg = control.to_config();
        locked_control_update(&self.writer, &self.seq, || {
            self.click_ducking_enabled
                .store(cfg.click_ducking_enabled, Ordering::Relaxed);
            self.pop_guard_enabled
                .store(cfg.pop_guard_enabled, Ordering::Relaxed);
            self.speech_protection_enabled
                .store(cfg.speech_protection_enabled, Ordering::Relaxed);
            self.click_max_attenuation_db_bits
                .store(cfg.click_max_attenuation_db.to_bits(), Ordering::Relaxed);
            self.pop_max_hpf_hz_bits
                .store(cfg.pop_max_hpf_hz.to_bits(), Ordering::Relaxed);
            self.max_speech_attenuation_db_bits
                .store(cfg.max_speech_attenuation_db.to_bits(), Ordering::Relaxed);
        });
    }

    pub(super) fn snapshot(&self) -> Option<VoiceGuardControlState> {
        stable_control_snapshot(&self.seq, || VoiceGuardControlState {
            click_ducking_enabled: self.click_ducking_enabled.load(Ordering::Relaxed),
            pop_guard_enabled: self.pop_guard_enabled.load(Ordering::Relaxed),
            speech_protection_enabled: self.speech_protection_enabled.load(Ordering::Relaxed),
            click_max_attenuation_db: f32::from_bits(
                self.click_max_attenuation_db_bits.load(Ordering::Relaxed),
            ),
            pop_max_hpf_hz: f32::from_bits(self.pop_max_hpf_hz_bits.load(Ordering::Relaxed)),
            max_speech_attenuation_db: f32::from_bits(
                self.max_speech_attenuation_db_bits.load(Ordering::Relaxed),
            ),
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct AecControlState {
    pub(super) enabled: bool,
    pub(super) suppression_mode: u8,
    pub(super) fixed_delay_ms: f32,
}

impl AecControlState {
    pub(super) fn new() -> Self {
        Self {
            enabled: false,
            suppression_mode: 1,
            fixed_delay_ms: 0.0,
        }
    }
}

pub(super) struct AtomicAecControlState {
    writer: Mutex<()>,
    seq: AtomicU64,
    pub(super) enabled: AtomicBool,
    pub(super) suppression_mode: AtomicU8,
    pub(super) fixed_delay_ms_bits: AtomicU32,
}

impl AtomicAecControlState {
    pub(super) fn new() -> Self {
        let state = AecControlState::new();
        Self {
            writer: Mutex::new(()),
            seq: AtomicU64::new(0),
            enabled: AtomicBool::new(state.enabled),
            suppression_mode: AtomicU8::new(state.suppression_mode),
            fixed_delay_ms_bits: AtomicU32::new(state.fixed_delay_ms.to_bits()),
        }
    }

    pub(super) fn publish(&self, control: AecControlState) {
        let delay = if control.fixed_delay_ms.is_finite() {
            control.fixed_delay_ms.clamp(0.0, 500.0)
        } else {
            0.0
        };
        let mode = control.suppression_mode.min(2);
        locked_control_update(&self.writer, &self.seq, || {
            self.enabled.store(control.enabled, Ordering::Relaxed);
            self.suppression_mode.store(mode, Ordering::Relaxed);
            self.fixed_delay_ms_bits
                .store(delay.to_bits(), Ordering::Relaxed);
        });
    }

    pub(super) fn snapshot(&self) -> Option<AecControlState> {
        stable_control_snapshot(&self.seq, || AecControlState {
            enabled: self.enabled.load(Ordering::Relaxed),
            suppression_mode: self.suppression_mode.load(Ordering::Relaxed),
            fixed_delay_ms: f32::from_bits(self.fixed_delay_ms_bits.load(Ordering::Relaxed)),
        })
    }
}

pub(super) fn apply_eq_control(
    correction_eq: &mut ParametricEQ,
    tone_eq: &mut ParametricEQ,
    control: &EqControlSnapshot,
) {
    correction_eq.set_enabled(control.enabled);
    tone_eq.set_enabled(control.enabled);
    for index in 0..NUM_BANDS {
        correction_eq.set_band_config(index, control.correction_bands[index]);
        tone_eq.set_band_config(index, control.tone_bands[index]);
    }
}

pub(super) fn apply_gate_control(gate: &mut NoiseGate, control: &GateControlState) {
    gate.set_enabled(control.enabled);
    gate.set_threshold(control.threshold_db);
    gate.set_range_db(control.range_db);
    gate.set_attack_time(control.attack_ms);
    gate.set_release_time(control.release_ms);
    #[cfg(feature = "vad")]
    {
        gate.set_gate_mode(control.gate_mode);
        gate.set_vad_threshold(control.vad_threshold);
        gate.set_hold_time(control.hold_ms);
        gate.set_auto_threshold(control.auto_threshold);
        gate.set_margin(control.margin_db);
    }
}

pub(super) fn apply_suppressor_control(
    suppressor: &mut NoiseSuppressionEngine,
    control: &SuppressorControlState,
) {
    suppressor.set_enabled(control.enabled);
    suppressor.set_attenuation_limit_db(control.attenuation_limit_db);
}

pub(super) fn apply_deesser_control(deesser: &mut DeEsser, control: &DeesserControlState) {
    deesser.set_enabled(control.enabled);
    deesser.set_auto_enabled(control.auto_enabled);
    deesser.set_auto_amount(control.auto_amount);
    deesser.set_low_cut_hz(control.low_cut_hz);
    deesser.set_high_cut_hz(control.high_cut_hz);
    deesser.set_threshold_db(control.threshold_db);
    deesser.set_ratio(control.ratio);
    deesser.set_attack_ms(control.attack_ms);
    deesser.set_release_ms(control.release_ms);
    deesser.set_max_reduction_db(control.max_reduction_db);
}

pub(super) fn apply_compressor_control(
    compressor: &mut Compressor,
    control: &CompressorControlState,
) {
    compressor.set_enabled(control.enabled);
    if compressor.threshold_db() != control.threshold_db {
        compressor.set_threshold(control.threshold_db);
    }
    if compressor.ratio() != control.ratio {
        compressor.set_ratio(control.ratio);
    }
    compressor.set_attack_time(control.attack_ms);
    if compressor.base_release_ms() != control.base_release_ms {
        compressor.set_base_release_time(control.base_release_ms);
    }
    if !control.adaptive_release && compressor.current_release_time() != control.base_release_ms {
        compressor.set_release_time(control.base_release_ms);
    }
    compressor.set_makeup_gain(control.makeup_gain_db);
    if compressor.adaptive_release() != control.adaptive_release {
        compressor.set_adaptive_release(control.adaptive_release);
    }
    if compressor.auto_makeup_enabled() != control.auto_makeup_enabled {
        compressor.set_auto_makeup_enabled(control.auto_makeup_enabled);
    }
    if compressor.target_lufs() != control.target_lufs {
        compressor.set_target_lufs(control.target_lufs);
    }
    compressor.set_noise_reference_reliability(control.noise_reference_reliability);
    compressor.set_sidechain_highpass_enabled(control.sidechain_highpass_enabled);
}

pub(super) fn apply_warmth_control(warmth: &mut WarmthProcessor, control: &WarmthControlState) {
    warmth.set_parameters(
        control.enabled,
        control.drive_db,
        control.character,
        control.mix,
    );
}

pub(super) fn effective_limiter_ceiling_db(ceiling_db: f64, careful_output_enabled: bool) -> f64 {
    if careful_output_enabled {
        ceiling_db.min(CAREFUL_OUTPUT_CEILING_DB)
    } else {
        ceiling_db
    }
}

pub(super) fn sync_compressor_limiter_ceiling(compressor: &mut Compressor, ceiling_db: f64) {
    compressor.set_limiter_ceiling_db(ceiling_db);
}

pub(super) fn apply_limiter_control(limiter: &mut Limiter, control: &LimiterControlState) {
    limiter.set_ceiling(effective_limiter_ceiling_db(
        control.ceiling_db,
        control.careful_output_enabled,
    ));
    limiter.set_release_time(control.release_ms);
    limiter.set_enabled(control.enabled);
}

pub(super) fn apply_true_peak_limiter_control(
    limiter: &mut TruePeakLimiter,
    control: &LimiterControlState,
) {
    limiter.set_release_ms(control.release_ms as f32);
}

pub(super) fn apply_voice_guard_control(
    voice_guard: &mut VoiceGuard,
    control: &VoiceGuardControlState,
) {
    voice_guard.set_config(control.to_config());
}

#[cfg(test)]
mod compressor_control_tests {
    use super::*;

    #[test]
    fn applying_manual_makeup_control_does_not_step_output_gain() {
        let control = CompressorControlState {
            enabled: true,
            threshold_db: -20.0,
            ratio: 4.0,
            attack_ms: 10.0,
            base_release_ms: 50.0,
            makeup_gain_db: 12.0,
            adaptive_release: false,
            auto_makeup_enabled: false,
            target_lufs: -18.0,
            noise_reference_reliability: 0.0,
            sidechain_highpass_enabled: true,
        };
        let mut compressor = Compressor::new(-20.0, 4.0, 10.0, 200.0, 0.0, 6.0, 48_000.0);
        let before = compressor.process_sample(0.1);
        apply_compressor_control(&mut compressor, &control);

        assert!(
            compressor.current_makeup_gain() < 0.01,
            "manual makeup jumped immediately to {:.2} dB",
            compressor.current_makeup_gain()
        );
        let after = compressor.process_sample(0.1);
        assert!(
            after / before < 1.01,
            "control application caused an output step"
        );
    }

    #[test]
    fn careful_output_and_lower_ceiling_bound_compressor_auto_makeup() {
        assert_eq!(
            CAREFUL_OUTPUT_CEILING_DB,
            crate::config_ranges::CAREFUL_OUTPUT_CEILING_DB
        );
        assert_eq!(effective_limiter_ceiling_db(-0.5, true), -1.5);
        assert_eq!(effective_limiter_ceiling_db(-6.0, true), -6.0);
        assert_eq!(effective_limiter_ceiling_db(-0.5, false), -0.5);

        let run_with_control = |ceiling_db: f64, careful_output_enabled: bool| {
            let mut limiter = Limiter::default_settings(48_000.0);
            let mut compressor = Compressor::new(-20.0, 2.0, 5.0, 100.0, 0.0, 6.0, 48_000.0);
            compressor.set_auto_makeup_enabled(true);
            compressor.set_target_lufs(-12.0);
            let control = LimiterControlState {
                enabled: true,
                ceiling_db,
                release_ms: 50.0,
                careful_output_enabled,
            };
            apply_limiter_control(&mut limiter, &control);
            sync_compressor_limiter_ceiling(&mut compressor, limiter.ceiling_db());
            let mut block = [0.02_f32; 480];
            for _ in 0..80 {
                compressor.process_block_inplace(&mut block);
                block.fill(0.02_f32);
            }
            compressor.current_makeup_gain()
        };

        let open_gain = run_with_control(0.0, false);
        let careful_gain = run_with_control(0.0, true);
        let low_ceiling_gain = run_with_control(-6.0, false);
        assert!(
            careful_gain < open_gain,
            "expected careful output (-1.5 dB) to lower auto-makeup cap: careful={careful_gain}, open={open_gain}"
        );
        assert!(
            low_ceiling_gain < careful_gain,
            "expected -6.0 dB ceiling to lower auto-makeup cap below careful (-1.5 dB): low={low_ceiling_gain}, careful={careful_gain}"
        );
    }
}
