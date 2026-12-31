//! PyO3 bridge to the APO shared-memory state mapping (`%ProgramData%\AudioForge\state.bin`).
//!
//! Provides lock-free parameter writes, telemetry reads, heartbeat liveness checks,
//! mute toggling, bypass toggling, and fault-latch reset epoch increments across
//! the UI process and `audioforge_apo.dll` running inside `audiodg.exe`.

use crate::config_ranges as ranges;
use audioforge_apo_ipc::abi::{
    ApoEqBand, ApoParams, ApoTelemetry, APO_HEARTBEAT_TIMEOUT_MS, EQ_BANDS,
};
use audioforge_apo_ipc::{
    current_boot_id_hash, current_tick_ms, default_state_path, is_apo_alive, MappedApoState,
};
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{FromSample, SampleFormat};
use pyo3::exceptions::{PyFileNotFoundError, PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyModule, PyType};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

const CAPTURE_MIN_DURATION_SECS: f32 = 0.2;
const CAPTURE_MAX_DURATION_SECS: f32 = 5.0;
const CAPTURE_MAX_BUFFER_SECS: usize = 6;
const CAPTURE_POLL_INTERVAL: Duration = Duration::from_millis(20);
const CAPTURE_DEADLINE_SLACK_SECS: f64 = 1.5;

const INPUT_CHANNEL_MODE_MAX: u8 = 5;
const INPUT_CLEANUP_MODE_MAX: u8 = 2;
const AEC_SUPPRESSION_MODE_MAX: u8 = 2;
const AEC_FIXED_DELAY_MIN_MS: f32 = 0.0;
const AEC_FIXED_DELAY_MAX_MS: f32 = 500.0;
const SUPPRESSOR_MODEL_MAX: u8 = 2;
const VG_CLICK_ATTEN_MIN_DB: f32 = 0.0;
const VG_CLICK_ATTEN_MAX_DB: f32 = 18.0;
const VG_POP_HPF_MIN_HZ: f32 = 80.0;
const VG_POP_HPF_MAX_HZ: f32 = 220.0;
const VG_SPEECH_ATTEN_MIN_DB: f32 = 3.0;
const VG_SPEECH_ATTEN_MAX_DB: f32 = 30.0;
const EQ_FILTER_TYPE_MAX: u8 = 5;
const EQ_FREQ_MIN_HZ: f64 = 20.0;
const EQ_FREQ_MAX_HZ: f64 = 20_000.0;
const EQ_GAIN_MIN_DB: f64 = -24.0;
const EQ_GAIN_MAX_DB: f64 = 24.0;
const EQ_Q_MIN: f64 = 0.1;
const EQ_Q_MAX: f64 = 24.0;
const EQ_DYNAMIC_THRESHOLD_MIN_DB: f64 = -80.0;
const EQ_DYNAMIC_THRESHOLD_MAX_DB: f64 = 0.0;
const EQ_DYNAMIC_RANGE_MIN_DB: f64 = -24.0;
const EQ_DYNAMIC_RANGE_MAX_DB: f64 = 24.0;
const EQ_DYNAMIC_ATTACK_MIN_MS: f64 = 0.5;
const EQ_DYNAMIC_ATTACK_MAX_MS: f64 = 200.0;
const EQ_DYNAMIC_RELEASE_MIN_MS: f64 = 5.0;
const EQ_DYNAMIC_RELEASE_MAX_MS: f64 = 2000.0;

fn dict_get_bool(dict: &Bound<'_, PyDict>, key: &str) -> PyResult<Option<bool>> {
    let Some(value) = dict.get_item(key)? else {
        return Ok(None);
    };
    value.extract::<bool>().map(Some)
}

fn dict_get_u8_clamped(
    dict: &Bound<'_, PyDict>,
    key: &str,
    min: u8,
    max: u8,
) -> PyResult<Option<u8>> {
    let Some(value) = dict.get_item(key)? else {
        return Ok(None);
    };
    let parsed = value.extract::<i64>()?;
    Ok(Some(parsed.clamp(i64::from(min), i64::from(max)) as u8))
}

fn dict_get_u64(dict: &Bound<'_, PyDict>, key: &str) -> PyResult<Option<u64>> {
    let Some(value) = dict.get_item(key)? else {
        return Ok(None);
    };
    value.extract::<u64>().map(Some)
}

fn dict_get_f32_clamped(
    dict: &Bound<'_, PyDict>,
    key: &str,
    min: f32,
    max: f32,
) -> PyResult<Option<f32>> {
    let Some(value) = dict.get_item(key)? else {
        return Ok(None);
    };
    let parsed = value.extract::<f32>()?;
    if !parsed.is_finite() {
        return Err(PyValueError::new_err(format!("{key} must be finite")));
    }
    Ok(Some(parsed.clamp(min, max)))
}

fn dict_get_f64_clamped(
    dict: &Bound<'_, PyDict>,
    key: &str,
    min: f64,
    max: f64,
) -> PyResult<Option<f64>> {
    let Some(value) = dict.get_item(key)? else {
        return Ok(None);
    };
    let parsed = value.extract::<f64>()?;
    if !parsed.is_finite() {
        return Err(PyValueError::new_err(format!("{key} must be finite")));
    }
    Ok(Some(parsed.clamp(min, max)))
}

fn normalize_slope(value: u8) -> u8 {
    match value {
        12 | 24 | 36 | 48 => value,
        v if v < 18 => 12,
        v if v < 30 => 24,
        v if v < 42 => 36,
        _ => 48,
    }
}

fn eq_band_to_dict<'py>(py: Python<'py>, band: &ApoEqBand) -> PyResult<Bound<'py, PyDict>> {
    let dict = PyDict::new(py);
    dict.set_item("frequency_hz", band.frequency_hz)?;
    dict.set_item("gain_db", band.gain_db)?;
    dict.set_item("q", band.q)?;
    dict.set_item("dynamic_threshold_db", band.dynamic_threshold_db)?;
    dict.set_item("dynamic_range_db", band.dynamic_range_db)?;
    dict.set_item("dynamic_attack_ms", band.dynamic_attack_ms)?;
    dict.set_item("dynamic_release_ms", band.dynamic_release_ms)?;
    dict.set_item("filter_type", band.filter_type)?;
    dict.set_item("slope_db_per_octave", band.slope_db_per_octave)?;
    dict.set_item("enabled", band.enabled != 0)?;
    dict.set_item("dynamic_enabled", band.dynamic_enabled != 0)?;
    Ok(dict)
}

fn update_eq_band_from_dict(band: &mut ApoEqBand, dict: &Bound<'_, PyDict>) -> PyResult<()> {
    if let Some(v) = dict_get_f64_clamped(dict, "frequency_hz", EQ_FREQ_MIN_HZ, EQ_FREQ_MAX_HZ)? {
        band.frequency_hz = v;
    }
    if let Some(v) = dict_get_f64_clamped(dict, "gain_db", EQ_GAIN_MIN_DB, EQ_GAIN_MAX_DB)? {
        band.gain_db = v;
    }
    if let Some(v) = dict_get_f64_clamped(dict, "q", EQ_Q_MIN, EQ_Q_MAX)? {
        band.q = v;
    }
    if let Some(v) = dict_get_f64_clamped(
        dict,
        "dynamic_threshold_db",
        EQ_DYNAMIC_THRESHOLD_MIN_DB,
        EQ_DYNAMIC_THRESHOLD_MAX_DB,
    )? {
        band.dynamic_threshold_db = v;
    }
    if let Some(v) = dict_get_f64_clamped(
        dict,
        "dynamic_range_db",
        EQ_DYNAMIC_RANGE_MIN_DB,
        EQ_DYNAMIC_RANGE_MAX_DB,
    )? {
        band.dynamic_range_db = v;
    }
    if let Some(v) = dict_get_f64_clamped(
        dict,
        "dynamic_attack_ms",
        EQ_DYNAMIC_ATTACK_MIN_MS,
        EQ_DYNAMIC_ATTACK_MAX_MS,
    )? {
        band.dynamic_attack_ms = v;
    }
    if let Some(v) = dict_get_f64_clamped(
        dict,
        "dynamic_release_ms",
        EQ_DYNAMIC_RELEASE_MIN_MS,
        EQ_DYNAMIC_RELEASE_MAX_MS,
    )? {
        band.dynamic_release_ms = v;
    }
    if let Some(v) = dict_get_u8_clamped(dict, "filter_type", 0, EQ_FILTER_TYPE_MAX)? {
        band.filter_type = v;
    }
    if let Some(v) = dict_get_u8_clamped(dict, "slope_db_per_octave", 12, 48)? {
        band.slope_db_per_octave = normalize_slope(v);
    }
    if let Some(v) = dict_get_bool(dict, "enabled")? {
        band.enabled = u8::from(v);
    }
    if let Some(v) = dict_get_bool(dict, "dynamic_enabled")? {
        band.dynamic_enabled = u8::from(v);
    }
    Ok(())
}

fn update_eq_array_from_any(
    target: &mut [ApoEqBand; EQ_BANDS],
    key: &str,
    dict: &Bound<'_, PyDict>,
) -> PyResult<()> {
    let Some(value) = dict.get_item(key)? else {
        return Ok(());
    };
    let list = value
        .cast::<PyList>()
        .map_err(|_| PyTypeError::new_err(format!("{key} must be a list of {EQ_BANDS} dicts")))?;
    if list.len() != EQ_BANDS {
        return Err(PyValueError::new_err(format!(
            "{key} must contain exactly {EQ_BANDS} band dicts, got {}",
            list.len()
        )));
    }
    for (idx, item) in list.iter().enumerate() {
        let band_dict = item
            .cast::<PyDict>()
            .map_err(|_| PyTypeError::new_err(format!("{key}[{idx}] must be a dict")))?;
        update_eq_band_from_dict(&mut target[idx], band_dict)?;
    }
    Ok(())
}

fn apply_params_dict(params: &mut ApoParams, dict: &Bound<'_, PyDict>) -> PyResult<()> {
    // Global modes
    if let Some(v) = dict_get_bool(dict, "bypass")? {
        params.bypass = u8::from(v);
    }
    if let Some(v) = dict_get_bool(dict, "raw_monitor")? {
        params.raw_monitor = u8::from(v);
    }
    if let Some(v) = dict_get_bool(dict, "output_muted")? {
        params.output_muted = u8::from(v);
    }
    if let Some(v) = dict_get_u8_clamped(dict, "input_channel_mode", 0, INPUT_CHANNEL_MODE_MAX)? {
        params.input_channel_mode = v;
    }
    if let Some(v) = dict_get_u8_clamped(dict, "input_cleanup_mode", 0, INPUT_CLEANUP_MODE_MAX)? {
        params.input_cleanup_mode = v;
    }

    // AEC3
    if let Some(v) = dict_get_bool(dict, "aec_enabled")? {
        params.aec_enabled = u8::from(v);
    }
    if let Some(v) = dict_get_u8_clamped(dict, "aec_suppression_mode", 0, AEC_SUPPRESSION_MODE_MAX)?
    {
        params.aec_suppression_mode = v;
    }
    if let Some(v) = dict_get_f32_clamped(
        dict,
        "aec_fixed_delay_ms",
        AEC_FIXED_DELAY_MIN_MS,
        AEC_FIXED_DELAY_MAX_MS,
    )? {
        params.aec_fixed_delay_ms = v;
    }

    // Gate
    if let Some(v) = dict_get_bool(dict, "gate_enabled")? {
        params.gate_enabled = u8::from(v);
    }
    if let Some(v) = dict_get_u8_clamped(
        dict,
        "gate_mode",
        ranges::GATE_MODE_MIN as u8,
        ranges::GATE_MODE_MAX as u8,
    )? {
        params.gate_mode = v;
    }
    if let Some(v) = dict_get_bool(dict, "gate_auto_threshold")? {
        params.gate_auto_threshold = u8::from(v);
    }
    if let Some(v) = dict_get_f64_clamped(
        dict,
        "gate_threshold_db",
        ranges::GATE_THRESHOLD_MIN_DB,
        ranges::GATE_THRESHOLD_MAX_DB,
    )? {
        params.gate_threshold_db = v;
    }
    if let Some(v) = dict_get_f64_clamped(
        dict,
        "gate_range_db",
        ranges::GATE_RANGE_MIN_DB,
        ranges::GATE_RANGE_MAX_DB,
    )? {
        params.gate_range_db = v;
    }
    if let Some(v) = dict_get_f64_clamped(
        dict,
        "gate_attack_ms",
        ranges::GATE_ATTACK_MIN_MS,
        ranges::GATE_ATTACK_MAX_MS,
    )? {
        params.gate_attack_ms = v;
    }
    if let Some(v) = dict_get_f64_clamped(
        dict,
        "gate_release_ms",
        ranges::GATE_RELEASE_MIN_MS,
        ranges::GATE_RELEASE_MAX_MS,
    )? {
        params.gate_release_ms = v;
    }
    if let Some(v) = dict_get_f32_clamped(
        dict,
        "gate_vad_threshold",
        ranges::VAD_THRESHOLD_MIN as f32,
        ranges::VAD_THRESHOLD_MAX as f32,
    )? {
        params.gate_vad_threshold = v;
    }
    if let Some(v) = dict_get_f32_clamped(
        dict,
        "gate_vad_hold_ms",
        ranges::VAD_HOLD_MIN_MS as f32,
        ranges::VAD_HOLD_MAX_MS as f32,
    )? {
        params.gate_vad_hold_ms = v;
    }
    if let Some(v) = dict_get_f32_clamped(
        dict,
        "gate_vad_pre_gain",
        ranges::VAD_PRE_GAIN_MIN as f32,
        ranges::VAD_PRE_GAIN_MAX as f32,
    )? {
        params.gate_vad_pre_gain = v;
    }
    if let Some(v) = dict_get_f32_clamped(
        dict,
        "gate_margin_db",
        ranges::GATE_MARGIN_MIN_DB as f32,
        ranges::GATE_MARGIN_MAX_DB as f32,
    )? {
        params.gate_margin_db = v;
    }

    // Noise suppressor + Wave 1 DeepFilter opt-in flags
    if let Some(v) = dict_get_bool(dict, "suppressor_enabled")? {
        params.suppressor_enabled = u8::from(v);
    }
    if let Some(v) = dict_get_u8_clamped(dict, "suppressor_model", 0, SUPPRESSOR_MODEL_MAX)? {
        params.suppressor_model = v;
    }
    if let Some(v) = dict_get_bool(dict, "df_voice_hold_enabled")? {
        params.df_voice_hold_enabled = u8::from(v);
    }
    if let Some(v) = dict_get_bool(dict, "df_adaptive_ladder_enabled")? {
        params.df_adaptive_ladder_enabled = u8::from(v);
    }
    if let Some(v) = dict_get_f32_clamped(
        dict,
        "suppressor_strength",
        ranges::RNNOISE_STRENGTH_MIN as f32,
        ranges::RNNOISE_STRENGTH_MAX as f32,
    )? {
        params.suppressor_strength = v;
    }
    if let Some(v) = dict_get_f32_clamped(
        dict,
        "suppressor_attenuation_limit_db",
        ranges::DEEPFILTER_ATTENUATION_LIMIT_MIN_DB as f32,
        ranges::DEEPFILTER_ATTENUATION_LIMIT_MAX_DB as f32,
    )? {
        params.suppressor_attenuation_limit_db = v;
    }

    // VoiceGuard
    if let Some(v) = dict_get_bool(dict, "vg_click_ducking_enabled")? {
        params.vg_click_ducking_enabled = u8::from(v);
    }
    if let Some(v) = dict_get_bool(dict, "vg_pop_guard_enabled")? {
        params.vg_pop_guard_enabled = u8::from(v);
    }
    if let Some(v) = dict_get_bool(dict, "vg_speech_protection_enabled")? {
        params.vg_speech_protection_enabled = u8::from(v);
    }
    if let Some(v) = dict_get_f32_clamped(
        dict,
        "vg_click_max_attenuation_db",
        VG_CLICK_ATTEN_MIN_DB,
        VG_CLICK_ATTEN_MAX_DB,
    )? {
        params.vg_click_max_attenuation_db = v;
    }
    if let Some(v) = dict_get_f32_clamped(
        dict,
        "vg_pop_max_hpf_hz",
        VG_POP_HPF_MIN_HZ,
        VG_POP_HPF_MAX_HZ,
    )? {
        params.vg_pop_max_hpf_hz = v;
    }
    if let Some(v) = dict_get_f32_clamped(
        dict,
        "vg_max_speech_attenuation_db",
        VG_SPEECH_ATTEN_MIN_DB,
        VG_SPEECH_ATTEN_MAX_DB,
    )? {
        params.vg_max_speech_attenuation_db = v;
    }

    // De-esser
    if let Some(v) = dict_get_bool(dict, "deesser_enabled")? {
        params.deesser_enabled = u8::from(v);
    }
    if let Some(v) = dict_get_bool(dict, "deesser_auto_enabled")? {
        params.deesser_auto_enabled = u8::from(v);
    }
    if let Some(v) = dict_get_f64_clamped(
        dict,
        "deesser_auto_amount",
        ranges::DEESSER_AUTO_AMOUNT_MIN,
        ranges::DEESSER_AUTO_AMOUNT_MAX,
    )? {
        params.deesser_auto_amount = v;
    }
    if let Some(v) = dict_get_f64_clamped(
        dict,
        "deesser_low_cut_hz",
        ranges::DEESSER_LOW_CUT_MIN_HZ,
        ranges::DEESSER_LOW_CUT_MAX_HZ,
    )? {
        params.deesser_low_cut_hz = v;
    }
    if let Some(v) = dict_get_f64_clamped(
        dict,
        "deesser_high_cut_hz",
        ranges::DEESSER_HIGH_CUT_MIN_HZ,
        ranges::DEESSER_HIGH_CUT_MAX_HZ,
    )? {
        params.deesser_high_cut_hz = v;
    }
    if let Some(v) = dict_get_f64_clamped(
        dict,
        "deesser_threshold_db",
        ranges::DEESSER_THRESHOLD_MIN_DB,
        ranges::DEESSER_THRESHOLD_MAX_DB,
    )? {
        params.deesser_threshold_db = v;
    }
    if let Some(v) = dict_get_f64_clamped(
        dict,
        "deesser_ratio",
        ranges::DEESSER_RATIO_MIN,
        ranges::DEESSER_RATIO_MAX,
    )? {
        params.deesser_ratio = v;
    }
    if let Some(v) = dict_get_f64_clamped(
        dict,
        "deesser_attack_ms",
        ranges::DEESSER_ATTACK_MIN_MS,
        ranges::DEESSER_ATTACK_MAX_MS,
    )? {
        params.deesser_attack_ms = v;
    }
    if let Some(v) = dict_get_f64_clamped(
        dict,
        "deesser_release_ms",
        ranges::DEESSER_RELEASE_MIN_MS,
        ranges::DEESSER_RELEASE_MAX_MS,
    )? {
        params.deesser_release_ms = v;
    }
    if let Some(v) = dict_get_f64_clamped(
        dict,
        "deesser_max_reduction_db",
        ranges::DEESSER_MAX_REDUCTION_MIN_DB,
        ranges::DEESSER_MAX_REDUCTION_MAX_DB,
    )? {
        params.deesser_max_reduction_db = v;
    }

    // EQ
    if let Some(v) = dict_get_bool(dict, "eq_enabled")? {
        params.eq_enabled = u8::from(v);
    }
    update_eq_array_from_any(&mut params.eq_correction, "eq_correction", dict)?;
    update_eq_array_from_any(&mut params.eq_tone, "eq_tone", dict)?;

    // Compressor
    if let Some(v) = dict_get_bool(dict, "comp_enabled")? {
        params.comp_enabled = u8::from(v);
    }
    if let Some(v) = dict_get_bool(dict, "comp_adaptive_release")? {
        params.comp_adaptive_release = u8::from(v);
    }
    if let Some(v) = dict_get_bool(dict, "comp_auto_makeup_enabled")? {
        params.comp_auto_makeup_enabled = u8::from(v);
    }
    if let Some(v) = dict_get_bool(dict, "comp_sidechain_highpass_enabled")? {
        params.comp_sidechain_highpass_enabled = u8::from(v);
    }
    if let Some(v) = dict_get_f64_clamped(
        dict,
        "comp_threshold_db",
        ranges::COMPRESSOR_THRESHOLD_MIN_DB,
        ranges::COMPRESSOR_THRESHOLD_MAX_DB,
    )? {
        params.comp_threshold_db = v;
    }
    if let Some(v) = dict_get_f64_clamped(
        dict,
        "comp_ratio",
        ranges::COMPRESSOR_RATIO_MIN,
        ranges::COMPRESSOR_RATIO_MAX,
    )? {
        params.comp_ratio = v;
    }
    if let Some(v) = dict_get_f64_clamped(
        dict,
        "comp_attack_ms",
        ranges::COMPRESSOR_ATTACK_MIN_MS,
        ranges::COMPRESSOR_ATTACK_MAX_MS,
    )? {
        params.comp_attack_ms = v;
    }
    if let Some(v) = dict_get_f64_clamped(
        dict,
        "comp_base_release_ms",
        ranges::COMPRESSOR_BASE_RELEASE_MIN_MS,
        ranges::COMPRESSOR_BASE_RELEASE_MAX_MS,
    )? {
        params.comp_base_release_ms = v;
    }
    if let Some(v) = dict_get_f64_clamped(
        dict,
        "comp_makeup_gain_db",
        ranges::COMPRESSOR_MAKEUP_MIN_DB,
        ranges::COMPRESSOR_MAKEUP_MAX_DB,
    )? {
        params.comp_makeup_gain_db = v;
    }
    if let Some(v) = dict_get_f64_clamped(
        dict,
        "comp_target_lufs",
        ranges::COMPRESSOR_TARGET_LUFS_MIN,
        ranges::COMPRESSOR_TARGET_LUFS_MAX,
    )? {
        params.comp_target_lufs = v;
    }
    if let Some(v) = dict_get_f64_clamped(dict, "comp_noise_reference_reliability", 0.0, 1.0)? {
        params.comp_noise_reference_reliability = v;
    }

    // Warmth
    if let Some(v) = dict_get_bool(dict, "warmth_enabled")? {
        params.warmth_enabled = u8::from(v);
    }
    if let Some(v) = dict_get_f64_clamped(
        dict,
        "warmth_drive_db",
        ranges::WARMTH_DRIVE_MIN_DB,
        ranges::WARMTH_DRIVE_MAX_DB,
    )? {
        params.warmth_drive_db = v;
    }
    if let Some(v) = dict_get_f64_clamped(
        dict,
        "warmth_character",
        ranges::WARMTH_CHARACTER_MIN,
        ranges::WARMTH_CHARACTER_MAX,
    )? {
        params.warmth_character = v;
    }
    if let Some(v) = dict_get_f64_clamped(
        dict,
        "warmth_mix",
        ranges::WARMTH_MIX_MIN,
        ranges::WARMTH_MIX_MAX,
    )? {
        params.warmth_mix = v;
    }

    // Limiter
    if let Some(v) = dict_get_bool(dict, "limiter_enabled")? {
        params.limiter_enabled = u8::from(v);
    }
    if let Some(v) = dict_get_bool(dict, "limiter_careful_output_enabled")? {
        params.limiter_careful_output_enabled = u8::from(v);
    }
    if let Some(v) = dict_get_f64_clamped(
        dict,
        "limiter_ceiling_db",
        ranges::LIMITER_CEILING_MIN_DB,
        ranges::LIMITER_CEILING_MAX_DB,
    )? {
        params.limiter_ceiling_db = v;
    }
    if let Some(v) = dict_get_f64_clamped(
        dict,
        "limiter_release_ms",
        ranges::LIMITER_RELEASE_MIN_MS,
        ranges::LIMITER_RELEASE_MAX_MS,
    )? {
        params.limiter_release_ms = v;
    }

    // Reset epoch
    if let Some(v) = dict_get_u64(dict, "reset_epoch")? {
        params.reset_epoch = v;
    }

    Ok(())
}

fn params_to_dict<'py>(py: Python<'py>, params: &ApoParams) -> PyResult<Bound<'py, PyDict>> {
    let dict = PyDict::new(py);
    dict.set_item("bypass", params.bypass != 0)?;
    dict.set_item("raw_monitor", params.raw_monitor != 0)?;
    dict.set_item("output_muted", params.output_muted != 0)?;
    dict.set_item("input_channel_mode", params.input_channel_mode)?;
    dict.set_item("input_cleanup_mode", params.input_cleanup_mode)?;

    dict.set_item("aec_enabled", params.aec_enabled != 0)?;
    dict.set_item("aec_suppression_mode", params.aec_suppression_mode)?;
    dict.set_item("aec_fixed_delay_ms", params.aec_fixed_delay_ms)?;

    dict.set_item("gate_enabled", params.gate_enabled != 0)?;
    dict.set_item("gate_mode", params.gate_mode)?;
    dict.set_item("gate_auto_threshold", params.gate_auto_threshold != 0)?;
    dict.set_item("gate_threshold_db", params.gate_threshold_db)?;
    dict.set_item("gate_range_db", params.gate_range_db)?;
    dict.set_item("gate_attack_ms", params.gate_attack_ms)?;
    dict.set_item("gate_release_ms", params.gate_release_ms)?;
    dict.set_item("gate_vad_threshold", params.gate_vad_threshold)?;
    dict.set_item("gate_vad_hold_ms", params.gate_vad_hold_ms)?;
    dict.set_item("gate_vad_pre_gain", params.gate_vad_pre_gain)?;
    dict.set_item("gate_margin_db", params.gate_margin_db)?;

    dict.set_item("suppressor_enabled", params.suppressor_enabled != 0)?;
    dict.set_item("suppressor_model", params.suppressor_model)?;
    dict.set_item("df_voice_hold_enabled", params.df_voice_hold_enabled != 0)?;
    dict.set_item(
        "df_adaptive_ladder_enabled",
        params.df_adaptive_ladder_enabled != 0,
    )?;
    dict.set_item("suppressor_strength", params.suppressor_strength)?;
    dict.set_item(
        "suppressor_attenuation_limit_db",
        params.suppressor_attenuation_limit_db,
    )?;

    dict.set_item(
        "vg_click_ducking_enabled",
        params.vg_click_ducking_enabled != 0,
    )?;
    dict.set_item("vg_pop_guard_enabled", params.vg_pop_guard_enabled != 0)?;
    dict.set_item(
        "vg_speech_protection_enabled",
        params.vg_speech_protection_enabled != 0,
    )?;
    dict.set_item(
        "vg_click_max_attenuation_db",
        params.vg_click_max_attenuation_db,
    )?;
    dict.set_item("vg_pop_max_hpf_hz", params.vg_pop_max_hpf_hz)?;
    dict.set_item(
        "vg_max_speech_attenuation_db",
        params.vg_max_speech_attenuation_db,
    )?;

    dict.set_item("deesser_enabled", params.deesser_enabled != 0)?;
    dict.set_item("deesser_auto_enabled", params.deesser_auto_enabled != 0)?;
    dict.set_item("deesser_auto_amount", params.deesser_auto_amount)?;
    dict.set_item("deesser_low_cut_hz", params.deesser_low_cut_hz)?;
    dict.set_item("deesser_high_cut_hz", params.deesser_high_cut_hz)?;
    dict.set_item("deesser_threshold_db", params.deesser_threshold_db)?;
    dict.set_item("deesser_ratio", params.deesser_ratio)?;
    dict.set_item("deesser_attack_ms", params.deesser_attack_ms)?;
    dict.set_item("deesser_release_ms", params.deesser_release_ms)?;
    dict.set_item("deesser_max_reduction_db", params.deesser_max_reduction_db)?;

    dict.set_item("eq_enabled", params.eq_enabled != 0)?;
    let correction_list = PyList::empty(py);
    for band in &params.eq_correction {
        correction_list.append(eq_band_to_dict(py, band)?)?;
    }
    dict.set_item("eq_correction", correction_list)?;
    let tone_list = PyList::empty(py);
    for band in &params.eq_tone {
        tone_list.append(eq_band_to_dict(py, band)?)?;
    }
    dict.set_item("eq_tone", tone_list)?;

    dict.set_item("comp_enabled", params.comp_enabled != 0)?;
    dict.set_item("comp_adaptive_release", params.comp_adaptive_release != 0)?;
    dict.set_item(
        "comp_auto_makeup_enabled",
        params.comp_auto_makeup_enabled != 0,
    )?;
    dict.set_item(
        "comp_sidechain_highpass_enabled",
        params.comp_sidechain_highpass_enabled != 0,
    )?;
    dict.set_item("comp_threshold_db", params.comp_threshold_db)?;
    dict.set_item("comp_ratio", params.comp_ratio)?;
    dict.set_item("comp_attack_ms", params.comp_attack_ms)?;
    dict.set_item("comp_base_release_ms", params.comp_base_release_ms)?;
    dict.set_item("comp_makeup_gain_db", params.comp_makeup_gain_db)?;
    dict.set_item("comp_target_lufs", params.comp_target_lufs)?;
    dict.set_item(
        "comp_noise_reference_reliability",
        params.comp_noise_reference_reliability,
    )?;

    dict.set_item("warmth_enabled", params.warmth_enabled != 0)?;
    dict.set_item("warmth_drive_db", params.warmth_drive_db)?;
    dict.set_item("warmth_character", params.warmth_character)?;
    dict.set_item("warmth_mix", params.warmth_mix)?;

    dict.set_item("limiter_enabled", params.limiter_enabled != 0)?;
    dict.set_item(
        "limiter_careful_output_enabled",
        params.limiter_careful_output_enabled != 0,
    )?;
    dict.set_item("limiter_ceiling_db", params.limiter_ceiling_db)?;
    dict.set_item("limiter_release_ms", params.limiter_release_ms)?;

    dict.set_item("reset_epoch", params.reset_epoch)?;
    Ok(dict)
}

fn telemetry_to_dict<'py>(
    py: Python<'py>,
    telemetry: &ApoTelemetry,
) -> PyResult<Bound<'py, PyDict>> {
    let alive = is_apo_alive(
        telemetry,
        current_tick_ms(),
        current_boot_id_hash(),
        APO_HEARTBEAT_TIMEOUT_MS,
    );
    let dict = PyDict::new(py);
    dict.set_item("alive", alive)?;
    dict.set_item("apo_status", telemetry.apo_status)?;
    dict.set_item("active_slot", telemetry.active_slot)?;
    dict.set_item("sample_rate", telemetry.sample_rate)?;
    dict.set_item("channels", telemetry.channels)?;
    dict.set_item("fault_count", telemetry.fault_count)?;
    dict.set_item("non_finite_count", telemetry.non_finite_count)?;
    dict.set_item("processed_blocks", telemetry.processed_blocks)?;
    dict.set_item("dsp_time_us", telemetry.dsp_time_us)?;
    dict.set_item("input_peak", telemetry.input_peak)?;
    dict.set_item("input_rms", telemetry.input_rms)?;
    dict.set_item("output_peak", telemetry.output_peak)?;
    dict.set_item("output_rms", telemetry.output_rms)?;
    dict.set_item("output_true_peak_db", telemetry.output_true_peak_db)?;
    dict.set_item("gate_gain", telemetry.gate_gain)?;
    dict.set_item("comp_gr_db", telemetry.comp_gr_db)?;
    dict.set_item("deesser_gr_db", telemetry.deesser_gr_db)?;
    dict.set_item("limiter_gr_db", telemetry.limiter_gr_db)?;
    dict.set_item("true_peak_gr_db", telemetry.true_peak_gr_db)?;
    dict.set_item(
        "eq_dynamic_gains_db",
        telemetry.eq_dynamic_gains_db.to_vec(),
    )?;
    dict.set_item("vad_probability", telemetry.vad_probability)?;
    dict.set_item("vad_available", telemetry.vad_available != 0)?;
    dict.set_item("suppressor_model_active", telemetry.suppressor_model_active)?;
    dict.set_item(
        "suppressor_backend_available",
        telemetry.suppressor_backend_available != 0,
    )?;
    dict.set_item("aec_active", telemetry.aec_active != 0)?;
    dict.set_item("aec_erle_db", telemetry.aec_erle_db)?;
    dict.set_item("aec_delay_ms", telemetry.aec_delay_ms)?;
    dict.set_item("aec_aux_underruns", telemetry.aec_aux_underruns)?;
    dict.set_item("df_voice_hold_restores", telemetry.df_voice_hold_restores)?;
    dict.set_item("df_adaptive_tier", telemetry.df_adaptive_tier)?;
    dict.set_item("df_adaptive_stepdowns", telemetry.df_adaptive_stepdowns)?;
    dict.set_item("vg_click_reduction_db", telemetry.vg_click_reduction_db)?;
    dict.set_item("vg_pop_hpf_hz", telemetry.vg_pop_hpf_hz)?;
    dict.set_item("vg_speech_blend_ratio", telemetry.vg_speech_blend_ratio)?;
    Ok(dict)
}

/// Lock-free Python bridge to the AudioForge APO shared-memory state mapping.
#[pyclass(name = "ApoStateBridge", frozen)]
pub struct ApoStateBridge {
    state: MappedApoState,
}

#[pymethods]
impl ApoStateBridge {
    #[new]
    #[pyo3(signature = (state_path = None, create_if_missing = true))]
    pub fn new(state_path: Option<String>, create_if_missing: bool) -> PyResult<Self> {
        crate::catch_panic(|| {
            let apply_programdata_sddl = state_path.is_none() && create_if_missing;
            let path = state_path
                .map(PathBuf::from)
                .unwrap_or_else(default_state_path);
            if !create_if_missing && !path.exists() {
                return Err(PyFileNotFoundError::new_err(format!(
                    "APO state file does not exist: {}",
                    path.display()
                )));
            }
            let state = if create_if_missing {
                MappedApoState::open_or_create(&path, apply_programdata_sddl)
            } else {
                MappedApoState::open_existing(&path)
            }
            .map_err(PyRuntimeError::new_err)?;
            Ok(Self { state })
        })
    }

    #[classmethod]
    pub fn new_in_memory(_cls: &Bound<'_, PyType>) -> PyResult<Self> {
        crate::catch_panic(|| {
            Ok(Self {
                state: MappedApoState::new_in_memory(),
            })
        })
    }

    pub fn is_alive(&self) -> PyResult<bool> {
        crate::catch_panic(|| {
            let Some(telemetry) = self.state.try_read_telemetry() else {
                return Ok(false);
            };
            Ok(is_apo_alive(
                &telemetry,
                current_tick_ms(),
                current_boot_id_hash(),
                APO_HEARTBEAT_TIMEOUT_MS,
            ))
        })
    }

    pub fn read_telemetry<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        crate::catch_panic(|| {
            let telemetry = self.state.try_read_telemetry().ok_or_else(|| {
                PyRuntimeError::new_err("APO telemetry seqlock was contended; retry read")
            })?;
            telemetry_to_dict(py, &telemetry)
        })
    }

    pub fn read_params<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        crate::catch_panic(|| {
            let params = self.state.try_read_params().ok_or_else(|| {
                PyRuntimeError::new_err("APO params seqlock was contended; retry read")
            })?;
            params_to_dict(py, &params)
        })
    }

    pub fn write_params(&self, params_dict: &Bound<'_, PyDict>) -> PyResult<()> {
        crate::catch_panic(|| {
            self.state.update_params(|params| {
                let mut candidate = *params;
                apply_params_dict(&mut candidate, params_dict)?;
                *params = candidate;
                Ok(())
            })
        })
    }

    pub fn toggle_output_muted(&self) -> PyResult<bool> {
        crate::catch_panic(|| {
            self.state
                .toggle_output_muted()
                .ok_or_else(|| PyRuntimeError::new_err("Failed to toggle APO output mute"))
        })
    }

    pub fn set_output_muted(&self, muted: bool) -> PyResult<()> {
        crate::catch_panic(|| {
            self.state.update_params(|params| {
                params.output_muted = u8::from(muted);
            });
            Ok(())
        })
    }

    pub fn set_bypass(&self, bypass: bool) -> PyResult<()> {
        crate::catch_panic(|| {
            self.state.update_params(|params| {
                params.bypass = u8::from(bypass);
            });
            Ok(())
        })
    }

    pub fn reset_fault_latch(&self) -> PyResult<u64> {
        crate::catch_panic(|| {
            let next_epoch = self.state.update_params(|params| {
                params.reset_epoch = params.reset_epoch.wrapping_add(1);
                params.reset_epoch
            });
            Ok(next_epoch)
        })
    }

    pub fn state_path(&self) -> PyResult<Option<String>> {
        crate::catch_panic(|| {
            Ok(self
                .state
                .path()
                .map(|path| path.to_string_lossy().into_owned()))
        })
    }
}

fn clamp_capture_duration_secs(duration_secs: f32) -> Result<f32, String> {
    if !duration_secs.is_finite() {
        return Err("duration_secs must be finite".to_string());
    }
    Ok(duration_secs.clamp(CAPTURE_MIN_DURATION_SECS, CAPTURE_MAX_DURATION_SECS))
}

fn resolve_input_device(device_name: Option<&str>) -> Result<cpal::Device, String> {
    let host = cpal::default_host();
    let requested = device_name.map(str::trim).filter(|name| !name.is_empty());
    if let Some(needle) = requested {
        let needle_lower = needle.to_ascii_lowercase();
        let devices: Vec<_> = host
            .input_devices()
            .map_err(|e| format!("failed to enumerate input devices: {e}"))?
            .collect();
        let mut partial_match = None;
        for device in devices {
            let Ok(name) = crate::audio::device::device_name(&device) else {
                continue;
            };
            let lower = name.to_ascii_lowercase();
            if lower == needle_lower {
                return Ok(device);
            }
            if partial_match.is_none() && lower.contains(&needle_lower) {
                partial_match = Some(device);
            }
        }
        return partial_match.ok_or_else(|| format!("no input audio device matched '{needle}'"));
    }
    host.default_input_device()
        .ok_or_else(|| "no default input audio device available".to_string())
}

fn append_downmixed_mono<T>(data: &[T], channels: usize, cap: usize, out: &mut Vec<f32>)
where
    T: Copy,
    f32: FromSample<T>,
{
    if channels == 0 || out.len() >= cap {
        return;
    }
    let inv_channels = 1.0_f32 / channels as f32;
    for frame in data.chunks_exact(channels) {
        if out.len() >= cap {
            break;
        }
        let mut sum = 0.0_f32;
        for &sample in frame {
            let s = f32::from_sample_(sample);
            if s.is_finite() {
                sum += s;
            }
        }
        out.push((sum * inv_channels).clamp(-1.0, 1.0));
    }
}

fn capture_input_samples_blocking(
    device_name: Option<&str>,
    duration_secs: f32,
) -> PyResult<(Vec<f32>, u32)> {
    let device = resolve_input_device(device_name).map_err(PyRuntimeError::new_err)?;
    let supported_config = device
        .default_input_config()
        .map_err(|e| PyRuntimeError::new_err(format!("default_input_config failed: {e}")))?;
    let sample_rate = supported_config.sample_rate();
    let channels = usize::from(supported_config.channels());
    if sample_rate == 0 || channels == 0 {
        return Err(PyRuntimeError::new_err(format!(
            "input device reported invalid format ({channels} channels at {sample_rate} Hz)"
        )));
    }
    let sample_format = supported_config.sample_format();
    let stream_config: cpal::StreamConfig = supported_config.into();

    let max_samples = (sample_rate as usize).saturating_mul(CAPTURE_MAX_BUFFER_SECS);
    let target_samples = ((f64::from(sample_rate) * f64::from(duration_secs)).round() as usize)
        .min(max_samples)
        .max(1);
    let samples = Arc::new(Mutex::new(Vec::<f32>::with_capacity(target_samples)));
    let stream_error = Arc::new(Mutex::new(None::<String>));

    let err_slot = Arc::clone(&stream_error);
    let on_error = move |err: cpal::Error| {
        if let Ok(mut slot) = err_slot.try_lock() {
            if slot.is_none() {
                *slot = Some(err.to_string());
            }
        }
    };

    let buf_cb = Arc::clone(&samples);
    let stream = match sample_format {
        SampleFormat::F32 => device.build_input_stream(
            stream_config,
            move |data: &[f32], _: &cpal::InputCallbackInfo| {
                if let Ok(mut buf) = buf_cb.try_lock() {
                    append_downmixed_mono(data, channels, target_samples, &mut buf);
                }
            },
            on_error,
            None,
        ),
        SampleFormat::I16 => device.build_input_stream(
            stream_config,
            move |data: &[i16], _: &cpal::InputCallbackInfo| {
                if let Ok(mut buf) = buf_cb.try_lock() {
                    append_downmixed_mono(data, channels, target_samples, &mut buf);
                }
            },
            on_error,
            None,
        ),
        SampleFormat::U16 => device.build_input_stream(
            stream_config,
            move |data: &[u16], _: &cpal::InputCallbackInfo| {
                if let Ok(mut buf) = buf_cb.try_lock() {
                    append_downmixed_mono(data, channels, target_samples, &mut buf);
                }
            },
            on_error,
            None,
        ),
        other => {
            return Err(PyRuntimeError::new_err(format!(
                "unsupported input sample format for APO capture self-test: {other}"
            )));
        }
    }
    .map_err(|e| PyRuntimeError::new_err(format!("failed to open input capture stream: {e}")))?;

    stream.play().map_err(|e| {
        PyRuntimeError::new_err(format!("failed to start input capture stream: {e}"))
    })?;

    let deadline = Instant::now()
        + Duration::from_secs_f64(f64::from(duration_secs) + CAPTURE_DEADLINE_SLACK_SECS);
    while Instant::now() < deadline {
        let len = samples.lock().map(|b| b.len()).unwrap_or(0);
        if len >= target_samples {
            break;
        }
        std::thread::sleep(CAPTURE_POLL_INTERVAL);
    }
    drop(stream);

    let captured = {
        let mut guard = samples.lock().unwrap_or_else(|e| e.into_inner());
        std::mem::take(&mut *guard)
    };
    if captured.is_empty() {
        if let Some(err) = stream_error.lock().ok().and_then(|mut s| s.take()) {
            return Err(PyRuntimeError::new_err(format!(
                "input capture stream failed before delivering samples: {err}"
            )));
        }
    }
    Ok((captured, sample_rate))
}

/// Capture shared-mode mono input samples from an endpoint (or default mic).
///
/// Opening a shared-mode capture stream prompts Windows `audiodg.exe` to load
/// and run the Direct APO on that endpoint even while the Virtual Cable
/// processor is stopped.
#[pyfunction]
#[pyo3(signature = (device_name = None, duration_secs = 2.0))]
pub fn capture_input_samples(
    py: Python<'_>,
    device_name: Option<String>,
    duration_secs: f32,
) -> PyResult<(Vec<f32>, u32)> {
    crate::catch_panic(|| {
        let clamped_secs =
            clamp_capture_duration_secs(duration_secs).map_err(PyValueError::new_err)?;
        py.detach(|| capture_input_samples_blocking(device_name.as_deref(), clamped_secs))
    })
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<ApoStateBridge>()?;
    m.add_function(wrap_pyfunction!(capture_input_samples, m)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use audioforge_apo_ipc::abi::{APO_SLOT_EFX, APO_STATUS_ACTIVE};

    fn in_memory_bridge() -> ApoStateBridge {
        ApoStateBridge {
            state: MappedApoState::new_in_memory(),
        }
    }

    #[test]
    fn in_memory_params_and_telemetry_round_trip() {
        Python::initialize();
        Python::attach(|py| {
            let bridge = in_memory_bridge();
            assert_eq!(bridge.state_path().unwrap(), None);
            assert!(!bridge.is_alive().unwrap());

            let initial = bridge.read_params(py).unwrap();
            assert!(!initial
                .get_item("aec_enabled")
                .unwrap()
                .unwrap()
                .extract::<bool>()
                .unwrap());
            assert!(!initial
                .get_item("df_voice_hold_enabled")
                .unwrap()
                .unwrap()
                .extract::<bool>()
                .unwrap());
            assert!(!initial
                .get_item("df_adaptive_ladder_enabled")
                .unwrap()
                .unwrap()
                .extract::<bool>()
                .unwrap());
            assert!(!initial
                .get_item("vg_click_ducking_enabled")
                .unwrap()
                .unwrap()
                .extract::<bool>()
                .unwrap());
            assert!(!initial
                .get_item("vg_pop_guard_enabled")
                .unwrap()
                .unwrap()
                .extract::<bool>()
                .unwrap());
            assert!(!initial
                .get_item("vg_speech_protection_enabled")
                .unwrap()
                .unwrap()
                .extract::<bool>()
                .unwrap());

            let update = PyDict::new(py);
            update.set_item("aec_enabled", true).unwrap();
            update.set_item("aec_suppression_mode", 2_i64).unwrap();
            update.set_item("aec_fixed_delay_ms", 999.0_f32).unwrap();
            update.set_item("df_voice_hold_enabled", true).unwrap();
            update.set_item("df_adaptive_ladder_enabled", true).unwrap();
            update.set_item("vg_click_ducking_enabled", true).unwrap();
            update
                .set_item("vg_click_max_attenuation_db", 42.0_f32)
                .unwrap();
            update.set_item("vg_pop_guard_enabled", true).unwrap();
            update.set_item("vg_pop_max_hpf_hz", 30.0_f32).unwrap();
            update
                .set_item("vg_speech_protection_enabled", true)
                .unwrap();
            update
                .set_item("vg_max_speech_attenuation_db", 1.0_f32)
                .unwrap();
            update.set_item("suppressor_strength", 2.0_f32).unwrap();
            bridge.write_params(&update).unwrap();

            let updated = bridge.read_params(py).unwrap();
            assert!(updated
                .get_item("aec_enabled")
                .unwrap()
                .unwrap()
                .extract::<bool>()
                .unwrap());
            assert_eq!(
                updated
                    .get_item("aec_suppression_mode")
                    .unwrap()
                    .unwrap()
                    .extract::<u8>()
                    .unwrap(),
                2
            );
            assert_eq!(
                updated
                    .get_item("aec_fixed_delay_ms")
                    .unwrap()
                    .unwrap()
                    .extract::<f32>()
                    .unwrap(),
                AEC_FIXED_DELAY_MAX_MS
            );
            assert_eq!(
                updated
                    .get_item("vg_click_max_attenuation_db")
                    .unwrap()
                    .unwrap()
                    .extract::<f32>()
                    .unwrap(),
                VG_CLICK_ATTEN_MAX_DB
            );
            assert_eq!(
                updated
                    .get_item("vg_pop_max_hpf_hz")
                    .unwrap()
                    .unwrap()
                    .extract::<f32>()
                    .unwrap(),
                VG_POP_HPF_MIN_HZ
            );
            assert_eq!(
                updated
                    .get_item("vg_max_speech_attenuation_db")
                    .unwrap()
                    .unwrap()
                    .extract::<f32>()
                    .unwrap(),
                VG_SPEECH_ATTEN_MIN_DB
            );
            assert_eq!(
                updated
                    .get_item("suppressor_strength")
                    .unwrap()
                    .unwrap()
                    .extract::<f32>()
                    .unwrap(),
                ranges::RNNOISE_STRENGTH_MAX as f32
            );

            // Non-finite numeric inputs are rejected cleanly.
            let bad = PyDict::new(py);
            bad.set_item("aec_fixed_delay_ms", f32::NAN).unwrap();
            assert!(bridge.write_params(&bad).is_err());

            // Telemetry round-trip including liveness & v1.30 fields.
            let mut telemetry = ApoTelemetry {
                apo_heartbeat_ms: current_tick_ms(),
                boot_id_hash: current_boot_id_hash(),
                apo_status: APO_STATUS_ACTIVE,
                active_slot: APO_SLOT_EFX,
                sample_rate: 48_000,
                channels: 1,
                fault_count: 2,
                aec_active: 1,
                aec_erle_db: 14.5,
                aec_delay_ms: 22.0,
                aec_aux_underruns: 3,
                df_voice_hold_restores: 7,
                df_adaptive_tier: 1,
                df_adaptive_stepdowns: 4,
                vg_click_reduction_db: 5.5,
                vg_pop_hpf_hz: 135.0,
                vg_speech_blend_ratio: 0.25,
                ..ApoTelemetry::default()
            };
            bridge.state.write_telemetry(&telemetry);

            assert!(bridge.is_alive().unwrap());
            let read = bridge.read_telemetry(py).unwrap();
            assert!(read
                .get_item("alive")
                .unwrap()
                .unwrap()
                .extract::<bool>()
                .unwrap());
            assert!(read
                .get_item("aec_active")
                .unwrap()
                .unwrap()
                .extract::<bool>()
                .unwrap());
            assert_eq!(
                read.get_item("aec_erle_db")
                    .unwrap()
                    .unwrap()
                    .extract::<f32>()
                    .unwrap(),
                14.5
            );
            assert_eq!(
                read.get_item("aec_aux_underruns")
                    .unwrap()
                    .unwrap()
                    .extract::<u64>()
                    .unwrap(),
                3
            );
            assert_eq!(
                read.get_item("df_voice_hold_restores")
                    .unwrap()
                    .unwrap()
                    .extract::<u64>()
                    .unwrap(),
                7
            );
            assert_eq!(
                read.get_item("df_adaptive_tier")
                    .unwrap()
                    .unwrap()
                    .extract::<u8>()
                    .unwrap(),
                1
            );
            assert_eq!(
                read.get_item("df_adaptive_stepdowns")
                    .unwrap()
                    .unwrap()
                    .extract::<u64>()
                    .unwrap(),
                4
            );
            assert_eq!(
                read.get_item("vg_pop_hpf_hz")
                    .unwrap()
                    .unwrap()
                    .extract::<f32>()
                    .unwrap(),
                135.0
            );
            assert_eq!(
                read.get_item("vg_speech_blend_ratio")
                    .unwrap()
                    .unwrap()
                    .extract::<f32>()
                    .unwrap(),
                0.25
            );

            // Prior boot epoch well outside BOOT_EPOCH_TOLERANCE_MS (accounting for
            // Windows 15.6 ms GetTickCount64 quantization) reports not alive.
            telemetry.boot_id_hash = telemetry
                .boot_id_hash
                .wrapping_add(audioforge_apo_ipc::BOOT_EPOCH_TOLERANCE_MS + 1_000);
            bridge.state.write_telemetry(&telemetry);
            assert!(!bridge.is_alive().unwrap());
        });
    }

    #[test]
    fn fault_latch_reset_and_mute_bypass_controls() {
        Python::initialize();
        Python::attach(|py| {
            let bridge = in_memory_bridge();
            assert_eq!(bridge.reset_fault_latch().unwrap(), 1);
            assert_eq!(bridge.reset_fault_latch().unwrap(), 2);
            let params = bridge.read_params(py).unwrap();
            assert_eq!(
                params
                    .get_item("reset_epoch")
                    .unwrap()
                    .unwrap()
                    .extract::<u64>()
                    .unwrap(),
                2
            );

            assert!(bridge.toggle_output_muted().unwrap());
            assert!(!bridge.toggle_output_muted().unwrap());
            bridge.set_output_muted(true).unwrap();
            bridge.set_bypass(true).unwrap();
            let params = bridge.read_params(py).unwrap();
            assert!(params
                .get_item("output_muted")
                .unwrap()
                .unwrap()
                .extract::<bool>()
                .unwrap());
            assert!(params
                .get_item("bypass")
                .unwrap()
                .unwrap()
                .extract::<bool>()
                .unwrap());
        });
    }

    #[test]
    fn missing_state_file_without_create_errors() {
        let missing = std::env::temp_dir()
            .join("audioforge_apo_bridge_nonexistent_test_state.bin")
            .to_string_lossy()
            .into_owned();
        let _ = std::fs::remove_file(&missing);
        assert!(ApoStateBridge::new(Some(missing), false).is_err());
    }

    #[test]
    fn capture_duration_validation_and_mono_downmix() {
        assert!(clamp_capture_duration_secs(f32::NAN).is_err());
        assert!(clamp_capture_duration_secs(f32::INFINITY).is_err());
        assert_eq!(
            clamp_capture_duration_secs(0.01).unwrap(),
            CAPTURE_MIN_DURATION_SECS
        );
        assert_eq!(
            clamp_capture_duration_secs(9.0).unwrap(),
            CAPTURE_MAX_DURATION_SECS
        );
        assert_eq!(clamp_capture_duration_secs(2.0).unwrap(), 2.0);

        let mut out = Vec::with_capacity(2);
        append_downmixed_mono(&[0.5_f32, -0.5, f32::NAN, 0.8, 0.25, 0.25], 2, 2, &mut out);
        assert_eq!(out.len(), 2);
        assert!((out[0] - 0.0).abs() < 1e-6);
        assert!((out[1] - 0.4).abs() < 1e-6);

        let mut out_i16 = Vec::with_capacity(2);
        append_downmixed_mono(&[i16::MAX, i16::MAX], 2, 2, &mut out_i16);
        assert_eq!(out_i16.len(), 1);
        assert!(out_i16[0] > 0.99);

        let mut out_u16 = Vec::with_capacity(1);
        append_downmixed_mono(&[0_u16, 0_u16], 2, 1, &mut out_u16);
        assert_eq!(out_u16.len(), 1);
        assert!(out_u16[0] <= -0.99);
    }
}
