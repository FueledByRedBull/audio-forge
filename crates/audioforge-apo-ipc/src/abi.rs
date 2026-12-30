//! Fixed `#[repr(C)]` shared-memory ABI v1 for `%ProgramData%\AudioForge\state.bin`.
//!
//! All payload reads and writes use word-wise `AtomicU64` operations guarded by
//! `AtomicU64` seqlock counters (`params_seq`, `telemetry_seq`). This avoids
//! data-race UB across threads and processes, requires zero heap allocation,
//! and keeps `audiodg.exe` realtime reads and telemetry writes wait-free.

use core::cell::UnsafeCell;
use core::mem::{align_of, offset_of, size_of, MaybeUninit};
use core::ptr;
use core::sync::atomic::{fence, AtomicU64, Ordering};
use std::thread;
use std::time::{Duration, Instant};

/// Magic bytes identifying an initialized AudioForge APO shared-memory state file.
pub const STATE_MAGIC: [u8; 4] = *b"AFAP";

/// Current shared-memory ABI version.
pub const STATE_ABI_VERSION: u32 = 1;

/// AudioForge APO major version matching the shipped product version.
pub const APO_VERSION_MAJOR: u32 = 1;

/// AudioForge APO minor version matching the shipped product version.
pub const APO_VERSION_MINOR: u32 = 30;

/// Number of parametric EQ bands in both the correction and tone layers.
pub const EQ_BANDS: usize = 10;

/// Windows SDDL for `state.bin`: SYSTEM/Admins full control and LOCAL SERVICE / Interactive Users R/W.
pub const STATE_SDDL: &str = "D:(A;;GA;;;SY)(A;;GA;;;BA)(A;;GRGW;;;LS)(A;;GRGW;;;IU)";

/// Windows SDDL for `%ProgramData%\AudioForge`: SYSTEM/Admins full control and
/// LOCAL SERVICE / Interactive Users read+traverse only (no directory write/create/delete).
pub const STATE_DIR_SDDL: &str = "D:(A;;GA;;;SY)(A;;GA;;;BA)(A;;GRGX;;;LS)(A;;GRGX;;;IU)";

/// Maximum permitted age of `telemetry.apo_heartbeat_ms` before the APO is treated as inactive.
pub const APO_HEARTBEAT_TIMEOUT_MS: u64 = 2_000;

/// Maximum retry iterations for a lock-free seqlock reader.
pub const MAX_SEQLOCK_READ_RETRIES: usize = 4;

/// Maximum fast spin/CAS retries before yielding/sleeping in multi-writer `params` acquisition.
const MAX_PARAM_WRITER_CAS_RETRIES: usize = 64;

/// Number of `thread::yield_now()` calls before escalating to bounded sleep.
const MAX_PARAM_WRITER_YIELDS: u32 = 8;

/// Maximum time to wait for an odd `params_seq` before treating a prior writer as crashed.
const MAX_PARAM_WRITER_STALE_WAIT: Duration = Duration::from_millis(100);

/// APO slot identifiers reported in [`ApoTelemetry::active_slot`].
pub const APO_SLOT_NONE: u32 = 0;
pub const APO_SLOT_EFX: u32 = 1;
pub const APO_SLOT_SFX: u32 = 2;
pub const APO_SLOT_MFX: u32 = 3;

/// APO status identifiers reported in [`ApoTelemetry::apo_status`].
pub const APO_STATUS_UNLOADED: u32 = 0;
pub const APO_STATUS_ACTIVE: u32 = 1;
pub const APO_STATUS_BYPASS: u32 = 2;
pub const APO_STATUS_FAULT_PASSTHROUGH: u32 = 3;

/// Factory EQ band center frequencies matching `rust-core/src/config_ranges.rs`.
const EQ_DEFAULT_FREQUENCIES: [f64; EQ_BANDS] = [
    80.0, 160.0, 320.0, 640.0, 1280.0, 2500.0, 5000.0, 8000.0, 12000.0, 16000.0,
];

/// Factory `EqFilterType` wire values: 0 = LowShelf, 1 = Bell, 2 = HighShelf.
const EQ_DEFAULT_FILTER_TYPES: [u8; EQ_BANDS] = [0, 1, 1, 1, 1, 1, 1, 1, 1, 2];

/// Single parametric / dynamic EQ band configuration inside [`ApoParams`].
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ApoEqBand {
    pub frequency_hz: f64,
    pub gain_db: f64,
    pub q: f64,
    pub dynamic_threshold_db: f64,
    pub dynamic_range_db: f64,
    pub dynamic_attack_ms: f64,
    pub dynamic_release_ms: f64,
    /// `EqFilterType` wire value (`0..=5`).
    pub filter_type: u8,
    /// Pass-filter slope in dB/octave (`12`, `24`, `36`, `48`).
    pub slope_db_per_octave: u8,
    /// `0` = disabled, `1` = enabled.
    pub enabled: u8,
    /// `0` = static band, `1` = dynamic band enabled.
    pub dynamic_enabled: u8,
    pub _pad: [u8; 4],
}

impl Default for ApoEqBand {
    fn default() -> Self {
        Self {
            frequency_hz: 1000.0,
            gain_db: 0.0,
            q: 1.41,
            dynamic_threshold_db: -24.0,
            dynamic_range_db: 0.0,
            dynamic_attack_ms: 15.0,
            dynamic_release_ms: 120.0,
            filter_type: 1,
            slope_db_per_octave: 12,
            enabled: 1,
            dynamic_enabled: 0,
            _pad: [0; 4],
        }
    }
}

/// Build the default 10-band EQ array with factory frequencies and filter types.
pub fn default_eq_bands() -> [ApoEqBand; EQ_BANDS] {
    let mut bands = [ApoEqBand::default(); EQ_BANDS];
    let mut i = 0;
    while i < EQ_BANDS {
        bands[i].frequency_hz = EQ_DEFAULT_FREQUENCIES[i];
        bands[i].filter_type = EQ_DEFAULT_FILTER_TYPES[i];
        i += 1;
    }
    bands
}

/// Complete DSP control snapshot written by the UI / tray host and read by `audioforge_apo.dll`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ApoParams {
    // Global modes (matches ModeShared / InputShared / OutputShared)
    pub bypass: u8,
    pub raw_monitor: u8,
    pub output_muted: u8,
    pub input_channel_mode: u8,
    /// `0` = Off, `1` = Gentle, `2` = Strong.
    pub input_cleanup_mode: u8,
    pub _pad0: [u8; 3],

    // AEC3 (new in v1.30)
    pub aec_enabled: u8,
    /// `0` = conservative, `1` = moderate, `2` = aggressive.
    pub aec_suppression_mode: u8,
    pub _pad_aec: [u8; 6],
    /// `0.0` enables automatic delay estimation.
    pub aec_fixed_delay_ms: f32,
    pub _pad_aec2: u32,

    // Gate (matches GateControlState)
    pub gate_enabled: u8,
    /// `0` = ThresholdOnly, `1` = VadAssisted, `2` = VadOnly.
    pub gate_mode: u8,
    pub gate_auto_threshold: u8,
    pub _pad1: [u8; 5],
    pub gate_threshold_db: f64,
    pub gate_range_db: f64,
    pub gate_attack_ms: f64,
    pub gate_release_ms: f64,
    pub gate_vad_threshold: f32,
    pub gate_vad_hold_ms: f32,
    pub gate_vad_pre_gain: f32,
    pub gate_margin_db: f32,

    // Noise suppressor (matches SuppressorControlState + Wave 1 DeepFilter opt-in flags)
    pub suppressor_enabled: u8,
    /// `0` = RNNoise, `1` = DeepFilterNetLL, `2` = DeepFilterNet.
    pub suppressor_model: u8,
    /// Wave 1 opt-in: DeepFilter voice-hold frame restoration (`0`/`1`).
    pub df_voice_hold_enabled: u8,
    /// Wave 1 opt-in: DeepFilter adaptive latency/complexity ladder (`0`/`1`).
    pub df_adaptive_ladder_enabled: u8,
    pub suppressor_strength: f32,
    pub suppressor_attenuation_limit_db: f32,
    pub _pad3: u32,

    // Wave 1 opt-in VoiceGuard transient & speech-preservation stage
    pub vg_click_ducking_enabled: u8,
    pub vg_pop_guard_enabled: u8,
    pub vg_speech_protection_enabled: u8,
    pub _pad_vg: u8,
    pub vg_click_max_attenuation_db: f32,
    pub vg_pop_max_hpf_hz: f32,
    pub vg_max_speech_attenuation_db: f32,

    // De-esser (matches DeesserControlState)
    pub deesser_enabled: u8,
    pub deesser_auto_enabled: u8,
    pub _pad4: [u8; 6],
    pub deesser_auto_amount: f64,
    pub deesser_low_cut_hz: f64,
    pub deesser_high_cut_hz: f64,
    pub deesser_threshold_db: f64,
    pub deesser_ratio: f64,
    pub deesser_attack_ms: f64,
    pub deesser_release_ms: f64,
    pub deesser_max_reduction_db: f64,

    // 10-band EQ (matches EqControlState: correction + tone layers)
    pub eq_enabled: u8,
    pub _pad5: [u8; 7],
    pub eq_correction: [ApoEqBand; EQ_BANDS],
    pub eq_tone: [ApoEqBand; EQ_BANDS],

    // Compressor (matches CompressorControlState)
    pub comp_enabled: u8,
    pub comp_adaptive_release: u8,
    pub comp_auto_makeup_enabled: u8,
    pub comp_sidechain_highpass_enabled: u8,
    pub _pad6: [u8; 4],
    pub comp_threshold_db: f64,
    pub comp_ratio: f64,
    pub comp_attack_ms: f64,
    pub comp_base_release_ms: f64,
    pub comp_makeup_gain_db: f64,
    pub comp_target_lufs: f64,
    pub comp_noise_reference_reliability: f64,

    // Warmth (matches WarmthControlState)
    pub warmth_enabled: u8,
    pub _pad7: [u8; 7],
    pub warmth_drive_db: f64,
    pub warmth_character: f64,
    pub warmth_mix: f64,

    // Limiter (matches LimiterControlState)
    pub limiter_enabled: u8,
    pub limiter_careful_output_enabled: u8,
    pub _pad8: [u8; 6],
    pub limiter_ceiling_db: f64,
    pub limiter_release_ms: f64,

    // Control reset latch (incremented by UI to clear `fault_latched` inside the APO)
    pub reset_epoch: u64,
}

impl Default for ApoParams {
    fn default() -> Self {
        Self {
            bypass: 0,
            raw_monitor: 0,
            output_muted: 0,
            input_channel_mode: 0,
            input_cleanup_mode: 0,
            _pad0: [0; 3],

            aec_enabled: 0,
            aec_suppression_mode: 1,
            _pad_aec: [0; 6],
            aec_fixed_delay_ms: 0.0,
            _pad_aec2: 0,

            gate_enabled: 1,
            gate_mode: 0,
            gate_auto_threshold: 1,
            _pad1: [0; 5],
            gate_threshold_db: -40.0,
            gate_range_db: 36.0,
            gate_attack_ms: 10.0,
            gate_release_ms: 100.0,
            gate_vad_threshold: 0.48,
            gate_vad_hold_ms: 200.0,
            gate_vad_pre_gain: 1.0,
            gate_margin_db: 10.0,

            suppressor_enabled: 1,
            suppressor_model: 0,
            df_voice_hold_enabled: 0,
            df_adaptive_ladder_enabled: 0,
            suppressor_strength: 1.0,
            suppressor_attenuation_limit_db: 30.0,
            _pad3: 0,

            vg_click_ducking_enabled: 0,
            vg_pop_guard_enabled: 0,
            vg_speech_protection_enabled: 0,
            _pad_vg: 0,
            vg_click_max_attenuation_db: 12.0,
            vg_pop_max_hpf_hz: 150.0,
            vg_max_speech_attenuation_db: 15.0,

            deesser_enabled: 0,
            deesser_auto_enabled: 1,
            _pad4: [0; 6],
            deesser_auto_amount: 0.5,
            deesser_low_cut_hz: 4000.0,
            deesser_high_cut_hz: 11_000.0,
            deesser_threshold_db: -28.0,
            deesser_ratio: 4.0,
            deesser_attack_ms: 2.0,
            deesser_release_ms: 80.0,
            deesser_max_reduction_db: 6.0,

            eq_enabled: 1,
            _pad5: [0; 7],
            eq_correction: default_eq_bands(),
            eq_tone: default_eq_bands(),

            comp_enabled: 1,
            comp_adaptive_release: 0,
            comp_auto_makeup_enabled: 0,
            comp_sidechain_highpass_enabled: 1,
            _pad6: [0; 4],
            comp_threshold_db: -20.0,
            comp_ratio: 4.0,
            comp_attack_ms: 10.0,
            comp_base_release_ms: 200.0,
            comp_makeup_gain_db: 0.0,
            comp_target_lufs: -18.0,
            comp_noise_reference_reliability: 0.0,

            warmth_enabled: 0,
            _pad7: [0; 7],
            warmth_drive_db: 6.0,
            warmth_character: 0.35,
            warmth_mix: 0.50,

            limiter_enabled: 1,
            limiter_careful_output_enabled: 1,
            _pad8: [0; 6],
            limiter_ceiling_db: -0.5,
            limiter_release_ms: 50.0,

            reset_epoch: 0,
        }
    }
}

/// Live telemetry snapshot published by `audioforge_apo.dll` inside `audiodg.exe`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ApoTelemetry {
    /// `GetTickCount64()` value captured by `audiodg.exe`.
    pub apo_heartbeat_ms: u64,
    /// Per-boot identifier hash used to reject stale pre-reboot heartbeats.
    pub boot_id_hash: u64,
    /// `APO_SLOT_*` constant describing the active graph slot.
    pub active_slot: u32,
    /// `APO_STATUS_*` constant describing current APO state.
    pub apo_status: u32,
    pub sample_rate: u32,
    pub channels: u32,
    pub fault_count: u64,
    pub non_finite_count: u64,
    pub processed_blocks: u64,
    pub dsp_time_us: u64,

    // Levels & gain reduction
    pub input_peak: f32,
    pub input_rms: f32,
    pub output_peak: f32,
    pub output_rms: f32,
    pub output_true_peak_db: f32,
    pub gate_gain: f32,
    pub comp_gr_db: f32,
    pub deesser_gr_db: f32,
    pub limiter_gr_db: f32,
    pub true_peak_gr_db: f32,
    pub eq_dynamic_gains_db: [f32; EQ_BANDS],

    // Neural / VAD / AEC diagnostics
    pub vad_probability: f32,
    pub vad_available: u8,
    pub suppressor_model_active: u8,
    pub suppressor_backend_available: u8,
    pub aec_active: u8,
    pub aec_erle_db: f32,
    pub aec_delay_ms: f32,
    pub aec_aux_underruns: u64,

    // Wave 1 opt-in DeepFilter & VoiceGuard diagnostics
    pub df_voice_hold_restores: u64,
    pub df_adaptive_tier: u8,
    pub _pad_df: [u8; 7],
    pub df_adaptive_stepdowns: u64,
    pub vg_click_reduction_db: f32,
    pub vg_pop_hpf_hz: f32,
    pub vg_speech_blend_ratio: f32,
    pub _pad_tail: u32,
}

impl Default for ApoTelemetry {
    fn default() -> Self {
        Self {
            apo_heartbeat_ms: 0,
            boot_id_hash: 0,
            active_slot: APO_SLOT_NONE,
            apo_status: APO_STATUS_UNLOADED,
            sample_rate: 0,
            channels: 0,
            fault_count: 0,
            non_finite_count: 0,
            processed_blocks: 0,
            dsp_time_us: 0,

            input_peak: 0.0,
            input_rms: 0.0,
            output_peak: 0.0,
            output_rms: 0.0,
            output_true_peak_db: -120.0,
            gate_gain: 1.0,
            comp_gr_db: 0.0,
            deesser_gr_db: 0.0,
            limiter_gr_db: 0.0,
            true_peak_gr_db: 0.0,
            eq_dynamic_gains_db: [0.0; EQ_BANDS],

            vad_probability: 0.0,
            vad_available: 0,
            suppressor_model_active: 0,
            suppressor_backend_available: 0,
            aec_active: 0,
            aec_erle_db: 0.0,
            aec_delay_ms: 0.0,
            aec_aux_underruns: 0,

            df_voice_hold_restores: 0,
            df_adaptive_tier: 0,
            _pad_df: [0; 7],
            df_adaptive_stepdowns: 0,
            vg_click_reduction_db: 0.0,
            vg_pop_hpf_hz: 0.0,
            vg_speech_blend_ratio: 0.0,
            _pad_tail: 0,
        }
    }
}

/// Top-level shared-memory layout mapped from `%ProgramData%\AudioForge\state.bin`.
#[repr(C)]
pub struct SharedApoState {
    pub magic: [u8; 4],
    pub abi_version: u32,
    pub struct_size: u32,
    pub _pad_hdr: u32,
    /// Seqlock counter protecting `params` (odd = write in progress, even = consistent).
    pub params_seq: AtomicU64,
    pub params: UnsafeCell<ApoParams>,
    /// Seqlock counter protecting `telemetry` (odd = write in progress, even = consistent).
    pub telemetry_seq: AtomicU64,
    pub telemetry: UnsafeCell<ApoTelemetry>,
    /// Forward-compatible reserved region within v1 layout.
    pub _reserved: [u8; 512],
}

// SAFETY: `SharedApoState` contains only POD bytes, `AtomicU64` sequence counters,
// and `UnsafeCell` payloads that are accessed exclusively via atomic `u64` seqlock
// operations in `write_*` / `update_params` / `try_read_*` / `toggle_output_muted`.
unsafe impl Send for SharedApoState {}
unsafe impl Sync for SharedApoState {}

impl Default for SharedApoState {
    fn default() -> Self {
        Self {
            magic: STATE_MAGIC,
            abi_version: STATE_ABI_VERSION,
            struct_size: size_of::<Self>() as u32,
            _pad_hdr: 0,
            params_seq: AtomicU64::new(0),
            params: UnsafeCell::new(ApoParams::default()),
            telemetry_seq: AtomicU64::new(0),
            telemetry: UnsafeCell::new(ApoTelemetry::default()),
            _reserved: [0; 512],
        }
    }
}

const PARAMS_WORDS: usize = size_of::<ApoParams>() / size_of::<u64>();
const TELEMETRY_WORDS: usize = size_of::<ApoTelemetry>() / size_of::<u64>();

// Compile-time ABI layout verification.
const _: () = {
    assert!(size_of::<AtomicU64>() == size_of::<u64>());
    assert!(align_of::<AtomicU64>() == align_of::<u64>());
    assert!(size_of::<ApoEqBand>() == 64);
    assert!(align_of::<ApoEqBand>() == 8);
    assert!(size_of::<ApoParams>() == 1600);
    assert!(size_of::<ApoParams>().is_multiple_of(size_of::<u64>()));
    assert!(align_of::<ApoParams>() == 8);
    assert!(size_of::<ApoTelemetry>() == 208);
    assert!(size_of::<ApoTelemetry>().is_multiple_of(size_of::<u64>()));
    assert!(align_of::<ApoTelemetry>() == 8);
    assert!(size_of::<SharedApoState>() == 2352);
    assert!(align_of::<SharedApoState>() >= 8);
    assert!(offset_of!(SharedApoState, magic) == 0);
    assert!(offset_of!(SharedApoState, abi_version) == 4);
    assert!(offset_of!(SharedApoState, struct_size) == 8);
    assert!(offset_of!(SharedApoState, _pad_hdr) == 12);
    assert!(offset_of!(SharedApoState, params_seq) == 16);
    assert!(offset_of!(SharedApoState, params) == 24);
    assert!(offset_of!(SharedApoState, telemetry_seq) == 1624);
    assert!(offset_of!(SharedApoState, telemetry) == 1632);
    assert!(offset_of!(SharedApoState, _reserved) == 1840);
};

/// Write a `#[repr(C)] Copy` POD value of `WORDS * 8` bytes using relaxed `AtomicU64` stores.
///
/// # Safety
/// - `dst` must point to a valid, 8-byte-aligned region of `WORDS * 8` bytes live for the call.
/// - `size_of::<T>()` must equal `WORDS * 8`.
/// - Caller must hold the enclosing seqlock in the odd state (writer protocol).
#[inline]
unsafe fn store_words<T: Copy, const WORDS: usize>(dst: *mut T, value: &T) {
    debug_assert_eq!(size_of::<T>(), WORDS * size_of::<u64>());
    let mut staged = [0_u64; WORDS];
    ptr::copy_nonoverlapping(
        (value as *const T).cast::<u8>(),
        staged.as_mut_ptr().cast::<u8>(),
        size_of::<T>(),
    );
    let base = dst.cast::<u64>();
    let mut i = 0;
    while i < WORDS {
        AtomicU64::from_ptr(base.add(i)).store(staged[i], Ordering::Relaxed);
        i += 1;
    }
}

/// Read a `#[repr(C)] Copy` POD value of `WORDS * 8` bytes using relaxed `AtomicU64` loads.
///
/// # Safety
/// - `src` must point to a valid, 8-byte-aligned region of `WORDS * 8` bytes live for the call.
/// - `size_of::<T>()` must equal `WORDS * 8`.
/// - Every bit pattern of `T` must be valid (pure integers/floats).
#[inline]
unsafe fn load_words<T: Copy, const WORDS: usize>(src: *const T) -> T {
    debug_assert_eq!(size_of::<T>(), WORDS * size_of::<u64>());
    let mut staged = [0_u64; WORDS];
    let base = src.cast::<u64>().cast_mut();
    let mut i = 0;
    while i < WORDS {
        staged[i] = AtomicU64::from_ptr(base.add(i)).load(Ordering::Relaxed);
        i += 1;
    }
    let mut out = MaybeUninit::<T>::uninit();
    ptr::copy_nonoverlapping(
        staged.as_ptr().cast::<u8>(),
        out.as_mut_ptr().cast::<u8>(),
        size_of::<T>(),
    );
    out.assume_init()
}

/// Try to claim a multi-writer seqlock (`params_seq`).
///
/// Spins for [`MAX_PARAM_WRITER_CAS_RETRIES`] iterations, then yields and sleeps in
/// bounded increments up to [`MAX_PARAM_WRITER_STALE_WAIT`] (~100 ms) so live
/// concurrent writers never break mutual exclusion. Only falls back to forcing
/// ownership after the timeout elapses, preventing a crashed writer from wedging
/// shared memory permanently.
#[inline]
fn begin_multi_writer(seq: &AtomicU64) -> u64 {
    let mut attempt = 0;
    while attempt < MAX_PARAM_WRITER_CAS_RETRIES {
        let cur = seq.load(Ordering::Acquire);
        if cur & 1 == 0 {
            let odd = cur.wrapping_add(1);
            if seq
                .compare_exchange_weak(cur, odd, Ordering::AcqRel, Ordering::Relaxed)
                .is_ok()
            {
                return odd;
            }
        } else {
            core::hint::spin_loop();
        }
        attempt += 1;
    }

    let start = Instant::now();
    let mut yields = 0_u32;
    let mut sleep_us = 100_u64;
    loop {
        let cur = seq.load(Ordering::Acquire);
        if cur & 1 == 0 {
            let odd = cur.wrapping_add(1);
            if seq
                .compare_exchange(cur, odd, Ordering::AcqRel, Ordering::Relaxed)
                .is_ok()
            {
                return odd;
            }
            continue;
        }
        let elapsed = start.elapsed();
        if elapsed >= MAX_PARAM_WRITER_STALE_WAIT {
            break;
        }
        if yields < MAX_PARAM_WRITER_YIELDS {
            thread::yield_now();
            yields += 1;
        } else {
            let remaining = MAX_PARAM_WRITER_STALE_WAIT.saturating_sub(elapsed);
            let step = Duration::from_micros(sleep_us).min(remaining);
            thread::sleep(step);
            sleep_us = (sleep_us * 2).min(1_000);
        }
    }

    let prev = seq.fetch_or(1, Ordering::AcqRel);
    prev | 1
}

/// Finish a seqlock write by publishing the next even sequence number.
#[inline]
fn end_writer(seq: &AtomicU64, odd_seq: u64) {
    debug_assert_eq!(odd_seq & 1, 1);
    seq.store(odd_seq.wrapping_add(1), Ordering::Release);
}

/// Wait-free, spin-free (bounded retries) seqlock read returning `(even_seq, snapshot)`.
///
/// # Safety
/// `cell` must contain an 8-byte-aligned POD `T` whose bit patterns are all valid.
#[inline]
unsafe fn try_read_seqlock<T: Copy, const WORDS: usize>(
    seq: &AtomicU64,
    cell: &UnsafeCell<T>,
) -> Option<(u64, T)> {
    let mut attempt = 0;
    while attempt < MAX_SEQLOCK_READ_RETRIES {
        let seq1 = seq.load(Ordering::Acquire);
        if seq1 & 1 == 0 {
            let snapshot = load_words::<T, WORDS>(cell.get());
            fence(Ordering::Acquire);
            let seq2 = seq.load(Ordering::Relaxed);
            if seq1 == seq2 {
                return Some((seq1, snapshot));
            }
        }
        attempt += 1;
    }
    None
}

impl SharedApoState {
    /// Validate the header magic, ABI version, and struct size.
    #[inline]
    pub fn validate_header(&self) -> bool {
        self.magic == STATE_MAGIC
            && self.abi_version == STATE_ABI_VERSION
            && self.struct_size == size_of::<Self>() as u32
    }

    /// Initialize an uninitialized or zeroed shared-memory region with factory defaults.
    ///
    /// Writes payload and version fields before publishing `STATE_MAGIC` so a
    /// racing opener never observes a valid header with uninitialized defaults.
    ///
    /// # Safety
    /// - `ptr` must be non-null, aligned to `align_of::<SharedApoState>()`, and
    ///   valid for writes across `size_of::<SharedApoState>()` bytes.
    /// - Call before exposing `&SharedApoState` references to uninitialized bytes.
    pub unsafe fn ensure_initialized_ptr(ptr: *mut Self) {
        let magic = ptr::read_volatile(ptr::addr_of!((*ptr).magic));
        let abi_version = ptr::read_volatile(ptr::addr_of!((*ptr).abi_version));
        let struct_size = ptr::read_volatile(ptr::addr_of!((*ptr).struct_size));
        if magic == STATE_MAGIC
            && abi_version == STATE_ABI_VERSION
            && struct_size == size_of::<Self>() as u32
        {
            return;
        }
        let params_default = ApoParams::default();
        let telemetry_default = ApoTelemetry::default();
        (*ptr).params_seq.store(0, Ordering::Relaxed);
        store_words::<ApoParams, PARAMS_WORDS>((*ptr).params.get(), &params_default);
        (*ptr).telemetry_seq.store(0, Ordering::Relaxed);
        store_words::<ApoTelemetry, TELEMETRY_WORDS>((*ptr).telemetry.get(), &telemetry_default);
        ptr::write_volatile(ptr::addr_of_mut!((*ptr).abi_version), STATE_ABI_VERSION);
        ptr::write_volatile(
            ptr::addr_of_mut!((*ptr).struct_size),
            size_of::<Self>() as u32,
        );
        ptr::write_volatile(ptr::addr_of_mut!((*ptr)._pad_hdr), 0);
        ptr::write_bytes(ptr::addr_of_mut!((*ptr)._reserved).cast::<u8>(), 0, 512);
        fence(Ordering::Release);
        ptr::write_volatile(ptr::addr_of_mut!((*ptr).magic), STATE_MAGIC);
    }

    /// Initialize an uninitialized or zeroed `SharedApoState` via exclusive mutable reference.
    pub fn ensure_initialized(&mut self) {
        // SAFETY: `&mut self` guarantees exclusive, aligned, valid writable memory.
        unsafe { Self::ensure_initialized_ptr(self as *mut Self) };
    }

    /// Write a complete [`ApoParams`] snapshot via the `params_seq` seqlock.
    ///
    /// Safe for concurrent writers (UI and tray host) and wait-free readers (`APOProcess`).
    pub fn write_params(&self, params: &ApoParams) {
        let odd = begin_multi_writer(&self.params_seq);
        // SAFETY: `params` is 8-byte aligned inside `SharedApoState`, `odd` marks
        // the seqlock write in progress, and `store_words` writes atomic `u64` words.
        unsafe {
            store_words::<ApoParams, PARAMS_WORDS>(self.params.get(), params);
        }
        end_writer(&self.params_seq, odd);
    }

    /// Atomically read-modify-write [`ApoParams`] inside a single `params_seq` seqlock cycle.
    ///
    /// Safe for concurrent writers (UI and tray host) and wait-free readers (`APOProcess`).
    pub fn update_params<F, R>(&self, f: F) -> R
    where
        F: FnOnce(&mut ApoParams) -> R,
    {
        struct SeqGuard<'a> {
            seq: &'a AtomicU64,
            odd_seq: u64,
        }
        impl Drop for SeqGuard<'_> {
            fn drop(&mut self) {
                end_writer(self.seq, self.odd_seq);
            }
        }

        let odd = begin_multi_writer(&self.params_seq);
        let _guard = SeqGuard {
            seq: &self.params_seq,
            odd_seq: odd,
        };
        // SAFETY: Writer slot is claimed via `odd`, and `ApoParams` is aligned POD.
        let mut params = unsafe { load_words::<ApoParams, PARAMS_WORDS>(self.params.get()) };
        let result = f(&mut params);
        // SAFETY: Still inside the claimed `odd` write section.
        unsafe {
            store_words::<ApoParams, PARAMS_WORDS>(self.params.get(), &params);
        }
        result
    }

    /// Attempt a spin-free, zero-allocation read of [`ApoParams`] along with its exact
    /// validated even sequence number (max 4 retries).
    ///
    /// Returns `None` if a writer remained active across all retries.
    #[inline]
    pub fn try_read_params_with_seq(&self) -> Option<(u64, ApoParams)> {
        // SAFETY: `ApoParams` is an aligned POD struct of plain ints and floats.
        unsafe { try_read_seqlock::<ApoParams, PARAMS_WORDS>(&self.params_seq, &self.params) }
    }

    /// Attempt a spin-free, zero-allocation read of [`ApoParams`] (max 4 retries).
    ///
    /// Returns `None` if a writer remained active across all retries.
    #[inline]
    pub fn try_read_params(&self) -> Option<ApoParams> {
        self.try_read_params_with_seq().map(|(_, p)| p)
    }

    /// Atomically flip `params.output_muted` under the `params_seq` seqlock.
    ///
    /// Returns `Some(new_muted)` on success. Never spawns UI or allocates.
    pub fn toggle_output_muted(&self) -> Option<bool> {
        Some(self.update_params(|params| {
            let new_muted = params.output_muted == 0;
            params.output_muted = u8::from(new_muted);
            new_muted
        }))
    }

    /// Attempt a wait-free, non-spinning write of [`ApoTelemetry`] via the `telemetry_seq` seqlock.
    ///
    /// Safe for multiple concurrent realtime APO instances inside `audiodg.exe`: zero spin loops,
    /// zero locks, zero allocations, and zero syscalls. Returns `false` immediately if another
    /// instance currently holds the publish slot.
    #[inline]
    pub fn try_write_telemetry(&self, telemetry: &ApoTelemetry) -> bool {
        let seq = self.telemetry_seq.load(Ordering::Acquire);
        if seq & 1 != 0 {
            return false;
        }
        let odd = seq.wrapping_add(1);
        if self
            .telemetry_seq
            .compare_exchange(seq, odd, Ordering::AcqRel, Ordering::Relaxed)
            .is_err()
        {
            return false;
        }
        // SAFETY: `telemetry` is 8-byte aligned inside `SharedApoState`, `odd` was
        // claimed exclusively via `compare_exchange(..., AcqRel, ...)`, and
        // `store_words` writes atomic `u64` words.
        unsafe {
            store_words::<ApoTelemetry, TELEMETRY_WORDS>(self.telemetry.get(), telemetry);
        }
        end_writer(&self.telemetry_seq, odd);
        true
    }

    /// Write a complete [`ApoTelemetry`] snapshot via the wait-free `telemetry_seq` seqlock.
    ///
    /// Delegates to [`Self::try_write_telemetry`]; drops the snapshot if another realtime
    /// APO instance currently owns the publish slot.
    #[inline]
    pub fn write_telemetry(&self, telemetry: &ApoTelemetry) {
        let _ = self.try_write_telemetry(telemetry);
    }

    /// Attempt a spin-free, zero-allocation read of [`ApoTelemetry`] (max 4 retries).
    ///
    /// Returns `None` if a writer remained active across all retries.
    #[inline]
    pub fn try_read_telemetry(&self) -> Option<ApoTelemetry> {
        // SAFETY: `ApoTelemetry` is an aligned POD struct of plain ints and floats.
        unsafe {
            try_read_seqlock::<ApoTelemetry, TELEMETRY_WORDS>(&self.telemetry_seq, &self.telemetry)
                .map(|(_, t)| t)
        }
    }
}
