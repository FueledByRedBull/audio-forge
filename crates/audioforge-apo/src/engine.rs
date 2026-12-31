//! Canonical real-time DSP engine and lock-free auxiliary render ring for
//! `audioforge_apo.dll`.
//!
//! Processing stage order matches AudioForge's canonical pipeline:
//! 1. Input DC blocker / cleanup HPF (`Biquad`)
//! 2. WebRTC AEC3 (`audioforge_dsp::aec3::Aec3Processor`, when enabled and
//!    MFX auxiliary render frames are arriving via `IApoAuxiliaryInputRT`)
//! 3. Noise Gate (`NoiseGate` + `VadAutoGate` consuming cached atomic VAD)
//! 4. Noise Suppressor (RNNoise inline or DeepFilterNet3 worker; graceful fallback)
//! 5. Opt-in `VoiceGuard` (Click Ducking, Pop Guard, Speech-Protection Dry Blend)
//! 6. De-esser (`DeEsser`)
//! 7. 10-band Correction EQ + 10-band Dynamic Tone EQ (`ParametricEQ`)
//! 8. Compressor (`Compressor`)
//! 9. 2x Oversampled ADAA1 Warmth (`WarmthProcessor`)
//! 10. Lookahead Sample Limiter (`Limiter`) + 8x True-Peak Limiter (`TruePeakLimiter`)
//! 11. Final finite/clamp sanitizer (`[-1.0, 1.0]`)
//!
//! RT invariants: [`ApoEngine::process_block`] and [`AuxRenderRing::push_interleaved`]
//! perform zero heap allocations, zero mutex locks/`try_lock`, zero `.unpark(`,
//! zero file/registry/network I/O, zero formatting/logging, and zero model loading.

use crate::neural_loader::NeuralSharedState;
use crate::safety::{
    catch_abi_panic, measure_peak_rms, sanitize_and_measure, FaultLatch, InputBackup, MxcsrGuard,
};
use audioforge_apo_ipc::abi::{
    ApoEqBand, ApoParams, ApoTelemetry, APO_SLOT_EFX, APO_SLOT_MFX, APO_STATUS_ACTIVE,
    APO_STATUS_BYPASS, APO_STATUS_FAULT_PASSTHROUGH, EQ_BANDS,
};
use audioforge_apo_ipc::heartbeat::{current_boot_id_hash, current_tick_ms};
use audioforge_apo_ipc::mapping::MappedApoState;
use audioforge_dsp::aec3::{Aec3Processor, AecSuppressionMode, AEC3_FRAME_SIZE, AEC3_SAMPLE_RATE};
use audioforge_dsp::biquad::Biquad;
use audioforge_dsp::compressor::{AutoMakeupActivityInput, Compressor};
use audioforge_dsp::deepfilter_ffi::{
    AdaptiveLadderTier, DeepFilterProcessor, DEEPFILTER_FRAME_SIZE,
};
use audioforge_dsp::deesser::DeEsser;
use audioforge_dsp::eq::{EqBandConfig, EqFilterType, ParametricEQ};
use audioforge_dsp::gate::NoiseGate;
use audioforge_dsp::input_cleanup::{
    apply_input_pre_filter, new_input_pre_filter, AdaptiveInputCleanupState, InputCleanupMode,
    InputPreFilterState,
};
use audioforge_dsp::limiter::Limiter;
use audioforge_dsp::noise_suppressor::{ControlledNoiseSuppressor, GateControl, NoiseSuppressor};
use audioforge_dsp::resampler::{MonoSincResampler, RESAMPLER_CHUNK_SIZE};
use audioforge_dsp::rnnoise::{RNNoiseProcessor, RNNOISE_FRAME_SIZE};
use audioforge_dsp::rt::{FixedAudioRing, TARGET_SAMPLE_RATE};
use audioforge_dsp::true_peak::TruePeakLimiter;
use audioforge_dsp::vad::{GateMode, VadAutoGate};
use audioforge_dsp::voice_guard::{VoiceGuard, VoiceGuardConfig};
use audioforge_dsp::warmth::WarmthProcessor;
use core::cell::UnsafeCell;
use core::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Instant;

/// Capacity of the lock-free SPSC ring holding mono 48 kHz loopback render
/// reference frames from `IApoAuxiliaryInputRT::AcceptInput` (~341 ms).
pub const AUX_RENDER_RING_CAPACITY: usize = 16_384;

/// Maximum samples accumulated in the AEC3 staging FIFOs before dropping oldest.
const AEC_FIFO_CAPACITY: usize = 4_096;

/// Fixed capacity of the VoiceGuard dry-reference delay ring (>= 4800 samples).
const VG_DRY_RING_CAPACITY: usize = 16_384;

/// Maximum channels tracked in the stack-local polarity table for `phase_safe_mono`.
const MAX_PHASE_SAFE_CHANNELS: usize = 8;

/// Measured algorithmic latency of WebRTC AEC3 (`sonora`) 3-band splitting
/// filter + 64-sample block framing at 48 kHz (9.0 ms).
const AEC3_ALGORITHMIC_DELAY_SAMPLES: usize = 432;

/// Duration of click-free mute/unmute linear ramp in seconds (1.5 ms = 72 @ 48 kHz).
const MUTE_FADE_SECONDS: f64 = 0.0015;

/// Duration of click-free state-transition crossfade in seconds (6.0 ms = 288 @ 48 kHz).
const TRANSITION_FADE_SECONDS: f64 = 0.006;

/// Query `QueryPerformanceFrequency` once at non-RT object initialization.
fn query_qpc_frequency_hz() -> u64 {
    #[cfg(windows)]
    {
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn QueryPerformanceFrequency(lp_frequency: *mut i64) -> i32;
        }
        let mut freq: i64 = 0;
        // SAFETY: `freq` is a valid writable stack local.
        let ok = unsafe { QueryPerformanceFrequency(&mut freq) };
        if ok != 0 && freq > 0 {
            freq as u64
        } else {
            0
        }
    }
    #[cfg(not(windows))]
    {
        0
    }
}

/// Linear resampler / downmix producer state accessed exclusively by `AcceptInput`.
struct AuxProducerState {
    phase: f64,
    prev_sample: f32,
    has_prev: bool,
}

impl AuxProducerState {
    const fn new() -> Self {
        Self {
            phase: 0.0,
            prev_sample: 0.0,
            has_prev: false,
        }
    }

    fn reset(&mut self) {
        self.phase = 0.0;
        self.prev_sample = 0.0;
        self.has_prev = false;
    }
}

/// Wait-free single-owner RAII lease guard backed by an [`AtomicBool`].
/// Prevents aliasing/data-race UB across safe `&AuxRenderRing` callers with
/// zero locking and zero heap allocation.
struct AtomicLeaseGuard<'a> {
    flag: &'a AtomicBool,
}

impl<'a> AtomicLeaseGuard<'a> {
    #[inline]
    fn try_acquire(flag: &'a AtomicBool) -> Option<Self> {
        if flag
            .compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed)
            .is_ok()
        {
            Some(Self { flag })
        } else {
            None
        }
    }
}

impl Drop for AtomicLeaseGuard<'_> {
    #[inline]
    fn drop(&mut self) {
        self.flag.store(false, Ordering::Release);
    }
}

/// Lock-free single-producer (`AcceptInput`) / single-consumer (`APOProcess`)
/// ring buffer storing mono 48 kHz render reference samples and QPC timestamps.
pub struct AuxRenderRing {
    data: Box<[UnsafeCell<f32>]>,
    mask: usize,
    write_idx: AtomicUsize,
    read_idx: AtomicUsize,
    producer_busy: AtomicBool,
    consumer_busy: AtomicBool,
    aux_active: AtomicBool,
    aux_input_id: AtomicU32,
    aux_sample_rate: AtomicU32,
    aux_channels: AtomicU32,
    last_qpc_time: AtomicU64,
    underruns: AtomicU64,
    producer: UnsafeCell<AuxProducerState>,
}

// SAFETY: `data` slots are transferred between the active producer (`AcceptInput`)
// and active consumer (`APOProcess`) via Acquire/Release indices, while
// `producer_busy` / `consumer_busy` enforce exclusive single-producer and
// single-consumer access even across concurrent safe `&AuxRenderRing` callers.
// `producer` is only accessed while holding `producer_busy`.
unsafe impl Send for AuxRenderRing {}
unsafe impl Sync for AuxRenderRing {}

impl Default for AuxRenderRing {
    fn default() -> Self {
        Self::new(AUX_RENDER_RING_CAPACITY)
    }
}

impl AuxRenderRing {
    pub fn new(capacity: usize) -> Self {
        let cap = capacity.max(AEC3_FRAME_SIZE * 2).next_power_of_two();
        let data = (0..cap)
            .map(|_| UnsafeCell::new(0.0_f32))
            .collect::<Vec<_>>()
            .into_boxed_slice();
        Self {
            data,
            mask: cap - 1,
            write_idx: AtomicUsize::new(0),
            read_idx: AtomicUsize::new(0),
            producer_busy: AtomicBool::new(false),
            consumer_busy: AtomicBool::new(false),
            aux_active: AtomicBool::new(false),
            aux_input_id: AtomicU32::new(0),
            aux_sample_rate: AtomicU32::new(AEC3_SAMPLE_RATE),
            aux_channels: AtomicU32::new(1),
            last_qpc_time: AtomicU64::new(0),
            underruns: AtomicU64::new(0),
            producer: UnsafeCell::new(AuxProducerState::new()),
        }
    }

    /// Configure the auxiliary render stream metadata (non-RT `AddAuxiliaryInput`).
    pub fn configure(&self, input_id: u32, sample_rate: u32, channels: u32) {
        self.aux_active.store(false, Ordering::Release);
        // Wait for any in-flight producer/consumer lease to finish (non-RT only).
        let _producer_lease = loop {
            if let Some(guard) = AtomicLeaseGuard::try_acquire(&self.producer_busy) {
                break guard;
            }
            core::hint::spin_loop();
        };
        let _consumer_lease = loop {
            if let Some(guard) = AtomicLeaseGuard::try_acquire(&self.consumer_busy) {
                break guard;
            }
            core::hint::spin_loop();
        };
        self.aux_input_id.store(input_id, Ordering::Release);
        self.aux_sample_rate
            .store(sample_rate.max(1), Ordering::Release);
        self.aux_channels.store(channels.max(1), Ordering::Release);
        self.last_qpc_time.store(0, Ordering::Release);
        self.read_idx.store(0, Ordering::Release);
        self.write_idx.store(0, Ordering::Release);
        // SAFETY: Both `producer_busy` and `consumer_busy` leases are held
        // exclusively by this thread during non-RT reconfiguration.
        // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
        unsafe {
            (*self.producer.get()).reset();
        }
        self.aux_active.store(true, Ordering::Release);
    }

    /// Detach the auxiliary render stream (non-RT `RemoveAuxiliaryInput`).
    pub fn deactivate(&self, input_id: u32) {
        if self.aux_input_id.load(Ordering::Acquire) == input_id {
            self.aux_active.store(false, Ordering::Release);
            self.last_qpc_time.store(0, Ordering::Release);
        }
    }

    #[inline]
    pub fn is_active(&self) -> bool {
        self.aux_active.load(Ordering::Acquire)
    }

    #[inline]
    pub fn input_id(&self) -> u32 {
        self.aux_input_id.load(Ordering::Acquire)
    }

    #[inline]
    pub fn channels(&self) -> u32 {
        self.aux_channels.load(Ordering::Acquire).max(1)
    }

    #[inline]
    pub fn last_qpc_time(&self) -> u64 {
        self.last_qpc_time.load(Ordering::Acquire)
    }

    #[inline]
    pub fn underruns(&self) -> u64 {
        self.underruns.load(Ordering::Relaxed)
    }

    #[inline]
    pub fn available(&self) -> usize {
        let write = self.write_idx.load(Ordering::Acquire);
        let read = self.read_idx.load(Ordering::Relaxed);
        write.wrapping_sub(read)
    }

    #[inline]
    fn push_one(&self, write: &mut usize, read: usize, sample: f32) -> bool {
        let used = write.wrapping_sub(read);
        if used >= self.data.len() {
            return false;
        }
        let slot = *write & self.mask;
        let clean = if sample.is_finite() {
            sample.clamp(-1.0, 1.0)
        } else {
            0.0
        };
        // SAFETY: Slot belongs to producer until `write_idx` is published.
        unsafe {
            *self.data[slot].get() = clean;
        }
        *write = write.wrapping_add(1);
        true
    }

    /// Downmix interleaved float32 render samples to mono, resample linearly to
    /// 48 kHz when needed, and enqueue into the SPSC ring.
    ///
    /// Strictly zero-allocation and lock-free.
    #[inline]
    pub fn push_interleaved(
        &self,
        input_id: u32,
        interleaved: &[f32],
        valid_frames: usize,
        silent: bool,
        qpc_time: Option<u64>,
    ) {
        let Some(_producer_lease) = AtomicLeaseGuard::try_acquire(&self.producer_busy) else {
            return;
        };
        if !self.aux_active.load(Ordering::Acquire)
            || input_id != self.aux_input_id.load(Ordering::Acquire)
            || valid_frames == 0
        {
            return;
        }
        if let Some(qpc) = qpc_time {
            self.last_qpc_time.store(qpc, Ordering::Release);
        }

        let channels = self.aux_channels.load(Ordering::Acquire).max(1) as usize;
        let src_rate = self.aux_sample_rate.load(Ordering::Acquire).max(1);
        let frames = if silent {
            valid_frames
        } else {
            valid_frames.min(interleaved.len() / channels)
        };
        if frames == 0 {
            return;
        }

        let mut write = self.write_idx.load(Ordering::Relaxed);
        let read = self.read_idx.load(Ordering::Acquire);
        let inv_ch = 1.0_f32 / channels as f32;

        if src_rate == AEC3_SAMPLE_RATE {
            for frame in 0..frames {
                let mono = if silent {
                    0.0
                } else {
                    let base = frame * channels;
                    let mut sum = 0.0_f32;
                    for ch in 0..channels {
                        let s = interleaved[base + ch];
                        sum += if s.is_finite() { s } else { 0.0 };
                    }
                    sum * inv_ch
                };
                if !self.push_one(&mut write, read, mono) {
                    break;
                }
            }
            self.write_idx.store(write, Ordering::Release);
            return;
        }

        // Simple zero-alloc linear resampling for non-48 kHz render references.
        let step = f64::from(src_rate) / f64::from(AEC3_SAMPLE_RATE);
        // SAFETY: Producer state is exclusively owned by `AcceptInput`.
        let prod = unsafe { &mut *self.producer.get() };
        for frame in 0..frames {
            let cur = if silent {
                0.0
            } else {
                let base = frame * channels;
                let mut sum = 0.0_f32;
                for ch in 0..channels {
                    let s = interleaved[base + ch];
                    sum += if s.is_finite() { s } else { 0.0 };
                }
                sum * inv_ch
            };
            let prev = if prod.has_prev { prod.prev_sample } else { cur };
            prod.has_prev = true;
            while prod.phase < 1.0 {
                let t = prod.phase as f32;
                let sample = prev + (cur - prev) * t;
                if !self.push_one(&mut write, read, sample) {
                    self.write_idx.store(write, Ordering::Release);
                    return;
                }
                prod.phase += step;
            }
            prod.phase -= 1.0;
            prod.prev_sample = cur;
        }
        self.write_idx.store(write, Ordering::Release);
    }

    /// Pop exactly `out.len()` mono 48 kHz render samples if available.
    ///
    /// Returns `true` when a full frame was drained; increments `underruns`
    /// and returns `false` (leaving `out` untouched) when insufficient samples
    /// are queued.
    #[inline]
    pub fn pop_exact(&self, out: &mut [f32]) -> bool {
        let Some(_consumer_lease) = AtomicLeaseGuard::try_acquire(&self.consumer_busy) else {
            return false;
        };
        let read = self.read_idx.load(Ordering::Relaxed);
        let write = self.write_idx.load(Ordering::Acquire);
        let avail = write.wrapping_sub(read);
        if avail < out.len() {
            if self.aux_active.load(Ordering::Acquire) {
                self.underruns.fetch_add(1, Ordering::Relaxed);
            }
            return false;
        }
        for (i, dst) in out.iter_mut().enumerate() {
            let slot = read.wrapping_add(i) & self.mask;
            // SAFETY: Slot belongs to consumer until `read_idx` advances.
            *dst = unsafe { *self.data[slot].get() };
        }
        self.read_idx
            .store(read.wrapping_add(out.len()), Ordering::Release);
        true
    }
}

/// Compact fixed-capacity mono FIFO used for AEC3 480-sample framing with zero
/// heap allocation in `APOProcess`.
struct MonoFifo {
    data: Vec<f32>,
    head: usize,
    len: usize,
}

impl MonoFifo {
    fn new(capacity: usize) -> Self {
        Self {
            data: vec![0.0_f32; capacity.max(AEC3_FRAME_SIZE * 2)],
            head: 0,
            len: 0,
        }
    }

    fn clear(&mut self) {
        self.head = 0;
        self.len = 0;
    }

    #[inline]
    fn len(&self) -> usize {
        self.len
    }

    #[inline]
    fn push_slice(&mut self, samples: &[f32]) -> usize {
        let cap = self.data.len();
        let count = samples.len().min(cap.saturating_sub(self.len));
        for (i, &s) in samples.iter().take(count).enumerate() {
            let idx = (self.head + self.len + i) % cap;
            self.data[idx] = s;
        }
        self.len += count;
        count
    }

    #[inline]
    fn pop_into(&mut self, out: &mut [f32]) -> usize {
        let cap = self.data.len();
        let count = out.len().min(self.len);
        for (i, dst) in out.iter_mut().take(count).enumerate() {
            let idx = (self.head + i) % cap;
            *dst = self.data[idx];
        }
        self.head = (self.head + count) % cap;
        self.len -= count;
        if self.len == 0 {
            self.head = 0;
        }
        count
    }

    #[inline]
    fn drop_front(&mut self, count: usize) -> usize {
        let dropped = count.min(self.len);
        self.head = (self.head + dropped) % self.data.len();
        self.len -= dropped;
        if self.len == 0 {
            self.head = 0;
        }
        dropped
    }

    #[inline]
    fn push_zeros(&mut self, count: usize) -> usize {
        let cap = self.data.len();
        let n = count.min(cap.saturating_sub(self.len));
        for i in 0..n {
            let idx = (self.head + self.len + i) % cap;
            self.data[idx] = 0.0;
        }
        self.len += n;
        n
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ActiveSuppressor {
    None,
    RNNoise,
    DeepFilterLl,
    DeepFilterStd,
}

impl ActiveSuppressor {
    fn wire_id(self) -> u8 {
        match self {
            Self::None => 255,
            Self::RNNoise => 0,
            Self::DeepFilterLl => 1,
            Self::DeepFilterStd => 2,
        }
    }
}

/// Complete realtime DSP chain owned by one APO COM instance.
pub struct ApoEngine {
    is_aec_mfx: bool,
    active_slot: u32,
    sample_rate: u32,
    engine_sample_rate: u32,
    channels: u32,
    max_frames: usize,
    locked: bool,
    host_bypass: bool,
    boot_id_hash: u64,
    qpc_frequency_hz: u64,

    // Shared state & background workers (all Arc clones created outside RT).
    shared_state: Option<Arc<MappedApoState>>,
    neural: Arc<NeuralSharedState>,
    aux_ring: Arc<AuxRenderRing>,

    // Fault isolation & backup latch.
    pub fault_latch: FaultLatch,
    input_backup: InputBackup,
    #[cfg(test)]
    inject_panic: AtomicBool,

    // Cached parameters & seqlock tracker.
    params: ApoParams,
    last_params_seq: u64,
    has_applied_params: bool,

    // Optional streaming 44.1/96/etc <-> 48 kHz sinc resamplers (None at 48 kHz).
    in_resampler: Option<MonoSincResampler>,
    out_resampler: Option<MonoSincResampler>,
    resampler_cushion_host: usize,

    // Canonical DSP stages (running at `engine_sample_rate`, 48 kHz whenever resampled).
    pre_filter_state: InputPreFilterState,
    pre_filter: Biquad,
    adaptive_cleanup: AdaptiveInputCleanupState,
    aec3: Option<Aec3Processor>,
    aec_in_fifo: MonoFifo,
    aec_out_fifo: MonoFifo,
    aec_general_primed: bool,
    aec_using_qpc_delay: bool,
    aec_capture_frame: [f32; AEC3_FRAME_SIZE],
    aec_render_frame: [f32; AEC3_FRAME_SIZE],
    last_aec_erle_db: f32,
    last_aec_delay_ms: f32,
    last_aec_active: bool,

    gate: NoiseGate,
    gate_controls: Vec<GateControl>,
    suppressor_strength: Arc<AtomicU32>,
    rnnoise: RNNoiseProcessor,
    df_ll: Option<Box<DeepFilterProcessor>>,
    df_std: Option<Box<DeepFilterProcessor>>,
    active_suppressor: ActiveSuppressor,
    ns_out_fifo: MonoFifo,
    ns_cushion_primed: bool,
    ns_cushion_samples: usize,
    ns_prev_underran: bool,

    voice_guard: VoiceGuard,
    vg_dry_ring: Box<FixedAudioRing<f32, VG_DRY_RING_CAPACITY>>,
    vg_dry_seeded_latency: usize,
    prev_vg_click_enabled: bool,
    deesser: DeEsser,
    correction_eq: ParametricEQ,
    tone_eq: ParametricEQ,
    compressor: Compressor,
    warmth: WarmthProcessor,
    limiter: Limiter,
    true_peak_limiter: TruePeakLimiter,
    last_true_peak_gr_db: f32,

    // Click-free mute ramp and discontinuity crossfade state (strict zero alloc).
    mute_gain: f32,
    mute_step: f32,
    last_emitted_mono: f32,
    last_post_vg_mono: f32,
    transition_fade_total: usize,
    transition_fade_remaining: usize,
    transition_fade_start: f32,
    stage_fade_total: usize,
    stage_fade_remaining: usize,
    stage_fade_start: f32,

    // Preallocated scratch buffers (resized ONLY in `lock_for_process`).
    mono_in: Vec<f32>,
    mono_dry: Vec<f32>,
    mono_dry_aligned: Vec<f32>,
    mono_work: Vec<f32>,
    ns_scratch: Vec<f32>,

    // Telemetry counters.
    processed_blocks: u64,
}

impl Drop for ApoEngine {
    fn drop(&mut self) {
        if let Some(df) = self.df_ll.as_mut() {
            df.retire();
        }
        if let Some(df) = self.df_std.as_mut() {
            df.retire();
        }
    }
}

impl ApoEngine {
    /// Construct an unlocked APO engine for either standard capture or MFX AEC3.
    pub fn new(
        is_aec_mfx: bool,
        neural: Arc<NeuralSharedState>,
        aux_ring: Arc<AuxRenderRing>,
        shared_state: Option<Arc<MappedApoState>>,
    ) -> Self {
        let sr = AEC3_SAMPLE_RATE as f64;
        let suppressor_strength = Arc::clone(&neural.suppressor_strength);
        let mut gate = NoiseGate::new(-40.0, 10.0, 100.0, sr);
        gate.set_vad_auto_gate(Some(VadAutoGate::without_backend(AEC3_SAMPLE_RATE, 0.48)));

        let mut engine = Self {
            is_aec_mfx,
            active_slot: if is_aec_mfx {
                APO_SLOT_MFX
            } else {
                APO_SLOT_EFX
            },
            sample_rate: AEC3_SAMPLE_RATE,
            engine_sample_rate: TARGET_SAMPLE_RATE,
            channels: 1,
            max_frames: 0,
            locked: false,
            host_bypass: false,
            boot_id_hash: current_boot_id_hash(),
            qpc_frequency_hz: query_qpc_frequency_hz(),
            shared_state,
            neural,
            aux_ring,
            fault_latch: FaultLatch::new(),
            input_backup: InputBackup::empty(),
            #[cfg(test)]
            inject_panic: AtomicBool::new(false),
            params: ApoParams::default(),
            last_params_seq: u64::MAX,
            has_applied_params: false,
            in_resampler: None,
            out_resampler: None,
            resampler_cushion_host: 0,
            pre_filter_state: InputPreFilterState::new(sr),
            pre_filter: new_input_pre_filter(sr),
            adaptive_cleanup: AdaptiveInputCleanupState::new(sr as f32),
            aec3: None,
            aec_in_fifo: MonoFifo::new(AEC_FIFO_CAPACITY),
            aec_out_fifo: MonoFifo::new(AEC_FIFO_CAPACITY),
            aec_general_primed: false,
            aec_using_qpc_delay: false,
            aec_capture_frame: [0.0; AEC3_FRAME_SIZE],
            aec_render_frame: [0.0; AEC3_FRAME_SIZE],
            last_aec_erle_db: 0.0,
            last_aec_delay_ms: 0.0,
            last_aec_active: false,
            gate,
            gate_controls: Vec::new(),
            suppressor_strength: Arc::clone(&suppressor_strength),
            rnnoise: RNNoiseProcessor::new(suppressor_strength),
            df_ll: None,
            df_std: None,
            active_suppressor: ActiveSuppressor::RNNoise,
            ns_out_fifo: MonoFifo::new(RNNOISE_FRAME_SIZE * 6),
            ns_cushion_primed: false,
            ns_cushion_samples: 0,
            ns_prev_underran: false,
            voice_guard: VoiceGuard::new(sr),
            vg_dry_ring: Box::new(FixedAudioRing::new()),
            vg_dry_seeded_latency: 0,
            prev_vg_click_enabled: false,
            deesser: DeEsser::new(sr),
            correction_eq: ParametricEQ::new(sr),
            tone_eq: ParametricEQ::new(sr),
            compressor: Compressor::default_voice(sr),
            warmth: WarmthProcessor::new(sr),
            limiter: Limiter::default_settings(sr),
            true_peak_limiter: TruePeakLimiter::default_settings(sr as f32),
            last_true_peak_gr_db: 0.0,
            mute_gain: 1.0,
            mute_step: 1.0 / (sr * MUTE_FADE_SECONDS).round().max(1.0) as f32,
            last_emitted_mono: 0.0,
            last_post_vg_mono: 0.0,
            transition_fade_total: (sr * TRANSITION_FADE_SECONDS).round().max(1.0) as usize,
            transition_fade_remaining: 0,
            transition_fade_start: 0.0,
            stage_fade_total: (sr * TRANSITION_FADE_SECONDS).round().max(1.0) as usize,
            stage_fade_remaining: 0,
            stage_fade_start: 0.0,
            mono_in: Vec::new(),
            mono_dry: Vec::new(),
            mono_dry_aligned: Vec::new(),
            mono_work: Vec::new(),
            ns_scratch: Vec::new(),
            processed_blocks: 0,
        };
        engine.apply_params_internal(engine.params);
        engine
    }

    /// Update the active APO graph slot reported in telemetry (`APO_SLOT_*`).
    #[inline]
    pub fn set_active_slot(&mut self, slot: u32) {
        self.active_slot = slot;
    }

    /// Return the active APO graph slot (`APO_SLOT_*`).
    #[inline]
    pub fn active_slot(&self) -> u32 {
        self.active_slot
    }

    /// Apply host-side bypass state driven by `IAudioSystemEffects3`.
    #[inline]
    pub fn set_host_bypass(&mut self, bypassed: bool) {
        self.host_bypass = bypassed;
    }

    #[cfg(test)]
    pub(crate) fn set_qpc_frequency_for_test(&mut self, freq_hz: u64) {
        self.qpc_frequency_hz = freq_hz;
    }

    #[cfg(test)]
    pub(crate) fn last_aec_delay_ms_for_test(&self) -> f32 {
        self.last_aec_delay_ms
    }

    #[cfg(test)]
    pub(crate) fn mono_dry_aligned_for_test(&self) -> &[f32] {
        &self.mono_dry_aligned
    }

    /// Replace the mapped shared-memory handle (non-RT setup / tests).
    pub fn set_shared_state(&mut self, shared_state: Option<Arc<MappedApoState>>) {
        self.shared_state = shared_state;
        self.last_params_seq = u64::MAX;
        self.has_applied_params = false;
    }

    /// Borrow the mapped shared-memory handle if present.
    #[inline]
    pub fn shared_state(&self) -> Option<&Arc<MappedApoState>> {
        self.shared_state.as_ref()
    }

    #[inline]
    pub fn is_locked(&self) -> bool {
        self.locked
    }

    #[inline]
    pub fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    #[inline]
    pub fn channels(&self) -> u32 {
        self.channels
    }

    #[inline]
    pub fn max_frames(&self) -> usize {
        self.max_frames
    }

    #[inline]
    pub fn is_aec_mfx(&self) -> bool {
        self.is_aec_mfx
    }

    #[inline]
    pub fn is_bypassed(&self) -> bool {
        self.host_bypass || self.params.bypass != 0
    }

    #[cfg(test)]
    pub(crate) fn set_inject_panic_for_test(&self, inject: bool) {
        self.inject_panic.store(inject, Ordering::Release);
    }

    #[inline]
    fn needs_suppressor_cushion(&self, block_frames: usize) -> bool {
        if self.in_resampler.is_some() {
            return true;
        }
        let n = block_frames;
        if n == 0 {
            return false;
        }
        // Async worker DeepFilter delivers 480-sample frames on a background
        // thread, so any host block smaller than 480 (including divisors like
        // 240) also needs a 480-sample cushion to avoid mid-stream starvation.
        let is_worker_df = match self.active_suppressor {
            ActiveSuppressor::DeepFilterLl => self.df_ll.as_ref().is_some_and(|p| p.uses_worker()),
            ActiveSuppressor::DeepFilterStd => {
                self.df_std.as_ref().is_some_and(|p| p.uses_worker())
            }
            _ => false,
        };
        if is_worker_df && n != DEEPFILTER_FRAME_SIZE {
            return true;
        }
        !(n.is_multiple_of(RNNOISE_FRAME_SIZE) || RNNOISE_FRAME_SIZE.is_multiple_of(n))
    }

    #[inline]
    fn true_suppressor_latency_samples(&self, include_projected_cushion: bool) -> usize {
        if self.params.suppressor_enabled == 0 {
            return 0;
        }
        let cushion = if self.ns_cushion_primed {
            self.ns_cushion_samples
        } else if include_projected_cushion
            && self.locked
            && self.needs_suppressor_cushion(self.max_frames)
        {
            RNNOISE_FRAME_SIZE
        } else {
            0
        };
        let base = match self.active_suppressor {
            ActiveSuppressor::RNNoise => RNNOISE_FRAME_SIZE,
            ActiveSuppressor::DeepFilterLl => self.df_ll.as_ref().map_or(0, |p| {
                p.latency_samples()
                    + if p.uses_worker() {
                        DEEPFILTER_FRAME_SIZE
                    } else {
                        0
                    }
            }),
            ActiveSuppressor::DeepFilterStd => self.df_std.as_ref().map_or(0, |p| {
                p.latency_samples()
                    + if p.uses_worker() {
                        DEEPFILTER_FRAME_SIZE
                    } else {
                        0
                    }
            }),
            ActiveSuppressor::None => 0,
        };
        if base == 0 {
            0
        } else {
            base + cushion
        }
    }

    #[inline]
    fn arm_transition_fade(&mut self) {
        // Crossfade immediately after suppressor/VoiceGuard (before EQ,
        // Compressor, Limiter, and TruePeakLimiter) so downstream lookahead
        // filters never ring on a latency step jump.
        self.stage_fade_remaining = self.stage_fade_total;
        self.stage_fade_start = self.last_post_vg_mono;
        self.transition_fade_remaining = self.transition_fade_total;
        self.transition_fade_start = self.last_emitted_mono;
    }

    /// Flush stale audio delay lines once mute has ramped cleanly to zero so
    /// unmuting never leaks pre-mute speech or clicks on stale suppressor/limiter state.
    fn flush_audio_on_mute_settle(&mut self) {
        self.rnnoise.soft_reset();
        if let Some(df) = self.df_ll.as_mut() {
            df.soft_reset();
        }
        if let Some(df) = self.df_std.as_mut() {
            df.soft_reset();
        }
        self.ns_out_fifo.clear();
        self.ns_cushion_primed = false;
        self.ns_cushion_samples = 0;
        self.ns_prev_underran = false;
        self.aec_in_fifo.clear();
        self.aec_out_fifo.clear();
        self.aec_general_primed = false;
        self.voice_guard.reset();
        self.vg_dry_ring.clear();
        self.vg_dry_seeded_latency = 0;
        self.limiter.reset();
        self.true_peak_limiter.reset();
        self.last_true_peak_gr_db = 0.0;
    }

    /// Estimated algorithmic latency in 100-nanosecond units (`HNSTIME`).
    pub fn latency_hns(&self) -> i64 {
        let engine_sr = self.engine_sample_rate.max(1) as u64;
        let host_sr = self.sample_rate.max(1) as u64;

        let mut engine_samples: u64 = 0;
        if self.is_aec_mfx && self.params.aec_enabled != 0 && self.aec3.is_some() {
            engine_samples += AEC3_ALGORITHMIC_DELAY_SAMPLES as u64;
            if self.aec_general_primed
                || (self.locked
                    && (self.in_resampler.is_some()
                        || (self.max_frames > 0 && self.max_frames != AEC3_FRAME_SIZE)))
            {
                engine_samples += AEC3_FRAME_SIZE as u64;
            }
        }
        engine_samples += self.true_suppressor_latency_samples(true) as u64;
        engine_samples += self.voice_guard.latency_samples() as u64;
        if self.params.limiter_enabled != 0 {
            engine_samples += self.limiter.lookahead_samples() as u64;
            if self.params.limiter_careful_output_enabled != 0 {
                engine_samples += self.true_peak_limiter.lookahead_samples() as u64;
            }
        }

        let mut host_samples: u64 = 0;
        if self.in_resampler.is_some() && self.out_resampler.is_some() {
            // `roundtrip_cushion_samples` already accounts for both chunk
            // accumulation and the initial FIR fill offset emitted as silence.
            host_samples += self.resampler_cushion_host as u64;
        }

        let engine_hns = (engine_samples * 10_000_000) / engine_sr;
        let host_hns = (host_samples * 10_000_000) / host_sr;
        (engine_hns + host_hns) as i64
    }

    /// Preallocate all DSP stages, scratch buffers, and `input_backup` for the
    /// negotiated stream format. Must never be called from `APOProcess`.
    pub fn lock_for_process(&mut self, sample_rate: u32, channels: u32, max_frames: usize) {
        let sr_u32 = sample_rate.max(8_000);
        let ch = channels.max(1);
        let frames = max_frames.max(1);
        let total_samples = frames.saturating_mul(ch as usize);

        self.sample_rate = sr_u32;
        self.channels = ch;
        self.max_frames = frames;
        self.boot_id_hash = current_boot_id_hash();
        let _ = current_tick_ms(); // Pre-initialize monotonic clock state outside RT.

        // When the capture endpoint runs at a non-48 kHz rate (e.g. 44.1 kHz or
        // 96 kHz), stage mono capture through preallocated product sinc resamplers
        // so RNNoise, DeepFilterNet3, Silero VAD, and WebRTC AEC3 all run at
        // canonical 48 kHz with zero RT allocations and zero mid-stream dropouts.
        let scaled_48k_frames = ((frames.saturating_add(RESAMPLER_CHUNK_SIZE) as u64)
            .saturating_mul(u64::from(TARGET_SAMPLE_RATE)))
        .div_ceil(u64::from(sr_u32)) as usize
            + RESAMPLER_CHUNK_SIZE * 2;
        let engine_max_frames = frames.max(scaled_48k_frames);

        if sr_u32 != TARGET_SAMPLE_RATE {
            match (
                MonoSincResampler::new(sr_u32, TARGET_SAMPLE_RATE, frames),
                MonoSincResampler::new(TARGET_SAMPLE_RATE, sr_u32, engine_max_frames),
            ) {
                (Ok(in_r), Ok(mut out_r)) => {
                    let cushion = MonoSincResampler::roundtrip_cushion_samples(
                        &in_r,
                        &out_r,
                        sr_u32,
                        TARGET_SAMPLE_RATE,
                    );
                    out_r.prime_output_silence(cushion);
                    self.in_resampler = Some(in_r);
                    self.out_resampler = Some(out_r);
                    self.resampler_cushion_host = cushion;
                    self.engine_sample_rate = TARGET_SAMPLE_RATE;
                }
                _ => {
                    self.in_resampler = None;
                    self.out_resampler = None;
                    self.resampler_cushion_host = 0;
                    self.engine_sample_rate = sr_u32;
                }
            }
        } else {
            self.in_resampler = None;
            self.out_resampler = None;
            self.resampler_cushion_host = 0;
            self.engine_sample_rate = TARGET_SAMPLE_RATE;
        }

        let engine_sr_u32 = self.engine_sample_rate;
        let sr = engine_sr_u32 as f64;
        let host_sr_f64 = sr_u32 as f64;

        // Rebuild rate-dependent DSP stages cleanly at the canonical engine rate.
        self.pre_filter_state = InputPreFilterState::new(sr);
        self.pre_filter = new_input_pre_filter(sr);
        self.adaptive_cleanup = AdaptiveInputCleanupState::new(sr as f32);

        let mut gate = NoiseGate::new(-40.0, 10.0, 100.0, sr);
        gate.set_vad_auto_gate(Some(VadAutoGate::without_backend(engine_sr_u32, 0.48)));
        self.gate = gate;

        self.rnnoise = RNNoiseProcessor::new(Arc::clone(&self.suppressor_strength));

        // Publish the internal audio rate fed into `vad_ring` so Silero VAD
        // always matches the exact stream rate of the samples it receives.
        self.neural.set_sample_rate(engine_sr_u32);

        // Claim any DeepFilter processors already built off-RT without eagerly
        // requesting unused ONNX models (lazy loading happens in
        // `refresh_active_suppressor` only when selected).
        if self.df_ll.is_none() {
            if let Some(proc) = self.neural.try_take_df_ll() {
                self.df_ll = Some(proc);
            }
        }
        if self.df_std.is_none() {
            if let Some(proc) = self.neural.try_take_df_std() {
                self.df_std = Some(proc);
            }
        }

        self.aec3 = if self.is_aec_mfx && engine_sr_u32 == AEC3_SAMPLE_RATE {
            Aec3Processor::new(AEC3_SAMPLE_RATE).ok()
        } else {
            None
        };
        let fifo_cap = engine_max_frames.max(AEC3_FRAME_SIZE) * 2 + AEC3_FRAME_SIZE * 2;
        self.aec_in_fifo = MonoFifo::new(fifo_cap);
        self.aec_out_fifo = MonoFifo::new(fifo_cap);
        self.aec_general_primed = false;
        self.aec_using_qpc_delay = false;
        self.last_aec_erle_db = 0.0;
        self.last_aec_delay_ms = 0.0;
        self.last_aec_active = false;

        self.ns_out_fifo =
            MonoFifo::new(engine_max_frames.max(RNNOISE_FRAME_SIZE) * 2 + RNNOISE_FRAME_SIZE * 6);
        self.ns_cushion_primed = false;
        self.ns_cushion_samples = 0;
        self.ns_prev_underran = false;

        self.voice_guard = VoiceGuard::new(sr);
        self.vg_dry_ring.clear();
        self.vg_dry_seeded_latency = 0;
        self.deesser = DeEsser::new(sr);
        self.correction_eq = ParametricEQ::new(sr);
        self.tone_eq = ParametricEQ::new(sr);
        self.compressor = Compressor::default_voice(sr);
        self.warmth = WarmthProcessor::new(sr);
        self.limiter = Limiter::default_settings(sr);
        self.true_peak_limiter = TruePeakLimiter::default_settings(sr as f32);
        self.last_true_peak_gr_db = 0.0;

        // Preallocate all RT scratch buffers to exact capacity.
        self.input_backup.preallocate(total_samples);
        self.mono_in.resize(frames, 0.0);
        self.mono_dry.resize(engine_max_frames, 0.0);
        self.mono_dry_aligned.resize(engine_max_frames, 0.0);
        self.mono_work.resize(engine_max_frames, 0.0);
        self.ns_scratch
            .resize(engine_max_frames.max(AEC3_FRAME_SIZE), 0.0);
        self.gate_controls
            .resize(engine_max_frames, GateControl::BYPASS);

        self.mute_step = 1.0 / (host_sr_f64 * MUTE_FADE_SECONDS).round().max(1.0) as f32;
        self.transition_fade_total =
            (host_sr_f64 * TRANSITION_FADE_SECONDS).round().max(1.0) as usize;
        self.transition_fade_remaining = 0;
        self.transition_fade_start = 0.0;
        self.stage_fade_total = (sr * TRANSITION_FADE_SECONDS).round().max(1.0) as usize;
        self.stage_fade_remaining = 0;
        self.stage_fade_start = 0.0;
        self.last_emitted_mono = 0.0;
        self.last_post_vg_mono = 0.0;

        // Reset fault latch on fresh graph lock.
        self.fault_latch.clear();
        self.last_params_seq = u64::MAX;
        self.has_applied_params = false;
        if let Some(shared) = self.shared_state.as_ref() {
            if let Some((seq, initial)) = shared.try_read_params_with_seq() {
                self.params = initial;
                self.fault_latch.sync_reset_epoch(initial.reset_epoch);
                self.last_params_seq = seq;
                self.has_applied_params = true;
            }
        }
        self.mute_gain = if self.params.output_muted != 0 {
            0.0
        } else {
            1.0
        };
        self.prev_vg_click_enabled = self.params.vg_click_ducking_enabled != 0;
        self.locked = true;
        self.apply_params_internal(self.params);
        // Clear any transition fade armed during initial parameter application.
        self.transition_fade_remaining = 0;
        self.stage_fade_remaining = 0;
    }

    /// Release lock state (`UnlockForProcess`).
    pub fn unlock_for_process(&mut self) {
        self.locked = false;
        if let Some(df) = self.df_ll.as_mut() {
            df.retire();
        }
        if let Some(df) = self.df_std.as_mut() {
            df.retire();
        }
        self.df_ll = None;
        self.df_std = None;
    }

    /// Reset internal filter/delay states without reallocating buffers.
    pub fn reset(&mut self) {
        if let Some(in_r) = self.in_resampler.as_mut() {
            in_r.reset();
        }
        if let Some(out_r) = self.out_resampler.as_mut() {
            out_r.reset();
            if self.resampler_cushion_host > 0 {
                out_r.prime_output_silence(self.resampler_cushion_host);
            }
        }
        self.pre_filter_state.reset();
        self.pre_filter.reset();
        self.adaptive_cleanup.reset_dynamic_state();
        if let Some(aec) = self.aec3.as_mut() {
            aec.reset();
        }
        self.aec_in_fifo.clear();
        self.aec_out_fifo.clear();
        self.aec_general_primed = false;
        self.aec_using_qpc_delay = false;
        self.last_aec_erle_db = 0.0;
        self.last_aec_delay_ms = 0.0;
        self.last_aec_active = false;

        self.gate.reset();
        self.rnnoise.soft_reset();
        if let Some(df) = self.df_ll.as_mut() {
            df.soft_reset();
        }
        if let Some(df) = self.df_std.as_mut() {
            df.soft_reset();
        }
        self.ns_out_fifo.clear();
        self.ns_cushion_primed = false;
        self.ns_cushion_samples = 0;
        self.ns_prev_underran = false;
        self.voice_guard.reset();
        self.vg_dry_ring.clear();
        self.vg_dry_seeded_latency = 0;
        self.deesser.reset();
        self.correction_eq.reset();
        self.tone_eq.reset();
        self.compressor.reset();
        self.warmth.reset();
        self.limiter.reset();
        self.true_peak_limiter.reset();
        self.last_true_peak_gr_db = 0.0;
        self.transition_fade_remaining = 0;
        self.transition_fade_start = 0.0;
        self.stage_fade_remaining = 0;
        self.stage_fade_start = 0.0;
        self.last_emitted_mono = 0.0;
        self.last_post_vg_mono = 0.0;
    }

    /// Check `state.bin` seqlock sequence counter and apply parameter diffs
    /// only when `params_seq` has changed (zero work when idle).
    #[inline]
    fn sync_params_wait_free(&mut self) {
        let Some(shared) = self.shared_state.as_ref() else {
            return;
        };
        let seq = shared.state().params_seq.load(Ordering::Acquire);
        if (seq & 1) != 0 || (self.has_applied_params && seq == self.last_params_seq) {
            return;
        }
        let Some((read_seq, next)) = shared.try_read_params_with_seq() else {
            return;
        };
        self.last_params_seq = read_seq;
        self.has_applied_params = true;
        if self.fault_latch.observe_reset_epoch(next.reset_epoch) {
            self.reset();
        }
        self.apply_params_internal(next);
    }

    /// Apply a complete `ApoParams` snapshot to all DSP stages (zero alloc).
    fn apply_params_internal(&mut self, p: ApoParams) {
        self.params = p;

        // 1. Canonical input pre-filter (38.3 Hz DC blocker + 80 Hz HPF) and
        //    optional adaptive hum/rumble cleanup (Gentle / Strong).
        let cleanup_mode =
            InputCleanupMode::from_u8(p.input_cleanup_mode).unwrap_or(InputCleanupMode::Off);
        self.adaptive_cleanup.set_mode(cleanup_mode);

        // 2. WebRTC AEC3.
        if let Some(aec) = self.aec3.as_mut() {
            aec.set_enabled(self.is_aec_mfx && p.aec_enabled != 0);
            let mode = AecSuppressionMode::from_u8(p.aec_suppression_mode)
                .unwrap_or(AecSuppressionMode::Moderate);
            aec.set_suppression_mode(mode);
            aec.set_fixed_delay_ms(p.aec_fixed_delay_ms);
        }

        // 3. Noise gate + VAD control (also needed for VoiceGuard speech
        //    protection and Compressor Auto-Makeup speech activity gating).
        self.gate.set_enabled(p.gate_enabled != 0);
        let gate_mode = GateMode::from_u8(p.gate_mode).unwrap_or(GateMode::ThresholdOnly);
        self.gate.set_gate_mode(gate_mode);
        self.gate.set_auto_threshold(p.gate_auto_threshold != 0);
        self.gate.set_threshold(p.gate_threshold_db);
        self.gate.set_range_db(p.gate_range_db);
        self.gate.set_attack_time(p.gate_attack_ms);
        self.gate.set_release_time(p.gate_release_ms);
        self.gate.set_vad_threshold(p.gate_vad_threshold);
        self.gate.set_hold_time(p.gate_vad_hold_ms);
        self.gate.set_margin(p.gate_margin_db);
        let vad_needed = (p.gate_enabled != 0 && gate_mode != GateMode::ThresholdOnly)
            || p.vg_speech_protection_enabled != 0
            || (p.comp_enabled != 0 && p.comp_auto_makeup_enabled != 0);
        self.neural
            .set_vad_params(vad_needed, p.gate_vad_threshold, p.gate_vad_pre_gain);

        // 4. Noise suppressor selection (lazy off-RT request; never allocates).
        self.refresh_active_suppressor();

        // 5. VoiceGuard opt-in transient & speech-preservation stage.
        let vg_click_now = p.vg_click_ducking_enabled != 0;
        if self.locked && vg_click_now != self.prev_vg_click_enabled {
            self.arm_transition_fade();
        }
        self.prev_vg_click_enabled = vg_click_now;
        let vg_cfg = VoiceGuardConfig {
            click_ducking_enabled: vg_click_now,
            click_max_attenuation_db: p.vg_click_max_attenuation_db,
            pop_guard_enabled: p.vg_pop_guard_enabled != 0,
            pop_max_hpf_hz: p.vg_pop_max_hpf_hz,
            speech_protection_enabled: p.vg_speech_protection_enabled != 0,
            max_speech_attenuation_db: p.vg_max_speech_attenuation_db,
            ..VoiceGuardConfig::default()
        };
        self.voice_guard.set_config(vg_cfg);

        // 6. De-esser.
        self.deesser.set_enabled(p.deesser_enabled != 0);
        self.deesser.set_auto_enabled(p.deesser_auto_enabled != 0);
        self.deesser.set_auto_amount(p.deesser_auto_amount);
        self.deesser.set_low_cut_hz(p.deesser_low_cut_hz);
        self.deesser.set_high_cut_hz(p.deesser_high_cut_hz);
        self.deesser.set_threshold_db(p.deesser_threshold_db);
        self.deesser.set_ratio(p.deesser_ratio);
        self.deesser.set_attack_ms(p.deesser_attack_ms);
        self.deesser.set_release_ms(p.deesser_release_ms);
        self.deesser
            .set_max_reduction_db(p.deesser_max_reduction_db);

        // 7. 10-band Correction EQ + 10-band Dynamic Tone EQ.
        let eq_enabled = p.eq_enabled != 0;
        self.correction_eq.set_enabled(eq_enabled);
        self.tone_eq.set_enabled(eq_enabled);
        for i in 0..EQ_BANDS {
            self.correction_eq
                .set_band_config(i, convert_eq_band(p.eq_correction[i]));
            self.tone_eq
                .set_band_config(i, convert_eq_band(p.eq_tone[i]));
        }

        // 8. Compressor.
        self.compressor.set_enabled(p.comp_enabled != 0);
        self.compressor
            .set_adaptive_release(p.comp_adaptive_release != 0);
        self.compressor
            .set_auto_makeup_enabled(p.comp_auto_makeup_enabled != 0);
        self.compressor
            .set_sidechain_highpass_enabled(p.comp_sidechain_highpass_enabled != 0);
        self.compressor.set_threshold(p.comp_threshold_db);
        self.compressor.set_ratio(p.comp_ratio);
        self.compressor.set_attack_time(p.comp_attack_ms);
        self.compressor
            .set_base_release_time(p.comp_base_release_ms);
        self.compressor.set_makeup_gain(p.comp_makeup_gain_db);
        self.compressor.set_target_lufs(p.comp_target_lufs);
        self.compressor
            .set_noise_reference_reliability(p.comp_noise_reference_reliability);
        self.compressor.set_limiter_ceiling_db(p.limiter_ceiling_db);

        // 9. Warmth.
        self.warmth.set_parameters(
            p.warmth_enabled != 0,
            p.warmth_drive_db,
            p.warmth_character,
            p.warmth_mix,
        );

        // 10. Lookahead Sample Limiter + 8x True-Peak Limiter.
        let lim_on = p.limiter_enabled != 0;
        self.limiter.set_enabled(lim_on);
        self.limiter.set_ceiling(p.limiter_ceiling_db);
        self.limiter.set_release_time(p.limiter_release_ms);

        let tp_on = lim_on && p.limiter_careful_output_enabled != 0;
        self.true_peak_limiter.set_enabled(tp_on);
        let ceiling_lin = if p.limiter_ceiling_db.is_finite() {
            10_f32.powf(p.limiter_ceiling_db.clamp(-24.0, 0.0) as f32 / 20.0)
        } else {
            0.944_060_86 // -0.5 dBFS
        };
        self.true_peak_limiter.set_ceiling_linear(ceiling_lin);
        let tp_release = if p.limiter_release_ms.is_finite() {
            p.limiter_release_ms as f32
        } else {
            50.0
        };
        self.true_peak_limiter.set_release_ms(tp_release);
    }

    /// Promote background-built DeepFilter processors onto the RT thread via a
    /// single atomic pointer swap (zero allocation, zero drop on RT).
    #[inline]
    fn try_promote_deepfilter_rt(&mut self) {
        let mut promoted = false;
        if self.df_ll.is_none() {
            if let Some(proc) = self.neural.try_take_df_ll() {
                self.df_ll = Some(proc);
                promoted = true;
            }
        }
        if self.df_std.is_none() {
            if let Some(proc) = self.neural.try_take_df_std() {
                self.df_std = Some(proc);
                promoted = true;
            }
        }
        if promoted {
            self.refresh_active_suppressor();
        }
    }

    /// Re-evaluate the active suppressor selection, lazily request DeepFilter
    /// models off-RT only when selected, and re-seed the VoiceGuard dry-reference
    /// delay ring if latency changed (zero allocation).
    fn refresh_active_suppressor(&mut self) {
        let p = self.params;
        let strength = if p.suppressor_strength.is_finite() {
            p.suppressor_strength.clamp(0.0, 1.0)
        } else {
            1.0
        };
        self.suppressor_strength
            .store(strength.to_bits(), Ordering::Relaxed);
        let prev_active = self.active_suppressor;
        let ns_enabled = p.suppressor_enabled != 0 && self.engine_sample_rate == AEC3_SAMPLE_RATE;
        self.active_suppressor = if !ns_enabled {
            ActiveSuppressor::None
        } else {
            match p.suppressor_model {
                1 => {
                    if let Some(df) = self.df_ll.as_mut() {
                        if df.is_ffi_available() {
                            df.set_attenuation_limit_db(p.suppressor_attenuation_limit_db);
                            df.set_voice_hold_enabled(p.df_voice_hold_enabled != 0);
                            df.set_adaptive_ladder_enabled(p.df_adaptive_ladder_enabled != 0);
                            df.set_enabled(true);
                            ActiveSuppressor::DeepFilterLl
                        } else {
                            ActiveSuppressor::RNNoise
                        }
                    } else {
                        // Lazy on-demand request: only load DF-LL when selected.
                        self.neural.request_df_ll();
                        ActiveSuppressor::RNNoise
                    }
                }
                2 => {
                    if let Some(df) = self.df_std.as_mut() {
                        if df.is_ffi_available() {
                            df.set_attenuation_limit_db(p.suppressor_attenuation_limit_db);
                            df.set_voice_hold_enabled(p.df_voice_hold_enabled != 0);
                            df.set_adaptive_ladder_enabled(p.df_adaptive_ladder_enabled != 0);
                            df.set_enabled(true);
                            ActiveSuppressor::DeepFilterStd
                        } else {
                            ActiveSuppressor::RNNoise
                        }
                    } else {
                        // Lazy on-demand request: only load DF-Std when selected.
                        self.neural.request_df_std();
                        ActiveSuppressor::RNNoise
                    }
                }
                _ => ActiveSuppressor::RNNoise,
            }
        };
        self.rnnoise
            .set_enabled(self.active_suppressor == ActiveSuppressor::RNNoise);
        if let Some(df) = self.df_ll.as_mut() {
            df.set_enabled(self.active_suppressor == ActiveSuppressor::DeepFilterLl);
        }
        if let Some(df) = self.df_std.as_mut() {
            df.set_enabled(self.active_suppressor == ActiveSuppressor::DeepFilterStd);
        }
        if prev_active != self.active_suppressor {
            self.ns_out_fifo.clear();
            self.ns_cushion_primed = false;
            self.ns_cushion_samples = 0;
            self.ns_prev_underran = false;
            self.vg_dry_ring.clear();
            self.vg_dry_seeded_latency = 0;
            if self.locked {
                self.arm_transition_fade();
            }
        }
    }

    fn seed_vg_dry_ring_if_needed(&mut self) {
        let target_latency = self
            .true_suppressor_latency_samples(false)
            .min(self.vg_dry_ring.capacity() / 2);
        if target_latency == 0 {
            if self.vg_dry_seeded_latency != 0 || !self.vg_dry_ring.is_empty() {
                self.vg_dry_ring.clear();
                self.vg_dry_seeded_latency = 0;
            }
            return;
        }
        if self.vg_dry_seeded_latency == target_latency && !self.vg_dry_ring.is_empty() {
            return;
        }
        self.vg_dry_ring.clear();
        for _ in 0..target_latency {
            let _ = self.vg_dry_ring.push(0.0);
        }
        self.vg_dry_seeded_latency = target_latency;
    }

    /// Process one interleaved float32 capture block in strict RT context.
    ///
    /// - Guarded by [`MxcsrGuard`] (restores caller's `MXCSR` even on unwind).
    /// - Guarded by [`catch_abi_panic`] and preallocated [`InputBackup`].
    /// - On panic or active fault latch: emits unmodified `input_backup`
    ///   passthrough and publishes `APO_STATUS_FAULT_PASSTHROUGH`.
    pub fn process_block(&mut self, input: &[f32], output: &mut [f32], valid_frames: usize) {
        self.process_block_with_qpc(input, output, valid_frames, None);
    }

    /// Same as [`Self::process_block`], carrying an optional `APO_CONNECTION_PROPERTY_V2`
    /// capture QPC timestamp for AEC3 delay estimation.
    pub fn process_block_with_qpc(
        &mut self,
        input: &[f32],
        output: &mut [f32],
        valid_frames: usize,
        capture_qpc: Option<u64>,
    ) {
        let ch = self.channels.max(1) as usize;
        let frames = valid_frames
            .min(self.max_frames)
            .min(input.len() / ch)
            .min(output.len() / ch);
        let total = frames * ch;
        if total == 0 {
            return;
        }

        // Capture unmodified input before any parameter sync or DSP work.
        self.input_backup.capture(&input[..total]);
        self.process_captured_block(frames, ch, &mut output[..total], capture_qpc);
    }

    /// Process one interleaved float32 capture block in-place without creating
    /// aliased shared/mutable slices (used when `APO_FLAG_INPLACE` supplies
    /// identical input/output pointers or for silent frames).
    pub fn process_block_inplace(&mut self, buffer: &mut [f32], valid_frames: usize) {
        self.process_block_inplace_with_qpc(buffer, valid_frames, None);
    }

    /// Same as [`Self::process_block_inplace`], carrying an optional
    /// `APO_CONNECTION_PROPERTY_V2` capture QPC timestamp.
    pub fn process_block_inplace_with_qpc(
        &mut self,
        buffer: &mut [f32],
        valid_frames: usize,
        capture_qpc: Option<u64>,
    ) {
        let ch = self.channels.max(1) as usize;
        let frames = valid_frames.min(self.max_frames).min(buffer.len() / ch);
        let total = frames * ch;
        if total == 0 {
            return;
        }

        self.input_backup.capture(&buffer[..total]);
        self.process_captured_block(frames, ch, &mut buffer[..total], capture_qpc);
    }

    fn process_captured_block(
        &mut self,
        frames: usize,
        ch: usize,
        output: &mut [f32],
        capture_qpc: Option<u64>,
    ) {
        let _mxcsr = MxcsrGuard::enter();
        let start = Instant::now();
        let total = frames * ch;

        // Wait-free seqlock parameter check (advancing `reset_epoch` clears latch).
        self.sync_params_wait_free();
        // Promote background-constructed DeepFilter processors off-RT with zero alloc.
        self.try_promote_deepfilter_rt();

        let (input_peak, input_rms) = measure_peak_rms(&self.input_backup.as_slice()[..total]);

        // Muted output always overrides fault latch and bypass:
        // - If faulted, emit immediate exact zeros (never leak raw mic audio).
        // - If already settled at mute_gain == 0.0, emit exact zeros with zero DSP cost.
        // - If transitioning from unmuted -> muted in normal/bypass operation,
        //   apply a smooth 1.5 ms linear fade-out so muting never clicks.
        if self.params.output_muted != 0 {
            if self.fault_latch.is_latched() || self.mute_gain <= 0.0 {
                output[..total].fill(0.0);
                self.mute_gain = 0.0;
                self.last_emitted_mono = 0.0;
                let status = if self.fault_latch.is_latched() {
                    APO_STATUS_FAULT_PASSTHROUGH
                } else {
                    APO_STATUS_ACTIVE
                };
                self.processed_blocks = self.processed_blocks.saturating_add(1);
                let elapsed_us = start.elapsed().as_micros() as u64;
                self.publish_telemetry(
                    status, input_peak, input_rms, 0.0, 0.0, -120.0, 0.0, elapsed_us,
                );
                return;
            }
            // Smooth 1.5 ms fade-out from last emitted output level to exact silence.
            let step = self.mute_step;
            let hold = self.last_emitted_mono;
            for i in 0..frames {
                self.mute_gain = (self.mute_gain - step).max(0.0);
                let s = if self.mute_gain > 0.0 {
                    hold * self.mute_gain
                } else {
                    0.0
                };
                let base = i * ch;
                output[base..base + ch].fill(s);
            }
            self.last_emitted_mono = if self.mute_gain > 0.0 {
                hold * self.mute_gain
            } else {
                self.flush_audio_on_mute_settle();
                0.0
            };
            let (out_peak, out_rms) = measure_peak_rms(&output[..total]);
            self.processed_blocks = self.processed_blocks.saturating_add(1);
            let elapsed_us = start.elapsed().as_micros() as u64;
            self.publish_telemetry(
                APO_STATUS_ACTIVE,
                input_peak,
                input_rms,
                out_peak,
                out_rms,
                -120.0,
                0.0,
                elapsed_us,
            );
            return;
        }

        // If previously faulted, hold passthrough until reset_epoch or LockForProcess.
        if self.fault_latch.is_latched() {
            self.input_backup.restore_to(&mut output[..total]);
            self.processed_blocks = self.processed_blocks.saturating_add(1);
            let elapsed_us = start.elapsed().as_micros() as u64;
            self.publish_telemetry(
                APO_STATUS_FAULT_PASSTHROUGH,
                input_peak,
                input_rms,
                input_peak,
                input_rms,
                -120.0,
                0.0,
                elapsed_us,
            );
            return;
        }

        // Bypass / raw monitor: bit-exact passthrough (with smooth unmute ramp if recovering from mute).
        if self.host_bypass || self.params.bypass != 0 || self.params.raw_monitor != 0 {
            self.input_backup.restore_to(&mut output[..total]);
            if self.mute_gain < 1.0 {
                let step = self.mute_step;
                for i in 0..frames {
                    self.mute_gain = (self.mute_gain + step).min(1.0);
                    let g = self.mute_gain;
                    let base = i * ch;
                    for s in &mut output[base..base + ch] {
                        *s *= g;
                    }
                }
            }
            if frames > 0 {
                self.last_emitted_mono = output[(frames - 1) * ch];
            }
            self.processed_blocks = self.processed_blocks.saturating_add(1);
            let elapsed_us = start.elapsed().as_micros() as u64;
            self.publish_telemetry(
                APO_STATUS_BYPASS,
                input_peak,
                input_rms,
                input_peak,
                input_rms,
                -120.0,
                0.0,
                elapsed_us,
            );
            return;
        }

        // Execute canonical DSP inside panic barrier.
        let mut tp_peak_db = -120.0_f32;
        let mut tp_gr_db = 0.0_f32;
        let ok = catch_abi_panic(false, || {
            #[cfg(test)]
            if self.inject_panic.load(Ordering::Acquire) {
                panic!("injected APOProcess fault for test");
            }
            let (peak_db, gr_db) =
                self.run_dsp_chain(frames, ch, &mut output[..total], capture_qpc);
            tp_peak_db = peak_db;
            tp_gr_db = gr_db;
            true
        });

        if !ok {
            self.fault_latch.trip();
            let (out_peak, out_rms) = if self.params.output_muted != 0 {
                output[..total].fill(0.0);
                (0.0, 0.0)
            } else {
                self.input_backup.restore_to(&mut output[..total]);
                (input_peak, input_rms)
            };
            self.processed_blocks = self.processed_blocks.saturating_add(1);
            let elapsed_us = start.elapsed().as_micros() as u64;
            self.publish_telemetry(
                APO_STATUS_FAULT_PASSTHROUGH,
                input_peak,
                input_rms,
                out_peak,
                out_rms,
                -120.0,
                0.0,
                elapsed_us,
            );
            return;
        }

        // Stage 11: Final finite/clamp sanitizer ([-1.0, 1.0]).
        let (non_finite, out_peak, out_sum_sq) = sanitize_and_measure(&mut output[..total]);
        self.fault_latch.add_non_finite(non_finite);
        let out_rms = (out_sum_sq / total as f64).sqrt() as f32;
        if tp_peak_db <= -119.9 && out_peak > 1.0e-6 {
            tp_peak_db = 20.0 * out_peak.log10();
        }

        self.processed_blocks = self.processed_blocks.saturating_add(1);
        let elapsed_us = start.elapsed().as_micros() as u64;
        self.publish_telemetry(
            APO_STATUS_ACTIVE,
            input_peak,
            input_rms,
            out_peak,
            out_rms,
            tp_peak_db,
            tp_gr_db,
            elapsed_us,
        );
    }

    /// Run stages 1..=10 on preallocated mono buffers and broadcast to output.
    fn run_dsp_chain(
        &mut self,
        frames: usize,
        channels: usize,
        output: &mut [f32],
        capture_qpc: Option<u64>,
    ) -> (f32, f32) {
        let backup = self.input_backup.as_slice();
        let inv_ch = 1.0_f32 / channels as f32;
        match self.params.input_channel_mode {
            1 => {
                // Left channel only.
                for i in 0..frames {
                    let s = backup[i * channels];
                    self.mono_in[i] = if s.is_finite() { s } else { 0.0 };
                }
            }
            2 => {
                // Right channel only (clamped to ch 0 for mono).
                let pick = if channels >= 2 { 1 } else { 0 };
                for i in 0..frames {
                    let s = backup[i * channels + pick];
                    self.mono_in[i] = if s.is_finite() { s } else { 0.0 };
                }
            }
            3 => {
                // Max RMS channel selection (pick channel with highest block energy).
                let mut best_ch = 0_usize;
                let mut best_energy = -1.0_f64;
                for c in 0..channels {
                    let mut energy = 0.0_f64;
                    for i in 0..frames {
                        let s = backup[i * channels + c];
                        if s.is_finite() {
                            let d = f64::from(s);
                            energy += d * d;
                        }
                    }
                    if energy > best_energy {
                        best_energy = energy;
                        best_ch = c;
                    }
                }
                for i in 0..frames {
                    let s = backup[i * channels + best_ch];
                    self.mono_in[i] = if s.is_finite() { s } else { 0.0 };
                }
            }
            4 => {
                // Phase-safe mono: align each channel's polarity against ch 0 via
                // dot-product sign before averaging (strict zero allocation).
                if channels <= 1 {
                    for i in 0..frames {
                        let s = backup[i * channels];
                        self.mono_in[i] = if s.is_finite() { s } else { 0.0 };
                    }
                } else {
                    let mut signs = [1.0_f32; MAX_PHASE_SAFE_CHANNELS];
                    let tracked = channels.min(MAX_PHASE_SAFE_CHANNELS);
                    for (c, sign_slot) in signs.iter_mut().enumerate().take(tracked).skip(1) {
                        let mut dot = 0.0_f64;
                        for i in 0..frames {
                            let base = i * channels;
                            let ref_s = backup[base];
                            let cur_s = backup[base + c];
                            if ref_s.is_finite() && cur_s.is_finite() {
                                dot += f64::from(ref_s) * f64::from(cur_s);
                            }
                        }
                        if dot < 0.0 {
                            *sign_slot = -1.0;
                        }
                    }
                    for i in 0..frames {
                        let base = i * channels;
                        let mut sum = 0.0_f32;
                        for c in 0..channels {
                            let s = backup[base + c];
                            if s.is_finite() {
                                let sign = if c < MAX_PHASE_SAFE_CHANNELS {
                                    signs[c]
                                } else {
                                    1.0
                                };
                                sum += s * sign;
                            }
                        }
                        self.mono_in[i] = sum * inv_ch;
                    }
                }
            }
            _ => {
                // Mono sum/average across all capture channels.
                for i in 0..frames {
                    let base = i * channels;
                    let mut sum = 0.0_f32;
                    for c in 0..channels {
                        let s = backup[base + c];
                        sum += if s.is_finite() { s } else { 0.0 };
                    }
                    self.mono_in[i] = sum * inv_ch;
                }
            }
        }

        let (tp_peak_db, tp_gr_db) = if self.in_resampler.is_some() && self.out_resampler.is_some()
        {
            // Resampled path (e.g. 44.1 kHz / 96 kHz -> 48 kHz canonical DSP -> host rate).
            if let Some(in_r) = self.in_resampler.as_mut() {
                in_r.push_and_process(&self.mono_in[..frames]);
            }
            let n_48k = self
                .in_resampler
                .as_mut()
                .map_or(0, |in_r| in_r.pop_into(&mut self.mono_work));
            let metrics = if n_48k > 0 {
                let m = self.run_engine_rate_chain(n_48k, capture_qpc);
                if let Some(out_r) = self.out_resampler.as_mut() {
                    out_r.push_and_process(&self.mono_work[..n_48k]);
                }
                m
            } else {
                (-120.0, 0.0)
            };
            let popped = self
                .out_resampler
                .as_mut()
                .map_or(0, |out_r| out_r.pop_into(&mut self.mono_in[..frames]));
            if popped < frames {
                let missing = frames - popped;
                if popped > 0 {
                    self.mono_in.copy_within(0..popped, missing);
                }
                self.mono_in[..missing].fill(0.0);
            }
            self.apply_host_fades_to_mono_in(frames);
            for i in 0..frames {
                let s = self.mono_in[i];
                let base = i * channels;
                output[base..base + channels].fill(s);
            }
            metrics
        } else {
            self.mono_work[..frames].copy_from_slice(&self.mono_in[..frames]);
            let metrics = self.run_engine_rate_chain(frames, capture_qpc);
            self.apply_host_fades_to_mono_work(frames);
            for i in 0..frames {
                let s = self.mono_work[i];
                let base = i * channels;
                output[base..base + channels].fill(s);
            }
            metrics
        };

        (tp_peak_db, tp_gr_db)
    }

    #[inline]
    fn apply_host_fades_to_mono_in(&mut self, frames: usize) {
        let buf = &mut self.mono_in[..frames];
        Self::apply_host_fades_fields(
            buf,
            self.transition_fade_total,
            &mut self.transition_fade_remaining,
            self.transition_fade_start,
            &mut self.mute_gain,
            self.mute_step,
            &mut self.last_emitted_mono,
        );
    }

    #[inline]
    fn apply_host_fades_to_mono_work(&mut self, frames: usize) {
        let buf = &mut self.mono_work[..frames];
        Self::apply_host_fades_fields(
            buf,
            self.transition_fade_total,
            &mut self.transition_fade_remaining,
            self.transition_fade_start,
            &mut self.mute_gain,
            self.mute_step,
            &mut self.last_emitted_mono,
        );
    }

    #[inline]
    fn apply_host_fades_fields(
        buf: &mut [f32],
        transition_fade_total: usize,
        transition_fade_remaining: &mut usize,
        transition_fade_start: f32,
        mute_gain: &mut f32,
        mute_step: f32,
        last_emitted_mono: &mut f32,
    ) {
        // Apply smooth 6 ms discontinuity crossfade (suppressor switch / VG click toggle / recovery).
        if *transition_fade_remaining > 0 && !buf.is_empty() {
            let total = transition_fade_total.max(1);
            let count = (*transition_fade_remaining).min(buf.len());
            let elapsed = total.saturating_sub(*transition_fade_remaining);
            for (i, sample) in buf.iter_mut().take(count).enumerate() {
                let t = ((elapsed + i + 1) as f32 / total as f32).clamp(0.0, 1.0);
                let smooth = 0.5 - 0.5 * (core::f32::consts::PI * t).cos();
                *sample = transition_fade_start * (1.0 - smooth) + *sample * smooth;
            }
            *transition_fade_remaining -= count;
        }
        // Apply smooth 1.5 ms unmute ramp when recovering from muted state.
        if *mute_gain < 1.0 {
            for sample in buf.iter_mut() {
                *mute_gain = (*mute_gain + mute_step).min(1.0);
                *sample *= *mute_gain;
            }
        }
        if let Some(&last) = buf.last() {
            *last_emitted_mono = if last.is_finite() { last } else { 0.0 };
        }
    }

    /// Run stages 1..=10 on `self.mono_work[..frames]` at `self.engine_sample_rate`.
    fn run_engine_rate_chain(&mut self, frames: usize, capture_qpc: Option<u64>) -> (f32, f32) {
        // Stage 1: Canonical input pre-filter (38.3 Hz DC blocker + fixed 80 Hz HPF)
        //          and optional adaptive hum/rumble cleanup (Gentle / Strong).
        let adaptive_enabled = self.adaptive_cleanup.mode().is_enabled();
        if adaptive_enabled {
            self.adaptive_cleanup
                .analyze_input(&self.mono_work[..frames]);
        }
        apply_input_pre_filter(
            &mut self.mono_work[..frames],
            &mut self.pre_filter_state,
            &mut self.pre_filter,
            !adaptive_enabled,
        );
        if adaptive_enabled {
            self.adaptive_cleanup
                .process_block(&mut self.mono_work[..frames]);
        }

        // Stage 2: WebRTC AEC3 (only when MFX, enabled, and aux render active).
        if self.is_aec_mfx && self.params.aec_enabled != 0 && self.aux_ring.is_active() {
            self.run_aec3_stage(frames, capture_qpc);
        } else {
            self.last_aec_active = false;
            self.last_aec_erle_db = 0.0;
        }

        // Feed background Silero VAD worker when VAD gate, VoiceGuard speech
        // protection, or Compressor Auto-Makeup requires speech probability.
        let gate_uses_vad = self.params.gate_enabled != 0
            && GateMode::from_u8(self.params.gate_mode).unwrap_or(GateMode::ThresholdOnly)
                != GateMode::ThresholdOnly;
        let auto_makeup_uses_vad =
            self.params.comp_enabled != 0 && self.params.comp_auto_makeup_enabled != 0;
        if gate_uses_vad || self.params.vg_speech_protection_enabled != 0 || auto_makeup_uses_vad {
            let _ = self.neural.vad_ring.push_slice(&self.mono_work[..frames]);
        }

        // Stage 3: Noise Gate (+ cached atomic VAD probability + per-sample GateControl).
        let vad_prob = self.neural.vad_probability();
        let vad_avail = self.neural.is_vad_available();
        self.gate.set_external_vad_probability(vad_prob, vad_avail);
        if self.gate.is_enabled() {
            self.gate.process_block_with_gate_control(
                &mut self.mono_work[..frames],
                &mut self.gate_controls[..frames],
            );
        } else {
            self.gate_controls[..frames].fill(GateControl::BYPASS);
        }

        // Prime non-divisor suppressor FIFO cushion before seeding VoiceGuard
        // dry-reference delay ring so both reflect the exact total suppressor latency.
        if self.active_suppressor != ActiveSuppressor::None
            && !self.ns_cushion_primed
            && self.needs_suppressor_cushion(frames)
        {
            self.ns_out_fifo.clear();
            let _ = self.ns_out_fifo.push_zeros(RNNOISE_FRAME_SIZE);
            self.ns_cushion_primed = true;
            self.ns_cushion_samples = RNNOISE_FRAME_SIZE;
        }

        // Capture delay-aligned dry reference for VoiceGuard speech-protection blend.
        self.mono_dry[..frames].copy_from_slice(&self.mono_work[..frames]);
        self.seed_vg_dry_ring_if_needed();
        if self.vg_dry_ring.remaining() < frames {
            let need = frames.saturating_sub(self.vg_dry_ring.remaining());
            let drop_count = need.min(self.mono_dry_aligned.len());
            let _ = self
                .vg_dry_ring
                .pop_into(&mut self.mono_dry_aligned[..drop_count]);
        }
        let _ = self.vg_dry_ring.push_slice(&self.mono_dry[..frames]);

        // Stage 4: Noise Suppressor (RNNoise / DeepFilterNet3 worker with GateControl).
        self.run_suppressor_stage(frames);

        // Drain delay-aligned dry samples matching the active suppressor latency.
        let dry_target = frames.min(self.mono_dry_aligned.len());
        let dry_popped = self
            .vg_dry_ring
            .pop_into(&mut self.mono_dry_aligned[..dry_target]);
        if dry_popped < dry_target {
            self.mono_dry_aligned[dry_popped..dry_target].fill(0.0);
        }

        // Stage 5: Opt-in VoiceGuard — apply speech-protection dry blend BEFORE
        // `process_block_inplace` so the 2 ms click-ducking lookahead does not
        // misalign dry vs wet.
        let work = &mut self.mono_work[..frames];
        self.voice_guard.apply_speech_protection_blend(
            &self.mono_dry_aligned[..dry_target],
            work,
            vad_prob,
        );
        self.voice_guard.process_block_inplace(work);

        // Smooth any latency step from suppressor or VoiceGuard transitions
        // BEFORE EQ, Compressor, Limiter, and 8x True-Peak Limiter so downstream
        // IIR/FIR stages never ring on a raw waveform discontinuity.
        if self.stage_fade_remaining > 0 && !work.is_empty() {
            let total = self.stage_fade_total.max(1);
            let count = self.stage_fade_remaining.min(work.len());
            let elapsed = total.saturating_sub(self.stage_fade_remaining);
            let start_val = self.stage_fade_start;
            for (i, sample) in work.iter_mut().take(count).enumerate() {
                let t = ((elapsed + i + 1) as f32 / total as f32).clamp(0.0, 1.0);
                let smooth = 0.5 - 0.5 * (core::f32::consts::PI * t).cos();
                *sample = start_val * (1.0 - smooth) + *sample * smooth;
            }
            self.stage_fade_remaining -= count;
        }
        if let Some(&last) = work.last() {
            self.last_post_vg_mono = if last.is_finite() { last } else { 0.0 };
        }

        // Stage 6: De-esser.
        if self.deesser.is_active() {
            self.deesser.process_block_inplace(work);
        }

        // Stage 7: 10-band Correction EQ + 10-band Dynamic Tone EQ.
        if self.correction_eq.is_enabled() {
            self.correction_eq.process_block_inplace(work);
        }
        if self.tone_eq.is_enabled() {
            self.tone_eq.process_block_inplace(work);
        }

        // Stage 8: Compressor (with limiter GR feedback + VAD/gate activity control).
        if self.compressor.is_active() {
            let lim_fb = self
                .limiter
                .current_gain_reduction()
                .abs()
                .max(f64::from(self.last_true_peak_gr_db));
            self.compressor
                .set_limiter_feedback_gain_reduction_db(lim_fb);
            let activity = AutoMakeupActivityInput {
                vad_probability: f64::from(vad_prob),
                vad_reliability: self.neural.vad_reliability(current_tick_ms()),
                noise_floor_db: if self.gate.is_enabled() {
                    f64::from(self.gate.noise_floor())
                } else {
                    -60.0
                },
                live_noise_reliability: if self.gate.is_enabled() {
                    f64::from(self.gate.noise_floor_reliability())
                } else {
                    0.0
                },
            };
            self.compressor
                .process_block_inplace_with_activity_control(work, Some(activity));
        }

        // Stage 9: 2x Oversampled ADAA1 Warmth.
        if self.warmth.is_enabled() {
            self.warmth.process_block_inplace(work);
        }

        // Stage 10: Lookahead Sample Limiter + 8x True-Peak Limiter.
        let mut tp_peak_db = -120.0_f32;
        let mut tp_gr_db = 0.0_f32;
        if self.params.limiter_enabled != 0 {
            self.limiter.process_block_inplace(work);
            if self.params.limiter_careful_output_enabled != 0 {
                let stats = self.true_peak_limiter.process_block_inplace(work);
                if stats.input_true_peak > 1.0e-6 {
                    tp_peak_db = 20.0 * stats.input_true_peak.log10();
                }
                tp_gr_db = stats.max_gain_reduction_db;
            }
        }
        self.last_true_peak_gr_db = tp_gr_db;

        (tp_peak_db, tp_gr_db)
    }

    /// Process 480-sample frames through `Aec3Processor` using the lock-free
    /// `AuxRenderRing`. Zero-latency when `frames` is a multiple of 480.
    fn run_aec3_stage(&mut self, frames: usize, capture_qpc: Option<u64>) {
        let Some(aec) = self.aec3.as_mut() else {
            self.last_aec_active = false;
            return;
        };

        // When fixed delay is disabled (auto-delay), derive a bounded external
        // delay hint from render-vs-capture QPC timestamps if valid.
        if self.params.aec_fixed_delay_ms <= 0.0 {
            let render_qpc = self.aux_ring.last_qpc_time();
            let mut hint_ms: Option<f32> = None;
            if let Some(cap_qpc) = capture_qpc {
                if render_qpc != 0 && cap_qpc > render_qpc && self.qpc_frequency_hz > 0 {
                    let delta_ticks = cap_qpc - render_qpc;
                    let ms = (delta_ticks as f64 * 1000.0) / (self.qpc_frequency_hz as f64);
                    if (1.0..=500.0).contains(&ms) {
                        hint_ms = Some(ms as f32);
                    }
                }
            }
            if let Some(ms) = hint_ms {
                aec.set_fixed_delay_ms(ms);
                self.aec_using_qpc_delay = true;
            } else if self.aec_using_qpc_delay {
                aec.set_fixed_delay_ms(0.0);
                self.aec_using_qpc_delay = false;
            }
        } else {
            self.aec_using_qpc_delay = false;
        }

        let buf = &mut self.mono_work[..frames];

        // Fast zero-latency path when block size matches exact 480-sample framing.
        if buf.len() == AEC3_FRAME_SIZE
            && self.aec_in_fifo.len() == 0
            && self.aec_out_fifo.len() == 0
            && !self.aec_general_primed
        {
            let has_render = self.aux_ring.pop_exact(&mut self.aec_render_frame);
            if has_render {
                aec.analyze_render_frame(&self.aec_render_frame);
            }
            self.aec_capture_frame.copy_from_slice(buf);
            let metrics = aec.process_capture_frame(&mut self.aec_capture_frame, has_render);
            buf.copy_from_slice(&self.aec_capture_frame);
            self.last_aec_erle_db = metrics.erle_db;
            self.last_aec_delay_ms = metrics.delay_ms;
            self.last_aec_active = metrics.active;
            return;
        }

        // General block size path via preallocated FIFOs. Pre-seed one 480-sample
        // frame of silence on entry so non-480 host blocks never splice raw dry
        // samples ahead of delayed wet frames.
        if !self.aec_general_primed {
            self.aec_out_fifo.clear();
            let zeros = [0.0_f32; AEC3_FRAME_SIZE];
            let _ = self.aec_out_fifo.push_slice(&zeros);
            self.aec_general_primed = true;
        }
        let _ = self.aec_in_fifo.push_slice(buf);
        while self.aec_in_fifo.len() >= AEC3_FRAME_SIZE {
            let _ = self.aec_in_fifo.pop_into(&mut self.aec_capture_frame);
            let has_render = self.aux_ring.pop_exact(&mut self.aec_render_frame);
            if has_render {
                aec.analyze_render_frame(&self.aec_render_frame);
            }
            let metrics = aec.process_capture_frame(&mut self.aec_capture_frame, has_render);
            let _ = self.aec_out_fifo.push_slice(&self.aec_capture_frame);
            self.last_aec_erle_db = metrics.erle_db;
            self.last_aec_delay_ms = metrics.delay_ms;
            self.last_aec_active = metrics.active;
        }
        let popped = self.aec_out_fifo.pop_into(buf);
        if popped < buf.len() {
            let missing = buf.len() - popped;
            if popped > 0 {
                buf.copy_within(0..popped, missing);
            }
            buf[..missing].fill(0.0);
        }
    }

    fn run_suppressor_stage(&mut self, frames: usize) {
        if self.active_suppressor == ActiveSuppressor::None {
            return;
        }
        let speech_hint = if self.params.df_voice_hold_enabled != 0 && self.params.gate_enabled != 0
        {
            Some(self.gate_controls[..frames].iter().any(|c| c.open))
        } else {
            None
        };

        let mut is_worker_df = false;
        match self.active_suppressor {
            ActiveSuppressor::None => return,
            ActiveSuppressor::RNNoise => {
                let _ = self.rnnoise.push_controlled_samples(
                    &self.mono_work[..frames],
                    &self.gate_controls[..frames],
                );
                self.rnnoise.process_frames();
                while self.rnnoise.available_samples() > 0 {
                    let read = self.rnnoise.read_samples(&mut self.ns_scratch);
                    if read == 0 {
                        break;
                    }
                    let _ = self.ns_out_fifo.push_slice(&self.ns_scratch[..read]);
                }
            }
            ActiveSuppressor::DeepFilterLl => {
                if let Some(df) = self.df_ll.as_mut() {
                    is_worker_df = df.uses_worker();
                    if let Some(active) = speech_hint {
                        df.set_speech_active_hint(active);
                    } else {
                        df.clear_speech_active_hint();
                    }
                    let _ = df.push_controlled_samples(
                        &self.mono_work[..frames],
                        &self.gate_controls[..frames],
                    );
                    df.process_frames();
                    while df.available_samples() > 0 {
                        let read = df.pop_samples_into(&mut self.ns_scratch);
                        if read == 0 {
                            break;
                        }
                        let _ = self.ns_out_fifo.push_slice(&self.ns_scratch[..read]);
                    }
                } else {
                    return;
                }
            }
            ActiveSuppressor::DeepFilterStd => {
                if let Some(df) = self.df_std.as_mut() {
                    is_worker_df = df.uses_worker();
                    if let Some(active) = speech_hint {
                        df.set_speech_active_hint(active);
                    } else {
                        df.clear_speech_active_hint();
                    }
                    let _ = df.push_controlled_samples(
                        &self.mono_work[..frames],
                        &self.gate_controls[..frames],
                    );
                    df.process_frames();
                    while df.available_samples() > 0 {
                        let read = df.pop_samples_into(&mut self.ns_scratch);
                        if read == 0 {
                            break;
                        }
                        let _ = self.ns_out_fifo.push_slice(&self.ns_scratch[..read]);
                    }
                } else {
                    return;
                }
            }
        }

        // Prevent permanent latency ratcheting in worker mode: if a late worker
        // frame caused excess completed frames to pile up, trim the oldest stale
        // samples back to steady-state target backlog, keep VoiceGuard's dry
        // ring aligned, and arm a smooth 6 ms recovery crossfade.
        if is_worker_df {
            let target_backlog = if frames == DEEPFILTER_FRAME_SIZE && self.ns_cushion_samples == 0
            {
                DEEPFILTER_FRAME_SIZE
            } else {
                frames + self.ns_cushion_samples + (DEEPFILTER_FRAME_SIZE - 1)
            };
            if self.ns_out_fifo.len() > target_backlog {
                let excess = self.ns_out_fifo.len() - target_backlog;
                let dropped = self.ns_out_fifo.drop_front(excess);
                if dropped > 0 {
                    let mut rem = dropped.min(self.vg_dry_ring.len().saturating_sub(frames));
                    while rem > 0 {
                        let chunk = rem.min(self.ns_scratch.len());
                        let popped = self.vg_dry_ring.pop_into(&mut self.ns_scratch[..chunk]);
                        if popped == 0 {
                            break;
                        }
                        rem -= popped;
                    }
                    self.arm_transition_fade();
                }
            }
        }

        let work = &mut self.mono_work[..frames];
        let popped = self.ns_out_fifo.pop_into(&mut self.ns_scratch[..frames]);
        if popped < frames {
            let missing = frames - popped;
            work[..missing].fill(0.0);
            if popped > 0 {
                work[missing..frames].copy_from_slice(&self.ns_scratch[..popped]);
            }
            self.ns_prev_underran = true;
        } else {
            work.copy_from_slice(&self.ns_scratch[..frames]);
            if self.ns_prev_underran {
                self.ns_prev_underran = false;
                self.arm_transition_fade();
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn publish_telemetry(
        &self,
        status: u32,
        input_peak: f32,
        input_rms: f32,
        output_peak: f32,
        output_rms: f32,
        output_true_peak_db: f32,
        true_peak_gr_db: f32,
        dsp_time_us: u64,
    ) {
        let Some(shared) = self.shared_state.as_ref() else {
            return;
        };

        let (df_restores, df_tier, df_stepdowns, ns_backend_avail) = match self.active_suppressor {
            ActiveSuppressor::RNNoise => (0, 0, 0, 1),
            ActiveSuppressor::DeepFilterLl => self.df_ll.as_ref().map_or((0, 0, 0, 0), |df| {
                (
                    df.voice_hold_restore_count(),
                    df.adaptive_ladder_tier() as u8,
                    df.adaptive_stepdown_count(),
                    u8::from(df.is_ffi_available()),
                )
            }),
            ActiveSuppressor::DeepFilterStd => self.df_std.as_ref().map_or((0, 0, 0, 0), |df| {
                (
                    df.voice_hold_restore_count(),
                    match df.adaptive_ladder_tier() {
                        AdaptiveLadderTier::Standard => 0,
                        AdaptiveLadderTier::LowLatency => 1,
                        AdaptiveLadderTier::Bypass => 2,
                    },
                    df.adaptive_stepdown_count(),
                    u8::from(df.is_ffi_available()),
                )
            }),
            ActiveSuppressor::None => (0, 0, 0, 0),
        };

        let telemetry = ApoTelemetry {
            apo_heartbeat_ms: current_tick_ms(),
            boot_id_hash: self.boot_id_hash,
            active_slot: self.active_slot,
            apo_status: status,
            sample_rate: self.sample_rate,
            channels: self.channels,
            fault_count: self.fault_latch.fault_count(),
            non_finite_count: self.fault_latch.non_finite_count(),
            processed_blocks: self.processed_blocks,
            dsp_time_us,
            input_peak,
            input_rms,
            output_peak,
            output_rms,
            output_true_peak_db,
            gate_gain: self.gate.current_gain(),
            comp_gr_db: self.compressor.block_peak_gain_reduction() as f32,
            deesser_gr_db: self.deesser.current_gain_reduction_db(),
            limiter_gr_db: self.limiter.current_gain_reduction() as f32,
            true_peak_gr_db,
            eq_dynamic_gains_db: self.tone_eq.dynamic_gains_db(),
            vad_probability: self.neural.vad_probability(),
            vad_available: u8::from(self.neural.is_vad_available()),
            suppressor_model_active: self.active_suppressor.wire_id(),
            suppressor_backend_available: ns_backend_avail,
            aec_active: u8::from(self.last_aec_active),
            aec_erle_db: self.last_aec_erle_db,
            aec_delay_ms: self.last_aec_delay_ms,
            aec_aux_underruns: self.aux_ring.underruns(),
            df_voice_hold_restores: df_restores,
            df_adaptive_tier: df_tier,
            _pad_df: [0; 7],
            df_adaptive_stepdowns: df_stepdowns,
            vg_click_reduction_db: self.voice_guard.last_click_reduction_db(),
            vg_pop_hpf_hz: self.voice_guard.last_pop_hpf_hz(),
            vg_speech_blend_ratio: self.voice_guard.last_speech_blend_ratio(),
            _pad_tail: 0,
        };
        shared.write_telemetry(&telemetry);
    }
}

#[inline]
fn convert_eq_band(band: ApoEqBand) -> EqBandConfig {
    EqBandConfig {
        filter_type: EqFilterType::from_id(band.filter_type).unwrap_or(EqFilterType::Bell),
        frequency_hz: band.frequency_hz,
        gain_db: band.gain_db,
        q: band.q,
        slope_db_per_octave: band.slope_db_per_octave,
        enabled: band.enabled != 0,
        dynamic_enabled: band.dynamic_enabled != 0,
        dynamic_threshold_db: band.dynamic_threshold_db,
        dynamic_range_db: band.dynamic_range_db,
        dynamic_attack_ms: band.dynamic_attack_ms,
        dynamic_release_ms: band.dynamic_release_ms,
    }
}

#[cfg(test)]
mod remediation_tests {
    use super::*;
    use audioforge_apo_ipc::mapping::MappedApoState;

    fn make_engine(is_aec_mfx: bool) -> (ApoEngine, Arc<MappedApoState>, Arc<AuxRenderRing>) {
        let shared = Arc::new(MappedApoState::new_in_memory());
        let neural = Arc::new(NeuralSharedState::new());
        let aux_ring = Arc::new(AuxRenderRing::default());
        let engine = ApoEngine::new(
            is_aec_mfx,
            neural,
            Arc::clone(&aux_ring),
            Some(Arc::clone(&shared)),
        );
        (engine, shared, aux_ring)
    }

    #[test]
    fn suppressor_partial_buffer_zero_primes_without_dry_wet_splice() {
        let (mut engine, shared, _aux) = make_engine(false);
        let params = ApoParams {
            gate_enabled: 0,
            eq_enabled: 0,
            comp_enabled: 0,
            limiter_enabled: 0,
            deesser_enabled: 0,
            warmth_enabled: 0,
            suppressor_enabled: 1,
            suppressor_model: 0, // RNNoise (480-sample framing)
            ..ApoParams::default()
        };
        shared.write_params(&params);
        engine.lock_for_process(48_000, 1, 256);

        let input: Vec<f32> = (0..256)
            .map(|i| 0.4 * (2.0 * core::f32::consts::PI * 1000.0 * i as f32 / 48_000.0).sin())
            .collect();
        let mut output = vec![9.0_f32; 256];

        // Block 1 (256 < 480): pre-primed 480-sample cushion emits exact silence
        // with zero raw dry leak.
        engine.process_block(&input, &mut output, 256);
        assert!(
            output.iter().all(|&s| s == 0.0),
            "priming block must be zero-filled, not raw dry audio"
        );

        // Block 2 consumes remaining 224 cushion zeros + first 32 wet samples,
        // and from Block 3 onward the FIFO stays continuously full with ZERO
        // mid-stream zero gaps.
        engine.process_block(&input, &mut output, 256);
        assert!(
            output[..224].iter().all(|&s| s == 0.0),
            "remaining cushion prefix must be silence, got {:?}",
            &output[..8]
        );
        for blk in 0..8 {
            engine.process_block(&input, &mut output, 256);
            assert!(
                !engine.ns_prev_underran,
                "cushioned 256-frame RNNoise must never underrun mid-stream (block {blk})"
            );
            assert!(output.iter().all(|s| s.is_finite() && s.abs() <= 1.0));
        }
    }

    #[test]
    fn aec3_partial_buffer_zero_primes_without_dry_wet_splice() {
        let (mut engine, shared, aux_ring) = make_engine(true);
        let params = ApoParams {
            aec_enabled: 1,
            gate_enabled: 0,
            suppressor_enabled: 0,
            eq_enabled: 0,
            comp_enabled: 0,
            limiter_enabled: 0,
            ..ApoParams::default()
        };
        shared.write_params(&params);
        engine.lock_for_process(48_000, 1, 256);
        aux_ring.configure(1, 48_000, 1);

        let input = vec![0.35_f32; 256];
        let mut output = vec![9.0_f32; 256];

        // First non-480 block draws purely from pre-seeded FIFO silence.
        engine.process_block(&input, &mut output, 256);
        assert!(
            output.iter().all(|&s| s == 0.0),
            "AEC3 non-480 priming block must be silence, not raw dry audio"
        );
    }

    #[test]
    fn voice_guard_dry_reference_is_delay_aligned_with_rnnoise() {
        let (mut engine, shared, _aux) = make_engine(false);
        let params = ApoParams {
            gate_enabled: 0,
            eq_enabled: 0,
            comp_enabled: 0,
            limiter_enabled: 0,
            suppressor_enabled: 1,
            suppressor_model: 0, // RNNoise: 480 samples latency
            vg_speech_protection_enabled: 1,
            ..ApoParams::default()
        };
        shared.write_params(&params);
        engine.lock_for_process(48_000, 1, 480);

        let block0: Vec<f32> = (0..480)
            .map(|i| 0.25 * (2.0 * core::f32::consts::PI * 1000.0 * i as f32 / 48_000.0).sin())
            .collect();
        let block1: Vec<f32> = (0..480)
            .map(|i| -0.15 * (2.0 * core::f32::consts::PI * 600.0 * i as f32 / 48_000.0).sin())
            .collect();
        let mut out = vec![0.0_f32; 480];

        // Block 0: aligned dry must be the 480-sample seeded silence.
        engine.process_block(&block0, &mut out, 480);
        assert!(
            engine.mono_dry_aligned_for_test()[..480]
                .iter()
                .all(|&s| s == 0.0),
            "aligned dry on block 0 must be zero-padded for 480-sample RNNoise latency"
        );
        let dry_block0 = engine.mono_dry[..480].to_vec();

        // Block 1: aligned dry must equal block 0's pre-filtered dry samples.
        engine.process_block(&block1, &mut out, 480);
        for (i, &expected) in dry_block0.iter().enumerate() {
            assert!(
                (engine.mono_dry_aligned_for_test()[i] - expected).abs() < 1.0e-6,
                "aligned dry on block 1 sample {i} mismatch: got {}, expected {expected}",
                engine.mono_dry_aligned_for_test()[i],
            );
        }
    }

    #[test]
    fn downmix_modes_max_rms_and_phase_safe_mono() {
        let (mut engine, shared, _aux) = make_engine(false);
        let mut params = ApoParams {
            gate_enabled: 0,
            suppressor_enabled: 0,
            eq_enabled: 0,
            comp_enabled: 0,
            limiter_enabled: 0,
            input_channel_mode: 3, // MaxRms
            ..ApoParams::default()
        };
        shared.write_params(&params);
        engine.lock_for_process(48_000, 2, 16);

        // Left = 0.05, Right = 0.5 -> MaxRms picks Right.
        let mut stereo = vec![0.0_f32; 32];
        for i in 0..16 {
            let phase = (i as f32) * core::f32::consts::TAU / 16.0;
            stereo[i * 2] = 0.05 * phase.sin();
            stereo[i * 2 + 1] = 0.5 * phase.sin();
        }
        let mut out = vec![0.0_f32; 32];
        engine.process_block(&stereo, &mut out, 16);
        for i in 0..16 {
            let expected = stereo[i * 2 + 1];
            assert!(
                (engine.mono_in[i] - expected).abs() < 1.0e-5,
                "MaxRms should pick louder right channel at {i}: expected {expected}, got {}",
                engine.mono_in[i]
            );
        }

        // Anti-phase stereo: Left = +s, Right = -s -> PhaseSafeMono flips R to +s -> avg = +s.
        params.input_channel_mode = 4; // PhaseSafeMono
        shared.write_params(&params);
        for i in 0..16 {
            let phase = (i as f32) * core::f32::consts::TAU / 16.0;
            let s = 0.4 * phase.sin();
            stereo[i * 2] = s;
            stereo[i * 2 + 1] = -s;
        }
        engine.process_block(&stereo, &mut out, 16);
        for i in 0..16 {
            let expected = stereo[i * 2];
            assert!(
                (engine.mono_in[i] - expected).abs() < 1.0e-5,
                "PhaseSafeMono must align anti-phase right channel at {i}: expected {expected}, got {}",
                engine.mono_in[i]
            );
        }
    }

    #[test]
    fn aec3_uses_qpc_delta_hint_when_auto_delay_enabled() {
        let (mut engine, shared, aux_ring) = make_engine(true);
        let params = ApoParams {
            aec_enabled: 1,
            aec_fixed_delay_ms: 0.0, // auto-delay
            gate_enabled: 0,
            suppressor_enabled: 0,
            eq_enabled: 0,
            comp_enabled: 0,
            limiter_enabled: 0,
            ..ApoParams::default()
        };
        shared.write_params(&params);
        engine.lock_for_process(48_000, 1, 480);
        engine.set_qpc_frequency_for_test(10_000_000); // 10 MHz QPC

        aux_ring.configure(1, 48_000, 1);
        let render = [0.1_f32; 480];
        // Render QPC at t = 1_000_000; capture QPC 50 ms later = +500_000 ticks.
        aux_ring.push_interleaved(1, &render, 480, false, Some(1_000_000));

        let capture = vec![0.1_f32; 480];
        let mut out = vec![0.0_f32; 480];
        engine.process_block_with_qpc(&capture, &mut out, 480, Some(1_500_000));
        assert!(engine.aec_using_qpc_delay);
        assert!(engine.last_aec_delay_ms_for_test() >= 0.0);
    }

    #[test]
    fn sync_params_with_seq_never_misses_update_across_seq_advance() {
        let (mut engine, shared, _aux) = make_engine(false);
        let initial = ApoParams {
            gate_enabled: 0,
            suppressor_enabled: 0,
            eq_enabled: 0,
            comp_enabled: 0,
            limiter_enabled: 0,
            ..ApoParams::default()
        };
        shared.write_params(&initial);
        engine.lock_for_process(48_000, 1, 64);
        let initial_seq = shared.state().params_seq.load(Ordering::Acquire);
        assert_eq!(engine.last_params_seq, initial_seq);
        assert_eq!(engine.params.output_muted, 0);

        // Simulate an in-flight writer (odd seq): sync must leave snapshot and seq untouched.
        shared
            .state()
            .params_seq
            .store(initial_seq.wrapping_add(1), Ordering::Release);
        engine.sync_params_wait_free();
        assert_eq!(engine.last_params_seq, initial_seq);
        assert_eq!(engine.params.output_muted, 0);

        // Writer completes with new payload and even seq: sync MUST apply it
        // and store the exact matching sequence number.
        let updated = ApoParams {
            output_muted: 1,
            ..initial
        };
        shared.write_params(&updated);
        let updated_seq = shared.state().params_seq.load(Ordering::Acquire);
        assert_ne!(updated_seq, initial_seq);
        engine.sync_params_wait_free();
        assert_eq!(engine.last_params_seq, updated_seq);
        assert_eq!(engine.params.output_muted, 1);
    }

    #[test]
    fn aux_render_ring_skips_when_producer_or_consumer_lease_is_held() {
        let ring = AuxRenderRing::new(1024);
        ring.configure(3, 48_000, 1);
        let samples = [0.25_f32; 64];

        // While producer_busy is held, concurrent push_interleaved skips safely.
        ring.producer_busy.store(true, Ordering::Release);
        ring.push_interleaved(3, &samples, samples.len(), false, None);
        assert_eq!(ring.available(), 0);
        ring.producer_busy.store(false, Ordering::Release);

        // Uncontended push succeeds.
        ring.push_interleaved(3, &samples, samples.len(), false, None);
        assert_eq!(ring.available(), 64);

        // While consumer_busy is held, concurrent pop_exact returns false safely.
        let mut out = [0.0_f32; 64];
        ring.consumer_busy.store(true, Ordering::Release);
        assert!(!ring.pop_exact(&mut out));
        assert_eq!(ring.available(), 64);
        ring.consumer_busy.store(false, Ordering::Release);

        // Uncontended pop drains the exact queued samples.
        assert!(ring.pop_exact(&mut out));
        assert_eq!(ring.available(), 0);
        assert_eq!(out, samples);
    }

    #[test]
    fn rnnoise_framing_128_192_240_256_320_384_480_512_zero_primes_without_midstream_gaps() {
        let params = ApoParams {
            gate_enabled: 0,
            eq_enabled: 0,
            comp_enabled: 0,
            limiter_enabled: 0,
            deesser_enabled: 0,
            warmth_enabled: 0,
            suppressor_enabled: 1,
            suppressor_model: 0, // RNNoise (480-sample framing)
            ..ApoParams::default()
        };
        for block_size in [128_usize, 192, 240, 256, 320, 384, 480, 512] {
            let (mut engine, shared, _aux) = make_engine(false);
            shared.write_params(&params);
            engine.lock_for_process(48_000, 1, block_size);

            let mut output = vec![9.0_f32; block_size];
            for block in 0..24 {
                let input: Vec<f32> = (0..block_size)
                    .map(|i| {
                        let n = block * block_size + i;
                        0.3 * (2.0 * core::f32::consts::PI * 440.0 * n as f32 / 48_000.0).sin()
                    })
                    .collect();
                engine.process_block(&input, &mut output, block_size);
                assert!(
                    output.iter().all(|s| s.is_finite() && s.abs() <= 1.0),
                    "RNNoise block_size={block_size} block={block} produced non-finite/unbounded output"
                );
                if block == 0 && block_size < RNNOISE_FRAME_SIZE {
                    assert!(
                        output.iter().all(|&s| s == 0.0),
                        "RNNoise block_size={block_size} block 0 must be exact silence"
                    );
                }
                if block >= 4 {
                    assert!(
                        !engine.ns_prev_underran,
                        "RNNoise block_size={block_size} underran mid-stream on block {block}"
                    );
                }
            }
        }
    }

    #[test]
    fn aec3_framing_128_240_256_480_zero_primes_and_stays_finite() {
        let params = ApoParams {
            aec_enabled: 1,
            gate_enabled: 0,
            suppressor_enabled: 0,
            eq_enabled: 0,
            comp_enabled: 0,
            limiter_enabled: 0,
            deesser_enabled: 0,
            warmth_enabled: 0,
            ..ApoParams::default()
        };
        for block_size in [128_usize, 240, 256, 480] {
            let (mut engine, shared, aux_ring) = make_engine(true);
            shared.write_params(&params);
            engine.lock_for_process(48_000, 1, block_size);
            aux_ring.configure(1, 48_000, 1);

            let input = vec![0.35_f32; block_size];
            let render = vec![0.2_f32; block_size];
            let mut output = vec![9.0_f32; block_size];

            for block in 0..12 {
                aux_ring.push_interleaved(1, &render, block_size, false, None);
                engine.process_block(&input, &mut output, block_size);
                assert!(
                    output.iter().all(|s| s.is_finite() && s.abs() <= 1.0),
                    "AEC3 block_size={block_size} block={block} produced non-finite/unbounded output"
                );
                if block == 0 && block_size != AEC3_FRAME_SIZE {
                    assert!(
                        output.iter().all(|&s| s == 0.0),
                        "AEC3 block_size={block_size} priming block must be exact silence, got {:?}",
                        &output[..8.min(block_size)]
                    );
                }
            }
            if block_size == AEC3_FRAME_SIZE {
                assert!(
                    !engine.aec_general_primed,
                    "480-frame AEC3 should stay on zero-latency fast path"
                );
            }
        }
    }

    #[test]
    fn voice_guard_speech_protection_drives_vad_ring_push() {
        let (mut engine, shared, _aux) = make_engine(false);
        let mut params = ApoParams {
            gate_enabled: 0,
            suppressor_enabled: 0,
            eq_enabled: 0,
            comp_enabled: 0,
            limiter_enabled: 0,
            vg_speech_protection_enabled: 0,
            ..ApoParams::default()
        };
        shared.write_params(&params);
        engine.lock_for_process(48_000, 1, 64);

        let input = vec![0.2_f32; 64];
        let mut out = vec![0.0_f32; 64];
        let mut drained = [0.0_f32; 128];

        // With both gate VAD and VoiceGuard speech protection off, nothing is pushed.
        engine.process_block(&input, &mut out, 64);
        assert_eq!(engine.neural.vad_ring.pop_into(&mut drained), 0);

        // Enabling VoiceGuard speech protection alone MUST feed the VAD ring.
        params.vg_speech_protection_enabled = 1;
        shared.write_params(&params);
        engine.process_block(&input, &mut out, 64);
        assert_eq!(engine.neural.vad_ring.pop_into(&mut drained), 64);
    }
}
