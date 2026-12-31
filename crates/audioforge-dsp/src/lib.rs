#![cfg_attr(test, allow(clippy::float_cmp))]

//! Pure-Rust, Python-free digital signal processing core for AudioForge.
//!
//! Processing chain: input cleanup -> noise gate -> noise suppression ->
//! de-esser -> 10-band EQ -> compressor -> warmth -> sample/true-peak limiter -> output.
//!
//! This crate has zero dependency on `pyo3`, `cpal`, or `python313.dll`, so it
//! can be linked into both `mic_eq_core` (`rust-core`) and `audioforge_apo.dll`
//! (`crates/audioforge-apo`).

pub mod biquad;
pub mod compressor;
pub mod deesser;
pub mod eq;
pub mod gate;
pub mod input_cleanup;
pub mod limiter;
pub mod loudness;
pub mod noise_suppressor;
#[cfg(any(feature = "deepfilter", feature = "vad"))]
pub mod ort_init;
pub mod ranges;
pub mod resampler;
pub mod ring;
pub mod rnnoise;
pub mod rt;
pub mod sha256;
pub mod svf;
pub mod true_peak;
pub mod util;
pub mod voice_guard;
pub mod wake_signal;
pub mod warmth;

#[cfg(feature = "vad")]
pub mod vad;

#[cfg(feature = "deepfilter")]
pub mod deepfilter_ffi;

#[cfg(feature = "deepfilter")]
pub mod deepfilter_ort;

#[cfg(feature = "aec3")]
pub mod aec3;

pub use biquad::{Biquad, BiquadType};
pub use compressor::{AutoMakeupActivityInput, Compressor};
pub use deesser::DeEsser;
pub use eq::{
    EqBandConfig, EqFilterType, ParametricEQ, DEFAULT_FREQUENCIES, DEFAULT_Q, NUM_BANDS,
    SUPPORTED_PASS_SLOPES_DB_PER_OCTAVE,
};
pub use gate::NoiseGate;
pub use input_cleanup::{
    apply_input_pre_filter, dc_block_coeffs, dc_block_response_db, new_input_pre_filter,
    static_input_pre_filter_response_db, AdaptiveInputCleanupState, InputCleanupMode,
    InputPreFilterState, INPUT_DC_BLOCK_CUTOFF_HZ, INPUT_PREFILTER_HZ, INPUT_PREFILTER_Q,
};
pub use limiter::Limiter;
pub use loudness::{LoudnessError, LoudnessMeter};
pub use noise_suppressor::{
    ControlledNoiseSuppressionEngine, ControlledNoiseSuppressor, GateControl, NoiseModel,
    NoiseSuppressionEngine, NoiseSuppressor,
};
pub use resampler::{MonoSincResampler, PRODUCT_RESAMPLER_SINC_LEN, RESAMPLER_CHUNK_SIZE};
pub use ring::{AudioConsumer, AudioProducer, AudioRingBuffer};
pub use rnnoise::{RNNoiseProcessor, RNNOISE_FRAME_SIZE};
pub use rt::{FixedAudioBuffer, FixedAudioRing, TARGET_SAMPLE_RATE};
pub use svf::SvfSection;
pub use true_peak::{TruePeakDetector, TruePeakLimiter, TruePeakLimiterBlockStats};
pub use voice_guard::{VoiceGuard, VoiceGuardConfig, CLICK_LOOKAHEAD_MS};
pub use wake_signal::WakeSignal;
pub use warmth::WarmthProcessor;

#[cfg(feature = "vad")]
pub use vad::{GateMode, VadAutoGate};

#[cfg(feature = "deepfilter")]
pub use deepfilter_ffi::{
    set_worker_thread_hooks, AdaptiveLadderTier, DeepFilterProcessor, WorkerGuard,
    WorkerThreadHooks, DEEPFILTER_FRAME_SIZE,
};

#[cfg(feature = "aec3")]
pub use aec3::{Aec3Metrics, Aec3Processor, AecSuppressionMode, AEC3_FRAME_SIZE, AEC3_SAMPLE_RATE};

#[cfg(test)]
pub(crate) mod test_alloc {
    // This counts Rust global allocations and frees on the calling thread, so
    // dropping a buffer on the RT path is caught like allocating one. Calls
    // made inside foreign libraries are outside this instrumentation.
    use std::alloc::{GlobalAlloc, Layout, System};
    use std::cell::Cell;
    use std::sync::Barrier;
    use std::thread;

    pub struct CountingAllocator;

    thread_local! {
        static COUNTING_ALLOCATIONS: Cell<bool> = const { Cell::new(false) };
        static ALLOCATION_COUNT: Cell<usize> = const { Cell::new(0) };
    }

    unsafe impl GlobalAlloc for CountingAllocator {
        unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
            count_allocation();
            System.alloc(layout)
        }

        unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
            count_allocation();
            System.alloc_zeroed(layout)
        }

        unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
            count_allocation();
            System.realloc(ptr, layout, new_size)
        }

        unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
            count_allocation();
            System.dealloc(ptr, layout);
        }
    }

    #[global_allocator]
    static GLOBAL_ALLOCATOR: CountingAllocator = CountingAllocator;

    fn count_allocation() {
        COUNTING_ALLOCATIONS.with(|enabled| {
            if enabled.get() {
                ALLOCATION_COUNT.with(|count| count.set(count.get().saturating_add(1)));
            }
        });
    }

    struct AllocationScope {
        previous: bool,
        previous_count: usize,
    }

    impl AllocationScope {
        fn enter() -> Self {
            let previous = COUNTING_ALLOCATIONS.with(|enabled| {
                let previous = enabled.get();
                enabled.set(true);
                previous
            });
            let previous_count = ALLOCATION_COUNT.with(|count| {
                let previous_count = count.get();
                count.set(0);
                previous_count
            });
            Self {
                previous,
                previous_count,
            }
        }
    }

    impl Drop for AllocationScope {
        fn drop(&mut self) {
            let nested_count = ALLOCATION_COUNT.with(Cell::get);
            COUNTING_ALLOCATIONS.with(|enabled| enabled.set(self.previous));
            ALLOCATION_COUNT.with(|count| {
                count.set(self.previous_count.saturating_add(nested_count));
            });
        }
    }

    pub fn allocation_count_during(function: impl FnOnce()) -> usize {
        let _scope = AllocationScope::enter();
        function();
        ALLOCATION_COUNT.with(Cell::get)
    }

    pub fn assert_no_allocations(label: &str, function: impl FnOnce()) {
        let allocations = allocation_count_during(function);
        assert_eq!(allocations, 0, "{label} allocated {allocations} time(s)");
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn concurrent_scope_cannot_reset_another_thread() {
            let allocated = std::sync::Arc::new(Barrier::new(2));
            let release = std::sync::Arc::new(Barrier::new(2));
            let thread_allocated = allocated.clone();
            let thread_release = release.clone();
            let handle = thread::spawn(move || {
                let _scope = AllocationScope::enter();
                std::hint::black_box(vec![0_u8; 17]);
                thread_allocated.wait();
                thread_release.wait();
                ALLOCATION_COUNT.with(Cell::get)
            });

            allocated.wait();
            let _other_scope = AllocationScope::enter();
            release.wait();
            assert!(handle.join().unwrap() > 0);
        }

        #[test]
        fn nonallocating_scope_ignores_concurrent_thread_allocations() {
            let start = std::sync::Arc::new(Barrier::new(2));
            let finished = std::sync::Arc::new(Barrier::new(2));
            let thread_start = start.clone();
            let thread_finished = finished.clone();
            let handle = thread::spawn(move || {
                thread_start.wait();
                let count = allocation_count_during(|| {
                    std::hint::black_box(vec![0_u8; 23]);
                });
                thread_finished.wait();
                count
            });

            let main_count = allocation_count_during(|| {
                start.wait();
                finished.wait();
            });

            assert_eq!(main_count, 0);
            assert!(handle.join().unwrap() > 0);
        }

        #[test]
        fn freeing_a_buffer_counts() {
            let buffer = std::hint::black_box(vec![0_u8; 19]);
            let count = allocation_count_during(move || drop(buffer));
            assert!(count > 0);
        }

        #[test]
        fn nested_scope_count_isolated_and_included_by_outer_scope() {
            let outer = allocation_count_during(|| {
                let inner = allocation_count_during(|| {
                    std::hint::black_box(vec![0_u8; 11]);
                });
                assert!(inner > 0);
                std::hint::black_box(vec![0_u8; 13]);
            });

            assert!(outer >= 2);
        }
    }
}

/// Click measurement for transition tests on tone inputs.
#[cfg(test)]
pub(crate) mod test_signal {
    /// What is left of `signal` after the FIR `1 - 2cos(w)z^-1 + z^-2` for each
    /// tone, which cancels a steady sinusoid exactly. A slowly moving gain
    /// leaves a small residual; a step or a restart leaves a large one.
    pub(crate) fn tone_residual(signal: &[f32], tones_hz: &[f64], sample_rate: f64) -> Vec<f64> {
        let mut residual: Vec<f64> = signal.iter().map(|&sample| f64::from(sample)).collect();
        for &tone_hz in tones_hz {
            let c = 2.0 * (std::f64::consts::TAU * tone_hz / sample_rate).cos();
            residual = (2..residual.len())
                .map(|n| residual[n] - c * residual[n - 1] + residual[n - 2])
                .collect();
        }
        residual
    }

    /// Largest residual magnitude among signal samples `start..end`.
    pub(crate) fn max_residual(
        signal: &[f32],
        tones_hz: &[f64],
        sample_rate: f64,
        start: usize,
        end: usize,
    ) -> f64 {
        let offset = 2 * tones_hz.len();
        tone_residual(signal, tones_hz, sample_rate)[start.saturating_sub(offset)..end - offset]
            .iter()
            .fold(0.0, |peak, value| peak.max(value.abs()))
    }

    pub(crate) fn sine(frequency_hz: f64, amplitude: f64, sample_rate: f64, n: usize) -> f32 {
        (amplitude * (std::f64::consts::TAU * frequency_hz * n as f64 / sample_rate).sin()) as f32
    }
}

#[cfg(test)]
pub(crate) mod rt_scan;
