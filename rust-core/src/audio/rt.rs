//! Small bounded helpers for AudioForge-owned real-time regions.
//!
//! RT regions are the CPAL input callback, the CPAL output callback, and the
//! DSP processing loop after its startup allocation phase. Those regions must
//! not grow repo-owned buffers, block on locks, format/log, or call convenience
//! APIs that allocate returned vectors.

use ringbuf::{traits::Split, HeapCons, HeapProd, HeapRb};
use std::sync::atomic::{AtomicU32, Ordering};

#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RtErrorCode {
    None = 0,
    InputStreamError = 1,
    OutputStreamError = 2,
    /// Never stored: a full output queue is reported by the short-write and
    /// recovery counters, and storing it here would overwrite a more serious
    /// code (such as `SuppressorBackendFailed`) and keep the engine-error
    /// warning lit until restart.
    OutputQueueOverflow = 3,
    InputBacklogDropped = 4,
    SuppressorBackendFailed = 5,
    SuppressorNonFinite = 6,
    FixedBufferOverflow = 7,
    InputResamplerFailed = 8,
}

impl RtErrorCode {
    pub fn from_u32(value: u32) -> Self {
        match value {
            1 => Self::InputStreamError,
            2 => Self::OutputStreamError,
            3 => Self::OutputQueueOverflow,
            4 => Self::InputBacklogDropped,
            5 => Self::SuppressorBackendFailed,
            6 => Self::SuppressorNonFinite,
            7 => Self::FixedBufferOverflow,
            8 => Self::InputResamplerFailed,
            _ => Self::None,
        }
    }

    /// A stream or resampler failure, which only a stream restart answers.
    pub fn is_stream_failure(self) -> bool {
        matches!(
            self,
            Self::InputStreamError | Self::OutputStreamError | Self::InputResamplerFailed
        )
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::InputStreamError => "input stream error",
            Self::OutputStreamError => "output stream error",
            Self::OutputQueueOverflow => "output queue overflow",
            Self::InputBacklogDropped => "input backlog dropped",
            Self::SuppressorBackendFailed => "suppressor backend failed",
            Self::SuppressorNonFinite => "suppressor produced non-finite output",
            Self::FixedBufferOverflow => "fixed real-time buffer overflow",
            Self::InputResamplerFailed => "input resampler failed",
        }
    }
}

pub fn store_rt_error(error: &AtomicU32, code: RtErrorCode) {
    error.store(code as u32, Ordering::Relaxed);
}

/// Record a suppressor fault, unless a stream or resampler failure is already
/// recorded. Recovery takes the stored code for the cause: a suppressor code on
/// top of a dead stream would rebuild the engine and never restart the stream.
/// Every writer of a suppressor code goes through here.
pub fn store_suppressor_error(error: &AtomicU32, code: RtErrorCode) {
    let _ = error.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |current| {
        (!RtErrorCode::from_u32(current).is_stream_failure()).then_some(code as u32)
    });
}

pub use audioforge_dsp::rt::{FixedAudioBuffer, FixedAudioRing, TARGET_SAMPLE_RATE};

pub struct RtCommandQueue<T, const N: usize> {
    rb: HeapRb<T>,
}

impl<T, const N: usize> RtCommandQueue<T, N> {
    pub fn new() -> Self {
        Self { rb: HeapRb::new(N) }
    }

    pub fn split(self) -> (HeapProd<T>, HeapCons<T>) {
        self.rb.split()
    }
}

impl<T, const N: usize> Default for RtCommandQueue<T, N> {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ringbuf::traits::{Consumer, Observer, Producer};
    use std::cell::Cell;
    use std::panic::{catch_unwind, AssertUnwindSafe};

    #[test]
    fn input_resampler_failure_has_a_stable_diagnostic_code() {
        assert_eq!(
            RtErrorCode::from_u32(RtErrorCode::InputResamplerFailed as u32),
            RtErrorCode::InputResamplerFailed
        );
        assert_eq!(
            RtErrorCode::InputResamplerFailed.as_str(),
            "input resampler failed"
        );
    }

    #[test]
    fn command_queue_drops_panicking_items_once() {
        struct DropProbe<'a> {
            id: usize,
            panic_at: usize,
            drops: &'a [Cell<usize>; 4],
        }

        impl Drop for DropProbe<'_> {
            fn drop(&mut self) {
                let count = self.drops[self.id].get() + 1;
                self.drops[self.id].set(count);
                if self.id == self.panic_at && count == 1 {
                    panic!("queue element destructor");
                }
            }
        }

        for clear in [false, true] {
            for panic_at in 0..3 {
                let drops = [const { Cell::new(0) }; 4];
                let (mut producer, mut consumer) =
                    RtCommandQueue::<DropProbe<'_>, 3>::new().split();
                for id in 0..3 {
                    assert!(producer
                        .try_push(DropProbe {
                            id,
                            panic_at,
                            drops: &drops
                        })
                        .is_ok());
                }

                assert!(catch_unwind(AssertUnwindSafe(|| {
                    if clear {
                        consumer.clear();
                    } else {
                        consumer.skip(3);
                    }
                }))
                .is_err());
                assert_eq!(consumer.occupied_len(), 2 - panic_at);
                for id in panic_at + 1..3 {
                    assert_eq!(consumer.try_pop().unwrap().id, id);
                }
                assert!(producer
                    .try_push(DropProbe {
                        id: 3,
                        panic_at,
                        drops: &drops
                    })
                    .is_ok());
                drop(producer);
                drop(consumer);
                assert_eq!(drops.map(|count| count.get()), [1; 4]);
            }
        }
    }
}
