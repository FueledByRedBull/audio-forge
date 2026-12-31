//! Fault isolation, `MXCSR` FTZ/DAZ hygiene, and preallocated `input_backup` latch.
//!
//! Every exported DLL entry point and COM vtable method runs inside
//! [`catch_abi_panic`] so a Rust panic can never unwind across C/COM into
//! `audiodg.exe`. Every `APOProcess` and `AcceptInput` invocation wraps DSP
//! work in [`MxcsrGuard`], restoring the caller thread's prior `MXCSR` on drop
//! (including across unwinding).

use core::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::panic::{catch_unwind, AssertUnwindSafe};

/// SSE `MXCSR` Flush-To-Zero bit (bit 15).
pub const MXCSR_FTZ_BIT: u32 = 1 << 15;
/// SSE `MXCSR` Denormals-Are-Zero bit (bit 6).
pub const MXCSR_DAZ_BIT: u32 = 1 << 6;
/// Combined FTZ + DAZ mask enabled during DSP execution.
pub const MXCSR_FTZ_DAZ_MASK: u32 = MXCSR_FTZ_BIT | MXCSR_DAZ_BIT;

#[cfg(target_arch = "x86_64")]
#[inline]
fn read_mxcsr() -> u32 {
    let mut mxcsr: u32 = 0;
    // SAFETY: `stmxcsr` stores the calling thread's 32-bit SSE MXCSR control
    // register into the stack local `mxcsr`.
    unsafe {
        core::arch::asm!(
            "stmxcsr [{}]",
            in(reg) &mut mxcsr,
            options(nostack, preserves_flags),
        );
    }
    mxcsr
}

#[cfg(target_arch = "x86_64")]
#[inline]
unsafe fn write_mxcsr(mxcsr: u32) {
    // SAFETY: Caller guarantees `mxcsr` is a valid MXCSR value for this thread.
    core::arch::asm!(
        "ldmxcsr [{}]",
        in(reg) &mxcsr,
        options(readonly, nostack, preserves_flags),
    );
}

/// RAII guard that enables FTZ and DAZ in `MXCSR` on `x86_64` and restores
/// the exact prior register value on [`Drop`] (including during panics).
///
/// On non-`x86_64` targets this is a zero-cost no-op guard.
pub struct MxcsrGuard {
    #[cfg(target_arch = "x86_64")]
    previous_mxcsr: u32,
}

impl MxcsrGuard {
    /// Save the current thread's `MXCSR` and enable FTZ/DAZ bits.
    #[inline]
    pub fn enter() -> Self {
        #[cfg(target_arch = "x86_64")]
        {
            let previous_mxcsr = read_mxcsr();
            let updated = previous_mxcsr | MXCSR_FTZ_DAZ_MASK;
            if updated != previous_mxcsr {
                // SAFETY: Setting FTZ/DAZ bits on the calling thread's MXCSR is valid.
                unsafe { write_mxcsr(updated) };
            }
            Self { previous_mxcsr }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            Self {}
        }
    }

    /// Saved `MXCSR` value prior to entering the guard (`0` on non-`x86_64`).
    #[inline]
    pub fn previous_mxcsr(&self) -> u32 {
        #[cfg(target_arch = "x86_64")]
        {
            self.previous_mxcsr
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            0
        }
    }
}

impl Drop for MxcsrGuard {
    #[inline]
    fn drop(&mut self) {
        #[cfg(target_arch = "x86_64")]
        {
            // SAFETY: Restores the exact MXCSR value saved in `MxcsrGuard::enter`.
            unsafe { write_mxcsr(self.previous_mxcsr) };
        }
    }
}

/// Read the current thread's `MXCSR` register (`0` on non-`x86_64`).
#[inline]
pub fn current_mxcsr() -> u32 {
    #[cfg(target_arch = "x86_64")]
    {
        read_mxcsr()
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        0
    }
}

/// Run an ABI-boundary closure inside `std::panic::catch_unwind`, returning
/// `fallback` if the closure panics. Prevents unwinding across C/COM frames.
#[inline]
pub fn catch_abi_panic<T, F>(fallback: T, f: F) -> T
where
    F: FnOnce() -> T,
{
    catch_unwind(AssertUnwindSafe(f)).unwrap_or(fallback)
}

/// Preallocated copy of the current `APOProcess` input buffer used to emit
/// bit-exact passthrough audio if DSP panics or fails final sanitization.
pub struct InputBackup {
    samples: Vec<f32>,
    valid_len: usize,
}

impl InputBackup {
    /// Create an empty backup buffer before `LockForProcess`.
    pub fn empty() -> Self {
        Self {
            samples: Vec::new(),
            valid_len: 0,
        }
    }

    /// Preallocate storage for `max_samples = max_frames * channels` outside RT.
    pub fn preallocate(&mut self, max_samples: usize) {
        self.samples.clear();
        if self.samples.capacity() < max_samples {
            self.samples
                .reserve_exact(max_samples - self.samples.capacity());
        }
        self.samples.resize(max_samples, 0.0);
        self.valid_len = 0;
    }

    /// Total preallocated sample capacity.
    #[inline]
    pub fn capacity(&self) -> usize {
        self.samples.len()
    }

    /// Copy valid interleaved input samples into the backup buffer without allocating.
    ///
    /// Returns the number of samples captured (clamped to preallocated capacity).
    #[inline]
    pub fn capture(&mut self, input: &[f32]) -> usize {
        let count = input.len().min(self.samples.len());
        if count > 0 {
            self.samples[..count].copy_from_slice(&input[..count]);
        }
        self.valid_len = count;
        count
    }

    /// Copy the captured input samples directly into `output` without allocating.
    #[inline]
    pub fn restore_to(&self, output: &mut [f32]) -> usize {
        let count = output.len().min(self.valid_len);
        if count > 0 {
            output[..count].copy_from_slice(&self.samples[..count]);
        }
        count
    }

    /// Borrow the currently captured slice.
    #[inline]
    pub fn as_slice(&self) -> &[f32] {
        &self.samples[..self.valid_len]
    }
}

/// Atomic passthrough fault latch and reset-epoch tracker.
///
/// Once tripped, subsequent `APOProcess` invocations pass input straight
/// through until either `params.reset_epoch` advances or `LockForProcess`
/// explicitly clears the latch.
pub struct FaultLatch {
    latched: AtomicBool,
    fault_count: AtomicU64,
    non_finite_count: AtomicU64,
    last_reset_epoch: AtomicU64,
}

impl Default for FaultLatch {
    fn default() -> Self {
        Self::new()
    }
}

impl FaultLatch {
    pub const fn new() -> Self {
        Self {
            latched: AtomicBool::new(false),
            fault_count: AtomicU64::new(0),
            non_finite_count: AtomicU64::new(0),
            last_reset_epoch: AtomicU64::new(0),
        }
    }

    /// Returns `true` when DSP is bypassed in `APO_STATUS_FAULT_PASSTHROUGH`.
    #[inline]
    pub fn is_latched(&self) -> bool {
        self.latched.load(Ordering::Acquire)
    }

    /// Total number of fault-latch trips observed on this APO instance.
    #[inline]
    pub fn fault_count(&self) -> u64 {
        self.fault_count.load(Ordering::Relaxed)
    }

    /// Total number of non-finite samples sanitized or caught on this APO instance.
    #[inline]
    pub fn non_finite_count(&self) -> u64 {
        self.non_finite_count.load(Ordering::Relaxed)
    }

    /// Record sanitized non-finite sample count without tripping the latch.
    #[inline]
    pub fn add_non_finite(&self, count: u64) {
        if count > 0 {
            self.non_finite_count.fetch_add(count, Ordering::Relaxed);
        }
    }

    /// Latch the APO into passthrough mode and increment `fault_count`.
    #[inline]
    pub fn trip(&self) {
        self.fault_count.fetch_add(1, Ordering::Relaxed);
        self.latched.store(true, Ordering::Release);
    }

    /// Clear the fault latch explicitly (called from `LockForProcess`).
    #[inline]
    pub fn clear(&self) {
        self.latched.store(false, Ordering::Release);
    }

    /// Observe `params.reset_epoch`; returns `true` if the epoch advanced and
    /// cleared a previously latched fault.
    #[inline]
    pub fn observe_reset_epoch(&self, epoch: u64) -> bool {
        let prev = self.last_reset_epoch.load(Ordering::Relaxed);
        if epoch != prev {
            self.last_reset_epoch.store(epoch, Ordering::Relaxed);
            if self.latched.swap(false, Ordering::AcqRel) {
                return true;
            }
        }
        false
    }

    /// Sync the baseline `reset_epoch` during initialization/lock without clearing stats.
    #[inline]
    pub fn sync_reset_epoch(&self, epoch: u64) {
        self.last_reset_epoch.store(epoch, Ordering::Relaxed);
    }
}

/// Sanitize interleaved output samples in-place, replacing non-finite values
/// with `0.0` and hard-clamping finite values to `[-1.0, 1.0]`.
///
/// Returns `(non_finite_count, peak_abs, sum_sq)`.
#[inline]
pub fn sanitize_and_measure(samples: &mut [f32]) -> (u64, f32, f64) {
    let mut non_finite = 0_u64;
    let mut peak = 0.0_f32;
    let mut sum_sq = 0.0_f64;

    for sample in samples.iter_mut() {
        let v = *sample;
        let clean = if v.is_finite() {
            v.clamp(-1.0, 1.0)
        } else {
            non_finite = non_finite.saturating_add(1);
            0.0
        };
        *sample = clean;
        let abs = clean.abs();
        if abs > peak {
            peak = abs;
        }
        let d = f64::from(clean);
        sum_sq += d * d;
    }

    (non_finite, peak, sum_sq)
}

/// Measure `(peak_abs, rms)` of a slice without mutating it.
#[inline]
pub fn measure_peak_rms(samples: &[f32]) -> (f32, f32) {
    if samples.is_empty() {
        return (0.0, 0.0);
    }
    let mut peak = 0.0_f32;
    let mut sum_sq = 0.0_f64;
    for &sample in samples {
        let clean = if sample.is_finite() { sample } else { 0.0 };
        let abs = clean.abs();
        if abs > peak {
            peak = abs;
        }
        let d = f64::from(clean);
        sum_sq += d * d;
    }
    let rms = (sum_sq / samples.len() as f64).sqrt() as f32;
    (peak, rms)
}
