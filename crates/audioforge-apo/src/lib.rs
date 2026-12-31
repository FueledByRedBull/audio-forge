//! AudioForge aggregatable Windows capture Audio Processing Object (`audioforge_apo.dll`).
//!
//! Exports both:
//! - `AUDIOFORGE_CAPTURE_APO_CLSID` (`{6C197249-50BC-455B-8911-61A2138AAF52}`):
//!   standard capture APO (`IAudioProcessingObject*`, `IAudioSystemEffects*`).
//! - `AUDIOFORGE_AEC_MFX_APO_CLSID` (`{2FEED7EF-22F4-4656-9008-41FE00A00499}`):
//!   Win11 MFX APO adding `IApoAcousticEchoCancellation`,
//!   `IApoAuxiliaryInputConfiguration`, and `IApoAuxiliaryInputRT`.
//!
//! All pure-Rust DSP, safety, fault-latch, MXCSR, and COM aggregation logic is
//! unit-testable on both Windows and non-Windows targets via the `rlib` target.

pub mod com;
pub mod engine;
pub mod exports;
pub mod neural_loader;
pub mod safety;

#[cfg(test)]
mod tests;

use core::sync::atomic::AtomicU32;

/// Anchor symbol inside `audioforge_apo.dll` passed to
/// `GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS, ...)` so the
/// background ONNX Runtime loader resolves the DLL's own admin-owned directory.
#[cfg(windows)]
pub(crate) static DLL_ANCHOR: u8 = 0;

/// Global count of live COM object instances and `IClassFactory::LockServer` locks.
/// `DllCanUnloadNow` returns `S_OK` only when this count is `0`.
pub(crate) static DLL_LOCK_COUNT: AtomicU32 = AtomicU32::new(0);

/// Current live DLL object/server lock count (diagnostic / test helper).
#[inline]
pub fn dll_lock_count() -> u32 {
    DLL_LOCK_COUNT.load(core::sync::atomic::Ordering::Acquire)
}
