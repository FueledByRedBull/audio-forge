//! Digital Signal Processing components

pub mod biquad;
pub mod compressor;
pub mod deesser;
pub mod eq;
pub mod gate;
pub mod limiter;
pub mod loudness;
pub mod noise_suppressor;
#[cfg(any(feature = "deepfilter", feature = "vad"))]
pub(crate) mod ort_init;
pub mod rnnoise;
pub(crate) mod sha256;
pub mod svf;
pub mod true_peak;
pub mod util;
pub mod voice_guard;
pub mod warmth;

#[cfg(feature = "vad")]
pub mod vad;

#[cfg(feature = "deepfilter")]
pub mod deepfilter_ffi;

#[cfg(feature = "deepfilter")]
pub(crate) mod deepfilter_ort;

pub use biquad::{Biquad, BiquadType};
pub use compressor::{AutoMakeupActivityInput, Compressor};
pub use deesser::DeEsser;
pub use eq::{
    EqBandConfig, EqFilterType, ParametricEQ, DEFAULT_FREQUENCIES, DEFAULT_Q, NUM_BANDS,
    SUPPORTED_PASS_SLOPES_DB_PER_OCTAVE,
};
pub use gate::NoiseGate;
pub use limiter::Limiter;
pub use loudness::{LoudnessError, LoudnessMeter};
pub use noise_suppressor::{NoiseModel, NoiseSuppressionEngine, NoiseSuppressor};
pub use rnnoise::{RNNoiseProcessor, RNNOISE_FRAME_SIZE};
pub use svf::SvfSection;
pub use true_peak::{TruePeakDetector, TruePeakLimiter, TruePeakLimiterBlockStats};
pub use voice_guard::{VoiceGuard, VoiceGuardConfig, CLICK_LOOKAHEAD_MS};
pub use warmth::WarmthProcessor;

#[cfg(feature = "vad")]
pub use vad::{GateMode, VadAutoGate};

#[cfg(feature = "deepfilter")]
pub use deepfilter_ffi::{AdaptiveLadderTier, DeepFilterProcessor, DEEPFILTER_FRAME_SIZE};

#[cfg(test)]
mod migrated_dsp_tests;
#[cfg(test)]
mod migrated_eq_tests;
