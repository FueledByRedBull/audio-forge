//! Digital Signal Processing components (re-exported from `audioforge-dsp`).

pub use audioforge_dsp::biquad;
pub use audioforge_dsp::compressor;
pub use audioforge_dsp::deesser;
pub use audioforge_dsp::eq;
pub use audioforge_dsp::gate;
pub use audioforge_dsp::limiter;
pub use audioforge_dsp::loudness;
pub use audioforge_dsp::noise_suppressor;
#[cfg(any(feature = "deepfilter", feature = "vad"))]
pub use audioforge_dsp::ort_init;
pub use audioforge_dsp::rnnoise;
pub use audioforge_dsp::sha256;
pub use audioforge_dsp::svf;
pub use audioforge_dsp::true_peak;
pub use audioforge_dsp::util;
pub use audioforge_dsp::voice_guard;
pub use audioforge_dsp::warmth;

#[cfg(feature = "vad")]
pub use audioforge_dsp::vad;

#[cfg(feature = "deepfilter")]
pub use audioforge_dsp::deepfilter_ffi;

#[cfg(feature = "deepfilter")]
pub use audioforge_dsp::deepfilter_ort;

pub use audioforge_dsp::biquad::{Biquad, BiquadType};
pub use audioforge_dsp::compressor::{AutoMakeupActivityInput, Compressor};
pub use audioforge_dsp::deesser::DeEsser;
pub use audioforge_dsp::eq::{
    EqBandConfig, EqFilterType, ParametricEQ, DEFAULT_FREQUENCIES, DEFAULT_Q, NUM_BANDS,
    SUPPORTED_PASS_SLOPES_DB_PER_OCTAVE,
};
pub use audioforge_dsp::gate::NoiseGate;
pub use audioforge_dsp::limiter::Limiter;
pub use audioforge_dsp::loudness::{LoudnessError, LoudnessMeter};
pub use audioforge_dsp::noise_suppressor::{NoiseModel, NoiseSuppressionEngine, NoiseSuppressor};
pub use audioforge_dsp::rnnoise::{RNNoiseProcessor, RNNOISE_FRAME_SIZE};
pub use audioforge_dsp::svf::SvfSection;
pub use audioforge_dsp::true_peak::{TruePeakDetector, TruePeakLimiter, TruePeakLimiterBlockStats};
pub use audioforge_dsp::voice_guard::{VoiceGuard, VoiceGuardConfig, CLICK_LOOKAHEAD_MS};
pub use audioforge_dsp::warmth::WarmthProcessor;

#[cfg(feature = "vad")]
pub use audioforge_dsp::vad::{GateMode, VadAutoGate};

#[cfg(feature = "deepfilter")]
pub use audioforge_dsp::deepfilter_ffi::{
    AdaptiveLadderTier, DeepFilterProcessor, DEEPFILTER_FRAME_SIZE,
};

#[cfg(test)]
mod migrated_dsp_tests;
#[cfg(test)]
mod migrated_eq_tests;
