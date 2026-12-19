//! Shared one-time ONNX Runtime environment initialization.
//!
//! Both Silero VAD and native DeepFilterNet3 (`deepfilter_ort`) share a single
//! process-wide ONNX Runtime environment. Keeping the `OnceLock` here guarantees
//! telemetry is disabled before the first session regardless of which feature or
//! subsystem initializes first.

use std::sync::OnceLock;

pub(crate) const ORT_TELEMETRY_INIT_ERROR: &str =
    "ONNX Runtime was already configured before AudioForge disabled telemetry";

pub(crate) static ORT_TELEMETRY_POLICY: OnceLock<Result<(), &'static str>> = OnceLock::new();

pub(crate) fn ensure_ort_telemetry_disabled() -> Result<(), &'static str> {
    *ORT_TELEMETRY_POLICY.get_or_init(|| {
        ort::init()
            .with_telemetry(false)
            .commit()
            .then_some(())
            .ok_or(ORT_TELEMETRY_INIT_ERROR)
    })
}
