//! Shared one-time ONNX Runtime environment initialization.
//!
//! Both Silero VAD and native DeepFilterNet3 (`deepfilter_ort`) share a single
//! process-wide ONNX Runtime environment. Keeping the `OnceLock` here guarantees
//! telemetry is disabled before the first session regardless of which feature or
//! subsystem initializes first.

use std::sync::OnceLock;

use ort::environment::Environment;

pub(crate) const ORT_TELEMETRY_INIT_ERROR: &str =
    "ONNX Runtime was already configured before AudioForge disabled telemetry";

pub(crate) static ORT_TELEMETRY_POLICY: OnceLock<Result<Environment, String>> = OnceLock::new();

pub(crate) fn ensure_ort_telemetry_disabled() -> Result<&'static Environment, String> {
    ORT_TELEMETRY_POLICY
        .get_or_init(|| {
            #[cfg(target_os = "linux")]
            let builder = {
                let path: std::path::PathBuf = match std::env::var("ORT_DYLIB_PATH") {
                    Ok(s) if !s.is_empty() => s,
                    _ => format!(
                        "{}onnxruntime{}",
                        std::env::consts::DLL_PREFIX,
                        std::env::consts::DLL_SUFFIX
                    ),
                }
                .into();
                ort::init_from(&path)
                    .map_err(|err| format!("Failed to load ONNX Runtime library: {err}"))?
            };
            #[cfg(not(target_os = "linux"))]
            let builder = ort::init();

            builder.with_telemetry(false).build().map_err(|err| {
                let message = err.to_string();
                if message.contains("only one environment") {
                    ORT_TELEMETRY_INIT_ERROR.to_string()
                } else {
                    format!("Failed to initialize ONNX Runtime environment: {message}")
                }
            })
        })
        .as_ref()
        .map_err(Clone::clone)
}
