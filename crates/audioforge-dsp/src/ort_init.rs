//! Shared one-time ONNX Runtime environment initialization.
//!
//! Both Silero VAD and native DeepFilterNet3 (`deepfilter_ort`) share a single
//! process-wide ONNX Runtime environment. Keeping the `OnceLock` here guarantees
//! telemetry is disabled before the first session regardless of which feature or
//! subsystem initializes first.

use std::path::Path;
use std::sync::OnceLock;

use ort::environment::{Environment, EnvironmentBuilder};

pub const ORT_TELEMETRY_INIT_ERROR: &str =
    "ONNX Runtime was already configured before AudioForge disabled telemetry";

pub static ORT_TELEMETRY_POLICY: OnceLock<Result<Environment, String>> = OnceLock::new();

fn build_environment(builder: EnvironmentBuilder) -> Result<Environment, String> {
    builder.with_telemetry(false).build().map_err(|err| {
        let message = err.to_string();
        if message.contains("only one environment") {
            ORT_TELEMETRY_INIT_ERROR.to_string()
        } else {
            format!("Failed to initialize ONNX Runtime environment: {message}")
        }
    })
}

/// Initialize the process-wide ONNX Runtime environment from a specific
/// directory (loading `<prefix>onnxruntime<suffix>` when `ort-load-dynamic` or
/// Linux dynamic loading is active, otherwise using the statically linked
/// runtime). Safe to call multiple times; subsequent calls return the cached
/// initialization result.
pub fn init_from_dir(dir: &Path) -> Result<(), String> {
    #[cfg(any(target_os = "linux", feature = "ort-load-dynamic"))]
    {
        let dll_name = format!(
            "{}onnxruntime{}",
            std::env::consts::DLL_PREFIX,
            std::env::consts::DLL_SUFFIX
        );
        let path = dir.join(dll_name);
        ORT_TELEMETRY_POLICY
            .get_or_init(|| {
                let builder = ort::init_from(&path)
                    .map_err(|err| format!("Failed to load ONNX Runtime library: {err}"))?;
                build_environment(builder)
            })
            .as_ref()
            .map(|_| ())
            .map_err(Clone::clone)
    }
    #[cfg(not(any(target_os = "linux", feature = "ort-load-dynamic")))]
    {
        let _ = dir;
        ensure_ort_telemetry_disabled().map(|_| ())
    }
}

pub fn ensure_ort_telemetry_disabled() -> Result<&'static Environment, String> {
    ORT_TELEMETRY_POLICY
        .get_or_init(|| {
            #[cfg(any(target_os = "linux", feature = "ort-load-dynamic"))]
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
            #[cfg(not(any(target_os = "linux", feature = "ort-load-dynamic")))]
            let builder = ort::init();

            build_environment(builder)
        })
        .as_ref()
        .map_err(Clone::clone)
}
