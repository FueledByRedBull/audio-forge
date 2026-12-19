//! Pure-Rust stand-in backend for `DeepFilterFFI` whose behaviour belongs to
//! each instance, so a worker thread can drive it without any `unsafe` FFI.
//! A frame comes out halved, and the instance can be told to fail to load, to
//! report another frame length, to fail a frame, to produce a non-finite frame
//! or to hold a frame as a stalled backend would.

use super::*;
use std::sync::atomic::{AtomicBool, AtomicUsize};
use std::sync::OnceLock;
use std::time::Duration;

pub(crate) struct Fake {
    /// Creating the backend fails, as it does for a model the engine rejects.
    pub(crate) fail_create: AtomicBool,
    /// The frame length the backend reports.
    pub(crate) frame_length: AtomicUsize,
    /// Frames from this call on return a NaN SNR.
    pub(crate) fail_from: AtomicU32,
    /// Frames from this call on carry a non-finite sample.
    pub(crate) non_finite_from: AtomicU32,
    /// While set, a frame waits inside the backend.
    pub(crate) hold: AtomicBool,
    /// Milliseconds every frame takes, for a worker that cannot keep up.
    pub(crate) delay_ms: AtomicU32,
    pub(crate) created: AtomicU32,
    pub(crate) started: AtomicU32,
    pub(crate) finished: AtomicU32,
    pub(crate) freed: AtomicBool,
    /// A frame reached the backend with a non-finite sample.
    pub(crate) non_finite_input_seen: AtomicBool,
    /// Last attenuation limit (dB bits) passed to `set_atten_lim`.
    pub(crate) atten_lim_bits: AtomicU32,
}

impl Fake {
    pub(crate) fn new() -> Arc<Self> {
        Arc::new(Self {
            fail_create: AtomicBool::new(false),
            frame_length: AtomicUsize::new(DEEPFILTER_FRAME_SIZE),
            fail_from: AtomicU32::new(u32::MAX),
            non_finite_from: AtomicU32::new(u32::MAX),
            hold: AtomicBool::new(false),
            delay_ms: AtomicU32::new(0),
            created: AtomicU32::new(0),
            started: AtomicU32::new(0),
            finished: AtomicU32::new(0),
            freed: AtomicBool::new(false),
            non_finite_input_seen: AtomicBool::new(false),
            atten_lim_bits: AtomicU32::new(DEFAULT_DEEPFILTER_ATTENUATION_LIMIT_DB.to_bits()),
        })
    }

    pub(super) fn process_frame(
        &self,
        input: &[f32; DEEPFILTER_FRAME_SIZE],
        output: &mut [f32; DEEPFILTER_FRAME_SIZE],
    ) -> f32 {
        let call = self.started.fetch_add(1, Ordering::AcqRel);
        while self.hold.load(Ordering::Acquire) {
            std::thread::sleep(Duration::from_millis(1));
        }
        let delay_ms = self.delay_ms.load(Ordering::Acquire);
        if delay_ms > 0 {
            std::thread::sleep(Duration::from_millis(u64::from(delay_ms)));
        }
        if input.iter().any(|sample| !sample.is_finite()) {
            self.non_finite_input_seen.store(true, Ordering::Release);
        }
        for (out, sample) in output.iter_mut().zip(input) {
            *out = sample * 0.5;
        }
        if call >= self.non_finite_from.load(Ordering::Acquire) {
            output[0] = f32::NAN;
        }
        self.finished.fetch_add(1, Ordering::AcqRel);
        if call >= self.fail_from.load(Ordering::Acquire) {
            f32::NAN
        } else {
            10.0
        }
    }
}

/// A file with `contents` in the temp directory, one per `name` and process.
pub(crate) fn scratch_file(name: &str, contents: &[u8]) -> PathBuf {
    // Test fixture without privileged or secret data.
    // nosemgrep: rust.lang.security.temp-dir.temp-dir
    let dir = std::env::temp_dir();
    let path = dir.join(format!("audioforge-{name}-{}.afdf", std::process::id()));
    std::fs::write(&path, contents).unwrap();
    path
}

/// A file the model lookup accepts; the stand-in never reads it.
fn model_file() -> &'static Path {
    static FILE: OnceLock<PathBuf> = OnceLock::new();
    FILE.get_or_init(|| scratch_file("fake-deepfilter-model", b"not a DeepFilterNet model"))
}

/// A processor on the stand-in backend, answering inline, whatever the backend
/// does. `bundled` hands it the stand-in model file as the app's own model,
/// which the identity check refuses; otherwise the file is an external
/// override, which skips the check.
pub(crate) fn processor_on(
    fake: &Arc<Fake>,
    model: DeepFilterModel,
    strength: f32,
    bundled: bool,
) -> DeepFilterProcessor {
    let app_paths = AppOwnedDeepFilterPaths {
        model: bundled.then(|| model_file().to_path_buf()),
    };
    let external_model = (!bundled).then(model_file);
    let backend = resolve_model_with_identity(model, &app_paths, !bundled, external_model)
        .and_then(|(model_path, identity)| {
            DeepFilterFFI::from_fake(
                Arc::clone(fake),
                DeepFilterRuntimeConfig::default(),
                &model_path,
                identity,
            )
        })
        .map_err(|e| format!("DeepFilterNet init failed: {}", e));
    let strength = Arc::new(AtomicU32::new(strength.to_bits()));
    match backend {
        Ok(df) => DeepFilterProcessor::with_backend(strength, model, Some(df), None),
        Err(load_error) => {
            DeepFilterProcessor::with_backend(strength, model, None, Some(load_error))
        }
    }
}

/// A processor on the stand-in backend that is expected to load, answering
/// inline.
pub(crate) fn inline_processor(
    fake: &Arc<Fake>,
    model: DeepFilterModel,
    strength: f32,
) -> DeepFilterProcessor {
    let processor = processor_on(fake, model, strength, false);
    assert!(
        processor.is_ffi_available(),
        "{:?}",
        processor.backend_error()
    );
    processor
}

/// The same, with the backend on a worker thread.
pub(crate) fn worker_processor(
    fake: &Arc<Fake>,
    model: DeepFilterModel,
    strength: f32,
) -> DeepFilterProcessor {
    let processor = inline_processor(fake, model, strength).with_worker();
    assert!(
        processor.is_ffi_available(),
        "{:?}",
        processor.backend_error()
    );
    processor
}

/// A worker-backed engine for the live loop's tests.
pub(crate) fn worker_engine(
    fake: &Arc<Fake>,
    model: DeepFilterModel,
    strength: f32,
) -> crate::dsp::noise_suppressor::ControlledNoiseSuppressionEngine {
    Box::new(worker_processor(fake, model, strength))
}
