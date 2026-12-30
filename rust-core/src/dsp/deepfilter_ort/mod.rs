//! Stateful DeepFilterNet3 engine backed by ONNX Runtime (`ort`).
//!
//! Loads the `AFDF` v1 binary container produced by `optimize_deepfilter_onnx.py`
//! (zero-copy slice views into the embedded `enc`, `erb_dec`, and `df_dec` ONNX
//! subgraphs) and runs stateful frame-by-frame processing with pre-allocated
//! STFT, rolling spectrum, feature, and recurrent state buffers.

#[allow(dead_code)]
pub mod stft;

#[cfg(test)]
mod tests;

use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};
use std::time::SystemTime;

use ndarray::{Array4, ArrayD, IxDyn};
use ort::session::builder::GraphOptimizationLevel;
use ort::session::{Session, SessionInputValue, SessionInputs};
use ort::value::TensorRef;
use realfft::num_complex::Complex32;

use self::stft::{
    apply_deep_filter, post_filter, DfStft, FFT_SIZE, HOP_SIZE, MIN_NB_ERB_FREQS, NB_DF, NB_ERB,
    SAMPLE_RATE,
};

pub const AFDF_MAGIC: &[u8; 8] = b"AFDF\x00\x01\x00\x00";
pub const AFDF_FORMAT_VERSION: u32 = 1;

/// AudioForge's quiet-mic silence gate threshold (mean-square power per frame).
/// Upstream `libDF` uses `1e-7`, which clips quiet microphones; `1e-12` sits
/// at -120 dBFS.
pub const DEFAULT_SILENCE_SKIP_POWER_FLOOR: f32 = 1e-12;

pub const DEFAULT_MIN_DB_THRESH: f32 = -15.0;
pub const DEFAULT_MAX_DB_ERB_THRESH: f32 = 35.0;
pub const DEFAULT_MAX_DB_DF_THRESH: f32 = 35.0;
pub const DEFAULT_LSNR_HYSTERESIS_DB: f32 = 1.5;

const MAX_META_LEN: usize = 1024 * 1024;
const MAX_STATE_ELEMENTS: usize = 16 * 1024 * 1024;
const MAX_JSON_DEPTH: usize = 16;
const SILENCE_SKIP_FRAMES: usize = 5;

/// Minimum consecutive active-speech frames (~150 ms at 10 ms/frame) before
/// taking or refreshing the Voice Hold recurrent-state snapshot.
pub(crate) const VOICE_HOLD_SNAPSHOT_FRAMES: usize = 15;
/// Consecutive silent frames (~2.0 s at 10 ms/frame) before restoring the
/// snapshotted recurrent state, and interval between subsequent restores.
pub(crate) const VOICE_HOLD_RESTORE_INTERVAL_FRAMES: usize = 200;
/// Conservative mean-square power floor (~-45 dBFS) used when Voice Hold is
/// enabled without an explicit `speech_active` hint.
pub(crate) const VOICE_HOLD_ENERGY_POWER_FLOOR: f32 = 3.162_277_7e-5;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum VoiceHoldAction {
    None,
    Snapshot,
    Restore,
}

/// Preallocated snapshot buffer and frame counters for recurrent-state
/// "Voice Hold". STFT overlap and rolling spectrum buffers are intentionally
/// excluded so transitions remain click-free.
#[derive(Debug, Clone)]
pub(crate) struct VoiceHoldState {
    enabled: bool,
    has_snapshot: bool,
    active_frames: usize,
    silent_frames: usize,
    restore_count: u64,
    enc_snapshot: Vec<ArrayD<f32>>,
    erb_dec_snapshot: Vec<ArrayD<f32>>,
    df_dec_snapshot: Vec<ArrayD<f32>>,
}

impl VoiceHoldState {
    pub(crate) fn new(
        enc_specs: &[StateSpec],
        erb_dec_specs: &[StateSpec],
        df_dec_specs: &[StateSpec],
    ) -> Self {
        Self {
            enabled: false,
            has_snapshot: false,
            active_frames: 0,
            silent_frames: 0,
            restore_count: 0,
            enc_snapshot: alloc_states(enc_specs),
            erb_dec_snapshot: alloc_states(erb_dec_specs),
            df_dec_snapshot: alloc_states(df_dec_specs),
        }
    }

    #[inline]
    pub(crate) fn is_enabled(&self) -> bool {
        self.enabled
    }

    #[inline]
    pub(crate) fn set_enabled(&mut self, enabled: bool) {
        if self.enabled != enabled {
            self.enabled = enabled;
            self.active_frames = 0;
            self.silent_frames = 0;
        }
    }

    #[cfg_attr(not(test), allow(dead_code))]
    #[inline]
    pub(crate) fn has_snapshot(&self) -> bool {
        self.has_snapshot
    }

    #[inline]
    pub(crate) fn restore_count(&self) -> u64 {
        self.restore_count
    }

    pub(crate) fn clear_snapshot(&mut self) {
        self.has_snapshot = false;
        self.active_frames = 0;
        self.silent_frames = 0;
        for state in self
            .enc_snapshot
            .iter_mut()
            .chain(self.erb_dec_snapshot.iter_mut())
            .chain(self.df_dec_snapshot.iter_mut())
        {
            state.fill(0.0);
        }
    }

    #[inline]
    pub(crate) fn observe_frame(&mut self, is_speech: bool) -> VoiceHoldAction {
        if !self.enabled {
            return VoiceHoldAction::None;
        }
        if is_speech {
            self.silent_frames = 0;
            self.active_frames = self.active_frames.saturating_add(1);
            if self.active_frames >= VOICE_HOLD_SNAPSHOT_FRAMES {
                VoiceHoldAction::Snapshot
            } else {
                VoiceHoldAction::None
            }
        } else {
            self.active_frames = 0;
            if !self.has_snapshot {
                return VoiceHoldAction::None;
            }
            self.silent_frames = self.silent_frames.saturating_add(1);
            if self.silent_frames >= VOICE_HOLD_RESTORE_INTERVAL_FRAMES {
                self.silent_frames = 0;
                VoiceHoldAction::Restore
            } else {
                VoiceHoldAction::None
            }
        }
    }

    pub(crate) fn snapshot_from(
        &mut self,
        enc: &[ArrayD<f32>],
        erb_dec: &[ArrayD<f32>],
        df_dec: &[ArrayD<f32>],
    ) -> bool {
        let ok = copy_state_slices(&mut self.enc_snapshot, enc)
            && copy_state_slices(&mut self.erb_dec_snapshot, erb_dec)
            && copy_state_slices(&mut self.df_dec_snapshot, df_dec);
        if ok {
            self.has_snapshot = true;
        }
        ok
    }

    pub(crate) fn restore_into(
        &mut self,
        enc: &mut [ArrayD<f32>],
        erb_dec: &mut [ArrayD<f32>],
        df_dec: &mut [ArrayD<f32>],
    ) -> bool {
        if !self.has_snapshot {
            return false;
        }
        let ok = copy_state_slices(enc, &self.enc_snapshot)
            && copy_state_slices(erb_dec, &self.erb_dec_snapshot)
            && copy_state_slices(df_dec, &self.df_dec_snapshot);
        if ok {
            self.restore_count = self.restore_count.saturating_add(1);
        }
        ok
    }
}

#[inline]
fn copy_state_slices(dst: &mut [ArrayD<f32>], src: &[ArrayD<f32>]) -> bool {
    if dst.len() != src.len() {
        return false;
    }
    for (d, s) in dst.iter_mut().zip(src.iter()) {
        let (Some(d_slice), Some(s_slice)) = (d.as_slice_mut(), s.as_slice()) else {
            return false;
        };
        if d_slice.len() != s_slice.len() {
            return false;
        }
        d_slice.copy_from_slice(s_slice);
    }
    true
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct StateSpec {
    pub input_name: String,
    pub output_name: String,
    pub shape: Vec<usize>,
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct AfdfMetadata {
    pub format_version: u32,
    pub sr: usize,
    pub fft_size: usize,
    pub hop_size: usize,
    pub nb_erb: usize,
    pub min_nb_erb_freqs: usize,
    pub nb_df: usize,
    pub df_order: usize,
    pub conv_lookahead: usize,
    pub df_lookahead: usize,
    pub norm_alpha: f32,
    pub precision: String,
    pub variant: String,
    pub enc_states: Vec<StateSpec>,
    pub erb_dec_states: Vec<StateSpec>,
    pub df_dec_states: Vec<StateSpec>,
}

impl AfdfMetadata {
    pub fn lookahead(&self) -> usize {
        self.conv_lookahead.max(self.df_lookahead)
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.format_version != AFDF_FORMAT_VERSION {
            return Err(format!(
                "Unsupported AFDF format_version {} (expected {AFDF_FORMAT_VERSION})",
                self.format_version
            ));
        }
        if self.sr != SAMPLE_RATE {
            return Err(format!(
                "Unsupported AFDF sample rate {} (expected {SAMPLE_RATE})",
                self.sr
            ));
        }
        if self.fft_size != FFT_SIZE {
            return Err(format!(
                "Unsupported AFDF fft_size {} (expected {FFT_SIZE})",
                self.fft_size
            ));
        }
        if self.hop_size != HOP_SIZE {
            return Err(format!(
                "Unsupported AFDF hop_size {} (expected {HOP_SIZE})",
                self.hop_size
            ));
        }
        if self.nb_erb != NB_ERB {
            return Err(format!(
                "Unsupported AFDF nb_erb {} (expected {NB_ERB})",
                self.nb_erb
            ));
        }
        if self.min_nb_erb_freqs != MIN_NB_ERB_FREQS {
            return Err(format!(
                "Unsupported AFDF min_nb_erb_freqs {} (expected {MIN_NB_ERB_FREQS})",
                self.min_nb_erb_freqs
            ));
        }
        if self.nb_df != NB_DF {
            return Err(format!(
                "Unsupported AFDF nb_df {} (expected {NB_DF})",
                self.nb_df
            ));
        }
        if self.df_order == 0 {
            return Err("Invalid AFDF metadata: df_order must be > 0".to_string());
        }
        let lookahead = self.lookahead();
        if self.df_order.max(lookahead) <= lookahead {
            return Err(format!(
                "Invalid AFDF metadata: df_order ({}) must exceed lookahead ({lookahead})",
                self.df_order
            ));
        }
        if !self.norm_alpha.is_finite() || !(0.0..1.0).contains(&self.norm_alpha) {
            return Err(format!(
                "Invalid AFDF metadata: norm_alpha ({}) must be finite and in [0, 1)",
                self.norm_alpha
            ));
        }
        if self.precision != "fp32" && self.precision != "hybrid_qint8" {
            return Err(format!(
                "Unsupported AFDF precision {:?} (expected \"fp32\" or \"hybrid_qint8\")",
                self.precision
            ));
        }
        if self.variant.is_empty() {
            return Err("Invalid AFDF metadata: variant must be non-empty".to_string());
        }
        validate_state_specs("enc_states", &self.enc_states)?;
        validate_state_specs("erb_dec_states", &self.erb_dec_states)?;
        validate_state_specs("df_dec_states", &self.df_dec_states)?;
        Ok(())
    }
}

fn validate_state_specs(group: &str, specs: &[StateSpec]) -> Result<(), String> {
    let mut inputs = HashSet::with_capacity(specs.len());
    let mut outputs = HashSet::with_capacity(specs.len());
    for (idx, spec) in specs.iter().enumerate() {
        if spec.input_name.is_empty() || spec.output_name.is_empty() {
            return Err(format!(
                "Invalid AFDF {group}[{idx}]: state tensor names must be non-empty"
            ));
        }
        if !inputs.insert(spec.input_name.as_str()) {
            return Err(format!(
                "Invalid AFDF {group}[{idx}]: duplicate state input {:?}",
                spec.input_name
            ));
        }
        if !outputs.insert(spec.output_name.as_str()) {
            return Err(format!(
                "Invalid AFDF {group}[{idx}]: duplicate state output {:?}",
                spec.output_name
            ));
        }
        if spec.shape.is_empty() {
            return Err(format!(
                "Invalid AFDF {group}[{idx}]: shape must be non-empty"
            ));
        }
        let mut elems = 1usize;
        for &dim in &spec.shape {
            if dim == 0 {
                return Err(format!(
                    "Invalid AFDF {group}[{idx}]: shape dimensions must be > 0"
                ));
            }
            elems = elems
                .checked_mul(dim)
                .ok_or_else(|| format!("Invalid AFDF {group}[{idx}]: shape overflows usize"))?;
        }
        if elems > MAX_STATE_ELEMENTS {
            return Err(format!(
                "Invalid AFDF {group}[{idx}]: state tensor too large ({elems} elements)"
            ));
        }
    }
    Ok(())
}

#[derive(Debug, Clone)]
pub(crate) struct AfdfPackage<'a> {
    pub metadata: AfdfMetadata,
    pub enc_onnx: &'a [u8],
    pub erb_dec_onnx: &'a [u8],
    pub df_dec_onnx: &'a [u8],
}

/// Parse and strictly validate an `AFDF` v1 binary container.
pub(crate) fn parse_afdf(bytes: &[u8]) -> Result<AfdfPackage<'_>, String> {
    if bytes.len() < AFDF_MAGIC.len() + 4 {
        return Err("AFDF container truncated before header".to_string());
    }
    if &bytes[..AFDF_MAGIC.len()] != AFDF_MAGIC {
        return Err("Invalid AFDF magic or version header".to_string());
    }

    let mut pos = AFDF_MAGIC.len();
    let meta_bytes = read_chunk(bytes, &mut pos, "metadata", Some(MAX_META_LEN))?;
    let meta_str = std::str::from_utf8(meta_bytes)
        .map_err(|e| format!("AFDF metadata is not valid UTF-8: {e}"))?;
    let metadata = parse_metadata_json(meta_str)?;
    metadata.validate()?;

    let enc_onnx = read_chunk(bytes, &mut pos, "enc.onnx", None)?;
    let erb_dec_onnx = read_chunk(bytes, &mut pos, "erb_dec.onnx", None)?;
    let df_dec_onnx = read_chunk(bytes, &mut pos, "df_dec.onnx", None)?;

    if pos != bytes.len() {
        return Err(format!(
            "AFDF container has {} trailing byte(s)",
            bytes.len() - pos
        ));
    }

    Ok(AfdfPackage {
        metadata,
        enc_onnx,
        erb_dec_onnx,
        df_dec_onnx,
    })
}

fn read_chunk<'a>(
    bytes: &'a [u8],
    pos: &mut usize,
    label: &str,
    max_len: Option<usize>,
) -> Result<&'a [u8], String> {
    let len_end = pos
        .checked_add(4)
        .ok_or_else(|| format!("AFDF length overflow before {label}"))?;
    if len_end > bytes.len() {
        return Err(format!("AFDF container truncated before {label} length"));
    }
    let len = u32::from_le_bytes(
        bytes[*pos..len_end]
            .try_into()
            .map_err(|_| format!("Failed to read {label} length"))?,
    ) as usize;
    *pos = len_end;

    if len == 0 {
        return Err(format!("AFDF {label} chunk is empty"));
    }
    if let Some(limit) = max_len {
        if len > limit {
            return Err(format!(
                "AFDF {label} length {len} exceeds maximum allowed {limit}"
            ));
        }
    }
    let end = pos
        .checked_add(len)
        .ok_or_else(|| format!("AFDF {label} end offset overflow"))?;
    if end > bytes.len() {
        return Err(format!(
            "AFDF container truncated inside {label} (need {len} bytes, have {})",
            bytes.len() - *pos
        ));
    }
    let slice = &bytes[*pos..end];
    *pos = end;
    Ok(slice)
}

/// Decide which enhancement stages run for a given LSNR estimate.
///
/// Returns `(apply_gains, apply_gain_zeros, apply_df)` matching upstream
/// `libDF::DfTract::apply_stages`.
#[inline]
pub(crate) fn apply_stages(
    lsnr: f32,
    min_db_thresh: f32,
    max_db_erb_thresh: f32,
    max_db_df_thresh: f32,
) -> (bool, bool, bool) {
    if lsnr < min_db_thresh {
        // Noise only: apply zero mask, skip both decoders.
        (false, true, false)
    } else if lsnr > max_db_erb_thresh {
        // Clean speech: bypass both enhancement stages.
        (false, false, false)
    } else if lsnr > max_db_df_thresh {
        // Light noise: ERB mask only, skip DF decoder.
        (true, false, false)
    } else {
        // Noisy speech: run both ERB mask and DF decoders.
        (true, false, true)
    }
}

/// Schmitt-trigger state for DeepFilter LSNR stage transitions.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct StageState {
    pub in_gain_zeros: bool,
    pub erb_bypassed: bool,
    pub df_bypassed: bool,
}

/// Decide which enhancement stages run for a given LSNR estimate using
/// Schmitt-trigger hysteresis to prevent frame-to-frame chatter near thresholds.
///
/// Matches [`apply_stages`] outside the `hyst_db` margin around each threshold.
#[inline]
pub(crate) fn apply_stages_with_hysteresis(
    lsnr: f32,
    min_db_thresh: f32,
    max_db_erb_thresh: f32,
    max_db_df_thresh: f32,
    hyst_db: f32,
    prev: StageState,
) -> (StageState, (bool, bool, bool)) {
    let hyst = if hyst_db.is_finite() && hyst_db > 0.0 {
        hyst_db
    } else {
        0.0
    };
    let in_gain_zeros = if prev.in_gain_zeros {
        lsnr < min_db_thresh + hyst
    } else {
        lsnr < min_db_thresh
    };
    let erb_bypassed = if prev.erb_bypassed {
        lsnr > max_db_erb_thresh - hyst
    } else {
        lsnr > max_db_erb_thresh
    };
    let df_bypassed = if prev.df_bypassed {
        lsnr > max_db_df_thresh - hyst
    } else {
        lsnr > max_db_df_thresh
    };
    let next = StageState {
        in_gain_zeros,
        erb_bypassed,
        df_bypassed,
    };
    let decision = if in_gain_zeros {
        // Noise only: apply zero mask, skip both decoders.
        (false, true, false)
    } else if erb_bypassed {
        // Clean speech: bypass both enhancement stages.
        (false, false, false)
    } else {
        // ERB mask active; run DF decoder unless bypassed by high LSNR.
        (true, false, !df_bypassed)
    };
    (next, decision)
}

#[cfg_attr(not(feature = "vad"), allow(dead_code))]
const MAX_POOLED_DEEPFILTERS_PER_KEY: usize = 8;

#[cfg_attr(not(feature = "vad"), allow(dead_code))]
type DeepFilterCacheKey = (PathBuf, u64, Option<SystemTime>);
#[cfg_attr(not(feature = "vad"), allow(dead_code))]
type DeepFilterPool = HashMap<DeepFilterCacheKey, Vec<DeepFilterOrt>>;

#[cfg_attr(not(feature = "vad"), allow(dead_code))]
fn offline_deepfilter_pool() -> &'static Mutex<DeepFilterPool> {
    static POOL: OnceLock<Mutex<DeepFilterPool>> = OnceLock::new();
    POOL.get_or_init(|| Mutex::new(HashMap::new()))
}

/// Borrow a pooled offline [`DeepFilterOrt`] instance keyed by
/// `(canonical_path, file_len, mtime)` so modified or replaced files invalidate
/// cleanly and parallel offline callers run without lock contention during
/// inference. Returns the instance to the pool only when `f` returns `Ok`.
#[cfg_attr(not(feature = "vad"), allow(dead_code))]
pub(crate) fn with_cached_offline_deepfilter<R, F>(
    model_path: &Path,
    atten_lim_db: f32,
    f: F,
) -> Result<R, String>
where
    F: FnOnce(&mut DeepFilterOrt) -> Result<R, String>,
{
    let meta = fs::metadata(model_path)
        .map_err(|e| format!("Failed to read AFDF model {}: {e}", model_path.display()))?;
    let key_path = fs::canonicalize(model_path).unwrap_or_else(|_| model_path.to_path_buf());
    let key: DeepFilterCacheKey = (key_path, meta.len(), meta.modified().ok());

    let cached = {
        let mut pool = offline_deepfilter_pool()
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        pool.get_mut(&key).and_then(Vec::pop)
    };

    let mut df = match cached {
        Some(instance) => instance,
        None => DeepFilterOrt::from_file(model_path)?,
    };
    df.reset();
    df.set_post_filter_beta(0.0);
    df.set_silence_skip_power_floor(DEFAULT_SILENCE_SKIP_POWER_FLOOR);
    df.set_lsnr_thresholds(
        DEFAULT_MIN_DB_THRESH,
        DEFAULT_MAX_DB_ERB_THRESH,
        DEFAULT_MAX_DB_DF_THRESH,
    );
    df.set_atten_lim(atten_lim_db);

    let result = f(&mut df);
    if result.is_ok() {
        let mut pool = offline_deepfilter_pool()
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let entries = pool.entry(key).or_default();
        if entries.len() < MAX_POOLED_DEEPFILTERS_PER_KEY {
            entries.push(df);
        }
    }
    result
}

#[derive(Clone, Copy)]
enum EncInputSource {
    FeatErb,
    FeatSpec,
    State(usize),
}

#[derive(Clone, Copy)]
enum ErbInputSource {
    Emb,
    E3,
    E2,
    E1,
    E0,
    State(usize),
}

#[derive(Clone, Copy)]
enum DfInputSource {
    Emb,
    C0,
    State(usize),
}

struct EncIoLayout {
    inputs: Vec<EncInputSource>,
    out_e0: usize,
    out_e1: usize,
    out_e2: usize,
    out_e3: usize,
    out_emb: usize,
    out_c0: usize,
    out_lsnr: usize,
    out_states: Vec<usize>,
}

struct ErbIoLayout {
    inputs: Vec<ErbInputSource>,
    out_m: usize,
    out_states: Vec<usize>,
}

struct DfIoLayout {
    inputs: Vec<DfInputSource>,
    out_coefs: usize,
    out_states: Vec<usize>,
}

macro_rules! run_session_arity {
    ($session:expr, $make:expr, $err_prefix:expr, $(($var:ident, $idx:literal)),+ $(,)?) => {{
        let mut first_err: Option<String> = None;
        $(
            let $var = if first_err.is_none() {
                match $make($idx) {
                    Ok(value) => Some(value),
                    Err(err) => {
                        first_err = Some(err);
                        None
                    }
                }
            } else {
                None
            };
        )+
        if let Some(err) = first_err {
            Err(err)
        } else if let ($(Some($var),)+) = ($($var,)+) {
            $session
                .run(SessionInputs::ValueArray([$($var),+]))
                .map_err(|e| format!("{}: {e}", $err_prefix))
        } else {
            Err(format!("{}: failed to assemble positional inputs", $err_prefix))
        }
    }};
}

macro_rules! run_session_positional {
    ($session:expr, $len:expr, $make:expr, $err_prefix:expr) => {
        match $len {
            1 => run_session_arity!($session, $make, $err_prefix, (a0, 0)),
            2 => run_session_arity!($session, $make, $err_prefix, (a0, 0), (a1, 1)),
            3 => run_session_arity!($session, $make, $err_prefix, (a0, 0), (a1, 1), (a2, 2)),
            4 => run_session_arity!(
                $session,
                $make,
                $err_prefix,
                (a0, 0),
                (a1, 1),
                (a2, 2),
                (a3, 3)
            ),
            5 => run_session_arity!(
                $session,
                $make,
                $err_prefix,
                (a0, 0),
                (a1, 1),
                (a2, 2),
                (a3, 3),
                (a4, 4)
            ),
            6 => run_session_arity!(
                $session,
                $make,
                $err_prefix,
                (a0, 0),
                (a1, 1),
                (a2, 2),
                (a3, 3),
                (a4, 4),
                (a5, 5)
            ),
            7 => run_session_arity!(
                $session,
                $make,
                $err_prefix,
                (a0, 0),
                (a1, 1),
                (a2, 2),
                (a3, 3),
                (a4, 4),
                (a5, 5),
                (a6, 6)
            ),
            8 => run_session_arity!(
                $session,
                $make,
                $err_prefix,
                (a0, 0),
                (a1, 1),
                (a2, 2),
                (a3, 3),
                (a4, 4),
                (a5, 5),
                (a6, 6),
                (a7, 7)
            ),
            9 => run_session_arity!(
                $session,
                $make,
                $err_prefix,
                (a0, 0),
                (a1, 1),
                (a2, 2),
                (a3, 3),
                (a4, 4),
                (a5, 5),
                (a6, 6),
                (a7, 7),
                (a8, 8)
            ),
            10 => run_session_arity!(
                $session,
                $make,
                $err_prefix,
                (a0, 0),
                (a1, 1),
                (a2, 2),
                (a3, 3),
                (a4, 4),
                (a5, 5),
                (a6, 6),
                (a7, 7),
                (a8, 8),
                (a9, 9)
            ),
            11 => run_session_arity!(
                $session,
                $make,
                $err_prefix,
                (a0, 0),
                (a1, 1),
                (a2, 2),
                (a3, 3),
                (a4, 4),
                (a5, 5),
                (a6, 6),
                (a7, 7),
                (a8, 8),
                (a9, 9),
                (a10, 10)
            ),
            12 => run_session_arity!(
                $session,
                $make,
                $err_prefix,
                (a0, 0),
                (a1, 1),
                (a2, 2),
                (a3, 3),
                (a4, 4),
                (a5, 5),
                (a6, 6),
                (a7, 7),
                (a8, 8),
                (a9, 9),
                (a10, 10),
                (a11, 11)
            ),
            13 => run_session_arity!(
                $session,
                $make,
                $err_prefix,
                (a0, 0),
                (a1, 1),
                (a2, 2),
                (a3, 3),
                (a4, 4),
                (a5, 5),
                (a6, 6),
                (a7, 7),
                (a8, 8),
                (a9, 9),
                (a10, 10),
                (a11, 11),
                (a12, 12)
            ),
            14 => run_session_arity!(
                $session,
                $make,
                $err_prefix,
                (a0, 0),
                (a1, 1),
                (a2, 2),
                (a3, 3),
                (a4, 4),
                (a5, 5),
                (a6, 6),
                (a7, 7),
                (a8, 8),
                (a9, 9),
                (a10, 10),
                (a11, 11),
                (a12, 12),
                (a13, 13)
            ),
            15 => run_session_arity!(
                $session,
                $make,
                $err_prefix,
                (a0, 0),
                (a1, 1),
                (a2, 2),
                (a3, 3),
                (a4, 4),
                (a5, 5),
                (a6, 6),
                (a7, 7),
                (a8, 8),
                (a9, 9),
                (a10, 10),
                (a11, 11),
                (a12, 12),
                (a13, 13),
                (a14, 14)
            ),
            16 => run_session_arity!(
                $session,
                $make,
                $err_prefix,
                (a0, 0),
                (a1, 1),
                (a2, 2),
                (a3, 3),
                (a4, 4),
                (a5, 5),
                (a6, 6),
                (a7, 7),
                (a8, 8),
                (a9, 9),
                (a10, 10),
                (a11, 11),
                (a12, 12),
                (a13, 13),
                (a14, 14),
                (a15, 15)
            ),
            n => {
                let mut values = Vec::with_capacity(n);
                let mut idx = 0usize;
                let mut err_opt: Option<String> = None;
                while idx < n {
                    match $make(idx) {
                        Ok(value) => values.push(value),
                        Err(err) => {
                            err_opt = Some(err);
                            break;
                        }
                    }
                    idx += 1;
                }
                if let Some(err) = err_opt {
                    Err(err)
                } else {
                    $session
                        .run(SessionInputs::<0>::ValueSlice(values.as_slice()))
                        .map_err(|e| format!("{}: {e}", $err_prefix))
                }
            }
        }
    };
}

/// Stateful DeepFilterNet3 processor backed by ONNX Runtime.
pub struct DeepFilterOrt {
    metadata: AfdfMetadata,
    stft: DfStft,
    enc: Session,
    erb_dec: Session,
    df_dec: Session,
    enc_io: EncIoLayout,
    erb_io: ErbIoLayout,
    df_io: DfIoLayout,
    enc_states: Vec<ArrayD<f32>>,
    erb_dec_states: Vec<ArrayD<f32>>,
    df_dec_states: Vec<ArrayD<f32>>,
    feat_erb: Array4<f32>,
    feat_spec: Array4<f32>,
    spec_buf: Vec<Complex32>,
    spec_enh: Vec<Complex32>,
    erb_mask: Vec<f32>,
    df_coefs: Vec<f32>,
    rolling_spec_y: Vec<Vec<Complex32>>,
    rolling_spec_x: Vec<Vec<Complex32>>,
    ring_y_head: usize,
    ring_x_head: usize,
    lookahead: usize,
    atten_lim: Option<f32>,
    post_filter: bool,
    post_filter_beta: f32,
    silence_skip_power_floor: f32,
    min_db_thresh: f32,
    max_db_erb_thresh: f32,
    max_db_df_thresh: f32,
    lsnr_hysteresis_db: f32,
    stage_state: StageState,
    skip_counter: usize,
    voice_hold: VoiceHoldState,
}

impl DeepFilterOrt {
    /// Load a DeepFilterNet3 model from an in-memory `AFDF` v1 container.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        let pkg = parse_afdf(bytes)?;
        let meta = pkg.metadata;

        let env = crate::dsp::ort_init::ensure_ort_telemetry_disabled()?;
        let enc = build_session(env, "enc", pkg.enc_onnx)?;
        let erb_dec = build_session(env, "erb_dec", pkg.erb_dec_onnx)?;
        let df_dec = build_session(env, "df_dec", pkg.df_dec_onnx)?;

        validate_io(
            "enc",
            &enc,
            &["feat_erb", "feat_spec"],
            &["e0", "e1", "e2", "e3", "emb", "c0", "lsnr"],
            &meta.enc_states,
        )?;
        validate_io(
            "erb_dec",
            &erb_dec,
            &["emb", "e3", "e2", "e1", "e0"],
            &["m"],
            &meta.erb_dec_states,
        )?;
        validate_io(
            "df_dec",
            &df_dec,
            &["emb", "c0"],
            &["coefs"],
            &meta.df_dec_states,
        )?;

        let enc_io = EncIoLayout {
            inputs: build_input_sources(
                "enc",
                &enc,
                &meta.enc_states,
                |name| match name {
                    "feat_erb" => Some(EncInputSource::FeatErb),
                    "feat_spec" => Some(EncInputSource::FeatSpec),
                    _ => None,
                },
                EncInputSource::State,
            )?,
            out_e0: find_output_index("enc", &enc, "e0")?,
            out_e1: find_output_index("enc", &enc, "e1")?,
            out_e2: find_output_index("enc", &enc, "e2")?,
            out_e3: find_output_index("enc", &enc, "e3")?,
            out_emb: find_output_index("enc", &enc, "emb")?,
            out_c0: find_output_index("enc", &enc, "c0")?,
            out_lsnr: find_output_index("enc", &enc, "lsnr")?,
            out_states: find_state_output_indices("enc", &enc, &meta.enc_states)?,
        };
        let erb_io = ErbIoLayout {
            inputs: build_input_sources(
                "erb_dec",
                &erb_dec,
                &meta.erb_dec_states,
                |name| match name {
                    "emb" => Some(ErbInputSource::Emb),
                    "e3" => Some(ErbInputSource::E3),
                    "e2" => Some(ErbInputSource::E2),
                    "e1" => Some(ErbInputSource::E1),
                    "e0" => Some(ErbInputSource::E0),
                    _ => None,
                },
                ErbInputSource::State,
            )?,
            out_m: find_output_index("erb_dec", &erb_dec, "m")?,
            out_states: find_state_output_indices("erb_dec", &erb_dec, &meta.erb_dec_states)?,
        };
        let df_io = DfIoLayout {
            inputs: build_input_sources(
                "df_dec",
                &df_dec,
                &meta.df_dec_states,
                |name| match name {
                    "emb" => Some(DfInputSource::Emb),
                    "c0" => Some(DfInputSource::C0),
                    _ => None,
                },
                DfInputSource::State,
            )?,
            out_coefs: find_output_index("df_dec", &df_dec, "coefs")?,
            out_states: find_state_output_indices("df_dec", &df_dec, &meta.df_dec_states)?,
        };

        let n_freqs = meta.fft_size / 2 + 1;
        let lookahead = meta.lookahead();
        let cap_y = meta.df_order + meta.conv_lookahead;
        let cap_x = meta.df_order.max(lookahead);

        let stft = DfStft::new(
            meta.sr,
            meta.fft_size,
            meta.hop_size,
            meta.nb_erb,
            meta.min_nb_erb_freqs,
            meta.nb_df,
        );

        let enc_states = alloc_states(&meta.enc_states);
        let erb_dec_states = alloc_states(&meta.erb_dec_states);
        let df_dec_states = alloc_states(&meta.df_dec_states);
        let voice_hold =
            VoiceHoldState::new(&meta.enc_states, &meta.erb_dec_states, &meta.df_dec_states);

        let feat_erb = Array4::<f32>::zeros((1, 1, 1, meta.nb_erb));
        let feat_spec = Array4::<f32>::zeros((1, 2, 1, meta.nb_df));
        let spec_buf = vec![Complex32::new(0.0, 0.0); n_freqs];
        let spec_enh = vec![Complex32::new(0.0, 0.0); n_freqs];
        let erb_mask = vec![0.0f32; meta.nb_erb];
        let df_coefs = vec![0.0f32; meta.nb_df * meta.df_order * 2];
        let rolling_spec_y = vec![vec![Complex32::new(0.0, 0.0); n_freqs]; cap_y];
        let rolling_spec_x = vec![vec![Complex32::new(0.0, 0.0); n_freqs]; cap_x];

        Ok(Self {
            metadata: meta,
            stft,
            enc,
            erb_dec,
            df_dec,
            enc_io,
            erb_io,
            df_io,
            enc_states,
            erb_dec_states,
            df_dec_states,
            feat_erb,
            feat_spec,
            spec_buf,
            spec_enh,
            erb_mask,
            df_coefs,
            rolling_spec_y,
            rolling_spec_x,
            ring_y_head: 0,
            ring_x_head: 0,
            lookahead,
            atten_lim: None,
            post_filter: false,
            post_filter_beta: 0.0,
            silence_skip_power_floor: DEFAULT_SILENCE_SKIP_POWER_FLOOR,
            min_db_thresh: DEFAULT_MIN_DB_THRESH,
            max_db_erb_thresh: DEFAULT_MAX_DB_ERB_THRESH,
            max_db_df_thresh: DEFAULT_MAX_DB_DF_THRESH,
            lsnr_hysteresis_db: DEFAULT_LSNR_HYSTERESIS_DB,
            stage_state: StageState::default(),
            skip_counter: 0,
            voice_hold,
        })
    }

    /// Load a DeepFilterNet3 model from an `AFDF` v1 container file on disk.
    pub fn from_file(path: &Path) -> Result<Self, String> {
        let bytes = fs::read(path)
            .map_err(|e| format!("Failed to read AFDF model {}: {e}", path.display()))?;
        Self::from_bytes(&bytes)
    }

    #[allow(dead_code)]
    pub fn lookahead_frames(&self) -> usize {
        self.lookahead
    }

    #[allow(dead_code)]
    pub fn variant(&self) -> &str {
        &self.metadata.variant
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub fn precision(&self) -> &str {
        &self.metadata.precision
    }

    pub fn set_atten_lim(&mut self, db: f32) {
        if !db.is_finite() {
            return;
        }
        let lim = db.abs();
        self.atten_lim = if lim >= 100.0 {
            None
        } else if lim < 0.01 {
            Some(1.0)
        } else {
            Some(10.0_f32.powf(-lim / 20.0))
        };
    }

    pub fn set_post_filter_beta(&mut self, beta: f32) {
        if !beta.is_finite() || beta <= 0.0 {
            self.post_filter = false;
            self.post_filter_beta = 0.0;
        } else {
            self.post_filter = true;
            self.post_filter_beta = beta;
        }
    }

    #[allow(dead_code)]
    pub fn set_silence_skip_power_floor(&mut self, floor: f32) {
        if floor.is_finite() && floor >= 0.0 {
            self.silence_skip_power_floor = floor;
        }
    }

    #[allow(dead_code)]
    pub fn set_lsnr_thresholds(&mut self, min_db: f32, max_erb_db: f32, max_df_db: f32) {
        if min_db.is_finite() && max_erb_db.is_finite() && max_df_db.is_finite() {
            self.min_db_thresh = min_db;
            self.max_db_erb_thresh = max_erb_db;
            self.max_db_df_thresh = max_df_db;
        }
    }

    #[allow(dead_code)]
    pub fn set_voice_hold_enabled(&mut self, enabled: bool) {
        self.voice_hold.set_enabled(enabled);
    }

    #[allow(dead_code)]
    pub fn voice_hold_enabled(&self) -> bool {
        self.voice_hold.is_enabled()
    }

    #[allow(dead_code)]
    pub fn voice_hold_restore_count(&self) -> u64 {
        self.voice_hold.restore_count()
    }

    #[allow(dead_code)]
    pub fn apply_stages(&self, lsnr: f32) -> (bool, bool, bool) {
        apply_stages(
            lsnr,
            self.min_db_thresh,
            self.max_db_erb_thresh,
            self.max_db_df_thresh,
        )
    }

    #[cfg_attr(not(feature = "vad"), allow(dead_code))]
    pub fn reset(&mut self) {
        self.stft.reset();
        for state in self
            .enc_states
            .iter_mut()
            .chain(self.erb_dec_states.iter_mut())
            .chain(self.df_dec_states.iter_mut())
        {
            state.fill(0.0);
        }
        self.feat_erb.fill(0.0);
        self.feat_spec.fill(0.0);
        self.spec_buf.fill(Complex32::new(0.0, 0.0));
        self.spec_enh.fill(Complex32::new(0.0, 0.0));
        self.erb_mask.fill(0.0);
        self.df_coefs.fill(0.0);
        for frame in self
            .rolling_spec_y
            .iter_mut()
            .chain(self.rolling_spec_x.iter_mut())
        {
            frame.fill(Complex32::new(0.0, 0.0));
        }
        self.ring_y_head = 0;
        self.ring_x_head = 0;
        self.stage_state = StageState::default();
        self.skip_counter = 0;
        self.voice_hold.clear_snapshot();
    }

    /// Process one 480-sample mono frame at 48 kHz and return the estimated LSNR in dB.
    pub fn process_frame(
        &mut self,
        input: &[f32; HOP_SIZE],
        output: &mut [f32; HOP_SIZE],
    ) -> Result<f32, String> {
        self.process_frame_with_speech(input, output, None)
    }

    /// Process one 480-sample mono frame at 48 kHz with an optional external
    /// speech-activity hint for recurrent-state Voice Hold.
    ///
    /// When Voice Hold is disabled (default), this is bit-identical to
    /// [`Self::process_frame`].
    pub fn process_frame_with_speech(
        &mut self,
        input: &[f32; HOP_SIZE],
        output: &mut [f32; HOP_SIZE],
        speech_active: Option<bool>,
    ) -> Result<f32, String> {
        let mut energy = 0.0f32;
        for &s in input {
            if !s.is_finite() {
                return Err("DeepFilterOrt received non-finite input sample".to_string());
            }
            energy += s * s;
        }
        let mean_power = energy / HOP_SIZE as f32;
        if mean_power < self.silence_skip_power_floor {
            self.skip_counter = self.skip_counter.saturating_add(1);
        } else {
            self.skip_counter = 0;
        }
        if self.skip_counter > SILENCE_SKIP_FRAMES {
            if self.skip_counter == SILENCE_SKIP_FRAMES + 1 {
                self.stft.clear_overlap_mem();
                for frame in self
                    .rolling_spec_y
                    .iter_mut()
                    .chain(self.rolling_spec_x.iter_mut())
                {
                    frame.fill(Complex32::new(0.0, 0.0));
                }
                self.ring_y_head = 0;
                self.ring_x_head = 0;
            }
            if self.voice_hold.is_enabled() {
                let action = self.voice_hold.observe_frame(false);
                if action == VoiceHoldAction::Restore {
                    self.voice_hold.restore_into(
                        &mut self.enc_states,
                        &mut self.erb_dec_states,
                        &mut self.df_dec_states,
                    );
                }
            }
            output.fill(0.0);
            return Ok(self.min_db_thresh);
        }

        // STFT analysis and ring buffer push (newest replaces oldest slot).
        self.stft.analysis(input, &mut self.spec_buf)?;
        let cap_y = self.rolling_spec_y.len();
        self.rolling_spec_y[self.ring_y_head].copy_from_slice(&self.spec_buf);
        self.ring_y_head = (self.ring_y_head + 1) % cap_y;

        let cap_x = self.rolling_spec_x.len();
        self.rolling_spec_x[self.ring_x_head].copy_from_slice(&self.spec_buf);
        self.ring_x_head = (self.ring_x_head + 1) % cap_x;

        if self.atten_lim == Some(1.0) {
            let noisy_offset = self.lookahead.max(self.metadata.df_order) - self.lookahead - 1;
            let noisy_idx = (self.ring_x_head + noisy_offset) % cap_x;
            self.stft
                .synthesis(&self.rolling_spec_x[noisy_idx], output)?;
            if output.iter().any(|s| !s.is_finite()) {
                return Err("DeepFilterOrt produced non-finite output sample".to_string());
            }
            return Ok(self.max_db_erb_thresh);
        }

        // Compute normalized ERB and complex DF input features in-place.
        let alpha = self.metadata.norm_alpha;
        let nb_df = self.metadata.nb_df;
        let erb_slice = self
            .feat_erb
            .as_slice_mut()
            .ok_or_else(|| "feat_erb buffer is not contiguous".to_string())?;
        self.stft.feat_erb(&self.spec_buf, alpha, erb_slice);

        let spec_feat_slice = self
            .feat_spec
            .as_slice_mut()
            .ok_or_else(|| "feat_spec buffer is not contiguous".to_string())?;
        let (feat_re, feat_im) = spec_feat_slice.split_at_mut(nb_df);
        self.stft
            .feat_cplx_t(&self.spec_buf[..nb_df], alpha, feat_re, feat_im);

        // Run encoder with positional stack inputs and keep outputs alive for
        // zero-copy decoder input.
        let enc_out = {
            let feat_erb = &self.feat_erb;
            let feat_spec = &self.feat_spec;
            let enc_states = &self.enc_states;
            let enc_inputs = &self.enc_io.inputs;
            let meta_enc_states = &self.metadata.enc_states;
            let make_enc_input = |idx: usize| match enc_inputs[idx] {
                EncInputSource::FeatErb => Ok(SessionInputValue::from(
                    TensorRef::from_array_view(feat_erb)
                        .map_err(|e| format!("Failed to wrap feat_erb: {e}"))?,
                )),
                EncInputSource::FeatSpec => Ok(SessionInputValue::from(
                    TensorRef::from_array_view(feat_spec)
                        .map_err(|e| format!("Failed to wrap feat_spec: {e}"))?,
                )),
                EncInputSource::State(state_idx) => Ok(SessionInputValue::from(
                    TensorRef::from_array_view(&enc_states[state_idx]).map_err(|e| {
                        format!(
                            "Failed to wrap enc state {}: {e}",
                            meta_enc_states[state_idx].input_name
                        )
                    })?,
                )),
            };
            run_session_positional!(
                &mut self.enc,
                enc_inputs.len(),
                make_enc_input,
                "DeepFilter encoder inference failed"
            )?
        };

        update_states(
            "enc",
            &self.metadata.enc_states,
            &self.enc_io.out_states,
            &mut self.enc_states,
            &enc_out,
        )?;

        let lsnr_val = output_at("encoder", &enc_out, self.enc_io.out_lsnr, "lsnr")?;
        let (_lsnr_shape, lsnr_data) = lsnr_val
            .try_extract_tensor::<f32>()
            .map_err(|e| format!("Failed to extract 'lsnr': {e}"))?;
        let lsnr = lsnr_data
            .first()
            .copied()
            .ok_or_else(|| "DeepFilter encoder returned empty 'lsnr'".to_string())?;
        if !lsnr.is_finite() {
            return Err("DeepFilter encoder returned non-finite 'lsnr'".to_string());
        }

        let (next_stage_state, (apply_gains, apply_gain_zeros, apply_df)) =
            apply_stages_with_hysteresis(
                lsnr,
                self.min_db_thresh,
                self.max_db_erb_thresh,
                self.max_db_df_thresh,
                self.lsnr_hysteresis_db,
                self.stage_state,
            );
        self.stage_state = next_stage_state;
        let emb_val = output_at("encoder", &enc_out, self.enc_io.out_emb, "emb")?;

        let has_gains = if apply_gains {
            let e0 = output_at("encoder", &enc_out, self.enc_io.out_e0, "e0")?;
            let e1 = output_at("encoder", &enc_out, self.enc_io.out_e1, "e1")?;
            let e2 = output_at("encoder", &enc_out, self.enc_io.out_e2, "e2")?;
            let e3 = output_at("encoder", &enc_out, self.enc_io.out_e3, "e3")?;

            let erb_out = {
                let erb_states = &self.erb_dec_states;
                let erb_inputs = &self.erb_io.inputs;
                let meta_erb_states = &self.metadata.erb_dec_states;
                let make_erb_input = |idx: usize| match erb_inputs[idx] {
                    ErbInputSource::Emb => Ok(SessionInputValue::from(emb_val)),
                    ErbInputSource::E3 => Ok(SessionInputValue::from(e3)),
                    ErbInputSource::E2 => Ok(SessionInputValue::from(e2)),
                    ErbInputSource::E1 => Ok(SessionInputValue::from(e1)),
                    ErbInputSource::E0 => Ok(SessionInputValue::from(e0)),
                    ErbInputSource::State(state_idx) => Ok(SessionInputValue::from(
                        TensorRef::from_array_view(&erb_states[state_idx]).map_err(|e| {
                            format!(
                                "Failed to wrap erb_dec state {}: {e}",
                                meta_erb_states[state_idx].input_name
                            )
                        })?,
                    )),
                };
                run_session_positional!(
                    &mut self.erb_dec,
                    erb_inputs.len(),
                    make_erb_input,
                    "DeepFilter ERB decoder inference failed"
                )?
            };

            update_states(
                "erb_dec",
                &self.metadata.erb_dec_states,
                &self.erb_io.out_states,
                &mut self.erb_dec_states,
                &erb_out,
            )?;

            let m_val = output_at("ERB decoder", &erb_out, self.erb_io.out_m, "m")?;
            let (_m_shape, m_data) = m_val
                .try_extract_tensor::<f32>()
                .map_err(|e| format!("Failed to extract 'm': {e}"))?;
            if m_data.len() != self.erb_mask.len() {
                return Err(format!(
                    "DeepFilter ERB mask size mismatch: expected {}, got {}",
                    self.erb_mask.len(),
                    m_data.len()
                ));
            }
            if m_data.iter().any(|v| !v.is_finite()) {
                return Err("DeepFilter ERB decoder returned non-finite mask".to_string());
            }
            self.erb_mask.copy_from_slice(m_data);
            true
        } else if apply_gain_zeros {
            self.erb_mask.fill(0.0);
            true
        } else {
            false
        };

        let has_coefs = if apply_df {
            let c0 = output_at("encoder", &enc_out, self.enc_io.out_c0, "c0")?;
            let df_out = {
                let df_states = &self.df_dec_states;
                let df_inputs = &self.df_io.inputs;
                let meta_df_states = &self.metadata.df_dec_states;
                let make_df_input = |idx: usize| match df_inputs[idx] {
                    DfInputSource::Emb => Ok(SessionInputValue::from(emb_val)),
                    DfInputSource::C0 => Ok(SessionInputValue::from(c0)),
                    DfInputSource::State(state_idx) => Ok(SessionInputValue::from(
                        TensorRef::from_array_view(&df_states[state_idx]).map_err(|e| {
                            format!(
                                "Failed to wrap df_dec state {}: {e}",
                                meta_df_states[state_idx].input_name
                            )
                        })?,
                    )),
                };
                run_session_positional!(
                    &mut self.df_dec,
                    df_inputs.len(),
                    make_df_input,
                    "DeepFilter DF decoder inference failed"
                )?
            };

            update_states(
                "df_dec",
                &self.metadata.df_dec_states,
                &self.df_io.out_states,
                &mut self.df_dec_states,
                &df_out,
            )?;

            let coefs_val = output_at("DF decoder", &df_out, self.df_io.out_coefs, "coefs")?;
            let (_c_shape, c_data) = coefs_val
                .try_extract_tensor::<f32>()
                .map_err(|e| format!("Failed to extract 'coefs': {e}"))?;
            if c_data.len() != self.df_coefs.len() {
                return Err(format!(
                    "DeepFilter coefs size mismatch: expected {}, got {}",
                    self.df_coefs.len(),
                    c_data.len()
                ));
            }
            if c_data.iter().any(|v| !v.is_finite()) {
                return Err("DeepFilter DF decoder returned non-finite coefs".to_string());
            }
            self.df_coefs.copy_from_slice(c_data);
            true
        } else {
            false
        };

        // Release encoder outputs borrow before mutating rolling spectrum buffers.
        drop(enc_out);

        let y_idx = (self.ring_y_head + self.metadata.df_order - 1) % cap_y;
        if has_gains {
            self.stft
                .apply_mask(&mut self.rolling_spec_y[y_idx], &self.erb_mask);
        }

        self.spec_enh.copy_from_slice(&self.rolling_spec_y[y_idx]);
        if has_coefs {
            apply_deep_filter(
                &self.rolling_spec_x,
                self.ring_x_head,
                &self.df_coefs,
                nb_df,
                self.metadata.df_order,
                &mut self.spec_enh,
            );
        }

        let noisy_offset = self.lookahead.max(self.metadata.df_order) - self.lookahead - 1;
        let noisy_idx = (self.ring_x_head + noisy_offset) % cap_x;
        let spec_noisy = &self.rolling_spec_x[noisy_idx];

        if apply_gains && self.post_filter {
            post_filter(spec_noisy, &mut self.spec_enh, self.post_filter_beta);
        }

        if let Some(lim) = self.atten_lim {
            let one_minus_lim = 1.0 - lim;
            for (enh, &noisy) in self.spec_enh.iter_mut().zip(spec_noisy.iter()) {
                *enh = *enh * one_minus_lim + noisy * lim;
            }
        }

        self.stft.synthesis(&self.spec_enh, output)?;
        if output.iter().any(|s| !s.is_finite()) {
            return Err("DeepFilterOrt produced non-finite output sample".to_string());
        }

        if self.voice_hold.is_enabled() {
            let is_speech = speech_active.unwrap_or(mean_power >= VOICE_HOLD_ENERGY_POWER_FLOOR);
            match self.voice_hold.observe_frame(is_speech) {
                VoiceHoldAction::None => {}
                VoiceHoldAction::Snapshot => {
                    self.voice_hold.snapshot_from(
                        &self.enc_states,
                        &self.erb_dec_states,
                        &self.df_dec_states,
                    );
                }
                VoiceHoldAction::Restore => {
                    self.voice_hold.restore_into(
                        &mut self.enc_states,
                        &mut self.erb_dec_states,
                        &mut self.df_dec_states,
                    );
                }
            }
        }

        Ok(lsnr)
    }
}

fn alloc_states(specs: &[StateSpec]) -> Vec<ArrayD<f32>> {
    specs
        .iter()
        .map(|s| ArrayD::<f32>::zeros(IxDyn(&s.shape)))
        .collect()
}

#[inline]
fn output_at<'a>(
    stage: &str,
    outputs: &'a ort::session::SessionOutputs<'_>,
    index: usize,
    label: &str,
) -> Result<&'a ort::value::DynValue, String> {
    if index < outputs.len() {
        Ok(&outputs[index])
    } else {
        Err(format!(
            "DeepFilter {stage} output index {index} ({label}) out of bounds (len={})",
            outputs.len()
        ))
    }
}

fn update_states(
    stage: &str,
    specs: &[StateSpec],
    out_indices: &[usize],
    buffers: &mut [ArrayD<f32>],
    outputs: &ort::session::SessionOutputs<'_>,
) -> Result<(), String> {
    for ((spec, &out_idx), buf) in specs.iter().zip(out_indices.iter()).zip(buffers.iter_mut()) {
        let out_val = output_at(stage, outputs, out_idx, spec.output_name.as_str())?;
        let (_shape, data) = out_val.try_extract_tensor::<f32>().map_err(|e| {
            format!(
                "Failed to extract {stage} state output {:?}: {e}",
                spec.output_name
            )
        })?;
        let dst = buf
            .as_slice_mut()
            .ok_or_else(|| format!("DeepFilter {stage} state buffer is not contiguous"))?;
        if data.len() != dst.len() {
            return Err(format!(
                "DeepFilter {stage} state {:?} size mismatch: expected {}, got {}",
                spec.output_name,
                dst.len(),
                data.len()
            ));
        }
        dst.copy_from_slice(data);
    }
    Ok(())
}

fn build_session(
    env: &ort::environment::Environment,
    name: &str,
    model_bytes: &[u8],
) -> Result<Session, String> {
    Session::builder(env)
        .map_err(|e| format!("Failed to create {name} session builder: {e}"))?
        .with_optimization_level(GraphOptimizationLevel::Level3)
        .map_err(|e| format!("Failed to set {name} optimization level: {e}"))?
        .with_intra_threads(1)
        .map_err(|e| format!("Failed to set {name} intra threads: {e}"))?
        .with_inter_threads(1)
        .map_err(|e| format!("Failed to set {name} inter threads: {e}"))?
        .with_intra_op_spinning(false)
        .map_err(|e| format!("Failed to disable {name} intra-op spinning: {e}"))?
        .with_inter_op_spinning(false)
        .map_err(|e| format!("Failed to disable {name} inter-op spinning: {e}"))?
        .with_flush_to_zero()
        .map_err(|e| format!("Failed to enable {name} flush-to-zero: {e}"))?
        .with_memory_pattern(true)
        .map_err(|e| format!("Failed to set {name} memory pattern: {e}"))?
        .commit_from_memory(model_bytes)
        .map_err(|e| format!("Failed to load {name} ONNX model: {e}"))
}

fn build_input_sources<T>(
    stage: &str,
    session: &Session,
    states: &[StateSpec],
    map_required: impl Fn(&str) -> Option<T>,
    map_state: impl Fn(usize) -> T,
) -> Result<Vec<T>, String> {
    let mut state_index_by_name = HashMap::with_capacity(states.len());
    for (idx, spec) in states.iter().enumerate() {
        state_index_by_name.insert(spec.input_name.as_str(), idx);
    }
    let mut sources = Vec::with_capacity(session.inputs().len());
    for input in session.inputs() {
        let name = input.name();
        if let Some(src) = map_required(name) {
            sources.push(src);
        } else if let Some(&idx) = state_index_by_name.get(name) {
            sources.push(map_state(idx));
        } else {
            return Err(format!(
                "DeepFilter {stage} model has unexpected input {name:?}"
            ));
        }
    }
    Ok(sources)
}

fn find_output_index(stage: &str, session: &Session, name: &str) -> Result<usize, String> {
    session
        .outputs()
        .iter()
        .position(|o| o.name() == name)
        .ok_or_else(|| format!("DeepFilter {stage} model missing required output {name:?}"))
}

fn find_state_output_indices(
    stage: &str,
    session: &Session,
    states: &[StateSpec],
) -> Result<Vec<usize>, String> {
    states
        .iter()
        .map(|spec| {
            session
                .outputs()
                .iter()
                .position(|o| o.name() == spec.output_name.as_str())
                .ok_or_else(|| {
                    format!(
                        "DeepFilter {stage} model missing state output {:?}",
                        spec.output_name
                    )
                })
        })
        .collect()
}

fn validate_io(
    stage: &str,
    session: &Session,
    required_inputs: &[&str],
    required_outputs: &[&str],
    states: &[StateSpec],
) -> Result<(), String> {
    let actual_inputs: HashSet<&str> = session.inputs().iter().map(|i| i.name()).collect();
    let actual_outputs: HashSet<&str> = session.outputs().iter().map(|o| o.name()).collect();

    for &name in required_inputs {
        if !actual_inputs.contains(name) {
            return Err(format!(
                "DeepFilter {stage} model missing required input {name:?}"
            ));
        }
    }
    for &name in required_outputs {
        if !actual_outputs.contains(name) {
            return Err(format!(
                "DeepFilter {stage} model missing required output {name:?}"
            ));
        }
    }
    for state in states {
        if !actual_inputs.contains(state.input_name.as_str()) {
            return Err(format!(
                "DeepFilter {stage} model missing state input {:?}",
                state.input_name
            ));
        }
        if !actual_outputs.contains(state.output_name.as_str()) {
            return Err(format!(
                "DeepFilter {stage} model missing state output {:?}",
                state.output_name
            ));
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Minimal strict JSON parser for AFDF v1 metadata (zero external crates).
// ---------------------------------------------------------------------------

struct JsonParser<'a> {
    src: &'a [u8],
    pos: usize,
}

impl<'a> JsonParser<'a> {
    fn new(input: &'a str) -> Self {
        Self {
            src: input.as_bytes(),
            pos: 0,
        }
    }

    fn skip_ws(&mut self) {
        while let Some(&b) = self.src.get(self.pos) {
            if matches!(b, b' ' | b'\t' | b'\r' | b'\n') {
                self.pos += 1;
            } else {
                break;
            }
        }
    }

    fn peek(&mut self) -> Option<u8> {
        self.skip_ws();
        self.src.get(self.pos).copied()
    }

    fn expect_byte(&mut self, expected: u8) -> Result<(), String> {
        match self.peek() {
            Some(b) if b == expected => {
                self.pos += 1;
                Ok(())
            }
            Some(b) => Err(format!(
                "Malformed AFDF JSON at byte {}: expected '{}', got '{}'",
                self.pos, expected as char, b as char
            )),
            None => Err(format!(
                "Malformed AFDF JSON: unexpected EOF, expected '{}'",
                expected as char
            )),
        }
    }

    fn parse_string(&mut self) -> Result<String, String> {
        self.expect_byte(b'"')?;
        let mut out = String::new();
        while let Some(&b) = self.src.get(self.pos) {
            self.pos += 1;
            match b {
                b'"' => return Ok(out),
                b'\\' => {
                    let esc = *self
                        .src
                        .get(self.pos)
                        .ok_or_else(|| "Unterminated JSON escape sequence".to_string())?;
                    self.pos += 1;
                    match esc {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\u{0008}'),
                        b'f' => out.push('\u{000C}'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        _ => {
                            return Err(format!(
                                "Unsupported JSON escape '\\{}' at byte {}",
                                esc as char, self.pos
                            ))
                        }
                    }
                }
                0x00..=0x1F => {
                    return Err(format!(
                        "Unescaped control character in JSON string at byte {}",
                        self.pos
                    ))
                }
                b if b.is_ascii() => out.push(b as char),
                _ => {
                    return Err(format!(
                        "Non-ASCII byte in JSON string at byte {}",
                        self.pos - 1
                    ))
                }
            }
        }
        Err("Unterminated JSON string".to_string())
    }

    fn parse_number_token(&mut self) -> Result<&'a str, String> {
        self.skip_ws();
        let start = self.pos;
        if self.src.get(self.pos) == Some(&b'-') {
            self.pos += 1;
        }
        let digits_start = self.pos;
        while let Some(&b) = self.src.get(self.pos) {
            if b.is_ascii_digit() {
                self.pos += 1;
            } else {
                break;
            }
        }
        if self.pos == digits_start {
            return Err(format!("Expected JSON number at byte {start}"));
        }
        if self.src.get(self.pos) == Some(&b'.') {
            self.pos += 1;
            let frac_start = self.pos;
            while let Some(&b) = self.src.get(self.pos) {
                if b.is_ascii_digit() {
                    self.pos += 1;
                } else {
                    break;
                }
            }
            if self.pos == frac_start {
                return Err(format!(
                    "Expected fractional digits in JSON number at byte {}",
                    self.pos
                ));
            }
        }
        if matches!(self.src.get(self.pos), Some(b'e' | b'E')) {
            self.pos += 1;
            if matches!(self.src.get(self.pos), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            let exp_start = self.pos;
            while let Some(&b) = self.src.get(self.pos) {
                if b.is_ascii_digit() {
                    self.pos += 1;
                } else {
                    break;
                }
            }
            if self.pos == exp_start {
                return Err(format!(
                    "Expected exponent digits in JSON number at byte {}",
                    self.pos
                ));
            }
        }
        std::str::from_utf8(&self.src[start..self.pos])
            .map_err(|_| "Invalid UTF-8 in JSON number".to_string())
    }

    fn parse_usize(&mut self, field: &str) -> Result<usize, String> {
        let tok = self.parse_number_token()?;
        tok.parse::<usize>().map_err(|_| {
            format!("AFDF metadata field '{field}' must be a non-negative integer, got {tok:?}")
        })
    }

    fn parse_u32(&mut self, field: &str) -> Result<u32, String> {
        let tok = self.parse_number_token()?;
        tok.parse::<u32>()
            .map_err(|_| format!("AFDF metadata field '{field}' must be a u32, got {tok:?}"))
    }

    fn parse_f32(&mut self, field: &str) -> Result<f32, String> {
        let tok = self.parse_number_token()?;
        tok.parse::<f32>()
            .map_err(|_| format!("AFDF metadata field '{field}' must be a float, got {tok:?}"))
    }

    fn parse_shape(&mut self) -> Result<Vec<usize>, String> {
        self.expect_byte(b'[')?;
        let mut dims = Vec::new();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(dims);
        }
        loop {
            dims.push(self.parse_usize("shape")?);
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    break;
                }
                _ => return Err(format!("Expected ',' or ']' in shape at byte {}", self.pos)),
            }
        }
        Ok(dims)
    }

    fn parse_state_list(&mut self, field: &str) -> Result<Vec<StateSpec>, String> {
        self.expect_byte(b'[')?;
        let mut states = Vec::new();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(states);
        }
        loop {
            self.expect_byte(b'{')?;
            let mut input_name = None;
            let mut output_name = None;
            let mut shape = None;
            if self.peek() != Some(b'}') {
                loop {
                    let key = self.parse_string()?;
                    self.expect_byte(b':')?;
                    match key.as_str() {
                        "in" => input_name = Some(self.parse_string()?),
                        "out" => output_name = Some(self.parse_string()?),
                        "shape" => shape = Some(self.parse_shape()?),
                        _ => self.skip_value(1)?,
                    }
                    match self.peek() {
                        Some(b',') => self.pos += 1,
                        Some(b'}') => {
                            self.pos += 1;
                            break;
                        }
                        _ => {
                            return Err(format!(
                                "Expected ',' or '}}' in {field} entry at byte {}",
                                self.pos
                            ))
                        }
                    }
                }
            } else {
                self.pos += 1;
            }
            states.push(StateSpec {
                input_name: input_name
                    .ok_or_else(|| format!("AFDF metadata {field} entry missing 'in'"))?,
                output_name: output_name
                    .ok_or_else(|| format!("AFDF metadata {field} entry missing 'out'"))?,
                shape: shape
                    .ok_or_else(|| format!("AFDF metadata {field} entry missing 'shape'"))?,
            });
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    break;
                }
                _ => {
                    return Err(format!(
                        "Expected ',' or ']' in {field} array at byte {}",
                        self.pos
                    ))
                }
            }
        }
        Ok(states)
    }

    fn skip_literal(&mut self, lit: &[u8]) -> Result<(), String> {
        self.skip_ws();
        if self.src[self.pos..].starts_with(lit) {
            self.pos += lit.len();
            Ok(())
        } else {
            Err(format!("Malformed JSON literal at byte {}", self.pos))
        }
    }

    fn skip_value(&mut self, depth: usize) -> Result<(), String> {
        if depth > MAX_JSON_DEPTH {
            return Err("AFDF metadata JSON nesting exceeds maximum depth".to_string());
        }
        match self.peek() {
            Some(b'"') => {
                let _ = self.parse_string()?;
                Ok(())
            }
            Some(b'{') => {
                self.pos += 1;
                if self.peek() == Some(b'}') {
                    self.pos += 1;
                    return Ok(());
                }
                loop {
                    let _ = self.parse_string()?;
                    self.expect_byte(b':')?;
                    self.skip_value(depth + 1)?;
                    match self.peek() {
                        Some(b',') => self.pos += 1,
                        Some(b'}') => {
                            self.pos += 1;
                            return Ok(());
                        }
                        _ => return Err(format!("Expected ',' or '}}' at byte {}", self.pos)),
                    }
                }
            }
            Some(b'[') => {
                self.pos += 1;
                if self.peek() == Some(b']') {
                    self.pos += 1;
                    return Ok(());
                }
                loop {
                    self.skip_value(depth + 1)?;
                    match self.peek() {
                        Some(b',') => self.pos += 1,
                        Some(b']') => {
                            self.pos += 1;
                            return Ok(());
                        }
                        _ => return Err(format!("Expected ',' or ']' at byte {}", self.pos)),
                    }
                }
            }
            Some(b't') => self.skip_literal(b"true"),
            Some(b'f') => self.skip_literal(b"false"),
            Some(b'n') => self.skip_literal(b"null"),
            Some(b'-' | b'0'..=b'9') => {
                let _ = self.parse_number_token()?;
                Ok(())
            }
            _ => Err(format!("Unexpected JSON token at byte {}", self.pos)),
        }
    }
}

fn parse_metadata_json(input: &str) -> Result<AfdfMetadata, String> {
    let mut p = JsonParser::new(input);
    p.expect_byte(b'{')?;

    let mut format_version = None;
    let mut sr = None;
    let mut fft_size = None;
    let mut hop_size = None;
    let mut nb_erb = None;
    let mut min_nb_erb_freqs = None;
    let mut nb_df = None;
    let mut df_order = None;
    let mut conv_lookahead = None;
    let mut df_lookahead = None;
    let mut norm_alpha = None;
    let mut precision = None;
    let mut variant = None;
    let mut enc_states = None;
    let mut erb_dec_states = None;
    let mut df_dec_states = None;

    if p.peek() != Some(b'}') {
        loop {
            let key = p.parse_string()?;
            p.expect_byte(b':')?;
            match key.as_str() {
                "format_version" => format_version = Some(p.parse_u32("format_version")?),
                "sr" => sr = Some(p.parse_usize("sr")?),
                "fft_size" => fft_size = Some(p.parse_usize("fft_size")?),
                "hop_size" => hop_size = Some(p.parse_usize("hop_size")?),
                "nb_erb" => nb_erb = Some(p.parse_usize("nb_erb")?),
                "min_nb_erb_freqs" => min_nb_erb_freqs = Some(p.parse_usize("min_nb_erb_freqs")?),
                "nb_df" => nb_df = Some(p.parse_usize("nb_df")?),
                "df_order" => df_order = Some(p.parse_usize("df_order")?),
                "conv_lookahead" => conv_lookahead = Some(p.parse_usize("conv_lookahead")?),
                "df_lookahead" => df_lookahead = Some(p.parse_usize("df_lookahead")?),
                "norm_alpha" => norm_alpha = Some(p.parse_f32("norm_alpha")?),
                "precision" => precision = Some(p.parse_string()?),
                "variant" => variant = Some(p.parse_string()?),
                "enc_states" => enc_states = Some(p.parse_state_list("enc_states")?),
                "erb_dec_states" => erb_dec_states = Some(p.parse_state_list("erb_dec_states")?),
                "df_dec_states" => df_dec_states = Some(p.parse_state_list("df_dec_states")?),
                _ => p.skip_value(1)?,
            }
            match p.peek() {
                Some(b',') => p.pos += 1,
                Some(b'}') => {
                    p.pos += 1;
                    break;
                }
                _ => {
                    return Err(format!(
                        "Expected ',' or '}}' in AFDF metadata object at byte {}",
                        p.pos
                    ))
                }
            }
        }
    } else {
        p.pos += 1;
    }

    p.skip_ws();
    if p.pos != p.src.len() {
        return Err(format!(
            "Trailing characters in AFDF metadata JSON at byte {}",
            p.pos
        ));
    }

    Ok(AfdfMetadata {
        format_version: format_version.ok_or("AFDF metadata missing 'format_version'")?,
        sr: sr.ok_or("AFDF metadata missing 'sr'")?,
        fft_size: fft_size.ok_or("AFDF metadata missing 'fft_size'")?,
        hop_size: hop_size.ok_or("AFDF metadata missing 'hop_size'")?,
        nb_erb: nb_erb.ok_or("AFDF metadata missing 'nb_erb'")?,
        min_nb_erb_freqs: min_nb_erb_freqs.ok_or("AFDF metadata missing 'min_nb_erb_freqs'")?,
        nb_df: nb_df.ok_or("AFDF metadata missing 'nb_df'")?,
        df_order: df_order.ok_or("AFDF metadata missing 'df_order'")?,
        conv_lookahead: conv_lookahead.ok_or("AFDF metadata missing 'conv_lookahead'")?,
        df_lookahead: df_lookahead.ok_or("AFDF metadata missing 'df_lookahead'")?,
        norm_alpha: norm_alpha.ok_or("AFDF metadata missing 'norm_alpha'")?,
        precision: precision.ok_or("AFDF metadata missing 'precision'")?,
        variant: variant.ok_or("AFDF metadata missing 'variant'")?,
        enc_states: enc_states.ok_or("AFDF metadata missing 'enc_states'")?,
        erb_dec_states: erb_dec_states.ok_or("AFDF metadata missing 'erb_dec_states'")?,
        df_dec_states: df_dec_states.ok_or("AFDF metadata missing 'df_dec_states'")?,
    })
}
