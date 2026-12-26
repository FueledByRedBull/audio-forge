//! Built-in Windows WASAPI QPC live route latency meter.
//!
//! Captures the selected microphone (Stream A) and the live AudioForge output
//! (Stream B) simultaneously on the shared Windows QPC clock while AudioForge
//! runs unmuted:
//!
//! - When the output endpoint is a virtual cable with a paired active capture
//!   endpoint (such as VB-Audio Virtual Cable or VoiceMeeter), Stream B captures
//!   that paired endpoint directly so the measured delay includes the virtual
//!   cable's own buffer.
//! - Otherwise, Stream B captures the render endpoint in WASAPI loopback mode,
//!   measuring microphone -> AudioForge -> Windows shared-mode mix point.
//!
//! The signal analysis functions and virtual-cable pairing helpers work on
//! every platform.

#[cfg(windows)]
use pyo3::exceptions::PyOSError;
#[cfg(not(windows))]
use pyo3::exceptions::PyRuntimeError;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use realfft::num_complex::Complex;
use realfft::RealFftPlanner;

use super::numpy_mean;
use crate::catch_panic;
use crate::py_buffer;

pub const DEFAULT_DURATION_S: f64 = 7.0;
pub const DEFAULT_MIN_DELAY_MS: f64 = 5.0;
pub const DEFAULT_MAX_DELAY_MS: f64 = 500.0;
pub const DEFAULT_WINDOW_MS: f64 = 40.0;
pub const DEFAULT_THRESHOLD_DB: f64 = 15.0;
pub const DEFAULT_MIN_LEVEL_DBFS: f64 = -50.0;
pub const DEFAULT_MIN_GAP_MS: f64 = 300.0;
pub const DEFAULT_MIN_NCC: f64 = 0.5;
pub const MIN_ACCEPTED_EVENTS: usize = 2;

pub const INSUFFICIENT_EVENTS_MESSAGE: &str =
    "Not enough clear claps or spoken words were heard. Clap or say short words 4-5 times.";
pub const INCONSISTENT_EVENTS_MESSAGE: &str =
    "Measured events did not agree consistently enough to estimate latency. Clap or say short words 4-5 times.";
pub const DEVICE_IN_USE_MESSAGE: &str =
    "The microphone or output device is currently held in Exclusive mode by another application (such as Windows Sound Settings). Close that app and try again.";

pub const RAW_MODE_ACCEPTED: &str = "raw_accepted";
pub const RAW_MODE_REJECTED_FALLBACK: &str = "raw_rejected_fallback";
pub const RAW_MODE_INTERFACE_UNAVAILABLE: &str = "raw_interface_unavailable";
pub const RAW_MODE_NOT_REQUESTED: &str = "not_requested";
pub const RAW_MODE_FAILED: &str = "failed";

pub const AUDCLNT_E_DEVICE_IN_USE: u32 = 0x8889_000A;

pub const DEFAULT_ROUTE_KIND: &str = "live_qpc_loopback";
pub const VIRTUAL_CABLE_ROUTE_KIND: &str = "live_qpc_virtual_cable";
pub const COMPENSATION_BASIS: &str = "measured_live_qpc_route";

// --- Error formatting -------------------------------------------------------

/// Format a WASAPI/COM `HRESULT` error message, translating
/// `AUDCLNT_E_DEVICE_IN_USE` to a user-facing exclusive-mode message.
pub fn format_com_error(what: &str, hr: i32) -> String {
    let code = hr as u32;
    if code == AUDCLNT_E_DEVICE_IN_USE {
        DEVICE_IN_USE_MESSAGE.to_string()
    } else {
        format!("{what} failed: HRESULT 0x{code:08X}")
    }
}

// --- Virtual cable pairing --------------------------------------------------

fn norm_text(text: &str) -> String {
    text.trim()
        .to_lowercase()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

fn split_device_and_driver(name: &str) -> (String, String) {
    if let Some(open) = name.find('(') {
        if let Some(rel_close) = name[open + 1..].find(')') {
            let base = &name[..open];
            let suffix = &name[open + 1..open + 1 + rel_close];
            return (norm_text(base), norm_text(suffix));
        }
    }
    (norm_text(name), String::new())
}

fn is_word_char(c: char) -> bool {
    c.is_alphanumeric() || c == '_'
}

/// Find the byte span `(start, end)` of the first `\bin\b` match in `text`.
fn find_word_in(text: &str) -> Option<(usize, usize)> {
    let target = "in";
    let mut search_from = 0;
    while let Some(rel) = text[search_from..].find(target) {
        let start = search_from + rel;
        let end = start + target.len();
        let prev_is_word = text[..start].chars().next_back().is_some_and(is_word_char);
        let next_is_word = text[end..].chars().next().is_some_and(is_word_char);
        if !prev_is_word && !next_is_word {
            return Some((start, end));
        }
        search_from = start + target.len();
    }
    None
}

fn candidate_capture_bases(output_base: &str) -> Vec<String> {
    let mut candidates: Vec<String> = Vec::new();
    let mut add = |value: String| {
        let normalized = norm_text(&value);
        if !normalized.is_empty() && !candidates.contains(&normalized) {
            candidates.push(normalized);
        }
    };

    if output_base.starts_with("cable") {
        if output_base.contains(" input") {
            add(output_base.replacen(" input", " output", 1));
        }
        if let Some((start, end)) = find_word_in(output_base) {
            let mut replaced = String::with_capacity(output_base.len() + 1);
            replaced.push_str(&output_base[..start]);
            replaced.push_str("out");
            replaced.push_str(&output_base[end..]);
            add(replaced);

            let mut tailed = String::with_capacity(start + "output".len());
            tailed.push_str(&output_base[..start]);
            tailed.push_str("output");
            add(tailed);
        }
        if output_base.starts_with("cable-") {
            let prefix = output_base.split(' ').next().unwrap_or(output_base);
            add(format!("{prefix} output"));
        } else {
            add("cable output".to_string());
        }
    } else if output_base.contains("voicemeeter") && output_base.contains(" input") {
        add(output_base.replacen(" input", " output", 1));
    }

    candidates
}

/// Return the index of the active capture endpoint paired with `output_name`,
/// or `None` for physical devices or when no matching capture endpoint is active.
pub fn find_paired_virtual_cable_capture_index(
    output_name: &str,
    capture_names: &[String],
) -> Option<usize> {
    if output_name.is_empty() || capture_names.is_empty() {
        return None;
    }
    let (out_base, out_suffix) = split_device_and_driver(output_name);
    if out_base.is_empty() {
        return None;
    }
    let is_known_virtual = out_base.starts_with("cable") || out_base.contains("voicemeeter");
    if !is_known_virtual {
        return None;
    }
    let candidate_bases = candidate_capture_bases(&out_base);
    if candidate_bases.is_empty() {
        return None;
    }

    let indexed: Vec<(String, String, usize)> = capture_names
        .iter()
        .enumerate()
        .filter(|(_, name)| !name.is_empty())
        .map(|(idx, name)| {
            let (cap_base, cap_suffix) = split_device_and_driver(name);
            (cap_base, cap_suffix, idx)
        })
        .collect();

    // First pass: exact base + matching driver suffix (multiple VB-Cable instances).
    if !out_suffix.is_empty() {
        for cand in &candidate_bases {
            for (cap_base, cap_suffix, idx) in &indexed {
                if cap_base == cand && cap_suffix == &out_suffix {
                    return Some(*idx);
                }
            }
        }
    }

    // Second pass: exact base match regardless of suffix formatting.
    for cand in &candidate_bases {
        for (cap_base, _, idx) in &indexed {
            if cap_base == cand {
                return Some(*idx);
            }
        }
    }

    None
}

// --- Pure-math stream representation & analysis -----------------------------

/// Mono float32 audio paired with a per-packet QPC timestamp table (seconds).
#[derive(Debug, Clone)]
pub struct QpcStream {
    pub label: String,
    pub rate: i64,
    pub samples: Vec<f32>,
    pub pkt_index: Vec<i64>,
    pub pkt_time: Vec<f64>,
}

impl QpcStream {
    pub fn new(
        label: String,
        rate: i64,
        samples: Vec<f32>,
        pkt_index: Vec<i64>,
        pkt_time: Vec<f64>,
    ) -> Result<Self, &'static str> {
        if rate <= 0 {
            return Err("QpcStream rate must be positive");
        }
        if pkt_index.is_empty() || pkt_index.len() != pkt_time.len() {
            return Err("QpcStream packet tables must be non-empty and aligned");
        }
        Ok(Self {
            label,
            rate,
            samples,
            pkt_index,
            pkt_time,
        })
    }

    pub fn time_at(&self, index: i64) -> f64 {
        let k = self
            .pkt_index
            .partition_point(|&p| p <= index)
            .saturating_sub(1);
        self.pkt_time[k] + (index - self.pkt_index[k]) as f64 / self.rate as f64
    }

    pub fn index_at(&self, t_sec: f64) -> i64 {
        let k = self
            .pkt_time
            .partition_point(|&t| t <= t_sec)
            .saturating_sub(1);
        let delta = ((t_sec - self.pkt_time[k]) * self.rate as f64).round_ties_even();
        self.pkt_index[k] + delta as i64
    }

    pub fn t_start(&self) -> f64 {
        self.time_at(0)
    }

    pub fn t_end(&self) -> f64 {
        if self.samples.is_empty() {
            self.t_start()
        } else {
            self.time_at((self.samples.len() - 1) as i64)
        }
    }
}

fn clamp(value: f64, low: f64, high: f64) -> f64 {
    let upper = if value < high { value } else { high };
    if upper > low {
        upper
    } else {
        low
    }
}

fn median(values: &[f64]) -> f64 {
    if values.is_empty() || values.iter().any(|v| v.is_nan()) {
        return f64::NAN;
    }
    let mut buf = values.to_vec();
    let mid = buf.len() / 2;
    let (_, &mut upper, _) = buf.select_nth_unstable_by(mid, f64::total_cmp);
    if buf.len() % 2 == 1 {
        upper
    } else {
        let lower = buf[..mid]
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, |acc, v| {
                if v.total_cmp(&acc).is_gt() {
                    v
                } else {
                    acc
                }
            });
        0.5 * (lower + upper)
    }
}

/// Return sample indices of 1 ms blocks where RMS rises through the threshold.
pub fn detect_onset_events(
    samples: &[f32],
    rate: i64,
    threshold_db: f64,
    min_level_dbfs: f64,
    min_gap_ms: f64,
) -> Vec<usize> {
    let hop = if rate <= 0 {
        1
    } else {
        (rate as usize / 1000).max(1)
    };
    let blocks = samples.len() / hop;
    if blocks < 3 {
        return Vec::new();
    }
    let mut env = Vec::with_capacity(blocks);
    for block in samples[..blocks * hop].chunks_exact(hop) {
        let sum_sq: f64 = block
            .iter()
            .map(|&s| {
                let v = f64::from(s);
                v * v
            })
            .sum();
        env.push((sum_sq / hop as f64).sqrt());
    }
    let med = median(&env);
    let threshold =
        (med * 10.0_f64.powf(threshold_db / 20.0)).max(10.0_f64.powf(min_level_dbfs / 20.0));
    let gap = (min_gap_ms.trunc() as isize).max(1) as usize;
    let mut kept: Vec<usize> = Vec::new();
    let mut prev_above = env[0] >= threshold;
    for (idx, &val) in env.iter().enumerate().skip(1) {
        let cur_above = val >= threshold;
        if cur_above && !prev_above && kept.last().is_none_or(|&last| idx - last >= gap) {
            kept.push(idx);
        }
        prev_above = cur_above;
    }
    kept.into_iter().map(|block_idx| block_idx * hop).collect()
}

fn resample_linear(segment: &[f32], rate: i64, target_rate: i64) -> Vec<f64> {
    if rate == target_rate {
        return segment.iter().map(|&s| f64::from(s)).collect();
    }
    if segment.is_empty() {
        return Vec::new();
    }
    let n_out = ((segment.len() as f64 * target_rate as f64 / rate as f64).round_ties_even()
        as isize)
        .max(1) as usize;
    let step = rate as f64 / target_rate as f64;
    let last_idx = segment.len() - 1;
    (0..n_out)
        .map(|i| {
            let x = i as f64 * step;
            if x <= 0.0 {
                f64::from(segment[0])
            } else if x >= last_idx as f64 {
                f64::from(segment[last_idx])
            } else {
                let lo = x.floor() as usize;
                let hi = (lo + 1).min(last_idx);
                let frac = x - lo as f64;
                let v0 = f64::from(segment[lo]);
                let v1 = f64::from(segment[hi]);
                v0 + frac * (v1 - v0)
            }
        })
        .collect()
}

/// Fixed-width sliding-window sum using two stacks (Okasaki queue).
/// Runs in amortized O(1) per sample with zero subtraction / cancellation drift.
struct SlidingWindowSum {
    front: Vec<(f64, f64)>, // (value, running sum from top to bottom)
    back: Vec<(f64, f64)>,  // (value, running sum from bottom to top)
}

impl SlidingWindowSum {
    fn with_capacity(width: usize) -> Self {
        Self {
            front: Vec::with_capacity(width),
            back: Vec::with_capacity(width),
        }
    }

    fn push(&mut self, value: f64) {
        let sum = self.back.last().map_or(value, |&(_, acc)| acc + value);
        self.back.push((value, sum));
    }

    fn pop(&mut self) {
        if self.front.is_empty() {
            let mut acc = 0.0_f64;
            while let Some((v, _)) = self.back.pop() {
                acc = if self.front.is_empty() { v } else { acc + v };
                self.front.push((v, acc));
            }
        }
        let _ = self.front.pop();
    }

    fn sum(&self) -> f64 {
        match (self.front.last(), self.back.last()) {
            (Some(&(_, f)), Some(&(_, b))) => f + b,
            (Some(&(_, f)), None) => f,
            (None, Some(&(_, b))) => b,
            (None, None) => 0.0,
        }
    }
}

/// Compute a zero-mean rectified envelope smoothed over 2 ms, matching
/// `np.convolve(np.abs(samples), np.ones(width)/width, mode="same") - mean`.
pub fn envelope(samples: &[f64], rate: i64) -> Vec<f64> {
    let width = ((0.002 * rate.max(0) as f64).trunc() as isize).max(1) as usize;
    let n = samples.len();
    let out_len = n.max(width);
    if out_len == 0 {
        return Vec::new();
    }
    let inv_w = 1.0 / width as f64;
    // Matches numpy.convolve(a, kernel, mode="same") centering.
    let start_offset = (n.min(width) - 1) / 2;
    let mut smooth = Vec::with_capacity(out_len);
    let mut window = SlidingWindowSum::with_capacity(width);
    let mut next_push = 0usize;
    let mut next_pop = 0usize;
    for i in 0..out_len {
        let k = i + start_offset;
        // Sum over indices m = k - j in [lo, hi) where 0 <= m < n and 0 <= k - m < width.
        let lo = (k + 1).saturating_sub(width);
        let hi = (k + 1).min(n);
        while next_push < hi {
            window.push(samples[next_push].abs());
            next_push += 1;
        }
        while next_pop < lo {
            window.pop();
            next_pop += 1;
        }
        smooth.push(window.sum() * inv_w);
    }
    let mean = numpy_mean(&smooth);
    for v in &mut smooth {
        *v -= mean;
    }
    smooth
}

/// Sliding-window Pearson normalized cross-correlation of `template` over `region`,
/// reusing `planner` across events.
pub(crate) fn normalized_xcorr_with_planner(
    template: &[f64],
    region: &[f64],
    planner: &mut RealFftPlanner<f64>,
) -> Vec<f64> {
    let n = template.len();
    let m = region.len();
    if n == 0 || m <= n {
        return Vec::new();
    }
    let tpl_mean = numpy_mean(template);
    let tpl: Vec<f64> = template.iter().map(|&v| v - tpl_mean).collect();
    let tpl_energy: f64 = tpl.iter().map(|&v| v * v).sum();
    let out_len = m - n + 1;
    if tpl_energy <= 1e-30 {
        return vec![0.0; out_len];
    }
    let size = (n + m).saturating_sub(1).next_power_of_two().max(1);
    let r2c = planner.plan_fft_forward(size);
    let c2r = planner.plan_fft_inverse(size);

    let mut tpl_buf = vec![0.0_f64; size];
    for (dst, &src) in tpl_buf.iter_mut().zip(tpl.iter().rev()) {
        *dst = src;
    }
    let mut reg_buf = vec![0.0_f64; size];
    reg_buf[..m].copy_from_slice(region);

    let mut tpl_spec = r2c.make_output_vec();
    let mut reg_spec = r2c.make_output_vec();
    if r2c.process(&mut tpl_buf, &mut tpl_spec).is_err()
        || r2c.process(&mut reg_buf, &mut reg_spec).is_err()
    {
        return Vec::new();
    }
    let prod_spec: Vec<Complex<f64>> = tpl_spec
        .iter()
        .zip(reg_spec.iter())
        .map(|(a, b)| a * b)
        .collect();
    let mut prod_in = prod_spec;
    let mut full = c2r.make_output_vec();
    if c2r.process(&mut prod_in, &mut full).is_err() {
        return Vec::new();
    }
    let inv_size = 1.0 / size as f64;

    let mut csum1 = Vec::with_capacity(m + 1);
    let mut csum2 = Vec::with_capacity(m + 1);
    csum1.push(0.0_f64);
    csum2.push(0.0_f64);
    let mut s1 = 0.0_f64;
    let mut s2 = 0.0_f64;
    for &x in region {
        s1 += x;
        s2 += x * x;
        csum1.push(s1);
        csum2.push(s2);
    }

    let n_f = n as f64;
    let mut out = Vec::with_capacity(out_len);
    for s in 0..out_len {
        let corr = full[n - 1 + s] * inv_size;
        let win_sum = csum1[s + n] - csum1[s];
        let win_sum_sq = csum2[s + n] - csum2[s];
        let energy = win_sum_sq - (win_sum * win_sum) / n_f;
        if energy > 1e-18 {
            let denom = (energy.max(1e-30) * tpl_energy).sqrt();
            out.push(corr / denom);
        } else {
            out.push(0.0);
        }
    }
    out
}

/// Sliding-window Pearson normalized cross-correlation of `template` over `region`.
pub fn normalized_xcorr(template: &[f64], region: &[f64]) -> Vec<f64> {
    let mut planner = RealFftPlanner::<f64>::new();
    normalized_xcorr_with_planner(template, region, &mut planner)
}

#[derive(Debug, Clone)]
pub struct QpcEventDiagnostic {
    pub index: usize,
    pub accepted: bool,
    pub reject_reason: Option<String>,
    pub a_time_s: Option<f64>,
    pub ncc: Option<f64>,
    pub delay_ms: Option<f64>,
    pub sidelobe_ncc: Option<f64>,
    pub peak_margin: Option<f64>,
    pub ambiguity: Option<f64>,
}

#[derive(Debug, Clone)]
pub struct QpcAnalysis {
    pub success: bool,
    pub total_latency_ms: f64,
    pub agreement_ms: f64,
    pub confidence: f64,
    pub ambiguity_score: f64,
    pub repetition_count: usize,
    pub events_found: usize,
    pub events: Vec<QpcEventDiagnostic>,
    pub route_kind: String,
    pub message: String,
    pub input_raw_mode_status: Option<String>,
    pub input_raw_mode_hresult: Option<i32>,
    pub input_capture_format: Option<CaptureFormatInfo>,
    pub output_capture_format: Option<CaptureFormatInfo>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CaptureFormatInfo {
    pub sample_rate_hz: u32,
    pub channels: u16,
    pub bits_per_sample: u16,
    pub is_float: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct QpcAnalysisParams {
    pub min_delay_ms: f64,
    pub max_delay_ms: f64,
    pub window_ms: f64,
    pub threshold_db: f64,
    pub min_level_dbfs: f64,
    pub min_gap_ms: f64,
    pub min_ncc: f64,
    pub min_events: usize,
}

impl Default for QpcAnalysisParams {
    fn default() -> Self {
        Self {
            min_delay_ms: DEFAULT_MIN_DELAY_MS,
            max_delay_ms: DEFAULT_MAX_DELAY_MS,
            window_ms: DEFAULT_WINDOW_MS,
            threshold_db: DEFAULT_THRESHOLD_DB,
            min_level_dbfs: DEFAULT_MIN_LEVEL_DBFS,
            min_gap_ms: DEFAULT_MIN_GAP_MS,
            min_ncc: DEFAULT_MIN_NCC,
            min_events: MIN_ACCEPTED_EVENTS,
        }
    }
}

fn failure_analysis(
    route_kind: &str,
    message: &str,
    events: Vec<QpcEventDiagnostic>,
) -> QpcAnalysis {
    let events_found = events.len();
    QpcAnalysis {
        success: false,
        total_latency_ms: 0.0,
        agreement_ms: 0.0,
        confidence: 0.0,
        ambiguity_score: 0.0,
        repetition_count: 0,
        events_found,
        events,
        route_kind: route_kind.to_string(),
        message: message.to_string(),
        input_raw_mode_status: None,
        input_raw_mode_hresult: None,
        input_capture_format: None,
        output_capture_format: None,
    }
}

/// Match onset events from `stream_a` in `stream_b` using envelope NCC.
pub fn analyze_qpc_streams(
    stream_a: &QpcStream,
    stream_b: &QpcStream,
    params: QpcAnalysisParams,
    route_kind: &str,
) -> QpcAnalysis {
    if stream_a.samples.is_empty() || stream_b.samples.is_empty() {
        return failure_analysis(route_kind, INSUFFICIENT_EVENTS_MESSAGE, Vec::new());
    }

    let fs = stream_a.rate.max(stream_b.rate);
    let win_a = ((params.window_ms / 1e3 * stream_a.rate as f64).trunc() as isize).max(4) as usize;
    let pre_a = ((0.005 * stream_a.rate as f64).trunc() as isize).max(0) as usize;
    let b_start = stream_b.t_start();
    let b_end = stream_b.t_end();
    let t_ref = stream_a.t_start().min(b_start);

    let onsets = detect_onset_events(
        &stream_a.samples,
        stream_a.rate,
        params.threshold_db,
        params.min_level_dbfs,
        params.min_gap_ms,
    );
    let mut planner = RealFftPlanner::<f64>::new();
    let mut events = Vec::with_capacity(onsets.len());
    for (n, onset) in onsets.into_iter().enumerate() {
        let a0 = onset.saturating_sub(pre_a);
        let a1 = a0 + win_a;
        let mut ev = QpcEventDiagnostic {
            index: n,
            accepted: false,
            reject_reason: None,
            a_time_s: None,
            ncc: None,
            delay_ms: None,
            sidelobe_ncc: None,
            peak_margin: None,
            ambiguity: None,
        };
        if a1 > stream_a.samples.len() {
            ev.reject_reason = Some("event window runs past end of stream A".to_string());
            events.push(ev);
            continue;
        }

        let ta0 = stream_a.time_at(a0 as i64);
        ev.a_time_s = Some(ta0 - t_ref);
        let lo = ta0 + params.min_delay_ms / 1e3;
        let hi = ta0 + params.max_delay_ms / 1e3 + params.window_ms / 1e3;
        if lo < b_start || hi > b_end {
            ev.reject_reason = Some("search window not covered by stream B".to_string());
            events.push(ev);
            continue;
        }

        let b0 = stream_b.index_at(lo).max(0) as usize;
        let b1 = (stream_b.index_at(hi).max(0) as usize).min(stream_b.samples.len());
        if b1 <= b0 {
            ev.reject_reason = Some("search window shorter than template".to_string());
            events.push(ev);
            continue;
        }
        let template = envelope(
            &resample_linear(&stream_a.samples[a0..a1], stream_a.rate, fs),
            fs,
        );
        let region = envelope(
            &resample_linear(&stream_b.samples[b0..b1], stream_b.rate, fs),
            fs,
        );
        if region.len() <= template.len() {
            ev.reject_reason = Some("search window shorter than template".to_string());
            events.push(ev);
            continue;
        }
        let tpl_energy: f64 = template.iter().map(|&v| v * v).sum();
        if tpl_energy < 1e-18 {
            ev.reject_reason = Some("template envelope is flat".to_string());
            events.push(ev);
            continue;
        }

        let corr = normalized_xcorr_with_planner(&template, &region, &mut planner);
        if corr.is_empty() || corr.iter().any(|v| !v.is_finite()) {
            ev.reject_reason = Some("correlation failed".to_string());
            events.push(ev);
            continue;
        }

        let mut peak = 0usize;
        for (idx, &v) in corr.iter().enumerate() {
            if v > corr[peak] {
                peak = idx;
            }
        }
        let mut frac = 0.0_f64;
        if peak > 0 && peak + 1 < corr.len() {
            let y0 = corr[peak - 1];
            let y1 = corr[peak];
            let y2 = corr[peak + 1];
            let denom = y0 - 2.0 * y1 + y2;
            if denom.abs() > 1e-12 {
                frac = clamp(0.5 * (y0 - y2) / denom, -0.5, 0.5);
            }
        }
        let lag = peak as f64 + frac;
        let ncc = corr[peak];
        let guard = ((0.015 * fs as f64).round_ties_even() as isize).max(1) as usize;
        let lo_guard = peak.saturating_sub(guard);
        let hi_guard = (peak + guard + 1).min(corr.len());
        let sidelobe_ncc = if lo_guard > 0 || hi_guard < corr.len() {
            corr[..lo_guard]
                .iter()
                .chain(corr[hi_guard..].iter())
                .copied()
                .fold(f64::NEG_INFINITY, f64::max)
        } else {
            0.0
        };
        let peak_margin = (ncc - sidelobe_ncc.max(0.0)).max(0.0);
        let ambiguity = clamp(sidelobe_ncc.max(0.0) / ncc.max(1e-6), 0.0, 1.0);
        let match_pos = b0 as f64 + lag * (stream_b.rate as f64 / fs as f64);
        let max_idx = stream_b.samples.len().saturating_sub(1);
        let match_idx = (match_pos.trunc() as isize).clamp(0, max_idx as isize) as usize;
        let delay_ms = (stream_b.time_at(match_idx as i64)
            + (match_pos - match_idx as f64) / stream_b.rate as f64
            - ta0)
            * 1e3;

        ev.ncc = Some(ncc);
        ev.delay_ms = Some(delay_ms);
        ev.sidelobe_ncc = Some(sidelobe_ncc);
        ev.peak_margin = Some(peak_margin);
        ev.ambiguity = Some(ambiguity);

        if ncc < params.min_ncc {
            ev.reject_reason = Some(format!(
                "correlation {ncc:.2} below threshold {:.2}",
                params.min_ncc
            ));
            events.push(ev);
            continue;
        }
        if !(params.min_delay_ms..=params.max_delay_ms).contains(&delay_ms) {
            ev.reject_reason = Some(format!("delay {delay_ms:.2} ms outside search range"));
            events.push(ev);
            continue;
        }
        if sidelobe_ncc >= 0.70 && peak_margin < 0.08 {
            ev.reject_reason = Some(format!(
                "ambiguous correlation peak (margin {peak_margin:.2})"
            ));
            events.push(ev);
            continue;
        }

        ev.accepted = true;
        events.push(ev);
    }

    let required_events = params.min_events.max(1);
    let mut accepted_indices: Vec<usize> = events
        .iter()
        .enumerate()
        .filter(|(_, ev)| ev.accepted)
        .map(|(i, _)| i)
        .collect();
    if accepted_indices.len() < required_events {
        return failure_analysis(route_kind, INSUFFICIENT_EVENTS_MESSAGE, events);
    }

    if accepted_indices.len() >= 3 {
        let raw_delays: Vec<f64> = accepted_indices
            .iter()
            .filter_map(|&i| events[i].delay_ms)
            .collect();
        let raw_median = median(&raw_delays);
        let abs_devs: Vec<f64> = raw_delays.iter().map(|&d| (d - raw_median).abs()).collect();
        let raw_mad = median(&abs_devs);
        let outlier_tol_ms = (3.5 * 1.4826 * raw_mad).max(8.0);
        for &i in &accepted_indices {
            if let Some(delay_ms) = events[i].delay_ms {
                if (delay_ms - raw_median).abs() > outlier_tol_ms {
                    events[i].accepted = false;
                    events[i].reject_reason = Some(format!(
                        "outlier delay {delay_ms:.2} ms vs median {raw_median:.2} ms"
                    ));
                }
            }
        }
        accepted_indices.retain(|&i| events[i].accepted);
        if accepted_indices.len() < required_events {
            return failure_analysis(route_kind, INCONSISTENT_EVENTS_MESSAGE, events);
        }
    }

    let delays: Vec<f64> = accepted_indices
        .iter()
        .filter_map(|&i| events[i].delay_ms)
        .collect();
    let nccs: Vec<f64> = accepted_indices
        .iter()
        .filter_map(|&i| events[i].ncc)
        .collect();
    let ambiguities: Vec<f64> = accepted_indices
        .iter()
        .map(|&i| events[i].ambiguity.unwrap_or(0.0))
        .collect();
    let total_ms = median(&delays);
    let dev_delays: Vec<f64> = delays.iter().map(|&d| (d - total_ms).abs()).collect();
    let agreement_ms = median(&dev_delays);
    let median_ncc = median(&nccs);
    let ambiguity_score = clamp(median(&ambiguities), 0.0, 1.0);
    let corr_term = clamp(median_ncc, 0.0, 1.0);
    let agreement_term = (-agreement_ms / 20.0).exp();
    let count_term = (0.85 + 0.05 * accepted_indices.len().saturating_sub(1) as f64).min(1.0);
    let sharpness_term = (1.0 - 0.5 * (ambiguity_score - 0.5).max(0.0)).max(0.4);
    let confidence = clamp(
        corr_term * agreement_term * count_term * sharpness_term,
        0.0,
        1.0,
    );
    let repetition_count = accepted_indices.len();
    let events_found = events.len();
    let message = format!(
        "Measured {total_ms:.1} ms across {repetition_count} events (agreement {agreement_ms:.2} ms, confidence {confidence:.2})."
    );
    QpcAnalysis {
        success: true,
        total_latency_ms: total_ms,
        agreement_ms,
        confidence,
        ambiguity_score,
        repetition_count,
        events_found,
        events,
        route_kind: route_kind.to_string(),
        message,
        input_raw_mode_status: None,
        input_raw_mode_hresult: None,
        input_capture_format: None,
        output_capture_format: None,
    }
}

/// Convert a `QpcAnalysis` summary into the field set of
/// `LatencyCalibrationResult`.
#[derive(Debug, Clone)]
pub struct QpcCalibrationFields {
    pub success: bool,
    pub measured_round_trip_ms: f64,
    pub estimated_one_way_ms: f64,
    pub applied_compensation_ms: f64,
    pub confidence: f64,
    pub peak_sample_offset: i64,
    pub message: String,
    pub repetition_count: i64,
    pub agreement_ms: f64,
    pub ambiguity_score: f64,
    pub sub_sample_offset: f64,
    pub route_latency_ms: f64,
    pub directional_latency_ms: Option<f64>,
    pub route_kind: String,
    pub compensation_basis: &'static str,
}

#[allow(clippy::too_many_arguments)]
pub fn qpc_analysis_fields_to_result(
    success: bool,
    total_latency_ms: f64,
    agreement_ms: f64,
    confidence: f64,
    ambiguity_score: f64,
    repetition_count: i64,
    message: String,
    route_kind: String,
    engine_latency_ms: f64,
) -> QpcCalibrationFields {
    if !success {
        return QpcCalibrationFields {
            success: false,
            measured_round_trip_ms: 0.0,
            estimated_one_way_ms: 0.0,
            applied_compensation_ms: 0.0,
            confidence: 0.0,
            peak_sample_offset: 0,
            message: if message.is_empty() {
                INSUFFICIENT_EVENTS_MESSAGE.to_string()
            } else {
                message
            },
            repetition_count,
            agreement_ms: 0.0,
            ambiguity_score: 0.0,
            sub_sample_offset: 0.0,
            route_latency_ms: 0.0,
            directional_latency_ms: None,
            route_kind,
            compensation_basis: COMPENSATION_BASIS,
        };
    }

    let total_ms = total_latency_ms.max(0.0);
    let eng_ms = engine_latency_ms.max(0.0);
    let route_ms = (total_ms - eng_ms).max(0.0);
    QpcCalibrationFields {
        success: true,
        measured_round_trip_ms: total_ms,
        estimated_one_way_ms: total_ms,
        applied_compensation_ms: route_ms,
        confidence: clamp(confidence, 0.0, 1.0),
        peak_sample_offset: 0,
        message,
        repetition_count,
        agreement_ms: agreement_ms.max(0.0),
        ambiguity_score: clamp(ambiguity_score, 0.0, 1.0),
        sub_sample_offset: 0.0,
        route_latency_ms: route_ms,
        directional_latency_ms: Some(total_ms),
        route_kind,
        compensation_basis: COMPENSATION_BASIS,
    }
}

// --- Shared RAW-mode & PCM decoding helpers (cross-platform testable) -------

/// Best-effort opt into `AUDCLNT_STREAMOPTIONS_RAW` abstracted over COM calls
/// so all 3 outcomes (`raw_accepted`, `raw_rejected_fallback`,
/// `raw_interface_unavailable`) are unit-testable on every platform.
#[cfg_attr(not(any(windows, test)), allow(dead_code))]
pub(crate) fn try_enable_raw_mode_with<C, Q, S>(
    mut query_client2: Q,
    mut set_props: S,
) -> (&'static str, i32)
where
    Q: FnMut() -> (i32, Option<C>),
    S: FnMut(&C, u32, i32, u32, u32) -> i32,
{
    let (hr_qi, maybe_client2) = query_client2();
    let Some(client2) = maybe_client2 else {
        return (RAW_MODE_INTERFACE_UNAVAILABLE, hr_qi);
    };
    if hr_qi < 0 {
        return (RAW_MODE_INTERFACE_UNAVAILABLE, hr_qi);
    }
    let hr_props = set_props(&client2, 16, 0, 0, 1);
    if hr_props >= 0 {
        (RAW_MODE_ACCEPTED, hr_props)
    } else {
        (RAW_MODE_REJECTED_FALLBACK, hr_props)
    }
}

/// Decode interleaved little-endian PCM/IEEE-float bytes into mono float32.
#[cfg_attr(not(any(windows, test)), allow(dead_code))]
pub(crate) fn decode_mono_samples(
    raw: &[u8],
    channels: usize,
    bits: u16,
    is_float: bool,
) -> Result<Vec<f32>, String> {
    if channels == 0 {
        return Err("invalid zero-channel WASAPI mix format".to_string());
    }
    let sample_bytes = (bits / 8) as usize;
    if sample_bytes == 0 || !raw.len().is_multiple_of(channels * sample_bytes) {
        return Err(format!(
            "misaligned WASAPI audio buffer ({} bytes, {channels}ch, {bits}-bit)",
            raw.len()
        ));
    }
    let frames = raw.len() / (channels * sample_bytes);
    let mut out = Vec::with_capacity(frames);
    let inv_ch = 1.0_f32 / channels as f32;
    match (is_float, bits) {
        (true, 32) => {
            for frame in raw.chunks_exact(channels * 4) {
                let mut sum = 0.0_f32;
                for s in frame.chunks_exact(4) {
                    sum += f32::from_le_bytes([s[0], s[1], s[2], s[3]]);
                }
                out.push(sum * inv_ch);
            }
        }
        (false, 16) => {
            for frame in raw.chunks_exact(channels * 2) {
                let mut sum = 0.0_f32;
                for s in frame.chunks_exact(2) {
                    sum += i16::from_le_bytes([s[0], s[1]]) as f32 / 32_768.0;
                }
                out.push(sum * inv_ch);
            }
        }
        (false, 32) => {
            for frame in raw.chunks_exact(channels * 4) {
                let mut sum = 0.0_f32;
                for s in frame.chunks_exact(4) {
                    sum += i32::from_le_bytes([s[0], s[1], s[2], s[3]]) as f32 / 2_147_483_648.0;
                }
                out.push(sum * inv_ch);
            }
        }
        (false, 24) => {
            for frame in raw.chunks_exact(channels * 3) {
                let mut sum = 0.0_f32;
                for s in frame.chunks_exact(3) {
                    let packed =
                        (u32::from(s[0]) << 8) | (u32::from(s[1]) << 16) | (u32::from(s[2]) << 24);
                    sum += (packed as i32) as f32 / 2_147_483_648.0;
                }
                out.push(sum * inv_ch);
            }
        }
        _ => {
            return Err(format!(
                "Cannot decode {channels}ch {bits}-bit (is_float={is_float}) audio"
            ));
        }
    }
    Ok(out)
}

// --- Windows WASAPI QPC capture backend -------------------------------------

#[cfg(windows)]
mod win_backend {
    use super::*;
    use crate::audio::wasapi_render::{
        check, win32_hresult, AudioClientProperties, Com, Event, Guid, Hresult, UnknownVtbl,
        AUDCLNT_SHAREMODE_SHARED, AUDCLNT_STREAMFLAGS_EVENTCALLBACK, AUDCLNT_STREAMOPTIONS_RAW,
        AUDIO_CATEGORY_OTHER, CLSCTX_ALL, CLSID_MM_DEVICE_ENUMERATOR, E_POINTER, HNS_PER_SECOND,
        IID_MM_DEVICE_ENUMERATOR, WAIT_OBJECT_0, WAIT_OBJECT_1, WAIT_TIMEOUT,
        WAVEFORMATEXTENSIBLE_LEN, WAVEFORMATEX_LEN, WAVE_FORMAT_EXTENSIBLE, WAVE_FORMAT_IEEE_FLOAT,
        WAVE_FORMAT_PCM,
    };
    use std::ffi::c_void;
    use std::ptr::{null, null_mut, NonNull};
    use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
    use std::sync::mpsc::sync_channel;
    use std::sync::Arc;
    use std::thread;
    use std::time::{Duration, Instant};

    const COINIT_MULTITHREADED: u32 = 0;
    const S_OK: Hresult = 0;
    const S_FALSE: Hresult = 1;
    const E_RENDER: i32 = 0;
    const E_CAPTURE: i32 = 1;
    const E_CONSOLE: i32 = 0;
    const DEVICE_STATE_ACTIVE: u32 = 1;
    const STGM_READ: u32 = 0;
    const AUDCLNT_STREAMFLAGS_LOOPBACK: u32 = 0x0002_0000;
    const AUDCLNT_BUFFERFLAGS_SILENT: u32 = 0x2;
    const AUDCLNT_BUFFERFLAGS_TIMESTAMP_ERROR: u32 = 0x4;
    const BUFFER_100NS: i64 = 1_000_000; // 100 ms shared-mode buffer
    const VT_LPWSTR: u16 = 31;

    const IID_AUDIO_CLIENT: Guid = Guid(
        0x1CB9AD4C,
        0xDBFA,
        0x4C32,
        [0xB1, 0x78, 0xC2, 0xF5, 0x68, 0xA7, 0x03, 0xB2],
    );
    const IID_AUDIO_CLIENT2: Guid = Guid(
        0x726778CD,
        0xF60A,
        0x4EDA,
        [0x82, 0xDE, 0xE4, 0x76, 0x10, 0xCD, 0x78, 0xAA],
    );
    const IID_AUDIO_CAPTURE_CLIENT: Guid = Guid(
        0xC8ADBD64,
        0xE71E,
        0x48A0,
        [0xA4, 0xDE, 0x18, 0x5C, 0x39, 0x5C, 0xD3, 0x17],
    );
    const PKEY_DEVICE_FRIENDLY_NAME: PropertyKey = PropertyKey {
        fmtid: Guid(
            0xA45C254E,
            0xDF1C,
            0x4EFD,
            [0x80, 0x20, 0x67, 0xD1, 0x46, 0xA8, 0x50, 0xE0],
        ),
        pid: 14,
    };

    type Unused = usize;

    #[repr(C)]
    struct PropertyKey {
        fmtid: Guid,
        pid: u32,
    }

    #[repr(C)]
    struct PropVariant {
        vt: u16,
        r1: u16,
        r2: u16,
        r3: u16,
        ptr: *mut c_void,
        pad: usize,
    }

    #[link(name = "ole32")]
    unsafe extern "system" {
        fn CoInitializeEx(reserved: *const c_void, flags: u32) -> Hresult;
        fn CoUninitialize();
        fn CoCreateInstance(
            clsid: *const Guid,
            outer: *mut c_void,
            context: u32,
            iid: *const Guid,
            object: *mut *mut c_void,
        ) -> Hresult;
        fn CoTaskMemFree(memory: *mut c_void);
        fn PropVariantClear(pvar: *mut PropVariant) -> Hresult;
    }

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn WaitForMultipleObjects(
            count: u32,
            handles: *const *mut c_void,
            wait_all: i32,
            milliseconds: u32,
        ) -> u32;
        fn QueryPerformanceCounter(lp_performance_count: *mut i64) -> i32;
        fn QueryPerformanceFrequency(lp_frequency: *mut i64) -> i32;
    }

    #[repr(C)]
    struct DeviceEnumeratorFullVtbl {
        unknown: UnknownVtbl,
        enum_audio_endpoints:
            unsafe extern "system" fn(*mut c_void, i32, u32, *mut *mut c_void) -> Hresult,
        get_default_audio_endpoint:
            unsafe extern "system" fn(*mut c_void, i32, i32, *mut *mut c_void) -> Hresult,
        get_device: unsafe extern "system" fn(*mut c_void, *const u16, *mut *mut c_void) -> Hresult,
    }

    #[repr(C)]
    struct DeviceCollectionVtbl {
        unknown: UnknownVtbl,
        get_count: unsafe extern "system" fn(*mut c_void, *mut u32) -> Hresult,
        item: unsafe extern "system" fn(*mut c_void, u32, *mut *mut c_void) -> Hresult,
    }

    #[repr(C)]
    struct DeviceFullVtbl {
        unknown: UnknownVtbl,
        activate: unsafe extern "system" fn(
            *mut c_void,
            *const Guid,
            u32,
            *const c_void,
            *mut *mut c_void,
        ) -> Hresult,
        open_property_store:
            unsafe extern "system" fn(*mut c_void, u32, *mut *mut c_void) -> Hresult,
        get_id: unsafe extern "system" fn(*mut c_void, *mut *mut u16) -> Hresult,
    }

    #[repr(C)]
    struct PropertyStoreVtbl {
        unknown: UnknownVtbl,
        get_count: Unused,
        get_at: Unused,
        get_value:
            unsafe extern "system" fn(*mut c_void, *const PropertyKey, *mut PropVariant) -> Hresult,
    }

    #[repr(C)]
    struct AudioClientVtbl {
        unknown: UnknownVtbl,
        initialize: unsafe extern "system" fn(
            *mut c_void,
            u32,
            u32,
            i64,
            i64,
            *const u8,
            *const Guid,
        ) -> Hresult,
        get_buffer_size: Unused,
        get_stream_latency: Unused,
        get_current_padding: Unused,
        is_format_supported: Unused,
        get_mix_format: unsafe extern "system" fn(*mut c_void, *mut *mut u8) -> Hresult,
        get_device_period: Unused,
        start: unsafe extern "system" fn(*mut c_void) -> Hresult,
        stop: unsafe extern "system" fn(*mut c_void) -> Hresult,
        reset: Unused,
        set_event_handle: unsafe extern "system" fn(*mut c_void, *mut c_void) -> Hresult,
        get_service:
            unsafe extern "system" fn(*mut c_void, *const Guid, *mut *mut c_void) -> Hresult,
    }

    #[repr(C)]
    struct AudioClient2Vtbl {
        audio_client: AudioClientVtbl,
        is_offload_capable: Unused,
        set_client_properties:
            unsafe extern "system" fn(*mut c_void, *const AudioClientProperties) -> Hresult,
    }

    #[repr(C)]
    struct CaptureClientVtbl {
        unknown: UnknownVtbl,
        get_buffer: unsafe extern "system" fn(
            *mut c_void,
            *mut *mut u8,
            *mut u32,
            *mut u32,
            *mut u64,
            *mut u64,
        ) -> Hresult,
        release_buffer: unsafe extern "system" fn(*mut c_void, u32) -> Hresult,
        get_next_packet_size: unsafe extern "system" fn(*mut c_void, *mut u32) -> Hresult,
    }

    /// Apartment guard that tolerates `RPC_E_CHANGED_MODE` (already initialized
    /// on the calling thread in a different apartment) just like the Python
    /// backend did.
    struct ComGuard {
        uninit: bool,
    }

    impl ComGuard {
        fn enter() -> Self {
            // SAFETY: CoInitializeEx is safe to call on any thread.
            let hr = unsafe { CoInitializeEx(null(), COINIT_MULTITHREADED) };
            Self {
                uninit: hr == S_OK || hr == S_FALSE,
            }
        }
    }

    impl Drop for ComGuard {
        fn drop(&mut self) {
            if self.uninit {
                // SAFETY: Paired with S_OK/S_FALSE from CoInitializeEx above.
                unsafe { CoUninitialize() };
            }
        }
    }

    struct CoTaskMixFormat {
        ptr: NonNull<u8>,
        channels: u16,
        rate: u32,
        bits: u16,
        block_align: usize,
        is_float: bool,
    }

    impl CoTaskMixFormat {
        fn of(client: &Com<AudioClientVtbl>) -> Result<Self, String> {
            let mut raw = null_mut();
            // SAFETY: Client is live and out pointer is valid.
            let hr = unsafe { (client.vtbl().get_mix_format)(client.raw(), &mut raw) };
            if hr < 0 {
                return Err(format_com_error("IAudioClient::GetMixFormat", hr));
            }
            let ptr = NonNull::new(raw)
                .ok_or_else(|| format_com_error("IAudioClient::GetMixFormat", E_POINTER))?;
            // SAFETY: GetMixFormat returns at least WAVEFORMATEX_LEN bytes.
            let header = unsafe { std::slice::from_raw_parts(ptr.as_ptr(), WAVEFORMATEX_LEN) };
            let tag = u16::from_le_bytes([header[0], header[1]]);
            let channels = u16::from_le_bytes([header[2], header[3]]);
            let rate = u32::from_le_bytes([header[4], header[5], header[6], header[7]]);
            let block_align = usize::from(u16::from_le_bytes([header[12], header[13]]));
            let bits = u16::from_le_bytes([header[14], header[15]]);
            let extra = usize::from(u16::from_le_bytes([header[16], header[17]]));
            let resolved_tag = if tag == WAVE_FORMAT_EXTENSIBLE {
                if WAVEFORMATEX_LEN + extra < WAVEFORMATEXTENSIBLE_LEN {
                    // SAFETY: Free before returning error.
                    unsafe { CoTaskMemFree(ptr.as_ptr().cast()) };
                    return Err("Truncated WAVEFORMATEXTENSIBLE mix format".to_string());
                }
                // SAFETY: Checked length above.
                let ext =
                    unsafe { std::slice::from_raw_parts(ptr.as_ptr(), WAVEFORMATEXTENSIBLE_LEN) };
                u16::from_le_bytes([ext[24], ext[25]])
            } else {
                tag
            };
            if resolved_tag != WAVE_FORMAT_PCM && resolved_tag != WAVE_FORMAT_IEEE_FLOAT {
                // SAFETY: Free before returning error.
                unsafe { CoTaskMemFree(ptr.as_ptr().cast()) };
                return Err(format!("Unsupported WASAPI mix format tag {resolved_tag}"));
            }
            Ok(Self {
                ptr,
                channels,
                rate,
                bits,
                block_align,
                is_float: resolved_tag == WAVE_FORMAT_IEEE_FLOAT,
            })
        }

        fn as_ptr(&self) -> *const u8 {
            self.ptr.as_ptr()
        }

        fn info(&self) -> CaptureFormatInfo {
            CaptureFormatInfo {
                sample_rate_hz: self.rate,
                channels: self.channels,
                bits_per_sample: self.bits,
                is_float: self.is_float,
            }
        }
    }

    impl Drop for CoTaskMixFormat {
        fn drop(&mut self) {
            // SAFETY: Allocated by GetMixFormat via CoTaskMemAlloc.
            unsafe { CoTaskMemFree(self.ptr.as_ptr().cast()) };
        }
    }

    fn qpc_sec() -> f64 {
        let mut counter = 0_i64;
        let mut freq = 0_i64;
        // SAFETY: Valid stack pointers; QPC/QPF never fail on Windows XP+.
        unsafe {
            QueryPerformanceCounter(&mut counter);
            QueryPerformanceFrequency(&mut freq);
        }
        if freq <= 0 {
            0.0
        } else {
            counter as f64 / freq as f64
        }
    }

    #[derive(Debug, Clone)]
    struct EndpointInfo {
        id: String,
        name: String,
    }

    fn wide_to_string(ptr: *const u16) -> String {
        if ptr.is_null() {
            return String::new();
        }
        let mut len = 0usize;
        // SAFETY: COM returns NUL-terminated UTF-16 strings.
        unsafe {
            while *ptr.add(len) != 0 {
                len += 1;
            }
            String::from_utf16_lossy(std::slice::from_raw_parts(ptr, len))
        }
    }

    fn create_enumerator() -> Result<Com<DeviceEnumeratorFullVtbl>, String> {
        let mut enumerator = null_mut();
        // SAFETY: GUIDs are static and out pointer is valid.
        let hr = unsafe {
            CoCreateInstance(
                &CLSID_MM_DEVICE_ENUMERATOR,
                null_mut(),
                CLSCTX_ALL,
                &IID_MM_DEVICE_ENUMERATOR,
                &mut enumerator,
            )
        };
        // SAFETY: On success `enumerator` implements IMMDeviceEnumerator.
        unsafe { Com::own(hr, enumerator) }
            .map_err(|e| format_com_error("CoCreateInstance(MMDeviceEnumerator)", e))
    }

    fn device_id(dev: &Com<DeviceFullVtbl>) -> Result<String, String> {
        let mut ptr: *mut u16 = null_mut();
        // SAFETY: Valid out pointer.
        let hr = unsafe { (dev.vtbl().get_id)(dev.raw(), &mut ptr) };
        if hr < 0 {
            return Err(format_com_error("IMMDevice::GetId", hr));
        }
        let text = wide_to_string(ptr);
        if !ptr.is_null() {
            // SAFETY: Allocated by IMMDevice::GetId via CoTaskMemAlloc.
            unsafe { CoTaskMemFree(ptr.cast()) };
        }
        Ok(text)
    }

    fn device_name(dev: &Com<DeviceFullVtbl>) -> Result<String, String> {
        let mut store_ptr = null_mut();
        // SAFETY: Valid out pointer.
        let hr = unsafe { (dev.vtbl().open_property_store)(dev.raw(), STGM_READ, &mut store_ptr) };
        // SAFETY: On success `store_ptr` implements IPropertyStore.
        let store = unsafe { Com::<PropertyStoreVtbl>::own(hr, store_ptr) }
            .map_err(|e| format_com_error("IMMDevice::OpenPropertyStore", e))?;

        let mut pv = PropVariant {
            vt: 0,
            r1: 0,
            r2: 0,
            r3: 0,
            ptr: null_mut(),
            pad: 0,
        };
        // SAFETY: `store` is live, key and pv are valid.
        let hr =
            unsafe { (store.vtbl().get_value)(store.raw(), &PKEY_DEVICE_FRIENDLY_NAME, &mut pv) };
        let result = if hr < 0 {
            Err(format_com_error("IPropertyStore::GetValue", hr))
        } else if pv.vt != VT_LPWSTR {
            Err(format!(
                "friendly name has property type {}, expected VT_LPWSTR",
                pv.vt
            ))
        } else {
            Ok(wide_to_string(pv.ptr.cast::<u16>()))
        };
        // SAFETY: PropVariantClear releases VT_LPWSTR allocations safely.
        unsafe { PropVariantClear(&mut pv) };
        result
    }

    fn list_endpoints(
        enum_: &Com<DeviceEnumeratorFullVtbl>,
        flow: i32,
    ) -> Result<Vec<EndpointInfo>, String> {
        let mut coll_ptr = null_mut();
        // SAFETY: Valid out pointer.
        let hr = unsafe {
            (enum_.vtbl().enum_audio_endpoints)(
                enum_.raw(),
                flow,
                DEVICE_STATE_ACTIVE,
                &mut coll_ptr,
            )
        };
        // SAFETY: On success `coll_ptr` implements IMMDeviceCollection.
        let coll = unsafe { Com::<DeviceCollectionVtbl>::own(hr, coll_ptr) }
            .map_err(|e| format_com_error("EnumAudioEndpoints", e))?;

        let mut count = 0_u32;
        // SAFETY: Valid out pointer.
        let hr = unsafe { (coll.vtbl().get_count)(coll.raw(), &mut count) };
        if hr < 0 {
            return Err(format_com_error("IMMDeviceCollection::GetCount", hr));
        }
        let mut out = Vec::with_capacity(count as usize);
        for i in 0..count {
            let mut dev_ptr = null_mut();
            // SAFETY: Valid index and out pointer.
            let hr = unsafe { (coll.vtbl().item)(coll.raw(), i, &mut dev_ptr) };
            // SAFETY: On success `dev_ptr` implements IMMDevice.
            let dev = unsafe { Com::<DeviceFullVtbl>::own(hr, dev_ptr) }
                .map_err(|e| format_com_error("IMMDeviceCollection::Item", e))?;
            out.push(EndpointInfo {
                id: device_id(&dev)?,
                name: device_name(&dev)?,
            });
        }
        Ok(out)
    }

    fn default_endpoint(
        enum_: &Com<DeviceEnumeratorFullVtbl>,
        flow: i32,
    ) -> Result<EndpointInfo, String> {
        let mut dev_ptr = null_mut();
        // SAFETY: Valid out pointer.
        let hr = unsafe {
            (enum_.vtbl().get_default_audio_endpoint)(enum_.raw(), flow, E_CONSOLE, &mut dev_ptr)
        };
        // SAFETY: On success `dev_ptr` implements IMMDevice.
        let dev = unsafe { Com::<DeviceFullVtbl>::own(hr, dev_ptr) }
            .map_err(|e| format_com_error("GetDefaultAudioEndpoint", e))?;
        Ok(EndpointInfo {
            id: device_id(&dev)?,
            name: device_name(&dev)?,
        })
    }

    fn resolve_endpoint(
        enum_: &Com<DeviceEnumeratorFullVtbl>,
        endpoints: &[EndpointInfo],
        flow: i32,
        endpoint_id: Option<&str>,
        name: Option<&str>,
        kind: &str,
    ) -> Result<EndpointInfo, String> {
        if let Some(id) = endpoint_id.filter(|s| !s.is_empty()) {
            let needle = id.to_lowercase();
            if let Some(ep) = endpoints.iter().find(|ep| ep.id.to_lowercase() == needle) {
                return Ok(ep.clone());
            }
        }
        if let Some(name) = name.filter(|s| !s.is_empty()) {
            let needle = norm_text(name);
            let exact: Vec<&EndpointInfo> = endpoints
                .iter()
                .filter(|ep| norm_text(&ep.name) == needle)
                .collect();
            if exact.len() == 1 {
                return Ok(exact[0].clone());
            }
            let hits: Vec<&EndpointInfo> = endpoints
                .iter()
                .filter(|ep| norm_text(&ep.name).contains(&needle))
                .collect();
            if hits.len() == 1 {
                return Ok(hits[0].clone());
            }
            if hits.len() > 1 {
                return Err(format!("Multiple {kind} endpoints match {name:?}."));
            }
        }
        if endpoint_id.is_none_or(str::is_empty) && name.is_none_or(str::is_empty) {
            return default_endpoint(enum_, flow);
        }
        Err(format!(
            "Could not find active {kind} endpoint for {:?}.",
            name.or(endpoint_id).unwrap_or("")
        ))
    }

    fn try_enable_raw_mode_client(client: &Com<AudioClientVtbl>) -> (&'static str, Hresult) {
        try_enable_raw_mode_with(
            || {
                let mut client2_ptr = null_mut();
                // SAFETY: Valid IID and out pointer on live IAudioClient.
                let hr = unsafe {
                    (client.vtbl().unknown.query_interface)(
                        client.raw(),
                        &IID_AUDIO_CLIENT2,
                        &mut client2_ptr,
                    )
                };
                if hr < 0 || client2_ptr.is_null() {
                    (hr, None)
                } else {
                    // SAFETY: On success `client2_ptr` implements IAudioClient2.
                    let com = unsafe { Com::<AudioClient2Vtbl>::own(hr, client2_ptr) };
                    match com {
                        Ok(c) => (hr, Some(c)),
                        Err(e) => (e, None),
                    }
                }
            },
            |client2, cb_size, is_offload, category, options| {
                let props = AudioClientProperties {
                    cb_size,
                    is_offload,
                    category,
                    options,
                };
                debug_assert_eq!(
                    cb_size as usize,
                    std::mem::size_of::<AudioClientProperties>()
                );
                debug_assert_eq!(options, AUDCLNT_STREAMOPTIONS_RAW);
                debug_assert_eq!(category, AUDIO_CATEGORY_OTHER);
                // SAFETY: `client2` is live and `props` outlives the call.
                unsafe { (client2.vtbl().set_client_properties)(client2.raw(), &props) }
            },
        )
    }

    struct CaptureOutcome {
        stream: Result<QpcStream, String>,
        raw_mode_status: &'static str,
        raw_mode_hresult: Option<Hresult>,
        capture_format: Option<CaptureFormatInfo>,
    }

    struct SharedWorkerState {
        stop_flag: AtomicBool,
        stop_event: Event,
        latest_rms_db_bits: AtomicU32,
    }

    impl SharedWorkerState {
        fn new() -> Result<Self, String> {
            let stop_event = Event::new().map_err(|e| format_com_error("CreateEventW", e))?;
            Ok(Self {
                stop_flag: AtomicBool::new(false),
                stop_event,
                latest_rms_db_bits: AtomicU32::new((-120.0_f32).to_bits()),
            })
        }

        fn request_stop(&self) {
            self.stop_flag.store(true, Ordering::Release);
            self.stop_event.set();
        }

        fn set_latest_rms_db(&self, db: f32) {
            self.latest_rms_db_bits
                .store(db.to_bits(), Ordering::Relaxed);
        }

        fn latest_rms_db(&self) -> f64 {
            f64::from(f32::from_bits(
                self.latest_rms_db_bits.load(Ordering::Relaxed),
            ))
        }
    }

    struct StreamBuffers {
        samples: Vec<f32>,
        pkt_index: Vec<i64>,
        pkt_time: Vec<f64>,
        total: i64,
    }

    fn drain_packets(
        capture: &Com<CaptureClientVtbl>,
        fmt: &CoTaskMixFormat,
        bufs: &mut StreamBuffers,
        shared: &SharedWorkerState,
    ) -> Result<(), String> {
        loop {
            let mut nxt = 0_u32;
            // SAFETY: Valid out pointer on live IAudioCaptureClient.
            let hr = unsafe { (capture.vtbl().get_next_packet_size)(capture.raw(), &mut nxt) };
            if hr < 0 {
                return Err(format_com_error(
                    "IAudioCaptureClient::GetNextPacketSize",
                    hr,
                ));
            }
            if nxt == 0 {
                return Ok(());
            }

            let mut data: *mut u8 = null_mut();
            let mut frames = 0_u32;
            let mut flags = 0_u32;
            let mut dev_pos = 0_u64;
            let mut qpc = 0_u64;
            // SAFETY: Valid out pointers; buffer stays valid until ReleaseBuffer.
            let hr = unsafe {
                (capture.vtbl().get_buffer)(
                    capture.raw(),
                    &mut data,
                    &mut frames,
                    &mut flags,
                    &mut dev_pos,
                    &mut qpc,
                )
            };
            if hr < 0 {
                return Err(format_com_error("IAudioCaptureClient::GetBuffer", hr));
            }
            if hr != 0 && frames == 0 {
                // SAFETY: Always pair GetBuffer with ReleaseBuffer when possible.
                let _ = unsafe { (capture.vtbl().release_buffer)(capture.raw(), 0) };
                return Ok(());
            }

            let n = frames as usize;
            let decode_res = if n == 0 {
                Ok(None)
            } else if (flags & AUDCLNT_BUFFERFLAGS_SILENT) != 0 || data.is_null() {
                Ok(Some(vec![0.0_f32; n]))
            } else {
                match n.checked_mul(fmt.block_align) {
                    Some(byte_len) => {
                        // SAFETY: GetBuffer returned `frames` frames valid until ReleaseBuffer.
                        let raw = unsafe { std::slice::from_raw_parts(data, byte_len) };
                        decode_mono_samples(raw, usize::from(fmt.channels), fmt.bits, fmt.is_float)
                            .map(Some)
                    }
                    None => Err("WASAPI packet byte length overflow".to_string()),
                }
            };

            // SAFETY: Pair every successful GetBuffer with ReleaseBuffer.
            let rel_hr = unsafe { (capture.vtbl().release_buffer)(capture.raw(), frames) };
            if rel_hr < 0 {
                return Err(format_com_error(
                    "IAudioCaptureClient::ReleaseBuffer",
                    rel_hr,
                ));
            }

            let Some(mono) = decode_res? else {
                continue;
            };
            let stamp = if (flags & AUDCLNT_BUFFERFLAGS_TIMESTAMP_ERROR) != 0 {
                if let (Some(&last_time), Some(&last_idx)) =
                    (bufs.pkt_time.last(), bufs.pkt_index.last())
                {
                    last_time + (bufs.total - last_idx) as f64 / f64::from(fmt.rate)
                } else {
                    qpc_sec() - n as f64 / f64::from(fmt.rate)
                }
            } else {
                qpc as f64 / HNS_PER_SECOND as f64
            };

            let rms = {
                let sum_sq: f64 = mono
                    .iter()
                    .map(|&s| {
                        let v = f64::from(s);
                        v * v
                    })
                    .sum();
                (sum_sq / mono.len() as f64).sqrt()
            };
            let rms_db = (20.0 * rms.max(1e-6).log10()).clamp(-120.0, 0.0) as f32;
            shared.set_latest_rms_db(rms_db);

            bufs.pkt_index.push(bufs.total);
            bufs.pkt_time.push(stamp);
            bufs.samples.extend_from_slice(&mono);
            bufs.total += n as i64;
        }
    }

    fn run_capture_worker(
        label: &'static str,
        dev_id: String,
        loopback: bool,
        request_raw: bool,
        shared: Arc<SharedWorkerState>,
        ready_tx: std::sync::mpsc::SyncSender<Result<(), String>>,
    ) -> CaptureOutcome {
        let _com = ComGuard::enter();
        let effective_request_raw = request_raw && !loopback;
        let mut raw_mode_status = RAW_MODE_NOT_REQUESTED;
        let mut raw_mode_hresult = None;
        let mut capture_format = None;
        let mut ready_sent = false;

        let fail = |msg: String,
                    raw_status: &'static str,
                    raw_hr: Option<Hresult>,
                    fmt,
                    ready_sent: bool| {
            if !ready_sent {
                let _ = ready_tx.send(Err(msg.clone()));
            }
            CaptureOutcome {
                stream: Err(msg),
                raw_mode_status: raw_status,
                raw_mode_hresult: raw_hr,
                capture_format: fmt,
            }
        };

        let enum_ = match create_enumerator() {
            Ok(e) => e,
            Err(msg) => {
                if effective_request_raw {
                    raw_mode_status = RAW_MODE_FAILED;
                }
                return fail(
                    msg,
                    raw_mode_status,
                    raw_mode_hresult,
                    capture_format,
                    ready_sent,
                );
            }
        };
        let wide: Vec<u16> = dev_id.encode_utf16().chain([0]).collect();
        let mut dev_ptr = null_mut();
        // SAFETY: Valid NUL-terminated UTF-16 string and out pointer.
        let hr = unsafe { (enum_.vtbl().get_device)(enum_.raw(), wide.as_ptr(), &mut dev_ptr) };
        let dev = match unsafe { Com::<DeviceFullVtbl>::own(hr, dev_ptr) } {
            Ok(d) => d,
            Err(e) => {
                if effective_request_raw {
                    raw_mode_status = RAW_MODE_FAILED;
                }
                return fail(
                    format_com_error("IMMDeviceEnumerator::GetDevice", e),
                    raw_mode_status,
                    raw_mode_hresult,
                    capture_format,
                    ready_sent,
                );
            }
        };

        let mut client_ptr = null_mut();
        // SAFETY: Valid IID and out pointer.
        let hr = unsafe {
            (dev.vtbl().activate)(
                dev.raw(),
                &IID_AUDIO_CLIENT,
                CLSCTX_ALL,
                null(),
                &mut client_ptr,
            )
        };
        let client = match unsafe { Com::<AudioClientVtbl>::own(hr, client_ptr) } {
            Ok(c) => c,
            Err(e) => {
                if effective_request_raw {
                    raw_mode_status = RAW_MODE_FAILED;
                }
                return fail(
                    format_com_error("IMMDevice::Activate", e),
                    raw_mode_status,
                    raw_mode_hresult,
                    capture_format,
                    ready_sent,
                );
            }
        };

        if effective_request_raw {
            let (status, hr_raw) = try_enable_raw_mode_client(&client);
            raw_mode_status = status;
            raw_mode_hresult = Some(hr_raw);
        }

        let fmt = match CoTaskMixFormat::of(&client) {
            Ok(f) => f,
            Err(msg) => {
                if effective_request_raw {
                    raw_mode_status = RAW_MODE_FAILED;
                }
                return fail(
                    msg,
                    raw_mode_status,
                    raw_mode_hresult,
                    capture_format,
                    ready_sent,
                );
            }
        };
        capture_format = Some(fmt.info());

        let audio_event = match Event::new() {
            Ok(e) => e,
            Err(e) => {
                if effective_request_raw {
                    raw_mode_status = RAW_MODE_FAILED;
                }
                return fail(
                    format_com_error("CreateEventW", e),
                    raw_mode_status,
                    raw_mode_hresult,
                    capture_format,
                    ready_sent,
                );
            }
        };
        let flags = AUDCLNT_STREAMFLAGS_EVENTCALLBACK
            | if loopback {
                AUDCLNT_STREAMFLAGS_LOOPBACK
            } else {
                0
            };
        // SAFETY: Client and format are live for Initialize.
        let hr = unsafe {
            (client.vtbl().initialize)(
                client.raw(),
                AUDCLNT_SHAREMODE_SHARED,
                flags,
                BUFFER_100NS,
                0,
                fmt.as_ptr(),
                null(),
            )
        };
        if let Err(e) = check(hr) {
            if effective_request_raw {
                raw_mode_status = RAW_MODE_FAILED;
            }
            return fail(
                format_com_error("IAudioClient::Initialize", e),
                raw_mode_status,
                raw_mode_hresult,
                capture_format,
                ready_sent,
            );
        }

        // SAFETY: Client is initialized and audio_event lives through capture loop.
        let hr = unsafe { (client.vtbl().set_event_handle)(client.raw(), audio_event.raw()) };
        if let Err(e) = check(hr) {
            if effective_request_raw {
                raw_mode_status = RAW_MODE_FAILED;
            }
            return fail(
                format_com_error("IAudioClient::SetEventHandle", e),
                raw_mode_status,
                raw_mode_hresult,
                capture_format,
                ready_sent,
            );
        }

        let mut capture_ptr = null_mut();
        // SAFETY: Valid IID and out pointer.
        let hr = unsafe {
            (client.vtbl().get_service)(client.raw(), &IID_AUDIO_CAPTURE_CLIENT, &mut capture_ptr)
        };
        let capture = match unsafe { Com::<CaptureClientVtbl>::own(hr, capture_ptr) } {
            Ok(c) => c,
            Err(e) => {
                if effective_request_raw {
                    raw_mode_status = RAW_MODE_FAILED;
                }
                return fail(
                    format_com_error("IAudioClient::GetService", e),
                    raw_mode_status,
                    raw_mode_hresult,
                    capture_format,
                    ready_sent,
                );
            }
        };

        // SAFETY: Client is initialized with an event handle.
        let hr = unsafe { (client.vtbl().start)(client.raw()) };
        if let Err(e) = check(hr) {
            if effective_request_raw {
                raw_mode_status = RAW_MODE_FAILED;
            }
            return fail(
                format_com_error("IAudioClient::Start", e),
                raw_mode_status,
                raw_mode_hresult,
                capture_format,
                ready_sent,
            );
        }

        let _ = ready_tx.send(Ok(()));
        ready_sent = true;

        let mut bufs = StreamBuffers {
            samples: Vec::new(),
            pkt_index: Vec::new(),
            pkt_time: Vec::new(),
            total: 0,
        };
        let waits = [shared.stop_event.raw(), audio_event.raw()];
        let mut loop_err: Option<String> = None;
        while !shared.stop_flag.load(Ordering::Acquire) {
            // SAFETY: Both handles remain open until after this loop finishes.
            let wait_res = unsafe { WaitForMultipleObjects(2, waits.as_ptr(), 0, 100) };
            match wait_res {
                WAIT_OBJECT_0 => break,
                WAIT_OBJECT_1 | WAIT_TIMEOUT => {
                    if let Err(msg) = drain_packets(&capture, &fmt, &mut bufs, &shared) {
                        loop_err = Some(msg);
                        break;
                    }
                }
                _ => {
                    loop_err = Some(format_com_error(
                        "WaitForMultipleObjects",
                        win32_hresult(&std::io::Error::last_os_error()),
                    ));
                    break;
                }
            }
        }
        if loop_err.is_none() {
            if let Err(msg) = drain_packets(&capture, &fmt, &mut bufs, &shared) {
                loop_err = Some(msg);
            }
        }

        // SAFETY: Paired with successful Start above.
        unsafe {
            (client.vtbl().stop)(client.raw());
        }

        if let Some(msg) = loop_err {
            return fail(
                msg,
                raw_mode_status,
                raw_mode_hresult,
                capture_format,
                ready_sent,
            );
        }
        if bufs.samples.is_empty() {
            return fail(
                format!("Stream {label} captured no audio packets."),
                raw_mode_status,
                raw_mode_hresult,
                capture_format,
                ready_sent,
            );
        }
        let stream = QpcStream::new(
            label.to_string(),
            i64::from(fmt.rate),
            bufs.samples,
            bufs.pkt_index,
            bufs.pkt_time,
        )
        .map_err(str::to_string);
        CaptureOutcome {
            stream,
            raw_mode_status,
            raw_mode_hresult,
            capture_format,
        }
    }

    pub enum MeasureError {
        Value(String),
        Os(String),
        Py(PyErr),
    }

    #[allow(clippy::too_many_arguments)]
    pub fn measure_live_route(
        py: Python<'_>,
        input_endpoint_id: Option<&str>,
        input_name: Option<&str>,
        output_endpoint_id: Option<&str>,
        output_name: Option<&str>,
        duration_s: f64,
        min_delay_ms: f64,
        max_delay_ms: f64,
        engine_latency_ms: f64,
        sample_engine_latency: Option<&Bound<'_, PyAny>>,
        cancel_event: Option<&Bound<'_, PyAny>>,
        on_progress: Option<&Bound<'_, PyAny>>,
        on_level_db: Option<&Bound<'_, PyAny>>,
    ) -> Result<(QpcAnalysis, QpcCalibrationFields), MeasureError> {
        if !duration_s.is_finite() || duration_s <= 0.0 {
            return Err(MeasureError::Value(
                "duration_s must be positive".to_string(),
            ));
        }

        let (ep_a, ep_b, loopback, route_kind) = {
            let _com = ComGuard::enter();
            let enum_ = create_enumerator().map_err(MeasureError::Os)?;
            let captures = list_endpoints(&enum_, E_CAPTURE).map_err(MeasureError::Os)?;
            let renders = list_endpoints(&enum_, E_RENDER).map_err(MeasureError::Os)?;
            let ep_a = resolve_endpoint(
                &enum_,
                &captures,
                E_CAPTURE,
                input_endpoint_id,
                input_name,
                "capture",
            )
            .map_err(MeasureError::Os)?;

            let resolved_out_name = if let Some(name) = output_name.filter(|s| !s.is_empty()) {
                name.to_string()
            } else if let Some(out_id) = output_endpoint_id.filter(|s| !s.is_empty()) {
                let needle = out_id.to_lowercase();
                renders
                    .iter()
                    .find(|ep| ep.id.to_lowercase() == needle)
                    .map(|ep| ep.name.clone())
                    .unwrap_or_default()
            } else {
                String::new()
            };

            let capture_names: Vec<String> = captures.iter().map(|ep| ep.name.clone()).collect();
            if let Some(paired_idx) =
                find_paired_virtual_cable_capture_index(&resolved_out_name, &capture_names)
            {
                (
                    ep_a,
                    captures[paired_idx].clone(),
                    false,
                    VIRTUAL_CABLE_ROUTE_KIND,
                )
            } else {
                let ep_b = resolve_endpoint(
                    &enum_,
                    &renders,
                    E_RENDER,
                    output_endpoint_id,
                    output_name,
                    "render",
                )
                .map_err(MeasureError::Os)?;
                (ep_a, ep_b, true, DEFAULT_ROUTE_KIND)
            }
        };

        let shared_a = Arc::new(SharedWorkerState::new().map_err(MeasureError::Os)?);
        let shared_b = Arc::new(SharedWorkerState::new().map_err(MeasureError::Os)?);
        let (ready_a_tx, ready_a_rx) = sync_channel(1);
        let (ready_b_tx, ready_b_rx) = sync_channel(1);

        let ep_a_id = ep_a.id;
        let ep_b_id = ep_b.id;
        let shared_a_thread = Arc::clone(&shared_a);
        let shared_b_thread = Arc::clone(&shared_b);

        let handle_a = thread::Builder::new()
            .name("qpc-capture-a".to_string())
            .spawn(move || {
                run_capture_worker("a", ep_a_id, false, true, shared_a_thread, ready_a_tx)
            })
            .map_err(|e| MeasureError::Os(format!("Failed to spawn capture thread A: {e}")))?;

        let handle_b = match thread::Builder::new()
            .name("qpc-capture-b".to_string())
            .spawn(move || {
                run_capture_worker("b", ep_b_id, loopback, false, shared_b_thread, ready_b_tx)
            }) {
            Ok(h) => h,
            Err(e) => {
                shared_a.request_stop();
                let _ = handle_a.join();
                return Err(MeasureError::Os(format!(
                    "Failed to spawn capture thread B: {e}"
                )));
            }
        };

        let stop_and_join = |sa: &SharedWorkerState,
                             sb: &SharedWorkerState,
                             ha: thread::JoinHandle<CaptureOutcome>,
                             hb: thread::JoinHandle<CaptureOutcome>| {
            sa.request_stop();
            sb.request_stop();
            (ha.join(), hb.join())
        };

        let ready_timeout = Duration::from_secs(10);
        let (ready_a, ready_b) = py.detach(move || {
            (
                ready_a_rx.recv_timeout(ready_timeout),
                ready_b_rx.recv_timeout(ready_timeout),
            )
        });

        match (ready_a, ready_b) {
            (Ok(Ok(())), Ok(Ok(()))) => {}
            (Ok(Err(msg)), _) | (_, Ok(Err(msg))) => {
                let _ = stop_and_join(&shared_a, &shared_b, handle_a, handle_b);
                return Err(MeasureError::Os(msg));
            }
            (Err(_), _) => {
                let _ = stop_and_join(&shared_a, &shared_b, handle_a, handle_b);
                return Err(MeasureError::Os(
                    "WASAPI capture stream a did not start.".to_string(),
                ));
            }
            (_, Err(_)) => {
                let _ = stop_and_join(&shared_a, &shared_b, handle_a, handle_b);
                return Err(MeasureError::Os(
                    "WASAPI capture stream b did not start.".to_string(),
                ));
            }
        }

        let mut engine_samples: Vec<f64> = Vec::new();
        if engine_latency_ms.is_finite() && engine_latency_ms >= 0.0 {
            engine_samples.push(engine_latency_ms);
        }

        let started = Instant::now();
        let mut cancelled = false;
        let mut callback_err: Option<PyErr> = None;

        loop {
            if let Some(ev) = cancel_event {
                match ev.call_method0("is_set").and_then(|v| v.is_truthy()) {
                    Ok(true) => {
                        cancelled = true;
                        break;
                    }
                    Ok(false) => {}
                    Err(e) => {
                        callback_err = Some(e);
                        break;
                    }
                }
            }
            let elapsed = started.elapsed().as_secs_f64();
            if let Some(sampler) = sample_engine_latency {
                if let Ok(val) = sampler.call0().and_then(|v| v.extract::<f64>()) {
                    if val.is_finite() && val >= 0.0 {
                        engine_samples.push(val);
                    }
                }
            }
            if let Some(cb) = on_level_db {
                if let Err(e) = cb.call1((shared_a.latest_rms_db(),)) {
                    callback_err = Some(e);
                    break;
                }
            }
            if let Some(cb) = on_progress {
                let frac = clamp(elapsed / duration_s, 0.0, 1.0);
                if let Err(e) = cb.call1((frac,)) {
                    callback_err = Some(e);
                    break;
                }
            }
            if elapsed >= duration_s {
                break;
            }
            py.detach(|| thread::sleep(Duration::from_millis(50)));
        }

        let (joined_a, joined_b) =
            py.detach(|| stop_and_join(&shared_a, &shared_b, handle_a, handle_b));

        if let Some(err) = callback_err {
            return Err(MeasureError::Py(err));
        }
        if cancelled {
            let analysis =
                failure_analysis(route_kind, "Live route measurement cancelled.", Vec::new());
            let fields = qpc_analysis_fields_to_result(
                false,
                0.0,
                0.0,
                0.0,
                0.0,
                0,
                analysis.message.clone(),
                route_kind.to_string(),
                0.0,
            );
            return Ok((analysis, fields));
        }

        let outcome_a = joined_a
            .map_err(|_| MeasureError::Os("WASAPI capture thread a panicked.".to_string()))?;
        let outcome_b = joined_b
            .map_err(|_| MeasureError::Os("WASAPI capture thread b panicked.".to_string()))?;

        let stream_a = outcome_a.stream.map_err(MeasureError::Os)?;
        let stream_b = outcome_b.stream.map_err(MeasureError::Os)?;

        let params = QpcAnalysisParams {
            min_delay_ms,
            max_delay_ms,
            ..QpcAnalysisParams::default()
        };
        let mut analysis =
            py.detach(|| analyze_qpc_streams(&stream_a, &stream_b, params, route_kind));
        analysis.input_raw_mode_status = Some(outcome_a.raw_mode_status.to_string());
        analysis.input_raw_mode_hresult = outcome_a.raw_mode_hresult;
        analysis.input_capture_format = outcome_a.capture_format;
        analysis.output_capture_format = outcome_b.capture_format;

        let resolved_engine_ms = if engine_samples.is_empty() {
            engine_latency_ms.max(0.0)
        } else {
            median(&engine_samples)
        };
        let fields = qpc_analysis_fields_to_result(
            analysis.success,
            analysis.total_latency_ms,
            analysis.agreement_ms,
            analysis.confidence,
            analysis.ambiguity_score,
            analysis.repetition_count as i64,
            analysis.message.clone(),
            analysis.route_kind.clone(),
            resolved_engine_ms,
        );
        Ok((analysis, fields))
    }
}

// --- PyO3 bindings ----------------------------------------------------------

fn format_info_to_dict<'py>(
    py: Python<'py>,
    info: CaptureFormatInfo,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("sample_rate_hz", info.sample_rate_hz)?;
    d.set_item("channels", info.channels)?;
    d.set_item("bits_per_sample", info.bits_per_sample)?;
    d.set_item("is_float", info.is_float)?;
    Ok(d)
}

fn event_to_dict<'py>(py: Python<'py>, ev: &QpcEventDiagnostic) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("index", ev.index)?;
    d.set_item("accepted", ev.accepted)?;
    d.set_item("reject_reason", ev.reject_reason.as_deref())?;
    if let Some(v) = ev.a_time_s {
        d.set_item("a_time_s", v)?;
    }
    if let Some(v) = ev.ncc {
        d.set_item("ncc", v)?;
    }
    if let Some(v) = ev.delay_ms {
        d.set_item("delay_ms", v)?;
    }
    if let Some(v) = ev.sidelobe_ncc {
        d.set_item("sidelobe_ncc", v)?;
    }
    if let Some(v) = ev.peak_margin {
        d.set_item("peak_margin", v)?;
    }
    if let Some(v) = ev.ambiguity {
        d.set_item("ambiguity", v)?;
    }
    Ok(d)
}

fn analysis_to_dict<'py>(py: Python<'py>, analysis: &QpcAnalysis) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("success", analysis.success)?;
    d.set_item("total_latency_ms", analysis.total_latency_ms)?;
    d.set_item("agreement_ms", analysis.agreement_ms)?;
    d.set_item("confidence", analysis.confidence)?;
    d.set_item("ambiguity_score", analysis.ambiguity_score)?;
    d.set_item("repetition_count", analysis.repetition_count)?;
    d.set_item("events_found", analysis.events_found)?;
    let events = PyList::empty(py);
    for ev in &analysis.events {
        events.append(event_to_dict(py, ev)?)?;
    }
    d.set_item("events", events)?;
    d.set_item("route_kind", &analysis.route_kind)?;
    d.set_item("message", &analysis.message)?;
    if let Some(ref status) = analysis.input_raw_mode_status {
        d.set_item("input_raw_mode_status", status)?;
        d.set_item("input_raw_mode_hresult", analysis.input_raw_mode_hresult)?;
        d.set_item(
            "input_capture_format",
            analysis
                .input_capture_format
                .map(|f| format_info_to_dict(py, f))
                .transpose()?,
        )?;
        d.set_item(
            "output_capture_format",
            analysis
                .output_capture_format
                .map(|f| format_info_to_dict(py, f))
                .transpose()?,
        )?;
    }
    Ok(d)
}

fn fields_to_dict<'py>(py: Python<'py>, f: &QpcCalibrationFields) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("success", f.success)?;
    d.set_item("measured_round_trip_ms", f.measured_round_trip_ms)?;
    d.set_item("estimated_one_way_ms", f.estimated_one_way_ms)?;
    d.set_item("applied_compensation_ms", f.applied_compensation_ms)?;
    d.set_item("confidence", f.confidence)?;
    d.set_item("peak_sample_offset", f.peak_sample_offset)?;
    d.set_item("message", &f.message)?;
    d.set_item("repetition_count", f.repetition_count)?;
    d.set_item("agreement_ms", f.agreement_ms)?;
    d.set_item("ambiguity_score", f.ambiguity_score)?;
    d.set_item("sub_sample_offset", f.sub_sample_offset)?;
    d.set_item("route_latency_ms", f.route_latency_ms)?;
    d.set_item("directional_latency_ms", f.directional_latency_ms)?;
    d.set_item("route_kind", &f.route_kind)?;
    d.set_item("compensation_basis", f.compensation_basis)?;
    Ok(d)
}

fn as_vec_f32(value: &Bound<'_, PyAny>) -> PyResult<Vec<f32>> {
    py_buffer::extract_f32_flat(value)
}

fn as_vec_f64(value: &Bound<'_, PyAny>) -> PyResult<Vec<f64>> {
    py_buffer::extract_f64_flat(value)
}

fn as_vec_i64(value: &Bound<'_, PyAny>) -> PyResult<Vec<i64>> {
    py_buffer::extract_i64_flat(value)
}

#[pyfunction]
fn qpc_format_com_error(what: &str, hr: i64) -> PyResult<String> {
    catch_panic(|| Ok(format_com_error(what, hr as i32)))
}

#[pyfunction]
fn qpc_find_paired_virtual_cable_capture_endpoint<'py>(
    py: Python<'py>,
    output_name: &str,
    capture_endpoints: &Bound<'py, PyAny>,
) -> PyResult<Option<Bound<'py, PyDict>>> {
    catch_panic(|| {
        let mut names = Vec::new();
        let mut items = Vec::new();
        for item in capture_endpoints.try_iter()? {
            let ep = item?;
            let name_obj = ep.call_method1("get", ("name", ""))?;
            let name = if name_obj.is_none() {
                String::new()
            } else {
                name_obj.str()?.extract::<String>()?
            };
            names.push(name);
            items.push(ep);
        }
        let Some(idx) = find_paired_virtual_cable_capture_endpoint_impl(output_name, &names) else {
            return Ok(None);
        };
        let dict_ty = py.get_type::<PyDict>();
        let copied = dict_ty.call1((&items[idx],))?.cast_into::<PyDict>()?;
        Ok(Some(copied))
    })
}

fn find_paired_virtual_cable_capture_endpoint_impl(
    output_name: &str,
    capture_names: &[String],
) -> Option<usize> {
    find_paired_virtual_cable_capture_index(output_name, capture_names)
}

#[pyfunction]
fn qpc_stream_time_at(
    rate: i64,
    pkt_index: &Bound<'_, PyAny>,
    pkt_time: &Bound<'_, PyAny>,
    index: i64,
) -> PyResult<f64> {
    catch_panic(|| {
        let pkt_index = as_vec_i64(pkt_index)?;
        let pkt_time = as_vec_f64(pkt_time)?;
        let stream = QpcStream::new(String::new(), rate, Vec::new(), pkt_index, pkt_time)
            .map_err(PyValueError::new_err)?;
        Ok(stream.time_at(index))
    })
}

#[pyfunction]
fn qpc_stream_index_at(
    rate: i64,
    pkt_index: &Bound<'_, PyAny>,
    pkt_time: &Bound<'_, PyAny>,
    t_sec: f64,
) -> PyResult<i64> {
    catch_panic(|| {
        let pkt_index = as_vec_i64(pkt_index)?;
        let pkt_time = as_vec_f64(pkt_time)?;
        let stream = QpcStream::new(String::new(), rate, Vec::new(), pkt_index, pkt_time)
            .map_err(PyValueError::new_err)?;
        Ok(stream.index_at(t_sec))
    })
}

#[pyfunction]
#[pyo3(signature = (samples, rate, threshold_db=DEFAULT_THRESHOLD_DB, min_level_dbfs=DEFAULT_MIN_LEVEL_DBFS, min_gap_ms=DEFAULT_MIN_GAP_MS))]
fn qpc_detect_onset_events(
    samples: &Bound<'_, PyAny>,
    rate: i64,
    threshold_db: f64,
    min_level_dbfs: f64,
    min_gap_ms: f64,
) -> PyResult<Vec<usize>> {
    catch_panic(|| {
        let samples = as_vec_f32(samples)?;
        Ok(detect_onset_events(
            &samples,
            rate,
            threshold_db,
            min_level_dbfs,
            min_gap_ms,
        ))
    })
}

#[pyfunction]
fn qpc_envelope<'py>(
    py: Python<'py>,
    samples: &Bound<'py, PyAny>,
    rate: i64,
) -> PyResult<Bound<'py, PyAny>> {
    catch_panic(|| {
        let samples = as_vec_f64(samples)?;
        let out = py.detach(|| envelope(&samples, rate));
        py_buffer::to_py_f64_array(py, &out)
    })
}

#[pyfunction]
fn qpc_normalized_xcorr<'py>(
    py: Python<'py>,
    template: &Bound<'py, PyAny>,
    region: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    catch_panic(|| {
        let template = as_vec_f64(template)?;
        let region = as_vec_f64(region)?;
        let out = py.detach(|| normalized_xcorr(&template, &region));
        py_buffer::to_py_f64_array(py, &out)
    })
}

#[pyfunction]
#[pyo3(signature = (
    stream_a_label,
    stream_a_rate,
    stream_a_samples,
    stream_a_pkt_index,
    stream_a_pkt_time,
    stream_b_label,
    stream_b_rate,
    stream_b_samples,
    stream_b_pkt_index,
    stream_b_pkt_time,
    *,
    min_delay_ms=DEFAULT_MIN_DELAY_MS,
    max_delay_ms=DEFAULT_MAX_DELAY_MS,
    window_ms=DEFAULT_WINDOW_MS,
    threshold_db=DEFAULT_THRESHOLD_DB,
    min_level_dbfs=DEFAULT_MIN_LEVEL_DBFS,
    min_gap_ms=DEFAULT_MIN_GAP_MS,
    min_ncc=DEFAULT_MIN_NCC,
    min_events=MIN_ACCEPTED_EVENTS,
    route_kind=DEFAULT_ROUTE_KIND,
))]
#[allow(clippy::too_many_arguments)]
fn qpc_analyze_streams<'py>(
    py: Python<'py>,
    stream_a_label: &str,
    stream_a_rate: i64,
    stream_a_samples: &Bound<'py, PyAny>,
    stream_a_pkt_index: &Bound<'py, PyAny>,
    stream_a_pkt_time: &Bound<'py, PyAny>,
    stream_b_label: &str,
    stream_b_rate: i64,
    stream_b_samples: &Bound<'py, PyAny>,
    stream_b_pkt_index: &Bound<'py, PyAny>,
    stream_b_pkt_time: &Bound<'py, PyAny>,
    min_delay_ms: f64,
    max_delay_ms: f64,
    window_ms: f64,
    threshold_db: f64,
    min_level_dbfs: f64,
    min_gap_ms: f64,
    min_ncc: f64,
    min_events: usize,
    route_kind: &str,
) -> PyResult<Bound<'py, PyDict>> {
    catch_panic(|| {
        let stream_a = QpcStream::new(
            stream_a_label.to_string(),
            stream_a_rate,
            as_vec_f32(stream_a_samples)?,
            as_vec_i64(stream_a_pkt_index)?,
            as_vec_f64(stream_a_pkt_time)?,
        )
        .map_err(PyValueError::new_err)?;
        let stream_b = QpcStream::new(
            stream_b_label.to_string(),
            stream_b_rate,
            as_vec_f32(stream_b_samples)?,
            as_vec_i64(stream_b_pkt_index)?,
            as_vec_f64(stream_b_pkt_time)?,
        )
        .map_err(PyValueError::new_err)?;
        let params = QpcAnalysisParams {
            min_delay_ms,
            max_delay_ms,
            window_ms,
            threshold_db,
            min_level_dbfs,
            min_gap_ms,
            min_ncc,
            min_events,
        };
        let route_kind_owned = route_kind.to_string();
        let analysis =
            py.detach(|| analyze_qpc_streams(&stream_a, &stream_b, params, &route_kind_owned));
        analysis_to_dict(py, &analysis)
    })
}

fn dict_float_or(mapping: &Bound<'_, PyAny>, key: &str, default: f64) -> PyResult<f64> {
    let val = mapping.call_method1("get", (key, default))?;
    if val.is_none() || !val.is_truthy()? {
        return Ok(default);
    }
    val.extract::<f64>()
}

fn dict_i64_or(mapping: &Bound<'_, PyAny>, key: &str, default: i64) -> PyResult<i64> {
    let val = mapping.call_method1("get", (key, default))?;
    if val.is_none() || !val.is_truthy()? {
        return Ok(default);
    }
    val.extract::<i64>()
}

#[pyfunction]
#[pyo3(signature = (analysis, engine_latency_ms=0.0, *, route_kind=None))]
fn qpc_analysis_to_result_dict<'py>(
    py: Python<'py>,
    analysis: &Bound<'py, PyAny>,
    engine_latency_ms: f64,
    route_kind: Option<&str>,
) -> PyResult<Bound<'py, PyDict>> {
    catch_panic(|| {
        let resolved_route_kind = if let Some(rk) = route_kind.filter(|s| !s.is_empty()) {
            rk.to_string()
        } else {
            let rk_obj = analysis.call_method1("get", ("route_kind", DEFAULT_ROUTE_KIND))?;
            if rk_obj.is_none() || !rk_obj.is_truthy()? {
                DEFAULT_ROUTE_KIND.to_string()
            } else {
                rk_obj.str()?.extract::<String>()?
            }
        };
        let success = analysis
            .call_method1("get", ("success", false))?
            .is_truthy()?;
        let msg_obj = analysis.call_method1("get", ("message", ""))?;
        let message = if msg_obj.is_none() || !msg_obj.is_truthy()? {
            String::new()
        } else {
            msg_obj.str()?.extract::<String>()?
        };
        let fields = qpc_analysis_fields_to_result(
            success,
            dict_float_or(analysis, "total_latency_ms", 0.0)?,
            dict_float_or(analysis, "agreement_ms", 0.0)?,
            dict_float_or(analysis, "confidence", 0.0)?,
            dict_float_or(analysis, "ambiguity_score", 0.0)?,
            dict_i64_or(analysis, "repetition_count", 0)?,
            message,
            resolved_route_kind,
            engine_latency_ms,
        );
        fields_to_dict(py, &fields)
    })
}

#[pyfunction]
#[pyo3(signature = (
    *,
    input_endpoint_id=None,
    input_name=None,
    output_endpoint_id=None,
    output_name=None,
    duration_s=DEFAULT_DURATION_S,
    min_delay_ms=DEFAULT_MIN_DELAY_MS,
    max_delay_ms=DEFAULT_MAX_DELAY_MS,
    engine_latency_ms=0.0,
    sample_engine_latency=None,
    cancel_event=None,
    on_progress=None,
    on_level_db=None,
))]
#[allow(clippy::too_many_arguments)]
fn qpc_measure_live_route<'py>(
    py: Python<'py>,
    input_endpoint_id: Option<&str>,
    input_name: Option<&str>,
    output_endpoint_id: Option<&str>,
    output_name: Option<&str>,
    duration_s: f64,
    min_delay_ms: f64,
    max_delay_ms: f64,
    engine_latency_ms: f64,
    sample_engine_latency: Option<&Bound<'py, PyAny>>,
    cancel_event: Option<&Bound<'py, PyAny>>,
    on_progress: Option<&Bound<'py, PyAny>>,
    on_level_db: Option<&Bound<'py, PyAny>>,
) -> PyResult<(Bound<'py, PyDict>, Bound<'py, PyDict>)> {
    catch_panic(|| {
        #[cfg(windows)]
        {
            match win_backend::measure_live_route(
                py,
                input_endpoint_id,
                input_name,
                output_endpoint_id,
                output_name,
                duration_s,
                min_delay_ms,
                max_delay_ms,
                engine_latency_ms,
                sample_engine_latency,
                cancel_event,
                on_progress,
                on_level_db,
            ) {
                Ok((analysis, fields)) => Ok((
                    analysis_to_dict(py, &analysis)?,
                    fields_to_dict(py, &fields)?,
                )),
                Err(win_backend::MeasureError::Value(msg)) => Err(PyValueError::new_err(msg)),
                Err(win_backend::MeasureError::Os(msg)) => Err(PyOSError::new_err(msg)),
                Err(win_backend::MeasureError::Py(err)) => Err(err),
            }
        }
        #[cfg(not(windows))]
        {
            let _ = (
                py,
                input_endpoint_id,
                input_name,
                output_endpoint_id,
                output_name,
                duration_s,
                min_delay_ms,
                max_delay_ms,
                engine_latency_ms,
                sample_engine_latency,
                cancel_event,
                on_progress,
                on_level_db,
            );
            Err(PyRuntimeError::new_err(
                "Live route QPC measurement is only supported on Windows.",
            ))
        }
    })
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("QPC_DEFAULT_DURATION_S", DEFAULT_DURATION_S)?;
    m.add("QPC_DEFAULT_MIN_DELAY_MS", DEFAULT_MIN_DELAY_MS)?;
    m.add("QPC_DEFAULT_MAX_DELAY_MS", DEFAULT_MAX_DELAY_MS)?;
    m.add("QPC_DEFAULT_WINDOW_MS", DEFAULT_WINDOW_MS)?;
    m.add("QPC_DEFAULT_THRESHOLD_DB", DEFAULT_THRESHOLD_DB)?;
    m.add("QPC_DEFAULT_MIN_LEVEL_DBFS", DEFAULT_MIN_LEVEL_DBFS)?;
    m.add("QPC_DEFAULT_MIN_GAP_MS", DEFAULT_MIN_GAP_MS)?;
    m.add("QPC_DEFAULT_MIN_NCC", DEFAULT_MIN_NCC)?;
    m.add("QPC_MIN_ACCEPTED_EVENTS", MIN_ACCEPTED_EVENTS)?;
    m.add(
        "QPC_INSUFFICIENT_EVENTS_MESSAGE",
        INSUFFICIENT_EVENTS_MESSAGE,
    )?;
    m.add("QPC_DEVICE_IN_USE_MESSAGE", DEVICE_IN_USE_MESSAGE)?;
    m.add("QPC_RAW_MODE_ACCEPTED", RAW_MODE_ACCEPTED)?;
    m.add("QPC_RAW_MODE_REJECTED_FALLBACK", RAW_MODE_REJECTED_FALLBACK)?;
    m.add(
        "QPC_RAW_MODE_INTERFACE_UNAVAILABLE",
        RAW_MODE_INTERFACE_UNAVAILABLE,
    )?;
    m.add("QPC_RAW_MODE_NOT_REQUESTED", RAW_MODE_NOT_REQUESTED)?;
    m.add("QPC_RAW_MODE_FAILED", RAW_MODE_FAILED)?;

    m.add_function(wrap_pyfunction!(qpc_format_com_error, m)?)?;
    m.add_function(wrap_pyfunction!(
        qpc_find_paired_virtual_cable_capture_endpoint,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(qpc_stream_time_at, m)?)?;
    m.add_function(wrap_pyfunction!(qpc_stream_index_at, m)?)?;
    m.add_function(wrap_pyfunction!(qpc_detect_onset_events, m)?)?;
    m.add_function(wrap_pyfunction!(qpc_envelope, m)?)?;
    m.add_function(wrap_pyfunction!(qpc_normalized_xcorr, m)?)?;
    m.add_function(wrap_pyfunction!(qpc_analyze_streams, m)?)?;
    m.add_function(wrap_pyfunction!(qpc_analysis_to_result_dict, m)?)?;
    m.add_function(wrap_pyfunction!(qpc_measure_live_route, m)?)?;
    Ok(())
}

// --- Unit tests -------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    struct Lcg(u64);
    impl Lcg {
        fn next_u64(&mut self) -> u64 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            self.0
        }
        fn next_f64(&mut self) -> f64 {
            (self.next_u64() >> 11) as f64 / (1_u64 << 53) as f64
        }
        fn normal(&mut self) -> f64 {
            let u1 = self.next_f64().max(1e-12);
            let u2 = self.next_f64();
            (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
        }
    }

    type EventSpec<'a> = (f64, f64, &'a [(f64, f64)]);

    #[allow(clippy::too_many_arguments)]
    fn make_per_event_pair(
        specs: &[EventSpec<'_>],
        rate_a: i64,
        rate_b: i64,
        duration_s: f64,
        attenuate_b: f64,
        invert_b: bool,
        t0_b_offset_s: f64,
        seed: u64,
    ) -> (QpcStream, QpcStream) {
        let mut rng = Lcg(seed);
        let n_a = (duration_s * rate_a as f64).round_ties_even() as usize;
        let n_b = (duration_s * rate_b as f64).round_ties_even() as usize;
        let mut sig_a: Vec<f32> = (0..n_a).map(|_| (rng.normal() * 0.0005) as f32).collect();
        let mut sig_b: Vec<f32> = (0..n_b).map(|_| (rng.normal() * 0.0005) as f32).collect();

        let burst_s = 0.032;
        for (idx, &(t_sec, delay_ms, echoes)) in specs.iter().enumerate() {
            let burst_len_a = (burst_s * rate_a as f64).round_ties_even() as usize;
            let burst_len_b = (burst_s * rate_b as f64).round_ties_even() as usize;
            let mut burst_noise_a = Vec::with_capacity(burst_len_a);
            let mut burst_a = Vec::with_capacity(burst_len_a);
            for i in 0..burst_len_a {
                let t = i as f64 / rate_a as f64;
                let env = 0.5
                    * (1.0 - (std::f64::consts::TAU * i as f64 / (burst_len_a - 1) as f64).cos());
                let am =
                    0.55 + 0.45 * (std::f64::consts::TAU * (95.0 + 17.0 * idx as f64) * t).sin();
                let noise = rng.normal();
                burst_noise_a.push(noise);
                let carrier = (std::f64::consts::TAU * 620.0 * t).sin() + 0.5 * noise;
                burst_a.push((0.35 * carrier * env * am) as f32);
            }
            let start_a = (t_sec * rate_a as f64).round_ties_even() as usize;
            if start_a + burst_len_a <= n_a {
                for (i, &v) in burst_a.iter().enumerate() {
                    sig_a[start_a + i] += v;
                }
            }

            let sign = if invert_b { -1.0 } else { 1.0 };
            let mut burst_b = Vec::with_capacity(burst_len_b);
            for (i, noise_opt) in (0..burst_len_b).map(|i| (i, burst_noise_a.get(i).copied())) {
                let t = i as f64 / rate_b as f64;
                let env = 0.5
                    * (1.0 - (std::f64::consts::TAU * i as f64 / (burst_len_b - 1) as f64).cos());
                let am =
                    0.55 + 0.45 * (std::f64::consts::TAU * (95.0 + 17.0 * idx as f64) * t).sin();
                let carrier = if invert_b {
                    (std::f64::consts::TAU * 880.0 * t).cos()
                } else if burst_len_b == burst_len_a {
                    (std::f64::consts::TAU * 620.0 * t).sin() + 0.5 * noise_opt.unwrap_or(0.0)
                } else {
                    (std::f64::consts::TAU * 620.0 * t).sin() + 0.5 * rng.normal()
                };
                burst_b.push((sign * attenuate_b * 0.35 * carrier * env * am) as f32);
            }

            let exact_start_b = (t_sec + delay_ms / 1000.0 - t0_b_offset_s) * rate_b as f64;
            let base_b = exact_start_b.floor() as isize;
            let frac = exact_start_b - base_b as f64;
            if base_b >= 0 && (base_b as usize) + burst_len_b + 1 < n_b {
                let b0 = base_b as usize;
                for (i, &v) in burst_b.iter().enumerate() {
                    sig_b[b0 + i] += v * (1.0 - frac) as f32;
                    sig_b[b0 + 1 + i] += v * frac as f32;
                }
            }
            for &(echo_offset_ms, echo_amp) in echoes {
                let echo_start = ((t_sec + (delay_ms + echo_offset_ms) / 1000.0 - t0_b_offset_s)
                    * rate_b as f64)
                    .round_ties_even() as isize;
                if echo_start >= 0 && (echo_start as usize) + burst_len_b <= n_b {
                    let e0 = echo_start as usize;
                    for (i, &v) in burst_b.iter().enumerate() {
                        sig_b[e0 + i] += v * echo_amp as f32;
                    }
                }
            }
        }

        let pkt_a: Vec<i64> = (0..n_a as i64).step_by(480).collect();
        let pkt_time_a: Vec<f64> = pkt_a.iter().map(|&i| i as f64 / rate_a as f64).collect();
        let pkt_b: Vec<i64> = (0..n_b as i64).step_by(480).collect();
        let pkt_time_b: Vec<f64> = pkt_b
            .iter()
            .map(|&i| t0_b_offset_s + i as f64 / rate_b as f64)
            .collect();
        (
            QpcStream::new("a".into(), rate_a, sig_a, pkt_a, pkt_time_a).unwrap(),
            QpcStream::new("b".into(), rate_b, sig_b, pkt_b, pkt_time_b).unwrap(),
        )
    }

    #[test]
    fn virtual_cable_pairing_matches_known_variants() {
        let captures = vec![
            "Razer Seiren Mini (USB Audio)".to_string(),
            "CABLE Output (VB-Audio Virtual Cable)".to_string(),
            "CABLE-A Output (VB-Audio Cable A)".to_string(),
            "VoiceMeeter Output (VB-Audio VoiceMeeter VAIO)".to_string(),
        ];
        assert_eq!(
            find_paired_virtual_cable_capture_index(
                "CABLE Input (VB-Audio Virtual Cable)",
                &captures
            ),
            Some(1)
        );
        assert_eq!(
            find_paired_virtual_cable_capture_index(
                "CABLE In 16ch (VB-Audio Virtual Cable)",
                &captures
            ),
            Some(1)
        );
        assert_eq!(
            find_paired_virtual_cable_capture_index("CABLE-A Input (VB-Audio Cable A)", &captures),
            Some(2)
        );
        assert_eq!(
            find_paired_virtual_cable_capture_index(
                "VoiceMeeter Input (VB-Audio VoiceMeeter VAIO)",
                &captures
            ),
            Some(3)
        );
        assert_eq!(
            find_paired_virtual_cable_capture_index("Speakers (Realtek(R) Audio)", &captures),
            None
        );
        assert_eq!(find_paired_virtual_cable_capture_index("", &captures), None);
    }

    #[test]
    fn virtual_cable_pairing_prefers_matching_driver_suffix() {
        let captures = vec![
            "CABLE Output (Driver One)".to_string(),
            "CABLE Output (Driver Two)".to_string(),
        ];
        assert_eq!(
            find_paired_virtual_cable_capture_index("CABLE Input (Driver Two)", &captures),
            Some(1)
        );
        assert_eq!(
            find_paired_virtual_cable_capture_index("CABLE Input (Other)", &captures),
            Some(0)
        );
    }

    #[test]
    fn qpc_stream_maps_timestamps_and_validates() {
        assert!(QpcStream::new("a".into(), 0, vec![], vec![0], vec![0.0]).is_err());
        assert!(QpcStream::new("a".into(), 48_000, vec![], vec![], vec![]).is_err());
        assert!(QpcStream::new("a".into(), 48_000, vec![], vec![0, 1], vec![0.0]).is_err());

        let s = QpcStream::new(
            "a".into(),
            48_000,
            vec![0.0; 960],
            vec![0, 480],
            vec![10.0, 10.015],
        )
        .unwrap();
        assert!((s.time_at(0) - 10.0).abs() < 1e-12);
        assert!((s.time_at(480) - 10.015).abs() < 1e-12);
        assert!((s.time_at(528) - 10.016).abs() < 1e-12);
        assert_eq!(s.index_at(10.016), 528);
        assert!((s.t_start() - 10.0).abs() < 1e-12);
        assert!((s.t_end() - (10.015 + 479.0 / 48_000.0)).abs() < 1e-12);
    }

    #[test]
    fn detect_onset_events_handles_silence_and_gap() {
        assert!(detect_onset_events(&[0.0; 80], 48_000, 15.0, -50.0, 300.0).is_empty());
        let mut sig = vec![0.0_f32; 48_000];
        // Two bursts only 100 ms apart -> second suppressed by 300 ms gap.
        for s in &mut sig[4_800..5_280] {
            *s = 0.5;
        }
        for s in &mut sig[9_600..10_080] {
            *s = 0.5;
        }
        // Third burst 500 ms after first -> kept.
        for s in &mut sig[28_800..29_280] {
            *s = 0.5;
        }
        let onsets = detect_onset_events(&sig, 48_000, 15.0, -50.0, 300.0);
        assert_eq!(onsets, vec![4_800, 28_800]);
    }

    #[test]
    fn envelope_handles_short_and_normal_inputs() {
        let env_normal = envelope(&[0.0, 1.0, 0.0, -1.0, 0.0], 1000);
        assert_eq!(env_normal.len(), 5);
        let mean: f64 = env_normal.iter().sum::<f64>() / env_normal.len() as f64;
        assert!(mean.abs() < 1e-12);

        let env_short = envelope(&[1.0], 48_000);
        assert_eq!(env_short.len(), 96);
    }

    #[test]
    fn normalized_xcorr_finds_exact_peak_and_handles_edge_cases() {
        assert!(normalized_xcorr(&[], &[1.0, 2.0, 3.0]).is_empty());
        assert!(normalized_xcorr(&[1.0, 2.0, 3.0], &[1.0, 2.0]).is_empty());
        let flat = normalized_xcorr(&[1.0, 1.0, 1.0], &[1.0, 2.0, 3.0, 4.0, 5.0]);
        assert_eq!(flat, vec![0.0, 0.0, 0.0]);

        let tpl = vec![0.0, 1.0, 3.0, 2.0, 0.5, -1.0];
        let mut reg = vec![0.0; 12];
        reg.extend_from_slice(&tpl);
        reg.extend_from_slice(&[0.0; 8]);
        let corr = normalized_xcorr(&tpl, &reg);
        let (peak, &val) = corr
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap();
        assert_eq!(peak, 12);
        assert!((val - 1.0).abs() < 1e-12);
    }

    #[test]
    fn analyze_qpc_streams_recovers_delays_cross_rate_and_polarity_flip() {
        for delay_ms in [65.0, 128.5] {
            let specs = [
                (0.6, delay_ms, &[][..]),
                (1.4, delay_ms, &[][..]),
                (2.2, delay_ms, &[][..]),
                (3.0, delay_ms, &[][..]),
                (3.8, delay_ms, &[][..]),
            ];
            let (a, b) = make_per_event_pair(&specs, 48_000, 48_000, 5.0, 1.0, false, 0.0, 1234);
            let res = analyze_qpc_streams(&a, &b, QpcAnalysisParams::default(), DEFAULT_ROUTE_KIND);
            assert!(res.success);
            assert!((res.total_latency_ms - delay_ms).abs() < 0.5);
            assert!(res.agreement_ms < 0.5);
            assert!(res.confidence >= 0.85);
            assert_eq!(res.repetition_count, 5);
        }

        let specs = [
            (0.6, 92.5, &[][..]),
            (1.4, 92.5, &[][..]),
            (2.2, 92.5, &[][..]),
            (3.0, 92.5, &[][..]),
            (3.8, 92.5, &[][..]),
        ];
        let (a, b) = make_per_event_pair(&specs, 44_100, 48_000, 5.0, 0.25, true, 0.013, 1234);
        let res = analyze_qpc_streams(
            &a,
            &b,
            QpcAnalysisParams::default(),
            VIRTUAL_CABLE_ROUTE_KIND,
        );
        assert!(res.success);
        assert_eq!(res.route_kind, VIRTUAL_CABLE_ROUTE_KIND);
        assert!((res.total_latency_ms - 92.5).abs() < 0.5);
        assert!(res.confidence >= 0.7);
        assert_eq!(res.repetition_count, 5);
    }

    #[test]
    fn analyze_qpc_streams_rejects_outliers_and_ambiguous_echoes() {
        let outlier_specs = [
            (0.6, 45.0, &[][..]),
            (1.4, 45.2, &[][..]),
            (2.2, 44.8, &[][..]),
            (3.0, 45.1, &[][..]),
            (3.8, 130.0, &[][..]),
        ];
        let (a, b) =
            make_per_event_pair(&outlier_specs, 48_000, 48_000, 6.0, 1.0, false, 0.0, 4321);
        let res = analyze_qpc_streams(&a, &b, QpcAnalysisParams::default(), DEFAULT_ROUTE_KIND);
        assert!(res.success);
        assert_eq!(res.repetition_count, 4);
        assert!((res.total_latency_ms - 45.0).abs() < 0.5);
        let rejected: Vec<_> = res.events.iter().filter(|e| !e.accepted).collect();
        assert_eq!(rejected.len(), 1);
        assert!(rejected[0]
            .reject_reason
            .as_deref()
            .unwrap_or("")
            .to_lowercase()
            .contains("outlier"));

        let echo = [(60.0, 0.99)];
        let echo_specs = [
            (0.6, 45.0, &echo[..]),
            (1.4, 45.0, &echo[..]),
            (2.2, 45.0, &echo[..]),
        ];
        let (a, b) = make_per_event_pair(&echo_specs, 48_000, 48_000, 6.0, 1.0, false, 0.0, 4321);
        let res = analyze_qpc_streams(&a, &b, QpcAnalysisParams::default(), DEFAULT_ROUTE_KIND);
        assert!(!res.success);
        assert_eq!(res.ambiguity_score, 0.0);
        assert_eq!(res.events.len(), 3);
        for ev in &res.events {
            assert!(!ev.accepted);
            assert!(ev.sidelobe_ncc.unwrap_or(0.0) >= 0.70);
            assert!(ev.peak_margin.unwrap_or(1.0) < 0.08);
            assert!(ev
                .reject_reason
                .as_deref()
                .unwrap_or("")
                .to_lowercase()
                .contains("ambiguous"));
        }
    }

    #[test]
    fn analyze_qpc_streams_reports_insufficient_events_on_silence() {
        let rate = 48_000;
        let n = (rate * 3) as usize;
        let pkt: Vec<i64> = (0..n as i64).step_by(480).collect();
        let pkt_time: Vec<f64> = pkt.iter().map(|&i| i as f64 / rate as f64).collect();
        let a = QpcStream::new(
            "a".into(),
            rate,
            vec![0.0; n],
            pkt.clone(),
            pkt_time.clone(),
        )
        .unwrap();
        let b = QpcStream::new("b".into(), rate, vec![0.0; n], pkt, pkt_time).unwrap();
        let res = analyze_qpc_streams(&a, &b, QpcAnalysisParams::default(), DEFAULT_ROUTE_KIND);
        assert!(!res.success);
        assert_eq!(res.message, INSUFFICIENT_EVENTS_MESSAGE);
        assert_eq!(res.repetition_count, 0);
    }

    #[test]
    fn qpc_analysis_to_result_clamps_engine_and_ambiguity() {
        let ok = qpc_analysis_fields_to_result(
            true,
            84.5,
            0.4,
            0.93,
            1.5,
            5,
            "ok".into(),
            VIRTUAL_CABLE_ROUTE_KIND.into(),
            24.5,
        );
        assert!(ok.success);
        assert!((ok.route_latency_ms - 60.0).abs() < 1e-12);
        assert!((ok.applied_compensation_ms - 60.0).abs() < 1e-12);
        assert!((ok.measured_round_trip_ms - 84.5).abs() < 1e-12);
        assert_eq!(ok.directional_latency_ms, Some(84.5));
        assert_eq!(ok.ambiguity_score, 1.0);
        assert_eq!(ok.compensation_basis, COMPENSATION_BASIS);

        let clamped = qpc_analysis_fields_to_result(
            true,
            20.0,
            0.2,
            0.9,
            -0.2,
            4,
            "ok".into(),
            DEFAULT_ROUTE_KIND.into(),
            25.0,
        );
        assert_eq!(clamped.route_latency_ms, 0.0);
        assert_eq!(clamped.ambiguity_score, 0.0);

        let fail = qpc_analysis_fields_to_result(
            false,
            80.0,
            0.5,
            0.9,
            0.5,
            0,
            String::new(),
            DEFAULT_ROUTE_KIND.into(),
            20.0,
        );
        assert!(!fail.success);
        assert_eq!(fail.message, INSUFFICIENT_EVENTS_MESSAGE);
        assert_eq!(fail.route_latency_ms, 0.0);
        assert_eq!(fail.directional_latency_ms, None);
    }

    #[test]
    fn format_com_error_translates_device_in_use_and_preserves_others() {
        assert_eq!(
            format_com_error("IAudioClient::Initialize", AUDCLNT_E_DEVICE_IN_USE as i32),
            DEVICE_IN_USE_MESSAGE
        );
        assert_eq!(
            format_com_error("IAudioClient::Initialize", -2004287478),
            DEVICE_IN_USE_MESSAGE
        );
        let other = format_com_error("IAudioClient::Initialize", -2004287474);
        assert!(other.contains("0x8889000E"));
        assert!(other.contains("IAudioClient::Initialize"));
    }

    #[test]
    fn try_enable_raw_mode_with_reports_all_three_states() {
        let mut seen = Vec::new();
        let (status, hr) = try_enable_raw_mode_with(
            || (0, Some(1_usize)),
            |c, cb_size, offload, cat, opts| {
                seen.push((*c, cb_size, offload, cat, opts));
                0
            },
        );
        assert_eq!(status, RAW_MODE_ACCEPTED);
        assert_eq!(hr, 0);
        assert_eq!(seen, vec![(1, 16, 0, 0, 1)]);

        let reject_hr = 0x8889_0020_u32 as i32;
        let (status, hr) =
            try_enable_raw_mode_with(|| (0, Some(2_usize)), |_, _, _, _, _| reject_hr);
        assert_eq!(status, RAW_MODE_REJECTED_FALLBACK);
        assert_eq!(hr, reject_hr);

        let e_nointerface = 0x8000_4002_u32 as i32;
        let (status, hr) = try_enable_raw_mode_with(
            || (e_nointerface, None::<usize>),
            |_, _, _, _, _| panic!("must not call SetClientProperties"),
        );
        assert_eq!(status, RAW_MODE_INTERFACE_UNAVAILABLE);
        assert_eq!(hr, e_nointerface);
    }

    #[test]
    fn decode_mono_samples_supports_f32_i16_i24_and_i32() {
        // f32 stereo -> mono average
        let mut f32_bytes = Vec::new();
        for s in [0.5_f32, -0.5, 1.0, 0.0] {
            f32_bytes.extend_from_slice(&s.to_le_bytes());
        }
        assert_eq!(
            decode_mono_samples(&f32_bytes, 2, 32, true).unwrap(),
            vec![0.0, 0.5]
        );

        // i16 mono
        let mut i16_bytes = Vec::new();
        for s in [16384_i16, -16384] {
            i16_bytes.extend_from_slice(&s.to_le_bytes());
        }
        assert_eq!(
            decode_mono_samples(&i16_bytes, 1, 16, false).unwrap(),
            vec![0.5, -0.5]
        );

        // i24 mono (0x400000 -> +0.5, 0xC00000 -> -0.5)
        let i24_bytes = [0x00_u8, 0x00, 0x40, 0x00, 0x00, 0xC0];
        assert_eq!(
            decode_mono_samples(&i24_bytes, 1, 24, false).unwrap(),
            vec![0.5, -0.5]
        );

        // i32 mono
        let mut i32_bytes = Vec::new();
        for s in [1_073_741_824_i32, -1_073_741_824] {
            i32_bytes.extend_from_slice(&s.to_le_bytes());
        }
        assert_eq!(
            decode_mono_samples(&i32_bytes, 1, 32, false).unwrap(),
            vec![0.5, -0.5]
        );

        assert!(decode_mono_samples(&[0; 4], 0, 32, true).is_err());
        assert!(decode_mono_samples(&[0; 3], 1, 16, false).is_err());
    }

    #[cfg(windows)]
    #[test]
    fn audio_client_properties_matches_windows_abi() {
        use crate::audio::wasapi_render::{
            AudioClientProperties, AUDCLNT_STREAMOPTIONS_RAW, AUDIO_CATEGORY_OTHER,
        };
        assert_eq!(std::mem::size_of::<AudioClientProperties>(), 16);
        let props = AudioClientProperties {
            cb_size: std::mem::size_of::<AudioClientProperties>() as u32,
            is_offload: 0,
            category: AUDIO_CATEGORY_OTHER,
            options: AUDCLNT_STREAMOPTIONS_RAW,
        };
        assert_eq!(props.cb_size, 16);
        assert_eq!(props.is_offload, 0);
        assert_eq!(props.category, 0);
        assert_eq!(props.options, 1);
    }
}
