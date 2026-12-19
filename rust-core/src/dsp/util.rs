//! Shared DSP utility math helpers.

/// Canonical numerical silence floor in dBFS.
pub(crate) const AUDIO_FLOOR_DB: f32 = -120.0;
/// Canonical numerical silence floor in linear amplitude (`10^(AUDIO_FLOOR_DB / 20)`).
pub(crate) const AUDIO_FLOOR_LINEAR: f32 = 1e-6;
/// Canonical numerical silence floor in power (`AUDIO_FLOOR_LINEAR^2`).
pub(crate) const AUDIO_FLOOR_POWER: f32 = 1e-12;

/// Convert time constant in milliseconds to a single-pole smoothing coefficient.
#[inline]
pub fn time_constant_to_coeff(time_ms: f64, sample_rate: f64) -> f64 {
    if time_ms <= 0.0 {
        return 0.0;
    }
    let tau = (time_ms.max(0.001)) / 1000.0;
    (-1.0 / (tau * sample_rate)).exp()
}

/// Convert dBFS to linear amplitude.
#[inline]
pub fn db_to_linear(db: f64) -> f64 {
    10.0_f64.powf(db / 20.0)
}

/// Convert linear amplitude to dBFS with a configurable floor.
#[inline]
pub fn linear_to_db(linear: f64, min_linear: f64) -> f64 {
    20.0 * linear.abs().max(min_linear).log10()
}

/// Strictly monotonic linear-amplitude to dBFS conversion floored at [`AUDIO_FLOOR_LINEAR`].
#[inline]
#[allow(dead_code)]
pub(crate) fn linear_to_db_f32(x: f32) -> f32 {
    let mag = if x.is_finite() { x.abs() } else { 0.0 };
    20.0 * mag.max(AUDIO_FLOOR_LINEAR).log10()
}

/// Strictly monotonic power to dBFS conversion floored at [`AUDIO_FLOOR_POWER`].
#[inline]
#[allow(dead_code)]
pub(crate) fn power_to_db_f32(p: f32) -> f32 {
    let power = if p.is_finite() { p } else { 0.0 };
    10.0 * power.max(AUDIO_FLOOR_POWER).log10()
}

/// A finite `value` clamped to 0..=1; NaN and infinities keep `fallback`.
#[inline]
pub(crate) fn unit_or(value: f32, fallback: f32) -> f32 {
    if value.is_finite() {
        value.clamp(0.0, 1.0)
    } else {
        fallback
    }
}

/// Whether an environment switch's value turns it on: `1`, `true`, `yes` or
/// `on`, in any case, with surrounding whitespace ignored.
#[cfg(feature = "deepfilter")]
pub(crate) fn parse_env_flag(value: &str) -> bool {
    matches!(
        value.trim().to_ascii_lowercase().as_str(),
        "1" | "true" | "yes" | "on"
    )
}

/// Whether the environment variable `name` is set to an on value.
#[cfg(feature = "deepfilter")]
pub(crate) fn env_flag(name: &str) -> bool {
    env_flag_from(name, |name| std::env::var(name).ok())
}

/// [`env_flag`] over any variable lookup.
#[cfg(feature = "deepfilter")]
pub(crate) fn env_flag_from(name: &str, lookup: impl Fn(&str) -> Option<String>) -> bool {
    lookup(name).is_some_and(|value| parse_env_flag(&value))
}

/// Length of the dry/processed ramp a stage runs when it is toggled.
const ENABLE_RAMP_MS: f64 = 10.0;

/// Linear ramp between dry (0) and processed (1) output that the compressor
/// and the de-esser run when they are enabled or disabled, instead of stepping.
#[derive(Clone, Copy, Debug)]
pub(crate) struct EnableRamp {
    /// 0 is bypassed, `samples` is fully processed.
    position: usize,
    samples: usize,
}

impl EnableRamp {
    /// A ramp at `sample_rate` that starts fully processed or fully bypassed.
    pub(crate) fn new(sample_rate: f64, processed: bool) -> Self {
        let samples = if sample_rate.is_finite() && sample_rate > 0.0 {
            (sample_rate * ENABLE_RAMP_MS / 1_000.0).round().max(1.0) as usize
        } else {
            1
        };
        Self {
            position: if processed { samples } else { 0 },
            samples,
        }
    }

    /// Fully faded out: a re-enable starts from fresh state.
    pub(crate) fn is_bypassed(&self) -> bool {
        self.position == 0
    }

    pub(crate) fn is_fully_processed(&self) -> bool {
        self.position == self.samples
    }

    /// Jump to the end of the ramp, for state set before audio starts.
    pub(crate) fn finish(&mut self, enabled: bool) {
        self.position = if enabled { self.samples } else { 0 };
    }

    /// Advance one sample toward `enabled`. Returns the processed share of the
    /// output while ramping, `None` once the ramp has settled.
    #[inline]
    pub(crate) fn advance(&mut self, enabled: bool) -> Option<f64> {
        let target = if enabled { self.samples } else { 0 };
        if self.position == target {
            return None;
        }
        if enabled {
            self.position += 1;
        } else {
            self.position -= 1;
        }
        Some(self.position as f64 / self.samples as f64)
    }
}
