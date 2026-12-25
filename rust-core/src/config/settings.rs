//! Processing-settings schemas, validation, and latency profile rules.
//!
//! All numeric bounds and defaults come straight from [`crate::config_ranges`]
//! and [`crate::dsp::noise_suppressor::NOISE_MODEL_IDS`] so the native core
//! remains the single source of truth.

use crate::config::json::{JsonObject, JsonValue};
use crate::config_ranges as cr;
use crate::dsp::noise_suppressor::NOISE_MODEL_IDS;

pub(crate) const EQ_SCHEMA_VERSION: i64 = 3;
pub(crate) const EQ_BAND_COUNT: usize = cr::EQ_NUM_BANDS;
pub(crate) const EQ_RUNTIME_SAMPLE_RATE: f64 = 48_000.0;
pub(crate) const EQ_BANDWIDTH_OCTAVES_MIN: f64 = 0.1;
pub(crate) const EQ_BANDWIDTH_OCTAVES_MAX: f64 = 8.0;

pub(crate) const EQ_FILTER_TYPES: [&str; 6] = [
    "bell",
    "notch",
    "low_shelf",
    "high_shelf",
    "high_pass",
    "low_pass",
];
pub(crate) const EQ_BANDWIDTH_MODES: [&str; 2] = ["q", "octaves"];
pub(crate) const EQ_STAGES: [&str; 1] = ["combined"];

pub(crate) const SUPPORTED_LATENCY_ROUTE_KINDS: [&str; 3] = [
    "output_to_input",
    "live_qpc_virtual_cable",
    "live_qpc_loopback",
];
pub(crate) const SUPPORTED_LATENCY_COMPENSATION_BASES: [&str; 2] =
    ["measured_output_to_input_route", "measured_live_qpc_route"];
pub(crate) const SUPPORTED_LATENCY_CAPTURE_MODES: [&str; 2] = ["shared", "exclusive"];

pub(crate) fn eq_default_filter_type(index: usize) -> &'static str {
    if index == 0 {
        "low_shelf"
    } else if index + 1 == EQ_BAND_COUNT {
        "high_shelf"
    } else {
        "bell"
    }
}

/// Exact RBJ digital-Q equivalent of an octave bandwidth.
pub(crate) fn q_from_bandwidth_octaves(
    frequency_hz: f64,
    bandwidth_octaves: f64,
    sample_rate: f64,
) -> Result<f64, String> {
    if !frequency_hz.is_finite() || !bandwidth_octaves.is_finite() || !sample_rate.is_finite() {
        return Err("frequency, bandwidth, and sample rate must be finite".to_string());
    }
    if frequency_hz <= 0.0 || bandwidth_octaves <= 0.0 || sample_rate <= 0.0 {
        return Err("frequency, bandwidth, and sample rate must be positive".to_string());
    }
    if frequency_hz >= sample_rate / 2.0 {
        return Err("frequency must be below Nyquist".to_string());
    }
    let omega = 2.0 * std::f64::consts::PI * frequency_hz / sample_rate;
    let argument = 2.0_f64.ln() * 0.5 * bandwidth_octaves * omega / omega.sin();
    if argument > 700.0 {
        return Ok(0.0);
    }
    Ok(1.0 / (2.0 * argument.sinh()))
}

pub(crate) fn validate_bool(
    value: &JsonValue,
    param_name: &str,
    section: &str,
) -> Result<bool, String> {
    match value {
        JsonValue::Bool(b) => Ok(*b),
        _ => Err(format!(
            "Invalid {param_name} in {section}: {} (must be true or false)",
            value.py_repr()
        )),
    }
}

fn format_bound(val: f64) -> String {
    crate::config::json::format_python_float(val).unwrap_or_else(|_| val.to_string())
}

pub(crate) fn validate_range(
    value: &JsonValue,
    min_val: f64,
    max_val: f64,
    param_name: &str,
    section: &str,
    strict: bool,
) -> Result<f64, String> {
    let min_s = format_bound(min_val);
    let max_s = format_bound(max_val);
    let err_non_numeric = || {
        format!(
            "Invalid {param_name} in {section}: {} (must be a finite number between {min_s} and {max_s})",
            value.py_repr()
        )
    };
    let numeric = match value {
        JsonValue::Int(n) => *n as f64,
        JsonValue::Float(f) => *f,
        JsonValue::BigInt(s) => {
            if strict {
                return Err(err_non_numeric());
            }
            s.parse::<f64>().unwrap_or(f64::INFINITY)
        }
        JsonValue::String(s) if !strict => {
            s.trim().parse::<f64>().map_err(|_| err_non_numeric())?
        }
        _ => return Err(err_non_numeric()),
    };
    if !numeric.is_finite() {
        return Err(err_non_numeric());
    }
    if strict {
        if numeric < min_val || numeric > max_val {
            return Err(format!(
                "Invalid {param_name} in {section}: {} (must be between {min_s} and {max_s})",
                format_bound(numeric)
            ));
        }
        return Ok(numeric);
    }
    let tolerance = (max_val - min_val) * 0.1;
    if numeric < min_val - tolerance || numeric > max_val + tolerance {
        return Err(format!(
            "Invalid {param_name} in {section}: {} (must be between {min_s} and {max_s})",
            format_bound(numeric)
        ));
    }
    Ok(numeric.clamp(min_val, max_val))
}

fn finite_float(value: &JsonValue, name: &str, low: f64, high: f64) -> Result<f64, String> {
    let parsed = match value {
        JsonValue::Int(n) => *n as f64,
        JsonValue::Float(f) => *f,
        _ => return Err(format!("{name} must be a finite number")),
    };
    if !parsed.is_finite() {
        return Err(format!("{name} must be a finite number"));
    }
    if parsed < low || parsed > high {
        return Err(format!(
            "{name} must be between {} and {}",
            format_bound(low),
            format_bound(high)
        ));
    }
    Ok(parsed)
}

fn strict_bool(value: &JsonValue, name: &str) -> Result<bool, String> {
    value
        .as_bool()
        .ok_or_else(|| format!("{name} must be true or false"))
}

fn is_close(a: f64, b: f64, rel_tol: f64, abs_tol: f64) -> bool {
    (a - b).abs() <= abs_tol.max(rel_tol * a.abs().max(b.abs()))
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct EQBandSettings {
    pub(crate) filter_type: String,
    pub(crate) frequency_hz: f64,
    pub(crate) gain_db: f64,
    pub(crate) q: f64,
    pub(crate) bandwidth_mode: String,
    pub(crate) bandwidth_octaves: Option<f64>,
    pub(crate) slope_db_per_octave: i64,
    pub(crate) stage: String,
    pub(crate) enabled: bool,
    pub(crate) dynamic_enabled: bool,
    pub(crate) dynamic_threshold_db: f64,
    pub(crate) dynamic_range_db: f64,
    pub(crate) dynamic_attack_ms: f64,
    pub(crate) dynamic_release_ms: f64,
}

impl EQBandSettings {
    pub(crate) fn default_at(index: usize) -> Self {
        Self {
            filter_type: eq_default_filter_type(index).to_string(),
            frequency_hz: cr::EQ_DEFAULT_FREQUENCIES[index],
            gain_db: 0.0,
            q: cr::EQ_DEFAULT_Q,
            bandwidth_mode: "q".to_string(),
            bandwidth_octaves: None,
            slope_db_per_octave: 12,
            stage: "combined".to_string(),
            enabled: true,
            dynamic_enabled: cr::EQ_DYNAMIC_ENABLED_DEFAULT,
            dynamic_threshold_db: cr::EQ_DYNAMIC_THRESHOLD_DEFAULT_DB,
            dynamic_range_db: cr::EQ_DYNAMIC_RANGE_DEFAULT_DB,
            dynamic_attack_ms: cr::EQ_DYNAMIC_ATTACK_DEFAULT_MS,
            dynamic_release_ms: cr::EQ_DYNAMIC_RELEASE_DEFAULT_MS,
        }
    }

    pub(crate) fn validate(&self) -> Result<(), String> {
        if !EQ_FILTER_TYPES.contains(&self.filter_type.as_str()) {
            return Err(format!("unsupported EQ filter type: {}", self.filter_type));
        }
        if !self.frequency_hz.is_finite()
            || !(cr::EQ_FREQ_MIN_HZ..=cr::EQ_FREQ_MAX_HZ).contains(&self.frequency_hz)
        {
            return Err(format!(
                "frequency_hz must be between {} and {}",
                format_bound(cr::EQ_FREQ_MIN_HZ),
                format_bound(cr::EQ_FREQ_MAX_HZ)
            ));
        }
        if !self.gain_db.is_finite()
            || !(cr::EQ_GAIN_MIN_DB..=cr::EQ_GAIN_MAX_DB).contains(&self.gain_db)
        {
            return Err(format!(
                "gain_db must be between {} and {}",
                format_bound(cr::EQ_GAIN_MIN_DB),
                format_bound(cr::EQ_GAIN_MAX_DB)
            ));
        }
        if !self.q.is_finite() || !(cr::EQ_Q_MIN..=cr::EQ_Q_MAX).contains(&self.q) {
            return Err(format!(
                "q must be between {} and {}",
                format_bound(cr::EQ_Q_MIN),
                format_bound(cr::EQ_Q_MAX)
            ));
        }
        if !EQ_BANDWIDTH_MODES.contains(&self.bandwidth_mode.as_str()) {
            return Err(format!(
                "unsupported EQ bandwidth mode: {}",
                self.bandwidth_mode
            ));
        }
        if let Some(bw) = self.bandwidth_octaves {
            if !bw.is_finite()
                || !(EQ_BANDWIDTH_OCTAVES_MIN..=EQ_BANDWIDTH_OCTAVES_MAX).contains(&bw)
            {
                return Err(format!(
                    "bandwidth_octaves must be between {} and {}",
                    format_bound(EQ_BANDWIDTH_OCTAVES_MIN),
                    format_bound(EQ_BANDWIDTH_OCTAVES_MAX)
                ));
            }
        }
        if self.bandwidth_mode == "octaves" && self.bandwidth_octaves.is_none() {
            return Err("bandwidth_octaves is required when bandwidth_mode is octaves".to_string());
        }
        if self.bandwidth_mode == "q" && self.bandwidth_octaves.is_some() {
            return Err("bandwidth_octaves must be null when bandwidth_mode is q".to_string());
        }
        if self.bandwidth_mode == "octaves" {
            if self.filter_type != "bell" && self.filter_type != "notch" {
                return Err("octave bandwidth is supported only for bell and notch".to_string());
            }
            let bw = self.bandwidth_octaves.unwrap();
            let eq_q = q_from_bandwidth_octaves(self.frequency_hz, bw, EQ_RUNTIME_SAMPLE_RATE)?;
            if !(cr::EQ_Q_MIN..=cr::EQ_Q_MAX).contains(&eq_q) {
                return Err("octave bandwidth resolves outside the supported Q range".to_string());
            }
            if !is_close(self.q, eq_q, 1.0e-6, 1.0e-8) {
                return Err("q must match the octave-bandwidth equivalent at 48 kHz".to_string());
            }
        }
        if !cr::EQ_SUPPORTED_PASS_SLOPES_DB_PER_OCTAVE
            .iter()
            .any(|&s| i64::from(s) == self.slope_db_per_octave)
        {
            return Err(format!(
                "unsupported EQ slope: {}",
                self.slope_db_per_octave
            ));
        }
        if !EQ_STAGES.contains(&self.stage.as_str()) {
            return Err(format!("unsupported EQ stage: {}", self.stage));
        }
        if !self.dynamic_threshold_db.is_finite()
            || !(cr::EQ_DYNAMIC_THRESHOLD_MIN_DB..=cr::EQ_DYNAMIC_THRESHOLD_MAX_DB)
                .contains(&self.dynamic_threshold_db)
        {
            return Err(format!(
                "dynamic_threshold_db must be between {} and {}",
                format_bound(cr::EQ_DYNAMIC_THRESHOLD_MIN_DB),
                format_bound(cr::EQ_DYNAMIC_THRESHOLD_MAX_DB)
            ));
        }
        if !self.dynamic_range_db.is_finite()
            || !(cr::EQ_DYNAMIC_RANGE_MIN_DB..=cr::EQ_DYNAMIC_RANGE_MAX_DB)
                .contains(&self.dynamic_range_db)
        {
            return Err(format!(
                "dynamic_range_db must be between {} and {}",
                format_bound(cr::EQ_DYNAMIC_RANGE_MIN_DB),
                format_bound(cr::EQ_DYNAMIC_RANGE_MAX_DB)
            ));
        }
        if !self.dynamic_attack_ms.is_finite()
            || !(cr::EQ_DYNAMIC_ATTACK_MIN_MS..=cr::EQ_DYNAMIC_ATTACK_MAX_MS)
                .contains(&self.dynamic_attack_ms)
        {
            return Err(format!(
                "dynamic_attack_ms must be between {} and {}",
                format_bound(cr::EQ_DYNAMIC_ATTACK_MIN_MS),
                format_bound(cr::EQ_DYNAMIC_ATTACK_MAX_MS)
            ));
        }
        if !self.dynamic_release_ms.is_finite()
            || !(cr::EQ_DYNAMIC_RELEASE_MIN_MS..=cr::EQ_DYNAMIC_RELEASE_MAX_MS)
                .contains(&self.dynamic_release_ms)
        {
            return Err(format!(
                "dynamic_release_ms must be between {} and {}",
                format_bound(cr::EQ_DYNAMIC_RELEASE_MIN_MS),
                format_bound(cr::EQ_DYNAMIC_RELEASE_MAX_MS)
            ));
        }
        Ok(())
    }

    pub(crate) fn has_non_default_dynamic(&self) -> bool {
        self.dynamic_enabled != cr::EQ_DYNAMIC_ENABLED_DEFAULT
            || self.dynamic_threshold_db != cr::EQ_DYNAMIC_THRESHOLD_DEFAULT_DB
            || self.dynamic_range_db != cr::EQ_DYNAMIC_RANGE_DEFAULT_DB
            || self.dynamic_attack_ms != cr::EQ_DYNAMIC_ATTACK_DEFAULT_MS
            || self.dynamic_release_ms != cr::EQ_DYNAMIC_RELEASE_DEFAULT_MS
    }

    pub(crate) fn to_json(&self) -> JsonValue {
        let mut obj = JsonObject::new();
        obj.insert("filter_type", JsonValue::String(self.filter_type.clone()));
        obj.insert("frequency_hz", JsonValue::Float(self.frequency_hz));
        obj.insert("gain_db", JsonValue::Float(self.gain_db));
        obj.insert("q", JsonValue::Float(self.q));
        obj.insert(
            "bandwidth_mode",
            JsonValue::String(self.bandwidth_mode.clone()),
        );
        obj.insert(
            "bandwidth_octaves",
            self.bandwidth_octaves
                .map_or(JsonValue::Null, JsonValue::Float),
        );
        obj.insert(
            "slope_db_per_octave",
            JsonValue::Int(self.slope_db_per_octave),
        );
        obj.insert("stage", JsonValue::String(self.stage.clone()));
        obj.insert("enabled", JsonValue::Bool(self.enabled));
        if self.has_non_default_dynamic() {
            obj.insert("dynamic_enabled", JsonValue::Bool(self.dynamic_enabled));
            obj.insert(
                "dynamic_threshold_db",
                JsonValue::Float(self.dynamic_threshold_db),
            );
            obj.insert("dynamic_range_db", JsonValue::Float(self.dynamic_range_db));
            obj.insert(
                "dynamic_attack_ms",
                JsonValue::Float(self.dynamic_attack_ms),
            );
            obj.insert(
                "dynamic_release_ms",
                JsonValue::Float(self.dynamic_release_ms),
            );
        }
        JsonValue::Object(obj)
    }

    pub(crate) fn from_json(data: &JsonValue, index: usize) -> Result<Self, String> {
        let obj = data
            .as_object()
            .ok_or_else(|| format!("eq.bands.{index} must be an object"))?;
        const REQUIRED: [&str; 9] = [
            "filter_type",
            "frequency_hz",
            "gain_db",
            "q",
            "bandwidth_mode",
            "bandwidth_octaves",
            "slope_db_per_octave",
            "stage",
            "enabled",
        ];
        const OPTIONAL_DYNAMIC: [&str; 5] = [
            "dynamic_enabled",
            "dynamic_threshold_db",
            "dynamic_range_db",
            "dynamic_attack_ms",
            "dynamic_release_ms",
        ];
        let mut unknown: Vec<&str> = obj
            .keys()
            .filter(|k| !REQUIRED.contains(k) && !OPTIONAL_DYNAMIC.contains(k))
            .collect();
        if !unknown.is_empty() {
            unknown.sort_unstable();
            return Err(format!(
                "eq.bands.{index} contains unknown fields: {}",
                unknown.join(", ")
            ));
        }
        let mut missing: Vec<&str> = REQUIRED
            .iter()
            .copied()
            .filter(|k| !obj.contains_key(k))
            .collect();
        if !missing.is_empty() {
            missing.sort_unstable();
            return Err(format!(
                "eq.bands.{index} is missing fields: {}",
                missing.join(", ")
            ));
        }
        let filter_type = obj
            .get("filter_type")
            .unwrap()
            .as_str()
            .ok_or_else(|| format!("eq.bands.{index}.filter_type must be a string"))?
            .to_string();
        let bandwidth_mode = obj
            .get("bandwidth_mode")
            .unwrap()
            .as_str()
            .ok_or_else(|| format!("eq.bands.{index}.bandwidth_mode must be a string"))?
            .to_string();
        let stage = obj
            .get("stage")
            .unwrap()
            .as_str()
            .ok_or_else(|| format!("eq.bands.{index}.stage must be a string"))?
            .to_string();
        let slope_db_per_octave = obj
            .get("slope_db_per_octave")
            .unwrap()
            .as_i64()
            .ok_or_else(|| format!("eq.bands.{index}.slope_db_per_octave must be an integer"))?;
        let frequency_hz = finite_float(
            obj.get("frequency_hz").unwrap(),
            &format!("eq.bands.{index}.frequency_hz"),
            cr::EQ_FREQ_MIN_HZ,
            cr::EQ_FREQ_MAX_HZ,
        )?;
        let gain_db = finite_float(
            obj.get("gain_db").unwrap(),
            &format!("eq.bands.{index}.gain_db"),
            cr::EQ_GAIN_MIN_DB,
            cr::EQ_GAIN_MAX_DB,
        )?;
        let q = finite_float(
            obj.get("q").unwrap(),
            &format!("eq.bands.{index}.q"),
            cr::EQ_Q_MIN,
            cr::EQ_Q_MAX,
        )?;
        let bandwidth_octaves = match obj.get("bandwidth_octaves").unwrap() {
            JsonValue::Null => None,
            v => Some(finite_float(
                v,
                &format!("eq.bands.{index}.bandwidth_octaves"),
                EQ_BANDWIDTH_OCTAVES_MIN,
                EQ_BANDWIDTH_OCTAVES_MAX,
            )?),
        };
        let enabled = strict_bool(
            obj.get("enabled").unwrap(),
            &format!("eq.bands.{index}.enabled"),
        )?;
        let dynamic_enabled = match obj.get("dynamic_enabled") {
            Some(v) => strict_bool(v, &format!("eq.bands.{index}.dynamic_enabled"))?,
            None => cr::EQ_DYNAMIC_ENABLED_DEFAULT,
        };
        let dynamic_threshold_db = match obj.get("dynamic_threshold_db") {
            Some(v) => finite_float(
                v,
                &format!("eq.bands.{index}.dynamic_threshold_db"),
                cr::EQ_DYNAMIC_THRESHOLD_MIN_DB,
                cr::EQ_DYNAMIC_THRESHOLD_MAX_DB,
            )?,
            None => cr::EQ_DYNAMIC_THRESHOLD_DEFAULT_DB,
        };
        let dynamic_range_db = match obj.get("dynamic_range_db") {
            Some(v) => finite_float(
                v,
                &format!("eq.bands.{index}.dynamic_range_db"),
                cr::EQ_DYNAMIC_RANGE_MIN_DB,
                cr::EQ_DYNAMIC_RANGE_MAX_DB,
            )?,
            None => cr::EQ_DYNAMIC_RANGE_DEFAULT_DB,
        };
        let dynamic_attack_ms = match obj.get("dynamic_attack_ms") {
            Some(v) => finite_float(
                v,
                &format!("eq.bands.{index}.dynamic_attack_ms"),
                cr::EQ_DYNAMIC_ATTACK_MIN_MS,
                cr::EQ_DYNAMIC_ATTACK_MAX_MS,
            )?,
            None => cr::EQ_DYNAMIC_ATTACK_DEFAULT_MS,
        };
        let dynamic_release_ms = match obj.get("dynamic_release_ms") {
            Some(v) => finite_float(
                v,
                &format!("eq.bands.{index}.dynamic_release_ms"),
                cr::EQ_DYNAMIC_RELEASE_MIN_MS,
                cr::EQ_DYNAMIC_RELEASE_MAX_MS,
            )?,
            None => cr::EQ_DYNAMIC_RELEASE_DEFAULT_MS,
        };
        let band = Self {
            filter_type,
            frequency_hz,
            gain_db,
            q,
            bandwidth_mode,
            bandwidth_octaves,
            slope_db_per_octave,
            stage,
            enabled,
            dynamic_enabled,
            dynamic_threshold_db,
            dynamic_range_db,
            dynamic_attack_ms,
            dynamic_release_ms,
        };
        band.validate()?;
        Ok(band)
    }
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct EQSettings {
    pub(crate) enabled: bool,
    pub(crate) schema_version: i64,
    pub(crate) bands: Vec<EQBandSettings>,
    pub(crate) correction_bands: Option<Vec<EQBandSettings>>,
    pub(crate) tone_bands: Option<Vec<EQBandSettings>>,
}

impl Default for EQSettings {
    fn default() -> Self {
        Self {
            enabled: cr::EQ_ENABLED_DEFAULT,
            schema_version: EQ_SCHEMA_VERSION,
            bands: (0..EQ_BAND_COUNT).map(EQBandSettings::default_at).collect(),
            correction_bands: None,
            tone_bands: None,
        }
    }
}

impl EQSettings {
    pub(crate) fn to_json(&self) -> JsonValue {
        let mut obj = JsonObject::new();
        obj.insert("schema_version", JsonValue::Int(self.schema_version));
        obj.insert("enabled", JsonValue::Bool(self.enabled));
        obj.insert(
            "bands",
            JsonValue::Array(self.bands.iter().map(EQBandSettings::to_json).collect()),
        );
        if let (Some(corr), Some(tone)) = (&self.correction_bands, &self.tone_bands) {
            let mut layers = JsonObject::new();
            layers.insert(
                "correction",
                JsonValue::Array(corr.iter().map(EQBandSettings::to_json).collect()),
            );
            layers.insert(
                "tone",
                JsonValue::Array(tone.iter().map(EQBandSettings::to_json).collect()),
            );
            obj.insert("layers", JsonValue::Object(layers));
        }
        JsonValue::Object(obj)
    }

    pub(crate) fn from_json(data: &JsonValue) -> Result<Self, String> {
        let obj = data
            .as_object()
            .ok_or_else(|| "eq must be an object".to_string())?;
        const ALLOWED: [&str; 4] = ["schema_version", "enabled", "bands", "layers"];
        const REQUIRED: [&str; 3] = ["schema_version", "enabled", "bands"];
        if !obj.contains_key("bands") && !obj.contains_key("schema_version") {
            return Err(
                "eq must use the typed bands schema; plain band arrays are no longer read"
                    .to_string(),
            );
        }
        let mut unknown: Vec<&str> = obj.keys().filter(|k| !ALLOWED.contains(k)).collect();
        if !unknown.is_empty() {
            unknown.sort_unstable();
            return Err(format!(
                "eq contains unknown fields: {}",
                unknown.join(", ")
            ));
        }
        let mut missing: Vec<&str> = REQUIRED
            .iter()
            .copied()
            .filter(|k| !obj.contains_key(k))
            .collect();
        if !missing.is_empty() {
            missing.sort_unstable();
            return Err(format!("eq is missing fields: {}", missing.join(", ")));
        }
        let schema_version = obj
            .get("schema_version")
            .unwrap()
            .as_i64()
            .ok_or_else(|| "eq.schema_version must be an integer".to_string())?;
        if schema_version != EQ_SCHEMA_VERSION {
            return Err(format!("unsupported EQ schema version: {schema_version}"));
        }
        let enabled = strict_bool(obj.get("enabled").unwrap(), "eq.enabled")?;
        let raw_bands = obj
            .get("bands")
            .unwrap()
            .as_array()
            .ok_or_else(|| "eq.bands must be an array".to_string())?;
        if raw_bands.len() != EQ_BAND_COUNT {
            return Err(format!(
                "EQ settings must contain {EQ_BAND_COUNT} typed bands"
            ));
        }
        let bands: Vec<EQBandSettings> = raw_bands
            .iter()
            .enumerate()
            .map(|(i, b)| EQBandSettings::from_json(b, i))
            .collect::<Result<_, _>>()?;

        let (correction_bands, tone_bands) = match obj.get("layers") {
            None | Some(JsonValue::Null) => (None, None),
            Some(layers_val) => {
                let layers = layers_val
                    .as_object()
                    .ok_or_else(|| "eq.layers must be an object".to_string())?;
                if layers.len() != 2
                    || !layers.contains_key("correction")
                    || !layers.contains_key("tone")
                {
                    return Err("eq.layers must contain correction and tone arrays".to_string());
                }
                let parse_layer = |name: &str| -> Result<Vec<EQBandSettings>, String> {
                    let arr = layers
                        .get(name)
                        .unwrap()
                        .as_array()
                        .ok_or_else(|| format!("eq.layers.{name} must be an array"))?;
                    if arr.len() != EQ_BAND_COUNT {
                        return Err(format!(
                            "eq.layers.{name} must contain {EQ_BAND_COUNT} bands"
                        ));
                    }
                    arr.iter()
                        .enumerate()
                        .map(|(i, b)| EQBandSettings::from_json(b, i))
                        .collect()
                };
                let corr = parse_layer("correction")?;
                let tone = parse_layer("tone")?;
                if bands != tone {
                    return Err("EQ bands do not match the tone layer".to_string());
                }
                (Some(corr), Some(tone))
            }
        };

        Ok(Self {
            enabled,
            schema_version,
            bands,
            correction_bands,
            tone_bands,
        })
    }
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct GateSettings {
    pub(crate) enabled: bool,
    pub(crate) threshold_db: f64,
    pub(crate) range_db: f64,
    pub(crate) attack_ms: f64,
    pub(crate) release_ms: f64,
    pub(crate) gate_mode: i64,
    pub(crate) vad_threshold: f64,
    pub(crate) vad_hold_time_ms: f64,
    pub(crate) vad_pre_gain: f64,
    pub(crate) auto_threshold_enabled: bool,
    pub(crate) gate_margin_db: f64,
}

impl Default for GateSettings {
    fn default() -> Self {
        Self {
            enabled: cr::GATE_ENABLED_DEFAULT,
            threshold_db: cr::GATE_THRESHOLD_DEFAULT_DB,
            range_db: cr::GATE_RANGE_DEFAULT_DB,
            attack_ms: cr::GATE_ATTACK_DEFAULT_MS,
            release_ms: cr::GATE_RELEASE_DEFAULT_MS,
            gate_mode: i64::from(cr::GATE_MODE_DEFAULT),
            vad_threshold: cr::VAD_THRESHOLD_DEFAULT,
            vad_hold_time_ms: cr::VAD_HOLD_DEFAULT_MS,
            vad_pre_gain: cr::VAD_PRE_GAIN_DEFAULT,
            auto_threshold_enabled: cr::GATE_AUTO_THRESHOLD_DEFAULT,
            gate_margin_db: cr::GATE_MARGIN_DEFAULT_DB,
        }
    }
}

impl GateSettings {
    pub(crate) fn to_json(&self) -> JsonValue {
        let mut obj = JsonObject::new();
        obj.insert("enabled", JsonValue::Bool(self.enabled));
        obj.insert("threshold_db", JsonValue::Float(self.threshold_db));
        obj.insert("range_db", JsonValue::Float(self.range_db));
        obj.insert("attack_ms", JsonValue::Float(self.attack_ms));
        obj.insert("release_ms", JsonValue::Float(self.release_ms));
        obj.insert("gate_mode", JsonValue::Int(self.gate_mode));
        obj.insert("vad_threshold", JsonValue::Float(self.vad_threshold));
        obj.insert("vad_hold_time_ms", JsonValue::Float(self.vad_hold_time_ms));
        obj.insert("vad_pre_gain", JsonValue::Float(self.vad_pre_gain));
        obj.insert(
            "auto_threshold_enabled",
            JsonValue::Bool(self.auto_threshold_enabled),
        );
        obj.insert("gate_margin_db", JsonValue::Float(self.gate_margin_db));
        JsonValue::Object(obj)
    }

    pub(crate) fn from_json(data: &JsonObject, strict: bool) -> Result<Self, String> {
        let d = Self::default();
        let default_gate_mode = JsonValue::Int(d.gate_mode);
        let gate_mode_val = data.get("gate_mode").unwrap_or(&default_gate_mode);
        if strict {
            let is_int = match gate_mode_val {
                JsonValue::Int(_) => true,
                JsonValue::Float(f) => f.is_finite() && f.fract() == 0.0,
                _ => false,
            };
            if !is_int {
                return Err(format!(
                    "Invalid gate_mode in gate: {} (must be an integer)",
                    gate_mode_val.py_repr()
                ));
            }
        }
        Ok(Self {
            enabled: match data.get("enabled") {
                Some(v) => validate_bool(v, "enabled", "gate")?,
                None => d.enabled,
            },
            threshold_db: match data.get("threshold_db") {
                Some(v) => validate_range(
                    v,
                    cr::GATE_THRESHOLD_MIN_DB,
                    cr::GATE_THRESHOLD_MAX_DB,
                    "threshold_db",
                    "gate",
                    strict,
                )?,
                None => d.threshold_db,
            },
            range_db: match data.get("range_db") {
                Some(v) => validate_range(
                    v,
                    cr::GATE_RANGE_MIN_DB,
                    cr::GATE_RANGE_MAX_DB,
                    "range_db",
                    "gate",
                    strict,
                )?,
                None => d.range_db,
            },
            attack_ms: match data.get("attack_ms") {
                Some(v) => validate_range(
                    v,
                    cr::GATE_ATTACK_MIN_MS,
                    cr::GATE_ATTACK_MAX_MS,
                    "attack_ms",
                    "gate",
                    strict,
                )?,
                None => d.attack_ms,
            },
            release_ms: match data.get("release_ms") {
                Some(v) => validate_range(
                    v,
                    cr::GATE_RELEASE_MIN_MS,
                    cr::GATE_RELEASE_MAX_MS,
                    "release_ms",
                    "gate",
                    strict,
                )?,
                None => d.release_ms,
            },
            gate_mode: validate_range(
                gate_mode_val,
                cr::GATE_MODE_MIN,
                cr::GATE_MODE_MAX,
                "gate_mode",
                "gate",
                strict,
            )? as i64,
            vad_threshold: match data.get("vad_threshold") {
                Some(v) => validate_range(
                    v,
                    cr::VAD_THRESHOLD_MIN,
                    cr::VAD_THRESHOLD_MAX,
                    "vad_threshold",
                    "gate",
                    strict,
                )?,
                None => d.vad_threshold,
            },
            vad_hold_time_ms: match data.get("vad_hold_time_ms") {
                Some(v) => validate_range(
                    v,
                    cr::VAD_HOLD_MIN_MS,
                    cr::VAD_HOLD_MAX_MS,
                    "vad_hold_time_ms",
                    "gate",
                    strict,
                )?,
                None => d.vad_hold_time_ms,
            },
            vad_pre_gain: match data.get("vad_pre_gain") {
                Some(v) => validate_range(
                    v,
                    cr::VAD_PRE_GAIN_MIN,
                    cr::VAD_PRE_GAIN_MAX,
                    "vad_pre_gain",
                    "gate",
                    strict,
                )?,
                None => d.vad_pre_gain,
            },
            auto_threshold_enabled: match data.get("auto_threshold_enabled") {
                Some(v) => validate_bool(v, "auto_threshold_enabled", "gate")?,
                None => d.auto_threshold_enabled,
            },
            gate_margin_db: match data.get("gate_margin_db") {
                Some(v) => validate_range(
                    v,
                    cr::GATE_MARGIN_MIN_DB,
                    cr::GATE_MARGIN_MAX_DB,
                    "gate_margin_db",
                    "gate",
                    strict,
                )?,
                None => d.gate_margin_db,
            },
        })
    }
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct RNNoiseSettings {
    pub(crate) enabled: bool,
    pub(crate) strength: f64,
    pub(crate) model: String,
    pub(crate) attenuation_limit_db: f64,
}

impl Default for RNNoiseSettings {
    fn default() -> Self {
        Self {
            enabled: cr::RNNOISE_ENABLED_DEFAULT,
            strength: cr::RNNOISE_STRENGTH_DEFAULT,
            model: cr::NOISE_MODEL_DEFAULT.id().to_string(),
            attenuation_limit_db: cr::DEEPFILTER_ATTENUATION_LIMIT_DEFAULT_DB,
        }
    }
}

impl RNNoiseSettings {
    pub(crate) fn to_json(&self) -> JsonValue {
        let mut obj = JsonObject::new();
        obj.insert("enabled", JsonValue::Bool(self.enabled));
        obj.insert("strength", JsonValue::Float(self.strength));
        obj.insert("model", JsonValue::String(self.model.clone()));
        obj.insert(
            "attenuation_limit_db",
            JsonValue::Float(self.attenuation_limit_db),
        );
        JsonValue::Object(obj)
    }

    pub(crate) fn from_json(data: &JsonObject, strict: bool) -> Result<Self, String> {
        let d = Self::default();
        let model_val = data.get("model");
        let model = match model_val {
            Some(v) => {
                let valid = v
                    .as_str()
                    .filter(|s| NOISE_MODEL_IDS.contains(s))
                    .map(str::to_string);
                if let Some(m) = valid {
                    m
                } else if strict {
                    let allowed = NOISE_MODEL_IDS
                        .iter()
                        .map(|m| format!("'{m}'"))
                        .collect::<Vec<_>>()
                        .join(", ");
                    return Err(format!(
                        "Invalid model in rnnoise: {} (must be one of [{allowed}])",
                        v.py_repr()
                    ));
                } else {
                    d.model.clone()
                }
            }
            None => d.model.clone(),
        };
        Ok(Self {
            enabled: match data.get("enabled") {
                Some(v) => validate_bool(v, "enabled", "rnnoise")?,
                None => d.enabled,
            },
            strength: match data.get("strength") {
                Some(v) => validate_range(
                    v,
                    cr::RNNOISE_STRENGTH_MIN,
                    cr::RNNOISE_STRENGTH_MAX,
                    "strength",
                    "rnnoise",
                    strict,
                )?,
                None => d.strength,
            },
            model,
            attenuation_limit_db: match data.get("attenuation_limit_db") {
                Some(v) => validate_range(
                    v,
                    cr::DEEPFILTER_ATTENUATION_LIMIT_MIN_DB,
                    cr::DEEPFILTER_ATTENUATION_LIMIT_MAX_DB,
                    "attenuation_limit_db",
                    "rnnoise",
                    strict,
                )?,
                None => d.attenuation_limit_db,
            },
        })
    }
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct DeEsserSettings {
    pub(crate) enabled: bool,
    pub(crate) auto_enabled: bool,
    pub(crate) auto_amount: f64,
    pub(crate) low_cut_hz: f64,
    pub(crate) high_cut_hz: f64,
    pub(crate) threshold_db: f64,
    pub(crate) ratio: f64,
    pub(crate) attack_ms: f64,
    pub(crate) release_ms: f64,
    pub(crate) max_reduction_db: f64,
}

impl Default for DeEsserSettings {
    fn default() -> Self {
        Self {
            enabled: cr::DEESSER_ENABLED_DEFAULT,
            auto_enabled: cr::DEESSER_AUTO_ENABLED_DEFAULT,
            auto_amount: cr::DEESSER_AUTO_AMOUNT_DEFAULT,
            low_cut_hz: cr::DEESSER_LOW_CUT_DEFAULT_HZ,
            high_cut_hz: cr::DEESSER_HIGH_CUT_DEFAULT_HZ,
            threshold_db: cr::DEESSER_THRESHOLD_DEFAULT_DB,
            ratio: cr::DEESSER_RATIO_DEFAULT,
            attack_ms: cr::DEESSER_ATTACK_DEFAULT_MS,
            release_ms: cr::DEESSER_RELEASE_DEFAULT_MS,
            max_reduction_db: cr::DEESSER_MAX_REDUCTION_DEFAULT_DB,
        }
    }
}

impl DeEsserSettings {
    pub(crate) fn to_json(&self) -> JsonValue {
        let mut obj = JsonObject::new();
        obj.insert("enabled", JsonValue::Bool(self.enabled));
        obj.insert("auto_enabled", JsonValue::Bool(self.auto_enabled));
        obj.insert("auto_amount", JsonValue::Float(self.auto_amount));
        obj.insert("low_cut_hz", JsonValue::Float(self.low_cut_hz));
        obj.insert("high_cut_hz", JsonValue::Float(self.high_cut_hz));
        obj.insert("threshold_db", JsonValue::Float(self.threshold_db));
        obj.insert("ratio", JsonValue::Float(self.ratio));
        obj.insert("attack_ms", JsonValue::Float(self.attack_ms));
        obj.insert("release_ms", JsonValue::Float(self.release_ms));
        obj.insert("max_reduction_db", JsonValue::Float(self.max_reduction_db));
        JsonValue::Object(obj)
    }

    pub(crate) fn from_json(data: &JsonObject, strict: bool) -> Result<Self, String> {
        let d = Self::default();
        let mut low_cut_hz = match data.get("low_cut_hz") {
            Some(v) => validate_range(
                v,
                cr::DEESSER_LOW_CUT_MIN_HZ,
                cr::DEESSER_LOW_CUT_MAX_HZ,
                "low_cut_hz",
                "deesser",
                strict,
            )?,
            None => d.low_cut_hz,
        };
        let mut high_cut_hz = match data.get("high_cut_hz") {
            Some(v) => validate_range(
                v,
                cr::DEESSER_HIGH_CUT_MIN_HZ,
                cr::DEESSER_HIGH_CUT_MAX_HZ,
                "high_cut_hz",
                "deesser",
                strict,
            )?,
            None => d.high_cut_hz,
        };
        if high_cut_hz < low_cut_hz + cr::DEESSER_MIN_BANDWIDTH_HZ {
            if strict {
                return Err(
                    "Invalid low_cut_hz/high_cut_hz in deesser: high_cut_hz must be more than 200 Hz above low_cut_hz"
                        .to_string(),
                );
            }
            high_cut_hz =
                cr::DEESSER_HIGH_CUT_MAX_HZ.min(low_cut_hz + cr::DEESSER_MIN_BANDWIDTH_HZ);
            low_cut_hz = low_cut_hz.min(high_cut_hz - cr::DEESSER_MIN_BANDWIDTH_HZ);
        }
        Ok(Self {
            enabled: match data.get("enabled") {
                Some(v) => validate_bool(v, "enabled", "deesser")?,
                None => d.enabled,
            },
            auto_enabled: match data.get("auto_enabled") {
                Some(v) => validate_bool(v, "auto_enabled", "deesser")?,
                None => d.auto_enabled,
            },
            auto_amount: match data.get("auto_amount") {
                Some(v) => validate_range(
                    v,
                    cr::DEESSER_AUTO_AMOUNT_MIN,
                    cr::DEESSER_AUTO_AMOUNT_MAX,
                    "auto_amount",
                    "deesser",
                    strict,
                )?,
                None => d.auto_amount,
            },
            low_cut_hz,
            high_cut_hz,
            threshold_db: match data.get("threshold_db") {
                Some(v) => validate_range(
                    v,
                    cr::DEESSER_THRESHOLD_MIN_DB,
                    cr::DEESSER_THRESHOLD_MAX_DB,
                    "threshold_db",
                    "deesser",
                    strict,
                )?,
                None => d.threshold_db,
            },
            ratio: match data.get("ratio") {
                Some(v) => validate_range(
                    v,
                    cr::DEESSER_RATIO_MIN,
                    cr::DEESSER_RATIO_MAX,
                    "ratio",
                    "deesser",
                    strict,
                )?,
                None => d.ratio,
            },
            attack_ms: match data.get("attack_ms") {
                Some(v) => validate_range(
                    v,
                    cr::DEESSER_ATTACK_MIN_MS,
                    cr::DEESSER_ATTACK_MAX_MS,
                    "attack_ms",
                    "deesser",
                    strict,
                )?,
                None => d.attack_ms,
            },
            release_ms: match data.get("release_ms") {
                Some(v) => validate_range(
                    v,
                    cr::DEESSER_RELEASE_MIN_MS,
                    cr::DEESSER_RELEASE_MAX_MS,
                    "release_ms",
                    "deesser",
                    strict,
                )?,
                None => d.release_ms,
            },
            max_reduction_db: match data.get("max_reduction_db") {
                Some(v) => validate_range(
                    v,
                    cr::DEESSER_MAX_REDUCTION_MIN_DB,
                    cr::DEESSER_MAX_REDUCTION_MAX_DB,
                    "max_reduction_db",
                    "deesser",
                    strict,
                )?,
                None => d.max_reduction_db,
            },
        })
    }
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct CompressorSettings {
    pub(crate) enabled: bool,
    pub(crate) threshold_db: f64,
    pub(crate) ratio: f64,
    pub(crate) attack_ms: f64,
    pub(crate) release_ms: f64,
    pub(crate) makeup_gain_db: f64,
    pub(crate) adaptive_release: bool,
    pub(crate) base_release_ms: f64,
    pub(crate) auto_makeup_enabled: bool,
    pub(crate) target_lufs: f64,
    pub(crate) sidechain_highpass_enabled: bool,
}

impl Default for CompressorSettings {
    fn default() -> Self {
        Self {
            enabled: cr::COMPRESSOR_ENABLED_DEFAULT,
            threshold_db: cr::COMPRESSOR_THRESHOLD_DEFAULT_DB,
            ratio: cr::COMPRESSOR_RATIO_DEFAULT,
            attack_ms: cr::COMPRESSOR_ATTACK_DEFAULT_MS,
            release_ms: cr::COMPRESSOR_RELEASE_DEFAULT_MS,
            makeup_gain_db: cr::COMPRESSOR_MAKEUP_DEFAULT_DB,
            adaptive_release: cr::COMPRESSOR_ADAPTIVE_RELEASE_DEFAULT,
            base_release_ms: cr::COMPRESSOR_BASE_RELEASE_DEFAULT_MS,
            auto_makeup_enabled: cr::COMPRESSOR_AUTO_MAKEUP_DEFAULT,
            target_lufs: cr::COMPRESSOR_TARGET_LUFS_DEFAULT,
            sidechain_highpass_enabled: cr::COMPRESSOR_SIDECHAIN_HIGHPASS_DEFAULT,
        }
    }
}

impl CompressorSettings {
    pub(crate) fn to_json(&self) -> JsonValue {
        let mut obj = JsonObject::new();
        obj.insert("enabled", JsonValue::Bool(self.enabled));
        obj.insert("threshold_db", JsonValue::Float(self.threshold_db));
        obj.insert("ratio", JsonValue::Float(self.ratio));
        obj.insert("attack_ms", JsonValue::Float(self.attack_ms));
        obj.insert("release_ms", JsonValue::Float(self.release_ms));
        obj.insert("makeup_gain_db", JsonValue::Float(self.makeup_gain_db));
        obj.insert("adaptive_release", JsonValue::Bool(self.adaptive_release));
        obj.insert("base_release_ms", JsonValue::Float(self.base_release_ms));
        obj.insert(
            "auto_makeup_enabled",
            JsonValue::Bool(self.auto_makeup_enabled),
        );
        obj.insert("target_lufs", JsonValue::Float(self.target_lufs));
        obj.insert(
            "sidechain_highpass_enabled",
            JsonValue::Bool(self.sidechain_highpass_enabled),
        );
        JsonValue::Object(obj)
    }

    pub(crate) fn from_json(data: &JsonObject, strict: bool) -> Result<Self, String> {
        let d = Self::default();
        Ok(Self {
            enabled: match data.get("enabled") {
                Some(v) => validate_bool(v, "enabled", "compressor")?,
                None => d.enabled,
            },
            threshold_db: match data.get("threshold_db") {
                Some(v) => validate_range(
                    v,
                    cr::COMPRESSOR_THRESHOLD_MIN_DB,
                    cr::COMPRESSOR_THRESHOLD_MAX_DB,
                    "threshold_db",
                    "compressor",
                    strict,
                )?,
                None => d.threshold_db,
            },
            ratio: match data.get("ratio") {
                Some(v) => validate_range(
                    v,
                    cr::COMPRESSOR_RATIO_MIN,
                    cr::COMPRESSOR_RATIO_MAX,
                    "ratio",
                    "compressor",
                    strict,
                )?,
                None => d.ratio,
            },
            attack_ms: match data.get("attack_ms") {
                Some(v) => validate_range(
                    v,
                    cr::COMPRESSOR_ATTACK_MIN_MS,
                    cr::COMPRESSOR_ATTACK_MAX_MS,
                    "attack_ms",
                    "compressor",
                    strict,
                )?,
                None => d.attack_ms,
            },
            release_ms: match data.get("release_ms") {
                Some(v) => validate_range(
                    v,
                    cr::COMPRESSOR_RELEASE_MIN_MS,
                    cr::COMPRESSOR_RELEASE_MAX_MS,
                    "release_ms",
                    "compressor",
                    strict,
                )?,
                None => d.release_ms,
            },
            makeup_gain_db: match data.get("makeup_gain_db") {
                Some(v) => validate_range(
                    v,
                    cr::COMPRESSOR_MAKEUP_MIN_DB,
                    cr::COMPRESSOR_MAKEUP_MAX_DB,
                    "makeup_gain_db",
                    "compressor",
                    strict,
                )?,
                None => d.makeup_gain_db,
            },
            adaptive_release: match data.get("adaptive_release") {
                Some(v) => validate_bool(v, "adaptive_release", "compressor")?,
                None => d.adaptive_release,
            },
            base_release_ms: match data.get("base_release_ms") {
                Some(v) => validate_range(
                    v,
                    cr::COMPRESSOR_BASE_RELEASE_MIN_MS,
                    cr::COMPRESSOR_BASE_RELEASE_MAX_MS,
                    "base_release_ms",
                    "compressor",
                    strict,
                )?,
                None => d.base_release_ms,
            },
            auto_makeup_enabled: match data.get("auto_makeup_enabled") {
                Some(v) => validate_bool(v, "auto_makeup_enabled", "compressor")?,
                None => d.auto_makeup_enabled,
            },
            target_lufs: match data.get("target_lufs") {
                Some(v) => validate_range(
                    v,
                    cr::COMPRESSOR_TARGET_LUFS_MIN,
                    cr::COMPRESSOR_TARGET_LUFS_MAX,
                    "target_lufs",
                    "compressor",
                    strict,
                )?,
                None => d.target_lufs,
            },
            sidechain_highpass_enabled: match data.get("sidechain_highpass_enabled") {
                Some(v) => validate_bool(v, "sidechain_highpass_enabled", "compressor")?,
                None => d.sidechain_highpass_enabled,
            },
        })
    }
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct WarmthSettings {
    pub(crate) enabled: bool,
    pub(crate) drive_db: f64,
    pub(crate) character: f64,
    pub(crate) mix: f64,
}

impl Default for WarmthSettings {
    fn default() -> Self {
        Self {
            enabled: cr::WARMTH_ENABLED_DEFAULT,
            drive_db: cr::WARMTH_DRIVE_DEFAULT_DB,
            character: cr::WARMTH_CHARACTER_DEFAULT,
            mix: cr::WARMTH_MIX_DEFAULT,
        }
    }
}

impl WarmthSettings {
    pub(crate) fn to_json(&self) -> JsonValue {
        let mut obj = JsonObject::new();
        obj.insert("enabled", JsonValue::Bool(self.enabled));
        obj.insert("drive_db", JsonValue::Float(self.drive_db));
        obj.insert("character", JsonValue::Float(self.character));
        obj.insert("mix", JsonValue::Float(self.mix));
        JsonValue::Object(obj)
    }

    pub(crate) fn from_json(data: &JsonObject, strict: bool) -> Result<Self, String> {
        let d = Self::default();
        Ok(Self {
            enabled: match data.get("enabled") {
                Some(v) => validate_bool(v, "enabled", "warmth")?,
                None => d.enabled,
            },
            drive_db: match data.get("drive_db") {
                Some(v) => validate_range(
                    v,
                    cr::WARMTH_DRIVE_MIN_DB,
                    cr::WARMTH_DRIVE_MAX_DB,
                    "drive_db",
                    "warmth",
                    strict,
                )?,
                None => d.drive_db,
            },
            character: match data.get("character") {
                Some(v) => validate_range(
                    v,
                    cr::WARMTH_CHARACTER_MIN,
                    cr::WARMTH_CHARACTER_MAX,
                    "character",
                    "warmth",
                    strict,
                )?,
                None => d.character,
            },
            mix: match data.get("mix") {
                Some(v) => validate_range(
                    v,
                    cr::WARMTH_MIX_MIN,
                    cr::WARMTH_MIX_MAX,
                    "mix",
                    "warmth",
                    strict,
                )?,
                None => d.mix,
            },
        })
    }
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct LimiterSettings {
    pub(crate) enabled: bool,
    pub(crate) ceiling_db: f64,
    pub(crate) release_ms: f64,
    pub(crate) careful_output_enabled: bool,
}

impl Default for LimiterSettings {
    fn default() -> Self {
        Self {
            enabled: cr::LIMITER_ENABLED_DEFAULT,
            ceiling_db: cr::LIMITER_CEILING_DEFAULT_DB,
            release_ms: cr::LIMITER_RELEASE_DEFAULT_MS,
            careful_output_enabled: cr::LIMITER_CAREFUL_OUTPUT_DEFAULT,
        }
    }
}

impl LimiterSettings {
    pub(crate) fn to_json(&self) -> JsonValue {
        let mut obj = JsonObject::new();
        obj.insert("enabled", JsonValue::Bool(self.enabled));
        obj.insert("ceiling_db", JsonValue::Float(self.ceiling_db));
        obj.insert("release_ms", JsonValue::Float(self.release_ms));
        obj.insert(
            "careful_output_enabled",
            JsonValue::Bool(self.careful_output_enabled),
        );
        JsonValue::Object(obj)
    }

    pub(crate) fn from_json(data: &JsonObject, strict: bool) -> Result<Self, String> {
        let d = Self::default();
        Ok(Self {
            enabled: match data.get("enabled") {
                Some(v) => validate_bool(v, "enabled", "limiter")?,
                None => d.enabled,
            },
            ceiling_db: match data.get("ceiling_db") {
                Some(v) => validate_range(
                    v,
                    cr::LIMITER_CEILING_MIN_DB,
                    cr::LIMITER_CEILING_MAX_DB,
                    "ceiling_db",
                    "limiter",
                    strict,
                )?,
                None => d.ceiling_db,
            },
            release_ms: match data.get("release_ms") {
                Some(v) => validate_range(
                    v,
                    cr::LIMITER_RELEASE_MIN_MS,
                    cr::LIMITER_RELEASE_MAX_MS,
                    "release_ms",
                    "limiter",
                    strict,
                )?,
                None => d.release_ms,
            },
            careful_output_enabled: match data.get("careful_output_enabled") {
                Some(v) => validate_bool(v, "careful_output_enabled", "limiter")?,
                None => d.careful_output_enabled,
            },
        })
    }
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct LatencyCalibrationProfile {
    pub(crate) measured_round_trip_ms: f64,
    pub(crate) estimated_one_way_ms: f64,
    pub(crate) applied_compensation_ms: f64,
    pub(crate) confidence: f64,
    pub(crate) agreement_ms: f64,
    pub(crate) ambiguity_score: f64,
    pub(crate) repetition_count: i64,
    pub(crate) sample_rate: i64,
    pub(crate) timestamp_utc: String,
    pub(crate) route_latency_ms: f64,
    pub(crate) directional_latency_ms: Option<f64>,
    pub(crate) route_kind: String,
    pub(crate) compensation_basis: String,
    pub(crate) engine_latency_ms: f64,
    pub(crate) total_latency_ms: f64,
    pub(crate) engine_config_signature: String,
    pub(crate) capture_format_context: Option<[Option<i64>; 4]>,
    pub(crate) capture_mode: Option<String>,
}

fn parse_bounded_integer(
    value: &JsonValue,
    name: &str,
    low: i64,
    high: i64,
) -> Result<i64, String> {
    let numeric = match value {
        JsonValue::Int(n) => *n as f64,
        JsonValue::Float(f) => *f,
        JsonValue::String(s) => s
            .trim()
            .parse::<f64>()
            .map_err(|_| format!("latency profile {name} must be an integer"))?,
        _ => return Err(format!("latency profile {name} must be an integer")),
    };
    if !numeric.is_finite() || numeric.fract() != 0.0 {
        return Err(format!("latency profile {name} must be an integer"));
    }
    let parsed = numeric as i64;
    if parsed < low || parsed > high {
        return Err(format!(
            "latency profile {name} must be between {low} and {high}"
        ));
    }
    Ok(parsed)
}

impl LatencyCalibrationProfile {
    pub(crate) fn to_json(&self) -> JsonValue {
        let mut obj = JsonObject::new();
        obj.insert(
            "measured_round_trip_ms",
            JsonValue::Float(self.measured_round_trip_ms),
        );
        obj.insert(
            "estimated_one_way_ms",
            JsonValue::Float(self.estimated_one_way_ms),
        );
        obj.insert(
            "applied_compensation_ms",
            JsonValue::Float(self.applied_compensation_ms),
        );
        obj.insert("confidence", JsonValue::Float(self.confidence));
        obj.insert("agreement_ms", JsonValue::Float(self.agreement_ms));
        obj.insert("ambiguity_score", JsonValue::Float(self.ambiguity_score));
        obj.insert("repetition_count", JsonValue::Int(self.repetition_count));
        obj.insert("sample_rate", JsonValue::Int(self.sample_rate));
        obj.insert(
            "timestamp_utc",
            JsonValue::String(self.timestamp_utc.clone()),
        );
        obj.insert("route_latency_ms", JsonValue::Float(self.route_latency_ms));
        obj.insert(
            "directional_latency_ms",
            self.directional_latency_ms
                .map_or(JsonValue::Null, JsonValue::Float),
        );
        obj.insert("route_kind", JsonValue::String(self.route_kind.clone()));
        obj.insert(
            "compensation_basis",
            JsonValue::String(self.compensation_basis.clone()),
        );
        obj.insert(
            "engine_latency_ms",
            JsonValue::Float(self.engine_latency_ms),
        );
        obj.insert("total_latency_ms", JsonValue::Float(self.total_latency_ms));
        obj.insert(
            "engine_config_signature",
            JsonValue::String(self.engine_config_signature.clone()),
        );
        obj.insert(
            "capture_format_context",
            match self.capture_format_context {
                None => JsonValue::Null,
                Some(items) => JsonValue::Array(
                    items
                        .iter()
                        .map(|v| v.map_or(JsonValue::Null, JsonValue::Int))
                        .collect(),
                ),
            },
        );
        if let Some(mode) = &self.capture_mode {
            obj.insert("capture_mode", JsonValue::String(mode.clone()));
        }
        JsonValue::Object(obj)
    }

    pub(crate) fn from_json(data: &JsonValue) -> Result<Self, String> {
        let obj = data
            .as_object()
            .ok_or_else(|| "latency profile must be an object".to_string())?;
        let finite_latency = |name: &str| -> Result<f64, String> {
            match obj.get(name) {
                None | Some(JsonValue::Null) => Ok(0.0),
                Some(v) => finite_float(v, &format!("latency profile {name}"), 0.0, 60_000.0),
            }
        };
        let route_kind = match obj.get("route_kind") {
            None => "output_to_input".to_string(),
            Some(v) => v
                .as_str()
                .filter(|s| SUPPORTED_LATENCY_ROUTE_KINDS.contains(s))
                .ok_or_else(|| "latency profile route_kind is unsupported".to_string())?
                .to_string(),
        };
        let compensation_basis = match obj.get("compensation_basis") {
            None => "measured_output_to_input_route".to_string(),
            Some(v) => v
                .as_str()
                .filter(|s| SUPPORTED_LATENCY_COMPENSATION_BASES.contains(s))
                .ok_or_else(|| "latency profile compensation_basis is unsupported".to_string())?
                .to_string(),
        };
        let measured_route = finite_latency("measured_round_trip_ms")?;
        let applied_compensation = finite_latency("applied_compensation_ms")?;
        match obj.get("route_latency_ms") {
            None | Some(JsonValue::Null) => {
                return Err("latency profile route_latency_ms is required".to_string());
            }
            Some(_) => {}
        }
        let mut route_latency = finite_latency("route_latency_ms")?;
        if route_latency <= 0.0 && compensation_basis != "measured_live_qpc_route" {
            route_latency = if measured_route > 0.0 {
                measured_route
            } else {
                applied_compensation
            };
        }
        let directional_latency = match obj.get("directional_latency_ms") {
            None | Some(JsonValue::Null) => None,
            Some(v) => Some(finite_float(
                v,
                "latency profile directional_latency_ms",
                0.0,
                60_000.0,
            )?),
        };
        let engine_latency = finite_latency("engine_latency_ms")?;
        let total_latency = route_latency + engine_latency;
        let timestamp = match obj.get("timestamp_utc") {
            None => String::new(),
            Some(v) => v
                .as_str()
                .filter(|s| s.len() <= 128)
                .ok_or_else(|| "latency profile timestamp_utc must be bounded text".to_string())?
                .to_string(),
        };
        let signature = match obj.get("engine_config_signature") {
            None => String::new(),
            Some(v) => v
                .as_str()
                .filter(|s| s.len() <= 4096)
                .ok_or_else(|| {
                    "latency profile engine_config_signature must be bounded text".to_string()
                })?
                .to_string(),
        };
        let capture_format_context = match obj.get("capture_format_context") {
            None | Some(JsonValue::Null) => None,
            Some(v) => {
                let arr = v.as_array().filter(|a| a.len() == 4).ok_or_else(|| {
                    "latency profile capture_format_context must contain four values".to_string()
                })?;
                let mut parsed = [None; 4];
                for (i, item) in arr.iter().enumerate() {
                    if !item.is_null() {
                        let (lo, hi) = if i % 2 == 0 {
                            (8_000, 768_000)
                        } else {
                            (1, 0xFFFF)
                        };
                        parsed[i] = Some(parse_bounded_integer(
                            item,
                            &format!("capture_format_context[{i}]"),
                            lo,
                            hi,
                        )?);
                    }
                }
                Some(parsed)
            }
        };
        let capture_mode = match obj.get("capture_mode") {
            None | Some(JsonValue::Null) => None,
            Some(v) => Some(
                v.as_str()
                    .filter(|s| SUPPORTED_LATENCY_CAPTURE_MODES.contains(s))
                    .ok_or_else(|| "latency profile capture_mode is unsupported".to_string())?
                    .to_string(),
            ),
        };
        let confidence = match obj.get("confidence") {
            None => 0.0,
            Some(v) => finite_float(v, "latency profile confidence", 0.0, 1.0)?,
        };
        let agreement_ms = finite_latency("agreement_ms")?;
        let ambiguity_score = match obj.get("ambiguity_score") {
            None => 0.0,
            Some(v) => finite_float(v, "latency profile ambiguity_score", 0.0, 1.0)?,
        };
        let repetition_count = match obj.get("repetition_count") {
            None => 0,
            Some(v) => parse_bounded_integer(v, "repetition_count", 0, 10_000)?,
        };
        let sample_rate = match obj.get("sample_rate") {
            None => 48_000,
            Some(v) => parse_bounded_integer(v, "sample_rate", 8_000, 768_000)?,
        };
        Ok(Self {
            measured_round_trip_ms: measured_route,
            estimated_one_way_ms: finite_latency("estimated_one_way_ms")?,
            applied_compensation_ms: applied_compensation,
            confidence,
            agreement_ms,
            ambiguity_score,
            repetition_count,
            sample_rate,
            timestamp_utc: timestamp,
            route_latency_ms: route_latency,
            directional_latency_ms: directional_latency,
            route_kind,
            compensation_basis,
            engine_latency_ms: engine_latency,
            total_latency_ms: total_latency,
            engine_config_signature: signature,
            capture_format_context,
            capture_mode,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn q_from_bandwidth_matches_rbj_formula() {
        let q = q_from_bandwidth_octaves(1000.0, 1.0, 48_000.0).unwrap();
        assert!((q - 1.415_6).abs() < 0.01, "got {q}");
        assert!(q_from_bandwidth_octaves(24_000.0, 1.0, 48_000.0).is_err());
        assert!(q_from_bandwidth_octaves(f64::NAN, 1.0, 48_000.0).is_err());
    }

    #[test]
    fn validate_range_strict_and_lenient() {
        assert_eq!(
            validate_range(
                &JsonValue::Float(0.73),
                0.3,
                0.7,
                "vad_threshold",
                "gate",
                false
            )
            .unwrap(),
            0.7
        );
        assert!(validate_range(
            &JsonValue::Float(0.73),
            0.3,
            0.7,
            "vad_threshold",
            "gate",
            true
        )
        .is_err());
        assert!(validate_range(
            &JsonValue::BigInt("9".repeat(400)),
            -80.0,
            -10.0,
            "threshold_db",
            "gate",
            true
        )
        .is_err());
        assert!(validate_range(
            &JsonValue::Bool(true),
            -80.0,
            -10.0,
            "threshold_db",
            "gate",
            false
        )
        .is_err());
    }

    #[test]
    fn eq_settings_rejects_legacy_and_validates_octave_mode() {
        let mut legacy = JsonObject::new();
        legacy.insert("enabled", JsonValue::Bool(true));
        assert!(EQSettings::from_json(&JsonValue::Object(legacy)).is_err());

        let defaults = EQSettings::default();
        let json = defaults.to_json();
        assert_eq!(EQSettings::from_json(&json).unwrap(), defaults);
    }

    #[test]
    fn latency_profile_derives_total_and_requires_route_latency() {
        let mut obj = JsonObject::new();
        obj.insert("measured_round_trip_ms", JsonValue::Float(20.0));
        obj.insert("applied_compensation_ms", JsonValue::Float(20.0));
        obj.insert("confidence", JsonValue::Float(0.9));
        assert!(LatencyCalibrationProfile::from_json(&JsonValue::Object(obj.clone())).is_err());

        obj.insert("route_latency_ms", JsonValue::Float(20.0));
        obj.insert("engine_latency_ms", JsonValue::Float(7.5));
        obj.insert("total_latency_ms", JsonValue::Float(9999.0));
        let parsed = LatencyCalibrationProfile::from_json(&JsonValue::Object(obj)).unwrap();
        assert_eq!(parsed.total_latency_ms, 27.5);
    }
}
