"""Typed config dataclasses and public constants."""

from __future__ import annotations

import math
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from typing import Any, Protocol


def _native_eq_constants() -> Mapping[str, Any]:
    """Read optional canonical EQ constants from ``mic_eq_core.processing_constants()``."""
    try:
        from .. import mic_eq_core

        getter = getattr(mic_eq_core, "processing_constants", None)
        if callable(getter):
            all_constants = getter()
            eq_constants = (
                all_constants.get("eq") if isinstance(all_constants, Mapping) else None
            )
            if isinstance(eq_constants, Mapping):
                return eq_constants
    except (ImportError, OSError, AttributeError, RuntimeError):
        pass
    return {}


def _merge_eq_bounds(
    target: dict[str, tuple[float, float]],
    source: object,
) -> None:
    if not isinstance(source, Mapping):
        return
    for key in target:
        bounds = source.get(key)
        if isinstance(bounds, (tuple, list)) and len(bounds) == 2:
            try:
                lo, hi = float(bounds[0]), float(bounds[1])
            except (TypeError, ValueError):
                continue
            if math.isfinite(lo) and math.isfinite(hi) and lo < hi:
                target[key] = (lo, hi)


def _native_eq_bounds() -> dict[str, tuple[float, float]]:
    """Read EQ bounds from ``processing_constants()``, then ``processing_ranges()``, with Rust-matching defaults."""
    merged: dict[str, tuple[float, float]] = {
        "frequency_hz": (20.0, 20_000.0),
        "gain_db": (-12.0, 12.0),
        "q": (0.1, 10.0),
        "bandwidth_octaves": (0.1, 8.0),
    }
    try:
        from .. import processing_ranges as _processing_ranges

        _merge_eq_bounds(merged, _processing_ranges().get("eq"))
    except (ImportError, OSError, AttributeError, RuntimeError):
        pass
    _merge_eq_bounds(merged, _native_eq_constants())
    return merged


def _native_eq_default_q() -> float:
    """Read default EQ Q from ``processing_constants()``, then ``processing_defaults()``."""
    eq_constants = _native_eq_constants()
    if "default_q" in eq_constants:
        try:
            value = float(eq_constants["default_q"])
            if math.isfinite(value) and value > 0.0:
                return value
        except (TypeError, ValueError):
            pass
    try:
        from .. import mic_eq_core

        getter = getattr(mic_eq_core, "processing_defaults", None)
        if callable(getter):
            all_defaults = getter()
            eq_defaults = all_defaults.get("eq") if isinstance(all_defaults, Mapping) else None
            if isinstance(eq_defaults, Mapping) and "default_q" in eq_defaults:
                value = float(eq_defaults["default_q"])
                if math.isfinite(value) and value > 0.0:
                    return value
    except (ImportError, OSError, AttributeError, RuntimeError, TypeError, ValueError):
        pass
    return 1.41


def _native_eq_band_count() -> int:
    eq_constants = _native_eq_constants()
    for key in ("num_bands", "band_count"):
        raw = eq_constants.get(key)
        if isinstance(raw, int) and not isinstance(raw, bool) and raw > 0:
            return raw
    return 10


def _native_eq_frequencies(band_count: int) -> list[float]:
    fallback = [
        80.0,
        160.0,
        320.0,
        640.0,
        1280.0,
        2500.0,
        5000.0,
        8000.0,
        12000.0,
        16000.0,
    ]
    eq_constants = _native_eq_constants()
    for key in ("default_frequencies", "frequencies"):
        raw = eq_constants.get(key)
        if isinstance(raw, (list, tuple)) and len(raw) == band_count:
            try:
                parsed = [float(v) for v in raw]
            except (TypeError, ValueError):
                continue
            if all(math.isfinite(v) and v > 0.0 for v in parsed):
                return parsed
    return fallback


def _native_eq_slopes() -> frozenset[int]:
    eq_constants = _native_eq_constants()
    for key in ("supported_pass_slopes_db_per_octave", "slopes_db_per_octave"):
        raw = eq_constants.get(key)
        if isinstance(raw, (list, tuple, set, frozenset)) and raw:
            if all(isinstance(v, int) and not isinstance(v, bool) and v > 0 for v in raw):
                return frozenset(raw)
    return frozenset({12, 24, 36, 48})


def _native_eq_dynamic_bounds() -> dict[str, tuple[float, float]]:
    """Read dynamic EQ bounds from ``processing_constants()['eq']`` with Rust-matching defaults."""
    merged: dict[str, tuple[float, float]] = {
        "dynamic_threshold_db": (-60.0, 0.0),
        "dynamic_range_db": (-18.0, 18.0),
        "dynamic_attack_ms": (1.0, 100.0),
        "dynamic_release_ms": (10.0, 500.0),
    }
    _merge_eq_bounds(merged, _native_eq_constants())
    return merged


def _native_eq_dynamic_defaults() -> dict[str, Any]:
    """Read dynamic EQ defaults from ``processing_constants()['eq']`` with Rust-matching defaults."""
    defaults: dict[str, Any] = {
        "enabled": False,
        "threshold_db": -24.0,
        "range_db": 0.0,
        "attack_ms": 15.0,
        "release_ms": 120.0,
    }
    raw = _native_eq_constants().get("dynamic_defaults")
    if isinstance(raw, Mapping):
        if isinstance(raw.get("enabled"), bool):
            defaults["enabled"] = raw["enabled"]
        for key in ("threshold_db", "range_db", "attack_ms", "release_ms"):
            val = raw.get(key)
            if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)):
                defaults[key] = float(val)
    return defaults


_EQ_BOUNDS = _native_eq_bounds()
EQ_DYNAMIC_BOUNDS = _native_eq_dynamic_bounds()
EQ_DYNAMIC_DEFAULTS = _native_eq_dynamic_defaults()
EQ_BAND_COUNT = _native_eq_band_count()
EQ_FREQUENCIES = _native_eq_frequencies(EQ_BAND_COUNT)
EQ_DEFAULT_Q = _native_eq_default_q()
# 1/3-octave graphic EQ prior used by Auto-EQ (distinct from parametric band default).
AUTO_EQ_DEFAULT_Q = 4.33
EQ_SCHEMA_VERSION = 3
EQ_FILTER_TYPES = frozenset(
    {
        "bell",
        "notch",
        "low_shelf",
        "high_shelf",
        "high_pass",
        "low_pass",
    }
)
EQ_BANDWIDTH_MODES = frozenset({"q", "octaves"})
# Per-band stage stays combined; schema v3 represents correction and tone
# through separate layers on EQSettings.
EQ_STAGES = frozenset({"combined"})
EQ_SLOPES_DB_PER_OCTAVE = _native_eq_slopes()
EQ_RUNTIME_SAMPLE_RATE = 48_000.0

ANALYSIS_MIN_PEAK_COUNT = 3
ANALYSIS_MIN_DYNAMIC_RANGE = 20
ANALYSIS_MIN_SNR = 12
ANALYSIS_MAX_SPECTRAL_FLATNESS = 0.8


class _SizedBandValues(Protocol):
    """Structural input accepted by legacy list and NumPy-array callers."""

    def __len__(self) -> int: ...

    def __iter__(self) -> Iterator[Any]: ...


def q_from_bandwidth_octaves(
    frequency_hz: float,
    bandwidth_octaves: float,
    sample_rate: float = EQ_RUNTIME_SAMPLE_RATE,
) -> float:
    """Return the exact RBJ digital-Q equivalent of an octave bandwidth."""
    values = (frequency_hz, bandwidth_octaves, sample_rate)
    if any(
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
        for value in values
    ):
        raise ValueError("frequency, bandwidth, and sample rate must be finite")
    frequency = float(frequency_hz)
    bandwidth = float(bandwidth_octaves)
    rate = float(sample_rate)
    if frequency <= 0.0 or bandwidth <= 0.0 or rate <= 0.0:
        raise ValueError("frequency, bandwidth, and sample rate must be positive")
    if frequency >= rate / 2.0:
        raise ValueError("frequency must be below Nyquist")
    omega = 2.0 * math.pi * frequency / rate
    argument = (
        math.log(2.0)
        * 0.5
        * bandwidth
        * omega
        / math.sin(omega)
    )
    if argument > 700.0:
        return 0.0
    return 1.0 / (2.0 * math.sinh(argument))


@dataclass
class GateSettings:
    """Noise gate settings."""

    enabled: bool = True
    threshold_db: float = -40.0
    range_db: float = 36.0
    attack_ms: float = 10.0
    release_ms: float = 100.0
    gate_mode: int = 0
    vad_threshold: float = 0.48
    vad_hold_time_ms: float = 200.0
    vad_pre_gain: float = 1.0
    auto_threshold_enabled: bool = True
    gate_margin_db: float = 10.0


def _finite_float(
    value: object,
    *,
    name: str,
    low: float,
    high: float,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number")
    try:
        parsed = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} must be a finite number") from exc
    if not math.isfinite(parsed):
        raise ValueError(f"{name} must be a finite number")
    if not low <= parsed <= high:
        raise ValueError(f"{name} must be between {low} and {high}")
    return parsed


def _strict_bool(value: object, *, name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be true or false")
    return value


@dataclass(frozen=True, slots=True)
class EQBandSettings:
    """One immutable serialized EQ band."""

    filter_type: str
    frequency_hz: float
    gain_db: float
    q: float
    bandwidth_mode: str = "q"
    bandwidth_octaves: float | None = None
    slope_db_per_octave: int = 12
    stage: str = "combined"
    enabled: bool = True
    dynamic_enabled: bool = bool(EQ_DYNAMIC_DEFAULTS["enabled"])
    dynamic_threshold_db: float = float(EQ_DYNAMIC_DEFAULTS["threshold_db"])
    dynamic_range_db: float = float(EQ_DYNAMIC_DEFAULTS["range_db"])
    dynamic_attack_ms: float = float(EQ_DYNAMIC_DEFAULTS["attack_ms"])
    dynamic_release_ms: float = float(EQ_DYNAMIC_DEFAULTS["release_ms"])

    def __post_init__(self) -> None:
        if self.filter_type not in EQ_FILTER_TYPES:
            raise ValueError(f"unsupported EQ filter type: {self.filter_type}")
        freq_lo, freq_hi = _EQ_BOUNDS["frequency_hz"]
        gain_lo, gain_hi = _EQ_BOUNDS["gain_db"]
        q_lo, q_hi = _EQ_BOUNDS["q"]
        bw_lo, bw_hi = _EQ_BOUNDS["bandwidth_octaves"]
        _finite_float(
            self.frequency_hz,
            name="frequency_hz",
            low=freq_lo,
            high=freq_hi,
        )
        _finite_float(self.gain_db, name="gain_db", low=gain_lo, high=gain_hi)
        _finite_float(self.q, name="q", low=q_lo, high=q_hi)
        if self.bandwidth_mode not in EQ_BANDWIDTH_MODES:
            raise ValueError(
                f"unsupported EQ bandwidth mode: {self.bandwidth_mode}"
            )
        if self.bandwidth_octaves is not None:
            _finite_float(
                self.bandwidth_octaves,
                name="bandwidth_octaves",
                low=bw_lo,
                high=bw_hi,
            )
        if (
            self.bandwidth_mode == "octaves"
            and self.bandwidth_octaves is None
        ):
            raise ValueError(
                "bandwidth_octaves is required when bandwidth_mode is octaves"
            )
        if self.bandwidth_mode == "q" and self.bandwidth_octaves is not None:
            raise ValueError(
                "bandwidth_octaves must be null when bandwidth_mode is q"
            )
        if self.bandwidth_mode == "octaves":
            if self.filter_type not in {"bell", "notch"}:
                raise ValueError(
                    "octave bandwidth is supported only for bell and notch"
                )
            bandwidth_octaves = self.bandwidth_octaves
            if bandwidth_octaves is None:
                raise ValueError(
                    "bandwidth_octaves is required when bandwidth_mode is octaves"
                )
            equivalent_q = q_from_bandwidth_octaves(
                self.frequency_hz,
                bandwidth_octaves,
            )
            if not 0.1 <= equivalent_q <= 10.0:
                raise ValueError(
                    "octave bandwidth resolves outside the supported Q range"
                )
            if not math.isclose(
                float(self.q),
                equivalent_q,
                rel_tol=1.0e-6,
                abs_tol=1.0e-8,
            ):
                raise ValueError(
                    "q must match the octave-bandwidth equivalent at 48 kHz"
                )
        if self.slope_db_per_octave not in EQ_SLOPES_DB_PER_OCTAVE:
            raise ValueError(
                f"unsupported EQ slope: {self.slope_db_per_octave}"
            )
        if self.stage not in EQ_STAGES:
            raise ValueError(f"unsupported EQ stage: {self.stage}")
        _strict_bool(self.enabled, name="enabled")
        _strict_bool(self.dynamic_enabled, name="dynamic_enabled")
        for field_name in (
            "dynamic_threshold_db",
            "dynamic_range_db",
            "dynamic_attack_ms",
            "dynamic_release_ms",
        ):
            lo, hi = EQ_DYNAMIC_BOUNDS[field_name]
            _finite_float(getattr(self, field_name), name=field_name, low=lo, high=hi)

    def _has_non_default_dynamic(self) -> bool:
        return (
            self.dynamic_enabled != bool(EQ_DYNAMIC_DEFAULTS["enabled"])
            or self.dynamic_threshold_db != float(EQ_DYNAMIC_DEFAULTS["threshold_db"])
            or self.dynamic_range_db != float(EQ_DYNAMIC_DEFAULTS["range_db"])
            or self.dynamic_attack_ms != float(EQ_DYNAMIC_DEFAULTS["attack_ms"])
            or self.dynamic_release_ms != float(EQ_DYNAMIC_DEFAULTS["release_ms"])
        )

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        if not self._has_non_default_dynamic():
            for key in (
                "dynamic_enabled",
                "dynamic_threshold_db",
                "dynamic_range_db",
                "dynamic_attack_ms",
                "dynamic_release_ms",
            ):
                payload.pop(key, None)
        return payload

    def to_native(self) -> tuple[str, float, float, float, int, bool]:
        return (self.filter_type, self.frequency_hz, self.gain_db, self.q,
                self.slope_db_per_octave, self.enabled)

    def dynamic_to_native(self) -> tuple[bool, float, float, float, float]:
        return (
            self.dynamic_enabled,
            float(self.dynamic_threshold_db),
            float(self.dynamic_range_db),
            float(self.dynamic_attack_ms),
            float(self.dynamic_release_ms),
        )

    @classmethod
    def from_dict(cls, data: object, *, index: int) -> "EQBandSettings":
        if not isinstance(data, Mapping):
            raise ValueError(f"eq.bands.{index} must be an object")
        required = {
            "filter_type",
            "frequency_hz",
            "gain_db",
            "q",
            "bandwidth_mode",
            "bandwidth_octaves",
            "slope_db_per_octave",
            "stage",
            "enabled",
        }
        optional_dynamic = {
            "dynamic_enabled",
            "dynamic_threshold_db",
            "dynamic_range_db",
            "dynamic_attack_ms",
            "dynamic_release_ms",
        }
        allowed = required | optional_dynamic
        unknown = set(data) - allowed
        if unknown:
            raise ValueError(
                f"eq.bands.{index} contains unknown fields: "
                f"{', '.join(sorted(str(key) for key in unknown))}"
            )
        missing = required - set(data)
        if missing:
            raise ValueError(
                f"eq.bands.{index} is missing fields: "
                f"{', '.join(sorted(missing))}"
            )
        filter_type = data["filter_type"]
        bandwidth_mode = data["bandwidth_mode"]
        stage = data["stage"]
        slope = data["slope_db_per_octave"]
        if not isinstance(filter_type, str):
            raise ValueError(f"eq.bands.{index}.filter_type must be a string")
        if not isinstance(bandwidth_mode, str):
            raise ValueError(
                f"eq.bands.{index}.bandwidth_mode must be a string"
            )
        if not isinstance(stage, str):
            raise ValueError(f"eq.bands.{index}.stage must be a string")
        if isinstance(slope, bool) or not isinstance(slope, int):
            raise ValueError(
                f"eq.bands.{index}.slope_db_per_octave must be an integer"
            )
        bandwidth = data["bandwidth_octaves"]
        dyn_enabled = _strict_bool(
            data.get("dynamic_enabled", bool(EQ_DYNAMIC_DEFAULTS["enabled"])),
            name=f"eq.bands.{index}.dynamic_enabled",
        )
        dyn_thr_lo, dyn_thr_hi = EQ_DYNAMIC_BOUNDS["dynamic_threshold_db"]
        dyn_rng_lo, dyn_rng_hi = EQ_DYNAMIC_BOUNDS["dynamic_range_db"]
        dyn_atk_lo, dyn_atk_hi = EQ_DYNAMIC_BOUNDS["dynamic_attack_ms"]
        dyn_rel_lo, dyn_rel_hi = EQ_DYNAMIC_BOUNDS["dynamic_release_ms"]
        return cls(
            filter_type=filter_type,
            frequency_hz=_finite_float(
                data["frequency_hz"],
                name=f"eq.bands.{index}.frequency_hz",
                low=20.0,
                high=20_000.0,
            ),
            gain_db=_finite_float(
                data["gain_db"],
                name=f"eq.bands.{index}.gain_db",
                low=-12.0,
                high=12.0,
            ),
            q=_finite_float(
                data["q"],
                name=f"eq.bands.{index}.q",
                low=0.1,
                high=10.0,
            ),
            bandwidth_mode=bandwidth_mode,
            bandwidth_octaves=(
                None
                if bandwidth is None
                else _finite_float(
                    bandwidth,
                    name=f"eq.bands.{index}.bandwidth_octaves",
                    low=0.1,
                    high=8.0,
                )
            ),
            slope_db_per_octave=slope,
            stage=stage,
            enabled=_strict_bool(
                data["enabled"],
                name=f"eq.bands.{index}.enabled",
            ),
            dynamic_enabled=dyn_enabled,
            dynamic_threshold_db=_finite_float(
                data.get("dynamic_threshold_db", float(EQ_DYNAMIC_DEFAULTS["threshold_db"])),
                name=f"eq.bands.{index}.dynamic_threshold_db",
                low=dyn_thr_lo,
                high=dyn_thr_hi,
            ),
            dynamic_range_db=_finite_float(
                data.get("dynamic_range_db", float(EQ_DYNAMIC_DEFAULTS["range_db"])),
                name=f"eq.bands.{index}.dynamic_range_db",
                low=dyn_rng_lo,
                high=dyn_rng_hi,
            ),
            dynamic_attack_ms=_finite_float(
                data.get("dynamic_attack_ms", float(EQ_DYNAMIC_DEFAULTS["attack_ms"])),
                name=f"eq.bands.{index}.dynamic_attack_ms",
                low=dyn_atk_lo,
                high=dyn_atk_hi,
            ),
            dynamic_release_ms=_finite_float(
                data.get("dynamic_release_ms", float(EQ_DYNAMIC_DEFAULTS["release_ms"])),
                name=f"eq.bands.{index}.dynamic_release_ms",
                low=dyn_rel_lo,
                high=dyn_rel_hi,
            ),
        )


def _default_filter_type(index: int) -> str:
    if index == 0:
        return "low_shelf"
    if index == EQ_BAND_COUNT - 1:
        return "high_shelf"
    return "bell"


def _legacy_bands(
    frequencies: _SizedBandValues,
    gains: _SizedBandValues,
    qs: _SizedBandValues,
) -> tuple[EQBandSettings, ...]:
    if not (
        len(frequencies) == len(gains) == len(qs) == EQ_BAND_COUNT
    ):
        raise ValueError(f"EQ settings must contain {EQ_BAND_COUNT} bands")
    return tuple(
        EQBandSettings(
            filter_type=_default_filter_type(index),
            frequency_hz=_finite_float(
                frequency,
                name=f"band_freqs.{index}",
                low=20.0,
                high=20_000.0,
            ),
            gain_db=_finite_float(
                gain,
                name=f"band_gains.{index}",
                low=-12.0,
                high=12.0,
            ),
            q=_finite_float(
                q,
                name=f"band_qs.{index}",
                low=0.1,
                high=10.0,
            ),
        )
        for index, (frequency, gain, q) in enumerate(
            zip(frequencies, gains, qs)
        )
    )


@dataclass(init=False)
class EQSettings:
    """Versioned EQ schema with optional independent correction and tone layers.

    ``bands`` is the editable tone stage. Correction is processed separately,
    so tone filter geometry and gains never rewrite calibration.
    """

    enabled: bool
    schema_version: int
    bands: tuple[EQBandSettings, ...]
    correction_bands: tuple[EQBandSettings, ...] | None
    tone_bands: tuple[EQBandSettings, ...] | None

    def __init__(
        self,
        enabled: bool = True,
        band_freqs: _SizedBandValues | None = None,
        band_gains: _SizedBandValues | None = None,
        band_qs: _SizedBandValues | None = None,
        *,
        schema_version: int = EQ_SCHEMA_VERSION,
        bands: Sequence[EQBandSettings] | None = None,
        correction_bands: Sequence[EQBandSettings] | None = None,
        tone_bands: Sequence[EQBandSettings] | None = None,
    ) -> None:
        self.enabled = _strict_bool(enabled, name="eq.enabled")
        if schema_version != EQ_SCHEMA_VERSION:
            raise ValueError(f"unsupported EQ schema version: {schema_version}")
        self.schema_version = schema_version
        if (correction_bands is None) != (tone_bands is None):
            raise ValueError(
                "correction and tone layers must be supplied together"
            )
        if correction_bands is not None and tone_bands is not None:
            parsed_correction = tuple(correction_bands)
            parsed_tone = tuple(tone_bands)
            if len(parsed_correction) != EQ_BAND_COUNT or len(parsed_tone) != EQ_BAND_COUNT:
                raise ValueError(
                    f"EQ layers must contain {EQ_BAND_COUNT} typed bands"
                )
            if not all(
                isinstance(band, EQBandSettings)
                for band in parsed_correction + parsed_tone
            ):
                raise ValueError("EQ layers must contain typed bands")
            self.correction_bands = parsed_correction
            self.tone_bands = parsed_tone
        else:
            self.correction_bands = None
            self.tone_bands = None
        if bands is not None:
            if any(
                value is not None
                for value in (band_freqs, band_gains, band_qs)
            ):
                raise ValueError(
                    "EQ bands cannot be combined with legacy band arrays"
                )
            parsed_bands = tuple(bands)
            if len(parsed_bands) != EQ_BAND_COUNT or not all(
                isinstance(band, EQBandSettings) for band in parsed_bands
            ):
                raise ValueError(
                    f"EQ settings must contain {EQ_BAND_COUNT} typed bands"
                )
            self.bands = parsed_bands
        else:
            self.bands = _legacy_bands(
                EQ_FREQUENCIES if band_freqs is None else band_freqs,
                [0.0] * EQ_BAND_COUNT if band_gains is None else band_gains,
                [1.41] * EQ_BAND_COUNT if band_qs is None else band_qs,
            )
        if self.tone_bands is not None:
            if bands is not None and self.bands != self.tone_bands:
                raise ValueError("EQ bands do not match the tone layer")
            self.bands = self.tone_bands

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "schema_version": self.schema_version,
            "enabled": self.enabled,
            "bands": [band.to_dict() for band in self.bands],
        }
        if self.correction_bands is not None and self.tone_bands is not None:
            payload["layers"] = {
                "correction": [
                    band.to_dict() for band in self.correction_bands
                ],
                "tone": [band.to_dict() for band in self.tone_bands],
            }
        return payload

    @classmethod
    def from_dict(cls, data: object) -> "EQSettings":
        if not isinstance(data, Mapping):
            raise ValueError("eq must be an object")
        new_fields = {"schema_version", "enabled", "bands", "layers"}
        required_fields = {"schema_version", "enabled", "bands"}
        fields = set(data)
        if "bands" not in data and "schema_version" not in data:
            raise ValueError(
                "eq must use the typed bands schema; plain band arrays are no longer read"
            )
        unknown = fields - new_fields
        if unknown:
            raise ValueError(
                "eq contains unknown fields: "
                + ", ".join(sorted(str(key) for key in unknown))
            )
        if not required_fields.issubset(fields):
            missing = required_fields - fields
            raise ValueError(
                "eq is missing fields: "
                + ", ".join(sorted(str(key) for key in missing))
            )
        schema_version = data["schema_version"]
        if isinstance(schema_version, bool) or not isinstance(
            schema_version,
            int,
        ):
            raise ValueError("eq.schema_version must be an integer")
        raw_bands = data["bands"]
        if not isinstance(raw_bands, list):
            raise ValueError("eq.bands must be an array")
        layers = data.get("layers")
        correction_bands: list[EQBandSettings] | None = None
        tone_bands: list[EQBandSettings] | None = None
        if layers is not None:
            if not isinstance(layers, Mapping):
                raise ValueError("eq.layers must be an object")
            if set(layers) != {"correction", "tone"}:
                raise ValueError(
                    "eq.layers must contain correction and tone arrays"
                )

            def parse_layer(name: str) -> list[EQBandSettings]:
                raw_layer = layers[name]
                if not isinstance(raw_layer, list):
                    raise ValueError(f"eq.layers.{name} must be an array")
                if len(raw_layer) != EQ_BAND_COUNT:
                    raise ValueError(
                        f"eq.layers.{name} must contain {EQ_BAND_COUNT} bands"
                    )
                return [
                    EQBandSettings.from_dict(
                        band,
                        index=index,
                    )
                    for index, band in enumerate(raw_layer)
                ]

            correction_bands = parse_layer("correction")
            tone_bands = parse_layer("tone")
        return cls(
            enabled=_strict_bool(data["enabled"], name="eq.enabled"),
            schema_version=schema_version,
            bands=[
                EQBandSettings.from_dict(band, index=index)
                for index, band in enumerate(raw_bands)
            ],
            correction_bands=correction_bands,
            tone_bands=tone_bands,
        )

    def _replace_values(self, field_name: str, values: Sequence[object]) -> None:
        if len(values) != EQ_BAND_COUNT:
            raise ValueError(f"{field_name} must contain {EQ_BAND_COUNT} values")
        replacements: list[EQBandSettings] = []
        for index, (band, value) in enumerate(zip(self.bands, values)):
            if field_name == "frequency_hz":
                parsed: object = _finite_float(
                    value,
                    name=f"band_freqs.{index}",
                    low=20.0,
                    high=20_000.0,
                )
            elif field_name == "gain_db":
                parsed = _finite_float(
                    value,
                    name=f"band_gains.{index}",
                    low=-12.0,
                    high=12.0,
                )
            elif field_name == "q":
                parsed = _finite_float(
                    value,
                    name=f"band_qs.{index}",
                    low=0.1,
                    high=10.0,
                )
            else:
                parsed = value
            replacements.append(replace(band, **{field_name: parsed}))
        self.bands = tuple(replacements)
        if self.tone_bands is not None:
            self.tone_bands = self.bands

    @property
    def band_freqs(self) -> list[float]:
        return [band.frequency_hz for band in self.bands]

    @band_freqs.setter
    def band_freqs(self, values: Sequence[float]) -> None:
        self._replace_values("frequency_hz", values)

    @property
    def band_gains(self) -> list[float]:
        return [band.gain_db for band in self.bands]

    @band_gains.setter
    def band_gains(self, values: Sequence[float]) -> None:
        self._replace_values("gain_db", values)

    @property
    def band_qs(self) -> list[float]:
        return [band.q for band in self.bands]

    @band_qs.setter
    def band_qs(self, values: Sequence[float]) -> None:
        self._replace_values("q", values)


def _apply_dynamic_mud_proposal(
    tone: Sequence[EQBandSettings],
    proposal: Mapping[str, Any] | None,
) -> tuple[EQBandSettings, ...]:
    """Apply an optional conservative dynamic mud band if the tone layer is unedited there."""
    bands = tuple(tone)
    if not isinstance(proposal, Mapping) or proposal.get("enabled") is not True:
        return bands
    if any(band.dynamic_enabled for band in bands):
        return bands
    raw_index = proposal.get("band_index", 1)
    if isinstance(raw_index, bool) or not isinstance(raw_index, int):
        return bands
    if not 0 <= raw_index < len(bands):
        return bands
    target = bands[raw_index]
    if target.filter_type != "bell" or abs(target.gain_db) >= 0.25:
        return bands
    try:
        freq_lo, freq_hi = _EQ_BOUNDS["frequency_hz"]
        q_lo, q_hi = _EQ_BOUNDS["q"]
        thr_lo, thr_hi = EQ_DYNAMIC_BOUNDS["dynamic_threshold_db"]
        rng_lo, rng_hi = EQ_DYNAMIC_BOUNDS["dynamic_range_db"]
        atk_lo, atk_hi = EQ_DYNAMIC_BOUNDS["dynamic_attack_ms"]
        rel_lo, rel_hi = EQ_DYNAMIC_BOUNDS["dynamic_release_ms"]
        updated = replace(
            target,
            frequency_hz=_finite_float(
                proposal["frequency_hz"],
                name="dynamic_mud.frequency_hz",
                low=freq_lo,
                high=freq_hi,
            ),
            q=_finite_float(
                proposal["q"],
                name="dynamic_mud.q",
                low=q_lo,
                high=q_hi,
            ),
            bandwidth_mode="q",
            bandwidth_octaves=None,
            enabled=True,
            gain_db=0.0,
            dynamic_enabled=True,
            dynamic_threshold_db=_finite_float(
                proposal["threshold_db"],
                name="dynamic_mud.threshold_db",
                low=thr_lo,
                high=thr_hi,
            ),
            dynamic_range_db=_finite_float(
                proposal["range_db"],
                name="dynamic_mud.range_db",
                low=rng_lo,
                high=rng_hi,
            ),
            dynamic_attack_ms=_finite_float(
                proposal["attack_ms"],
                name="dynamic_mud.attack_ms",
                low=atk_lo,
                high=atk_hi,
            ),
            dynamic_release_ms=_finite_float(
                proposal["release_ms"],
                name="dynamic_mud.release_ms",
                low=rel_lo,
                high=rel_hi,
            ),
        )
    except (KeyError, TypeError, ValueError):
        return bands
    return bands[:raw_index] + (updated,) + bands[raw_index + 1 :]


def build_eq_candidate_settings(
    current: EQSettings,
    frequencies: Sequence[object],
    gains: Sequence[object],
    qs: Sequence[object],
    *,
    layer: str = "correction",
    enabled: bool = True,
    dynamic_mud_proposal: Mapping[str, Any] | None = None,
) -> EQSettings:
    """Convert legacy Auto-EQ arrays using the live panel's layer semantics."""
    candidate = _legacy_bands(frequencies, gains, qs)
    if layer == "correction":
        tone = _apply_dynamic_mud_proposal(
            current.tone_bands or current.bands,
            dynamic_mud_proposal,
        )
        return EQSettings(
            enabled=enabled,
            bands=tone,
            correction_bands=candidate,
            tone_bands=tone,
        )
    if layer == "tone":
        if current.correction_bands is None:
            return EQSettings(enabled=enabled, bands=candidate)
        return EQSettings(
            enabled=enabled,
            bands=candidate,
            correction_bands=current.correction_bands,
            tone_bands=candidate,
        )
    raise ValueError(f"Unsupported EQ candidate layer: {layer}")


@dataclass
class RNNoiseSettings:
    """Noise suppression settings (RNNoise or DeepFilterNet)."""

    enabled: bool = True
    strength: float = 1.0
    model: str = "rnnoise"
    attenuation_limit_db: float = 30.0


@dataclass
class DeEsserSettings:
    """De-esser settings."""

    enabled: bool = False
    auto_enabled: bool = True
    auto_amount: float = 0.5
    low_cut_hz: float = 4000.0
    high_cut_hz: float = 11000.0
    threshold_db: float = -28.0
    ratio: float = 4.0
    attack_ms: float = 2.0
    release_ms: float = 80.0
    max_reduction_db: float = 6.0


@dataclass
class CompressorSettings:
    """Compressor settings."""

    enabled: bool = True
    threshold_db: float = -20.0
    ratio: float = 4.0
    attack_ms: float = 10.0
    release_ms: float = 200.0
    makeup_gain_db: float = 0.0
    adaptive_release: bool = False
    base_release_ms: float = 50.0
    auto_makeup_enabled: bool = False
    target_lufs: float = -18.0
    sidechain_highpass_enabled: bool = True


@dataclass
class WarmthSettings:
    """2x oversampled ADAA1 harmonic warmth settings."""

    enabled: bool = False
    drive_db: float = 6.0
    character: float = 0.35
    mix: float = 0.5


@dataclass
class LimiterSettings:
    """Hard limiter settings."""

    enabled: bool = True
    ceiling_db: float = -0.5
    release_ms: float = 50.0
    careful_output_enabled: bool = True


@dataclass
class TargetCurve:
    """Target frequency response curve for Auto-EQ calibration."""

    name: str
    description: str
    band_targets: list[float]


SUPPORTED_LATENCY_ROUTE_KINDS = frozenset(
    {
        "output_to_input",
        "live_qpc_virtual_cable",
        "live_qpc_loopback",
    }
)
SUPPORTED_LATENCY_COMPENSATION_BASES = frozenset(
    {
        "measured_output_to_input_route",
        "measured_live_qpc_route",
    }
)
SUPPORTED_LATENCY_CAPTURE_MODES = ("shared", "exclusive")


@dataclass
class LatencyCalibrationProfile:
    """Measured latency calibration result for one input/output pair."""

    measured_round_trip_ms: float
    estimated_one_way_ms: float
    applied_compensation_ms: float
    confidence: float
    agreement_ms: float = 0.0
    ambiguity_score: float = 0.0
    repetition_count: int = 0
    sample_rate: int = 48000
    timestamp_utc: str = ""
    route_latency_ms: float = 0.0
    directional_latency_ms: float | None = None
    route_kind: str = "output_to_input"
    compensation_basis: str = "measured_output_to_input_route"
    engine_latency_ms: float = 0.0
    total_latency_ms: float = 0.0
    engine_config_signature: str = ""
    capture_format_context: tuple[int | None, ...] | None = None
    capture_mode: str | None = None

    def to_dict(self) -> dict:
        data = asdict(self)
        if self.capture_mode is None:
            data.pop("capture_mode", None)
        return data

    @classmethod
    def from_dict(cls, data: dict) -> "LatencyCalibrationProfile":
        if not isinstance(data, Mapping):
            raise ValueError("latency profile must be an object")

        def finite_latency(name: str, default: float = 0.0) -> float:
            return _finite_float(
                data.get(name, default),
                name=f"latency profile {name}",
                low=0.0,
                high=60_000.0,
            )

        def parse_bounded_integer(
            value: object,
            name: str,
            low: int,
            high: int,
        ) -> int:
            if isinstance(value, bool) or not isinstance(value, (int, float, str)):
                raise ValueError(f"latency profile {name} must be an integer")
            try:
                numeric = float(value)
            except (TypeError, ValueError, OverflowError) as error:
                raise ValueError(
                    f"latency profile {name} must be an integer"
                ) from error
            if not math.isfinite(numeric) or not numeric.is_integer():
                raise ValueError(f"latency profile {name} must be an integer")
            parsed = int(numeric)
            if not low <= parsed <= high:
                raise ValueError(
                    f"latency profile {name} must be between {low} and {high}"
                )
            return parsed

        def bounded_integer(
            name: str,
            default: int,
            low: int,
            high: int,
        ) -> int:
            return parse_bounded_integer(data.get(name, default), name, low, high)

        route_kind = data.get("route_kind", "output_to_input")
        compensation_basis = data.get(
            "compensation_basis", "measured_output_to_input_route"
        )
        if route_kind not in SUPPORTED_LATENCY_ROUTE_KINDS:
            raise ValueError("latency profile route_kind is unsupported")
        if compensation_basis not in SUPPORTED_LATENCY_COMPENSATION_BASES:
            raise ValueError("latency profile compensation_basis is unsupported")
        measured_route = finite_latency("measured_round_trip_ms")
        applied_compensation = finite_latency("applied_compensation_ms")
        if data.get("route_latency_ms") is None:
            raise ValueError("latency profile route_latency_ms is required")
        route_latency = finite_latency("route_latency_ms")
        if (
            route_latency <= 0.0
            and compensation_basis != "measured_live_qpc_route"
        ):
            route_latency = (
                measured_route
                if measured_route > 0.0
                else applied_compensation
            )
        directional = data.get("directional_latency_ms")
        directional_latency = (
            finite_latency("directional_latency_ms")
            if directional is not None
            else None
        )
        engine_latency = finite_latency("engine_latency_ms")
        total_latency = float(route_latency) + engine_latency
        timestamp = data.get("timestamp_utc", "")
        signature = data.get("engine_config_signature", "")
        if not isinstance(timestamp, str) or len(timestamp) > 128:
            raise ValueError("latency profile timestamp_utc must be bounded text")
        if not isinstance(signature, str) or len(signature) > 4096:
            raise ValueError(
                "latency profile engine_config_signature must be bounded text"
            )
        raw_capture_format = data.get("capture_format_context")
        capture_format_context: tuple[int | None, ...] | None = None
        if raw_capture_format is not None:
            if not isinstance(raw_capture_format, (list, tuple)) or len(
                raw_capture_format
            ) != 4:
                raise ValueError(
                    "latency profile capture_format_context must contain four values"
                )
            parsed_capture_format: list[int | None] = []
            for index, value in enumerate(raw_capture_format):
                if value is None:
                    parsed_capture_format.append(None)
                    continue
                parsed_capture_format.append(
                    parse_bounded_integer(
                        value,
                        f"capture_format_context[{index}]",
                        8_000 if index % 2 == 0 else 1,
                        768_000 if index % 2 == 0 else 0xFFFF,
                    )
                )
            capture_format_context = tuple(parsed_capture_format)
        raw_capture_mode = data.get("capture_mode")
        capture_mode: str | None = None
        if raw_capture_mode is not None:
            if (
                not isinstance(raw_capture_mode, str)
                or raw_capture_mode not in SUPPORTED_LATENCY_CAPTURE_MODES
            ):
                raise ValueError("latency profile capture_mode is unsupported")
            capture_mode = raw_capture_mode
        return cls(
            measured_round_trip_ms=measured_route,
            estimated_one_way_ms=finite_latency("estimated_one_way_ms"),
            applied_compensation_ms=applied_compensation,
            confidence=_finite_float(
                data.get("confidence", 0.0),
                name="latency profile confidence",
                low=0.0,
                high=1.0,
            ),
            agreement_ms=finite_latency("agreement_ms"),
            ambiguity_score=_finite_float(
                data.get("ambiguity_score", 0.0),
                name="latency profile ambiguity_score",
                low=0.0,
                high=1.0,
            ),
            repetition_count=bounded_integer("repetition_count", 0, 0, 10_000),
            sample_rate=bounded_integer("sample_rate", 48_000, 8_000, 768_000),
            timestamp_utc=timestamp,
            route_latency_ms=float(route_latency),
            directional_latency_ms=directional_latency,
            route_kind=route_kind,
            compensation_basis=compensation_basis,
            engine_latency_ms=engine_latency,
            total_latency_ms=total_latency,
            engine_config_signature=signature,
            capture_format_context=capture_format_context,
            capture_mode=capture_mode,
        )


__all__ = [
    "ANALYSIS_MAX_SPECTRAL_FLATNESS",
    "ANALYSIS_MIN_DYNAMIC_RANGE",
    "ANALYSIS_MIN_PEAK_COUNT",
    "ANALYSIS_MIN_SNR",
    "AUTO_EQ_DEFAULT_Q",
    "EQ_BAND_COUNT",
    "EQ_DEFAULT_Q",
    "EQ_DYNAMIC_BOUNDS",
    "EQ_DYNAMIC_DEFAULTS",
    "EQ_SCHEMA_VERSION",
    "EQ_SLOPES_DB_PER_OCTAVE",
    "EQBandSettings",
    "CompressorSettings",
    "DeEsserSettings",
    "EQSettings",
    "EQ_FREQUENCIES",
    "q_from_bandwidth_octaves",
    "GateSettings",
    "LatencyCalibrationProfile",
    "LimiterSettings",
    "RNNoiseSettings",
    "TargetCurve",
    "WarmthSettings",
]
