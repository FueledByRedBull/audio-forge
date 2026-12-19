"""Preset schema, migration, and preset-file persistence."""

from __future__ import annotations

import filecmp
import json
import os
import tempfile
from copy import deepcopy
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import NamedTuple, Optional

from .settings import (
    CompressorSettings,
    DeEsserSettings,
    EQSettings,
    GateSettings,
    LimiterSettings,
    RNNoiseSettings,
    WarmthSettings,
)
from .shared import (
    LAST_CONVERTING_VERSION,
    OLDEST_OPENED_VERSION,
    PRESET_FORMAT_VERSION,
    PresetTooOldError,
    PresetValidationError,
    _reject_json_constant,
    _version_tuple,
    get_preset_imports_dir,
    get_presets_dir,
    publish_exclusive,
    replace_file,
)
from .validation import (
    _validate_bool,
    _validate_range,
    noise_model_ids,
    validation_ranges,
)

_PRESET_SETTING_SECTIONS = (
    "gate",
    "eq",
    "rnnoise",
    "deesser",
    "compressor",
    "warmth",
    "limiter",
)
_PROVENANCE_EXPLICIT = "explicit"
_PROVENANCE_MIGRATION_DEFAULT = "migration_default"
_VALID_PROVENANCE_VALUES = {
    _PROVENANCE_EXPLICIT,
    _PROVENANCE_MIGRATION_DEFAULT,
}
MAX_PRESET_FILE_BYTES = 1 << 20
# The EQ schema of releases before 1.13.0.
_COMBINED_STAGE_EQ_SCHEMA = 2
_STAGE_SETTINGS = {
    "gate": GateSettings,
    "rnnoise": RNNoiseSettings,
    "deesser": DeEsserSettings,
    "compressor": CompressorSettings,
    "warmth": WarmthSettings,
    "limiter": LimiterSettings,
}
# Fields added in a backward-compatible way that older presets may omit.
_OPTIONAL_STAGE_FIELDS = {
    "rnnoise": frozenset({"attenuation_limit_db"}),
}


def validate_preset_file_size(filepath: Path) -> None:
    """Reject oversized preset files before copying or parsing them."""
    path = Path(filepath)
    try:
        size = path.stat().st_size
    except OSError as exc:
        raise PresetValidationError(
            f"Invalid preset file: '{path.name}' - cannot read file size: {exc}"
        ) from exc
    if size > MAX_PRESET_FILE_BYTES:
        raise PresetValidationError(
            f"Preset file too large: '{path.name}' is {size:,} bytes; "
            f"maximum is {MAX_PRESET_FILE_BYTES:,} bytes"
        )


def _preset_value_paths(data: dict) -> set[str]:
    paths: set[str] = set()
    for section in _PRESET_SETTING_SECTIONS:
        values = data.get(section)
        if isinstance(values, dict):
            if section == "eq" and isinstance(values.get("bands"), list):
                if "enabled" in values:
                    paths.add("eq.enabled")
                for index, band in enumerate(values["bands"]):
                    if isinstance(band, dict):
                        paths.update(
                            f"eq.bands.{index}.{key}"
                            for key in band
                        )
                layers = values.get("layers")
                if isinstance(layers, dict):
                    for layer_name in ("correction", "tone"):
                        layer = layers.get(layer_name)
                        if isinstance(layer, list):
                            for index, band in enumerate(layer):
                                if isinstance(band, dict):
                                    paths.update(
                                        f"eq.layers.{layer_name}.{index}.{key}"
                                        for key in band
                                    )
            else:
                paths.update(f"{section}.{key}" for key in values)
    if "bypass" in data:
        paths.add("bypass")
    return paths


def _eq_needs_conversion(eq: object) -> bool:
    """Whether a stored EQ is in a layout only LAST_CONVERTING_VERSION still reads."""
    if not isinstance(eq, dict):
        return False
    if eq.get("schema_version") is None:
        # Plain band arrays, each of them optional.
        return "bands" not in eq
    return eq["schema_version"] == _COMBINED_STAGE_EQ_SCHEMA


def _validated_value_provenance(value: object) -> dict[str, str]:
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise PresetValidationError("Preset value_provenance must be an object")
    provenance: dict[str, str] = {}
    for path, source in value.items():
        if not isinstance(path, str) or source not in _VALID_PROVENANCE_VALUES:
            raise PresetValidationError(
                "Preset value_provenance contains an invalid path or source"
            )
        provenance[path] = str(source)
    return provenance


@dataclass
class Preset:
    """Complete preset with all processing settings."""

    name: str = "Default"
    description: str = ""
    version: str = PRESET_FORMAT_VERSION
    gate: GateSettings = field(default_factory=GateSettings)
    eq: EQSettings = field(default_factory=EQSettings)
    rnnoise: RNNoiseSettings = field(default_factory=RNNoiseSettings)
    deesser: DeEsserSettings = field(default_factory=DeEsserSettings)
    compressor: CompressorSettings = field(default_factory=CompressorSettings)
    warmth: WarmthSettings = field(default_factory=WarmthSettings)
    limiter: LimiterSettings = field(default_factory=LimiterSettings)
    bypass: bool = False
    value_provenance: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict:
        payload = {
            "name": self.name,
            "description": self.description,
            "version": self.version,
            "gate": asdict(self.gate),
            "eq": self.eq.to_dict(),
            "rnnoise": asdict(self.rnnoise),
            "deesser": asdict(self.deesser),
            "compressor": asdict(self.compressor),
            "warmth": asdict(self.warmth),
            "limiter": asdict(self.limiter),
            "bypass": self.bypass,
        }
        provenance = dict(self.value_provenance)
        for path in _preset_value_paths(payload):
            provenance.setdefault(path, _PROVENANCE_EXPLICIT)
        payload["value_provenance"] = dict(sorted(provenance.items()))
        return payload

    @classmethod
    def from_dict(cls, data: dict) -> "Preset":
        try:
            data = deepcopy(data)
            if not isinstance(data, dict):
                raise ValueError("preset root must be an object")
            if not isinstance(data.get("name", "Unnamed"), str):
                raise ValueError("preset name must be a string")
            if not isinstance(data.get("description", ""), str):
                raise ValueError("preset description must be a string")
            provenance = _validated_value_provenance(data.get("value_provenance"))
            original_value_paths = _preset_value_paths(data)
            for path in original_value_paths:
                provenance.setdefault(path, _PROVENANCE_EXPLICIT)
            version_tuple = _version_tuple(data.get("version", ""))
            format_version = _version_tuple(PRESET_FORMAT_VERSION)
            if version_tuple > format_version:
                raise ValueError(
                    "preset version is newer than this AudioForge build"
                )
            # No release wrote an older EQ layout under the current stamp, so there
            # it is damage, which the strict checks below name.
            if version_tuple < _version_tuple(OLDEST_OPENED_VERSION) or (
                version_tuple < format_version and _eq_needs_conversion(data.get("eq"))
            ):
                saved_by = (
                    f"AudioForge {data['version']}"
                    if any(version_tuple)
                    else "an AudioForge version that did not stamp presets"
                )
                raise PresetTooOldError(
                    f"This preset was saved by {saved_by} in a format this version "
                    f"no longer converts. Open it in AudioForge "
                    f"{LAST_CONVERTING_VERSION}, save it again, then open it here."
                )
            strict_current_schema = version_tuple == format_version

            if strict_current_schema:
                root_fields = {
                    "name", "description", "version", "gate", "eq", "rnnoise",
                    "deesser", "compressor", "warmth", "limiter", "bypass",
                    "value_provenance",
                }
                unknown_root = set(data) - root_fields
                if unknown_root:
                    raise PresetValidationError(
                        "Current preset contains unknown fields: "
                        + ", ".join(sorted(str(key) for key in unknown_root))
                    )
                required_root = root_fields - {"value_provenance", "warmth"}
                missing_root = required_root - set(data)
                if missing_root:
                    raise PresetValidationError(
                        "Current preset is missing fields: "
                        + ", ".join(sorted(missing_root))
                    )
                section_fields = {
                    section: {setting.name for setting in fields(settings_class)}
                    for section, settings_class in _STAGE_SETTINGS.items()
                }
                for section, expected_fields in section_fields.items():
                    if section == "warmth" and section not in data:
                        continue
                    values = data[section]
                    if not isinstance(values, dict):
                        raise PresetValidationError(
                            f"Current preset section {section} must be an object"
                        )
                    unknown = set(values) - expected_fields
                    missing = (
                        expected_fields
                        - set(values)
                        - _OPTIONAL_STAGE_FIELDS.get(section, frozenset())
                    )
                    if unknown or missing:
                        details = []
                        if unknown:
                            details.append(
                                "unknown fields: "
                                + ", ".join(sorted(str(key) for key in unknown))
                            )
                        if missing:
                            details.append(
                                "missing fields: " + ", ".join(sorted(missing))
                            )
                        raise PresetValidationError(
                            f"Current preset section {section} " + "; ".join(details)
                        )
                eq_data = data["eq"]
                if not isinstance(eq_data, dict):
                    raise PresetValidationError(
                        "Current preset section eq must be an object"
                    )
                required_eq = {"schema_version", "enabled", "bands"}
                if not required_eq.issubset(eq_data):
                    raise PresetValidationError(
                        "Current preset EQ must use the typed bands schema"
                    )
                unknown_eq = set(eq_data) - required_eq - {"layers"}
                if unknown_eq:
                    raise PresetValidationError(
                        "Current preset EQ contains unknown fields: "
                        + ", ".join(sorted(str(key) for key in unknown_eq))
                    )

            def validate_range(value: object, *args: object) -> float:
                return _validate_range(value, *args, strict=strict_current_schema)

            if version_tuple < format_version:
                data["version"] = PRESET_FORMAT_VERSION

            gate_data = data.get("gate", {})
            gate_defaults = GateSettings()
            gate_ranges = validation_ranges()["gate"]
            gate_mode_value = gate_data.get("gate_mode", gate_defaults.gate_mode)
            if strict_current_schema and (
                isinstance(gate_mode_value, bool)
                or not isinstance(gate_mode_value, (int, float))
                or not float(gate_mode_value).is_integer()
            ):
                raise PresetValidationError(
                    f"Invalid gate_mode in gate: {gate_mode_value!r} (must be an integer)"
                )
            validated_gate = GateSettings(
                enabled=_validate_bool(
                    gate_data.get("enabled", gate_defaults.enabled),
                    "enabled",
                    "gate",
                ),
                threshold_db=validate_range(
                    gate_data.get("threshold_db", gate_defaults.threshold_db),
                    *gate_ranges["threshold_db"],
                    "threshold_db",
                    "gate",
                ),
                range_db=validate_range(
                    gate_data.get("range_db", gate_defaults.range_db),
                    *gate_ranges["range_db"],
                    "range_db",
                    "gate",
                ),
                attack_ms=validate_range(
                    gate_data.get("attack_ms", gate_defaults.attack_ms),
                    *gate_ranges["attack_ms"],
                    "attack_ms",
                    "gate",
                ),
                release_ms=validate_range(
                    gate_data.get("release_ms", gate_defaults.release_ms),
                    *gate_ranges["release_ms"],
                    "release_ms",
                    "gate",
                ),
                gate_mode=int(
                    validate_range(
                        gate_mode_value,
                        *gate_ranges["gate_mode"],
                        "gate_mode",
                        "gate",
                    )
                ),
                vad_threshold=validate_range(
                    gate_data.get("vad_threshold", gate_defaults.vad_threshold),
                    *gate_ranges["vad_threshold"],
                    "vad_threshold",
                    "gate",
                ),
                vad_hold_time_ms=validate_range(
                    gate_data.get("vad_hold_time_ms", gate_defaults.vad_hold_time_ms),
                    *gate_ranges["vad_hold_time_ms"],
                    "vad_hold_time_ms",
                    "gate",
                ),
                vad_pre_gain=validate_range(
                    gate_data.get("vad_pre_gain", gate_defaults.vad_pre_gain),
                    *gate_ranges["vad_pre_gain"],
                    "vad_pre_gain",
                    "gate",
                ),
                auto_threshold_enabled=_validate_bool(
                    gate_data.get("auto_threshold_enabled", gate_defaults.auto_threshold_enabled),
                    "auto_threshold_enabled",
                    "gate",
                ),
                gate_margin_db=validate_range(
                    gate_data.get("gate_margin_db", gate_defaults.gate_margin_db),
                    *gate_ranges["gate_margin_db"],
                    "gate_margin_db",
                    "gate",
                ),
            )

            validated_eq = (
                EQSettings.from_dict(data["eq"]) if "eq" in data else EQSettings()
            )

            comp_data = data.get("compressor", {})
            comp_defaults = CompressorSettings()
            comp_ranges = validation_ranges()["compressor"]
            validated_comp = CompressorSettings(
                enabled=_validate_bool(
                    comp_data.get("enabled", comp_defaults.enabled),
                    "enabled",
                    "compressor",
                ),
                threshold_db=validate_range(
                    comp_data.get("threshold_db", comp_defaults.threshold_db),
                    *comp_ranges["threshold_db"],
                    "threshold_db",
                    "compressor",
                ),
                ratio=validate_range(
                    comp_data.get("ratio", comp_defaults.ratio),
                    *comp_ranges["ratio"],
                    "ratio",
                    "compressor",
                ),
                attack_ms=validate_range(
                    comp_data.get("attack_ms", comp_defaults.attack_ms),
                    *comp_ranges["attack_ms"],
                    "attack_ms",
                    "compressor",
                ),
                release_ms=validate_range(
                    comp_data.get("release_ms", comp_defaults.release_ms),
                    *comp_ranges["release_ms"],
                    "release_ms",
                    "compressor",
                ),
                makeup_gain_db=validate_range(
                    comp_data.get("makeup_gain_db", comp_defaults.makeup_gain_db),
                    *comp_ranges["makeup_gain_db"],
                    "makeup_gain_db",
                    "compressor",
                ),
                adaptive_release=_validate_bool(
                    comp_data.get("adaptive_release", comp_defaults.adaptive_release),
                    "adaptive_release",
                    "compressor",
                ),
                base_release_ms=validate_range(
                    comp_data.get("base_release_ms", comp_defaults.base_release_ms),
                    *comp_ranges["base_release_ms"],
                    "base_release_ms",
                    "compressor",
                ),
                auto_makeup_enabled=_validate_bool(
                    comp_data.get("auto_makeup_enabled", comp_defaults.auto_makeup_enabled),
                    "auto_makeup_enabled",
                    "compressor",
                ),
                target_lufs=validate_range(
                    comp_data.get("target_lufs", comp_defaults.target_lufs),
                    *comp_ranges["target_lufs"],
                    "target_lufs",
                    "compressor",
                ),
                sidechain_highpass_enabled=_validate_bool(
                    comp_data.get(
                        "sidechain_highpass_enabled",
                        comp_defaults.sidechain_highpass_enabled,
                    ),
                    "sidechain_highpass_enabled",
                    "compressor",
                ),
            )

            warmth_data = data.get("warmth", {})
            if not isinstance(warmth_data, dict):
                raise PresetValidationError("Preset section warmth must be an object")
            warmth_defaults = WarmthSettings()
            warmth_ranges = validation_ranges()["warmth"]
            validated_warmth = WarmthSettings(
                enabled=_validate_bool(
                    warmth_data.get("enabled", warmth_defaults.enabled),
                    "enabled",
                    "warmth",
                ),
                drive_db=validate_range(
                    warmth_data.get("drive_db", warmth_defaults.drive_db),
                    *warmth_ranges["drive_db"],
                    "drive_db",
                    "warmth",
                ),
                character=validate_range(
                    warmth_data.get("character", warmth_defaults.character),
                    *warmth_ranges["character"],
                    "character",
                    "warmth",
                ),
                mix=validate_range(
                    warmth_data.get("mix", warmth_defaults.mix),
                    *warmth_ranges["mix"],
                    "mix",
                    "warmth",
                ),
            )

            lim_data = data.get("limiter", {})
            lim_defaults = LimiterSettings()
            lim_ranges = validation_ranges()["limiter"]
            validated_lim = LimiterSettings(
                enabled=_validate_bool(
                    lim_data.get("enabled", lim_defaults.enabled),
                    "enabled",
                    "limiter",
                ),
                ceiling_db=validate_range(
                    lim_data.get("ceiling_db", lim_defaults.ceiling_db),
                    *lim_ranges["ceiling_db"],
                    "ceiling_db",
                    "limiter",
                ),
                release_ms=validate_range(
                    lim_data.get("release_ms", lim_defaults.release_ms),
                    *lim_ranges["release_ms"],
                    "release_ms",
                    "limiter",
                ),
                careful_output_enabled=_validate_bool(
                    lim_data.get("careful_output_enabled", lim_defaults.careful_output_enabled),
                    "careful_output_enabled",
                    "limiter",
                ),
            )

            rnnoise_data = data.get("rnnoise", {})
            rnnoise_defaults = RNNoiseSettings()
            rnnoise_ranges = validation_ranges()["rnnoise"]
            model = rnnoise_data.get("model", rnnoise_defaults.model)
            valid_models = noise_model_ids()
            if model not in valid_models and strict_current_schema:
                raise PresetValidationError(
                    f"Invalid model in rnnoise: {model!r} (must be one of {list(valid_models)})"
                )
            if model not in valid_models:
                model = rnnoise_defaults.model
            validated_rnnoise = RNNoiseSettings(
                enabled=_validate_bool(
                    rnnoise_data.get("enabled", rnnoise_defaults.enabled),
                    "enabled",
                    "rnnoise",
                ),
                strength=validate_range(
                    rnnoise_data.get("strength", rnnoise_defaults.strength),
                    *rnnoise_ranges["strength"],
                    "strength",
                    "rnnoise",
                ),
                model=model,
                attenuation_limit_db=validate_range(
                    rnnoise_data.get(
                        "attenuation_limit_db",
                        rnnoise_defaults.attenuation_limit_db,
                    ),
                    *rnnoise_ranges.get("attenuation_limit_db", (6.0, 30.0)),
                    "attenuation_limit_db",
                    "rnnoise",
                ),
            )

            deesser_data = data.get("deesser", {})
            deesser_defaults = DeEsserSettings()
            deesser_ranges = validation_ranges()["deesser"]
            low_cut_hz = validate_range(
                deesser_data.get("low_cut_hz", deesser_defaults.low_cut_hz),
                *deesser_ranges["low_cut_hz"],
                "low_cut_hz",
                "deesser",
            )
            high_cut_hz = validate_range(
                deesser_data.get("high_cut_hz", deesser_defaults.high_cut_hz),
                *deesser_ranges["high_cut_hz"],
                "high_cut_hz",
                "deesser",
            )
            if high_cut_hz < low_cut_hz + 200.0:
                if strict_current_schema:
                    raise PresetValidationError(
                        "Invalid low_cut_hz/high_cut_hz in deesser: "
                        "high_cut_hz must be more than 200 Hz above low_cut_hz"
                    )
                high_cut_hz = min(16000.0, low_cut_hz + 200.0)
                low_cut_hz = min(low_cut_hz, high_cut_hz - 200.0)
            validated_deesser = DeEsserSettings(
                enabled=_validate_bool(
                    deesser_data.get("enabled", deesser_defaults.enabled),
                    "enabled",
                    "deesser",
                ),
                auto_enabled=_validate_bool(
                    deesser_data.get("auto_enabled", deesser_defaults.auto_enabled),
                    "auto_enabled",
                    "deesser",
                ),
                auto_amount=validate_range(
                    deesser_data.get("auto_amount", deesser_defaults.auto_amount),
                    *deesser_ranges["auto_amount"],
                    "auto_amount",
                    "deesser",
                ),
                low_cut_hz=low_cut_hz,
                high_cut_hz=high_cut_hz,
                threshold_db=validate_range(
                    deesser_data.get("threshold_db", deesser_defaults.threshold_db),
                    *deesser_ranges["threshold_db"],
                    "threshold_db",
                    "deesser",
                ),
                ratio=validate_range(
                    deesser_data.get("ratio", deesser_defaults.ratio),
                    *deesser_ranges["ratio"],
                    "ratio",
                    "deesser",
                ),
                attack_ms=validate_range(
                    deesser_data.get("attack_ms", deesser_defaults.attack_ms),
                    *deesser_ranges["attack_ms"],
                    "attack_ms",
                    "deesser",
                ),
                release_ms=validate_range(
                    deesser_data.get("release_ms", deesser_defaults.release_ms),
                    *deesser_ranges["release_ms"],
                    "release_ms",
                    "deesser",
                ),
                max_reduction_db=validate_range(
                    deesser_data.get("max_reduction_db", deesser_defaults.max_reduction_db),
                    *deesser_ranges["max_reduction_db"],
                    "max_reduction_db",
                    "deesser",
                ),
            )
            validated_values = {
                "gate": asdict(validated_gate),
                "eq": validated_eq.to_dict(),
                "rnnoise": asdict(validated_rnnoise),
                "deesser": asdict(validated_deesser),
                "compressor": asdict(validated_comp),
                "warmth": asdict(validated_warmth),
                "limiter": asdict(validated_lim),
                "bypass": data.get("bypass", False),
            }
            for path in _preset_value_paths(validated_values):
                provenance.setdefault(path, _PROVENANCE_MIGRATION_DEFAULT)
            valid_paths = _preset_value_paths(validated_values)
            unknown_provenance = set(provenance) - valid_paths
            if unknown_provenance:
                raise ValueError(
                    "value_provenance contains unknown paths: "
                    + ", ".join(sorted(unknown_provenance))
                )

            return cls(
                name=data.get("name", "Unnamed"),
                description=data.get("description", ""),
                version=data.get("version", PRESET_FORMAT_VERSION),
                gate=validated_gate,
                eq=validated_eq,
                rnnoise=validated_rnnoise,
                deesser=validated_deesser,
                compressor=validated_comp,
                warmth=validated_warmth,
                limiter=validated_lim,
                bypass=_validate_bool(data.get("bypass", False), "bypass", "preset"),
                value_provenance=provenance,
            )
        except (
            KeyError,
            TypeError,
            ValueError,
            OverflowError,
            AttributeError,
            RecursionError,
        ) as exc:
            raise PresetValidationError(f"Preset data is invalid or corrupted: {exc}") from exc


_MAX_AUTO_STEM_LENGTH = 100
_WINDOWS_DEVICE_NAMES = frozenset(
    {"CON", "PRN", "AUX", "NUL"}
    | {f"{device}{number}" for device in ("COM", "LPT") for number in range(1, 10)}
)


def _auto_preset_path(name: str) -> Path:
    """Pick a file for a preset name without taking over another preset's file."""
    stem = "".join(c if c.isalnum() or c in " -_" else "_" for c in name)
    stem = stem[:_MAX_AUTO_STEM_LENGTH].strip().replace(" ", "_") or "preset"
    if stem.upper() in _WINDOWS_DEVICE_NAMES:
        stem = f"preset_{stem}"
    presets_dir = get_presets_dir()
    candidate = presets_dir / f"{stem}.json"
    index = 1
    # Distinct names can sanitize to one stem; only the preset with this exact
    # name may be offered for overwrite.
    while candidate.exists() and not _holds_preset_named(candidate, name):
        index += 1
        candidate = presets_dir / f"{stem}_{index}.json"
    return candidate


def _holds_preset_named(filepath: Path, name: str) -> bool:
    try:
        return _load_resolved_preset(filepath).name == name
    except (OSError, PresetValidationError):
        return False


def save_preset(
    preset: Preset,
    filepath: Optional[Path] = None,
    *,
    overwrite: bool = False,
) -> Path:
    preset = Preset.from_dict(preset.to_dict())
    if filepath is None:
        filepath = _auto_preset_path(preset.name)

    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)
    if filepath.exists() and not overwrite:
        raise FileExistsError(f"Preset file already exists: '{filepath.name}'")
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{filepath.name}.",
        suffix=".tmp",
        dir=filepath.parent,
        text=True,
    )
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(preset.to_dict(), handle, indent=2, allow_nan=False)
            handle.flush()
            os.fsync(handle.fileno())
        if overwrite:
            replace_file(temporary_path, filepath)
        else:
            # Exclusive publication: a competing writer cannot appear between
            # an exists() check and a destructive replace.
            publish_exclusive(temporary_path, filepath)
    except Exception:
        temporary_path.unlink(missing_ok=True)
        raise
    return filepath


def _resolve_preset_file(filepath: Path) -> Path:
    requested_path = Path(filepath)
    if requested_path.suffix.lower() != ".json":
        raise PresetValidationError(
            f"Invalid preset file: '{requested_path.name}' - must be a .json file"
        )
    if not requested_path.exists():
        raise PresetValidationError(f"Preset file not found: '{requested_path.name}'")

    try:
        resolved_path = requested_path.resolve(strict=True)
    except OSError as exc:
        raise PresetValidationError(
            f"Invalid preset path: '{requested_path.name}' - {exc}"
        ) from exc

    if not resolved_path.is_file():
        raise PresetValidationError(
            f"Invalid preset path: '{requested_path.name}' - not a file"
        )
    return resolved_path


def _load_resolved_preset(resolved_path: Path) -> Preset:
    validate_preset_file_size(resolved_path)
    try:
        with open(resolved_path, "r", encoding="utf-8") as handle:
            data = json.load(handle, parse_constant=_reject_json_constant)
        return Preset.from_dict(data)
    except PresetValidationError:
        raise
    except (
        OSError,
        UnicodeError,
        json.JSONDecodeError,
        RecursionError,
        TypeError,
        ValueError,
    ) as exc:
        raise PresetValidationError(
            f"Preset data is invalid or corrupted: {exc}"
        ) from exc


def _allowed_preset_roots() -> list[Path]:
    return [
        get_presets_dir().resolve(),
        get_preset_imports_dir().resolve(),
    ]


def load_preset(filepath: Path) -> Preset:
    return _load_preset_within(Path(filepath), _allowed_preset_roots())


def _load_preset_within(requested_path: Path, allowed_roots: list[Path]) -> Preset:
    resolved_path = _resolve_preset_file(requested_path)
    within_allowed_root = any(
        root == resolved_path or root in resolved_path.parents for root in allowed_roots
    )
    if not within_allowed_root:
        allowed_display = ", ".join(str(root) for root in allowed_roots)
        raise PresetValidationError(
            f"Invalid preset path: '{requested_path.name}' - "
            f"path must be inside allowed preset roots: {allowed_display}"
        )

    return _load_resolved_preset(resolved_path)


def _same_imported_preset(
    source: Path,
    destination: Path,
    imports_dir: Path,
) -> bool:
    try:
        resolved_destination = destination.resolve(strict=True)
        resolved_imports_dir = imports_dir.resolve()
        if not (
            resolved_destination.is_file()
            and (
                resolved_imports_dir == resolved_destination
                or resolved_imports_dir in resolved_destination.parents
            )
        ):
            return False
        return filecmp.cmp(source, resolved_destination, shallow=False)
    except OSError:
        return False


def import_preset(filepath: Path) -> tuple[Preset, Path]:
    """Validate and publish an external preset without overwriting imports."""
    source_path = _resolve_preset_file(filepath)
    validate_preset_file_size(source_path)

    imports_dir = get_preset_imports_dir()
    imports_dir.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{source_path.name}.",
        suffix=".tmp",
        dir=imports_dir,
    )
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as destination:
            with source_path.open("rb") as source:
                destination.write(source.read(MAX_PRESET_FILE_BYTES + 1))
            destination.flush()
            os.fsync(destination.fileno())
        preset = _load_resolved_preset(temporary_path)
        imported_path = imports_dir / source_path.name
        suffix_index = 0
        while True:
            if _same_imported_preset(
                temporary_path,
                imported_path,
                imports_dir,
            ):
                temporary_path.unlink(missing_ok=True)
                return preset, imported_path
            try:
                publish_exclusive(temporary_path, imported_path)
            except FileExistsError:
                suffix_index += 1
                imported_path = imports_dir / (
                    f"{source_path.stem} ({suffix_index}){source_path.suffix}"
                )
                continue
            return preset, imported_path
    except Exception:
        temporary_path.unlink(missing_ok=True)
        raise


class RefusedPreset(NamedTuple):
    """A preset file this build refuses because its format needs an older AudioForge."""

    path: Path
    name: str
    reason: str
    # In the imports folder: a copy of an outside file, not a preset the library lists.
    imported: bool = False


def find_presets_refused_for_age() -> list[RefusedPreset]:
    """The preset files in the presets and imports folders that are too old to open."""
    roots = [get_presets_dir().resolve(), get_preset_imports_dir().resolve()]
    refused: list[RefusedPreset] = []
    for folder in roots:
        imported = folder == roots[1]
        for filepath in sorted(folder.glob("*.json")):
            try:
                _load_preset_within(filepath, roots)
            except PresetTooOldError as error:
                refused.append(
                    RefusedPreset(
                        filepath, _stored_preset_name(filepath), str(error), imported
                    )
                )
            except (
                OSError,
                UnicodeError,
                RecursionError,
                json.JSONDecodeError,
                KeyError,
                PresetValidationError,
                TypeError,
                ValueError,
            ):
                continue
    return refused


def _stored_preset_name(filepath: Path) -> str:
    try:
        with open(filepath, "r", encoding="utf-8") as handle:
            name = json.load(handle).get("name")
    except (OSError, UnicodeError, ValueError, AttributeError, RecursionError):
        name = None
    return name if isinstance(name, str) and name else filepath.stem


def list_presets() -> list[tuple[str, Path]]:
    presets_dir = get_presets_dir()
    allowed_roots: list[Path] | None = None
    presets: list[tuple[str, Path]] = []
    for filepath in presets_dir.glob("*.json"):
        try:
            if allowed_roots is None:
                allowed_roots = [presets_dir.resolve(), get_preset_imports_dir().resolve()]
            preset = _load_preset_within(filepath, allowed_roots)
            presets.append((preset.name, filepath))
        except (
            OSError,
            UnicodeError,
            RecursionError,
            json.JSONDecodeError,
            KeyError,
            PresetValidationError,
            TypeError,
            ValueError,
        ):
            continue
    return sorted(presets, key=lambda item: item[0].lower())


def generate_auto_eq_preset_name(target_curve: str) -> str:
    curve_display_names = {
        "broadcast": "Broadcast",
        "podcast": "Podcast",
        "streaming": "Streaming",
        "flat": "Flat",
    }
    curve_name = curve_display_names.get(target_curve.lower(), target_curve.title())
    return f"Auto-EQ {curve_name}"


__all__ = [
    "Preset",
    "PresetTooOldError",
    "RefusedPreset",
    "find_presets_refused_for_age",
    "generate_auto_eq_preset_name",
    "import_preset",
    "list_presets",
    "load_preset",
    "save_preset",
]
