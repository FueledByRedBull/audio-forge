"""Preset schema, migration, and preset-file persistence delegating to Rust."""

from __future__ import annotations

import filecmp
import os
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, NamedTuple, Optional

from .settings import (
    CompressorSettings,
    DeEsserSettings,
    EQBandSettings,
    EQSettings,
    GateSettings,
    LimiterSettings,
    RNNoiseSettings,
    WarmthSettings,
)
from .shared import (
    PRESET_FORMAT_VERSION,
    PresetTooOldError,
    PresetValidationError,
    _native_core,
    get_preset_imports_dir,
    get_presets_dir,
    publish_exclusive,
)

MAX_PRESET_FILE_BYTES = 1 << 20


def _preset_value_paths(data: dict[str, Any]) -> set[str]:
    paths: set[str] = set()
    for section in ("gate", "eq", "rnnoise", "deesser", "compressor", "warmth", "limiter"):
        values = data.get(section)
        if not isinstance(values, dict):
            continue
        if section == "eq" and isinstance(values.get("bands"), list):
            if "enabled" in values:
                paths.add("eq.enabled")
            for index, band in enumerate(values["bands"]):
                if isinstance(band, dict):
                    paths.update(f"eq.bands.{index}.{key}" for key in band)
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


def validate_preset_file_size(filepath: Path) -> None:
    """Reject oversized preset files before copying or parsing them."""
    _native_core().config_validate_preset_file_size(str(Path(filepath)))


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
        payload: dict[str, Any] = {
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
            provenance.setdefault(path, "explicit")
        payload["value_provenance"] = dict(sorted(provenance.items()))
        return payload

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Preset:
        validated = _native_core().config_validate_preset(data)
        return cls._from_validated(validated)

    @classmethod
    def _from_validated(cls, data: dict[str, Any]) -> Preset:
        eq_raw = data["eq"]
        bands = [EQBandSettings._from_validated(b) for b in eq_raw["bands"]]
        layers = eq_raw.get("layers")
        correction_bands = (
            [EQBandSettings._from_validated(b) for b in layers["correction"]]
            if isinstance(layers, dict) and "correction" in layers
            else None
        )
        tone_bands = (
            [EQBandSettings._from_validated(b) for b in layers["tone"]]
            if isinstance(layers, dict) and "tone" in layers
            else None
        )
        return cls(
            name=data["name"],
            description=data["description"],
            version=data["version"],
            gate=GateSettings(**data["gate"]),
            eq=EQSettings(
                enabled=eq_raw["enabled"],
                schema_version=eq_raw["schema_version"],
                bands=bands,
                correction_bands=correction_bands,
                tone_bands=tone_bands,
            ),
            rnnoise=RNNoiseSettings(**data["rnnoise"]),
            deesser=DeEsserSettings(**data["deesser"]),
            compressor=CompressorSettings(**data["compressor"]),
            warmth=WarmthSettings(**data["warmth"]),
            limiter=LimiterSettings(**data["limiter"]),
            bypass=data["bypass"],
            value_provenance=dict(data["value_provenance"]),
        )


def _auto_preset_path(name: str) -> Path:
    """Pick a file for a preset name without taking over another preset's file."""
    stem = str(_native_core().config_sanitize_preset_stem(name))
    presets_dir = get_presets_dir()
    candidate = presets_dir / f"{stem}.json"
    index = 1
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
    core = _native_core()
    encoded = str(core.config_serialize_preset_json(preset.to_dict()))
    if filepath is None:
        filepath = _auto_preset_path(preset.name)

    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)
    if filepath.exists() and not overwrite:
        raise FileExistsError(f"Preset file already exists: '{filepath.name}'")
    core.config_write_atomic(
        str(filepath),
        encoded.encode("utf-8"),
        overwrite=overwrite,
    )
    return filepath


def _resolve_preset_file(filepath: Path) -> Path:
    return Path(_native_core().config_resolve_preset_path(str(Path(filepath)), None))


def _load_resolved_preset(resolved_path: Path) -> Preset:
    validate_preset_file_size(resolved_path)
    try:
        with open(resolved_path, "r", encoding="utf-8") as handle:
            text = handle.read()
        validated = _native_core().config_parse_preset_json(text)
        return Preset._from_validated(validated)
    except PresetValidationError:
        raise
    except (OSError, UnicodeError, TypeError, ValueError) as exc:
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
    resolved = Path(
        _native_core().config_resolve_preset_path(
            str(requested_path),
            [str(r) for r in allowed_roots],
        )
    )
    return _load_resolved_preset(resolved)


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
            except (OSError, UnicodeError, KeyError, PresetValidationError, TypeError, ValueError):
                continue
    return refused


def _stored_preset_name(filepath: Path) -> str:
    try:
        text = filepath.read_text(encoding="utf-8")
        parsed = _native_core().config_json_loads(text)
        name = parsed.get("name") if isinstance(parsed, dict) else None
    except (OSError, UnicodeError, ValueError, AttributeError):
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
        except (OSError, UnicodeError, KeyError, PresetValidationError, TypeError, ValueError):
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
