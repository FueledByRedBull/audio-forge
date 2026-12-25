"""Startup preset ID helpers for the main window."""

from pathlib import Path

from .. import mic_eq_core
from ..config import BUILTIN_PRESETS
from ..config_parts.presets import RefusedPreset

STARTUP_BUILTIN_PREFIX = str(mic_eq_core.STARTUP_BUILTIN_PREFIX)
STARTUP_CUSTOM_PREFIX = str(mic_eq_core.STARTUP_CUSTOM_PREFIX)
STARTUP_CUSTOM_FILE_PREFIX = str(mic_eq_core.STARTUP_CUSTOM_FILE_PREFIX)


def _builtin_pairs() -> list[tuple[str, str]]:
    return [(key, preset.name) for key, preset in BUILTIN_PRESETS.items()]


def startup_builtin_id(preset_key: str) -> str:
    return str(mic_eq_core.startup_builtin_id(preset_key))


def startup_custom_id(preset_name: str) -> str:
    return str(mic_eq_core.startup_custom_id(preset_name))


def startup_custom_file_id(filename: str) -> str:
    return str(mic_eq_core.startup_custom_file_id(filename))


def normalize_startup_preset_id(value: str, custom_names: tuple[str, ...] = ()) -> str:
    """Return the stable startup preset ID, accepting legacy stored display names."""
    return str(
        mic_eq_core.normalize_startup_preset_id(
            str(value or ""), _builtin_pairs(), list(custom_names)
        )
    )


def startup_preset_display_name(preset_id: str) -> str:
    return str(mic_eq_core.startup_preset_display_name(preset_id, _builtin_pairs()))


def startup_preset_selection(
    preset_id: str,
    custom_presets: list[tuple[str, Path]],
) -> tuple[str, tuple[str, Path] | None]:
    """Resolve custom startup IDs by filename and migrate older name IDs."""
    entries = [(name, filepath.name) for name, filepath in custom_presets]
    normalized, index = mic_eq_core.startup_preset_selection_index(
        preset_id, _builtin_pairs(), entries
    )
    return normalized, (custom_presets[index] if index is not None else None)


def route_preset_selection(
    preset_id: str,
    custom_presets: list[tuple[str, Path]],
) -> tuple[str, tuple[str, Path]] | None:
    """Resolve route preset IDs, rejecting ambiguous legacy filename/name IDs."""
    entries = [(name, filepath.name) for name, filepath in custom_presets]
    match = mic_eq_core.route_preset_selection_index(preset_id, entries)
    if match is None:
        return None
    file_id, index = match
    return file_id, custom_presets[index]


def refusal_reason_for_preset_id(
    preset_id: str, refused: list[RefusedPreset]
) -> str | None:
    """Why the one preset file behind a custom preset ID is refused for age, if it is."""
    entries = [(item.name, item.path.name, item.reason, bool(item.imported)) for item in refused]
    return mic_eq_core.refusal_reason_for_preset_id(preset_id, entries)
