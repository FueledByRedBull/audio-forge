"""Validation helpers delegating to the native Rust config core."""

from __future__ import annotations

from collections.abc import Mapping
from functools import cache
from types import MappingProxyType
from typing import Any

from .. import noise_model_ids as _noise_model_ids
from .. import processing_ranges as _processing_ranges
from .shared import _native_core


@cache
def processing_constants() -> Mapping[str, Any]:
    """Optional native constants exported by ``mic_eq_core.processing_constants``."""
    try:
        from .. import mic_eq_core
    except (ImportError, OSError):
        return MappingProxyType({})
    getter = getattr(mic_eq_core, "processing_constants", None)
    if not callable(getter):
        return MappingProxyType({})
    try:
        raw = getter()
    except (OSError, RuntimeError, TypeError, ValueError):
        return MappingProxyType({})
    return MappingProxyType(dict(raw)) if isinstance(raw, Mapping) else MappingProxyType({})


@cache
def validation_ranges() -> Mapping[str, Mapping[str, tuple[float, float]]]:
    """The native core's numeric ranges by section and key (read-only)."""
    return MappingProxyType(
        {
            section: MappingProxyType(ranges)
            for section, ranges in _processing_ranges().items()
        }
    )


@cache
def noise_model_ids() -> tuple[str, ...]:
    """The noise model ids a saved preset may name, shared and unchangeable."""
    return tuple(_noise_model_ids())


def _validate_bool(value: object, param_name: str, section: str) -> bool:
    return bool(_native_core().config_validate_bool(value, param_name, section))


def _validate_range(value: object, *args: object, strict: bool = False) -> float:
    if len(args) != 4:
        from .shared import PresetValidationError

        raise PresetValidationError("Invalid validation range definition")
    min_val, max_val, param_name, section = args
    if (
        not isinstance(param_name, str)
        or not isinstance(section, str)
        or not isinstance(min_val, (int, float))
        or not isinstance(max_val, (int, float))
    ):
        from .shared import PresetValidationError

        raise PresetValidationError("Invalid validation range definition")
    return float(
        _native_core().config_validate_range(
            value,
            float(min_val),
            float(max_val),
            param_name,
            section,
            strict=strict,
        )
    )


__all__ = [
    "_validate_bool",
    "_validate_range",
    "noise_model_ids",
    "processing_constants",
    "validation_ranges",
]
