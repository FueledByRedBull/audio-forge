"""Pure device-selection policy for AudioForge UI controllers."""

from __future__ import annotations

import sys
import threading

from .. import mic_eq_core
from ..config import DeviceIdentity, coerce_device_identity


VIRTUAL_OUTPUT_MARKERS = tuple(mic_eq_core.VIRTUAL_OUTPUT_MARKERS)
FOLLOW_DEFAULT_INPUT_ENDPOINT = str(mic_eq_core.FOLLOW_DEFAULT_INPUT_ENDPOINT)
OWN_MICROPHONE_MESSAGE = str(mic_eq_core.OWN_MICROPHONE_MESSAGE)


class OwnMicrophoneError(RuntimeError):
    """The input would record AudioForge Mic, AudioForge's own output."""


def records_own_microphone(input_device: object) -> bool:
    """Linux: whether this input would record AudioForge Mic."""
    identity = coerce_device_identity(input_device)
    endpoint_id = identity.endpoint_id if identity is not None else None
    if not mic_eq_core.should_check_own_microphone(sys.platform.startswith("linux"), endpoint_id):
        return False
    return bool(mic_eq_core.default_source_is_virtual_microphone())


# Starts refused and running inputs stopped this session: keep `_refusals` synced
# with Rust's atomic counter so test fixtures resetting `device_selection._refusals = 0` work.
_refusals_lock = threading.Lock()
_refusals = 0
_refusals_synced = 0


def _sync_refusals() -> int:
    global _refusals_synced
    if _refusals != _refusals_synced:
        mic_eq_core.set_own_microphone_refusal_count(int(_refusals))
        _refusals_synced = _refusals
    return int(mic_eq_core.own_microphone_refusal_count())


def note_own_microphone_refusal() -> None:
    global _refusals, _refusals_synced
    with _refusals_lock:
        _sync_refusals()
        count = int(mic_eq_core.note_own_microphone_refusal())
        _refusals = count
        _refusals_synced = count


def own_microphone_diagnostics() -> dict[str, object]:
    """Linux: what the support export says about the guard; nothing on other platforms."""
    if not sys.platform.startswith("linux"):
        return {}
    with _refusals_lock:
        refusals = _sync_refusals()
    return {
        "own_microphone_refusal_count": refusals,
        "default_source_watch_failed": bool(mic_eq_core.default_source_watch_failed()),
    }


def _clean_identities(identities: list[DeviceIdentity | None]) -> list[DeviceIdentity | None]:
    return [item if isinstance(item, DeviceIdentity) else None for item in identities]


def find_identity_index(
    identities: list[DeviceIdentity | None],
    identity: DeviceIdentity | None,
    *,
    allow_name_fallback: bool = False,
) -> int:
    """Resolve a persisted identity without guessing among duplicate names."""
    target = identity if isinstance(identity, DeviceIdentity) else None
    return int(
        mic_eq_core.find_identity_index(
            _clean_identities(identities), target, allow_name_fallback=bool(allow_name_fallback)
        )
    )


def identity_is_persistable(
    identities: list[DeviceIdentity | None],
    identity: DeviceIdentity | None,
) -> bool:
    """Return whether an identity can safely own persisted route state."""
    target = identity if isinstance(identity, DeviceIdentity) else None
    return bool(mic_eq_core.identity_is_persistable(_clean_identities(identities), target))


def device_name_ordinal(identity: DeviceIdentity | None) -> int:
    """Return the native duplicate-name selector for an identity."""
    target = identity if isinstance(identity, DeviceIdentity) else None
    return int(mic_eq_core.device_name_ordinal(target))


def start_processor_for_route(
    processor: object,
    input_device: object,
    output_device: object,
) -> object:
    """Start the native processor on the exact selected route identities."""
    input_identity = coerce_device_identity(input_device)
    output_identity = coerce_device_identity(output_device)
    if output_identity is None:
        raise ValueError("Select a destination device before starting audio processing")
    if records_own_microphone(input_identity):
        note_own_microphone_refusal()
        raise OwnMicrophoneError(OWN_MICROPHONE_MESSAGE)
    start = getattr(processor, "start")
    return start(
        input_identity.name if input_identity is not None else None,
        output_identity.name if output_identity is not None else None,
        device_name_ordinal(input_identity),
        device_name_ordinal(output_identity),
        input_device_endpoint_id=(
            input_identity.endpoint_id or None if input_identity is not None else None
        ),
        output_device_endpoint_id=(
            output_identity.endpoint_id or None if output_identity is not None else None
        ),
    )


def default_device_index(identities: list[DeviceIdentity | None]) -> int:
    """Return the default device index, or the first item when no default exists."""
    return int(mic_eq_core.default_device_index(_clean_identities(identities)))


def is_virtual_cable_name(name: str) -> bool:
    """Return True when an output device name looks like a virtual audio cable."""
    return bool(mic_eq_core.is_virtual_cable_name(name))


def preferred_output_index(identities: list[DeviceIdentity | None]) -> int:
    """Prefer AudioForge's own virtual mic, then virtual routing outputs, then
    the default, then the first item."""
    return int(mic_eq_core.preferred_output_index(_clean_identities(identities)))


__all__ = [
    "FOLLOW_DEFAULT_INPUT_ENDPOINT",
    "OWN_MICROPHONE_MESSAGE",
    "OwnMicrophoneError",
    "default_device_index",
    "find_identity_index",
    "identity_is_persistable",
    "is_virtual_cable_name",
    "note_own_microphone_refusal",
    "own_microphone_diagnostics",
    "preferred_output_index",
    "records_own_microphone",
    "start_processor_for_route",
]
