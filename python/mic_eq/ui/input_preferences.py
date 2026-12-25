"""Input channel and cleanup preferences: which one a route or device has, and how one is stored.

Nothing here touches Qt. Decision and validation rules live in ``mic_eq_core``.
"""

from __future__ import annotations

from collections.abc import Callable
from enum import Enum
from typing import Any

from .. import mic_eq_core
from ..config import InputDevicePreference


def is_valid_channel_mode(mode: object) -> bool:
    return bool(mic_eq_core.is_valid_input_channel_mode(mode))


def is_valid_cleanup_mode(mode: object) -> bool:
    return bool(mic_eq_core.is_valid_input_cleanup_mode(mode))


class RouteSave(Enum):
    # No stable route, or a mode that is not an option: nothing was written.
    REFUSED = "refused"
    # The override was written but the configuration could not be saved; it is rolled back.
    NOT_SAVED = "not_saved"
    SAVED = "saved"


class InputPreferences:
    def __init__(self, config: Any) -> None:
        self._config = config

    def lookup(self, route_key: str | None, device_key: str | None) -> InputDevicePreference:
        """The route's preference, else the input device's, else the defaults."""
        route_preferences = getattr(self._config, "route_input_preferences", {})
        device_preferences = getattr(self._config, "input_device_preferences", {})
        source = mic_eq_core.resolve_input_preference_source(
            route_key, device_key, list(route_preferences.keys()), list(device_preferences.keys())
        )
        if source is not None:
            kind, key = source
            if kind == "route":
                return route_preferences[key]
            return device_preferences[key]
        return InputDevicePreference()

    def store(
        self,
        route_key: str | None,
        device_key: str | None,
        *,
        channel_mode: str,
        cleanup_mode: str,
    ) -> None:
        """Record a choice on the route that already has an override, else on the device."""
        preference = InputDevicePreference(
            channel_mode=channel_mode,
            cleanup_mode=cleanup_mode,
            provenance="explicit_user",
        )
        route_preferences = getattr(self._config, "route_input_preferences", None)
        device_preferences = getattr(self._config, "input_device_preferences", None)
        if route_preferences is not None and device_preferences is not None:
            target = mic_eq_core.store_input_preference_target(
                route_key, device_key, list(route_preferences.keys())
            )
            if target is not None:
                kind, key = target
                if kind == "route":
                    route_preferences[key] = preference
                else:
                    device_preferences[key] = preference
        self._config.input_channel_mode = channel_mode
        self._config.input_cleanup_mode = cleanup_mode

    def set_for_route(
        self,
        route_key: str | None,
        *,
        channel_mode: str,
        cleanup_mode: str,
        save: Callable[[], bool],
    ) -> RouteSave:
        """Persist an exact-route override, restoring the previous one if ``save`` fails."""
        route_preferences = getattr(self._config, "route_input_preferences", None)
        if route_preferences is None or not mic_eq_core.can_set_route_input_preference(
            route_key, channel_mode, cleanup_mode
        ):
            return RouteSave.REFUSED
        assert route_key is not None
        previous = route_preferences.get(route_key)
        route_preferences[route_key] = InputDevicePreference(
            channel_mode=channel_mode,
            cleanup_mode=cleanup_mode,
            provenance="explicit_user",
        )
        if save():
            return RouteSave.SAVED
        if previous is None:
            del route_preferences[route_key]
        else:
            route_preferences[route_key] = previous
        return RouteSave.NOT_SAVED
