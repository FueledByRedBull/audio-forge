"""Coordinator for Wave 1 & Wave 2 Rust platform features and Win32 lifecycle hooks.

All native calls are guarded so missing symbols, non-Windows platforms, and
mocked cores degrade cleanly without leaking exceptions into the UI thread.
"""

from __future__ import annotations

import logging
import os
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from .. import mic_eq_core
from .win_power_session import (
    PowerSessionEvent,
    PowerSessionLifecycleController,
    WinPowerSessionFilter,
    register_wts_notifications,
    unregister_wts_notifications,
)

logger = logging.getLogger(__name__)

_VALID_PILL_CORNERS = frozenset({"top_left", "top_right", "bottom_left", "bottom_right"})
_CORNER_ALIASES = {
    "topleft": "top_left",
    "top-left": "top_left",
    "topright": "top_right",
    "top-right": "top_right",
    "bottomleft": "bottom_left",
    "bottom-left": "bottom_left",
    "bottomright": "bottom_right",
    "bottom-right": "bottom_right",
}
_KNOWN_DISPLAY_NAMES = {
    "discord": "Discord",
    "obs": "OBS",
    "obs32": "OBS",
    "obs64": "OBS",
    "obs studio": "OBS",
    "teams": "Teams",
    "ms-teams": "Teams",
    "zoom": "Zoom",
    "chrome": "Chrome",
    "msedge": "Edge",
    "edge": "Edge",
    "firefox": "Firefox",
    "audacity": "Audacity",
    "slack": "Slack",
    "skype": "Skype",
    "steam": "Steam",
    "steamwebhelper": "Steam",
    "brave": "Brave",
    "opera": "Opera",
    "vlc": "VLC",
    "reaper": "REAPER",
    "ableton": "Ableton",
    "voicemeeter": "Voicemeeter",
    "nvidia broadcast": "NVIDIA Broadcast",
    "nvidia share": "NVIDIA Share",
}


@dataclass(frozen=True, slots=True)
class PlatformStatusSnapshot:
    """Immutable snapshot of platform feature states for UI bindings and diagnostics."""

    active_consumers: tuple[str, ...] = ()
    used_by_text: str = ""
    game_mode_active: bool = False
    volume_lock_active: bool = False
    volume_lock_target_percent: float = 80.0
    volume_lock_restores: int = 0
    active_rule_preset_id: str | None = None
    screen_locked: bool = False
    auto_muted_by_lock: bool = False
    breaker_tripped: bool = False
    breaker_failures_in_window: int = 0
    status_pill_visible: bool = False


_SELF_CONSUMER_STEMS = frozenset({
    "audioforge",
    "audioforge-tray",
    "audioforge-apo-ctl",
})


def _normalize_consumer_label(raw: str) -> str:
    base = raw.rsplit("\\", 1)[-1].rsplit("/", 1)[-1].strip()
    if not base:
        return ""
    stem = base[:-4].strip() if base.lower().endswith(".exe") and len(base) > 4 else base
    if not stem:
        return ""
    if stem.lower() in _SELF_CONSUMER_STEMS:
        return ""
    known = _KNOWN_DISPLAY_NAMES.get(stem.lower())
    if known is not None:
        return known
    if stem.islower() or stem.isupper():
        return stem.replace("_", " ").replace("-", " ").title()
    return stem


def format_used_by_consumers(consumers: Sequence[str], *, max_listed: int = 2) -> str:
    """Format active capture consumers as a concise human-readable label.

    Returns ``""`` when no consumers are active, ``"Used by: Discord"`` for one,
    ``"Used by: Discord, OBS"`` for two, and ``"Used by: Discord, OBS +1"``
    for three or more (with ``max_listed=2``).
    """

    labels: list[str] = []
    seen: set[str] = set()
    for entry in consumers:
        label = _normalize_consumer_label(str(entry))
        if not label:
            continue
        key = label.lower()
        if key in seen:
            continue
        seen.add(key)
        labels.append(label)
    if not labels:
        return ""
    limit = max(1, int(max_listed))
    shown = ", ".join(labels[:limit])
    overflow = len(labels) - limit
    if overflow > 0:
        return f"Used by: {shown} +{overflow}"
    return f"Used by: {shown}"


def _normalize_corner(corner: object) -> str:
    if not isinstance(corner, str):
        return "bottom_right"
    key = corner.strip().lower()
    if key in _VALID_PILL_CORNERS:
        return key
    return _CORNER_ALIASES.get(key, "bottom_right")


def _clamp_percent(value: object, default: float = 80.0) -> float:
    try:
        numeric = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default
    if numeric != numeric:  # NaN
        return default
    return max(1.0, min(100.0, numeric))


def _coerce_rule_tuple(item: object) -> tuple[str, str, bool, int, bool] | None:
    if isinstance(item, tuple) or isinstance(item, list):
        if len(item) == 5:
            pattern, preset, match_game, priority, enabled = item
            pattern_s = str(pattern).strip()
            preset_s = str(preset).strip()
            if not preset_s or (not pattern_s and not match_game):
                return None
            return (pattern_s, preset_s, bool(match_game), int(priority), bool(enabled))
        if len(item) == 2:
            pattern_s = str(item[0]).strip()
            preset_s = str(item[1]).strip()
            if not pattern_s or not preset_s:
                return None
            return (pattern_s, preset_s, False, 0, True)
        return None
    if isinstance(item, Mapping):
        pattern_s = str(
            item.get("process_name", item.get("pattern", item.get("app", "")))
        ).strip()
        preset_s = str(
            item.get("preset_name", item.get("preset_id", item.get("preset", "")))
        ).strip()
        match_game = bool(item.get("match_fullscreen_game", item.get("fullscreen_game", False)))
        try:
            priority = int(item.get("priority", 0))
        except (TypeError, ValueError):
            priority = 0
        enabled = bool(item.get("enabled", True))
        if not preset_s or (not pattern_s and not match_game):
            return None
        return (pattern_s, preset_s, match_game, priority, enabled)
    preset_attr = getattr(item, "preset_name", None)
    if preset_attr is None:
        preset_attr = getattr(item, "preset_id", None)
    pattern_attr = getattr(item, "process_name", None)
    if pattern_attr is None:
        pattern_attr = getattr(item, "pattern", None)
    if pattern_attr is not None and preset_attr is not None:
        pattern_s = str(pattern_attr).strip()
        preset_s = str(preset_attr).strip()
        match_game = bool(getattr(item, "match_fullscreen_game", False))
        try:
            priority = int(getattr(item, "priority", 0))
        except (TypeError, ValueError):
            priority = 0
        enabled = bool(getattr(item, "enabled", True))
        if not preset_s or (not pattern_s and not match_game):
            return None
        return (pattern_s, preset_s, match_game, priority, enabled)
    return None


def _is_self_consumer(raw: str) -> bool:
    base = raw.rsplit("\\", 1)[-1].rsplit("/", 1)[-1].strip()
    if not base:
        return False
    stem = base[:-4].strip() if base.lower().endswith(".exe") and len(base) > 4 else base
    return stem.lower() in _SELF_CONSUMER_STEMS


def _normalize_consumers_result(raw: object) -> tuple[tuple[str, ...], list[tuple[str, str]]]:
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)):
        return (), []
    display_names: list[str] = []
    pairs: list[tuple[str, str]] = []
    for entry in raw:
        if isinstance(entry, str):
            text = entry.strip()
            if text and not _is_self_consumer(text):
                display_names.append(text)
                pairs.append((text, text))
        elif isinstance(entry, (tuple, list)):
            if len(entry) >= 3:
                exe = str(entry[1]).strip()
                display = str(entry[2]).strip() or exe
                if (exe or display) and not _is_self_consumer(exe) and not _is_self_consumer(display):
                    display_names.append(display)
                    pairs.append((exe or display, display))
            elif len(entry) == 2:
                exe = str(entry[0]).strip()
                display = str(entry[1]).strip() or exe
                if (exe or display) and not _is_self_consumer(exe) and not _is_self_consumer(display):
                    display_names.append(display)
                    pairs.append((exe or display, display))
    return tuple(display_names), pairs


class _CoordinatorPowerController:
    """Wraps ``PowerSessionLifecycleController`` so screen lock events always notify."""

    def __init__(
        self,
        coordinator: PlatformServicesCoordinator,
        inner: PowerSessionLifecycleController,
    ) -> None:
        self._coordinator = coordinator
        self._inner = inner

    @property
    def is_suspended(self) -> bool:
        return self._inner.is_suspended

    @property
    def release_on_lock(self) -> bool:
        return self._inner.release_on_lock

    @release_on_lock.setter
    def release_on_lock(self, value: bool) -> None:
        self._inner.release_on_lock = bool(value)

    def handle_event(self, event: PowerSessionEvent) -> Literal["released", "resumed"] | None:
        result = self._inner.handle_event(event)
        if event == "session_lock":
            self._coordinator._notify_screen_lock(True)
        elif event == "session_unlock":
            self._coordinator._notify_screen_lock(False)
        return result


class PlatformServicesCoordinator:
    """Coordinates Wave 1 & Wave 2 Rust platform helpers with safe cross-platform fallbacks."""

    def __init__(
        self,
        *,
        core: Any | None = None,
        on_consumers_changed: Callable[[tuple[str, ...], str], None] | None = None,
        on_app_preset_matched: Callable[[str | None], None] | None = None,
        on_game_mode_changed: Callable[[bool], None] | None = None,
        on_power_suspend: Callable[[], None] | None = None,
        on_power_resume: Callable[[], None] | None = None,
        on_screen_lock_changed: Callable[[bool], None] | None = None,
        clock: Callable[[], float] | None = None,
        is_windows: bool | None = None,
    ) -> None:
        self._core: Any = mic_eq_core if core is None else core
        self._clock: Callable[[], float] = clock or time.monotonic
        self._is_windows: bool = (os.name == "nt") if is_windows is None else bool(is_windows)

        self._on_consumers_changed = on_consumers_changed
        self._on_app_preset_matched = on_app_preset_matched
        self._on_game_mode_changed = on_game_mode_changed
        self._on_power_suspend = on_power_suspend
        self._on_power_resume = on_power_resume
        self._on_screen_lock_changed = on_screen_lock_changed

        self.event_trace: Any | None = self._safe_construct("EventDeltaTrace", 300)
        self.restart_breaker: Any | None = self._safe_construct("RestartCircuitBreaker", 3, 60)
        self.volume_lock: Any | None = (
            self._safe_construct("MicVolumeLock") if self._is_windows else None
        )
        self.preset_matcher: Any | None = self._safe_construct("AppPresetMatcher")
        self.status_pill: Any | None = None
        self.power_filter: WinPowerSessionFilter | None = None
        self._power_controller: _CoordinatorPowerController | None = None
        self._wts_hwnd: int = 0

        self._input_device_name: str | None = None
        self._volume_lock_enabled = False
        self._volume_lock_target_percent = 80.0
        self._game_mode_pause_ui = False
        self._status_pill_enabled = False
        self._status_pill_corner = "bottom_right"
        self._power_release_on_lock = False
        self._auto_mute_on_screen_lock = False
        self._restore_on_exit = True

        self._active_consumers: tuple[str, ...] = ()
        self._used_by_text = ""
        self._game_mode_active = False
        self._game_exe: str | None = None
        self._current_preset = ""
        self._baseline_preset_id: str | None = None
        self._active_rule_preset_id: str | None = None
        self._preset_rules: tuple[tuple[str, str, bool, int, bool], ...] = ()
        self._screen_locked = False
        self._auto_muted_by_lock = False
        self._status_pill_visible = False
        self._last_pill_state: tuple[bool, str, str, str, str | None] | None = None
        self._last_volume_lock_device: str | None = None

    def _safe_construct(self, name: str, *args: Any) -> Any | None:
        cls = getattr(self._core, name, None)
        if not callable(cls):
            return None
        try:
            return cls(*args)
        except Exception:
            logger.warning("Could not initialize platform helper %s", name, exc_info=True)
            return None

    def apply_config(
        self,
        config: object,
        *,
        input_device_name: str | None = None,
        baseline_preset_id: str | None = None,
    ) -> None:
        """Synchronize all platform services from an ``AppConfig``-like object."""

        if input_device_name is not None:
            self._input_device_name = input_device_name.strip() or None
        if baseline_preset_id is not None:
            self._baseline_preset_id = baseline_preset_id
            if not self._current_preset:
                self._current_preset = baseline_preset_id

        self._volume_lock_enabled = bool(
            getattr(
                config,
                "mic_volume_lock_enabled",
                getattr(config, "volume_lock_enabled", False),
            )
        )
        raw_target = getattr(
            config,
            "mic_volume_lock_percent",
            getattr(
                config,
                "volume_lock_target_percent",
                getattr(config, "volume_lock_percent", self._volume_lock_target_percent),
            ),
        )
        self._volume_lock_target_percent = _clamp_percent(
            raw_target, self._volume_lock_target_percent
        )
        self._sync_volume_lock()

        self._game_mode_pause_ui = bool(getattr(config, "game_mode_pause_ui", True))
        if not self._game_mode_pause_ui and self._game_mode_active:
            self._set_game_mode_active(False, None)

        self._status_pill_enabled = bool(getattr(config, "status_pill_enabled", False))
        self._status_pill_corner = _normalize_corner(
            getattr(config, "status_pill_corner", self._status_pill_corner)
        )
        if not self._status_pill_enabled:
            self._hide_status_pill()

        self._power_release_on_lock = bool(getattr(config, "power_release_on_lock", True))
        if self._power_controller is not None:
            self._power_controller.release_on_lock = self._power_release_on_lock

        self._auto_mute_on_screen_lock = bool(getattr(config, "auto_mute_on_screen_lock", False))

        self._restore_on_exit = bool(
            getattr(config, "app_preset_restore_on_exit", self._restore_on_exit)
        )
        self._sync_preset_matcher(config)

    def _sync_volume_lock(self) -> None:
        lock = self.volume_lock
        if lock is None:
            return
        try:
            if not self._volume_lock_enabled:
                if lock.is_active():
                    lock.stop()
                self._last_volume_lock_device = None
                return
            device_changed = self._input_device_name != self._last_volume_lock_device
            if not lock.is_active() or device_changed:
                lock.start(self._input_device_name, self._volume_lock_target_percent)
                self._last_volume_lock_device = self._input_device_name
            else:
                lock.set_target_percent(self._volume_lock_target_percent)
        except Exception:
            logger.warning("Failed to synchronize microphone volume lock", exc_info=True)

    def _sync_preset_matcher(self, config: object) -> None:
        raw_rules = getattr(config, "app_preset_rules", None)
        parsed_rules: list[tuple[str, str, bool, int, bool]] | None = None
        if isinstance(raw_rules, Sequence) and not isinstance(raw_rules, (str, bytes)):
            parsed_rules = [
                parsed
                for item in raw_rules
                if (parsed := _coerce_rule_tuple(item)) is not None
            ]
            self._preset_rules = tuple(parsed_rules)
        matcher = self.preset_matcher
        if matcher is None:
            return
        try:
            set_restore = getattr(matcher, "set_restore_on_exit", None)
            if callable(set_restore):
                set_restore(self._restore_on_exit)
            debounce = getattr(config, "app_preset_debounce_secs", None)
            if debounce is not None:
                set_debounce = getattr(matcher, "set_debounce_secs", None)
                if callable(set_debounce):
                    set_debounce(float(debounce))
            if parsed_rules is not None:
                set_rules = getattr(matcher, "set_rules", None)
                if callable(set_rules):
                    set_rules(parsed_rules)
        except Exception:
            logger.warning("Failed to synchronize app preset matcher", exc_info=True)

    def needs_background_consumer_poll(self) -> bool:
        """Return ``True`` when active app preset rules require background consumer polling."""

        if self._preset_rules:
            return any(bool(rule[4]) for rule in self._preset_rules)
        matcher = self.preset_matcher
        if matcher is not None:
            matcher_rules = getattr(matcher, "rules", None)
            if isinstance(matcher_rules, Sequence) and not isinstance(matcher_rules, (str, bytes)):
                return bool(matcher_rules)
        return False

    def needs_background_game_mode_poll(self) -> bool:
        """Return ``True`` when an enabled app preset rule matches fullscreen games."""

        return any(bool(rule[2]) and bool(rule[4]) for rule in self._preset_rules)

    def needs_background_poll(self) -> bool:
        """Return ``True`` when any platform watcher requires polling while hidden.

        ``game_mode_pause_ui`` pauses visible UI meters and therefore needs no
        background polling while the window is hidden unless a fullscreen-game
        preset rule is enabled.
        """

        return self.needs_background_consumer_poll() or self.needs_background_game_mode_poll()

    def install_power_filter(self, app: Any, window: Any | None = None) -> bool:
        """Install the Win32 power/session native event filter onto ``app``."""

        if not self._is_windows or app is None:
            return False
        install = getattr(app, "installNativeEventFilter", None)
        if not callable(install):
            return False
        if self.power_filter is None:
            inner = PowerSessionLifecycleController(
                is_running=lambda: True,
                on_release=self._handle_power_release,
                on_resume=self._handle_power_resume,
                release_on_lock=self._power_release_on_lock,
            )
            controller = _CoordinatorPowerController(self, inner)
            event_filter = WinPowerSessionFilter(controller)  # type: ignore[arg-type]
            try:
                install(event_filter)
            except Exception:
                logger.warning("Could not install Windows power/session filter", exc_info=True)
                event_filter.close()
                return False
            self._power_controller = controller
            self.power_filter = event_filter
        if window is not None and self._wts_hwnd <= 0:
            win_id_fn = getattr(window, "winId", None)
            if callable(win_id_fn):
                try:
                    raw_win_id: Any = win_id_fn()
                    hwnd = int(raw_win_id)
                except Exception:
                    hwnd = 0
                if hwnd > 0 and register_wts_notifications(hwnd):
                    self._wts_hwnd = hwnd
        return True

    def uninstall_power_filter(self, app: Any | None = None) -> None:
        """Detach and close the Win32 power/session native event filter."""

        hwnd = self._wts_hwnd
        self._wts_hwnd = 0
        if hwnd > 0:
            try:
                unregister_wts_notifications(hwnd)
            except Exception:
                logger.debug("Error unregistering WTS notifications", exc_info=True)

        event_filter = self.power_filter
        self.power_filter = None
        self._power_controller = None
        if event_filter is None:
            return
        try:
            event_filter.close()
        except Exception:
            logger.debug("Error closing power/session filter", exc_info=True)
        if app is None:
            return
        remove = getattr(app, "removeNativeEventFilter", None)
        if callable(remove):
            try:
                remove(event_filter)
            except Exception:
                logger.debug("Error removing power/session filter", exc_info=True)

    def _handle_power_release(self) -> None:
        if self._on_power_suspend is not None:
            try:
                self._on_power_suspend()
            except Exception:
                logger.exception("on_power_suspend callback failed")

    def _handle_power_resume(self) -> None:
        if self._on_power_resume is not None:
            try:
                self._on_power_resume()
            except Exception:
                logger.exception("on_power_resume callback failed")

    def _notify_screen_lock(self, locked: bool) -> None:
        changed = locked != self._screen_locked
        self._screen_locked = locked
        if locked:
            self._auto_muted_by_lock = self._auto_mute_on_screen_lock
        else:
            self._auto_muted_by_lock = False
        if changed and self._on_screen_lock_changed is not None:
            try:
                self._on_screen_lock_changed(locked)
            except Exception:
                logger.exception("on_screen_lock_changed callback failed")

    def _list_consumers(self) -> tuple[tuple[str, ...], list[tuple[str, str]]]:
        fn = getattr(self._core, "list_capture_endpoint_consumers", None)
        if not callable(fn):
            fn = getattr(self._core, "list_active_capture_consumers", None)
        if not callable(fn):
            return (), []
        try:
            raw = fn(self._input_device_name) if self._input_device_name else fn()
        except TypeError:
            try:
                raw = fn()
            except Exception:
                logger.debug("Consumer enumeration failed", exc_info=True)
                return (), []
        except Exception:
            logger.debug("Consumer enumeration failed", exc_info=True)
            return (), []
        return _normalize_consumers_result(raw)

    def poll_consumers_and_rules(self) -> tuple[tuple[str, ...], str, str | None]:
        """Refresh active capture consumers and evaluate per-app preset rules."""

        consumers, pairs = self._list_consumers()
        used_by = format_used_by_consumers(consumers)
        if consumers != self._active_consumers or used_by != self._used_by_text:
            self._active_consumers = consumers
            self._used_by_text = used_by
            if self._on_consumers_changed is not None:
                try:
                    self._on_consumers_changed(consumers, used_by)
                except Exception:
                    logger.exception("on_consumers_changed callback failed")

        matched_preset = self._evaluate_preset_rules(pairs)
        return self._active_consumers, self._used_by_text, matched_preset

    def _evaluate_preset_rules(self, pairs: list[tuple[str, str]]) -> str | None:
        matcher = self.preset_matcher
        if matcher is None:
            return self._active_rule_preset_id
        evaluate = getattr(matcher, "evaluate", None)
        if not callable(evaluate):
            return self._active_rule_preset_id
        try:
            result = evaluate(
                self._clock(),
                self._current_preset,
                pairs,
                self._game_mode_active,
                self._game_exe,
            )
        except Exception:
            logger.debug("AppPresetMatcher.evaluate failed", exc_info=True)
            return self._active_rule_preset_id

        if isinstance(result, Mapping):
            action = str(result.get("action", "none"))
            preset_name = result.get("preset_name")
            active_rule = result.get("active_rule_preset")
            if action == "switch" and preset_name:
                target = str(preset_name)
                self._active_rule_preset_id = target
                self._current_preset = target
                self._emit_preset_match(target)
            elif action == "restore":
                restore_target = (
                    str(preset_name) if preset_name else self._baseline_preset_id
                )
                self._active_rule_preset_id = None
                if restore_target:
                    self._current_preset = restore_target
                self._emit_preset_match(restore_target)
            else:
                self._active_rule_preset_id = str(active_rule) if active_rule else None
        elif isinstance(result, str) or result is None:
            if result != self._active_rule_preset_id:
                self._active_rule_preset_id = result
                self._emit_preset_match(result)
        return self._active_rule_preset_id

    def _emit_preset_match(self, preset_id: str | None) -> None:
        if self._on_app_preset_matched is None:
            return
        try:
            self._on_app_preset_matched(preset_id)
        except Exception:
            logger.exception("on_app_preset_matched callback failed")

    def note_manual_preset_change(self, preset_id: str) -> None:
        """Inform the matcher of a user preset change so active rules do not overwrite it."""

        clean = str(preset_id).strip()
        if not clean:
            return
        self._current_preset = clean
        if self._active_rule_preset_id is None:
            self._baseline_preset_id = clean
        matcher = self.preset_matcher
        if matcher is None:
            return
        try:
            notify = getattr(matcher, "notify_manual_preset_change", None)
            if callable(notify):
                notify(clean)
            else:
                legacy = getattr(matcher, "note_manual_override", None)
                if callable(legacy):
                    legacy(clean)
        except Exception:
            logger.debug("Could not record manual preset override", exc_info=True)

    def _set_game_mode_active(self, active: bool, exe_name: str | None) -> None:
        changed = active != self._game_mode_active
        self._game_mode_active = active
        self._game_exe = exe_name if active else None
        if changed and self._on_game_mode_changed is not None:
            try:
                self._on_game_mode_changed(active)
            except Exception:
                logger.exception("on_game_mode_changed callback failed")

    def poll_game_mode(self) -> bool:
        """Poll foreground fullscreen game detection when ``game_mode_pause_ui`` is enabled."""

        if not self._game_mode_pause_ui:
            return self._game_mode_active
        active = False
        exe_name: str | None = None
        detect = getattr(self._core, "detect_foreground_game", None)
        if callable(detect):
            try:
                info = detect()
                if isinstance(info, (tuple, list)) and len(info) >= 4:
                    active = bool(info[3])
                    exe_name = str(info[1]).strip() or None
            except Exception:
                logger.debug("detect_foreground_game failed", exc_info=True)
                return self._game_mode_active
        else:
            legacy = getattr(self._core, "is_fullscreen_game_active", None)
            if callable(legacy):
                try:
                    raw = legacy()
                    if isinstance(raw, (tuple, list)) and len(raw) >= 2:
                        active = bool(raw[0])
                        exe_name = str(raw[1]).strip() or None
                    else:
                        active = bool(raw)
                except Exception:
                    logger.debug("is_fullscreen_game_active failed", exc_info=True)
                    return self._game_mode_active
        self._set_game_mode_active(active, exe_name)
        return self._game_mode_active

    def _hide_status_pill(self) -> None:
        self._last_pill_state = None
        self._status_pill_visible = False
        pill = self.status_pill
        if pill is None:
            return
        try:
            pill.hide()
        except Exception:
            logger.debug("Could not hide native status pill", exc_info=True)

    def update_status_pill(
        self,
        *,
        running: bool,
        muted: bool,
        speaking: bool = False,
        aec_active: bool = False,
        faulted: bool = False,
    ) -> None:
        """Push compact state to ``NativeStatusPill`` only when the visible state changes."""

        if not self._status_pill_enabled or not self._is_windows:
            if self._status_pill_visible:
                self._hide_status_pill()
            return
        if faulted:
            tone, label = "warning", "Fault"
        elif not running:
            tone, label = "stopped", "Stopped"
        elif muted:
            tone, label = "muted", "Muted"
        elif speaking:
            tone, label = "active", ("Live • AEC" if aec_active else "Live")
        else:
            tone, label = "active", ("Ready • AEC" if aec_active else "Ready")
        consumer_app = self._active_consumers[0] if self._active_consumers else None
        next_state = (True, self._status_pill_corner, tone, label, consumer_app)
        if next_state == self._last_pill_state:
            return
        if self.status_pill is None:
            self.status_pill = self._safe_construct("NativeStatusPill")
        pill = self.status_pill
        if pill is None:
            return
        try:
            pill.update(True, self._status_pill_corner, tone, label, consumer_app)
            self._last_pill_state = next_state
            self._status_pill_visible = True
        except Exception:
            logger.debug("Failed to update native status pill", exc_info=True)

    def record_telemetry_sample(
        self,
        *,
        uptime_ms: int,
        input_peak_db: float,
        output_peak_db: float,
        clock_drift_ppm: float,
        input_queue_ms: float,
        output_queue_ms: float,
        delay_resets: int,
        discontinuities: int,
        device_restarts: int,
        queue_overflows: int,
        xruns: int,
    ) -> None:
        """Record one 1 Hz telemetry sample into the Rust ``EventDeltaTrace`` ring buffer."""

        trace = self.event_trace
        if trace is None:
            return
        try:
            trace.record(
                uptime_ms,
                input_peak_db,
                output_peak_db,
                clock_drift_ppm,
                input_queue_ms,
                output_queue_ms,
                delay_resets,
                discontinuities,
                device_restarts,
                queue_overflows,
                xruns,
            )
        except Exception:
            logger.debug("Failed to record EventDeltaTrace sample", exc_info=True)

    def record_restart_attempt(self) -> bool:
        """Record a restart fault and return ``True`` if another restart is permitted."""

        breaker = self.restart_breaker
        if breaker is None:
            return True
        try:
            tripped = bool(breaker.record_fault(self._clock(), "engine_restart"))
            return not tripped
        except Exception:
            logger.debug("RestartCircuitBreaker.record_fault failed", exc_info=True)
            return True

    def reset_restart_breaker(self) -> None:
        """Reset the restart circuit breaker counters and open state."""

        breaker = self.restart_breaker
        if breaker is None:
            return
        try:
            breaker.reset()
        except Exception:
            logger.debug("RestartCircuitBreaker.reset failed", exc_info=True)

    def export_event_trace_json(self) -> str:
        """Return the ``EventDeltaTrace`` ring buffer serialized as JSON."""

        trace = self.event_trace
        if trace is None:
            return "[]"
        try:
            return str(trace.to_json())
        except Exception:
            logger.debug("EventDeltaTrace.to_json failed", exc_info=True)
            return "[]"

    def export_event_trace_summary(self) -> str:
        """Return a human-readable summary of recent ``EventDeltaTrace`` events."""

        trace = self.event_trace
        if trace is None:
            return ""
        try:
            return str(trace.format_summary())
        except Exception:
            logger.debug("EventDeltaTrace.format_summary failed", exc_info=True)
            return ""

    def status_snapshot(self) -> PlatformStatusSnapshot:
        """Build an immutable status snapshot of all managed platform services."""

        volume_lock_active = False
        volume_lock_target = self._volume_lock_target_percent
        volume_lock_restores = 0
        lock = self.volume_lock
        if lock is not None:
            try:
                snap = lock.snapshot()
                if isinstance(snap, Mapping):
                    volume_lock_active = bool(snap.get("active", False))
                    volume_lock_target = float(snap.get("target_percent", volume_lock_target))
                    volume_lock_restores = int(snap.get("restore_count", 0))
            except Exception:
                logger.debug("MicVolumeLock.snapshot failed", exc_info=True)

        breaker_tripped = False
        breaker_failures = 0
        breaker = self.restart_breaker
        if breaker is not None:
            now = self._clock()
            try:
                breaker_tripped = bool(breaker.is_open(now))
                breaker_failures = int(breaker.faults_in_window(now))
            except Exception:
                logger.debug("RestartCircuitBreaker status query failed", exc_info=True)

        return PlatformStatusSnapshot(
            active_consumers=self._active_consumers,
            used_by_text=self._used_by_text,
            game_mode_active=self._game_mode_active,
            volume_lock_active=volume_lock_active,
            volume_lock_target_percent=volume_lock_target,
            volume_lock_restores=volume_lock_restores,
            active_rule_preset_id=self._active_rule_preset_id,
            screen_locked=self._screen_locked,
            auto_muted_by_lock=self._auto_muted_by_lock,
            breaker_tripped=breaker_tripped,
            breaker_failures_in_window=breaker_failures,
            status_pill_visible=self._status_pill_visible,
        )

    def shutdown(self, app: Any | None = None) -> None:
        """Stop background watchers, destroy the status pill, and detach event filters."""

        lock = self.volume_lock
        if lock is not None:
            try:
                lock.stop()
            except Exception:
                logger.debug("Failed to stop MicVolumeLock during shutdown", exc_info=True)

        pill = self.status_pill
        self.status_pill = None
        self._last_pill_state = None
        self._status_pill_visible = False
        if pill is not None:
            try:
                pill.hide()
            except Exception:
                logger.debug("Failed to hide NativeStatusPill during shutdown", exc_info=True)
            try:
                pill.close()
            except Exception:
                logger.debug("Failed to close NativeStatusPill during shutdown", exc_info=True)

        self.uninstall_power_filter(app)


__all__ = [
    "PlatformServicesCoordinator",
    "PlatformStatusSnapshot",
    "format_used_by_consumers",
]
