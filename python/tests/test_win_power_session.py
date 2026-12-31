"""Unit tests for Windows power and session lifecycle handling."""

from __future__ import annotations

import sys
from collections.abc import Callable

import pytest

from mic_eq.ui import win_power_session as wps


class _FakeScheduler:
    def __init__(self) -> None:
        self.calls: list[tuple[int, Callable[[], None]]] = []
        self.pending: Callable[[], None] | None = None
        self.cancels = 0

    def schedule(self, delay_ms: int, callback: Callable[[], None]) -> None:
        self.calls.append((delay_ms, callback))
        self.pending = callback

    def cancel(self) -> None:
        self.cancels += 1
        self.pending = None

    def fire(self) -> None:
        cb = self.pending
        self.pending = None
        if cb is not None:
            cb()


def _make_controller(
    *,
    running: bool = True,
    release_on_lock: bool = False,
) -> tuple[wps.PowerSessionLifecycleController, list[str], dict[str, bool]]:
    state = {"running": running}
    events: list[str] = []

    def is_running() -> bool:
        return state["running"]

    def on_release() -> None:
        events.append("release")
        state["running"] = False

    def on_resume() -> None:
        events.append("resume")
        state["running"] = True

    controller = wps.PowerSessionLifecycleController(
        is_running=is_running,
        on_release=on_release,
        on_resume=on_resume,
        release_on_lock=release_on_lock,
    )
    return controller, events, state


@pytest.mark.parametrize(
    ("msg_id", "wparam", "expected"),
    [
        (wps.WM_POWERBROADCAST, wps.PBT_APMSUSPEND, "suspend"),
        (wps.WM_POWERBROADCAST, wps.PBT_APMRESUMEAUTOMATIC, "resume"),
        (wps.WM_POWERBROADCAST, wps.PBT_APMRESUMESUSPEND, "resume"),
        (wps.WM_WTSSESSION_CHANGE, wps.WTS_SESSION_LOCK, "session_lock"),
        (wps.WM_WTSSESSION_CHANGE, wps.WTS_SESSION_UNLOCK, "session_unlock"),
        (wps.WM_POWERBROADCAST, 0x9999, None),
        (wps.WM_WTSSESSION_CHANGE, 0x1, None),
        (0x0010, wps.PBT_APMSUSPEND, None),
    ],
)
def test_classify_win32_power_event(
    msg_id: int,
    wparam: int,
    expected: wps.PowerSessionEvent | None,
) -> None:
    assert wps.classify_win32_power_event(msg_id, wparam) == expected


def test_suspend_resume_roundtrip_restores_running_audio() -> None:
    controller, events, state = _make_controller(running=True)

    assert controller.handle_event("suspend") == "released"
    assert controller.is_suspended
    assert controller.was_running_before_pause
    assert not state["running"]
    assert events == ["release"]

    # Duplicate suspend does not release twice or clobber saved running flag.
    assert controller.handle_event("suspend") is None
    assert controller.was_running_before_pause
    assert events == ["release"]

    assert controller.handle_event("resume") == "resumed"
    assert not controller.is_suspended
    assert not controller.was_running_before_pause
    assert state["running"]
    assert events == ["release", "resume"]


def test_user_stopped_engine_stays_stopped_on_resume() -> None:
    controller, events, state = _make_controller(running=False)

    assert controller.handle_event("suspend") == "released"
    assert not controller.was_running_before_pause
    assert events == ["release"]

    assert controller.handle_event("resume") is None
    assert not state["running"]
    assert events == ["release"]


def test_duplicate_resume_events_are_deduplicated_by_filter() -> None:
    controller, events, _state = _make_controller(running=True)
    scheduler = _FakeScheduler()
    messages = iter(
        [
            (wps.WM_POWERBROADCAST, wps.PBT_APMSUSPEND),
            (wps.WM_POWERBROADCAST, wps.PBT_APMRESUMEAUTOMATIC),
            (wps.WM_POWERBROADCAST, wps.PBT_APMRESUMESUSPEND),
        ]
    )
    event_filter = wps.WinPowerSessionFilter(
        controller,
        resume_delay_ms=1500,
        message_parser=lambda _msg: next(messages),
        schedule_resume=scheduler.schedule,
        cancel_resume=scheduler.cancel,
    )

    assert event_filter.nativeEventFilter(b"windows_generic_MSG", 1) == (False, 0)
    assert events == ["release"]

    # First resume schedules a single debounced callback; second is ignored.
    assert event_filter.nativeEventFilter(b"windows_generic_MSG", 2) == (False, 0)
    assert event_filter.nativeEventFilter(b"windows_dispatcher_MSG", 3) == (False, 0)
    assert len(scheduler.calls) == 1
    assert scheduler.calls[0][0] == 1500
    assert event_filter.resume_scheduled
    assert events == ["release"]

    scheduler.fire()
    assert not event_filter.resume_scheduled
    assert events == ["release", "resume"]


def test_suspend_during_pending_resume_cancels_timer_and_preserves_state() -> None:
    controller, events, state = _make_controller(running=True)
    scheduler = _FakeScheduler()
    messages = iter(
        [
            (wps.WM_POWERBROADCAST, wps.PBT_APMSUSPEND),
            (wps.WM_POWERBROADCAST, wps.PBT_APMRESUMEAUTOMATIC),
            (wps.WM_POWERBROADCAST, wps.PBT_APMSUSPEND),
            (wps.WM_POWERBROADCAST, wps.PBT_APMRESUMESUSPEND),
        ]
    )
    event_filter = wps.WinPowerSessionFilter(
        controller,
        resume_delay_ms=1500,
        message_parser=lambda _msg: next(messages),
        schedule_resume=scheduler.schedule,
        cancel_resume=scheduler.cancel,
    )

    event_filter.nativeEventFilter(b"windows_generic_MSG", 1)
    event_filter.nativeEventFilter(b"windows_generic_MSG", 2)
    assert event_filter.resume_scheduled

    # Second suspend cancels pending resume and does not re-release while still suspended.
    event_filter.nativeEventFilter(b"windows_generic_MSG", 3)
    assert not event_filter.resume_scheduled
    assert scheduler.cancels >= 2
    assert events == ["release"]

    event_filter.nativeEventFilter(b"windows_generic_MSG", 4)
    scheduler.fire()
    assert state["running"]
    assert events == ["release", "resume"]


def test_lock_and_unlock_are_ignored_unless_release_on_lock_enabled() -> None:
    controller, events, state = _make_controller(running=True, release_on_lock=False)

    assert controller.handle_event("session_lock") is None
    assert controller.is_locked
    assert state["running"]
    assert events == []

    assert controller.handle_event("session_unlock") is None
    assert not controller.is_locked
    assert state["running"]
    assert events == []


def test_lock_and_unlock_release_and_resume_when_enabled() -> None:
    controller, events, state = _make_controller(running=True, release_on_lock=True)

    assert controller.handle_event("session_lock") == "released"
    assert not state["running"]
    assert controller.was_running_before_pause
    assert events == ["release"]

    # Suspend while locked must not double-release or overwrite saved state.
    assert controller.handle_event("suspend") is None
    assert events == ["release"]
    assert controller.was_running_before_pause

    # Resuming from sleep while still locked keeps audio paused until unlock.
    assert controller.handle_event("resume") is None
    assert not state["running"]
    assert events == ["release"]

    assert controller.handle_event("session_unlock") == "resumed"
    assert state["running"]
    assert events == ["release", "resume"]


def test_filter_ignores_non_windows_event_types() -> None:
    controller, events, _state = _make_controller(running=True)
    called = False

    def parser(_msg: object) -> tuple[int, int] | None:
        nonlocal called
        called = True
        return (wps.WM_POWERBROADCAST, wps.PBT_APMSUSPEND)

    event_filter = wps.WinPowerSessionFilter(controller, message_parser=parser)
    assert event_filter.nativeEventFilter(b"xcb_generic_event_t", 123) == (False, 0)
    assert not called
    assert events == []


def test_non_windows_helpers_are_safe_noops(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "platform", "linux")
    assert wps.parse_win32_msg(12345) is None
    assert wps.register_wts_notifications(12345) is False
    # Must return cleanly without raising.
    wps.unregister_wts_notifications(12345)
