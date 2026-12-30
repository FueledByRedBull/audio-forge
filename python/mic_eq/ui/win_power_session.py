"""Windows power and session lifecycle listener for safe audio release/resume.

Observes ``WM_POWERBROADCAST`` (sleep/suspend/resume) and optionally
``WM_WTSSESSION_CHANGE`` (screen lock/unlock) via Qt's native event filter
without modifying the audio engine directly or running a separate message loop.
"""

from __future__ import annotations

import ctypes
import ctypes.wintypes
import logging
import sys
from collections.abc import Callable
from typing import Any, Literal, cast

from PySide6.QtCore import QAbstractNativeEventFilter, QTimer

logger = logging.getLogger(__name__)

WM_POWERBROADCAST = 0x0218
PBT_APMSUSPEND = 0x0004
PBT_APMRESUMESUSPEND = 0x0007
PBT_APMRESUMEAUTOMATIC = 0x0012

WM_WTSSESSION_CHANGE = 0x02B1
WTS_SESSION_LOCK = 0x7
WTS_SESSION_UNLOCK = 0x8
NOTIFY_FOR_THIS_SESSION = 0

DEFAULT_RESUME_DELAY_MS = 1500

PowerSessionEvent = Literal["suspend", "resume", "session_lock", "session_unlock"]

_WINDOWS_MSG_EVENT_TYPES = (b"windows_generic_MSG", b"windows_dispatcher_MSG")


class _Win32Point(ctypes.Structure):
    _fields_ = [
        ("x", ctypes.wintypes.LONG),
        ("y", ctypes.wintypes.LONG),
    ]


class _Win32Msg(ctypes.Structure):
    _fields_ = [
        ("hwnd", ctypes.wintypes.HWND),
        ("message", ctypes.wintypes.UINT),
        ("wParam", ctypes.wintypes.WPARAM),
        ("lParam", ctypes.wintypes.LPARAM),
        ("time", ctypes.wintypes.DWORD),
        ("pt", _Win32Point),
    ]


def classify_win32_power_event(msg_id: int, wparam: int) -> PowerSessionEvent | None:
    """Classify a Win32 power or session message into a normalized event name."""
    if msg_id == WM_POWERBROADCAST:
        if wparam == PBT_APMSUSPEND:
            return "suspend"
        if wparam in (PBT_APMRESUMEAUTOMATIC, PBT_APMRESUMESUSPEND):
            return "resume"
        return None
    if msg_id == WM_WTSSESSION_CHANGE:
        if wparam == WTS_SESSION_LOCK:
            return "session_lock"
        if wparam == WTS_SESSION_UNLOCK:
            return "session_unlock"
        return None
    return None


def parse_win32_msg(message: object) -> tuple[int, int] | None:
    """Safely extract ``(msg_id, wparam)`` from a Qt Win32 ``MSG*`` pointer."""
    if sys.platform != "win32":
        return None
    try:
        address = message if isinstance(message, int) else int(cast(Any, message))
        if address <= 0:
            return None
        msg = _Win32Msg.from_address(address)
        return int(msg.message), int(msg.wParam)
    except (TypeError, ValueError, OSError):
        logger.debug("Failed to parse native Win32 MSG pointer", exc_info=True)
        return None


def register_wts_notifications(hwnd: int) -> bool:
    """Register ``hwnd`` for WTS session change notifications on Windows.

    Returns ``False`` cleanly on non-Windows platforms or if registration fails.
    """
    if sys.platform != "win32" or hwnd <= 0:
        return False
    try:
        windll = getattr(ctypes, "windll", None)
        if windll is None:
            return False
        wtsapi32 = windll.wtsapi32
        fn = wtsapi32.WTSRegisterSessionNotification
        fn.argtypes = [ctypes.wintypes.HWND, ctypes.wintypes.DWORD]
        fn.restype = ctypes.wintypes.BOOL
        return bool(fn(ctypes.wintypes.HWND(hwnd), ctypes.wintypes.DWORD(NOTIFY_FOR_THIS_SESSION)))
    except Exception:
        logger.warning("Could not register WTS session notifications", exc_info=True)
        return False


def unregister_wts_notifications(hwnd: int) -> None:
    """Unregister ``hwnd`` from WTS session change notifications on Windows."""
    if sys.platform != "win32" or hwnd <= 0:
        return
    try:
        windll = getattr(ctypes, "windll", None)
        if windll is None:
            return
        wtsapi32 = windll.wtsapi32
        fn = wtsapi32.WTSUnRegisterSessionNotification
        fn.argtypes = [ctypes.wintypes.HWND]
        fn.restype = ctypes.wintypes.BOOL
        fn(ctypes.wintypes.HWND(hwnd))
    except Exception:
        logger.warning("Could not unregister WTS session notifications", exc_info=True)


class PowerSessionLifecycleController:
    """Coordinates audio release and conditional resume across power/session transitions.

    - Suspend always calls ``on_release()`` and remembers whether audio was running.
    - Resume calls ``on_resume()`` at most once, and only if audio was running
      before the system paused it (never auto-starts a user-stopped engine).
    - Screen lock/unlock only releases/resumes when ``release_on_lock`` is enabled.
    """

    def __init__(
        self,
        *,
        is_running: Callable[[], bool],
        on_release: Callable[[], None],
        on_resume: Callable[[], None],
        release_on_lock: bool = False,
    ) -> None:
        self._is_running = is_running
        self._on_release = on_release
        self._on_resume = on_resume
        self._release_on_lock = bool(release_on_lock)
        self._was_running_before_pause = False
        self._suspended = False
        self._locked = False

    @property
    def was_running_before_pause(self) -> bool:
        return self._was_running_before_pause

    @property
    def is_suspended(self) -> bool:
        return self._suspended

    @property
    def is_locked(self) -> bool:
        return self._locked

    @property
    def release_on_lock(self) -> bool:
        return self._release_on_lock

    @release_on_lock.setter
    def release_on_lock(self, value: bool) -> None:
        self._release_on_lock = bool(value)

    def handle_event(self, event: PowerSessionEvent) -> Literal["released", "resumed"] | None:
        """Apply one normalized power/session event and report any action taken."""
        if event == "suspend":
            return self._handle_suspend()
        if event == "resume":
            return self._handle_resume()
        if event == "session_lock":
            return self._handle_lock()
        if event == "session_unlock":
            return self._handle_unlock()
        return None

    def _is_paused_for_lock(self) -> bool:
        return self._release_on_lock and self._locked

    def _handle_suspend(self) -> Literal["released"] | None:
        if self._suspended:
            return None
        already_paused = self._is_paused_for_lock()
        self._suspended = True
        if already_paused:
            return None
        self._was_running_before_pause = bool(self._is_running())
        self._on_release()
        return "released"

    def _handle_resume(self) -> Literal["resumed"] | None:
        if not self._suspended:
            return None
        self._suspended = False
        if self._is_paused_for_lock():
            return None
        if not self._was_running_before_pause:
            return None
        self._was_running_before_pause = False
        self._on_resume()
        return "resumed"

    def _handle_lock(self) -> Literal["released"] | None:
        if self._locked:
            return None
        self._locked = True
        if not self._release_on_lock or self._suspended:
            return None
        self._was_running_before_pause = bool(self._is_running())
        self._on_release()
        return "released"

    def _handle_unlock(self) -> Literal["resumed"] | None:
        if not self._locked:
            return None
        self._locked = False
        if not self._release_on_lock or self._suspended:
            return None
        if not self._was_running_before_pause:
            return None
        self._was_running_before_pause = False
        self._on_resume()
        return "resumed"


class WinPowerSessionFilter(QAbstractNativeEventFilter):
    """Qt native event filter forwarding Win32 power/session broadcasts.

    Back-to-back ``PBT_APMRESUMEAUTOMATIC`` and ``PBT_APMRESUMESUSPEND`` messages
    are deduplicated into a single debounced resume callback after
    ``resume_delay_ms``.
    """

    def __init__(
        self,
        controller: PowerSessionLifecycleController,
        *,
        resume_delay_ms: int = DEFAULT_RESUME_DELAY_MS,
        message_parser: Callable[[object], tuple[int, int] | None] | None = None,
        schedule_resume: Callable[[int, Callable[[], None]], None] | None = None,
        cancel_resume: Callable[[], None] | None = None,
    ) -> None:
        super().__init__()
        self._controller = controller
        self._resume_delay_ms = max(0, int(resume_delay_ms))
        self._message_parser = message_parser or parse_win32_msg
        self._schedule_resume = schedule_resume
        self._cancel_resume = cancel_resume
        self._resume_timer: QTimer | None = None
        self._resume_scheduled = False

    @property
    def resume_delay_ms(self) -> int:
        return self._resume_delay_ms

    @property
    def resume_scheduled(self) -> bool:
        return self._resume_scheduled

    def cancel_pending_resume(self) -> None:
        """Cancel any scheduled debounced resume callback."""
        self._resume_scheduled = False
        if self._cancel_resume is not None:
            self._cancel_resume()
            return
        if self._resume_timer is not None:
            self._resume_timer.stop()

    def close(self) -> None:
        """Release timer state before detaching the event filter."""
        self.cancel_pending_resume()
        self._resume_timer = None

    def _schedule_debounced_resume(self) -> None:
        if self._resume_scheduled:
            return
        self._resume_scheduled = True
        if self._schedule_resume is not None:
            self._schedule_resume(self._resume_delay_ms, self._dispatch_resume)
            return
        if self._resume_timer is None:
            timer = QTimer()
            timer.setSingleShot(True)
            timer.timeout.connect(self._dispatch_resume)
            self._resume_timer = timer
        self._resume_timer.start(self._resume_delay_ms)

    def _dispatch_resume(self) -> None:
        self._resume_scheduled = False
        try:
            self._controller.handle_event("resume")
        except Exception:
            logger.exception("Power resume lifecycle callback failed")

    def nativeEventFilter(self, event_type: object, message: object) -> tuple[bool, int]:  # noqa: N802 - Qt API
        if event_type not in _WINDOWS_MSG_EVENT_TYPES:
            return False, 0
        parsed = self._message_parser(message)
        if parsed is None:
            return False, 0
        msg_id, wparam = parsed
        event = classify_win32_power_event(msg_id, wparam)
        if event is None:
            return False, 0
        try:
            if event == "suspend":
                self.cancel_pending_resume()
                self._controller.handle_event("suspend")
            elif event == "resume":
                if self._controller.is_suspended:
                    self._schedule_debounced_resume()
            elif event == "session_lock":
                if self._controller.release_on_lock:
                    self.cancel_pending_resume()
                self._controller.handle_event("session_lock")
            elif event == "session_unlock":
                self._controller.handle_event("session_unlock")
        except Exception:
            logger.exception("Power/session lifecycle handler failed for %s", event)
        return False, 0
