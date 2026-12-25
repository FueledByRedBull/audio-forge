"""
Rate limiter for UI parameter updates.

Prevents flooding the audio thread with rapid parameter changes.
Uses throttling (not debouncing) backed by ``mic_eq_core.RateLimiter``.
"""

from PySide6.QtCore import QTimer
from typing import Callable, Any
import time

from .. import mic_eq_core


class RateLimiter:
    """
    Throttle function calls to a maximum rate.

    Unlike debouncing (which waits for quiet period), throttling ensures
    the function is called at most once per interval, making UI feel
    responsive while limiting update frequency.
    """

    def __init__(self, interval_ms: int = 33):
        self.interval_ms = interval_ms
        self._core = mic_eq_core.RateLimiter(float(interval_ms))
        self._pending_fn: Callable | None = None
        self._timer = QTimer()
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self._execute_pending)

    @property
    def _last_call_time(self) -> float:
        return float(self._core.last_call_ms)

    @_last_call_time.setter
    def _last_call_time(self, value: float) -> None:
        self._core.last_call_ms = float(value)

    def call(self, fn: Callable[[], Any]) -> None:
        """Schedule a function call, throttled to the configured rate."""
        self._core.interval_ms = float(self.interval_ms)
        current_time = time.monotonic() * 1000
        execute_now, remaining = self._core.call_decision(current_time)

        if execute_now:
            self._timer.stop()
            self._pending_fn = None
            fn()
        else:
            self._pending_fn = fn
            if not self._timer.isActive() and remaining is not None:
                self._timer.start(int(remaining))

    def _execute_pending(self) -> None:
        """Execute the most recent pending call."""
        if self._core.execute_pending(time.monotonic() * 1000) and self._pending_fn is not None:
            fn = self._pending_fn
            self._pending_fn = None
            fn()

    def flush(self) -> None:
        """Execute any pending call immediately."""
        self._timer.stop()
        if self._core.flush(time.monotonic() * 1000) and self._pending_fn is not None:
            fn = self._pending_fn
            self._pending_fn = None
            fn()

    def cancel(self) -> None:
        """Discard an interactive edit superseded by a bulk configuration."""
        self._timer.stop()
        self._core.cancel()
        self._pending_fn = None

    def call_now(self, fn: Callable[[], Any]) -> None:
        """Cancel stale work and run a configuration write before returning."""
        self._timer.stop()
        self._pending_fn = None
        self._core.call_now(time.monotonic() * 1000)
        fn()
