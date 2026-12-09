"""Constants and helpers that more than one part of the main window uses."""

import logging

from PySide6.QtCore import Qt
from PySide6.QtGui import QAction

# The parts log under the window's name, as they did while they were one module.
logger = logging.getLogger("mic_eq.ui.main_window")

DEFAULT_MUTE_HOTKEY = "Ctrl+Alt+M"
# The mute owner a held global shortcut takes; letting go of it leaves the user's own mute alone.
HOLD_MUTE_REASON = "mute_hotkey_hold"
MUTE_HOTKEY_MODE_LABELS = {"toggle": "Toggle mute", "hold": "Hold to mute"}
HOLD_NEEDS_PORTAL = "Hold to mute needs the desktop's shortcut portal; the --toggle-mute command only toggles."
SAVED_ROUTE_NO_MICROPHONE = "no microphone is available"
# The StatusNotifierItem tray host on Linux panels; Qt's tray icon needs one.
TRAY_HOST_SERVICE = "org.kde.StatusNotifierWatcher"
TRAY_HOST_RETRIES = 10
# The summary while the stream runs but its counters could not be judged this tick.
HEALTH_NOT_READ = "Health: --"
# Keeps the message box on the screen for a folder full of old presets.
MAX_LISTED_REFUSED_PRESETS = 20
NO_DESTINATION_WARNING = "Warning: No output device is selected. Choose one in the Output list, then press Start."
NO_MIC_START_TIP = "Start audio, no microphone to start from"
# Windows allows a program a few seconds to end a session, and the save comes after this wait.
ENGINE_CALL_WAIT_MS = 3_000
# Set on the app while Qt asks to commit data for a sign-out or shutdown; the dialogs read it too.
SESSION_ENDING_PROPERTY = "audioforge_session_ending"


def _set_checked_quietly(action: QAction, checked: bool) -> None:
    """Check or clear ``action`` without running its toggled handler; the Settings row still follows."""
    action.blockSignals(True)
    action.setChecked(checked)
    action.blockSignals(False)
    action.changed.emit()  # the Settings row follows changed(), which the block suppressed


def _compact_shown(window) -> bool:
    """Whether the compact window is on screen; its meters run on this window's timer."""
    # Read through __dict__: the meter tick also runs on test doubles of the window.
    compact = window.__dict__.get("compact_window")
    return (
        compact is not None and compact.isVisible()
        and not compact.windowState() & Qt.WindowState.WindowMinimized
    )


def _close_compact_window(window) -> None:
    # Read through __dict__: shutdown also runs on test doubles of the window.
    compact = window.__dict__.get("compact_window")
    if compact is None:
        return
    window.compact_window = None
    compact.close()
    compact.deleteLater()
