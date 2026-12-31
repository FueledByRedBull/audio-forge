"""Small desktop integrations used by the main window.

The audio engine stays independent of this module.  Native work is limited to
the global mute hotkey (Win32, or the GlobalShortcuts portal on Linux) and the
Qt single-instance activation channel.
"""

from __future__ import annotations

import getpass
import json
import logging
import os
import shlex
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from PySide6.QtCore import (
    Property, QAbstractNativeEventFilter, QCoreApplication, QLockFile, QObject, Qt, QTimer, Signal, Slot,
)
from PySide6.QtNetwork import QLocalServer, QLocalSocket
from PySide6.QtGui import QWindow

from .. import mic_eq_core
from .login_startup import APP_ID, LOGIN_STARTUP_ARGUMENT

if TYPE_CHECKING:
    from .application_bus import ApplicationBusService


logger = logging.getLogger(__name__)

WM_HOTKEY = 0x0312
# Windows shows at most 127 characters of a tray tooltip.
TRAY_TOOLTIP_LIMIT = 127


def _windows_user_sid() -> str:
    """Return the account SID of this process, which no environment variable can change."""

    return mic_eq_core.windows_user_sid()


def _user_scope() -> str:
    """Name part that keeps one account's session lock and activation pipe apart from another's."""

    if os.name == "nt":
        try:
            return _windows_user_sid()
        except OSError:
            logger.warning("Could not read the account SID; scoping by user name", exc_info=True)
    # getuser() trusts LOGNAME and USER, which any process can set.
    try:
        return getpass.getuser().encode("utf-8").hex()
    except Exception:
        return "default"


_USER_SCOPE = _user_scope()
SINGLE_INSTANCE_SERVER = f"AudioForge.SingleInstance.v1.{_USER_SCOPE}"
UI_WINDOW_SERVER = f"AudioForge.UiWindow.v1.{_USER_SCOPE}"
# A launch with one of these arguments controls the running host and exits.
MUTE_ARGUMENT = "--mute"
MUTE_COMMAND = "mute"
UNMUTE_ARGUMENT = "--unmute"
UNMUTE_COMMAND = "unmute"
TOGGLE_MUTE_ARGUMENT = "--toggle-mute"
TOGGLE_MUTE_COMMAND = "toggle-mute"
TOGGLE_AEC_ARGUMENT = "--toggle-aec"
TOGGLE_AEC_COMMAND = "toggle-aec"
PRESET_ARGUMENT = "--preset"
SET_PRESET_COMMAND = "set-preset"
APPLY_PRESET_ARGUMENT = "--apply-preset"
STATUS_JSON_ARGUMENT = "--status-json"
STATUS_COMMAND = "status"
QUIT_COMMAND = "quit"
SHOW_COMMAND = "show"
TRAY_HOST_ARGUMENT = "--tray-host"
UI_WINDOW_ARGUMENT = "--ui-window"
MAX_IPC_COMMAND_BYTES = 4096
MAX_IPC_RESPONSE_BYTES = 16384


def ui_window_pipe_name() -> str:
    """Return the per-user IPC endpoint name used by ``--ui-window``."""
    return UI_WINDOW_SERVER


def ui_window_lock_name() -> str:
    """Return the per-user lock file name paired with ``ui_window_pipe_name()``."""
    return f"AudioForge.UiWindow.{_USER_SCOPE}.lock"


@dataclass(frozen=True, slots=True)
class CliCommand:
    """Parsed command-line options for AudioForge startup and IPC control."""

    control_command: str | None = None
    control_payload: dict[str, Any] = field(default_factory=dict)
    login_startup: bool = False
    tray_host: bool = False
    ui_window: bool = False
    apply_preset: str | None = None
    toggle_mute_shortcut: bool = False


def parse_cli_args(argv: Sequence[str]) -> CliCommand:
    """Parse startup flags, ``--apply-preset``, and headless control commands.

    ``--apply-preset <name>`` configures the initial preset when opening the
    UI window and is deliberately NOT treated as a headless control command.
    """
    login_startup = False
    tray_host = False
    ui_window = False
    apply_preset: str | None = None
    toggle_mute_shortcut = False

    count = len(argv)
    index = 0
    while index < count:
        arg = argv[index]
        if arg == "--":
            break
        if arg == LOGIN_STARTUP_ARGUMENT:
            login_startup = True
        elif arg == TRAY_HOST_ARGUMENT:
            tray_host = True
        elif arg == UI_WINDOW_ARGUMENT:
            ui_window = True
        elif arg == TOGGLE_MUTE_ARGUMENT:
            toggle_mute_shortcut = True
        elif arg == APPLY_PRESET_ARGUMENT:
            if index + 1 < count:
                candidate = argv[index + 1].strip()
                if candidate and not candidate.startswith("--"):
                    apply_preset = candidate
                    index += 1
        elif arg.startswith(f"{APPLY_PRESET_ARGUMENT}="):
            candidate = arg[len(APPLY_PRESET_ARGUMENT) + 1 :].strip()
            apply_preset = candidate or None
        index += 1

    control = parse_cli_control_command(argv)
    control_command: str | None = None
    control_payload: dict[str, Any] = {}
    if control is not None:
        control_command, raw_payload = control
        control_payload = dict(raw_payload)

    return CliCommand(
        control_command=control_command,
        control_payload=control_payload,
        login_startup=login_startup,
        tray_host=tray_host,
        ui_window=ui_window,
        apply_preset=apply_preset,
        toggle_mute_shortcut=toggle_mute_shortcut,
    )


def parse_cli_control_command(argv: Sequence[str]) -> tuple[str, dict[str, Any]] | None:
    """Return ``(command, payload)`` for a headless CLI control flag, or ``None``.

    Recognizes ``--mute``, ``--unmute``, ``--toggle-mute``, ``--toggle-aec``,
    ``--preset <name>`` / ``--preset=<name>``, and ``--status-json``.
    """

    count = len(argv)
    index = 0
    while index < count:
        arg = argv[index]
        if arg == "--":
            break
        if arg == MUTE_ARGUMENT:
            return MUTE_COMMAND, {}
        if arg == UNMUTE_ARGUMENT:
            return UNMUTE_COMMAND, {}
        if arg == TOGGLE_MUTE_ARGUMENT:
            return TOGGLE_MUTE_COMMAND, {}
        if arg == TOGGLE_AEC_ARGUMENT:
            return TOGGLE_AEC_COMMAND, {}
        if arg == STATUS_JSON_ARGUMENT:
            return STATUS_COMMAND, {}
        if arg == PRESET_ARGUMENT:
            name = argv[index + 1].strip() if index + 1 < count else ""
            if name.startswith("--"):
                name = ""
            return SET_PRESET_COMMAND, {"preset": name}
        if arg.startswith(f"{PRESET_ARGUMENT}="):
            name = arg[len(PRESET_ARGUMENT) + 1 :].strip()
            return SET_PRESET_COMMAND, {"preset": name}
        index += 1
    return None
# Set in the environment of a copy started after the renderer failed.
RENDERER_RELAUNCH_ENV = "AUDIOFORGE_RENDERER_RELAUNCH"
MOD_ALT = 0x0001
MOD_CONTROL = 0x0002
MOD_SHIFT = 0x0004
MOD_WIN = 0x0008
MOD_NOREPEAT = 0x4000
# How often a held Win32 shortcut is checked for its release; RegisterHotKey reports only the press.
HOLD_POLL_MS = 40
# The names a captured key gets, in the form parse_global_hotkey reads.
_QT_KEY_NAMES = {
    Qt.Key.Key_Backspace: "Backspace",
    Qt.Key.Key_Tab: "Tab",
    Qt.Key.Key_Backtab: "Tab",  # Shift+Tab arrives as Backtab
    Qt.Key.Key_Return: "Enter",
    Qt.Key.Key_Enter: "Enter",
    Qt.Key.Key_Escape: "Esc",
    Qt.Key.Key_Space: "Space",
    Qt.Key.Key_Delete: "Delete",
    Qt.Key.Key_Insert: "Insert",
    Qt.Key.Key_Home: "Home",
    Qt.Key.Key_End: "End",
    Qt.Key.Key_PageUp: "PageUp",
    Qt.Key.Key_PageDown: "PageDown",
    Qt.Key.Key_Up: "Up",
    Qt.Key.Key_Down: "Down",
    Qt.Key.Key_Left: "Left",
    Qt.Key.Key_Right: "Right",
}
_QT_MODIFIER_KEYS = frozenset({
    Qt.Key.Key_Shift, Qt.Key.Key_Control, Qt.Key.Key_Alt, Qt.Key.Key_AltGr, Qt.Key.Key_Meta,
    Qt.Key.Key_Super_L, Qt.Key.Key_Super_R,
})
_QT_MODIFIER_NAMES = (
    (Qt.KeyboardModifier.ControlModifier, "Ctrl"),
    (Qt.KeyboardModifier.AltModifier, "Alt"),
    (Qt.KeyboardModifier.ShiftModifier, "Shift"),
    (Qt.KeyboardModifier.MetaModifier, "Win"),
)


def parse_global_hotkey(shortcut: str) -> tuple[int, int]:
    """Parse a compact ``Ctrl+Alt+M`` shortcut into Win32 constants."""

    return mic_eq_core.parse_global_hotkey(str(shortcut))


def shortcut_from_key(key: int, modifiers: int) -> str | None:
    """Name the shortcut a captured key press makes, as ``Ctrl+Alt+M``.

    None while only modifiers are down. A key the global shortcut cannot use, a key
    with no modifier, or Shift alone on a typing key (it would take that key from
    every other app) raises ValueError with the reason to show.
    """

    if key in _QT_MODIFIER_KEYS:
        return None
    if Qt.Key.Key_A <= key <= Qt.Key.Key_Z or Qt.Key.Key_0 <= key <= Qt.Key.Key_9:
        name = chr(key)
    elif Qt.Key.Key_F1 <= key <= Qt.Key.Key_F24:
        name = f"F{key - Qt.Key.Key_F1 + 1}"
    elif key in _QT_KEY_NAMES:
        name = _QT_KEY_NAMES[Qt.Key(key)]
    else:
        raise ValueError("Use a letter, a digit, F1 to F24, or a named key such as Space or Home")
    held = [label for flag, label in _QT_MODIFIER_NAMES if modifiers & flag.value]
    if not held:
        raise ValueError("Hold Ctrl, Alt, Shift or Win with the key")
    if held == ["Shift"] and (len(name) == 1 or name == "Space"):
        raise ValueError("Shift alone would take that key from typing; add Ctrl, Alt or Win")
    shortcut = "+".join([*held, name])
    parse_global_hotkey(shortcut)
    return shortcut


def _register_hotkey(hotkey_id: int, modifiers: int, virtual_key: int) -> None:
    mic_eq_core.register_win32_hotkey(hotkey_id, modifiers, virtual_key)


def _unregister_hotkey(hotkey_id: int) -> bool:
    return mic_eq_core.unregister_win32_hotkey(hotkey_id)


def _key_down(virtual_key: int) -> bool:
    """Whether a key is down now, whichever window has focus."""

    # The high bit; it reads up while another desktop, such as the lock screen, has the input.
    return mic_eq_core.win32_key_down(virtual_key)


def toggle_mute_command() -> str:
    """The command line a desktop key binding runs to mute or unmute AudioForge."""

    from .login_startup import launch_executable

    if getattr(sys, "frozen", False):
        return shlex.join([str(launch_executable()), TOGGLE_MUTE_ARGUMENT])
    return shlex.join([sys.executable, "-m", "mic_eq", TOGGLE_MUTE_ARGUMENT])


class _WindowsHotkeyFilter(QAbstractNativeEventFilter):
    """Forward WM_HOTKEY messages without adding a native message loop."""

    def __init__(self, hotkey_id: int, callback: Callable[[], None]) -> None:
        super().__init__()
        self.hotkey_id = hotkey_id
        self.callback = callback

    def nativeEventFilter(self, event_type, message):  # noqa: N802 - Qt API
        if event_type not in (b"windows_generic_MSG", b"windows_dispatcher_MSG"):
            return False, 0
        try:
            msg_id, w_param, _l_param = mic_eq_core.read_win32_msg(int(message))
            if msg_id == WM_HOTKEY and w_param == self.hotkey_id:
                self.callback()
                return True, 0
        except Exception:
            logger.exception("Global mute hotkey callback failed")
        return False, 0


class _PortalBridge(QObject):
    """Carry the portal worker's callbacks to the Qt thread that created it."""

    activated = Signal()
    deactivated = Signal()
    failed = Signal(str)
    availability = Signal(str)


def _manual_binding_hint() -> str:
    return (
        "bind the command `" + toggle_mute_command()
        + "` to a key in your desktop's keyboard settings"
    )


class GlobalMuteHotkey:
    """Register one process-owned global hotkey.

    On Linux the desktop's GlobalShortcuts portal owns the key and may ask the
    user to confirm it. ``register()`` only starts a worker, so a bind can still
    fail after it succeeds: ``on_failure`` then receives the error on the Qt
    thread when the desktop refuses the key. When the portal is absent, slow or
    gone, ``on_availability`` receives the reason (and how to bind the key by
    hand), then "" once the key is bound; the worker waits for a portal that left.

    With ``on_release`` the key is held: ``callback`` runs on the press and
    ``on_release`` once the key comes up, or when the key stops being held for any
    other reason (unregistered, the portal lost), so a hold never outlives the key.
    Win32 reports only the press, so a timer reads the key's state until it is up;
    the portal sends its own ``Deactivated``, and a press while held ends the hold.
    """

    _next_id = 0xAF01

    def __init__(
        self,
        shortcut: str,
        callback: Callable[[], None],
        on_failure: Callable[[str], None] | None = None,
        on_availability: Callable[[str], None] | None = None,
        on_release: Callable[[], None] | None = None,
    ) -> None:
        self.shortcut = str(shortcut)
        self.callback = callback
        self.on_failure = on_failure
        self.on_availability = on_availability
        self.on_release = on_release
        self._hotkey_id: int | None = None
        self._virtual_key = 0
        self._event_filter: _WindowsHotkeyFilter | None = None
        self._portal = None
        self._bridge: _PortalBridge | None = None
        self._held = False
        self._release_poll: QTimer | None = None

    @property
    def held(self) -> bool:
        return self._held

    @property
    def polling(self) -> bool:
        """Whether the Win32 release check is running."""
        return self._release_poll is not None and self._release_poll.isActive()

    @property
    def registered(self) -> bool:
        return self._hotkey_id is not None or self._portal is not None

    def register(self) -> tuple[bool, str | None]:
        """Register the shortcut and return ``(success, error)``."""

        if self.registered:
            return True, None
        if os.name != "nt":
            return self._register_portal()
        try:
            modifiers, virtual_key = parse_global_hotkey(self.shortcut)
        except ValueError as error:
            return False, str(error)
        app = QCoreApplication.instance()
        if app is None:
            return False, "Qt application is not running"

        hotkey_id = self._allocate_id()
        try:
            _register_hotkey(hotkey_id, modifiers | MOD_NOREPEAT, virtual_key)
        except OSError as error:
            return False, str(error)

        event_filter = _WindowsHotkeyFilter(hotkey_id, self._pressed)
        app.installNativeEventFilter(event_filter)
        self._hotkey_id = hotkey_id
        self._virtual_key = virtual_key
        self._event_filter = event_filter
        return True, None

    def _pressed(self) -> None:
        if self._held:
            # The Win32 poll ends a hold itself. A desktop that never sends Deactivated
            # would leave the output muted, so the next portal press lets go instead.
            if self._portal is not None:
                self._released()
            return
        self.callback()
        if self.on_release is None:
            return
        self._held = True
        if self._portal is not None:
            return  # the portal says when the key comes up
        if self._release_poll is None:
            self._release_poll = QTimer()
            self._release_poll.setInterval(HOLD_POLL_MS)
            self._release_poll.timeout.connect(self._poll_release)
        self._release_poll.start()

    def _poll_release(self) -> None:
        if not _key_down(self._virtual_key):
            self._released()

    def _released(self) -> None:
        if self._release_poll is not None:
            self._release_poll.stop()
        if not self._held:
            return
        self._held = False
        if self.on_release is not None:
            self.on_release()

    def _register_portal(self) -> tuple[bool, str | None]:
        if not sys.platform.startswith("linux"):
            return False, _manual_binding_hint()
        from . import global_shortcuts_portal as portal

        try:
            trigger = portal.portal_trigger(self.shortcut)
        except ValueError as error:
            return False, str(error)
        bridge = _PortalBridge()
        bridge.activated.connect(self._pressed)
        bridge.deactivated.connect(self._released)
        bridge.failed.connect(self._portal_failed)
        bridge.availability.connect(self._portal_availability)
        session = portal.GlobalShortcutsSession(
            APP_ID, trigger, "Hold to Mute Output" if self.on_release is not None else "Toggle Output Mute",
            bridge.activated.emit, bridge.failed.emit, bridge.availability.emit,
            on_deactivated=bridge.deactivated.emit,
        )
        # The worker opens the bus and asks the portal, off this thread.
        session.start()
        self._portal = session
        self._bridge = bridge
        return True, None

    def _portal_failed(self, error: str) -> None:
        self.unregister()
        if self.on_failure is not None:
            self.on_failure(error)

    def _portal_availability(self, reason: str) -> None:
        if reason:
            self._released()  # a portal that left sends no Deactivated
        if self.on_availability is not None:
            self.on_availability(f"{reason}; {_manual_binding_hint()}" if reason else "")

    def unregister(self) -> None:
        """Release the native registration and Qt event filter, and let go of a held key."""

        self._released()
        if self._portal is not None:
            session, self._portal, self._bridge = self._portal, None, None
            session.close()
            return
        hotkey_id = self._hotkey_id
        if hotkey_id is None:
            return
        app = QCoreApplication.instance()
        if app is not None and self._event_filter is not None:
            app.removeNativeEventFilter(self._event_filter)
        try:
            if os.name == "nt":
                _unregister_hotkey(hotkey_id)
        finally:
            self._hotkey_id = None
            self._event_filter = None

    @classmethod
    def _allocate_id(cls) -> int:
        hotkey_id = cls._next_id
        cls._next_id += 1
        if cls._next_id > 0xBFFF:
            cls._next_id = 0xAF01
        return hotkey_id


class MuteHotkeyField(QObject):
    """The Settings row that records the mute shortcut from the next keys pressed.

    ``on_capture(True)`` runs when recording starts, so the current shortcut can let
    go of its key and be pressed again; ``on_capture(False)`` when Esc or a focus
    change cancels it. A combination ends the recording through ``on_chosen``, which
    answers "" when the shortcut now works and the error to show otherwise.
    """

    changed = Signal()

    def __init__(
        self,
        parent: QObject | None,
        shortcut: str,
        *,
        on_capture: Callable[[bool], None],
        on_chosen: Callable[[str], str],
    ) -> None:
        super().__init__(parent)
        self._shortcut = shortcut
        self._on_capture = on_capture
        self._on_chosen = on_chosen
        self._capturing = False
        self._error = ""
        self._note = ""

    def _text(self) -> str:
        return f"Mute shortcut: {self._shortcut}"

    def _tip(self) -> str:
        tip = "Press to record a new key combination for the global mute shortcut; Esc cancels."
        return f"{tip} {self._note}" if self._note else tip

    text = Property(str, _text, notify=changed)
    shortcut = Property(str, lambda self: self._shortcut, notify=changed)
    capturing = Property(bool, lambda self: self._capturing, notify=changed)
    error = Property(str, lambda self: self._error, notify=changed)
    toolTip = Property(str, _tip, notify=changed)
    enabled = Property(bool, lambda self: True, constant=True)
    shown = Property(bool, lambda self: True, constant=True)

    def set_shortcut(self, shortcut: str) -> None:
        self._shortcut = shortcut
        self.changed.emit()

    def set_error(self, error: str) -> None:
        self._error = error
        self.changed.emit()

    def set_note(self, note: str) -> None:
        """A line of help after the usual one, such as what the desktop's fallback cannot do."""
        self._note = note
        self.changed.emit()

    @Slot()
    def begin(self) -> None:
        if self._capturing:
            return
        self._capturing = True
        self._error = ""
        self._on_capture(True)
        self.changed.emit()

    @Slot()
    def cancel(self) -> None:
        if not self._capturing:
            return
        self._capturing = False
        self._on_capture(False)
        self.changed.emit()

    @Slot(int, int, result=bool)
    def submit(self, key: int, modifiers: int) -> bool:
        """Take a key press while recording; True once it ended the recording."""
        if not self._capturing:
            return False
        try:
            shortcut = shortcut_from_key(key, modifiers)
        except ValueError as error:
            # Still recording, so the next combination can be tried at once.
            self._error = str(error)
            self.changed.emit()
            return False
        if shortcut is None:
            return False
        self._capturing = False
        self._error = self._on_chosen(shortcut)
        self.changed.emit()
        return True


def build_tray_tooltip(
    *,
    processing: bool,
    muted: bool,
    health: str,
    route: tuple[str, str] | None = None,
) -> str:
    """Build the short state summary shown by the tray icon.

    The state comes first. The route is last and its device names are shortened
    (or it is left out) so that the whole text fits the tray tooltip.
    """

    state = "Running" if processing else "Stopped"
    if muted:
        state += " / Muted"
    parts = [f"AudioForge: {state}", f"Health: {str(health).strip() or 'unknown'}"]
    summary = " | ".join(parts)
    if route:
        source, destination = (str(name).strip() for name in route)
        room = TRAY_TOOLTIP_LIMIT - len(summary) - len(" |  -> ")
        half = room // 2
        if len(source) <= half:
            destination = _shorten(destination, room - len(source))
        elif len(destination) <= half:
            source = _shorten(source, room - len(destination))
        else:
            source, destination = _shorten(source, half), _shorten(destination, room - half)
        if room >= 8:
            summary += f" | {source} -> {destination}"
    return summary[:TRAY_TOOLTIP_LIMIT]


def _shorten(text: str, room: int) -> str:
    return text if len(text) <= room else text[: max(room - 3, 0)] + "..."


def show_in_state(window: QWindow, state: Qt.WindowState) -> None:
    """Show ``window`` in ``state``; ``QWindow.show()`` alone resets it to normal."""

    if state & Qt.WindowState.WindowMinimized:
        window.showMinimized()
    elif state & Qt.WindowState.WindowMaximized:
        window.showMaximized()
    elif state & Qt.WindowState.WindowFullScreen:
        window.showFullScreen()
    else:
        window.showNormal()


def activate_window(window: QWindow) -> None:
    """Show and focus a hidden/minimized Qt window after a second launch."""

    # Only un-minimize; showNormal() would also shrink a maximized window.
    state = window.windowStates() & ~Qt.WindowState.WindowMinimized
    window.setWindowStates(state)
    show_in_state(window, state)
    window.raise_()
    window.requestActivate()


def _private_directory() -> Path | None:
    """Where the lock and the activation socket live; None on Windows, which names its own.

    A name in the shared temp directory can be taken by another user before this one
    starts, and a different $TMPDIR splits one account's launches in two. The login
    session makes $XDG_RUNTIME_DIR for this account alone; without it a directory
    under the home directory stands in.
    """

    if sys.platform == "win32":
        return None
    runtime = os.environ.get("XDG_RUNTIME_DIR", "")
    return Path(runtime) if os.path.isabs(runtime) else Path.home() / ".cache" / "AudioForge"


def _require_private(directory: Path) -> None:
    """Create ``directory`` if missing; refuse one that another account owns or can write."""

    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    info = directory.stat()
    # The platform test is for the type checker on Windows, where no such directory is used.
    if sys.platform != "win32" and (info.st_uid != os.getuid() or info.st_mode & 0o022):
        raise PermissionError(f"{directory} is not private to this account")


class SingleInstanceCoordinator:
    """Own one process lock and forward later launches to its Qt window.

    ``QLockFile`` supplies stale-lock handling across supported platforms.  The
    local server is only the activation channel; failure to contact an existing
    owner fails closed instead of starting a second audio session. Off Windows both
    live in a directory only this account can write (``_private_directory``), and
    ``--toggle-mute`` reaches the same endpoint through the same constructor.
    """

    ACQUIRED = "acquired"
    FORWARDED = "forwarded"
    ALREADY_RUNNING = "already_running"
    FAILED = "failed"

    def __init__(
        self,
        *,
        server_name: str | None = None,
        lock_path: Path | None = None,
        lock_name: str | None = None,
    ) -> None:
        self.server_name = str(
            SINGLE_INSTANCE_SERVER if server_name is None else server_name
        )
        self._directory = _private_directory()
        if self._directory is not None:
            # A name given as an absolute path stays where it is. The directory already
            # belongs to this account, and a Unix socket path can't pass about 107 bytes,
            # so a long user name must not count against it twice.
            self.server_name = str(self._directory / self.server_name.replace(f".{_USER_SCOPE}", ""))
        effective_lock_name = (
            str(lock_name) if lock_name else f"AudioForge.SingleInstance.{_USER_SCOPE}.lock"
        )
        self._lock_path = lock_path or (
            (self._directory or Path(tempfile.gettempdir())) / effective_lock_name
        )
        self._server = QLocalServer()
        self._server.setSocketOptions(QLocalServer.SocketOption.UserAccessOption)
        self._server.newConnection.connect(self._on_new_connection)
        self._server_owned = False
        self._lock_file: QLockFile | None = None
        self._activation_callback: Callable[[], None] | None = None
        self._command_callbacks: dict[str, Callable[[], None]] = {}
        self._json_command_callbacks: dict[
            str, Callable[[dict[str, Any]], dict[str, Any] | None]
        ] = {}
        self._pending_activation = False
        self.last_error: str | None = None
        self._closed = False

    def acquire(self, *, activate_existing: bool = True) -> str:
        """Acquire this instance or forward activation to the current owner."""

        if self._directory is not None:
            try:
                _require_private(self._directory)
            except OSError as error:
                self.last_error = f"could not use {self._directory}: {error}"
                return self.FAILED
        lock_file = QLockFile(str(self._lock_path))
        lock_file.setStaleLockTime(0)
        if not lock_file.tryLock(0):
            if not activate_existing:
                if lock_file.error() == QLockFile.LockError.LockFailedError:
                    return self.ALREADY_RUNNING
                self.last_error = f"could not acquire the session lock: {lock_file.error().name}"
                return self.FAILED
            return self.FORWARDED if self._request_activation() else self.FAILED
        self._lock_file = lock_file

        if self._listen_for_activation():
            self._closed = False  # a closed coordinator can take the guard again
            return self.ACQUIRED
        if activate_existing and self._request_activation():
            lock_file = self._lock_file
            self._lock_file = None
            if lock_file is not None and lock_file.isLocked():
                lock_file.unlock()
            return self.FORWARDED
        lock_file = self._lock_file
        self._lock_file = None
        if lock_file is not None and lock_file.isLocked():
            lock_file.unlock()
        return self.FAILED

    def set_activation_callback(self, callback: Callable[[], None] | None) -> None:
        """Set the primary-window activation hook and flush queued launches."""

        self._activation_callback = callback
        if callback is not None and self._pending_activation:
            self._pending_activation = False
            QTimer.singleShot(0, callback)

    def set_command_callback(self, command: str, callback: Callable[[], None]) -> None:
        """Run ``callback`` when a later launch sends ``command`` (see ``send_command``)."""

        self._command_callbacks[command] = callback

    def set_json_command_callback(
        self,
        command: str,
        callback: Callable[[dict[str, Any]], dict[str, Any] | None],
    ) -> None:
        """Handle a structured JSON command and optionally return a JSON reply dict."""

        self._json_command_callbacks[command] = callback

    def send_json_command(
        self,
        payload: Mapping[str, Any],
        timeout_ms: int = 1500,
    ) -> dict[str, Any] | None:
        """Send a newline-terminated JSON command and wait for a JSON reply line."""

        effective_timeout_ms = max(100, int(timeout_ms))
        connect_timeout_ms = min(500, effective_timeout_ms)
        socket = QLocalSocket()
        socket.connectToServer(self.server_name)
        if not socket.waitForConnected(connect_timeout_ms):
            socket.abort()
            socket.close()
            self.last_error = "AudioForge is not running"
            return None

        try:
            wire = json.dumps(dict(payload), separators=(",", ":")).encode("utf-8") + b"\n"
            written = socket.write(wire)
            deadline = time.monotonic() + (effective_timeout_ms / 1000.0)
            while socket.bytesToWrite() > 0 and time.monotonic() < deadline:
                socket.waitForBytesWritten(50)
            if written != len(wire) or socket.bytesToWrite() > 0:
                self.last_error = "the running AudioForge did not accept the command"
                return None

            response = bytearray()
            while b"\n" not in response and len(response) < MAX_IPC_RESPONSE_BYTES:
                remaining_ms = int((deadline - time.monotonic()) * 1000.0)
                if remaining_ms <= 0:
                    break
                if socket.bytesAvailable() > 0:
                    response.extend(bytes(socket.readAll().data()))
                    continue
                if not socket.waitForReadyRead(min(remaining_ms, 100)):
                    if socket.bytesAvailable() > 0:
                        response.extend(bytes(socket.readAll().data()))
                        continue
                    if socket.state() == QLocalSocket.LocalSocketState.UnconnectedState:
                        break
            if not response:
                self.last_error = "the running AudioForge did not respond"
                return None
            first_line = bytes(response).split(b"\n", 1)[0].decode("utf-8", "replace").strip()
            decoded = json.loads(first_line)
            if not isinstance(decoded, dict):
                self.last_error = "the running AudioForge returned an invalid response"
                return None
            return decoded
        except (OSError, TypeError, ValueError) as error:
            self.last_error = f"failed to exchange command with AudioForge: {error}"
            return None
        finally:
            if socket.state() != QLocalSocket.LocalSocketState.UnconnectedState:
                socket.disconnectFromServer()
                if socket.state() != QLocalSocket.LocalSocketState.UnconnectedState:
                    socket.waitForDisconnected(200)
            socket.close()

    def send_command(self, command: str) -> bool:
        """Hand ``command`` to the running instance; False if none answered.

        Only the owner of the session runs it, so a command line such as
        ``--toggle-mute`` never starts a second audio session.
        """

        socket = QLocalSocket()
        socket.connectToServer(self.server_name)
        if not socket.waitForConnected(500):
            socket.abort()
            self.last_error = "AudioForge is not running"
            return False
        payload = command.encode("ascii") + b"\n"
        written = socket.write(payload)
        # The caller exits next, so wait until nothing is left to write. On Windows
        # waitForBytesWritten can return before the pipe write is done, so only the
        # remaining byte count decides.
        deadline = time.monotonic() + 2.0
        while socket.bytesToWrite() > 0 and time.monotonic() < deadline:
            socket.waitForBytesWritten(50)
        delivered = written == len(payload) and socket.bytesToWrite() == 0
        socket.disconnectFromServer()
        if socket.state() != QLocalSocket.LocalSocketState.UnconnectedState:
            socket.waitForDisconnected(200)
        socket.close()
        if not delivered:
            self.last_error = "the running AudioForge did not accept the command"
        return delivered

    def close(self) -> None:
        """Release the activation channel and process lock exactly once."""

        if self._closed:
            return
        self._closed = True
        if self._server_owned:
            self._server.close()
            QLocalServer.removeServer(self.server_name)
            self._server_owned = False
        lock_file = self._lock_file
        self._lock_file = None
        if lock_file is not None and lock_file.isLocked():
            lock_file.unlock()

    def _listen_for_activation(self) -> bool:
        if self._server.listen(self.server_name):
            self._server_owned = True
            return True

        # The process lock proves no live owner exists here.  A leftover Qt
        # endpoint can therefore be removed safely before retrying once.
        QLocalServer.removeServer(self.server_name)
        if self._server.listen(self.server_name):
            self._server_owned = True
            return True
        self.last_error = f"could not listen for activation: {self._server.errorString()}"
        return False

    def _request_activation(self) -> bool:
        socket = QLocalSocket()
        socket.connectToServer(self.server_name)
        if socket.waitForConnected(500):
            socket.disconnectFromServer()
            if socket.state() != QLocalSocket.LocalSocketState.UnconnectedState:
                socket.waitForDisconnected(200)
            socket.close()
            return True
        socket.abort()
        socket.close()
        self.last_error = (
            f"could not contact the existing AudioForge instance: "
            f"{self.server_name}"
        )
        return False

    def _on_new_connection(self) -> None:
        while self._server.hasPendingConnections():
            socket = self._server.nextPendingConnection()
            if socket is None:
                return
            # A launch that sends nothing asks for activation; one that sends a
            # line asks for that command. The client closes either way.
            received = bytearray()
            handled = [False]
            finished = [False]

            def cleanup_socket(socket=socket) -> None:
                try:
                    socket.readyRead.disconnect(read)
                except (RuntimeError, TypeError):
                    pass
                try:
                    socket.disconnected.disconnect(finish)
                except (RuntimeError, TypeError):
                    pass
                socket.close()
                socket.deleteLater()

            def read(socket=socket, received=received) -> None:
                received.extend(bytes(socket.readAll().data()))
                del received[MAX_IPC_COMMAND_BYTES:]
                if not handled[0] and b"\n" in received:
                    handled[0] = True
                    self._handle_ipc_line(bytes(received).split(b"\n", 1)[0], socket)

            def finish(socket=socket, received=received, finished=finished) -> None:
                if finished[0]:
                    return
                finished[0] = True
                if not handled[0]:
                    received.extend(bytes(socket.readAll().data()))
                    del received[MAX_IPC_COMMAND_BYTES:]
                    handled[0] = True
                    self._on_client_finished(bytes(received), socket=socket)
                cleanup_socket(socket)

            socket.readyRead.connect(read)
            socket.disconnected.connect(finish)
            if socket.bytesAvailable() > 0:
                read(socket)
            if socket.state() != QLocalSocket.LocalSocketState.ConnectedState:
                finish()

    def _write_json_reply(self, socket: QLocalSocket | None, reply: Mapping[str, Any]) -> None:
        if socket is None:
            return
        if socket.state() != QLocalSocket.LocalSocketState.ConnectedState:
            return
        try:
            wire = json.dumps(dict(reply), separators=(",", ":")).encode("utf-8") + b"\n"
            socket.write(wire)
            socket.flush()
            socket.disconnectFromServer()
        except (OSError, RuntimeError, TypeError, ValueError):
            logger.debug("Could not write IPC reply to client", exc_info=True)

    def _handle_ipc_line(self, raw_line: bytes, socket: QLocalSocket | None) -> None:
        text = raw_line.decode("utf-8", "replace").strip()
        if not text:
            self._dispatch_activation()
            return
        if text.startswith("{"):
            self._dispatch_json_command(text, socket)
            return
        if text.startswith(f"{SET_PRESET_COMMAND} "):
            preset_name = text[len(SET_PRESET_COMMAND) + 1 :].strip()
            self._dispatch_parsed_command(
                SET_PRESET_COMMAND,
                {"cmd": SET_PRESET_COMMAND, "preset": preset_name},
                socket,
                reply_json=False,
            )
            return
        self._dispatch_parsed_command(
            text,
            {"cmd": text},
            socket,
            reply_json=(text == STATUS_COMMAND),
        )

    def _dispatch_json_command(self, text: str, socket: QLocalSocket | None) -> None:
        try:
            payload = json.loads(text)
        except ValueError:
            logger.warning("Ignored malformed JSON command from another launch: %r", text)
            self._write_json_reply(socket, {"ok": False, "error": "invalid_json"})
            return
        if not isinstance(payload, dict):
            self._write_json_reply(socket, {"ok": False, "error": "invalid_json"})
            return
        raw_cmd = payload.get("cmd")
        command = raw_cmd.strip() if isinstance(raw_cmd, str) else ""
        if not command:
            self._write_json_reply(socket, {"ok": False, "error": "missing_command"})
            return
        if command == "activate":
            self._dispatch_activation()
            self._write_json_reply(socket, {"ok": True})
            return
        if command == SET_PRESET_COMMAND:
            preset_value = payload.get("preset")
            if not (isinstance(preset_value, str) and preset_value.strip()):
                name_value = payload.get("name")
                if isinstance(name_value, str) and name_value.strip():
                    payload = {**payload, "preset": name_value.strip()}
        self._dispatch_parsed_command(command, payload, socket, reply_json=True)

    def _dispatch_parsed_command(
        self,
        command: str,
        payload: dict[str, Any],
        socket: QLocalSocket | None,
        *,
        reply_json: bool,
    ) -> None:
        json_callback = self._json_command_callbacks.get(command)
        if json_callback is not None:
            try:
                result = json_callback(payload)
            except Exception as error:
                logger.exception("IPC command %r failed", command)
                if reply_json:
                    self._write_json_reply(socket, {"ok": False, "error": str(error)})
                return
            if reply_json:
                if isinstance(result, dict):
                    reply = dict(result)
                    reply.setdefault("ok", True)
                    self._write_json_reply(socket, reply)
                else:
                    self._write_json_reply(socket, {"ok": True})
            return

        callback = self._command_callbacks.get(command)
        if callback is None:
            logger.warning("Ignored unknown command from another launch: %r", command)
            if reply_json:
                self._write_json_reply(socket, {"ok": False, "error": "unknown_command"})
            return
        QTimer.singleShot(0, callback)
        if reply_json:
            self._write_json_reply(socket, {"ok": True})

    def _dispatch_activation(self) -> None:
        activation = self._activation_callback
        if activation is None:
            self._pending_activation = True
        else:
            QTimer.singleShot(0, activation)

    def _on_client_finished(
        self, received: bytes, *, socket: QLocalSocket | None = None
    ) -> None:
        first_line = received.split(b"\n", 1)[0]
        if first_line.strip():
            self._handle_ipc_line(first_line, socket)
            return
        self._dispatch_activation()


def send_ipc_command(command: str, *, server_name: str | None = None) -> bool:
    """Send a plain-text IPC command to the running instance or native tray."""
    try:
        client = SingleInstanceCoordinator(server_name=server_name)
        return client.send_command(command)
    except Exception:
        logger.debug("Could not send IPC command %r", command, exc_info=True)
        return False


def relaunch_with_software_rendering(
    instance: SingleInstanceCoordinator | None, bus: ApplicationBusService | None = None
) -> bool:
    """Start this app again with software rendering; False if it could not be started.

    The instance guard and the D-Bus name are released first, or the new copy would only
    activate this one or run without the name; if the copy cannot be started, both are
    taken back.
    """

    # PyInstaller's argv already starts with the executable; a source run needs Python's own flags.
    arguments = sys.argv if getattr(sys, "frozen", False) else sys.orig_argv
    command = [sys.executable, *(arg for arg in arguments[1:] if arg != LOGIN_STARTUP_ARGUMENT)]
    environment = {
        **os.environ,
        "QT_QUICK_BACKEND": "software",
        RENDERER_RELAUNCH_ENV: "1",
        # Without it a frozen copy takes itself for this one's child and reuses its bundle state.
        "PYINSTALLER_RESET_ENVIRONMENT": "1",
    }
    if instance is not None:
        instance.close()
    if bus is not None:
        bus.close()
    try:
        subprocess.Popen(command, env=environment)
    except Exception:  # any failure must end on the error screen, not a silent exit
        logger.exception("Could not start AudioForge with software rendering")
        if instance is not None:
            status = instance.acquire(activate_existing=False)
            if status != instance.ACQUIRED:
                logger.error("Could not take the single-instance guard back: %s", status)
        if bus is not None and not bus.start():
            logger.error("Could not take the D-Bus name back")
        return False
    return True


__all__ = [
    "APPLY_PRESET_ARGUMENT",
    "CliCommand",
    "GlobalMuteHotkey",
    "MUTE_ARGUMENT",
    "MUTE_COMMAND",
    "MuteHotkeyField",
    "PRESET_ARGUMENT",
    "QUIT_COMMAND",
    "SET_PRESET_COMMAND",
    "SHOW_COMMAND",
    "STATUS_COMMAND",
    "STATUS_JSON_ARGUMENT",
    "SingleInstanceCoordinator",
    "TOGGLE_AEC_ARGUMENT",
    "TOGGLE_AEC_COMMAND",
    "TOGGLE_MUTE_ARGUMENT",
    "TOGGLE_MUTE_COMMAND",
    "TRAY_HOST_ARGUMENT",
    "UI_WINDOW_ARGUMENT",
    "UI_WINDOW_SERVER",
    "UNMUTE_ARGUMENT",
    "UNMUTE_COMMAND",
    "activate_window",
    "build_tray_tooltip",
    "parse_cli_args",
    "parse_cli_control_command",
    "parse_global_hotkey",
    "relaunch_with_software_rendering",
    "send_ipc_command",
    "shortcut_from_key",
    "ui_window_lock_name",
    "ui_window_pipe_name",
]
