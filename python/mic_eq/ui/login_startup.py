"""Explicit, per-user login registration; the shortcut is the sole authority.

Windows may disable a configured shortcut. Never infer its effective state or
rewrite it during launch/upgrade: that could undo the user's Windows preference.
On Linux the registration is an XDG autostart entry, held to the same rules.
This module has no Qt or audio construction, including during MSI removal.
"""

from __future__ import annotations

import os
from pathlib import Path
import stat
import sys
import tempfile
from typing import Literal

from .. import mic_eq_core
from ..config_parts.shared import publish_exclusive


LOGIN_STARTUP_ARGUMENT = "--login-startup"
_DESCRIPTION = "AudioForge login startup"
RegistrationState = Literal["absent", "configured", "other", "unreadable"]
APP_ID = "io.github.FueledByRedBull.AudioForge"


def launch_executable() -> Path:
    """The file a login entry should start: the AppImage itself, not its mount.

    $APPIMAGE is inherited by every child, so it names this program only when this
    interpreter runs from the mount ($APPDIR) of that image.
    """
    appimage = os.environ.get("APPIMAGE", "")
    appdir = os.environ.get("APPDIR", "")
    if (
        sys.platform != "win32"
        and os.path.isabs(appimage)
        and os.path.isabs(appdir)
        and Path(sys.executable).resolve().is_relative_to(Path(appdir).resolve())
    ):
        return Path(appimage)
    return Path(sys.executable)


def startup_shortcut_path() -> Path:
    if sys.platform != "win32":
        return _autostart_dir() / f"{APP_ID}.desktop"
    return Path(mic_eq_core.windows_startup_dir()) / "AudioForge Login.lnk"


def _read_shell_link(path: Path) -> tuple[str, str, str]:
    return mic_eq_core.read_windows_shortcut(str(path))


def _write_shell_link(
    path: Path,
    target: str,
    arguments: str,
    description: str,
    working_directory: str,
) -> None:
    mic_eq_core.write_windows_shortcut(str(path), target, arguments, description, working_directory)


def registration_state(executable: Path) -> RegistrationState:
    """Inspect our stable filename without resolving targets or changing Windows state."""
    if sys.platform != "win32":
        return _autostart_state(executable)
    try:
        path = startup_shortcut_path()
        try:
            info = path.lstat()
        except FileNotFoundError:
            return "absent"
        if not stat.S_ISREG(info.st_mode) or (
            getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
        ):
            return "unreadable"
        target, arguments, description = _read_shell_link(path)
        matches = (
            Path(target).is_absolute()
            and os.path.normcase(os.path.normpath(target))
            == os.path.normcase(str(executable.absolute()))
            and arguments == LOGIN_STARTUP_ARGUMENT
            and description == _DESCRIPTION
        )
        return "configured" if matches else "other"
    except Exception:
        return "unreadable"


def set_login_startup(executable: Path, enabled: bool) -> bool:
    """Change only an explicitly requested registration for this executable.

    Returns whether the shortcut changed. An unrecognized or reassigned link is
    never removed; an unreadable link is never repaired. No Windows approval
    registry entries are inspected or modified.
    """
    executable = executable.absolute()
    state = registration_state(executable)
    if state == "unreadable":
        raise RuntimeError("Could not read the login shortcut; it was left unchanged.")
    if not enabled:
        if state != "configured":
            return False
        startup_shortcut_path().unlink()
        return True
    if state == "configured":
        return False
    if state == "other":
        raise RuntimeError("The login shortcut belongs to another copy or is unrecognized.")
    if not executable.is_file():
        raise RuntimeError("The AudioForge executable is unavailable.")

    if sys.platform != "win32":
        _write_autostart_entry(executable)
        return True

    path = startup_shortcut_path()
    _write_shell_link(
        path,
        str(executable),
        LOGIN_STARTUP_ARGUMENT,
        _DESCRIPTION,
        str(executable.parent),
    )
    return True


def _autostart_dir() -> Path:
    return Path(mic_eq_core.autostart_dir())


def _desktop_exec_argument(value: str) -> str:
    """Quote one Exec argument as the Desktop Entry spec requires."""
    return mic_eq_core.desktop_exec_argument(value)


def _autostart_exec(executable: Path) -> str:
    return f"{_desktop_exec_argument(str(executable))} {LOGIN_STARTUP_ARGUMENT}"


def _autostart_entry(executable: Path) -> str:
    return (
        "[Desktop Entry]\n"
        "Type=Application\n"
        "Name=AudioForge\n"
        f"Comment={_DESCRIPTION}\n"
        f"Exec={_autostart_exec(executable)}\n"
        f"Icon={APP_ID}\n"
        "Terminal=false\n"
        "X-GNOME-Autostart-enabled=true\n"
    )


def _autostart_state(executable: Path) -> RegistrationState:
    path = startup_shortcut_path()
    try:
        info = path.lstat()
    except FileNotFoundError:
        return "absent"
    except OSError:
        return "unreadable"
    if not stat.S_ISREG(info.st_mode):
        return "unreadable"
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeError):
        return "unreadable"
    keys = mic_eq_core.parse_desktop_entry_keys(text)
    matches = (
        keys.get("Exec") == _autostart_exec(executable.absolute())
        and keys.get("Comment") == _DESCRIPTION
    )
    return "configured" if matches else "other"


def _write_autostart_entry(executable: Path) -> None:
    path = startup_shortcut_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(suffix=".desktop", dir=path.parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as output:
            output.write(_autostart_entry(executable))
        # Refuses a name another process created first; a plain rename would replace it.
        publish_exclusive(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
