"""Login registration tests never access the host's Startup folder."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import pytest

from mic_eq.ui import login_startup

# These drive the Windows shell-link backend; test_login_startup_linux.py covers XDG autostart.
pytestmark = pytest.mark.skipif(sys.platform != "win32", reason="Windows shell-link backend")


@pytest.fixture
def registration(tmp_path, monkeypatch):
    folder = tmp_path / "Startup folder"
    folder.mkdir()
    path = folder / "AudioForge Login.lnk"
    monkeypatch.setattr(login_startup, "startup_shortcut_path", lambda: path)
    executable = tmp_path / "Portable app" / "AudioForge.exe"
    executable.parent.mkdir()
    executable.touch()
    return executable, path


def test_registration_is_default_off_and_reading_never_creates_it(registration):
    executable, path = registration
    assert login_startup.registration_state(executable) == "absent"
    assert not path.exists()


def test_explicit_registration_is_idempotent_and_separates_path_from_arguments(registration):
    executable, path = registration
    assert login_startup.set_login_startup(executable, True)
    contents = path.read_bytes()
    stamp = path.stat().st_mtime_ns
    target, arguments, description = login_startup._read_shell_link(path)
    assert target == str(executable)
    assert arguments == "--login-startup"
    assert description == "AudioForge login startup"
    assert login_startup.registration_state(executable) == "configured"
    assert not login_startup.set_login_startup(executable, True)
    assert path.read_bytes() == contents
    assert path.stat().st_mtime_ns == stamp  # Do not undo Windows disablement by rewriting.
    assert login_startup.set_login_startup(executable, False)
    assert not path.exists()


@pytest.mark.parametrize("changed_field", ["target", "arguments", "description"])
def test_opt_out_and_uninstall_preserve_reassigned_or_unrecognized_links(
    registration, changed_field
):
    executable, path = registration
    other_exe = executable.parent / "Other.exe"
    other_exe.touch()
    fields = {
        "target": str(executable),
        "arguments": "--login-startup",
        "description": "AudioForge login startup",
    }
    fields[changed_field] = str(other_exe) if changed_field == "target" else fields[changed_field] + " different"
    login_startup._write_shell_link(
        path,
        fields["target"],
        fields["arguments"],
        fields["description"],
        str(executable.parent),
    )
    contents = path.read_bytes()
    assert login_startup.registration_state(executable) == "other"
    assert not login_startup.set_login_startup(executable, False)
    with pytest.raises(RuntimeError, match="another|unrecognized"):
        login_startup.set_login_startup(executable, True)
    assert path.read_bytes() == contents


def test_unreadable_shortcut_is_never_repaired_or_deleted(registration):
    executable, path = registration
    path.write_bytes(b"invalid shortcut")
    assert login_startup.registration_state(executable) == "unreadable"
    for enabled in (False, True):
        with pytest.raises(RuntimeError, match="read"):
            login_startup.set_login_startup(executable, enabled)
    assert path.read_bytes() == b"invalid shortcut"


def test_directory_at_shortcut_path_is_preserved(registration):
    executable, path = registration
    path.mkdir()
    assert login_startup.registration_state(executable) == "unreadable"
    with pytest.raises(RuntimeError, match="read"):
        login_startup.set_login_startup(executable, False)
    assert path.is_dir()


def test_uninstall_launcher_calls_ownership_helper_before_any_qt_import(monkeypatch, registration):
    import builtins

    executable, path = registration
    login_startup.set_login_startup(executable, True)
    launcher_path = Path(__file__).parents[2] / "launcher.py"
    spec = importlib.util.spec_from_file_location("startup_test_launcher", launcher_path)
    assert spec is not None and spec.loader is not None
    launcher = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(launcher)
    actual_import = builtins.__import__

    def guarded_import(name, *args, **kwargs):
        if name.startswith(("PySide6", "mic_eq.ui.main_window", "mic_eq.ui.app_bootstrap")):
            raise AssertionError("Uninstall must not construct or import the Qt application")
        return actual_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded_import)
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", str(executable))
    monkeypatch.setattr(sys, "argv", [str(executable), "--remove-login-startup"])
    assert launcher._run() == 0
    assert not path.exists()
