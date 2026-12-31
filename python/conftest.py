"""Shared pytest fixtures for Python UI tests."""

import faulthandler
import gc
import os
import sys

import pytest


# Run Qt tests headlessly by default, with the same GUI-thread render loop the app uses.
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("QSG_RENDER_LOOP", "basic")

from PySide6.QtWidgets import QApplication
from PySide6.QtCore import QCoreApplication, QEvent, QLocale
from PySide6.QtGui import QFont

from mic_eq.ui.widget_style import apply_application_theme


@pytest.fixture(scope="session")
def qapp():
    """Provide a single QApplication instance for all UI tests."""
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    # Expected text uses the en-US formats Windows CI runs with; a developer's
    # system locale (a decimal comma, say) must not change it.
    QLocale.setDefault(QLocale(QLocale.Language.English, QLocale.Country.UnitedStates))
    apply_application_theme(app)
    # Subpixel text antialiasing (fontconfig rgba, the Ubuntu default) renders
    # differently in a widget and in a QImage; the pixel comparisons need grayscale.
    font = app.font()
    font.setStyleStrategy(QFont.StyleStrategy.NoSubpixelAntialias)
    app.setFont(font)
    yield app
    app.processEvents()


# A hung test is killed with a traceback naming it, well inside the CI job limit.
TEST_TIMEOUT_SECONDS = 600
_report_fd = -1


def pytest_configure(config):
    """Keep a handle on the real stderr: pytest's capture swaps fd 2 while a test runs."""
    global _report_fd
    _report_fd = os.dup(sys.__stderr__.fileno())


def pytest_unconfigure(config):
    os.close(_report_fd)


@pytest.fixture(autouse=True)
def hung_test_traceback():
    faulthandler.dump_traceback_later(TEST_TIMEOUT_SECONDS, exit=True, file=_report_fd)
    yield
    faulthandler.cancel_dump_traceback_later()


@pytest.fixture(autouse=True)
def isolated_settings_directory(monkeypatch, tmp_path_factory):
    """Keep every test away from the developer's real settings, logs and caches."""
    home = tmp_path_factory.mktemp("home")
    appdata = home / "appdata"
    appdata.mkdir()
    (home / "run").mkdir(mode=0o700)
    for name, path in {
        "APPDATA": appdata,
        "LOCALAPPDATA": home / "local",
        "XDG_CONFIG_HOME": home / "config",
        # The single-instance lock and activation socket live here on Linux.
        "XDG_RUNTIME_DIR": home / "run",
        "HOME": home,
        "USERPROFILE": home,
        "QML_DISK_CACHE_PATH": home / "qmlcache",
    }.items():
        monkeypatch.setenv(name, str(path))


@pytest.fixture(autouse=True)
def guard_violations():
    """Collect guard violations: Qt prints and swallows an exception raised in a slot or timer."""
    violations: list[str] = []
    yield violations
    assert not violations, f"test tripped a guard inside a Qt callback: {violations}"


def _refuse(violations: list[str], message: str):
    violations.append(message)
    raise AssertionError(message)


@pytest.fixture(autouse=True)
def refuse_real_user_state(monkeypatch, guard_violations):
    """Fail a test that reaches the real Startup folder or the app's single-instance names.

    On Windows those names are global; elsewhere they sit under the isolated XDG_RUNTIME_DIR.
    """
    from mic_eq.ui import desktop_integration, login_startup

    def startup_folder():
        _refuse(guard_violations, "test reached the real Startup folder; patch login_startup.startup_shortcut_path")

    original_init = desktop_integration.SingleInstanceCoordinator.__init__
    default_server = desktop_integration.SINGLE_INSTANCE_SERVER

    def coordinator_init(self, *, server_name=default_server, lock_path=None):
        if sys.platform == "win32" and (lock_path is None or server_name == default_server):
            _refuse(guard_violations, "test used the app's real single-instance lock or server name; pass both")
        original_init(self, server_name=server_name, lock_path=lock_path)

    # Elsewhere the autostart entry lives under the isolated XDG_CONFIG_HOME above.
    if sys.platform == "win32":
        monkeypatch.setattr(login_startup, "startup_shortcut_path", startup_folder)
    else:
        # A real "AudioForge Mic" would appear on the developer's PipeWire graph.
        monkeypatch.setattr("mic_eq.mic_eq_core.create_virtual_microphone", lambda: None, raising=False)
        # Which also leaves the microphone's watch nothing to rebuild.
        monkeypatch.setattr("mic_eq.mic_eq_core.virtual_microphone_running", lambda: True, raising=False)
        # The default microphone is never AudioForge Mic here, whatever the developer's PipeWire says.
        monkeypatch.setattr(
            "mic_eq.mic_eq_core.default_source_is_virtual_microphone", lambda: False, raising=False
        )
        monkeypatch.setattr("mic_eq.mic_eq_core.default_source_watch_failed", lambda: False, raising=False)
        # So would the app's bus name and portal sessions on the session bus; the
        # session_bus fixture gives a test a private one.
        monkeypatch.setenv("DBUS_SESSION_BUS_ADDRESS", "unix:path=/nonexistent/audioforge-test-bus")
    monkeypatch.setattr(desktop_integration.SingleInstanceCoordinator, "__init__", coordinator_init)


# A private bus that activates only the services a test puts in its own directory.
_BUS_CONFIG = """<busconfig>
  <type>session</type>
  <listen>unix:dir={directory}</listen>
  <auth>EXTERNAL</auth>
  <servicedir>{directory}/services</servicedir>
  <policy context="default">
    <allow send_destination="*" eavesdrop="true"/>
    <allow eavesdrop="true"/>
    <allow own="*"/>
  </policy>
</busconfig>
"""


@pytest.fixture
def session_bus(monkeypatch, tmp_path):
    """Point the test at its own D-Bus session bus; yields its service file directory."""
    import shutil
    import subprocess

    if shutil.which("dbus-daemon") is None:
        pytest.skip("needs dbus-daemon")
    (tmp_path / "services").mkdir()
    config = tmp_path / "bus.conf"
    config.write_text(_BUS_CONFIG.format(directory=tmp_path), encoding="utf-8")
    daemon = subprocess.Popen(
        ["dbus-daemon", f"--config-file={config}", "--nofork", "--print-address"],
        stdout=subprocess.PIPE, text=True,
    )
    assert daemon.stdout is not None
    monkeypatch.setenv("DBUS_SESSION_BUS_ADDRESS", daemon.stdout.readline().strip())
    yield tmp_path / "services"
    daemon.terminate()
    daemon.wait(timeout=5)


@pytest.fixture
def isolated_main_window(qapp, monkeypatch):
    """A real main window with default settings, no presets and no devices."""
    from mic_eq.config import AppConfig
    from mic_eq.ui.main_window import MainWindow

    monkeypatch.setattr("mic_eq.ui.main_window.load_config", AppConfig)
    monkeypatch.setattr("mic_eq.ui.main_window.save_config", lambda _config: True)
    monkeypatch.setattr("mic_eq.ui.main_window_parts.presets.list_presets", lambda: [])
    monkeypatch.setattr("mic_eq.ui.main_window_parts.presets.find_presets_refused_for_age", lambda: [])
    monkeypatch.setattr("mic_eq.ui.main_window.list_input_devices", lambda: [])
    monkeypatch.setattr("mic_eq.ui.main_window.list_output_devices", lambda: [])
    monkeypatch.setattr(
        "mic_eq.ui.platform_services.PlatformServicesCoordinator._list_consumers",
        lambda _self: ((), []),
    )
    monkeypatch.setattr(
        "mic_eq.ui.platform_services.PlatformServicesCoordinator.poll_game_mode",
        lambda _self: False,
    )
    window = MainWindow()
    yield window
    try:
        window.processor.stop()
    except Exception:
        pass
    window.close()
    window.deleteLater()
    qapp.processEvents()


@pytest.fixture(autouse=True)
def discard_unsaved_test_windows(monkeypatch, guard_violations):
    """Discard test edits during window cleanup; refuse every other message, prompt and picker.

    Offscreen there is nobody to answer a modal, so an unpatched one would hang the
    test. Every one waits in ``dialogs._wait``, so refusing there covers them all; a test
    that expects a dialog patches its entry point in ``mic_eq.ui.dialogs`` itself. The
    setup dialogs are not guarded: tests close their own with timers, so a hang there is
    left to ``hung_test_traceback``.
    """
    from mic_eq.ui import dialogs

    def refuse(*_args, **_kwargs):
        _refuse(guard_violations, "test opened a modal dialog; patch the dialog entry point it expects")

    monkeypatch.setattr(dialogs, "_wait", refuse)
    question = dialogs.question

    def answer(parent, title, *args, **kwargs):
        if title == "Unsaved Sound Changes":
            return "Discard"
        return question(parent, title, *args, **kwargs)

    monkeypatch.setattr(dialogs, "question", answer)


@pytest.fixture(autouse=True)
def close_windows_without_the_quit_question(monkeypatch):
    """A window closed while a test fakes a running engine must not wait for an answer."""
    monkeypatch.setattr("mic_eq.ui.main_window.MainWindow._quit_choice", lambda _self: "quit")


@pytest.fixture(autouse=True)
def stop_without_the_confirm_question(monkeypatch):
    """A Stop pressed while a test fakes a running engine must not wait for an answer."""
    monkeypatch.setattr("mic_eq.ui.main_window.MainWindow._confirm_stop", lambda _self: True)


@pytest.fixture(autouse=True, scope="module")
def collect_the_last_module_garbage():
    """Free what the last module left in reference cycles here, on the main thread.

    The native audio processor is unsendable: dropped on any other thread, it is reported
    as an unraisable exception. Cycles are freed by whichever thread allocates enough to
    start a collection, and the analysis tests start threads that do.
    """
    gc.collect()


_window_garbage = False


def _test_windows(app: QApplication) -> set:
    """Every top-level window: the widgets (the tray menu, the error screen, a plain box) and
    each window that is not a widget's own (the main window, the compact window, the dialogs,
    and a window a QML scene declares)."""
    return set(app.topLevelWidgets()) | {
        window for window in app.topLevelWindows()
        if window.metaObject().className() != "QWidgetWindow"
    }


@pytest.fixture(autouse=True)
def dispose_test_windows(monkeypatch):
    """Destroy each test's Qt parents through the event loop before Python GC."""
    global _window_garbage
    if _window_garbage:
        # A main window made by the last test is Python garbage by now, in a reference
        # cycle, and the native audio processor in it can only be dropped on this thread.
        # Collect it before this test starts threads whose allocations would run the collection.
        _window_garbage = False
        gc.collect()
    from mic_eq.ui.main_window import MainWindow

    window_init = MainWindow.__init__

    def note_the_window(self, *args, **kwargs):
        global _window_garbage
        _window_garbage = True
        window_init(self, *args, **kwargs)
        # The fake engines answer at once; test_engine_tasks turns the worker back on.
        self._engine.threaded = False

    monkeypatch.setattr(MainWindow, "__init__", note_the_window)
    app = QApplication.instance()
    existing = _test_windows(app) if isinstance(app, QApplication) else set()
    quit_on_last_window = QApplication.quitOnLastWindowClosed()
    yield
    # The bootstrap turns this off for the tray; the next test's windows must not inherit it.
    QApplication.setQuitOnLastWindowClosed(quit_on_last_window)
    app = QApplication.instance()
    if not isinstance(app, QApplication):
        return
    from mic_eq.ui import dialogs

    dialogs.close_all()
    created = _test_windows(app) - existing
    for window in created:
        # Hidden first: a modal window left on screen until the deletion would block input
        # to the next test's windows.
        window.hide()
        window.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    if _window_garbage:
        # Qt lets go of the window's Python callbacks one event round later. A window held by
        # a fixture is freed only once the fixtures are gone, by the collection above next time.
        app.processEvents()
        gc.collect()
