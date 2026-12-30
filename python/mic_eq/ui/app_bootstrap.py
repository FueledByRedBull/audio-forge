"""Application bootstrap helpers for the AudioForge UI."""

import contextlib
import faulthandler
import inspect
import json
import logging
import os
import signal
import subprocess
import sys
import tempfile
import threading
import weakref
from collections.abc import Mapping
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any, Callable, Iterator, Type, cast

from PySide6.QtCore import (
    QCoreApplication, QEvent, QMessageLogContext, QSocketNotifier, QtMsgType, QTimer,
    qInstallMessageHandler,
)
from PySide6.QtGui import QGuiApplication, QIcon, QWindow

from .. import configure_deepfilter_runtime_paths, mic_eq_core
from ..app_logging import configure_app_logging, get_log_file
from . import dialogs
from .desktop_integration import (
    APPLY_PRESET_ARGUMENT,
    MUTE_COMMAND,
    QUIT_COMMAND,
    SET_PRESET_COMMAND,
    SHOW_COMMAND,
    STATUS_COMMAND,
    TOGGLE_AEC_COMMAND,
    TOGGLE_MUTE_COMMAND,
    TRAY_HOST_ARGUMENT,
    UI_WINDOW_ARGUMENT,
    UNMUTE_COMMAND,
    CliCommand,
    SingleInstanceCoordinator,
    activate_window,
    parse_cli_args,
    ui_window_lock_name,
    ui_window_pipe_name,
)
from .login_startup import APP_ID, LOGIN_STARTUP_ARGUMENT, _read_shell_link, _write_shell_link
from .quick_scene import keep_import_paths, refresh_theme
from .system_preferences import watch_system_preferences
from .virtual_microphone import VirtualMicrophoneWatch
from .widget_style import apply_application_theme, create_application


WINDOWS_APP_USER_MODEL_ID = "FueledByRedBull.AudioForge"


def _application_root() -> Path:
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parents[3]


def _trusted_runtime_roots() -> list[Path]:
    app_root = _application_root()
    if getattr(sys, "frozen", False):
        meipass = Path(getattr(sys, "_MEIPASS", app_root)).resolve()
        roots = [meipass, app_root]
    else:
        roots = [app_root]

    trusted_roots: list[Path] = []
    for root in roots:
        resolved = root.resolve()
        if resolved not in trusted_roots:
            trusted_roots.append(resolved)
    return trusted_roots


def configure_deepfilter_env() -> None:
    """Register canonical bundled assets without rewriting external overrides."""

    search_dirs = _trusted_runtime_roots()
    model_dirs = [root / "models" for root in search_dirs]
    model_dir_with_model = None
    for model_dir in model_dirs:
        if not model_dir.is_dir():
            continue
        ll_model = model_dir / "DeepFilterNet3_ll_ort.afdf"
        std_model = model_dir / "DeepFilterNet3_ort.afdf"
        if ll_model.is_file() or std_model.is_file():
            model_dir_with_model = model_dir
            break

    if model_dir_with_model:
        configure_deepfilter_runtime_paths(None, str(model_dir_with_model))
        os.environ.setdefault("AUDIOFORGE_ENABLE_DEEPFILTER", "1")


def configure_vad_env() -> None:
    """Point VAD at a bundled app-owned model when one is present."""
    if "VAD_MODEL_PATH" in os.environ:
        return

    for root in _trusted_runtime_roots():
        candidate = root / "models" / "silero_vad.onnx"
        if candidate.is_file():
            os.environ["VAD_MODEL_PATH"] = str(candidate)
            return


def configure_virtual_microphone() -> None:
    """Create the PipeWire "AudioForge Mic" on Linux; it lasts until AudioForge exits.

    Without PipeWire the app still runs: routing then needs a device of the
    user's own, as on Windows.
    """
    if not sys.platform.startswith("linux"):
        return
    try:
        mic_eq_core.create_virtual_microphone()
    except (ImportError, RuntimeError):
        logging.getLogger(__name__).warning(
            "Could not create the AudioForge Mic virtual microphone", exc_info=True
        )


def _hide_bundle_from_child_processes() -> None:
    """Keep the apps AudioForge opens off the frozen bundle's libraries, plugins and QML.

    PyInstaller sets these for this process only, but children inherit them: a file manager then
    loads the bundle's Qt and refuses to start. Call this once QApplication exists; the dynamic
    linker read its path when the process started, and Qt has read its plugin path by then.
    """
    if sys.platform != "linux" or not getattr(sys, "frozen", False):
        return
    original = os.environ.pop("LD_LIBRARY_PATH_ORIG", None)
    if original is None:
        os.environ.pop("LD_LIBRARY_PATH", None)
    else:
        os.environ["LD_LIBRARY_PATH"] = original
    os.environ.pop("QT_PLUGIN_PATH", None)
    # Qt reads this when each QML engine is built, later than this call; the scenes get it directly.
    qml_paths = os.environ.pop("QML2_IMPORT_PATH", "")
    keep_import_paths([path for path in qml_paths.split(os.pathsep) if path])


@contextlib.contextmanager
def _quit_on_termination_signal(app: QGuiApplication) -> Iterator[None]:
    """On Linux, end the session cleanly on SIGTERM and SIGHUP, which is how a logout ends an app.

    Python only runs a signal handler between bytecodes, which Qt's event loop never reaches, so
    the signal wakes the loop through a pipe. Nothing asks a question: the session is ending.
    """
    if sys.platform != "linux":
        yield
        return
    read_fd, write_fd = os.pipe()
    os.set_blocking(read_fd, False)
    os.set_blocking(write_fd, False)
    notifier = QSocketNotifier(read_fd, QSocketNotifier.Type.Read)

    def end_session() -> None:
        from .main_window import SESSION_ENDING_PROPERTY

        try:
            numbers = os.read(read_fd, 64)
        except BlockingIOError:
            return
        # Python writes the number of every signal it handles here, Ctrl+C's SIGINT too.
        if not any(number in (signal.SIGTERM, signal.SIGHUP) for number in numbers):
            return
        app.setProperty(SESSION_ENDING_PROPERTY, True)
        app.quit()

    notifier.activated.connect(end_session)
    previous_wakeup_fd = signal.set_wakeup_fd(write_fd)
    # A signal already ignored (SIGHUP under nohup) stays ignored.
    handlers = {
        number: signal.signal(number, lambda *_: None)
        for number in (signal.SIGTERM, signal.SIGHUP)
        if signal.getsignal(number) is not signal.SIG_IGN
    }
    try:
        yield
    finally:
        for number, handler in handlers.items():
            # None: a handler installed outside Python, which cannot be put back.
            signal.signal(number, signal.SIG_DFL if handler is None else handler)
        signal.set_wakeup_fd(previous_wakeup_fd)
        notifier.setEnabled(False)
        os.close(read_fd)
        os.close(write_fd)


def configure_windows_app_id() -> None:
    """Give Windows a stable taskbar identity for the app."""
    if os.name != "nt":
        return

    try:
        mic_eq_core.set_windows_app_user_model_id(WINDOWS_APP_USER_MODEL_ID)
    except Exception:
        pass


def _application_icon() -> QIcon:
    for root in _trusted_runtime_roots():
        icon_path = root / "AudioForge.ico"
        if icon_path.is_file():
            icon = QIcon(str(icon_path))
            if not icon.isNull():
                return icon

    if getattr(sys, "frozen", False):
        icon = QIcon(str(Path(sys.executable).resolve()))
        if not icon.isNull():
            return icon

    return QIcon()


def _extract_window_icons(exe_path: str) -> tuple[int, int] | None:
    return mic_eq_core.extract_win32_icons(exe_path, 0)


def _set_window_icon(hwnd: int, icon_type: int, hicon: int) -> int:
    # Rust uses pointer-width HWND/WPARAM/LPARAM so 64-bit icon handles never
    # overflow (issue 239).
    return mic_eq_core.set_win32_window_icon(hwnd, icon_type, hicon)


def _destroy_icon_handles(handles: tuple[int, int]) -> None:
    destroy = getattr(mic_eq_core, "destroy_win32_icon", None)
    if not callable(destroy):
        return
    for hicon in handles:
        if hicon:
            try:
                destroy(hicon)
            except Exception:
                pass


def apply_windows_window_icon(window: QWindow) -> None:
    """Set native small/large window icons from the frozen executable resource."""
    if os.name != "nt" or not getattr(sys, "frozen", False):
        return
    if getattr(window, "_audioforge_native_icons", None) is not None:
        return

    icons = _extract_window_icons(str(Path(sys.executable).resolve()))
    if icons is None:
        return

    hicon_large, hicon_small = icons
    hwnd = int(window.winId())
    icon_small = 0
    icon_big = 1

    if hicon_small:
        _set_window_icon(hwnd, icon_small, hicon_small)
    if hicon_large:
        _set_window_icon(hwnd, icon_big, hicon_large)

    handles = (hicon_large, hicon_small)
    setattr(window, "_audioforge_native_icons", handles)
    destroyed = getattr(window, "destroyed", None)
    if destroyed is not None and callable(getattr(destroyed, "connect", None)):
        win_ref = weakref.ref(window)
        released = [False]

        def _cleanup(*_args: object) -> None:
            if released[0]:
                return
            released[0] = True
            _destroy_icon_handles(handles)
            obj = win_ref()
            if obj is not None:
                try:
                    delattr(obj, "_audioforge_native_icons")
                except (AttributeError, RuntimeError):
                    pass

        destroyed.connect(_cleanup)


def _set_window_taskbar_properties(
    hwnd: int,
    app_id: str,
    relaunch_command: str,
    display_name: str,
    icon_resource: str,
) -> None:
    mic_eq_core.set_windows_taskbar_properties(
        hwnd, app_id, relaunch_command, display_name, icon_resource
    )


def apply_windows_taskbar_properties(window: QWindow) -> None:
    """Set Explorer taskbar relaunch metadata for the top-level window."""
    if os.name != "nt" or not getattr(sys, "frozen", False):
        return

    try:
        exe_path = str(Path(sys.executable).resolve())
        _set_window_taskbar_properties(
            int(window.winId()),
            WINDOWS_APP_USER_MODEL_ID,
            subprocess.list2cmdline([exe_path]),
            "AudioForge",
            f"{exe_path},0",
        )
    except Exception:
        pass


def _check_windows_shortcut_roundtrip() -> None:
    """Exercise native COM ShellLink roundtrip without registering anything at login."""
    if sys.platform != "win32":
        return

    with tempfile.TemporaryDirectory(prefix="audioforge-shortcut-smoke-") as directory:
        path = Path(directory) / "probe.lnk"
        _write_shell_link(
            path,
            sys.executable,
            LOGIN_STARTUP_ARGUMENT,
            "AudioForge shortcut smoke",
            str(Path(sys.executable).parent),
        )
        target, arguments, _description = _read_shell_link(path)
        if (
            os.path.normcase(target) != os.path.normcase(sys.executable)
            or arguments != LOGIN_STARTUP_ARGUMENT
        ):
            raise RuntimeError("Windows shortcut roundtrip failed")


def _check_auto_eq_solvers() -> None:
    """Fit a synthetic bassy mic so the Auto-EQ solvers must load and converge."""
    from array import array

    from ..analysis.auto_eq import NUM_EQ_BANDS, calculate_eq_bands
    from ..array_utils import all_finite, geomspace, zeros_f64

    freqs = geomspace(20.0, 20_000.0, 64)
    measured_db = array("d", (-70.0 + 10.0 / (1.0 + (f / 200.0) ** 2) for f in freqs))
    fit = calculate_eq_bands(freqs, measured_db, zeros_f64(len(freqs)))
    gains = fit["band_gains"]
    # Both the nonlinear and the constraint solve converged, and the low bands
    # were cut as a bassy mic requires.
    if not (
        fit["nonlinear_solver_success"]
        and fit["constraint_solver_success"]
        and len(gains) == NUM_EQ_BANDS
        and all_finite(gains)
        and min(gains[:2]) < -1.0
    ):
        raise RuntimeError(
            "Auto-EQ solver check failed: "
            f"nonlinear={fit['nonlinear_solver_success']}, "
            f"constraint={fit['constraint_solver_success']}, gains={gains}"
        )


_REPEAT_KEYS_MAX = 256
_QT_MESSAGE_KEY_CHARS = 200
_OVERFLOW_KEY = "<keys beyond the table size>"


def _count_repeat(counts: dict, key: object) -> tuple[object, int, bool]:
    """Count one more occurrence of key; returns the key counted, its count, and whether it deserves a log
    line (1st, 10th, 100th, every 1000th).

    Keys that arrive once the table is full share one overflow counter (the key returned is then
    ``_OVERFLOW_KEY``), so the table never grows past the cap.
    """
    if key not in counts and len(counts) >= _REPEAT_KEYS_MAX:
        key = _OVERFLOW_KEY
    counts[key] = count = counts.get(key, 0) + 1
    return key, count, count in (1, 10, 100) or count % 1000 == 0


def _describe_exception_key(key: object) -> str:
    if not isinstance(key, tuple):
        return str(key)
    exc_type, place = key
    return f"{exc_type.__name__} at {place[0]}:{place[1]}" if place else exc_type.__name__


def _describe_qt_key(key: object) -> str:
    if not isinstance(key, tuple):
        return str(key)
    _kind, category, message = key
    return f"{category}: {message}"


_QT_LOG_LEVELS = {
    QtMsgType.QtWarningMsg: logging.WARNING,
    QtMsgType.QtCriticalMsg: logging.ERROR,
    QtMsgType.QtFatalMsg: logging.CRITICAL,
}


@contextlib.contextmanager
def _crash_diagnostics() -> Iterator[Callable[[], None]]:
    """Send uncaught exceptions, Qt warnings and hard crashes to the app log, then restore.

    Qt messages reach stderr from the start but the app log only once the yielded callable is
    called: a second launch must not open app.log, whose rollover belongs to the first instance.
    """
    logger = logging.getLogger(__name__)
    qt_logger = logging.getLogger("qt")
    previous_excepthook = sys.excepthook
    previous_thread_hook = threading.excepthook
    exception_counts: dict = {}
    qt_counts: dict = {}
    in_qt_handler = threading.local()
    qt_to_log = threading.Event()

    def log_uncaught(exc_type, exc_value, exc_traceback) -> None:
        # A slot that fails on every timer tick would otherwise flush the log in seconds.
        origin = exc_traceback
        while origin is not None and origin.tb_next is not None:
            origin = origin.tb_next
        place = (origin.tb_frame.f_code.co_filename, origin.tb_lineno) if origin else None
        _, count, log_it = _count_repeat(exception_counts, (exc_type, place))
        if count == 1:
            logger.critical(
                "Uncaught exception", exc_info=(exc_type, exc_value, exc_traceback)
            )
        elif log_it:
            logger.critical("Uncaught exception repeated %d times: %r", count, exc_value)
        previous_excepthook(exc_type, exc_value, exc_traceback)

    def log_thread_uncaught(args) -> None:
        if args.exc_type is not SystemExit:
            logger.critical(
                "Uncaught exception in thread %s",
                getattr(args.thread, "name", "?"),
                exc_info=(args.exc_type, args.exc_value, args.exc_traceback),
            )
        previous_thread_hook(args)

    def log_qt_message(kind: QtMsgType, context: QMessageLogContext, message: str) -> None:
        # A windowed build has no stderr, so QML errors would otherwise leave no trace.
        if sys.stderr is not None:
            print(message, file=sys.stderr)
        level = _QT_LOG_LEVELS.get(kind)
        if level is None or not qt_to_log.is_set() or getattr(in_qt_handler, "busy", False):
            return
        in_qt_handler.busy = True
        try:
            key = (kind, context.category, message[:_QT_MESSAGE_KEY_CHARS])
            key, count, log_it = _count_repeat(qt_counts, key)
            if log_it:
                suffix = ""
                if key is _OVERFLOW_KEY:
                    suffix = f" (message {count} beyond the {_REPEAT_KEYS_MAX} distinct ones tracked)"
                elif count > 1:
                    suffix = f" (seen {count} times)"
                qt_logger.log(level, "%s: %s%s", context.category, message, suffix)
        finally:
            in_qt_handler.busy = False

    # A sibling file: a second handle on app.log would block its rotation on Windows.
    crash_file = None
    log_file = configure_app_logging()
    try:
        crash_file = open(log_file.with_name("crash.log"), "a", encoding="utf-8")
        faulthandler.enable(crash_file)
    except OSError:
        pass

    sys.excepthook = log_uncaught
    threading.excepthook = log_thread_uncaught
    previous_qt_handler = qInstallMessageHandler(log_qt_message)
    try:
        yield qt_to_log.set
    except Exception:
        # The hooks are restored below, before any top-level handler could log this.
        logger.critical("Uncaught exception", exc_info=True)
        raise
    finally:
        qInstallMessageHandler(previous_qt_handler)
        sys.excepthook = previous_excepthook
        threading.excepthook = previous_thread_hook
        for key, count in exception_counts.items():
            if count > 1:
                logger.critical("Uncaught exception %s: %d occurrences in total, repeats logged sparsely", _describe_exception_key(key), count)
        if qt_to_log.is_set():
            for key, count in qt_counts.items():
                if count > 1:
                    qt_logger.warning("%s: %d occurrences in total, repeats logged sparsely", _describe_qt_key(key), count)
        if crash_file is not None:
            faulthandler.disable()
            # Another instance can hold crash.log open, and Windows then refuses
            # the delete; an empty leftover file is harmless.
            with contextlib.suppress(OSError):
                crash_file.close()
                if not Path(crash_file.name).stat().st_size:
                    Path(crash_file.name).unlink(missing_ok=True)


def send_toggle_mute() -> int:
    """Mute or unmute the running AudioForge; a key binding runs this, so it never opens a window."""
    if QCoreApplication.instance() is None:
        _app = QCoreApplication([])  # local sockets need a Qt application object
    instance = SingleInstanceCoordinator()
    if not instance.send_command(TOGGLE_MUTE_COMMAND):
        print(f"AudioForge: {instance.last_error}", file=sys.stderr)
        return 1
    return 0


def send_cli_control_command(
    command: str,
    payload: Mapping[str, Any] | None = None,
) -> int:
    """Send a CLI control command to the running tray host or app instance without opening a UI."""
    if QCoreApplication.instance() is None:
        _app = QCoreApplication([])  # local sockets need a Qt application object
    request = dict(payload or {})
    request["cmd"] = command
    if command == SET_PRESET_COMMAND:
        preset_raw = request.get("preset")
        if not (isinstance(preset_raw, str) and preset_raw.strip()):
            name_raw = request.get("name")
            preset_raw = name_raw if isinstance(name_raw, str) else ""
        preset_name = preset_raw.strip()
        if not preset_name:
            print("AudioForge: --preset requires a non-empty preset name", file=sys.stderr)
            return 1
        request["preset"] = preset_name

    instance = SingleInstanceCoordinator()
    response = instance.send_json_command(request)
    if response is None:
        print(f"AudioForge: {instance.last_error or 'command failed'}", file=sys.stderr)
        return 1
    if command == STATUS_COMMAND:
        print(json.dumps(response))
        return 0 if response.get("ok", True) else 1
    if not response.get("ok", False):
        error = response.get("error") or instance.last_error or "command rejected"
        print(f"AudioForge: {error}", file=sys.stderr)
        return 1
    return 0


def _instantiate_window(
    window_cls: Type[QWindow],
    *,
    login_startup: bool,
    tray_host: bool,
    ui_window: bool,
) -> QWindow:
    """Construct ``window_cls``, passing only the startup keyword flags it accepts."""
    desired: dict[str, bool] = {}
    if login_startup:
        desired["login_startup"] = True
    if tray_host:
        desired["tray_host"] = True
    if ui_window:
        desired["ui_window"] = True
    if not desired:
        return window_cls()
    try:
        signature = inspect.signature(window_cls)
    except (TypeError, ValueError):
        return (
            cast(Callable[..., QWindow], window_cls)(login_startup=True)
            if login_startup
            else window_cls()
        )
    params = signature.parameters
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return cast(Callable[..., QWindow], window_cls)(**desired)
    accepted = {key: value for key, value in desired.items() if key in params}
    return cast(Callable[..., QWindow], window_cls)(**accepted)


def _strip_bootstrap_args(argv: list[str]) -> list[str]:
    """Remove AudioForge startup flags (and ``--apply-preset <name>``) before Qt parses argv."""
    stripped_flags = {LOGIN_STARTUP_ARGUMENT, TRAY_HOST_ARGUMENT, UI_WINDOW_ARGUMENT}
    out: list[str] = []
    index = 0
    count = len(argv)
    while index < count:
        arg = argv[index]
        if arg in stripped_flags:
            index += 1
            continue
        if arg == APPLY_PRESET_ARGUMENT:
            index += 1
            if index < count and not argv[index].startswith("--"):
                index += 1
            continue
        if arg.startswith(f"{APPLY_PRESET_ARGUMENT}="):
            index += 1
            continue
        out.append(arg)
        index += 1
    return out


def _wire_ipc_commands(instance: Any, window: QWindow) -> None:
    """Register plain and JSON control callbacks exposed by ``window``."""
    toggle_mute = getattr(window, "_toggle_mute_from_hotkey", None)
    if callable(toggle_mute):
        instance.set_command_callback(TOGGLE_MUTE_COMMAND, toggle_mute)

    set_json = getattr(instance, "set_json_command_callback", None)
    if not callable(set_json):
        return

    dispatch = getattr(window, "_handle_ipc_command", None)
    if callable(dispatch):
        for cmd in (
            TOGGLE_MUTE_COMMAND,
            MUTE_COMMAND,
            UNMUTE_COMMAND,
            TOGGLE_AEC_COMMAND,
            SET_PRESET_COMMAND,
            STATUS_COMMAND,
            SHOW_COMMAND,
        ):
            def _make_handler(_cmd: str) -> Callable[[dict[str, Any]], dict[str, Any] | None]:
                def _handler(payload: dict[str, Any]) -> dict[str, Any] | None:
                    result = dispatch(_cmd, payload)
                    return result if isinstance(result, dict) else {"ok": bool(result) if isinstance(result, bool) else True}
                return _handler
            set_json(cmd, _make_handler(cmd))

        def _quit_handler(payload: dict[str, Any]) -> dict[str, Any]:
            # Defer quit to the next loop turn so any IPC reply flushes cleanly first.
            QTimer.singleShot(0, lambda: dispatch(QUIT_COMMAND, payload))
            return {"ok": True, "command": QUIT_COMMAND}

        set_json(QUIT_COMMAND, _quit_handler)
        return

    hook_map: dict[str, str] = {
        MUTE_COMMAND: "_mute_from_ipc",
        UNMUTE_COMMAND: "_unmute_from_ipc",
        TOGGLE_AEC_COMMAND: "_toggle_aec_from_ipc",
    }
    for cmd, attr_name in hook_map.items():
        hook = getattr(window, attr_name, None)
        if callable(hook):
            instance.set_command_callback(cmd, hook)

    set_preset_hook = getattr(window, "_set_preset_from_ipc", None)
    if callable(set_preset_hook):
        def _preset_handler(payload: dict[str, Any]) -> dict[str, Any]:
            raw = payload.get("preset")
            if not (isinstance(raw, str) and raw.strip()):
                alt = payload.get("name")
                raw = alt if isinstance(alt, str) else ""
            name = raw.strip()
            if not name:
                return {"ok": False, "error": "missing_preset"}
            set_preset_hook(name)
            return {"ok": True, "preset": name}
        set_json(SET_PRESET_COMMAND, _preset_handler)

    status_hook = getattr(window, "_get_ipc_status", None)
    if callable(status_hook):
        def _status_handler(_payload: dict[str, Any]) -> dict[str, Any]:
            data = status_hook()
            if isinstance(data, dict):
                reply = dict(data)
                reply.setdefault("ok", True)
                return reply
            return {"ok": True}
        set_json(STATUS_COMMAND, _status_handler)
    else:
        def _default_status(_payload: dict[str, Any]) -> dict[str, Any]:
            processor = getattr(window, "processor", None)
            is_running = getattr(processor, "is_running", None)
            alive = bool(is_running()) if callable(is_running) else False
            muted = bool(getattr(window, "_user_muted", False))
            return {
                "ok": True,
                "alive": alive,
                "muted": muted,
                "ui_running": bool(window.isVisible()),
            }
        set_json(STATUS_COMMAND, _default_status)


def run_qt_app(window_cls: Type[QWindow], *, smoke_test: bool = False) -> int:
    """Run the Qt application for the provided main window class."""
    if not smoke_test:
        cli_cmd = parse_cli_args(sys.argv)
        if cli_cmd.toggle_mute_shortcut:
            return send_toggle_mute()
        if cli_cmd.control_command is not None:
            return send_cli_control_command(cli_cmd.control_command, cli_cmd.control_payload)
    isolated_config = tempfile.TemporaryDirectory(prefix="audioforge-smoke-") if smoke_test else None
    previous_config_env = {
        name: os.environ.get(name)
        for name in (
            "APPDATA", "XDG_CONFIG_HOME", "AUDIOFORGE_SMOKE_TEST",
            "QML_DISK_CACHE_PATH", "QT_DISABLE_SHADER_DISK_CACHE",
        )
    }
    if isolated_config is not None:
        os.environ["APPDATA"] = isolated_config.name
        os.environ["XDG_CONFIG_HOME"] = isolated_config.name
        os.environ["AUDIOFORGE_SMOKE_TEST"] = "1"
        # Qt's persistent caches can overlap the Windows MSI installation path.
        os.environ["QML_DISK_CACHE_PATH"] = str(Path(isolated_config.name) / "qmlcache")
        os.environ["QT_DISABLE_SHADER_DISK_CACHE"] = "1"

    try:
        with _crash_diagnostics() as enable_qt_log:
            return _run_qt_app(window_cls, smoke_test=smoke_test, enable_qt_log=enable_qt_log)
    finally:
        if isolated_config is not None:
            log_file = get_log_file()
            root_logger = logging.getLogger()
            for handler in list(root_logger.handlers):
                if isinstance(handler, RotatingFileHandler) and Path(
                    handler.baseFilename
                ) == log_file:
                    root_logger.removeHandler(handler)
                    handler.close()
        for name, value in previous_config_env.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
        if isolated_config is not None:
            isolated_config.cleanup()


def _run_qt_app(
    window_cls: Type[QWindow],
    *,
    smoke_test: bool,
    enable_qt_log: Callable[[], None],
) -> int:
    """Create the app and event loop, optionally running a startup smoke test."""
    log_file = configure_app_logging()
    configure_windows_app_id()

    cli_cmd = CliCommand() if smoke_test else parse_cli_args(sys.argv)
    login_startup = cli_cmd.login_startup
    tray_host = cli_cmd.tray_host
    ui_window = cli_cmd.ui_window
    apply_preset = cli_cmd.apply_preset
    app = create_application(_strip_bootstrap_args(list(sys.argv)))
    # The main window quits the app when it closes; the compact window, shown while it hides
    # in the tray, would otherwise end the app as the last window to close.
    app.setQuitOnLastWindowClosed(False)
    _hide_bundle_from_child_processes()
    # Wayland matches windows to the installed .desktop file by this id.
    app.setDesktopFileName(APP_ID)
    apply_application_theme(app)
    # Motion, transparency and contrast follow the desktop while the app runs.
    preference_watch = watch_system_preferences(refresh_theme)
    app.aboutToQuit.connect(preference_watch.stop)

    app_icon = _application_icon()
    if not app_icon.isNull():
        app.setWindowIcon(app_icon)

    instance = None
    resident_tray_host = False
    if not smoke_test:
        probe = SingleInstanceCoordinator()
        if ui_window:
            send_json = getattr(probe, "send_json_command", None)
            reply = send_json({"cmd": STATUS_COMMAND}, timeout_ms=800) if callable(send_json) else None
            if isinstance(reply, dict) and reply.get("ok") is True:
                resident_tray_host = True
        if not resident_tray_host:
            instance = probe
            instance_status = (
                instance.acquire(activate_existing=False)
                if (login_startup or tray_host)
                else instance.acquire()
            )
            if instance_status in (
                SingleInstanceCoordinator.FORWARDED, SingleInstanceCoordinator.ALREADY_RUNNING
            ):
                return 0
            if instance_status != SingleInstanceCoordinator.ACQUIRED:
                logging.getLogger(__name__).error(
                    "Could not start the single AudioForge instance: %s",
                    instance.last_error or "unknown error",
                )
                if not login_startup and not tray_host:
                    # Plain: nothing has shown that Qt Quick works yet.
                    dialogs.critical(
                        None,
                        "AudioForge Could Not Open",
                        "Another AudioForge session may already be running, but its window "
                        "could not be reached. Check the tray icon or close that session "
                        "before opening AudioForge again.\n\n"
                        + (instance.last_error or "The session lock could not be acquired."),
                        plain=True,
                    )
                return 1
            app.aboutToQuit.connect(instance.close)
    # Claimed before the window is built, so a D-Bus launch finds the name
    # quickly; its calls queue until the event loop runs, after the window exists.
    windows: list[QWindow] = []
    ui_ipc = None
    bus_service = None
    if instance is not None and sys.platform.startswith("linux"):
        try:
            from .application_bus import ApplicationBusService
        except ImportError:
            # D-Bus activation is an extra; the app runs without it.
            logging.getLogger(__name__).warning("D-Bus activation is unavailable", exc_info=True)
        else:
            service = ApplicationBusService(
                APP_ID,
                lambda: activate_window(windows[0]),
                {TOGGLE_MUTE_COMMAND: lambda: getattr(windows[0], "_toggle_mute_from_hotkey")()},
            )
            if service.start():
                bus_service = service
                app.aboutToQuit.connect(service.close)

    enable_qt_log()
    try:
        configure_deepfilter_env()
        configure_vad_env()
        if not smoke_test:
            configure_virtual_microphone()
        window = _instantiate_window(
            window_cls,
            login_startup=login_startup,
            tray_host=tray_host,
            ui_window=ui_window,
        )
        setattr(window, "single_instance", instance)
        setattr(window, "application_bus", bus_service)
        if resident_tray_host:
            setattr(window, "_resident_tray_host", True)
        if not smoke_test and sys.platform.startswith("linux"):
            setattr(window, "virtual_microphone_watch", VirtualMicrophoneWatch())
        windows.append(window)
        if not app_icon.isNull():
            window.setIcon(app_icon)
        # The window on screen, which is the error screen's when Qt Quick could not draw.
        surface_of = getattr(window, "surface", None)
        candidate = surface_of() if callable(surface_of) else window
        surface: QWindow = candidate if isinstance(candidate, QWindow) else window
        apply_windows_window_icon(surface)
        apply_windows_taskbar_properties(surface)
        if tray_host:
            begin_tray = getattr(window, "begin_tray_host", None)
            if callable(begin_tray):
                begin_tray()
            elif login_startup:
                begin_login = getattr(window, "begin_login_startup", None)
                if callable(begin_login):
                    begin_login()
        elif login_startup:
            getattr(window, "begin_login_startup")()
        else:
            window.show()
        if instance is not None:
            instance.set_activation_callback(lambda: activate_window(window))
            _wire_ipc_commands(instance, window)
        if ui_window and not smoke_test:
            secondary = SingleInstanceCoordinator(
                server_name=ui_window_pipe_name(),
                lock_name=ui_window_lock_name(),
            )
            if secondary.acquire(activate_existing=False) == SingleInstanceCoordinator.ACQUIRED:
                ui_ipc = secondary
                setattr(window, "_ui_window_ipc", ui_ipc)
                app.aboutToQuit.connect(ui_ipc.close)
                ui_ipc.set_activation_callback(lambda: activate_window(window))
                _wire_ipc_commands(ui_ipc, window)
            else:
                logging.getLogger(__name__).warning(
                    "Could not open UI window command pipe %s: %s",
                    ui_window_pipe_name(),
                    secondary.last_error or "already in use",
                )
                secondary.close()
        if apply_preset:
            ipc_dispatch = getattr(window, "_handle_ipc_command", None)
            if callable(ipc_dispatch):
                try:
                    ipc_dispatch(SET_PRESET_COMMAND, {"preset": apply_preset})
                except Exception:
                    logging.getLogger(__name__).warning(
                        "Could not apply startup preset %r", apply_preset, exc_info=True
                    )
    except Exception:
        if ui_ipc is not None:
            ui_ipc.close()
        if instance is not None:
            instance.close()
        if login_startup:
            logging.getLogger(__name__).exception("AudioForge login startup failed")
            return 1
        # The re-raise below is logged by _crash_diagnostics.
        if getattr(sys, "frozen", False) and not smoke_test:
            # Plain: the failure may be Qt Quick's own.
            dialogs.critical(
                None,
                "AudioForge Could Not Start",
                "AudioForge hit an error while starting and could not open. "
                f"Details are in the log file:\n\n{log_file}",
                plain=True,
            )
        raise

    if smoke_test:

        def finish_smoke_test() -> None:
            try:
                if not window.isVisible():
                    raise RuntimeError("AudioForge main window did not become visible")
                processor = getattr(window, "processor", None)
                is_running = getattr(processor, "is_running", None)
                if not callable(is_running):
                    raise RuntimeError("AudioForge main window has no processor state")
                if bool(is_running()):
                    raise RuntimeError("startup smoke test unexpectedly started audio")
                failure = getattr(window, "quick_view_failure", None)
                if failure is not None:
                    raise RuntimeError(f"the Qt Quick view did not load ({failure})")
                _check_windows_shortcut_roundtrip()
                _check_auto_eq_solvers()
            except Exception:
                logging.getLogger(__name__).exception(
                    "AudioForge packaged startup smoke test failed"
                )
                app.exit(1)
                return

            window.close()
            app.exit(0)

        # A zero-delay timer runs only after QApplication has dispatched the
        # first event, proving that construction and the event loop both work.
        QTimer.singleShot(0, finish_smoke_test)

    with _quit_on_termination_signal(app):
        code = app.exec()
    if ui_ipc is not None:
        ui_ipc.close()
    # Destroy the window and everything parented to it while QApplication still exists: left to
    # interpreter shutdown, they are freed in an order that crashes on the native Windows platform.
    window.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    return code


def run_smoke_test(window_cls: Type[QWindow]) -> int:
    """Construct the real window and event loop using isolated user data."""
    return run_qt_app(window_cls, smoke_test=True)
