"""
Main window for AudioForge application

Adapted from Spectral Workbench project.

DEBUG: Added terminal logging for processor state tracking
"""

from PySide6.QtCore import QEvent, QObject, QRect, QSize, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QAction, QActionGroup, QDesktopServices, QGuiApplication, QIcon, QWindow
from PySide6.QtQuick import QQuickView
import os
import sys
import json
import logging
import math
import time
import weakref
from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .. import update_check
from . import dialogs
from .action_menu import ActionMenu
from .components import plain_label
from .eq_presentation import EQPresentation
from .eq_state import EQState
from .processing_meters import ProcessingMeters
from .shell_state import (
    ActionControl,
    ChoiceState,
    PageState,
    StatusState,
    RangeState,
    TextState,
)
from .noise_suppression_state import NoiseSuppressionState
from .limiter_state import LimiterState
from .deesser_state import DeEsserState
from .compressor_state import CompressorState
from .gate_state import GateState
from .level_meter import LevelMeter
from .input_analyser import InputAnalyser
from .input_preferences import (
    InputPreferences,
    RouteSave,
    is_valid_channel_mode,
    is_valid_cleanup_mode,
)
from .health import (
    READINGS_UNAVAILABLE,
    Chip,
    HealthMonitor,
    HealthView,
    health_summary,
)
from .calibration_dialog import CalibrationDialog
from .latency_calibration_dialog import (
    LatencyCalibrationDialog,
    LatencyCalibrationLoadError,
    engine_config_signature,
)
from .voice_setup_dialog import VoiceSetupDialog
from .first_run_setup_dialog import FirstRunSetupDialog, FirstRunSetupLoadError
from .app_bootstrap import run_qt_app
from .device_selection import (
    OWN_MICROPHONE_MESSAGE,
    OwnMicrophoneError,
    default_device_index,
    find_identity_index,
    identity_is_persistable,
    is_virtual_cable_name,
    note_own_microphone_refusal,
    own_microphone_diagnostics,
    preferred_output_index,
    records_own_microphone,
)
from .capture_session import recovery_paused, selected_device_identities
from .engine_session import (
    AudioBorrowed,
    AudioReleased,
    BackgroundStopFailed,
    ControlsChanged,
    EngineSession,
    InputSwitchRefused,
    MuteApplied,
    QuitChoice,
    RestartFailed,
    Restarted,
    Route,
    SessionView,
    Started,
    StartFailed,
    StopFailed,
    Stopped,
    StopSource,
)
from .engine_tasks import EngineTasks, attempt
from .theme import contrast_theme_changed, muted_icon
from .tray import QSystemTrayIcon, TrayIcon, tray_available
from .quick_scene import DialogCode, SceneDialog, open_dialogs
from .overview_presentation import NO_MIC_REASON
from .processing_mode_state import ProcessingModeState
from .undo_chip import UndoChip
from .processing_configuration import (
    CONFIGURATION_MUTE,
    LoadOutcome,
    LoadStatus,
    PresetOrigin,
    ProcessingConfiguration,
    StageStates,
)
from .shell_specs import (
    ACTION_SPECS,
    CHOICE_SPECS,
    HEALTH_DECISION_KEYS,
    HEALTH_LAYOUT_KEYS,
    PROCESSING_MODE_OPTIONS,
    TEXT_SPECS,
)
from .startup_presets import (
    STARTUP_CUSTOM_PREFIX,
    STARTUP_CUSTOM_FILE_PREFIX,
    refusal_reason_for_preset_id,
    route_preset_selection as _route_custom_preset_selection,
    startup_builtin_id as _startup_builtin_id,
    startup_custom_file_id as _startup_custom_file_id,
    startup_preset_display_name as _startup_preset_display_name,
    startup_preset_selection as _startup_preset_selection,
)
from .desktop_integration import (
    GlobalMuteHotkey,
    MuteHotkeyField,
    activate_window,
    build_tray_tooltip,
    show_in_state,
)
from ..config_parts.app_config import MUTE_HOTKEY_MODES
from . import login_startup
from .. import AudioProcessor, __version__, list_input_devices, list_output_devices
from ..runtime_snapshot import RuntimeSnapshot
from ..diagnostics_export import (
    build_diagnostics_snapshot,
    diagnostics_filename,
    sanitize_setup_result,
    write_diagnostics_snapshot,
)
from ..config import (
    LAST_CONVERTING_VERSION,
    PRESET_FORMAT_VERSION,
    Preset,
    DeviceIdentity,
    PresetValidationError,
    find_presets_refused_for_age,
    save_preset,
    load_preset,
    import_preset,
    get_presets_dir,
    list_presets,
    BUILTIN_PRESETS,
    save_config,
    load_config,
    build_device_route_key,
    DevicePresetBinding,
    build_input_device_preference_key,
    coerce_device_identity,
    legacy_latency_profile_key,
    LatencyCalibrationProfile,
)

if TYPE_CHECKING:
    from .compact_window import CompactWindow


# Enable debug logging
DEBUG = False
logger = logging.getLogger(__name__)

DEFAULT_MUTE_HOTKEY = "Ctrl+Alt+M"
# The mute owner a held global shortcut takes; letting go of it leaves the user's own mute alone.
HOLD_MUTE_REASON = "mute_hotkey_hold"
MUTE_HOTKEY_MODE_LABELS = {"toggle": "Toggle mute", "hold": "Hold to mute"}
HOLD_NEEDS_PORTAL = "Hold to mute needs the desktop's shortcut portal; the --toggle-mute command only toggles."
SAVED_ROUTE_NO_MICROPHONE = "no microphone is available"
# The StatusNotifierItem tray host on Linux panels; Qt's tray icon needs one.
TRAY_HOST_SERVICE = "org.kde.StatusNotifierWatcher"
TRAY_HOST_RETRIES = 10
DEFAULT_WINDOW_WIDTH = 1440
DEFAULT_WINDOW_HEIGHT = 960
MINIMUM_WINDOW_WIDTH = 900
MINIMUM_WINDOW_HEIGHT = 640
# The pages in navigation order; the shared page state and the page stack follow it.
PAGE_NAMES = ("Overview", "Health", "Settings", "Equalizer")
# The summary while the stream runs but its counters could not be judged this tick.
HEALTH_NOT_READ = "Health: --"
# Keeps the message box on the screen for a folder full of old presets.
MAX_LISTED_REFUSED_PRESETS = 20
NO_DESTINATION_WARNING = "Warning: No output device is selected. Choose one in the Output list, then press Start."
NO_INPUT_PLACEHOLDER = "Nothing to select yet"
NO_MIC_START_TIP = "Start audio, no microphone to start from"
# Windows allows a program a few seconds to end a session, and the save comes after this wait.
ENGINE_CALL_WAIT_MS = 3_000
# Set on the app while Qt asks to commit data for a sign-out or shutdown; the dialogs read it too.
SESSION_ENDING_PROPERTY = "audioforge_session_ending"
SAVE_PROBLEM = "Settings could not be saved, so recent changes may be lost when AudioForge closes."


def _session_is_ending() -> bool:
    app = QGuiApplication.instance()
    return app is not None and bool(app.property(SESSION_ENDING_PROPERTY))


def _end_session_query() -> None:
    app = QGuiApplication.instance()
    if app is not None:
        app.setProperty(SESSION_ENDING_PROPERTY, False)


def _device_label(identity: DeviceIdentity, devices: list) -> str:
    """A picker label; the pickers cut it off at the end, so the markers come before the name."""
    ordinal = identity.name_ordinal
    twin = f"[#{ordinal + 1}] " if ordinal is not None and sum(
        item.name == identity.name for item in devices
    ) > 1 else ""
    return twin + ("(Default) " if identity.is_default else "") + identity.name


def _list_devices() -> tuple[Any, Any]:
    """Both device lists, or for each the exception that stopped it; the worker runs this."""
    return attempt(list_input_devices), attempt(list_output_devices)


def _level_reading(processor, name: str) -> float | None:
    """One finite number from the audio engine, or ``None`` when it cannot be read."""
    try:
        value = float(getattr(processor, name)())
    except (AttributeError, OSError, RuntimeError, TypeError, ValueError, OverflowError):
        return None
    return value if math.isfinite(value) else None


def _set_checked_quietly(action: QAction, checked: bool) -> None:
    """Check or clear ``action`` without running its toggled handler; the Settings row still follows."""
    action.blockSignals(True)
    action.setChecked(checked)
    action.blockSignals(False)
    action.changed.emit()  # the Settings row follows changed(), which the block suppressed


def _exec_and_release(dialog: SceneDialog) -> int:
    """Run a modal dialog, then release its window, which would otherwise outlive the run."""
    try:
        return dialog.exec()
    finally:
        dialog.deleteLater()


def _fit_window_geometry_to_screens(
    geometry: dict[str, int] | None,
    available_geometries: list[QRect],
) -> QRect | None:
    """Fit restored geometry entirely inside one available screen."""
    screens = [QRect(rect) for rect in available_geometries if not rect.isEmpty()]
    if not screens:
        return None

    if geometry is None:
        target = screens[0]
        width = min(DEFAULT_WINDOW_WIDTH, target.width())
        height = min(DEFAULT_WINDOW_HEIGHT, target.height())
        return QRect(
            target.x() + (target.width() - width) // 2,
            target.y() + (target.height() - height) // 2,
            width,
            height,
        )

    requested = QRect(
        int(geometry["x"]),
        int(geometry["y"]),
        int(geometry["width"]),
        int(geometry["height"]),
    )
    intersection_areas = []
    for screen in screens:
        intersection = requested.intersected(screen)
        intersection_areas.append(intersection.width() * intersection.height())
    target_index = max(range(len(screens)), key=intersection_areas.__getitem__)
    has_visible_area = intersection_areas[target_index] > 0
    target = screens[target_index] if has_visible_area else screens[0]

    minimum_width = min(MINIMUM_WINDOW_WIDTH, target.width())
    minimum_height = min(MINIMUM_WINDOW_HEIGHT, target.height())
    width = min(max(requested.width(), minimum_width), target.width())
    height = min(max(requested.height(), minimum_height), target.height())

    if not has_visible_area:
        x = target.x() + (target.width() - width) // 2
        y = target.y() + (target.height() - height) // 2
    else:
        x = min(max(requested.x(), target.x()), target.x() + target.width() - width)
        y = min(max(requested.y(), target.y()), target.y() + target.height() - height)
    return QRect(x, y, width, height)


class _WindowPresetLibrary:
    """The presets on disk and the built-in ones, as the processing configuration reads them."""

    def builtin(self, key: str) -> Preset | None:
        return BUILTIN_PRESETS.get(key)

    def custom(self) -> list[tuple[str, Path]]:
        return list_presets()

    def read(self, path: Path) -> Preset:
        return load_preset(path)

    def exists(self, path: Path) -> bool:
        return path.exists()


class _WindowConfigurationHost:
    """What the processing configuration borrows from the window: mute, mode, calibration evidence."""

    def __init__(self, window: "MainWindow") -> None:
        self._window = window

    def hold_mute(self, reason: str, on: bool) -> bool:
        """The one way the configuration's output mute reaches the window's mute state."""
        window = self._window
        window.set_temporary_output_mute(on, reason)
        return not window.engine_session.view.mute_error

    def mute_held(self, reason: str) -> bool:
        return reason in self._window.engine_session.view.mute_reasons

    def audio_running(self) -> bool:
        return self._window.processor.is_running()

    def stop_audio(self) -> None:
        self._window._stop_audio_on_worker()

    def processing_mode(self) -> str:
        return self._window._processing_mode()

    def set_processing_mode(self, mode: str) -> None:
        self._window._set_processing_mode(mode)

    def calibration_context_key(self) -> str | None:
        return self._window._calibration_context_key()

    def sync_calibration_evidence(self, *, force_reset: bool = False) -> None:
        self._window._sync_calibration_evidence(force_reset=force_reset)

    def show_status(self, text: str, timeout_ms: int) -> None:
        self._window.status_message.showMessage(text, timeout_ms)

    def configuration_changed(self) -> None:
        self._window._update_session_summary()
        self._window._update_history_actions()


class MainWindow(QQuickView):
    """Main application window for AudioForge: the Qt Quick window of the main scene.

    It keeps the name it had as a widget window, as the bootstrap, the dialogs and the tests
    know it. When Qt Quick cannot draw, a widget screen (quick_error_screen.py) stands in for
    it; the window calls below then act on that screen.
    """

    _update_check_ready = Signal(object, bool)

    # TextState fields are Qt properties, which type checkers cannot read.
    shell_texts: dict[str, Any]
    input_choice: ChoiceState
    output_choice: ChoiceState
    processing_mode_choice: ChoiceState
    input_channel_mode_choice: ChoiceState
    input_cleanup_mode_choice: ChoiceState
    refresh_btn_action: QAction
    start_btn_action: QAction
    stop_btn_action: QAction
    restart_audio_btn_action: QAction
    choose_microphone_btn_action: QAction
    user_mute_checkbox_action: QAction
    start_menu_action: QAction
    stop_menu_action: QAction
    _undo_auto_eq_button_action: QAction
    redo_button_action: QAction
    test_sound_button_action: QAction
    auto_eq_button_action: QAction
    auto_voice_setup_button_action: QAction
    HEALTH_PAGE_INDEX = 1
    SETTINGS_PAGE_INDEX = 2
    EQUALIZER_PAGE_INDEX = 3
    _stop_box: dialogs.MessageDialog | None = None  # the open Stop question, for a stop that happens meanwhile
    error_screen: Any = None  # set on the instance only when Qt Quick cannot render

    def __init__(self, *, login_startup: bool = False):
        super().__init__()
        self.setTitle("AudioForge - Microphone Audio Processor")
        # The commands whose shortcuts work anywhere in the window (the scene's Shortcuts, or
        # the error screen's actions); no menu bar holds them.
        self.window_actions: list[QAction] = []
        # The restored size and place, kept while the window is neither maximized nor minimized.
        self._normal_geometry = QRect()
        for changed in (self.xChanged, self.yChanged, self.widthChanged, self.heightChanged):
            changed.connect(self._note_normal_geometry)
        self.windowStateChanged.connect(self._on_window_state_changed)

        # Create audio processor
        self.processor = AudioProcessor()
        self._engine = EngineTasks(self)
        # Owns Start, Stop, recovery and the output mute; the window redraws from its views.
        self.engine_session = EngineSession(self.processor, self._engine, self)
        # The Input list's label of the microphone a switch from the Overview could not start
        # on, until a start works or another input is picked; the Overview says so meanwhile.
        self._failed_switch_device = ""
        stop_audio = self._stop_audio_on_worker
        self.limiter_state = LimiterState(self.processor, self, stop_audio=stop_audio)
        self.deesser_state = DeEsserState(self.processor, self, stop_audio=stop_audio)
        self.compressor_state = CompressorState(self.processor, self, stop_audio=stop_audio)
        self.gate_state = GateState(self.processor, self, stop_audio=stop_audio)
        self.eq_state = EQState(self.processor, self, stop_audio=stop_audio)
        self.noise_suppression_state = NoiseSuppressionState(self.processor, self, stop_audio=stop_audio)
        self.processing_meters = ProcessingMeters(self.processor, self.gate_state, self)
        self.input_meter = LevelMeter("IN", show_scale=True, name="Input level meter", parent=self)
        self.output_meter = LevelMeter("OUT", show_scale=True, name="Output level meter", parent=self)
        # Load configuration
        self.config = load_config()
        self._login_startup = login_startup
        self._login_startup_deadline: float | None = None
        self._login_startup_next_retry = 0.0
        self._login_startup_message = ""
        # Whether the last device listing worked and held no input.
        self._input_listing_empty = False
        # Capture the persisted IDs before normal UI restoration can enrich a
        # name-only selection from today's enumeration.
        self._login_startup_route = (
            self.config.last_input_device_identity, self.config.last_output_device_identity
        )
        self._startup_restore_ready = False

        # Bounded settings history with transient calibration evidence;
        # live audio buffers and realtime processor state stay out.
        self._history_timer = QTimer(self)
        self._history_timer.setSingleShot(True)
        self._history_timer.setInterval(250)
        self._configuration_host = _WindowConfigurationHost(self)
        self.configuration = ProcessingConfiguration(
            StageStates(
                gate=self.gate_state, eq=self.eq_state, noise_suppression=self.noise_suppression_state,
                deesser=self.deesser_state, compressor=self.compressor_state, limiter=self.limiter_state,
            ),
            self.config,
            host=self._configuration_host,
            library=_WindowPresetLibrary(),
            confirm_unsaved=self._ask_to_save_sound_changes,
            debouncer=self._history_timer,
            save_config=self._save_config_safely,
        )
        self._history_timer.timeout.connect(self.configuration.commit_edit)
        self.history_chip = UndoChip(self, self.configuration)
        self._undo_action = None
        self._redo_action = None
        self._calibration_dialog_open = False
        self._processing = False
        self.health_monitor = HealthMonitor()
        # The latest Voice Setup or Auto-EQ outcome, kept for the diagnostics export.
        self.last_setup_result: dict | None = None
        # Why the Qt Quick view could not run, while the error screen shows; the
        # packaged smoke test and the diagnostics export read it.
        self.quick_view_failure: str | None = None
        self.quick_view_graphics_api = "not_applicable"
        self.single_instance = None  # set by the app bootstrap; the relaunch releases it
        self._problems: dict[str, str] = {}  # on the warning banner until resolved
        self._quitting = False
        self._quit_dont_ask = False
        self._tray_icon: TrayIcon | None = None
        self._tray_host_watcher: QObject | None = None  # Linux: waits for a late panel
        self._tray_host_retries = 0
        self._tray_icons: tuple[QIcon, QIcon] = (QIcon(), QIcon())  # heard, muted
        self._tray_mute_action: QAction | None = None
        self._mute_hotkey: GlobalMuteHotkey | None = None
        self._close_to_tray_action: QAction | None = None
        self._mute_hotkey_action: QAction | None = None
        # The key the switch turns on: the saved one, or the last one chosen while it was off.
        self._mute_hotkey_key = self.config.mute_hotkey or DEFAULT_MUTE_HOTKEY
        self.mute_hotkey_field = MuteHotkeyField(
            self, self._mute_hotkey_key,
            on_capture=self._on_mute_hotkey_capture, on_chosen=self._choose_mute_hotkey,
        )
        # Made the first time it opens (compact_window.py); it reads the scene's own model.
        self.compact_window: "CompactWindow | None" = None
        # The state to put this window back in when the compact window closes; None keeps it hidden.
        self._compact_return_state: Qt.WindowState | None = None

        # Shared state first: the view only renders it.
        self._setup_shell_models()
        self.deesser_state.changed.connect(self._show_deesser_auto_hint)
        self._show_deesser_auto_hint()
        self._setup_menubar()
        self._setup_options_menu()
        self.engine_session.changed.connect(self._on_session_changed)
        for state in (self.limiter_state, self.deesser_state, self.compressor_state, self.gate_state, self.eq_state, self.noise_suppression_state):
            state.writeFailed.connect(
                lambda message: self.status_message.showMessage(message, 7000)
            )
            state.recoveryFailed.connect(
                lambda _message: self.engine_session.hold_mute("configuration", True)
            )
        for state in (self.limiter_state, self.deesser_state, self.compressor_state, self.eq_state):
            state.set_settings({})
        try:
            self.gate_state.set_settings({})
        except RuntimeError:
            logger.exception("Initial gate settings could not be applied")

        # Before the scene, so a screen that stands in for it takes the same size and place.
        self._apply_initial_window_geometry()
        self._finish_shell()
        self._setup_desktop_integration()
        self.engine_session.set_user_muted(bool(self.config.user_muted))

        # Populate device lists
        self._refresh_devices()

        self.input_choice.changed.connect(self._on_input_list_changed)
        # Connect device change signals for persistence
        self.input_choice.currentIndexChanged.connect(
            lambda _index: self._on_device_changed(self.input_choice)
        )
        self.output_choice.currentIndexChanged.connect(
            lambda _index: self._on_device_changed(self.output_choice)
        )
        self.monitor_choice.currentIndexChanged.connect(self._on_monitor_device_changed)
        self._apply_monitor_gain(self.config.monitor_volume)
        self.input_channel_mode_choice.currentIndexChanged.connect(
            self._on_input_channel_mode_changed
        )
        self.input_cleanup_mode_choice.currentIndexChanged.connect(
            self._on_input_cleanup_mode_changed
        )

        # Restore settings from config
        self._restore_from_config()
        self.configuration.start_history()
        self._show_config_banner()
        if self.config.load_warning:
            warning = self.config.load_warning
            QTimer.singleShot(
                0,
                lambda: self.status_message.showMessage(warning),
            )
        self._pending_update_release: update_check.ReleaseInfo | None = None
        self._update_check_in_flight = False
        self._update_check_retry_after = 0.0
        self._update_check_ready.connect(self._on_update_check_result)
        if not self._login_startup:
            QTimer.singleShot(0, self._maybe_show_first_run_setup)
            # A login launch starts audio itself, so only a normal launch asks.
            QTimer.singleShot(0, self._maybe_start_audio_on_open)
        QTimer.singleShot(
            5000 if self._login_startup else 1500,
            self._start_background_update_check,
        )
        # Re-check periodically for long-running tray sessions (24h throttle lives
        # inside _start_background_update_check via update_check.should_check_now).
        self._update_check_timer = QTimer(self)
        self._update_check_timer.setInterval(6 * 60 * 60 * 1000)
        self._update_check_timer.timeout.connect(self._start_background_update_check)
        self._update_check_timer.start()

        # Meter update timer (60 FPS)
        self.meter_timer = QTimer(self)
        self.meter_timer.timeout.connect(self._update_meters)
        self.meter_timer.setInterval(16)
        self._sync_meter_timer()

        # Slower diagnostics/recovery service timer.
        self.diagnostics_timer = QTimer(self)
        self.diagnostics_timer.timeout.connect(self._update_diagnostics)
        self.diagnostics_timer.start(250)

    def _apply_initial_window_geometry(self) -> None:
        primary_screen = QGuiApplication.primaryScreen()
        ordered_screens = []
        if primary_screen is not None:
            ordered_screens.append(primary_screen)
        ordered_screens.extend(
            screen
            for screen in QGuiApplication.screens()
            if screen is not primary_screen
        )
        # setGeometry() places the client area; leave room for the title bar.
        # The frame margins are known once the native window exists.
        self.create()
        frame = self.frameMargins()
        fitted = _fit_window_geometry_to_screens(
            self.config.window_geometry,
            [screen.availableGeometry().marginsRemoved(frame) for screen in ordered_screens],
        )
        if fitted is None:
            self.setMinimumSize(QSize(MINIMUM_WINDOW_WIDTH, MINIMUM_WINDOW_HEIGHT))
            self.resize(DEFAULT_WINDOW_WIDTH, DEFAULT_WINDOW_HEIGHT)
            self._normal_geometry = self.geometry()
            return

        self.setMinimumSize(QSize(
            min(MINIMUM_WINDOW_WIDTH, fitted.width()),
            min(MINIMUM_WINDOW_HEIGHT, fitted.height()),
        ))
        self.setGeometry(fitted)
        self._normal_geometry = QRect(fitted)
        saved = self.config.window_geometry
        if saved is not None:
            geometry = {
                "x": fitted.x(),
                "y": fitted.y(),
                "width": fitted.width(),
                "height": fitted.height(),
            }
            if saved.get("maximized"):
                geometry["maximized"] = True
                self.setWindowState(Qt.WindowState.WindowMaximized)
            self.config.window_geometry = geometry

    def _on_page_changed(self, index: int) -> None:
        if index != self.EQUALIZER_PAGE_INDEX:
            self._clear_input_analyser()
        # The shortcut can be removed or disabled outside the app.
        if index == self.SETTINGS_PAGE_INDEX and hasattr(self, "_login_startup_action"):
            self._refresh_login_startup_action()
            for row in self._settings_value_rows:
                row.changed.emit()

    def _settings_card(self, title: str, menu: ActionMenu, *, skip: ActionMenu | None = None) -> dict:
        """List a menu's entries as the rows the settings page shows: switches, actions and submenus."""

        rows = []
        for action in menu.actions():
            submenu = menu.submenu(action)
            if action.isSeparator() or (skip is not None and submenu is skip):
                continue
            value = self._settings_choice_values.get(submenu) if submenu is not None else None
            proxy = ActionControl(action, self, menu=submenu, value=value)
            if value is not None and submenu is not None:
                submenu.triggered.connect(proxy.changed)
                self._settings_value_rows.append(proxy)
            rows.append({"kind": "menu" if submenu is not None else "toggle" if action.isCheckable() else "action",
                         "label": "", "proxy": proxy})
        return {"title": title.upper(), "rows": rows}

    def _setup_shell_models(self) -> None:
        """Create the state the view renders; workflows own it outside the view."""
        self.shell_texts = {
            key: TextState(self, text=spec.text, name=spec.name, tip=spec.tip, shown=spec.shown, alert=spec.alert)
            for key, spec in TEXT_SPECS.items()
        }
        identity = self.configuration.identity
        self.shell_texts["preset_status_label"].update(
            data={"name": identity.name, "modified": identity.modified},
        )
        self.status_message = StatusState(
            self, f"Sample Rate: {self.processor.sample_rate()} Hz | Status: Ready"
        )
        self._reset_health_labels()
        self.eq_presentation = EQPresentation(self.eq_state, self)
        self.input_analyser = InputAnalyser(self.eq_presentation.graph_model)

        for key, choice_spec in CHOICE_SPECS.items():
            state = ChoiceState(self, name=choice_spec.name, tip=choice_spec.tip, locked_tip=choice_spec.locked_tip)
            for label, data in choice_spec.options:
                state.addItem(label, data)
            setattr(self, key + "_choice", state)
        self.processing_mode_state = ProcessingModeState(
            self.processor,
            self.processing_mode_choice,
            hold_mute=lambda muted: self.set_temporary_output_mute(muted, "processing_mode_error"),
            show_status=self._configuration_host.show_status,
            on_changed=lambda: self._update_session_summary(),
        )
        self.processing_mode_choice.currentIndexChanged.connect(self._on_processing_mode_changed)

        commands = {
            "refresh_btn": self._on_refresh_clicked, "start_btn": self._on_start_clicked,
            "stop_btn": self._on_stop_clicked, "restart_audio_btn": self._on_restart_audio_clicked,
            "_undo_auto_eq_button": self.undo_configuration,
            "redo_button": self.redo_configuration, "test_sound_button": self._on_test_my_sound_clicked,
            "auto_eq_button": self._on_auto_eq_clicked,
            "auto_voice_setup_button": self._on_auto_voice_setup_clicked,
            "user_mute_checkbox": self._on_user_mute_toggled,
        }
        # Lists the Input picker's own devices each time it opens.
        self.choose_microphone_menu = ActionMenu("Choose microphone", self)
        self.choose_microphone_menu.aboutToShow.connect(self._refresh_choose_microphone_menu)
        # Buttons that open a menu run no command of their own.
        self.action_menus = {"choose_microphone_btn": self.choose_microphone_menu}
        for key, action_spec in ACTION_SPECS.items():
            action = QAction(action_spec.text, self)
            action.setToolTip(action_spec.tip)
            action.setEnabled(action_spec.enabled)
            action.setCheckable(action_spec.checkable)
            if key == "user_mute_checkbox":
                action.setChecked(bool(self.config.user_muted))
            setattr(self, key + "_action", action)
            if key not in self.action_menus:
                (action.toggled if action_spec.checkable else action.triggered).connect(commands[key])
        self.shell_page = PageState(self, len(PAGE_NAMES))
        self.shell_page.selected.connect(self._on_page_changed)
        self.monitor_choice = ChoiceState(
            self,
            name="Headphones for Listen to myself",
            tip="Choose headphones or speakers to hear your processed voice while Output stays routed to Discord.",
        )
        self.monitor_toggle_action = QAction("Listen to myself", self)
        self.monitor_toggle_action.setCheckable(True)
        self.monitor_toggle_action.setChecked(False)
        self.monitor_toggle_action.setEnabled(False)
        self.monitor_toggle_action.setToolTip(
            "Hear your processed voice live in headphones while keeping Output routed to Discord."
        )
        self.monitor_toggle_action.toggled.connect(self._on_monitor_toggled)
        self.monitor_volume_state = RangeState(
            self,
            minimum=0.0,
            maximum=100.0,
            value=round(float(getattr(self.config, "monitor_volume", 0.8)) * 100.0),
            step=5.0,
            name="Monitor volume",
            tip="Headphone volume for Listen to myself.",
        )
        self.monitor_volume_state.valueChanged.connect(self._on_monitor_volume_changed)
        self.monitor_volume_state.commitRequested.connect(self._on_monitor_volume_committed)
        self.monitor_status_text = TextState(self, text="", name="Monitor status")

    def _finish_shell(self) -> None:
        """Own the menu actions, then show the Qt Quick view or the error screen."""

        from .compact_window import COMPACT_SHORTCUT
        from .quick_shell import install_quick_shell

        # The menus' shortcuts work anywhere in the window, as a menu bar's did.
        for menu in (self._file_menu, self._edit_menu, self.presets_menu, self._help_menu, self._options_menu):
            self.window_actions.extend(
                action for action in menu.actions() if not action.shortcut().isEmpty()
            )
        # The tray menu holds it too; the shortcut belongs to this window, not the desktop.
        self.compact_window_action = QAction("Compact window", self)
        self.compact_window_action.setShortcut(COMPACT_SHORTCUT)
        self.compact_window_action.setAutoRepeat(False)
        self.compact_window_action.setToolTip("Show a small window to keep beside a call")
        self.compact_window_action.triggered.connect(self._open_compact_window)
        self.window_actions.append(self.compact_window_action)

        # Rows that open a menu of choices show the choice that is current.
        def checked(menu: ActionMenu, *, skip: QAction | None = None) -> Callable[[], str]:
            return lambda: next(
                (plain_label(a.text()) for a in menu.actions() if a.isChecked() and a is not skip), ""
            )

        self._settings_choice_values = {
            self._startup_preset_menu: checked(self._startup_preset_menu),
            self._device_preset_menu: checked(
                self._device_preset_menu, skip=self.auto_apply_device_presets_action
            ),
            self._mute_hotkey_mode_menu: checked(self._mute_hotkey_mode_menu),
        }
        self._settings_value_rows: list[ActionControl] = []
        # The tray submenu is mostly switches, so it gets a card of its own.
        tray_card = self._settings_card("Tray and background", self._tray_background_menu)
        # Recording a key needs the page, so this row has no menu entry; it follows the switch.
        switch_row = next(
            index for index, row in enumerate(tray_card["rows"]) if row["proxy"].action is self._mute_hotkey_action
        )
        tray_card["rows"].insert(
            switch_row + 1, {"kind": "hotkey", "label": "", "proxy": self.mute_hotkey_field}
        )
        self.shell_settings_cards = [
            self._settings_card("Options", self._options_menu, skip=self._tray_background_menu),
            tray_card,
            self._settings_card("Help", self._help_menu),
        ]
        install_quick_shell(self)

    def _set_health_chip(self, key: str, text: str, state: str) -> None:
        self.shell_texts[key].update(text=text, status=state)

    def _reset_health_labels(self, *, running: bool = False) -> None:
        """Clear every Health reading; ``running`` says the stream is up but has no summary yet."""
        startup_message = self.__dict__.get("_login_startup_message", "")
        idle_summary = HEALTH_NOT_READ if running else TEXT_SPECS["health_summary_label"].text
        self._set_health_chip(
            "health_summary_label",
            startup_message or idle_summary,
            "warn" if startup_message else "idle",
        )
        for key in HEALTH_DECISION_KEYS + HEALTH_LAYOUT_KEYS:
            self._set_health_chip(key, TEXT_SPECS[key].text, "idle")
        # What the last reading explained must not outlive it.
        self.shell_texts["health_advice_label"].update(text=TEXT_SPECS["health_advice_label"].text)
        self._set_health_chip("latency_readout_label", TEXT_SPECS["latency_readout_label"].text, "idle")
        for key in (
            "health_summary_label", "recovery_diag_label", "dropped_label", "latency_label", "latency_readout_label",
        ):
            self.shell_texts[key].update(tip=TEXT_SPECS[key].tip)

    def _select_input_channel_mode(self, mode: str) -> None:
        target = mode if is_valid_channel_mode(mode) else "phase_safe_mono"
        index = self.input_channel_mode_choice.findData(target)
        self.input_channel_mode_choice.setCurrentIndex(index if index >= 0 else 0)

    def _apply_input_channel_mode(self, mode: str) -> None:
        target = mode if is_valid_channel_mode(mode) else "phase_safe_mono"
        try:
            if hasattr(self.processor, "set_input_channel_mode"):
                self.processor.set_input_channel_mode(target)
        except Exception:
            logger.warning("Failed to apply input channel mode", exc_info=True)

    def _select_input_cleanup_mode(self, mode: str) -> None:
        target = mode if is_valid_cleanup_mode(mode) else "off"
        index = self.input_cleanup_mode_choice.findData(target)
        self.input_cleanup_mode_choice.setCurrentIndex(index if index >= 0 else 0)

    def _apply_input_cleanup_mode(self, mode: str) -> None:
        target = mode if is_valid_cleanup_mode(mode) else "off"
        try:
            if hasattr(self.processor, "set_input_cleanup_mode"):
                self.processor.set_input_cleanup_mode(target)
        except Exception:
            logger.warning("Failed to apply input cleanup mode", exc_info=True)

    def _processing_mode(self) -> str:
        """Return the selected mode."""
        return self.processing_mode_state.selected()

    def _set_processing_mode(self, mode: str, *, notify: bool = False) -> None:
        self.processing_mode_state.select(mode, notify=notify)

    def _on_processing_mode_changed(self, _index: int) -> None:
        if self.processing_mode_state.choose():
            self.configuration.note_edit()

    def set_temporary_output_mute(
        self, muted: bool, reason: str = "calibration"
    ) -> None:
        """Set one temporary mute owner; releasing it never changes user mute."""
        self.engine_session.hold_mute(reason, muted)

    def _on_user_mute_toggled(self, checked: bool) -> None:
        self.engine_session.set_user_muted(checked)
        saved = False
        if self.__dict__.get("config") is not None:
            self.config.user_muted = bool(checked)
            saved = self._save_config_safely()
        mute = self.engine_session.view
        if mute.mute_error:
            message = "Output mute change could not be applied"
            if saved:
                message += "; preference saved for the next start"
        elif mute.mute_requested:
            message = "Output muted"
        else:
            message = "Output unmuted"
        if not saved:
            message += "; preference could not be saved"
        self.status_message.showMessage(message, 6000 if not saved else 3000)

    def _show_deesser_auto_hint(self) -> None:
        """Tell the de-esser inspector why Threshold and Ratio are dimmed."""
        self.shell_texts["deesser_auto_hint"].update(shown=bool(self.deesser_state.get_settings()["auto_enabled"]))

    def _update_session_summary(self) -> None:
        """Keep the compact route/preset/transmission summary current."""
        # The shared state this reads exists once _setup_shell_models has built the route choices.
        if "output_choice" not in self.__dict__:
            return
        input_name = self._device_name_from_identity(
            self._combo_device_identity(self.input_choice)
        ) or "Default input"
        output_name = self._device_name_from_identity(
            self._combo_device_identity(self.output_choice)
        ) or "Select a destination"
        self.shell_texts["route_status_label"].update(text=f"Route: {input_name} -> {output_name}")
        identity = self.configuration.identity
        state = "unsaved changes" if identity.modified else "saved"
        self.shell_texts["preset_status_label"].update(
            text=f"Preset: {identity.name or 'Default'} ({state})",
            data={"name": identity.name, "modified": identity.modified},
        )
        running = bool(getattr(self, "processor", None) and self.processor.is_running())
        mode = self._processing_mode()
        mode_label = next(label for label, value in PROCESSING_MODE_OPTIONS if value == mode)
        transmission = f"{'Running' if running else 'Stopped'} / {mode_label}"
        mute = self.engine_session.view
        muted = mute.output_muted
        pending = mute.mute_error
        if pending:
            transmission += " / Mute pending"
        elif muted:
            transmission += " / Muted"
        # The status dot follows this state: green while heard, amber while muted.
        self.shell_texts["transmission_status_label"].update(
            text=f"Transmission: {transmission}",
            status="idle" if not running else "warn" if muted or pending else "ok",
        )
        self.output_meter.set_muted(muted)
        tray = self.__dict__.get("_tray_icon")
        if tray is not None:
            tray_muted = mute.mute_requested
            tooltip = build_tray_tooltip(
                processing=running,
                muted=tray_muted,
                health=self.shell_texts["health_summary_label"].text.removeprefix("Health: "),
                route=(input_name, output_name),
            )
            # This runs every diagnostics tick; each assignment is a shell notification.
            if tooltip != self.__dict__.get("_tray_tooltip"):
                self._tray_tooltip = tooltip
                tray.setToolTip(tooltip)
            if tray_muted != self.__dict__.get("_tray_icon_muted", False):
                self._tray_icon_muted = tray_muted
                tray.setIcon(self._tray_icons[tray_muted])
        if self.configuration.history_started and not self.__dict__.get("_calibration_dialog_open"):
            self._refresh_calibration_status()

    def _refresh_calibration_status(self) -> None:
        from .calibration_history import calibration_summary

        self.shell_texts["calibration_status_label"].update(text=calibration_summary(self))

    def _sync_calibration_evidence(self, *, force_reset: bool = False) -> None:
        """Apply calibration-derived DSP state after an explicit state change.

        Rendering calibration status is deliberately read-only. This method is
        called by configuration and route commands so a matching capture keeps
        its noise reference after a tone edit, while a changed route or
        correction clears it explicitly.
        """
        if self.__dict__.get("_calibration_dialog_open") or self.configuration.replaying:
            return
        if not hasattr(self, "config") or not hasattr(self, "compressor_state"):
            return
        from .calibration_history import current_calibration

        records = getattr(self.config, "calibration_results", ())
        if not records:
            if not force_reset and not self.__dict__.get(
                "_persisted_calibration_active", False
            ):
                return
            result = None
        else:
            result = current_calibration(self, "full_voice_setup")
        reliability = result.noise_reference_reliability if result is not None else 0.0
        current = self.compressor_state.get_settings(
            include_calibration=True
        )
        current_reliability = current["noise_reference_reliability"]
        if current_reliability != reliability:
            self.compressor_state.set_settings(
                {"noise_reference_reliability": reliability}
            )
        self._persisted_calibration_active = result is not None

    def _save_config_safely(self) -> bool:
        """Persist config without letting a write failure disrupt the UI."""
        try:
            saved = bool(save_config(self.config))
        except Exception:
            logger.warning("Could not save AudioForge configuration", exc_info=True)
            saved = False
        self._set_problem("save", None if saved else SAVE_PROBLEM)
        return saved

    def _set_problem(self, key: str, message: str | None) -> None:
        """Keep a settings or startup problem on the warning banner until it is resolved."""
        if "shell_texts" not in self.__dict__:  # the banner exists once _setup_shell_models has run
            return
        if message:
            self._problems[key] = message
        else:
            self._problems.pop(key, None)
        self._show_config_banner()

    def _report_problem(self, key: str, message: str, timeout: int = 0) -> None:
        self.status_message.showMessage(message, timeout)
        self._set_problem(key, message)

    def _report_preset_problem(
        self, key: str, preset_id: str, message: str, timeout: int = 0
    ) -> None:
        """A problem that ends when preset ``preset_id`` loads, not when any preset does."""
        self.__dict__.setdefault("_failed_presets", {})[key] = preset_id
        self._report_problem(key, message, timeout)

    def _show_config_banner(self) -> None:
        text = "\n".join(filter(None, (self.config.load_warning, *self._problems.values())))
        self.shell_texts["config_warning_banner"].update(text=text, shown=bool(text))

    def _save_ui_state(self) -> bool:
        saved = self._save_config_safely()
        if not saved:
            self.status_message.showMessage("Could not save window settings", 5000)
        return saved

    @staticmethod
    def _combo_device_identity(combo: ChoiceState) -> DeviceIdentity | None:
        return coerce_device_identity(combo.currentData())

    @staticmethod
    def _device_name_from_identity(identity: DeviceIdentity | None) -> str:
        return identity.name if identity is not None else ""

    @staticmethod
    def _identity_from_device_info(device: object, direction: str) -> DeviceIdentity:
        """Copy the native enumeration record into the persisted schema."""
        return DeviceIdentity(
            name=str(getattr(device, "name", "")),
            is_default=bool(getattr(device, "is_default", False)),
            endpoint_id=str(getattr(device, "endpoint_id", "") or ""),
            host_api=str(getattr(device, "host_api", "") or ""),
            direction=direction,
            sample_rate=getattr(device, "sample_rate", None),
            channels=getattr(device, "channels", None),
            name_ordinal=getattr(device, "name_ordinal", None),
        )

    @staticmethod
    def _find_combo_index_by_identity(
        combo: ChoiceState,
        identity: DeviceIdentity | None,
        *,
        allow_name_fallback: bool = False,
    ) -> int:
        return find_identity_index(
            MainWindow._combo_identities(combo),
            identity,
            allow_name_fallback=allow_name_fallback,
        )

    def _select_combo_identity(
        self,
        combo: ChoiceState,
        identity: DeviceIdentity | None,
    ) -> bool:
        index = self._find_combo_index_by_identity(combo, identity)
        if index >= 0:
            combo.setCurrentIndex(index)
            return True
        return False

    @staticmethod
    def _default_combo_index(combo: ChoiceState) -> int:
        return default_device_index(MainWindow._combo_identities(combo))

    @staticmethod
    def _preferred_output_combo_index(combo: ChoiceState) -> int:
        return preferred_output_index(MainWindow._combo_identities(combo))

    @staticmethod
    def _combo_identities(combo: ChoiceState) -> list[DeviceIdentity | None]:
        return [coerce_device_identity(combo.itemData(i)) for i in range(combo.count())]

    def _device_selection_to_name(self, combo: ChoiceState) -> str:
        identity = self._combo_device_identity(combo)
        if identity is not None:
            return identity.name
        value = combo.currentData()
        if isinstance(value, str):
            return value
        return ""

    def _current_input_preference_key(self) -> str | None:
        identity = self._combo_device_identity(self.input_choice)
        if identity is None or not identity_is_persistable(
            self._combo_identities(self.input_choice), identity
        ):
            return None
        return build_input_device_preference_key(identity)

    def _apply_input_preferences_for_current_route(self) -> None:
        preference = self.input_preferences.lookup(
            self._current_device_route_key(), self._current_input_preference_key()
        )
        self._select_input_channel_mode(preference.channel_mode)
        self._select_input_cleanup_mode(preference.cleanup_mode)
        self._apply_input_channel_mode(preference.channel_mode)
        self._apply_input_cleanup_mode(preference.cleanup_mode)
        if hasattr(self, "config"):
            self.config.input_channel_mode = preference.channel_mode
            self.config.input_cleanup_mode = preference.cleanup_mode

    def _set_route_input_preference(
        self, *, channel_mode: str, cleanup_mode: str
    ) -> bool:
        """Persist an exact-route override; return false when stable IDs are absent."""
        result = self.input_preferences.set_for_route(
            self._current_device_route_key(),
            channel_mode=channel_mode,
            cleanup_mode=cleanup_mode,
            save=self._save_config_safely,
        )
        if result is RouteSave.NOT_SAVED:
            self.status_message.showMessage("Route input settings could not be saved", 6000)
        if result is not RouteSave.SAVED:
            return False
        self._apply_input_preferences_for_current_route()
        return True

    def _save_current_route_input_preference(self, _checked: bool = False) -> bool:
        """Save the visible input controls as an exact-route override."""
        channel_mode = self.input_channel_mode_choice.currentData()
        cleanup_mode = self.input_cleanup_mode_choice.currentData()
        if not (
            isinstance(channel_mode, str) and isinstance(cleanup_mode, str)
        ):
            return False
        if self._current_device_route_key() is None:
            self.status_message.showMessage(
                "Connect devices with stable endpoint IDs before saving route input settings",
                5000,
            )
            return False
        if self._set_route_input_preference(
            channel_mode=channel_mode,
            cleanup_mode=cleanup_mode,
        ):
            self.status_message.showMessage(
                "Saved input settings for the current device route", 4000
            )
            return True
        return False

    def _setup_menubar(self):
        """The window's command menus; the scene shows Presets, the Settings page the others."""

        # File menu
        file_menu = self._file_menu = ActionMenu("&File", self)

        start_action = QAction("&Start Processing", self)
        start_action.setShortcut("Ctrl+Return")
        start_action.triggered.connect(self._on_menu_start)
        file_menu.addAction(start_action)
        self.start_menu_action = start_action

        stop_action = QAction("S&top Processing", self)
        stop_action.setShortcut("Ctrl+.")
        stop_action.triggered.connect(self._on_menu_stop)
        file_menu.addAction(stop_action)
        self.stop_menu_action = stop_action

        file_menu.addSeparator()

        exit_action = QAction("E&xit", self)
        exit_action.setShortcut("Ctrl+Q")
        exit_action.triggered.connect(self._quit_from_tray)
        file_menu.addAction(exit_action)

        # Edit menu
        edit_menu = self._edit_menu = ActionMenu("&Edit", self)

        self._undo_action = QAction("&Undo", self)
        self._undo_action.setShortcut("Ctrl+Z")
        self._undo_action.setEnabled(False)
        self._undo_action.triggered.connect(self.undo_configuration)
        edit_menu.addAction(self._undo_action)

        self._redo_action = QAction("&Redo", self)
        self._redo_action.setShortcut("Ctrl+Shift+Z")
        self._redo_action.setEnabled(False)
        self._redo_action.triggered.connect(self.redo_configuration)
        edit_menu.addAction(self._redo_action)

        # Presets menu
        presets_menu = self.presets_menu = ActionMenu("&Presets", self)

        save_preset_action = QAction("&Save Preset", self)
        save_preset_action.setShortcut("Ctrl+S")
        save_preset_action.triggered.connect(self._save_preset)
        presets_menu.addAction(save_preset_action)
        save_as_action = QAction("Save Preset &As...", self)
        save_as_action.setShortcut("Ctrl+Shift+S")
        save_as_action.triggered.connect(self._save_preset_as)
        presets_menu.addAction(save_as_action)

        load_preset_action = QAction("&Load Complete Preset...", self)
        load_preset_action.setShortcut("Ctrl+O")
        load_preset_action.triggered.connect(self._load_preset)
        presets_menu.addAction(load_preset_action)

        presets_menu.addSeparator()

        # Built-in presets submenu
        builtin_menu = presets_menu.addMenu("&Complete Sound Presets")
        self.builtin_presets_menu = builtin_menu
        for key, preset in BUILTIN_PRESETS.items():
            action = QAction(preset.name, self)
            action.setToolTip(preset.description)
            action.triggered.connect(
                lambda checked, p=preset, k=key: self._report_load(
                    self.configuration.load(p, PresetOrigin(key=k), remember=True)
                )
            )
            builtin_menu.addAction(action)

        presets_menu.addSeparator()

        # Open presets folder
        open_folder_action = QAction("Open Presets &Folder", self)
        open_folder_action.triggered.connect(self._open_presets_folder)
        presets_menu.addAction(open_folder_action)

        self._refused_presets_action = QAction(self)
        self._refused_presets_action.setVisible(False)
        self._refused_presets_action.triggered.connect(self._show_refused_presets)
        presets_menu.addAction(self._refused_presets_action)
        presets_menu.aboutToShow.connect(self._refresh_refused_presets_action)

        # Help menu
        help_menu = self._help_menu = ActionMenu("&Help", self)

        diagnostics_action = QAction("Export &Diagnostics...", self)
        diagnostics_action.setShortcut("Ctrl+Shift+D")
        diagnostics_action.setToolTip(
            "Save a privacy-safe support snapshot without audio or device names."
        )
        diagnostics_action.triggered.connect(self._export_diagnostics)
        help_menu.addAction(diagnostics_action)

        help_menu.addSeparator()

        updates_action = QAction("Check for &Updates...", self)
        updates_action.triggered.connect(self._check_for_updates_interactive)
        help_menu.addAction(updates_action)

        auto_updates_action = QAction("Automatic Update Chec&ks", self)
        auto_updates_action.setCheckable(True)
        auto_updates_action.setChecked(bool(self.config.check_for_updates_enabled))
        auto_updates_action.setToolTip(
            "Check GitHub Releases at most once per day for a newer AudioForge version."
        )
        auto_updates_action.toggled.connect(self._on_auto_update_checks_toggled)
        self._auto_updates_action = auto_updates_action
        help_menu.addAction(auto_updates_action)

        licenses_action = QAction("&Licenses...", self)
        licenses_action.triggered.connect(self._show_licenses)
        help_menu.addAction(licenses_action)

        about_action = QAction("&About", self)
        about_action.triggered.connect(self._show_about)
        help_menu.addAction(about_action)

    def _setup_options_menu(self):
        """Setup Options menu with startup preset selector."""
        options_menu = self._options_menu = ActionMenu("&Options", self)

        setup_action = QAction("Run Guided &Setup...", self)
        setup_action.setToolTip(
            "Select a route, verify native streams, measure latency, and run Auto Voice Setup."
        )
        setup_action.triggered.connect(self._show_first_run_setup)
        options_menu.addAction(setup_action)
        options_menu.addSeparator()

        # Startup Preset submenu
        startup_menu = options_menu.addMenu("Startup &Preset...")
        self._startup_preset_menu = startup_menu
        self._startup_custom_actions: list[QAction] = []

        # "Last Used" option (default, checked if startup_preset is empty)
        last_used_action = QAction("Last Used", self)
        last_used_action.setCheckable(True)
        last_used_action.setData("")
        last_used_action.triggered.connect(lambda: self._set_startup_preset(""))
        startup_menu.addAction(last_used_action)

        # Separator
        startup_menu.addSeparator()

        # Built-in presets
        for key, preset in BUILTIN_PRESETS.items():
            action = QAction(preset.name, self)
            action.setCheckable(True)
            preset_id = _startup_builtin_id(key)
            action.setData(preset_id)
            action.triggered.connect(
                lambda checked, item_id=preset_id: self._set_startup_preset(item_id)
            )
            startup_menu.addAction(action)

        # Separator
        startup_menu.addSeparator()
        startup_menu.aboutToShow.connect(self._refresh_startup_preset_menu)
        self._refresh_startup_preset_menu()

        options_menu.addSeparator()

        device_preset_menu = options_menu.addMenu("Preset for Current &Route")
        self._device_preset_menu = device_preset_menu
        self._device_preset_actions: dict[str, QAction] = {}
        self._device_custom_actions: list[QAction] = []
        self._device_custom_separator: QAction | None = None

        self.auto_apply_device_presets_action = QAction(
            "Automatically Apply Route Presets", self
        )
        self.auto_apply_device_presets_action.setCheckable(True)
        self.auto_apply_device_presets_action.setChecked(
            self.config.auto_apply_device_presets
        )
        self.auto_apply_device_presets_action.toggled.connect(
            self._on_auto_apply_device_presets_toggled
        )
        device_preset_menu.addAction(self.auto_apply_device_presets_action)

        clear_route_preset = QAction("No Route Preset", self)
        clear_route_preset.setCheckable(True)
        clear_route_preset.triggered.connect(self._clear_current_route_preset)
        device_preset_menu.addAction(clear_route_preset)
        self._clear_route_preset_action = clear_route_preset
        device_preset_menu.addSeparator()

        for key, preset in BUILTIN_PRESETS.items():
            preset_id = _startup_builtin_id(key)
            action = QAction(preset.name, self)
            action.setCheckable(True)
            action.triggered.connect(
                lambda _checked, item_id=preset_id: self._bind_current_route_preset(
                    item_id
                )
            )
            device_preset_menu.addAction(action)
            self._device_preset_actions[preset_id] = action

        device_preset_menu.aboutToShow.connect(self._refresh_device_preset_menu)
        self._refresh_device_preset_menu()

        options_menu.addSeparator()

        self.save_route_input_preference_action = QAction(
            "Save Input Settings for Current Route", self
        )
        self.save_route_input_preference_action.setToolTip(
            "Save the selected channel and cleanup modes for this exact input/output route."
        )
        self.save_route_input_preference_action.triggered.connect(
            self._save_current_route_input_preference
        )
        options_menu.addAction(self.save_route_input_preference_action)

        self.use_measured_latency_action = QAction(
            "Include Measured Route Delay in Latency Estimate", self
        )
        self.use_measured_latency_action.setCheckable(True)
        self.use_measured_latency_action.setChecked(self.config.use_measured_latency)
        self.use_measured_latency_action.toggled.connect(
            self._on_use_measured_latency_toggled
        )
        options_menu.addAction(self.use_measured_latency_action)

        # The sidebar's Measure latency link runs this same command.
        self.latency_calibration_action = QAction("Measure Route Latency (Advanced)...", self)
        self.latency_calibration_action.triggered.connect(
            self._on_latency_calibration_clicked
        )
        options_menu.addAction(self.latency_calibration_action)

        options_menu.addSeparator()

        desktop_menu = options_menu.addMenu("Tray &Background")
        self._tray_background_menu = desktop_menu
        self._close_to_tray_action = QAction(
            "Keep running in tray when window is closed", self
        )
        self._close_to_tray_action.setCheckable(True)
        self._close_to_tray_action.setChecked(
            bool(getattr(self.config, "close_to_tray", False))
        )
        self._close_to_tray_action.setToolTip(
            "Hide the window while audio continues; use the tray menu to show or quit."
        )
        self._close_to_tray_action.toggled.connect(self._on_close_to_tray_toggled)
        desktop_menu.addAction(self._close_to_tray_action)

        confirm_quit_action = QAction("Ask before quitting while audio is running", self)
        confirm_quit_action.setCheckable(True)
        confirm_quit_action.setChecked(self.config.confirm_quit_when_live)
        confirm_quit_action.toggled.connect(self._on_confirm_quit_toggled)
        desktop_menu.addAction(confirm_quit_action)

        self._mute_hotkey_action = QAction(self)
        self._mute_hotkey_action.setCheckable(True)
        self._mute_hotkey_action.setChecked(bool(getattr(self.config, "mute_hotkey", "")))
        self._describe_mute_hotkey("")
        self._mute_hotkey_action.toggled.connect(self._on_mute_hotkey_toggled)
        desktop_menu.addAction(self._mute_hotkey_action)

        mode_menu = desktop_menu.addMenu("Global mute shortcut mode")
        self._mute_hotkey_mode_menu = mode_menu
        mode_group = QActionGroup(self)
        self._mute_hotkey_mode_actions: dict[str, QAction] = {}
        for mode, label in MUTE_HOTKEY_MODE_LABELS.items():
            action = QAction(label, self)
            action.setCheckable(True)
            action.setChecked(self.config.mute_hotkey_mode == mode)
            action.setActionGroup(mode_group)
            action.triggered.connect(lambda _checked, chosen=mode: self._set_mute_hotkey_mode(chosen))
            mode_menu.addAction(action)
            self._mute_hotkey_mode_actions[mode] = action
        self._mute_hotkey_mode_actions["toggle"].setToolTip("Each press mutes or unmutes the output.")
        self._mute_hotkey_mode_actions["hold"].setToolTip(
            "The output stays muted while the keys are held and comes back when they are released."
        )

        reset_hotkey_action = QAction(f"Reset mute shortcut to {DEFAULT_MUTE_HOTKEY}", self)
        reset_hotkey_action.setToolTip("Use the default key combination for the global mute shortcut.")
        reset_hotkey_action.triggered.connect(self._reset_mute_hotkey)
        desktop_menu.addAction(reset_hotkey_action)

        desktop_menu.addSeparator()
        self._start_on_open_action = QAction("Start audio when AudioForge opens", self)
        self._start_on_open_action.setCheckable(True)
        self._start_on_open_action.setChecked(self.config.start_audio_on_open)
        self._start_on_open_action.setToolTip(
            "Start processing on the saved microphone and output when you open AudioForge. "
            "If either is missing, audio stays stopped and the status line says why."
        )
        self._start_on_open_action.toggled.connect(self._on_start_on_open_toggled)
        desktop_menu.addAction(self._start_on_open_action)
        self._login_startup_action = QAction("Configure login shortcut for this copy", self)
        self._login_startup_action.setCheckable(True)
        self._login_startup_action.toggled.connect(self._on_login_startup_toggled)
        desktop_menu.addAction(self._login_startup_action)
        self._login_startup_status_action = QAction("", self)
        desktop_menu.addAction(self._login_startup_status_action)
        self._login_startup_status_action.setEnabled(False)
        desktop_menu.aboutToShow.connect(self._refresh_login_startup_action)
        self._refresh_login_startup_action()

    def _refresh_login_startup_action(self) -> None:
        packaged = sys.platform in {"win32", "linux"} and bool(getattr(sys, "frozen", False))
        state = (
            login_startup.registration_state(login_startup.launch_executable())
            if packaged
            else "absent"
        )
        self._login_startup_action.setEnabled(packaged and state in {"absent", "configured"})
        _set_checked_quietly(self._login_startup_action, state == "configured")
        messages = {
            "absent": "No login shortcut configured",
            "configured": (
                "Shortcut configured; Windows may disable it"
                if sys.platform == "win32"
                else "Autostart entry configured"
            ),
            "other": "Login shortcut belongs to another copy or is unrecognized",
            "unreadable": "Login shortcut could not be read; left unchanged",
        }
        self._login_startup_status_action.setText(
            messages[state] if packaged else "Login startup requires the packaged executable"
        )
        self._login_startup_action.setToolTip(
            "Windows Settings > Apps > Startup controls whether this shortcut runs. "
            "Moving a portable copy requires removing its shortcut before moving it."
            if sys.platform == "win32"
            else "Your desktop's autostart settings control whether this entry runs. "
            "Moving a portable copy requires removing its entry before moving it."
        )

    def _on_login_startup_toggled(self, checked: bool) -> None:
        if not checked:
            self._cancel_login_startup()
        try:
            login_startup.set_login_startup(login_startup.launch_executable(), checked)
        except Exception as error:
            logger.exception("Could not change the login shortcut")
            self.status_message.showMessage(str(error), 8000)
        self._refresh_login_startup_action()

    def begin_login_startup(self) -> None:
        """Wait up to a minute for the tray and the saved route, without focus."""
        self._hidden_to_tray = True
        now = time.monotonic()
        self._login_startup_deadline = now + 60.0
        self._login_startup_fallback_at = now + 10.0
        self._login_startup_next_retry = 0.0
        self._service_login_startup()

    def _cancel_login_startup(self, message: str = "") -> None:
        pending = self.__dict__.get("_login_startup_deadline") is not None
        self._login_startup_deadline = None
        self._login_startup = False
        if pending or message:
            self._login_startup_message = message
            if message:
                logger.warning(message)
                self.status_message.showMessage(message)
                tray = self.__dict__.get("_tray_icon")
                if (
                    self.__dict__.get("_hidden_to_tray", False)
                    and tray is not None
                    and tray.isVisible()
                    and self.quick_view_failure is None
                ):
                    title = (
                        "AudioForge needs attention"
                        if message.startswith("Login needs attention:")
                        else "AudioForge did not start audio"
                    )
                    lowered = message.lower()
                    body = (
                        message
                        if "open audioforge" in lowered or "use stop" in lowered
                        else f"{message}. Open AudioForge from the tray to pick your devices."
                    )
                    tray.showMessage(
                        title,
                        body,
                        QSystemTrayIcon.MessageIcon.Warning,
                        10000,
                    )
            self._update_session_summary()

    def _service_login_startup(self) -> None:
        deadline = self.__dict__.get("_login_startup_deadline")
        if deadline is None or self._quitting:
            return
        now = time.monotonic()
        if now < self._login_startup_next_retry:
            return
        self._login_startup_next_retry = now + 1.0
        if self._tray_icon is None:
            self._setup_desktop_integration(tray_only=True)
        if self._tray_icon is None or not self._tray_icon.isVisible():
            if now >= deadline:
                tray = "Windows tray" if sys.platform == "win32" else "System tray"
                self._cancel_login_startup(f"Login stopped: {tray} unavailable; exiting")
                app = QGuiApplication.instance()
                if app is not None:
                    app.exit(1)
            return
        if self.quick_view_failure is not None:
            # Nobody can see or stop audio from a window that did not open.
            self._cancel_login_startup("Login stopped: the main window could not open")
            self._tray_icon.showMessage(
                "AudioForge could not open its main window",
                "Audio was not started. Choose Show AudioForge in the tray menu to see why.",
                QSystemTrayIcon.MessageIcon.Critical,
                10000,
            )
            return
        if login_startup.registration_state(login_startup.launch_executable()) != "configured":
            self._cancel_login_startup("Login stopped: this copy's shortcut is no longer configured")
            return
        refusal = self._saved_route_refusal()
        if refusal:
            self._cancel_login_startup(f"Login stopped: {refusal}")
            return
        fallback_at = self.__dict__.get("_login_startup_fallback_at", deadline)
        self._refresh_devices()
        absent = self._saved_route_absence()
        use_name_fallback = False
        if absent and now >= fallback_at:
            # After an initial exact-endpoint wait, try a unique friendly-name
            # fallback so a USB mic moved to another port starts promptly.
            if not self._saved_route_absence(allow_name_fallback=True):
                absent = ""
                use_name_fallback = True
        if absent:
            if now >= deadline:
                reason = (
                    SAVED_ROUTE_NO_MICROPHONE
                    if records_own_microphone(self._login_startup_route[0]) or self.no_microphone()
                    else "saved endpoints did not become available"
                )
                self._cancel_login_startup(f"Login stopped: {reason}")
                return
            # A USB or Bluetooth microphone may still come within the wait.
            self._login_startup_message = (
                "Login waiting for a microphone" if absent == SAVED_ROUTE_NO_MICROPHONE
                else "Login waiting for saved audio endpoints"
            )
            self.status_message.showMessage(self._login_startup_message)
            self.stop_btn_action.setEnabled(True)
            return
        refusal = self._select_saved_route(allow_name_fallback=use_name_fallback)
        if refusal:
            self._cancel_login_startup(f"Login stopped: {refusal}")
            return
        self._cancel_login_startup()
        if not self.engine_session.start_now(interactive=False):
            message = (
                "Login needs attention: audio may still be running; use Stop"
                if self.processor.is_running()
                else "Login stopped: audio could not start safely; open AudioForge"
            )
            self._cancel_login_startup(message)
        elif use_name_fallback:
            matched_in = self.input_choice.currentText() or "microphone"
            matched_out = self.output_choice.currentText() or "output"
            notice = (
                f"Login matched moved device by name ({matched_in} -> {matched_out}); "
                "open AudioForge to confirm your route if needed."
            )
            self.status_message.showMessage(notice, 10000)
            tray_icon = self.__dict__.get("_tray_icon")
            if tray_icon is not None and tray_icon.isVisible():
                tray_icon.showMessage(
                    "AudioForge — Device Reconnected",
                    notice,
                    QSystemTrayIcon.MessageIcon.Information,
                    8000,
                )

    def _setup_desktop_integration(self, *, tray_only: bool = False) -> None:
        """Create the optional tray icon and register the configured hotkey."""
        app = QGuiApplication.instance()
        if app is not None and not tray_only:
            app.aboutToQuit.connect(self._on_about_to_quit)
            if isinstance(app, QGuiApplication):
                # Direct, so the flags are set before Qt closes the windows for a Windows
                # sign-out or shutdown; that close asks nothing, hides nothing and never refuses.
                app.commitDataRequest.connect(
                    self._on_commit_data, Qt.ConnectionType.DirectConnection
                )

        configured_hotkey = str(getattr(self.config, "mute_hotkey", "") or "")
        if configured_hotkey and not tray_only:
            self._register_mute_hotkey(configured_hotkey)
        if not tray_available():
            if self._close_to_tray_action is not None:
                self._close_to_tray_action.setEnabled(False)
                _set_checked_quietly(self._close_to_tray_action, False)
            self._watch_for_tray_host()
            return

        if self._close_to_tray_action is not None:
            self._close_to_tray_action.setEnabled(True)
            _set_checked_quietly(self._close_to_tray_action, bool(self.config.close_to_tray))

        icon = self.icon()
        if icon.isNull() and isinstance(app, QGuiApplication):
            icon = app.windowIcon()
        if icon.isNull():
            icon = QIcon.fromTheme("audio-card")
        self._tray_icons = (icon, muted_icon(icon))

        show_action = QAction("Show AudioForge", self)
        show_action.triggered.connect(self._show_from_tray)
        self._tray_mute_action = QAction("Mute Output", self)
        self._tray_mute_action.setCheckable(True)
        self._tray_mute_action.setChecked(self.engine_session.view.user_muted)
        self._tray_mute_action.toggled.connect(self._on_tray_mute_toggled)
        quit_action = QAction("Quit AudioForge", self)
        quit_action.triggered.connect(self._quit_from_tray)
        entries: list[QAction | None] = [
            show_action, self.compact_window_action, self._tray_mute_action, None,
        ]
        if self._close_to_tray_action is not None:
            entries.append(self._close_to_tray_action)
        entries += [None, quit_action]
        self._tray_icon = TrayIcon(icon, self, entries)
        self._tray_icon.setToolTip("AudioForge microphone processor")
        self._tray_icon.activated.connect(self._on_tray_activated)
        self._tray_icon.show()
        self._update_session_summary()

    def _watch_for_tray_host(self) -> None:
        """Set the tray up once a panel that started after the app offers one."""
        if sys.platform != "linux" or self._tray_host_watcher is not None:
            return
        from PySide6.QtDBus import QDBusConnection, QDBusServiceWatcher

        watcher = QDBusServiceWatcher(
            TRAY_HOST_SERVICE,
            QDBusConnection.sessionBus(),
            QDBusServiceWatcher.WatchModeFlag.WatchForRegistration,
            self,
        )
        watcher.serviceRegistered.connect(self._on_tray_host_registered)
        self._tray_host_watcher = watcher

    def _on_tray_host_registered(self, _service: str = "") -> None:
        if self._tray_icon is not None or self.engine_session.closed:
            return
        self._setup_desktop_integration(tray_only=True)
        # A panel registers the watcher before its own host, which Qt also waits for.
        if self._tray_icon is None and self._tray_host_retries < TRAY_HOST_RETRIES:
            self._tray_host_retries += 1
            QTimer.singleShot(1000, self._on_tray_host_registered)

    def _on_commit_data(self) -> None:
        app = QGuiApplication.instance()
        if app is not None:
            app.setProperty(SESSION_ENDING_PROPERTY, True)
        # Qt does not say when another program refuses the sign-out; the query is over when this
        # call returns to the event loop, and a closeEvent in it has run by then.
        QTimer.singleShot(0, _end_session_query)

    def _on_about_to_quit(self) -> None:
        """Shut down a window Qt never closed: hidden in the tray, or the app quit without it."""
        self._quitting = True
        if not self.engine_session.closed:
            self._shutdown()

    def _show_from_tray(self) -> None:
        compact = self.compact_window
        if compact is not None and compact.isVisible():
            self._expand_compact_window()
        else:
            activate_window(self)

    def _open_compact_window(self) -> None:
        """Show the compact window in place of this one; closing it puts this one back as it was."""
        compact = self.compact_window
        if compact is None:
            from .compact_window import CompactWindow, CompactWindowLoadError

            bridge = self.__dict__.get("quick_bridge")  # absent while the error screen shows
            if bridge is None:
                self.status_message.showMessage("The compact window needs the main view, which is not running", 5000)
                return
            try:
                compact = CompactWindow(bridge)
            except CompactWindowLoadError:
                logger.exception("Compact window could not be shown")
                self.status_message.showMessage("The compact window could not be shown", 5000)
                return
            compact.setIcon(self.icon())
            compact.shownChanged.connect(self._sync_meter_timer)
            compact.expandRequested.connect(self._expand_compact_window)
            compact.closed.connect(self._on_compact_window_closed)
            # Top-level, so nothing else ties it to this window's lifetime.
            self.destroyed.connect(compact.deleteLater)
            self.compact_window = compact
        if not compact.isVisible():
            self._compact_return_state = self.windowState() if self.isVisible() else None
        activate_window(compact)
        # Plainly hidden, not to the tray: the app is on screen, so no tray notice.
        self.hide()

    def _expand_compact_window(self) -> None:
        self._compact_return_state = self.windowState() & ~Qt.WindowState.WindowMinimized
        if self.compact_window is not None:
            self.compact_window.close()

    def _on_compact_window_closed(self) -> None:
        state, self._compact_return_state = self._compact_return_state, None
        if self._quitting:
            return
        if state is None:
            # Back to the tray it came from; without one, nothing would be left on screen.
            if self._tray_icon is not None and self._tray_icon.isVisible():
                return
            state = Qt.WindowState.WindowNoState
        self.setWindowState(state)
        show_in_state(self, state)
        if not state & Qt.WindowState.WindowMinimized:
            self.raise_()
            self.requestActivate()

    def close_compact_window(self) -> None:
        """Close the compact window for good: the scene it shows is being dropped.

        This window shows again in its place, so what replaces the scene is seen.
        """
        compact = self.compact_window
        if compact is not None and compact.isVisible():
            self._compact_return_state = self.windowState() & ~Qt.WindowState.WindowMinimized
        _close_compact_window(self)

    def _on_tray_activated(self, reason: QSystemTrayIcon.ActivationReason) -> None:
        if reason in (
            QSystemTrayIcon.ActivationReason.Trigger,
            QSystemTrayIcon.ActivationReason.DoubleClick,
        ):
            self._show_from_tray()

    def _on_tray_mute_toggled(self, checked: bool) -> None:
        if self.user_mute_checkbox_action.isChecked() != bool(checked):
            self.user_mute_checkbox_action.setChecked(bool(checked))

    def _on_close_to_tray_toggled(self, checked: bool) -> None:
        self.config.close_to_tray = bool(checked)
        self._save_preference("Close-to-tray enabled" if checked else "Close-to-tray disabled")

    def _on_confirm_quit_toggled(self, checked: bool) -> None:
        self.config.confirm_quit_when_live = bool(checked)
        if not self._save_config_safely():
            self.status_message.showMessage("Preference could not be saved", 5000)

    def _on_mute_hotkey_toggled(self, checked: bool) -> None:
        configured_hotkey = self._mute_hotkey_key if checked else ""
        setattr(self.config, "mute_hotkey", configured_hotkey)
        if checked:
            registered = self._register_mute_hotkey(configured_hotkey)
        else:
            self._unregister_mute_hotkey()
            registered = True
        saved = self._save_config_safely()
        if checked and not registered:
            return
        message = (
            f"Global mute shortcut {'enabled' if checked else 'disabled'}"
        )
        if not saved:
            message += "; preference could not be saved"
        self.status_message.showMessage(message, 5000 if not saved else 3000)

    def _register_mute_hotkey(self, shortcut: str) -> bool:
        self._unregister_mute_hotkey()
        error = self._try_mute_hotkey(shortcut)
        if error is not None:
            self._disable_mute_hotkey(error)
            return False
        self.mute_hotkey_field.set_error("")
        return True

    def _try_mute_hotkey(self, shortcut: str) -> str | None:
        """Register ``shortcut`` in the saved mode; the error when the desktop refused it."""
        hold = self.config.mute_hotkey_mode == "hold"
        hotkey = GlobalMuteHotkey(
            shortcut, self._mute_hotkey_pressed, self._mute_hotkey_lost, self._mute_hotkey_availability,
            self._mute_hotkey_released if hold else None,
        )
        registered, error = hotkey.register()
        if not registered:
            return error or "the shortcut could not be registered"
        self._mute_hotkey = hotkey
        return None

    def _on_mute_hotkey_capture(self, active: bool) -> None:
        """Let go of the key while a new one is recorded, so pressing the same keys reaches the page."""
        if active:
            self._unregister_mute_hotkey()
        elif self.config.mute_hotkey:
            self._register_mute_hotkey(self.config.mute_hotkey)

    def _choose_mute_hotkey(self, shortcut: str) -> str:
        """Use ``shortcut`` from now on and switch the global shortcut on; the error to show if refused."""
        previous = self.config.mute_hotkey
        self._unregister_mute_hotkey()
        error = self._try_mute_hotkey(shortcut)
        if error is not None:
            message = f"{shortcut} is not available: {error}"
            restore_error = self._try_mute_hotkey(previous) if previous else None
            if restore_error is not None:
                self._disable_mute_hotkey(f"{previous} could not be registered again: {restore_error}")
                message += f"; {previous} could not be registered again, so the shortcut is off"
            self.status_message.showMessage(f"Global mute shortcut not changed: {message}", 8000)
            return message
        self.config.mute_hotkey = shortcut
        self._show_mute_hotkey_key(shortcut)
        action = self._mute_hotkey_action
        if action is not None and not action.isChecked():
            _set_checked_quietly(action, True)
        self._save_preference(f"Global mute shortcut set to {shortcut}")
        return ""

    def _show_mute_hotkey_key(self, shortcut: str) -> None:
        """Make ``shortcut`` the key the switch turns on, in the menu and on the Settings row."""
        self._mute_hotkey_key = shortcut
        self.mute_hotkey_field.set_shortcut(shortcut)
        self._describe_mute_hotkey("")

    def _reset_mute_hotkey(self) -> None:
        """Go back to the default key; the switch stays on or off as it was."""
        if self.config.mute_hotkey:
            self.mute_hotkey_field.set_error(self._choose_mute_hotkey(DEFAULT_MUTE_HOTKEY))
            return
        # Off, the key lives only here until the switch saves it.
        self._show_mute_hotkey_key(DEFAULT_MUTE_HOTKEY)
        self.mute_hotkey_field.set_error("")
        self.status_message.showMessage(
            f"Global mute shortcut set to {DEFAULT_MUTE_HOTKEY}; it is still off", 3000
        )

    def _set_mute_hotkey_mode(self, mode: str) -> None:
        if mode not in MUTE_HOTKEY_MODES or mode == self.config.mute_hotkey_mode:
            return
        self.config.mute_hotkey_mode = mode
        self._mute_hotkey_mode_actions[mode].setChecked(True)
        if self.config.mute_hotkey:
            # A hotkey made for the other mode reports the wrong events.
            self._register_mute_hotkey(self.config.mute_hotkey)
        self._save_preference(f"Global mute shortcut: {MUTE_HOTKEY_MODE_LABELS[mode]}")

    def _save_preference(self, message: str) -> None:
        """Save the settings and put ``message`` on the status line, saying if the save failed."""
        saved = self._save_config_safely()
        if not saved:
            message += "; preference could not be saved"
        self.status_message.showMessage(message, 3000 if saved else 5000)

    def _mute_hotkey_pressed(self) -> None:
        if self.config.mute_hotkey_mode == "hold":
            self.engine_session.hold_mute(HOLD_MUTE_REASON, True)
        else:
            self._toggle_mute_from_hotkey()

    def _mute_hotkey_released(self) -> None:
        self.engine_session.hold_mute(HOLD_MUTE_REASON, False)

    def _on_start_on_open_toggled(self, checked: bool) -> None:
        self.config.start_audio_on_open = bool(checked)
        self._save_preference("Audio will start when AudioForge opens" if checked else "Audio will wait for Start")

    def _maybe_start_audio_on_open(self) -> None:
        """On a normal launch, start the saved route when the user asked for it; never guess another."""
        if (
            not self.config.start_audio_on_open
            or os.environ.get("AUDIOFORGE_SMOKE_TEST")
            or self._quitting
            or self.quick_view_failure is not None
            or self.config.first_run_setup_state in {"not_started", "in_progress"}
            or self.processor.is_running()
            or self.engine_session.view.in_use
        ):
            return
        # When the window is already visible on screen, wait until Qt Quick confirms
        # it can render so a silent GPU failure can still relaunch in software mode
        # before live audio starts.
        if (
            self.isVisible()
            and not self.isMinimized()
            and "quick_bridge" in self.__dict__
        ):
            from .quick_shell import _renderer_ready

            if not _renderer_ready(self):
                self._pending_open_audio_start = True
                return
        self._pending_open_audio_start = False
        reason = self._saved_route_refusal() or self._saved_route_absence() or self._select_saved_route()
        if reason:
            self.status_message.showMessage(f"Audio not started: {reason}")
            return
        # On the worker, so the window paints while the devices open; start_route and a failed
        # start put their own notice on the status line.
        self.engine_session.request_start("open")

    def _on_renderer_ready(self) -> None:
        """Resume deferred start-audio-on-open once Qt Quick presents its first frame."""
        if self.__dict__.pop("_pending_open_audio_start", False):
            self._maybe_start_audio_on_open()

    # Login startup and start-on-open start the saved route through these, so they
    # refuse, wait for and prepare the same route.

    def _saved_route_refusal(self) -> str:
        """Why the saved route may not start in this session at all; "" when it may."""
        if not self._startup_restore_ready or self.config.load_warning or self.config.save_blocked_reason:
            return "saved settings could not be restored"
        if any(identity is None or not identity.endpoint_id for identity in self._login_startup_route):
            return "select and save both exact audio endpoints"
        return ""

    def _saved_route_absence(self, *, allow_name_fallback: bool = False) -> str:
        """Which saved device is not listed now; "" when both are."""
        saved_input, saved_output = self._login_startup_route
        if self.no_microphone():
            return SAVED_ROUTE_NO_MICROPHONE
        for combo, identity, name in (
            (self.input_choice, saved_input, "microphone"), (self.output_choice, saved_output, "output device"),
        ):
            if self._find_combo_index_by_identity(
                combo, identity, allow_name_fallback=allow_name_fallback
            ) < 0:
                saved = f" ({identity.name})" if identity is not None else ""
                return f"the saved {name}{saved} is not available"
        if records_own_microphone(saved_input):
            # A saved Follow-system-default input has no microphone to follow yet.
            return SAVED_ROUTE_NO_MICROPHONE
        return ""

    def _select_saved_route(self, *, allow_name_fallback: bool = False) -> str:
        """Select the listed saved route with its preferences and bound preset; why not, or ""."""
        saved_input, saved_output = self._login_startup_route
        for combo, identity in ((self.input_choice, saved_input), (self.output_choice, saved_output)):
            blocked = combo.blockSignals(True)
            combo.setCurrentIndex(
                self._find_combo_index_by_identity(
                    combo, identity, allow_name_fallback=allow_name_fallback
                )
            )
            combo.blockSignals(blocked)
        self._apply_input_preferences_for_current_route()
        self._apply_latency_compensation_for_current_devices()
        route_key = self._current_device_route_key()
        if (
            self.config.auto_apply_device_presets
            and route_key in self.config.device_preset_bindings
            and not self._apply_bound_preset_for_current_route()
        ):
            return "saved route preset could not be restored"
        return ""

    def _mute_hotkey_lost(self, error: str) -> None:
        """The desktop refused or dropped a shortcut that registered."""
        self._mute_hotkey = None
        self._disable_mute_hotkey(error)
        self._save_config_safely()

    def _mute_hotkey_availability(self, reason: str) -> None:
        """The desktop cannot hold the shortcut now, or can again; the saved setting stays."""
        self._describe_mute_hotkey(reason)
        if reason:
            self.status_message.showMessage(f"Global mute shortcut unavailable: {reason}", 8000)

    def _describe_mute_hotkey(self, unavailable: str) -> None:
        # Without the portal the desktop runs --toggle-mute, which cannot tell a press from a release.
        self.mute_hotkey_field.set_note(
            HOLD_NEEDS_PORTAL if unavailable and self.config.mute_hotkey_mode == "hold" else ""
        )
        action = self._mute_hotkey_action
        if action is None:
            return
        key = self._mute_hotkey_key
        action.setText(
            f"Global mute shortcut ({key}): unavailable"
            if unavailable
            else f"Enable global mute shortcut ({key})"
        )
        action.setToolTip(
            unavailable or "Mute the output from any application while AudioForge is running."
        )

    def _disable_mute_hotkey(self, error: str | None) -> None:
        self.config.mute_hotkey = ""
        self.mute_hotkey_field.set_error(f"Not registered: {error}")
        self._describe_mute_hotkey("")
        if self._mute_hotkey_action is not None:
            _set_checked_quietly(self._mute_hotkey_action, False)
        self.status_message.showMessage(
            f"Global mute shortcut unavailable: {error}",
            8000,
        )

    def _unregister_mute_hotkey(self) -> None:
        if self._mute_hotkey is None:
            return
        self._mute_hotkey.unregister()
        self._mute_hotkey = None
        self._describe_mute_hotkey("")

    def _toggle_mute_from_hotkey(self) -> None:
        self.user_mute_checkbox_action.setChecked(not self.user_mute_checkbox_action.isChecked())

    def _quit_from_tray(self) -> None:
        # An open setup dialog holds provisional settings and puts the old ones back when it
        # is rejected; do that before the unsaved-changes prompt can offer to save them.
        # A message box on top of the setup dialog is closed first, then the dialog under it.
        dialogs.close_all()
        for dialog in reversed(open_dialogs()):
            dialog.reject()
        choice = self._quit_choice()
        if choice == "tray":
            self._hide_to_tray()
            return
        if choice == "cancel":
            return
        self._quitting = True
        if self.close():
            app = QGuiApplication.instance()
            if app is not None:
                app.quit()

    def _quit_choice(self) -> str:
        """Ask before a quit stops live audio: "quit", "tray" (hide, keep running) or "cancel"."""
        close_to_tray = (
            self._close_to_tray_action is not None and self._close_to_tray_action.isChecked()
        )
        return self.engine_session.quit_choice(
            self._ask_to_quit, confirm=not close_to_tray and self.config.confirm_quit_when_live
        )

    def _ask_to_quit(self) -> QuitChoice:
        tray = self._tray_icon is not None and self._tray_icon.isVisible()
        box = dialogs.MessageDialog(
            self,
            "Stop Audio and Quit?",
            "AudioForge is processing audio. Quitting stops it.",
            ("Quit", "Keep Running in Tray", "Cancel") if tray else ("Quit", "Cancel"),
            default="Cancel",
            escape="Cancel",
            check="Don't ask again",
        )
        clicked = box.exec()
        if clicked == "Quit":
            # closeEvent applies it once the quit goes ahead, and saves the config on the way out.
            self._quit_dont_ask = box.checked
            return "quit"
        # A box closed without a button answers Cancel.
        return "tray" if clicked == "Keep Running in Tray" else "cancel"

    def _hide_to_tray(self) -> None:
        assert self._tray_icon is not None
        if not self.__dict__.get("_hidden_to_tray"):
            self._tray_icon.showMessage(
                "AudioForge is running in the background",
                "Audio continues while the window is closed. "
                "Use the tray icon to show the window or Quit AudioForge.",
                QSystemTrayIcon.MessageIcon.Information,
                8000,
            )
        self._hidden_to_tray = True
        self.hide()
        self.status_message.showMessage(
            "AudioForge is still running in the tray; use Quit AudioForge to exit",
            5000,
        )

    def _set_startup_preset(self, preset_id: str):
        """Set the startup preset and update checked states.

        Args:
            preset_id: Stable preset ID to load on startup (empty string = Last Used)
        """
        previous = self.config.startup_preset
        self.config.startup_preset = preset_id

        saved = self._save_config_safely()
        if not saved:
            self.config.startup_preset = previous
            self.status_message.showMessage(
                "Startup preset could not be saved; previous selection kept", 6000
            )
            self._update_startup_preset_menu(previous)
            return
        self._set_problem("startup_preset", None)

        if preset_id:
            _normalized_id, custom_preset = _startup_preset_selection(
                preset_id, list_presets()
            )
            preset_name = (
                custom_preset[0]
                if custom_preset is not None
                else _startup_preset_display_name(preset_id)
            )
            message = f"Startup preset set to {preset_name}"
        else:
            message = "Startup preset set to Last Used"
        self.status_message.showMessage(message, 5000)

        self._update_startup_preset_menu(preset_id)

    def _update_startup_preset_menu(self, preset_id: str | None = None) -> None:
        selected_id = (
            self.config.startup_preset if preset_id is None else preset_id
        )
        for action in self._startup_preset_menu.actions():
            if action.isCheckable():
                action.setChecked(str(action.data() or "") == selected_id)

    def _refresh_startup_preset_menu(self) -> None:
        custom_presets = list_presets()
        for action in self._startup_custom_actions:
            self._startup_preset_menu.removeAction(action)
            action.deleteLater()
        self._startup_custom_actions.clear()

        startup_preset_id, _custom_preset = _startup_preset_selection(
            self.config.startup_preset, custom_presets
        )
        for name, filepath in custom_presets:
            action = QAction(name, self)
            action.setCheckable(True)
            preset_id = _startup_custom_file_id(filepath.name)
            action.setData(preset_id)
            action.triggered.connect(
                lambda _checked, item_id=preset_id: self._set_startup_preset(item_id)
            )
            self._startup_preset_menu.addAction(action)
            self._startup_custom_actions.append(action)

        self._update_startup_preset_menu(startup_preset_id)

    def _maybe_show_first_run_setup(self) -> None:
        if self.__dict__.get("_login_startup", False) or os.environ.get("PYTEST_CURRENT_TEST") or os.environ.get(
            "AUDIOFORGE_SMOKE_TEST"
        ):
            return
        if self.__dict__.get("quick_view_failure") is not None:
            return  # the error screen is what to read now
        if self.config.first_run_setup_state in {"not_started", "in_progress"}:
            self._show_first_run_setup(restart_completed=False)

    def _show_first_run_setup(
        self, _checked: bool = False, *, restart_completed: bool = True
    ) -> None:
        try:
            dialog = FirstRunSetupDialog(
                self,
                restart_completed=restart_completed,
                device_changed=self._on_device_changed,
                run_voice_setup=self._on_auto_voice_setup_clicked,
                run_latency=self._on_latency_calibration_clicked,
            )
        except FirstRunSetupLoadError as error:
            logger.error("Guided Setup did not open: %s", error)
            dialogs.critical(
                self,
                "Guided Setup",
                "The setup window could not open. The log has the details.",
            )
            return
        _exec_and_release(dialog)

    def _current_device_route_key(self) -> str | None:
        input_identity = self._combo_device_identity(self.input_choice)
        output_identity = self._combo_device_identity(self.output_choice)
        if input_identity is None or output_identity is None:
            return None
        if not identity_is_persistable(
            self._combo_identities(self.input_choice), input_identity
        ) or not identity_is_persistable(
            self._combo_identities(self.output_choice), output_identity
        ):
            return None
        return build_device_route_key(input_identity, output_identity)

    def _current_capture_format_context(self) -> tuple[int | None, ...]:
        """Return mutable endpoint format fields used by calibration evidence."""
        input_identity = self._combo_device_identity(self.input_choice)
        output_identity = self._combo_device_identity(self.output_choice)
        context = [
            getattr(input_identity, "sample_rate", None),
            getattr(input_identity, "channels", None),
            getattr(output_identity, "sample_rate", None),
            getattr(output_identity, "channels", None),
        ]
        processor = self.__dict__.get("processor")
        try:
            if processor is not None and processor.is_running():
                snapshot = RuntimeSnapshot.parse(processor.get_runtime_diagnostics())
                for index, value in ((0, snapshot.input_sample_rate), (2, snapshot.output_sample_rate)):
                    if value is not None:
                        rate = int(value)
                        if rate > 0:
                            context[index] = rate
        except Exception:
            logger.debug("Could not read active audio format", exc_info=True)
        return tuple(context)

    def _latency_profile_matches_capture_format(
        self, profile: LatencyCalibrationProfile
    ) -> bool:
        context = profile.capture_format_context
        current = self._current_capture_format_context()
        return (
            context is not None
            and len(context) == len(current)
            and all(
                isinstance(value, int) and not isinstance(value, bool) and value > 0
                for value in context
            )
            and all(
                isinstance(value, int) and not isinstance(value, bool) and value > 0
                for value in current
            )
            and context == current
        )

    def _on_auto_apply_device_presets_toggled(self, checked: bool) -> None:
        self.config.auto_apply_device_presets = bool(checked)
        saved = self._save_config_safely()
        if checked:
            self._apply_bound_preset_for_current_route()
        if not saved:
            state = "enabled" if checked else "disabled"
            self.status_message.showMessage(
                f"Automatic route presets {state} for this session, "
                "but the preference could not be saved",
                6000,
            )

    def _bind_current_route_preset(self, preset_id: str) -> None:
        route_key = self._current_device_route_key()
        if route_key is None:
            self.status_message.showMessage(
                "Connect and select both route devices before binding a preset", 5000
            )
            return
        previous = self.config.device_preset_bindings.get(route_key)
        self.config.device_preset_bindings[route_key] = DevicePresetBinding(
            preset_id=preset_id,
            provenance="explicit_user",
        )
        if not self._save_config_safely():
            if previous is None:
                self.config.device_preset_bindings.pop(route_key, None)
            else:
                self.config.device_preset_bindings[route_key] = previous
            self._update_device_preset_menu()
            self.status_message.showMessage(
                "Preset binding could not be saved; previous binding kept",
                6000,
            )
            return
        self._update_device_preset_menu()
        _normalized_id, custom_preset = _startup_preset_selection(
            preset_id, list_presets()
        )
        preset_name = (
            custom_preset[0]
            if custom_preset is not None
            else _startup_preset_display_name(preset_id)
        )
        self.status_message.showMessage(
            f"Bound {preset_name} to this device route",
            5000,
        )

    def _clear_current_route_preset(self) -> None:
        route_key = self._current_device_route_key()
        if route_key is None:
            return
        removed = self.config.device_preset_bindings.pop(route_key, None)
        if removed is not None:
            if not self._save_config_safely():
                self.config.device_preset_bindings[route_key] = removed
                self._update_device_preset_menu()
                self.status_message.showMessage(
                    "Preset binding could not be cleared because the change could not be saved",
                    6000,
                )
                return
        self._update_device_preset_menu()
        self.status_message.showMessage("Cleared the preset binding for this route", 4000)

    def _refresh_device_preset_menu(self) -> None:
        custom_presets = list_presets()
        for action in self._device_custom_actions:
            self._device_preset_menu.removeAction(action)
            action.deleteLater()
            self._device_preset_actions.pop(str(action.data() or ""), None)
        self._device_custom_actions.clear()
        if self._device_custom_separator is not None:
            self._device_preset_menu.removeAction(self._device_custom_separator)
            self._device_custom_separator.deleteLater()
            self._device_custom_separator = None

        if custom_presets:
            self._device_custom_separator = self._device_preset_menu.addSeparator()
        for name, filepath in custom_presets:
            preset_id = _startup_custom_file_id(filepath.name)
            action = QAction(name, self)
            action.setCheckable(True)
            action.setData(preset_id)
            action.triggered.connect(
                lambda _checked, item_id=preset_id: self._bind_current_route_preset(
                    item_id
                )
            )
            self._device_preset_menu.addAction(action)
            self._device_custom_actions.append(action)
            self._device_preset_actions[preset_id] = action

        self._update_device_preset_menu()

    def _update_device_preset_menu(self) -> None:
        route_key = self._current_device_route_key()
        binding = (
            self.config.device_preset_bindings.get(route_key)
            if route_key is not None
            else None
        )
        selected_id = binding.preset_id if binding is not None else ""
        if selected_id.startswith(
            (STARTUP_CUSTOM_PREFIX, STARTUP_CUSTOM_FILE_PREFIX)
        ):
            selection = _route_custom_preset_selection(selected_id, list_presets())
            selected_id = selection[0] if selection is not None else ""
        self._clear_route_preset_action.setChecked(binding is None)
        self._clear_route_preset_action.setEnabled(route_key is not None)
        for preset_id, action in self._device_preset_actions.items():
            action.setChecked(preset_id == selected_id)
            action.setEnabled(route_key is not None)

    @staticmethod
    def _age_refusal(preset_id: str, status: LoadStatus) -> str | None:
        """Why a preset that was not found was refused for its age, if it was."""
        if status is not LoadStatus.MISSING:
            return None
        return refusal_reason_for_preset_id(preset_id, find_presets_refused_for_age())

    def _apply_bound_preset_for_current_route(self) -> bool:
        if not self.config.auto_apply_device_presets:
            return False
        route_key = self._current_device_route_key()
        if route_key is None:
            return False
        binding = self.config.device_preset_bindings.get(route_key)
        if binding is None:
            return False
        outcome = self.configuration.load_id(binding.preset_id, remember=False)
        if outcome.read_failed:
            logger.warning("Failed to apply route preset", exc_info=outcome.error)
        loaded = self._report_load(outcome)
        if outcome.status is LoadStatus.CANCELLED:
            return False
        if loaded:
            selection = _route_custom_preset_selection(
                binding.preset_id, list_presets()
            )
            preset_name = (
                selection[1][0]
                if selection is not None
                else _startup_preset_display_name(binding.preset_id)
            )
            if selection is not None and selection[0] != binding.preset_id:
                self.config.device_preset_bindings[route_key] = DevicePresetBinding(
                    preset_id=selection[0], provenance=binding.provenance
                )
                if not self._save_config_safely():
                    self.config.device_preset_bindings[route_key] = binding
            self.status_message.showMessage(
                f"Route preset: {preset_name}",
                5000,
            )
        else:
            refusal = self._age_refusal(binding.preset_id, outcome.status)
            self.status_message.showMessage(
                f"The preset bound to this route was not opened; existing settings were kept. {refusal}"
                if refusal
                else "The preset bound to this route is unavailable; existing settings were kept",
                6000,
            )
        return loaded

    def _latency_profile_key(self) -> str | None:
        return self._current_device_route_key()

    def _legacy_latency_profile_key(self) -> str:
        input_name = self._device_name_from_identity(
            self._combo_device_identity(self.input_choice)
        )
        output_name = self._device_name_from_identity(
            self._combo_device_identity(self.output_choice)
        )
        return legacy_latency_profile_key(
            input_name or "default-input",
            output_name or "default-output",
        )

    def _current_latency_profile(self) -> LatencyCalibrationProfile | None:
        key = self._latency_profile_key()
        if key is None:
            return None
        profiles = self.config.latency_calibration_profiles
        profile = profiles.get(key)
        if profile is not None:
            return (
                profile
                if self._latency_profile_matches_capture_format(profile)
                else None
            )

        legacy_key = self._legacy_latency_profile_key()
        profile = profiles.get(legacy_key)
        if profile is not None:
            profiles[key] = profile
            if legacy_key != key and legacy_key in profiles:
                del profiles[legacy_key]
            saved = self._save_config_safely()
            if not saved:
                self.status_message.showMessage("Updated latency profile could not be saved", 6000)
        return (
            profile
            if profile is not None
            and self._latency_profile_matches_capture_format(profile)
            else None
        )

    def _sync_latency_profile_for_current_devices(
        self, profile: LatencyCalibrationProfile
    ) -> str:
        key = self._latency_profile_key()
        if key is None:
            raise ValueError(
                "Stable endpoint identity is unavailable for this duplicate-name route"
            )
        if not self._latency_profile_matches_capture_format(profile):
            raise ValueError(
                "Latency calibration result is stale for the current route or format"
            )
        legacy_key = self._legacy_latency_profile_key()
        self.config.latency_calibration_profiles[key] = profile
        if legacy_key != key and legacy_key in self.config.latency_calibration_profiles:
            del self.config.latency_calibration_profiles[legacy_key]
        return key

    def _refresh_latency_profile_engine(
        self, profile: LatencyCalibrationProfile
    ) -> bool:
        try:
            if not self.processor.is_running():
                return False
            engine_latency_ms = max(0.0, float(self.processor.get_engine_latency_ms()))
            signature = engine_config_signature(self.processor)
        except Exception:
            logger.exception("Failed to refresh engine latency profile")
            return False
        if engine_latency_ms <= 0.0:
            # Right after Start the loop has not published its latency yet.
            return False

        route_latency_ms = max(
            0.0,
            float(profile.route_latency_ms or profile.applied_compensation_ms),
        )
        total_latency_ms = route_latency_ms + engine_latency_ms
        changed = (
            abs(profile.engine_latency_ms - engine_latency_ms) > 0.01
            or abs(profile.total_latency_ms - total_latency_ms) > 0.01
            or profile.engine_config_signature != signature
        )
        if changed:
            profile.engine_latency_ms = engine_latency_ms
            profile.total_latency_ms = total_latency_ms
            profile.engine_config_signature = signature
        return changed

    def _apply_latency_compensation_for_current_devices(self):
        compensation_ms = 0.0
        profile = self._current_latency_profile()

        if self.config.use_measured_latency and profile is not None:
            self._refresh_latency_profile_engine(profile)
            route_latency_ms = float(profile.route_latency_ms)
            if route_latency_ms <= 0.0:
                # Compatibility for profiles constructed in-memory by older
                # callers; persisted profiles are migrated by from_dict().
                route_latency_ms = float(profile.applied_compensation_ms)
            compensation_ms = max(0.0, route_latency_ms)

        self.shell_texts["latency_readout_label"].update(data={"measured": compensation_ms > 0.0})
        try:
            self.processor.set_latency_compensation_ms(compensation_ms)
        except Exception:
            logger.exception("Failed to apply latency compensation")

    def _on_use_measured_latency_toggled(self, enabled: bool):
        self.config.use_measured_latency = bool(enabled)
        self._apply_latency_compensation_for_current_devices()
        saved = self._save_config_safely()
        mode = "enabled" if enabled else "disabled"
        message = f"Measured route delay in latency estimate {mode}"
        if not saved:
            message += "; preference could not be saved"
        self.status_message.showMessage(message, 4000 if saved else 6000)

    def _on_latency_calibration_clicked(self) -> bool:
        if self._latency_profile_key() is None:
            self.status_message.showMessage(
                "Cannot persist calibration: duplicate device names lack stable endpoint IDs",
                6000,
            )
            return False
        profile = self._current_latency_profile()
        if profile is not None:
            self._refresh_latency_profile_engine(profile)
        existing_profile = profile.to_dict() if profile is not None else None

        try:
            dialog = LatencyCalibrationDialog(
                self,
                existing_profile=existing_profile,
                save_profile=self._on_latency_calibration_saved,
                reset_profile=self._on_latency_calibration_reset,
            )
        except LatencyCalibrationLoadError as error:
            logger.error("Latency calibration did not open: %s", error)
            dialogs.critical(
                self,
                "Latency Calibration",
                "The latency calibration window could not open. The log has the details.",
            )
            return False
        return self._exec_setup_dialog(dialog, commits_edits=False) == DialogCode.Accepted

    def _on_latency_calibration_saved(self, profile_data: dict) -> bool:
        previous = dict(self.config.latency_calibration_profiles)
        try:
            profile = LatencyCalibrationProfile.from_dict(profile_data)
            self._sync_latency_profile_for_current_devices(profile)
        except ValueError as error:
            self.status_message.showMessage(str(error), 6000)
            return False
        saved = self._save_config_safely()
        if not saved:
            self.config.latency_calibration_profiles = previous
            self.status_message.showMessage("Latency calibration could not be saved; retry saving", 6000)
            return False
        self._apply_latency_compensation_for_current_devices()
        route_latency_ms = float(profile.route_latency_ms)
        if route_latency_ms <= 0.0:
            route_latency_ms = float(profile.measured_round_trip_ms)
        self.status_message.showMessage(
            f"Measured route latency saved for current device pair ({route_latency_ms:.1f} ms)",
            5000,
        )
        return True

    def _on_latency_calibration_reset(self) -> bool:
        key = self._latency_profile_key()
        if key is None:
            self._apply_latency_compensation_for_current_devices()
            return False
        legacy_key = self._legacy_latency_profile_key()
        previous = dict(self.config.latency_calibration_profiles)
        removed = False
        for candidate in {key, legacy_key}:
            if candidate in self.config.latency_calibration_profiles:
                del self.config.latency_calibration_profiles[candidate]
                removed = True
        if removed:
            saved = self._save_config_safely()
            if not saved:
                self.config.latency_calibration_profiles = previous
                self.status_message.showMessage("Latency calibration reset could not be saved", 6000)
                return False
        self._apply_latency_compensation_for_current_devices()
        self.status_message.showMessage(
            "Latency calibration reset for current device pair", 4000
        )
        return True

    def _on_refresh_clicked(self) -> None:
        """List the devices on the worker: the enumeration can take seconds."""
        if self.engine_session.view.busy:
            return
        if self.processor.is_running():
            self._refresh_devices()  # says why it cannot refresh
            return
        self.engine_session.request_refresh(_list_devices, self._refresh_devices)

    def _refresh_devices(self, listing: tuple[Any, Any] | None = None):
        """Refresh the device lists; ``listing`` is the worker's, else they are listed here."""
        if self.processor.is_running():
            self.refresh_btn_action.setEnabled(False)
            self.status_message.showMessage("Stop processing before refreshing audio devices", 5000)
            return
        input_devices, output_devices = _list_devices() if listing is None else listing
        previous_route = self._current_device_route_key()
        previous_capture_format = self._current_capture_format_context()
        previous_input = (
            self.config.last_input_device_identity
            or self._combo_device_identity(self.input_choice)
        )
        previous_output = (
            self.config.last_output_device_identity
            or self._combo_device_identity(self.output_choice)
        )

        # Block signals to prevent spurious config saves during refresh
        signal_widgets = [self.input_choice, self.output_choice]
        if "monitor_choice" in self.__dict__:
            signal_widgets.append(self.monitor_choice)
        if "input_channel_mode_choice" in self.__dict__:
            signal_widgets.append(self.input_channel_mode_choice)
        if "input_cleanup_mode_choice" in self.__dict__:
            signal_widgets.append(self.input_cleanup_mode_choice)
        signal_states = [widget.blockSignals(True) for widget in signal_widgets]

        try:
            self.input_choice.clear()
            self.output_choice.clear()
            if "monitor_choice" in self.__dict__:
                self.monitor_choice.clear()

            input_found = False
            output_found = False
            config_dirty = False
            listing_errors: list[str] = []
            self._input_listing_empty = False

            # Get input devices
            try:
                if isinstance(input_devices, Exception):
                    raise input_devices
                input_found = len(input_devices) > 0
                self._input_listing_empty = not input_found
                for device in input_devices:
                    identity = self._identity_from_device_info(device, "input")
                    self.input_choice.addItem(
                        _device_label(identity, input_devices), identity
                    )
                if previous_input is not None:
                    if not self._select_combo_identity(self.input_choice, previous_input):
                        fallback_index = (
                            -1 if self.__dict__.get("_login_startup", False)
                            else self._default_combo_index(self.input_choice)
                        )
                        self.input_choice.setCurrentIndex(fallback_index)
                        if fallback_index >= 0:
                            self._report_problem(
                                "input_device",
                                f"Previous input device '{previous_input.name}' is disconnected; "
                                "using the default until it returns",
                            )
                        elif previous_input.name:
                            self._report_problem(
                                "input_device",
                                f"Saved input device '{previous_input.name}' is disconnected",
                            )
                    else:
                        self._set_problem("input_device", None)
                        resolved = self._combo_device_identity(self.input_choice)
                        if (
                            resolved is not None
                            and resolved.to_dict() != previous_input.to_dict()
                        ):
                            self.config.last_input_device = resolved.name
                            self.config.last_input_device_identity = resolved
                            config_dirty = True
                elif self.input_choice.count() > 0:
                    fallback_index = self._default_combo_index(self.input_choice)
                    if fallback_index >= 0:
                        self.input_choice.setCurrentIndex(fallback_index)
            except Exception as e:
                listing_errors.append(f"input devices ({e})")
                logger.warning("Input device enumeration failed", exc_info=True)

            # Get output devices
            try:
                if isinstance(output_devices, Exception):
                    raise output_devices
                output_found = len(output_devices) > 0
                for device in output_devices:
                    identity = self._identity_from_device_info(device, "output")
                    self.output_choice.addItem(
                        _device_label(identity, output_devices), identity
                    )
                if previous_output is not None:
                    if not self._select_combo_identity(self.output_choice, previous_output):
                        self.output_choice.setCurrentIndex(-1)
                        self.output_choice.setPlaceholderText("Select a replacement destination")
                        self._report_problem(
                            "output_device",
                            f"Destination '{previous_output.name}' is disconnected; "
                            "select a replacement or reconnect it before starting",
                        )
                    else:
                        self._set_problem("output_device", None)
                        resolved = self._combo_device_identity(self.output_choice)
                        if (
                            resolved is not None
                            and resolved.to_dict() != previous_output.to_dict()
                        ):
                            self.config.last_output_device = resolved.name
                            self.config.last_output_device_identity = resolved
                            config_dirty = True
                elif self.output_choice.count() > 0:
                    preferred_index = self._preferred_output_combo_index(self.output_choice)
                    if preferred_index >= 0:
                        self.output_choice.setCurrentIndex(preferred_index)

                if "monitor_choice" in self.__dict__:
                    previous_monitor = (
                        self.config.monitor_device_identity
                        or self._combo_device_identity(self.monitor_choice)
                    )
                    for device in output_devices:
                        identity = self._identity_from_device_info(device, "output")
                        self.monitor_choice.addItem(
                            _device_label(identity, output_devices), identity
                        )
                    if previous_monitor is not None and self._select_combo_identity(
                        self.monitor_choice, previous_monitor
                    ):
                        pass
                    elif self.monitor_choice.count() > 0:
                        preferred_monitor = self._preferred_monitor_combo_index(
                            self.monitor_choice
                        )
                        if preferred_monitor >= 0:
                            self.monitor_choice.setCurrentIndex(preferred_monitor)

            except Exception as e:
                listing_errors.append(f"output devices ({e})")
                logger.warning("Output device enumeration failed", exc_info=True)

            self.input_choice.setPlaceholderText(NO_INPUT_PLACEHOLDER if self._input_listing_empty else "")
            # Update warning banner visibility and text
            self._last_device_refresh_errors = list(listing_errors)
            if listing_errors:
                self.shell_texts["device_warning_banner"].update(
                    text="Warning: Could not list " + " or ".join(listing_errors) + ".", shown=True
                )
            elif not input_found:
                # The Overview states a missing microphone, with what was checked.
                self.shell_texts["device_warning_banner"].update(shown=False)
            elif not output_found:
                self.shell_texts["device_warning_banner"].update(text=
                    "Warning: No output devices detected. Check your audio output connections."
                )
                self.shell_texts["device_warning_banner"].update(shown=True)
            else:
                self.shell_texts["device_warning_banner"].update(shown=False)

        finally:
            for widget, blocked in zip(signal_widgets, signal_states):
                widget.blockSignals(blocked)
            current_route = self._current_device_route_key()
            capture_format_changed = (
                previous_capture_format != self._current_capture_format_context()
            )
            route_changed = previous_route != current_route
            if route_changed or capture_format_changed:
                self._apply_input_preferences_for_current_route()
                self._apply_latency_compensation_for_current_devices()
            if route_changed and not self.__dict__.get("_login_startup", False):
                self._apply_bound_preset_for_current_route()
            if route_changed or capture_format_changed:
                self._sync_calibration_evidence(force_reset=True)

        if config_dirty:
            if not self._save_config_safely():
                self.status_message.showMessage(
                    "Device selections applied for this session, but could not be saved",
                    6000,
                )
        self._update_session_summary()

    def _restore_from_config(self):
        """Restore settings from loaded config."""
        restored_count = 0
        config_dirty = False
        requested_preset = bool(self.config.startup_preset or self.config.last_preset)

        self.input_choice.blockSignals(True)
        self.output_choice.blockSignals(True)

        # Restore input device
        input_identity = self.config.last_input_device_identity
        if input_identity is None and self.config.last_input_device:
            input_identity = coerce_device_identity(self.config.last_input_device)
        if input_identity is not None:
            index = self._find_combo_index_by_identity(self.input_choice, input_identity)
            if index >= 0:
                self.input_choice.setCurrentIndex(index)
                resolved = self._combo_device_identity(self.input_choice)
                if (
                    resolved is not None
                    and resolved.to_dict() != input_identity.to_dict()
                ):
                    self.config.last_input_device = resolved.name
                    self.config.last_input_device_identity = resolved
                    config_dirty = True
                restored_count += 1
            else:
                if self.__dict__.get("_login_startup", False):
                    self.input_choice.setCurrentIndex(-1)
                self.status_message.showMessage(
                    f"Previous input device '{input_identity.name}' is disconnected; "
                    + ("waiting for the saved endpoint" if self.__dict__.get("_login_startup", False)
                       else "using the default until it returns")
                )

        # Restore output device
        output_identity = self.config.last_output_device_identity
        if output_identity is None and self.config.last_output_device:
            output_identity = coerce_device_identity(self.config.last_output_device)
        if output_identity is not None:
            index = self._find_combo_index_by_identity(
                self.output_choice, output_identity
            )
            if index >= 0:
                self.output_choice.setCurrentIndex(index)
                resolved = self._combo_device_identity(self.output_choice)
                if (
                    resolved is not None
                    and resolved.to_dict() != output_identity.to_dict()
                ):
                    self.config.last_output_device = resolved.name
                    self.config.last_output_device_identity = resolved
                    config_dirty = True
                restored_count += 1
            else:
                self.output_choice.setCurrentIndex(-1)
                self.output_choice.setPlaceholderText("Select a replacement destination")
                self.status_message.showMessage(
                    f"Destination '{output_identity.name}' is disconnected; select a replacement"
                )

        # Restore preset (startup preset takes priority over last used)
        restore = self.configuration.restore_saved_preset()
        config_dirty = config_dirty or restore.config_changed
        startup = restore.startup
        if startup is not None:
            self._report_load(startup)
            if startup.loaded:
                self.status_message.showMessage(f"Startup preset: {restore.startup_name}", 5000)
                restored_count += 1
            else:
                if startup.read_failed:
                    logger.warning(
                        "Failed to load startup preset %s", restore.startup_name, exc_info=startup.error
                    )
                    self.status_message.showMessage(
                        f"Failed to load startup preset: {restore.startup_name}", 5000
                    )
                logger.warning(
                    "Startup preset %r not found; falling back to last used",
                    restore.startup_name,
                )
                refusal = self._age_refusal(self.config.startup_preset, startup.status)
                self._report_preset_problem(
                    "startup_preset",
                    self.config.startup_preset,
                    f"Startup preset '{restore.startup_name}' was not opened. {refusal}"
                    if refusal
                    else f"Startup preset '{restore.startup_name}' could not be loaded",
                    5000,
                )

        last_used = restore.last_used
        if last_used is not None:
            self._report_load(last_used)
            restored_count += int(last_used.loaded)
            if last_used.status is LoadStatus.MISSING:
                builtin_key = restore.last_used_id.removeprefix("builtin:")
                self._report_preset_problem(
                    "last_preset",
                    restore.last_used_id,
                    "Previous preset file not found, starting with defaults"
                    if builtin_key == restore.last_used_id
                    else f"Previous preset '{builtin_key}' not found, starting with defaults",
                )
            elif last_used.read_failed:
                logger.warning("Preset restore failed", exc_info=last_used.error)
                warning = f"Could not restore the previous preset; starting with defaults. {last_used.error}"
                self.config.load_warning = "\n".join(
                    text for text in (self.config.load_warning, warning) if text
                )
                # An invalid file loses its reference; one unreadable right now may load next time.
                if last_used.status is LoadStatus.INVALID and not self._save_config_safely():
                    self.config.load_warning += "\nThe cleared preset reference could not be saved."

        self._startup_restore_ready = (startup is None or startup.loaded) and (
            restore.loaded or not requested_preset
        )
        # Show appropriate status message
        if self.config.load_warning:
            self.status_message.showMessage(self.config.load_warning)
        elif not self.configuration.identity.remembered:
            self.status_message.showMessage(
                "Preset applied for this session, but could not be remembered for the next launch",
                6000,
            )
        elif restored_count == 0:
            self.status_message.showMessage("Ready")
        elif restored_count < 3:
            self.status_message.showMessage(
                "Restored partial settings (some devices/presets unavailable)"
            )
        else:
            self.status_message.showMessage("Restored settings from previous session")

        self._apply_latency_compensation_for_current_devices()
        if (
            "input_channel_mode_choice" in self.__dict__
            and "input_cleanup_mode_choice" in self.__dict__
        ):
            self._apply_input_preferences_for_current_route()

        # Route-specific DSP is more specific than the generic startup/last-used
        # preset and is intentionally applied only after both endpoints resolve.
        if not self.__dict__.get("_login_startup", False):
            self._apply_bound_preset_for_current_route()

        self.input_choice.blockSignals(False)
        self.output_choice.blockSignals(False)
        if "input_channel_mode_choice" in self.__dict__:
            self.input_channel_mode_choice.blockSignals(False)
        if "input_cleanup_mode_choice" in self.__dict__:
            self.input_cleanup_mode_choice.blockSignals(False)

        if config_dirty:
            if not self._save_config_safely():
                self.status_message.showMessage(
                    "Restored settings applied for this session, but could not be saved",
                    6000,
                )

    def _refresh_refused_presets_action(self) -> None:
        """Count the presets in a format too old to open; the entry hides when there are none."""
        count = len(find_presets_refused_for_age())
        self._refused_presets_action.setText(f"Presets That &Can't Be Opened ({count})...")
        self._refused_presets_action.setVisible(count > 0)

    def _show_refused_presets(self) -> None:
        refused = find_presets_refused_for_age()
        if not refused:
            return
        shown = [item.name for item in refused[:MAX_LISTED_REFUSED_PRESETS]]
        if len(refused) > len(shown):
            shown.append(f"and {len(refused) - len(shown)} more")
        # Names come from files; a message is plain text, so any markup in them stays inert.
        dialogs.information(
            self,
            "Presets That Can't Be Opened",
            "These presets are in a format this version no longer converts. "
            f"To keep one, open it in AudioForge {LAST_CONVERTING_VERSION} and save it "
            "again.\n\n" + "\n".join(shown),
        )

    def _on_device_changed(self, changed: ChoiceState | None = None):
        """Save the route; only the picker the user changed, as the other may show a stand-in.

        A saved device that is unplugged leaves its picker on the default device or on nothing,
        and the saved one must still be there when it returns. No ``changed`` saves both.
        """
        if self.__dict__.get("_login_startup_deadline") is not None:
            self._cancel_login_startup()
        self._login_startup = False
        banner = self.shell_texts["device_warning_banner"]
        if banner.text == NO_DESTINATION_WARNING:
            banner.update(shown=False)
        if hasattr(self, "config"):  # Check config is initialized
            if changed is not self.output_choice:
                self._failed_switch_device = ""
                self._set_problem("input_device", None)
                input_identity = self._combo_device_identity(self.input_choice)
                self.config.last_input_device_identity = input_identity
                self.config.last_input_device = self._device_name_from_identity(input_identity)
            if changed is not self.input_choice:
                self._set_problem("output_device", None)
                output_identity = self._combo_device_identity(self.output_choice)
                self.config.last_output_device_identity = output_identity
                self.config.last_output_device = self._device_name_from_identity(output_identity)
            self._apply_input_preferences_for_current_route()
            saved = self._save_config_safely()
            self._apply_latency_compensation_for_current_devices()
            self._apply_bound_preset_for_current_route()
            self._sync_calibration_evidence(force_reset=True)
            if not saved:
                self.status_message.showMessage(
                    "Device route applied for this session, but could not be saved",
                    6000,
                )
            self._update_session_summary()

    def _on_input_channel_mode_changed(self):
        """Persist and apply the selected input channel mixdown mode."""
        if not hasattr(self, "config"):
            return
        mode = self.input_channel_mode_choice.currentData()
        if not is_valid_channel_mode(mode):
            mode = "phase_safe_mono"
        cleanup_mode = getattr(self.config, "input_cleanup_mode", "off")
        self.input_preferences.store(
            self._current_device_route_key(),
            self._current_input_preference_key(),
            channel_mode=mode,
            cleanup_mode=cleanup_mode,
        )
        self._apply_input_channel_mode(mode)
        self._save_input_preferences()
        self._sync_calibration_evidence(force_reset=True)

    def _on_input_cleanup_mode_changed(self):
        """Persist and apply the selected adaptive input cleanup mode."""
        if not hasattr(self, "config"):
            return
        mode = self.input_cleanup_mode_choice.currentData()
        if not is_valid_cleanup_mode(mode):
            mode = "off"
        channel_mode = getattr(self.config, "input_channel_mode", "phase_safe_mono")
        self.input_preferences.store(
            self._current_device_route_key(),
            self._current_input_preference_key(),
            channel_mode=channel_mode,
            cleanup_mode=mode,
        )
        self._apply_input_cleanup_mode(mode)
        self._save_input_preferences()
        self._sync_calibration_evidence(force_reset=True)

    @property
    def input_preferences(self) -> InputPreferences:
        """Read and write the input preferences of whatever config the window holds now."""
        return InputPreferences(self.config)

    def _save_input_preferences(self) -> None:
        saved = self._save_config_safely()
        if not saved:
            self.status_message.showMessage(
                "Input settings applied for this session, but could not be saved", 6000
            )

    def _on_start_clicked(self) -> None:
        """The shared Start/Stop button; the engine starts on the worker, so the window stays alive."""
        self.engine_session.request_start("button")

    def _on_menu_start(self) -> None:
        """File > Start Processing and its shortcut."""
        self.engine_session.request_start("menu")

    def _on_stop_clicked(self) -> None:
        self._request_stop("button")

    def _on_menu_stop(self) -> None:
        self._request_stop("menu")

    def _on_restart_audio_clicked(self) -> None:
        self._cancel_login_startup_for_click()
        self.engine_session.request_restart()

    def _refresh_choose_microphone_menu(self) -> None:
        menu = self.choose_microphone_menu
        menu.clear()
        current = self.input_choice.currentIndex()
        for index in range(self.input_choice.count()):
            identity = coerce_device_identity(self.input_choice.itemData(index))
            if identity is None:
                continue
            item = menu.addAction(self.input_choice.itemText(index))
            item.setCheckable(True)
            item.setChecked(index == current)
            item.triggered.connect(partial(self._on_microphone_chosen, identity))
        if menu.isEmpty():
            menu.addAction("No microphones found").setEnabled(False)

    def _on_microphone_chosen(self, identity: DeviceIdentity, _checked: bool = False) -> None:
        self._cancel_login_startup_for_click()
        self.engine_session.request_input_switch(identity)

    def has_input(self, identity: DeviceIdentity) -> bool:
        return self._find_combo_index_by_identity(self.input_choice, identity) >= 0

    def select_input(self, identity: DeviceIdentity) -> None:
        self._select_combo_identity(self.input_choice, identity)

    def _request_stop(self, source: StopSource) -> None:
        """A Stop the user pressed: live audio asks first, since callers would hear nothing."""
        if source in ("button", "menu") and self.engine_session.stop_needs_confirm():
            # The answer was for live audio; if it stopped meanwhile, a pending retry is not
            # the user's to abandon here.
            if not self._confirm_stop() or not self.engine_session.audio_is_live():
                return
        self._cancel_login_startup_for_click()
        self.engine_session.request_stop(source)

    def _confirm_stop(self) -> bool:
        box = dialogs.MessageDialog(
            self,
            "Stop Audio?",
            "Callers will hear nothing until audio is started again.",
            ("Stop audio", "Keep running"),
            default="Stop audio",
            escape="Keep running",
        )
        self._stop_box = box
        try:
            return box.exec() == "Stop audio"
        finally:
            self._stop_box = None

    def _cancel_login_startup_for_click(self) -> None:
        if self.engine_session.view.busy is None and self.__dict__.get("_login_startup_deadline") is not None:
            self._cancel_login_startup()

    def start_route(self, interactive: bool) -> Route | bool:
        """The route a window Start opens, or the final answer when there is nothing to start."""
        if interactive:
            if self.__dict__.get("_login_startup_deadline") is not None:
                self._cancel_login_startup()
            self._login_startup = False
            self._login_startup_message = ""
        if self.processor.is_running():
            return True

        if "configuration" in self.engine_session.view.mute_reasons:
            self.status_message.showMessage(
                "Audio remains stopped and muted because configuration recovery failed; "
                "reload the preset or restart AudioForge before starting",
                7000,
            )
            self._sync_processing_controls()
            return False

        if self._combo_device_identity(self.output_choice) is None:
            self.status_message.showMessage("Select an available destination before starting")
            banner = self.shell_texts["device_warning_banner"]
            if not banner.shown:
                banner.update(text=NO_DESTINATION_WARNING, shown=True)
            return False

        if self.no_microphone():
            self.status_message.showMessage(NO_MIC_REASON)
            if interactive:
                self.shell_page.setIndex(0)
            return False

        self._apply_input_preferences_for_current_route()
        return (
            self._combo_device_identity(self.input_choice),
            self._combo_device_identity(self.output_choice),
        )

    def selected_route(self) -> Route:
        return selected_device_identities(self)

    def engine_started(self) -> None:
        self._apply_latency_compensation_for_current_devices()

    def _on_session_changed(self, view: SessionView) -> None:
        """Redraw from the engine session; its event names the prompt a transition asks for."""
        stop_box = self._stop_box
        if (
            stop_box is not None
            and not isinstance(view.event, MuteApplied)
            and not self.engine_session.audio_is_live()
        ):
            stop_box.close()  # audio that stopped on its own is not asked about; this is Keep running
        match view.event:
            case MuteApplied():
                tray_mute_action = self.__dict__.get("_tray_mute_action")
                if tray_mute_action is not None:
                    tray_mute_action.blockSignals(True)
                    tray_mute_action.setChecked(view.user_muted)
                    tray_mute_action.blockSignals(False)
                self._update_session_summary()
            case ControlsChanged():
                self._sync_processing_controls()
            case Started(result=result):
                self._failed_switch_device = ""
                self.status_message.showMessage(f"Processing: {result}")
                self._clear_own_microphone_problem()
                self.start_btn_action.setEnabled(False)
                self.stop_btn_action.setEnabled(True)
                self.input_choice.setEnabled(False)
                self.output_choice.setEnabled(False)
                self.refresh_btn_action.setEnabled(False)
                self._processing = True
                self._update_session_summary()
                self._sync_meter_timer()
            case StartFailed(error=error, interactive=interactive, switched_input=switched_input):
                if switched_input is not None:
                    # The label: two microphones of the same name are told apart only there.
                    self._failed_switch_device = self.input_choice.itemText(
                        self._find_combo_index_by_identity(self.input_choice, switched_input)
                    )
                # The Overview names a failed switch on the page, so no dialog covers it.
                self._show_start_failure(error, interactive and switched_input is None)
            case Stopped(source=source):
                self.status_message.showMessage("Processing stopped")
                self._sync_start_action(True)
                self.stop_btn_action.setEnabled(False)
                self.input_choice.setEnabled(True)
                self.output_choice.setEnabled(True)
                self.refresh_btn_action.setEnabled(True)
                self._processing = False
                self.health_monitor.memory = replace(self.health_monitor.memory, device_wait_since=None)
                self._sync_meter_timer()
                self._update_session_summary()
                if source == "own_microphone":
                    self._report_problem("own_microphone", OWN_MICROPHONE_MESSAGE)
            case StopFailed(error=error, source=source):
                dialogs.critical(self, "Error", f"Failed to stop processing:\n{error}")
                if source == "own_microphone":
                    self._report_problem("own_microphone", OWN_MICROPHONE_MESSAGE)
            case Restarted(reason=reason):
                suffix = f" after: {reason}" if reason else ""
                self.status_message.showMessage(
                    f"Audio restarted automatically{suffix}; you may have heard a short gap",
                    4000,
                )
                self._sync_processing_controls()
                self._reconcile_live_monitoring()
            case RestartFailed(error=error):
                message = "The selected devices are not available, so AudioForge keeps retrying"
                self.status_message.showMessage(f"{message}: {error}" if error else message, 6000)
                self._sync_processing_controls()
            case InputSwitchRefused(identity=identity):
                self.status_message.showMessage(
                    f"{identity.name} is no longer in the Input list; refresh the audio devices", 6000
                )
            case BackgroundStopFailed(error=error):
                self.status_message.showMessage(f"Stopping audio failed: {error}; restart AudioForge")
            case AudioBorrowed(started=started):
                if started:
                    self._clear_own_microphone_problem()
                self._sync_processing_controls()
            case AudioReleased(report=report):
                if report.error is not None:
                    self.status_message.showMessage(f"Stopping audio failed: {report.error}", 7000)
                self._sync_processing_controls()

    def _show_start_failure(self, error: Exception, interactive: bool) -> None:
        own_microphone = isinstance(error, OwnMicrophoneError)
        if own_microphone:
            self._set_problem("own_microphone", OWN_MICROPHONE_MESSAGE)
        error_msg = str(error)
        # Provide actionable guidance based on error type
        if "device" in error_msg.lower() or "audio" in error_msg.lower():
            guidance = (
                "Try these steps:\n"
                "1. Press the refresh button (the circular arrow) next to the Output list\n"
                "2. Ensure your microphone is connected\n"
                "3. Check "
                + ("Windows audio settings" if sys.platform == "win32" else "your sound settings")
                + "\n"
                "4. Try selecting a different device"
            )
        else:
            guidance = (
                "Try these steps:\n"
                "1. Stop and restart the application\n"
                "2. Check that no other app is using the audio device"
            )
        if interactive:
            dialogs.critical(
                self,
                "Error Starting Processing",
                # Refreshing the lists cannot help; the message says what does.
                error_msg if own_microphone else f"Failed to start audio processing:\n\n{error}\n\n{guidance}",
            )
        self.status_message.showMessage(f"Could not start processing: {error}")
        self._sync_processing_controls()

    def _sync_processing_controls(self) -> None:
        """Reflect the native processor state after recovery or a failed start."""
        # The engine is mid-call: nothing may be pressed, and the processor is not asked.
        busy = self.engine_session.view.busy is not None
        running = not busy and bool(self.processor.is_running())
        idle = not (busy or running)
        self._sync_start_action(idle)
        self.stop_btn_action.setEnabled(
            not busy
            and (running or self._restart_pending() or self.__dict__.get("_login_startup_deadline") is not None)
        )
        self.input_choice.setEnabled(idle)
        self.output_choice.setEnabled(idle)
        self.refresh_btn_action.setEnabled(idle)
        self.restart_audio_btn_action.setEnabled(not busy)
        self.choose_microphone_btn_action.setEnabled(not busy)
        monitor_action = self.__dict__.get("monitor_toggle_action")
        monitor_choice = self.__dict__.get("monitor_choice")
        if monitor_action is not None:
            can_monitor = running and (monitor_choice is None or monitor_choice.count() > 0)
            monitor_action.setEnabled(can_monitor)
            if not running:
                _set_checked_quietly(monitor_action, False)
                monitor_action.setText("Listen to myself")
                monitor_status = self.__dict__.get("monitor_status_text")
                if monitor_status is not None and monitor_status.text.startswith("Listening"):
                    monitor_status.update(text="")
        if busy:
            return
        self._update_session_summary()
        self._sync_meter_timer()

    def no_microphone(self) -> bool:
        """Whether the device listing worked and found no input to start from."""
        return self._input_listing_empty and self.input_choice.count() == 0

    def _sync_start_action(self, idle: bool) -> None:
        blocked = self.no_microphone()
        self.start_btn_action.setEnabled(idle and not blocked)
        self.start_btn_action.setToolTip(NO_MIC_START_TIP if blocked else ACTION_SPECS["start_btn"].tip)

    def _on_input_list_changed(self) -> None:
        # The engine is not asked while it is mid-call; the session resyncs the controls after.
        if self.engine_session.view.busy is None:
            self._sync_start_action(not self.processor.is_running())

    def _restart_pending(self) -> bool:
        """Whether the engine, streams stopped, is waiting to retry a failed restart; Stop cancels it."""
        getter = getattr(self.processor, "is_recovery_requested", None)
        return callable(getter) and bool(getter())

    def _stop_audio_on_worker(self) -> None:
        """Stop the engine after a failed configuration; a start or recovery on the worker may hold the lock."""
        self.engine_session.stop_in_background()

    def _exec_setup_dialog(self, dialog: SceneDialog, *, commits_edits: bool) -> int:
        """Run a setup dialog inside the configuration's dialog session, the open flag, the recovery pause.

        With ``commits_edits`` the session commits a pending edit first, while calibration
        evidence still syncs, and the dialog's changes become one history entry.
        """
        with self.configuration.dialog_session() if commits_edits else nullcontext():
            self._calibration_dialog_open = True
            try:
                with recovery_paused(self.processor):
                    return _exec_and_release(dialog)
            finally:
                self._calibration_dialog_open = False

    def _on_auto_eq_clicked(self):
        """Open Auto-EQ calibration dialog."""
        if DEBUG:
            logger.debug("Auto-EQ button clicked; opening calibration dialog")

        dialog = CalibrationDialog(self, configuration=self.configuration)
        # Connect signal to handle auto-EQ completion (preset save, undo button enable)
        dialog.auto_eq_applied.connect(self.on_auto_eq_applied)
        self._exec_setup_dialog(dialog, commits_edits=True)
        self._sync_calibration_evidence()
        if DEBUG:
            logger.debug("Calibration dialog closed, result=%s", dialog.result())
            is_running = self.processor.is_running()
            logger.debug("After calibration - processor running=%s", is_running)

    def _on_test_my_sound_clicked(self) -> None:
        from .listening_comparison_dialog import open_test_my_sound

        open_test_my_sound(self)

    def _on_auto_voice_setup_clicked(self) -> bool:
        """Open the multi-stage voice setup wizard."""
        dialog = VoiceSetupDialog(self, configuration=self.configuration)
        applied = False

        def on_applied(target_curve: str) -> None:
            nonlocal applied
            applied = True
            self.on_voice_setup_applied(target_curve)

        dialog.setup_applied.connect(on_applied)
        self._exec_setup_dialog(dialog, commits_edits=True)
        self._sync_calibration_evidence()
        return applied

    def record_setup_result(self, result: dict) -> None:
        """Keep the latest setup outcome for the diagnostics export; the setup dialogs call this."""
        try:
            clean = sanitize_setup_result(result)
        except Exception:
            logger.exception("Setup result could not be recorded")
            return
        if clean is not None:
            self.last_setup_result = clean

    def _calibration_context_key(self) -> str | None:
        route = self._current_device_route_key()
        if route is None:
            return None
        return json.dumps((
            route,
            self.config.input_channel_mode,
            self.config.input_cleanup_mode,
            self._current_capture_format_context(),
            self._processing_mode(),
        ))

    def _update_history_actions(self) -> None:
        history = self.configuration.history
        undo_label = history.undo_label
        redo_label = history.redo_label
        if self._undo_action is not None:
            self._undo_action.setEnabled(history.can_undo)
            self._undo_action.setText(f"&Undo {undo_label}" if undo_label else "&Undo")
        if self._redo_action is not None:
            self._redo_action.setEnabled(history.can_redo)
            self._redo_action.setText(f"&Redo {redo_label}" if redo_label else "&Redo")
        self.redo_button_action.setEnabled(history.can_redo)
        if self._undo_auto_eq_button_action is not None:
            self._undo_auto_eq_button_action.setEnabled(history.can_undo)
            self._undo_auto_eq_button_action.setToolTip(
                f"Undo {undo_label} (Ctrl+Z)"
                if undo_label
                else "No processing-configuration edit to undo"
            )
        self.history_chip.refresh()

    def undo_configuration(self) -> None:
        """Undo one validated processing-configuration snapshot."""
        try:
            undone_label = self.configuration.undo()
        except Exception as error:
            logger.warning("Configuration undo failed", exc_info=True)
            dialogs.warning(
                self,
                "Undo Failed",
                f"The previous configuration could not be restored:\n{error}",
            )
            return
        if undone_label is None:
            self.status_message.showMessage("No configuration change to undo", 3000)
        else:
            self.status_message.showMessage(f"Undid: {undone_label}", 3000)
        self._update_history_actions()

    def redo_configuration(self) -> None:
        """Redo one validated processing-configuration snapshot."""
        try:
            redone_label = self.configuration.redo()
        except Exception as error:
            logger.warning("Configuration redo failed", exc_info=True)
            dialogs.warning(
                self,
                "Redo Failed",
                f"The next configuration could not be restored:\n{error}",
            )
            return
        if redone_label is None:
            self.status_message.showMessage("No configuration change to redo", 3000)
        else:
            self.status_message.showMessage(f"Redid: {redone_label}", 3000)
        self._update_history_actions()

    def _prompt_save_current_preset(
        self,
        *,
        title: str,
        question: str,
        preset_name: str,
        description: str,
    ) -> None:
        if dialogs.question(self, title, question, default="Yes") != "Yes":
            return

        preset = self._get_saveable_preset()
        if preset is None:
            return
        preset.name = preset_name
        preset.description = description
        preset.version = PRESET_FORMAT_VERSION
        self._save_preset_file(preset)

    def _get_saveable_preset(self) -> Preset | None:
        """Save accepted sound, never an interactive write still awaiting the DSP."""
        try:
            self.configuration.flush_writes()
        except RuntimeError:
            return None
        if self._configuration_host.mute_held(CONFIGURATION_MUTE):
            self.status_message.showMessage("Restore a complete configuration before saving", 7000)
            return None
        return self.configuration.current

    def _save_preset_file(self, preset: Preset, *, filepath: Path | None = None) -> Path | None:
        try:
            try:
                filepath = save_preset(preset, filepath=filepath, overwrite=filepath is not None)
            except FileExistsError:
                confirm_reply = dialogs.question(
                    self,
                    "Overwrite Preset?",
                    f"A preset file for '{preset.name}' already exists. Overwrite?",
                    default="No",
                )
                if confirm_reply != "Yes":
                    return None
                filepath = save_preset(preset, overwrite=True)

            persisted = self.configuration.mark_saved(preset, filepath)
            self._set_problem("last_preset", None)
            message = f"Preset saved: {filepath.name}"
            if self._processing_mode() == "raw":
                message += "; Raw Monitor is session-only and was not stored in the preset"
            if not persisted:
                message += "; could not remember it for the next launch"
            self.status_message.showMessage(message, 6000 if not persisted else 3000)
            return filepath
        except (IOError, OSError, TypeError, ValueError) as exc:
            logger.warning("Preset save failed", exc_info=True)
            dialogs.critical(
                self,
                "Error",
                f"Failed to save preset:\n{exc}\n\n"
                "Check you have write permission to the presets folder.",
            )
            return None

    def on_auto_eq_applied(self, target_curve: str):
        """
        Handle auto-EQ application completion.

        Shows undo button, prompts for preset save.

        Args:
            target_curve: The target curve used ('broadcast', 'podcast', etc.)
        """
        from ..config import generate_auto_eq_preset_name

        self.configuration.commit_edit(
            label=f"Auto-EQ ({target_curve.title()})",
            source="auto_eq",
        )

        preset_name = generate_auto_eq_preset_name(target_curve)
        self._prompt_save_current_preset(
            title="Save Auto-EQ as Preset?",
            question=(
                f"Save these full processing-chain settings from Auto-EQ as preset "
                f"'{preset_name}'?"
            ),
            preset_name=preset_name,
            description=(
                "Complete processing preset with Auto-EQ using "
                f"the {target_curve.title()} tone preset"
            ),
        )

    def on_voice_setup_applied(self, target_curve: str):
        """Offer to save the applied voice-setup chain as a preset."""
        self.configuration.commit_edit(
            label=f"Auto Voice Setup ({target_curve.title()})",
            source="voice_setup",
        )
        preset_name = f"Voice Setup {target_curve.title()}"
        self._prompt_save_current_preset(
            title="Save Voice Setup as Preset?",
            question=f"Save these calibrated voice-chain settings as preset '{preset_name}'?",
            preset_name=preset_name,
            description=(
                "Auto-generated voice chain with EQ, gate/VAD, de-esser, and compressor "
                f"tuned for the {target_curve.title()} target"
            ),
        )

    def _on_model_changed(self, index: int):
        state = self.noise_suppression_state
        models = state.models
        # The Quick picker activates the model that is already selected.
        if not 0 <= index < len(models) or models[index][0] == state.get_settings()["model"]:
            return
        try:
            state.set_value("model", models[index][0])
        except RuntimeError as error:
            dialogs.warning(self, "Model Switch Failed", str(error))
        else:
            self.status_message.showMessage(f"Switched to {models[index][1]}")

    # While the error screen stands in for the scene, the window calls act on it.
    def surface(self) -> QWindow:
        """The window on screen: this one, or the error screen's."""
        screen = self.__dict__.get("error_screen")
        return self if screen is None else screen.windowHandle()

    def _on_surface(self, name: str, *args: Any) -> Any:
        """Call the QWindow method ``name`` on the surface: this window's own, or the screen's."""
        surface = self.surface()
        return getattr(QQuickView, name)(self, *args) if surface is self else getattr(surface, name)(*args)

    def show(self) -> None:
        state = self.windowState()
        if state & Qt.WindowState.WindowMinimized:
            self.showMinimized()
        elif state & Qt.WindowState.WindowMaximized:
            self.showMaximized()
        elif state & Qt.WindowState.WindowFullScreen:
            self.showFullScreen()
        else:
            self._on_surface("show")

    def showNormal(self) -> None:
        self._on_surface("showNormal")

    def showMaximized(self) -> None:
        self._on_surface("showMaximized")

    def showMinimized(self) -> None:
        self._on_surface("showMinimized")

    def showFullScreen(self) -> None:
        self._on_surface("showFullScreen")

    def hide(self) -> None:
        self._on_surface("hide")

    def close(self) -> bool:
        return self._on_surface("close")

    def isVisible(self) -> bool:
        return self._on_surface("isVisible")

    def windowState(self) -> Qt.WindowState:
        return self._on_surface("windowState")

    def setWindowState(self, state: Qt.WindowState) -> None:
        self._on_surface("setWindowState", state)

    def windowStates(self) -> Qt.WindowState:
        return self._on_surface("windowStates")

    def setWindowStates(self, states: Qt.WindowState) -> None:
        self._on_surface("setWindowStates", states)

    def raise_(self) -> None:
        self._on_surface("raise_")

    def requestActivate(self) -> None:
        self._on_surface("requestActivate")

    def isMinimized(self) -> bool:
        return bool(self.windowState() & Qt.WindowState.WindowMinimized)

    def _note_normal_geometry(self) -> None:
        if QQuickView.windowState(self) == Qt.WindowState.WindowNoState:
            self._normal_geometry = self.geometry()

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self.on_shown()

    def _on_window_state_changed(self, _state: object = None) -> None:
        self._sync_meter_timer()
        if self.isVisible() and not self.isMinimized():
            self._replay_pending_update_notice()

    def _replay_pending_update_notice(self) -> None:
        pending_update = self.__dict__.get("_pending_update_release")
        if (
            pending_update is not None
            and getattr(self.__dict__.get("config"), "check_for_updates_enabled", True)
            and "status_message" in self.__dict__
        ):
            self._pending_update_release = None
            self.status_message.showMessage(
                f"Update available: AudioForge {pending_update.tag} (you have v{__version__}). "
                "Open Settings > Help > Check for Updates to download.",
                12000,
            )

    def on_shown(self) -> None:
        """The window, or the screen standing in for it, came on screen."""
        self.engine_session.reopen()
        watch = self.__dict__.get("virtual_microphone_watch")
        if watch is not None:
            watch.resume()  # _shutdown stopped it; a window shown again still needs it
        self._sync_meter_timer()
        self._replay_pending_update_notice()

    def hideEvent(self, event) -> None:
        super().hideEvent(event)
        self._sync_meter_timer()

    def event(self, event) -> bool:
        if event.type() == QEvent.Type.ThemeChange:
            self.on_theme_changed()
        return super().event(event)

    def on_theme_changed(self) -> None:
        if "status_message" in self.__dict__ and contrast_theme_changed():
            self.status_message.showMessage(
                "Restart AudioForge to match the new Windows contrast colors", 8000
            )

    def _sync_meter_timer(self) -> None:
        timer = self.__dict__.get("meter_timer")
        if timer is None or self.engine_session.view.in_use:
            return
        try:
            running = self.processor.is_running()
        except (AttributeError, OSError, RuntimeError):
            running = False
        if running and (self.isVisible() and not self.isMinimized() or _compact_shown(self)):
            if not timer.isActive():
                # The getters kept collecting while the timer was stopped; the
                # first tick must not report that whole gap as new clipping.
                self._note_meter_peaks(partial(_level_reading, self.processor), resumed=True)
                timer.start()
        else:
            timer.stop()
            self._clear_input_analyser()
            if not running:
                self._invalidate_live_meters()

    def _invalidate_live_meters(self) -> None:
        self._clear_input_analyser()
        if self.__dict__.get("_live_meters_invalidated"):
            return
        self.input_meter.set_unavailable()
        self.output_meter.set_unavailable()
        self.processing_meters.compressor_gr.set_gain_reduction(None)
        self.processing_meters.update_auto_makeup(None, None)
        self.processing_meters.text_states["current_release"].update(text="--")
        self.processing_meters.deesser_gr.set_gain_reduction(None)
        self.processing_meters.limiter_gr.set_gain_reduction(None)
        self.gate_state.update_vad_confidence(None)
        self._live_meters_invalidated = True

    def _update_meters(self):
        """Refresh available live measurements; keep recovery on its own timer."""
        if self.engine_session.view.in_use:
            return
        try:
            running = self.processor.is_running()
        except (AttributeError, OSError, RuntimeError):
            running = False
        if not running:
            self._invalidate_live_meters()
            self.health_monitor.memory = replace(self.health_monitor.memory, backend_warning=None)
            self._reset_health_labels()
            return
        if self.__dict__.get("_hidden_to_tray") and not self.isVisible() and not _compact_shown(self):
            return
        self._live_meters_invalidated = False

        reading = partial(_level_reading, self.processor)
        self.input_meter.set_levels(reading("get_input_rms_db"), reading("get_input_peak_db"))
        self.output_meter.set_levels(reading("get_output_rms_db"), reading("get_output_peak_db"))
        self._note_meter_peaks(reading)
        self.processing_meters.compressor_gr.set_gain_reduction(reading("get_compressor_gain_reduction_db"))
        self.processing_meters.deesser_gr.set_gain_reduction(reading("get_deesser_gain_reduction_db"))
        self.processing_meters.update_current_release()
        try:
            auto_makeup_enabled = self.processor.get_compressor_auto_makeup_enabled()
        except (AttributeError, OSError, RuntimeError):
            auto_makeup_enabled = False
        self.processing_meters.update_auto_makeup(
            reading("get_compressor_current_lufs") if auto_makeup_enabled else None,
            reading("get_compressor_current_makeup_gain") if auto_makeup_enabled else None,
        )
        self.gate_state.update_vad_confidence(reading("get_vad_probability"))
        # Every other tick: the analyser needs about 30 readings a second, not 60.
        self._analyser_tick = not self.__dict__.get("_analyser_tick", False)
        if self._analyser_tick:
            self._update_input_analyser()

    def _update_input_analyser(self) -> None:
        """Read the input spectrum while the Equalizer page is on screen; clear it anywhere else."""
        analyser = self.__dict__.get("input_analyser")
        if analyser is None:
            return
        if (
            self.shell_page.currentIndex() == self.EQUALIZER_PAGE_INDEX
            and self.isVisible()
            and not self.isMinimized()
        ):
            analyser.poll(self.processor)
        else:
            analyser.clear()

    def _clear_input_analyser(self) -> None:
        analyser = self.__dict__.get("input_analyser")
        if analyser is not None:
            analyser.clear()

    def _note_meter_peaks(self, reading, *, resumed: bool = False) -> None:
        """Take the held peaks and full-scale counts into the meter models.

        The ``take_*`` getters reset what they return, so this is the only
        caller in the app; dialogs and Health read the meter models. With
        ``resumed`` the peaks are taken and dropped and the counts only set a
        new baseline.
        """

        def count(name: str) -> int | None:
            value = reading(name)
            return None if value is None else int(value)

        input_peak = reading("take_input_peak_since_read")
        pre_limiter_peak = reading("take_output_pre_limiter_peak_since_read")
        output_peak = reading("take_output_peak_since_read")
        if resumed:
            input_peak = pre_limiter_peak = output_peak = None
            self.input_meter.forget_full_scale_count()
            self.output_meter.forget_full_scale_count()
        self.input_meter.note_peak(input_peak, input_peak, count("get_input_full_scale_count"))
        self.output_meter.note_peak(pre_limiter_peak, output_peak, count("get_output_full_scale_count"))
        if self.limiter_state.get_applied_settings()["enabled"]:
            # Health calls a limiter holding the output at its ceiling normal, so the
            # marker means a full-scale output only while the limiter is off. Bypass
            # and Raw monitor skip the lookahead limiter, but the final true-peak
            # limiter and the ceiling still apply there.
            self.output_meter.clear_clip_marker()

    def _clear_own_microphone_problem(self) -> None:
        """Called by every start that worked, the window's and a dialog's borrow."""
        if "own_microphone" in self._problems:
            self._set_problem("own_microphone", None)

    def _stop_for_own_microphone(self) -> bool:
        """Linux: stop, once, when a Follow-system-default input would now record AudioForge Mic.

        That happens when the last real microphone goes away: the session manager then makes
        AudioForge Mic the default, and the input would follow it into a loop. The stop also
        takes a pending restart with it, so the engine's own recovery cannot reopen the loop.
        """
        if not records_own_microphone(self._combo_device_identity(self.input_choice)):
            return False
        if not (self.processor.is_running() or self._restart_pending()):
            return False
        logger.warning("Stopping audio: %s", OWN_MICROPHONE_MESSAGE)
        note_own_microphone_refusal()
        self.engine_session.request_stop("own_microphone")
        return True

    def _update_diagnostics(self):
        """Update slower diagnostics and service recovery."""
        if self.engine_session.view.in_use:
            return
        watch = self.__dict__.get("virtual_microphone_watch")
        if watch is not None:
            watch.poll()
        # Before the recovery below, so no restart reopens the loop.
        if self._stop_for_own_microphone():
            return
        if self.__dict__.get("_login_startup_deadline") is not None:
            try:
                self._service_login_startup()
            except Exception:
                logger.exception("Login route restoration failed")
                self._cancel_login_startup("Login stopped: route restoration failed; open AudioForge")
                if self._tray_icon is None or not self._tray_icon.isVisible():
                    app = QGuiApplication.instance()
                    if app is not None:
                        app.exit(1)
        running = self.processor.is_running()
        # What the stopped-state work below reads besides the engine; while it is
        # unchanged, a stopped tick redoes only the recovery service and the summary.
        start_action = self.__dict__.get("start_btn_action")
        stopped_state = None if running else (
            self._restart_pending(),
            self.__dict__.get("_login_startup_deadline") is not None,
            self.__dict__.get("_login_startup_message", ""),
            # Controls left showing a start the engine never reached get resynced.
            start_action is not None and start_action.isEnabled(),
        )
        stopped_changed = stopped_state is None or stopped_state != self.__dict__.get("_stopped_tick_state")
        self._stopped_tick_state = stopped_state
        sync_meters = getattr(self, "_sync_meter_timer", None)
        if callable(sync_meters) and stopped_changed:
            sync_meters()
        if not running:
            self._processing = False
            self.health_monitor.memory = replace(
                self.health_monitor.memory, device_wait_since=None, backend_warning=None
            )
            if stopped_changed:
                self._reset_health_labels()
            # Only service native recovery while stopped if a restart or login
            # wait is actually pending (avoid dispatching worker tasks 4x/sec
            # indefinitely while idle in the tray). If a processor stand-in
            # does not expose is_recovery_requested(), keep polling safely.
            has_recovery_probe = callable(getattr(self.processor, "is_recovery_requested", None))
            pending_work = (
                stopped_changed
                or self._restart_pending()
                or not has_recovery_probe
                or self.__dict__.get("_login_startup_deadline") is not None
            )
            if pending_work:
                self.engine_session.tick()
            is_visible_fn = getattr(self, "isVisible", None)
            is_minimized_fn = getattr(self, "isMinimized", None)
            window_visible = bool(is_visible_fn()) if callable(is_visible_fn) else True
            window_minimized = bool(is_minimized_fn()) if callable(is_minimized_fn) else False
            diag_timer = self.__dict__.get("diagnostics_timer")
            if diag_timer is not None:
                idle_hidden = (
                    not pending_work
                    and (not window_visible or window_minimized)
                )
                target_interval = 1000 if idle_hidden else 250
                if diag_timer.interval() != target_interval:
                    diag_timer.setInterval(target_interval)
            if stopped_changed:
                self._sync_processing_controls()
            elif window_visible and not window_minimized:
                # Route, preset, mode and mute edits made while stopped show here.
                update_summary = getattr(self, "_update_session_summary", None)
                if callable(update_summary):
                    update_summary()
            return

        reading = self.health_monitor.read(
            self.processor,
            self.input_meter,
            self.output_meter,
            limiter_enabled=bool(self.limiter_state.get_settings()["enabled"]),
            output_muted=self.engine_session.view.output_muted,
            processing=self._processing,
        )
        diag_timer = self.__dict__.get("diagnostics_timer")
        if diag_timer is not None and diag_timer.interval() != 250:
            diag_timer.setInterval(250)
        if reading is None:
            self.processing_meters.limiter_gr.set_gain_reduction(None)
            self._show_health(READINGS_UNAVAILABLE)
        else:
            limiter = reading[0].get("limiter_gain_reduction_db")
            self.processing_meters.limiter_gr.set_gain_reduction(
                float(limiter) if isinstance(limiter, int | float) else None
            )
            self._show_health(self.health_monitor.judge(*reading, now=time.monotonic()))
        # Missing presentation data must not suppress native recovery service.
        poll_monitor = getattr(self, "_poll_monitor_health", None)
        if callable(poll_monitor):
            poll_monitor()
        self.engine_session.tick()

    def _preferred_monitor_combo_index(self, combo: ChoiceState) -> int:
        """Pick the first non-virtual output different from the primary Output."""
        primary = self._combo_device_identity(self.output_choice)
        fallback = -1
        for index in range(combo.count()):
            identity = combo.itemData(index)
            name = identity.name if isinstance(identity, DeviceIdentity) else combo.itemText(index)
            if is_virtual_cable_name(name):
                continue
            same_as_primary = (
                primary is not None
                and isinstance(identity, DeviceIdentity)
                and (
                    (primary.endpoint_id and identity.endpoint_id == primary.endpoint_id)
                    or (not primary.endpoint_id and identity.name == primary.name)
                )
            )
            if not same_as_primary:
                return index
            if fallback < 0:
                fallback = index
        return fallback if fallback >= 0 else (0 if combo.count() > 0 else -1)

    def _apply_monitor_gain(self, gain: float) -> None:
        clamped = max(0.0, min(1.0, float(gain)))
        setter = getattr(self.processor, "set_monitor_gain", None)
        if callable(setter):
            try:
                setter(clamped)
            except Exception:
                logger.debug("Could not apply monitor gain", exc_info=True)

    def _on_monitor_volume_changed(self, percent: float) -> None:
        gain = max(0.0, min(1.0, float(percent) / 100.0))
        self.config.monitor_volume = gain
        self._apply_monitor_gain(gain)

    def _on_monitor_volume_committed(self) -> None:
        self._save_config_safely()

    def _on_monitor_device_changed(self, _index: int) -> None:
        identity = self._combo_device_identity(self.monitor_choice)
        if identity is not None and identity_is_persistable(
            self._combo_identities(self.monitor_choice), identity
        ):
            self.config.monitor_device_identity = identity
            self._save_config_safely()
        monitor_action = self.__dict__.get("monitor_toggle_action")
        if monitor_action is not None and monitor_action.isChecked():
            self._start_live_monitoring()

    def _on_monitor_toggled(self, checked: bool) -> None:
        if checked:
            self._start_live_monitoring()
        else:
            self._stop_live_monitoring()

    def _start_live_monitoring(self) -> None:
        monitor_action = self.monitor_toggle_action
        monitor_status = self.monitor_status_text
        if not self.processor.is_running():
            _set_checked_quietly(monitor_action, False)
            monitor_action.setText("Listen to myself")
            monitor_status.update(text="Start audio first to listen to yourself.", status="warn")
            return
        starter = getattr(self.processor, "start_monitoring", None)
        if not callable(starter):
            _set_checked_quietly(monitor_action, False)
            monitor_action.setText("Listen to myself")
            monitor_status.update(text="Headphone monitoring is unavailable in this build.", status="warn")
            return
        identity = self._combo_device_identity(self.monitor_choice)
        if identity is None:
            _set_checked_quietly(monitor_action, False)
            monitor_action.setText("Listen to myself")
            monitor_status.update(text="Choose headphones first.", status="warn")
            return
        self._apply_monitor_gain(self.config.monitor_volume)
        try:
            opened = starter(
                device_name=identity.name,
                device_name_ordinal=identity.name_ordinal,
                device_endpoint_id=identity.endpoint_id,
            )
        except Exception as exc:
            message = str(exc).strip() or "Could not start headphone monitoring."
            # Ensure any previously active monitor stream is also stopped when a
            # device switch is rejected so the UI and native stream never diverge.
            self._stop_live_monitoring(status_message=message)
            self.status_message.showMessage(message, 6000)
            return
        monitor_action.setText("Listening")
        note = f"Listening on {opened}"
        if is_virtual_cable_name(str(opened)):
            note += " (warning: virtual cable selected)"
        monitor_status.update(text=note, status="ok")
        if (
            identity_is_persistable(self._combo_identities(self.monitor_choice), identity)
            and self.config.monitor_device_identity != identity
        ):
            self.config.monitor_device_identity = identity
            self._save_config_safely()

    def _stop_live_monitoring(self, *, status_message: str = "") -> None:
        stopper = getattr(self.processor, "stop_monitoring", None)
        if callable(stopper):
            try:
                stopper()
            except Exception:
                logger.debug("Could not stop monitor stream", exc_info=True)
        monitor_action = self.__dict__.get("monitor_toggle_action")
        if monitor_action is not None:
            _set_checked_quietly(monitor_action, False)
            monitor_action.setText("Listen to myself")
        monitor_status = self.__dict__.get("monitor_status_text")
        if monitor_status is not None:
            monitor_status.update(text=status_message, status="warn" if status_message else "")

    def _reconcile_live_monitoring(self) -> None:
        """Re-arm headphone monitoring if the toggle is on after an automatic restart."""
        monitor_action = self.__dict__.get("monitor_toggle_action")
        if monitor_action is None or not monitor_action.isChecked():
            return
        engine_session = self.__dict__.get("engine_session")
        if engine_session is not None and engine_session.view.busy is not None:
            return
        if not self.processor.is_running():
            return
        is_monitoring = getattr(self.processor, "is_monitoring", None)
        if callable(is_monitoring) and not is_monitoring():
            self._start_live_monitoring()

    def _poll_monitor_health(self) -> None:
        monitor_action = self.__dict__.get("monitor_toggle_action")
        if monitor_action is None or not monitor_action.isChecked():
            return
        error_getter = getattr(self.processor, "monitor_error", None)
        if callable(error_getter):
            err = error_getter()
            if err:
                message = f"Headphone monitoring stopped: {err}"
                self._stop_live_monitoring(status_message=message)
                self.status_message.showMessage(message, 6000)
                return
        self._reconcile_live_monitoring()

    def _show_health(self, view: HealthView) -> None:
        """Render one tick's Health view; ``health.HealthMonitor`` decides it."""
        if view.reset:
            self._reset_health_labels(running=True)
        for key, chip in view.chips.items():
            self._set_health_chip(key, chip.text, chip.state)
            if chip.tip is not None:
                self.shell_texts[key].update(tip=chip.tip)
        for message, timeout in view.messages:
            self.status_message.showMessage(message, timeout)
        if view.advice is not None:
            self.shell_texts["health_advice_label"].update(text=view.advice)
        if not view.reset:
            self._update_health_summary()

    def _update_health_summary(self) -> None:
        """Summarize the worst health chip and say what to do about it."""
        rows = [
            Chip(self.shell_texts[key].text, self.shell_texts[key].state)
            for key in HEALTH_DECISION_KEYS + HEALTH_LAYOUT_KEYS
        ]
        summary = health_summary(rows, mute_error=self.engine_session.view.mute_error)
        self._set_health_chip("health_summary_label", summary.text, summary.state)
        self.shell_texts["health_advice_label"].update(text=summary.tip)
        self.shell_texts["health_summary_label"].update(tip=summary.tip)
        self._update_session_summary()

    def _export_diagnostics(self) -> None:
        """Export an allowlisted support snapshot off the realtime path."""
        filepath = dialogs.save_file_name(
            self,
            "Export AudioForge Diagnostics",
            diagnostics_filename(__version__),
            ["JSON Files (*.json)", "All Files (*)"],
        )
        if not filepath:
            return

        try:
            runtime = dict(self.processor.get_runtime_diagnostics())
            # Without levels a microphone that delivers silence looks healthy.
            for key in ("input_rms_db", "input_peak_db"):
                try:
                    runtime[key] = float(getattr(self.processor, f"get_{key}")())
                except (AttributeError, OSError, RuntimeError, TypeError, ValueError, OverflowError):
                    runtime[key] = None  # one failed read must not lose the report
            runtime.update(own_microphone_diagnostics())
            preset = self.configuration.current.to_dict()
            snapshot = build_diagnostics_snapshot(
                app_version=__version__,
                runtime_diagnostics=RuntimeSnapshot.parse(runtime),
                config=self.config,
                processing_settings=preset,
                input_device=self._combo_device_identity(self.input_choice),
                output_device=self._combo_device_identity(self.output_choice),
                processing_sample_rate_hz=int(self.processor.sample_rate()),
                output_sample_rate_hz=int(self.processor.output_sample_rate()),
                running=bool(self.processor.is_running()),
                setup_result=self.last_setup_result,
                interface=self._interface_snapshot(),
            )
            write_diagnostics_snapshot(filepath, snapshot)
        except Exception:
            logger.exception("Diagnostics export failed")
            dialogs.critical(
                self,
                "Diagnostics Export Failed",
                "AudioForge could not create the diagnostics file. Check that the folder "
                "is writable and has free space, then try again.",
            )
            return

        self.status_message.showMessage("Privacy-safe diagnostics exported", 4000)
        text = (
            "The snapshot was saved without raw audio, device names, "
            "environment variables, secrets, or arbitrary paths."
        )
        if snapshot["setup_result"] is not None:
            text += (
                " It lists the outcome, reason codes and numbers of your last Voice Setup or "
                "Auto-EQ run, but not the messages shown to you."
            )
        dialogs.information(self, "Diagnostics Exported", text)

    def _interface_snapshot(self) -> dict[str, str | None]:
        """Which view is showing and why, as fixed words for the diagnostics export."""
        if "quick_bridge" in self.__dict__:
            from .quick_shell import graphics_api

            return {"view": "quick", "classic_reason": "none", "graphics_api": graphics_api(self)}
        return {
            "view": "error",
            "classic_reason": self.quick_view_failure,
            "graphics_api": self.quick_view_graphics_api,
        }

    def _show_licenses(self):
        """Open the notices shipped with this copy of AudioForge."""
        root = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parents[3]))
        notices = root / "licenses"
        if not (notices / "THIRD_PARTY_NOTICES.md").is_file() or not QDesktopServices.openUrl(
            QUrl.fromLocalFile(str(notices))
        ):
            dialogs.warning(
                self,
                "License Notices",
                f"Unable to open the bundled license notices. Check: {notices}",
            )

    def _on_auto_update_checks_toggled(self, enabled: bool) -> None:
        enabled_flag = bool(enabled)
        self.config.check_for_updates_enabled = enabled_flag
        if not enabled_flag:
            self._pending_update_release = None
        self._save_preference(
            "Automatic update checks enabled"
            if enabled_flag
            else "Automatic update checks disabled"
        )

    @staticmethod
    def _emit_update_check_result(
        window_ref: weakref.ReferenceType[Any],
        info: object,
        interactive: bool,
    ) -> None:
        window = window_ref()
        if window is None or getattr(window, "_quitting", True):
            return
        try:
            window._update_check_ready.emit(info, interactive)
        except RuntimeError:
            pass

    def _start_background_update_check(self) -> None:
        if self._quitting or self.__dict__.get("_update_check_in_flight", False):
            return
        if not getattr(self.config, "check_for_updates_enabled", True):
            return
        if not update_check.should_auto_check():
            return
        if time.monotonic() < float(self.__dict__.get("_update_check_retry_after", 0.0)):
            return
        if not update_check.should_check_now(
            getattr(self.config, "last_update_check_utc", "")
        ):
            return
        win_ref = weakref.ref(self)
        self._update_check_in_flight = True
        started = update_check.check_for_update_async(
            __version__,
            lambda info: self._emit_update_check_result(win_ref, info, False),
        )
        if not started:
            self._update_check_in_flight = False

    def _check_for_updates_interactive(self) -> None:
        if self.__dict__.get("_update_check_in_flight", False):
            self.status_message.showMessage("Already checking GitHub for updates...", 3000)
            return
        self._update_check_in_flight = True
        self.status_message.showMessage("Checking GitHub for a newer AudioForge release...", 4000)
        win_ref = weakref.ref(self)
        started = update_check.check_for_update_async(
            __version__,
            lambda info: self._emit_update_check_result(win_ref, info, True),
            force=True,
        )
        if not started:
            self._update_check_in_flight = False

    def _on_update_check_result(self, result: object, interactive: bool) -> None:
        self._update_check_in_flight = False
        if self._quitting:
            return
        if not interactive and not getattr(self.__dict__.get("config"), "check_for_updates_enabled", True):
            self._pending_update_release = None
            return
        if isinstance(result, update_check.UpdateCheckResult):
            if result.status in {"update", "up_to_date"}:
                self._update_check_retry_after = 0.0
                config = self.__dict__.get("config")
                if config is not None and hasattr(config, "last_update_check_utc"):
                    config.last_update_check_utc = update_check.utc_now_iso()
                    try:
                        save_config(config)
                    except OSError:
                        logger.warning(
                            "Could not persist last_update_check_utc timestamp",
                            exc_info=True,
                        )
            elif result.status == "error" and not interactive:
                # Back off background retries for 1 hour after a network/API error.
                self._update_check_retry_after = time.monotonic() + 3600.0
        info = (
            result.release
            if isinstance(result, update_check.UpdateCheckResult) and result.status == "update"
            else result if isinstance(result, update_check.ReleaseInfo)
            else None
        )
        if info is not None:
            banner = (
                f"Update available: AudioForge {info.tag} (you have v{__version__}). "
                "Open Settings > Help > Check for Updates to download."
            )
            hidden_or_min = not self.isVisible() or self.isMinimized()
            if hidden_or_min and not interactive:
                # Re-show once when the user opens or un-minimizes the window.
                self._pending_update_release = info
            else:
                self._pending_update_release = None
            self.status_message.showMessage(banner, 12000)
            tray_icon = self.__dict__.get("_tray_icon")
            if (
                not interactive
                and hidden_or_min
                and tray_icon is not None
                and tray_icon.isVisible()
            ):
                tray_icon.showMessage(
                    "AudioForge Update Available",
                    f"AudioForge {info.tag} is available (you have v{__version__}). "
                    "Open Settings > Help > Check for Updates to download.",
                    QSystemTrayIcon.MessageIcon.Information,
                    8000,
                )
            if interactive:
                reply = dialogs.question(
                    self,
                    "Update Available",
                    f"AudioForge {info.tag} is available (you are running v{__version__}).\n\n"
                    "Open the download page in your browser?",
                    ("Download", "Later"),
                    default="Download",
                )
                if reply == "Download":
                    QDesktopServices.openUrl(QUrl(info.url))
            return
        if interactive:
            if isinstance(result, update_check.UpdateCheckResult) and result.status == "error":
                dialogs.warning(
                    self,
                    "Could Not Check for Updates",
                    "AudioForge could not reach GitHub right now. "
                    "Check your internet connection or try again later.",
                )
            else:
                dialogs.information(
                    self,
                    "Up to Date",
                    f"AudioForge v{__version__} is already the latest release.",
                )

    def _show_about(self):
        """Show about dialog."""
        dialogs.about(
            self,
            # The version is in the title too: UI Automation reads a window title
            # reliably, but not the rich text of a message box.
            f"About AudioForge v{__version__}",
            f"<h2>AudioForge v{__version__}</h2>"
            "<p>Low-latency microphone audio processor</p>"
            "<p>AudioForge source: MIT. Uses Qt and PySide6 under LGPLv3, "
            "with separately licensed dependencies. See Settings &gt; Help &gt; Licenses "
            "for the complete notices and library replacement instructions.</p>"
            "<p>Inspired by SteelSeries GG Sonar ClearCast AI</p>"
            "<h3>Processing Chain:</h3>"
            "<p>Mic -&gt; Input Cleanup -&gt; Gate -&gt; AI Noise -&gt; De-Esser -&gt; EQ -&gt; Comp -&gt; True-Peak Limiter -&gt; Output</p>"
            "<h3>Features:</h3>"
            "<ul>"
            "<li>Threshold and Silero VAD-assisted gating</li>"
            "<li>RNNoise plus opt-in DeepFilterNet suppression</li>"
            "<li>Phase-safe mono and tracked hum cleanup</li>"
            "<li>Auto-EQ and uncertainty-aware Auto Voice Setup</li>"
            "<li>10-band EQ, dynamic de-esser, and compressor</li>"
            "<li>Band-limited true-peak output protection</li>"
            "<li>Runtime health, recovery, and calibration diagnostics</li>"
            "</ul>"
            "<p><b>Target neural-suppression latency:</b> up to about 35ms</p>",
        )

    def _reset_dropped_samples(self):
        """Reset the dropped samples counter."""
        if self.processor:
            self.processor.reset_dropped_samples()
            self.status_message.showMessage("Dropped-sample count reset to zero", 3000)

    def _report_load(self, outcome: LoadOutcome) -> bool:
        """Tell the user how a preset load went; True when it loaded."""
        configuration = self.configuration
        if outcome.status is LoadStatus.NOT_APPLIED and not outcome.read_failed:
            if configuration.history_started and self.__dict__.get("_login_startup_deadline") is None:
                dialogs.critical(self, "Preset Not Applied", str(outcome.error))
            else:
                self.config.load_warning = "\n".join(filter(None, (
                    self.config.load_warning, f"Could not restore preset: {outcome.error}"
                )))
        if not outcome.loaded or outcome.preset is None:
            return False
        preset, origin = outcome.preset, outcome.origin
        if configuration.history_started and not configuration.replaying:
            loaded = {origin.builtin_id} if origin.builtin_id is not None else set()
            if origin.path is not None:
                loaded |= {
                    str(origin.path),
                    _startup_custom_file_id(origin.path.name),
                    f"{STARTUP_CUSTOM_PREFIX}{preset.name}",
                }
            for key, failed_id in self.__dict__.get("_failed_presets", {}).items():
                if failed_id in loaded:
                    self._set_problem(key, None)
        message = f"Loaded preset: {preset.name}"
        if not outcome.remembered:
            message += "; applied for this session, but could not be remembered for the next launch"
        self.status_message.showMessage(message, 3000 if outcome.remembered else 6000)
        return True

    def _ask_to_save_sound_changes(self) -> bool:
        """Ask before unsaved sound changes are replaced; True to go on."""
        question = "Save your sound changes before continuing?"
        if self._processing_mode() == "raw":
            question += "\nRaw Monitor is session-only and will not be restored from a preset."
        reply = dialogs.question(
            self, "Unsaved Sound Changes",
            question,
            ("Save", "Discard", "Cancel"),
            default="Save",
        )
        if reply == "Save":
            return self._save_preset()
        return reply == "Discard"

    def _save_preset(self) -> bool:
        """Update an owned preset; imported and built-in sounds require Save As."""
        identity = self.configuration.identity
        path = identity.path
        if path is None or Path(path).resolve().parent != get_presets_dir().resolve():
            return self._save_preset_as()
        preset = self._get_saveable_preset()
        if preset is None:
            return False
        preset.name = identity.name
        preset.description = identity.description
        return self._save_preset_file(preset, filepath=Path(path)) is not None

    def _save_preset_as(self) -> bool:
        identity = self.configuration.identity
        name = dialogs.get_text(self, "Save Preset As", "Preset name:", identity.name)
        if name is None or not name.strip():
            return False
        preset = self._get_saveable_preset()
        if preset is None:
            return False
        preset.name = name.strip()
        preset.description = identity.description
        return self._save_preset_file(preset) is not None

    def _load_preset(self):
        """Load a preset from file."""
        presets_dir = get_presets_dir()

        filepath = dialogs.open_file_name(
            self,
            "Load Preset",
            str(presets_dir),
            ["JSON Files (*.json)", "All Files (*.*)"],
        )

        if not filepath:
            return

        try:
            requested_path = Path(filepath)
            try:
                preset = load_preset(requested_path)
                preset_path = requested_path
            except PresetValidationError:
                preset, preset_path = import_preset(requested_path)
            self._report_load(self.configuration.load(preset, PresetOrigin(path=preset_path), remember=True))
        except PresetValidationError as e:
            # Actionable error for validation failures
            logger.warning("Preset validation failed", exc_info=True)
            dialogs.warning(
                self,
                "Invalid Preset",
                f"Could not load preset:\n\n{e}\n\n"
                "Please check the preset file and correct the invalid values.",
            )
        except json.JSONDecodeError as e:
            # Actionable error for malformed JSON
            logger.warning("Preset JSON decode failed", exc_info=True)
            dialogs.warning(
                self,
                "Invalid Preset File",
                f"The preset file is not valid JSON:\n\n"
                f"Error at line {e.lineno}: {e.msg}\n\n"
                "Please check the file format or try a different preset.",
            )
        except Exception as e:
            # Fallback for unexpected errors with actionable guidance
            logger.exception("Preset load failed")
            dialogs.critical(
                self,
                "Error Loading Preset",
                f"Failed to load preset:\n\n{type(e).__name__}: {e}\n\n"
                "If this problem persists, try:\n"
                "1. Check that the file exists and is readable\n"
                "2. Verify the file is a valid AudioForge preset\n"
                "3. Try loading a different preset",
            )

    def _open_presets_folder(self):
        """Open the presets folder in the file explorer."""
        presets_dir = get_presets_dir()
        if not presets_dir.is_dir() or not QDesktopServices.openUrl(QUrl.fromLocalFile(str(presets_dir))):
            dialogs.warning(
                self,
                "Presets Folder",
                f"Unable to open the presets folder. Check: {presets_dir}",
            )

    def closeEvent(self, event):
        self.handle_close(event)

    def handle_close(self, event):
        """Close the window, or the error screen standing in for it."""
        # A Windows sign-out or shutdown waits on this close, so it never asks or refuses.
        session_ending = _session_is_ending()
        if not self._quitting and not session_ending:
            if (
                self._tray_icon is not None
                and self._tray_icon.isVisible()
                and self._close_to_tray_action is not None
                and self._close_to_tray_action.isChecked()
            ):
                choice = "tray"
            else:
                choice = self._quit_choice()
            if choice == "tray":
                self._hide_to_tray()
            if choice != "quit":
                event.ignore()
                return

        if not session_ending and not self.configuration.confirm_discard():
            self._quitting = False
            self._quit_dont_ask = False
            event.ignore()
            return
        self._quitting = True
        saved = self._shutdown()
        if not saved and not session_ending:
            dialogs.warning(
                self,
                "Settings Not Saved",
                "Audio processing has stopped, but window settings could not be saved.",
            )
        event.accept()
        app = QGuiApplication.instance()
        if app is not None and not QGuiApplication.quitOnLastWindowClosed():
            # The app quits by itself only with this window: the compact window and the tray stay
            # up while it is hidden. Not at once, so a renderer relaunch that fails can show it again.
            QTimer.singleShot(0, self._quit_after_close)

    def _quit_after_close(self) -> None:
        app = QGuiApplication.instance()
        if app is not None and self._quitting and not self.isVisible():
            app.quit()

    def _shutdown(self) -> bool:
        """Save the settings and stop audio; closeEvent and an app quit without a close share this."""
        eq_state = self.__dict__.get("eq_state")
        if eq_state is not None:
            eq_state.release_original()  # a held compare must not reach the saved settings
        if self._quit_dont_ask:
            self.config.confirm_quit_when_live = False
        watch = self.__dict__.get("virtual_microphone_watch")
        if watch is not None:
            watch.stop()
        _close_compact_window(self)
        return self.engine_session.shutdown(ENGINE_CALL_WAIT_MS, save=self._save_on_shutdown)

    def _save_on_shutdown(self) -> bool:
        self._unregister_mute_hotkey()
        if self._tray_icon is not None:
            self._tray_icon.hide()
        # The client area, as setGeometry() restores it, and unaffected by maximizing.
        screen = self.__dict__.get("error_screen")
        normal = self._normal_geometry if screen is None else screen.normalGeometry()
        geometry = {
            "x": normal.x(),
            "y": normal.y(),
            "width": normal.width(),
            "height": normal.height(),
        }
        if self.windowState() & Qt.WindowState.WindowMaximized:
            geometry["maximized"] = True
        self.config.window_geometry = geometry
        return self._save_ui_state()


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


def run_app():
    """Run the AudioForge application."""
    return run_qt_app(MainWindow)


if __name__ == "__main__":
    sys.exit(run_app())
