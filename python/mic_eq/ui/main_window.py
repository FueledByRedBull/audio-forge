"""
Main window for AudioForge application

Adapted from Spectral Workbench project.

DEBUG: Added terminal logging for processor state tracking
"""

from PySide6.QtCore import QEvent, QObject, QRect, QSize, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QAction, QDesktopServices, QGuiApplication, QIcon
from PySide6.QtQuick import QQuickView
import os
import sys
import time
from collections.abc import Callable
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
from .warmth_state import WarmthState
from .deesser_state import DeEsserState
from .compressor_state import CompressorState
from .gate_state import GateState
from .level_meter import LevelMeter
from .input_analyser import InputAnalyser
from .health import HealthMonitor
from .app_bootstrap import run_qt_app
from .device_selection import (
    default_device_index,
    find_identity_index,
    preferred_output_index,
)
from .engine_session import EngineSession, MuteApplied
from .engine_tasks import EngineTasks, attempt
from .tray import QSystemTrayIcon
from .processing_mode_state import ProcessingModeState
from .undo_chip import UndoChip
from .processing_configuration import ProcessingConfiguration, StageStates
from .shell_specs import (
    ACTION_SPECS,
    CHOICE_SPECS,
    HEALTH_DECISION_KEYS as HEALTH_DECISION_KEYS,
    HEALTH_LAYOUT_KEYS as HEALTH_LAYOUT_KEYS,
    TEXT_SPECS,
)
from .desktop_integration import MuteHotkeyField, activate_window
from .. import AudioProcessor, __version__, list_input_devices, list_output_devices
from ..config import (
    DeviceIdentity,
    BUILTIN_PRESETS as BUILTIN_PRESETS,
    save_config,
    load_config,
    coerce_device_identity,
)
from .main_window_parts.desktop import DesktopIntegrationMixin
from .main_window_parts.devices import DeviceRouteMixin
from .main_window_parts.diagnostics import DiagnosticsMixin
from .main_window_parts.latency import LatencyMixin
from .main_window_parts.menus import MenusMixin
from .main_window_parts.monitoring import MonitoringMixin
from .main_window_parts.mute_hotkey import MuteHotkeyMixin
from .main_window_parts.presets import PresetsMixin, _WindowPresetLibrary
from .main_window_parts.session import AudioSessionMixin
from .main_window_parts.setup_dialogs import SetupDialogsMixin
from .main_window_parts.shared import (
    DEFAULT_MUTE_HOTKEY,
    HEALTH_NOT_READ as HEALTH_NOT_READ,
    HOLD_MUTE_REASON as HOLD_MUTE_REASON,
    HOLD_NEEDS_PORTAL as HOLD_NEEDS_PORTAL,
    MAX_LISTED_REFUSED_PRESETS as MAX_LISTED_REFUSED_PRESETS,
    NO_DESTINATION_WARNING as NO_DESTINATION_WARNING,
    NO_MIC_START_TIP as NO_MIC_START_TIP,
    SESSION_ENDING_PROPERTY as SESSION_ENDING_PROPERTY,
    TRAY_HOST_SERVICE as TRAY_HOST_SERVICE,
    logger,
)
from .main_window_parts.shutdown import ShutdownMixin
from .main_window_parts.startup import StartupMixin
from .main_window_parts.updates import UpdatesMixin
from .main_window_parts.window_surface import WindowSurface, WindowSurfaceMixin

if TYPE_CHECKING:
    from .apo_transport import ApoTransportController
    from .compact_window import CompactWindow
    from .desktop_integration import GlobalMuteHotkey
    from .platform_services import PlatformServicesCoordinator
    from .tray import TrayIcon
    from .verify_self_test import VerifySelfTestService


DEFAULT_WINDOW_WIDTH = 1440
DEFAULT_WINDOW_HEIGHT = 960
MINIMUM_WINDOW_WIDTH = 900
MINIMUM_WINDOW_HEIGHT = 640
# The pages in navigation order; the shared page state and the page stack follow it.
PAGE_NAMES = ("Overview", "Health", "Settings", "Equalizer")
NO_INPUT_PLACEHOLDER = "Nothing to select yet"
SAVE_PROBLEM = "Settings could not be saved, so recent changes may be lost when AudioForge closes."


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
        config = getattr(self._window, "config", None)
        if str(getattr(config, "processing_transport", "virtual_cable")) == "direct_apo":
            sync = getattr(self._window, "_apply_v130_dsp_settings", None)
            if callable(sync):
                sync()

    def calibration_context_key(self) -> str | None:
        return self._window._calibration_context_key()

    def sync_calibration_evidence(self, *, force_reset: bool = False) -> None:
        self._window._sync_calibration_evidence(force_reset=force_reset)

    def show_status(self, text: str, timeout_ms: int) -> None:
        self._window.status_message.showMessage(text, timeout_ms)

    def configuration_changed(self) -> None:
        self._window._note_configuration_preset_change()
        self._window._update_session_summary()
        self._window._update_history_actions()
        config = getattr(self._window, "config", None)
        if str(getattr(config, "processing_transport", "virtual_cable")) == "direct_apo":
            sync = getattr(self._window, "_apply_v130_dsp_settings", None)
            if callable(sync):
                sync()


class MainWindow(
    MenusMixin,
    DeviceRouteMixin,
    AudioSessionMixin,
    StartupMixin,
    DesktopIntegrationMixin,
    MuteHotkeyMixin,
    PresetsMixin,
    LatencyMixin,
    SetupDialogsMixin,
    DiagnosticsMixin,
    MonitoringMixin,
    UpdatesMixin,
    WindowSurfaceMixin,
    ShutdownMixin,
    QQuickView,
):
    """Main application window for AudioForge: the Qt Quick window of the main scene.

    It keeps the name it had as a widget window, as the bootstrap, the dialogs and the tests
    know it. When Qt Quick cannot draw, a widget screen (quick_error_screen.py) stands in for
    it; the window calls below then act on that screen.

    The commands live in the mixins of ``main_window_parts``, one module per concern.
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

    def __init__(
        self,
        *,
        login_startup: bool = False,
        tray_host: bool = False,
        ui_window: bool = False,
    ):
        super().__init__()
        self.window_surface = WindowSurface(self)
        self.setTitle("AudioForge - Microphone Audio Processor")
        # The commands whose shortcuts work anywhere in the window (the scene's Shortcuts, or
        # the error screen's actions); no menu bar holds them.
        self.window_actions: list[QAction] = []
        # The restored size and place, kept while the window is neither maximized nor minimized.
        self._normal_geometry = QRect()
        for changed in (self.xChanged, self.yChanged, self.widthChanged, self.heightChanged):
            changed.connect(self._note_normal_geometry)
        self.windowStateChanged.connect(self._on_window_state_changed)
        self.visibleChanged.connect(self._on_window_visible_changed)

        # Create audio processor
        self.processor = AudioProcessor()
        from .apo_transport import ApoTransportController
        from .platform_services import PlatformServicesCoordinator
        from .verify_self_test import VerifySelfTestService

        self._active_consumers: tuple[str, ...] = ()
        self._used_by_text = ""
        self._applying_app_rule_preset = False
        self._game_mode_paused = False
        self._power_suspended = False
        self._v130_telemetry: dict[str, Any] = {}
        self._last_v130_diag_sample_at = 0.0
        self._last_observed_preset_id = ""
        self._resident_tray_host = False
        self._tray_host = bool(tray_host)
        self._ui_window = bool(ui_window)
        self.apo_transport: "ApoTransportController" = ApoTransportController()
        self.verify_self_test: "VerifySelfTestService" = VerifySelfTestService(
            processor=self.processor,
            apo_transport=self.apo_transport,
            input_device_getter=self._current_input_device_name,
        )
        self.platform_services: "PlatformServicesCoordinator" = PlatformServicesCoordinator(
            on_consumers_changed=self._on_consumers_changed,
            on_app_preset_matched=self._on_app_preset_matched,
            on_game_mode_changed=self._on_game_mode_changed,
            on_power_suspend=self._on_power_suspend,
            on_power_resume=self._on_power_resume,
            on_screen_lock_changed=self._on_screen_lock_changed,
        )
        self._engine = EngineTasks(self)
        # Owns Start, Stop, recovery and the output mute; the window redraws from its views.
        self.engine_session = EngineSession(
            self.processor,
            self._engine,
            self,
            recovery_allowed_cb=self._can_attempt_recovery,
        )
        # The Input list's label of the microphone a switch from the Overview could not start
        # on, until a start works or another input is picked; the Overview says so meanwhile.
        self._failed_switch_device = ""
        stop_audio = self._stop_audio_on_worker
        self.limiter_state = LimiterState(self.processor, self, stop_audio=stop_audio)
        self.warmth_state = WarmthState(self.processor, self, stop_audio=stop_audio)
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
                deesser=self.deesser_state, compressor=self.compressor_state,
                warmth=self.warmth_state, limiter=self.limiter_state,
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
        self._undo_action: QAction | None = None
        self._redo_action: QAction | None = None
        self._calibration_dialog_open = False
        self._processing = False
        self.health_monitor = HealthMonitor()
        # The latest Voice Setup or Auto-EQ outcome, kept for the diagnostics export.
        self.last_setup_result: dict | None = None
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
        # The field owns the configured/displayed hotkey key; config.mute_hotkey is "" when off.
        self.mute_hotkey_field = MuteHotkeyField(
            self, self.config.mute_hotkey or DEFAULT_MUTE_HOTKEY,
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
        self.engine_session.changed.connect(self._sync_direct_apo_on_session_event)
        self.engine_session.changed.connect(lambda _view: self._sync_platform_poll_timer())
        for state in (
            self.limiter_state, self.warmth_state, self.deesser_state, self.compressor_state,
            self.gate_state, self.eq_state, self.noise_suppression_state,
        ):
            state.writeFailed.connect(
                lambda message: self.status_message.showMessage(message, 7000)
            )
            state.recoveryFailed.connect(
                lambda _message: self.engine_session.hold_mute("configuration", True)
            )
        for state in (
            self.limiter_state, self.warmth_state, self.deesser_state, self.compressor_state, self.eq_state,
        ):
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
        if not self._login_startup and not self._tray_host:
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

        # Low-rate platform consumer, per-app rule, and game-mode poll timer.
        self._platform_poll_timer = QTimer(self)
        self._platform_poll_timer.setInterval(1500)
        self._platform_poll_timer.timeout.connect(self._poll_platform_services)
        if not os.environ.get("AUDIOFORGE_SMOKE_TEST"):
            app = QGuiApplication.instance()
            if app is not None:
                try:
                    self.platform_services.install_power_filter(app, window=self)
                except Exception:
                    logger.warning("Could not install platform power filter", exc_info=True)
            self._sync_platform_poll_timer()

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
            on_changed=self._on_processing_mode_state_changed,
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
            if action_spec.shortcut:
                # No menu holds this action; the window owns its shortcut even if Quick fails.
                action.setShortcut(action_spec.shortcut)
                # Holding the keys must not flap a live mute, as the global hotkey does not.
                action.setAutoRepeat(False)
                self.window_actions.append(action)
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

    def _show_deesser_auto_hint(self) -> None:
        """Tell the de-esser inspector why Threshold and Ratio are dimmed."""
        self.shell_texts["deesser_auto_hint"].update(shown=bool(self.deesser_state.get_settings()["auto_enabled"]))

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

    def _save_preference(self, message: str) -> None:
        """Save the settings and put ``message`` on the status line, saying if the save failed."""
        saved = self._save_config_safely()
        if not saved:
            message += "; preference could not be saved"
        self.status_message.showMessage(message, 3000 if saved else 5000)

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

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self.on_shown()

    def _on_window_visible_changed(self, visible: bool) -> None:
        self._sync_platform_poll_timer()
        if visible and self.__dict__.get("_platform_poll_timer") is not None:
            self._poll_platform_services()

    def _on_window_state_changed(self, _state: object = None) -> None:
        self._sync_meter_timer()
        if self.isVisible() and not self.isMinimized():
            self._replay_pending_update_notice()

    def hideEvent(self, event) -> None:
        super().hideEvent(event)
        self._sync_meter_timer()

    def event(self, event) -> bool:
        if event.type() == QEvent.Type.ThemeChange:
            self.on_theme_changed()
        return super().event(event)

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
                    self._save_config_safely()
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
                "Open Settings > Help > Check for updates to download."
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
                    "Open Settings > Help > Check for updates to download.",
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
                    "Could not check for updates",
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

    def _on_consumers_changed(self, consumers: tuple[str, ...], used_by_text: str) -> None:
        self._active_consumers = tuple(consumers)
        self._used_by_text = str(used_by_text or "")
        self.__dict__.setdefault("_v130_telemetry", {})["used_by_text"] = self._used_by_text
        self._update_session_summary()

    def _on_app_preset_matched(self, preset_id: str | None) -> None:
        if self.__dict__.get("_quitting", False) or not preset_id:
            return
        configuration = self.__dict__.get("configuration")
        if configuration is None or not callable(getattr(configuration, "load_id", None)):
            return
        self._applying_app_rule_preset = True
        try:
            outcome = configuration.load_id(preset_id, remember=False)
            report_load = getattr(self, "_report_load", None)
            if callable(report_load):
                report_load(outcome)
            self._last_observed_preset_id = preset_id
            if str(getattr(self.config, "processing_transport", "virtual_cable")) == "direct_apo":
                self._apply_v130_dsp_settings()
        except Exception:
            logger.warning("Could not apply app preset rule %r", preset_id, exc_info=True)
        finally:
            self._applying_app_rule_preset = False

    def _on_game_mode_changed(self, active: bool) -> None:
        pause_ui = bool(getattr(self.__dict__.get("config"), "game_mode_pause_ui", True))
        self._game_mode_paused = bool(active) and pause_ui
        self.__dict__.setdefault("_v130_telemetry", {})["game_mode_active"] = bool(active)
        self._sync_meter_timer()

    def _suspend_audio_for_power(self) -> None:
        processor = self.__dict__.get("processor")
        if processor is None or self.__dict__.get("_power_suspended", False):
            return
        try:
            running = bool(processor.is_running())
        except (AttributeError, OSError, RuntimeError):
            running = False
        if not running:
            return
        self._power_suspended = True
        session = self.__dict__.get("engine_session")
        if session is not None and callable(getattr(session, "request_stop", None)):
            session.request_stop("window")

    def _resume_audio_after_power(self) -> None:
        if not self.__dict__.get("_power_suspended", False):
            return
        self._power_suspended = False
        if self.__dict__.get("_quitting", False):
            return
        processor = self.__dict__.get("processor")
        try:
            running = bool(processor is not None and processor.is_running())
        except (AttributeError, OSError, RuntimeError):
            running = False
        if running:
            return
        session = self.__dict__.get("engine_session")
        if session is not None and callable(getattr(session, "request_start", None)):
            session.request_start("open")

    def _current_input_device_name(self) -> str | None:
        input_choice = self.__dict__.get("input_choice")
        if input_choice is not None:
            name = self._device_name_from_identity(self._combo_device_identity(input_choice))
            if name:
                return name
        config = self.__dict__.get("config")
        fallback = (
            str(getattr(config, "last_input_device", "") or "").strip()
            if config is not None
            else ""
        )
        return fallback or None

    def _on_processing_mode_state_changed(self) -> None:
        self._update_session_summary()
        config = self.__dict__.get("config")
        if str(getattr(config, "processing_transport", "virtual_cable")) == "direct_apo":
            self._apply_v130_dsp_settings()

    def _sync_direct_apo_on_session_event(self, view: Any) -> None:
        if not isinstance(getattr(view, "event", None), MuteApplied):
            return
        config = self.__dict__.get("config")
        if str(getattr(config, "processing_transport", "virtual_cable")) != "direct_apo":
            return
        apo = self.__dict__.get("apo_transport")
        if apo is not None and callable(getattr(apo, "set_output_muted", None)):
            try:
                apo.set_output_muted(bool(view.mute_requested))
            except Exception:
                logger.warning("Could not mirror mute state to Direct APO", exc_info=True)

    def _can_attempt_recovery(self) -> bool:
        """Gate automatic engine recovery while the restart circuit breaker is open."""
        services = self.__dict__.get("platform_services")
        if services is None:
            return True
        try:
            can_attempt = getattr(services, "can_attempt_restart", None)
            if callable(can_attempt):
                return bool(can_attempt())
            breaker = getattr(services, "restart_breaker", None)
            if breaker is not None and callable(getattr(breaker, "is_open", None)):
                clock = getattr(services, "_clock", time.monotonic)
                return not bool(breaker.is_open(clock()))
            snapshot_fn = getattr(services, "status_snapshot", None)
            if callable(snapshot_fn):
                snap = snapshot_fn()
                return not bool(getattr(snap, "breaker_tripped", False))
        except Exception:
            logger.debug("Could not query restart circuit breaker state", exc_info=True)
        return True

    def begin_tray_host(self) -> None:
        """Start resident Virtual Cable tray hosting without keeping GPU textures allocated."""
        if getattr(self, "_tray_icon", None) is not None:
            self._hidden_to_tray = True
            self._hide_to_tray()
        else:
            self._hidden_to_tray = True
            self.hide()
            surface_fn = getattr(self, "surface", None)
            if callable(surface_fn):
                try:
                    surface = surface_fn()
                    release = getattr(surface, "releaseResources", None)
                    if callable(release):
                        release()
                except Exception:
                    logger.debug(
                        "Could not release QML scene-graph resources in begin_tray_host",
                        exc_info=True,
                    )
        start_on_open = getattr(self, "_maybe_start_audio_on_open", None)
        if not self.__dict__.get("_quitting", False) and callable(start_on_open):
            start_on_open()

    def quit_application(self) -> None:
        """Close the window and exit the Qt application."""
        self._quitting = True
        if self.close():
            app = QGuiApplication.instance()
            if app is not None:
                app.quit()

    def _on_power_suspend(self) -> None:
        self._suspend_audio_for_power()

    def _on_power_resume(self) -> None:
        self._resume_audio_after_power()

    def _on_screen_lock_changed(self, locked: bool) -> None:
        is_locked = bool(locked)
        config = self.__dict__.get("config")
        if bool(getattr(config, "auto_mute_on_screen_lock", False)):
            self.set_temporary_output_mute(is_locked, reason="screen_lock")
            if str(getattr(config, "processing_transport", "virtual_cable")) == "direct_apo":
                apo = self.__dict__.get("apo_transport")
                if apo is not None and callable(getattr(apo, "set_output_muted", None)):
                    try:
                        session = self.__dict__.get("engine_session")
                        target_muted = (
                            True
                            if is_locked
                            else bool(session.view.mute_requested) if session is not None else False
                        )
                        apo.set_output_muted(target_muted)
                    except Exception:
                        logger.warning("Could not mirror screen-lock mute to Direct APO", exc_info=True)
        if bool(getattr(config, "power_release_on_lock", True)):
            if is_locked:
                self._suspend_audio_for_power()
            else:
                self._resume_audio_after_power()

    def _should_poll_platform_consumers(self) -> bool:
        if self.isVisible():
            return True
        services = self.__dict__.get("platform_services")
        if services is None:
            return False
        needs_fn = getattr(services, "needs_background_consumer_poll", None)
        if callable(needs_fn):
            return bool(needs_fn())
        return False

    def _is_audio_or_apo_active(self) -> bool:
        processor = self.__dict__.get("processor")
        if processor is not None:
            is_running = getattr(processor, "is_running", None)
            if callable(is_running):
                try:
                    if is_running():
                        return True
                except (AttributeError, OSError, RuntimeError):
                    pass
        apo = self.__dict__.get("apo_transport")
        config = self.__dict__.get("config")
        if (
            apo is not None
            and str(getattr(config, "processing_transport", "virtual_cable")) == "direct_apo"
            and callable(getattr(apo, "is_alive", None))
        ):
            try:
                if apo.is_alive():
                    return True
            except Exception:
                pass
        return False

    def _sync_platform_poll_timer(self) -> None:
        timer = self.__dict__.get("_platform_poll_timer")
        if timer is None:
            return
        if self.__dict__.get("_quitting", False) or os.environ.get("AUDIOFORGE_SMOKE_TEST"):
            timer.stop()
            return
        services = self.__dict__.get("platform_services")
        needs_background = False
        if services is not None:
            needs_fn = getattr(services, "needs_background_poll", None)
            if callable(needs_fn):
                needs_background = bool(needs_fn())
            else:
                needs_consumer_fn = getattr(services, "needs_background_consumer_poll", None)
                needs_consumer = (
                    bool(needs_consumer_fn())
                    if callable(needs_consumer_fn)
                    else False
                )
                needs_game_fn = getattr(services, "needs_background_game_mode_poll", None)
                needs_game = (
                    bool(needs_game_fn())
                    if callable(needs_game_fn)
                    else False
                )
                needs_background = needs_consumer or needs_game
        if self.isVisible() or needs_background:
            has_processor = self.__dict__.get("processor") is not None
            active_now = self._is_audio_or_apo_active() if has_processor else True
            target_interval = 1500 if (active_now or needs_background) else 4000
            set_interval = getattr(timer, "setInterval", None)
            interval_fn = getattr(timer, "interval", None)
            if callable(set_interval) and (
                not callable(interval_fn) or interval_fn() != target_interval
            ):
                set_interval(target_interval)
            if not timer.isActive():
                timer.start()
        else:
            timer.stop()

    def _poll_platform_services(self) -> None:
        if self.__dict__.get("_quitting", False) or os.environ.get("AUDIOFORGE_SMOKE_TEST"):
            return
        services = self.__dict__.get("platform_services")
        if services is None:
            return
        should_poll_fn = getattr(self, "_should_poll_platform_consumers", None)
        should_poll_consumers = (
            bool(should_poll_fn())
            if callable(should_poll_fn)
            else MainWindow._should_poll_platform_consumers(self)
        )
        if should_poll_consumers:
            try:
                services.poll_consumers_and_rules()
            except Exception:
                logger.warning("Platform consumer/rule poll failed", exc_info=True)
        config = self.__dict__.get("config")
        if config is not None and hasattr(config, "game_mode_pause_ui"):
            game_mode_ui_enabled = bool(getattr(config, "game_mode_pause_ui"))
        else:
            game_mode_ui_enabled = bool(getattr(services, "_game_mode_pause_ui", False))
        needs_bg_game_fn = getattr(services, "needs_background_game_mode_poll", None)
        needs_bg_game = bool(needs_bg_game_fn()) if callable(needs_bg_game_fn) else False
        is_visible_fn = getattr(self, "isVisible", None)
        is_minimized_fn = getattr(self, "isMinimized", None)
        window_showing = (
            (bool(is_visible_fn()) if callable(is_visible_fn) else True)
            and not (bool(is_minimized_fn()) if callable(is_minimized_fn) else False)
        )
        has_processor = self.__dict__.get("processor") is not None
        active_now = self._is_audio_or_apo_active() if has_processor else True
        should_poll_game_mode = needs_bg_game or (
            window_showing and game_mode_ui_enabled and active_now
        )
        if should_poll_game_mode:
            try:
                services.poll_game_mode()
            except Exception:
                logger.warning("Platform game-mode poll failed", exc_info=True)

    def _current_preset_id(self) -> str:
        configuration = self.__dict__.get("configuration")
        if configuration is not None:
            identity = getattr(configuration, "identity", None)
            path = getattr(identity, "path", None) if identity is not None else None
            if path is not None:
                return f"custom-file:{Path(path).name}"
        config = self.__dict__.get("config")
        return str(getattr(config, "last_preset", "") or "")

    def _note_configuration_preset_change(self) -> None:
        if self.__dict__.get("_applying_app_rule_preset", False):
            return
        current = self._current_preset_id()
        previous = str(self.__dict__.get("_last_observed_preset_id", "") or "")
        if current and current != previous:
            self._last_observed_preset_id = current
            services = self.__dict__.get("platform_services")
            if services is not None and callable(getattr(services, "note_manual_preset_change", None)):
                try:
                    services.note_manual_preset_change(current)
                except Exception:
                    logger.warning("Could not record manual preset change", exc_info=True)

    def _sync_platform_services_from_config(self) -> None:
        services = self.__dict__.get("platform_services")
        config = self.__dict__.get("config")
        if services is None or config is None:
            return
        input_name = ""
        input_choice = self.__dict__.get("input_choice")
        if input_choice is not None:
            input_name = self._device_name_from_identity(self._combo_device_identity(input_choice))
        if not input_name:
            input_name = str(getattr(config, "last_input_device", "") or "")
        baseline_preset_id = self._current_preset_id()
        if callable(getattr(services, "apply_config", None)):
            try:
                services.apply_config(
                    config,
                    input_device_name=input_name or None,
                    baseline_preset_id=baseline_preset_id or None,
                )
            except Exception:
                logger.warning("Could not sync platform services from config", exc_info=True)
        sync_timer = getattr(self, "_sync_platform_poll_timer", None)
        if callable(sync_timer):
            sync_timer()

    def _apply_v130_dsp_settings(self) -> None:
        """Push v5 AEC3, DeepFilter v1.30, and VoiceGuard settings to native DSP and Direct APO."""
        config = self.__dict__.get("config")
        if config is None:
            return
        mode_map = {"conservative": 0, "moderate": 1, "aggressive": 2}
        aec_enabled = bool(getattr(config, "aec_enabled", False))
        aec_mode_str = str(getattr(config, "aec_suppression_mode", "moderate") or "moderate")
        aec_mode = mode_map.get(aec_mode_str, 1)
        aec_delay_ms = float(getattr(config, "aec_fixed_delay_ms", 0.0) or 0.0)
        aec_ref_device = str(getattr(config, "aec_reference_device", "") or "") or None
        df_voice_hold = bool(getattr(config, "df_voice_hold_enabled", False))
        df_adaptive_ladder = bool(getattr(config, "df_adaptive_ladder_enabled", False))
        vg_click = bool(getattr(config, "vg_click_ducking_enabled", False))
        vg_pop = bool(getattr(config, "vg_pop_guard_enabled", False))
        vg_speech = bool(getattr(config, "vg_speech_protection_enabled", False))
        vg_click_db = float(getattr(config, "vg_click_max_attenuation_db", 12.0))
        vg_pop_hz = float(getattr(config, "vg_pop_max_hpf_hz", 150.0))
        vg_speech_db = float(getattr(config, "vg_max_speech_attenuation_db", 15.0))

        processor = self.__dict__.get("processor")
        if processor is not None:
            set_aec = getattr(processor, "set_aec_settings", None)
            if callable(set_aec):
                try:
                    set_aec(aec_enabled, aec_mode, aec_delay_ms, aec_ref_device)
                except Exception:
                    logger.warning("Could not apply AEC settings to processor", exc_info=True)
            set_hold = getattr(processor, "set_deepfilter_voice_hold_enabled", None)
            if callable(set_hold):
                try:
                    set_hold(df_voice_hold)
                except Exception:
                    logger.warning("Could not apply DeepFilter Voice Hold setting", exc_info=True)
            set_ladder = getattr(processor, "set_deepfilter_adaptive_ladder_enabled", None)
            if callable(set_ladder):
                try:
                    set_ladder(df_adaptive_ladder)
                except Exception:
                    logger.warning("Could not apply DeepFilter Adaptive Ladder setting", exc_info=True)
            set_vg = getattr(processor, "set_voice_guard_settings", None)
            if callable(set_vg):
                try:
                    set_vg(
                        click_ducking_enabled=vg_click,
                        pop_guard_enabled=vg_pop,
                        speech_protection_enabled=vg_speech,
                        click_max_attenuation_db=vg_click_db,
                        pop_max_hpf_hz=vg_pop_hz,
                        max_speech_attenuation_db=vg_speech_db,
                    )
                except Exception:
                    logger.warning("Could not apply VoiceGuard settings to processor", exc_info=True)

        if str(getattr(config, "processing_transport", "virtual_cable")) == "direct_apo":
            apo = self.__dict__.get("apo_transport")
            if apo is not None and callable(getattr(apo, "sync_params", None)):
                configuration = self.__dict__.get("configuration")
                processing_settings = (
                    configuration.current.to_dict()
                    if configuration is not None and hasattr(configuration, "current")
                    else None
                )
                mode = self._processing_mode() if "processing_mode_state" in self.__dict__ else "normal"
                session = self.__dict__.get("engine_session")
                output_muted = bool(session.view.mute_requested) if session is not None else False
                try:
                    apo.sync_params(
                        config,
                        processing_settings=processing_settings,
                        bypass=mode == "bypass",
                        raw_monitor=mode == "raw",
                        output_muted=output_muted,
                    )
                except Exception:
                    logger.warning("Could not sync v1.30 settings to Direct APO", exc_info=True)

    def set_aec_settings(
        self,
        *,
        enabled: bool | None = None,
        suppression_mode: str | None = None,
        fixed_delay_ms: float | None = None,
        reference_device: str | None = None,
    ) -> None:
        if enabled is not None:
            self.config.aec_enabled = bool(enabled)
        if suppression_mode is not None:
            normalized = str(suppression_mode).strip().lower()
            if normalized in {"conservative", "moderate", "aggressive"}:
                self.config.aec_suppression_mode = normalized
        if fixed_delay_ms is not None:
            self.config.aec_fixed_delay_ms = max(0.0, min(500.0, float(fixed_delay_ms)))
        if reference_device is not None:
            self.config.aec_reference_device = str(reference_device)
        self._apply_v130_dsp_settings()
        self._save_config_safely()

    def set_deepfilter_v130_settings(
        self,
        *,
        voice_hold_enabled: bool | None = None,
        adaptive_ladder_enabled: bool | None = None,
    ) -> None:
        if voice_hold_enabled is not None:
            self.config.df_voice_hold_enabled = bool(voice_hold_enabled)
        if adaptive_ladder_enabled is not None:
            self.config.df_adaptive_ladder_enabled = bool(adaptive_ladder_enabled)
        self._apply_v130_dsp_settings()
        self._save_config_safely()

    def set_voice_guard_settings(
        self,
        *,
        click_ducking_enabled: bool | None = None,
        pop_guard_enabled: bool | None = None,
        speech_protection_enabled: bool | None = None,
        click_max_attenuation_db: float | None = None,
        pop_max_hpf_hz: float | None = None,
        max_speech_attenuation_db: float | None = None,
    ) -> None:
        if click_ducking_enabled is not None:
            self.config.vg_click_ducking_enabled = bool(click_ducking_enabled)
        if pop_guard_enabled is not None:
            self.config.vg_pop_guard_enabled = bool(pop_guard_enabled)
        if speech_protection_enabled is not None:
            self.config.vg_speech_protection_enabled = bool(speech_protection_enabled)
        if click_max_attenuation_db is not None:
            self.config.vg_click_max_attenuation_db = float(click_max_attenuation_db)
        if pop_max_hpf_hz is not None:
            self.config.vg_pop_max_hpf_hz = float(pop_max_hpf_hz)
        if max_speech_attenuation_db is not None:
            self.config.vg_max_speech_attenuation_db = float(max_speech_attenuation_db)
        self._apply_v130_dsp_settings()
        self._save_config_safely()

    def set_mic_volume_lock(
        self,
        *,
        enabled: bool | None = None,
        percent: float | None = None,
    ) -> None:
        if enabled is not None:
            self.config.mic_volume_lock_enabled = bool(enabled)
        if percent is not None:
            self.config.mic_volume_lock_percent = max(1.0, min(100.0, float(percent)))
        self._sync_platform_services_from_config()
        self._save_config_safely()

    def set_processing_transport(
        self,
        transport: str,
        *,
        apo_endpoint_id: str | None = None,
        apo_disable_raw_bypass: bool | None = None,
    ) -> None:
        normalized = str(transport).strip().lower()
        if normalized in {"virtual_cable", "direct_apo"}:
            self.config.processing_transport = normalized
        if apo_endpoint_id is not None:
            self.config.apo_endpoint_id = str(apo_endpoint_id)
        if apo_disable_raw_bypass is not None:
            self.config.apo_disable_raw_bypass = bool(apo_disable_raw_bypass)
        self._apply_v130_dsp_settings()
        self._sync_platform_services_from_config()
        self._sync_meter_timer()
        self._save_config_safely()

    def set_status_pill_settings(
        self,
        *,
        enabled: bool | None = None,
        corner: str | None = None,
    ) -> None:
        if enabled is not None:
            self.config.status_pill_enabled = bool(enabled)
        if corner is not None:
            self.config.status_pill_corner = str(corner)
        self._sync_platform_services_from_config()
        self._save_config_safely()

    def set_power_and_lock_settings(
        self,
        *,
        power_release_on_lock: bool | None = None,
        auto_mute_on_screen_lock: bool | None = None,
        game_mode_pause_ui: bool | None = None,
    ) -> None:
        if power_release_on_lock is not None:
            self.config.power_release_on_lock = bool(power_release_on_lock)
        if auto_mute_on_screen_lock is not None:
            self.config.auto_mute_on_screen_lock = bool(auto_mute_on_screen_lock)
        if game_mode_pause_ui is not None:
            self.config.game_mode_pause_ui = bool(game_mode_pause_ui)
            if not self.config.game_mode_pause_ui and self.__dict__.get("_game_mode_paused", False):
                self._game_mode_paused = False
                self._sync_meter_timer()
        self._sync_platform_services_from_config()
        self._save_config_safely()

    def set_app_preset_rules(
        self,
        rules: list[Any],
        *,
        restore_on_exit: bool | None = None,
    ) -> None:
        self.config.app_preset_rules = list(rules)
        if restore_on_exit is not None:
            self.config.app_preset_restore_on_exit = bool(restore_on_exit)
        self._sync_platform_services_from_config()
        self._save_config_safely()

    def _handle_ipc_command(
        self,
        command: str,
        payload: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Handle headless IPC/CLI commands in both Virtual Cable and Direct APO modes."""
        cmd = str(command or "").strip().lower()
        data = payload if isinstance(payload, dict) else {}
        config = self.__dict__.get("config")
        transport = str(getattr(config, "processing_transport", "virtual_cable"))
        apo = self.__dict__.get("apo_transport")
        processor = self.__dict__.get("processor")
        running = bool(processor is not None and processor.is_running())

        if cmd in {"mute", "unmute"}:
            muted = cmd == "mute"
            action = self.__dict__.get("user_mute_checkbox_action")
            if action is not None:
                action.setChecked(muted)
            else:
                self._on_user_mute_toggled(muted)
            if transport == "direct_apo" and apo is not None and callable(getattr(apo, "set_output_muted", None)):
                apo.set_output_muted(muted)
            return {"ok": True, "command": cmd, "muted": muted, "transport": transport}

        if cmd == "toggle-mute":
            if (
                transport == "direct_apo"
                and not running
                and apo is not None
                and callable(getattr(apo, "is_alive", None))
                and apo.is_alive()
                and callable(getattr(apo, "toggle_output_muted", None))
            ):
                toggled = apo.toggle_output_muted()
                muted = bool(toggled) if toggled is not None else not bool(getattr(config, "user_muted", False))
            else:
                session = self.__dict__.get("engine_session")
                current = bool(session.view.user_muted) if session is not None else bool(getattr(config, "user_muted", False))
                muted = not current
                action = self.__dict__.get("user_mute_checkbox_action")
                if action is not None:
                    action.setChecked(muted)
                else:
                    self._on_user_mute_toggled(muted)
            return {"ok": True, "command": cmd, "muted": muted, "transport": transport}

        if cmd == "toggle-aec":
            next_enabled = not bool(getattr(config, "aec_enabled", False))
            self.set_aec_settings(enabled=next_enabled)
            return {"ok": True, "command": cmd, "aec_enabled": next_enabled, "transport": transport}

        if cmd == "set-preset":
            preset_id = str(
                data.get("preset_id") or data.get("preset") or data.get("name") or ""
            ).strip()
            if not preset_id:
                return {"ok": False, "command": cmd, "error": "missing preset_id"}
            configuration = self.__dict__.get("configuration")
            if configuration is None or not callable(getattr(configuration, "load_id", None)):
                return {"ok": False, "command": cmd, "error": "configuration unavailable"}
            outcome = configuration.load_id(preset_id, remember=True)
            report_load = getattr(self, "_report_load", None)
            loaded = bool(report_load(outcome)) if callable(report_load) else bool(getattr(outcome, "loaded", False))
            if loaded:
                self._note_configuration_preset_change()
                if transport == "direct_apo":
                    self._apply_v130_dsp_settings()
            return {"ok": loaded, "command": cmd, "preset_id": preset_id, "transport": transport}

        if cmd == "quit":
            quit_fn = getattr(self, "quit_application", None)
            if callable(quit_fn):
                quit_fn()
            return {"ok": True, "command": cmd, "transport": transport}

        if cmd == "show":
            show_fn = getattr(self, "_show_from_tray", None)
            if callable(show_fn):
                show_fn()
            else:
                activate_window(self)
            return {"ok": True, "command": cmd, "transport": transport}

        if cmd == "status":
            telemetry = self.__dict__.get("_v130_telemetry", {})
            session = self.__dict__.get("engine_session")
            apo_alive = False
            if apo is not None and callable(getattr(apo, "is_alive", None)):
                try:
                    apo_alive = bool(apo.is_alive())
                except Exception:
                    apo_alive = False
            return {
                "ok": True,
                "command": cmd,
                "transport": transport,
                "running": running,
                "muted": bool(session.view.mute_requested) if session is not None else bool(getattr(config, "user_muted", False)),
                "aec_enabled": bool(getattr(config, "aec_enabled", False)),
                "preset_id": self._current_preset_id(),
                "apo_alive": apo_alive,
                "apo_status": str(telemetry.get("apo_status", "unknown")),
                "game_mode_active": bool(telemetry.get("game_mode_active", False)),
                "used_by_text": str(self.__dict__.get("_used_by_text", "") or ""),
            }

        return {"ok": False, "command": cmd, "error": f"unknown command: {cmd}"}

    def closeEvent(self, event):
        self.handle_close(event)


def run_app():
    """Run the AudioForge application."""
    return run_qt_app(MainWindow)


if __name__ == "__main__":
    sys.exit(run_app())
