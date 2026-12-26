"""The window's command menus: File, Edit, Presets, Help and Options."""
# The methods annotate ``self`` as the window that inherits them, which is not a supertype of the mixin.
# pyright: reportGeneralTypeIssues=false

import sys
from typing import TYPE_CHECKING

from PySide6.QtGui import QAction, QActionGroup

from ...config import BUILTIN_PRESETS
from ..action_menu import ActionMenu
from ..processing_configuration import PresetOrigin
from ..startup_presets import startup_builtin_id as _startup_builtin_id
from .shared import DEFAULT_MUTE_HOTKEY, MUTE_HOTKEY_MODE_LABELS

if TYPE_CHECKING:
    from ..main_window import MainWindow


class MenusMixin:
    """Builds the menus and wires each entry to its command."""

    def _setup_menubar(self: "MainWindow"):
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

        diagnostics_action = QAction("Export &diagnostics...", self)
        diagnostics_action.setShortcut("Ctrl+Shift+D")
        diagnostics_action.setToolTip(
            "Save a privacy-safe support snapshot without audio or device names."
        )
        diagnostics_action.triggered.connect(self._export_diagnostics)
        help_menu.addAction(diagnostics_action)

        help_menu.addSeparator()

        updates_action = QAction("Check for &updates...", self)
        updates_action.triggered.connect(self._check_for_updates_interactive)
        help_menu.addAction(updates_action)

        auto_updates_action = QAction("Automatic update chec&ks", self)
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

    def _setup_options_menu(self: "MainWindow"):
        """Setup Options menu with startup preset selector."""
        options_menu = self._options_menu = ActionMenu("&Options", self)

        setup_action = QAction("Run Guided &Setup...", self)
        setup_action.setToolTip(
            "Select a route, verify native streams, measure latency, and run Auto Voice Setup."
        )
        setup_action.triggered.connect(self._show_first_run_setup)
        options_menu.addAction(setup_action)
        options_menu.addSeparator()

        # Startup preset submenu
        startup_menu = options_menu.addMenu("Startup &preset...")
        self._startup_preset_menu = startup_menu
        self._startup_custom_actions: list[QAction] = []

        # "Last used" option (default, checked if startup_preset is empty)
        last_used_action = QAction("Last used", self)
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
        self._update_startup_preset_menu()

        options_menu.addSeparator()

        device_preset_menu = options_menu.addMenu("Preset for current &route")
        self._device_preset_menu = device_preset_menu
        self._device_preset_actions: dict[str, QAction] = {}
        self._device_custom_actions: list[QAction] = []
        self._device_custom_separator: QAction | None = None

        self.auto_apply_device_presets_action = QAction(
            "Automatically apply route presets", self
        )
        self.auto_apply_device_presets_action.setCheckable(True)
        self.auto_apply_device_presets_action.setChecked(
            self.config.auto_apply_device_presets
        )
        self.auto_apply_device_presets_action.toggled.connect(
            self._on_auto_apply_device_presets_toggled
        )
        device_preset_menu.addAction(self.auto_apply_device_presets_action)

        clear_route_preset = QAction("No route preset", self)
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
        self._update_device_preset_menu()

        options_menu.addSeparator()

        self.save_route_input_preference_action = QAction(
            "Save input settings for current route", self
        )
        self.save_route_input_preference_action.setToolTip(
            "Save the selected channel and cleanup modes for this exact input/output route."
        )
        self.save_route_input_preference_action.triggered.connect(
            self._save_current_route_input_preference
        )
        options_menu.addAction(self.save_route_input_preference_action)

        self.use_measured_latency_action = QAction(
            "Include measured route delay in latency estimate", self
        )
        self.use_measured_latency_action.setCheckable(True)
        self.use_measured_latency_action.setChecked(self.config.use_measured_latency)
        self.use_measured_latency_action.toggled.connect(
            self._on_use_measured_latency_toggled
        )
        options_menu.addAction(self.use_measured_latency_action)

        self._input_exclusive_mode_action = QAction(
            "Exclusive microphone capture", self
        )
        self._input_exclusive_mode_action.setCheckable(True)
        self._input_exclusive_mode_action.setChecked(
            bool(getattr(self.config, "input_exclusive_mode", False))
        )
        self._input_exclusive_mode_action.setToolTip(
            "Bypass the Windows audio mixer for lower capture latency. "
            "Other apps cannot open the microphone directly while AudioForge is running; "
            "requires 'Allow applications to take exclusive control' on your microphone and "
            "falls back to shared mode if busy or disallowed."
        )
        self._input_exclusive_mode_action.setVisible(sys.platform == "win32")
        self._input_exclusive_mode_action.toggled.connect(
            self._on_input_exclusive_mode_toggled
        )
        options_menu.addAction(self._input_exclusive_mode_action)

        # The sidebar's Measure latency link runs this same command.
        self.latency_calibration_action = QAction("Measure route latency (advanced)...", self)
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
