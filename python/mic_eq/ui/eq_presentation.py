"""Shared EQ graph data and menus, rendered by the Qt Quick view."""

from PySide6.QtCore import QEvent, QObject, QTimer, Signal, Slot
from PySide6.QtGui import QWindow

from .action_menu import ActionMenu
from .eq_graph import EQGraphModel
from .eq_state import EQState
from ..config_parts.app_config import INPUT_CLEANUP_MODES


class EQPresentation(QObject):
    """Shared graph data and menus."""

    # The options menu's help entry: the page shows the graph's help beside the menu's button.
    helpRequested = Signal()

    def __init__(self, state: EQState, parent: QObject | None = None):
        super().__init__(parent)
        self.eq_state = state
        self.graph_model = EQGraphModel(self)
        tone_menu = ActionMenu("Tone preset", self)
        for name, tooltip, handler in (
            (
                "Voice",
                "Voice clarity tone; preserves the Auto-EQ layer and other processing",
                lambda: state.apply_catalog_preset("voice"),
            ),
            (
                "Bass Cut",
                "EQ-only bass trimming; not a rumble high-pass filter",
                lambda: state.apply_catalog_preset("bass_cut"),
            ),
            (
                "Presence",
                "Presence tone; preserves the Auto-EQ layer and other processing",
                lambda: state.apply_catalog_preset("presence"),
            ),
            (
                "Warm & Clear",
                "Strong EQ-only replacement: trims bass, lifts low mids, and cuts "
                "harsh upper mids; no rumble high-pass filter",
                state.apply_warm_clear_preset,
            ),
            (
                "Flat",
                "Neutral character gains; preserves the Auto-EQ layer and other processing",
                state.reset_tone,
            ),
        ):
            action = tone_menu.addAction(name.replace("&", "&&"))
            action.setToolTip(tooltip)
            action.triggered.connect(handler)
        self.tone_menu = tone_menu

        # The page's More menu: the tone presets, the layer resets, then the help.
        options_menu = ActionMenu("Equalizer options", self)
        options_menu.addMenu(tone_menu)
        options_menu.addSeparator()
        clear_action = options_menu.addAction("Clear Auto-EQ")
        clear_action.setToolTip("Remove the calibrated EQ layer while keeping the tone")
        clear_action.triggered.connect(state.clear_correction)
        reset_action = options_menu.addAction("Reset tone")
        reset_action.setToolTip(
            "Reset character gains to zero while retaining the Auto-EQ layer"
        )
        reset_action.triggered.connect(state.reset_tone)
        options_menu.addSeparator()
        help_action = options_menu.addAction("How the graph works")
        help_action.setToolTip("What each line of the graph shows, and the keys that edit a band")
        help_action.triggered.connect(self.helpRequested)
        self.options_menu = options_menu

        self.graph_model.bandSelected.connect(state.select_band)
        self.graph_model.bandResetRequested.connect(state.reset_band)
        self.graph_model.bandDragStarted.connect(state.begin_curve_edit)
        self.graph_model.bandDragged.connect(state.edit_curve_band)
        self.graph_model.bandDragFinished.connect(state.finish_curve_edit)
        self.graph_model.bandDragCancelled.connect(
            lambda index, frequency, gain: state.finish_curve_edit(
                index, frequency, gain, cancelled=True
            )
        )
        state.changed.connect(self._render_curve)
        state.presentationChanged.connect(self._render_presentation)
        # The input conditioning in the curve is whatever the processor runs.
        # The window applies the cleanup mode from several places, some with
        # signals blocked, so the processor is asked on a timer, never at
        # construction, instead of listened to.
        self._conditioning_timer = QTimer(self)
        self._conditioning_timer.setInterval(300)
        self._conditioning_timer.timeout.connect(self.sync_input_conditioning)
        self._host_window: QWindow | None = parent if isinstance(parent, QWindow) else None
        self._connected_host_attrs: set[str] = set()
        if self._host_window is not None:
            self._host_window.installEventFilter(self)
            self._connect_host_signals()
            self._sync_conditioning_timer()
        else:
            self._conditioning_timer.start()
        self._render_curve()

    def _connect_host_signals(self) -> None:
        window = self._host_window
        if window is None or len(self._connected_host_attrs) >= 3:
            return
        if "engine_session" not in self._connected_host_attrs:
            session = getattr(window, "engine_session", None)
            if session is not None and hasattr(session, "changed"):
                session.changed.connect(self._on_engine_session_changed)
                self._connected_host_attrs.add("engine_session")
        for attr in ("processing_mode_choice", "input_cleanup_mode_choice"):
            if attr in self._connected_host_attrs:
                continue
            choice = getattr(window, attr, None)
            if choice is not None and hasattr(choice, "changed"):
                choice.changed.connect(self._on_mode_or_cleanup_changed)
                self._connected_host_attrs.add(attr)

    @staticmethod
    def _is_window_visible_unminimized(window: QWindow) -> bool:
        return window.isVisible() and window.visibility() != QWindow.Visibility.Minimized

    def _window_and_engine_active(self) -> bool:
        window = self._host_window
        if window is None:
            return True
        if not self._is_window_visible_unminimized(window):
            return False
        processor = self.eq_state.processor
        is_running = getattr(processor, "is_running", None)
        return bool(is_running()) if callable(is_running) else False

    def _sync_conditioning_timer(self) -> None:
        self._connect_host_signals()
        if self._window_and_engine_active():
            if not self._conditioning_timer.isActive():
                self._conditioning_timer.start()
        else:
            self._conditioning_timer.stop()

    @Slot(object)
    def _on_engine_session_changed(self, _view: object) -> None:
        self._sync_conditioning_timer()
        self.sync_input_conditioning()

    @Slot()
    def _on_mode_or_cleanup_changed(self) -> None:
        self.sync_input_conditioning()

    def eventFilter(self, watched, event) -> bool:
        window = self._host_window
        if window is not None and watched is window:
            kind = event.type()
            if kind == QEvent.Type.Hide:
                self._conditioning_timer.stop()
            elif kind in (QEvent.Type.Show, QEvent.Type.WindowStateChange):
                self._sync_conditioning_timer()
                if self._is_window_visible_unminimized(window):
                    self.sync_input_conditioning()
        return False

    @Slot()
    def _render_curve(self) -> None:
        settings = self.eq_state.get_eq_settings()
        self.graph_model.set_all_params(
            [band.to_native() for band in settings.bands],
            correction=[band.to_native() for band in settings.correction_bands or ()],
            enabled=settings.enabled,
            dynamic_bands=[
                (
                    bool(band.dynamic_enabled),
                    float(band.dynamic_range_db),
                    float(band.dynamic_threshold_db),
                )
                for band in settings.bands
            ],
        )
        self._render_presentation()

    @Slot()
    def sync_input_conditioning(self) -> None:
        """Draw what the processor runs: its processing mode, input filter cleanup mode and rate."""
        processor = self.eq_state.processor
        # Raw monitor wins over bypass, as the DSP loop selects its path.
        raw = getattr(processor, "is_raw_monitor_enabled", lambda: False)()
        bypass = getattr(processor, "is_bypass", lambda: False)()
        self.graph_model.set_engine_mode(
            "raw" if raw is True else "bypass" if bypass is True else "normal"
        )
        mode = getattr(processor, "get_input_cleanup_mode", lambda: None)()
        rate = getattr(processor, "sample_rate", lambda: None)()
        if mode in INPUT_CLEANUP_MODES and isinstance(rate, int) and rate > 0:
            self.graph_model.set_input_conditioning(mode, float(rate))

    @Slot()
    def _render_presentation(self) -> None:
        if self.eq_state.show_markers:
            self.graph_model.set_band_markers(
                self.eq_state.get_eq_settings().band_freqs
            )
        else:
            self.graph_model.clear_band_markers()
        if self.eq_state.selected_band is not None:
            self.graph_model.select_band(self.eq_state.selected_band)
